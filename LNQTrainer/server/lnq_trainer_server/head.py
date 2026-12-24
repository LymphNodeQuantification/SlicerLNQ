"""The live head: a committee of linear classifiers on backbone features, refit on every answer.

Head 0 is the one she sees. The others are fit to bootstrap resamples of her answers (whole
answers are resampled, not voxels) and exist only to say where the model is unsure.

A fit minimises, for each head k,

    cross-entropy + (1 - soft Dice) over her answers, every sample weighted by the number
              of voxels it stands for, so nodes and background count in their true
              proportion, and scaled per node voxel (a missed node voxel and a falsely
              called background voxel cost the same)
  + anchor  * mean squared distance, in logits, from the backbone's own output on a sample of
              unlabelled voxels from every case she has worked on
  + prior   * squared distance from the backbone's own output layer

Answers must be weighted truthfully. Balancing the classes (the first design) told the head
that a node voxel was worth about a thousand background voxels, and on real CT it answered
with tens of thousands of false positives, even on top of a backbone that had already learned
the task. Weighted truthfully, a head that cannot yet tell nodes from background shows
nothing above one half and whispers instead, which is the honest picture. Samples given
without a voxel count (`rep` zero) fall back to class-balanced cross-entropy.

The anchor is the "do not change what she did not complain about" term. Its reference is the
backbone's output, not the previous fit: a reference that moved with each fit let the whole
background drift a little per answer until it flipped (seen on real data after one case).
Being a mean over many voxels, it makes sweeping changes expensive and leaves local ones, such
as removing every look-alike of a rejected vessel, cheap. The fit is solved with L-BFGS from
the previous solution: no learning rate to tune.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class HeadConfig:
    committee: int = 5
    anchor: float = 0.1
    prior: float = 1e-3
    implicit_weight: float = 0.3
    max_iter: int = 40
    objective: str = "truth"    # "truth" (above) or "balanced" (the first design, for comparison)
    dice: float = 1.0           # weight of the soft Dice term


class Head:
    def __init__(self, w0, b0, mu, sigma, cfg=None, device="cpu"):
        """w0 [C], b0: the backbone's output layer. mu, sigma [C]: feature standardisation."""
        self.cfg = cfg or HeadConfig()
        self.device = torch.device(device)
        self.mu = mu.to(self.device).float()
        self.sigma = sigma.to(self.device).float().clamp(min=1e-6)
        # Work in standardised features: z = w.(f - mu)/sigma + b.
        w = w0.to(self.device).float() * self.sigma
        b = torch.as_tensor(float(b0), device=self.device) + (w0.to(self.device).float() * self.mu).sum()
        K = self.cfg.committee
        self.W0, self.b0 = w.clone(), b.clone()
        self.W = w[None].repeat(K, 1).contiguous()
        self.b = b.repeat(K).contiguous()
        self.fits = 0

    @classmethod
    def from_backbone(cls, backbone, embedding, cfg=None, n=20000, seed=0):
        """Initialise from a backbone, standardising with a random sample of one case."""
        rng = np.random.default_rng(seed)
        total = int(np.prod(embedding.shape))
        f = embedding.sample(rng.choice(total, size=min(n, total), replace=False))
        w0, b0 = backbone.head_init()
        return cls(w0, b0, f.mean(0), f.std(0), cfg, device=embedding.device)

    # ----- reading -----

    def raw(self, k=0):
        """(w [C], b) in raw feature units, for Embedding.project."""
        w = self.W[k] / self.sigma
        return w, float(self.b[k] - (w * self.mu).sum())

    def logits(self, feats):
        """[N, C] raw features -> [K, N] logits."""
        x = (feats.to(self.device).float() - self.mu) / self.sigma
        return (self.W @ x.T) + self.b[:, None]

    # ----- fitting -----

    def fit(self, feats, y, weight, group, anchor_feats=None, rep=None, scale=None):
        """Refit all heads. feats [N, C]; y [N] in {0,1}; weight [N]; group [N] int64 (one id per
        answer, used for the bootstrap). anchor_feats [M, C]: unlabelled voxels to hold still.
        rep [N]: voxels each sample stands for. scale: the number of voxels she has marked
        herself (nodes, their shells, removed candidates), which sets the size of the loss."""
        cfg = self.cfg
        K = cfg.committee
        if feats.shape[0] == 0:
            return {"n": 0, "iters": 0}
        x = (feats.to(self.device).float() - self.mu) / self.sigma
        y = y.to(self.device).float()
        boot = _bootstrap_weights(group, K).to(self.device)
        certified = torch.zeros_like(y)
        if cfg.objective == "truth" and rep is not None:
            certified = (rep.to(self.device) > 0).float()
        # Certified samples: the number of voxels each stands for.
        truth_w = boot * (rep.to(self.device).float() * certified)[None] \
            if float(certified.sum()) > 0 else None
        if truth_w is not None:
            # Scale: per voxel she marked herself, not per voxel of the scan. A missed node
            # voxel and a falsely called background voxel then cost the same, and the term
            # is of order one when her answers are contradicted. Averaged over the whole
            # scan it is a thousand times smaller than the anchor and the head never moves;
            # divided by the node voxels alone, a first answer that is a "remove" (no node
            # yet) outweighs everything and wipes the picture out.
            r = rep.to(self.device).float() * certified
            node_mass = torch.as_tensor(float(scale), device=self.device) if scale else \
                torch.maximum((r * y).sum(), 1e-3 * r.sum())
            node_mass = node_mass.clamp(min=1.0)
        # The rest: balance classes per head; a head whose resample lost a class falls back
        # to the other.
        loud = boot * (weight.to(self.device).float() * (1 - certified))[None]
        pos, neg = loud * y[None], loud * (1 - y[None])
        pos_n = pos.sum(1, keepdim=True).clamp(min=1e-8)
        neg_n = neg.sum(1, keepdim=True).clamp(min=1e-8)
        both = ((pos.sum(1, keepdim=True) > 0) & (neg.sum(1, keepdim=True) > 0)).float()
        sample_w = (pos / pos_n + neg / neg_n) / (1 + both)

        xa = target = None
        if anchor_feats is not None and anchor_feats.shape[0] > 0 and cfg.anchor > 0:
            xa = (anchor_feats.to(self.device).float() - self.mu) / self.sigma
            target = (xa @ self.W0 + self.b0)[None]          # the backbone's own logits

        W = self.W.clone().requires_grad_(True)
        b = self.b.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([W, b], max_iter=cfg.max_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-6,
                                tolerance_change=1e-10)
        evals = [0]

        def closure():
            opt.zero_grad()
            z = (W @ x.T) + b[:, None]
            ce = F.binary_cross_entropy_with_logits(z, y[None].expand_as(z), reduction="none")
            loss = (ce * sample_w).sum()
            if truth_w is not None:
                p = torch.sigmoid(z)
                mass = node_mass
                hit = (truth_w * p * y[None]).sum(1)
                dice = (2 * hit + 1.0) / ((truth_w * p).sum(1) + (truth_w * y[None]).sum(1) + 1.0)
                loss = loss + ((ce * truth_w).sum(1) / mass).sum() + cfg.dice * (1 - dice).sum()
            if xa is not None:
                za = (W @ xa.T) + b[:, None]
                loss = loss + cfg.anchor * ((za - target) ** 2).mean(1).sum()
            loss = loss + cfg.prior * (((W - self.W0[None]) ** 2).sum()
                                       + ((b - self.b0) ** 2).sum())
            loss.backward()
            evals[0] += 1
            return loss

        opt.step(closure)
        if torch.isfinite(W).all() and torch.isfinite(b).all():
            self.W, self.b = W.detach(), b.detach()
        self.fits += 1
        return {"n": int(x.shape[0]), "iters": evals[0]}

    def state(self):
        return {"W": self.W.cpu(), "b": self.b.cpu(), "W0": self.W0.cpu(), "b0": self.b0.cpu(),
                "mu": self.mu.cpu(), "sigma": self.sigma.cpu(), "fits": self.fits}


def _bootstrap_weights(group, K):
    """[K, N] weights. Head 0 uses every answer once. Head k > 0 gives each answer a
    Poisson(1) count that depends only on (answer id, k), so it stays put as answers arrive."""
    group = np.asarray(group.cpu() if torch.is_tensor(group) else group, dtype=np.int64)
    ids, inverse = np.unique(group, return_inverse=True)
    w = np.ones((K, len(ids)), dtype=np.float32)
    for k in range(1, K):
        for j, g in enumerate(ids):
            seed = zlib.crc32(f"{int(g)}:{k}".encode())
            w[k, j] = np.random.default_rng(seed).poisson(1.0)
        if w[k].sum() == 0:
            w[k] = 1.0
    return torch.from_numpy(w[:, inverse])


def uncertainty(logits):
    """Per-item uncertainty from committee logits [K, N].

    Returns (p_mean, entropy, disagreement), entropies in bits. `entropy` is how unsure the
    committee's average is (what an answer is expected to tell us if the model is calibrated).
    `disagreement` is the mutual information between the answer and the choice of head: the
    part of that uncertainty which more answers can remove.
    """
    p = torch.sigmoid(logits)
    pm = p.mean(0)
    disagreement = (_h(pm) - _h(p).mean(0)).clamp(min=0)
    return pm, _h(pm), disagreement


def _h(p):
    p = p.clamp(1e-7, 1 - 1e-7)
    return -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))
