"""Backbones: the slow-learning network whose features the live head reads.

A backbone turns a CT into an Embedding: feature maps at one or more scales that all cover the
whole volume. Because the live head is linear, two operations are all the loop needs:

    Embedding.sample(idx)       features at given voxels, for fitting the head
    Embedding.project(w, b)     the logit volume for a head, on the CT's own grid

Linear maps commute with trilinear interpolation, so coarse feature maps are projected at their
own resolution and only the resulting logit map is upsampled. Multi-scale features therefore
cost almost nothing at display time.

TinyBackbone is a small dilated conv net for CPU tests and as the cold-start reference.
The nnU-Net ResEnc-M backbone lives in backbone_nnunet.py.
"""
from __future__ import annotations

import collections
import threading
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedding:
    """Feature maps for one case. `stages` is a list of [C_s, d, h, w] tensors, each spanning
    the full volume; `shape` is the CT's (z, y, x) grid."""

    def __init__(self, stages, shape):
        self.stages = stages
        self.shape = tuple(int(s) for s in shape)
        self.dims = [int(s.shape[0]) for s in stages]
        self.device = stages[0].device

    @property
    def dim(self):
        return sum(self.dims)

    def sample(self, idx):
        """Features at flat voxel indices -> [N, C] float32."""
        idx = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=self.device)
        if idx.numel() == 0:
            return torch.zeros((0, self.dim), device=self.device)
        Z, Y, X = self.shape
        z = torch.div(idx, Y * X, rounding_mode="floor")
        y = torch.div(idx - z * Y * X, X, rounding_mode="floor")
        x = idx - z * Y * X - y * X
        out = []
        for s in self.stages:
            if tuple(s.shape[1:]) == self.shape:
                out.append(s[:, z, y, x].T.float())
                continue
            # Trilinear, voxel centres aligned as in F.interpolate(align_corners=False), done
            # by gathering the eight neighbours of each point. The feature map is never
            # copied or converted whole: on a long scan that copy alone is several GB.
            lo, hi, frac = [], [], []
            for i, n, m in ((z, Z, s.shape[1]), (y, Y, s.shape[2]), (x, X, s.shape[3])):
                c = ((i.float() + 0.5) * (m / n) - 0.5).clamp(0, m - 1)
                i0 = c.floor().long()
                lo.append(i0)
                hi.append((i0 + 1).clamp(max=m - 1))
                frac.append(c - i0.float())
            v = torch.zeros((idx.numel(), s.shape[0]), device=self.device)
            for dz in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        wgt = ((frac[0] if dz else 1 - frac[0]) * (frac[1] if dy else 1 - frac[1])
                               * (frac[2] if dx else 1 - frac[2]))
                        v += wgt[:, None] * s[:, (hi if dz else lo)[0], (hi if dy else lo)[1],
                                              (hi if dx else lo)[2]].T.float()
            out.append(v)
        return torch.cat(out, dim=1)

    def project(self, w, b):
        """Logit volume [Z, Y, X] for a linear head (w [C], b scalar)."""
        total, at = None, 0
        for s, c in zip(self.stages, self.dims):
            # Features may be stored in half precision; the weighted sum is done in single
            # precision, a slab at a time, because a sum over many channels overflows and
            # cancels badly in half precision (it silently returned nothing for 224 features).
            ws = w[at:at + c].float()
            part = torch.cat([torch.einsum("c,czyx->zyx", ws, s[:, z:z + 16].float())
                              for z in range(0, s.shape[1], 16)])
            at += c
            if tuple(part.shape) != self.shape:
                part = F.interpolate(part[None, None], size=self.shape, mode="trilinear",
                                     align_corners=False)[0, 0]
            total = part if total is None else total + part
        return total + b

    def nbytes(self):
        return sum(s.numel() * s.element_size() for s in self.stages)

    def to(self, device):
        return Embedding([s.to(device) for s in self.stages], self.shape)


class EmbedCache:
    """Embeddings kept in CPU memory, least recently used dropped first.

    A backbone pass is the expensive step. Benchmark variants that share a backbone, and
    repeated evaluations of the same test cases, reuse embeddings through this cache.
    Keys are (backbone uid, case id).
    """

    def __init__(self, max_bytes=0):
        self.max_bytes = int(max_bytes)
        self._items = collections.OrderedDict()
        self._lock = threading.Lock()       # the trainer thread warms the cache
        self.hits = self.misses = 0

    def get(self, key, make, device):
        """Return (embedding on `device`, extra). make() -> (embedding, extra) on a miss."""
        with self._lock:
            hit = self._items.get(key)
            if hit is not None:
                self._items.move_to_end(key)
                self.hits += 1
        if hit is not None:
            return hit[0].to(device), hit[1]
        emb, extra = make()                 # the backbone pass, outside the lock
        with self._lock:
            self.misses += 1
            if self.max_bytes > 0:
                self._items[key] = (emb.to("cpu"), extra)
                total = sum(e.nbytes() for e, _ in self._items.values())
                while total > self.max_bytes and len(self._items) > 1:
                    _, (old, _) = self._items.popitem(last=False)
                    total -= old.nbytes()
        return emb, extra

    def __contains__(self, key):
        with self._lock:
            return key in self._items


class Backbone:
    """Interface. `version` increases each time new weights are published; `uid` names one
    particular set of weights."""

    version = 0
    patch = (32, 32, 32)        # training patch size on the working grid

    @property
    def uid(self):
        if not hasattr(self, "_uid"):
            self._uid = uuid.uuid4().hex
        return self._uid

    def embed(self, ct, spacing=None):
        """CT (z, y, x) float array -> Embedding."""
        raise NotImplementedError

    def prepare(self, ct, spacing):
        """CT -> normalised float32 array on the grid the network works on."""
        raise NotImplementedError

    def to_working(self, array, spacing):
        """A label-like array -> the working grid (nearest neighbour)."""
        raise NotImplementedError

    def train_steps(self, sample_batch, steps, lr, teacher=None, consistency=0.0):
        raise NotImplementedError

    def head_init(self):
        """(w [C], b) of the linear head that reproduces the backbone's own output."""
        raise NotImplementedError

    def state(self):
        raise NotImplementedError

    def load_state(self, state):
        raise NotImplementedError


class _TinyNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        layers, cin = [], 1
        for dilation in (1, 1, 2, 4, 2, 1):
            layers += [nn.Conv3d(cin, width, 3, padding=dilation, dilation=dilation),
                       nn.InstanceNorm3d(width, affine=True), nn.LeakyReLU(0.01)]
            cin = width
        self.features = nn.Sequential(*layers)
        self.seg = nn.Conv3d(width, 1, 1)

    def forward(self, x):
        f = self.features(x)
        return self.seg(f), f


class TinyBackbone(Backbone):
    """Full-resolution dilated conv net, receptive field about 23 voxels."""

    def __init__(self, width=16, device="cpu", seed=0, window=(-150.0, 250.0)):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.net = _TinyNet(width).to(self.device)
        self.window = window
        self.version = 0

    def normalise(self, ct):
        lo, hi = self.window
        x = torch.as_tensor(np.asarray(ct, dtype=np.float32), device=self.device)
        return ((x.clamp(lo, hi) - lo) / (hi - lo))[None, None]

    def prepare(self, ct, spacing=None):
        return self.normalise(ct)[0, 0].cpu().numpy()

    def to_working(self, array, spacing=None):
        return array

    @torch.no_grad()
    def embed(self, ct, spacing=None):
        self.net.eval()
        _, f = self.net(self.normalise(ct))
        return Embedding([f[0]], ct.shape)

    def head_init(self):
        return (self.net.seg.weight.detach().view(-1).clone(),
                float(self.net.seg.bias.detach()))

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

    def load_state(self, state):
        self.net.load_state_dict(state)

    def clone(self):
        other = TinyBackbone.__new__(TinyBackbone)      # a new object, so a new uid
        other.device, other.window, other.version = self.device, self.window, self.version
        other.net = _TinyNet(self.net.seg.in_channels).to(self.device)
        other.net.load_state_dict(self.net.state_dict())
        return other

    # ----- training -----

    def train_steps(self, sample_batch, steps, lr=1e-3, teacher=None, consistency=0.0,
                    balanced=False):
        """Run optimiser steps. balanced=True always uses the class-balanced loss, which
        gives a deliberately over-calling model (the phantom's weak warm start). `sample_batch()` -> (x [B,1,z,y,x] already normalised,
        label [B,z,y,x], weight [B,z,y,x] or None). Voxels with label -1 are ignored. With a
        `teacher` backbone, a consistency term holds unlabelled voxels near the teacher."""
        self.net.train()
        if not hasattr(self, "_opt") or self._opt_lr != lr:
            self._opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
            self._opt_lr = lr
        last = 0.0
        for _ in range(int(steps)):
            ct, label, weight = sample_batch()
            logits, _ = self.net(ct)
            loss = (masked_bce if balanced else training_loss)(logits[:, 0], label, weight)
            if teacher is not None and consistency > 0:
                with torch.no_grad():
                    t_logits, _ = teacher.net(ct)
                unl = (label < 0).float()
                diff = (torch.sigmoid(logits[:, 0]) - torch.sigmoid(t_logits[:, 0])) ** 2
                loss = loss + consistency * (diff * unl).sum() / unl.sum().clamp(min=1.0)
            self._opt.zero_grad()
            loss.backward()
            self._opt.step()
            last = float(loss.detach())
        self.net.eval()
        return last


def masked_bce(logits, label, weight=None):
    """Binary cross-entropy over labelled voxels only, classes balanced.

    label: -1 ignore, 0, 1. weight: optional per-voxel weight (e.g. implicit negatives < 1).
    Each class contributes equally when both are present, so one small node is not drowned by
    a large negative region.
    """
    valid = (label >= 0).float()
    if weight is not None:
        valid = valid * weight
    target = label.clamp(min=0).float()
    per_voxel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pos = valid * target
    neg = valid * (1 - target)
    terms = []
    for m in (pos, neg):
        total = m.sum()
        if total > 0:
            terms.append((per_voxel * m).sum() / total)
    if not terms:
        return logits.sum() * 0.0
    return sum(terms) / len(terms)


def training_loss(logits, label, weight=None):
    """Loss for backbone fine-tuning, per patch [B, z, y, x].

    A patch from a certified case has every voxel labelled. There the true class rate is
    known, so it gets the standard segmentation loss, plain cross-entropy plus soft Dice,
    which puts the decision boundary where the overlap is best. A patch with only some voxels
    answered gets the class-balanced masked loss: with a few answers there is no rate to
    respect, and balance is what lets one small node count.
    """
    losses = []
    for b in range(logits.shape[0]):
        z, lab = logits[b], label[b]
        w = None if weight is None else weight[b]
        if bool((lab >= 0).all()):
            y = lab.float()
            p = torch.sigmoid(z)
            dice = (2 * (p * y).sum() + 1.0) / (p.sum() + y.sum() + 1.0)
            losses.append(F.binary_cross_entropy_with_logits(z, y) + (1.0 - dice))
        else:
            losses.append(masked_bce(z[None], lab[None], None if w is None else w[None]))
    return torch.stack(losses).mean()
