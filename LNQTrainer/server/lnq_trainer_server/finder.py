"""Candidates before the model has any: a blob finder that needs no training.

In a reader's first cases a model that has never seen the target shows nothing worth judging.
A lymph node on CT is a roughly round piece of soft tissue a few millimetres to a few
centimetres across, usually in fat. That much can be looked for directly: this computes, per
voxel, how blob-like the neighbourhood is (bright, and curved the same way in all three
directions, which a vessel is not) at several sizes, and turns it into the same uint16 log
code the model's probabilities use. So a finder's output is a picture like any other: its
components are candidates, she removes or keeps them, and the extent slider thresholds it.

It will offer many things that are not nodes (bowel, muscle bellies, vessel bends). Whether
judging those is a faster start than painting is a question for the benchmark, not for here.

The measure is the Hessian blob filter (Li, Sone, Doi 2003): with the eigenvalues of the
scale-normalised Hessian ordered |l1| <= |l2| <= |l3| and all negative (a bright structure),
blobness = |l1|^2 / |l3|. It is |l| for a ball and 0 for a tube or a sheet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import codec


@dataclass
class FinderConfig:
    scales_mm: tuple = (2.0, 3.0, 4.5, 7.0)     # Gaussian sigma: nodes of about 5 to 30 mm
    work_mm: float = 1.5                        # isotropic grid the filter runs on
    hu_fat: float = -120.0                      # intensities are clamped to [fat, bright] ...
    hu_bright: float = 200.0
    hu_tissue: tuple = (-10.0, 180.0)           # ... and only soft tissue can be a candidate
    half: float = 0.12                          # blobness that maps to p = 0.5


def _blur(x, sigma_vox):
    """Separable Gaussian on [1, 1, z, y, x]."""
    r = max(1, int(3.0 * sigma_vox + 0.5))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma_vox) ** 2)
    k = k / k.sum()
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = k.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.reshape(shape))
    return x


def _second(x, a, b):
    """Central second difference along axes a, b of a [z, y, x] tensor."""
    if a == b:
        return torch.roll(x, -1, a) - 2 * x + torch.roll(x, 1, a)
    d = (torch.roll(x, -1, a) - torch.roll(x, 1, a)) / 2
    return (torch.roll(d, -1, b) - torch.roll(d, 1, b)) / 2


def _eigenvalues(a00, a11, a22, a01, a02, a12):
    """Eigenvalues of symmetric 3x3 matrices given by their six components, any shape, in
    closed form (the trigonometric solution): largest, middle, smallest. A batched solver
    refuses this many matrices at once, and needs nine values a voxel where this needs six."""
    q = (a00 + a11 + a22) / 3.0
    p1 = a01 ** 2 + a02 ** 2 + a12 ** 2
    b00, b11, b22 = a00 - q, a11 - q, a22 - q
    p = torch.sqrt(((b00 ** 2 + b11 ** 2 + b22 ** 2 + 2.0 * p1) / 6.0).clamp(min=1e-20))
    det = (b00 * (b11 * b22 - a12 ** 2) - a01 * (a01 * b22 - a12 * a02)
           + a02 * (a01 * a12 - b11 * a02))
    phi = torch.acos((det / (2.0 * p ** 3)).clamp(-1.0, 1.0)) / 3.0
    e1 = q + 2.0 * p * torch.cos(phi)
    e3 = q + 2.0 * p * torch.cos(phi + 2.0943951023931953)
    return e1, 3.0 * q - e1 - e3, e3


@torch.no_grad()
def blobness(ct, spacing, device="cpu", cfg=None):
    """float32 volume on the CT grid: how blob-like each soft-tissue voxel is, 0 elsewhere."""
    cfg = cfg or FinderConfig()
    device = torch.device(device)
    x = torch.as_tensor(np.asarray(ct, dtype=np.float32), device=device)
    native = tuple(x.shape)
    work = tuple(max(8, int(round(n * s / cfg.work_mm))) for n, s in zip(native, spacing))
    # fat = 0, bright = 1: a node in fat is a bump of about 0.4 to 0.6
    x = (x.clamp(cfg.hu_fat, cfg.hu_bright) - cfg.hu_fat) / (cfg.hu_bright - cfg.hu_fat)
    x = F.interpolate(x[None, None], size=work, mode="trilinear", align_corners=False)
    best = torch.zeros(work, device=device)
    for sigma in cfg.scales_mm:
        s = sigma / cfg.work_mm
        g = _blur(x, s)[0, 0]
        n2 = s * s                                                  # scale normalisation
        lam = _eigenvalues(*[_second(g, a, b) * n2
                             for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))])
        mag, _ = torch.stack(lam).abs().sort(dim=0)
        bright = (lam[0] < 0) & (lam[1] < 0) & (lam[2] < 0)
        blob = torch.where(bright, mag[0] ** 2 / mag[2].clamp(min=1e-6), torch.zeros_like(g))
        best = torch.maximum(best, blob)
        del g, lam, mag, bright, blob
    best = F.interpolate(best[None, None], size=native, mode="trilinear",
                         align_corners=False)[0, 0]
    hu = torch.as_tensor(np.asarray(ct, dtype=np.float32), device=device)
    best = torch.where((hu >= cfg.hu_tissue[0]) & (hu <= cfg.hu_tissue[1]), best,
                       torch.zeros_like(best))
    return best.cpu().numpy()


def codes(ct, spacing, device="cpu", cfg=None):
    """The finder's picture as uint16 log codes: p = b / (b + half), so p = 0.5 at `half`."""
    cfg = cfg or FinderConfig()
    b = blobness(ct, spacing, device, cfg)
    p = b / (b + cfg.half)
    out = codec.code_array(p)
    out[p < codec.STORAGE_FLOOR] = 0
    return out
