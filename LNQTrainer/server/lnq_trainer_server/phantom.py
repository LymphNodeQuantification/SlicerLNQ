"""Synthetic test cases: ellipsoid "nodes" among tube "vessels" of the same brightness.

Small enough to train and serve on a CPU in seconds, but with the property that matters: a node
cannot be told from a vessel by intensity, only by shape, so the model has to use context.

Two styles give a warm-start gap. Style "A" (the anatomy the backbone was pretrained on) has
bright round nodes. Style "B" (the new anatomy) has dimmer nodes, some elongated, so an A-trained
model under-calls them and its probabilities only whisper where the nodes are.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def make_case(seed, shape=(40, 56, 56), style="B", n_nodes=(4, 8), n_vessels=(2, 4)):
    """Return (ct float32 in HU-like units, gt uint8, spacing_zyx)."""
    rng = np.random.default_rng(seed)
    shape = tuple(shape)
    zz, yy, xx = np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shape], indexing="ij")
    centre = np.array(shape, dtype=np.float32) / 2

    body = (((yy - centre[1]) / (shape[1] * 0.46)) ** 2
            + ((xx - centre[2]) / (shape[2] * 0.46)) ** 2) <= 1.0
    ct = np.where(body, 20.0, -1000.0).astype(np.float32)

    node_hu = 95.0 if style == "A" else 62.0
    vessel_hu = 60.0
    occupied = ~body
    gt = np.zeros(shape, dtype=np.uint8)

    for _ in range(int(rng.integers(*n_vessels, endpoint=True))):
        tube = _tube(rng, shape, zz, yy, xx)
        tube &= body
        ct[tube] = vessel_hu + rng.normal(0, 3)
        occupied |= ndimage.binary_dilation(tube, iterations=2)

    placed, tries = 0, 0
    want = int(rng.integers(*n_nodes, endpoint=True))
    while placed < want and tries < 200:
        tries += 1
        c = np.array([rng.uniform(4, s - 4) for s in shape])
        r = rng.uniform(1.8, 4.2, size=3)
        if style == "B" and rng.random() < 0.35:
            r[int(rng.integers(3))] *= 1.7          # some elongated nodes
        ell = (((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2
               + ((xx - c[2]) / r[2]) ** 2) <= 1.0
        if (ell & occupied).any() or ell.sum() < 12:
            continue
        ct[ell] = node_hu + rng.normal(0, 3)
        gt[ell] = 1
        occupied |= ndimage.binary_dilation(ell, iterations=2)
        placed += 1

    ct = ndimage.gaussian_filter(ct, 0.6)
    ct += rng.normal(0, 6.0, size=shape).astype(np.float32)
    return ct.astype(np.float32), gt, (1.0, 1.0, 1.0)


def _tube(rng, shape, zz, yy, xx):
    """A gently curving tube through the volume, mostly along z."""
    radius = rng.uniform(1.6, 3.0)
    y0, x0 = rng.uniform(10, shape[1] - 10), rng.uniform(10, shape[2] - 10)
    ay, ax = rng.uniform(-6, 6), rng.uniform(-6, 6)
    phase = rng.uniform(0, np.pi)
    cy = y0 + ay * np.sin(zz / shape[0] * np.pi + phase)
    cx = x0 + ax * np.cos(zz / shape[0] * np.pi + phase)
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2


def make_session(root, n_pool=6, n_test=3, seed=100, style="B", shape=(40, 56, 56),
                 ext="npz"):
    """Write phantom cases to disk and return a Session with a pool and a test set.
    ext="nrrd" writes files a viewer can open."""
    import os

    from . import volio
    from .session import Session

    session = Session(root, create=True, config={"task": "phantom", "style": style})
    for i in range(n_pool + n_test):
        ct, gt, spacing = make_case(seed + i, shape=shape, style=style)
        case_id = f"case_{i:03d}"
        ct_path = os.path.join(session.root, "data", f"{case_id}_ct.{ext}")
        gt_path = os.path.join(session.root, "data", f"{case_id}_gt.{ext}")
        volio.write_volume(ct_path, ct, spacing)
        volio.write_volume(gt_path, gt, spacing)
        session.add_case(case_id, ct_path, patient=f"p{i // 2:02d}",
                         role="pool" if i < n_pool else "test", gt=gt_path)
    return session


def pretrained_backbone(style="A", n_cases=6, steps=250, seed=0, device="cpu",
                        shape=(40, 56, 56), patch=(32, 32, 32), strong=False):
    """A TinyBackbone trained on fully labelled cases of another style: the warm start.
    By default it is a weak one that over-calls, which answers should repair; strong=True
    trains it properly, giving a model that is already good on the new style."""
    import torch

    from .backbone import TinyBackbone

    rng = np.random.default_rng(seed)
    cases = [make_case(1000 + seed * 100 + i, shape=shape, style=style)
             for i in range(n_cases)]
    bb = TinyBackbone(device=device, seed=seed)

    def batch():
        cts, labels = [], []
        for _ in range(2):
            ct, gt, _ = cases[int(rng.integers(len(cases)))]
            lo = [int(rng.integers(0, s - p + 1)) for s, p in zip(ct.shape, patch)]
            sl = tuple(slice(a, a + p) for a, p in zip(lo, patch))
            cts.append(bb.normalise(ct[sl])[0])
            labels.append(torch.as_tensor(gt[sl].astype(np.int64), device=bb.device))
        return torch.stack(cts), torch.stack(labels), None

    bb.train_steps(batch, steps, lr=3e-3, balanced=not strong)
    return bb
