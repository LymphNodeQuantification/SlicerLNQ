"""Outlining a node from a prompt: nnInteractive, for the cases the model cannot help with.

In a reader's first cases the model has nothing to offer, and every node has to be outlined by
hand. nnInteractive (Isensee, Rokuss et al., DKFZ) turns a click or a box into an outline, and
further clicks correct it. This module is the only place that touches it.

Licence: the nnInteractive code is Apache-2.0; its checkpoint is CC BY-NC-SA 4.0. Nothing here
fine-tunes from or distils those weights. Every label made with its help is recorded as such in
the action log (TOOL below goes into the answer's note), so those labels can be found later.

Arrays are (z, y, x) throughout, as everywhere in this server; nnInteractive indexes the array
it is given, so no axis is swapped.
"""
from __future__ import annotations

import numpy as np

from . import candidates as C

TOOL = {"tool": "nnInteractive", "weights_licence": "CC BY-NC-SA 4.0"}


class Clicker:
    """nnInteractive behind a few calls: set_image, new_object, box / click -> mask."""

    def __init__(self, device="cuda", model=None):
        import torch
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        from nnInteractive.model_management import ensure_model_available, get_default_model_id

        self.torch = torch
        self.tool = TOOL
        self.model = model or get_default_model_id()
        self.session = nnInteractiveInferenceSession(
            device=torch.device(device), use_torch_compile=False, verbose=False,
            torch_n_threads=8, do_autozoom=True)
        self.session.initialize_from_trained_model_folder(str(ensure_model_available(self.model)))
        self.shape = None

    def set_image(self, ct):
        img = np.asarray(ct)[None]
        self.shape = img.shape[1:]
        self.session.set_image(img)
        self.target = self.torch.zeros(self.shape, dtype=self.torch.uint8)
        self.session.set_target_buffer(self.target)

    def new_object(self):
        # Forget the previous object's prompts first: a fresh buffer alone does not, and then
        # every node after the first in a case would be predicted from its neighbours' clicks.
        self.session.reset_interactions()
        self.target = self.torch.zeros(self.shape, dtype=self.torch.uint8)
        self.session.set_target_buffer(self.target)

    def box(self, lo_zyx, hi_zyx):
        """A 2D box on one slice (the model takes no 3D boxes): corners inclusive, and one
        axis must have lo == hi. Returns the object's mask."""
        bbox = [[int(a), int(b) + 1] for a, b in zip(lo_zyx, hi_zyx)]
        self.session.add_bbox_interaction(bbox, include_interaction=True)
        return self.target.cpu().numpy() > 0

    def click(self, zyx, positive=True):
        """Add one click; return the object's mask so far (bool, z y x)."""
        self.session.add_point_interaction(tuple(int(v) for v in zyx),
                                           include_interaction=bool(positive))
        return self.target.cpu().numpy() > 0

    def close(self):
        """Give the GPU memory back."""
        self.session = None
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def centre(mask_idx, shape):
    """A voxel of a set that is deepest inside it (the click a person would make)."""
    from scipy import ndimage

    zyx = np.stack(np.unravel_index(mask_idx, shape), axis=1)
    lo, hi = zyx.min(0), zyx.max(0) + 1
    box = np.zeros(tuple(hi - lo + 2), dtype=bool)
    box[tuple((zyx - lo + 1).T)] = True
    depth = ndimage.distance_transform_edt(box)
    return tuple(int(v) for v in (np.array(np.unravel_index(int(depth.argmax()), box.shape))
                                  + lo - 1))


def largest(mask):
    """Flat indices of the largest connected piece of a mask (None if empty)."""
    lab, n = C.label_components(mask)
    if n == 0:
        return None
    size = np.bincount(lab.reshape(-1))
    size[0] = 0
    return np.flatnonzero(lab.reshape(-1) == int(size.argmax()))


def axial_box(node_idx, shape, margin=1):
    """The box a reader would drag: around the node on its largest axial slice."""
    z, y, x = np.unravel_index(node_idx, shape)
    k = int(np.bincount(z).argmax())
    on = z == k
    lo = (k, max(0, int(y[on].min()) - margin), max(0, int(x[on].min()) - margin))
    hi = (k, min(shape[1] - 1, int(y[on].max()) + margin),
          min(shape[2] - 1, int(x[on].max()) + margin))
    return lo, hi


def simulate(clicker, truth, first="box", corrections=2, good=0.8):
    """Prompt for one true node the way a careful reader would, from the truth: a box around
    it on its largest axial slice (or a click in its centre), then clicks on the largest error
    while the outline is still off. Yields (kind, mask) after each prompt."""
    node = np.flatnonzero(truth.reshape(-1))
    clicker.new_object()
    if first == "box":
        mask = clicker.box(*axial_box(node, truth.shape))
    else:
        mask = clicker.click(centre(node, truth.shape), True)
    yield first, mask
    for _ in range(corrections):
        inter = int((mask & truth).sum())
        if 2.0 * inter / max(1, int(mask.sum()) + node.size) >= good:
            return
        missed, spilled = largest(truth & ~mask), largest(mask & ~truth)
        n_missed = 0 if missed is None else missed.size
        n_spilled = 0 if spilled is None else spilled.size
        if n_missed == 0 and n_spilled == 0:
            return
        positive = n_missed >= n_spilled
        mask = clicker.click(centre(missed if positive else spilled, truth.shape), positive)
        yield "click", mask


class Ellipsoid:
    """A prompt tool with no model: a box becomes the ellipsoid that fills it (as deep as it
    is wide), a click adds or removes a small ball. Crude, but it runs anywhere, which makes it
    the stand-in for tests and for trying the page without a GPU."""

    model = "ellipsoid"
    tool = {"tool": "ellipsoid"}

    def set_image(self, ct):
        self.shape = np.asarray(ct).shape
        self.mask = np.zeros(self.shape, dtype=bool)

    def new_object(self):
        self.mask = np.zeros(self.shape, dtype=bool)

    def _ball(self, c, r):
        z, y, x = np.ogrid[:self.shape[0], :self.shape[1], :self.shape[2]]
        return (((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2
                + ((x - c[2]) / r[2]) ** 2) <= 1.0

    def box(self, lo, hi):
        r = [(b - a) / 2.0 + 0.5 for a, b in zip(lo, hi)]
        flat = int(np.argmin(r))                    # the slice the box was drawn on
        depth = float(np.mean([v for i, v in enumerate(r) if i != flat]))
        r[flat] = depth
        self.mask |= self._ball([(a + b) / 2.0 for a, b in zip(lo, hi)], r)
        return self.mask.copy()

    def click(self, zyx, positive=True):
        ball = self._ball(zyx, (2.0, 2.0, 2.0))
        self.mask = (self.mask | ball) if positive else (self.mask & ~ball)
        return self.mask.copy()

    def close(self):
        pass


def make(name, device="cuda"):
    """A prompt tool by name: "nninteractive", "ellipsoid", or None for "" / "none"."""
    if not name or name == "none":
        return None
    if name == "ellipsoid":
        return Ellipsoid()
    if name == "nninteractive":
        return Clicker(device)
    raise ValueError(f"unknown prompt tool {name!r}")
