"""The real backbone: an nnU-Net v2 ResEnc U-Net loaded from a trained model folder.

A model folder is what nnU-Net writes and what lnq-segmenter bundles contain:

    <dir>/plans.json  <dir>/dataset.json  <dir>/fold_<N>/checkpoint_final.pth

The CT is normalised and resampled to the plan's spacing (the working grid), the network is run
as overlapping tiles, and the decoder's feature maps are blended with the usual Gaussian
weighting. Features are kept, not predictions: the live head turns them into probabilities.

The input is prepared exactly as nnU-Net prepares it (same normalisation, and nnU-Net's own
resampling function): these networks turned out to be sensitive to how the CT is resampled, so
a faster interpolation is not a safe substitute. What differs from stock inference is one fold
instead of five, no mirroring, no cropping to the non-zero region, and trilinear interpolation
of the output back to the CT grid.
"""
from __future__ import annotations

import copy
import json
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import Backbone, Embedding, training_loss


class NNUNetBackbone(Backbone):
    def __init__(self, model_dir, fold=0, checkpoint="checkpoint_final.pth", device="cuda",
                 stages=1, tile_step=0.5, configuration="3d_fullres", half=None):
        """stages: how many decoder stages to keep as features, finest first."""
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

        self.device = torch.device(device)
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "plans.json")) as f:
            self.plans = json.load(f)
        with open(os.path.join(model_dir, "dataset.json")) as f:
            self.dataset = json.load(f)
        cm = PlansManager(self.plans).get_configuration(configuration)
        self._resample = cm.resampling_fn_data
        self.spacing = tuple(float(s) for s in cm.spacing)            # working grid, (z, y, x)
        self.patch = tuple(int(p) for p in cm.patch_size)
        self.transpose = tuple(self.plans.get("transpose_forward", [0, 1, 2]))
        if self.transpose != (0, 1, 2):
            raise NotImplementedError("plans with transposed axes are not supported yet")
        props = self.plans["foreground_intensity_properties_per_channel"]["0"]
        self.clip = (float(props["percentile_00_5"]), float(props["percentile_99_5"]))
        self.mean, self.std = float(props["mean"]), max(float(props["std"]), 1e-8)
        n_classes = len(self.dataset["labels"])
        if n_classes != 2:
            raise NotImplementedError("only single-foreground-class models are supported")
        self.net = get_network_from_plans(
            cm.network_arch_class_name, cm.network_arch_init_kwargs,
            cm.network_arch_init_kwargs_req_import, 1, n_classes, deep_supervision=False)
        ckpt = torch.load(os.path.join(model_dir, f"fold_{fold}", checkpoint),
                          map_location="cpu", weights_only=False)
        self.net.load_state_dict(ckpt["network_weights"])
        self.net.to(self.device).eval()
        self.n_stages = int(stages)
        self.tile_step = float(tile_step)
        self.half = (self.device.type == "cuda") if half is None else bool(half)
        self.version = 0
        self._opt = None
        self._embed_lock = threading.Lock()     # embed() hooks the network: one at a time
        # Stride of each kept decoder stage relative to the working grid.
        self.stage_channels = [int(c) for c in
                               cm.network_arch_init_kwargs["features_per_stage"][:self.n_stages]]
        strides = np.asarray(cm.network_arch_init_kwargs["strides"])
        self.stage_strides = [tuple(int(v) for v in np.prod(strides[:i + 1], axis=0))
                              for i in range(self.n_stages)]

    # ----- geometry and intensity -----

    def working_shape(self, shape, spacing):
        return tuple(max(1, int(round(n * s / w)))
                     for n, s, w in zip(shape, spacing, self.spacing))

    def prepare(self, ct, spacing):
        """CT on its own grid -> normalised float32 array on the working grid."""
        x = (np.clip(np.asarray(ct, dtype=np.float32), *self.clip) - self.mean) / self.std
        target = self.working_shape(ct.shape, spacing)
        if tuple(x.shape) != target:
            x = np.asarray(self._resample(x[None], target, list(spacing), list(self.spacing)))[0]
        return np.ascontiguousarray(x, dtype=np.float32)

    def to_working(self, array, spacing):
        """A label-like array -> the working grid, nearest neighbour."""
        target = self.working_shape(array.shape, spacing)
        if tuple(array.shape) == target:
            return array
        t = torch.as_tensor(np.asarray(array, dtype=np.float32))[None, None]
        return F.interpolate(t, size=target, mode="nearest")[0, 0].numpy().astype(array.dtype)

    # ----- features -----

    def _tiles(self, shape):
        from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

        steps = compute_steps_for_sliding_window(shape, self.patch, self.tile_step)
        snap = self.stage_strides[-1]          # coarse features must land on their own grid
        steps = [sorted({int(v) // s * s for v in axis}) for axis, s in zip(steps, snap)]
        return [(z, y, x) for z in steps[0] for y in steps[1] for x in steps[2]]

    @torch.no_grad()
    def embed(self, ct, spacing=None):
        spacing = spacing or self.spacing
        with self._embed_lock:
            x = torch.as_tensor(self.prepare(ct, spacing), device=self.device)
            return Embedding(self.embed_working(x), ct.shape)

    @torch.no_grad()
    def embed_working(self, x):
        """Feature maps for an already normalised volume on the working grid: a list of
        [C, d, h, w] tensors, one per kept decoder stage, finest first."""
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian

        self.net.eval()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()        # give back what training steps left reserved
        shape = tuple(x.shape)
        # Pad (with 0, the normalised mean) to at least one tile and to a multiple of the
        # coarsest kept stride, so that tiles aligned to the coarse grid still reach the far
        # edge of the volume. Features are cropped back afterwards.
        snap = self.stage_strides[-1]
        pad = [max(p, -(-n // s) * s) - n for p, n, s in zip(self.patch, shape, snap)]
        if any(pad):
            x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
        padded = tuple(x.shape)
        dtype = torch.float16 if self.half else torch.float32
        gauss = compute_gaussian(self.patch, sigma_scale=1.0 / 8, value_scaling_factor=10,
                                 dtype=torch.float32, device=self.device)
        captured = {}
        hooks = [self.net.decoder.stages[-(i + 1)].register_forward_hook(
            lambda m, a, out, i=i: captured.__setitem__(i, out)) for i in range(self.n_stages)]
        sums, weights = [None] * self.n_stages, [None] * self.n_stages
        try:
            for z, y, x0 in self._tiles(padded):
                tile = x[z:z + self.patch[0], y:y + self.patch[1], x0:x0 + self.patch[2]]
                with torch.autocast(self.device.type, enabled=self.half):
                    self.net(tile[None, None])
                for i, stride in enumerate(self.stage_strides):
                    f = captured[i][0].float()
                    g = gauss if i == 0 else F.interpolate(
                        gauss[None, None], size=tuple(f.shape[1:]), mode="trilinear",
                        align_corners=False)[0, 0]
                    if sums[i] is None:
                        full = tuple(-(-n // s) for n, s in zip(padded, stride))
                        sums[i] = torch.zeros((f.shape[0],) + full, device=self.device)
                        weights[i] = torch.zeros(full, device=self.device)
                    sl = tuple(slice(o // s, o // s + n)
                               for o, s, n in zip((z, y, x0), stride, f.shape[1:]))
                    sums[i][(slice(None),) + sl] += f * g
                    weights[i][sl] += g
        finally:
            for h in hooks:
                h.remove()
        stages = []
        for i, stride in enumerate(self.stage_strides):
            keep = tuple(slice(0, -(-n // s)) for n, s in zip(shape, stride))
            # No clamp: at a volume corner the only weight is a tile-corner Gaussian value,
            # which is tiny but exact, and dividing by anything else would scale the features.
            if not bool((weights[i][keep] > 0).all()):
                raise RuntimeError("tiles do not cover the whole volume")
            # In place: a second full-size copy of the finest stage ran a 40 GB card out of
            # memory on a long scan.
            sums[i].div_(weights[i])
            stages.append(sums[i][(slice(None),) + keep].to(dtype))
            sums[i] = weights[i] = None
        return stages

    def head_init(self):
        seg = self.net.decoder.seg_layers[-1]
        w = (seg.weight[1] - seg.weight[0]).detach().reshape(-1).float()
        b = float((seg.bias[1] - seg.bias[0]).detach())
        # Coarser stages start with no say: the network's own output uses only the finest.
        extra = sum(self.stage_channels[1:])
        if extra:
            w = torch.cat([w, torch.zeros(extra, device=w.device)])
        return w, b

    # ----- weights -----

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

    def load_state(self, state):
        self.net.load_state_dict(state)

    def clone(self):
        other = copy.copy(self)
        other.net = copy.deepcopy(self.net)
        other._opt = None
        other._embed_lock = threading.Lock()
        other.__dict__.pop("_uid", None)        # different weights from here on
        return other

    # ----- training -----

    def train_steps(self, sample_batch, steps, lr=1e-4, teacher=None, consistency=0.0):
        """Fine-tune on working-grid patches. sample_batch() -> (x [B,1,z,y,x] normalised,
        label [B,z,y,x] with -1 ignored, weight [B,z,y,x] or None)."""
        self.net.train()
        if self._opt is None or self._opt_lr != lr:
            self._opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-5)
            self._opt_lr = lr
            self._scaler = torch.cuda.amp.GradScaler(enabled=self.half)
        last = 0.0
        for _ in range(int(steps)):
            x, label, weight = sample_batch()
            with torch.autocast(self.device.type, enabled=self.half):
                out = self.net(x)
            logit = (out[:, 1] - out[:, 0]).float()
            loss = training_loss(logit, label, weight)
            if teacher is not None and consistency > 0:
                with torch.no_grad(), torch.autocast(self.device.type, enabled=self.half):
                    t = teacher.net(x)
                t_logit = (t[:, 1] - t[:, 0]).float()
                unl = (label < 0).float()
                diff = (torch.sigmoid(logit) - torch.sigmoid(t_logit)) ** 2
                loss = loss + consistency * (diff * unl).sum() / unl.sum().clamp(min=1.0)
            self._opt.zero_grad(set_to_none=True)
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(self._opt)
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 12.0)
            self._scaler.step(self._opt)
            self._scaler.update()
            last = float(loss.detach())
        self.net.eval()
        return last
