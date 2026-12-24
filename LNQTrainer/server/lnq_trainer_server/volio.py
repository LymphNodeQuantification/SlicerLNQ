"""Volume reading and writing. Arrays are (z, y, x); spacing is (z, y, x) in mm."""
from __future__ import annotations

import os

import numpy as np


def read_volume(path):
    """Return (array, spacing_zyx). Handles .npz (phantom) and anything SimpleITK reads."""
    if path.endswith(".npz"):
        z = np.load(path)
        return z["array"], tuple(float(s) for s in z["spacing"])
    import SimpleITK as sitk

    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    sx, sy, sz = img.GetSpacing()
    return arr, (float(sz), float(sy), float(sx))


def write_volume(path, array, spacing, like=None):
    """Write a volume. `like` is a path whose geometry (origin, direction) is copied."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if path.endswith(".npz"):
        np.savez_compressed(path, array=array, spacing=np.asarray(spacing, dtype=np.float64))
        return
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(array)
    if like is not None:
        img.CopyInformation(sitk.ReadImage(like))
    else:
        img.SetSpacing((float(spacing[2]), float(spacing[1]), float(spacing[0])))
    sitk.WriteImage(img, path, useCompression=True)
