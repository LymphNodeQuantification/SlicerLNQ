"""LNQ Trainer server: live closed-loop training driven by yes/no answers.

Arrays are (z, y, x) numpy order throughout, matching SimpleITK and Slicer's arrayFromVolume.
Points that cross the API are [i, j, k] = [x, y, z], matching the LNQ Annotate payloads.
Voxel sets are flat C-order indices into the (z, y, x) array.
"""
__version__ = "0.1.0"
