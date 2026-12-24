"""What she sees for one case: the CT, the live probability field, and the outlines on top.

Three layers in every slice view, which is exactly what a Slicer slice view offers:

    background   the CT
    foreground   "heat": the probability codes themselves, in cyan. The codes are linear in
                 log p, so showing them directly is the log-scaled whisper display.
    label        outlines only: the model's contour, her confirmed nodes, her removed
                 candidates, and (white) the node her next answer applies to.

The outline is an iso-level of the live field, not a stored mask; it is recomputed from the
codes whenever they change. Colours follow LNQ Annotate: the anatomy colour for the model,
a brighter shade for what she confirmed, red for removed, white for the selection.
"""
from __future__ import annotations

import numpy as np
import slicer
import vtk

MODEL, CONFIRMED, REMOVED, SELECTED = 1, 2, 3, 4

ANATOMY_COLOURS = {            # as in web/worker/annotate_payloads.py
    "axillary": (255, 150, 100), "mediastinal": (200, 100, 230),
    "abdominopelvic": (120, 220, 120), "inguinal": (240, 220, 60),
}
DEFAULT_COLOUR = (200, 100, 230)
HEAT_OPACITY = 0.55


def _brighter(rgb, amount=0.55):
    return tuple(int(c + (255 - c) * amount) for c in rgb)


def _table(name, colours):
    """Get or create a colour table: colours is a list of (r, g, b, a) in 0..255."""
    node = slicer.util.getFirstNodeByName(name)
    if node is None or not node.IsA("vtkMRMLColorTableNode"):
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", name)
        node.SetHideFromEditors(True)
    node.SetTypeToUser()
    node.SetNumberOfColors(len(colours))
    for i, (r, g, b, a) in enumerate(colours):
        node.SetColor(i, str(i), r / 255.0, g / 255.0, b / 255.0, a / 255.0)
    return node


def outline_table(anatomy_rgb):
    return _table("LNQTrainer:outline", [
        (0, 0, 0, 0), anatomy_rgb + (255,), _brighter(anatomy_rgb) + (255,),
        (230, 60, 60, 255), (255, 255, 255, 255)])


def heat_table():
    # dark to bright cyan
    return _table("LNQTrainer:heat", [(0, int(40 + 215 * i / 255), int(60 + 195 * i / 255), 255)
                                      for i in range(256)])


class CaseView:
    def __init__(self, case_id, ct_path, floor_code, anatomy_rgb=DEFAULT_COLOUR):
        self.case_id = case_id
        self.ct = slicer.util.loadVolume(ct_path, {"show": False,
                                                   "name": f"LNQTrainer:{case_id}:CT"})
        disp = self.ct.GetDisplayNode()
        disp.SetAutoWindowLevel(False)
        disp.SetWindow(350)
        disp.SetLevel(40)
        self.shape = slicer.util.arrayFromVolume(self.ct).shape
        self.heat = self._like_ct("vtkMRMLScalarVolumeNode", "heat", np.uint16)
        self.outline = self._like_ct("vtkMRMLLabelMapVolumeNode", "outline", np.uint8)
        self.outline.GetDisplayNode().SetAndObserveColorNodeID(outline_table(anatomy_rgb).GetID())
        hd = self.heat.GetDisplayNode()
        hd.SetAndObserveColorNodeID(heat_table().GetID())
        hd.SetAutoWindowLevel(False)
        hd.SetWindowLevelMinMax(float(floor_code), 65535.0)
        hd.SetThreshold(float(floor_code), 65535.0)
        hd.SetApplyThreshold(True)
        self.codes = np.zeros(self.shape, dtype=np.uint16)
        self.rev = 0
        self.level_display = 65535
        none = np.empty(0, dtype=np.int64)
        self.positive, self.removed, self.selected = none, none, none
        self.ras_to_ijk = vtk.vtkMatrix4x4()
        self.ct.GetRASToIJKMatrix(self.ras_to_ijk)
        self.ijk_to_ras = vtk.vtkMatrix4x4()
        self.ct.GetIJKToRASMatrix(self.ijk_to_ras)

    def _like_ct(self, cls, suffix, dtype):
        node = slicer.mrmlScene.AddNewNodeByClass(cls, f"LNQTrainer:{self.case_id}:{suffix}")
        m = vtk.vtkMatrix4x4()
        self.ct.GetIJKToRASMatrix(m)
        node.SetIJKToRASMatrix(m)
        slicer.util.updateVolumeFromArray(node, np.zeros(self.shape, dtype=dtype))
        node.CreateDefaultDisplayNodes()
        return node

    # ----- the picture -----

    def set_picture(self, codes, positive, removed, level_display):
        """Replace the probability codes and her pinned answers, and redraw."""
        self.codes = codes
        self.positive, self.removed = positive, removed
        self.level_display = int(level_display)
        slicer.util.updateVolumeFromArray(self.heat, codes)
        self._redraw()

    def _base(self, idx):
        """Outline label of voxels, ignoring the selection."""
        return (self.codes.reshape(-1)[idx] >= self.level_display).astype(np.uint8) * MODEL

    def _redraw(self):
        lab = slicer.util.arrayFromVolume(self.outline)
        np.greater_equal(self.codes, self.level_display, out=lab.view(bool))
        flat = lab.reshape(-1)
        flat[self.removed] = REMOVED
        flat[self.positive] = CONFIRMED
        flat[self.selected] = SELECTED
        slicer.util.arrayFromVolumeModified(self.outline)

    def set_selected(self, idx):
        """Move the white outline. Only the voxels involved are touched, so dragging the
        extent slider stays responsive."""
        flat = slicer.util.arrayFromVolume(self.outline).reshape(-1)
        old = self.selected
        if len(old):
            flat[old] = self._base(old)
            for value, pinned in ((REMOVED, self.removed), (CONFIRMED, self.positive)):
                if len(pinned):
                    flat[np.intersect1d(old, pinned, assume_unique=True)] = value
        self.selected = np.asarray(idx, dtype=np.int64)
        flat[self.selected] = SELECTED
        slicer.util.arrayFromVolumeModified(self.outline)

    # ----- showing it -----

    def show(self, heat=False, hidden=False, fit=False):
        lm = slicer.app.layoutManager()
        for name in lm.sliceViewNames():
            logic = lm.sliceWidget(name).sliceLogic()
            cn = logic.GetSliceCompositeNode()
            cn.SetBackgroundVolumeID(self.ct.GetID())
            cn.SetForegroundVolumeID(self.heat.GetID())
            cn.SetForegroundOpacity(HEAT_OPACITY if heat and not hidden else 0.0)
            cn.SetLabelVolumeID(self.outline.GetID())
            cn.SetLabelOpacity(0.0 if hidden else 1.0)
            cn.SetLinkedControl(True)
            logic.GetSliceNode().SetUseLabelOutline(True)
            if fit:
                logic.FitSliceToAll()

    def remove(self):
        for node in (self.ct, self.heat, self.outline):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.ct = self.heat = self.outline = None

    # ----- geometry -----

    def ijk(self, ras):
        """RAS -> (i, j, k) voxel, or None outside the volume."""
        p = self.ras_to_ijk.MultiplyPoint([ras[0], ras[1], ras[2], 1.0])
        i, j, k = (int(round(c)) for c in p[:3])
        Z, Y, X = self.shape
        if 0 <= i < X and 0 <= j < Y and 0 <= k < Z:
            return i, j, k
        return None

    def ras(self, ijk):
        p = self.ijk_to_ras.MultiplyPoint([float(ijk[0]), float(ijk[1]), float(ijk[2]), 1.0])
        return p[0], p[1], p[2]

    def flat(self, ijk):
        return int(np.ravel_multi_index((ijk[2], ijk[1], ijk[0]), self.shape))

    def jump(self, ijk):
        x, y, z = self.ras(ijk)
        slicer.modules.markups.logic().JumpSlicesToLocation(x, y, z, True)

    def zoom(self, bbox=None, margin_mm=25.0, min_mm=70.0):
        """Zoom every slice view to a voxel bounding box {lo, hi}, or back out to the scan."""
        lm = slicer.app.layoutManager()
        for name in lm.sliceViewNames():
            logic = lm.sliceWidget(name).sliceLogic()
            if bbox is None:
                logic.FitSliceToAll()
                continue
            lo, hi = np.array(self.ras(bbox["lo"])), np.array(self.ras(bbox["hi"]))
            size = max(float(np.abs(hi - lo).max()) + 2 * margin_mm, min_mm)
            node = logic.GetSliceNode()
            fov = node.GetFieldOfView()
            scale = size / min(fov[0], fov[1])
            node.SetFieldOfView(fov[0] * scale, fov[1] * scale, fov[2])
