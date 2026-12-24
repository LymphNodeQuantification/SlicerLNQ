"""Painting what the model cannot offer yet: a node it does not see, or tissue that is not one.

This is how the first cases are taught, before the model shows anything worth a yes or a no.
Slicer's own Paint effect does the drawing, with a sphere brush, into a scratch segmentation
that is never saved. Each finished stroke is sent as one "paint" answer and leaves the scratch
segmentation once the server has it, so what she sees afterwards is the server's record of her
answers, drawn the same way as a confirmed or removed node, and undo works the same way.
"""
from __future__ import annotations

import numpy as np
import qt
import slicer
import vtk
from vtk.util import numpy_support

NODE, NOT_NODE = 1, 0
_NAMES = {NODE: "node", NOT_NODE: "not a node"}
_COLOURS = {NODE: (1.0, 1.0, 1.0), NOT_NODE: (0.9, 0.24, 0.24)}


class Painter:
    def __init__(self, send):
        """send(flat voxel indices, value) -> True if the stroke was taken. When it returns
        False (an answer is still on its way) the stroke stays here and is offered again by
        delivered()."""
        self.send = send
        self.value = None                # NODE or NOT_NODE while a brush is active
        self.view = None
        self.seg = None
        self.ids = {}                    # value -> segment id
        self.sent = {}                   # value -> voxels handed to send(), not yet cleared
        self.editor = None
        self.editorNode = None
        self._tag = None
        self.timer = qt.QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(30)
        self.timer.connect("timeout()", self._collect)

    @property
    def active(self):
        return self.value is not None

    # ----- brush on and off -----

    def begin(self, view, value, diameter_mm):
        """Give her the brush for `value` on a case."""
        if self.view is not view:
            self._drop_segmentation()
            self.view = view
        self._ensure(view)
        self.value = value
        self.editorNode.SetSelectedSegmentID(self.ids[value])
        self.editor.setActiveEffectByName("Paint")
        self.set_diameter(diameter_mm)
        self.editor.setupViewObservations()

    def set_diameter(self, diameter_mm):
        effect = self.editor.activeEffect() if self.editor is not None else None
        if effect is None:
            return
        effect.setCommonParameter("BrushSphere", 1)
        effect.setCommonParameter("BrushDiameterIsRelative", 0)
        effect.setCommonParameter("BrushAbsoluteDiameter", float(diameter_mm))
        effect.setCommonParameter("EditIn3DViews", 0)

    def diameter(self):
        effect = self.editor.activeEffect() if self.editor is not None else None
        return None if effect is None else effect.doubleParameter("BrushAbsoluteDiameter")

    def end(self):
        if self.editor is not None:
            self.editor.setActiveEffect(None)
            self.editor.removeViewObservations()
        self.value = None

    def remove(self):
        """Leave nothing in the scene."""
        self.end()
        self.timer.stop()
        self._drop_segmentation()
        if self.editor is not None:
            self.editor.setSourceVolumeNode(None)
            self.editor.setMRMLSegmentEditorNode(None)
            self.editor.setMRMLScene(None)
            self.editor.deleteLater()
        if self.editorNode is not None and slicer.mrmlScene.IsNodePresent(self.editorNode):
            slicer.mrmlScene.RemoveNode(self.editorNode)
        self.editor = self.editorNode = self.view = None

    # ----- strokes -----

    def delivered(self):
        """The server has the last stroke. Clear it from the scratch segmentation, or offer
        whatever she painted while it was on its way."""
        for value, seg_id in self.ids.items():
            now = self._voxels(seg_id)
            if now.size and np.array_equal(now, self.sent.get(value, now[:0])):
                self._clear(seg_id)
                self.sent.pop(value, None)
        self._collect()

    def failed(self):
        """The last stroke did not arrive: it stays painted and goes out with the next one."""
        self.sent = {}

    def _collect(self):
        if self.seg is None:
            return
        for value, seg_id in self.ids.items():
            now = self._voxels(seg_id)
            new = np.setdiff1d(now, self.sent.get(value, now[:0]), assume_unique=True)
            if new.size == 0:
                continue
            if not self.send(new, value):
                return                           # busy: delivered() will come back here
            self.sent[value] = now
            return                               # one answer at a time

    def _voxels(self, seg_id):
        """Sorted flat indices, in the CT's voxel grid, of a scratch segment."""
        img = self.seg.GetBinaryLabelmapInternalRepresentation(seg_id)
        none = np.empty(0, dtype=np.int64)
        if img is None or img.GetPointData().GetScalars() is None:
            return none
        ext = img.GetExtent()
        if ext[0] > ext[1] or ext[2] > ext[3] or ext[4] > ext[5]:
            return none
        if not self._on_ct_grid(img):
            arr = slicer.util.arrayFromSegmentBinaryLabelmap(self.seg, seg_id, self.view.ct)
            return np.flatnonzero(arr).astype(np.int64)
        dims = (ext[5] - ext[4] + 1, ext[3] - ext[2] + 1, ext[1] - ext[0] + 1)
        arr = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(dims)
        label = self.seg.GetSegmentation().GetSegment(seg_id).GetLabelValue()
        z, y, x = np.nonzero(arr == label)
        z, y, x = z + ext[4], y + ext[2], x + ext[0]
        Z, Y, X = self.view.shape
        ok = (z >= 0) & (z < Z) & (y >= 0) & (y < Y) & (x >= 0) & (x < X)
        return np.sort(np.ravel_multi_index((z[ok], y[ok], x[ok]), self.view.shape))

    def _on_ct_grid(self, img):
        m, ct = vtk.vtkMatrix4x4(), vtk.vtkMatrix4x4()
        img.GetImageToWorldMatrix(m)
        self.view.ct.GetIJKToRASMatrix(ct)
        return all(abs(m.GetElement(r, c) - ct.GetElement(r, c)) < 1e-4
                   for r in range(3) for c in range(4))

    def _clear(self, seg_id):
        slicer.vtkSlicerSegmentationsModuleLogic.ClearSegment(self.seg, seg_id)

    # ----- nodes -----

    def _ensure(self, view):
        if self.editor is None:
            self.editor = slicer.qMRMLSegmentEditorWidget()
            self.editor.setMRMLScene(slicer.mrmlScene)
            self.editorNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode",
                                                                 "LNQTrainer:brush")
            self.editorNode.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteNone)
            self.editor.setMRMLSegmentEditorNode(self.editorNode)
        if self.seg is None or not slicer.mrmlScene.IsNodePresent(self.seg):
            self.seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode",
                                                          f"LNQTrainer:{view.case_id}:brush")
            self.seg.CreateDefaultDisplayNodes()
            self.seg.SetReferenceImageGeometryParameterFromVolumeNode(view.ct)
            display = self.seg.GetDisplayNode()
            display.SetVisibility3D(False)
            display.SetOpacity2DFill(0.35)
            segmentation = self.seg.GetSegmentation()
            self.ids = {}
            for value in (NODE, NOT_NODE):
                self.ids[value] = segmentation.AddEmptySegment("", _NAMES[value],
                                                               _COLOURS[value])
            self.sent = {}
            event = getattr(slicer.vtkSegmentation, "SourceRepresentationModified", None) \
                or slicer.vtkSegmentation.MasterRepresentationModified
            self._tag = segmentation.AddObserver(event, lambda *_: self.timer.start())
        # Giving the editor its source volume clears the label layer of every slice view,
        # which is where the outlines are drawn: put it back.
        composites = slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")
        labels = [c.GetLabelVolumeID() for c in composites]
        self.editor.setSegmentationNode(self.seg)
        self.editor.setSourceVolumeNode(view.ct)
        for c, label in zip(composites, labels):
            c.SetLabelVolumeID(label)

    def _drop_segmentation(self):
        # Detach first. Removing a segmentation that an editor widget still shows crashed
        # Slicer 5.12 (its segment table handled the removal of rows it no longer had).
        if self.editor is not None:
            self.editor.setSegmentationNode(None)
        if self.seg is not None and slicer.mrmlScene.IsNodePresent(self.seg):
            if self._tag is not None:
                self.seg.GetSegmentation().RemoveObserver(self._tag)
            slicer.mrmlScene.RemoveNode(self.seg)
        self.seg, self._tag, self.ids, self.sent = None, None, {}, {}
