"""LNQ Trainer: teach the lymph-node model by answering its questions.

The reader sees the model's live probability field on a CT and says yes or no, node by node.
Each answer goes to a trainer server on a GPU machine, which refits the model's live head and
sends back the changed probabilities for the whole case within a second or two. The server also
ranks every case by how much the next few answers are expected to teach the model; when another
case becomes the better use of her time it is prepared in the background and offered.

Keys and colours follow the LNQ Annotate cheat sheet. Every action is also a button, and every
button shows its key.

The design and the reasons for it are in LNQTrainer/docs; the server is LNQTrainer/server.
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

import LNQTrainerLib.charts
import LNQTrainerLib.link
import LNQTrainerLib.paint
import LNQTrainerLib.view

SETTINGS = "LNQTrainer"
DEFAULT_URL = "http://127.0.0.1:18765"


class LNQTrainer(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "LNQ Trainer"
        parent.categories = ["LNQ"]
        parent.dependencies = []
        parent.contributors = ["Steve Pieper (Isomics)"]
        parent.helpText = (
            "Live closed-loop training of the lymph-node model. Answer the model's questions "
            "(confirm, remove, adjust extent, add) and watch the whole case update; the "
            "server picks the most informative case and offers a switch when another case "
            "would teach it more.")
        parent.acknowledgementText = "Part of the SlicerLNQ project; see https://lnqproject.org."


class LNQTrainerLogic(ScriptedLoadableModuleLogic):
    @staticmethod
    def userLogin():
        try:
            info = slicer.app.applicationLogic().GetUserInformation()
            login = info.GetLogin() or info.GetName()
            if login:
                return login
        except Exception:
            pass
        return os.environ.get("USER") or "anonymous"

    @staticmethod
    def defaultCacheDir():
        return os.path.join(slicer.app.temporaryPath, "LNQTrainer")


class LNQTrainerWidget(ScriptedLoadableModuleWidget):
    MAX_VIEWS = 2                    # the current case and the pre-loaded one

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self.link = self.bg = None
        self.views = {}              # case_id -> CaseView
        self.case = None             # the case being answered
        self.levels = {"display": 65535, "whisper": 1}
        self.questions = []
        self.target = None           # {"seed": [i,j,k], "level": int, "question": id|None, "bbox"}
        self.suggestion = None
        self.preloaded = None        # case id that is ready to switch to
        self.preloading = None
        self.heat = False
        self.hidden = False
        self.zoomed = False
        self.inflight = False
        self.lastEvent = []          # event ids, for undo
        self._shortcuts = []
        self._crosshairTag = None
        self._addNode = self._addTag = None
        self.painter = None
        self._sent = 0.0
        self._lastTiming = ""
        self._entered = False

    # ------------------------------------------------------------------ setup

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        # Reload picks up edits to the Lib modules too.
        import importlib
        for mod in (LNQTrainerLib.link, LNQTrainerLib.view, LNQTrainerLib.paint,
                    LNQTrainerLib.charts):
            importlib.reload(mod)
        self.painter = LNQTrainerLib.paint.Painter(self._onStroke)
        self.codec = LNQTrainerLib.link.codec
        self.candidates = LNQTrainerLib.link.candidates

        settings = qt.QSettings()
        box = self._box("Trainer server")
        form = qt.QFormLayout(box)
        self.urlEdit = qt.QLineEdit(settings.value(f"{SETTINGS}/url", DEFAULT_URL))
        self.tokenEdit = qt.QLineEdit(settings.value(f"{SETTINGS}/token", ""))
        self.tokenEdit.setEchoMode(qt.QLineEdit.Password)
        self.cacheEdit = qt.QLineEdit(settings.value(f"{SETTINGS}/cacheDir",
                                                     LNQTrainerLogic.defaultCacheDir()))
        self.userLabel = qt.QLabel(LNQTrainerLogic.userLogin())
        self.connectButton = qt.QPushButton("Connect")
        self.connectButton.connect("clicked()", self.onConnect)
        form.addRow("Address", self.urlEdit)
        form.addRow("Token", self.tokenEdit)
        form.addRow("Image folder", self.cacheEdit)
        form.addRow("Reader", self.userLabel)
        form.addRow(self.connectButton)
        notice = qt.QLabel("Images come from the trainer server and are kept in the image "
                           "folder on this computer. Your answers go only to that server. "
                           "Nothing is uploaded anywhere else.")
        notice.setWordWrap(True)
        form.addRow(notice)
        self.statusLabel = qt.QLabel("Not connected.")
        self.statusLabel.setWordWrap(True)
        form.addRow(self.statusLabel)

        box = self._box("Case")
        col = qt.QVBoxLayout(box)
        self.caseLabel = qt.QLabel("No case open.")
        self.caseLabel.setWordWrap(True)
        col.addWidget(self.caseLabel)
        self.suggestLabel = qt.QLabel("")
        self.suggestLabel.setWordWrap(True)
        self.suggestLabel.setStyleSheet("QLabel { background: #1d4f73; color: white; "
                                        "padding: 6px; border-radius: 4px; }")
        self.suggestLabel.hide()
        col.addWidget(self.suggestLabel)
        self.switchButton = self._button("Switch to that case  (g)", self.onSwitch)
        self.switchButton.hide()
        col.addWidget(self.switchButton)
        self.completeCheck = qt.QCheckBox("Complete: every node in this scan is marked")
        col.addWidget(self.completeCheck)
        self.nextCaseButton = self._button("Done with this case, next  (s)", self.onNextCase)
        col.addWidget(self.nextCaseButton)

        box = self._box("Questions, most informative first")
        col = qt.QVBoxLayout(box)
        self.table = qt.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Kind", "p", "Size (mL)", "Worth (bits)"])
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(170)
        self.table.connect("cellClicked(int,int)", lambda row, _col: self.selectQuestion(row))
        col.addWidget(self.table)
        row = qt.QHBoxLayout()
        row.addWidget(self._button("Previous  (p)", lambda: self.stepQuestion(-1)))
        row.addWidget(self._button("Next  (n)", lambda: self.stepQuestion(+1)))
        col.addLayout(row)

        box = self._box("Answer (applies to the white outline)")
        col = qt.QVBoxLayout(box)
        row = qt.QHBoxLayout()
        row.addWidget(self._button("Yes, a node  (Enter)", lambda: self.answer("confirm")))
        row.addWidget(self._button("Remove  (r)", lambda: self.answer("remove")))
        col.addLayout(row)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Extent: bigger"))
        self.extentSlider = qt.QSlider(qt.Qt.Horizontal)
        self.extentSlider.setRange(0, 1000)
        self.extentSlider.connect("valueChanged(int)", self.onExtent)
        row.addWidget(self.extentSlider)
        row.addWidget(qt.QLabel("smaller  ( [  ] )"))
        col.addLayout(row)
        row = qt.QHBoxLayout()
        self.addButton = self._button("Add a missed node: click it  (a)", self.onToggleAdd)
        self.addButton.setCheckable(True)
        row.addWidget(self.addButton)
        row.addWidget(self._button("Unsure", lambda: self.answer("unsure")))
        row.addWidget(self._button("Undo  (u)", self.onUndo))
        col.addLayout(row)
        # Painting: for what the model does not show at all, which is every node until it
        # has learned from the first few complete cases.
        row = qt.QHBoxLayout()
        self.paintButton = self._button("Paint a node  (b)", lambda: self.onTogglePaint(
            LNQTrainerLib.paint.NODE))
        self.eraseButton = self._button("Paint not a node  (e)", lambda: self.onTogglePaint(
            LNQTrainerLib.paint.NOT_NODE))
        for b in (self.paintButton, self.eraseButton):
            b.setCheckable(True)
            row.addWidget(b)
        col.addLayout(row)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Brush"))
        self.brushSlider = qt.QSlider(qt.Qt.Horizontal)
        self.brushSlider.setRange(2, 40)
        self.brushSlider.setValue(int(settings.value(f"{SETTINGS}/brush", 10)))
        self.brushLabel = qt.QLabel(f"{self.brushSlider.value} mm")
        self.brushSlider.connect("valueChanged(int)", self.onBrush)
        row.addWidget(self.brushSlider)
        row.addWidget(self.brushLabel)
        col.addLayout(row)
        self.advanceCheck = qt.QCheckBox("Go to the next question after each answer")
        self.advanceCheck.setChecked(settings.value(f"{SETTINGS}/advance", "false") == "true")
        col.addWidget(self.advanceCheck)

        box = self._box("Display")
        row = qt.QHBoxLayout(box)
        row.addWidget(self._button("Heat  (h)", self.onToggleHeat))
        row.addWidget(self._button("Hide overlays  (space)", self.onToggleHidden))
        row.addWidget(self._button("Zoom  (z)", self.onToggleZoom))

        box = self._box("How the model is learning")
        col = qt.QVBoxLayout(box)
        self.learningLabel = qt.QLabel(LNQTrainerLib.charts.summary([]))
        self.learningLabel.setWordWrap(True)
        col.addWidget(self.learningLabel)
        self.learningChart = LNQTrainerLib.charts.LearningChart()
        col.addWidget(self.learningChart.widget)

        self.layout.addStretch(1)
        self.pollTimer = qt.QTimer()
        self.pollTimer.setInterval(3000)
        self.pollTimer.connect("timeout()", self._poll)
        self.hoverTimer = qt.QTimer()
        self.hoverTimer.setSingleShot(True)
        self.hoverTimer.setInterval(80)
        self.hoverTimer.connect("timeout()", self._hover)
        # After a Reload the module is still the selected one, but enter() is not called again.
        self._entered = slicer.util.selectedModule() == "LNQTrainer"

    def _box(self, title):
        box = qt.QGroupBox(title)
        self.layout.addWidget(box)
        return box

    def _button(self, text, slot):
        b = qt.QPushButton(text)
        b.connect("clicked()", slot)
        return b

    def enter(self):
        self._entered = True
        if self.link is not None:
            self._installInput()

    def exit(self):
        self._entered = False
        self._removeInput()

    def cleanup(self):
        self._removeInput()
        if self.painter is not None:
            self.painter.remove()
        for view in self.views.values():
            view.remove()
        self.views = {}
        if hasattr(self, "pollTimer"):          # setup may have failed part-way
            self.pollTimer.stop()
        for link in (self.link, self.bg):
            if link is not None:
                link.stop()
        self.link = self.bg = None

    # ------------------------------------------------------------- connection

    def onConnect(self):
        self.connect(self.urlEdit.text.strip(), self.tokenEdit.text.strip())

    def connect(self, url, token):
        settings = qt.QSettings()
        settings.setValue(f"{SETTINGS}/url", url)
        settings.setValue(f"{SETTINGS}/token", token)
        settings.setValue(f"{SETTINGS}/cacheDir", self.cacheEdit.text)
        for link in (self.link, self.bg):
            if link is not None:
                link.stop()
        Link = LNQTrainerLib.link.Link
        self.link, self.bg = Link("lnq-trainer-answers"), Link("lnq-trainer-background")
        self.link.connect(url, token)
        self.bg.connect(url, token)
        self._status("Connecting...")
        self.link.call("status", then=self._onConnected, fail=self._fail)

    def _onConnected(self, status):
        self._showStatus(status)
        self.pollTimer.start()
        if self._entered:
            self._installInput()
        if status.get("open") and self.case is None:
            # The server already has a case open (a session being resumed or watched).
            self.openCase(status["open"][-1])
        else:
            self.link.call("next_case", then=self.openCase, fail=self._fail)

    def _poll(self):
        if self.bg is not None and not self.bg.busy and not self.inflight:
            self.bg.call("status", then=self._showStatus, fail=lambda e: self._status(
                f"Lost contact with the trainer server: {e}", error=True))

    def _showStatus(self, s):
        v = s.get("versions", {})
        parts = [f"Connected. Model: backbone v{v.get('backbone', 0)}, "
                 f"head refit {v.get('head', 0)} times."]
        t = s.get("trainer")
        if t:
            parts.append(f"Background training: {t['steps']} steps, {t['published']} published, "
                         f"{t['rejected']} held back.")
        parts.append(f"{s.get('answers', 0)} answers on {len(s.get('annotated', []))} of "
                     f"{s.get('pool', 0)} cases, {len(s.get('complete', []))} complete.")
        if self._lastTiming:
            parts.append(self._lastTiming)
        self._status(" ".join(parts))
        looks = s.get("first_looks", [])
        self.learningLabel.setText(LNQTrainerLib.charts.summary(looks))
        self.learningChart.update(looks)

    def _status(self, text, error=False):
        self.statusLabel.setText(text)
        self.statusLabel.setStyleSheet("QLabel { color: #c0392b; }" if error else "")

    def _fail(self, e):
        self.inflight = False
        if self.painter is not None:
            self.painter.failed()
        logging.error("LNQ Trainer: %s", e)
        self._status(f"Trainer server problem: {e}", error=True)

    # ------------------------------------------------------------------ cases

    def _ctPath(self, case_id):
        folder = self.cacheEdit.text
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, f"{case_id}.nrrd")

    def _fetch(self, activate):
        """Worker-thread job: make sure the CT is on this computer, then open the case."""
        def job(client, case_id, path):
            if not os.path.exists(path):
                client.download_ct(case_id, path + ".part")
                os.replace(path + ".part", path)
            return client.open_case(case_id, activate=activate)
        return job

    def openCase(self, case_id):
        if case_id is None:
            self.caseLabel.setText("No case left to work on.")
            return
        self.caseLabel.setText(f"Opening {case_id}...")
        self.inflight = True
        self.link.call(self._fetch(True), case_id, self._ctPath(case_id),
                       then=self._onOpened, fail=self._fail)

    def _view(self, reply):
        """The CaseView for a reply from open_case, created if needed, picture updated."""
        case_id = reply["case_id"]
        view = self.views.get(case_id)
        if view is None:
            # Heat starts at p = 1e-4: low enough to show where the model whispers, high
            # enough that the model's general background does not tint the whole scan.
            view = LNQTrainerLib.view.CaseView(case_id, self._ctPath(case_id),
                                               self.codec.code(1e-4))
            self.views[case_id] = view
        view.rev = reply["rev"]
        view.set_picture(self.codec.unpack_codes(reply["codes"]),
                         self.codec.unpack_voxels(reply["positive"]),
                         self.codec.unpack_voxels(reply["removed"]),
                         reply["levels"]["display"])
        return view

    def _onOpened(self, reply):
        self.inflight = False
        self.levels = reply["levels"]
        view = self._view(reply)
        self.case = reply["case_id"]
        self._endPaint()
        for other in [c for c in self.views if c not in (self.case, self.preloaded)]:
            self.views.pop(other).remove()
        if self.preloaded == self.case:
            self.preloaded = None
        self.suggestion = None
        self._showSuggestion()
        self.completeCheck.setChecked(bool(reply.get("complete")))
        self.lastEvent = []
        self.target = None
        lm = slicer.app.layoutManager()
        if not any(lm.sliceWidget(name).visible for name in lm.sliceViewNames()):
            lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)   # she needs slices
            slicer.app.processEvents()
        view.show(self.heat, self.hidden, fit=True)
        self.zoomed = False
        self._setQuestions(reply["questions"])
        self._caseText(reply)
        if self.questions:
            self.selectQuestion(0)

    def _caseText(self, reply):
        n = reply.get("labels", {})
        text = (f"<b>{self.case}</b>: {len(self.questions)} open questions. Your answers here: "
                f"{n.get('positive', 0)} node voxels, {n.get('negative', 0)} not-node voxels.")
        if not self.questions and not n.get("positive", 0):
            text += ("<br>The model shows nothing here yet. Paint every node (b), tick "
                     "Complete, then go to the next case (s).")
        self.caseLabel.setText(text)

    def onNextCase(self):
        if self.case is None or self.inflight:
            return
        self.inflight = True
        complete = self.completeCheck.checked
        current = self.case

        def job(client):
            client.close_case(current, complete=complete, user=self.userLabel.text)
            return client.next_case(current=current)

        self.link.call(job, then=self.openCase, fail=self._fail)

    # --------------------------------------------------------------- questions

    def _setQuestions(self, questions):
        self.questions = questions
        self.table.setRowCount(len(questions))
        for row, q in enumerate(questions):
            cells = ("contour" if q["kind"] == "contour" else "whisper",
                     f"{q['p']:.3f}", f"{q['ml']:.2f}", f"{q['score']:.2f}")
            for c, text in enumerate(cells):
                self.table.setItem(row, c, qt.QTableWidgetItem(text))

    def stepQuestion(self, direction):
        if not self.questions:
            return
        row = self._targetRow()
        row = 0 if row is None else (row + direction) % len(self.questions)
        self.selectQuestion(row)

    def _targetRow(self):
        if self.target is None or self.target.get("question") is None:
            return None
        for row, q in enumerate(self.questions):
            if q["id"] == self.target["question"]:
                return row
        return None

    def selectQuestion(self, row, jump=True):
        if not (0 <= row < len(self.questions)) or self.case is None:
            return
        q = self.questions[row]
        self._setTarget(q["seed"], q["level"], q["id"], q["bbox"])
        self.table.selectRow(row)
        if jump:
            view = self.views[self.case]
            view.jump(q["seed"])
            if self.zoomed:
                view.zoom(q["bbox"])

    def _setTarget(self, seed, level, question=None, bbox=None):
        """Make the component at `level` containing `seed` the thing her answer applies to."""
        view = self.views[self.case]
        idx = self.candidates.grow(view.codes, (seed[2], seed[1], seed[0]), int(level))
        if idx.size == 0:
            return False
        # Re-seed at the strongest voxel so the extent slider can raise the level.
        peak = int(idx[int(np.argmax(view.codes.reshape(-1)[idx]))])
        z, y, x = np.unravel_index(peak, view.shape)
        self.target = {"seed": [int(x), int(y), int(z)], "level": int(level),
                       "question": question, "bbox": bbox, "peak": int(view.codes.reshape(-1)[peak])}
        view.set_selected(idx)
        self.extentSlider.blockSignals(True)
        self.extentSlider.setValue(self._sliderFromLevel(level))
        self.extentSlider.blockSignals(False)
        return True

    # Extent: the slider runs over log-probability codes, left = lower level = bigger node.
    def _sliderFromLevel(self, level):
        lo, hi = self.codec.FLOOR_CODE, 65535
        return int(round(1000.0 * (min(max(level, lo), hi) - lo) / (hi - lo)))

    def _levelFromSlider(self, value):
        lo, hi = self.codec.FLOOR_CODE, 65535
        return int(round(lo + (hi - lo) * value / 1000.0))

    def onExtent(self, value):
        if self.target is None or self.case is None:
            return
        level = min(self._levelFromSlider(value), self.target["peak"])
        view = self.views[self.case]
        seed = self.target["seed"]
        idx = self.candidates.grow(view.codes, (seed[2], seed[1], seed[0]), level)
        if idx.size:
            self.target["level"] = level
            view.set_selected(idx)

    def stepExtent(self, direction):
        self.extentSlider.setValue(self.extentSlider.value + 12 * direction)

    # ----------------------------------------------------------------- answers

    def answer(self, verb, seed=None, level=None, question=None):
        """Send one answer. Without a seed it applies to the white outline."""
        if self.case is None or self.inflight:
            return
        if seed is None:
            if self.target is None:
                self._status("Nothing is selected: move the cursor onto a node or press n.")
                return
            seed, level, question = (self.target["seed"], self.target["level"],
                                     self.target["question"])
        view = self.views[self.case]
        self.inflight = True
        self._sent = time.perf_counter()
        self.link.call("answer", self.case, verb, seed=seed, level=level, question=question,
                       user=self.userLabel.text, have=view.rev,
                       then=self._onAnswered, fail=self._fail)

    def onUndo(self):
        if self.case is None or self.inflight or not self.lastEvent:
            return
        self.inflight = True
        self._sent = time.perf_counter()
        self.link.call("undo", self.case, self.lastEvent.pop(), user=self.userLabel.text,
                       have=self.views[self.case].rev, then=self._onAnswered, fail=self._fail)

    def _onAnswered(self, reply):
        self.inflight = False
        view = self.views.get(self.case)
        if view is None:
            return
        if "codes" in reply:
            codes = self.codec.unpack_codes(reply["codes"])
        elif "delta" in reply:
            codes = self.codec.unpack_codes(reply["delta"], view.codes)
        else:
            codes = view.codes
        view.rev = reply["rev"]
        was = self.target
        view.selected = np.empty(0, dtype=np.int64)
        view.set_picture(codes,
                         self.codec.unpack_voxels(reply["positive"]) if "positive" in reply
                         else view.positive,
                         self.codec.unpack_voxels(reply["removed"]) if "removed" in reply
                         else view.removed,
                         self.levels["display"])
        view.show(self.heat, self.hidden)       # other modules can take the layers away
        self._setQuestions(reply.get("questions", self.questions))
        self.target = None
        if reply.get("event") is None:
            why = reply.get("error")
            self._status("The picture changed while you were answering; it has been refreshed. "
                         "Please answer again." if why == "stale" else
                         "The model shows nothing to grow from there.", error=True)
            if was is not None:
                self._setTarget(was["seed"], self.levels["display"], was.get("question"))
            return
        event = reply["event"]
        if event["verb"] != "undo":
            self.lastEvent.append(event["id"])
        ms = (time.perf_counter() - self._sent) * 1000.0
        tm = reply.get("timing", {})
        server = sum(v for k, v in tm.items() if k.endswith("_ms"))
        self._lastTiming = f"Last answer redrawn in {ms:.0f} ms (server {server:.0f} ms)."
        self._caseText(reply)
        if self.painter.active:
            self.painter.delivered()            # clear the stroke, or send the next one
        elif self.questions:
            self.selectQuestion(0, jump=self.advanceCheck.checked)
        self.suggestion = reply.get("suggestion")
        self._preload()
        self._showSuggestion()

    # ------------------------------------------------- the suggested next case

    def _preload(self):
        """Prepare the suggested case in the background as soon as it is first suggested."""
        s = self.suggestion
        if s is None or self.bg is None:
            return
        case_id = s["case_id"]
        if case_id in (self.preloaded, self.preloading):
            return
        self.preloading = case_id
        self.bg.call(self._fetch(False), case_id, self._ctPath(case_id),
                     then=self._onPreloaded,
                     fail=lambda e: setattr(self, "preloading", None))

    def _onPreloaded(self, reply):
        self.preloading = None
        if self.preloaded and self.preloaded != reply["case_id"] and self.preloaded != self.case:
            old = self.views.pop(self.preloaded, None)
            if old is not None:
                old.remove()
        self._view(reply)                      # in the scene, not shown
        self.preloaded = reply["case_id"]
        if self.case in self.views:
            self.views[self.case].show(self.heat, self.hidden)
        self._showSuggestion()

    def _showSuggestion(self):
        s = self.suggestion
        ready = (s is not None and s["stable"] and s["case_id"] == self.preloaded
                 and not self.completeCheck.checked)
        if ready:
            self.suggestLabel.setText(
                f"<b>{s['case_id']}</b> is ready and now looks more informative: "
                f"{s['there_uncertain']} uncertain nodes there, {s['here_uncertain']} left here.")
        self.suggestLabel.setVisible(ready)
        self.switchButton.setVisible(ready)

    def onSwitch(self):
        if not self.switchButton.visible or self.inflight or self.case is None:
            return
        self.inflight = True
        current, target = self.case, self.suggestion["case_id"]

        def job(client):
            client.close_case(current, user=self.userLabel.text)
            return client.open_case(target, activate=True)

        self.link.call(job, then=self._onOpened, fail=self._fail)

    # ---------------------------------------------------------------- display

    def onToggleHeat(self):
        self.heat = not self.heat
        self._reshow()

    def onToggleHidden(self):
        self.hidden = not self.hidden
        self._reshow()

    def _reshow(self):
        if self.case in self.views:
            self.views[self.case].show(self.heat, self.hidden)

    def onToggleZoom(self):
        if self.case not in self.views:
            return
        self.zoomed = not self.zoomed
        bbox = self.target.get("bbox") if (self.zoomed and self.target) else None
        if self.zoomed and bbox is None:
            self.zoomed = False
        self.views[self.case].zoom(bbox)

    # ------------------------------------------------------- keys and the mouse

    def _installInput(self):
        if self._shortcuts:
            return
        main = slicer.util.mainWindow()
        keys = [
            ("n", lambda: self.stepQuestion(+1)), ("p", lambda: self.stepQuestion(-1)),
            ("Return", lambda: self.answer("confirm")), ("Enter", lambda: self.answer("confirm")),
            ("r", lambda: self.answer("remove")), ("u", self.onUndo),
            ("[", lambda: self.stepExtent(-1)), ("]", lambda: self.stepExtent(+1)),
            ("a", self.addButton.click), ("h", self.onToggleHeat),
            ("b", self.paintButton.click), ("e", self.eraseButton.click),
            ("Space", self.onToggleHidden), ("z", self.onToggleZoom),
            ("s", self.onNextCase), ("g", self.onSwitch),
        ]
        for key, slot in keys:
            sc = qt.QShortcut(qt.QKeySequence(key), main)
            sc.setContext(qt.Qt.ApplicationShortcut)
            sc.connect("activated()", slot)
            self._shortcuts.append(sc)
        crosshair = slicer.util.getNode("Crosshair")
        self._crosshairTag = crosshair.AddObserver(
            slicer.vtkMRMLCrosshairNode.CursorPositionModifiedEvent,
            lambda *_: self.hoverTimer.start())

    def _removeInput(self):
        for sc in self._shortcuts:
            try:
                sc.setParent(None)
            except Exception:
                pass
        self._shortcuts = []
        if self._crosshairTag is not None:
            slicer.util.getNode("Crosshair").RemoveObserver(self._crosshairTag)
            self._crosshairTag = None
        self._endAdd()
        self._endPaint()

    def _cursorVoxel(self):
        """(i, j, k) under the mouse in a slice view, or None."""
        if self.case not in self.views:
            return None
        ras = [0.0, 0.0, 0.0]
        if not slicer.util.getNode("Crosshair").GetCursorPositionRAS(ras):
            return None
        return self.views[self.case].ijk(ras)

    def _hover(self):
        """The white outline follows the mouse onto any node-like blob."""
        if self.inflight or self.addButton.checked or self.painter.active:
            return
        ijk = self._cursorVoxel()
        if ijk is None:
            return
        view = self.views[self.case]
        flat = view.flat(ijk)
        code = int(view.codes.reshape(-1)[flat])
        if code < self.levels["whisper"]:
            return
        sel = view.selected
        if sel.size and sel[min(int(np.searchsorted(sel, flat)), sel.size - 1)] == flat:
            return                                   # already the target
        level = self.levels["display"] if code >= self.levels["display"] else self.levels["whisper"]
        question = None
        self._setTarget(list(ijk), level, question)
        row = self._rowContaining(view.selected)
        if row is not None:
            self.target["question"] = self.questions[row]["id"]
            self.target["bbox"] = self.questions[row]["bbox"]
            self.table.selectRow(row)
        else:
            self.table.clearSelection()

    def _rowContaining(self, idx):
        if not idx.size:
            return None
        view = self.views[self.case]
        for row, q in enumerate(self.questions):
            flat = view.flat(q["seed"])
            if idx[min(int(np.searchsorted(idx, flat)), idx.size - 1)] == flat:
                return row
        return None

    # Adding a missed node: click where it is; growth starts from the strongest voxel nearby.
    def onToggleAdd(self):
        if self.addButton.checked:
            self._endPaint()
            self._beginAdd()
        else:
            self._endAdd()

    def _beginAdd(self):
        if self._addNode is None or not slicer.mrmlScene.IsNodePresent(self._addNode):
            self._addNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode",
                                                               "LNQTrainer:add")
            self._addNode.GetDisplayNode().SetTextScale(0)
        self._addTag = self._addNode.AddObserver(
            slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self._onAddPoint)
        selection = slicer.app.applicationLogic().GetSelectionNode()
        selection.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
        selection.SetActivePlaceNodeID(self._addNode.GetID())
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(1)
        interaction.SwitchToPersistentPlaceMode()

    def _endAdd(self):
        if self._addNode is not None and self._addTag is not None:
            self._addNode.RemoveObserver(self._addTag)
        self._addTag = None
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(0)
        interaction.SwitchToViewTransformMode()
        if hasattr(self, "addButton"):
            self.addButton.setChecked(False)

    def _onAddPoint(self, node, _event):
        n = node.GetNumberOfControlPoints()
        if n == 0 or self.case not in self.views:
            return
        ras = [0.0, 0.0, 0.0]
        node.GetNthControlPointPositionWorld(n - 1, ras)
        ijk = self.views[self.case].ijk(ras)
        qt.QTimer.singleShot(0, node.RemoveAllControlPoints)
        if ijk is not None:
            self.answer("add", seed=list(ijk))


    # Painting: every finished stroke is one answer.
    def onTogglePaint(self, value):
        button = self.paintButton if value == LNQTrainerLib.paint.NODE else self.eraseButton
        if not button.checked or self.case not in self.views:
            self._endPaint()
            return
        self._endAdd()
        if self.target is not None:
            self.views[self.case].set_selected(np.empty(0, dtype=np.int64))
            self.target = None
        self.paintButton.setChecked(value == LNQTrainerLib.paint.NODE)
        self.eraseButton.setChecked(value == LNQTrainerLib.paint.NOT_NODE)
        self.painter.begin(self.views[self.case], value, self.brushSlider.value)

    def _endPaint(self):
        if self.painter is not None:
            self.painter.end()
        for name in ("paintButton", "eraseButton"):
            if hasattr(self, name):
                getattr(self, name).setChecked(False)

    def onBrush(self, value):
        self.brushLabel.setText(f"{value} mm")
        qt.QSettings().setValue(f"{SETTINGS}/brush", value)
        self.painter.set_diameter(value)

    def _onStroke(self, voxels, value):
        """A finished brush stroke. Returns False while another answer is on its way; the
        painter offers the stroke again when that one has arrived."""
        if self.case is None or self.inflight:
            return False
        self.inflight = True
        self._sent = time.perf_counter()
        self.link.call("answer", self.case, "paint", voxels=voxels, value=int(value),
                       user=self.userLabel.text, have=self.views[self.case].rev,
                       then=self._onAnswered, fail=self._fail)
        return True


class LNQTrainerTest(ScriptedLoadableModuleTest):
    def runTest(self):
        self.setUp()
        slicer.util.selectModule("LNQTrainer")
        self.assertIsNotNone(slicer.modules.lnqtrainer.widgetRepresentation())
