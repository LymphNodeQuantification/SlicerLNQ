"""A session directory: cases, the append-only answer log, status and metrics.

Everything the loop knows is a file here, so a session can be inspected, copied, replayed, and
resumed after a restart, and the same code runs under systemd or Slurm.

    session.json            configuration
    cases.json              case registry
    events/<case>.jsonl     answers, append-only; the source of truth for labels
    events/<case>/<id>.npz  the voxel set an answer refers to
    status.json             latest state, rewritten atomically
    metrics.jsonl           one line per measurement
    backbones/v<n>.pt       published backbone weights (the newest few), for restart
    firstlook/<case>.*      the picture she was shown on a case before her first answer there
"""
from __future__ import annotations

import json
import os
import threading
import time

from . import codec


class Session:
    def __init__(self, root, create=False, config=None):
        self.root = os.path.abspath(root)
        self._lock = threading.Lock()
        if create:
            os.makedirs(os.path.join(self.root, "events"), exist_ok=True)
            if not os.path.exists(self._path("session.json")):
                self._write_json("session.json", config or {})
            if not os.path.exists(self._path("cases.json")):
                self._write_json("cases.json", {})
        if not os.path.exists(self._path("session.json")):
            raise FileNotFoundError(f"no session at {self.root}")
        self.config = self._read_json("session.json")
        self.cases = self._read_json("cases.json")
        self._seq = {}

    # ----- files -----

    def _path(self, *parts):
        return os.path.join(self.root, *parts)

    def _read_json(self, name):
        with open(self._path(name)) as f:
            return json.load(f)

    def _write_json(self, name, obj):
        tmp = self._path(name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(tmp, self._path(name))

    # ----- cases -----

    def add_case(self, case_id, ct, patient=None, role="pool", gt=None):
        """Register a case. `role` is pool | test. `gt` is only ever read by the robot and by
        evaluation; the engine never serves it."""
        with self._lock:
            self.cases[case_id] = {"ct": ct, "patient": patient or case_id, "role": role,
                                   "gt": gt}
            self._write_json("cases.json", self.cases)

    def case_ids(self, role=None):
        return [c for c, v in self.cases.items() if role is None or v["role"] == role]

    # ----- events -----

    def _events_path(self, case_id):
        return self._path("events", f"{case_id}.jsonl")

    def events(self, case_id):
        path = self._events_path(case_id)
        if not os.path.exists(path):
            return []
        with self._lock:                    # never read a half-written line
            with open(path) as f:
                return [json.loads(line) for line in f if line.strip()]

    def append_event(self, case_id, event, voxels=None, t=None):
        """Append one answer. Returns the stored event, with its id and time.

        `t` lets the robot supply virtual time; real clients leave it None.
        """
        if case_id not in self._seq:
            self._seq.setdefault(case_id, len(self.events(case_id)))
        with self._lock:
            seq = self._seq[case_id]
            self._seq[case_id] = seq + 1
            event = dict(event)
            event["id"] = f"e{seq:05d}"
            event["seq"] = seq
            event["t"] = time.time() if t is None else float(t)
            if voxels is not None:
                d = self._path("events", case_id)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, event["id"] + ".npz"), "wb") as f:
                    f.write(codec.pack_voxels(voxels))
                event["voxels"] = int(len(voxels))
            with open(self._events_path(case_id), "a") as f:
                f.write(json.dumps(event) + "\n")
            return event

    def load_voxels(self, case_id, event_id):
        with open(self._path("events", case_id, event_id + ".npz"), "rb") as f:
            return codec.unpack_voxels(f.read())

    # ----- status and metrics -----

    def write_status(self, status):
        with self._lock:
            self._write_json("status.json", status)

    def log_metric(self, **fields):
        with self._lock:
            with open(self._path("metrics.jsonl"), "a") as f:
                f.write(json.dumps(fields) + "\n")
        hook = getattr(self, "on_metric", None)
        if hook is not None:
            hook(fields)

    def metrics(self):
        path = self._path("metrics.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    # ----- published backbones -----

    def backbone_versions(self):
        d = self._path("backbones")
        if not os.path.isdir(d):
            return []
        return sorted(int(f[1:-3]) for f in os.listdir(d)
                      if f.startswith("v") and f.endswith(".pt"))

    def save_backbone(self, version, state, keep=2):
        """Write published weights so a restart continues from them. Only the newest `keep`
        stay on disk: weights are large, and how the model evolved is recorded as metrics."""
        import torch

        d = self._path("backbones")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"v{int(version):05d}.pt")
        torch.save({"version": int(version), "state": state}, path + ".tmp")
        os.replace(path + ".tmp", path)
        for old in self.backbone_versions()[:-keep]:
            os.remove(os.path.join(d, f"v{old:05d}.pt"))
        return path

    def load_backbone(self, version=None):
        """(version, state) of the newest saved weights, or of a given version; None if none."""
        import torch

        versions = self.backbone_versions()
        if not versions:
            return None
        version = versions[-1] if version is None else int(version)
        blob = torch.load(self._path("backbones", f"v{version:05d}.pt"), map_location="cpu")
        return blob["version"], blob["state"]

    # ----- first looks -----

    def save_firstlook(self, case_id, packed_codes, meta):
        d = self._path("firstlook")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, case_id + ".codes.tmp"), "wb") as f:
            f.write(packed_codes)
        os.replace(os.path.join(d, case_id + ".codes.tmp"), os.path.join(d, case_id + ".codes"))
        with self._lock:
            self._write_json(os.path.join("firstlook", case_id + ".json"), meta)

    def load_firstlook(self, case_id):
        """(packed codes, meta), or None if she was never shown this case untouched."""
        path = self._path("firstlook", case_id + ".codes")
        if not os.path.exists(path) or not os.path.exists(self._path("firstlook", case_id + ".json")):
            return None
        with open(path, "rb") as f:
            return f.read(), self._read_json(os.path.join("firstlook", case_id + ".json"))
