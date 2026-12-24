"""The action log: everything a reader did and everything she was shown, in order.

One line per action, so a session can be played back exactly as it happened and studied
afterwards: which candidate she was asked about, what she answered, how long it took, what
the picture looked like before and after, which model was behind it.

The layout follows SlicerLive's session store, the convention LNQ Annotate's event log was
shaped for, so the same tools can read both:

    oplog/session.json            {id, name, created, schema, kind: "lnq-trainer", quant, ...}
    oplog/log/0000.ops.jsonl      one entry per line, 1000 entries per file
    oplog/blobs/sha256-<hex>      bulk data, content addressed

An entry is

    {"seq": 17, "t": 412000, "wall": 1764321234567, "kind": "cmd",
     "origin": "robot", "role": "agent",
     "op":   {"op": "cmd", "id": "case_0676", "cmd": "answer",
              "args": {"verb": "remove", "seed": [x, y, z], "level": 51234, "question": "q3"}},
     "data": {... what came back: the changed picture, the next questions, ...}}

`op` is a mrson command op: `id` names the case it acts on. `origin` is who (the signed-in
reader, "robot", or "server"), `role` is mrson's human / agent / automated. `t` is
milliseconds: wall-clock epoch for a person, simulated reader time for the robot (session.json
says which, as "clock"); `wall` is always the real time the line was written.

Bulk never sits in a line. A voxel set or a probability picture is a reference

    {"hash": "sha256-...", "dtype": "<u4", "count": 5123, "comps": 1, "size": 20492,
     "encoding": "gzip", "delta": true}

to a blob of little-endian values, gzip-compressed (a browser reads it with
DecompressionStream). With "delta" the values are first differences of sorted flat voxel
indices (z, y, x order, x fastest), so a running sum gives the indices. A probability picture
is {"full": bool, "idx": ref, "val": ref, "levels"?: [codes]}: the voxels that are non-zero
(full) or changed since the picture logged before it for that case (not full), and their
values. Without "levels" the values are uint16 log codes. With it they are band numbers: 0
below levels[0], k at or above levels[k-1]; that is the default, see OpLog.picture.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time

import numpy as np

from . import codec

SCHEMA = 1
PER_FILE = 1000


def role_of(user):
    return "agent" if user == "robot" else ("automated" if user in ("", "server") else "human")


class OpLog:
    def __init__(self, root, name="", meta=None):
        self.root = root
        self._lock = threading.Lock()
        os.makedirs(os.path.join(root, "log"), exist_ok=True)
        os.makedirs(os.path.join(root, "blobs"), exist_ok=True)
        self._meta_path = os.path.join(root, "session.json")
        if os.path.exists(self._meta_path):
            with open(self._meta_path) as f:
                self.meta = json.load(f)
        else:
            self.meta = dict(meta or {}, id=name or os.path.basename(os.path.dirname(root)),
                             name=name, created=_now_ms(), schema=SCHEMA, kind="lnq-trainer",
                             quant=codec.QUANT_ID, blobBase="blobs/", clock="wall", head=0)
            self._write_meta()
        # session.json is rewritten only now and then; the lines themselves are the count.
        self.seq = max(int(self.meta.get("head", 0)), self._count())
        self._last_t = None

    def _count(self):
        folder = os.path.join(self.root, "log")
        names = sorted(n for n in os.listdir(folder) if n.endswith(".ops.jsonl"))
        if not names:
            return 0
        with open(os.path.join(folder, names[-1])) as f:
            return (len(names) - 1) * PER_FILE + sum(1 for line in f if line.strip())

    def _write_meta(self):
        with open(self._meta_path + ".tmp", "w") as f:
            json.dump(self.meta, f, indent=1)
        os.replace(self._meta_path + ".tmp", self._meta_path)

    # ----- bulk -----

    def blob(self, array, delta=False):
        """Store an array, return its reference."""
        a = np.ascontiguousarray(array)
        if delta:
            a = np.diff(a.astype(np.int64), prepend=0)
        if a.dtype.kind in "iu" and a.dtype.itemsize == 8:
            a = a.astype(np.uint32)             # flat indices of any CT fit
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        raw = a.tobytes()
        packed = gzip.compress(raw, compresslevel=4, mtime=0)
        name = "sha256-" + hashlib.sha256(packed).hexdigest()
        path = os.path.join(self.root, "blobs", name)
        if not os.path.exists(path):
            with open(path + ".tmp", "wb") as f:
                f.write(packed)
            os.replace(path + ".tmp", path)
        ref = {"hash": name, "dtype": a.dtype.str.replace("|", "<"), "count": int(a.size),
               "comps": 1, "size": len(raw), "encoding": "gzip"}
        if delta:
            ref["delta"] = True
        return ref

    def voxels(self, idx):
        return self.blob(np.sort(np.asarray(idx, dtype=np.int64)), delta=True)

    def picture(self, cur, prev=None, levels=None):
        """A probability picture: all of it, or what changed since `prev`.

        With `levels` (ascending uint16 codes) the arrays hold band numbers, not codes: 0
        below the first level, k at or above the k-th. That is the picture as she sees it
        (heat steps and the contour), and between two answers far fewer voxels change band
        than change code, which is what keeps a long session's record small.
        """
        flat = np.asarray(cur).reshape(-1)
        if prev is None:
            idx = np.flatnonzero(flat)
        else:
            idx = np.flatnonzero(flat != np.asarray(prev).reshape(-1))
        out = {"full": prev is None, "voxels": int(idx.size),
               "idx": self.blob(idx, delta=True), "val": self.blob(flat[idx])}
        if levels is not None:
            out["levels"] = [int(v) for v in levels]
        return out

    def read_blob(self, ref):
        with open(os.path.join(self.root, "blobs", ref["hash"]), "rb") as f:
            a = np.frombuffer(gzip.decompress(f.read()), dtype=np.dtype(ref["dtype"]))
        return np.cumsum(a.astype(np.int64)) if ref.get("delta") else a

    def read_picture(self, pic, shape, prev=None):
        """The picture as logged (codes, or band numbers when it has "levels")."""
        val = self.read_blob(pic["val"])
        if pic["full"]:
            out = np.zeros(int(np.prod(shape)), dtype=val.dtype)
        else:
            out = np.array(prev, dtype=val.dtype).reshape(-1)
        out[self.read_blob(pic["idx"])] = val
        return out.reshape(shape)

    # ----- entries -----

    def write(self, cmd, case_id=None, args=None, data=None, t=None, origin="server"):
        """Append one action. `t` in seconds is the robot's simulated clock; None is now."""
        with self._lock:
            wall = _now_ms()
            if t is not None:
                if self.meta.get("clock") != "virtual":
                    self.meta["clock"] = "virtual"
                self._last_t = int(round(float(t) * 1000.0))
            # An action the server takes by itself (new weights, the next case) has no reader
            # time of its own: on the robot's clock it happens at the last moment she acted.
            stamp = self._last_t if self.meta.get("clock") == "virtual" and \
                self._last_t is not None else wall
            self.seq += 1
            entry = {"seq": self.seq, "t": stamp, "wall": wall, "kind": "cmd",
                     "origin": origin or "server", "role": role_of(origin),
                     "op": {"op": "cmd", "id": case_id or "session", "cmd": cmd,
                            "args": _plain(args or {})},
                     "data": _plain(data or {})}
            path = os.path.join(self.root, "log", f"{(self.seq - 1) // PER_FILE:04d}.ops.jsonl")
            with open(path, "a") as f:
                f.write(json.dumps(entry, separators=(",", ":")) + "\n")
            self.meta["head"] = self.seq
            if self.seq % 20 == 1:
                self._write_meta()
            return entry

    def flush(self):
        with self._lock:
            self._write_meta()

    def entries(self, after=0, limit=None):
        """Entries with seq > after, oldest first."""
        out = []
        folder = os.path.join(self.root, "log")
        first = int(after) // PER_FILE
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".ops.jsonl") or int(name[:4]) < first:
                continue
            with open(os.path.join(folder, name)) as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        if e["seq"] > after:
                            out.append(e)
            if limit and len(out) >= limit:
                return out[:limit]
        return out


def _now_ms():
    return int(time.time() * 1000)


def _plain(obj):
    """JSON-safe copy: numpy scalars become numbers, None-valued keys are dropped."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
