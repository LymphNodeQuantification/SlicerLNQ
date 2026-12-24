"""A small HTTP client with the Engine's method names.

Used by the robot when the engine is remote and by the Slicer module. It needs only requests
and numpy, so it can be imported inside Slicer's Python.
"""
from __future__ import annotations

import base64

import requests

from . import codec


def _unwire(reply):
    """Decode the *_b64 fields of a reply back to bytes."""
    out = {}
    for k, v in reply.items():
        if k.endswith("_b64"):
            out[k[:-4]] = base64.b64decode(v)
        else:
            out[k] = v
    return out


class Client:
    def __init__(self, url, token, timeout=120.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {token}"

    def _get(self, path, **params):
        r = self.http.get(self.url + path, timeout=self.timeout,
                          params={k: v for k, v in params.items() if v is not None})
        r.raise_for_status()
        return r.json()

    def _post(self, path, body=None):
        r = self.http.post(self.url + path, json=body or {}, timeout=self.timeout)
        r.raise_for_status()
        return _unwire(r.json())

    def status(self):
        return self._get("/status")

    def cases(self):
        return self._get("/cases")

    def versions(self):
        return self.status()["versions"]

    def download_ct(self, case_id, path):
        with self.http.get(f"{self.url}/cases/{case_id}/ct", stream=True,
                           timeout=self.timeout) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        return path

    def open_case(self, case_id, activate=True, t=None, user=""):
        return self._post(f"/cases/{case_id}/open", {"activate": activate, "t": t, "user": user})

    def note(self, case_id, kind, t=None, user="", **fields):
        path = "/note" if case_id is None else f"/cases/{case_id}/note"
        return self._post(path, dict(fields, kind=kind, t=t, user=user))

    def answer(self, case_id, verb, seed=None, level=None, voxels=None, value=None,
               question=None, t=None, user="", have=None, note=None):
        body = {"verb": verb, "seed": seed, "level": level, "value": value,
                "question": question, "t": t, "user": user, "have": have, "note": note}
        if voxels is not None:
            body["voxels_b64"] = base64.b64encode(codec.pack_voxels(voxels)).decode("ascii")
        return self._post(f"/cases/{case_id}/answer", body)

    def undo(self, case_id, event_id, t=None, user="", have=None):
        return self._post(f"/cases/{case_id}/undo",
                          {"event_id": event_id, "t": t, "user": user, "have": have})

    def close_case(self, case_id, complete=False, t=None, user=""):
        return self._post(f"/cases/{case_id}/close",
                          {"complete": complete, "t": t, "user": user})

    def labels(self, case_id):
        out = _unwire(self._get(f"/cases/{case_id}/labels"))
        for key in ("positive", "negative"):
            out[key] = codec.unpack_voxels(out[key])
        return out

    def events(self, case_id):
        return self._get(f"/cases/{case_id}/events")

    def rank(self, current=None):
        return self._get("/rank", current=current)

    def next_case(self, current=None, exclude=()):
        return self._get("/next", current=current, exclude=",".join(exclude))["case_id"]

    def metrics(self):
        return self._get("/metrics")
