"""HTTP layer: the Engine's methods as JSON endpoints.

Binary payloads (probability codes, voxel sets) travel base64-encoded inside JSON; they are
sparse and compressed, so this stays small. Every request needs the session token as a bearer
token. The server is meant to listen on localhost and be reached through an ssh tunnel.

One lock serialises the engine. Background training does not take it: the trainer works on
its own copy of the network, trains only when no request has arrived recently, and holds the
lock just for the instant it hands over new weights. Answering always comes first.
"""
from __future__ import annotations

import base64
import os
import re
import threading
import time

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from . import __version__, codec


def _b64(blob):
    return base64.b64encode(blob).decode("ascii")


def _wire(reply):
    """Make an engine reply JSON-safe."""
    out = {}
    for k, v in reply.items():
        if isinstance(v, (bytes, bytearray)):
            out[k + "_b64"] = _b64(v)
        elif isinstance(v, np.ndarray):
            out[k + "_b64"] = _b64(codec.pack_voxels(v))
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def create_app(engine, token, trainer=None, idle_s=0.5, chunk_steps=2, publish_every_s=300.0,
               prompter=None):
    """prompter: a callable returning a prompt tool (prompt.make), created on first use."""
    app = FastAPI(title="LNQ Trainer", version=__version__)
    lock = threading.Lock()
    state = {"last_request": time.monotonic(), "stop": False, "last_publish": time.monotonic(),
             "started": time.time()}

    def auth(request: Request):
        if request.headers.get("authorization") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="bad or missing token")
        state["last_request"] = time.monotonic()

    def known(case_id):
        if case_id not in engine.session.cases:
            raise HTTPException(status_code=404, detail=f"no case {case_id}")

    @app.get("/status", dependencies=[Depends(auth)])
    def status():
        with lock:
            out = engine.status()
        out.update(server=__version__, quant=codec.QUANT_ID, uptime_s=time.time() - state["started"],
                   trainer=trainer.stats() if trainer is not None else None)
        return out

    @app.get("/cases", dependencies=[Depends(auth)])
    def cases():
        with lock:
            ranked = {r["case_id"]: r for r in engine.rank(engine._current)}
            return [{"case_id": c, "role": v["role"], "patient": v["patient"],
                     "answers": engine.answers.get(c, 0), "complete": c in engine.complete,
                     "per_minute": ranked.get(c, {}).get("per_minute"),
                     "uncertain": ranked.get(c, {}).get("uncertain")}
                    for c, v in engine.session.cases.items()]

    @app.get("/cases/{case_id}/ct", dependencies=[Depends(auth)])
    def ct(case_id: str):
        known(case_id)
        path = engine.session.cases[case_id]["ct"]
        return FileResponse(path, filename=os.path.basename(path))

    # ----- for a browser: the action log is the data path -----
    #
    # The web reader is a follower of the log. It posts an action with reply="log", gets back
    # only where the log now ends, and reads the new entries and their blobs from here: the
    # same entries and blobs a replay of the session reads later.

    def _slim(reply):
        if engine.oplog is None:
            raise HTTPException(status_code=409, detail="this session keeps no action log")
        out = {k: reply.get(k) for k in ("event", "error", "rev", "complete", "case_id")
               if reply.get(k) is not None}
        if isinstance(out.get("event"), dict):
            out["event"] = out["event"]["id"]
        out["head"] = engine.oplog.seq
        return out

    @app.get("/oplog/session.json", dependencies=[Depends(auth)])
    def oplog_session():
        if engine.oplog is None:
            raise HTTPException(status_code=404, detail="no action log")
        return dict(engine.oplog.meta, head=engine.oplog.seq, live=True)

    @app.get("/oplog/entries", dependencies=[Depends(auth)])
    def oplog_entries(after: int = 0, limit: int = 500):
        if engine.oplog is None:
            raise HTTPException(status_code=404, detail="no action log")
        return engine.oplog.entries(after=after, limit=limit)

    @app.get("/oplog/blobs/{name}", dependencies=[Depends(auth)])
    def oplog_blob(name: str):
        if engine.oplog is None or not re.fullmatch(r"sha256-[0-9a-f]{64}", name):
            raise HTTPException(status_code=404, detail="no such blob")
        path = os.path.join(engine.oplog.root, "blobs", name)
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="no such blob")
        return FileResponse(path, media_type="application/octet-stream",
                            headers={"cache-control": "public, max-age=31536000, immutable"})

    @app.get("/cases/{case_id}/ct.nrrd", dependencies=[Depends(auth)])
    def ct_nrrd(case_id: str):
        """The CT as int16 NRRD, which is what the browser viewer reads. Converted once."""
        known(case_id)
        from . import replay

        path = os.path.join(engine.session.root, "web", "ct", f"{case_id}.nrrd")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            replay.write_ct(engine.session.cases[case_id]["ct"], path + ".tmp.nrrd")
            os.replace(path + ".tmp.nrrd", path)
        return FileResponse(path, media_type="application/octet-stream",
                            headers={"cache-control": "private, max-age=86400"})

    @app.post("/cases/{case_id}/preview", dependencies=[Depends(auth)])
    def preview(case_id: str, body: dict):
        known(case_id)
        with lock:
            out = engine.preview(case_id, body["seed"], level=body.get("level"),
                                 snap=bool(body.get("snap")))
            if engine.oplog is not None:
                out["voxels"] = engine.oplog.voxels(out["voxels"])
                return out
        return _wire(out)

    # ----- outlining a node from a prompt (the start-up cases) -----

    tool = {"obj": None, "case": None, "prompts": 0}

    @app.post("/cases/{case_id}/prompt", dependencies=[Depends(auth)])
    def prompt(case_id: str, body: dict):
        """A box (kind="box", lo / hi as [x, y, z], on one slice) or a click (kind="click",
        at, positive) -> the outline so far, as a voxel-set blob. new=true starts a new
        object. Nothing is recorded as an answer until she keeps it."""
        known(case_id)
        if prompter is None or engine.oplog is None:
            raise HTTPException(status_code=404, detail="no prompt tool on this server")
        from . import volio

        with lock:
            if tool["obj"] is None:
                tool["obj"] = prompter()
            obj = tool["obj"]
            if tool["case"] != case_id:
                ct, _ = volio.read_volume(engine.session.cases[case_id]["ct"])
                obj.set_image(ct)
                tool["case"], tool["prompts"] = case_id, 0
            if body.get("new") or tool["prompts"] == 0:
                obj.new_object()
                tool["prompts"] = 0
            zyx = lambda p: (int(p[2]), int(p[1]), int(p[0]))      # noqa: E731
            if body.get("kind") == "box":
                lo, hi = zyx(body["lo"]), zyx(body["hi"])
                lo, hi = tuple(map(min, lo, hi)), tuple(map(max, lo, hi))
                if sum(a == b for a, b in zip(lo, hi)) < 1:
                    raise HTTPException(status_code=400, detail="a box lies on one slice")
                mask = obj.box(lo, hi)
            else:
                mask = obj.click(zyx(body["at"]), bool(body.get("positive", True)))
            tool["prompts"] += 1
            voxels = np.flatnonzero(mask.reshape(-1))
            spacing = engine._get(case_id).spacing
            return {"voxels": engine.oplog.voxels(voxels), "count": int(voxels.size),
                    "ml": float(voxels.size) * float(np.prod(spacing)) / 1000.0,
                    "prompts": tool["prompts"],
                    "tool": dict(obj.tool, model=obj.model)}

    @app.get("/prompt", dependencies=[Depends(auth)])
    def prompt_info():
        return {"available": prompter is not None and engine.oplog is not None}

    @app.post("/cases/{case_id}/open", dependencies=[Depends(auth)])
    def open_case(case_id: str, body: dict = None):
        known(case_id)
        with lock:
            body = body or {}
            reply = engine.open_case(case_id, activate=body.get("activate", True),
                                     t=body.get("t"), user=body.get("user", ""))
            return _slim(reply) if body.get("reply") == "log" else _wire(reply)

    @app.post("/note", dependencies=[Depends(auth)])
    def session_note(body: dict):
        body = dict(body)
        kind = body.pop("kind", "note")
        with lock:
            return engine.note(None, kind, t=body.pop("t", None), user=body.pop("user", ""),
                               **body)

    @app.post("/cases/{case_id}/note", dependencies=[Depends(auth)])
    def note(case_id: str, body: dict):
        """Client-side actions for the record: view changes, a slider settling, a skip."""
        known(case_id)
        body = dict(body)
        kind = body.pop("kind", "note")
        with lock:
            return engine.note(case_id, kind, t=body.pop("t", None), user=body.pop("user", ""),
                               **body)

    @app.post("/cases/{case_id}/answer", dependencies=[Depends(auth)])
    def answer(case_id: str, body: dict):
        known(case_id)
        voxels = body.get("voxels_b64")
        if voxels is not None:
            voxels = codec.unpack_voxels(base64.b64decode(voxels))
        ref = body.get("voxels_ref")
        if ref is not None:
            # a set the server itself produced (a prompt outline, a preview): named, not resent
            if engine.oplog is None or not re.fullmatch(r"sha256-[0-9a-f]{64}", ref.get("hash", "")):
                raise HTTPException(status_code=400, detail="bad voxels_ref")
            try:
                voxels = engine.oplog.read_blob({"hash": ref["hash"], "dtype": "<u4", "delta": True})
            except FileNotFoundError:
                raise HTTPException(status_code=400, detail="unknown voxels_ref")
        try:
            with lock:
                reply = engine.answer(
                    case_id, body["verb"], seed=body.get("seed"), level=body.get("level"),
                    voxels=voxels, value=body.get("value"), question=body.get("question"),
                    t=body.get("t"), user=body.get("user", ""), have=body.get("have"),
                    note=body.get("note"))
                return _slim(reply) if body.get("reply") == "log" else _wire(reply)
        except (ValueError, KeyError) as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/cases/{case_id}/undo", dependencies=[Depends(auth)])
    def undo(case_id: str, body: dict):
        known(case_id)
        with lock:
            reply = engine.undo(case_id, body["event_id"], t=body.get("t"),
                                user=body.get("user", ""), have=body.get("have"))
            return _slim(reply) if body.get("reply") == "log" else _wire(reply)

    @app.post("/cases/{case_id}/close", dependencies=[Depends(auth)])
    def close_case(case_id: str, body: dict = None):
        known(case_id)
        body = body or {}
        with lock:
            reply = engine.close_case(case_id, complete=bool(body.get("complete")),
                                      t=body.get("t"), user=body.get("user", ""))
            return _slim(reply) if body.get("reply") == "log" else _wire(reply)

    @app.get("/cases/{case_id}/labels", dependencies=[Depends(auth)])
    def labels(case_id: str):
        known(case_id)
        with lock:
            return _wire(engine.labels(case_id))

    @app.get("/cases/{case_id}/events", dependencies=[Depends(auth)])
    def events(case_id: str):
        known(case_id)
        return engine.session.events(case_id)

    @app.get("/rank", dependencies=[Depends(auth)])
    def rank(current: str = None):
        with lock:
            return engine.rank(current)

    @app.get("/next", dependencies=[Depends(auth)])
    def next_case(current: str = None, exclude: str = ""):
        with lock:
            return {"case_id": engine.next_case(current, [c for c in exclude.split(",") if c])}

    @app.get("/metrics", dependencies=[Depends(auth)])
    def metrics():
        return engine.session.metrics()

    # ----- background training: only when she is not waiting on us -----

    def locked_publish(backbone):
        with lock:
            engine.publish(backbone)

    def refresh_ranking():
        """After new weights are swapped in, rank the shortlist again, one case per idle
        moment. The backbone pass happens outside the lock (into the cache), so an answer
        never waits for it."""
        if engine.cache.max_bytes <= 0:
            return
        with lock:
            backbone = engine.backbone
            todo = [c for c in engine.shortlist() if c not in engine.summaries]
        if not todo:
            return
        engine.warm(backbone, todo[:1])
        with lock:
            if engine.backbone is backbone and todo[0] not in engine.summaries:
                engine.summarise(todo[0])

    def train_loop():
        while not state["stop"]:
            if time.monotonic() - state["last_request"] < idle_s:
                time.sleep(0.05)
                continue
            refresh_ranking()
            loss = trainer.run_steps(chunk_steps)
            if loss is None:
                time.sleep(0.5)
            elif time.monotonic() - state["last_publish"] >= publish_every_s:
                state["last_publish"] = time.monotonic()
                trainer.try_publish(publish=locked_publish)

    if trainer is not None:
        @app.on_event("startup")
        def start_trainer():
            threading.Thread(target=train_loop, name="lnq-trainer", daemon=True).start()

        @app.on_event("shutdown")
        def stop_trainer():
            state["stop"] = True

    app.state.engine, app.state.lock = engine, lock
    return app
