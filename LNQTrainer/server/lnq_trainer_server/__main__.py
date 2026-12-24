"""Command line: lnq-trainer-server <command>.

    phantom       make a small synthetic session with a warm-start backbone (no GPU needed)
    import-labels record existing full segmentations as a reader's answers (start-up cases)
    init-session  make a session from nnU-Net style folders (imagesTr / labelsTr)
    serve         run the HTTP server for a session
    bench         run robot benchmark variants and write their learning curves
    export-replay write a session's action log, with its CTs, as a folder a browser plays back
    eval-sources  score candidate sources for the first cases (model, blob finder, nnInteractive)
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys

# Training and embedding alternate on one GPU; without this the allocator keeps large blocks
# reserved for one that the other then cannot use.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _backbone(spec, device, stages=1, fold=0):
    """'tiny:<weights.pt>' or 'nnunet:<model dir>'."""
    kind, _, where = spec.partition(":")
    if kind == "tiny":
        import torch

        from .backbone import TinyBackbone

        bb = TinyBackbone(device=device)
        if where:
            bb.load_state(torch.load(where, map_location=device))
        return bb
    if kind == "nnunet":
        from .backbone_nnunet import NNUNetBackbone

        return NNUNetBackbone(where, fold=fold, device=device, stages=stages)
    raise SystemExit(f"unknown backbone {spec!r}")


def cmd_phantom(a):
    import torch

    from . import phantom

    session = phantom.make_session(a.root, n_pool=a.pool, n_test=a.test, ext="nrrd")
    bb = phantom.pretrained_backbone(steps=a.steps)
    path = os.path.join(session.root, "backbone.pt")
    torch.save(bb.state(), path)
    print(f"session: {session.root}\nbackbone: tiny:{path}")


def cmd_init_session(a):
    import numpy as np

    from .session import Session

    ids = sorted(f[:-len("_0000.nrrd")] for f in os.listdir(a.images) if f.endswith("_0000.nrrd"))
    ids = [c for c in ids if os.path.exists(os.path.join(a.labels, c + ".nrrd"))]
    seen = set()
    for path in a.seen or []:
        with open(path) as f:
            seen |= {line.strip() for line in f if line.strip()}
    rng = np.random.default_rng(a.seed)
    eligible = [c for c in ids if c not in seen]
    test = set(rng.choice(eligible, size=min(a.test, len(eligible)), replace=False).tolist())
    session = Session(a.root, create=True, config={
        "task": a.task, "images": a.images, "labels": a.labels, "seed": a.seed,
        "seen_by_backbone": sorted(seen & set(ids))})
    pool = [c for c in ids if c not in test]
    if a.pool:
        pool = pool[:a.pool]
    for c in sorted(test) + pool:
        session.add_case(c, os.path.join(a.images, c + "_0000.nrrd"), patient=c,
                         role="test" if c in test else "pool",
                         gt=os.path.join(a.labels, c + ".nrrd"))
    print(f"session: {session.root}  pool {len(pool)}  test {len(test)}  "
          f"(excluded from test, seen by backbone: {len(seen & set(ids))})")


def cmd_import_labels(a):
    from . import bootstrap
    from .session import Session

    done = bootstrap.import_folder(Session(a.session), a.labels, a.user,
                                   complete=not a.incomplete)
    print(f"imported {len(done)} cases, {sum(done.values())} nodes")


def cmd_serve(a):
    import uvicorn

    from .api import create_app
    from .backbone import EmbedCache
    from .engine import Engine, EngineConfig
    from .session import Session
    from .trainer import Trainer, TrainerConfig

    session = Session(a.session)
    backbone = _backbone(a.backbone, a.device, a.stages, a.fold)
    saved = session.load_backbone()
    if saved is not None:               # continue from the weights this session last published
        backbone.load_state(saved[1])
        backbone.version = saved[0]
        print(f"continuing from published backbone version {saved[0]}", flush=True)
    engine = Engine(session, backbone, EngineConfig(), cache=EmbedCache(int(a.cache_gb * 2**30)))
    n = engine.resume()
    if n:
        print(f"{n} cases already have answers; the live head is refit to them", flush=True)
    token = a.token or os.environ.get("LNQ_TRAINER_TOKEN") or secrets.token_urlsafe(24)
    trainer = Trainer(engine, TrainerConfig()) if a.train else None
    if a.prepare:
        engine.prepare_pool(progress=lambda i, n, c: print(f"  pool {i}/{n} {c}", flush=True))
    print(f"LNQ Trainer server on http://{a.host}:{a.port}\ntoken: {token}", flush=True)
    from . import prompt

    make = (lambda: prompt.make(a.prompter, a.device)) if a.prompter not in ("", "none") else None
    uvicorn.run(create_app(engine, token, trainer, prompter=make), host=a.host, port=a.port,
                log_level="warning")


def cmd_bench(a):
    from . import bench
    from .backbone import EmbedCache
    from .session import Session

    with open(a.config) as f:
        spec = json.load(f)
    backbone = _backbone(a.backbone, a.device, a.stages, a.fold)
    bench.run(spec, Session(a.session), backbone, a.out,
              cache=EmbedCache(int(a.cache_gb * 2**30)), only=a.only,
              log=lambda m: print(m, flush=True))


def cmd_export_replay(a):
    from . import replay
    from .session import Session

    meta = replay.export(Session(a.session), a.out,
                         cases=[c for c in a.cases.split(",") if c] or None,
                         max_cases=a.max_cases or None, truth=a.truth)
    print(f"{meta['entries']} entries, {len(meta['order'])} cases -> {a.out}")


def cmd_eval_sources(a):
    from . import sources
    from .session import Session

    session = Session(a.session)
    backbone = _backbone(a.backbone, a.device, a.stages, a.fold) if a.backbone else None
    from . import prompt

    clicker = prompt.Clicker(a.device) if a.click else None
    result = sources.run(session, session.case_ids(a.role)[:a.cases], backbone=backbone,
                         device=a.device, use_finder=not a.no_finder, clicker=clicker,
                         max_nodes=a.max_nodes or None, log=lambda m: print(m, flush=True))
    sources.write(result, a.out)
    for name, entry in result["summary"].items():
        extra = ""
        if "candidates_per_case" in entry:
            extra = (f"  candidates/case {entry['candidates_per_case']:.0f} "
                     f"(on a node {entry['of_which_on_a_node']:.1f})")
        if "seconds_per_click" in entry:
            extra += f"  {entry['seconds_per_click']:.2f} s/click"
        print(f"{name}:{extra}")
        for r in entry["by_size"]:
            if r["nodes"]:
                click = f" click {r['clicks']}" if r["clicks"] else ""
                print(f"  {r['size']:>15}{click}: {r['nodes']:4d} nodes  median Dice "
                      f"{r['median_dice']:.2f}  >=0.5: {r['reach_0.5']:.0%}  "
                      f">=0.7: {r['reach_0.7']:.0%}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lnq-trainer-server", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("phantom")
    s.add_argument("--root", required=True)
    s.add_argument("--pool", type=int, default=8)
    s.add_argument("--test", type=int, default=4)
    s.add_argument("--steps", type=int, default=250)
    s.set_defaults(fn=cmd_phantom)

    s = sub.add_parser("init-session")
    s.add_argument("--root", required=True)
    s.add_argument("--images", required=True, help="folder of <case>_0000.nrrd")
    s.add_argument("--labels", required=True, help="folder of <case>.nrrd (full ground truth)")
    s.add_argument("--test", type=int, default=30, help="cases held out for scoring")
    s.add_argument("--pool", type=int, default=0, help="limit the pool (0 = all)")
    s.add_argument("--seen", action="append",
                   help="file of case ids the backbone was trained on; kept out of the test set")
    s.add_argument("--task", default="mediastinal")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_init_session)

    s = sub.add_parser("import-labels", help="record existing full segmentations as answers")
    s.add_argument("--session", required=True)
    s.add_argument("--labels", required=True, help="folder of <case>.nrrd or .nii.gz")
    s.add_argument("--user", required=True, help="who made these segmentations")
    s.add_argument("--incomplete", action="store_true",
                   help="the segmentations do not mark every node: do not certify the cases")
    s.set_defaults(fn=cmd_import_labels)

    s = sub.add_parser("export-replay", help="a session's action log as a folder to play back")
    s.add_argument("--session", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--cases", default="", help="comma-separated; default: every case opened")
    s.add_argument("--max-cases", type=int, default=0, help="only the first N cases opened")
    s.add_argument("--truth", action="store_true",
                   help="include the ground-truth nodes as a layer (robot sessions)")
    s.set_defaults(fn=cmd_export_replay)

    s = sub.add_parser("eval-sources", help="score candidate sources against the ground truth")
    s.add_argument("--session", required=True)
    s.add_argument("--out", required=True, help="result JSON")
    s.add_argument("--backbone", default="", help="tiny:<weights.pt> | nnunet:<model dir>; "
                   "empty: do not score the model's own output")
    s.add_argument("--fold", type=int, default=0)
    s.add_argument("--stages", type=int, default=1)
    s.add_argument("--device", default="cuda")
    s.add_argument("--role", default="test", help="which cases: test | pool")
    s.add_argument("--cases", type=int, default=10)
    s.add_argument("--no-finder", action="store_true")
    s.add_argument("--click", action="store_true",
                   help="also score nnInteractive (needs the package and its weights)")
    s.add_argument("--max-nodes", type=int, default=0, help="per case, for the click source")
    s.set_defaults(fn=cmd_eval_sources)

    def common(s):
        s.add_argument("--session", required=True)
        s.add_argument("--backbone", required=True, help="tiny:<weights.pt> | nnunet:<model dir>")
        s.add_argument("--fold", type=int, default=0)
        s.add_argument("--stages", type=int, default=1, help="decoder stages used as features")
        s.add_argument("--device", default="cuda")
        s.add_argument("--cache-gb", type=float, default=0.0,
                       help="CPU memory for cached embeddings")

    s = sub.add_parser("serve")
    common(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=18765)
    s.add_argument("--token", help="default: $LNQ_TRAINER_TOKEN, else generated and printed")
    s.add_argument("--train", action="store_true", help="fine-tune the backbone in the background")
    s.add_argument("--prepare", action="store_true", help="rank the pool before serving")
    s.add_argument("--prompter", default="none",
                   help="prompt tool for outlining start-up nodes: none | nninteractive | ellipsoid")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("bench")
    common(s)
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--only", nargs="*", help="run only these variants")
    s.set_defaults(fn=cmd_bench)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
