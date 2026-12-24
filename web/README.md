# LNQ Studio in the browser

A browser-native review surface for LNQ, built on [SlicerLive](https://github.com/pieper/SlicerLive)'s
TypeScript/WebGPU renderer. No Slicer install, no CephFS mount — open a URL, review a case.

LNQ-specific code lives here; SlicerLive is consumed as a resource through the import map in
`deno.json`. Changes that are generically useful go upstream instead — see `upstream/`.

## Run it

    deno run -A --config web/deno.json web/serve.ts          # http://localhost:8788

The dev server bundles the TypeScript on request (a browser refresh is the whole edit loop)
and mounts the payload tree at `/payloads`. Needs WebGPU with `float32-filterable`:
desktop Chrome/Edge 113+ or Safari 18+.

## Pages

- **`lnq-worklist.html`** — the cohort table. Same columns and the same derived `Δ rescue`
  as the desktop `LNQReviewLib/cohort_list.py`, so both show identical numbers. Click a
  column to sort, a row to review.
- **`lnq-review.html?case=…&anatomy=…`** — 4-up review: three MPR views plus a 3D volume
  render, a log-scaled probability threshold with the five LNQReview presets, CT
  window/level presets, and per-layer visibility. Ground truth is green, prediction amber,
  agreement red.

## Why per-anatomy crops

A whole `ct_lymph_nodes` CT is 512×512×~660 int16 — 168 MB gzipped, and SlicerLive's NRRD
reader inflates everything to Float32, so one case would cost ~700 MB in the tab before its
276 MB probability map. `examples/spine` solves its version of this by resampling the whole
volume to 1.5 mm and 4 mm grids, but that is wrong for LNQ: lymph-node short-axis is the
clinical readout and nodes are routinely sub-centimetre, so losing in-plane resolution loses
the measurement.

`worker/lnq_publish.py` instead emits one payload per (case, anatomy), cropped to that
anatomy's labels plus a margin, at **native resolution**. Measured over all 90 IDC cases:
mean **12.0 MB**, range 0.9–50.1 MB — roughly 1% of the full volume, with no resolution loss.

    python3 web/worker/lnq_publish.py --anatomy mediastinal-v1     # resumable
    python3 web/worker/build_cases.py                              # -> cases.json

Crops cover **GT ∪ prediction**, so a missed node (ground truth present, prediction absent)
stays visible — false negatives are the point of review.

## Verification

Geometry is the likeliest source of silent wrongness here (RAS/LPS, IJK ordering), so it is
checked numerically against independent implementations rather than by eye.

    # 1. reader vs publisher, crop vs source, and all volumes on one grid
    deno run -A --no-check --config web/deno.json \
        web/test/geometry-parity.ts ~/lnq-data/web-payloads/MED_LYMPH_001/mediastinal-v1

    # 2. threshold maths vs the shipping Slicer module (needs Slicer + MCP on :2027)
    python3 web/test/make-threshold-oracle.py > /tmp/oracle.json
    deno run -A --no-check --config web/deno.json web/test/threshold-parity.ts /tmp/oracle.json

    # 3. do the pages load and render? (needs a Chrome with --remote-debugging-port=9222)
    deno run -A --no-check --config web/deno.json \
        web/test/smoke.ts http://localhost:8788/lnq-worklist.html --shot /tmp/w.png

Results as of 2026-09-12: geometry **90/90 payloads pass**; the TS reader and the Python
publisher agree on `ijkToRAS` to `0.0`, crop-vs-source to `5.7e-14` mm, and desktop Slicer
reports an identical centroid RAS and voxel count (`0.0` mm delta). Threshold parity:
**1057 checks, 0 failures**, including a full 0–1000 round-trip.

This caught one real bug during development: the first `crop()` passed `[z,y,x]` bounds to
SimpleITK, which indexes `[x,y,z]`, silently clipping x to 40 instead of 169. Both are
plausible-looking sizes; only the numeric check made it obvious.

## Status

| Piece | State |
|---|---|
| Payload pipeline, worklist, review viewer | working, verified |
| Blob fetch over `https`/`swift` | implemented in `chronicle_client.resolve_blob` (digest-verified, atomic rename) |
| Serving payloads to other people | **not done** — needs the auth decision |
| Review notes → Chronicle | **not done** — notes are `localStorage` only, same reason |

Notes and the hosting story are deliberately parked: sharing LNQ work product needs
controlled read/write, and the identity provider (MGB / Google / custom) is still open.
The bucket route is *available* — MED250016 owns its Swift containers with a 10 TB quota,
so the earlier "403 on the `slicerlive` container" risk does not apply to a container of our
own — but a world-readable bucket is the wrong default for work product, so nothing has been
published. Once auth lands, the intended shape is `/studio/*` and `/blobs/<sha256>` served
same-origin from `lnq-chronicle.isomics.dev` behind the same login, which also removes CORS
entirely.

## LNQ Annotate (prototype, 2026-11-23)

Residual-guided correction of the four LNQ models' segmentations, producing per-anatomy training
labels. The NIH masks are ignored. Plan: `~/.claude/plans/i-want-to-update-twinkly-locket.md`.

    # 1. payloads (once per case; resumable). Python is the only quantizer.
    ~/lnq-data/qc-venv/bin/python web/worker/annotate_payloads.py --all
    # 2. dev server: /couch/* is pinned to the DEV database (production `lnq` is refused)
    deno run -A --config web/deno.json web/serve.ts --port 8791 --db lnq-dev
    # 3. open http://localhost:8791/lnq-annotate-worklist.html

**Payload** (`~/lnq-data/web-payloads/ct_lymph_nodes/v1/<case>/`, ~1-25 MB per case; the CT is
served from the original NRRD):
- `q-<model>.nrrd`: uint16 log10 codes over [1e-8, 1], 0.028 % steps, stored for p ≥ 1e-6.
- `seg0.nrrd`: one bit per anatomy, from each model's p ≥ 0.5 output.
- `meta.json`: auto points, contested overlaps, and per-anatomy >50 mL size flags (the worklist
  shows these only until a saved review replaces them).

**Saved per anatomy** (Chronicle, deterministic `annotation:lnqweb.<proj8>.<case>.vNNN`):
- a binary `.seg.nrrd` with the CT header lines copied verbatim and Slicer segment metadata with
  the SNOMED code;
- a `.mrk.json` of node points (add / adjust / fp / reassign, with model, code and p);
- the hard-negative `rejected` mask (removed false positives). Every save writes the whole mask,
  so the newest save is authoritative on reload;
- `large_outputs`: the flag size and, per component at or above it, the decision: `kept`,
  `removed` or `unreviewed`;
- the timestamped `events.jsonl` (every click, slider settle, commit and view change).

**Status:** complete gives approved; otherwise in_progress.

**Large outputs:** a component at least the flag size (slider, 50 mL by default, remembered per
browser) is listed as a possible false positive until the annotator decides it:
- **keep** (`k` in the node editor) marks it a true positive;
- **remove** marks it a false positive;
- **restore** puts back a node removed earlier (in any session) and counts as keep.

Some large outputs are real; MED_LYMPH_087's 4 L abdominopelvic conglomerate is one. Marking an
anatomy complete with undecided large outputs asks first. Node selection and the extent threshold
have no ROI box and no voxel cap, so the whole connected region is used however big it is.

**Production, behind Google sign-in** (built 2026-11-23, not deployed yet). The runbook is
`SlicerLNQ-Chronicler/docs/lnq-annotate-deploy.md`.
- Caddy serves `/annotate/` (db `lnq`) and `/annotate-dev/` (db `lnq-dev`) from one static
  build: `deno run -A --config web/deno.json web/build-annotate.ts [--prod-config FILE]`.
  Every app URL is relative (`config.json`, `couch/`, `payloads/`, `data/`).
- Every request passes lnq-auth (`SlicerLNQ-Chronicler/ops/lnq-auth/`), so CouchDB sees the
  signed-in user.
- Who saves comes from `/auth/me`, never from `config.json`. The dev server answers `/auth/me`
  for its fixed dev user.
- A viewer gets a view-only app.
- An expired session shows a sign-in prompt instead of failing (`annotate/auth.ts`). After the
  popup sign-in the same request is retried, so an interrupted save completes.
- A Blob is written in one `multipart/related` request with its bytes, because signed-in
  annotators may only create documents.
- The browser keeps only the current and next case's CT in its cache.

**Bits:** 0 axillary · 1 mediastinal · 2 abdominopelvic · 3 inguinal · 4 selected · 5 preview ·
6 rejected · 7 added by the annotator (display only).

**Checks:**

    deno test -A --no-check web/test/annotate/                       # quantizer parity with Python
    deno run -A --no-check --config web/deno.json web/test/grow-parity.ts MED_LYMPH_001 MED_LYMPH_047
    deno run -A --no-check web/test/big-node-bench.ts MED_LYMPH_087    # uncapped flood vs dense BFS on a 4 L node
    # saving tests: give the dev server a LOCAL CouchDB (COUCH_URL in the conf) so lnq-dev stays clean
    deno run -A --config web/deno.json web/serve.ts --port 8792 --db lnq-dev --chronicle-conf LOCAL.conf
    deno run -A --no-check web/test/annotate-workflow.ts http://localhost:8792 --case MED_LYMPH_047 --save
    deno run -A --no-check web/test/annotate-large.ts http://localhost:8792 --case MED_LYMPH_087   # no save
    deno run -A --no-check web/test/annotate-large-persist.ts http://localhost:8792 --case MED_LYMPH_001
    # paint mode / Esc, marching ants, fill/outline, double-click maximize, shift+move jump (slices + 3D), rulers
    deno run -A --no-check web/test/annotate-tools.ts http://localhost:8792 --save
    # sign-in end to end, on the local production-shaped stack (ops/lnq-auth/e2e/local_stack.py)
    deno run -A --no-check web/test/annotate-auth-e2e.ts http://localhost:8443 --couch-conf LOCAL.conf
    # --save tests write to whatever db the server uses: never point them at a case someone is reviewing
    ~/lnq-data/qc-venv/bin/python web/test/check-saved.py --db lnq-dev   # SimpleITK: CT grid, binary, counts, sha

Results as of 2026-11-23: the above pass. On MED_LYMPH_087's 4 L node (5.15 M voxels) the
selection matches a dense BFS exactly, and a re-threshold takes ~0.2-0.45 s.

Results as of 2026-11-22:
- grow parity: 108/108 identical voxel sets (TypeScript vs SimpleITK).
- save → reload: bit-exact.
- saved segs: on the CT grid at 1e-6, binary, counts and sha256 match.
- MED_LYMPH_087 (512×512×718, 11 M residual voxels): loads in ~21 s from cache, JS heap ~350 MB.

**Not yet:**
- ROI cut-line fallback for the splitter.
- Production deploy (built and tested locally; waiting on the Google client, see the runbook). ORCID.
- Desktop-Slicer load check of the written `.seg.nrrd`/`.mrk.json`.
- Moving the generic pieces into SlicerLive (Phase C).

## LNQ Trainer page (experimental, work in progress)

`lnq-trainer.html` is the reader's side of [LNQ Trainer](../LNQTrainer/README.md): judge candidates
while a GPU server refits the model on each answer. It is not deployed anywhere; try it from the
dev server.

    # replay a recorded session (bundles from lnq_trainer_server export-replay, default ~/lnq-data/trainer-replays)
    deno run -A --config web/deno.json web/serve.ts --port 8791 --db lnq-dev --trainer DIR
    #   http://localhost:8791/lnq-trainer.html?replay=trainer/<bundle>/
    # live: proxy a running trainer server (usually an ssh tunnel); its token stays in the dev server
    deno run -A --config web/deno.json web/serve.ts --port 8791 --db lnq-dev \
        --trainer-api http://localhost:18765 --trainer-token "$LNQ_TRAINER_TOKEN"
    #   http://localhost:8791/lnq-trainer.html?server
    deno run -A --no-check web/test/trainer-replay.ts 'http://localhost:8791/lnq-trainer.html?replay=trainer/<bundle>/'
