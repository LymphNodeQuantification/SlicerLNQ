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

## LNQ Annotate (v2: the per-model review, 2026-12-24)

A guided review of the four LNQ models' outputs, producing per-anatomy training labels. The NIH
masks are ignored. Plan: `~/.claude/plans/i-want-to-update-twinkly-locket.md`; user guide and
2-page cheat sheet: `web/help/`.

    # 1. payloads (once per case; resumable). Python is the only quantizer.
    ~/lnq-data/qc-venv/bin/python web/worker/annotate_payloads.py --all
    #    then the CT as slabs (any Python with numpy; re-run after step 1 rewrites a meta.json)
    PythonSlicer web/worker/ct_slabs.py --data ~/lnq-data/idc/ct_lymph_nodes --out ~/lnq-data/web-payloads/ct_lymph_nodes/v1
    # 2. dev server: /couch/* is pinned to the DEV database (production `lnq` is refused)
    deno run -A --config web/deno.json web/serve.ts --port 8791 --db lnq-dev
    # 3. open http://localhost:8791/lnq-annotate-worklist.html

**The flow per case** (`web/lnq-annotate-browser.ts`, model of a decision in `annotate/review.ts`):
1. **CT**: the scan alone, no overlays; the 3D view shows the bones.
2. **A tab per model**: the model's own threshold (default p ≥ 0.5). Its **clusters** are the
   26-connected components of that model's probability above it, over undecided voxels
   (`CaseState.clustersAt`), largest first, down to a floor (0.065 mL, a 5 mm sphere). Unset
   clusters are outlined in the slices and translucent in 3D while the threshold is dragged.
   Open one (`n`, the list, a click in a view or in 3D): its local threshold and paint / erase
   (disc or sphere) set its extent; **Accept** (`⏎`), **Reject** as a false positive (`r`), or
   accept as another class (`1`-`4`).
3. **Finish**: an anatomy is complete when none of its clusters is unset.

Nothing is in a label until it is accepted. A decision freezes the cluster's voxels; decided
voxels are left out of every model's clusters, so a threshold change re-forms only unset ones
and each voxel is in at most one class.

**Payload** (`~/lnq-data/web-payloads/ct_lymph_nodes/v1/<case>/`, ~1-25 MB per case; the CT is
served from the original NRRD):
- `q-<model>.nrrd`: uint16 log10 codes over [1e-8, 1], 0.028 % steps, stored for p ≥ 1e-6.
- `seg0.nrrd`: each model's p ≥ 0.5 output; v2 uses it only for the worklist's mL column.
- `meta.json`: grid, CT header, per-model boxes and counts.

**Saved per anatomy** (Chronicle, deterministic `annotation:lnqweb.<proj8>.<case>.vNNN`):
- `seg_ref`: a binary `.seg.nrrd` of the accepted voxels, CT header lines copied verbatim, Slicer
  segment metadata with the SNOMED code;
- `markups_ref`: a `.mrk.json` with one point per decided cluster of that anatomy's tab;
- `rejected_ref`: the hard-negative mask (rejected clusters), the whole case's;
- `review_ref`: every decision of the case as JSON (each cluster's voxels as runs, the thresholds,
  the floor). Every save writes it into each anatomy it saves, so the newest is authoritative.
  Since 2026-12-26 each decision also has `confidence` (1 low .. 5 high, or null), `time_s`
  (active seconds since the previous decision; pauses of a minute or more don't count), `open_s`
  (while it was open in the editor), `history` (the decisions it replaced, with their author,
  confidence and time) and `checks` (who agreed with it). Older saves load with none of these;
- `review`: `{schema: 2, threshold, floor_ml, accepted, rejected, reassigned_in/out, unset, hidden_small,
  case}`; `case` sums the whole case's decisions for the worklist (by confidence, time, authors,
  agreed, overridden);
- the timestamped `events.jsonl` and the rulers.

**Status:** complete gives approved; otherwise in_progress. Saves of the earlier tool (no
`review.schema === 2`) are not loaded; the worklist marks them "earlier save ignored".

**Production, behind sign-in.** The runbook is `SlicerLNQ-Chronicler/docs/lnq-annotate-deploy.md`.
- Caddy serves `/annotate/` (db `lnq`) and `/annotate-dev/` (db `lnq-dev`) from one static
  build: `deno run -A --config web/deno.json web/build-annotate.ts [--prod-config FILE]`.
  Every app URL is relative (`config.json`, `couch/`, `payloads/`, `data/`).
- Every request passes lnq-auth (`SlicerLNQ-Chronicler/ops/lnq-auth/`), so CouchDB sees the
  signed-in user; who saves comes from `/auth/me`, never from `config.json`. A viewer gets a
  view-only app; an expired session shows a sign-in prompt and an interrupted save completes.
- A Blob is written in one `multipart/related` request with its bytes, because signed-in
  annotators may only create documents.
- The browser keeps only the current and next case's prepared CT in its cache.

**The CT as slabs (2026-12-26).** `web/worker/ct_slabs.py` stores each CT as 16-slice slabs, each
its own gzip member (`ct-slabs.bin` in the case's payload folder, the index in `meta.json` under
`ct.slabs`). Inside a slab, losslessly: the difference from the slice below, the JPEG-LS MED
predictor within the slice, zigzag, low bytes then high bytes, gzip. The 90 NIH CTs: 15.2 GB of
gzip NRRD -> 9.0 GB. Not a standard format, for speed; the NRRDs stay the source.
- **Opening a case** fetches the slabs by HTTP range requests, two at a time, from the middle slice
  outwards (`annotate/prep-client.ts`), decodes them in workers (`annotate/ctslab.ts`) and shows
  each as it arrives (slices not in yet are black, with a yellow "CT arriving" note). The complete
  CT goes into the browser's cache, under the same key as before: the half floats are identical.
- **The next case** is read straight through (one request) into the cache, as before.
- **Fallbacks:** a server that ignores range requests gets the whole slab file; a payload without
  slabs uses the CT NRRD.

**The steps, the mosaic, the next case (2026-12-27).**
- The side panel numbers the six steps of a case (1: CT, 2–5 the models, 6: Finish) with **Next**
  under them (at 6 it is Save & next case); Decisions sits beside Next and is not a step. The
  editor opens under the list, in a space kept for it, so the list never moves; Rulers and Display
  start folded.
- **Mosaic** (Ax / Sag / Cor beside the GLOBAL threshold, and on the Decisions tab): one tile per
  listed finding, in the list's order, each on its finding's peak, all at one field of view. The
  tiles share one view (a second `SliceRenderer` whose pan and zoom are relative to each tile's
  peak, plus a slice offset), so scrolling, zooming or panning any tile moves them all. It stays
  while the global threshold is dragged; the tiles keep their places until the pointer is up.
- Left-drag scrolls by distance, 0.3 mm of tissue per pixel, in the views and the tiles.
- Opening a case runs the config, sign-in, meta, GPU start and the saved-work lookups in parallel,
  uploads only the labels a restore set, and fills the 3D bones after the first frame: a case
  prepared in the cache opens in about 1 s. The line under Save & next shows the next case's
  preparation; the save shows its progress (the anatomies are saved in parallel), and a save with
  nothing changed writes nothing.

**Findings that stay apart; saves that outlive the page (2026-12-27, second round).**
- **Basins** (`annotate/basins.ts`): a model's findings are no longer its connected components, which
  merged as the threshold fell. A priority flood over the model's stored voxels (strongest first)
  starts a basin at each local maximum. A voxel joins its strongest neighbour's basin. Two basins that
  meet stay apart for good when each already has the floor's volume and its peak stands more than
  `SPLIT_H` = 0.5 log10-odds above the meeting level; otherwise the smaller is absorbed. So the list
  only grows as the threshold falls, and a finding keeps its key (its basin's peak voxel) at every
  threshold.
  - Where two findings touch, one leaves its seam voxels out of CAND, so each is outlined on its own.
  - The editor's local threshold regrows a finding inside its basin.
  - A click below the threshold on a listed finding's rim opens that finding, its local threshold
    lowered to take the click in.
  - A decided finding's rim at a lower threshold is not proposed again.
  - The basins are built in a worker per model (`lnq-annotate-basins-browser.ts`) while the reader is
    on step 1; a model's step shows … until they arrive, and Mark complete and saving wait for them.
- **Measured** (`web/test/basin-eval.ts`, `basin-shots.py`, 4 cases × 4 models; 60-step sweep from
  0.99 to 1e-6): the connected components' count drops 2–18 times per model; the basins' never.
  - The splits separate nodes that touch through a thin bridge or a dip. At p = 0.5 on MED_LYMPH_025:
    21 / 14 / 24 / 10 components → 36 / 19 / 41 / 16 findings.
  - h = 1 merged packed axillary nodes that h = 0.5 keeps apart; h = 0.5 cuts a few small nodes in
    two (an extra click, not a wrong label). Nodes fused into one saturated blob stay one finding.
  - Build 0.03–1.1 s per model (7 s for MED_LYMPH_087's 11 M-voxel abdominopelvic model); a
    threshold change 2–70 ms (0.6 s on that model).
- **Keys 1–5** accept the open finding with that confidence and open the next (shift+1–5 only sets
  the confidence; reassigning is the editor's class buttons).
- **Saves** (`annotate/outbox.ts`): a save is built in full from the case state, written to IndexedDB,
  and only then uploaded.
  - **Save & next:** the page leaves at once, and the next case's page sends the save while it opens
    (the line under the buttons says "saved ✓").
  - **Order and duplicates:** jobs go one at a time, oldest first, under a Web Lock. Each anatomy
    records its version once written, so a retry never writes it twice.
  - **Failures:** a failed job stays pending with a red alert and Retry. It is retried each time a
    case or the worklist opens; a case with an unsent save sends it first, or opens from the
    browser's copy.
  - **Local copy:** each case's newest finished job stays in the browser.
- **Drags:** a drag in a view ends at a move with no button down, a lost pointer capture, the window
  losing focus, or a press anywhere else (it used to stick when the mouse-up was lost).
- The findings list is about 10 rows tall at least, grows to about 20, then scrolls.

**Bits:** 0 axillary · 1 mediastinal · 2 abdominopelvic · 3 inguinal (accepted) · 4 a decided
cluster held while it is edited · 5 the open cluster's extent · 6 rejected · 7 the current tab's
unset clusters (display only).

**Checks:**

    deno test -A --no-check web/test/annotate/                         # clusters, quantizer, prep, contour, CT slabs
    deno run -A --no-check web/test/ctslab-parity.ts                   # every slab file decodes to its NRRD, voxel for voxel
    deno run -A --no-check web/test/cluster-parity.ts                  # clustersAt vs SimpleITK, 3 cases x 4 models x 3 thresholds
    deno run -A --no-check --config web/deno.json web/test/grow-parity.ts MED_LYMPH_001 MED_LYMPH_047
    deno run -A --no-check web/test/big-node-bench.ts MED_LYMPH_087     # timings; the 4 L cluster vs a dense BFS
    # browser tests (headless Chrome on :9333). Saving tests: give the dev server a LOCAL CouchDB
    # (COUCH_URL in the conf) so lnq-dev stays clean
    deno run -A --config web/deno.json web/serve.ts --port 8792 --db lnq-dev --chronicle-conf LOCAL.conf
    deno run -A --no-check web/test/annotate-review.ts http://localhost:8792 --case MED_LYMPH_047 --save
    deno run -A --no-check web/test/annotate-tools.ts http://localhost:8792 --save   # Esc, ants, outline, maximize, jump, rulers
    deno run -A --no-check web/test/annotate-keys.ts http://localhost:8792    # ↑/↓ list, ←/→ threshold, space; the open finding follows the threshold (never saves)
    deno run -A --no-check web/test/annotate-mosaic.ts http://localhost:8792  # numbered steps, Next, the editor's place, the mosaic, drag scroll in mm (never saves)
    # the list only grows, its size, keys 1-5, stuck drags; --save: Save & next sent by the next page, a
    # failed save kept + the alert + the browser's copy + Retry (refuses unless the server's db IS --local-conf's)
    deno run -A --no-check web/test/annotate-saves.ts http://localhost:8792 --save --local-conf LOCAL.conf
    deno run -A --no-check web/test/basin-eval.ts MED_LYMPH_025 MED_LYMPH_087   # basins vs components: counts, drops, splits, timing
    # another group's claim, replaying MED_LYMPH_006 (never saves): the ⚠ flags, the shaded neighbour, Make it inguinal, undo
    deno run -A --no-check web/test/annotate-classes.ts http://localhost:8792
    # the CT arriving slab by slab: a dev server holding each range response 150 ms (and one ignoring ranges)
    deno run -A --config web/deno.json web/serve.ts --port 8797 --db lnq-dev --range-delay-ms 150
    deno run -A --no-check web/test/annotate-slabs.ts http://localhost:8797
    deno run -A --config web/deno.json web/serve.ts --port 8798 --db lnq-dev --no-ranges yes
    deno run -A --no-check web/test/annotate-slabs.ts http://localhost:8798 --case MED_LYMPH_047 --no-ranges
    # confidence, timing, the Decisions tab, checking: two dev servers on the SAME local CouchDB, A's
    # dev user the reader, B's another user (config "user"), and a case with no reader saves yet
    deno run -A --no-check web/test/annotate-check.ts http://localhost:8793 http://localhost:8794 --case MED_LYMPH_021
    # sign-in end to end, on the local production-shaped stack (ops/lnq-auth/e2e/local_stack.py)
    deno run -A --no-check web/test/annotate-auth-e2e.ts http://localhost:8443 --couch-conf LOCAL.conf
    # --save tests write to whatever db the server uses: never point them at a case someone is reviewing

Results as of 2026-12-24: all of the above pass. `clustersAt` matches SimpleITK on 395
components; on MED_LYMPH_087 a whole-scan labelling takes at most 174 ms (abdominopelvic at
p ≥ 1e-6, 11 M voxels), and its 4 L cluster equals a dense BFS exactly.

**Another group's claim on a node (2026-12-28).** Each step draws only its own group, so a node
whose other part was decided in an earlier step looked unfinished (Steve's MED_LYMPH_006: the
axillary model fires on an inguinal node in the groin, and step 2 accepted that part as axillary).
`Review.touching(voxels, bit, m)` lists the decided clusters next to a finding that another group
holds (accepted as another anatomy, or rejected from another model's list); `Review.rivals(c)` lists
the other models at least as sure as the cluster's class model over its voxels (and at p ≥ 0.5).
- List rows: **⚠ inguinal** (a rival model) and **⚠ touches axillary** (a held neighbour).
- The editor says the same. A rival's class button gets a dashed outline. The held neighbour is shaded
  in its group's colour (red: rejected) in the views, with **Make it inguinal**: that whole decided cluster
  becomes the open finding's group (`rv.decide` with `lift`, one undo step: esc, then u). An open decided
  finding is closed and reopened around it.
- Note: a finding whose basin peak voxel is already decided is not listed again at all, so when
  another group holds a whole node, the rival flag in the earlier step is the only hint.

**Anatomy flags (2026-12-28).** `annotate/anatomy.ts` reads a per-case whole-body segmentation, when
the case has one: `anatomy.json` (tool, version, label names and categories, region names, grid factor),
`anat-total.nrrd` (TotalSegmentator 2.18.0 `total`, uint8 on the CT's grid; it infers at 1.5 mm) and
`anat-regions.nrrd` (coarse, ~4 mm: 1 axillary, 2 mediastinal, 3 abdominopelvic, 4 inguinal, by rules).
They come from SlicerLNQ-Chronicler `bin/segmentator.sh` (a Js2 GPU instance) and `ops/segmentator/ts_runner.py`,
which writes them into the served payload folder a case at a time, plus `anatomy-index.json` (the worklist's
**anatomy ✓**). The page loads them after the case opens (never holding it up; 404 = "not available yet").
- **Region**: ≥ 50 % of a finding in another group's region. An axillary finding in the inguinal region or the
  reverse is a **flag** (⚠; the editor marks that group's button). Any other region is a **note** (ⓘ, grey,
  no button): the abdominopelvic / inguinal line is the inguinal ligament, which CT does not show, and the
  findings flagged there in the first 46 cases sit beside the vein TotalSegmentator still calls iliac.
- **Overlap** (always a note): ≥ 30 % of a finding inside a bone, vessel, the heart, a muscle, a lung, the
  airway, the spinal cord, the breast or pleural/pericardial fluid (the last three, and the pectoralis,
  serratus and latissimus, come from the free TS tasks `abdominal_muscles`, `breasts` and
  `pleural_pericard_effusion`, merged into `anat-total.nrrd` at ids 120 and up where `total` has nothing), counting only voxels whose six neighbours share the label (the 1.5 mm rim is
  uncertain); that structure is outlined, dotted cyan. Bowel and solid organs are not flagged:
  TotalSegmentator has no node label, and on Steve's first reads every such "overlap" (small bowel, duodenum,
  pancreas) was a node it had taken in (2026-12-28: 66 of 81 overlaps in 46 cases were bowel or organs).
- The segmentation is a help, not the truth (Steve, 2026-12-28). A rule that moved everything inside the bony
  pelvis out of the inguinal region was tried and changed no flag in 1,369 findings, so the regions are still
  rules v1.
- Display → **anatomy** (+ opacity) draws the labels in the slice views (one image per slice in the slice plane,
  colours by category, `anatomyColors`); the probe names the structure and region under the mouse either way.
- Each decision keeps the flags it was shown (`flags`: `rival:`, `touches:`, `region:`, `in:`); the
  anatomy source is in each save's review summary. `web/test/anatomy-report.ts` counts the flags over every case
  that has anatomy.

    deno run -A --no-check web/test/annotate-anatomy.ts http://localhost:8792 --case MED_LYMPH_007 --none MED_LYMPH_090
    deno run -A --no-check web/test/anatomy-report.ts [--p 0.5] [--json OUT]

**Reader studies (2026-12-25).** `config.readers[user] = {label, projects}` gives a reader projects
of their own. A signed-in user listed there saves into those projects instead of the main round's,
so a second reader's chains never mix with the main annotator's.
- **Header:** it shows which study the page saves into.
- **Main round:** `?round=main` shows it, view only.
- **First use:** Steve's non-expert reads of the 90 NIH cases. The projects come from
  `SlicerLNQ-Chronicler bin/setup-annotate-projects.py --reader pieper`, and the experiment is in
  `SlicerLNQ-Chronicler/docs/nih-reader-study.md`.

**Confidence, timing and checking (2026-12-26).** Every decision records its time and an optional
confidence (shift+1..5). The **Decisions** tab lists them in the order made, filtered by confidence.
- **Checking:** `?review=<reader>` (worklist link "check <reader>'s reads", shown to users who are not
  readers) opens that reader's projects. A save there is the next version of the reader's chain,
  by the checker.
- **Agree or override:** Enter on an unchanged decision is an agreement (`checks`). Anything else
  overrides it: the decision becomes the checker's, and the original goes into `history`.
- **The reader's versions are never changed.** `plan-training.py --annotator <reader>` still takes
  the reader's own reads.

**Not yet:**
- Splitting nodes the model fused with no probability dip between them (a shape-based split); the
  basins only split along dips.
- MOOSE as a second anatomy opinion (flag only where both agree), if TotalSegmentator's flags are noisy.
- Re-import of the earlier tool's practice saves, if they turn out to be worth keeping.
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
