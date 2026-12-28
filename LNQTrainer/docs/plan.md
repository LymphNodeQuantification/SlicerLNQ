# LNQ Trainer: plan for picking it up again

Written 2026-12-28. It replaces the phase list of the November 2026 plan; the design itself
(live head, background fine-tune, action log, robot) is described in [../README.md](../README.md).

## Where things stand

- **Now:** LNQ Annotate is the working tool. It is being used to correct the training data of the
  four existing models (axillary, mediastinal, abdominopelvic, inguinal), which keep training
  overnight with nnU-Net as they do today.
- **Later:** LNQ Trainer comes back as the more complete system for head and neck, where there is
  no model yet and the target is every visible node.
- **The Trainer code is parked, not abandoned.** It is on `main` as experimental (`a2362d1`), its
  68 server tests passed when it was last touched (2026-11-28), and the page script still bundles
  against today's shared code. It has not been opened in a browser since November.
- **Nothing is running.** The GPU instance used for the robot runs (`lnq-inferencer`) no longer
  exists. Robot results were written to the share under
  `LNQStudio-work/LNQ-trainer/results/` (`nights-2`, `review-1`, `review-2`); replay bundles of
  twelve cases per run are on the Mac in `~/lnq-data/trainer-replays/`.

## What the robot runs established

All on LNQ2023 mediastinal, starting from the axillary model (which shows nothing in the
mediastinum), 240 simulated reader-minutes in four sittings with training in between, scored on
20 held-out cases with 144 nodes.

| Reader | Dice | Node F1 | False-positive blobs | Missed nodes | Volume error |
|---|---|---|---|---|---|
| Paints every node, certifies every case (47 cases) | 0.578 | 0.54 | 138 | 39 | 0.35 |
| 5 cases painted, then judges only, strict (keeps a node only at Dice ≥ 0.6) | 0.583 | 0.55 | 153 | 30 | 0.28 |
| 5 cases outlined with nnInteractive, then judges only, lenient | 0.562 | 0.55 | 133 | 39 | 0.43 |
| 5 cases painted, then judges only, lenient (Dice ≥ 0.3) | 0.527 | 0.41 | 322 | 25 | 0.54 |

Run-to-run noise is about 0.03 Dice (two near-identical runs ended at 0.527 and 0.500).

1. **Judging is enough after a short start.** Five fully outlined cases, then only reject or
   re-threshold, matches painting every node in every case.
2. **What the reader accepts matters more than how much she does.** Refusing a loose extent
   halved the false positives and the volume error. Passing over a candidate ("no extent fits")
   is therefore a first-class answer, and it must be remembered so it is not asked again.
3. **A prompt tool shortens the start.** Outlining the five start-up cases took 21.9 minutes
   against 30.0 painted, and the model was ahead through the first two sittings. The time saving
   rests on an assumed charge per prompt, not on a person.
4. **A linear head on a silent backbone cannot carry the start.** The background fine-tune is the
   learner; the live head helps once the backbone has seen about five cases.
5. **Dice flattens near 0.58 from about 30 cases.** The cause is not known.

Not answered by the runs:

- strict acceptance and a prompt-tool start together;
- whether certifying cases helps a judging reader (the robot certified only 2 cases, because it
  certifies only when every true node has been kept and it may not add one);
- how a person's times compare with the robot's charges.

Known defects in the Trainer as committed:

- About a third of review visits change no label: every answer refits the live head for all
  cases, new candidates appear in cases already left, and the ranking offers them again.
- Candidates are connected components at a low threshold, re-formed after every refit, so a
  candidate has no stable identity (the cause of the repeated answers in the first review run).
- The benchmark's GPU memory creeps up from variant to variant (34.7, 36.9, 38.0 GB of 40).
- A four-hour reader session takes about ten hours of wall time to simulate.
- The replay has no way to scrub through model versions (goal 5, seeing how the model evolves).
- The Slicer client does not hide candidates in the first cases, and is otherwise behind the page.

## What LNQ Annotate has now that the Trainer should use

LNQ Annotate grew a great deal in December 2026. The Trainer page (`web/lnq-trainer-browser.ts`,
958 lines) was built from the November version and duplicates a small part of it. Most of what
the Trainer still needed now exists in Annotate.

| In LNQ Annotate now | What it means for the Trainer |
|---|---|
| **Findings are basins** (`web/annotate/basins.ts`): identity comes from the probability peak, two nodes stay apart along the valley, and lowering a threshold only adds findings or grows them. | Use basins for the Trainer's candidates in place of connected components. A finding keeps its key while the model's picture changes little, which is what "judge a thing once" needs. A Python port of the flood is needed on the server (there are parity tests to copy the approach from). |
| **Every finding is decided**: accept, reject, or reassign to another class; a decision freezes its voxels; an anatomy is complete when none is unset (`web/annotate/review.ts`). | This is the certify rule the robot lacked: complete means every listed finding is decided and the rest is background. It also gives the three label states directly (accepted 1, rejected 0, everything else unlabelled until complete). |
| **Each decision records time, confidence 1 to 5, history and checks**; the Decisions tab; `?review=<reader>` lets an expert agree with or override someone's reads. | Real per-answer times to replace the robot's assumed charges. Confidence can weigh an answer in training. Reader plus checker is the first concrete form of the multi-rater mode. |
| **Reader studies** (`config.readers`): a reader's saves go to projects of their own. | Plumbing for several readers on the same cases without mixing their labels. |
| **Saves that outlive the page** (`web/annotate/outbox.ts`): built in full, kept in IndexedDB, sent in the background, retried. | Post Trainer answers the same way, so a dropped tunnel loses nothing and the reader never waits on the network. |
| **CT as slabs with range requests, prepared-case cache, next case prefetched.** | The "pre-load the leading alternative" step of the case ranking, already built. |
| **Mosaic of findings, keys 1 to 5 accept with a confidence and move on, arrow keys through the list and the threshold.** | The fast judging pass the Trainer page only sketched. |
| **Anatomy from TotalSegmentator** (`web/annotate/anatomy.ts`): region and overlap notes; a help, not the truth. | For head and neck: notes for findings inside vessels, bone or airway, and a source of confident background for training (the LNQ2023 winner used it that way). Region rules for the neck do not exist yet. |
| **No hidden modes; Esc backs out one level; local threshold stays inside its finding.** | Rules the Trainer page must follow too. |

Measured in the Annotate thread and relevant here:

- A fat-cleft split separates packed nodes that the model fuses and leaves single nodes alone;
  growing a node into the CT helps only in fat (inguinal, axillary). Neither is built into the
  app; both were declined as buttons on 2026-12-28.
- nnU-Net ResEnc stays the trainer. A list of training experiments (250 against 1000 epochs,
  ResEnc-L, a MultiTalentV2 start, progressive patch size, TotalSegmentator negatives) was
  parked on 2026-12-28 to be taken up with the Trainer at head and neck.

## Plan

### Step 0. While LNQ Annotate fixes the existing models (no Trainer work)

The NIH reader study is the human version of the robot's judging experiment: one reader decides
every finding on 90 CTs, and a model trained only on those reads is scored at 20, 45 and 90
cases. Its runbook is `docs/nih-reader-study.md` in SlicerLNQ-Chronicler. Take three things from
it for the Trainer when it has results:

- seconds per accept, reject, reassign and pass, and per case, to replace the robot's charges;
- how often a reader passes or lowers confidence, and whether low-confidence reads hurt;
- whether a model trained on judged findings alone improves at 20, 45 and 90 cases, which is the
  learning curve the robot predicted.

### Step 1. Make the Trainer a mode of LNQ Annotate

Recommended; not yet agreed (question 1 below). The reader's page becomes LNQ Annotate with a
live model behind it, and `lnq-trainer.html` stays only as the replay viewer.

1. Server: findings from basins (port the flood to Python), keyed by peak voxel; a pass and a
   decision are keyed to the finding, not to a seed and level.
2. Server: serve a case's model codes in the Annotate payload format, and a new payload after a
   refit or a new backbone, so Annotate can open a Trainer case as it opens any case.
3. Annotate: a decision is posted to the Trainer server as an event (through the outbox) in
   addition to, or in place of, the Chronicle save, depending on where the data may live.
4. Annotate: when the model's picture changes, undecided findings re-form and decided ones stay
   frozen. Annotate already works this way when a threshold moves.
5. Ranking: do not offer a case again for a handful of new findings; require a minimum expected
   number of decisions per visit, and charge the switch.
6. Keep the action log and replay as they are; add the model version to the replay timeline.
7. Retire the Slicer client (`LNQTrainer.py`), or mark it as the paint-only fallback.

### Step 2. Rerun the robot on public data

On LNQ2023 mediastinal again, so the numbers compare with the table above. About 650 SU and ten
hours per variant on an A100; a new GPU instance is needed.

- strict acceptance with the chosen start-up tool (the best two settings together);
- a certify variant that means something: the robot decides every listed finding, and may
  outline a missed node before marking the case complete;
- the ranking fix, measured as review visits that change no label (was a third).

Run the short smoke configuration first (`server/ops/bench-smoke-review.json`); it has caught a
crash or a memory problem before every long run so far.

### Step 3. Head and neck

Protected studies: the server runs on the on-premises cluster, the reader's browser reaches it
through an ssh tunnel, and nothing from those cases goes to Jetstream2, Chronicle or GitHub.

1. Write the protocol (every visible node; one class or neck levels, question 3).
2. Choose the starting model by measurement: run `eval-sources` with each existing model on a
   few head and neck cases and look at the first-look scores. Expect a hard start.
3. Start-up: five to ten cases outlined in full and marked complete, with the candidates hidden
   until the first-look score says they help. Which outlining tool is allowed is question 2.
4. Then judging only, with strict acceptance, passes remembered, and the case ranking on.
5. Nightly nnU-Net on the cluster from the exported labels remains the release lineage. Take up
   the parked training experiments here.
6. Stop when the reader likes the result and it meets the response-assessment measure
   (question 6), not at a fixed number of cases.

### Step 4. More than one reader

Start from what Annotate has (reader projects, the checker's agree or override). Design still
to do: how two readers' answers on the same finding are weighed, and the federated case where a
site trains on its own data and contributes weights only.

## Questions to settle before Step 1

Each has the default the plan assumes until it is answered.

1. **Is the Trainer a mode of LNQ Annotate?** Default: yes, as in Step 1.
2. **May nnInteractive be used to outline the start-up cases?** On 2026-11-28 the decision was
   that labels made with its help are not covered by the non-commercial clause of its weights. On
   2026-12-28 a licence check for an in-app prompt tool listed those weights as out. Default
   until settled: do not use it; outline by threshold and paint, and measure SAM-Med3D-turbo and
   SAM 2 (both Apache-2.0) with `eval-sources` against its 0.65 median Dice after three prompts.
3. **Head and neck classes:** one class, or one per neck level? Default: one class.
4. **Where do head and neck answers and labels live?** Chronicle is on Jetstream2 and cannot
   hold them. Default: the Trainer session directory on the cluster's LNQ storage (event files,
   action log, exported nnU-Net datasets), with no database.
5. **Who reads, and on which machine?** Default: the expert reader on a hospital workstation.
6. **The stopping measure.** It needs the table of expert response assessments per time point.
   Its format has not been seen; nothing is built for it.
7. **Run Step 2 before head and neck?** Default: yes, it is the test of the rebuilt loop.

## Resuming

    # server tests (CPU, about 5.5 minutes)
    cd LNQTrainer/server && .venv/bin/python -m pytest

    # watch a recorded robot session with its CTs
    deno run -A --config web/deno.json web/serve.ts --port 8796
    #   http://localhost:8796/lnq-trainer.html?replay=trainer/review-2-review-after-5-strict/

    # browser tests: a headless Chrome of their own on its own port, never the everyday one
    deno run -A --no-check web/test/trainer-replay.ts '<replay url>' --port <cdp port>
    deno run -A --no-check web/test/trainer-live.ts   '<live url>'   --port <cdp port>   # throwaway session only: it answers questions

    # a robot benchmark on a GPU host (public data only)
    server/ops/js2-live.sh deploy <instance>
    server/ops/js2-live.sh run <instance> bench bench --session S --backbone nnunet:<model dir> \
        --stages 3 --device cuda --cache-gb 56 --config server/ops/bench-mediastinal-review.json --out <dir>

Benchmark configurations are in `server/ops/`. The session used for the mediastinal runs
(90 pool cases and 30 held out, of which 20 were scored) was on the deleted instance's disk and has to be made again with
`init-session` from the LNQ2023 images and labels on the share.
