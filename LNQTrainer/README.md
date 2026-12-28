# LNQ Trainer

**Status: experimental, work in progress.** Not released and not deployed; it sits beside LNQ
Annotate so it can be tried out. Interfaces and the wire format may change without notice.

Live closed-loop training of the lymph-node model. A reader judges the model's candidates
(remove a false positive, keep a node at the extent that fits) in the browser; a server on a
GPU machine refits the model on every answer and sends back the changed picture for the whole
case. The server also ranks all cases by expected gain per minute of the reader's time, and
offers a switch when another case becomes the better use of it.

The goal the design is measured against: **model accuracy gained per minute of expert time.**

```
../web/lnq-trainer.html         the reader's interface, and the replay of any session (browser)
server/lnq_trainer_server/      the server, plain Python, no Slicer dependency
server/ops/js2-live.sh          deploy / run / watch / tunnel on a Jetstream2 instance
server/tests/                   CPU tests on a synthetic phantom
LNQTrainer.py, LNQTrainerLib/   the earlier Slicer client (paint brush, learning chart)
Resources/js/echarts.min.js     Apache ECharts 5.5.1 (Apache-2.0), bundled for the chart
docs/plan.md                    where it stands and the plan for picking it up (2026-12-28)
docs/gemini-plan.md             the starting draft this design grew from
```

## The reader's interface is the web page

LNQ Trainer is where LNQ Annotate leads once the model is good: the reader's work comes down
to judging candidates and picking a local threshold. So the interface is a browser page built
on the same SlicerLive pieces, with LNQ Annotate's verbs and keys:

- click a candidate (in the list or in a view), or `n` / `p`;
- `r` removes it: not a node;
- the **extent** slider re-thresholds it (left = bigger), `Enter` keeps it at that extent;
- `esc` passes over it (no extent fits; nothing is said about it); `u` undoes. A passed
  candidate leaves the list and is not asked again until new weights redraw the picture;
- **case complete** says every node in the scan is kept, so the rest is background.

In a reader's first five cases the model's candidates start hidden (`quiet_cases`); the
checkbox, or `c`, shows them, and that choice is logged.

    # a running server, reached through a tunnel, behind the web dev server
    server/ops/js2-live.sh tunnel lnq-inferencer 18765 &
    deno run -A --config web/deno.json web/serve.ts --trainer-api http://127.0.0.1:18765 \
        --trainer-token <token>
    # then http://localhost:8788/lnq-trainer.html?server

The page holds no model state. It posts an action, and reads what changed from the action log.

### The first cases: outlining nodes the model does not show

A model that has never seen the target shows nothing worth judging (measured: the axillary
model outlines none of 84 mediastinal nodes at any threshold). So in her first cases the reader
outlines the nodes herself and marks each case complete. **outline a node** (`a`) makes that a
drag and a click or two instead of painting: drag a box round the node on one slice, or click in
it; click again to add, `Alt`+click to cut; `Enter` keeps the outline, `esc` discards it.

The outline comes from a prompt tool on the server (`serve --prompter nninteractive`). Every
label kept this way names its tool and checkpoint in the action log, so such labels can always
be found. nnInteractive's code is Apache-2.0 and its checkpoint is CC BY-NC-SA 4.0; nothing
here fine-tunes from or distils those weights (see `prompt.py`). It is installed in a folder of
its own, never into a shared environment:

    pip install --no-deps --target <dir>/site nnInteractive nninteractive-client
    LNQ_TRAINER_REMOTE_NNI=<dir> server/ops/js2-live.sh deploy <instance>

`--prompter ellipsoid` is a model-free stand-in (a box becomes the ellipsoid that fills it) for
tests and for trying the page without a GPU.

What each way of getting first outlines is worth is measured, not assumed:

    python -m lnq_trainer_server eval-sources --session S --backbone nnunet:<model dir> --click --out sources.json

scores, node by node and by size, the starting model's own faint output, the blob finder
(`finder.py`, no training) and nnInteractive from a click or a box plus corrective clicks. On
12 held-out LNQ2023 mediastinal cases (84 nodes, 2026-11-28): nnInteractive reaches a median
Dice of 0.65 to 0.67 after three prompts (0.56 to 0.60 under 10 mm, 0.81 to 0.84 at 15 mm and
over) at 0.11 s a prompt; the blob finder reaches Dice 0.5 on a quarter of the nodes with about
4,300 candidates a case, which is no use as it stands.

## The action log, and replay

Every action, by a person or by the robot, is one line in `<session>/oplog/`, with everything
that was on the screen after it. The layout is SlicerLive's session store (the convention
LNQ Annotate's event log was shaped for): `session.json`, `log/NNNN.ops.jsonl`, `blobs/<hash>`.
A line is a mrson command op with who, when and the data that came back:

    {"seq": 17, "t": 412000, "wall": 1764321234567, "kind": "cmd",
     "origin": "robot", "role": "agent",
     "op":   {"op": "cmd", "id": "case_0676", "cmd": "answer",
              "args": {"verb": "remove", "seed": [x, y, z], "level": 51234, "question": "q3"}},
     "data": {"picture": {...}, "voxels": {...}, "questions": [...], "versions": {...}}}

Commands: `open`, `answer`, `undo`, `close`, `note` (a skip, a display switch, a slider
settling, a view change), `next`, `model` (new weights took over), `metric`. A pass is posted
as an answer with verb `pass` (seed and level of the candidate); it writes no label, is kept
with the case's answers so it survives a restart, and appears in the log as the `skip` note. Voxel sets and
pictures are blob references (gzip, little-endian, content addressed). The picture is logged
at a few probability levels, which is what the screen shows; details in `oplog.py`.

To watch a session, write it out with its CTs and open it in the same page:

    python -m lnq_trainer_server export-replay --session <session> --out <dir>/<name> --truth
    deno run -A --config web/deno.json web/serve.ts --trainer <dir>
    # then http://localhost:8788/lnq-trainer.html?replay=trainer/<name>/

Play, step and scrub through the actions; each one is described in words, with the candidate
it was about, the extent chosen, and the picture before and after. The chart shows held-out
accuracy against reader time where the log has it. Nothing is recomputed: no model and no GPU
are needed to replay.

## How it learns

- **Live head** (well under a second on a GPU). A committee of linear classifiers on the
  backbone's decoder features, refit on every answer. It starts as the backbone's own output
  layer, so with no answers she sees the unchanged model. Every answer is weighed by the
  voxels it stands for, so nodes and background count in their true proportion: a head that
  cannot yet tell them apart shows nothing above one half and whispers instead.
- **Background backbone** (minutes). A copy of the network is fine-tuned on all answers;
  unlabelled voxels are ignored and held near the published model. New weights are published
  only if they agree with her answers at least as well, and are swapped in only between cases.
- **Answers are events.** `events/<case>.jsonl` in the session directory is the source of
  truth; the 3-state label volume (-1 unlabelled, 0, 1) is derived from it by versioned rules.

## Starting from a model that has never seen the target

Such a model shows nothing worth a yes or a no, so the first cases have to be marked
completely (expect 5 to 10 before it starts to help). Two ways, which can be mixed:

- In Slicer: **Paint a node (b)** with a sphere brush, every node in the scan, tick
  **Complete**, next case. Each stroke is one answer and can be undone.
- With any other tool: `lnq_trainer_server import-labels --session S --labels <folder> --user
  <who>` records existing full segmentations as the same answers.

The backbone trains on these in the background and between sessions; published weights are
kept in the session (`backbones/`) and a restarted server continues from them.

## Knowing when to stop

Each time she completes a case the server scores the model's **first look** at it: the
picture it showed before she touched the case, against what she then certified (nodes found,
outline overlap, candidates she did not keep). In order, these are a learning curve that needs
no ground truth and no held-out cases; the module charts it under *How the model is
learning*. When new cases stop changing it, more of the same cases are not teaching the model.

Probabilities travel as the LNQ Annotate uint16 log code (`codec.py`, identical to
`web/worker/lnqweb_quant.py`; a test checks this).

## Try it without a GPU

```sh
cd LNQTrainer/server
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest                              # about 4 minutes on CPU
.venv/bin/python -m lnq_trainer_server phantom --root /tmp/lnq-phantom
LNQ_TRAINER_TOKEN=dev .venv/bin/python -m lnq_trainer_server serve \
    --session /tmp/lnq-phantom --backbone tiny:/tmp/lnq-phantom/backbone.pt \
    --device cpu --prepare --train
```

Then in Slicer open **LNQ Trainer**, enter `http://127.0.0.1:18765` and the token, Connect.

## The robot

`robot.py` is a simulated reader that answers from full ground truth and charges simulated
seconds per action, so design choices can be compared before any expert time is spent.
Its `review` mode is the web reader: it only judges the candidates it is shown (remove, or
keep at the extent that fits best), never paints and never adds a node the model did not
offer. It judges a thing once: a node it has kept is not kept again when another candidate
turns up on it (that candidate is tightened until it is clearly more of the node, clearly not
node, or passed), and a case it leaves without changing a label is not reopened in that
sitting. (The first long review run did neither: in its first twelve cases over half of its
"keep" answers added nothing and a third of its visits changed no label.) With `startup_cases` its first cases are outlined in full and certified first, by
painting or (`startup_tool: "prompt"`) with the prompt tool. `complete` is a reader who paints
every node and certifies each case.
`bench.py` runs named variants from a JSON file and writes their learning curves:

```sh
python -m lnq_trainer_server init-session --root S --images .../imagesTr --labels .../labelsTr --test 30
python -m lnq_trainer_server bench --session S --backbone nnunet:<model dir> --config bench.json --out results
```

## Keys in the Slicer client (as in the LNQ Annotate cheat sheet)

| Key | Action | Key | Action |
|---|---|---|---|
| `n` / `p` | next / previous question | `Enter` | yes, this is a node |
| `r` | remove (not a node) | `[` / `]` | extent bigger / smaller |
| `a` | add a missed node by clicking | `u` | undo |
| `b` | paint a node | `e` | paint "not a node" |
| `h` | heat (low-probability whispers) | `space` | hide overlays |
| `z` | zoom to node / whole scan | `s` | done with this case, next |
| `g` | go to the suggested case | | |

The white outline is what an answer applies to; it follows the mouse onto any candidate.

## Data

Images are downloaded from the trainer server into the image folder shown in the module and
answers go only to that server. Jetstream2 is for public data. Protected studies stay on
premises: run the same server there and reach it through an ssh tunnel.
