# Technical Specification: Closed-Loop Probabilistic Interactive 3D Segmentation (LNQ Project)

## 1. Original Problem Statement (Verbatim)

> Here's the algorithm and implementation I'd really like to see for the LNQ project (lnqproject.org), and I want to get some ideas how to implement it.  The task is going to be automated segmentation of head and neck lymph nodes for cancer patients.  I will have hundreds of studies across dozens of patients (and can always get more as needed).  I have a colleague who is an expert radiologist who can invest time in working with the data to provide ground truth, and in general I may have multiple experts who might all be able to work in parallel, but to start I want just the single user.  Our current method for other lymph nodes, say mediastinal, has been to have the radiologist create segmented ground truth and feed it into nnU-Net with default parameters and train a 5 fold model overnight.  Then I run inference on another set of scans and the radiologist uses the residuals to segment more ground truth by thresholding and painting.  I would like th make this more of a real-time closed loop system, where she starts by segmenting one case and we start by training a model to predict on other cases.  When she loads a new case, she is presented with probabilities instead of segmentations, and she can indicate where it is right and where it is wrong (so she provides true positive and true negative training data).  This review is then fed back into the model and she iterates on loading different cases and providing yes/no input, which could be just clicks or paint strokes.  This should improve the process in several ways, in that it would mean she is directly interacting with the optimization process rather than waiting several days to see how it went wrong, and also in that we interact in the continuous space of probabilities rather than in discretized binary labels.  I think we could build a simple test case of this to segment something simpler, like tissue vs table or air in lung vs air outside body using sample data from any collection of CTs.  Give me an analysis of this.  I'd use 3D Slicer for the implementation so just the machine learning parts are new and could use MONAI if it helps or PyTorch or any other open source framework for the implementation.

---

## 2. Architecture Overview

Build a **standalone, decoupled client-server system** consisting of:

1. **A new 3D Slicer Python Scripted Module** (not a MONAI Label variant) for continuous probability visualization and sparse True Positive (TP) / True Negative (TN) annotation.
2. **A FastAPI + PyTorch + MONAI Core backend** split into two decoupled processes/workers:
* **Inference & API Server:** Serves CT volumes, runs fast 3D sliding-window inference, returns `float32` probability maps, and ingests sparse TP/TN feedback.
* **Asynchronous Background Trainer:** Continuously runs online fine-tuning using a 3-state masked loss and an Experience Replay Buffer, atomically hot-swapping checkpoints so the radiologist never waits on training steps.



**Design Constraints:**

* **Do not use MONAI Label.** Use **MONAI Core** (`monai.networks`, `monai.transforms`, `monai.inferers`) directly inside a clean PyTorch + FastAPI codebase.
* **Single-user first, multi-user ready:** All case state, feedback masks, and model versions should be tracked via a lightweight SQLite database or JSON manifest so multiple annotators can be added later without refactoring.
* **Hardware agnostic:** Must run on CUDA (e.g., Jetstream2 H100s / Martinos MLSC) and remain compatible with standard PyTorch/ROCm setups.

---

## 3. Suggested Repository Structure

```text
lnq-closed-loop/
├── server/
│   ├── app.py                  # FastAPI endpoints & lifecycle management
│   ├── config.py               # Hyperparameters, paths, patch sizes, HU windowing
│   ├── db.py                   # SQLite/JSON case queue, annotation tracking, model versions
│   ├── model.py                # 3D SegResNet / DynUNet wrapper & warm-start loader
│   ├── losses.py               # 3-state Masked BCE/Focal Loss + Full-Mask Dice Loss
│   ├── replay_buffer.py        # Patch sampler mixing new TP/TN clicks + historical cases
│   ├── trainer.py              # Background async training loop & atomic checkpoint swap
│   ├── inference.py            # MONAI sliding_window_inference -> float32 prob map
│   └── requirements.txt
├── slicer_module/
│   └── LNQClosedLoop/
│       ├── LNQClosedLoop.py    # 3D Slicer ScriptedLoadableModule (Widget + Logic)
│       └── Resources/
│           └── Icons/
├── scripts/
│   └── prepare_lung_air_test.py # Script to build the "Lung Air vs. Outside Air" test dataset
└── README.md

```

---

## 4. Data Representation & 3-State Sparse Masks

All volumes are exchanged and stored in **NRRD (`.nrrd`)** or **NIfTI (`.nii.gz`)** format, preserving full spatial metadata (origin, spacing, direction matrix).

### 4.1. Input CT Preprocessing

* Resample to a consistent isotropic or target spacing (e.g., `1.0 x 1.0 x 1.0 mm` for prototype; `0.8 x 0.8 x 1.5 mm` configurable for H&N CT).
* Intensity windowing/normalization configurable per task:
* **Head & Neck Lymph Nodes:** Soft-tissue window (e.g., `[-150, 250]` HU clipped and scaled to `[0, 1]`).
* **Lung Air vs. Outside Air Prototype:** Wide air/lung window (e.g., `[-1024, 200]` HU scaled to `[0, 1]`).



### 4.2. The 3-State Sparse Label Mask (`int8`)

Every feedback submission from 3D Slicer is converted into a 3D `int8` volume matching the CT grid:

* `-1`: **Unlabeled / Ignore** (contributes **zero** gradient during backpropagation).
* `0`: **Confirmed True Negative (TN / Background)** — voxels painted or clicked as "Wrong / Not Target".
* `1`: **Confirmed True Positive (TP / Foreground)** — voxels painted or clicked as "Right / Target".

Cases are tagged in the database with `annotation_type`:

* `"dense"`: Full-volume ground truth (e.g., Case 1 seed segmentation). Eligible for both Masked BCE/Focal Loss and Full-Volume Dice Loss.
* `"sparse"`: Partial TP/TN clicks or paint strokes. Eligible **only** for Masked BCE/Focal Loss.

---

## 5. Machine Learning Engine Specification

### 5.1. Network Architecture & Warm-Start (`server/model.py`)

* Use **MONAI `SegResNet**` (or `DynUNet` with **InstanceNorm3d** or **GroupNorm**).
* *Critical:* Do **not** use `BatchNorm3d`, as small batch sizes and online domain shifts will destabilize running statistics.


* **Warm-Start Support:** Support loading pretrained 3D CT encoder weights (e.g., existing mediastinal LNQ weights or MONAI pretrained bundles) to avoid a 1-case cold start.
* Output raw logits `(B, 1, D, H, W)`; apply `torch.sigmoid()` only during inference or inside the loss function.

### 5.2. Masked Loss Function (`server/losses.py`)

Implement a composite loss that strictly ignores `-1` voxels:

* **For `"sparse"` patches:**
* Compute `valid_mask = (target != -1)`.
* Compute element-wise `BCEWithLogitsLoss(reduction='none')` (or Focal Loss with $\gamma = 2.0$ to emphasize hard negatives/positives) on `(logits, target.clamp(0, 1))`.
* Multiply by `valid_mask.float()` and divide by `valid_mask.sum().clamp(min=1.0)`.
* Optional class-balancing weight between `target == 1` and `target == 0` voxels so a single small positive click isn't drowned out by large negative brush strokes.


* **For `"dense"` patches:**
* Combine `MaskedBCE/FocalLoss` + `MONAI DiceLoss(sigmoid=True)`.



### 5.3. Experience Replay Buffer & Patch Sampling (`server/replay_buffer.py`)

To prevent catastrophic forgetting during live updates:

* Maintain an in-memory/disk-backed index of all annotated voxels (`target == 1` and `target == 0`) per case.
* For every training mini-batch (e.g., `batch_size = 4`, `patch_size = (96, 96, 96)`):
* **50% of patches** are centered on newly submitted TP/TN coordinates from the most recent feedback cases.
* **50% of patches** are sampled uniformly across all previously annotated cases (both dense and sparse).


* Apply lightweight 3D augmentations (random flips, small intensity jitter, minor affine/rotation) using MONAI transforms.

### 5.4. Asynchronous Background Trainer (`server/trainer.py`)

* Runs continuously in a separate process (or dedicated GPU worker thread) using `AdamW` with a conservative learning rate (e.g., `1e-4`, or `5e-5` for live fine-tuning).
* **Live Fine-Tuning Mode:** Optionally freeze early encoder stages during the live session to stabilize features and speed up updates, while providing a CLI/endpoint trigger for a full-model overnight retrain.
* **Atomic Checkpoint Swapping:** Every $N$ steps (e.g., every 25–50 optimizer steps or 60 seconds), write weights to `checkpoints/latest.pt.tmp` and atomically rename (`os.replace`) to `checkpoints/latest.pt`, incrementing `model_version`.

### 5.5. Inference & Active Learning (`server/inference.py`)

* Uses `monai.inferers.sliding_window_inference` with `overlap=0.25` and `mode="gaussian"` under `torch.amp.autocast("cuda")`.
* Checks `model_version` before each request and reloads `checkpoints/latest.pt` if a newer version exists.
* Returns the raw `float32` probability map (`[0.0, 1.0]`).
* **Optional Uncertainty Score:** Compute mean predictive entropy $H(p) = -p\log(p) - (1-p)\log(1-p)$ over high-uncertainty regions (`0.1 < p < 0.9`) to rank which unlabeled case the radiologist should review next.

---

## 6. REST API Contract (`server/app.py`)

| Endpoint | Method | Description |
| --- | --- | --- |
| `/status` | `GET` | Returns `model_version`, `trainer_step`, `queue_counts` (unlabeled/sparse/dense), and GPU status. |
| `/cases` | `GET` | Lists all cases with their status (`unlabeled`, `sparse`, `dense`), last updated timestamp, and optional uncertainty score. |
| `/cases/next` | `GET` | Returns the `case_id` of the next recommended scan to review (highest uncertainty or next in queue). |
| `/cases/{case_id}/image` | `GET` | Streams the CT volume (`.nrrd` or `.nii.gz`) to 3D Slicer. |
| `/cases/{case_id}/predict` | `POST` | Runs sliding-window inference with the latest checkpoint and returns the `float32` probability map (`.nrrd`) plus `X-Model-Version` header. |
| `/cases/{case_id}/feedback` | `POST` | Accepts a multipart upload of the 3-state `int8` sparse mask (`.nrrd`) + metadata (`annotation_type`: `"sparse"` or `"dense"`, `user_id`). Persists to disk and signals the background trainer. |
| `/train/retrain_full` | `POST` | Triggers a clean full-model training run over all accumulated dense + sparse data. |

---

## 7. 3D Slicer Scripted Module Specification (`slicer_module/LNQClosedLoop/`)

Implement a standard `ScriptedLoadableModule` (`LNQClosedLoopWidget` + `LNQClosedLoopLogic`).

### 7.1. UI Layout

1. **Connection & Status Panel:**
* Server URL input (default `http://localhost:8000`) + "Connect" button.
* Live status label polling `/status`: `Model v14 | Trainer Step: 450 | Annotated Cases: 6`.


2. **Case Navigation Panel:**
* Case selector dropdown + **"Load Next Case"** button (fetches `/cases/next`, downloads CT, and automatically triggers `/predict`).
* **"Re-run Inference"** button (fetches updated probability map from the latest model checkpoint without leaving the current case).


3. **Probability Visualization Controls:**
* Displays the returned `float32` probability map as a **Foreground Scalar Volume** overlaid on the CT (`Background Volume`).
* **Color Map:** Translucent heatmap (e.g., `ColdToHotRainbow` or custom LUT where `0.0`–`0.15` is transparent and `0.15`–`1.0` maps yellow $\rightarrow$ red).
* **Opacity Slider** (`0.0` to `1.0`) and **Lower Threshold Slider** (hides low-probability noise in real time without altering the underlying probabilities).


4. **Feedback Annotation Controls:**
* Embeds or links to a `vtkMRMLSegmentationNode` with exactly two pre-configured segments:
* `TP_Yes` (**Green**): Paint/click where the model is right or missed a target.
* `TN_No` (**Red**): Paint/click where the model produced a false positive.


* Quick-toggle buttons (and keyboard shortcuts, e.g., `1` = TP Paint, `2` = TN Paint, `3` = Erase) for rapid radiologist interaction.
* Checkbox: **"Mark as Complete Dense Ground Truth"** (checked for Case 1; unchecked by default for sparse click/stroke reviews).
* **"Submit Feedback"** button:
* Extracts `TP_Yes` and `TN_No` binary labelmaps as NumPy arrays via `slicer.util.arrayFromSegmentBinaryLabelmap`.
* Combines them into a single `int8` 3-state array (`-1` default, `0` where `TN_No == 1`, `1` where `TP_Yes == 1`).
* Writes to a temporary `.nrrd` preserving the CT's IJK-to-RAS geometry and `POST`s to `/cases/{case_id}/feedback`.





---

## 8. Prototype Validation Plan: "Lung Air vs. Outside Air"

Before deploying on head-and-neck lymph nodes, implement `scripts/prepare_lung_air_test.py` to validate the entire loop on any public collection of 10–20 chest CTs (e.g., from TCIA or Slicer SampleData).

**Why this test:** Air inside the lungs and air outside the body share the **exact same Hounsfield Unit (~ -1000 HU)**. A model cannot cheat with intensity thresholding—it must learn 3D spatial context from sparse feedback.

**Acceptance Criteria:**

1. **Cold Start:** Load Case 1, paint a rough dense or semi-dense mask of lung air (`TP`) and outside air (`TN`), submit, and verify the background trainer starts updating `latest.pt`.
2. **Continuous Probability Feedback:** Load Case 2 and verify the `float32` probability heatmap renders smoothly over the CT in 3D Slicer within `< 5 seconds`.
3. **Sparse Correction Loop:** On Cases 2–5, provide *only* sparse strokes (e.g., painting `TN` over outside air false positives and `TP` over missed lung lobes), submit, wait 30–60 seconds, and click **"Re-run Inference"**.
4. **Verification:** Confirm that:
* False-positive probabilities outside the body drop sharply on both the current case and unseen Case 6.
* Performance on Case 1 does **not** degrade (verifying the replay buffer prevents catastrophic forgetting).
* Unpainted lung regions are **not** erased to zero (verifying the `-1` ignore mask works).