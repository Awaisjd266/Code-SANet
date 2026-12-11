# SA-Net / SA-Net++ offline lane perception

Python/PyTorch lane-perception research application based on the author's SA-Net
manuscript, with an independently implemented reference reconstruction and a proposed
reliability-aware SA-Net++ variant. It provides image-only 2D detection, calibrated
camera-based metric 3D reconstruction, optional synchronized point-cloud fusion,
training/evaluation CLIs and an offline Streamlit interface.

**Research and recorded-data evaluation only. No steering, braking or vehicle-control
interface is included. This release does not reproduce the manuscript's benchmark
scores or establish the proposed variant's novelty.** Synthetic and short real-data
smoke checkpoints are unvalidated for real roads.

## Contents

- [Overview and manuscript foundation](#overview-and-manuscript-foundation)
- [Architecture](#architecture)
- [Repository and installation](#repository-and-installation)
- [Datasets](#datasets)
- [Training and resume](#training-and-resume)
- [Evaluation and benchmarking](#evaluation-and-benchmarking)
- [Measured results and figures](#measured-results-and-figures)
- [Real-image development pilot](#real-image-development-pilot)
- [Full benchmark continuation](#full-benchmark-continuation)
- [Offline application and exports](#offline-application-and-exports)
- [Tests, troubleshooting and limitations](#tests-troubleshooting-and-limitations)
- [Citations, license and contributions](#citations-license-and-contributions)

## Overview and manuscript foundation

Lane appearance can weaken under occlusion, poor illumination or weather. Camera and
geometric measurements can complement each other when synchronization and calibration
are valid. This project preserves the manuscript's Sparse Fusion Module (SFM), Adaptive
Multi-Scene Perception Module (AMPM) and Edge Refinement Attention (ERA) concepts while
making data availability, coordinate frames, losses and measured outputs explicit.

The [manuscript audit](docs/manuscript_audit.md) records inconsistencies and corrections:
TuSimple/BDD100K/FoggyLane split arithmetic, ONCE resolution, conflicting DLNet F1 and
SA-Net FPS, a figure/text mismatch and missing sensor/evaluator provenance. Native Word
equations recovered LR 6e-4, batch size 32, dataset-specific epochs and loss weights.
Historical paper numbers are not used as newly measured results.

The reference configuration reconstructs recoverable equations. It substitutes portable
dense refinement and a point MLP for unavailable original SparseConv/voxel code. ++ adds
continuous selected-pixel weights, validity-aware modality fusion, depth entropy/point
density inputs, modality dropout and optional bounded geometric variance. Both include
an independent image-space instance head. These are documented engineering changes.

## Architecture

```mermaid
flowchart LR
  RGB --> Backbone[ResNet34 + FPN]
  Backbone --> Image[Image AMPM / ERA / 2D head]
  Backbone --> Lift[SFM: bounded top-k camera-Z lift]
  Image --> Lift
  Calibration --> Lift
  LiDAR[Optional synchronized LiDAR] --> Points[Point encoder / BEV scatter]
  Lift --> Fusion[Reference concat or reliability fusion]
  Points --> Fusion
  Fusion --> AMPM --> ERA --> Head[BEV occupancy / embeddings / offset / height]
  Head --> Lanes[Metric 3D lane instances]
```

For default input B×3×320×800, ResNet34/FPN produces B×128×40×100. Default BEV is
B×128×160×48 for forward x=0–80 m, lateral y=±12 m and 0.5 m cells. Standard camera
axes are right/down/forward; ego axes are forward/left/up. Depth is camera Z.

SFM uses Xego=R(z K^-1[u,v,1])+t and normalized scatter-add. ++ fusion computes
F=wc Fc+wl Fl with invalid modalities masked before softmax; all-missing cells have
zero weights and explicit validity. AMPM uses constrained GAP/GMP mixing and per-sample
dynamic kernels over three receptive fields. All branches execute. ERA uses directional
and channel attention with residual projection. The [architecture specification](docs/architecture.md)
defines equations, shapes, masks and all implementation deviations.

## Repository and installation

```text
R1/
  CODEX_MASTER_COMMAND.md     private supplied command, kept local
  COMMAND_LOG.md             local execution records
  SA-Net/
    src/sanet/               geometry, models, data, losses, engine, metrics, CLI
    app.py                   offline Streamlit interface
    configs/                 reference, ++, synthetic and real-data smoke settings
    tests/                   CPU synthetic fixtures and optional CUDA parity
    scripts/                 Windows setup, launch, download and verification
    docs/                    audit, architecture, data cards, reproduction, results
    .venv/                   local environment, not committed
  data/                      licensed raw data and generated synthetic fixtures
  runs/                      checkpoints, logs, predictions, reports, TensorBoard
  cache/                     configurable dependency/model/plot caches
```

Use Python 3.11–3.13 and sufficient RAM/disk for the selected data. CPU is supported;
training a full ResNet34 benchmark on CPU may be impractical. A supported CUDA PyTorch
build is optional. The tested Windows environment uses CPU wheels; the detected local
Quadro P620 is not used for training. Exact package versions are recorded in
[the Windows CPU lock file](requirements-lock-windows-cpu.txt).

From a checkout under the resolved Desktop/R1/SA-Net:

```powershell
powershell -File scripts/setup.ps1
.\.venv\Scripts\Activate.ps1
python -m sanet.cli doctor
python -m pytest -q
```

Portable installation without the Windows script:

```bash
python -m venv .venv
# Activate .venv using your platform's command.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[app,dev,download]'
```

`weights=None` avoids implicit pretrained-backbone downloads. No pretrained road model
is bundled. Never load an untrusted checkpoint; the loader uses PyTorch's restricted
`weights_only=True` mode. Raw data, private documents and binary checkpoints are excluded.

## Datasets

[Dataset cards](docs/dataset_cards.md) provide official links, formats, licenses and
coordinate conventions. CULane and OpenLane-v1 have native adapters; other datasets
require explicit conversion to the validated JSONL contract. No claim of verified native
support for all five paper datasets is made.

```powershell
python -m sanet.cli prepare --config configs/synthetic.yaml
python -m sanet.cli prepare --config configs/culane.yaml
python -m sanet.cli prepare --config configs/openlane.yaml
```

Real-data commands require licensed data first. `prepare` fails clearly if files are
missing or corrupt. It counts valid samples, checks duplicates/split overlap/calibration
and writes a validation report. No test data is used for training or tuning. Official
splits are preserved; custom splits must hold out whole sequences.

The included bounded CULane downloader was used for an initial small real-data experiment:

```powershell
python scripts/download_culane_subset.py --root ../data/culane-subset --max-mib 64 --samples-per-split 8 --allow-train-holdout
python -m sanet.cli prepare --config configs/culane_smoke.yaml
```

This downloads at most 64 MiB of one official image archive, its small split list and
the approximately 38 MiB corrected-annotation archive. If no
official validation images are in the prefix, it builds a separate sequence holdout
from original training data and records that fact. It is not a representative benchmark.
CULane data/overlays stay local because its license forbids dataset redistribution.
OpenLane requires upstream Waymo access/terms; that registration is not performed here.

## Training and resume

| Configuration | Backbone / width | Image size | Epoch plan | Physical batch × accumulation | LR | Purpose |
|---|---|---|---:|---|---:|---|
| reference.yaml | ResNet34 / 128 | 320×800 | 36 | 2×16 | 6e-4 | Recovered CULane schedule; documented substitutions |
| culane.yaml | ResNet34 / 128 | 320×800 | 50 | 2×8 | 3e-4 | Proposed image-only ++ experiment |
| openlane.yaml | ResNet34 / 128 | 320×800 | 30 | 2×8 | 3e-4 | Proposed calibrated camera 3D experiment |
| synthetic.yaml | tiny / 16 | 64×160 | 3 | 2×1 | 1e-3 | Generated integration fixture |
| culane_smoke.yaml | ResNet34 / 16 | 64×160 | 1 smoke | 2×1 | 3e-4 | Small real-data integration check |

Proposed AdamW weight decay is 1e-4, seed 42, cosine schedule with configurable warmup,
gradient clipping, supported-GPU AMP and validation early stopping. Default ++ loss
weights are 1 each for occupancy/embedding/offset/height/segmentation and .2 depth;
the added image embedding term has weight 1. Reference recovered weights are
2/.5/4/1/.5/.5; normalization and image-head extensions are explicit deviations.

```powershell
python -m sanet.cli train --config configs/synthetic.yaml --epochs 1 --smoke --run-dir ../runs/synthetic-smoke
python -m sanet.cli train --config configs/culane_smoke.yaml --epochs 1 --smoke --run-dir ../runs/culane-real-smoke
python -m sanet.cli train --config configs/culane.yaml
python -m sanet.cli train --config configs/openlane.yaml
python -m sanet.cli train --config configs/culane.yaml --resume ../runs/ACTUAL/last.pt
```

`--smoke` performs one training batch and at most one epoch, followed by validation;
it does not imply a complete pass over training data. Use a fresh run directory for
new runs. Resume retains the original planned epoch budget and validates the manifest
hash and architecture. Checkpoints store optimizer/scheduler/scaler/random states;
logs record actual optimizer steps, epochs, physical batch and resolved configuration.
TensorBoard logs, CSV and JSONL are written in the run directory. Full benchmark
training requires available data/compute and a confirmed resource budget.

## Evaluation and benchmarking

```powershell
python -m sanet.cli evaluate --config configs/openlane.yaml --checkpoint ../runs/ACTUAL/best.pt --split val
python -m sanet.cli benchmark --config configs/openlane.yaml --checkpoint ../runs/ACTUAL/best.pt
python -m sanet.cli report --run-dir ../runs/ACTUAL
```

`evaluate` currently reports labeled **pixel diagnostics**, not official lane-instance
or geometric scores. Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN),
with zero denominators returning zero. Counts aggregate before division (micro).
Official CULane line-IoU and OpenLane geometric matching are separate external steps;
[reproduction instructions](docs/reproducibility.md#official-evaluation) give exporters,
official evaluator links and the raw-output capture wrapper. OpenLane hidden test
labels are not assumed available. ONCE matching/export remains future work.

Benchmarks use batch one, explicit warmup/repetitions and CUDA synchronization when
applicable. They save median/p95, FPS, parameter count, exact shape and hardware.
The timed scope is model forward only, camera-only even for a calibrated 3D benchmark;
it excludes preprocessing and lane decoding. UI latency is separately end-to-end.
CPU peak memory and FLOPs are explicitly unmeasured.

## Measured results and figures

See the generated [verification report](docs/verification.md) and
[run artifacts](docs/results). Every measured number comes from saved JSON/CSV/logs.
No manuscript number is presented as this implementation's output. Full CULane,
OpenLane and other official test metrics, matched ablations, three-seed mean/std,
weather subsets and calibrated uncertainty coverage remain **Not run**.

Figures use generated synthetic samples or actual saved run histories. Private paper
figures and licensed real road images are not copied into the public repository.
Synthetic predictions are not reliable lane detections and may be empty or inaccurate.

![Synthetic run history](docs/results/synthetic-three-epochs/curves.png)

Recorded synthetic losses and pixel diagnostics; full provenance is in the verification report.

## Real-image development pilot

The [development pilot report](docs/development_pilot.md) records the continuation beyond
the initial smoke checks. It uses 64 training, 16 validation and 16 held-out images
from already downloaded official TRAIN data, with sequence separation. These are
custom development splits, not the official CULane validation/test partitions.

The new `loss.image_resolution: input` mode upsamples predictions to the labeled image
instead of shrinking thin lane targets away. Historical configurations retain the
legacy feature-resolution protocol. New pixel metrics are labeled with their
resolution, target width and threshold and must not be compared directly with old smoke scores.

`configs/culane_balanced.yaml` uses explicit ImageNet-1K V1 ResNet34 initialization,
foreground BCE weight 20, 96×256 images and ten epochs. The initial random/unweighted
trial is preserved as a failed/partial development experiment. Generic pretrained
weights are fetched only by explicit training initialization, cached under R1, and
recorded by URL/SHA256; loading a complete checkpoint remains offline.

```powershell
python scripts/prepare_local_pilot.py
python scripts/run_pilot.py --recipe balanced --max-minutes 20
python scripts/pilot_report.py
```

The fixed matrix contains three full-model seeds and matched seed-42 image-path
ablations. The held-out development test is opened once after validation-only checkpoint
selection, with threshold 0.5 fixed. The app selects that local checkpoint when present
and labels it image-only and unvalidated for real roads. Calibrated real 3D training
remains unfinished.

## Full benchmark continuation

The [full benchmark report and commands](docs/full_benchmark.md) describe the new
stride-four FPN, track decoder, deterministic augmentation, mid-epoch recovery,
official validation selection and locked test evaluation pipeline.
The authors' native CULane evaluator now builds locally and passes five generated
fixtures. A separate CUDA 11.8 environment runs the P620 successfully; the full-size
GPU execution smoke completed with finite loss.

**2026-12-11 snapshot: full training 0/50 epochs; official test not evaluated.** Dataset acquisition is
blocked by Google Drive quota and a saved browser policy denying the official
Baidu mirror. Partial downloads are preserved. The measured resource profile
projects about 65.5 days of training compute on this GPU, excluding loading and
validation. [Setup artifacts](docs/results/culane-full-setup/status.json) record
actual state. Proposed accuracy changes require measured lane-instance validation;
they are not presented as a completed accuracy improvement.

The completed [ten-epoch resolution check](docs/results/culane-resolution-check/README.md) improved native lane F1 from 0 to **0.361111** on the same 16 custom validation images (TP 13, FP 2, FN 44; selected epoch 10). Recall remains 22.8%. This is a development result. The full official benchmark remains untrained and unevaluated. Observed training intervals averaged 0.454 images/s, projecting about 113.3 days for the full 50-epoch training budget before validation; this is a small-workload projection, not a measured full-run duration. The application prefers this completed local selection when available.


## Offline application and exports

```powershell
powershell -File scripts/launch-app.ps1
# Or:
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL shown by Streamlit. Choose a local checkpoint and CPU/supported GPU,
upload a recorded image/video, set a threshold and run inference. The generated demo
checkbox uses a local synthetic sample after fixture preparation. The app displays
latency, lane counts, missing-sensor warnings, annotated image, BEV and interactive 3D
when calibration is available. It exports JSON/CSV and annotated image/video; video
frame prediction files are retained under R1/runs/ui-video/frames.

![Actual offline application execution](docs/figures/application-results.jpg)

The screenshot shows an executed synthetic smoke prediction and export controls.

```powershell
python -m sanet.cli infer --checkpoint ../runs/synthetic-smoke/best.pt --input ../data/synthetic/synthetic_6.png --output ../runs/demo
python -m sanet.cli infer --checkpoint ../runs/ACTUAL/best.pt --input recorded.mp4 --output ../runs/video-demo
python -m sanet.cli infer --checkpoint ../runs/ACTUAL/best.pt --input frame.png --calibration calibration.json --lidar points.npy --output ../runs/fused-demo
```

Calibration JSON must contain `image_size: [original_height, original_width]`, `K`
and `T_ego_camera`. LiDAR must be synchronized with the specific image and expressed
as Nx4 ego-frame metres/intensity. Static video calibration is supported; per-frame
clouds/calibration use `infer-manifest` rather than one cloud reused over a video.
Without calibration, metric 3D is disabled. JSON includes schema version, image/ego
coordinate frame, confidence, validity, warnings and uncalibrated variance where
applicable. The UI never starts training.

## Tests, troubleshooting and limitations

```powershell
python -m ruff check .
python -m pytest -q
python scripts/run_verification.py
```

The verification runner creates fixed named run directories; rerun using fresh names
or preserve completed artifacts and use CLI commands individually. CPU CI uses only
generated fixtures and does not download restricted data. Tests cover projection,
BEV bounds, depth z-buffering, empty clouds, missing/all-invalid modalities, top-k,
dynamic-kernel gradients, ERA broadcasting, empty/missing labels, instance decoding,
metric fixtures, sequence splitting, adapters, checkpoint/image/video integration,
one-batch overfit and Streamlit execution. CUDA parity is skipped when unavailable.

If imports fail, activate the project environment and rerun setup. If CUDA is unavailable,
use `device: cpu`; do not install a CUDA build solely from the driver version string.
Missing manifests require licensed data and `prepare`. Calibration errors must be fixed
in the data, not bypassed. Out-of-memory conditions require smaller image/feature/grid
sizes and physical batch, with the changed settings recorded as a new experiment.

Limits: one front camera, dense bounded BEV, point MLP instead of native sparse voxels,
soft routing executes all branches, greedy lane grouping, unknown OpenLane category,
frame-wise video, no proven real-weather robustness, no pretrained road checkpoint and
no calibration of geometric uncertainty. Full model ablations, optional temporal
fusion and official protocol runs are explicit follow-up work.

## Citations, license and contributions

[NOTICE](NOTICE.md) attributes ResNet, SparseFusion, BANet, BEV-LaneDet and the benchmark
datasets and explains licensing status. No third-party model/evaluator source is
vendored. The previously empty repository has no author-selected source license yet;
the owner should select one before a licensed release. Dataset licenses still apply.

Contributions should include a reproducible config, task/coordinate contract, focused
checks and raw evaluator provenance for any new score. Do not submit raw datasets,
credentials, private manuscripts or large checkpoints. Keep the reference and ++
variants distinct and compare them under the same split/training budget/evaluator.
