# Reproduction and experiment boundaries

Use Python 3.11–3.13; the tested local environment is Python 3.12 on Windows.
`requirements-lock-windows-cpu.txt` records the actual installed versions. Linux CI
resolves the package constraints independently and does not assert Windows-wheel identity.
CPU PyTorch is selected intentionally. The local Quadro P620 has 4 GB VRAM, but this
environment has no CUDA-enabled PyTorch; GPU training/parity is not claimed. Do not
infer device support from nvidia-smi's driver CUDA maximum. No system packages changed.

All data, caches, local environment and outputs live under the user's resolved Desktop/R1
after synchronization. The first PyTorch install used the default pip cache; subsequent
fetches explicitly use R1/cache. Private master instructions and command logs are local to R1,
outside the public checkout. Commands can be replayed from README and PowerShell scripts.
`scripts/run_verification.py` records exact executable arguments, UTC timestamps, return
codes and bounded log references without recording credentials.

Training fixes Python/NumPy/PyTorch seeds, uses deterministic cuDNN settings and a seeded
DataLoader. CPU scatter is tested; GPU scatter may have nondeterministic reduction order.
Worker count is zero. There is no test-set tuning. Different platform/library versions
can still cause numeric differences.

Checkpoint format 1 saves model, optimizer, scheduler, scaler, completed epoch, best score,
early-stopping counter, optimizer-step count, torch/loader/CUDA random states, resolved
configuration and manifest hash. Resume is epoch-boundary based: reload last.pt with the
same planned epoch budget, model and unchanged manifest. Atomic replacement protects
completed checkpoints; an interrupted in-progress epoch resumes from the prior completed
epoch. Changing the epoch budget is rejected because it changes the cosine schedule.

Early stopping uses the explicitly labeled validation pixel F1 until an official lane
evaluator is configured. This is a development diagnostic, not a lane benchmark. Batch
accumulation handles a partial final group and clips gradients before updates. Effective
batch size does not reproduce BatchNorm statistics of the manuscript's physical batch 32.

## Official evaluation

`evaluate` computes micro **pixel** precision/recall/F1 at the model output resolution,
retains TP/FP/FN and loss, and writes `official_lane_metrics: Not run`. Empty denominators
give zero. It does not compute CULane line-IoU F1 or OpenLane geometric matching.

Use `infer-manifest --official-format culane` to export full-resolution `.lines.txt`
files, then build and run the [official SCNN evaluator](https://github.com/XingangPan/SCNN/tree/master/tools/lane_evaluation)
with the matching official lists, lane width 30 pixels and documented IoU threshold.
Both .5 and .75 may be separately evaluated with raw outputs saved. The evaluator
requires native build dependencies not installed by this project.

For OpenLane-v1, export `--official-format openlane`, then use the
[official evaluation kit](https://github.com/OpenDriveLab/OpenLane/tree/main/eval/LANE_evaluation).
Predictions contain vehicle-frame XYZ; category 0 is unknown, so category-accuracy
claims are unavailable. Check coordinate/version conventions against your download
before scoring. ONCE needs its own future exporter/protocol, not the OpenLane exporter.

The `official-evaluate` wrapper executes the explicit command argument list without a
shell, records supplied evaluator Git version, return code, stdout and stderr. It
preserves failures; it does not reinterpret every successful process as valid metrics.
Example after installing the official native binary:

```powershell
python -m sanet.cli infer-manifest --config configs/culane.yaml --checkpoint ../runs/REAL/best.pt --split test --output ../runs/REAL/culane-pred --official-format culane
python -m sanet.cli official-evaluate --output ../runs/REAL/official.json --evaluator-version ACTUAL_EVALUATOR_COMMIT -- path/to/evaluate -a ../data/culane -d ../runs/REAL/culane-pred -i ../data/culane -l ../data/culane/list/test.txt -w 30 -t 0.5 -o ../runs/REAL/raw.txt
```

`ACTUAL_EVALUATOR_COMMIT`, `REAL` and the executable path are user-specific placeholders,
not completed experiments. Keep official category, lane-instance and geometric metrics
separate from pixel diagnostics.

## Remaining experiments

Full CULane/OpenLane training, matched baseline/module ablations, three-seed mean/std,
official test matching, weather/occlusion subsets, sensor-loss stress evaluation,
calibration perturbations, geometric uncertainty coverage and temporal jitter are Not run
unless a specific recorded artifact says otherwise. Unit fixtures prove handling of
these interfaces, not robustness on real roads. FLOPs and CPU peak memory are unmeasured;
model latency excludes preprocessing/decoding and states its exact shape/hardware.

The implementation deliberately omits multi-view cameras, hard expert skipping, temporal
fusion, a category prediction head, native sparse convolution and vehicle actuation.
These require further research or integration rather than undisclosed substitutes.

## Continued development protocol

`configs/culane_balanced.yaml` switches only the new experiment to input-resolution
image supervision and fixed foreground BCE weight 20. The historical default remains
`feature`; metrics produced under the two resolutions are incompatible. Evaluation
records include resolution, image dimensions, raster width, threshold and aggregation.
These remain pixel diagnostics rather than official CULane lane matching.

Explicit `model.initialization: imagenet1k_v1` initializes the ResNet34 stem/stages
from torchvision's ImageNet-1K V1 weights only when starting new training. Constructors
and checkpoint reloads use `weights=None`; an existing checkpoint never needs a network
fetch. Initial weight URL, full SHA256 and byte size are stored in run provenance.
This changes the training recipe and is not a recovered manuscript setting.

The new pilot compares three full-model seeds and single-seed matched AMPM/ERA image
ablations with the same initialization, data and epoch budget. It does not exercise SFM
or measure real 3D/fusion behavior. One validation-selected full-model checkpoint is
evaluated once on a custom sequence-held-out set at the fixed 0.5 threshold. PR curves
use validation only and do not adjust the held-out operating point.

Run creation now rejects existing artifacts before writing metadata. Resume rejects
changed objectives, batch/schedule settings, input size, seed, smoke mode, manifest,
architecture or inconsistent history/checkpoint counters. An exact epoch-boundary
resume regression compares all final model tensors with uninterrupted training.
An interrupted epoch restarts from its last complete checkpoint; if interruption falls
between history and checkpoint writes, the mismatch is reported for manual inspection.
