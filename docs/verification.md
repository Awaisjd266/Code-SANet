# Executed verification

This records the initial acceptance snapshot. See the [continued real-image pilot](development_pilot.md)
for the latest implementation checks and measured development experiments.

CPU tests: **48 passed, 1 skipped** (13.49 s). Skipped check: optional CUDA parity; CPU-only PyTorch build.

Clean-environment packaged smoke: **Passed**.

Windows 11; Python 3.12.0; CPU PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu; 68,458,729,472 bytes reported RAM. Detected NVIDIA Quadro P620 4 GB is unused.

These are implementation/integration checks. Full benchmark training and official lane-instance/geometric evaluation: **Not run**.

## Recorded training

| Run | Type | Planned/completed epochs | Optimizer steps | Train loss, first → last |
|---|---|---:|---:|---:|
| [synthetic-smoke](results/synthetic-smoke/summary.json) | synthetic; one-batch smoke | 1/1 | 1 | 7.769692 → 7.769692 |
| [synthetic-three-epochs](results/synthetic-three-epochs/summary.json) | synthetic | 3/3 | 6 | 7.197068 → 5.050159 |
| [culane-real-smoke](results/culane-real-smoke/summary.json) | real CULane subset; one-batch smoke | 1/1 | 1 | 3.848063 → 3.848063 |

The smoke epoch processes **one training batch**, not the entire split. Synthetic data: 4 train / 2 validation / 2 test. Real data: 8 train / 8 sequence-held-out development samples / 0 test; all 16 originate from the official CULane training split. Data validation: zero exclusions, duplicate images or sequence overlaps.

## Measured pixel diagnostics

Values below are proportions at model output resolution, **not official lane F1**.

| Run | Split / images | TP / FP / FN | Precision | Recall | Pixel F1 |
|---|---|---|---:|---:|---:|
| synthetic-three-epochs | test / 2 | 25 / 867 / 15 | 0.028027 | 0.625000 | 0.053648 |
| culane-real-smoke | val / 8 | 17 / 723 / 17 | 0.022973 | 0.500000 | 0.043928 |

The very low precision/F1 and the example's incorrect overlay show that these short runs have not learned a useful road detector. Do not infer manuscript performance, sensor robustness or real 3D accuracy from them.

## Recorded latency

Batch 1, 64×160 RGB, 2 CPU threads, 5 warmup + 30 measured iterations; model forward only, camera-only path, no preprocessing/decoding. Measurements were taken on a shared desktop and include ordinary scheduling variation.

| Run | Median ms | p95 ms | FPS from median | Total model parameters |
|---|---:|---:|---:|---:|
| synthetic-three-epochs | 13.466 | 16.398 | 74.259 | 39259 |
| culane-real-smoke | 88.535 | 140.505 | 11.295 | 21337851 |

Total parameter counts include dormant heads on the 2D path. CPU peak memory and FLOPs: Not measured. These shapes/backbones/protocols differ from the paper.

## Figures from executed artifacts

![Synthetic run curves](results/synthetic-three-epochs/curves.png)

Three recorded synthetic epochs; no interpolated/fabricated history. [JSONL](results/synthetic-three-epochs/history.jsonl), [CSV](results/synthetic-three-epochs/history.csv).

![Real-data smoke history](results/culane-real-smoke/curves.png)

One real-image optimizer step; the single-point trace is not a convergence curve.

![Actual synthetic failure example](figures/synthetic-prediction.png)

Synthetic ground-truth-looking painted lines and an incorrect predicted orange lane. This is a failure example from an executed smoke checkpoint, not reliable detection.

![Synthetic BEV and metric 3D](figures/synthetic-bev-3d.png)

Actual calibrated synthetic inference (three-epoch checkpoint); dashed curves are generated truth. The disagreement is a failure case, not measured real 3D accuracy. [Prediction JSON](results/synthetic-three-epochs/calibrated-prediction.json).

![Executed app inputs](figures/application.jpg)

![Executed inference and exports](figures/application-results.jpg)

Actual local browser execution using the synthetic fixture. Screenshot latency is one end-to-end UI observation, distinct from the repeated model-only benchmark.

## Status and blockers

Implemented/tested: reference/++ modules, calibrated geometry, native CULane/OpenLane adapters, task losses, training/resume, diagnostic evaluation, official-format exporters, offline UI, image/video inference, JSON/CSV/media export and CPU CI workflow.

Trained: generated fixture (3 epochs), synthetic smoke (1 step), real CULane subset smoke (1 step). Metric 3D is tested/trained only synthetically.

Not run: full 36/50-epoch CULane or 30-epoch OpenLane plans; official evaluators; full benchmark test sets; paired real multimodal training; three-seed ablations; scenario robustness; uncertainty calibration; temporal refinement. Full CULane is not downloaded; OpenLane needs upstream access/terms. CUDA-enabled training has not been established for the detected GPU. No broad source license selected.

Local checkpoints/logs remain in R1/runs. Each run's provenance JSON records its actual local source commit, seed and manifest SHA256. Source publication may add report/documentation commits afterward; historical run identities are preserved.
