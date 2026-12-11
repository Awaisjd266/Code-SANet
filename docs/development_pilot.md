# Real-image development pilot

This is a small development experiment, not an official CULane benchmark or a reproduced manuscript result.

Checks: **56 passed, 1 CUDA-only skipped**. Clean packaged inference: **Passed**.

## Protocol

Existing local CULane archive prefix supplied 240 usable image/label pairs. We selected 64 training, 16 validation and 16 held-out images by deterministic sequence hashing, with 64/16/14 distinct sequences and no cross-split overlap. All come from the official TRAIN partition; these are custom development splits. The partial archive is not representative of the full dataset.

Each final run uses 96×256 images, 3-pixel target lines at that resized resolution, a stride-8 ResNet34/FPN with width 16, input-resolution bilinear logit/embedding supervision, positive BCE weight 20 plus Dice, AdamW LR 3e-4, physical batch 4, 10 planned epochs and threshold 0.5. The three full-model seeds are 42/43/44. Seed-42 ablations use identical data, schedule and ImageNet initialization. These are image-path AMPM/ERA ablations; SFM and real LiDAR/3D are not exercised.

Backbone initialization explicitly uses [torchvision ResNet34 ImageNet-1K V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html). The cached file's URL, SHA256 and size are recorded in each provenance JSON. It is generic image-classification pretraining, not a pretrained lane model. Reloading a complete checkpoint works offline.

The initial random/unweighted trial showed falling loss with foreground collapse on validation. It was interrupted before any held-out test evaluation; its completed/partial histories are preserved under [initial-random](results/culane-pilot/initial-random). Positive weighting and initialization were changed using training/validation evidence only. This recipe comparison changes multiple factors and does not isolate their effects.

## Recorded validation results

| Run | Epochs | Steps | Best epoch | Pixel P | Pixel R | Pixel F1 |
|---|---:|---:|---:|---:|---:|---:|
| [full-seed42](results/culane-pilot/full-seed42/evaluation_val.json) | 10/10 | 160 | 7 | 0.146085 | 0.764750 | 0.245310 |
| [full-seed43](results/culane-pilot/full-seed43/evaluation_val.json) | 10/10 | 160 | 9 | 0.141170 | 0.826731 | 0.241160 |
| [full-seed44](results/culane-pilot/full-seed44/evaluation_val.json) | 10/10 | 160 | 10 | 0.144288 | 0.616087 | 0.233817 |
| [baseline-seed42](results/culane-pilot/baseline-seed42/evaluation_val.json) | 10/10 | 160 | 4 | 0.124243 | 0.781900 | 0.214415 |
| [ampm-seed42](results/culane-pilot/ampm-seed42/evaluation_val.json) | 10/10 | 160 | 9 | 0.137242 | 0.777798 | 0.233316 |

Full-model validation pixel F1 mean = **0.240096**, sample standard deviation (ddof=1, three seeds) = **0.005820**. Best-validation-epoch selection makes these development scores optimistic; no confidence interval or benchmark rank is inferred.

## Held-out development test

Selected **full-seed42** using validation only. Evaluated once on 16 held-out images at the unchanged threshold 0.5: TP=6633, FP=44117, FN=2919; pixel precision=0.130700, recall=0.694410, F1=0.219993. No threshold was tuned on test. These are pixel metrics on resized raster targets, not official 30-pixel lane-IoU matching, geometric accuracy, or performance on the full official test set.

![Executed pilot comparison](results/culane-pilot/comparison.png)

Three-seed histories, single-seed matched ablations and a validation-only PR curve, generated from recorded predictions. The PR curve did not change the locked test threshold.

## Runtime

CPU, four threads, batch one, 96×256 input, 5 warmups and 30 measured model-forward iterations. No preprocessing/decoding is timed; peak memory and FLOPs remain unmeasured.

| Seed-42 path | Median ms | p95 ms |
|---|---:|---:|
| baseline-seed42 | 38.845 | 48.388 |
| ampm-seed42 | 39.257 | 51.009 |
| full-seed42 | 38.182 | 47.304 |

## Use and remaining work

The local app defaults to the validation-selected pilot checkpoint when its selection file exists. It labels the model image-only and unvalidated for real roads. Adding calibration does not activate untrained 3D heads. Checkpoints, raw images and CULane overlays stay local; only metrics and permitted synthetic/UI figures are published.

![Executed pilot interface](figures/application-pilot.jpg)

Actual UI execution with the selected real-image development checkpoint on a generated synthetic fixture. It reports zero lane instances on this out-of-domain fixture, a failure example. The screenshot demonstrates checkpoint labeling and export controls; its single observed latency is distinct from repeated model-only timing.

Full-size benchmark training/evaluation, real calibrated 3D data, sensor fusion experiments, weather generalization and official lane-instance scoring remain Not run. The small partial-archive study does not establish usable road performance or superiority of the proposed modules.

Reproduce after preparing licensed data:

```powershell
python scripts/prepare_local_pilot.py
python scripts/run_pilot.py --recipe balanced --max-minutes 20
python scripts/pilot_report.py
```

Preparation refuses to overwrite an existing manifest. Orchestration preserves completed runs and rejects changed configuration/data. New experiments require new destinations or an explicitly documented recipe.

A later [higher-resolution development check](results/culane-resolution-check/README.md) uses the native CULane lane evaluator on the same custom validation images. Its lane scores are separate from the pixel diagnostics in this report.
