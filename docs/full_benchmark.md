# Full CULane benchmark continuation

As of 2026-12-11, the full benchmark is **not completed**. The official dataset is not fully available
locally: Google Drive reported `Quota exceeded`, and the browser permission gate
denied access to the authors' Baidu mirror even after authorization in chat.
Partial downloads are preserved. No official test score or accuracy improvement
has been claimed from incomplete training.

The [authors' dataset page](https://xingangpan.github.io/projects/CULane.html) defines
88,880 training, 9,675 validation and 34,680 test images. Its noncommercial license
prohibits redistribution of images and modified images. Raw images, overlays,
archives and checkpoints remain outside this repository.

## Implemented recipe and selection

`configs/culane_full.yaml` specifies 320×800 input, ImageNet-initialized ResNet34,
64-channel FPN with stride four, AMPM and ERA, effective batch 16 (4×4 accumulation),
AdamW at 3e-4, 50 epochs, deterministic photometric augmentation, full-resolution
segmentation supervision and embedding supervision. Foreground weight four and an
initial foreground probability of .05 address the previous pilot's excessive
false positives. These are proposed engineering settings, not recovered manuscript
parameters, and require measured validation before claiming better accuracy.

The track decoder associates row runs one-to-one, filters short fragments, fits a
quadratic within each observed extent, and retains at most four lanes. Legacy
checkpoint architectures and their default decoder remain available.

Every epoch is selected by **official validation lane F1 at IoU .5**. After training
finishes, thresholds .35/.5/.65 are compared on validation only; ties prefer .5.
The selected model and threshold are locked before a single test prediction export.
The same export is scored at IoU .5/.75 and on the nine official scenarios.
The script refuses incomplete partitions, incomplete training budgets, missing
prediction files, changed configuration/manifest, and unavailable native evaluators.
It never substitutes pixel scores for lane-instance scores.

## Native evaluator

The authors' [SCNN evaluator](https://github.com/XingangPan/SCNN/tree/b9bf3b7bb27cf024ad0ce044833ea89459a1f2c9/tools/lane_evaluation)
is pinned to commit `b9bf3b7bb27cf024ad0ce044833ea89459a1f2c9`.
Only its optional GUI is disabled for the local headless build. Counter, Hungarian
matching, rasterization and spline source files are unchanged and hashed. The
wrapper runs lane width 30, image dimensions 1640×590, and the original strict IoU
comparison. Native output is retained. TP/FP/FN-derived metrics use zero for a zero
denominator because the original executable can produce NaN for empty matches.

The Windows build uses portable WinLibs GCC 14.2.0, OpenCV 4.10.0 core/imgproc and
OpenMP. Five generated native fixtures passed, including duplicate detection
penalties and curved lanes. These validate the integration, not benchmark accuracy.

```powershell
# Supply the pinned SCNN checkout and a built OpenCV core/imgproc configuration.
python scripts/build_culane_evaluator.py --scnn ../external/SCNN --opencv ../tools/opencv-build --output ../tools/culane-evaluator --compiler ../tools/mingw64/bin/g++.exe
python scripts/verify_culane_evaluator.py --executable ../tools/culane-evaluator/build/evaluate.exe --output ../runs/native-fixtures
```

## GPU verification and runtime

The local Quadro P620 (4 GB, sm_61) runs torch 2.7.1+cu118 and torchvision
0.22.1+cu118. A 320×800 resource profile measured 0.786 images/s at batch four in
float32, with peak allocated memory 1.37 GB. AMP was slower on this GPU, so this
recipe disables AMP. These short synthetic timings exclude loading and validation.
The arithmetic projection for 50×88,880 images is approximately **65.5 days of
training compute**, before validation and data acquisition. Actual sustained
throughput and duration have not been measured. No paid cloud service was started.

A generated-data GPU smoke run completed one optimizer step with finite loss.
It provides execution evidence only, with no road accuracy claim. Resource and
native-fixture artifacts are in [the setup results](results/culane-full-setup).

## Acquisition, execution and recovery

Keep data under `../data/culane`, outside Git. The official Baidu archive's two
`driver_23_30frame` parts must extract into the same folder. Apply corrected training
annotations last. Google acquisition is resumable, validates response ranges and
size, verifies gzip CRC, checks archive paths, records hashes, and removes only its
verified temporary image archives to conserve disk. A quota denial stops acquisition.

```powershell
.\scripts\setup_gpu.ps1
python scripts/download_culane_full.py --root ../data/culane
# For archives manually obtained from the official Baidu or Google mirror:
python scripts/import_culane_archives.py --archives ../data/culane/downloads
.\scripts\train_full.ps1 -Background -PublishResults
# Optional Google acquisition before training:
.\scripts\train_full.ps1 -Download -Background -PublishResults
```

The manual importer recognizes both Baidu `driver_23_30frame_part1/part2` archives.
It records observed SHA256/size and verifies complete gzip streams; authors' mirror
archives can be packaged differently. `--strict-google-sizes` requires exact Google
inventory sizes. Inputs are preserved by default. To conserve disk, the explicit
`--remove-verified-archives` option removes each verified image archive after its
contents are extracted and a completion record is saved. The initial free space
does not accommodate keeping every archive plus every extracted image indefinitely.

`train_full.ps1` uses the separate `../gpu-venv` environment. Do not run the
full recipe with the CPU environment. It is an explicit long-running process;
closing the terminal does not stop a background launch, but sleep, shutdown and
power loss interrupt it. No persistent OS settings or scheduled task is installed.
To stop, interrupt its foreground process or terminate the recorded background
process ID. Relaunch the same command to resume the existing run.

Inspect `../runs/culane-full-seed42/pipeline_status.json`, `progress.json`,
`history.jsonl`, `stdout.log` and `stderr.log`. Checkpoints include optimizer,
scheduler, scaler, sampler position, losses, RNG state and completed history.
They are written atomically every 100 optimizer steps and at each epoch end.
A content digest binds image/LiDAR bytes as well as the manifest; resuming rejects
changed data and a changed official evaluator executable.
A process lock prevents concurrent writers. Generated-data regression tests require
mid-epoch resume to match uninterrupted model tensors exactly.

`-PublishResults` explicitly enables automatic publication of abstract metrics and
epoch history after completed training/evaluation. It checks the authorized repo
and feature branch, requires a clean tree and runs the publication scanner. It
does not upload images or checkpoints, merge a PR, or force push. A publication
failure preserves results locally for retry.

## Development validation

`scripts/run_resolution_check.py` exercises the higher-resolution recipe on the
existing **64 training / 16 validation** custom development split. It trains ten
epochs, uses the native evaluator on that validation subset and leaves both test
partitions unopened. Its results must be labeled development validation, never
full CULane benchmark performance or an isolated architectural ablation.

The completed check selected epoch 10 at lane F1 **0.361111** (TP 13, FP 2, FN 44). The previous application checkpoint scored zero on the same validation list. Recall is 22.8%. The recipe changes multiple settings and this comparison does not isolate their individual effects. [Measured results, native counts and curves](results/culane-resolution-check/README.md) contain provenance.

Observed real development training intervals averaged 0.454 images/s, projecting approximately 113.3 days for 50 full training epochs before validation. This workload was slower than the initial short synthetic profile. Neither projection measures a completed full benchmark. Full training remains 0/50 epochs, blocked by dataset access.
