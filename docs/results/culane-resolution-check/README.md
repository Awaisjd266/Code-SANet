# Higher-resolution development check

Custom development validation from official TRAIN data; not full benchmark.

Ten completed epochs, seed 42, 160 optimizer steps. Neither test partition was evaluated in this check.
Selected checkpoint epoch: 10; selection: maximum native lane F1 on these 16 validation images, fixed threshold .5.

| Recipe | TP | FP | FN | Precision | Recall | Lane F1 |
|---|---:|---:|---:|---:|---:|---:|
| Previous pilot checkpoint | 0 | 0 | 57 | 0.000000 | 0.000000 | 0.000000 |
| Higher-resolution recipe | 13 | 2 | 44 | 0.866667 | 0.228070 | 0.361111 |

The official authors' executable scored both outputs at lane width 30, image size 1640×590 and IoU .5.
The validation list hashes match. The recipe comparison changes several settings and does not isolate an architectural cause.
Pixel scores across resolutions are not directly comparable. Small-sample validation does not establish full benchmark accuracy.

![Recorded development curves](curves.png)

Observed training intervals: 0.454 images/s; projected full 50-epoch training compute: 113.3 days, excluding validation.
This projection uses a small development workload and is not a measured full-run duration.

Training source commit: `76dde943939a24499d6ef043e0bc9bff0e0097ea`. Manifest SHA256: `0eb75f5215dc214f0264f79efa637bd6ee02d47068ed0bd32fdf5b0048a51389`.
Checkpoints, per-image predictions, raw images and overlays remain local.
