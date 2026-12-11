# Dataset sources, contracts and availability

Access checked through official sources during this task. Raw data stays in R1/data;
licenses for datasets and code are separate. No raw driving image is published here.

| Dataset | Official source and acquisition | Modality/task | Local status |
|---|---|---|---|
| CULane | [Project and license](https://xingangpan.github.io/projects/CULane.html), [official Google Drive](https://drive.google.com/drive/folders/1mSLgwVTiaUMAb4AVOWwlCD5JcWdrwpvu) | 2D lane polylines; no assumed LiDAR/calibration | Bounded prefix acquisition script and native adapter; measured subset counts in verification artifacts |
| OpenLane-v1 | [Dataset](https://github.com/OpenDriveLab/OpenLane), [download instructions](https://github.com/OpenDriveLab/OpenLane/blob/main/data/README.md), [coordinates](https://github.com/OpenDriveLab/OpenLane/blob/main/data/Coordinate_Sys.md) | Front camera, intrinsic/extrinsic, 2D/3D lanes | Adapter and fixture tested; real download requires Waymo registration/terms and supplied access, not completed |
| TuSimple | [Official repo](https://github.com/TuSimple/tusimple-benchmark), [current download issue](https://github.com/TuSimple/tusimple-benchmark/issues/3) | 2D lanes, no lane-challenge calibration | Official issue says old S3 links no longer work and points to Kaggle; no data downloaded, manifest adapter available for converted records |
| BDD100K | [Official download list](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst), [license](https://bdd100k.readthedocs.io/en/latest/license.html) | Task-specific lane markings; image splits differ from other tasks | Not downloaded or natively adapted; generic validated manifest supported |
| ONCE-3DLanes | [Official site](https://once-3dlanes.github.io/3dlanes/), [evaluator](https://github.com/once-3dlanes/once_3dlanes_benchmark) | Monocular 3D; camera-frame lane annotations | Not downloaded/adapted; parent ONCE sensors alone do not establish paired fusion samples |
| FoggyLane | [Cited arXiv record](https://arxiv.org/abs/2504.06121) | Exact data version/splits unresolved | No verified native adapter, access or benchmark claim |
| Synthetic | `python -m sanet.cli prepare --config configs/synthetic.yaml` | Generated camera, calibrated lanes and synchronized synthetic points | 8 samples: 4 train, 2 validation, 2 test; separate sequences; never a real benchmark |

CULane's official total is 133235 images, with 88880 train, 9675 validation and 34680
test. These are source counts, not counts downloaded locally. Its license permits
non-commercial research/experimentation with attribution and forbids distribution
of the dataset or modified versions. Consequently CULane overlays are local only.
The default subset downloader reads at most 64 MiB of one 5035836913-byte official
training archive, plus the 1.12 MB official split archive and 39894810-byte corrected
annotation archive (with selective label extraction). If the prefix lacks official
validation examples, the explicit `--allow-train-holdout` option creates a deterministic
sequence holdout using only original training data. This subset is nonrepresentative;
it is unsuitable for official leaderboard comparison or final model selection.

OpenLane provides approximately 200K frames over 1000 segments and official sequence
splits. Data access requires agreement to the upstream Waymo terms. Original JSON
extrinsic is Waymo-camera-to-Waymo-vehicle; XYZ annotations use that camera basis.
The adapter transforms XYZ by the original extrinsic and composes the standard-camera
basis for pinhole lifting. It does not apply evaluator-internal road-origin shifts.
Official exports return ego/vehicle points. Category is explicitly unknown (0).
OpenLane-V2 multimodal pairing has not been established; no automatic paired-data claim.

The BDD100K download list reports 5.3 GB for 100K images and 434 MB for lane markings.
Those packages and their task-specific license need separate preparation. General
BDD100K video/detection split counts must not be copied into local lane manifests.
The official ONCE-3DLanes page gives approximately 200K/3K/8K and 1920×1020 images;
lane annotations alone do not supply calibrated synchronized inference LiDAR.

## JSONL manifest contract

Each line contains `id`, `sequence`, `timestamp` (nullable), relative `image`, `split`
(train/val/test), `split_source`, booleans `task_2d`, `task_3d`, `lanes`, nullable `lidar`,
and `metadata`. A 3D sample requires K[3,3], T_ego_camera[4,4] and lane `xyz` in
forward/left/up ego metres. A 2D sample requires lane `uv` in original image pixels.
An annotated negative image has `task_2d=true` and `lanes=[]`; absent labels use false.
Lanes may contain point `visibility` and `category`. Optional `ego_pose` is retained.
LiDAR is an Nx4 float32 NPY in ego metres with intensity; require `synchronized=true`.
Camera distortion must be removed before ingestion (pinhole-only model).

`prepare` verifies decodeability, duplicate image SHA256/IDs, finite polylines, mask
lengths, rigid calibration, cloud shape, synchronization and split membership. It
fails rather than silently dropping corrupt examples; the report records reasons.
Custom splits must keep whole sequences together. Official frame splits that share
sequences produce explicit warnings and are preserved. No test samples enter training.

Image resize updates K and 2D points with the same pixel-centre transformation.
Flips, arbitrary affine transforms and crop are disabled. Invisible lane intervals
are not bridged. Batch collation keeps variable-length lane records and point lists.

Native adapters: CULane and OpenLane-v1. Other datasets require explicit conversion
to this contract, coordinate verification and official evaluator integration before
any claimed comparison. Do not interpret generic manifest support as verified support
for every official dataset format.
