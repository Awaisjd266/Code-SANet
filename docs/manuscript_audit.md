# Manuscript audit and implementation decisions

Source: supplied manuscript dated 09-12-2026; supplied SA-Net++ command specification.
The private Word files and their figures are not published. All 177 body paragraphs,
29 tables (including equation-layout tables), 107 native OMML objects and seven
embedded figures were extracted/inspected. Locations below use section/equation/table
identifiers: page numbers in the command document have not been verified by a new Word render.
This is an implementation audit, not validation of the manuscript's experiments.

| Location | Original claim or representation | Classification and evidence | Correction / implementation | Verification |
|---|---|---|---|---|
| Abstract, §§1,3.1 | Joint 2D/3D multimodal performance on five datasets | Unresolved protocol: the manuscript does not provide per-dataset sensor manifests or calibration | Separate image-only and calibrated metric 3D tasks; never invent calibration or point clouds (`models.py`, `data.py`) | `test_no_calibration_fails`, adapter tests |
| §1, §5–6 | Temporal instability is motivated; future temporal fusion proposed | Confirmed scope: no temporal equations/state are specified | Frame-independent recorded video, no temporal stability claim; temporal model remains future work | video integration test |
| §2.4, §3.3 | SparseFusion-inspired fusion | Confirmed adaptation: [official SparseFusion](https://github.com/yichen928/SparseFusion) is a 3D object detector, not this lane implementation | Independently implement lane-aware lifting; do not vendor original object detection code | geometry and fusion tests |
| §3.4–3.5 | AMPM/ERA adapted from BANet | Citation verified by [DOI](https://doi.org/10.1109/TITS.2026.3676624); original executable code/license not established | Attribute equations; label equation-guided reconstruction, avoid novelty/reproduction claims | routing and broadcast tests |
| Fig.1 | Weather illustrations | Unresolved sample provenance and licenses | No extraction of illustrations into public demo/data | publication file review |
| Fig.2 vs §3 and Eqs.1–24 | Figure includes 2D Bbox, geometric transfer, deformable cross-attention, Sparse Encoder, Det Head and Q/K/V attention | Confirmed figure/text mismatch: textual method specifies lane segmentation/lifting and KPR lane head, without these extra definitions | Follow explicit lane equations; omit unspecified object-detection/cross-attention blocks; document deviations (`architecture.md`) | model shape tests |
| Fig.3, Eq.1 | Binary mask threshold | Inferred optimization risk: hard threshold has zero derivative almost everywhere | Reference retains threshold; ++ retains selected probability weights. Candidate indices still discrete | variant forward/backward tests |
| Eq.2–3 | Depth top-K and lift | Unresolved depth limits, bins, K, pixel budget and calibration conventions | Configurable camera-Z bins, bounded candidate count, min inference retention, explicit standard-camera to ego transform (`geometry.py`, `SparseLift`) | round trip, BEV placement, top-k clamp |
| Eq.4–5 | Concatenate zero-filled active modalities, SparseConv | Confirmed missing encoder details; zero is not a modality-availability indicator | Reference uses concat + bounded dense refinement; ++ adds validity-aware softmax fusion and entropy/density. Neither is original CUDA SparseConv | all four modality cases, all-invalid cells |
| Eq.6–10, Fig.4 | GAP/GMP, scene routing, dynamic kernels | Confirmed all branch outputs appear in weighted sum; no hard branch skipping is specified | Masked GAP/GMP, sigmoid beta, softmax alpha/gamma, per-sample generated kernels, three dilations; report all-branch execution | dynamic kernel/routing gradients |
| Fig.5 vs Eq.17 | Figure adds attention branches and labels edge-map/gradient output; Eq.17 concatenates, projects and adds residual | Confirmed representation mismatch | Implement Eqs.11–17 as feature refinement; no explicit edge detector supervision | ERA shape/gradient tests |
| Eq.18–24 | Occupancy/embeddings/offset/height and auxiliary segmentation/depth | Missing embedding margins, handling of empty targets, depth labels | Explicit proposed margins, task/visibility masks, safe reductions; independent 2D occupancy+instance branch; depth only from projected real/synthetic LiDAR | masked/empty loss tests |
| Eq.22–23 | MSE over all NB cells multiplied by occupancy | Inferred loss-scaling dependence on grid/occupancy | Reference uses MSE but normalizes over valid positives; ++ uses Smooth L1 or bounded Gaussian NLL | finite gradients and missing-label tests |
| §4.1, Table 1 TuSimple | 6408 total; text train 3626 + val 358 + test 2782 = 6766; table train 6.4K | Confirmed arithmetic inconsistency | Count actual official files. [Official repo](https://github.com/TuSimple/tusimple-benchmark) states no calibration for lane challenge | manifest validation |
| §4.1, Table 1 BDD100K | Text 3.3K/0.35K/2.8K vs table 70K/10K/20K | Confirmed inconsistent task/split counts | Require task-specific lane annotations; no general video counts used as local lane counts | adapter/manifest counts |
| §4.1 FoggyLane | ~3.5K total vs splits 3.3K + .35K + 2.8K = 6.45K | Confirmed arithmetic inconsistency | Dataset access/identity and exact splits remain unresolved; no invented adapter | documented blocker |
| §4.1, Table 1 ONCE | Text 1920×1020 vs table 1920×720 | Confirmed: [official ONCE-3DLanes site](https://once-3dlanes.github.io/3dlanes/) specifies 1920×1020 and camera-frame labels | Document correct convention; ONCE raw paired LiDAR not assumed | future adapter pending |
| §4.2 native equations | AdamW LR 6×10^-4; physical batch 32; epochs 36/70/40/32/20; loss weights 2/.5/4/1/.5/.5 | Confirmed recoverable settings; these are not missing | Preserve in `configs/reference.yaml` where applicable; effective batch via accumulation is a documented deviation because BatchNorm differs | resolved configs/checkpoints |
| §4.2 augmentation | Flip/affine with 3D calibration | Inferred risk: no transformation mapping supplied | Only calibrated resize; disable flips/crop/affine until joint mappings verified | pixel-centre intrinsics test |
| Table 2 vs Table 7 | DLNet F1@50 81.23 vs 80.47 | Confirmed mismatch | Do not resolve by guessing; rerun matched baseline when available | official evaluation pending |
| Abstract/Table 2 vs Table 7 | SA-Net 72 FPS vs 77.50 FPS | Confirmed mismatch; hardware/timing scopes not explained | New latency from timed runs with warmup/synchronization/scope | `benchmark` JSON |
| Table 4 | ENet-SAD F1 94.8 vs SA-Net 93.3 | Confirmed: manuscript §4.4.3 already acknowledges this | Preserve qualification; no blanket superiority statement | no historical values in measured tables |
| Table 7 | Baseline P85/R76.4, F1 80.47; SA-Net P90/R74.94, F1 81.78 | Aggregation unresolved: harmonic F1 differs for some rows at reported rounding | Compute micro metrics from TP/FP/FN; retain official evaluator outputs separately | metric fixtures |
| Fig.6–7 | Qualitative improvements | Images lack per-frame prediction/checkpoint/evaluator provenance | Do not treat figure comparisons as reproducible evidence or reuse as generated outputs | generated figures use actual runs |
| §§5–6 | Robustness/generalization/efficiency | Unresolved: no retrainable artifacts, calibrated confidence or temporal evaluation supplied | Mark real benchmark, three-seed ablations, perturbations and uncertainty calibration Not run | results status |
| Data/code availability | `mawaisashraf3/SA-Net` | Confirmed mismatch with command target `Awaisjd266/Code-SANet`; target was empty at task start | Use user-designated command target, initialize main exclusions and publish feature branch without merging | verified GitHub branch/PR |
| References | FoggyLane reference title associated with arXiv 2504.06121v1 | Unresolved bibliographic version: [current arXiv record](https://arxiv.org/abs/2504.06121) has a different title and multiple versions | Preserve source manuscript; link current record, request exact data/code version before benchmark use | no unsupported FoggyLane results |

Additional unresolved items: pretrained backbone source, voxel sizes, sparse encoder layers,
physical camera synchronization, category head details, official evaluator revisions and
raw logs supporting published numbers. This implementation supplies proposed values rather
than pretending to recover them. It supports one calibrated front camera per sample;
multi-view inputs, category learning and temporal alignment remain unimplemented.
