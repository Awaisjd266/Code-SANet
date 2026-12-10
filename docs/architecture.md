# Architecture and mathematical contract

This is an independently written equation-guided SA-Net reconstruction plus a
proposed SA-Net++ variant, not an exact original implementation or verified novel method.

```mermaid
flowchart LR
  I[RGB image] --> R[ResNet34 and FPN]
  R --> A2[Image AMPM and ERA]
  A2 --> H2[Independent 2D occupancy and embeddings]
  R --> S[SFM probability and top-k depth lift]
  H2 --> S
  K[Intrinsics and camera-to-ego transform] --> S
  L[Optional synchronized ego LiDAR] --> P[Point MLP and BEV scatter]
  S --> F[Reference concat or reliability fusion]
  P --> F
  F --> A[BEV AMPM]
  A --> E[ERA]
  E --> H[Occupancy, embeddings, offset, height, log variance]
  H --> D[Masked lane decoding in ego metres]
```

`models.py` implements the network; `geometry.py` implements projections. RGB input
is B×3×H×W, normalized with ImageNet mean/std. ResNet34 weights are random by default
(no implicit pretrained download); FPN sums projections of layer2/3/4 to stride 8.
For H=320,W=800,C=128, FPN is B×128×40×100. The tiny two-convolution stride-4 encoder
is exclusively an inexpensive integration configuration.

BEV axes are row=forward x, column=left y, vertical z up, in metres. Default bounds
are x∈[0,80), y∈[-12,12), 0.5 m resolution: B×C×160×48. All grids are bounded to
100000 cells. The implementation uses dense BEV refinement; no dense/sparse equivalence,
original SparseConv runtime or FLOP-saving claim is made.

Camera coordinates are right/down/forward. K is 3×3; T_ego_camera is 4×4 with a
proper rigid rotation. Pixel-centre resizing uses u'=(u+.5)sx-.5, and K'=A K.
Depth z is standard-camera Z, not Euclidean range. Lifting computes
X_camera=z K^-1[u,v,1] and X_ego=R X_camera+t. Cells use floor((x-xmin)/resolution)
and floor((y-ymin)/resolution). Invalid/outside points are discarded.

SFM retains at most `candidate_budget` pixels and `depth_topk` bins per pixel;
top-k is clamped to available bins. Reference uses a hard sigmoid threshold.
++ uses selected continuous lane probabilities times depth probabilities. Discrete
selection itself remains non-differentiable; the selected weights/features retain
gradients. Inference retains at least `min_candidates` up to the available pixel/budget
limits. Scatter outputs sum(w f)/max(sum(w),epsilon), plus a separate valid mask.
Depth entropy is normalized by log(number of bins).

The portable LiDAR branch is an Nx4 point MLP, then mean scatter into the same grid.
It replaces an unspecified voxel/sparse encoder. Point density is log(1+count).
There is no fabricated point cloud on the camera-only path.

Reference fusion projects and concatenates zero-filled modalities then refines.
++ predicts two modality logits from projected features, entropy, density and two
validity flags. Unavailable logits are masked before softmax. Weights are zero for
all-missing cells; otherwise sum to one. Fused features concatenate the two validity
flags before projection. Training may drop either modality independently.

AMPM descriptor is sigmoid(beta) masked-GAP + (1-sigmoid(beta)) masked-GMP.
Alpha softmax routes three dilation-1/2/3 branches; each uses a per-sample weighted
sum of learned 3×3 kernels, with independent softmax gamma. All three convolutions
execute. FFN plus residual returns B×C×H×W; invalid BEV cells remain zero.

ERA uses masked directional averages B×C×H×1 and B×C×1×W, sigmoid attention,
and a masked global channel branch B×C×1×1. Concatenating the two refined feature
tensors then 1×1 projection restores C before the residual. It predicts features,
not an explicitly supervised edge map.

2D heads produce occupancy B×1×Hf×Wf and four instance-embedding channels. Separate
image AMPM/ERA parameters extend the architecture to image-only datasets; SFM/BEV
are not exercised by a CULane 2D-only run. BEV head channels are occupancy(1),
embedding(4), lateral offset(1), height(1), log variance(1). Offset is bounded to
half a cell. Variance is clamped exp(s), s∈[-6,6], shared between offset/height;
it has no calibrated coverage claim.

Loss = weighted BCE occupancy + embedding pull/push + positive-cell regression +
BCE/Dice segmentation + image embeddings + measured depth-bin CE. Reference uses
MSE and ++ Smooth L1, or optional .5 exp(-s)e²+.5s. Masks distinguish missing
annotations from labeled empty scenes. Occupancy supervision also requires a valid
sensor-supported BEV cell. Embedding margins .5/1.5 are proposed. Depth comes only
from measured LiDAR with nearest-depth z-buffering; no lane-derived pseudo-depth.

Decoding is a bounded greedy embedding procedure with a lateral jump constraint,
one point per longitudinal row and confidence/validity output. It does not assume a
fixed lane count or extrapolate unsupported splines. It can still merge/split lanes;
complex topology and category classification need further work. Video is frame-wise.
