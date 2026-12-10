# Attribution and licensing status

The target repository was empty and contained no existing license. No new license
grant has been selected on behalf of the author; public source availability does
not itself grant broad reuse rights. The repository owner should choose appropriate
licensing before distributing releases. Dataset restrictions remain separate.

The implementation is independently written from the supplied manuscript equations
and development requirements. No third-party model/evaluator source is vendored.
Conceptual foundations include:

- He et al., ResNet, CVPR 2016; torchvision supplies the backbone implementation
  under its own BSD-style license.
- Xie et al., SparseFusion, ICCV 2023, [official repository](https://github.com/yichen928/SparseFusion)
  (Apache-2.0 at inspection). This project adapts lane-fusion ideas, not its original code.
- Wang et al., BEV-LaneDet, CVPR 2023, [paper](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_BEV-LaneDet_An_Efficient_3D_Lane_Detection_Based_on_Virtual_Camera_CVPR_2023_paper.html).
  The cited repository's usable code/license was not established; no source was copied.
- Zhang et al., BANet, IEEE T-ITS 2026, [DOI](https://doi.org/10.1109/TITS.2026.3676624).
  AMPM/ERA follow equations supplied in the author's manuscript; no BANet code copied.
- Pan et al., SCNN/CULane, AAAI 2018, [project](https://xingangpan.github.io/projects/CULane.html).
- Chen et al., PersFormer/OpenLane, ECCV 2022, [official dataset](https://github.com/OpenDriveLab/OpenLane).

See `docs/manuscript_audit.md` for unavailable details and `docs/dataset_cards.md`
for data licenses/access. Private manuscripts, raw datasets, pretrained weights and
large checkpoints are intentionally excluded from source publication.
