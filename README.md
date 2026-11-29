# Extremely Sparse-View CT via Pose-Aware Diffusion Priors

[![arXiv](https://img.shields.io/badge/arXiv-2610.38319-b31b1b.svg)](https://arxiv.org/abs/2610.38319)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/virtual/2026/poster/153894)

A pose-aware diffusion model is trained on 2D projections, one projection per training case. At inference
it generates a dense set of projections from a few measured views. Guidance from geometric and physical
consistency keeps the generated set coherent, and a standard FBP then reconstructs the volume.

## Installation

```bash
pip install -r requirements.txt
```

[LEAP](https://github.com/LLNL/LEAP) (`leaptorch`) is also required for the differentiable CT projectors.

## Data

Each case is one uncompressed `.npz` file at `<data_dir>/<split>/<casename>.npz`, containing:

| key | content |
|---|---|
| `projection` | `[A, rows, cols]` projections; view `i` is at `i · 360 / A` degrees |
| `image` | reference volume in HU, used only for evaluation |
| `casename`, `minimum`, `maximum` | metadata |

To create this format from CT volumes (`.nii.gz` / `.npz`) with a parallel-beam LEAP projector:

```bash
python simulate.py --volumes /data/CT-RATE/train --out_dir /data/projs --split train --n_views 360
python simulate.py --volumes /data/CT-RATE/val   --out_dir /data/projs --split val   --n_views 360
```

Set `data.common.data_dir` in `configs/ctrate.yaml` to `--out_dir`.

## Training

```bash
python train.py --config configs/ctrate.yaml --gpus 0,1,2,3
```

* Checkpoints: `<train.out_dir>/checkpoints/`; logs and sample grids: `<train.out_dir>/lightning_logs/`.
* Resume with `--resume <ckpt>`.

## Inference and evaluation

```bash
python reconstruct.py --config configs/ctrate.yaml --ckpt outputs/ctrate/checkpoints/last.ckpt \
    --views 1 4 8 --cases 0:50 --gpu 0
```

Outputs in `--out`:

* `<case>_<M>v_novel.nii.gz`: generated projections;
* `<case>_<M>v_recon.nii.gz`: reconstructed volume (HU);
* `metrics.json`: PSNR / SSIM / LPIPS of projections and reconstructions.

Use `--seed` to draw a different sample.

Visualization of one case:

```bash
python visualize.py --config configs/ctrate.yaml --ckpt <ckpt> --case 0 --views 4 --out overview.png \
    --steps 100 inference.scheduler=ddim inference.eta=0
```

## Configuration

Any config entry can be overridden on the command line as `key=value`, for example:

| override | effect |
|---|---|
| `inference.guidance.lambda_phy=0` | disable the physics consistency term |
| `inference.guidance.phy_rows=all` | physics term on all detector rows per step instead of one random row |
| `inference.scheduler=ddim inference.num_inference_steps=100` | faster, approximate sampling |

`configs/sinoct.yaml` provides a fan-beam setting with the same structure. Geometries are `parallel`, `fan` or
`cone` (flat or curved detector); for fan and cone beams the physics term rebins the measured and generated views to parallel beam. Rebinning is less exact for non-parallel beam geometries as view sparsity grows (for example when the number of generated projections is small).

## Citation

```bibtex
@inproceedings{
    dai2026extremely,
    title={Extremely Sparse-View Computed Tomography from 2D Projections via Pose-Aware Diffusion Priors},
    author={Linrui, Dai and Jinxiu, Liang and Chu, Zhou and Mae, Yamaguchi and Ryuya, Takahashi and Imari, Sato},
    booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
    year={2026},
    url={https://openreview.net/forum?id=HvYYOiRYrE}
}
```

## Note

This repository was refactored with the assistance of [Claude](https://claude.ai) (Anthropic).
