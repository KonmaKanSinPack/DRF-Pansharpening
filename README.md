# DRF-Pansharpening

**DRF: Deterministic Residual Flow for Few-Step Pansharpening**

Shiqi Cao, Shangqi Deng, Liang-Jian Deng · AAAI-27 Main Technical Track

DRF learns the high-resolution multispectral residual across noise levels, conditioned on the upsampled multispectral (LMS) image, panchromatic (PAN) image, and wavelet features. At deployment it evaluates the residual network once at local time label 0, adds the prediction to LMS, and clips the result to the sensor range. The starting noise is random. Set the seed to repeat an inference run.

## Install

Use Python 3.10 or newer. Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware, then run:

```sh
python -m pip install -r requirements.txt
python prepare_backbone.py
```

The setup command downloads one file from the [DDIF implementation](https://github.com/294coder/Dif-PAN) at commit `e7e7ce4c2ec80e69d7be2eaac926aa84e0ae09bd` and verifies its SHA-256 digest. DRF adds shallow condition injection to the U-Net. For offline setup, pass `--from-file /path/to/sr3_dwt.py` to the same command.

## Data

Use the [PanCollection](https://github.com/liangjiandeng/PanCollection) pansharpening datasets. Supply HDF5 files or MATLAB v5 files with arrays in **NCHW** order and pixel values in sensor digital numbers. The required keys are `pan` (one band) and `lms` (MS already upsampled to the PAN grid). Training also requires `gt`. H and W must be divisible by eight.

| Sensor argument | MS bands | Pixel scale |
|---|---:|---:|
| `wv3` | 8 | 2047 |
| `gf2` | 4 | 1023 |
| `qb` | 4 | 2047 |

## Train and reconstruct

```sh
python train.py --sensor wv3 --data data/train_wv3.h5 --out runs/wv3
python infer.py --sensor wv3 --data data/test_wv3.h5 --weights runs/wv3/ema_70000.pt --out outputs/wv3.h5
```

Train a separate network for each sensor. The default configuration uses 70,000 AdamW updates, a batch size of 24 (microbatches of 8), a 500-label cosine schedule, and noise scale 1. Training writes an EMA state dictionary every 5,000 updates and at the final step. Inference writes `sr` as float32 NCHW in the input sensor's digital-number scale. The output directory for a new training run and the output file for inference must be new. Pretrained weights are not included in this release.

## Inspect the trajectory

```sh
python geometry.py --sensor wv3 --data data/test_wv3.h5 --weights runs/wv3/ema_70000.pt --steps 15 --out outputs/wv3-geometry.json
```

This command advances through the posterior means of a rebuilt 15-step schedule and records the ratio of path length to chord length and the angles between successive image-space displacements. Outputs include per-scene measurements and their means. A ratio of 1 and a turning angle of 0 degrees describe straight motion. Reconstruction accuracy is evaluated separately.

## Citation

```bibtex
@inproceedings{cao2027drf,
  title     = {DRF: Deterministic Residual Flow for Few-Step Pansharpening},
  author    = {Cao, Shiqi and Deng, Shangqi and Deng, Liang-Jian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The architecture uses coarse-grained style modulation and fine-grained wavelet modulation from [DDIF](https://doi.org/10.1016/j.inffus.2023.102158). The license in this repository covers the DRF release files. The separately downloaded backbone and datasets remain subject to their respective terms.
