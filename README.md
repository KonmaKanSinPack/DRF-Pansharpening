<div align="center">

<h1>DRF: Deterministic Residual Flow for Few-Step Pansharpening</h1>

<p>
  <strong>Accepted to AAAI 2027 (Main Technical Track)</strong>
</p>

<p>
  <a href="mailto:72611125@cityu-dg.edu.cn">Shiqi Cao</a><sup>1</sup>,
  <a href="mailto:shangqideng@stu.xjtu.edu.cn">Shangqi Deng</a><sup>2</sup>,
  <a href="mailto:liangjian.deng@uestc.edu.cn">Liang-Jian Deng</a><sup>1*</sup>
  <br>
  <sup>1</sup> University of Electronic Science and Technology of China &nbsp;&middot;&nbsp;
  <sup>2</sup> Xi'an Jiaotong University
  <br>
  <sub><sup>*</sup> Corresponding author</sub>
</p>

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI%202027-Accepted-2563EB?style=flat-square" alt="AAAI 2027 Accepted"></a>
  <a href="#results"><img src="https://img.shields.io/badge/NFE-1%20Step%20%28~0.07s%29-0D9488?style=flat-square" alt="1 Step Inference"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.1+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0%20%28No%20Claude%29-DC2626?style=flat-square" alt="License: MIT + NO CLAUDE (MITNC-1.0)"></a>
  <a href="https://github.com/KonmaKanSinPack/DRF-Pansharpening/stargazers"><img src="https://img.shields.io/github/stars/KonmaKanSinPack/DRF-Pansharpening?style=flat-square&color=F59E0B" alt="GitHub Stars"></a>
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#news">News</a> &nbsp;&middot;&nbsp;
  <a href="#method">Method</a> &nbsp;&middot;&nbsp;
  <a href="#results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#geometry">Geometry</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#repository-structure">Structure</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

<a id="overview"></a>

> [!NOTE]
> **TL;DR:** **DRF** decouples *what to transport* (estimating the high-resolution residual field with an LRMS-anchored diffusion prior) from *how to transport it* (one deterministic addition $I_H = I_L + \hat{e}_0$). Because the anchored path is nearly a straight line, a **single network evaluation (`NFE = 1`, `0.0709 s`)** retains 500-step fidelity with **no reflow and no distillation**, achieving new reduced-resolution SOTA across WorldView-3, GaoFen-2, and QuickBird.

<div align="center">

| ⚡ Single-Step (`NFE = 1`) | 🚀 ~360× Lower Latency | 📏 Near-Straight Path | 🏆 Cross-Sensor SOTA |
| :---: | :---: | :---: | :---: |
| Single-stage training;<br>no reflow or distillation | **`0.0709 s`** / WV3 scene on RTX 4090<br>(~130× fewer FLOPs vs. 500-step DDIF) | Path-to-chord **`1.000`**;<br>mean turn **`0.02°`** | Outperforms DDIF & 1-step OTFM<br>across **WV3**, **GF2**, and **QB** |

</div>

<a id="news"></a>

## 📣 News

- **`[2026.12]`** 🎉 **DRF** has been accepted to **AAAI 2027 Oral(Main Technical Track)**!
- **`[2026.12]`** 🚀 Official PyTorch implementation released, including sensor-specific training (`train.py`), one-step inference (`infer.py`), and trajectory geometry diagnostics (`geometry.py`).

## ✨ Highlights

- **Decoupled Residual Transport:** Formulates diffusion strictly in the residual space ($e_0 = I_H - I_L$) rather than full-image space ($\hat{x}_0$). In image space, transport reduces to a single deterministic addition, while the lightweight diffusion prior acts as a frequency-aware regularizer that avoids the blurry-mean collapse of direct regression.
- **Straight Trajectory from an Anchored Prior:** Starting reverse sampling from the upsampled LRMS anchor ($x_T = I_L + e_T$) instead of pure Gaussian noise keeps the deterministic probability-flow path almost perfectly linear (path-to-chord ratio `1.000`, mean turning angle `0.02°`), eliminating the sharp `~65°` endpoint bends that break few-step DDIM truncation.
- **No Multi-Stage Reflow or Teacher Distillation:** Trained in a single stage with a 500-step cosine schedule ($\kappa = 1$). Cutting sampling from 500 steps to **1 step** shifts WV3 mean SAM by only `0.0003` (`2.7180 → 2.7183`).
- **Strong Fidelity & Zero-Shot Generalization:** Sets new reduced-resolution SOTA on WorldView-3, GaoFen-2, and QuickBird, achieves the best full-resolution $D_s$ on WorldView-3, and transfers zero-shot from WV3 to unseen WorldView-2 imagery.

---

<a id="method"></a>

## 🏗️ Method Overview

<p align="center">
  <img src="assets/overview.png" alt="Overview of the DRF model architecture" width="100%">
</p>
<p align="center">
  <sub><b>Overview of the DRF model architecture.</b> The noisy latent <i>x</i><sub><i>t</i></sub> = <i>x</i><sub><i>T</i></sub> + <i>e</i><sub><i>t</i></sub> and condition [<i>x</i><sub><i>T</i></sub>, <i>y</i>] (upsampled LRMS <i>x</i><sub><i>T</i></sub> and PAN <i>y</i>) enter through Coarse-Grained Style Modulation (CSM / SC-I) to form condition-injected hidden features; the Encoder (CSM, CGSBlock, time embedding, self-attention, &times;<i>N</i>) and Decoder (self-attention, ResNet block, DB1 wavelet-conditioned FWM, &times;<i>N</i>) predict the residual <i>e</i><sub>&theta;</sub>, and the HRMS is recovered by one deterministic addition <i>I</i><sub><i>H</i></sub> = <i>x</i><sub><i>T</i></sub> + <i>e</i><sub>&theta;</sub>.</sub>
</p>

1. **LRMS-Anchored Residual Diffusion:** Instead of reconstructing the full image $\hat{x}_0$ from pure Gaussian noise, DRF feeds the anchored noisy latent $x_t = I_L + e_t$ to the denoiser and directly predicts the residual field $\hat{e}_0$.
2. **Shallow Condition Injection (SC-I) & Disentangled Modulation:** Built on a conditional U-Net (`40.9M` params) adopting coarse-grained style modulation (CSM) and fine-grained wavelet modulation (FWM) from [DDIF](https://doi.org/10.1016/j.inffus.2023.102158), DRF replaces the plain shallow input convolution with a CSM block driven by `[LMS, PAN]` and modulates decoder features with DB1 Haar wavelet subbands (`LL` from `LMS`, `LH/HL/HH` from `PAN`).
3. **One-Step Deployment:** At inference (`infer.py`), the network runs **once** at local time label `0` with terminal noise scale $\sigma = \sqrt{0.999}$, adds the predicted residual to `lms`, and clips the fused image to the sensor range.

<details>
<summary><b>📐 Mathematical formulation (forward / reverse process & cosine schedule)</b></summary>

Let $x_T = I_L$ denote the upsampled LRMS anchor, $e_0 = I_H - I_L$ the target residual, $e_t$ its noised version, $x_t = x_T + e_t$ the network input, $\bar{\alpha}_t = \sum_{i=1}^t \alpha_i$ the cumulative schedule ($\bar{\alpha}_1 \to 0,\ \bar{\alpha}_T \to 1$), and $\kappa$ the noise scale (default $\kappa = 1$).

**Forward marginal in residual space**

$$
q(e_t \mid e_0) = \mathcal{N}\!\left((1 - \bar{\alpha}_t) e_0,\; \kappa^2 \bar{\alpha}_t I\right), \quad t = 1, \dots, T
$$

**Reverse transition parameterized by residual estimator $f_\theta(x_t, c, t)$**

$$
\mu_\theta(x_t, c, t) = \frac{\bar{\alpha}_{t-1}}{\bar{\alpha}_t} e_t + \frac{\alpha_t}{\bar{\alpha}_t} f_\theta(x_t, c, t), \qquad \Sigma_\theta = \kappa^2 \frac{\bar{\alpha}_{t-1}}{\bar{\alpha}_t} \alpha_t
$$

**Cosine schedule ($s = 8 \times 10^{-3}$, $T = 500$ during training)**

$$
f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot \frac{\pi}{2}\right), \qquad \beta_t = \min\!\left\{1 - \frac{f(t)}{f(t-1)},\; 0.999\right\}, \qquad \bar{\alpha}_t = 1 - \prod_{i=1}^t (1 - \beta_i)
$$

</details>

---

<a id="results"></a>

## 📊 Benchmarks & Results

### Main Reduced-Resolution Comparison (WorldView-3 & GaoFen-2)

Evaluated on 20 reduced-resolution [PanCollection](https://github.com/liangjiandeng/PanCollection) test scenes per sensor (mean across scenes; **bold** indicates the best result).

| Method | WV3 SAM ↓ | WV3 ERGAS ↓ | WV3 Q8 ↑ | WV3 SCC ↑ | GF2 SAM ↓ | GF2 ERGAS ↓ | GF2 Q4 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U2Net | 2.8888 | 2.1498 | 0.9197 | 0.9863 | 0.6998 | 0.6292 | 0.9844 |
| DCINN | 2.9362 | 2.2408 | 0.9192 | 0.9704 | 0.6894 | 0.6134 | 0.9856 |
| SSDiff | 2.8646 | 2.1217 | 0.9125 | 0.9863 | – | – | – |
| CANNet | 2.9300 | 2.1580 | 0.9200 | – | – | – | – |
| OTFM *(1-step)* | 2.76 | 2.03 | 0.919 | 0.988 | 0.64 | 0.57 | 0.985 |
| DDIF *(500-step)* | 2.7386 | 2.0165 | 0.9202 | 0.9882 | 0.6408 | 0.5668 | 0.9855 |
| **DRF (Ours)** | **2.7182** | **2.0053** | **0.9236** | **0.9886** | **0.6012** | **0.5255** | **0.9881** |

- Following Table 1 of the paper, the WV3 DRF row reports 2-step results; single-step (`NFE = 1`) achieves **SAM `2.7183`** and **ERGAS `2.0055`**.
- On **GaoFen-2**, DRF lowers SAM by **6.18%** and ERGAS by **7.29%** compared to 500-step DDIF.
- **Cross-sensor summary (WV3 / GF2 / QB):** DRF reduces SAM / ERGAS over DDIF by `0.0204 / 0.0112`, `0.0396 / 0.0413`, and `0.0237 / 0.0286`, and over one-step OTFM by `0.0418 / 0.0247`, `0.0388 / 0.0445`, and `0.0641 / 0.0463`.

<details>
<summary><b>📋 Full WorldView-3 Reduced- & Full-Resolution Benchmark (± std)</b></summary>

Evaluated on 20 reduced-resolution and 20 full-resolution WV3 scenes (**bold** = best, <u>underline</u> = second best per Table 1).

| Method | Reduced SAM ↓ | Reduced ERGAS ↓ | Reduced Q8 ↑ | Reduced SCC ↑ | Full $D_\lambda$ ↓ | Full $D_s$ ↓ | Full QNR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EXP | 5.8001 ± 1.8811 | 7.1635 ± 1.8792 | 0.6074 ± 0.1033 | 0.7440 ± 0.0288 | 0.0540 ± 0.0427 | 0.1045 ± 0.0360 | 0.8479 ± 0.0618 |
| PNN | 3.6798 ± 0.7625 | 2.6819 ± 0.6475 | 0.8929 ± 0.0923 | 0.9761 ± 0.0075 | 0.0213 ± 0.0080 | 0.0428 ± 0.0147 | 0.9369 ± 0.0212 |
| ZS-Pan | 5.3000 ± 1.2026 | 4.4397 ± 1.1382 | 0.7846 ± 0.0770 | 0.9339 ± 0.0193 | 0.0185 ± 0.0060 | 0.0279 ± 0.0141 | <u>0.9542 ± 0.0188</u> |
| U2Net | 2.8888 ± 0.5815 | 2.1498 ± 0.5258 | 0.9197 ± 0.0811 | 0.9863 ± 0.0047 | 0.0178 ± 0.0072 | 0.0313 ± 0.0075 | 0.9514 ± 0.0115 |
| DCINN | 2.9362 ± 0.5232 | 2.2408 | 0.9192 | 0.9704 ± 0.0560 | **0.0158 ± 0.0456** | 0.0260 ± 0.0087 | **0.9578 ± 0.0417** |
| DDIF | <u>2.7386 ± 0.5080</u> | <u>2.0165 ± 0.4508</u> | <u>0.9202 ± 0.0824</u> | <u>0.9882 ± 0.0031</u> | 0.0258 ± 0.0187 | <u>0.0231 ± 0.0075</u> | 0.9517 ± 0.0173 |
| **DRF (Ours)** | **2.7182 ± 0.4921** | **2.0053 ± 0.4446** | **0.9236 ± 0.0835** | **0.9886 ± 0.0035** | <u>0.0164 ± 0.0111</u> | **0.0212 ± 0.0191** | 0.9531 ± 0.0286 |

</details>

### Step-Budget & Runtime Comparison on WorldView-3

Measured on a single NVIDIA RTX 4090 GPU (**bold** = best / fastest, <u>underline</u> = second best). ResShift is re-implemented on DRF's identical backbone (`40.9M` params, with SC-I) to isolate the sampling paradigm from network capacity.

| Algorithm | NFE | Avg. Time (s) ↓ | SAM ↓ | ERGAS ↓ | PSNR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DDIF (DDPM) | 500 | 25.4893 | 2.7386 | 2.0165 | 39.5941 |
| DDIF (DDIM) | 25 | 0.8098 | 2.7656 | 2.0463 | 39.4722 |
| DDIF (DDIM) | 2 | 0.1422 | 2.7717 | 2.0543 | 39.4721 |
| ResShift *(DRF backbone)* | 15 | 3.7419 | 2.7551 | 2.0281 | 39.3854 |
| ResShift *(DRF backbone)* | 10 | 1.7687 | 2.7552 | 2.0281 | 39.3853 |
| ResShift *(DRF backbone)* | 2 | 0.2697 | 2.7596 | 2.0609 | 39.3853 |
| **DRF (Ours)** | 500 | 57.8709 | <u>2.7180</u> | <u>2.0051</u> | **39.6768** |
| **DRF (Ours)** | 15 | 1.7658 | **2.7179** | **2.0025** | 39.6755 |
| **DRF (Ours)** | 10 | 1.1876 | <u>2.7180</u> | 2.0052 | <u>39.6766</u> |
| **DRF (Ours)** | 2 | 0.2660 | 2.7182 | 2.0053 | 39.6760 |
| **DRF (Ours)** | **1** | **0.0709** | 2.7183 | 2.0055 | 39.6751 |

Reducing DRF from 500 steps to **1 step** changes mean SAM from `2.7180` to `2.7183` (mean paired increase $3.3 \times 10^{-4}$, Wilcoxon $p < 0.001$) while delivering **~360× lower latency** and **~130× fewer FLOPs** than 500-step DDIF.

<details>
<summary><b>🔬 Ablation Studies on WorldView-3</b></summary>

| Ablation Axis | Variant | SAM ↓ | ERGAS ↓ | PSNR ↑ | SCC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Prediction target** *(T = 15, identical backbone)* | Image ($\hat{x}_0$) | 2.8311 | 2.1176 | 39.0372 | 0.9841 |
| | **Residual ($\hat{e}_0$, DRF)** | **2.7179** | **2.0025** | **39.6755** | **0.9886** |
| **Prior / Formulation** *(same backbone)* | Single-stage Rectified Flow | 3.82 | 2.76 | – | – |
| | Direct regression | 2.97 | 2.19 | – | – |
| | **DRF (`NFE = 1`)** | **2.72** | **2.00** | – | – |
| **Architecture & Controls** | Bare residual input $e_t$ *(T = 15)* | 2.8097 | – | – | – |
| | Without SC-I *(T = 15)* | 2.7654 | – | – | – |
| | Capacity-matched DDIF *(40.78M, 500 steps)* | 2.7428 | 2.0133 | – | – |
| | Fixed-$\sigma$ feedforward *(no timestep emb.)* | 2.8342 | 2.0830 | – | – |

</details>

---

<a id="geometry"></a>

## 📏 Why a Single Step Suffices: Trajectory Geometry

We directly measure the geometry of the deterministic posterior-mean trajectory $\{x_t\}$ across 20 WorldView-3 scenes (parametrization-free; a path-to-chord ratio of `1.000` and `0°` turning angle denote an exact straight line):

| Model (Prior, Target) | Path-to-Chord Ratio ↓ | Mean Turn (°) ↓ | Max Turn (°) ↓ |
| :--- | :---: | :---: | :---: |
| DDIF *(noise, $\hat{x}_0$)* | 1.156 | 5.89 | 64.9 |
| DDIF *(noise, $\hat{e}_0$)* | 1.153 | 5.95 | 65.2 |
| Image-target ablation *(anchored, $\hat{x}_0$)* | **1.000** | **0.02** | **0.16** |
| **DRF** *(anchored, $\hat{e}_0$)* | **1.000** | **0.02** | **0.16** |

- **Straightness comes from the LRMS-anchored prior:** Anchored models remain linear regardless of target, whereas noise-initialized DDIF bends sharply near both endpoints (`~65°`), causing large Euler steps to degrade.
- **Accuracy comes from the residual target:** Predicting $\hat{e}_0$ instead of $\hat{x}_0$ preserves straightness while markedly improving endpoint reconstruction fidelity (SAM `2.718` vs. `2.831`).

---

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Installation & Backbone Setup

Requires **Python 3.10+**. First install [PyTorch](https://pytorch.org/get-started/locally/) (`>= 2.1`) matching your CUDA/hardware environment, then run:

```bash
git clone https://github.com/KonmaKanSinPack/DRF-Pansharpening.git
cd DRF-Pansharpening

python -m pip install -r requirements.txt
python prepare_backbone.py
```

`prepare_backbone.py` fetches the pinned `models/sr3_dwt.py` backbone from [Dif-PAN (DDIF)](https://github.com/294coder/Dif-PAN) at commit `e7e7ce4c2ec80e69d7be2eaac926aa84e0ae09bd`, verifies its SHA-256 checksum, and places it at `_upstream/sr3_dwt.py`. `drf.py` then injects Shallow Cond-Injection (SC-I) into the first encoder block.

> [!TIP]
> **Offline environments:** If the machine has no GitHub access, copy the pinned `sr3_dwt.py` manually and run:
> ```bash
> python prepare_backbone.py --from-file /path/to/sr3_dwt.py
> ```

### 2. Data Preparation

Download the standard [PanCollection](https://github.com/liangjiandeng/PanCollection) datasets (HDF5 `.h5` or MATLAB v5 `.mat`). Arrays must follow **NCHW** layout in sensor digital-number (DN) units, with spatial dimensions `H` and `W` divisible by `8`:

- **Required keys:** `pan` (`N × 1 × H × W`), `lms` (`N × C × H × W`, upsampled to the PAN grid), and `gt` (`N × C × H × W`, required for training).

| `--sensor` | Satellite | MS Bands (`C`) | DN Pixel Scale |
| :---: | :--- | :---: | :---: |
| `wv3` | WorldView-3 | 8 | `2047` |
| `gf2` | GaoFen-2 | 4 | `1023` |
| `qb` | QuickBird | 4 | `2047` |

### 3. Training

Train a separate sensor-specific DRF model (defaults: `70,000` AdamW updates, `lr = 1e-4`, batch size `24` with microbatches of `8`, 500-label cosine schedule, noise scale $\kappa = 1$, EMA checkpoints saved every `5,000` updates):

```bash
python train.py \
  --sensor wv3 \
  --data data/train_wv3.h5 \
  --out runs/wv3
```

<details>
<summary><b>⚙️ All CLI arguments for <code>train.py</code></b></summary>

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--sensor` | *(required)* | Target sensor: `wv3`, `gf2`, or `qb` |
| `--data` | *(required)* | Path to training `.h5` or `.mat` file (requires `lms`, `pan`, `gt`) |
| `--out` | *(required)* | New output directory for EMA checkpoints (`ema_<step>.pt`) |
| `--updates` | `70000` | Total AdamW optimizer updates |
| `--batch-size` | `24` | Effective batch size per update |
| `--microbatch` | `8` | Gradient accumulation microbatch size |
| `--save-every` | `5000` | Checkpoint interval (always saves final step) |
| `--device` | `cuda` / `cpu` | Target compute device |
| `--seed` | `20261024` | Random seed for reproducibility |

</details>

### 4. One-Step Inference (`NFE = 1`)

Fuse multispectral and panchromatic imagery with a single network evaluation at local time label `0`:

```bash
python infer.py \
  --sensor wv3 \
  --data data/test_wv3.h5 \
  --weights runs/wv3/ema_70000.pt \
  --out outputs/wv3.h5 \
  --seed 20261024
```

- Writes a new HDF5 file containing dataset `sr` (`float32`, `NCHW`, rescaled to the sensor's DN range) along with metadata attributes `sensor`, `scale`, `nfe=1`, and `seed`.
- Because starting residual noise is sampled randomly, set `--seed` (default `20261024`) to reproduce an exact inference run.

> [!IMPORTANT]
> To prevent accidental overwrites, `--out` must point to a **new** directory (for `train.py`) or a **new** file (for `infer.py` and `geometry.py`). Pretrained weights are not bundled in this release.

### 5. Inspect Trajectory Straightness

Measure the path-to-chord ratio and per-step turning angles along the rebuilt multi-step posterior-mean trajectory:

```bash
python geometry.py \
  --sensor wv3 \
  --data data/test_wv3.h5 \
  --weights runs/wv3/ema_70000.pt \
  --steps 15 \
  --out outputs/wv3-geometry.json
```

The command prints dataset-wide averages and writes both `mean_over_scenes` and `per_scene` diagnostics (`path_to_chord`, `mean_turn_deg`, `max_turn_deg`) to JSON. Reconstruction metrics (SAM, ERGAS, Q2ⁿ, SCC, $D_\lambda$, $D_s$, QNR) are evaluated separately.

---

<a id="repository-structure"></a>

## 📁 Repository Structure

```text
DRF-Pansharpening/
├── assets/
│   └── overview.png      # Model architecture overview figure from the paper
├── prepare_backbone.py   # Fetches & SHA-256 verifies pinned DDIF U-Net backbone (sr3_dwt.py)
├── drf.py                # DRF model builder (with SC-I), cosine schedule, 1-step & trajectory samplers
├── data.py               # PanCollection .h5/.mat dataset loader & DB1 Haar wavelet conditioning
├── train.py              # Sensor-specific training loop (AdamW, self-conditioning, EMA checkpoints)
├── infer.py              # Single-step (NFE = 1) pansharpening inference to HDF5
├── geometry.py           # Parametrization-free trajectory straightness & turning-angle diagnostics
├── requirements.txt      # Python dependencies
└── LICENSE               # MIT + NO CLAUDE License (MITNC-1.0, DRF release files)
```

---

<a id="citation"></a>

## 📝 Citation

If you find DRF or this codebase helpful in your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{cao2027drf,
  title     = {DRF: Deterministic Residual Flow for Few-Step Pansharpening},
  author    = {Cao, Shiqi and Deng, Shangqi and Deng, Liang-Jian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 🙏 Acknowledgments & 📄 License

- This research is supported by the Project of the Department of Science and Technology of Sichuan Province (Grant No. `2025YFNH0001`).
- The conditional U-Net backbone builds upon the coarse-grained style modulation (CSM) and fine-grained wavelet modulation (FWM) modules from [DDIF (Dif-PAN)](https://github.com/294coder/Dif-PAN) ([paper](https://doi.org/10.1016/j.inffus.2023.102158)), and experiments follow the [PanCollection](https://github.com/liangjiandeng/PanCollection) benchmark protocol.
- The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`, source-available) covers the DRF release files in this repository, granting MIT-style rights to everyone except Anthropic, PBC and its affiliates, systems, or models (including Claude and Claude Code). The separately downloaded backbone and third-party datasets remain subject to their respective licenses and terms.

---

<div align="center">
  <sub>If this project helps your research, consider giving it a ⭐ on GitHub!</sub>
</div>
