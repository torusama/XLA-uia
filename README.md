<h1 align="center">BoneScope</h1>

<h3 align="center">Bone Tumor Segmentation &amp; Model Comparison Workspace</h3>

<p align="center">
  Explore bone tumor masks on X-rays and compare ViT-Detail, ViT Linear, and EfficientViT on BTXRD.
</p>

<p align="center">
  <a href="README.md"><img alt="English" src="material/readme-language-en.svg"></a>
  <a href="README.vi.md"><img alt="Tiếng Việt" src="material/readme-language-vi.svg"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&amp;logoColor=black">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-003B57?logo=sqlite&amp;logoColor=white">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&amp;logoColor=white">
</p>

<p align="center"><strong>Digital Image Processing Seminar · BTXRD Bone Tumor Segmentation</strong></p>

---

## Overview

BoneScope compares **ViT-Detail**, **ViT Linear**, and **EfficientViT-Seg-B1** for binary bone tumor segmentation. Each model predicts a foreground mask from a 224 × 224 X-ray. The repository contains the training code, Kaggle notebooks, and a local browser demo that shows model predictions alongside ground truth.

## Features

- Browse 561 test images with polygon-derived ground truth and model overlays.
- Compare Dice, IoU, latency, throughput, RAM, CPU, VRAM, parameter count, and GFLOPs on the same image.
- Run all three models on the same 560 quality-checked test images, track progress, and stop after the current image.
- After a completed run, view the aggregate charts and download a ZIP with PNG charts, per-image CSV, summary data, and the exact test-image selection.
- Filter SQLite-backed inference history by session or batch run, expand charts, and export CSV.

## Demo

Each pair shows an X-ray, its ground truth, and all three predicted masks alongside the corresponding metrics.

| Example 1 · Segmentation | Example 1 · Metrics |
| :---: | :---: |
| ![X-ray, ground truth and three model predictions for the first example](material/1a.png) | ![Dice, IoU and inference metrics for the first example](material/1b.png) |

| Example 2 · Segmentation | Example 2 · Metrics |
| :---: | :---: |
| ![X-ray, ground truth and three model predictions for the second example](material/2a.png) | ![Dice, IoU and inference metrics for the second example](material/2b.png) |

| Inference history · 20 s | Model comparison · 21 s |
| :---: | :---: |
| ![Explore inference history and metrics](material/vid-01-loop.webp) | ![Compare model masks on successive X-rays](material/vid-02-loop.webp) |

## Architecture

### Data and inference pipeline

```mermaid
flowchart LR
    A["BTXRD X-ray + polygon annotations"] --> B["224×224 RGB + binary ground truth"]
    B --> C["ImageNet normalization"]
    C --> D["ViT-Detail / ViT Linear / EfficientViT"]
    D --> E["224×224 logits → sigmoid → threshold 0.5"]
    B --> F["Compare prediction with ground truth"]
    E --> F
    F --> G["Masks, metrics and SQLite history"]
```

The loader converts the X-ray to RGB and fills all annotation polygons into one binary mask; normal images have an empty mask. The training loader validates the original image and annotation dimensions as 224 × 224. The demo uses ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)` for all three models. Each model returns one foreground logit per pixel at 224 × 224; sigmoid and the default threshold of 0.5 produce the binary prediction.

For every image, the backend compares predicted and ground-truth pixels as TP, FP, FN and TN. Dice is `2TP / (2TP + FP + FN)` and IoU is `TP / (TP + FP + FN)`; both are 1 when both masks are empty. It returns the colored overlay and measurements to the browser and stores inference history in SQLite. The local demo uses a single forward pass; the Kaggle test results below use horizontal-flip test-time augmentation (TTA).

### ViT-B/16 with a linear decoder

```mermaid
flowchart LR
    I["224×224 RGB"] --> P["16×16 patches"] --> V["ViT-B/16 encoder"]
    V --> T["196 patch tokens × 768"] --> L["Shared linear 768→1"]
    L --> R["14×14 logits"] --> U["Bilinear upsampling"] --> O["224×224 logits"]
```

The ImageNet-pretrained encoder adds a CLS token and position embeddings, then processes the sequence through 12 Transformer blocks. The CLS output is discarded. One shared linear layer maps each remaining patch token from 768 features to one foreground logit: `768` weights plus `1` bias, or **769 decoder parameters**. The 196 logits are reshaped into a 14 × 14 grid and upsampled; this decoder has no CNN skip branch. The implementation is in `src/xla/models/vit_linear.py`.

### ViT-B/16 with convolutional skip connections

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
---
flowchart LR
    I["RGB X-ray"] --> P["16×16 patches"] --> V["ViT encoder"] --> D["Skip fusion"]
    I --> S["Conv skips"] --> D
    D --> H["Mask head"] --> O["224×224 mask"]
```

| Stage | What it does |
| --- | --- |
| Patch embedding and encoder | Produces 196 patch tokens with 768 features each. Adds CLS and position embeddings, then applies 12 Transformer blocks with 12 heads. |
| Context projection | Drops CLS, reshapes the patch tokens, and projects them to 14×14×128 with a 1×1 convolution. |
| Conv skips | Stride-2 convolutions extract 112×112×24, 56×56×48, and 28×28×64 features from the original input. |
| Skip fusion | Bilinear upsampling and concatenation at each scale give 28×28×96, 56×56×64, and 112×112×32 features. Each fusion block uses conv 3×3, GroupNorm, and GELU. |
| Mask head | A 1×1 convolution produces 112×112×1 logits before bilinear upsampling to the input size. |

The implementation is in `src/xla/models/vit_detail.py`.

### EfficientViT-Seg-B1

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
---
flowchart LR
    I["RGB X-ray"] --> B["B1 backbone"] --> P["Stages 2–4"]
    P --> F["Feature sum"] --> H["Mask head"] --> O["224×224 mask"]
```

| Stage | What it does |
| --- | --- |
| Stem and stage 1 | Extracts 112×112×16 and then 56×56×32 features. |
| Stages 2–4 | Outputs 28×28×64, 14×14×128, and 7×7×256. Stage 2 uses three MBConv blocks. Stages 3 and 4 begin with downsampling MBConv, then use three and four EfficientViT blocks with LiteMLA and MBConv. |
| Feature sum | Projects each stage to 64 channels with a 1×1 convolution, resizes by 1×, 2×, and 4×, then adds the three 28×28 maps. |
| Mask head | Three residual MBConv blocks and a 1×1 convolution produce 28×28×1 logits before bilinear upsampling to the input size. |

The demo adapter is in `demo/backend/models.py`. The upstream revision is recorded in `docs/sources.md`.

### Training and evaluation protocol

The three Kaggle runs use the same filtered data: **1,302 tumor-positive training images**, 562 validation images and 561 test images. The training loader applies horizontal flips with probability 0.5 and rotations up to ±15° with probability 0.5, using the same transform for image and mask. Validation and test are not randomly augmented.

| Setting | ViT-Detail and ViT Linear | EfficientViT-Seg-B1 |
| --- | --- | --- |
| Initialization | torchvision ViT-B/16 ImageNet-1K encoder | timm EfficientViT-B1 ImageNet-1K backbone |
| Optimizer | AdamW: backbone `2e-5`, decoder `2e-4` | AdamW: full model `2e-4` |
| Shared settings | 50 epochs, batch size 8, seed 42, weight decay `0.01`; cosine schedule to `1e-6` | Same |
| Loss | Weighted BCE with foreground weight 10 plus batch soft Dice loss, smoothing 1 | Same |

The checkpoint with the highest **pixel-pooled foreground Dice on validation** at threshold 0.5 is selected; the test split does not select the checkpoint. The chosen ViT-Detail and ViT Linear checkpoints are from epochs 32 and 30, respectively. For Kaggle test scoring, the model averages probabilities for the original image and a horizontal flip after restoring the flipped output's orientation, then thresholds the average at 0.5. The web demo omits TTA, so its measurements should not be treated as the same protocol as the Kaggle results. See `docs/experiments.md` and the notebooks in `notebooks/` for the full configurations.

### Repository tree

```text
start-web.ps1      Windows web launcher
requirements.txt   Python dependencies for the demo and training
demo/              Browser UI, HTTP API, and SQLite storage
src/xla/           Data loaders, models, training loops, and Segmenter code
scripts/           Data preparation, training, and notebook packaging
notebooks/         Kaggle jobs and metadata
configs/           Model, dataset, and experiment configuration
data/              Local datasets and split manifests
outputs/           Checkpoints, Kaggle results, and demo history
docs/              Data protocol, experiments, and references
material/          Demo screenshots and video clips
paper/             Research papers
tests/             Python tests
```

## Quick Start

Install Python 3.10 or newer. From the repository root on Windows, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-web.ps1
```

Open `http://127.0.0.1:8765` when the server reports that it is ready. Select **So sánh** to compare the models on one image or run the filtered test set. Press **Ctrl+C** to stop the server. Add `-Port 8766` if the default port is busy.

The launcher downloads the public BTXRD archive, test manifest, and two public checkpoints (about 410 MB). It verifies SHA-256 and reuses local files on later runs. The first download of ViT Linear (327 MiB) uses the Kaggle CLI, requires a signed-in Kaggle account, and comes from version 1 of the public notebook. If you received the checkpoint separately, place it at the path below or set `XLA_VIT_LINEAR_CHECKPOINT` to its location.

| Public Kaggle release | Contents |
| --- | --- |
| `vtan2405/bonescope-btxrd-splits` | Image and mask annotation archive, train/validation/test manifests, and the matched 1,302-image tumor-only training manifest |
| `vtan2405/bonescope-btxrd-checkpoints` | Public ViT-Detail and EfficientViT weights |

| Demo model | Default checkpoint |
| --- | --- |
| ViT-B/16 with convolutional skip connections | `outputs/kaggle_checks/vit-detail/best_vit_detail.pt` · epoch 32 · threshold 0.5 |
| ViT-B/16 + Linear decoder | `outputs/kaggle_checks/vit-linear/best_vit_linear.pt` · epoch 30 · threshold 0.5 |
| EfficientViT-Seg-B1 | `outputs/kaggle_checks/efficientvit/best_evit_seg_btxrd.pth` · threshold 0.5 |

The archive is cached under `data/raw/` and the test manifest under `data/splits/`. Git ignores downloaded weights, dataset files, and generated reports. To override a checkpoint, set `XLA_VIT_DETAIL_CHECKPOINT`, `XLA_VIT_LINEAR_CHECKPOINT`, or `XLA_EFFICIENTVIT_CHECKPOINT`.

## Evaluation

### Dataset

Kaggle version 2 stores the exact `btxrd_final.zip` archive as `btxrd_final.bin` to preserve its checksum. The launcher restores the `.zip` extension locally. The archive comes from Hugging Face revision `cf8b0569b18e43e7cecab412a06e60aeaf258b32`. The manifests exclude byte-identical images with conflicting labels and training images duplicated in held-out sets. Yao et al. published BTXRD under CC BY 4.0. The dataset record and split protocol are in `docs/btxrd_data.md`.

| Split after filtering | Normal | Tumor | Total |
| --- | ---: | ---: | ---: |
| Train | 1,311 | 1,302 | 2,613 |
| Validation | 282 | 280 | 562 |
| Test | 281 | 280 | 561 |

### Kaggle results

All three runs trained on the same **1,302 tumor-positive images**. Checkpoints were selected on 562 validation images and scored on the same **561 test images** at threshold 0.5 with horizontal-flip test-time augmentation.

| Model | Pixel micro Dice | Pixel micro IoU | Mean Dice on tumor images | Normal images with <25 predicted foreground pixels | Parameters (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ViT-Detail | 70.51% | 54.45% | 52.80% | 59.07% | 86.21 |
| ViT Linear | 71.29% | 55.39% | 49.58% | 63.35% | 85.80 |
| EfficientViT-Seg-B1 | **74.04%** | **58.78%** | **57.09%** | **69.04%** | **4.78** |

ViT Linear exceeds ViT-Detail by **0.78 percentage points** in pixel micro Dice. ViT-Detail exceeds ViT Linear by **3.21 points** in mean Dice across tumor images, where each image has equal weight. EfficientViT leads on all four reported segmentation metrics.

The earlier ViT Mask Transformer run recorded 62.38% pixel micro Dice and 45.33% pixel micro IoU on validation at threshold 0.7.

### Local demo measurements

The demo uses one forward pass per model per image. It reports per-image Dice and IoU. When both masks are empty, each score is 1. Batch reports also include pixel-pooled Dice and IoU and flag a normal image at one or more predicted foreground pixels. Latency measures the forward pass. RAM uses process RSS, VRAM uses PyTorch tensor allocations, and GFLOPs reflect operators supported by the PyTorch counter.

Before a demo batch run, the backend checks image decoding, dimensions, SHA-256, annotation and mask consistency, and byte-level duplicates. The charts below come from a local CPU run on all **560 verified images** (279 with tumors and 281 normal). The browser and ZIP share the same Matplotlib charts.

<details>
<summary><strong>Segmentation quality</strong> · overlap, false positives, and per-image Dice</summary>

![Three-model comparison of pooled Dice, pooled IoU, and false positives on normal images](material/accuracy.png)

![Three-model comparison of precision, recall, and pixel accuracy](material/precision-recall.png)

![Pairwise Dice scatter plots for all three models on tumor images](material/paired-dice.png)

</details>

<details>
<summary><strong>Inference performance</strong> · speed, resource usage, and model size</summary>

![Three-model comparison of latency, p95 latency, and throughput](material/latency.png)

![Three-model comparison of CPU and memory usage](material/resources.png)

![Three-model comparison of parameter count and GFLOPs per forward pass](material/complexity.png)

</details>

## Documentation

| Guide | Contents |
| --- | --- |
| `docs/btxrd_data.md` | Dataset revision, duplicate filtering, and split generation |
| `docs/experiments.md` | Training configurations, Kaggle outputs, and earlier runs |
| `docs/sources.md` | Papers, models, and upstream licenses |

### Development

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m xla doctor
.\.venv\Scripts\python.exe -m pytest -q
```

Run `python -m demo.build_site` with the local dataset to build a static demo with images and ground truth.
