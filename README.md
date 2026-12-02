<h1 align="center">BoneScope</h1>

<h3 align="center">Bone Tumor Segmentation &amp; Model Comparison Workspace</h3>

<p align="center">
  Explore bone tumor masks on X-rays and compare ViT-Detail, ViT Linear, and EfficientViT on BTXRD.
</p>

<p align="center">
  <a href="README.md"><img alt="Language: English" src="https://img.shields.io/badge/LANGUAGE-ENGLISH-2563eb?style=for-the-badge"></a>
  <a href="README.vi.md"><img alt="Ngôn ngữ: Tiếng Việt" src="https://img.shields.io/badge/NG%C3%94N%20NG%E1%BB%AE-TI%E1%BA%BENG%20VI%E1%BB%86T-20604a?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&amp;logoColor=black">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-003B57?logo=sqlite&amp;logoColor=white">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-147CB3?logo=kaggle&amp;logoColor=white">
</p>

<p align="center"><strong>Digital Image Processing Seminar · BTXRD Bone Tumor Segmentation</strong></p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#features">Features</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#documentation">Documentation</a>
</p>

---

## Overview

BoneScope compares **ViT-Detail**, **ViT Linear**, and **EfficientViT-Seg-B1** for binary bone tumor segmentation. Each model predicts a foreground mask from a 224 × 224 X-ray. The repository contains the training code, Kaggle notebooks, and a local browser demo that shows model predictions alongside ground truth.

## Features

- Browse 561 test images with polygon-derived ground truth and model overlays.
- Compare Dice, IoU, latency, throughput, RAM, CPU, VRAM, parameter count, and GFLOPs on the same image.
- Run all three models on the same 560 quality-checked test images, track progress, and stop after the current image.
- After a completed run, view the aggregate charts and download a ZIP with PNG charts, per-image CSV, summary data, and the exact test-image selection.
- Filter SQLite-backed inference history by session or batch run, expand charts, and export CSV.

## Gallery

![One BTXRD image, its ground truth, and masks predicted by ViT-Detail, ViT Linear, and EfficientViT](material/three-model-comparison.png)

| ViT-Detail segmentation | EfficientViT segmentation |
| --- | --- |
| <a href="material/ViT-seg.png"><img src="material/ViT-seg.png" width="440" alt="ViT demo showing a knee X-ray, ground-truth mask, and predicted tumor overlay"></a> | <a href="material/EViT-seg.png"><img src="material/EViT-seg.png" width="440" alt="EfficientViT demo showing a shoulder X-ray, ground-truth mask, and predicted tumor overlay"></a> |

### Live segmentation · 0:16

![Looping demo of ViT and EfficientViT segmenting successive X-rays in BoneScope](material/live-segmentation-loop.webp)

[Original MP4](material/chay-tung-fig-evit-vit.mp4)

### Inference history · 0:52

![Looping demo of inference latency and throughput charts updating after each run](material/inference-history-loop.webp)

[Original MP4](material/vid-compare-vit-evit.mp4)

### Example charts from the ViT-Detail and EfficientViT run

| Aggregate accuracy | Dice per tumor image |
| --- | --- |
| <a href="material/accuracy.png"><img src="material/accuracy.png" width="440" alt="Pooled Dice, pooled IoU, and false positives on normal images"></a> | <a href="material/paired-dice.png"><img src="material/paired-dice.png" width="224" alt="Scatter plot of ViT and EfficientViT Dice on each tumor image"></a> |
| **Latency and throughput** | **Runtime resources** |
| <a href="material/latency.png"><img src="material/latency.png" width="440" alt="Latency distribution, p95 latency, and forward throughput"></a> | <a href="material/resources.png"><img src="material/resources.png" width="440" alt="RAM and CPU measurements, with VRAM unavailable in this CPU run"></a> |
| **Parameters and GFLOPs** | **Side-by-side predictions** |
| <a href="material/complexity.png"><img src="material/complexity.png" width="320" alt="Model parameter count and GFLOPs per forward pass"></a> | <a href="material/ViT-EViT-compare.png"><img src="material/ViT-EViT-compare.png" width="440" alt="One X-ray with ground truth and predictions from both models"></a> |

## Architecture

All three models take a 224 × 224 RGB X-ray with ImageNet normalization. The demo resizes each model's logits to 224 × 224, applies sigmoid, and thresholds at 0.5. The backend compares the masks against the rasterized BTXRD polygons, sends overlays and metrics to the browser, and stores measurements in SQLite.

### ViT-B/16 with a linear decoder

The encoder produces a 14 × 14 grid of patch tokens. A shared linear layer with 769 parameters maps each token to a foreground logit, followed by bilinear upsampling. [ViT Linear implementation](src/xla/models/vit_linear.py)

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

[ViT implementation](src/xla/models/vit_detail.py)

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

[Demo adapter](demo/backend/models.py) · [Pinned upstream segmentation head](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/efficientvit/models/efficientvit/seg.py)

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

Open [BoneScope locally](http://127.0.0.1:8765) when the server reports that it is ready. Select **So sánh** to compare the models on one image or run the filtered test set. Press **Ctrl+C** to stop the server. Add `-Port 8766` if the default port is busy.

The launcher downloads the public BTXRD archive, test manifest, and two public checkpoints (about 410 MB). It verifies SHA-256 and reuses local files on later runs. The first download of ViT Linear (327 MiB) uses the Kaggle CLI and an account with access to the private notebook. If you received the checkpoint separately, place it at the path below or set `XLA_VIT_LINEAR_CHECKPOINT` to its location. [ViT Linear Kaggle output](https://www.kaggle.com/code/vtan2405/xla-btxrd-vit-linear-vs-baselines/output) · [Python requirements](requirements.txt)

| Public Kaggle release | Contents |
| --- | --- |
| [BTXRD dataset and splits](https://www.kaggle.com/datasets/vtan2405/bonescope-btxrd-splits) | Image and mask annotation archive, train/validation/test manifests, and the matched 1,302-image tumor-only training manifest |
| [ViT-Detail and EfficientViT checkpoints](https://www.kaggle.com/datasets/vtan2405/bonescope-btxrd-checkpoints) | Public PyTorch weights for the two baseline models |

| Demo model | Default checkpoint |
| --- | --- |
| ViT-B/16 with convolutional skip connections | `outputs/kaggle_checks/vit-detail/best_vit_detail.pt` · epoch 32 · threshold 0.5 |
| ViT-B/16 + Linear decoder | `outputs/kaggle_checks/vit-linear/best_vit_linear.pt` · epoch 30 · threshold 0.5 |
| EfficientViT-Seg-B1 | `outputs/kaggle_checks/efficientvit/best_evit_seg_btxrd.pth` · threshold 0.5 |

The archive is cached under `data/raw/` and the test manifest under `data/splits/`. Git ignores downloaded weights, dataset files, and generated reports. To override a checkpoint, set `XLA_VIT_DETAIL_CHECKPOINT`, `XLA_VIT_LINEAR_CHECKPOINT`, or `XLA_EFFICIENTVIT_CHECKPOINT`.

## Evaluation

### Dataset

Kaggle version 2 stores the exact `btxrd_final.zip` archive as `btxrd_final.bin` to preserve its checksum. The launcher restores the `.zip` extension locally. The archive comes from Hugging Face revision `cf8b0569b18e43e7cecab412a06e60aeaf258b32`. The manifests exclude byte-identical images with conflicting labels and training images duplicated in held-out sets. The original BTXRD dataset is published by Yao et al. under CC BY 4.0. [Original dataset record](https://api.figshare.com/v2/articles/27865398) · [Split protocol](docs/btxrd_data.md)

| Split after filtering | Normal | Tumor | Total |
| --- | ---: | ---: | ---: |
| Train | 1,311 | 1,302 | 2,613 |
| Validation | 282 | 280 | 562 |
| Test | 281 | 280 | 561 |

### Kaggle results

All three runs trained on the same **1,302 tumor-positive images**. Checkpoints were selected on 562 validation images and scored on the same **561 test images** at threshold 0.5 with horizontal-flip test-time augmentation.

| Model | Pixel micro Dice | Pixel micro IoU | Mean Dice on tumor images | Normal images with <25 predicted foreground pixels | Parameters (M) | Kaggle output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ViT-Detail | 70.51% | 54.45% | 52.80% | 59.07% | 86.21 | [Output](https://www.kaggle.com/code/vtan2405/xla-btxrd-vit-detail-vs-efficientvit/output) |
| ViT Linear | 71.29% | 55.39% | 49.58% | 63.35% | 85.80 | [Output](https://www.kaggle.com/code/vtan2405/xla-btxrd-vit-linear-vs-baselines/output) |
| EfficientViT-Seg-B1 | **74.04%** | **58.78%** | **57.09%** | **69.04%** | **4.78** | [Output](https://www.kaggle.com/code/qunthy/efficientvit-seg/output) |

ViT Linear exceeds ViT-Detail by **0.78 percentage points** in pixel micro Dice. ViT-Detail exceeds ViT Linear by **3.21 points** in mean Dice across tumor images, where each image has equal weight. EfficientViT leads on all four reported segmentation metrics. [Experiment setup and earlier Segmenter runs](docs/experiments.md)

The earlier ViT Mask Transformer run recorded 62.38% pixel micro Dice and 45.33% pixel micro IoU on validation at threshold 0.7.

### Local demo measurements

The demo uses one forward pass per model per image. It reports per-image Dice and IoU. When both masks are empty, each score is 1. Batch reports also include pixel-pooled Dice and IoU and flag a normal image at one or more predicted foreground pixels. Latency measures the forward pass. RAM uses process RSS, VRAM uses PyTorch tensor allocations, and GFLOPs reflect operators supported by the PyTorch counter.

Before a demo batch run, the backend checks image decoding, dimensions, SHA-256, annotation and mask consistency, and byte-level duplicates. The current selection contains 279 tumor images and 281 normal images. The browser and ZIP share the same Matplotlib charts.

## Documentation

| Guide | Contents |
| --- | --- |
| [BTXRD data protocol](docs/btxrd_data.md) | Dataset revision, duplicate filtering, and split generation |
| [Experiments](docs/experiments.md) | Training configurations, Kaggle notebooks, and results |
| [Sources and licenses](docs/sources.md) | Papers, models, and upstream licenses |

### Development

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m xla doctor
.\.venv\Scripts\python.exe -m pytest -q
```

Run `python -m demo.build_site` with the local dataset to build a static demo with images and ground truth.
