# ViT-ISR-Tiny: Vision Transformer for ×4 Image Super-Resolution

![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)
![PSNR](https://img.shields.io/badge/Test%20PSNR-23.30%20dB-green)
![Params](https://img.shields.io/badge/Parameters-786K-lightgrey)


A Vision Transformer for ×4 image super-resolution — built entirely from scratch in PyTorch, trained on 76,716 real-world images from the LSDIR benchmark, a tiny model with fewer than one million parameters

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/Sathya77/ViT-ISR-Tiny-LSDIR)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-blue)](https://huggingface.co/Sathya77/ViT-ISR-Tiny-LSDIR)

---

## What it does

Takes a low-resolution image and reconstructs a ×4 higher-resolution version using global self-attention — capturing long-range spatial relationships across the entire image rather than just local neighborhoods like CNNs do.

---

## Architecture

The pipeline: patch embed → transformer blocks → reshape → PixelShuffle upsample → RGB output.

| Component | Details |
|-----------|---------|
| Patch size | 2×2 → 1,024 tokens per image |
| Embedding dim | 64 |
| Transformer blocks | 6 (pre-norm, residual) |
| Attention heads | 4 |
| MLP hidden dim | 256 |
| Upsampling | 3× PixelShuffle ×2 (×8 from the token grid; with patch size 2 the net scale is ×4) |
| Parameters | ~786K · ~3 MB (fp32) |

**Why pre-norm:** LayerNorm before each sub-layer keeps the residual path clean, stabilizing training in deep stacks.

**Why PixelShuffle:** Learned upsampling — the model decides what to put in new pixels by redistributing channel information into space, rather than stretching with interpolation.

**Why patch size 2:** Finer tokens preserve more spatial detail for reconstruction. Larger patches are cheaper but lose the high-frequency information SR depends on.

---

## Training

| Setting | Value |
|---------|-------|
| Dataset | LSDIR (76,716 train / 4,263 test) |
| Optimizer | AdamW (lr=2e-4) |
| Loss | L1 |
| Mixed precision | fp16 AMP |
| Batch size | 16 |
| Degradation | Bicubic ×4 downscaling |
| Hardware | RTX 4060 Laptop (8GB) |

**Test PSNR: 23.30 dB** — evaluated on the held-out test split (never seen during training or checkpoint selection).

### Compared with bicubic

`python evaluate.py path/to/images/` shrinks each image ×4, upscales it back and compares whole images in RGB. On the
100 DIV2K validation pictures in their ×4-reduced version (about 510 pixels wide):

| Method | PSNR | SSIM |
|---|---|---|
| **ViT-ISR-Tiny** | **24.27 dB** | **0.7961** |
| Bicubic | 23.64 dB | 0.7624 |

Per-image scores are in [results/div2k_valid_x4.csv](results/div2k_valid_x4.csv). These pictures are smaller and more
detailed than the full-size DIV2K images, so do not compare these numbers with published full-size results.

---

## Usage

```python
from PIL import Image

from vit_isr.inference import load_model
from vit_isr.upscale import upscale_image

model = load_model()                                   # downloads sr_best.pt on first use
upscale_image(model, Image.open("photo.png")).save("photo_x4.png")
```

---

## Repository

| File | What it is |
|---|---|
| `ISR_Transformer.ipynb` | Model, data pipeline (LSDIR), training and evaluation |
| `app.py` | Gradio demo (the same app as the live Space) |
| `upscale.py` | Upscale an image file of any size |
| `evaluate.py` | PSNR and SSIM on a folder of images, next to bicubic |
| `vit_isr/` | Model, checkpoint loading, tiling and metrics, with tests in `tests/` |
| `config.json` / `training_config.json` | Architecture and training settings |
| `samples/` | Low-resolution example inputs |

## Sample inputs

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| ![1](samples/1.png) | ![2](samples/2.png) | ![3](samples/3.png) | ![4](samples/4.png) | ![5](samples/5.png) |

## Run the demo locally

```bash
pip install -r requirements.txt
python app.py
```

Or with Docker:

```bash
docker build -t vit-isr-tiny .
docker run -p 7860:7860 vit-isr-tiny
```

Upscale a file from the command line:

```bash
python upscale.py photo.png photo_x4.png
```

The checkpoint (`sr_best.pt`) is downloaded from the
[Hugging Face model repo](https://huggingface.co/Sathya77/ViT-ISR-Tiny-LSDIR) on first start.
