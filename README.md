# Marine Oil Spill Semantic Segmentation

5-class semantic segmentation of marine oil spills from Synthetic Aperture Radar (SAR) satellite imagery using PyTorch (`DeepLabV3+` + `EfficientNetV2-S` + depthwise-separable refinement head) and imbalance-aware composite loss engineering.

By framing oil spill detection as pixel-level semantic segmentation, the model traces exact spill boundaries while separating true oil slicks from environmental look-alikes (sun-glare, wind-roughened water, and biological slicks) and microscopic ships.

---

## Qualitative Results

Each triplet displays **Satellite SAR Input (left)** | **Ground Truth Mask (center)** | **Model Prediction (right)**.

**Mask Legend:** `Black` Sea Surface · `Cyan` Oil Spill · `Red` Look-alike · `Green` Land · `Brown` Ship

| Coastal Channel Slick & Land Boundaries | Complex Branching Oil Slick |
| :---: | :---: |
| ![Coastal channel segmentation](assets/sample_coastal_slick.jpg) | ![Complex branching oil slick segmentation](assets/sample_branching_slick.jpg) |

| Narrow Slick + Look-Alike Separation | Challenging Look-Alike Ambiguity Case |
| :---: | :---: |
| ![Narrow slick and look-alike segmentation](assets/sample_narrow_slick_lookalike.jpg) | ![Ambiguous look-alike failure analysis](assets/sample_ambiguous_lookalike.jpg) |

---

## Results (M4D Validation Split — 150 Epochs)

Logged from the best validation checkpoint (Epoch 147 / 150) at **`512 × 512`** input resolution (effective batch size 16):

### Overall Metrics
| Metric | Score |
| :--- | :---: |
| **Mean IoU (mIoU)** | **`74.38%`** |
| **Mean Dice / F1** | **`83.77%`** |
| **Mean Recall** | **`82.87%`** |
| **Overall Pixel Accuracy** | **`97.23%`** |
| **Input Resolution** | `512 × 512` (bilinear upsampled to native) |
| **Dataset Split Strategy** | M4D benchmark split: `951` train / `51` validation SAR images (strictly disjoint) |

### Per-Class Breakdown
| Class | IoU | Dice / F1 | Recall | Role / Challenge |
| :--- | :---: | :---: | :---: | :--- |
| **Sea Surface** | `97.13%` | `98.54%` | `98.94%` | Majority background (>85% of pixels) |
| **Oil Spill** | **`61.15%`** | **`75.08%`** | **`71.12%`** | Primary target; heavily weighted (`8.0×`) |
| **Look-alike** | `62.72%` | `76.73%` | `79.55%` | Sun-glare, waves, biogenic slicks |
| **Ships** | `54.66%` | `70.45%` | `66.90%` | Microscopic ~40 px targets |
| **Land** | `96.22%` | `98.06%` | `97.82%` | Secondary coastal background |

---

## Architecture & Loss Engineering

- **Encoder (`src/training/encoder_models.py`):** Pretrained `EfficientNetV2-S` (Fused-MBConv blocks for parameter-efficient multi-scale feature extraction within constrained VRAM).
- **Decoder & Refinement (`src/training/seg_models.py`):** `DeepLabV3+` ASPP decoder emitting 256-channel features into a `DepthwiseSeparableConv` refinement stage before the final `1×1` 5-class classifier.
- **Composite Loss (`src/training/train.py`):** Replaces vanilla Cross-Entropy with **Dice Loss + Focal Tversky Loss + Boundary Loss** and asymmetrical class weights (`8.0×` Oil vs. `0.1×` Sea) to prevent majority-class collapse.

---

## Quickstart & Reproducible Evaluation

```bash
git clone https://github.com/mananchothani2006/Oil-Spill-Detection.git
cd Oil-Spill-Detection
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Run Training
```bash
python src/training/train.py \
  --dir_dataset ./dataset \
  --which_model efficientnet_v2_s_deeplab_v3 \
  --num_epochs 150
```

### Run Evaluation & Mask Export
```bash
python src/training/inference.py \
  --dir_dataset ./dataset \
  --num_classes 5 \
  --which_model efficientnet_v2_s_deeplab_v3 \
  --file_model_weights ./best_model.pt \
  --dir_out ./predictions
```

---

## Project Structure

```text
Oil-Spill-Detection/
├── pyproject.toml
├── requirements.txt
├── src/
│   └── training/
│       ├── dataset.py               # M4D SAR dataset loader & augmentations
│       ├── encoder_models.py        # EfficientNetV2-S & ResNet backbones
│       ├── seg_models.py            # DeepLabV3+ + depthwise-separable refinement head
│       ├── train.py                 # Composite loss training & validation loop
│       └── inference.py             # CLI evaluation, mIoU/F1 metrics & mask export
├── notebooks/
│   └── oil_spill_segmentation.ipynb # Kaggle training run & logged epoch metrics
├── assets/                          # Side-by-side SAR input / GT / prediction visuals
├── LICENSE                          # MIT License
└── README.md
```
