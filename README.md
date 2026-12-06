# Marine Oil Spill Semantic Segmentation

Semantic segmentation of marine oil spills from Synthetic Aperture Radar (SAR) satellite imagery using PyTorch (`DeepLabV3+` + `EfficientNetV2-S`) and custom imbalance-aware loss engineering.

By framing oil spill detection as a 5-class semantic segmentation task, the model not only detects the presence of oil but traces its geometric boundaries while distinguishing real spills from environmental look-alikes (sun-glare, wind-roughened water, and biological slicks).

---

## Qualitative Results

Each sample shows **Input SAR Image (left)** | **Ground Truth Mask (center)** | **Model Prediction (right)**.

**Mask Legend:** `Black` Sea Surface · `Cyan` Oil Spill · `Red` Look-alike · `Green` Land · `Brown` Ship

| Coastal Channel Slick & Land Boundaries | Complex Branching Oil Slick |
| :---: | :---: |
| ![Coastal channel segmentation](assets/sample_coastal_slick.jpg) | ![Complex branching oil slick segmentation](assets/sample_branching_slick.jpg) |

| Narrow Slick + Look-Alike Separation | Challenging Look-Alike Ambiguity Case |
| :---: | :---: |
| ![Narrow slick and look-alike segmentation](assets/sample_narrow_slick_lookalike.jpg) | ![Ambiguous look-alike failure analysis](assets/sample_ambiguous_lookalike.jpg) |

---

## Quantitative Performance

Trained with an effective batch size of 16 to preserve stable BatchNorm statistics while retaining useful gradient noise:

| Metric | Result |
| :--- | :---: |
| **Overall Pixel Accuracy** | `96.27%` |
| **Mean IoU (mIoU)** | `~70.0%` |
| **Oil Class IoU** | `~60.0%` |

---

## Dataset (M4D Oil Spill Detection Dataset)

| Split | Images |
| :--- | :---: |
| **Training Set** | 951 |
| **Validation Set** | 51 |

**Classes:**
1. **Sea Surface** — Majority background
2. **Oil Spill** — Primary target
3. **Look-alikes** — Waves, sun-glare, and biological slicks (primary source of false positives)
4. **Ships** — Microscopic targets (~40 px)
5. **Land** — Secondary background

### Addressing Background Bias
Because Sea and Land dominate over 90% of pixels, standard CNNs can achieve high pixel accuracy while missing minority classes. This project prioritizes **per-class Intersection over Union (IoU)**—especially Oil IoU and Ship recall—rather than raw pixel accuracy.

---

## Model Architecture

- **Decoder:** `DeepLabV3+` — Uses Atrous Spatial Pyramid Pooling (ASPP) with dilated convolutions to capture multi-scale context for both large oil slicks and tiny ships without losing spatial resolution.
- **Encoder (Backbone):** `EfficientNetV2-S` — Parameter-efficient Fused-MBConv blocks enabling strong feature extraction within constrained VRAM budgets.

---

## Loss Engineering (`ProfessorLoss`)

To overcome severe class imbalance and ambiguous boundaries, standard Cross-Entropy was replaced with a composite multi-component loss:

- **Dice Loss:** Directly optimizes geometric overlap (IoU) between predicted and ground-truth masks.
- **Focal Tversky Loss:** Tuned with asymmetric $\alpha$ and $\beta$ parameters to penalize False Negatives (missed oil) more heavily than False Positives.
- **Boundary Loss:** Emphasizes crisp mask perimeters to separate oil slicks from fuzzy look-alike edges.
- **Asymmetrical Class Weighting:** Missing an Oil pixel is penalized at `8.0×`, whereas Sea background is weighted at `0.1×`, directing gradient updates toward minority anomalies.

---

## Project Structure

```text
Oil-Spill-Detection/
├── oil_spill_segmentation.ipynb  # End-to-end data pipeline, DeepLabV3+ training & evaluation
├── assets/                       # Qualitative SAR input / ground-truth / prediction comparisons
├── LICENSE                       # MIT License
└── README.md
```
