Marine Oil Spill Semantic Segmentation

This repository contains the code and methodology for a highly specialized computer vision project aimed at detecting and geographically mapping marine oil spills from satellite imagery.

By framing this problem as a semantic segmentation task, the model not only classifies the presence of oil but precisely traces its exact geometric boundaries.

📌 Project Overview

Marine oil spills represent catastrophic environmental hazards. Timely and accurate detection is critical for rapid mitigation and cleanup. However, automated detection from satellite imagery presents severe challenges, primarily due to extreme class imbalance and environmental look-alikes (e.g., sun-glare, wind-roughened water, and biological slicks) that mimic the appearance of oil.

This project tackles these challenges head-on by utilizing a state-of-the-art encoder-decoder architecture combined with aggressively engineered loss functions specifically designed to hunt for microscopic anomalies rather than defaulting to the majority background class.

📊 The Dataset

The model is trained on a highly constrained and imbalanced dataset(M4D) consisting of satellite imagery.

Training Set: 951 images

Validation Set: 51 images

Classes:

Sea (Majority Background)

Oil (Primary Target)

Look-alikes (Waves/Sun-glare - The primary source of false positives)

Ships (Microscopic Targets)

Land (Secondary Background)

The "Background Bias" Problem

Because Sea and Land dominate over 90% of the pixel space in the dataset, standard convolutional neural networks will lazily predict these classes to achieve high overall "Pixel Accuracy." This project explicitly rejects Pixel Accuracy as a valid metric, focusing entirely on maximizing the Intersection over Union (IoU) of the minority target classes.

🧠 Model Architecture

The system utilizes an encoder-decoder framework to balance high-level feature extraction with high-resolution spatial reconstruction.

Decoder: DeepLabV3+

Utilizes Atrous Spatial Pyramid Pooling (ASPP) with dilated convolutions to capture multi-scale context, ensuring that both massive oil slicks and tiny 40-pixel ships are captured without losing spatial resolution.

Encoder (Backbone): EfficientNetV2-S

Chosen for its highly efficient parameter count and utilization of Fused-MBConv blocks, allowing for rapid training and excellent feature extraction without overwhelming VRAM limits.

⚙️ The Algorithmic Solution (Loss Engineering)

To force the model to stop guessing "Sea" and actively hunt for "Oil" and "Ships", we abandoned standard Cross-Entropy loss in favor of a heavily customized, multi-component loss function dubbed ProfessorLoss.

This custom loss function acts as a boardroom of mathematical executives, guiding the optimizer:

Dice Loss (The Architect): Directly optimizes for Intersection over Union (IoU) by measuring the geometric overlap between the prediction and the ground truth.

Focal Tversky Loss (The Anomaly Hunter): Tuned with specific $\alpha$ and $\beta$ parameters to aggressively penalize False Negatives (missing oil) more than False Positives, counteracting the class imbalance.

Boundary Loss (The Edge Refiner): Forces the network to pay attention to the crisp perimeters of the masks, crucial for differentiating oil from the fuzzy edges of look-alikes.

Asymmetrical Class Weighting

To further direct the optimizer, we apply massive asymmetrical weights to the loss calculation. For example, missing a pixel of Oil is mathematically penalized at a factor of 8.0, while missing a pixel of Sea is only penalized at 0.1. This forces the model to expend its computational energy on the anomalies.

🚀 Performance & Results

By fine-tuning the loss functions and batch dynamics (operating at an effective batch size of 16 to maintain optimal BatchNorm statistics while retaining helpful gradient noise), the model breaks through standard plateaus.

Peak Inference Metrics:

Overall Accuracy: 96.27%

Mean IoU (mIOU): ~70.0%

Oil Class IoU: ~60.0% (Achieved via "Oil-Dictator" weighting strategy)

Ship Class Recall: Massive boosts achieved via targeted ASPP preservation.


