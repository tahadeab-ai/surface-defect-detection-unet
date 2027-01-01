# 🏭 Automated Industrial Surface Defect Semantic Segmentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahadeab-ai/surface-defect-detection-unet/blob/main/notebooks/defect_segmentation_colab.ipynb)
[![GitHub Release](https://img.shields.io/github/v/release/tahadeab-ai/surface-defect-detection-unet?color=blue&logo=github)](https://github.com/tahadeab-ai/surface-defect-detection-unet/releases/latest)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SMP](https://img.shields.io/badge/SMP-ResNet34--UNet-007ACC)](https://github.com/qubvel/segmentation_models.pytorch)
[![Albumentations](https://img.shields.io/badge/Albumentations-CLAHE%20%26%20Aug-4A90E2)](https://albumentations.ai/)
[![Gradio](https://img.shields.io/badge/Gradio-Interactive%20UI-FF7C00?logo=gradio&logoColor=white)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Computer vision project for pixel-level defect segmentation on industrial steel, metal sheets, and manufacturing surfaces using PyTorch, U-Net, Contrast Limited Adaptive Histogram Equalization (CLAHE), and Automatic Mixed Precision (AMP).**

---

## 🖥️ Gradio Demo Screenshot

The repository includes a Gradio app for segmenting surface images with an adjustable confidence threshold and contour-size filter. This archived screenshot shows an earlier interface; it is not a hosted demo or a current UI acceptance result.

![Gradio app screenshot](assets/gradio_demo.png)

*Archived earlier UI: a prototype PASS/FAIL indicator, predicted region count, and predicted mask coverage. The current demo does not display a quality verdict.*

See [demo interaction and visual qualification contract](docs/DEMO_UI_CONTRACT.md) for the current input/result behavior and remaining UI checks.

---

## 📌 Project Scope

Segmentation adds a predicted pixel mask rather than a bounding box alone. The app reports the share of image pixels marked as defects in that mask. This is an image-space estimate, not a calibrated physical area measurement. The current demo displays retained predicted regions and the exact submitted image/settings, not a PASS/FAIL judgement. No retained regions does not establish a defect-free surface. This repository does not establish production-line throughput, missed-defect rates, or regulatory compliance.

---

## 🏗️ Architectural Decisions

```mermaid
flowchart TD
    A["Raw Industrial Surface Image<br/>(Harsh Factory Lighting & Glare)"] --> B["CLAHE Lighting Normalization<br/>(clip_limit=2.0, tile_grid=8x8)"]
    B --> C["Synchronized Spatial Augmentation<br/>(Flip, Rotate90, ShiftScaleRotate, GridDistortion)"]
    C --> D["U-Net Architecture<br/>(Pretrained ResNet-34 Encoder)"]
    D --> E["Raw Feature Logits<br/>(Shape: B x 1 x 256 x 256)"]
    E --> F["Imbalance-Aware Combo Loss<br/>(0.5 BCEWithLogits + 0.5 SoftDice)"]
    E --> G["Sigmoid + Threshold & Morphology"]
    G --> H["OpenCV Contour Extraction<br/>(cv2.findContours)"]
    H --> I["Defect Metrics & Semi-Transparent Overlay<br/>(Predicted Regions, Pixel Coverage)"]
```

### 1. Pretrained ResNet-34 Encoder vs. Training From Scratch
The default U-Net uses a **ResNet-34 encoder pretrained on ImageNet**. The repository also contains a scratch baseline configuration; the release history does not report a controlled comparison between these settings.

### 2. Contrast Limited Adaptive Histogram Equalization (CLAHE)
Factory imaging setups suffer from directional glare, non-uniform LED lighting, and oil sheen reflections on metallic plates. Applying standard global histogram equalization amplifies sensor noise. **CLAHE** operates on local tiles (`tile_grid_size=(8, 8)`) and clips contrast amplification (`clip_limit=2.0`). Its effect depends on the input; the published history does not isolate the effect of CLAHE.

### 3. Extreme Class Imbalance Mitigation (Combo Loss)
When defects are rare, pixel accuracy can look high even if a model misses all foreground pixels. The project uses a **Hybrid Combo Loss**:

$$L_{\text{total}} = \alpha \cdot L_{\text{BCEWithLogits}} + \beta \cdot L_{\text{Dice}} \quad (\alpha=0.5, \beta=0.5)$$

- **$L_{\text{BCE}}$**: Provides smooth, stable pixel-level gradients across all pixels.
- **$L_{\text{Dice}}$**: Optimizes soft Dice overlap for the foreground mask.

For micro-defect applications, our codebase also provides **Focal-Tversky Loss** with $\alpha=0.7$ and $\gamma=1.33$ to heavily penalize false negatives.

---

## 📊 Recorded Validation Results

The [v1.1.0 training history](https://github.com/tahadeab-ai/surface-defect-detection-unet/releases/download/v1.1.0/training_history.json) contains 30 epochs for the reported ResNet-34 U-Net run. Peak validation IoU was **0.7559** and peak validation Dice was **0.8610**. At the last epoch, validation loss was **0.5142** and training loss was **0.4045**. These are recorded validation results, not a new rerun, an independent test-set benchmark, or a measurement of inference latency or throughput. The release does not provide comparative results for the other model configurations.

---

## 🖼️ Visual Demonstrations

The repository includes the following example visualizations. They do not establish a reproducible test-set benchmark:

### 1. Qualitative 4-Column Prediction Grid
Four-panel visual comparison across distinct industrial surface defect topologies: **Original Surface**, **Ground Truth Mask**, **U-Net Predicted Binary Mask**, and **Contour Overlay (archived prototype badge, not current UI)**.

![Prediction Grid](assets/prediction_grid.png)

### 2. Training Dynamics & Convergence
Archived plot of loss, IoU, and Dice across the recorded training and validation run.

![Training Curves](assets/training_curves.png)

### 3. Pixel-Level Confusion Matrix & Precision-Recall Curve
Archived pixel confusion matrix and precision–recall plot; the split and generation settings are not established by the images alone.

![Pixel Confusion Matrix](assets/pixel_confusion_matrix.png)

![Precision-Recall Curve](assets/pr_curve.png)

---

## 📁 Repository Directory Structure

```
surface-defect-detection-unet/
├── assets/                              # Example visualizations & demo captures
│   ├── gradio_demo.png                  # Interactive Gradio demo UI capture
│   ├── pixel_confusion_matrix.png       # Normalized pixel-level confusion matrix
│   ├── pr_curve.png                     # Precision-Recall evaluation curve
│   ├── prediction_grid.png              # 4-column qualitative inspection grid
│   └── training_curves.png              # Archived training loss, IoU, and Dice curves
├── app/
│   └── app.py                           # Gradio research-only prediction snapshot UI
├── checkpoints/
│   ├── best_unet_resnet34.pth           # Trained PyTorch weights (available via Release v1.1.0)
│   └── .gitkeep                         # Checkpoints directory placeholder
├── configs/
│   ├── config.yaml                      # Centralized hyperparameters, model specs, and loss configs
│   └── config_baseline.yaml             # Baseline ablation configuration
├── data/
│   ├── raw/                             # Raw dataset storage destination
│   └── processed/                       # Paired image and ground-truth mask manifests
├── docs/
│   └── COLAB_RUNBOOK.md                 # Complete manual execution runbook for Google Colab (T4 GPU)
├── notebooks/
│   └── defect_segmentation_colab.ipynb  # Self-contained Google Colab execution pipeline
├── src/
│   ├── __init__.py
│   ├── dataset.py                       # PyTorch Dataset, CLAHE pipeline, spatial augmentations, RLE/XML rasterizer
│   ├── model.py                         # U-Net factory (ResNet-34 / EfficientNet-B2) + Standard U-Net baseline
│   ├── losses.py                        # Combo Loss (BCE + Dice) and Focal-Tversky Loss for micro-defects
│   ├── train.py                         # AMP training engine, Dice/IoU tracking, checkpointing
│   └── inference.py                     # Defect quantification, OpenCV contour extraction, overlay generator
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## CPU synthetic smoke test

From the repository root, run this check in a Python environment with CPU PyTorch
and the project's validation dependencies. For example, in a fresh Linux Python
3.12 virtual environment:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install albumentations==2.0.8 pyyaml tqdm
NO_ALBUMENTATIONS_UPDATE=1 python -m src.train --smoke-test
```

The environment variable disables Albumentations' update check. The command generates temporary image–mask pairs and uses the regular dataset,
validation transforms, PyTorch batching, and foreground metrics. It checks that a
two-sample batch has float32 images shaped `(2, 3, 32, 48)` and binary float32 masks
shaped `(2, 1, 32, 48)`. It checks IoU, Dice, precision, and recall against perfect
and deliberately perturbed predictions, then prints `CPU synthetic smoke passed`.
Temporary fixtures are cleaned up when the check exits.

This check uses controlled logits. It does not train or run a U-Net, download a
dataset or weights, or validate benchmark results, checkpoint loading, or Gradio.

---

## ⚡ Run & Test in Google Colab (One-Click / Step-by-Step)

The Colab notebook provides steps for running inference on samples, launching Gradio, or training the model. GPU type and availability depend on your Colab runtime.

### Option A: One-Click Interactive Notebook (Recommended)
Click the badge below to open the complete, pre-configured Jupyter notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahadeab-ai/surface-defect-detection-unet/blob/main/notebooks/defect_segmentation_colab.ipynb)

---

### Option B: Run in Any Blank Colab Notebook (Copy-Paste Cells)
Open a blank [Google Colab notebook](https://colab.research.google.com), set runtime to **T4 GPU** (*Runtime → Change runtime type → T4 GPU*), and execute:

#### Step 1: Clone Repository & Install Dependencies
```python
# Verify GPU availability
!nvidia-smi

# Clone repository and enter directory
!git clone https://github.com/tahadeab-ai/surface-defect-detection-unet.git
%cd surface-defect-detection-unet

# Install required packages
!pip install -q -r requirements.txt
```

#### Step 2: Download Real Trained Weights from GitHub Release v1.1.0
```python
import os
os.makedirs("checkpoints", exist_ok=True)

# Download genuine trained PyTorch checkpoint (~279 MB)
!wget -O checkpoints/best_unet_resnet34.pth https://github.com/tahadeab-ai/surface-defect-detection-unet/releases/download/v1.1.0/best_unet_resnet34.pth
!ls -lh checkpoints/
```

#### Step 3: Check Local Checkpoint Availability
```python
# This checks only that the local checkpoint exists, not its provenance or accuracy.
assert os.path.isfile("checkpoints/best_unet_resnet34.pth")
```

Benchmark artifact generation is disabled pending a measured, provenance-bound evaluator. The archived figures are not regenerated by the inference module.

#### Step 4: Review the local interactive demo

Run the local quickstart below on a trusted machine. Do not expose the research demo through a public sharing URL or send real inspection images to an unverified deployment.

#### Step 5: (Optional) Re-Train Model with Automatic Mixed Precision (AMP)
```python
# Download benchmark dataset and execute full 30-epoch training loop
!python -m src.train --config configs/config.yaml
```

*For complete cell-by-cell verification, Kaggle dataset integration, and baseline ablation scripts, see [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md).*

---

## 🚀 Quickstart Guide (Local Environment)

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/tahadeab-ai/surface-defect-detection-unet.git
cd surface-defect-detection-unet

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install project dependencies
pip install -r requirements.txt
```

### 2. Download Real Pretrained Weights from GitHub Release
```bash
# Download the v1.1.0 release checkpoint (~294 MB)
gh release download v1.1.0 -R tahadeab-ai/surface-defect-detection-unet -p best_unet_resnet34.pth -D checkpoints/
```

### 3. Launch Interactive Gradio Inspection App

Benchmark artifact generation is disabled; the app processes only the input image using the available local checkpoint. Synthetic example textures are demonstrations, not benchmark data.
```bash
# Start local Gradio research inspection dashboard
python app/app.py
```
*Open your browser and navigate to `http://localhost:7860` to upload surface images, adjust segmentation thresholds, and review the exact submitted-image prediction snapshot.*

The app requires an existing, compatible local checkpoint. If the checkpoint is missing or rejected, the interface remains available but inspection is disabled and no mask, metric, or quality verdict is produced. Restart after placing a trusted checkpoint in the documented location. This is not a verification of checkpoint provenance or production inspection accuracy.

---

## 📜 License
The repository's source code is under [MIT](LICENSE). Check the terms of any datasets and external or released weights separately; the source-code license is not a blanket grant for those assets.

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
