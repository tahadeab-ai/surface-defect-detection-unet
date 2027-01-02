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

The revised interface has named synthetic example controls, concise prediction metrics and compact visible empty output panels when the checkpoint is unavailable. The [stacked source qualification](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53130139227) used Gradio 6.34.0: 46 source checks, 21 synthetic presentation cases and four real missing-checkpoint browser cases (desktop/compact, light/dark) passed. This does not verify model-ready inference, real defect accuracy, a complete slider-reset interaction, production deployment or industrial quality acceptance. See [demo interaction and qualification details](docs/DEMO_UI_CONTRACT.md).

### Responsive missing-checkpoint interface (actual browser captures)

The following original, unmodified screenshots come from the [stacked Gradio 6.34.0 qualification](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53130139227) at `9d47c6f1`. The real local browser selected a synthetic example and uploaded a generated image while the required checkpoint was absent. The captured app, inference, requirements and test source blobs were verified at their integration point; these captures do not represent later source changes. **Analyze stayed disabled, metrics and prediction images remained empty, and no inspection ran.** Desktop and compact viewports were tested in light and dark mode; the examples are not benchmark or user images.

| Desktop · light | Desktop · dark |
| :---: | :---: |
| <img src="assets/demo-ui/9d47c6f1/missing-desktop-light.png" alt="Desktop light Surface inspection demo, missing checkpoint, disabled Analyze and empty results" width="420"> | <img src="assets/demo-ui/9d47c6f1/missing-desktop-dark.png" alt="Desktop dark Surface inspection demo, missing checkpoint, disabled Analyze and empty results" width="420"> |

<details>
<summary>Compact browser layout — light and dark</summary>

| Compact · light | Compact · dark |
| :---: | :---: |
| <img src="assets/demo-ui/9d47c6f1/missing-compact-light.png" alt="Compact light full browser page, model unavailable and empty inspection outputs" width="195"> | <img src="assets/demo-ui/9d47c6f1/missing-compact-dark.png" alt="Compact dark full browser page, model unavailable and empty inspection outputs" width="195"> |

</details>

These captures establish the tested missing-checkpoint UI behavior only, not model-ready inference, real defect accuracy, industrial acceptance, deployment or physical-device performance. [Screenshot provenance and SHA-256 inventory](docs/DEMO_UI_SCREENSHOTS.md).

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
    H --> I["Defect Metrics & Semi-Transparent Overlay<br/>(Retained Regions, Mask Coverage)"]
```

### 1. Pretrained ResNet-34 Encoder vs. Training From Scratch
The default U-Net uses a **ResNet-34 encoder pretrained on ImageNet**. The repository also contains a scratch baseline configuration; the release history does not report a controlled comparison between these settings.

### 2. Contrast Limited Adaptive Histogram Equalization (CLAHE)
Factory imaging setups suffer from directional glare, non-uniform LED lighting, and oil sheen reflections on metallic plates. Applying standard global histogram equalization amplifies sensor noise. **CLAHE** operates on local tiles (`tile_grid_size=(8, 8)`) and clips contrast amplification (`clip_limit=2.0`). Its effect depends on the input; the published history does not isolate the effect of CLAHE.

In the historical pipeline, Albumentations interprets the scalar `clip_limit=2.0` as a sampled range from 1 to 2, so validation and inference do not use a fixed CLAHE parameter per call. The optional `eval-clahe2-lab-rgb-v1` profile instead fixes the tuple to `(2.0, 2.0)` under Albumentations 2.0.8. It is available for explicit pre-instantiated-model evaluation only; the existing training, checkpoint-loading, and demo defaults remain unchanged. The historical validation figures below were not rerun or rewritten. This profile's parity scope is the same decoded RGB uint8 array: the labelled dataset ignores EXIF orientation to preserve mask coordinates, whereas the Gradio upload decoder can apply EXIF orientation. It does not establish encoded-file upload parity, model quality, or production readiness.

### 3. Extreme Class Imbalance Mitigation (Combo Loss)
When defects are rare, pixel accuracy can look high even if a model misses all foreground pixels. The project uses a **Hybrid Combo Loss**:

$$L_{\text{total}} = \alpha \cdot L_{\text{BCEWithLogits}} + \beta \cdot L_{\text{Dice}} \quad (\alpha=0.5, \beta=0.5)$$

- **$L_{\text{BCE}}$**: Provides smooth, stable pixel-level gradients across all pixels.
- **$L_{\text{Dice}}$**: Optimizes soft Dice overlap for the foreground mask.

For micro-defect applications, our codebase also provides **Focal-Tversky Loss** with $\alpha=0.7$ and $\gamma=1.33$ to heavily penalize false negatives.

---

## 📊 Recorded Validation Results

The [v1.1.0 training history](https://github.com/tahadeab-ai/surface-defect-detection-unet/releases/download/v1.1.0/training_history.json) contains 30 epochs for the reported ResNet-34 U-Net run. Peak validation IoU was **0.7559** and peak validation Dice was **0.8610**. At the last epoch, validation loss was **0.5142** and training loss was **0.4045**. These are recorded validation results, not a new rerun, an independent test-set benchmark, or a measurement of inference latency or throughput. The release does not provide comparative results for the other model configurations.

The current training code uses the [foreground pixel metrics contract](docs/FOREGROUND_METRICS.md) with integer pixel-confusion totals and explicit zero-denominator behavior. This differs from the historical smoothed batch-level scores. The recorded release values have not been recalculated under the new contract and must not be used as a direct comparison with future runs.

## Current development verification and training outputs

At source revision [`199d4694`](https://github.com/tahadeab-ai/surface-defect-detection-unet/tree/199d4694cbf6dc0a78797d4e79c3282a63eef1da), the ordinary hosted CPU checks passed:

| Verification | Actual cases | Scope |
| --- | ---: | --- |
| [Inference admission CI](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53301269981) | 104 + 59 | Fast source, presentation, synthetic overlay and JSON history tests; CPU checkpoint and inference-boundary checks with tiny synthetic tensors. |
| [Dataset and metrics CI](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53301269971) | 93 | Explicit image/mask pair admission and foreground metrics with synthetic inputs. |
| [Security check](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53301270058) | — | Gitleaks reported no leaks in that run; this is not a complete security audit. |

The two test workflows passed 256 cases in total (the dataset/metrics run also reported three warnings). These are source and synthetic CPU checks, not a newly trained model, an independent industrial benchmark, verification of the released checkpoint's accuracy, or a model-ready browser acceptance test. The earlier missing-checkpoint screenshots above remain dated evidence of that specific fixture.

Training now writes each best checkpoint through [`src/checkpoint_io.py`](src/checkpoint_io.py) and the final training history through [`src/history_io.py`](src/history_io.py). Each uses a same-directory temporary file, successful serialization, flush, file fsync and close before replacing its own destination. History serialization rejects nonfinite JSON values rather than silently publishing NaN or Infinity. A failure before replacement leaves the previous file in place under the single cooperating local writer contract. These are separate per-file operations: a new checkpoint may already exist if history publication fails. No directory fsync, multi-file transaction, power-loss durability, hostile/concurrent-writer protection, or preservation of original file mode/ACL is promised. Historical release artifacts are unchanged.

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
│   ├── gradio_demo.png                  # Archived earlier Gradio UI capture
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
│   └── processed/                       # Reserved compatibility path; split lists stay in memory
├── docs/
│   ├── COLAB_RUNBOOK.md                 # Complete manual execution runbook for Google Colab (T4 GPU)
│   ├── DATASET_CONTRACT.md              # Supported paired pixel-mask layout and split admission
│   ├── FOREGROUND_METRICS.md            # Pixel-level metric method and limitations
│   ├── DEMO_UI_CONTRACT.md              # Research demo behavior and qualification evidence
│   └── DEMO_UI_SCREENSHOTS.md          # Earlier missing-checkpoint browser capture provenance
├── notebooks/
│   └── defect_segmentation_colab.ipynb  # Self-contained Google Colab execution pipeline
├── src/
│   ├── __init__.py
│   ├── dataset.py                       # Pixel-mask pair validation, transforms, explicit annotation helpers
│   ├── model.py                         # U-Net factory (ResNet-34 / EfficientNet-B2) + Standard U-Net baseline
│   ├── losses.py                        # Combo Loss (BCE + Dice) and Focal-Tversky Loss for micro-defects
│   ├── metrics.py                       # Foreground pixel confusion and aggregate scores
│   ├── checkpoint_io.py                # Per-file failure-atomic checkpoint publication
│   ├── history_io.py                   # Strict finite JSON history publication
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

The Colab notebook provides historical steps for running inference on samples, launching Gradio, or training the model. GPU type and availability depend on your Colab runtime. Review notebook cells before execution; the current local demo does not require public sharing or model downloads for a missing-checkpoint preview. Do not enable a public sharing URL or upload real inspection images to an unverified deployment.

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

#### Step 2: Optional — obtain the previously published checkpoint
```python
import os
os.makedirs("checkpoints", exist_ok=True)

# Optional historical checkpoint download; not required for the model-free UI preview
!wget -O checkpoints/best_unet_resnet34.pth https://github.com/tahadeab-ai/surface-defect-detection-unet/releases/download/v1.1.0/best_unet_resnet34.pth
!ls -lh checkpoints/
```

#### Step 3: Optional — check the checkpoint from Step 2
```python
# This checks only that the optional local checkpoint exists, not its provenance or accuracy.
assert os.path.isfile("checkpoints/best_unet_resnet34.pth")
```

Benchmark artifact generation is disabled pending a measured, provenance-bound evaluator. The archived figures are not regenerated by the inference module.

#### Step 4: Review the local interactive demo

Skip Steps 2–3 if you only want to inspect the unavailable-model interface. Run the local quickstart below on a trusted machine. Do not expose the research demo through a public sharing URL or send real inspection images to an unverified deployment.

#### Step 5: (Optional) Re-Train Model with Automatic Mixed Precision (AMP)
```python
# Download benchmark dataset and execute full 30-epoch training loop
!python -m src.train --config configs/config.yaml
```

*For complete cell-by-cell verification, Kaggle dataset integration, and baseline ablation scripts, see [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md).*

---

## 🚀 Quickstart Guide (Local Environment)

### 1. Clone and prepare a Python environment

The browser qualification used **Python 3.11 and Gradio 6.34.0**. The project's
`requirements.txt` pins that Gradio version because the named example gallery
uses APIs not available in every older Gradio release. The complete training
dependency set was not installed or qualified in the browser run.

```bash
git clone https://github.com/tahadeab-ai/surface-defect-detection-unet.git
cd surface-defect-detection-unet
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
```

For a model-free UI preview, the qualified core runtime dependencies were
installed from the versions below (the test runner also used Playwright and
pytest, which are not required just to open the app). No checkpoint is needed.

```bash
python -m pip install numpy==1.26.4 opencv-python-headless==4.10.0.84 gradio==6.34.0
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -c "import gradio; assert gradio.__version__ == '6.34.0'"
```

For the full model/training environment, install the project requirements in a
separate appropriate Python environment. That broader install and model-ready
inference have not been qualified by the browser checks.

```bash
python -m pip install -r requirements.txt
```

### 2. Launch the local research demo

```bash
GRADIO_SERVER_NAME=127.0.0.1 python app/app.py
```

On Windows PowerShell:

```powershell
$env:GRADIO_SERVER_NAME = "127.0.0.1"
python app/app.py
```

Open `http://127.0.0.1:7860`. Keep the demo local; do not expose it through a
public sharing URL. When no compatible checkpoint is available, the UI
remains accessible but **Analyze image** is disabled, with empty outputs and
unavailable metrics. Uploading a synthetic image or selecting a named texture
does not run analysis. The synthetic textures are demonstrations, not benchmark
or verified defect labels.

### 3. Optional — provide a trusted compatible checkpoint

The application expects `checkpoints/best_unet_resnet34.pth`. It does not
automatically retrieve model weights. The historical v1.1.0 release contains a
checkpoint, which you may choose to obtain after verifying its provenance and
applicable terms.

```bash
gh release download v1.1.0 -R tahadeab-ai/surface-defect-detection-unet -p best_unet_resnet34.pth -D checkpoints/
```

Restart the app after placing a trusted compatible checkpoint. A successful
load does not establish calibration or real-world accuracy. The UI presents
only the last analyzed submission: source image, predicted region overlay,
optional binary mask, retained regions, image-mask coverage, processing time
and submitted settings. It does not issue a quality acceptance or PASS/FAIL
decision. Model-ready interaction and real checkpoint inference remain outside
the missing-checkpoint browser qualification. Benchmark artifact generation
remains disabled.

---

## 📜 License
The repository's source code is under [MIT](LICENSE). Check the terms of any datasets and external or released weights separately; the source-code license is not a blanket grant for those assets.

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
