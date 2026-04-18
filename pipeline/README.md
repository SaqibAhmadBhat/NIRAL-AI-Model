# Niral AI — Custom Webcam Dataset Pipeline

> **Production-grade** data collection, quality control, augmentation, and retraining pipeline for hand-sign recognition. Optimised for MacBook Air M4 (Apple Silicon).

---

## Quick Start

```bash
# 1. Install dependencies
cd pipeline
pip install -r requirements.txt

# 2. Collect dataset from webcam
python collect_dataset.py

# 3. Review and clean collected data
python review_dataset.py

# 4. Augment training data
python augment_dataset.py

# 5. Split into train/val/test
python split_dataset.py

# 6. Train custom model
python train_custom.py

# 7. Run live inference with your model
python infer_custom.py
```

---

## Pipeline Overview

| Step | Script | Description |
|------|--------|-------------|
| 1 | `collect_dataset.py` | Webcam capture with MediaPipe hand detection, quality gates, auto-capture |
| 2 | `review_dataset.py` | Visual review GUI — blur detection, duplicate flagging, class balance |
| 3 | `augment_dataset.py` | 9 augmentation transforms (brightness, contrast, rotation, zoom, noise, etc.) |
| 4 | `split_dataset.py` | Stratified train/val/test split with no augment leakage |
| 5 | `train_custom.py` | PyTorch trainer — MPS, early stopping, class weights, label smoothing |
| 6 | `infer_custom.py` | Real-time inference with temporal smoothing and top-3 predictions |
| 7 | `config.py` | Central configuration for all scripts |

---

## Data Collection Controls

| Key | Action |
|-----|--------|
| **SPACE** | Capture image |
| **S** | Toggle auto-capture mode |
| **N / P** | Next / Previous class |
| **A-Z** | Jump to class starting with that letter |
| **0-9** | Jump to class by index |
| **D** | Delete last captured image |
| **R** | Toggle recapture mode |
| **Q** | Quit safely |

### Quality Gates (automatic)
- Hand must be **detected** (MediaPipe confidence ≥ 55%)
- Hand must be **centred** in frame
- Image must not be **blurry** (Laplacian variance ≥ 60)
- **Lighting** must be acceptable (brightness 40–220)
- Frame must be **different** from previous (no duplicates)

---

## Directory Structure

```
datasets/custom/
├── raw/                 # Raw captured hand crops (per class)
│   ├── A/
│   ├── B/
│   └── ...
├── augmented/           # Augmented copies (original + transforms)
│   ├── A/
│   └── ...
└── final/               # Training-ready split
    ├── train/
    ├── val/
    └── test/
```

---

## Configuration

Edit **`config.py`** to change:
- `CLASS_LABELS` — add/remove sign classes
- `IMG_SIZE` — crop resolution (default: 224)
- `CAPTURE_TARGET` — images per class goal
- `MODEL_ARCHITECTURE` — `mobilenet_v3` / `efficientnet_b0` / `convnext_tiny`
- `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`
- Augmentation parameters
- Split ratios

---

## Training Options

```bash
# Default (MobileNetV3, 60 epochs)
python train_custom.py

# EfficientNet with custom params
python train_custom.py --arch efficientnet_b0 --epochs 40 --lr 1e-4

# Resume from checkpoint
python train_custom.py --resume models/custom_last.pth
```

**Outputs:**
- `models/custom_best.pth` — best validation checkpoint
- `models/custom_last.pth` — latest checkpoint (for resume)
- `logs/custom_training/training_log.csv`
- `models/classes.json` — class label mapping

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| "Cannot open webcam" | Grant camera permission in System Preferences → Privacy |
| MPS errors during training | Set `USE_MIXED_PRECISION = False` in config (default) |
| Low FPS during capture | Reduce `WEBCAM_WIDTH`/`WEBCAM_HEIGHT` in config |
| Missing `hand_landmarker.task` | Ensure the file is in the project root |
| Import errors | Run `pip install -r requirements.txt` |

---

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- Webcam access
- `hand_landmarker.task` in project root

---

*Niral AI — Custom Dataset Pipeline v1.0*
