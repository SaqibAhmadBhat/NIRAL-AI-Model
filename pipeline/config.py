"""
config.py — Central Configuration for Niral AI Custom Dataset Pipeline
All configurable parameters in one place.
"""

import os

# ── Project Root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Dataset Paths ─────────────────────────────────────────────────────────────
DATASET_BASE      = os.path.join(PROJECT_ROOT, "datasets", "custom")
RAW_DIR           = os.path.join(DATASET_BASE, "raw")
AUGMENTED_DIR     = os.path.join(DATASET_BASE, "augmented")
FINAL_DIR         = os.path.join(DATASET_BASE, "final")
TRAIN_DIR         = os.path.join(FINAL_DIR, "train")
VAL_DIR           = os.path.join(FINAL_DIR, "val")
TEST_DIR          = os.path.join(FINAL_DIR, "test")

# ── Model Paths ───────────────────────────────────────────────────────────────
MODEL_DIR         = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH   = os.path.join(MODEL_DIR, "custom_best.pth")
LAST_MODEL_PATH   = os.path.join(MODEL_DIR, "custom_last.pth")
LOG_DIR           = os.path.join(PROJECT_ROOT, "logs", "custom_training")
LANDMARK_MODEL    = os.path.join(PROJECT_ROOT, "hand_landmarker.task")

# ── Class Labels ──────────────────────────────────────────────────────────────
# Edit this list to add/remove classes.  Order is preserved.
CLASS_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "Hello", "Yes", "No", "ThankYou", "Help",
    "Water", "Emergency", "Teacher", "Bathroom",
]

# ── Image & Capture ──────────────────────────────────────────────────────────
IMG_SIZE              = 224          # saved crop size
CAPTURE_TARGET        = 200         # images per class goal
WEBCAM_WIDTH          = 1280
WEBCAM_HEIGHT         = 720
WEBCAM_FPS            = 30
BBOX_PAD              = 40          # px padding around hand bbox
AUTO_CAPTURE_INTERVAL = 300         # ms between auto-captures
BLUR_THRESHOLD        = 60.0        # Laplacian variance below this = blurry
BRIGHTNESS_LOW        = 40          # mean brightness floor
BRIGHTNESS_HIGH       = 220         # mean brightness ceiling
DUPLICATE_THRESHOLD   = 0.92        # SSIM above this = duplicate
MIN_HAND_CONFIDENCE   = 0.55        # MediaPipe hand-detection confidence
STABLE_FRAMES         = 3           # consecutive frames hand must be stable

# ── Augmentation ──────────────────────────────────────────────────────────────
AUG_PER_IMAGE         = 5           # augmented copies per original image
AUG_BRIGHTNESS_RANGE  = (0.7, 1.3)
AUG_CONTRAST_RANGE    = (0.7, 1.3)
AUG_ROTATION_RANGE    = (-15, 15)   # degrees
AUG_ZOOM_RANGE        = (0.85, 1.15)
AUG_TRANSLATE_FRAC    = 0.1         # max fraction of dimension
AUG_NOISE_STD         = 10          # Gaussian noise sigma
AUG_BLUR_KERNEL_MAX   = 5           # max kernel size for bg blur
AUG_OCCLUSION_PROB    = 0.3         # probability of adding occlusion

# ── Dataset Split ─────────────────────────────────────────────────────────────
SPLIT_RATIOS          = (0.70, 0.15, 0.15)  # train / val / test

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE            = 32
EPOCHS                = 60
LEARNING_RATE         = 3e-4
WEIGHT_DECAY          = 1e-4
LABEL_SMOOTHING       = 0.1
EARLY_STOP_PATIENCE   = 10
MODEL_ARCHITECTURE    = "mobilenet_v3"  # mobilenet_v3 | efficientnet_b0 | convnext_tiny
USE_MIXED_PRECISION   = False           # keep False on MPS for stability
NUM_WORKERS           = 0               # 0 is safest on macOS
LR_SCHEDULER          = "cosine"        # cosine | step | plateau

# ── Inference ─────────────────────────────────────────────────────────────────
CONF_THRESHOLD        = 35.0        # % confidence minimum
SMOOTHING_WINDOW      = 7           # frames for temporal smoothing
TOP_K                 = 3           # show top-k predictions

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL             = "INFO"
CSV_LOG_FILE          = os.path.join(LOG_DIR, "training_log.csv")
