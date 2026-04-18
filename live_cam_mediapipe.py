"""
live_cam_mediapipe.py — Niral AI Sign Language Live Detection
MediaPipe 0.10 Tasks API → HandLandmarker → dynamic bbox → MobileNetV3
MacBook Air M4 optimised (MPS / CPU fallback)
"""

import os, sys, time, collections, threading
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ── MediaPipe Tasks API (0.10+) ───────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe import Image as mpImage, ImageFormat

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE         = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_PATH     = "best_sign_model.pth"
LANDMARK_MODEL = "hand_landmarker.task"
TRAIN_DIR      = "datasets/clean/train"
IMG_SIZE       = 224
PAD            = 30       # px padding around hand bbox
SMOOTH_N       = 5        # frames to smooth predictions over
CONF_THRESH    = 35.0     # % confidence threshold

# ── Class names ───────────────────────────────────────────────────────────────
classes = sorted(
    [d for d in os.listdir(TRAIN_DIR) if not d.startswith(".")],
    key=str.lower
)
print(f"[INFO] {len(classes)} classes  |  Device: {DEVICE.upper()}  |  PyTorch: {torch.__version__}")

# ── Classifier model ──────────────────────────────────────────────────────────
print(f"[INFO] Loading {MODEL_PATH} ...")
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE).eval()
print("[INFO] Classifier ready.")

tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def classify(roi_bgr):
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    x   = tf(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    conf, idx = torch.max(probs, 1)
    return classes[idx.item()], conf.item() * 100

# ── Shared state (written by MP callback, read by main loop) ──────────────────
_lock       = threading.Lock()
_landmarks  = None   # list of (x_norm, y_norm) or None

def _on_result(result, output_image, timestamp_ms):
    global _landmarks
    with _lock:
        if result.hand_landmarks:
            _landmarks = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
        else:
            _landmarks = None

# ── Hand Landmarker (LIVE_STREAM mode) ────────────────────────────────────────
base_opts = mp_python.BaseOptions(model_asset_path=LANDMARK_MODEL)
lm_opts   = mp_vision.HandLandmarkerOptions(
    base_options          = base_opts,
    running_mode          = mp_vision.RunningMode.LIVE_STREAM,
    num_hands             = 1,
    min_hand_detection_confidence  = 0.55,
    min_hand_presence_confidence   = 0.55,
    min_tracking_confidence        = 0.50,
    result_callback       = _on_result,
)
landmarker = mp_vision.HandLandmarker.create_from_options(lm_opts)
print("[INFO] Hand landmarker ready. Press Q to quit.")
print("─" * 52)

# ── Webcam ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS,          30)

if not cap.isOpened():
    print("[ERROR] Cannot open webcam.")
    sys.exit(1)

# ── Colours ───────────────────────────────────────────────────────────────────
C_GREEN  = (0,  220,  80)
C_RED    = (30,  50, 230)
C_YELLOW = (0,  210, 255)
C_WHITE  = (255, 255, 255)
C_DARK   = (18,  18,  18)
C_GREY   = (130, 130, 130)

pred_buf  = collections.deque(maxlen=SMOOTH_N)
fps_buf   = collections.deque(maxlen=30)
prev_t    = time.time()
ts        = 0               # monotonic timestamp for MediaPipe

# ── Draw landmark skeleton manually ──────────────────────────────────────────
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),          # index
    (0,9),(9,10),(10,11),(11,12),     # middle
    (0,13),(13,14),(14,15),(15,16),   # ring
    (0,17),(17,18),(18,19),(19,20),   # pinky
    (5,9),(9,13),(13,17),             # palm
]

def draw_skeleton(frame, pts, H, W):
    px = [(int(x*W), int(y*H)) for x,y in pts]
    for a, b in CONNECTIONS:
        cv2.line(frame, px[a], px[b], (80, 200, 120), 1, cv2.LINE_AA)
    for p in px:
        cv2.circle(frame, p, 4, C_GREEN, -1, cv2.LINE_AA)
        cv2.circle(frame, p, 4, C_WHITE,  1, cv2.LINE_AA)

# ── Main loop ─────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    H, W  = frame.shape[:2]

    # Send frame to MediaPipe async
    mp_img = mpImage(image_format=ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ts += 1
    landmarker.detect_async(mp_img, ts)

    # FPS
    now = time.time()
    fps_buf.append(1.0 / max(now - prev_t, 1e-6))
    prev_t = now
    fps = sum(fps_buf) / len(fps_buf)

    # Read latest landmarks (from callback thread)
    with _lock:
        pts = list(_landmarks) if _landmarks else None

    label_text = "No Hand"
    conf_text  = ""
    box_col    = C_RED
    x1 = y1 = x2 = y2 = 0

    if pts:
        draw_skeleton(frame, pts, H, W)

        # Dynamic bounding box
        xs = [p[0]*W for p in pts]
        ys = [p[1]*H for p in pts]
        x1 = max(0, int(min(xs)) - PAD)
        y1 = max(0, int(min(ys)) - PAD)
        x2 = min(W, int(max(xs)) + PAD)
        y2 = min(H, int(max(ys)) + PAD)

        roi = frame[y1:y2, x1:x2]
        if roi.size > 0 and roi.shape[0] > 10 and roi.shape[1] > 10:
            lbl, conf = classify(roi)
            pred_buf.append(lbl)
            smooth = max(set(pred_buf), key=pred_buf.count)

            if conf >= CONF_THRESH:
                label_text = smooth
                conf_text  = f"{conf:.1f}%"
                box_col    = C_GREEN
            else:
                label_text = smooth
                conf_text  = f"{conf:.1f}% (low)"
                box_col    = C_YELLOW

        # Bounding box with corner accents
        cv2.rectangle(frame, (x1,y1), (x2,y2), box_col, 1)
        cl = 16
        for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (cx,cy), (cx+dx*cl, cy), box_col, 2)
            cv2.line(frame, (cx,cy), (cx, cy+dy*cl), box_col, 2)
    else:
        pred_buf.clear()

    # ── HUD ──────────────────────────────────────────────────────────────────
    # Top bar
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (W, 60), C_DARK, -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, "NIRAL AI  — Live Sign Detection",
                (14, 22), cv2.FONT_HERSHEY_DUPLEX, 0.62, C_WHITE, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.0f}   {DEVICE.upper()}   {len(classes)} classes",
                (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_GREY, 1, cv2.LINE_AA)

    # Prediction pill (bottom left)
    pill = frame.copy()
    bx1, by1, bx2, by2 = 10, H-82, min(W-10, 340), H-10
    cv2.rectangle(pill, (bx1,by1), (bx2,by2), C_DARK, -1)
    cv2.addWeighted(pill, 0.65, frame, 0.35, 0, frame)
    cv2.rectangle(frame, (bx1,by1), (bx2,by2), box_col, 2)

    cv2.putText(frame, label_text,
                (bx1+12, by2-36),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, C_WHITE, 2, cv2.LINE_AA)
    if conf_text:
        cv2.putText(frame, conf_text,
                    (bx1+12, by2-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_col, 1, cv2.LINE_AA)

    cv2.putText(frame, "Q / ESC = quit",
                (W-130, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GREY, 1, cv2.LINE_AA)

    cv2.imshow("NIRAL AI — Live Sign Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()
print("[INFO] Session ended.")
