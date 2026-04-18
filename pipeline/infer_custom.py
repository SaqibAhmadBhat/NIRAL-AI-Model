"""
infer_custom.py — Live Inference with Custom Trained Model
Niral AI — Real-time hand-sign recognition with MediaPipe + PyTorch.

Usage:
    python pipeline/infer_custom.py
    python pipeline/infer_custom.py --model models/custom_best.pth
"""

import os, sys, time, json, threading, collections, logging
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe import Image as mpImage, ImageFormat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("inference")

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ── Build model from checkpoint ───────────────────────────────────────────────
def load_model(model_path):
    ckpt = torch.load(model_path, map_location=DEVICE)
    class_names = ckpt.get("classes", cfg.CLASS_LABELS)
    arch = ckpt.get("architecture", cfg.MODEL_ARCHITECTURE)
    n = len(class_names)

    if arch == "mobilenet_v3":
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    m.load_state_dict(state)
    m.to(DEVICE).eval()
    return m, class_names

# ── Transform ─────────────────────────────────────────────────────────────────
tf = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ── Shared state ──────────────────────────────────────────────────────────────
_lock = threading.Lock()
_landmarks = None
_handedness = "?"
_hand_conf = 0.0

def _on_result(result, output_image, timestamp_ms):
    global _landmarks, _handedness, _hand_conf
    with _lock:
        if result.hand_landmarks:
            _landmarks = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
            if result.handedness:
                _handedness = result.handedness[0][0].category_name
                _hand_conf = result.handedness[0][0].score
        else:
            _landmarks = None
            _handedness = "?"
            _hand_conf = 0.0

# ── Colours ───────────────────────────────────────────────────────────────────
C_GREEN  = (0,220,80); C_RED = (30,50,230); C_YELLOW = (0,210,255)
C_WHITE  = (255,255,255); C_DARK = (18,18,18); C_GREY = (130,130,130)
C_CYAN   = (220,200,0)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]

def draw_skel(frame, pts, H, W):
    px = [(int(x*W), int(y*H)) for x,y in pts]
    for a,b in CONNECTIONS:
        cv2.line(frame, px[a], px[b], (80,200,120), 1, cv2.LINE_AA)
    for p in px:
        cv2.circle(frame, p, 3, C_GREEN, -1, cv2.LINE_AA)

def draw_bbox(frame, x1, y1, x2, y2, col, cl=18):
    cv2.rectangle(frame, (x1,y1), (x2,y2), col, 1)
    for cx,cy,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx,cy), (cx+dx*cl,cy), col, 2)
        cv2.line(frame, (cx,cy), (cx,cy+dy*cl), col, 2)

def overlay_rect(frame, x1, y1, x2, y2, col, a=0.6):
    ov = frame.copy()
    cv2.rectangle(ov, (x1,y1), (x2,y2), col, -1)
    cv2.addWeighted(ov, a, frame, 1-a, 0, frame)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=cfg.BEST_MODEL_PATH)
    a = p.parse_args()

    if not os.path.exists(a.model):
        log.error(f"Model not found: {a.model}. Train first.")
        sys.exit(1)

    model, classes = load_model(a.model)
    log.info(f"Model loaded: {a.model}  ({len(classes)} classes, {DEVICE})")

    # Classify function
    def classify(roi_bgr):
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        x = tf(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, 1)[0]
        topk = torch.topk(probs, min(cfg.TOP_K, len(classes)))
        results = [(classes[i], p.item()*100) for i,p in zip(topk.indices, topk.values)]
        return results

    # MediaPipe
    base_opts = mp_python.BaseOptions(model_asset_path=cfg.LANDMARK_MODEL)
    lm_opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=cfg.MIN_HAND_CONFIDENCE,
        min_hand_presence_confidence=cfg.MIN_HAND_CONFIDENCE,
        min_tracking_confidence=0.50,
        result_callback=_on_result,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(lm_opts)

    # Webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.WEBCAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.WEBCAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, cfg.WEBCAM_FPS)
    if not cap.isOpened():
        log.error("Cannot open webcam."); sys.exit(1)

    pred_buf = collections.deque(maxlen=cfg.SMOOTHING_WINDOW)
    fps_buf = collections.deque(maxlen=30)
    prev_t = time.time()
    ts = 0
    win = "NIRAL AI — Live Inference"

    log.info("Inference running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret: continue
        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]

        mp_img = mpImage(image_format=ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts += 1
        landmarker.detect_async(mp_img, ts)

        now = time.time()
        fps_buf.append(1.0/max(now - prev_t, 1e-6))
        prev_t = now
        fps = sum(fps_buf)/len(fps_buf)

        with _lock:
            pts = list(_landmarks) if _landmarks else None
            hand = _handedness

        label = "No Hand"; conf = 0.0; top_preds = []
        box_col = C_RED

        if pts:
            draw_skel(frame, pts, H, W)
            xs = [p[0]*W for p in pts]; ys = [p[1]*H for p in pts]
            x1 = max(0,int(min(xs))-cfg.BBOX_PAD)
            y1 = max(0,int(min(ys))-cfg.BBOX_PAD)
            x2 = min(W,int(max(xs))+cfg.BBOX_PAD)
            y2 = min(H,int(max(ys))+cfg.BBOX_PAD)

            roi = frame[y1:y2, x1:x2]
            if roi.size > 0 and roi.shape[0] > 10 and roi.shape[1] > 10:
                top_preds = classify(roi)
                pred_buf.append(top_preds[0][0])
                smooth = max(set(pred_buf), key=pred_buf.count)
                conf = top_preds[0][1]

                if conf >= cfg.CONF_THRESHOLD:
                    label = smooth; box_col = C_GREEN
                else:
                    label = smooth; box_col = C_YELLOW

            draw_bbox(frame, x1, y1, x2, y2, box_col)
        else:
            pred_buf.clear()

        # ── HUD ──────────────────────────────────────────────────────────
        overlay_rect(frame, 0, 0, W, 60, C_DARK, 0.65)
        cv2.putText(frame, "NIRAL AI  —  Live Sign Inference", (14,22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.62, C_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS {fps:.0f}  |  {DEVICE.upper()}  |  {len(classes)} classes",
                    (14,46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREY, 1, cv2.LINE_AA)

        # Prediction pill
        pill_h = 30 + len(top_preds) * 22 + 20
        overlay_rect(frame, 8, H-pill_h-8, 340, H-8, C_DARK, 0.65)
        cv2.rectangle(frame, (8,H-pill_h-8), (340,H-8), box_col, 2)
        cv2.putText(frame, label, (20, H-pill_h+20),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, C_WHITE, 2, cv2.LINE_AA)

        y_off = H - pill_h + 48
        for i, (name, c) in enumerate(top_preds):
            col = C_GREEN if c >= cfg.CONF_THRESHOLD else C_GREY
            cv2.putText(frame, f"{i+1}. {name} {c:.1f}%", (22, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            y_off += 22

        cv2.putText(frame, "Q / ESC = quit", (W-130,H-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GREY, 1, cv2.LINE_AA)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    log.info("Inference session ended.")

if __name__ == "__main__":
    main()
