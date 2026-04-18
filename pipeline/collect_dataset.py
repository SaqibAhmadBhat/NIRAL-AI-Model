"""
collect_dataset.py — Premium Webcam Dataset Collection Tool
Niral AI — Production-grade hand-sign data capture with MediaPipe Hands.
Optimised for MacBook Air M4.

Usage:
    python pipeline/collect_dataset.py
"""

import os, sys, time, json, threading, logging, hashlib
from datetime import datetime
from collections import deque

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe import Image as mpImage, ImageFormat

# ── Local config ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("collector")

# ═══════════════════════════════════════════════════════════════════════════════
#  Quality-gate helpers
# ═══════════════════════════════════════════════════════════════════════════════

def blur_score(img: np.ndarray) -> float:
    """Laplacian variance — higher = sharper."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def mean_brightness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(np.mean(gray))


def img_hash(img: np.ndarray) -> str:
    """Perceptual hash using downscale + hash."""
    small = cv2.resize(img, (16, 16))
    return hashlib.md5(small.tobytes()).hexdigest()


def is_hand_centered(pts, W, H, margin_frac=0.15):
    """Check if the hand centroid is within the centre region of the frame."""
    cx = np.mean([p[0] for p in pts]) * W
    cy = np.mean([p[1] for p in pts]) * H
    mx, my = W * margin_frac, H * margin_frac
    return mx < cx < W - mx and my < cy < H - my


# ═══════════════════════════════════════════════════════════════════════════════
#  Shared state (written by MP callback, read by main loop)
# ═══════════════════════════════════════════════════════════════════════════════

_lock = threading.Lock()
_landmarks = None        # list[(x_norm, y_norm)]
_handedness = "?"        # "Left" / "Right"
_hand_conf = 0.0         # detection confidence


def _on_result(result, output_image, timestamp_ms):
    global _landmarks, _handedness, _hand_conf
    with _lock:
        if result.hand_landmarks:
            _landmarks = [(lm.x, lm.y) for lm in result.hand_landmarks[0]]
            if result.handedness:
                _handedness = result.handedness[0][0].category_name
                _hand_conf = result.handedness[0][0].score
            else:
                _handedness = "?"
                _hand_conf = 0.0
        else:
            _landmarks = None
            _handedness = "?"
            _hand_conf = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  UI Drawing helpers
# ═══════════════════════════════════════════════════════════════════════════════

# Colours
C_GREEN  = (0,  220,  80)
C_RED    = (30,  50, 230)
C_YELLOW = (0,  210, 255)
C_CYAN   = (220, 200, 0)
C_WHITE  = (255, 255, 255)
C_DARK   = (18,  18,  18)
C_GREY   = (130, 130, 130)
C_ORANGE = (0,  140, 255)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


def draw_skeleton(frame, pts, H, W):
    px = [(int(x * W), int(y * H)) for x, y in pts]
    for a, b in CONNECTIONS:
        cv2.line(frame, px[a], px[b], (80, 200, 120), 1, cv2.LINE_AA)
    for p in px:
        cv2.circle(frame, p, 3, C_GREEN, -1, cv2.LINE_AA)


def draw_bbox(frame, x1, y1, x2, y2, colour, thickness=2, corner_len=18):
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 1)
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), colour, thickness)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), colour, thickness)


def overlay_rect(frame, x1, y1, x2, y2, colour, alpha=0.6):
    ov = frame.copy()
    cv2.rectangle(ov, (x1, y1), (x2, y2), colour, -1)
    cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0, frame)


def put_text(frame, text, pos, scale=0.55, colour=C_WHITE, thick=1):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main collector class
# ═══════════════════════════════════════════════════════════════════════════════

class DatasetCollector:
    """Full-featured webcam hand-sign dataset collection system."""

    def __init__(self):
        self.classes       = list(cfg.CLASS_LABELS)
        self.class_idx     = 0
        self.target        = cfg.CAPTURE_TARGET
        self.img_size      = cfg.IMG_SIZE
        self.pad           = cfg.BBOX_PAD
        self.auto_capture  = False
        self.auto_interval = cfg.AUTO_CAPTURE_INTERVAL / 1000.0  # seconds
        self.last_auto_t   = 0.0
        self.prev_hash     = ""
        self.last_saved    = []       # stack of saved paths for undo
        self.fps_buf       = deque(maxlen=30)
        self.prev_t        = time.time()
        self.ts            = 0
        self.running       = True
        self.recapture     = False    # recapture mode flag

        # Ensure output dirs
        for cls in self.classes:
            os.makedirs(os.path.join(cfg.RAW_DIR, cls), exist_ok=True)

        # Stats
        self.session_count = 0

    # ── Properties ────────────────────────────────────────────────────────
    @property
    def current_class(self):
        return self.classes[self.class_idx]

    def class_count(self, cls=None):
        cls = cls or self.current_class
        d = os.path.join(cfg.RAW_DIR, cls)
        if not os.path.isdir(d):
            return 0
        return len([f for f in os.listdir(d) if f.endswith((".png", ".jpg"))])

    # ── Save image ────────────────────────────────────────────────────────
    def save_crop(self, roi_bgr: np.ndarray, handedness: str, confidence: float):
        """Resize, save, and log metadata for a captured hand crop."""
        crop = cv2.resize(roi_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fname = f"{self.current_class}_{ts}.png"
        out_dir = os.path.join(cfg.RAW_DIR, self.current_class)
        os.makedirs(out_dir, exist_ok=True)
        fpath = os.path.join(out_dir, fname)
        cv2.imwrite(fpath, crop)

        # Metadata sidecar
        meta = {
            "class": self.current_class,
            "timestamp": ts,
            "handedness": handedness,
            "confidence": round(confidence, 4),
            "blur_score": round(blur_score(crop), 2),
            "brightness": round(mean_brightness(crop), 2),
            "img_size": self.img_size,
        }
        with open(fpath.replace(".png", ".json"), "w") as f:
            json.dump(meta, f, indent=2)

        self.last_saved.append(fpath)
        self.session_count += 1
        log.info(f"Saved {fname}  [{self.class_count()}/{self.target}]")
        return fpath

    # ── Delete last ───────────────────────────────────────────────────────
    def delete_last(self):
        if not self.last_saved:
            log.warning("Nothing to delete.")
            return
        fpath = self.last_saved.pop()
        for ext in (".png", ".json"):
            p = fpath.replace(".png", ext)
            if os.path.exists(p):
                os.remove(p)
                log.info(f"Deleted {os.path.basename(p)}")
        self.session_count = max(0, self.session_count - 1)

    # ── Quality gate ──────────────────────────────────────────────────────
    def passes_quality(self, roi: np.ndarray, pts, W, H) -> tuple[bool, str]:
        """Return (pass, reason) for a given ROI + landmark set."""
        bs = blur_score(roi)
        if bs < cfg.BLUR_THRESHOLD:
            return False, f"Blurry ({bs:.0f})"

        mb = mean_brightness(roi)
        if mb < cfg.BRIGHTNESS_LOW:
            return False, f"Too dark ({mb:.0f})"
        if mb > cfg.BRIGHTNESS_HIGH:
            return False, f"Too bright ({mb:.0f})"

        if not is_hand_centered(pts, W, H):
            return False, "Hand off-centre"

        h = img_hash(roi)
        if h == self.prev_hash:
            return False, "Duplicate frame"
        self.prev_hash = h

        return True, "OK"

    # ── Key handling ──────────────────────────────────────────────────────
    def handle_key(self, key: int):
        if key == -1:
            return

        ch = chr(key & 0xFF).upper() if key < 128 else ""

        # Quit
        if key in (ord("q"), 27):
            self.running = False
            return

        # Next / previous class
        if key == ord("n"):
            self.class_idx = (self.class_idx + 1) % len(self.classes)
            log.info(f"Class → {self.current_class}")
            return
        if key == ord("p"):
            self.class_idx = (self.class_idx - 1) % len(self.classes)
            log.info(f"Class → {self.current_class}")
            return

        # Delete last
        if key == ord("d"):
            self.delete_last()
            return

        # Toggle auto-capture
        if key == ord("s"):
            self.auto_capture = not self.auto_capture
            mode = "ON" if self.auto_capture else "OFF"
            log.info(f"Auto-capture {mode}")
            return

        # Recapture mode toggle
        if key == ord("r"):
            self.recapture = not self.recapture
            log.info(f"Recapture mode {'ON' if self.recapture else 'OFF'}")
            return

        # Space = manual capture (handled in the main loop)
        if key == 32:
            return  # sentinel, handled separately

        # A-Z → jump to class starting with that letter
        if ch.isalpha():
            for i, cls in enumerate(self.classes):
                if cls.upper().startswith(ch):
                    self.class_idx = i
                    log.info(f"Class → {self.current_class}")
                    return

        # 0-9 → jump to class by index
        if ch.isdigit():
            idx = int(ch)
            if idx < len(self.classes):
                self.class_idx = idx
                log.info(f"Class → {self.current_class}")

    # ── HUD ───────────────────────────────────────────────────────────────
    def draw_hud(self, frame, fps, hand_detected, handedness, hand_conf,
                 quality_msg, bbox_col):
        H, W = frame.shape[:2]
        count = self.class_count()
        pct   = min(100, int(count / max(self.target, 1) * 100))

        # ── Top bar ──────────────────────────────────────────────────────
        overlay_rect(frame, 0, 0, W, 70, C_DARK, 0.65)
        put_text(frame, "NIRAL AI  —  Dataset Collector", (14, 24), 0.65, C_WHITE, 1)
        status = f"FPS {fps:.0f}  |  Session: {self.session_count}"
        put_text(frame, status, (14, 50), 0.45, C_GREY, 1)

        # Auto-capture indicator
        if self.auto_capture:
            put_text(frame, "[AUTO]", (W - 90, 24), 0.55, C_ORANGE, 2)

        # Recapture indicator
        if self.recapture:
            put_text(frame, "[RECAP]", (W - 100, 50), 0.50, C_CYAN, 1)

        # ── Right panel ──────────────────────────────────────────────────
        panel_w = 280
        overlay_rect(frame, W - panel_w, 70, W, H, C_DARK, 0.55)
        rx = W - panel_w + 14
        ry = 100

        put_text(frame, "CLASS", (rx, ry), 0.45, C_GREY)
        put_text(frame, self.current_class, (rx, ry + 28), 0.85, C_GREEN, 2)
        ry += 65

        put_text(frame, f"COUNT  {count} / {self.target}", (rx, ry), 0.45, C_WHITE)
        # Progress bar
        bar_w = panel_w - 30
        bar_h = 10
        cv2.rectangle(frame, (rx, ry + 8), (rx + bar_w, ry + 8 + bar_h), C_GREY, 1)
        fill_w = int(bar_w * pct / 100)
        cv2.rectangle(frame, (rx, ry + 8), (rx + fill_w, ry + 8 + bar_h), C_GREEN, -1)
        ry += 40

        hand_str = f"{handedness} hand" if hand_detected else "No hand"
        hand_col = C_GREEN if hand_detected else C_RED
        put_text(frame, hand_str, (rx, ry), 0.50, hand_col)
        if hand_detected:
            put_text(frame, f"Conf: {hand_conf * 100:.0f}%", (rx, ry + 22), 0.42, C_GREY)
        ry += 50

        # Quality status
        q_col = C_GREEN if quality_msg == "OK" else C_YELLOW
        put_text(frame, f"Quality: {quality_msg}", (rx, ry), 0.42, q_col)
        ry += 35

        # ── Instructions ─────────────────────────────────────────────────
        put_text(frame, "CONTROLS", (rx, ry), 0.45, C_GREY)
        ry += 22
        instructions = [
            "SPACE  Capture",
            "S      Auto-capture",
            "N / P  Next / Prev class",
            "A-Z    Jump to class",
            "D      Delete last",
            "R      Recapture mode",
            "Q      Quit",
        ]
        for line in instructions:
            put_text(frame, line, (rx, ry), 0.38, (180, 180, 180))
            ry += 18

        # ── Bottom bar ───────────────────────────────────────────────────
        overlay_rect(frame, 0, H - 36, W - panel_w, H, C_DARK, 0.55)
        cls_list = "  ".join(
            f"[{c}]" if i == self.class_idx else c
            for i, c in enumerate(self.classes)
        )
        # Truncate if too long
        max_chars = (W - panel_w) // 9
        if len(cls_list) > max_chars:
            cls_list = cls_list[:max_chars - 3] + "..."
        put_text(frame, cls_list, (10, H - 12), 0.38, C_GREY)


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    collector = DatasetCollector()

    # ── MediaPipe HandLandmarker (LIVE_STREAM) ────────────────────────────
    if not os.path.exists(cfg.LANDMARK_MODEL):
        log.error(f"Missing hand_landmarker.task at {cfg.LANDMARK_MODEL}")
        sys.exit(1)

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
    log.info("HandLandmarker ready.")

    # ── Webcam ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.WEBCAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.WEBCAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, cfg.WEBCAM_FPS)

    if not cap.isOpened():
        log.error("Cannot open webcam.")
        sys.exit(1)

    log.info(f"Webcam opened  {int(cap.get(3))}x{int(cap.get(4))} @ {int(cap.get(5))}fps")
    log.info(f"Classes: {len(collector.classes)}  |  Target per class: {collector.target}")
    log.info("Press Q to quit, SPACE to capture, S for auto-capture.\n")

    window_name = "NIRAL AI — Dataset Collector"

    while collector.running:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]

        # Feed MediaPipe
        mp_img = mpImage(image_format=ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        collector.ts += 1
        landmarker.detect_async(mp_img, collector.ts)

        # FPS
        now = time.time()
        collector.fps_buf.append(1.0 / max(now - collector.prev_t, 1e-6))
        collector.prev_t = now
        fps = sum(collector.fps_buf) / len(collector.fps_buf)

        # Read landmarks
        with _lock:
            pts = list(_landmarks) if _landmarks else None
            handedness = _handedness
            hand_conf = _hand_conf

        hand_detected = pts is not None
        quality_msg = "—"
        bbox_col = C_RED
        roi = None
        can_capture = False

        if hand_detected:
            draw_skeleton(frame, pts, H, W)

            # Dynamic bounding box
            xs = [p[0] * W for p in pts]
            ys = [p[1] * H for p in pts]
            x1 = max(0, int(min(xs)) - collector.pad)
            y1 = max(0, int(min(ys)) - collector.pad)
            x2 = min(W, int(max(xs)) + collector.pad)
            y2 = min(H, int(max(ys)) + collector.pad)

            roi = frame[y1:y2, x1:x2]
            if roi.size > 0 and roi.shape[0] > 20 and roi.shape[1] > 20:
                passed, quality_msg = collector.passes_quality(roi, pts, W, H)
                bbox_col = C_GREEN if passed else C_YELLOW
                can_capture = passed

            draw_bbox(frame, x1, y1, x2, y2, bbox_col)

        # ── Keyboard ─────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        manual_capture = (key == 32)  # SPACE

        # Auto-capture timing
        auto_trigger = False
        if collector.auto_capture and can_capture:
            if time.time() - collector.last_auto_t >= collector.auto_interval:
                auto_trigger = True

        if (manual_capture or auto_trigger) and can_capture and roi is not None:
            collector.save_crop(roi, handedness, hand_conf)
            collector.last_auto_t = time.time()
            # Flash feedback
            cv2.rectangle(frame, (0, 0), (W, H), C_GREEN, 6)

        collector.handle_key(key)

        # ── HUD ──────────────────────────────────────────────────────────
        collector.draw_hud(frame, fps, hand_detected, handedness, hand_conf,
                          quality_msg, bbox_col)

        cv2.imshow(window_name, frame)

    # ── Cleanup ───────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

    log.info(f"Session ended.  {collector.session_count} images captured.")
    log.info(f"Dataset at: {cfg.RAW_DIR}")

    # Print class summary
    print("\n─── Class Summary ─────────────────────────────────────")
    for cls in collector.classes:
        cnt = collector.class_count(cls)
        bar = "█" * min(cnt, 50) + "░" * max(0, 50 - cnt)
        print(f"  {cls:>12s}  {bar}  {cnt}/{collector.target}")
    print("─" * 55)


if __name__ == "__main__":
    main()
