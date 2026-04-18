"""
review_dataset.py — Dataset Review Tool with OpenCV GUI
Niral AI — Browse, inspect, and clean collected hand-sign datasets.

Usage:
    python pipeline/review_dataset.py
"""

import os, sys, shutil, logging
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("reviewer")

# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def blur_score(path: str) -> float:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return cv2.Laplacian(img, cv2.CV_64F).var()


def find_duplicates(paths: list[str], threshold: float = 0.98) -> list[tuple[str, str]]:
    """Fast duplicate detection via perceptual hashing (dHash)."""
    def dhash(img, size=8):
        resized = cv2.resize(img, (size + 1, size))
        diff = resized[:, 1:] > resized[:, :-1]
        return sum(2**i * v for i, v in enumerate(diff.flatten()))

    hashes = {}
    dupes = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h = dhash(img)
        for existing_path, existing_hash in hashes.items():
            # Hamming distance on 64-bit hash
            xor = h ^ existing_hash
            dist = bin(xor).count("1")
            if dist <= 3:  # very similar
                dupes.append((existing_path, p))
        hashes[p] = h
    return dupes


def get_class_stats(raw_dir: str) -> dict:
    """Return {class_name: count} for all classes."""
    stats = {}
    if not os.path.isdir(raw_dir):
        return stats
    for cls in sorted(os.listdir(raw_dir)):
        cls_dir = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_dir) or cls.startswith("."):
            continue
        imgs = [f for f in os.listdir(cls_dir) if f.endswith((".png", ".jpg", ".jpeg"))]
        stats[cls] = len(imgs)
    return stats


def get_class_images(raw_dir: str, cls: str) -> list[str]:
    cls_dir = os.path.join(raw_dir, cls)
    if not os.path.isdir(cls_dir):
        return []
    return sorted([
        os.path.join(cls_dir, f)
        for f in os.listdir(cls_dir)
        if f.endswith((".png", ".jpg", ".jpeg"))
    ])


# ═══════════════════════════════════════════════════════════════════════════════
#  Grid viewer
# ═══════════════════════════════════════════════════════════════════════════════

def make_grid(images: list[np.ndarray], cols=6, cell_size=120, border=2) -> np.ndarray:
    """Create a visual grid of images."""
    rows = max(1, (len(images) + cols - 1) // cols)
    grid_h = rows * (cell_size + border) + border
    grid_w = cols * (cell_size + border) + border
    canvas = np.full((grid_h, grid_w, 3), 30, dtype=np.uint8)

    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        y = border + r * (cell_size + border)
        x = border + c * (cell_size + border)
        resized = cv2.resize(img, (cell_size, cell_size))
        canvas[y:y + cell_size, x:x + cell_size] = resized
    return canvas


# ═══════════════════════════════════════════════════════════════════════════════
#  Main review app
# ═══════════════════════════════════════════════════════════════════════════════

class DatasetReviewer:
    def __init__(self, raw_dir: str = cfg.RAW_DIR):
        self.raw_dir = raw_dir
        self.stats = get_class_stats(raw_dir)
        self.classes = list(self.stats.keys())
        self.class_idx = 0
        self.img_idx = 0
        self.mode = "overview"  # overview | class_view | single_view
        self.images: list[str] = []
        self.blurry: set[str] = set()
        self.duplicates: list[tuple[str, str]] = []

    @property
    def current_class(self):
        return self.classes[self.class_idx] if self.classes else None

    def refresh(self):
        self.stats = get_class_stats(self.raw_dir)
        self.classes = list(self.stats.keys())
        if self.current_class:
            self.images = get_class_images(self.raw_dir, self.current_class)

    def run_quality_scan(self):
        """Scan current class for blurry images and duplicates."""
        if not self.images:
            return
        log.info(f"Scanning {self.current_class} ({len(self.images)} images)...")

        self.blurry = set()
        for p in self.images:
            if blur_score(p) < cfg.BLUR_THRESHOLD:
                self.blurry.add(p)

        self.duplicates = find_duplicates(self.images)
        log.info(f"  Blurry: {len(self.blurry)}  |  Duplicate pairs: {len(self.duplicates)}")

    def delete_flagged(self):
        """Delete all blurry images and duplicates (keep first of each pair)."""
        to_delete = set(self.blurry)
        for _, dup in self.duplicates:
            to_delete.add(dup)
        count = 0
        for p in to_delete:
            if os.path.exists(p):
                os.remove(p)
                # Also remove JSON sidecar
                json_p = p.rsplit(".", 1)[0] + ".json"
                if os.path.exists(json_p):
                    os.remove(json_p)
                count += 1
        log.info(f"Deleted {count} flagged images from {self.current_class}")
        self.refresh()

    def draw_overview(self) -> np.ndarray:
        """Draw class summary screen."""
        h = max(400, len(self.classes) * 30 + 120)
        canvas = np.full((h, 700, 3), 25, dtype=np.uint8)

        cv2.putText(canvas, "NIRAL AI — Dataset Review", (20, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Dataset: {self.raw_dir}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)

        if not self.classes:
            cv2.putText(canvas, "No classes found. Collect data first.", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 50, 230), 1, cv2.LINE_AA)
            return canvas

        max_count = max(self.stats.values()) if self.stats else 1
        y = 100
        for i, cls in enumerate(self.classes):
            cnt = self.stats[cls]
            bar_w = int(300 * cnt / max(max_count, 1))
            sel = i == self.class_idx

            col = (0, 220, 80) if sel else (180, 180, 180)
            bg = (50, 50, 50) if sel else (25, 25, 25)
            cv2.rectangle(canvas, (15, y - 16), (685, y + 6), bg, -1)

            cv2.putText(canvas, f"{'>' if sel else ' '} {cls}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (180, y - 10), (180 + bar_w, y + 2), col, -1)
            cv2.putText(canvas, str(cnt), (490, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (200, 200, 200), 1, cv2.LINE_AA)

            # Flag imbalance
            if cnt < cfg.CAPTURE_TARGET * 0.5:
                cv2.putText(canvas, "LOW", (540, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 100, 255), 1, cv2.LINE_AA)
            y += 28

        # Controls
        y += 20
        controls = [
            "UP/DOWN  Select class  |  ENTER  Open class  |  Q  Quit",
            "X  Delete flagged  |  S  Scan quality  |  R  Rename class"
        ]
        for line in controls:
            cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (100, 100, 100), 1, cv2.LINE_AA)
            y += 18

        return canvas

    def draw_class_view(self) -> np.ndarray:
        """Draw grid of images for the selected class."""
        if not self.images:
            canvas = np.full((400, 700, 3), 25, dtype=np.uint8)
            cv2.putText(canvas, f"{self.current_class}: No images", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
            return canvas

        loaded = []
        for p in self.images[:60]:  # limit for performance
            img = cv2.imread(p)
            if img is None:
                continue
            # Mark blurry with red border
            if p in self.blurry:
                cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 3)
            loaded.append(img)

        grid = make_grid(loaded, cols=8, cell_size=100)

        # Header
        header = np.full((50, grid.shape[1], 3), 25, dtype=np.uint8)
        cv2.putText(header, f"{self.current_class}  —  {len(self.images)} images  "
                    f"(Blurry: {len(self.blurry)}, Dup pairs: {len(self.duplicates)})",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Footer
        footer = np.full((30, grid.shape[1], 3), 25, dtype=np.uint8)
        cv2.putText(footer, "ESC  Back  |  X  Delete flagged  |  S  Scan  |  ENTER  Single view",
                    (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1, cv2.LINE_AA)

        return np.vstack([header, grid, footer])

    def draw_single_view(self) -> np.ndarray:
        """Full-screen single image view."""
        if not self.images or self.img_idx >= len(self.images):
            return np.full((400, 600, 3), 25, dtype=np.uint8)

        path = self.images[self.img_idx]
        img = cv2.imread(path)
        if img is None:
            return np.full((400, 600, 3), 25, dtype=np.uint8)

        display = cv2.resize(img, (400, 400))
        canvas = np.full((480, 500, 3), 25, dtype=np.uint8)
        canvas[10:410, 50:450] = display

        name = os.path.basename(path)
        bs = blur_score(path)
        info = f"{name}  |  Blur: {bs:.0f}  |  {self.img_idx + 1}/{len(self.images)}"
        cv2.putText(canvas, info, (15, 440), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "LEFT/RIGHT  Nav  |  DEL/D  Delete  |  ESC  Back",
                    (15, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1, cv2.LINE_AA)

        if path in self.blurry:
            cv2.putText(canvas, "BLURRY", (360, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2, cv2.LINE_AA)

        return canvas

    def run(self):
        log.info("Dataset Reviewer started.")
        self.refresh()
        window = "NIRAL AI — Dataset Review"

        while True:
            if self.mode == "overview":
                frame = self.draw_overview()
            elif self.mode == "class_view":
                frame = self.draw_class_view()
            else:
                frame = self.draw_single_view()

            cv2.imshow(window, frame)
            key = cv2.waitKey(50) & 0xFF

            if key == ord("q") or (key == 27 and self.mode == "overview"):
                break

            # ── Overview mode ────────────────────────────────────────────
            if self.mode == "overview":
                if key in (82, 0):  # UP
                    self.class_idx = max(0, self.class_idx - 1)
                elif key in (84, 1):  # DOWN
                    self.class_idx = min(len(self.classes) - 1, self.class_idx + 1)
                elif key == 13:  # ENTER
                    self.images = get_class_images(self.raw_dir, self.current_class)
                    self.blurry = set()
                    self.duplicates = []
                    self.img_idx = 0
                    self.mode = "class_view"
                elif key == ord("s"):
                    self.images = get_class_images(self.raw_dir, self.current_class)
                    self.run_quality_scan()
                elif key == ord("x"):
                    self.images = get_class_images(self.raw_dir, self.current_class)
                    self.run_quality_scan()
                    self.delete_flagged()

            # ── Class view mode ──────────────────────────────────────────
            elif self.mode == "class_view":
                if key == 27:  # ESC
                    self.mode = "overview"
                    self.refresh()
                elif key == ord("s"):
                    self.run_quality_scan()
                elif key == ord("x"):
                    self.run_quality_scan()
                    self.delete_flagged()
                elif key == 13:  # ENTER → single view
                    self.img_idx = 0
                    self.mode = "single_view"

            # ── Single view mode ─────────────────────────────────────────
            elif self.mode == "single_view":
                if key == 27:  # ESC
                    self.mode = "class_view"
                    self.refresh()
                elif key in (83, 3):  # RIGHT
                    self.img_idx = min(len(self.images) - 1, self.img_idx + 1)
                elif key in (81, 2):  # LEFT
                    self.img_idx = max(0, self.img_idx - 1)
                elif key in (ord("d"), 127, 8):  # D or DELETE
                    if self.images:
                        p = self.images[self.img_idx]
                        if os.path.exists(p):
                            os.remove(p)
                            json_p = p.rsplit(".", 1)[0] + ".json"
                            if os.path.exists(json_p):
                                os.remove(json_p)
                            log.info(f"Deleted {os.path.basename(p)}")
                        self.images.pop(self.img_idx)
                        self.img_idx = min(self.img_idx, len(self.images) - 1)

        cv2.destroyAllWindows()
        log.info("Reviewer closed.")


def main():
    reviewer = DatasetReviewer()
    reviewer.run()


if __name__ == "__main__":
    main()
