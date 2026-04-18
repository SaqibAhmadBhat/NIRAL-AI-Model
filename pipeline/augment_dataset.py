"""
augment_dataset.py — Production-grade Data Augmentation Pipeline
Niral AI — Generates diverse training augmentations for collected hand-sign crops.

Usage:
    python pipeline/augment_dataset.py
"""

import os, sys, argparse, logging, random
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("augmentor")

# ── Augmentation functions ────────────────────────────────────────────────────

def rand_brightness(img):
    f = random.uniform(*cfg.AUG_BRIGHTNESS_RANGE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,2] = np.clip(hsv[:,:,2]*f, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def rand_contrast(img):
    f = random.uniform(*cfg.AUG_CONTRAST_RANGE)
    m = np.mean(img, axis=(0,1), keepdims=True)
    return np.clip((img.astype(np.float32)-m)*f+m, 0, 255).astype(np.uint8)

def rand_rotation(img):
    a = random.uniform(*cfg.AUG_ROTATION_RANGE)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), a, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

def rand_translation(img):
    h, w = img.shape[:2]
    dx = random.randint(-int(w*cfg.AUG_TRANSLATE_FRAC), int(w*cfg.AUG_TRANSLATE_FRAC))
    dy = random.randint(-int(h*cfg.AUG_TRANSLATE_FRAC), int(h*cfg.AUG_TRANSLATE_FRAC))
    M = np.float32([[1,0,dx],[0,1,dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

def rand_zoom(img):
    f = random.uniform(*cfg.AUG_ZOOM_RANGE)
    h, w = img.shape[:2]
    nh, nw = int(h*f), int(w*f)
    r = cv2.resize(img, (nw, nh))
    if f > 1.0:
        sy, sx = (nh-h)//2, (nw-w)//2
        return r[sy:sy+h, sx:sx+w]
    else:
        c = np.zeros_like(img)
        sy, sx = (h-nh)//2, (w-nw)//2
        c[sy:sy+nh, sx:sx+nw] = r
        return c

def rand_blur(img):
    k = random.choice(range(1, cfg.AUG_BLUR_KERNEL_MAX+1, 2))
    return cv2.GaussianBlur(img, (k,k), 0)

def rand_noise(img):
    n = np.random.normal(0, cfg.AUG_NOISE_STD, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32)+n, 0, 255).astype(np.uint8)

def rand_occlusion(img):
    if random.random() > cfg.AUG_OCCLUSION_PROB:
        return img
    h, w = img.shape[:2]
    rw, rh = random.randint(w//8, w//3), random.randint(h//8, h//3)
    rx, ry = random.randint(0, w-rw), random.randint(0, h-rh)
    aug = img.copy()
    c = random.randint(0, 60)
    cv2.rectangle(aug, (rx,ry), (rx+rw,ry+rh), (c,c,c), -1)
    return aug

def rand_hue(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:,:,0] = (hsv[:,:,0] + random.randint(-10, 10)) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

ALL_AUGS = [rand_brightness, rand_contrast, rand_rotation, rand_translation,
            rand_zoom, rand_blur, rand_noise, rand_occlusion, rand_hue]

def augment_image(img, n=3):
    augs = random.sample(ALL_AUGS, min(n, len(ALL_AUGS)))
    r = img.copy()
    for fn in augs:
        r = fn(r)
    return r

# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_augmentation(src, dst, copies):
    if not os.path.isdir(src):
        log.error(f"Source not found: {src}"); sys.exit(1)
    classes = sorted([d for d in os.listdir(src)
                      if os.path.isdir(os.path.join(src,d)) and not d.startswith(".")])
    if not classes:
        log.error("No class folders found."); sys.exit(1)

    total = 0
    for cls in classes:
        cs, cd = os.path.join(src,cls), os.path.join(dst,cls)
        os.makedirs(cd, exist_ok=True)
        imgs = [f for f in os.listdir(cs) if f.endswith((".png",".jpg",".jpeg"))]
        if not imgs:
            continue
        log.info(f"  {cls}: {len(imgs)} × {copies}")
        for fname in imgs:
            img = cv2.imread(os.path.join(cs, fname))
            if img is None: continue
            cv2.imwrite(os.path.join(cd, fname), img)
            stem = Path(fname).stem
            for i in range(copies):
                aug = augment_image(img, n=random.randint(2,4))
                aug = cv2.resize(aug, (cfg.IMG_SIZE, cfg.IMG_SIZE))
                cv2.imwrite(os.path.join(cd, f"{stem}_aug{i:03d}.png"), aug)
                total += 1
    log.info(f"\nDone. {total} augmented images → {dst}")

def main():
    p = argparse.ArgumentParser(description="Niral AI Augmentation")
    p.add_argument("--source", default=cfg.RAW_DIR)
    p.add_argument("--output", default=cfg.AUGMENTED_DIR)
    p.add_argument("--copies", type=int, default=cfg.AUG_PER_IMAGE)
    a = p.parse_args()
    log.info("NIRAL AI — Augmentation Pipeline")
    run_augmentation(a.source, a.output, a.copies)

if __name__ == "__main__":
    main()
