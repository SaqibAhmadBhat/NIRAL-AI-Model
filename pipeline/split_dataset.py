"""
split_dataset.py — Stratified Dataset Splitter
Niral AI — Creates train/val/test splits with no duplicate leakage.

Usage:
    python pipeline/split_dataset.py
    python pipeline/split_dataset.py --source datasets/custom/augmented
"""

import os, sys, argparse, shutil, random, logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("splitter")


def get_originals_and_augs(cls_dir):
    """Group images by their original stem to prevent augment leakage."""
    files = sorted([f for f in os.listdir(cls_dir) if f.endswith((".png",".jpg",".jpeg"))])
    groups = {}
    for f in files:
        # aug files look like: ClassName_20260418_..._aug003.png
        stem = f.split("_aug")[0]
        groups.setdefault(stem, []).append(f)
    return groups


def split_class(cls_dir, cls_name, train_dir, val_dir, test_dir, ratios):
    """Stratified split for one class, keeping augments with their originals."""
    groups = get_originals_and_augs(cls_dir)
    stems = list(groups.keys())
    random.shuffle(stems)

    n = len(stems)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    train_stems = stems[:n_train]
    val_stems = stems[n_train:n_train + n_val]
    test_stems = stems[n_train + n_val:]

    splits = [
        (train_stems, os.path.join(train_dir, cls_name)),
        (val_stems, os.path.join(val_dir, cls_name)),
        (test_stems, os.path.join(test_dir, cls_name)),
    ]

    counts = []
    for stem_list, dst in splits:
        os.makedirs(dst, exist_ok=True)
        count = 0
        for stem in stem_list:
            for fname in groups[stem]:
                src = os.path.join(cls_dir, fname)
                shutil.copy2(src, os.path.join(dst, fname))
                count += 1
        counts.append(count)

    return counts


def run_split(source_dir, output_dir, ratios):
    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "val")
    test_dir = os.path.join(output_dir, "test")

    # Clean previous split
    for d in [train_dir, val_dir, test_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)

    classes = sorted([d for d in os.listdir(source_dir)
                      if os.path.isdir(os.path.join(source_dir, d)) and not d.startswith(".")])

    if not classes:
        log.error("No class folders found."); sys.exit(1)

    log.info(f"Splitting {len(classes)} classes  (ratios {ratios})\n")

    print(f"{'Class':>14s} {'Train':>7s} {'Val':>7s} {'Test':>7s}")
    print("─" * 40)
    totals = [0, 0, 0]
    for cls in classes:
        counts = split_class(os.path.join(source_dir, cls), cls,
                             train_dir, val_dir, test_dir, ratios)
        for i in range(3):
            totals[i] += counts[i]
        print(f"{cls:>14s} {counts[0]:>7d} {counts[1]:>7d} {counts[2]:>7d}")

    print("─" * 40)
    print(f"{'TOTAL':>14s} {totals[0]:>7d} {totals[1]:>7d} {totals[2]:>7d}")
    log.info(f"\nSplit complete → {output_dir}")


def main():
    p = argparse.ArgumentParser(description="Niral AI — Dataset Splitter")
    p.add_argument("--source", default=cfg.AUGMENTED_DIR)
    p.add_argument("--output", default=cfg.FINAL_DIR)
    p.add_argument("--ratios", nargs=3, type=float, default=list(cfg.SPLIT_RATIOS))
    a = p.parse_args()
    log.info("NIRAL AI — Dataset Splitter")
    run_split(a.source, a.output, tuple(a.ratios))

if __name__ == "__main__":
    main()
