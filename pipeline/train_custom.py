"""
train_custom.py — Professional PyTorch Trainer
Niral AI — MPS-optimised training with EfficientNet/ConvNeXt/MobileNet.

Usage:
    python pipeline/train_custom.py
    python pipeline/train_custom.py --arch efficientnet_b0 --epochs 40
    python pipeline/train_custom.py --resume models/custom_last.pth
"""

import os, sys, time, csv, argparse, logging, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("trainer")

# ── Device ────────────────────────────────────────────────────────────────────
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ── Model factory ─────────────────────────────────────────────────────────────
def build_model(arch: str, num_classes: int):
    if arch == "mobilenet_v3":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return m

# ── Transforms ────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.RandomHorizontalFlip(0.3),
    transforms.ColorJitter(0.2, 0.2, 0.1, 0.05),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# ── Class weights ─────────────────────────────────────────────────────────────
def compute_class_weights(dataset):
    counts = Counter(dataset.targets)
    total = sum(counts.values())
    n_classes = len(counts)
    weights = []
    for i in range(n_classes):
        w = total / (n_classes * max(counts[i], 1))
        weights.append(w)
    return torch.FloatTensor(weights)

# ── CSV logger ────────────────────────────────────────────────────────────────
class CSVLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", newline="")
        self.writer = csv.writer(self.f)
        self.writer.writerow(["epoch","train_loss","train_acc","val_loss","val_acc","lr","time_s"])
    def log(self, epoch, tl, ta, vl, va, lr, t):
        self.writer.writerow([epoch, f"{tl:.4f}", f"{ta:.2f}", f"{vl:.4f}", f"{va:.2f}", f"{lr:.6f}", f"{t:.1f}"])
        self.f.flush()
    def close(self):
        self.f.close()

# ── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total * 100

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item() * imgs.size(0)
        preds = out.argmax(1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total * 100, all_preds, all_labels

def compute_metrics(preds, labels, class_names):
    """Compute per-class precision, recall, F1."""
    n = len(class_names)
    tp = np.zeros(n); fp = np.zeros(n); fn = np.zeros(n)
    for p, l in zip(preds, labels):
        if p == l:
            tp[l] += 1
        else:
            fp[p] += 1
            fn[l] += 1
    metrics = {}
    for i, name in enumerate(class_names):
        prec = tp[i] / max(tp[i]+fp[i], 1)
        rec = tp[i] / max(tp[i]+fn[i], 1)
        f1 = 2*prec*rec / max(prec+rec, 1e-8)
        metrics[name] = {"precision": round(prec,3), "recall": round(rec,3), "f1": round(f1,3)}
    macro_f1 = np.mean([m["f1"] for m in metrics.values()])
    return metrics, macro_f1

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Niral AI — Custom Model Trainer")
    p.add_argument("--arch", default=cfg.MODEL_ARCHITECTURE)
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--batch", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    a = p.parse_args()

    device = get_device()
    log.info("═" * 55)
    log.info("  NIRAL AI — Custom Model Trainer")
    log.info("═" * 55)
    log.info(f"Device: {device}  |  Arch: {a.arch}  |  Epochs: {a.epochs}")

    # Datasets
    if not os.path.isdir(cfg.TRAIN_DIR):
        log.error(f"Train dir not found: {cfg.TRAIN_DIR}. Run split_dataset.py first.")
        sys.exit(1)

    train_ds = datasets.ImageFolder(cfg.TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(cfg.VAL_DIR, transform=val_tf)
    classes = train_ds.classes
    n_classes = len(classes)
    log.info(f"Classes: {n_classes}  |  Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=cfg.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=cfg.NUM_WORKERS)

    # Model
    model = build_model(a.arch, n_classes).to(device)
    start_epoch = 0

    if a.resume and os.path.exists(a.resume):
        ckpt = torch.load(a.resume, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            start_epoch = ckpt.get("epoch", 0)
        else:
            model.load_state_dict(ckpt)
        log.info(f"Resumed from {a.resume} (epoch {start_epoch})")

    # Loss with class weights + label smoothing
    weights = compute_class_weights(train_ds).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.LABEL_SMOOTHING)

    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=cfg.WEIGHT_DECAY)

    # Scheduler
    if cfg.LR_SCHEDULER == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    elif cfg.LR_SCHEDULER == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # Logging
    os.makedirs(cfg.MODEL_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    csv_log = CSVLogger(cfg.CSV_LOG_FILE)

    best_val_acc = 0.0
    patience_counter = 0

    log.info(f"\n{'Epoch':>5s} {'TrLoss':>8s} {'TrAcc':>7s} {'VlLoss':>8s} {'VlAcc':>7s} {'LR':>10s} {'Time':>6s}")
    log.info("─" * 58)

    for epoch in range(start_epoch, a.epochs):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va, preds, labels = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        lr = optimizer.param_groups[0]["lr"]
        if cfg.LR_SCHEDULER == "plateau":
            scheduler.step(vl)
        else:
            scheduler.step()

        csv_log.log(epoch+1, tl, ta, vl, va, lr, elapsed)
        log.info(f"{epoch+1:>5d} {tl:>8.4f} {ta:>6.1f}% {vl:>8.4f} {va:>6.1f}% {lr:>10.6f} {elapsed:>5.1f}s")

        # Save last
        torch.save({
            "epoch": epoch+1, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": va, "classes": classes,
        }, cfg.LAST_MODEL_PATH)

        # Save best
        if va > best_val_acc:
            best_val_acc = va
            patience_counter = 0
            torch.save({
                "epoch": epoch+1, "model_state_dict": model.state_dict(),
                "val_acc": va, "classes": classes, "architecture": a.arch,
            }, cfg.BEST_MODEL_PATH)
            log.info(f"  ★ New best: {va:.1f}%")
        else:
            patience_counter += 1

        if patience_counter >= cfg.EARLY_STOP_PATIENCE:
            log.info(f"\nEarly stopping at epoch {epoch+1}. Best val acc: {best_val_acc:.1f}%")
            break

    csv_log.close()

    # Final metrics
    log.info(f"\n{'═'*55}")
    log.info(f"Training complete.  Best val accuracy: {best_val_acc:.1f}%")
    log.info(f"Best model: {cfg.BEST_MODEL_PATH}")

    metrics, macro_f1 = compute_metrics(preds, labels, classes)
    log.info(f"Macro F1: {macro_f1:.3f}\n")
    print(f"{'Class':>14s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s}")
    print("─" * 38)
    for cls, m in metrics.items():
        print(f"{cls:>14s} {m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f}")

    # Save class list
    with open(os.path.join(cfg.MODEL_DIR, "classes.json"), "w") as f:
        json.dump(classes, f, indent=2)

if __name__ == "__main__":
    main()
