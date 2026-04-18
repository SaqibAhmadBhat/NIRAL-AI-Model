"""
finetune_pro.py — M4 MacBook Air Production Training
- MPS device, num_workers=0, batch=64 (fast for 93k dataset)
- tqdm live progress bar per epoch
- Clean "Epoch N Val Acc xx.xx%" output every epoch
- Saves best_sign_model.pth automatically
- Logs to logs/finetune_pro.log
"""

import os, sys, time, logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

try:
    from tqdm import tqdm
except ImportError:
    os.system(f"{sys.executable} -m pip install tqdm -q")
    from tqdm import tqdm

# ── Logging ──────────────────────────────
os.makedirs("logs", exist_ok=True)
log_fmt = "%(message)s"
logging.basicConfig(
    level=logging.INFO,
    format=log_fmt,
    handlers=[
        logging.FileHandler("logs/finetune_pro.log", mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger()

# ── Config ───────────────────────────────
DEVICE       = "mps" if torch.backends.mps.is_available() else "cpu"
IMG          = 224
BATCH        = 64          # 64 is fine for MPS when num_workers=0
EPOCHS       = 30
LR           = 3e-4
CHECKPOINT   = "final_sign_model.pth"
BEST_OUT     = "best_sign_model.pth"

log.info(f"Device: {DEVICE}  |  PyTorch: {torch.__version__}  |  Batch: {BATCH}")

# ── Transforms ───────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Datasets ─────────────────────────────
try:
    train_ds = datasets.ImageFolder("datasets/clean/train", transform=train_tf)
    val_ds   = datasets.ImageFolder("datasets/clean/val",   transform=val_tf)
except FileNotFoundError as e:
    log.error(f"Dataset not found: {e}")
    sys.exit(1)

num_classes = len(train_ds.classes)
log.info(f"Classes: {num_classes}  |  Train: {len(train_ds)}  |  Val: {len(val_ds)}")

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0, drop_last=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)

# ── Model ────────────────────────────────
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

if os.path.exists(CHECKPOINT):
    try:
        state   = torch.load(CHECKPOINT, map_location="cpu")
        # Skip classifier head — shape may differ
        state   = {k: v for k, v in state.items() if not k.startswith("classifier.3")}
        missing, _ = model.load_state_dict(state, strict=False)
        log.info(f"Loaded {CHECKPOINT}  ({len(missing)} head keys re-initialised)")
    except Exception as e:
        log.warning(f"Checkpoint load failed: {e}  —  training from scratch")
else:
    log.warning(f"{CHECKPOINT} not found  —  training from scratch")

model = model.to(DEVICE)

# ── Optimiser & Scheduler ────────────────
opt       = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.1)

# ── Training Loop ────────────────────────
best_acc = 0.0
log.info(f"\n{'─'*55}")
log.info(f"  Starting {EPOCHS}-epoch training on {DEVICE.upper()}")
log.info(f"{'─'*55}\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    t0 = time.time()

    bar = tqdm(train_dl, desc=f"Epoch {epoch:>2}/{EPOCHS} [train]",
               leave=False, dynamic_ncols=True, unit="batch")

    for x, y in bar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        bar.set_postfix(loss=f"{loss.item():.3f}")

    # ── Validation ───────────────────────
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            correct += (model(x).argmax(1) == y).sum().item()
            total   += y.size(0)

    acc     = 100.0 * correct / max(1, total)
    elapsed = time.time() - t0
    lr_now  = scheduler.get_last_lr()[0]

    # ── The line you want to see ─────────
    line = f"Epoch {epoch} Val Acc {acc:.2f}%  |  LR {lr_now:.2e}  |  {elapsed:.0f}s"
    log.info(line)

    scheduler.step()

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), BEST_OUT)
        log.info(f"  ★  New best → {BEST_OUT}  ({best_acc:.2f}%)\n")

log.info(f"\n{'─'*55}")
log.info(f"  Done.  Best Val Acc: {best_acc:.2f}%")
log.info(f"{'─'*55}")
