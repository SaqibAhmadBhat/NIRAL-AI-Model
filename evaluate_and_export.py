import torch
from torchvision import datasets, transforms, models
from torch import nn
from torch.utils.data import DataLoader

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

IMG = 224
BATCH = 32

tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor()
])

val_ds = datasets.ImageFolder("datasets/clean/val", transform=tf)
val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False)

num_classes = len(val_ds.classes)

model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

model.load_state_dict(torch.load("hybrid_fast_m4.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for x, y in val_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)

acc = 100 * correct / total
print(f"Validation Accuracy: {acc:.2f}%")

torch.save(model.state_dict(), "final_sign_model.pth")
print("Exported: final_sign_model.pth")
