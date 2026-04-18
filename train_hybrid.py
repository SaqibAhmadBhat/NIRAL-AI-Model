import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

print("Starting...")

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", DEVICE)

BATCH = 8
EPOCHS = 5
IMG = 224

train_tf = transforms.Compose([
    transforms.Resize((IMG,IMG)),
    transforms.ToTensor()
])

train_ds = datasets.ImageFolder("datasets/clean/train", transform=train_tf)
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)

NUM_CLASSES = len(train_ds.classes)
print("Images:", len(train_ds))
print("Classes:", NUM_CLASSES)

model = models.mobilenet_v3_small(weights=None)

# freeze backbone
for p in model.parameters():
    p.requires_grad = False

# replace classifier
model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)

model = model.to(DEVICE)
model = model.to(memory_format=torch.channels_last)

loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

print("Training...")

for epoch in range(EPOCHS):
    model.train()
    total = 0

    for i,(x,y) in enumerate(train_dl):
        x = x.to(DEVICE).to(memory_format=torch.channels_last)
        y = y.to(DEVICE)

        out = model(x)
        loss = loss_fn(out,y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()

        if i % 20 == 0:
            print(f"Epoch {epoch+1} Batch {i} Loss {loss.item():.4f}")

    print(f"Epoch {epoch+1} Total Loss {total:.3f}")

torch.save(model.state_dict(),"hybrid_fast_m4.pth")
print("Saved")