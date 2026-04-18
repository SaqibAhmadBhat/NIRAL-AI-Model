import os, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
NUM_CLASSES = 50
MAXLEN = 120
DIM = 225

files = [f for f in os.listdir("data/features") if f.endswith(".npy")]

X=[]
y=[]

for i,f in enumerate(files):
    arr=np.load("data/features/"+f)
    if len(arr)<MAXLEN:
        pad=np.zeros((MAXLEN-len(arr),DIM),dtype=np.float32)
        arr=np.vstack([arr,pad])
    else:
        arr=arr[:MAXLEN]
    X.append(arr)
    y.append(i % NUM_CLASSES)

X=torch.tensor(np.array(X),dtype=torch.float32)
y=torch.tensor(y)

class SignTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(DIM,256)
        encoder=nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            batch_first=True,
            dropout=0.1
        )
        self.tr=nn.TransformerEncoder(encoder, num_layers=4)
        self.fc=nn.Linear(256,NUM_CLASSES)

    def forward(self,x):
        x=self.proj(x)
        x=self.tr(x)
        x=x.mean(dim=1)
        return self.fc(x)

model=SignTransformer().to(DEVICE)
opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
loss_fn=nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    out=model(X.to(DEVICE))
    loss=loss_fn(out,y.to(DEVICE))

    opt.zero_grad()
    loss.backward()
    opt.step()

    acc=(out.argmax(1).cpu()==y).float().mean().item()*100
    print(f"Epoch {epoch+1}/100 Loss:{loss.item():.4f} Acc:{acc:.2f}%")

torch.save(model.state_dict(),"checkpoints/sign_transformer_m4.pth")
print("saved")