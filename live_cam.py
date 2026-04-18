import torch
import cv2
import numpy as np
from torchvision import transforms, models
from torch import nn
from PIL import Image
import os

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

IMG = 224

# load class names
classes = sorted(os.listdir("datasets/clean/train"))

# model
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model.load_state_dict(torch.load("best_sign_model.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor()
])

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # center crop box
    size = 300
    x1 = w//2 - size//2
    y1 = h//2 - size//2
    x2 = x1 + size
    y2 = y1 + size

    roi = frame[y1:y2, x1:x2]

    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img)
    x = tf(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)
        conf, pred = torch.max(probs, 1)

    label = classes[pred.item()]
    score = conf.item() * 100

    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(frame, f"{label} {score:.1f}%", (30,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("NIRAL LIVE SIGN AI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
