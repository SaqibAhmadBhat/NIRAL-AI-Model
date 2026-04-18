import os, shutil, random
from PIL import Image

RAW = "datasets/raw"
OUT = "datasets/clean"

IMG_EXT = (".jpg",".jpeg",".png",".bmp")

for split in ["train","val","test"]:
    os.makedirs(f"{OUT}/{split}", exist_ok=True)

def save_img(src, dst):
    try:
        img = Image.open(src).convert("RGB")
        img = img.resize((224,224))
        img.save(dst, quality=95)
        return True
    except:
        return False

for dataset in os.listdir(RAW):
    dpath = os.path.join(RAW, dataset)

    for root, dirs, files in os.walk(dpath):
        imgs = [f for f in files if f.lower().endswith(IMG_EXT)]
        if not imgs:
            continue

        label = os.path.basename(root).strip().replace(" ", "_")

        for split in ["train","val","test"]:
            os.makedirs(f"{OUT}/{split}/{label}", exist_ok=True)

        random.shuffle(imgs)

        n = len(imgs)
        train_n = int(n*0.7)
        val_n = int(n*0.15)

        for i,f in enumerate(imgs):
            src = os.path.join(root,f)

            if i < train_n:
                split = "train"
            elif i < train_n + val_n:
                split = "val"
            else:
                split = "test"

            dst = f"{OUT}/{split}/{label}/{dataset}_{i}.jpg"
            save_img(src,dst)

print("DONE")