import cv2, os, numpy as np, mediapipe as mp
from tqdm import tqdm

SRC="data/raw"
DST="data/features"
os.makedirs(DST, exist_ok=True)

mp_h = mp.solutions.holistic.Holistic()

def process_video(path):
    cap=cv2.VideoCapture(path)
    seq=[]
    while True:
        ok,frame=cap.read()
        if not ok: break
        rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res=mp_h.process(rgb)
        feat=[]

        for pts in [res.left_hand_landmarks, res.right_hand_landmarks, res.pose_landmarks]:
            if pts:
                for lm in pts.landmark:
                    feat += [lm.x,lm.y,lm.z]
            else:
                feat += [0.0]* (21*3 if pts!=res.pose_landmarks else 33*3)

        seq.append(feat)

    cap.release()
    return np.array(seq[:120],dtype=np.float32)

for root,_,files in os.walk(SRC):
    for f in tqdm(files):
        if f.endswith((".mp4",".mov",".avi")):
            arr=process_video(os.path.join(root,f))
            np.save(os.path.join(DST,f+".npy"),arr)