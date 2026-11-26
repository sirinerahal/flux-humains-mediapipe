import os
import cv2
import mediapipe as mp
import pandas as pd

SOURCE = "data/video_test.mp4"
mp_pose = mp.solutions.pose

cap = cv2.VideoCapture(SOURCE)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

lignes = []
numero = 0
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ok, image = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            ligne = {"image": numero, "t": numero / fps}
            for i, p in enumerate(res.pose_landmarks.landmark):
                ligne[f"x{i}"] = p.x * largeur    # pixels
                ligne[f"y{i}"] = p.y * hauteur
            lignes.append(ligne)
        numero += 1
cap.release()

os.makedirs("outputs", exist_ok=True)
pd.DataFrame(lignes).to_csv("outputs/landmarks.csv", index=False)
print(f"{len(lignes)} images avec détection sur {numero} ({fps:.1f} images/s)")