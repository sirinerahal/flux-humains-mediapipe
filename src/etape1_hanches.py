import os
import cv2
import mediapipe as mp
import pandas as pd

SOURCE = "data/video_test.mp4"   # ou 0 pour la webcam

mp_pose = mp.solutions.pose
mp_dessin = mp.solutions.drawing_utils

cap = cv2.VideoCapture(SOURCE)
fps = cap.get(cv2.CAP_PROP_FPS) or 30            # 30 si la valeur est inconnue
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Vidéo : {largeur}x{hauteur} px, {fps:.1f} images/s")

historique = []   # une ligne par image où la personne est détectée
numero = 0        # numéro de l'image

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ok, image = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resultats = pose.process(rgb)

        if resultats.pose_landmarks:
            lm = resultats.pose_landmarks.landmark
            g = lm[mp_pose.PoseLandmark.LEFT_HIP.value]    # point 23
            d = lm[mp_pose.PoseLandmark.RIGHT_HIP.value]   # point 24

            # centre des hanches, converti de normalisé à pixels
            x = (g.x + d.x) / 2 * largeur
            y = (g.y + d.y) / 2 * hauteur

            historique.append({"image": numero, "t": numero / fps, "x": x, "y": y})

            mp_dessin.draw_landmarks(image, resultats.pose_landmarks,
                                     mp_pose.POSE_CONNECTIONS)
            cv2.circle(image, (int(x), int(y)), 8, (0, 0, 255), -1)   # point rouge

        cv2.imshow("Etape 1 : centre des hanches", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        numero += 1

cap.release()
cv2.destroyAllWindows()

os.makedirs("outputs", exist_ok=True)
pd.DataFrame(historique).to_csv("outputs/hanches.csv", index=False)
print(f"{len(historique)} positions enregistrées sur {numero} images.")