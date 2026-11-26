import json
import cv2
import mediapipe as mp
import numpy as np

SOURCE = "data/video_test.mp4"

with open("config/zone.json") as f:
    config = json.load(f)
zone = np.array(config["polygone"], dtype=np.int32)

mp_pose = mp.solutions.pose
mp_dessin = mp.solutions.drawing_utils

cap = cv2.VideoCapture(SOURCE)
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if (largeur, hauteur) != (config["largeur"], config["hauteur"]):
    print("ATTENTION : la zone a été dessinée sur une autre résolution !")

echelle = min(1.0, 800 / hauteur)
nb_interdit = 0

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ok, image = cap.read()
        if not ok:
            break

        resultats = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        etat, couleur = "AUCUNE PERSONNE", (180, 180, 180)
        if resultats.pose_landmarks:
            lm = resultats.pose_landmarks.landmark
            g = lm[mp_pose.PoseLandmark.LEFT_HIP.value]
            d = lm[mp_pose.PoseLandmark.RIGHT_HIP.value]
            x = (g.x + d.x) / 2 * largeur
            y = (g.y + d.y) / 2 * hauteur

            dedans = cv2.pointPolygonTest(zone, (float(x), float(y)), False) >= 0
            if dedans:
                etat, couleur = "INTERDIT", (0, 0, 255)
                nb_interdit += 1
            else:
                etat, couleur = "AUTORISE", (0, 255, 0)

            mp_dessin.draw_landmarks(image, resultats.pose_landmarks,
                                     mp_pose.POSE_CONNECTIONS)
            cv2.circle(image, (int(x), int(y)), 8, couleur, -1)

        cv2.polylines(image, [zone], isClosed=True, color=couleur, thickness=3)

        affichage = cv2.resize(image, None, fx=echelle, fy=echelle)
        cv2.putText(affichage, etat, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, couleur, 3)
        cv2.imshow("Etape 2 : zone", affichage)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print(f"Images en zone interdite : {nb_interdit}")