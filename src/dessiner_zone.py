import json
import os
import cv2
import numpy as np

SOURCE = "data/video_test.mp4"
SORTIE = "config/zone.json"
FENETRE = "Dessiner la zone"

points = []   # liste de [x, y] en pixels de l'image d'origine

cap = cv2.VideoCapture(SOURCE)
ok, image = cap.read()
cap.release()
if not ok:
    raise SystemExit("Impossible de lire la vidéo.")

hauteur, largeur = image.shape[:2]
echelle = min(1.0, 800 / hauteur)   # réduit l'affichage si la vidéo est trop grande

def clic(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        # on divise par l'échelle pour revenir aux pixels de l'image d'origine
        points.append([int(x / echelle), int(y / echelle)])

cv2.namedWindow(FENETRE)
cv2.setMouseCallback(FENETRE, clic)

while True:
    affichage = image.copy()
    for p in points:
        cv2.circle(affichage, tuple(p), 6, (0, 0, 255), -1)
    if len(points) >= 2:
        cv2.polylines(affichage, [np.array(points, dtype=np.int32)],
                      isClosed=len(points) >= 3, color=(0, 0, 255), thickness=3)

    affichage = cv2.resize(affichage, None, fx=echelle, fy=echelle)
    cv2.putText(affichage, "clic gauche: point | u: annuler | s: sauver | q: quitter",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow(FENETRE, affichage)

    touche = cv2.waitKey(20) & 0xFF
    if touche == ord("u") and points:
        points.pop()
    elif touche == ord("s") and len(points) >= 3:
        os.makedirs("config", exist_ok=True)
        with open(SORTIE, "w") as f:
            json.dump({"largeur": largeur, "hauteur": hauteur, "polygone": points}, f, indent=2)
        print(f"Zone sauvegardée dans {SORTIE} ({len(points)} points).")
        break
    elif touche == ord("q"):
        break

cv2.destroyAllWindows()