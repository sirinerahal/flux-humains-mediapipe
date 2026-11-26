import json
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Paramètres : points de départ, à régler avec VOS vidéos ----------
FENETRE = 5               # lissage (images)
SEUIL_COURSE = 4.5        # troncs par seconde
SEUIL_IMMOBILE = 0.3      # troncs par seconde
T_STATIONNEMENT = 10.0    # secondes d'immobilité avant alerte
SEUIL_INCLINAISON = 60    # degrés
SEUIL_DESCENTE = 0.5      # chute des hanches, en longueurs de tronc, sur 1 s
LIGNE = None              # ex. ((300, 700), (700, 700)) pour compter les passages

# ---------- Machine à états ----------
def machine_a_etats(condition, t, duree_confirmation, duree_retombee):
    """NORMAL -> SUSPECT -> ALERTE -> NORMAL. Renvoie la liste des (début, fin)."""
    etat, debut, derniere_vraie = "NORMAL", None, None
    evenements = []
    for ti, vrai in zip(t, condition):
        if etat == "NORMAL":
            if vrai:
                etat, debut = "SUSPECT", ti
        elif etat == "SUSPECT":
            if not vrai:
                etat = "NORMAL"
            elif ti - debut >= duree_confirmation:
                etat, derniere_vraie = "ALERTE", ti
        elif etat == "ALERTE":
            if vrai:
                derniere_vraie = ti
            elif ti - derniere_vraie >= duree_retombee:
                evenements.append((debut, derniere_vraie))
                etat = "NORMAL"
    if etat == "ALERTE":
        evenements.append((debut, derniere_vraie))
    return evenements

# ---------- Chargement et lissage ----------
df = pd.read_csv("outputs/landmarks.csv")
with open("config/zone.json") as f:
    zone = np.array(json.load(f)["polygone"], dtype=np.int32)

def lisse(s):
    return s.rolling(FENETRE, center=True, min_periods=1).mean()

df["hx"] = lisse((df["x23"] + df["x24"]) / 2)   # centre des hanches
df["hy"] = lisse((df["y23"] + df["y24"]) / 2)
df["sx"] = lisse((df["x11"] + df["x12"]) / 2)   # centre des épaules
df["sy"] = lisse((df["y11"] + df["y12"]) / 2)

# ---------- Grandeurs ----------
dt = df["t"].diff()
df["tronc"] = np.hypot(df["sx"] - df["hx"], df["sy"] - df["hy"])   # longueur du tronc (px)
df["vitesse_rel"] = np.hypot(df["hx"].diff(), df["hy"].diff()) / dt / df["tronc"]
df["inclinaison"] = np.degrees(np.arctan2(np.abs(df["sx"] - df["hx"]),
                                          -(df["sy"] - df["hy"])))
n = max(1, round(1 / dt.median()))                      # nombre d'images dans 1 s
df["descente"] = (df["hy"] - df["hy"].shift(n)) / df["tronc"]
df["dans_zone"] = [cv2.pointPolygonTest(zone, (float(x), float(y)), False) >= 0
                   for x, y in zip(df["hx"], df["hy"])]

print(df[["vitesse_rel", "inclinaison", "descente"]].describe().round(2))

# ---------- Règles ----------
t = df["t"].to_numpy()
evenements = {
    "INTRUSION":     machine_a_etats(df["dans_zone"].to_numpy(), t, 0.3, 1.0),
    "COURSE":        machine_a_etats((df["vitesse_rel"] > SEUIL_COURSE).to_numpy(), t, 0.3, 0.5),
    "STATIONNEMENT": machine_a_etats((df["vitesse_rel"] < SEUIL_IMMOBILE).to_numpy(), t, T_STATIONNEMENT, 1.0),
    "CHUTE":         machine_a_etats(((df["inclinaison"] > SEUIL_INCLINAISON)
                                      & (df["descente"] > SEUIL_DESCENTE)).to_numpy(), t, 0.3, 1.0),
}

for nom, liste in evenements.items():
    print(f"\n{nom} : {len(liste)} événement(s)")
    for debut, fin in liste:
        print(f"   de {debut:.1f} s à {fin:.1f} s (durée {fin - debut:.1f} s)")

# ---------- Comptage de passages (option) ----------
if LIGNE:
    (x1, y1), (x2, y2) = LIGNE
    cote = np.sign((x2 - x1) * (df["hy"] - y1) - (y2 - y1) * (df["hx"] - x1)).to_numpy()
    entrees = sorties = 0
    for avant, apres in zip(cote[:-1], cote[1:]):
        if avant < 0 < apres:
            entrees += 1
        elif avant > 0 > apres:
            sorties += 1
    print(f"\nPassages de la ligne : {entrees} entrée(s), {sorties} sortie(s)")

# ---------- Graphique ----------
couleurs = {"INTRUSION": "red", "COURSE": "orange", "STATIONNEMENT": "blue", "CHUTE": "purple"}
os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
axes[0].plot(df["t"], df["vitesse_rel"])
axes[0].axhline(SEUIL_COURSE, color="orange", ls="--", label="seuil course")
axes[0].axhline(SEUIL_IMMOBILE, color="blue", ls="--", label="seuil immobile")
axes[0].set_ylim(0, 10); axes[0].set_ylabel("vitesse (troncs/s)"); axes[0].legend()
axes[1].plot(df["t"], df["inclinaison"])
axes[1].axhline(SEUIL_INCLINAISON, color="purple", ls="--")
axes[1].set_ylabel("inclinaison (°)")
axes[2].plot(df["t"], df["dans_zone"].astype(int), drawstyle="steps-post")
axes[2].set_ylabel("dans la zone"); axes[2].set_xlabel("t (s)")
for nom, liste in evenements.items():
    for debut, fin in liste:
        for ax in axes:
            ax.axvspan(debut, fin, color=couleurs[nom], alpha=0.2)
plt.tight_layout()
plt.savefig("figures/evenements.png", dpi=150)
plt.show()