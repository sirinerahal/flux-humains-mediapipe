import json
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FENETRE = 5            # taille de la moyenne mobile (en images)
PX_PAR_METRE = None    # à mesurer, voir plus bas ; None = pas de conversion

df = pd.read_csv("outputs/hanches.csv")

# 1. Lissage par moyenne mobile
df["x_lisse"] = df["x"].rolling(FENETRE, center=True, min_periods=1).mean()
df["y_lisse"] = df["y"].rolling(FENETRE, center=True, min_periods=1).mean()

# 2. Vitesse (brute puis lissée), avec le vrai intervalle de temps
dt = df["t"].diff()
df["vitesse_brute"] = np.hypot(df["x"].diff(), df["y"].diff()) / dt
dx, dy = df["x_lisse"].diff(), df["y_lisse"].diff()
df["vitesse_px_s"] = np.hypot(dx, dy) / dt

# 3. Accélération = variation de la vitesse par seconde
df["acceleration_px_s2"] = df["vitesse_px_s"].diff() / dt

# 4. Direction en degrés (0 = droite, 90 = haut de l'image)
df["direction_deg"] = np.degrees(np.arctan2(-dy, dx))

# 5. Temps de séjour dans la zone interdite
with open("config/zone.json") as f:
    zone = np.array(json.load(f)["polygone"], dtype=np.int32)
df["dans_zone"] = [cv2.pointPolygonTest(zone, (float(x), float(y)), False) >= 0
                   for x, y in zip(df["x_lisse"], df["y_lisse"])]
sejour_zone = dt[df["dans_zone"]].sum()

# 6. Conversion en m/s si l'échelle est connue
if PX_PAR_METRE:
    df["vitesse_m_s"] = df["vitesse_px_s"] / PX_PAR_METRE

# Résumé
print(f"Vitesse moyenne : {df['vitesse_px_s'].mean():.0f} px/s")
print(f"Vitesse max     : {df['vitesse_px_s'].max():.0f} px/s")
print(f"Temps dans la zone interdite : {sejour_zone:.1f} s")
if PX_PAR_METRE:
    print(f"Vitesse moyenne : {df['vitesse_m_s'].mean():.2f} m/s")

# Graphiques
os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(df["x_lisse"], df["y_lisse"], label="trajectoire")
contour = np.vstack([zone, zone[0]])
axes[0].plot(contour[:, 0], contour[:, 1], "r-", label="zone interdite")
axes[0].invert_yaxis()                 # l'axe y de l'image va vers le bas
axes[0].set_aspect("equal")
axes[0].set_title("Trajectoire"); axes[0].legend()

axes[1].plot(df["t"], df["vitesse_brute"], alpha=0.4, label="brute")
axes[1].plot(df["t"], df["vitesse_px_s"], label="lissée")
axes[1].set_title("Vitesse (px/s)"); axes[1].set_xlabel("t (s)"); axes[1].legend()

axes[2].plot(df["t"], df["acceleration_px_s2"])
axes[2].set_title("Accélération (px/s²)"); axes[2].set_xlabel("t (s)")

plt.tight_layout()
plt.savefig("figures/cinematique.png", dpi=150)
df.to_csv("outputs/cinematique.csv", index=False)
plt.show()