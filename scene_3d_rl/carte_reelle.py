"""Vraie photo D435 (npz de scene_3d/ ou perception/) -> entrée de la politique RL.

    carte, boites, info = lire_capture("scene_3d/scans/2026-11-27_18-01-12/vue_00.npz")

carte  : (2, 28, 36) hauteurs max au-dessus de la table (m) + cases jamais vues, comme en simulation
         (env_carte.c) : image réduite à 213 x 120, cases de 2,5 cm, hauteurs < 12 mm mises à 0.
boites : (x, y, lacet, demi-longueur, demi-largeur, hauteur) des objets détectés par objets_d435.py, pour
         vérifier les collisions dans le jumeau. La politique, elle, ne voit que la carte.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(HERE)
for d in ("common", "perception", "scene_3d", "jumeau"):
    sys.path.insert(0, os.path.join(RACINE, d))
from recalage_d435 import recaler  # noqa: E402
from objets_d435 import BANDE_BORD_PX, detecter_objets  # noqa: E402
from twin_scene import HOLE_R, HOLE_XY, RED_X, RED_Y, red_z  # noqa: E402

NX, NY, CASE, X0, Y0 = 28, 36, 0.025, 0.20, -0.45
SEUIL, PORTEE = 0.012, (0.28, 3.0)
H_MAX = 0.65
MIN_Z = 0.33             # sommet à moins de 33 cm de la D435 : hors portée (~28 cm à 1280 x 720) ou presque


def pose_camera(z):
    """Pose de la D435 dans le repère robot, recalée sur le tag 0 et le plan de la table."""
    with open(os.path.join(RACINE, "perception", "d435_pose_hand.json")) as f:
        T0 = z["T_base_EE"] @ np.array(json.load(f)["T_EE_cam"])
    return recaler(z["prof_m"], z["couleur"], z["K"], T0)


def carte_hauteurs(prof_m, K, T_bc, pas=6, nettoyer=True):
    """Carte (2, NX, NY) à partir de la profondeur (m, alignée sur la couleur)."""
    h_px, l_px = prof_m.shape
    v, u = np.mgrid[pas // 2:h_px:pas, pas // 2:l_px:pas]
    v, u = v.ravel(), u.ravel()
    if nettoyer:                                    # mêmes bords d'image ignorés que objets_d435.py
        bx, by = BANDE_BORD_PX
        ok = (u >= bx) & (u < l_px - bx) & (v >= by) & (v < h_px - by)
        u, v = u[ok], v[ok]
    t = prof_m[v, u]
    ok = (t > PORTEE[0]) & (t < PORTEE[1])
    u, v, t = u[ok], v[ok], t[ok]
    P = np.c_[(u - K[0, 2]) / K[0, 0] * t, (v - K[1, 2]) / K[1, 1] * t, t] @ T_bc[:3, :3].T + T_bc[:3, 3]
    h = P[:, 2] - red_z(P[:, 0], P[:, 1])
    ok = h < H_MAX
    if nettoyer:
        # seuls les objets SUR la table comptent ; le trou du passe-câbles donne une profondeur fausse
        table = (P[:, 0] > RED_X[0] + .01) & (P[:, 0] < RED_X[1] - .01) & (P[:, 1] > RED_Y[0] + .01) & (P[:, 1] < RED_Y[1] - .01)
        trou = np.hypot(P[:, 0] - HOLE_XY[0], P[:, 1] - HOLE_XY[1]) < HOLE_R + 0.02
        h = np.where(table & ~trou, h, 0.0)
    P, h = P[ok], h[ok]
    h = np.where(h < SEUIL, 0.0, h)
    a, b = np.floor((P[:, 0] - X0) / CASE).astype(int), np.floor((P[:, 1] - Y0) / CASE).astype(int)
    ok = (a >= 0) & (a < NX) & (b >= 0) & (b < NY)
    c = np.zeros((2, NX, NY), np.float32)
    c[1] = 1.0
    np.maximum.at(c[0], (a[ok], b[ok]), h[ok].astype(np.float32))
    c[1][a[ok], b[ok]] = 0.0
    return c


def lire_capture(chemin, h_min=SEUIL):
    z = np.load(chemin)
    T_bc, rec = pose_camera(z)
    objets, _, info = detecter_objets(z["prof_m"], z["couleur"], z["K"], T_bc, h_min=h_min)
    boites = np.array([[*o["centre_xyz"][:2], np.radians(o["lacet_deg"]), o["dims_m"][0] / 2, o["dims_m"][1] / 2,
                        o["dims_m"][2]] for o in objets]).reshape(-1, 6)
    # objet trop haut pour la D435 : son sommet n'est pas mesuré (planche debout : 48 cm vus au lieu de 54).
    # Le jumeau le considère alors comme infranchissable par le dessus
    for b, o in zip(boites, objets):
        if o.get("sommet_cache") or T_bc[2, 3] - (red_z(b[0], b[1]) + b[5]) < MIN_Z:
            b[5] = H_MAX
            info["sommet_hors_portee"] = True
    return carte_hauteurs(z["prof_m"], z["K"], T_bc), boites, {"objets": objets, "recalage": rec, "T_bc": T_bc, "q": z["q"], **info}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        c, b, i = lire_capture(f)
        print(os.path.basename(f), "recalage", {k: v for k, v in i["recalage"].items() if k != "points_table"})
        print(f"  vu : {100 * (1 - c[1].mean()):.0f} % des cases, hauteur max {c[0].max() * 100:.1f} cm")
        for o in i["objets"]:
            print("  objet", o["id"], "centre", o["centre_xyz"], "dims (m)", o["dims_m"], "lacet", o["lacet_deg"])
