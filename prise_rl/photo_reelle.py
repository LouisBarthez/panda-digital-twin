"""Vraie photo D435 -> prise proposée par la politique RL, rejouée sur l'objet SCANNÉ dans MuJoCo.

    python prise_rl/photo_reelle.py scene_3d/scans/2026-11-27_18-01-12
La politique ne voit que la photo réelle vue de dessus (vue_00.npz). La physique utilise le modèle 3D
reconstruit à partir des 6 vues (objet_mujoco.xml), que la politique n'a jamais vu.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scene_3d_rl"))
from carte_reelle import pose_camera  # noqa: E402
from env_prise import PROFS, Scene, camera_perchee, carte_locale, red_z, ouverture, z_prise  # noqa: E402
from objets_d435 import detecter_objets, nuage_base  # noqa: E402
from politique_prise import ANGLES, PolitiquePrise, prise_centre, prise_geometrique  # noqa: E402


def carte_photo(npz, objet=0):
    """Carte locale autour d'un objet détecté sur une vraie photo (mêmes cases qu'en simulation)."""
    z = np.load(npz)
    T_bc, rec = pose_camera(z)
    objets, _, _ = detecter_objets(z["prof_m"], z["couleur"], z["K"], T_bc)
    P, u, v = nuage_base(z["prof_m"], z["K"], T_bc)
    k = (u % 4 == 0) & (v % 4 == 0)                       # même densité de points qu'en simulation
    P = P[k]
    c = np.array(objets[objet]["centre_xyz"][:2])
    P = P[(np.abs(P[:, :2] - c) < .17).all(1)]
    carte, centre = carte_locale(P)
    return carte, centre, objets[objet], z, T_bc


def charger_scan(dossier):
    """Pièces convexes de l'objet scanné (repère du corps) et sa pose."""
    r = ET.parse(os.path.join(dossier, "objet_mujoco.xml")).getroot()
    maille = {m.get("name"): np.array(m.get("vertex").split(), float).reshape(-1, 3) for m in r.iter("mesh")}
    pieces = [maille[g.get("mesh")] for g in r.iter("geom") if g.get("mesh") and g.get("contype", "1") != "0"
              and "visuel" not in g.get("mesh")]
    b = next(r.iter("body"))
    return pieces, np.array(b.get("pos", "0 0 0").split(), float), np.array((b.get("quat") or "1 0 0 0").split(), float)


def main():
    dossier = sys.argv[1]
    modele = sys.argv[2] if len(sys.argv) > 2 else "prise_rl.pt"
    carte, centre, objet, z, T_bc = carte_photo(os.path.join(dossier, "vue_00.npz"))
    pieces, pos, quat = charger_scan(dossier)
    print("objet", objet["dims_m"], "centre photo", np.round(centre, 3), "| scan :", len(pieces), "pièces, pose", pos, quat)
    pol = PolitiquePrise(modele)
    L = pol.classer(carte, 5)
    R = {}
    for nom, dec in (("rl", L[0][:4]), ("centre", prise_centre(carte)), ("geometrique", prise_geometrique(carte))):
        if dec is None:
            continue
        i, j, a, p = dec
        xy, zz = z_prise(carte, centre, i, j, p)
        res = []
        for g in range(12):                                # frottement et masse inconnus : 12 tirages
            rng = np.random.default_rng(g)
            s = Scene(rng, famille="scan", maillage=pieces, xy=pos[:2], lacet=2 * np.arctan2(quat[3], quat[0]),
                      frottement=rng.uniform(.4, .9), densite=rng.uniform(150, 600))
            res.append(s.essayer(xy, ANGLES[a], zz, ouverture=ouverture(p))[0] if s.stable else np.nan)
        R[nom] = {"xy": np.round(xy, 4).tolist(), "angle_deg": round(np.degrees(ANGLES[a])), "z": round(zz, 4), "profondeur_mm": PROFS[p % 3] * 1000,
                  "reussites": int(np.nansum(np.array(res) >= 1)), "tenus": int(np.nansum(np.array(res) > 0)), "essais": int(np.isfinite(res).sum())}
        print(nom, R[nom], s.essayer(xy, ANGLES[a], zz, ouverture=ouverture(p))[1] if s.stable else "objet instable", flush=True)
    R["q_rl"] = L[0][4]
    json.dump(R, open(os.path.join(HERE, "resultats_photo_reelle.json"), "w"), indent=1)
    # image : la prise dessinée sur la vraie photo
    img, K, Tcb = z["couleur"].copy(), z["K"], np.linalg.inv(T_bc)
    for nom, col in (("geometrique", (0, 200, 255)), ("rl", (0, 255, 0))):
        if nom not in R:
            continue
        x, y = R[nom]["xy"]
        t, zt = np.radians(R[nom]["angle_deg"]), R[nom]["z"]
        d = np.array([-np.sin(t), np.cos(t), 0])
        Q = np.array([[x, y, zt] + s * d for s in (-.04, .04)])
        C = Q @ Tcb[:3, :3].T + Tcb[:3, 3]
        uv = (C[:, :2] / C[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
        cv2.line(img, tuple(map(int, uv[0])), tuple(map(int, uv[1])), col, 2)
        for q in uv:
            cv2.circle(img, tuple(map(int, q)), 9, col, -1)
        cv2.putText(img, {"rl": "RL", "geometrique": "geometrique"}[nom], (int(uv[1][0]) + 12, int(uv[1][1])), 0, .8, col, 2)
    cv2.imwrite(os.path.join(HERE, "prise_photo_reelle.png"), img)


if __name__ == "__main__":
    main()
