r"""Détection d'objets QUELCONQUES sur la table rouge avec la D435 au poignet (projet 3, scene_3d).

Contrairement à detection_planche.py, on ne suppose rien sur les objets (ni couleur, ni forme,
ni dimensions) : tout ce qui dépasse de la table est un objet.

Méthode (une photo D435 depuis la pose perchée, bras immobile) :
  1. profondeur alignée sur la couleur (médiane de 15 images) -> nuage de points ;
  2. pose de la caméra = O_T_EE x T_EE_cam (main-oeil), recalée sur le tag 0 et le plan de la
     table (recalage_d435.py) -> nuage dans le repère robot ;
  3. hauteur de chaque point au-dessus du plan incliné de la table (red_z) ;
  4. CARTE DES HAUTEURS de la table : grille de 5 mm, hauteur max par case ; les cases sans
     aucun point sont « inconnues » (ombres derrière les objets hauts, hors champ) ;
  5. OBJETS : cases à plus de 12 mm de haut, regroupées en amas connexes (chaque point est d'abord
     ramené au pied de sa verticale, pour que les flancs vus en biais tombent dans l'empreinte) ;
     On ignore les éléments FIXES connus de la scène (bague du passe-câbles, dont le trou noir
     donne une profondeur fausse) et une bande au bord de l'image (profondeur fausse sur la
     colonne de droite de la D435 : faux objet de 37 cm vu le 26 et le 27/11) ;
  6. pour chaque amas : empreinte (enveloppe convexe de sa moitié haute : au pied, la profondeur
     bave de 1 à 3 cm), boîte orientée (L x l x h, lacet),
     forme (boîte / cylindre / convexe), couleur moyenne, part de son pourtour dans l'ombre.

Usage (PowerShell, venv activé, à la racine de pfe_mujoco) :
    python scene_3d\objets_d435.py --ip 10.254.79.65
        bras en pose perchée (touche O du jumeau, ou à la main), immobile ; nouvelle photo D435
    python scene_3d\objets_d435.py --hors-ligne perception\captures_planche\02_d435.npz
        rejoue une capture enregistrée (sans robot ni caméra)
    Options : --h-min 0.012 (seuil de hauteur, m), --aire-min 3 (cm²), --sans-recalage

Sorties (scene_3d/) :
    objets_d435.json        liste des objets (repère robot) + infos de calibration
    objets_carte.npz        carte des hauteurs (NaN = inconnu), étiquettes des objets, origine, pas
    objets_d435.png         image D435 annotée (boîtes 3D, numéros) | vue de dessus (carte des hauteurs)
    captures_objets/NN_*    chaque capture gardée (npz + png) pour la rejouer et pour le rapport
"""
import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))           # scene_3d/ : sorties de ce projet
RACINE = os.path.dirname(HERE)
PERCEPTION = os.path.join(RACINE, "perception")              # partagé : calibrations, recalage, capture
sys.path.insert(0, HERE)
sys.path.insert(0, PERCEPTION)
sys.path.insert(0, os.path.join(RACINE, "common"))
sys.path.insert(0, os.path.join(RACINE, "jumeau"))
from twin_scene import HOLE_R, HOLE_XY, RED_PLANE, RED_X, RED_Y, red_z  # noqa: E402

CELL = 0.005          # pas de la grille au sol (m)
H_MAX = 0.65          # au-delà : pas un objet posé (bras, bruit près de la caméra)
MARGE_TABLE = 0.01    # on ignore 1 cm sur les bords de la table
MARGE_TROU = 0.02     # on ignore la bague du passe-câbles + 2 cm (trou noir : profondeur fausse)
BANDE_BORD_PX = (40, 12)   # pixels ignorés au bord de l'image (gauche/droite, haut/bas)
DOSSIER_CAPTURES = os.path.join(HERE, "captures_objets")


# ---------------------------------------------------------------- géométrie de base
def normale_table():
    a, b, _ = RED_PLANE
    n = np.array([-a, -b, 1.0])
    return n / np.linalg.norm(n)


def T_EE_cam():
    with open(os.path.join(PERCEPTION, "d435_pose_hand.json")) as f:
        return np.array(json.load(f)["T_EE_cam"])


def bords_profondeur(prof_m, saut=0.012):
    """Pixels « volants » : au bord d'un objet, la D435 mélange l'avant et l'arrière-plan et donne
    des profondeurs intermédiaires qui gonflent l'empreinte (~1 cm sur le cube). On écarte les
    pixels dont la profondeur diffère de plus de `saut` (m) d'un voisin (3x3)."""
    p = np.where(prof_m > 0, prof_m, np.nan).astype(np.float32)
    pmax = cv2.dilate(np.nan_to_num(p, nan=0.0), np.ones((3, 3), np.uint8))
    pmin = -cv2.dilate(-np.nan_to_num(p, nan=10.0), np.ones((3, 3), np.uint8))
    return (pmax - pmin) > saut


def nuage_base(prof_m, K, T_base_cam, filtrer_bords=True):
    """Profondeur (m, alignée sur la couleur) -> points (N, 3) dans le repère robot + pixels (u, v)."""
    ok = (prof_m > 0.20) & (prof_m < 2.0)
    if filtrer_bords:
        ok &= ~bords_profondeur(prof_m)
        bx, by = BANDE_BORD_PX
        ok[:, :bx] = ok[:, -bx:] = False
        ok[:by, :] = ok[-by:, :] = False
    v, u = np.nonzero(ok)
    z = prof_m[v, u]
    P = np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]
    return P @ T_base_cam[:3, :3].T + T_base_cam[:3, 3], u, v


def rect_robuste(pts, pas=1.0):
    """Rectangle d'aire minimale contenant 99 % des points (moins sensible au bruit que minAreaRect).
    Renvoie centre (2), (grand côté, petit côté), angle du grand côté (deg, 0-180)."""
    pts = np.asarray(pts, float)
    if len(pts) > 3000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 3000, replace=False)]
    best = None
    for a in np.arange(0, 90, pas):
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        pu, pv = pts @ [c, s], pts @ [-s, c]
        u0, u1 = np.percentile(pu, (0.5, 99.5))
        v0, v1 = np.percentile(pv, (0.5, 99.5))
        aire = (u1 - u0) * (v1 - v0)
        if best is None or aire < best[0]:
            best = (aire, a, (u0 + u1) / 2, (v0 + v1) / 2, u1 - u0, v1 - v0)
    _, a, um, vm, lu, lv = best
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    centre = um * np.array([c, s]) + vm * np.array([-s, c])
    if lu < lv:
        return centre, (float(lv), float(lu)), float((a + 90) % 180)
    return centre, (float(lu), float(lv)), float(a)


# ---------------------------------------------------------------- détection
def detecter_objets(prof_m, couleur_bgr, K, T_base_cam, h_min=0.012, aire_min_cm2=3.0):
    P, u, v = nuage_base(prof_m, K, T_base_cam)
    n = normale_table()
    hauteur = (P[:, 2] - red_z(P[:, 0], P[:, 1])) * n[2]           # distance au plan incliné
    x0, x1 = RED_X[0] + MARGE_TABLE, RED_X[1] - MARGE_TABLE
    y0, y1 = RED_Y[0] + MARGE_TABLE, RED_Y[1] - MARGE_TABLE
    sur_table = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (hauteur < H_MAX)
    sur_table &= np.hypot(P[:, 0] - HOLE_XY[0], P[:, 1] - HOLE_XY[1]) > HOLE_R + MARGE_TROU
    P, u, v, hauteur = P[sur_table], u[sur_table], v[sur_table], hauteur[sur_table]
    info = {"points_table": int(len(P))}
    plan = np.abs(hauteur) < 0.006
    if plan.sum() > 500:                     # contrôle de la calibration : la table est-elle à 0 ?
        info["table_ecart_mm"] = round(float(np.median(hauteur[np.abs(hauteur) < 0.02])) * 1000, 1)

    # chaque point ramené au pied de sa verticale (normale de la table)
    sol = P[:, :2] - np.outer(np.maximum(hauteur, 0), n[:2])
    nx, ny = int(np.ceil((x1 - x0) / CELL)), int(np.ceil((y1 - y0) / CELL))
    ix = np.clip(((sol[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((sol[:, 1] - y0) / CELL).astype(int), 0, ny - 1)

    # carte des hauteurs : max par case (au moins 2 points par case, sinon bruit), NaN = inconnu
    compte = np.zeros((ny, nx), np.int32)
    np.add.at(compte, (iy, ix), 1)
    carte = np.full((ny, nx), -np.inf)
    np.maximum.at(carte, (iy, ix), np.maximum(hauteur, 0.0))
    carte[compte < 2] = np.nan
    connu = compte >= 2
    info["cases_connues_pct"] = round(100 * float(connu.mean()), 1)

    # objets : cases hautes, fermeture (trous de profondeur), amas connexes
    haut = np.nan_to_num(carte, nan=0.0) > h_min
    occ = cv2.morphologyEx(haut.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_lab, lab = cv2.connectedComponents(occ)
    lab_pt = lab[iy, ix]
    est_haut = hauteur > h_min
    hsv = cv2.cvtColor(couleur_bgr, cv2.COLOR_BGR2HSV)

    objets, etiquettes = [], np.zeros((ny, nx), np.int16)
    for k in range(1, n_lab):
        aire_cm2 = float(np.count_nonzero(lab == k)) * CELL ** 2 * 1e4
        sel = (lab_pt == k) & est_haut
        if aire_cm2 < aire_min_cm2 or sel.sum() < 40:
            continue
        hk = hauteur[sel]
        h = float(np.percentile(hk, 97))
        # empreinte prise sur la MOITIÉ HAUTE de l'objet : au pied, la profondeur de la D435 « bave »
        # sur 1 à 3 cm (fenêtre de corrélation stéréo, reflet du plafonnier) et gonfle l'empreinte
        # (cube : 6,3 x 5,0 cm avec tous les points, ~4 cm avec la moitié haute). Les points bas
        # servent quand même à regrouper l'objet (étiquettes de la carte).
        moitie = hk > max(h_min, 0.5 * h)
        pts_sol = sol[sel][moitie if moitie.sum() >= 20 else slice(None)].astype(np.float32)
        centre, (L, l), ang = rect_robuste(pts_sol)
        coque = cv2.convexHull(pts_sol)[:, 0, :]
        aire_coque = float(cv2.contourArea(coque))
        (cxc, cyc), r = cv2.minEnclosingCircle(pts_sol)
        remplissage = aire_coque / max(L * l, 1e-9)
        rondeur = aire_coque / max(np.pi * r * r, 1e-9)
        if rondeur > 0.80 and L / max(l, 1e-6) < 1.25:
            forme = "cylindre"
        elif remplissage > 0.85:
            forme = "boite"
        else:
            forme = "convexe"
        # dessus plat ? (boîte, cylindre debout) ou bombé / pointu (bouteille, mug avec anse...)
        dessus_plat = bool(np.percentile(hk, 97) - np.percentile(hk, 75) < max(0.01, 0.15 * h))
        # couleur (pixels assez clairs ; attention : couleurs D435 bleutées au labo)
        px = hsv[v[sel], u[sel]]
        clair = px[:, 2] > 60
        bgr = np.median(couleur_bgr[v[sel][clair], u[sel][clair]], axis=0) if clair.sum() > 10 else np.zeros(3)
        # part du pourtour dans l'ombre (cases inconnues autour de l'objet) -> fiabilité de l'empreinte
        masque = (lab == k).astype(np.uint8)
        anneau = cv2.dilate(masque, np.ones((5, 5), np.uint8)) - masque
        ombre = float((anneau & ~connu).sum()) / max(int(anneau.sum()), 1)
        z_sol = float(red_z(*centre))
        nature = nature_probable(L, l, h, forme)
        hh, ww = prof_m.shape
        bx, by = BANDE_BORD_PX
        coupe = bool(np.any((u[sel] < bx + 8) | (u[sel] > ww - bx - 9) | (v[sel] < by + 8) | (v[sel] > hh - by - 9)))
        etiquettes[lab == k] = len(objets) + 1
        objets.append({
            "id": len(objets) + 1,
            "centre_xyz": [round(float(centre[0]), 4), round(float(centre[1]), 4), round(z_sol + h / 2, 4)],
            "dims_m": [round(L, 4), round(l, 4), round(h, 4)],
            "lacet_deg": round(ang, 1),
            "forme": forme,
            "dessus_plat": dessus_plat,
            "nature_probable": nature,
            "couleur_bgr": [int(c) for c in bgr],
            "empreinte_xy": [[round(float(a), 4), round(float(b), 4)] for a, b in coque],
            "points": int(sel.sum()),
            "aire_cm2": round(aire_cm2, 1),
            "ombre_pct": round(100 * ombre),
            "coupe_par_le_bord": coupe,
            "remplissage": round(remplissage, 2),
            "rondeur": round(rondeur, 2),
        })
    objets.sort(key=lambda o: -o["aire_cm2"])
    nouv = np.zeros_like(etiquettes)
    for i, o in enumerate(objets, 1):
        nouv[etiquettes == o["id"]] = i
        o["id"] = i
    carte_info = {"hauteur": carte, "etiquettes": nouv, "origine_xy": np.array([x0, y0]), "pas": CELL}
    return objets, carte_info, info


def nature_probable(L, l, h, forme):
    """Juste une étiquette pour lire les résultats (le jumeau n'en a pas besoin)."""
    if abs(L - 0.04) < 0.012 and abs(l - 0.04) < 0.012 and abs(h - 0.04) < 0.012:
        return "cube ?"
    if L > 0.40 and (abs(l - 0.03) < 0.015 or abs(l - 0.10) < 0.02):
        return "planche ?"
    return "inconnu"


# ---------------------------------------------------------------- dessins
def coins_boite(o):
    """8 coins de la boîte orientée de l'objet (repère robot), posée sur la table inclinée."""
    n = normale_table()
    cx, cy = o["centre_xyz"][:2]
    L, l, h = o["dims_m"]
    a = np.radians(o["lacet_deg"])
    ax, ay = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    coins = []
    for z in (0.0, h):
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            xy = np.array([cx, cy]) + sx * ax * L / 2 + sy * ay * l / 2
            coins.append(np.r_[xy, red_z(*xy)] + z * n)
    return np.array(coins)


COULEURS = [(0, 220, 255), (255, 0, 255), (0, 255, 0), (255, 160, 0), (0, 120, 255),
            (255, 255, 0), (180, 0, 255), (0, 255, 160)]


def annoter(couleur, objets, K, T_base_cam):
    out = couleur.copy()
    Tcb = np.linalg.inv(T_base_cam)
    for o in objets:
        col = COULEURS[(o["id"] - 1) % len(COULEURS)]
        C = coins_boite(o) @ Tcb[:3, :3].T + Tcb[:3, 3]
        if np.any(C[:, 2] < 0.05):
            continue
        uv = np.c_[K[0, 0] * C[:, 0] / C[:, 2] + K[0, 2], K[1, 1] * C[:, 1] / C[:, 2] + K[1, 2]].astype(int)
        for i in range(4):
            for a, b in ((i, (i + 1) % 4), (i + 4, (i + 1) % 4 + 4), (i, i + 4)):
                cv2.line(out, tuple(uv[a]), tuple(uv[b]), col, 2)
        haut = uv[4:].mean(axis=0).astype(int)
        cv2.putText(out, str(o["id"]), tuple(haut), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
        cv2.putText(out, str(o["id"]), tuple(haut), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 2)
    y = 30
    for o in objets:
        col = COULEURS[(o["id"] - 1) % len(COULEURS)]
        L, l, h = (100 * d for d in o["dims_m"])
        txt = (f"{o['id']}: {o['forme']} {L:.1f}x{l:.1f}x{h:.1f} cm  x={o['centre_xyz'][0]:.3f} "
               f"y={o['centre_xyz'][1]:.3f}  lacet {o['lacet_deg']:.0f}  ombre {o['ombre_pct']}%"
               + ("  (coupe par le bord)" if o["coupe_par_le_bord"] else ""))
        cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        y += 26
    return out


def vue_dessus(carte_info, objets, hauteur_px=720):
    """Carte des hauteurs vue de dessus, orientée comme sur la photo : x robot vers le haut."""
    H = carte_info["hauteur"]
    hm = np.nan_to_num(H, nan=0.0)
    norm = np.clip(hm / max(0.10, float(np.nanmax(hm)) if np.isfinite(np.nanmax(hm)) else 0.1), 0, 1)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    img[np.isnan(H)] = (90, 90, 90)
    for o in objets:
        col = COULEURS[(o["id"] - 1) % len(COULEURS)]
        m = (carte_info["etiquettes"] == o["id"]).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 1)
    # lignes = y, colonnes = x  ->  rotation pour avoir x vers le haut, y vers la gauche
    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    img = cv2.flip(img, 1)
    img = cv2.rotate(img, cv2.ROTATE_180)
    ech = hauteur_px / img.shape[0]
    img = cv2.resize(img, None, fx=ech, fy=ech, interpolation=cv2.INTER_NEAREST)
    x0, y0 = carte_info["origine_xy"]
    nyc, nxc = H.shape
    for o in objets:
        cx, cy = o["centre_xyz"][:2]
        col_px = (nyc - 1 - (cy - y0) / CELL) * ech
        lig_px = (nxc - 1 - (cx - x0) / CELL) * ech
        col = COULEURS[(o["id"] - 1) % len(COULEURS)]
        cv2.putText(img, str(o["id"]), (int(col_px), int(lig_px)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 4)
        cv2.putText(img, str(o["id"]), (int(col_px), int(lig_px)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    cv2.putText(img, "vue de dessus (gris = inconnu)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(img, "x robot ^   y robot <", (8, hauteur_px - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="IP de l'Ubuntu (serveur_robot.py) pour lire O_T_EE et prendre une photo")
    ap.add_argument("--hors-ligne", help="capture D435 enregistrée (.npz) à rejouer")
    ap.add_argument("--h-min", type=float, default=0.012, help="hauteur min d'un objet (m)")
    ap.add_argument("--aire-min", type=float, default=3.0, help="empreinte min d'un objet (cm²)")
    ap.add_argument("--sans-recalage", action="store_true", help="ne pas recaler la D435 sur le tag et la table")
    ap.add_argument("--sans-fenetre", action="store_true", help="ne pas afficher le résultat")
    args = ap.parse_args()

    if args.hors_ligne:
        z = np.load(args.hors_ligne)
        prof_m, couleur, K, T_base_EE = z["prof_m"], z["couleur"], z["K"], z["T_base_EE"]
        source = args.hors_ligne
    elif args.ip:
        from detection_planche import capturer_d435
        print("[d435] capture (ne pas toucher le bras)...")
        prof_m, couleur, K, T_base_EE = capturer_d435(args.ip)
        source = "direct"
    else:
        raise SystemExit("[ERREUR] donner --ip (photo en direct) ou --hors-ligne fichier.npz")

    T_bc = T_base_EE @ T_EE_cam()
    info_rc = {"ok": False, "raison": "désactivé"}
    if not args.sans_recalage:
        import recalage_d435 as rc
        T_bc, info_rc = rc.recaler(prof_m, couleur, K, T_bc)
    print(f"[d435] recalage tag + table : {info_rc}")
    if T_bc[2, 2] > -0.5:
        print("[attention] la D435 ne regarde pas vers la table (pince à orienter vers le bas)")

    t0 = time.time()
    objets, carte_info, info = detecter_objets(prof_m, couleur, K, T_bc, args.h_min, args.aire_min)
    info["duree_s"] = round(time.time() - t0, 2)
    print(f"[objets] {len(objets)} objet(s) en {info['duree_s']} s ; table vue à {info.get('table_ecart_mm')} mm "
          f"du plan ; {info['cases_connues_pct']} % de la table vue")
    for o in objets:
        L, l, h = (100 * d for d in o["dims_m"])
        print(f"  {o['id']}: {o['forme']:8s} {L:5.1f} x {l:5.1f} x {h:5.1f} cm  centre ({o['centre_xyz'][0]:.3f} ; "
              f"{o['centre_xyz'][1]:.3f}) m  lacet {o['lacet_deg']:5.1f}°  ombre {o['ombre_pct']:3d} %  "
              f"[{o['nature_probable']}]" + ("  COUPÉ PAR LE BORD DE L'IMAGE" if o["coupe_par_le_bord"] else ""))

    img = np.hstack([annoter(couleur, objets, K, T_bc), vue_dessus(carte_info, objets, couleur.shape[0])])
    sortie = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source,
              "camera_z_m": round(float(T_bc[2, 3]), 3), "recalage": info_rc, "info": info,
              "parametres": {"h_min_m": args.h_min, "aire_min_cm2": args.aire_min, "pas_m": CELL},
              "objets": objets}
    with open(os.path.join(HERE, "objets_d435.json"), "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=1, ensure_ascii=False, default=float)
    np.savez_compressed(os.path.join(HERE, "objets_carte.npz"), **carte_info)
    cv2.imwrite(os.path.join(HERE, "objets_d435.png"), img)
    print("-> scene_3d/objets_d435.json, objets_carte.npz, objets_d435.png")

    if not args.hors_ligne:                         # garder chaque capture (rapport, rejeu)
        os.makedirs(DOSSIER_CAPTURES, exist_ok=True)
        num = len([f for f in os.listdir(DOSSIER_CAPTURES) if f.endswith("_d435.npz")]) + 1
        shutil.copy(os.path.join(PERCEPTION, "d435_capture.npz"), os.path.join(DOSSIER_CAPTURES, f"{num:02d}_d435.npz"))
        cv2.imwrite(os.path.join(DOSSIER_CAPTURES, f"{num:02d}_objets.png"), img)
        shutil.copy(os.path.join(HERE, "objets_d435.json"), os.path.join(DOSSIER_CAPTURES, f"{num:02d}_objets.json"))
        print(f"-> capture n°{num} gardée dans scene_3d/captures_objets/")

    if not args.sans_fenetre:
        vue = cv2.resize(img, None, fx=0.6, fy=0.6)
        cv2.imshow("Objets D435 (une touche pour fermer)", vue)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
