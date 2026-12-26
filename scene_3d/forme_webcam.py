"""PARTIE 7 — Mieux deviner la forme d'un objet inconnu avec DEUX caméras : D435 (profondeur, vue de haut) + webcam (fixe, de côté).

La D435 mesure des distances, mais d'un seul côté. Quand elle ne voit pas le sommet d'un objet (planche debout), sa face arrière est
inconnue et objets_d435.py suppose 8 cm d'épaisseur. La webcam, elle, voit le CONTOUR de l'objet depuis un autre endroit.

Principe : on tailla un bloc (« sculpture »).
  1. on remplit de petits cubes (5 x 5 x 10 mm) tout ce que l'objet POURRAIT occuper, jusqu'à 20 cm derrière la face vue ;
  2. on enlève ceux que la D435 voit vides (elle voit quelque chose derrière eux) ;
  3. on enlève ceux qui tombent, dans l'image webcam, sur un pixel où l'on voit CLAIREMENT la table rouge ;
  4. la face vue par la D435 donne la direction et la largeur ; derrière, on garde l'épaisseur la plus grande compatible avec les
     deux images.
On n'enlève que ce qui est sûr : fond, bras, reflet ou autre objet devant = on garde. Les deux caméras sont
d'abord recalées l'une sur l'autre grâce aux objets bien vus (cube...), puis une marge de 6 pixels (environ 5 mm) couvre ce qui reste.

Quand on ne fait PAS confiance à la webcam (la boîte de la D435 est gardée) :
  - objet de la couleur de la table : ses points, vus par la D435, tombent sur de la « table » dans la webcam ;
  - la D435 ne voit qu'un petit bout de l'objet, au bord de sa photo ;
  - rien ne limite la forme derrière l'objet (webcam et D435 regardent dans la même direction, ou bras devant).

    python scene_3d\\jumeau_3d.py --hors-ligne perception\\captures_planche\\03_d435.npz --sans-scan --webcam
    python scene_3d\\eval_forme.py --reel        (mesures)
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "common"), os.path.join(os.path.dirname(HERE), "perception")):
    if p not in sys.path:
        sys.path.insert(0, p)
import objets_d435 as od  # noqa: E402
from twin_scene import HOLE_R, HOLE_XY, RED_X, RED_Y, T_BASE_TAG0, red_z  # noqa: E402

PAS, PAS_H = 0.005, 0.01   # taille des petits cubes (m)
DERRIERE = 0.20            # jusqu'où l'objet pourrait s'étendre derrière la face vue (m)
MARGE_PX = 6               # pixels de table non utilisés autour de l'objet, environ 5 mm (écart restant entre les deux caméras)
H_MAX = 0.65
H_VU_MIN = 0.25            # objet coupé par le bord de la photo D435 : il faut en voir au moins 25 cm pour se fier à sa face (m)
EPAIS_MIN = 0.04           # jamais moins de 4 cm d'épaisseur quand le sommet est caché (m)


def projeter(P, K, T):
    """Points (N, 3) du repère robot -> pixels (u, v) et profondeur dans la caméra."""
    q = (P - T[:3, 3]) @ T[:3, :3]
    z = np.where(q[:, 2] > 0.05, q[:, 2], np.nan)
    return K[0, 0] * q[:, 0] / z + K[0, 2], K[1, 1] * q[:, 1] / z + K[1, 2], z


def masque_table_sure(img, Kw, T_bw):
    """Pixels de la webcam où l'on voit à coup sûr la table rouge (255), sans connaître la couleur des objets.
    La couleur de la table change d'un bout à l'autre (fenêtre, plafonnier) : on ajuste une surface lisse sur sa teinte, sans
    tenir compte de la luminosité, pour qu'une ombre reste de la table."""
    H, W = img.shape[:2]
    zone = np.zeros((H, W), np.uint8)
    cs = [(RED_X[0] + .01, RED_Y[0] + .01), (RED_X[1] - .01, RED_Y[0] + .01), (RED_X[1] - .01, RED_Y[1] - .01), (RED_X[0] + .01, RED_Y[1] - .01)]
    bord = np.array([[a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])] for a, b in zip(cs, cs[1:] + cs[:1])
                     for t in np.linspace(0, 1, 40, endpoint=False)])
    u, v, z = projeter(np.c_[bord, red_z(bord[:, 0], bord[:, 1])], Kw, T_bw)
    ok = np.isfinite(z)
    cv2.fillPoly(zone, [np.int32(np.c_[np.clip(u[ok], -3000, 4000), np.clip(v[ok], -3000, 4000)])], 255)
    for c, r in ((HOLE_XY, HOLE_R + .02), (T_BASE_TAG0[:2, 3], .085)):             # passe-câbles et feuille du tag : pas de la table
        a = np.linspace(0, 2 * np.pi, 40)
        q = np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]
        u, v, _ = projeter(np.c_[q, red_z(q[:, 0], q[:, 1])], Kw, T_bw)
        cv2.fillPoly(zone, [np.int32(np.c_[u, v])], 0)
    flou = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32) + 4
    lum = flou.sum(2)
    chroma = np.dstack([np.log(flou[:, :, 2] / flou[:, :, 1]), np.log(flou[:, :, 1] / flou[:, :, 0])])   # rouge/vert, vert/bleu
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    pris = zone[::4, ::4] > 0
    C, x, y, lu = chroma[::4, ::4][pris], xx[pris] / W - .5, yy[pris] / H - .5, lum[::4, ::4][pris]
    base = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)          # noqa: E731
    med = np.median(C, axis=0)
    garde = (np.abs(C - med) < .35).all(1) & (lu > 60)
    if garde.sum() < 500:
        return np.zeros((H, W), np.uint8)
    for _ in range(6):
        X = base(x[garde], y[garde])
        coef = np.linalg.lstsq(X, C[garde], rcond=None)[0]
        r = C - base(x, y) @ coef
        s = np.maximum(1.4826 * np.median(np.abs(r[garde]), axis=0), .012)
        garde = (np.abs(r) < 3 * s).all(1) & (lu > 60)
    Y, Xg = np.mgrid[0:H, 0:W].astype(np.float32)
    dif = chroma - base(Xg / W - .5, Y / H - .5) @ coef
    B = base(x[garde], y[garde])
    lum_t = np.maximum(base(Xg / W - .5, Y / H - .5) @ np.linalg.lstsq(B, lu[garde], rcond=None)[0], 80)
    net = (np.abs(dif) < 3.5 * s).all(2)
    # ombre portée : plus sombre et un peu PLUS rouge que la table (mesuré au labo : +0,12 à +0,17)
    ombre = (dif[:, :, 0] > -2 * s[0]) & (dif[:, :, 0] < .30) & (np.abs(dif[:, :, 1]) < .30) & (lum < .95 * lum_t) & (lum > .35 * lum_t)
    m = ((net | ombre) & (lum > 60) & (zone > 0)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def recaler_webcam(objets, table, Kw, T_bw):
    """Petit décalage à plat entre les deux caméras (environ 1 cm sur les photos du 26/11). On cherche la translation qui pose le mieux
    les objets BIEN vus par la D435 (sommet visible, entiers dans l'image) sur leur silhouette dans la webcam.
    Renvoie (pose corrigée, décalage en mm ou None)."""
    bons = [o for o in objets if not o.get("sommet_cache") and not o.get("coupe_par_le_bord") and o["dims_m"][2] > .02
            and o["forme"] in ("boite", "cylindre") and o["dessus_plat"]]        # formes simples : le cube suffit
    pas = np.arange(-.015, .0151, .0025)
    score, n = np.zeros((len(pas), len(pas))), 0
    for o in bons:
        q = np.array(o["empreinte_xy"], float)
        P = np.r_[np.c_[q, red_z(q[:, 0], q[:, 1])], np.c_[q, red_z(q[:, 0], q[:, 1]) + o["dims_m"][2]]]
        u, v, _ = projeter(P, Kw, T_bw)
        if not np.isfinite(u).all() or u.min() < 40 or v.min() < 40 or u.max() > table.shape[1] - 40 or v.max() > table.shape[0] - 40:
            continue
        x0, x1, y0, y1 = int(u.min()) - 40, int(u.max()) + 40, int(v.min()) - 40, int(v.max()) + 40
        objet = table[y0:y1, x0:x1] == 0
        S = np.zeros_like(score)
        for a, dx in enumerate(pas):
            for b, dy in enumerate(pas):
                u, v, _ = projeter(P + [dx, dy, 0], Kw, T_bw)
                sil = np.zeros(objet.shape, np.uint8)
                cv2.fillConvexPoly(sil, cv2.convexHull(np.int32(np.c_[u - x0, v - y0])), 1)
                S[a, b] = np.count_nonzero(objet & (sil > 0)) / max(np.count_nonzero(objet | (sil > 0)), 1)
        if S.max() > .6:                                    # silhouette isolée et bien découpée
            score, n = score + S, n + 1
    c = len(pas) // 2
    if not n or score.max() / n - score[c, c] / n < .10:    # gain au labo avec le cube : +0,18
        return T_bw, None
    a, b = np.unravel_index(np.argmax(score), score.shape)
    T = T_bw.copy()
    T[:2, 3] -= [pas[a], pas[b]]
    return T, [round(1000 * float(pas[a]), 1), round(1000 * float(pas[b]), 1)]


def sculpter(o, autres, prof_m, K, T_bc, table, Kw, T_bw):
    """Volume que l'objet o peut occuper d'après les deux caméras. Renvoie un dictionnaire (raison si la webcam n'aide pas)."""
    n, cam = od.normale_table(), T_bc[:2, 3]
    P, _, _ = od.nuage_base(prof_m, K, T_bc, filtrer_bords=False)
    h = (P[:, 2] - red_z(P[:, 0], P[:, 1])) * n[2]
    sol = P[:, :2] - np.outer(np.maximum(h, 0), n[:2])
    vus = od.dans_boite(sol, o, .01) & (h > .015) & (h < H_MAX)
    if vus.sum() < 40:
        return {"raison": "trop peu de points D435"}
    P, sol, h = P[vus], sol[vus], h[vus]
    if o.get("coupe_par_le_bord") and np.percentile(h, 99) < H_VU_MIN:
        return {"raison": "la D435 n'en voit qu'un petit bout"}
    sur = cv2.erode(table, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGE_PX + 1,) * 2))
    Hw, Ww = table.shape

    def sur_table(Q):
        u, v, _ = projeter(Q, Kw, T_bw)
        dedans = np.isfinite(u) & (u >= 0) & (u < Ww - 1) & (v >= 0) & (v < Hw - 1)
        r = np.zeros(len(Q), bool)
        r[dedans] = sur[v[dedans].astype(int), u[dedans].astype(int)] > 0
        return r, dedans
    t, dedans = sur_table(P)
    if dedans.mean() < .3:
        return {"raison": "objet hors de l'image webcam"}
    if t[dedans].mean() > .05:
        return {"raison": "objet confondu avec la table dans la webcam"}
    # région possible : l'empreinte vue + 2 cm, prolongée de DERRIERE du côté opposé à la D435
    coins = cv2.boxPoints(cv2.minAreaRect(sol.astype(np.float32)))
    dirs = coins - cam
    loin = coins + DERRIERE * dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    region = cv2.convexHull(np.r_[coins, loin].astype(np.float32))[:, 0]
    mn, mx = region.min(0) - .03, region.max(0) + .03
    gx, gy = np.arange(mn[0], mx[0], PAS), np.arange(mn[1], mx[1], PAS)
    XY = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    d = np.array([cv2.pointPolygonTest(region, (float(a), float(b)), True) for a, b in XY])
    ok = (d > -.02) & (XY[:, 0] > RED_X[0]) & (XY[:, 0] < RED_X[1]) & (XY[:, 1] > RED_Y[0]) & (XY[:, 1] < RED_Y[1])
    for a in autres:
        ok &= ~od.dans_boite(XY, a, 0.)
    XY, d = XY[ok], d[ok]
    hs = np.arange(PAS_H / 2, H_MAX, PAS_H)
    pied = np.c_[XY, red_z(XY[:, 0], XY[:, 1])]
    V = (pied[:, None] + hs[None, :, None] * n).reshape(-1, 3)
    # D435 : vide si elle voit plus loin que le petit cube, dans tout le voisinage (0 = pas de mesure = on ne sait pas)
    proche = cv2.erode(prof_m.astype(np.float32), np.ones((5, 5), np.uint8))
    u, v, z = projeter(V, K, T_bc)
    dd = np.isfinite(u) & (u >= 2) & (u < prof_m.shape[1] - 3) & (v >= 2) & (v < prof_m.shape[0] - 3)
    vide = np.zeros(len(V), bool)
    vide[dd] = proche[v[dd].astype(int), u[dd].astype(int)] > z[dd] + .012
    t, dans_w = sur_table(V)
    plein = ~(vide | t)
    # ce que la D435 a vu est toujours gardé
    cle = {(int(round(a / PAS)), int(round(b / PAS))): i for i, (a, b) in enumerate(XY)}
    vus_col = np.full(len(XY), 0.)
    for (a, b), hh in zip(np.round(sol / PAS).astype(int), h):
        i = cle.get((a, b))
        if i is not None:
            vus_col[i] = max(vus_col[i], hh)
    plein = plein.reshape(len(XY), len(hs))
    # hauteur de chaque colonne : ce qui tient depuis la table (un trou au pied de moins de 2 cm est toléré)
    bas = plein.copy()
    bas[:, :2] |= plein[:, 2:3]
    haut_col = np.where(bas.all(1), len(hs), np.argmin(bas, axis=1)) * PAS_H
    haut_col = np.where(haut_col > .025, haut_col, 0)
    haut_col = np.maximum(haut_col, vus_col)
    # la face vue donne la direction et la largeur ; derrière elle, on prend l'épaisseur la plus grande compatible avec les DEUX images
    c, (L, l), ang = od.rect_robuste(sol)
    a = np.radians(ang)
    e1, e2 = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    if (c - cam) @ e2 < 0:
        e2 = -e2                                             # e2 : du côté caché
    s1, s2 = (XY - c) @ e1, (XY - c) @ e2
    h_vu = float(np.percentile(h, 99))
    pris = haut_col > max(.02, .5 * h_vu)                    # une partie cachée est supposée monter au moins à mi-hauteur
    bande = np.abs(s1) <= max(L / 2, PAS)
    fin = l / 2
    for t in np.arange(l / 2, DERRIERE, PAS):
        m = bande & (s2 >= t) & (s2 < t + PAS)
        if m.sum() < max(1, .5 * L / PAS) or pris[m].mean() < .7:
            break
        fin = t + PAS
    fin = max(fin, EPAIS_MIN - l / 2)
    return {"centre": c + e2 * (fin - l / 2) / 2, "dims": (L, fin + l / 2), "ang": ang, "au_bout": fin > DERRIERE - .03}


def affiner_objets(objets, prof_m, K, T_bc, img_w, Kw, T_bw, tous=False):
    """Remplace l'épaisseur supposée des objets au sommet caché par celle que laissent les deux caméras.
    tous=True : essaie aussi les objets dont le sommet est bien vu (pour comparer). Renvoie une ligne d'explication par objet."""
    table = masque_table_sure(img_w, Kw, T_bw)
    T_bw, dec = recaler_webcam(objets, table, Kw, T_bw)
    dit = [f"webcam recalée de {dec} mm (x, y) sur les objets bien vus"] if dec else []
    for o in objets:
        if not (o.get("sommet_cache") or tous):
            continue
        r = sculpter(o, [a for a in objets if a is not o], prof_m, K, T_bc, table, Kw, T_bw)
        if "raison" not in r and r["au_bout"]:
            r = {"raison": "rien ne limite la forme derrière l'objet"}
        if "raison" in r:
            o["webcam"] = r["raison"]
            dit.append(f"objet {o['id']} : forme D435 gardée ({r['raison']})")
            continue
        (cx, cy), (L, l), ang = r["centre"], r["dims"], r["ang"]
        if L < l:
            L, l, ang = l, L, ang + 90
        avant = [round(100 * float(x), 1) for x in o["dims_m"]]
        L, l, hh = float(L), float(l), o["dims_m"][2]
        o.update(dims_m=[round(L, 4), round(l, 4), hh], lacet_deg=round(float(ang) % 180, 1), forme="boite", webcam="ok", dims_d435_m=o["dims_m"],
                 centre_xyz=[round(float(cx), 4), round(float(cy), 4), round(float(red_z(cx, cy)) + hh / 2, 4)])
        dit.append(f"objet {o['id']} : {avant[0]} x {avant[1]} cm avec la D435 seule -> {100 * L:.1f} x {100 * l:.1f} cm avec la webcam")
    return dit


def pose_webcam_du(date):
    """Pose de la webcam valable à une date ("AAAAMMJJ_HHMM") : le dernier recalage fait avant (perception/archives_calib).
    La webcam bouge un peu d'un jour à l'autre, une vieille photo doit donc garder la calibration de son jour."""
    per = os.path.join(os.path.dirname(HERE), "perception")
    poses = []
    for f in glob.glob(os.path.join(per, "archives_calib", "*_webcam_pose_base.json")) + [os.path.join(per, "webcam_pose_base.json")]:
        with open(f, encoding="utf-8") as fp:
            d = json.load(fp)
        poses.append((d.get("date") or "", np.array(d["T_base_cam"])))
    avant = [p for p in poses if p[0] and p[0] <= date]
    return max(avant or poses, key=lambda p: p[0])


def photo_webcam(fichier=None):
    """(image corrigée, K, pose) : photo enregistrée si `fichier` est donné, sinon une image prise maintenant."""
    from detection import Webcam, ouvrir_webcam
    cam = Webcam()
    if fichier:
        img = cv2.imread(fichier)
        if img is None:
            raise SystemExit(f"[ERREUR] image webcam introuvable : {fichier}")
        jour, cam.T_bc = pose_webcam_du(time.strftime("%Y%m%d_%H%M", time.localtime(os.path.getmtime(fichier))))
        print(f"webcam : {os.path.basename(fichier)}, calibration du {jour}")
    else:
        cap = ouvrir_webcam()
        for _ in range(15):                                  # la luminosité automatique se stabilise
            ok, img = cap.read()
        cap.release()
        if not ok:
            raise SystemExit("[ERREUR] la webcam ne renvoie pas d'image")
    return cam.corriger(img), cam.Ki, cam.T_bc
