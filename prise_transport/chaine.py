"""PARTIE 6 — Prendre un objet inconnu au milieu d'autres objets, puis le déplacer en les évitant.

    photo D435 -> objets détectés -> jumeau 3D
      1. RL de prise       : où et comment saisir l'objet (prise_rl/prise_rl.pt), 8 propositions
      2. RL de transport   : comment y aller, porter l'objet et revenir (scene_3d_rl/rl_objet.pt), en évitant les autres
      3. jumeau            : essaie chaque proposition avec plusieurs frottements et masses, garde la meilleure
    -> étapes au format du serveur du robot (trajectoire continue de la partie 1)

Vraie photo, sans robot :
    python prise_transport/chaine.py --hors-ligne scene_3d/scans/2026-11-27_18-01-12/vue_00.npz --cible 0.55 0.18 --viewer
Mesures sur des scènes simulées : prise_transport/evaluer.py
"""
import argparse
import json
import os
import sys
import time

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("avec_obstacle/common", "scene_3d", "jumeau", "perception", "common", "scene_3d_rl", "prise_rl"):
    sys.path.insert(0, os.path.join(HERE, "..", *d.split("/")))
import carte_reelle as cr  # noqa: E402
import prise_jumeau3d as pj  # noqa: E402
import jumeau_3d as j3  # noqa: E402
from env_libre import P  # noqa: E402
from env_prise import carte_locale, ouverture, z_prise  # noqa: E402
from eval_bras import OBS_Q  # noqa: E402
from planif_expert import HOME_Q, vers_json  # noqa: E402
from politique_libre import PolitiqueLibre  # noqa: E402
from politique_prise import ANGLES, PolitiquePrise, prise_centre  # noqa: E402
from trajectoire import rendre_continu  # noqa: E402
from twin_scene import HOLE_R, HOLE_XY, RED_X, RED_Y, red_z  # noqa: E402

HAUT = 0.08              # m : survol au-dessus de la prise et de la dépose
LARGE = 15               # pixels : largeur minimale d'un vrai obstacle dans l'image
MARGE = 0.01             # m : marge autour des obstacles, en plus des 2 cm du RL de transport
TOUR_MAX = 250.0         # degrés de poignet au total (câble de la D435)
POSTURES = [np.zeros(7)] + [np.random.default_rng(k).uniform(-.6, .6, 7) * [1, .5, 1, .5, 1, .5, 0] for k in range(4)]


# ------------------------------------------------------------------------------- de la photo au jumeau
def completer(z, T_bc, objets, num):
    """Corrige les objets détectés avant de construire le jumeau.
    - objet à prendre : empreinte et relief remesurés sur ses propres points -> « colonnes » (cases de 5 mm), au lieu d'une
      boîte pleine qui gêne les doigts dès que l'objet est irrégulier ;
    - obstacles : tout ce qui dépasse de 2 cm ailleurs, voir obstacles()."""
    n, cam, out = j3.od.normale_table(), T_bc[:2, 3], []
    Pn, _, _ = j3.od.nuage_base(z["prof_m"], z["K"], T_bc)
    h = Pn[:, 2] - red_z(Pn[:, 0], Pn[:, 1])
    for o in objets:
        o = {**o, "centre_xyz": list(o["centre_xyz"]), "dims_m": list(o["dims_m"])}
        a, c = np.radians(o["lacet_deg"]), np.array(o["centre_xyz"][:2])
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        if o["id"] != num:
            continue
        if not o.get("pose_scan"):
            sol = Pn[:, :2] - np.outer(np.maximum(h, 0), n[:2]) - c
            pu, pv = sol @ u, sol @ v
            dans = (np.abs(pu) < o["dims_m"][0] / 2 + .02) & (np.abs(pv) < o["dims_m"][1] / 2 + .02) & (h > max(.010, .2 * o["dims_m"][2]))
            if dans.sum() > 60:
                pu, pv, hh = pu[dans], pv[dans], h[dans]
                (u0, u1), (v0, v1) = np.percentile(pu, [.5, 99.5]), np.percentile(pv, [.5, 99.5])
                nu, nv = max(2, round((u1 - u0) / .005)), max(2, round((v1 - v0) / .005))
                iu, iv = np.floor((pu - u0) / (u1 - u0) * nu).astype(int), np.floor((pv - v0) / (v1 - v0) * nv).astype(int)
                ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
                H = np.zeros((nu, nv))
                np.maximum.at(H, (iu[ok], iv[ok]), hh[ok])
                H = np.where(H > 0, H, cv2.morphologyEx(H, cv2.MORPH_CLOSE, np.ones((3, 3))))      # petits trous de mesure
                c = c + u * (u0 + u1) / 2 + v * (v0 + v1) / 2
                o["dims_m"] = [float(u1 - u0), float(v1 - v0), o["dims_m"][2]]
                o["colonnes"] = np.minimum(H, o["dims_m"][2] + .004)
        o["centre_xyz"] = [float(c[0]), float(c[1]), float(red_z(*c) + o["dims_m"][2] / 2)]
        out.append(o)
    # pour les obstacles, tous les points : le filtre des bords enlève justement les faces verticales
    Pn, px, py = j3.od.nuage_base(z["prof_m"], z["K"], T_bc, filtrer_bords=False)
    (H, W), (bx, by) = z["prof_m"].shape, cr.BANDE_BORD_PX
    k = (px >= bx) & (px < W - bx) & (py >= by) & (py < H - by)
    Pn, px, py = Pn[k], px[k], py[k]
    return out + obstacles(Pn, Pn[:, 2] - red_z(Pn[:, 0], Pn[:, 1]), n, cam, out[0], T_bc[2, 3], px, py, (H, W))


def obstacles(Pn, h, n, cam, cible, z_cam, px, py, taille):
    """Boîtes autour de tout ce qui dépasse de la table, sauf l'objet à prendre. On ne passe pas par detecter_objets() : une
    planche debout, vue de haut par sa seule face, a une empreinte trop fine et il la jette (26/12 : 13 chocs sur 120 scènes).
    La face cachée est inconnue : au moins 4 cm d'épaisseur (8 si on ne voit pas le sommet), ajoutés du côté opposé à la caméra.
    Sur une vraie photo, le contour d'un objet laisse une traînée de faux points, large de quelques pixels : un amas
    petit ET large de moins de LARGE pixels est ignoré (3 cm vus à 80 cm font 34 pixels)."""
    sol = Pn[:, :2] - np.outer(np.maximum(h, 0), n[:2])
    a, d = np.radians(cible["lacet_deg"]), sol - np.array(cible["centre_xyz"][:2])
    soi = (np.abs(d @ [np.cos(a), np.sin(a)]) < cible["dims_m"][0] / 2 + .015) & (np.abs(d @ [-np.sin(a), np.cos(a)]) < cible["dims_m"][1] / 2 + .015)
    x0, x1, y0, y1 = RED_X[0] + .01, RED_X[1] - .01, RED_Y[0] + .01, RED_Y[1] - .01
    ok = (h > .02) & (h < .9) & ~soi & (sol[:, 0] > x0) & (sol[:, 0] < x1) & (sol[:, 1] > y0) & (sol[:, 1] < y1)
    ok &= np.hypot(Pn[:, 0] - HOLE_XY[0], Pn[:, 1] - HOLE_XY[1]) > HOLE_R + .02
    sol, h, px, py, out = sol[ok], h[ok], px[ok], py[ok], []
    if not len(h):
        return out
    ij = np.floor((sol - [x0, y0]) / .01).astype(int)
    G = np.zeros(ij.max(0) + 1, np.int32)
    np.add.at(G, (ij[:, 0], ij[:, 1]), 1)
    nb, lab = cv2.connectedComponents((G >= 4).astype(np.uint8), connectivity=8)
    de = lab[ij[:, 0], ij[:, 1]]
    for k in range(1, nb):
        m = de == k
        if m.sum() < 60:                                    # points isolés
            continue
        im = np.zeros(taille, np.uint8)
        im[py[m], px[m]] = 1
        im = cv2.morphologyEx(cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((LARGE, LARGE)))
        if m.sum() < 600 and not im.any():                  # traînée de contour (365 et 133 points, 14 et 11 pixels au labo)
            continue
        (cx, cy), (L, l), ang = cv2.minAreaRect(sol[m].astype(np.float32))
        c, dims, a = np.array([cx, cy]), [float(L), float(l)], np.radians(ang)
        haut = float(np.percentile(h[m], 99))
        cache = z_cam - (red_z(*c) + haut) < cr.MIN_Z       # sommet trop près de la caméra : ni la hauteur ni la profondeur
        mini = .08 if cache else .04                        # ne sont connues
        for i, axe in enumerate((np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]))):
            if dims[i] < mini:
                c, dims[i] = c + axe * np.sign((c - cam) @ axe) * (mini - dims[i]) / 2, mini
        if dims[0] < dims[1]:
            dims, ang = dims[::-1], ang + 90
        out.append({"id": 100 + k, "centre_xyz": [float(c[0]), float(c[1]), float(red_z(*c) + haut / 2)], "dims_m": [*dims, haut],
                    "lacet_deg": float(ang), "forme": "boite", "couleur_bgr": [60, 140, 220], "sommet_cache": bool(cache)})
    return out


def rectangles(H, pas=.006):
    """Découpe la carte de relief en rectangles de même hauteur (à 6 mm près) : [(i0, i1, j0, j1, hauteur)]."""
    N, libre, R = np.round(H / pas).astype(int), H > 0, []
    while libre.any():
        i, j = np.argwhere(libre)[0]
        nv, j1 = N[i, j], j + 1
        while j1 < H.shape[1] and libre[i, j1] and abs(N[i, j1] - nv) <= 1:
            j1 += 1
        i1 = i + 1
        while i1 < H.shape[0] and libre[i1, j:j1].all() and (np.abs(N[i1, j:j1] - nv) <= 1).all():
            i1 += 1
        libre[i:i1, j:j1] = False
        R.append((i, i1, j, j1, float(H[i:i1, j:j1].mean())))
    return R


class BrasVu(pj.BrasJumeau3D):
    """Jumeau de prise_jumeau3d.py, mais l'objet à prendre (sans scan) est fait de colonnes mesurées sur la photo."""

    def __init__(self, objets, scans, T_bc, K, wh, num, frottement=.6, masse=.3):
        o = next(x for x in objets if x["id"] == num)
        vrai = j3.construire_scene

        def avec_colonnes(*a):
            s, infos = vrai(*a)
            if "colonnes" in o:
                b, H, (L, l, hh) = s.body(f"objet{num}"), o["colonnes"], o["dims_m"]
                for g in list(b.geoms):
                    s.delete(g)
                du, dv = L / H.shape[0], l / H.shape[1]
                for k, (i0, i1, j0, j1, ht) in enumerate(rectangles(H)):
                    b.add_geom(name=f"col{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(i1 - i0) * du / 2, (j1 - j0) * dv / 2, ht / 2],
                               pos=[(i0 + i1) / 2 * du - L / 2, (j0 + j1) / 2 * dv - l / 2, ht / 2 - hh / 2], rgba=[.2, .5, .9, 1])
            return s, infos
        j3.construire_scene = avec_colonnes
        try:
            super().__init__(objets, scans, T_bc, K, wh, num, frottement, masse)
        finally:
            j3.construire_scene = vrai


# ------------------------------------------------------------------------------- ce que voit et sait le transport
class Transport:
    """Trajets libres entre deux postures. methode : "rl" (politique), "rrt" (planificateur classique), "droit" (rien)."""

    def __init__(self, methode="rl", modele="rl_objet.pt", env=None):
        self.methode, self.pol = methode, PolitiqueLibre(modele, env=env)

    def trajet(self, sc, qa, qb, tenu, objet, haut, xy):
        """objet = (demi-tailles, centre dans la pince, lacet dans la pince). Renvoie les points ou None."""
        L, h, c = self.pol.env.L, np.ascontiguousarray(objet[0], float), np.ascontiguousarray(objet[1], float)
        L.ec_objet(0, P(h), P(c), float(objet[2]), float(haut))
        if self.methode == "rl":
            return self.pol.trajet(sc["boites"], qa, qb, xy, tenu, carte=sc["carte"])[0]
        ob = np.ascontiguousarray(sc["boites"], float)
        a, b, x = (np.ascontiguousarray(v, float) for v in (qa, qb, xy))
        if L.ec_scene(0, len(ob), P(ob), P(a), P(b), P(x), int(tenu), 0.0) != 1:
            return None
        if self.methode == "droit":
            return np.array([a, b]) if L.ec_direct(0) else None
        t = np.zeros((400, 7))
        n = L.ec_rrt(0, P(t))
        return self.pol.raccourcir(t[:n]) if n else None


def scene_vue(z, T_bc, objets, num):
    """Carte des hauteurs et boîtes des AUTRES objets : l'objet à prendre est effacé, il va bouger."""
    carte = cr.carte_hauteurs(z["prof_m"], z["K"], T_bc)
    o = next(x for x in objets if x["id"] == num)
    gx, gy = np.meshgrid(cr.X0 + (np.arange(cr.NX) + .5) * cr.CASE, cr.Y0 + (np.arange(cr.NY) + .5) * cr.CASE, indexing="ij")
    a, (cx, cy) = np.radians(o["lacet_deg"]), o["centre_xyz"][:2]
    u, v = np.cos(a) * (gx - cx) + np.sin(a) * (gy - cy), -np.sin(a) * (gx - cx) + np.cos(a) * (gy - cy)
    dans = (np.abs(u) < o["dims_m"][0] / 2 + .025) & (np.abs(v) < o["dims_m"][1] / 2 + .025)
    carte[0][dans], carte[1][dans] = 0, 0
    B = []
    for x in objets:
        if x["id"] != num:
            h = x["dims_m"][2]
            if T_bc[2, 3] - (red_z(*x["centre_xyz"][:2]) + h) < cr.MIN_Z:
                h = cr.H_MAX                                # sommet hors de portée de la D435 : infranchissable
            B.append([*x["centre_xyz"][:2], np.radians(x["lacet_deg"]), x["dims_m"][0] / 2, x["dims_m"][1] / 2, h])
    B = sorted(B, key=lambda b: -b[3] * b[4] * b[5])[:3]    # l'environnement du RL connaît 3 boîtes au plus
    return {"carte": carte, "boites": np.array(B).reshape(-1, 6) if B else np.array([[.5, -2., 0, .01, .01, .01]]), "objet": o}


# ------------------------------------------------------------------------------- un plan complet pour une prise donnée
def plan_complet(bras, tr, sc, xy, angle, z, ouv, cible, vitesse=0.1):
    """Prise (xy, angle, z) -> dépose de l'objet centré sur `cible` -> retour. (plan ou None, raison)"""
    o, raison = sc["objet"], "prise inaccessible"
    dims, c3 = np.array(o["dims_m"]) / 2, np.array(o["centre_xyz"], float)
    bras.ouv, bras.porte, pose0 = ouv, None, bras.pose0.copy()
    R = bras.R(angle)
    for dq in POSTURES:
        q1 = bras.ik(np.r_[xy, z + HAUT], R, OBS_Q if not dq.any() else HOME_Q + dq, None if not dq.any() else HOME_Q + dq)
        q2 = None if q1 is None or not bras.libre(q1, False) else bras.ik(np.r_[xy, z], R, q1, q1)
        if q2 is None or not bras.segment(q1, q2, True):
            continue
        # l'objet dans la main, vu comme une boîte
        R2 = bras._R_de(q2)
        p2 = bras.ik_d.site_xpos[bras.tcp].copy()
        a = R2.T @ [np.cos(np.radians(o["lacet_deg"])), np.sin(np.radians(o["lacet_deg"])), 0]
        obj = (dims, R2.T @ (c3 - p2), float(np.arctan2(a[1], a[0])))
        Ro = np.zeros(9)
        mujoco.mju_quat2Mat(Ro, pose0[3:])
        porte = R2.T @ (pose0[:3] - p2), R2.T @ Ro.reshape(3, 3)
        app = tr.trajet(sc, OBS_Q, q1, 0, obj, HAUT, xy)
        if app is None:
            raison = "approche bloquée"
            continue
        # dépose : poignet libre d'abord (il tourne le moins), puis l'objet tourné de +-90 degrés
        for tour in (None, 0.0, np.pi / 2, -np.pi / 2):
            q3, R3 = q1.copy(), R2 if tour in (None, 0.0) else bras.R(angle + tour)
            for _ in range(3):
                xy2 = np.asarray(cible) - (R3 @ R2.T @ np.r_[c3[:2] - xy, 0])[:2]
                z2 = z + red_z(*xy2) - red_z(*xy) + .003
                q3 = bras.ik(np.r_[xy2, z2 + HAUT], R3, q3, q1)
                if q3 is None or tour is not None:
                    break
                q3[6] = q1[6]
                R3 = bras._R_de(q3)
            q4 = None if q3 is None else bras.ik(np.r_[xy2, z2], R3, q3, q3)
            if q4 is None:
                raison = "dépose inaccessible"
                continue
            q3 = bras.ik(np.r_[xy2, z2 + HAUT], R3, q4, q4)
            bras.porte = porte
            ok = q3 is not None and bras.libre(q3, False) and bras.segment(q3, q4, True)
            bras.porte = None
            if not ok:
                raison = "dépose bloquée"
                continue
            va = tr.trajet(sc, q1, q3, 1, obj, HAUT, xy)
            if va is None:
                raison = "transport bloqué"
                continue
            ret = tr.trajet(sc, q3, OBS_Q, 0, obj, -HAUT, xy2)
            if ret is None:
                raison = "retour bloqué"
                continue
            Q = [list(app) + [q2], [q1] + list(va[1:]) + [q4], [q3] + list(ret[1:])]
            tourne = np.degrees(sum(np.abs(np.diff(np.array(g)[:, 6])).sum() for g in Q))
            if tourne > TOUR_MAX:
                raison = f"poignet trop tourné ({tourne:.0f} degrés)"
                continue
            et = etapes(Q, ouv, .04)
            lisse = lisser(bras, et, q2, q4, porte, ouv, vitesse)
            if lisse is None:
                raison = "le jumeau refuse la trajectoire"
                continue
            return {"q": [q1, q2, q3, q4], "ouv": ouv, "xy2": xy2, "poignet": tourne, "Q": Q, "etapes": lisse, "vitesse": vitesse,
                    "traj": [np.asarray(e["points"]) for e in lisse if e["type"] == "traj"]}, "ok"
    return None, raison


def etapes(Q, ouv, largeur):
    def pts(nom, L):
        return [{"type": "q", "nom": f"{nom} {k + 1}", "q": q} for k, q in enumerate(L)]
    return [{"type": "ouvrir", "largeur": 2 * ouv}, *pts("approche", Q[0][1:-1]), *pts("descente", Q[0][-1:]),
            {"type": "saisir", "largeur": round(largeur, 4), "force": 20.0}, *pts("montee", Q[1][:1]), *pts("transport", Q[1][1:-1]),
            *pts("depose", Q[1][-1:]), {"type": "ouvrir", "largeur": round(min(.08, largeur + 2 * pj.LACHER), 4)},
            *pts("remontee", Q[2][:1]), *pts("retour", Q[2][1:])]


def lisser(bras, et, q2, q4, porte, ouv, vitesse):
    """Trajectoires continues, chaque morceau revérifié dans le jumeau (bras, objet tenu, autres objets)."""
    pose0 = bras.pose0.copy()
    bras._R_de(q4)
    bras.porte = porte
    pose_fin = bras.pose_portee(bras.ik_d)

    def valide(g, noms):
        bras.porte = porte if g == 1 else None
        bras.pose0 = pose_fin if g == 2 else pose0
        bras.ouv, n = (ouv if g < 2 else .04), len(noms)
        pres = {0: lambda x: x > n - 1.3, 1: lambda x: x < .7 or x > n - .7, 2: lambda x: x < .7}[g]
        return lambda a, b, pos: bras.segment(a, b, pres(pos))
    try:
        L = rendre_continu(et, OBS_Q, vitesse, valide)
    finally:
        bras.porte, bras.pose0, bras.ouv = None, pose0, ouv
    return None if L is None or any(e["type"] == "q" for e in L) else L


# ------------------------------------------------------------------------------- jouer un plan (jumeau ou scène simulée)
def jouer(b, pl, cible, centre=None, image=None):
    """Physique complète. Renvoie {"ok", "tenu", "message", "mm"} : ok = reposé debout à moins de 3 cm de la cible,
    sans toucher aucun autre objet. centre : centre de l'objet dans son repère (scans), sinon son origine."""
    autres = {g for g in range(b.m.ngeom) if (b.m.geom(g).name or "").startswith(("objet", "obst")) and b.m.geom_bodyid[g] != b.o}
    touche = set()

    def voir():
        for k in range(b.d.ncon):
            c = b.d.contact[k]
            for x, y in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if x in autres and c.dist < 0 and (b.m.geom_bodyid[y] in b.robot or b.m.geom_bodyid[y] == b.o):
                    touche.add("bras" if b.m.geom_bodyid[y] in b.robot else "objet tenu")
        if image:
            image()
    note, msg = b.executer(pl, image=voir)
    p = b.d.xpos[b.o] + (0 if centre is None else b.d.xmat[b.o].reshape(3, 3) @ centre)
    mm = 1000 * float(np.linalg.norm(p[:2] - cible))
    if touche:
        msg = "touche un autre objet (" + ", ".join(sorted(touche)) + ")"
    elif note >= .4 and mm > 30:
        msg = f"reposé à {mm:.0f} mm de la cible"
    # executer() exige moins de 2 cm de glissement et 10 degrés ; ici on juge la place finale
    return {"ok": bool(note >= 1 and not touche and mm <= 30), "tenu": bool(note > 0 and not touche), "message": msg, "mm": mm}


# ------------------------------------------------------------------------------- toute la chaîne
class VueObjet:
    """Carte locale pour le choix de la prise, voisins effacés : le RL de prise a appris sur des objets seuls, et la prise
    au centre prendrait le centre du groupe. Les voisins restent dans le jumeau, qui refuse les prises où la main les touche."""

    def __init__(self, z, T_bc, o):
        Pn, u, v = j3.od.nuage_base(z["prof_m"], z["K"], T_bc)
        c = np.array(o["centre_xyz"][:2])
        Pn = Pn[(u % 4 == 0) & (v % 4 == 0) & (np.abs(Pn[:, :2] - c) < .17).all(1)].copy()
        a, d = np.radians(o["lacet_deg"]), Pn[:, :2] - c
        dehors = (np.abs(d @ [np.cos(a), np.sin(a)]) > o["dims_m"][0] / 2 + .02) | (np.abs(d @ [-np.sin(a), np.cos(a)]) > o["dims_m"][1] / 2 + .02)
        Pn[dehors, 2] = red_z(Pn[dehors, 0], Pn[dehors, 1])
        self.carte, self.centre = carte_locale(Pn)


def propositions(pol, vue, methode, k, o):
    """(note, xy, angle, z, ouverture) : les k meilleures prises du RL, assez différentes ; ou la prise au centre."""
    if methode == "centre":
        i, j, a, p = prise_centre(vue.carte)[:4]
        xy, z = z_prise(vue.carte, vue.centre, i, j, p)
        return [(float("nan"), xy, ANGLES[b], z, ouverture(p)) for b in (a, (a + 12) % 24)]
    L, vus = [], []
    ang, c = np.radians(o["lacet_deg"]), np.array(o["centre_xyz"][:2])
    for i, j, a, p, q in pol.classer(vue.carte, 6000):
        xy, z = z_prise(vue.carte, vue.centre, i, j, p)
        du, dv = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]) @ (xy - c)
        if abs(du) > o["dims_m"][0] / 2 + .01 or abs(dv) > o["dims_m"][1] / 2 + .01:
            continue                                        # prise sur un voisin, visible sur la même photo
        if any(np.linalg.norm(xy - x) < .02 and abs((a - b + 6) % 12 - 6) * 15 < 30 and p == c for x, b, c in vus):
            continue
        vus.append((xy, a, p))
        # main retournée de 180 degrés : même prise ; on commence par celle qui tourne le moins depuis la pose perchée
        L += [(q, xy, ANGLES[b], z, ouverture(p)) for b in sorted((a, (a + 12) % 24), key=lambda b: abs((ANGLES[b] + np.pi) % (2 * np.pi) - np.pi))]
        if len(vus) == k:
            break
    return L


def planifier(z, T_bc, objets, scans, num, cible, pol_prise, tr, methode="rl", candidats=6, essais=10, bavard=True, vitesse=0.1):
    """Renvoie {"ok", "raison", "pl", "bras", "reposes", "essais"} ; ok = au moins 80 % de réussite dans le jumeau."""
    t0, wh = time.time(), z["prof_m"].shape[::-1]
    cible = np.asarray(cible, float)
    objets = completer(z, T_bc, objets, num)
    sc = scene_vue(z, T_bc, objets, num)
    vue = VueObjet(z, T_bc, sc["objet"])
    # pour planifier : obstacles gonflés de 1 cm (les coins arrondis de la trajectoire continue sont revérifiés ici)
    gonfles = [x if x["id"] == num else {**x, "dims_m": [x["dims_m"][0] + 2 * MARGE, x["dims_m"][1] + 2 * MARGE, x["dims_m"][2] + MARGE]} for x in objets]
    bras = BrasVu(gonfles, scans, T_bc, z["K"], wh, num)
    if vue.centre is None:
        return {"ok": False, "raison": "objet trop petit", "essais": 0, "reposes": 0, "duree_s": 0}
    # centre de l'objet dans son repère (l'origine d'un scan n'est pas son centre)
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, bras.pose0[3:])
    centre = R0.reshape(3, 3).T @ (np.array(sc["objet"]["centre_xyz"]) - bras.pose0[:3])

    def tester(pl, graine, n):
        rng, R = np.random.default_rng(graine), []
        for _ in range(n):
            b = BrasVu(objets, scans, T_bc, z["K"], wh, num, rng.uniform(.4, .9), rng.uniform(.1, .7))
            R.append((jouer(b, pl, cible, centre), getattr(b, "largeur", np.nan)))
        return R
    meilleur, raisons, faits = None, [], set()
    for q, xy, ang, zz, ouv in propositions(pol_prise, vue, methode, candidats, sc["objet"]):
        cle = (*np.round(xy, 3), round((ang % np.pi), 2), round(zz, 3), ouv)
        if cle in faits:                                    # l'autre sens de la main a déjà marché
            continue
        pl, raison = plan_complet(bras, tr, sc, xy, ang, zz, ouv, cible, vitesse)
        if pl is None:
            raisons.append(raison)
            continue
        faits.add(cle)
        n = np.mean([r["ok"] for r, _ in tester(pl, 0, 3)])
        if bavard:
            print(f"  prise ({xy[0]:.3f}, {xy[1]:+.3f}), note {q:.2f} : {3 * n:.0f}/3 dans le jumeau, poignet {pl['poignet']:.0f}°", flush=True)
        if meilleur is None or n > meilleur[0]:
            meilleur = (n, pl)
        if n == 1:
            break
    if meilleur is None:
        return {"ok": False, "raison": max(set(raisons), key=raisons.count) if raisons else "aucune prise", "bras": bras, "essais": 0,
                "reposes": 0, "duree_s": round(time.time() - t0, 1)}
    pl, R = meilleur[1], tester(meilleur[1], 1, essais)
    ok = sum(r["ok"] for r, _ in R)
    larg = [x for r, x in R if r["tenu"]]
    et = [dict(e) for e in pl["etapes"]]
    if larg:                                               # largeur de prise mesurée dans le jumeau
        w = float(np.median(larg))
        k = [i for i, e in enumerate(et) if e["type"] in ("saisir", "ouvrir")]
        et[k[1]]["largeur"], et[k[2]]["largeur"] = round(w, 4), round(min(.08, w + 2 * pj.LACHER), 4)
    pl["etapes"] = et
    return {"ok": ok >= .8 * essais, "raison": "" if ok >= .8 * essais else f"seulement {ok}/{essais} dans le jumeau", "pl": pl, "bras": bras,
            "centre": centre, "reposes": ok, "essais": essais, "duree_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hors-ligne", required=True, help="photo D435 (.npz) prise en pose perchée")
    ap.add_argument("--objet", type=int, default=1, help="numéro affiché de l'objet à prendre")
    ap.add_argument("--cible", type=float, nargs=2, required=True, help="où poser son centre (x y, en m)")
    ap.add_argument("--prise", choices=("rl", "centre"), default="rl")
    ap.add_argument("--transport", choices=("rl", "rrt", "droit"), default="rl")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    z = np.load(a.hors_ligne)
    T_bc, objets, scans = pj.lire_photo(z)
    r = planifier(z, T_bc, objets, scans, a.objet, a.cible, PolitiquePrise(), Transport(a.transport), a.prise)
    if not r["ok"]:
        print(f"-> REFUSÉ : {r['raison']} ({r['duree_s']} s)")
    else:
        print(f"-> reposé à moins de 3 cm de la cible, sans rien toucher : {r['reposes']}/{r['essais']} essais neufs ({r['duree_s']} s)")
        with open(os.path.join(HERE, "dernier_plan.json"), "w", encoding="utf-8") as f:
            json.dump(vers_json(r["pl"]["etapes"], OBS_Q, 0.1, {"reussite_jumeau": r["reposes"] / r["essais"], "cible": list(a.cible)}), f)
        print("-> prise_transport/dernier_plan.json, au format du serveur (rien n'est envoyé au robot)")
    if a.viewer and "pl" in r:
        pj.montrer(r["bras"], r["pl"])


if __name__ == "__main__":
    main()
