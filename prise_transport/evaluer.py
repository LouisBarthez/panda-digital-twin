"""PARTIES 6 et 11 — Mesure de la chaîne prise + transport sur des scènes simulées, objets jamais vus.

    python prise_transport/evaluer.py --n 20                     compare 4 versions sur les mêmes scènes
    python prise_transport/evaluer.py --n 3 --versions "RL + RL" --viewer      regarder 3 scènes en 3D
    python prise_transport/evaluer.py --bilan                    refait le tableau (resultats_chaine.json)

Une scène = un vrai objet scanné (jeu de test, marques jamais vues par le RL de prise) + 1 à 3 obstacles, dont le premier
barre le chemin dans la plupart des cas. La photo D435 est simulée (bruit, caméra décalée de 2 mm). La chaîne ne reçoit QUE
cette photo et la cible ; elle ne connaît donc pas la vraie forme de l'objet (le jumeau le reconstruit à partir de ce que la
caméra voit). Le plan est ensuite joué dans la scène vraie, avec la vraie forme, un frottement et une masse au hasard.
"""
import argparse
import json
import os
import time
from math import comb

import chaine as ch  # règle aussi les chemins
import cv2
import mujoco
import numpy as np
import torch
from env_prise import Scene
from eval_bras import OBS_Q, BrasObjet
from objets_d435 import detecter_objets
from politique_prise import PolitiquePrise
from twin_scene import RED_PLANE, red_z

HERE = os.path.dirname(os.path.abspath(__file__))
SORTIE = os.path.join(HERE, "resultats_chaine.json")
VERSIONS = {"RL + RL": ("rl", "rl"), "centre + RL": ("centre", "rl"), "RL + droit": ("rl", "droit"), "RL + RRT": ("rl", "rrt")}


DEUX_PHOTOS = True          # PARTIE 11 ; --avant : False, et pince toujours verticale


class Monde(BrasObjet):
    """La scène « vraie » : Panda, objet scanné mobile, obstacles."""

    def __init__(self, scene, obstacles):
        self.obst = obstacles
        super().__init__(scene)

    def _preparer(self, s, pose0):
        a, b, _ = RED_PLANE
        for k, (x, y, lac, hx, hy, h) in enumerate(self.obst):
            q, qi = np.zeros(4), np.array([1, b / 2, -a / 2, 0.])
            mujoco.mju_mulQuat(q, qi / np.linalg.norm(qi), np.array([np.cos(lac / 2), 0, 0, np.sin(lac / 2)]))
            c = s.worldbody.add_body(name=f"obst{k}", quat=q, pos=[x - a * h / 2, y - b * h / 2, red_z(x, y) + h / 2 + 5e-4])
            c.add_geom(name=f"obst{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, h / 2], rgba=[.9, .6, .2, 1])
        super()._preparer(s, pose0)

    def photo(self, rng, w=1280, h=720, decale=0.0):
        """Photo D435 simulée depuis la pose perchée, et pose (légèrement fausse) de la caméra.
        decale : caméra déplacée de tant de mètres selon y (2e photo quand la 1re a une zone aveugle, PARTIE 11)."""
        m, d = self.m, mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        d.qpos[self.qa], d.qpos[self.f] = OBS_Q, .04
        mujoco.mj_forward(m, d)
        if decale:
            q = self.ik(d.site_xpos[self.tcp] + [0, decale, 0], d.site_xmat[self.tcp].reshape(3, 3).copy(), OBS_Q, OBS_Q)
            if q is None:
                return None, None
            d.qpos[self.qa] = q
            mujoco.mj_forward(m, d)
        m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
        r = mujoco.Renderer(m, h, w)
        r.update_scene(d, camera="d435")
        coul = r.render()[:, :, ::-1].copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera="d435")
        prof = r.render().astype(np.float32).copy()
        r.close()
        c = m.camera("d435").id
        fy = h / 2 / np.tan(np.radians(m.cam_fovy[c]) / 2)
        prof += rng.normal(0, 1, prof.shape).astype(np.float32) * 0.0015 * (prof / 0.5) ** 2
        prof[(rng.random(prof.shape) < 0.005) | (prof < .28) | (prof > 3)] = 0
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1]), d.cam_xpos[c] + rng.normal(0, .002, 3)
        return {"prof_m": prof, "couleur": coul, "K": np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])}, T


def distance(o, x, y):
    """Distance d'un point au bord de la boîte o (x, y, lacet, demi-longueur, demi-largeur, hauteur)."""
    c, s = np.cos(o[2]), np.sin(o[2])
    return np.hypot(max(abs(c * (x - o[0]) + s * (y - o[1])) - o[3], 0), max(abs(-s * (x - o[0]) + c * (y - o[1])) - o[4], 0))


def tirer(graine):
    """(scène de l'objet, obstacles, cible, rng). Toutes les distances laissent la place à la main."""
    rng = np.random.default_rng(7 * 10 ** 8 + graine)
    while True:
        s = Scene(rng, inedit="reels")
        if not s.stable or s.centre is None or (s.carte[0] > .012).sum() < 6:
            continue
        P = np.concatenate([np.asarray(v) for v in s.maillage])
        R = s.pose0[1]
        P = P @ R.T + s.pose0[0]
        c, r = (P[:, :2].min(0) + P[:, :2].max(0)) / 2, np.ptp(P[:, :2], axis=0).max() / 2
        (_, dims, _) = cv2.minAreaRect(P[:, :2].astype(np.float32))
        haut = P[:, 2].max() - red_z(*c)
        if r > .10 or min(dims) > .07 or not .03 < haut < .30:
            continue                                        # trop large pour la pince, trop plat ou trop haut
        for _ in range(200):
            t = rng.uniform([.42, -.26], [.66, .26])
            if np.linalg.norm(t - c) < .22:
                continue
            obst = []
            for k in range(rng.integers(1, 4)):
                if rng.random() < .3:
                    hx, hy, h = [(.2679, .015, .10), (.05, .015, .5358)][rng.integers(2)]
                else:
                    hx, hy, h = rng.uniform(.02, .08), rng.uniform(.02, .08), rng.uniform(.08, .35)
                if k == 0:
                    u = rng.uniform(.4, .6)
                    x, y = c + u * (t - c) + rng.normal(0, .015, 2)
                    lac = np.arctan2(*(t - c)[::-1]) + np.pi / 2 + rng.normal(0, .3)
                else:
                    x, y, lac = rng.uniform(.32, .82), rng.uniform(-.42, .38), rng.uniform(0, np.pi)
                obst.append((x, y, lac, hx, hy, h))
            o = obst
            if all(distance(b, *c) > r + .08 and distance(b, *t) > r + .08 and distance(b, 0, 0) > .28 and b[0] + b[3] < .86 for b in o) and \
               all(np.hypot(a[0] - b[0], a[1] - b[1]) > np.hypot(a[3], a[4]) + np.hypot(b[3], b[4]) + .02 for i, a in enumerate(o) for b in o[:i]):
                return s, obst, t, c, rng


def montrer(w, pl, cible, centre, titre):
    """Fenêtre 3D : le plan joué dans la scène vraie (rouge : la cible)."""
    from mujoco import viewer
    with viewer.launch_passive(w.m, w.d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [.45, 0, .15], 1.6, 150, -30
        mujoco.mjv_initGeom(v.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([.03, .001, 0]),
                            np.array([*cible, red_z(*cible) + .001]), np.eye(3).ravel(), np.array([1, 0, 0, .8], np.float32))
        v.user_scn.ngeom, n = 1, [0]

        def image():
            n[0] += 1
            if n[0] % 3 == 0 and v.is_running():
                v.sync()
                time.sleep(.012)
        print(f"  {titre} :", ch.jouer(w, pl, cible, centre, image)["message"], "(fermer la fenêtre pour continuer)", flush=True)
        while v.is_running():
            time.sleep(.1)


def une_scene(g, outils, versions, voir=False):
    s, obst, cible, vrai_centre, rng = tirer(g)
    w = Monde(s, obst)
    z, T_bc = w.photo(rng)
    objets, _, _ = detecter_objets(z["prof_m"], z["couleur"], z["K"], T_bc)
    r = {"g": g, "objet": s.famille, "n_obst": len(obst), "h_max": max(o[5] for o in obst), "photo": 1}
    if DEUX_PHOTOS and ch.j3.od.zone_aveugle(z["prof_m"], z["K"], T_bc, objets):
        for dy in (.18, -.18):                             # une planche juste sous la caméra : on la regarde de côté
            z2, T2 = w.photo(rng, decale=dy)
            if z2 is None:
                continue
            o2, _, _ = detecter_objets(z2["prof_m"], z2["couleur"], z2["K"], T2)
            if ch.j3.od.zone_aveugle(z2["prof_m"], z2["K"], T2, o2):
                continue
            if any(np.linalg.norm(np.array(o["centre_xyz"][:2]) - vrai_centre) < .05 for o in o2):
                z, T_bc, objets, r["photo"] = z2, T2, o2, 2
                break
    if not objets:
        return {**r, **{v: {"ok": False, "raison": "objet non détecté", "s": 0} for v in versions}}
    o = min(objets, key=lambda o: np.linalg.norm(np.array(o["centre_xyz"][:2]) - vrai_centre))
    r["erreur_photo_mm"] = 1000 * float(np.linalg.norm(np.array(o["centre_xyz"][:2]) - vrai_centre))
    r["n_vus"] = len(objets)
    if r["erreur_photo_mm"] > 50:                         # objet caché ou confondu avec son voisin : Louis ne pourrait pas le choisir
        return {**r, **{v: {"ok": False, "raison": "objet non détecté", "s": 0} for v in versions}}
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, w.pose0[3:])
    centre = R0.reshape(3, 3).T @ (np.r_[vrai_centre, w.pose0[2]] - w.pose0[:3])
    for v in versions:
        prise, transport = VERSIONS[v]
        p = ch.planifier(z, T_bc, objets, None, o["id"], cible, outils["prise"], outils[transport], prise, bavard=False)
        x = {"plan": "pl" in p, "jumeau": f"{p['reposes']}/{p['essais']}", "s": p["duree_s"], "raison": p["raison"], "ok": False, "tenu": False}
        if "pl" in p:                                     # joué même si le jumeau dit non, pour savoir s'il a raison
            j = ch.jouer(Monde(s, obst), p["pl"], cible, centre)
            x.update(joue_ok=j["ok"], tenu=j["tenu"], message=j["message"], mm=j["mm"], poignet=p["pl"]["poignet"], accepte=p["ok"],
                     ok=bool(j["ok"]))
            if voir:
                montrer(Monde(s, obst), p["pl"], cible, centre, v)
        x["penche"] = p["pl"].get("penche", 0) if "pl" in p else 0
        r[v] = x
    return r


def bilan(R):
    V = [v for v in VERSIONS if v in R[0]]
    print(f"\n{len(R)} scènes, {len({r['objet'] for r in R})} objets différents")
    print(f"{'version (prise + transport)':28s}{'plan trouvé':>12s}{'réussi':>12s}{'accepté par le jumeau, dont réussis':>38s}{'calcul':>9s}")
    for v in V:
        X = [r[v] for r in R]
        acc = [x for x in X if x.get("accepte")]
        print(f"{v:28s}{sum(x.get('plan', False) for x in X):12d}{sum(x['ok'] for x in X):7d} {100 * np.mean([x['ok'] for x in X]):3.0f} %"
              f"{sum(x['ok'] for x in acc):28d} / {len(acc):<7d}{np.median([x['s'] for x in X]):7.0f} s")
    for v in V[1:]:
        a, b = sum(r[V[0]]["ok"] and not r[v]["ok"] for r in R), sum(r[v]["ok"] and not r[V[0]]["ok"] for r in R)
        n = a + b
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0
        print(f"{V[0]} contre {v} : {a} gagnées, {b} perdues, p = {p:.2g}")
    for v in V:
        m = {}
        for r in R:
            if not r[v]["ok"]:
                k = (r[v].get("message") or r[v]["raison"]).split("(")[0].strip()
                k = "reposé trop loin" if k.startswith("reposé à") else k
                m[k] = m.get(k, 0) + 1
        print(f"  échecs {v} : " + ", ".join(f"{k} {n}" for k, n in sorted(m.items(), key=lambda t: -t[1])[:6]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--pas", type=int, default=1, help="une scène sur PAS (pour partager entre plusieurs processus)")
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=list(VERSIONS))
    ap.add_argument("--modele", default="rl_objet.pt")
    ap.add_argument("--sortie")
    ap.add_argument("--avant", action="store_true", help="version de la PARTIE 6 : pince toujours verticale, une seule photo, obstacle coupé par le bord non prolongé")
    ap.add_argument("--viewer", action="store_true", help="montre chaque plan en 3D")
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.bilan:
        return bilan(json.load(open(SORTIE, encoding="utf-8")))
    if a.avant:
        global DEUX_PHOTOS
        DEUX_PHOTOS, ch.INCLINAISONS, ch.HORS_PHOTO = False, (), 0
    torch.set_num_threads(1)
    outils = {"prise": PolitiquePrise(), "rl": ch.Transport("rl", a.modele)}
    env = outils["rl"].pol.env
    outils.update(rrt=ch.Transport("rrt", a.modele, env), droit=ch.Transport("droit", a.modele, env))
    R, t = [], time.time()
    for g in range(a.graine, a.graine + a.n * a.pas, a.pas):
        r = une_scene(g, outils, a.versions, a.viewer)
        R.append(r)
        print(f"{len(R)}/{a.n} scène {g} ({r['objet'][:28]}) : " + " | ".join(
            f"{v} : {'OK' if r[v]['ok'] else r[v].get('message') or r[v]['raison']}" for v in a.versions) + f"  [{time.time() - t:.0f} s]", flush=True)
        if a.sortie:
            json.dump(R, open(a.sortie, "w", encoding="utf-8"), ensure_ascii=False)
    bilan(R)


if __name__ == "__main__":
    main()
