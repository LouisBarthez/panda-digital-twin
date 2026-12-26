r"""PARTIE 7 — La webcam aide-t-elle à deviner la forme ? Mesure de forme_webcam.py contre la D435 seule.

    python scene_3d\eval_forme.py --reel                 les 3 vraies photos de la planche du 26/11 (dimensions connues)
    python scene_3d\eval_forme.py --n 100                scènes simulées, forme vraie connue (--pas / --graine pour partager)
    python scene_3d\eval_forme.py --bilan                tableau (resultats_forme.json)
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(HERE)
for p in ("prise_transport", "perception", "common", "scene_3d", "scene_3d_rl", "prise_rl", "jumeau"):
    sys.path.insert(0, os.path.join(RACINE, p))
import forme_webcam as fw  # noqa: E402
import objets_d435 as od  # noqa: E402

SORTIE = os.path.join(HERE, "resultats_forme.json")
POSE_26_11 = os.path.join(RACINE, "perception", "archives_calib", "20261127_1330_webcam_pose_base.json")   # webcam le jour des photos
PLANCHE = (.5358, .10, .03)


def coins(o):
    c, a = np.array(o["centre_xyz"][:2]), np.radians(o["lacet_deg"])
    L, l = o["dims_m"][0] / 2, o["dims_m"][1] / 2
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return c + np.array([[L, l], [-L, l], [-L, -l], [L, -l]]) @ R.T


def reel(dossier_image=None):
    import carte_reelle as cr
    from detection import Webcam
    cam = Webcam()
    if os.path.exists(POSE_26_11):
        cam.T_bc = np.array(json.load(open(POSE_26_11, encoding="utf-8"))["T_base_cam"])
    else:
        print("[ATTENTION] calibration du 26/11 absente : pose actuelle de la webcam, résultats faux de quelques mm")
    for k, nom in ((1, "à plat"), (2, "sur la tranche"), (3, "debout")):
        d = os.path.join(RACINE, "perception", "captures_planche", f"0{k}_")
        z = np.load(d + "d435.npz")
        img = cam.corriger(cv2.imread(d + "webcam.png"))
        T, _ = cr.pose_camera(z)
        objets, _, _ = od.detecter_objets(z["prof_m"], z["couleur"], z["K"], T)
        seule = {o["id"]: json.loads(json.dumps(o)) for o in objets}
        dit = fw.affiner_objets(objets, z["prof_m"], z["K"], T, img, cam.Ki, cam.T_bc, tous=True)
        print(f"\nplanche {nom} (vraie : 53,6 x 10 x 3 cm)")
        for t in dit:
            print("  " + t)
        if dossier_image:
            table = fw.masque_table_sure(img, cam.Ki, cam.T_bc)
            Tw, _ = fw.recaler_webcam(list(seule.values()), table, cam.Ki, cam.T_bc)
            vue = img.copy()
            vue[table > 0] = (vue[table > 0] * .5 + np.array([0, 90, 0])).astype(np.uint8)
            for o in objets:
                for src, coul in ((seule[o["id"]], (0, 200, 255)), (o, (255, 80, 0))):
                    for h in (0, min(src["dims_m"][2], .5)):
                        q = coins(src)
                        u, v, _ = fw.projeter(np.c_[q, od.red_z(q[:, 0], q[:, 1]) + h], cam.Ki, Tw)
                        cv2.polylines(vue, [np.int32(np.c_[u, v])], True, coul, 2, cv2.LINE_AA)
            os.makedirs(dossier_image, exist_ok=True)
            cv2.putText(vue, "vert : table reconnue   jaune : D435 seule   bleu : D435 + webcam", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(dossier_image, f"forme_{k}.png"), vue)


def photo_webcam(w, rng):
    """Photo webcam simulée, avec une pose mesurée légèrement fausse (3 mm, 0,2°) comme au labo."""
    import mujoco
    from eval_bras import OBS_Q
    m, d = w.m, mujoco.MjData(w.m)
    d.qpos[:] = w.d.qpos
    d.qpos[w.qa], d.qpos[w.f] = OBS_Q, .04
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 720, 1280)
    r.update_scene(d, camera="webcam")
    img = r.render()[:, :, ::-1].astype(np.int16)
    r.close()
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    c = m.camera("webcam").id
    f = 360 / np.tan(np.radians(m.cam_fovy[c]) / 2)
    T = np.eye(4)
    dR, _ = cv2.Rodrigues(rng.normal(0, np.radians(.2) / np.sqrt(3), 3))
    T[:3, :3] = dR @ d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1])
    T[:3, 3] = d.cam_xpos[c] + rng.normal(0, .003 / np.sqrt(3), 3)
    return img, np.array([[f, 0, 640], [0, f, 360], [0, 0, 1]]), T


def mesure(o, vraie):
    """Forme devinée contre vraie, vues de dessus : ce que le modèle oublie (cm), aire en trop, recouvrement (IoU)."""
    x, y, lac, hx, hy, _ = vraie
    c, s = np.cos(lac), np.sin(lac)
    u, v = (a.ravel() for a in np.meshgrid(np.linspace(-hx, hx, 25), np.linspace(-hy, hy, 15)))
    X = np.c_[x + c * u - s * v, y + s * u + c * v]
    a = np.radians(o["lacet_deg"])
    D = X - np.array(o["centre_xyz"][:2])
    dx = np.maximum(np.abs(D @ [np.cos(a), np.sin(a)]) - o["dims_m"][0] / 2, 0)
    dy = np.maximum(np.abs(D @ [-np.sin(a), np.cos(a)]) - o["dims_m"][1] / 2, 0)
    q = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]]) @ np.array([[c, s], [-s, c]]) + [x, y]
    inter = cv2.intersectConvexConvex(q.astype(np.float32), coins(o).astype(np.float32))[0]
    A, B = 4 * hx * hy, o["dims_m"][0] * o["dims_m"][1]
    return {"oubli_cm": 100 * float(np.hypot(dx, dy).max()), "aire": B / A, "iou": inter / (A + B - inter)}


def simuler(a):
    import evaluer as ev
    R = []
    for g in range(a.graine, a.graine + a.n * a.pas, a.pas):
        s, obst, _, cen, rng = ev.tirer(g)
        if g % 2:                                    # une scène sur deux : deux planches debout au hasard
            obst = []
            while len(obst) < 2:
                o = (rng.uniform(.32, .82), rng.uniform(-.42, .38), rng.uniform(0, np.pi), .05, .015, .5358)
                if np.hypot(o[0] - cen[0], o[1] - cen[1]) > .2 and all(np.hypot(o[0] - q[0], o[1] - q[1]) > .15 for q in obst):
                    obst.append(o)
        w = ev.Monde(s, obst)
        z, T = w.photo(rng)
        img, Kw, Tw = photo_webcam(w, rng)
        objets, _, _ = od.detecter_objets(z["prof_m"], z["couleur"], z["K"], T)
        seule = {o["id"]: json.loads(json.dumps(o)) for o in objets}
        fw.affiner_objets(objets, z["prof_m"], z["K"], T, img, Kw, Tw, tous=True)
        for b in obst:
            P = [o for o in objets if np.hypot(seule[o["id"]]["centre_xyz"][0] - b[0], seule[o["id"]]["centre_xyz"][1] - b[1]) < max(b[3], b[4]) + .04]
            if not P:
                continue
            o = min(P, key=lambda o: np.hypot(seule[o["id"]]["centre_xyz"][0] - b[0], seule[o["id"]]["centre_xyz"][1] - b[1]))
            R.append({"g": g, "h": b[5], "cache": bool(seule[o["id"]].get("sommet_cache")), "webcam": o["webcam"],
                      "dims": [2 * b[3], 2 * b[4]], "dims_d435": seule[o["id"]]["dims_m"], "dims_fusion": o["dims_m"],
                      "d435": mesure(seule[o["id"]], b), "fusion": mesure(o, b)})
        json.dump(R, open(a.sortie or SORTIE, "w", encoding="utf-8"), ensure_ascii=False)
    bilan(R)


def bilan(R):
    for nom, S in (("sommet caché (planche debout, objet trop haut ou coupé)", [r for r in R if r["cache"]]),
                   ("sommet bien vu", [r for r in R if not r["cache"]])):
        if not S:
            continue
        util = [r for r in S if r["webcam"] == "ok"]
        print(f"\n{nom} : {len(S)} objets, webcam utilisable {len(util)}")
        for k in sorted({r["webcam"] for r in S} - {"ok"}):
            print(f"   gardé comme avant, {k} : {sum(r['webcam'] == k for r in S)}")
        for titre, U in (("tous", S), ("webcam utilisable", util)):
            for m in ("d435", "fusion"):
                if U:
                    f = lambda c, p=50: np.percentile([r[m][c] for r in U], p)          # noqa: E731
                    print(f"   {titre:18s} {'D435 seule' if m == 'd435' else 'D435 + webcam':14s} aire devinée / vraie {f('aire'):.2f}   IoU {f('iou'):.2f}"
                          f"   oubli médian {f('oubli_cm'):.1f} cm, 95 % {f('oubli_cm', 95):.1f}, plus de 2 cm : {sum(r[m]['oubli_cm'] > 2 for r in U)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reel", action="store_true")
    ap.add_argument("--images", help="dossier où enregistrer les images de contrôle (avec --reel)")
    ap.add_argument("--bilan", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--pas", type=int, default=1)
    ap.add_argument("--sortie")
    a = ap.parse_args()
    if a.reel:
        return reel(a.images)
    if a.bilan:
        return bilan(json.load(open(SORTIE, encoding="utf-8")))
    simuler(a)


if __name__ == "__main__":
    main()
