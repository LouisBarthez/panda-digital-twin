"""Regarder l'IL et le RL sur la même scène avec la planche, sans webcam ni robot.

    python jumeau/demo_il_rl.py                       -> fenêtre 3D : scènes au hasard, l'IL puis le RL sur chacune
    python jumeau/demo_il_rl.py --graine 1003         -> commence par cette scène (mêmes numéros que test_il_rl.py)
    python jumeau/demo_il_rl.py --reelle 9            -> une vraie scène du labo (0 à 14, jumeau/essais_reels.json)
    python jumeau/demo_il_rl.py --graine 1003 --video -> vidéo IL | RL côte à côte dans jumeau/videos/
    options : --politiques rl_ancien rl (choix : il rl il_ancien rl_ancien expert), --vitesse 2 (accélère), --debout (seulement des planches debout)

Fenêtre 3D : souris gauche = tourner, molette = zoomer. S'arrête après 3 scènes (--n 10 pour plus).
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planif_planche as P  # noqa: E402
from planif_expert import rejouer  # noqa: E402
from test_il_rl import scene  # noqa: E402

NOMS = {"il": "IL", "rl": "RL", "il_ancien": "ANCIEN IL", "rl_ancien": "ANCIEN RL", "expert": "PLANIFICATEUR"}
COULEURS = {"il": (.1, .45, 1, 1), "rl": (1, .55, 0, 1), "il_ancien": (.3, .4, .6, 1), "rl_ancien": (.6, .4, .3, 1), "expert": (.5, .5, .5, 1)}


def charger(a, k):
    """(titre, q de départ, vraie scène, scène mesurée)"""
    if a.reelle is not None:
        f = os.path.join(HERE, "essais_reels.json")
        L = [e for e in json.load(open(f)) if e.get("planche")]
        e = L[(a.reelle + k) % len(L)]
        s = (np.array(e["cube"]), e["lacet"], np.array(e["cible"]), e["planche"])
        return f"Vraie scene du labo, {e['date'][:10]}", P.OBS_Q, s, s
    vrai, vu, _ = scene(a.graine + k)
    return f"Scene au hasard no {a.graine + k}", P.OBS_Q, vrai, vu


def planifier(vu, q0, pol):
    t = time.time()
    et, msg, info = P.planifier_planche(q0, vu[0], vu[1], vu[2], vu[3], pol)
    seul = pol == "expert" or ("secours" not in info and info.get("rang", 0) >= 0)
    qui = "aucun trajet" if et is None else "trouve le trajet seul" if seul else "bloque -> planificateur de secours"
    return et, f"{NOMS[pol]} : {qui}", time.time() - t, msg


def tracer(scn, pts, coul):
    """Dessine le chemin suivi par la pince."""
    for p, q in zip(pts[:-1], pts[1:]):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(coul, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, .004, p, q)
        scn.ngeom += 1


def video(a):
    import cv2
    import imageio.v2 as imageio
    W, H, FPS = 640, 720, 25
    titre, q0, vrai, vu = charger(a, 0)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [.42, 0, .22], 1.75, a.azimut, -28
    vues, bilans = [], []
    for pol in a.politiques:
        et, qui, dt, msg = planifier(vu, q0, pol)
        print(f"{qui} ({dt:.1f} s) : {msg}", flush=True)
        j = P.JumeauPlanche()
        j.poser_planche(vrai[3])
        img, pts, k = [], [], 0
        j.model.vis.quality.offsamples, j.model.vis.quality.shadowsize = 2, 1024      # rendu plus léger
        r = mujoco.Renderer(j.model, H, W)
        tcp = j.model.site("tcp").id
        b = {"ok": False, "message": "pas de plan"}
        if et:
            g = rejouer(j, q0, vrai[0], vrai[1], vrai[2], et)
            while True:
                try:
                    next(g)
                except StopIteration as fin:
                    b = fin.value
                    break
                if k % 5 == 0:
                    pts.append(j.data.site_xpos[tcp].copy())
                if k % (2 * a.vitesse) == 0:
                    r.update_scene(j.data, cam)
                    tracer(r.scene, pts, COULEURS[pol])
                    im = r.render().copy()
                    im[:112] = im[:112] // 3                      # bandeau sombre sous les textes
                    for i, (t, c) in enumerate([(qui, (255, 255, 255)), (f"calcul : {dt:.1f} s", (255, 255, 255))]):
                        cv2.putText(im, t, (16, 74 + 30 * i), 0, .68, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.putText(im, t, (16, 74 + 30 * i), 0, .68, c, 2, cv2.LINE_AA)
                    img.append(im)
                k += 1
        r.close()
        print("   ->", b["message"])
        fin_txt = f"REUSSI : cube a {b['erreur_depose_mm']:.0f} mm de la cible" if b["ok"] else "RATE"
        vues.append(img or [np.zeros((H, W, 3), np.uint8)])
        bilans.append((fin_txt, (90, 255, 90) if b["ok"] else (255, 90, 90)))
    os.makedirs(os.path.join(HERE, "videos"), exist_ok=True)
    nom = a.sortie or os.path.join(HERE, "videos", f"il_rl_{'reelle' + str(a.reelle) if a.reelle is not None else a.graine}.mp4")
    w = imageio.get_writer(nom, fps=FPS, codec="libx264", quality=7, macro_block_size=16)
    for k in range(max(map(len, vues)) + 2 * FPS):
        L = []
        for img, (t, c) in zip(vues, bilans):
            im = img[min(k, len(img) - 1)]
            if k >= len(img) - 1:
                im = im.copy()
                cv2.putText(im, t, (16, H - 24), 0, .75, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(im, t, (16, H - 24), 0, .75, c, 2, cv2.LINE_AA)
            L.append(im)
        im = np.hstack(L)
        cv2.putText(im, f"{titre} (simulation, x{a.vitesse})", (16, 34), 0, .7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, f"{titre} (simulation, x{a.vitesse})", (16, 34), 0, .7, (255, 255, 120), 2, cv2.LINE_AA)
        w.append_data(im)
    w.close()
    print("vidéo :", nom)


def fenetre(a):
    from mujoco import viewer
    j = P.JumeauPlanche()
    tcp = j.model.site("tcp").id
    print("Chargement des modèles...")
    P.prechauffer()
    with viewer.launch_passive(j.model, j.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [.42, 0, .22], 1.75, a.azimut, -28
        k = 0
        faites = 0
        while v.is_running() and faites < a.n:
            titre, q0, vrai, vu = charger(a, k)
            k += 1
            if a.debout and vrai[3]["posture"] != "debout":
                continue
            faites += 1
            print(f"\n=== scène {faites}/{a.n}, {titre} : planche {vrai[3]['posture']} ===")
            for pol in a.politiques:
                with v.lock():
                    v.user_scn.ngeom = 0
                    j.poser_planche(vrai[3])
                    j.poser_bras(q0)
                    j.poser_objets(vrai[0], vrai[1], vrai[2])
                    mujoco.mj_forward(j.model, j.data)
                v.sync()
                print(f"{NOMS[pol]} réfléchit...", flush=True)
                et, qui, dt, _ = planifier(vu, q0, pol)
                print(f"  {qui}  (calcul {dt:.1f} s)")
                if et is None:
                    continue
                g, pts, n, t0 = rejouer(j, q0, vrai[0], vrai[1], vrai[2], et), [], 0, time.time()
                while v.is_running():
                    try:
                        with v.lock():
                            next(g)
                            if n % 5 == 0:
                                pts.append(j.data.site_xpos[tcp].copy())
                                if len(pts) > 1:
                                    tracer(v.user_scn, pts[-2:], COULEURS[pol])
                    except StopIteration as fin:
                        print("  ->", fin.value["message"])
                        break
                    n += 1
                    if n % a.vitesse == 0:
                        v.sync()
                        time.sleep(max(0, t0 + n * .02 / a.vitesse - time.time()))
                if not v.is_running():
                    return
                time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graine", type=int, default=1000)
    ap.add_argument("--reelle", type=int)
    ap.add_argument("--politiques", nargs="+", default=["il", "rl"], choices=list(NOMS))
    ap.add_argument("--vitesse", type=int, default=2)
    ap.add_argument("--azimut", type=float, default=150)
    ap.add_argument("--n", type=int, default=3, help="nombre de scènes, puis le programme s'arrête")
    ap.add_argument("--debout", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--sortie")
    a = ap.parse_args()
    video(a) if a.video else fenetre(a)


if __name__ == "__main__":
    main()
