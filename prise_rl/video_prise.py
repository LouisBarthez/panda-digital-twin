"""Vidéo : le Panda complet prend des objets jamais vus, choisis par la politique RL.   python prise_rl/video_prise.py"""
import os
import subprocess

import cv2
import mujoco
import numpy as np

from env_prise import Scene
from eval_bras import OBS_Q, BrasObjet, choisir
from politique_prise import PolitiquePrise

HERE = os.path.dirname(os.path.abspath(__file__))
L, H = 960, 720


def main(graines=((3, "bouteille"), (5, "L"), (11, "spray"), (7, "etoile"), (21, "pile"), (4, "mug"))):
    pol = PolitiquePrise()
    sortie = os.path.join(HERE, "prise_rl.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{L}x{H}", "-r", "25", "-i", "-",
                           "-pix_fmt", "yuv420p", "-crf", "24", sortie], stdin=subprocess.PIPE)
    for g, fam in graines:
        s = Scene(np.random.default_rng(g), famille=fam)
        if not s.stable or s.centre is None:
            continue
        b = BrasObjet(s)
        for k in range(b.m.ngeom):
            if b.m.geom_bodyid[k] == b.o:
                b.m.geom_rgba[k] = [.1, .45, .85, 1]
        b.m.vis.global_.offwidth, b.m.vis.global_.offheight = L, H
        pl = choisir(pol, s, b)
        if pl is None:
            continue
        r = mujoco.Renderer(b.m, H, L)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [.45, 0, .22], 1.55, 145, -22
        n, texte = [0], [""]

        def image():
            n[0] += 1
            if n[0] % 6:                                # 10 ms par appel -> 25 images/s à vitesse x1,5
                return
            r.update_scene(b.d, cam)
            im = r.render()[:, :, ::-1].copy()
            cv2.putText(im, f"{fam}" + ("  (famille jamais vue)" if fam in ("spray", "etoile") else ""), (20, 42), 0, 1.0, (255, 255, 255), 5)
            cv2.putText(im, f"{fam}" + ("  (famille jamais vue)" if fam in ("spray", "etoile") else ""), (20, 42), 0, 1.0, (30, 30, 30), 2)
            if texte[0]:
                cv2.putText(im, texte[0], (20, H - 24), 0, .8, (255, 255, 255), 5)
                cv2.putText(im, texte[0], (20, H - 24), 0, .8, (30, 30, 30), 2)
            ff.stdin.write(im.tobytes())
        res = b.executer(pl, image=image)
        texte[0] = res[1].encode("ascii", "ignore").decode()
        n[0] = 5
        for _ in range(150):
            image()
        print(fam, res)
        r.close()
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
