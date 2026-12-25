"""Pick-and-place COMPLET en physique sur des scènes d'objets quelconques (jamais vues), sans planificateur.

    python scene_3d_rl/scene_objets.py 100            -> évaluation
    python scene_3d_rl/scene_objets.py --video 3 7    -> vidéo MP4 + GIF des scènes 3 et 7
"""
import json
import os
import sys

import mujoco
import numpy as np

from env_carte import OBS_Q, P                     # ajoute avec_obstacle/common au chemin
import twin_env  # noqa: E402
from eval_planche_rl import planifier_rl
from politique_carte import PolitiqueCarte
from decisions_planche import Generateur, executer
from twin_scene import HOME_Q, RED_PLANE, red_z

HERE = os.path.dirname(os.path.abspath(__file__))
COULEURS = [[.95, .60, .15, 1], [.45, .35, .75, 1], [.35, .60, .35, 1]]
# départ = pose perchée (celle de la photo D435) : la pince se met verticale en descendant un peu
DEPART = np.array([[x, y, z] for z in (-.18, -.10, -.26) for x in (0, -.10, .08) for y in (0, .12, -.12)])
LOIN = {"posture": "plat", "planche_xy": [0.55, -2.5], "planche_lacet": 0.0, "sur_chemin": False}


class EnvObjets(twin_env.TwinPlancheEnv):
    """TwinPlancheEnv où la planche est remplacée par des boîtes. Les toucher = échec."""

    def __init__(self, boites):
        base = twin_env.construire_spec

        def avec_objets():
            spec = base()
            for k, (x, y, lac, hx, hy, h) in enumerate(boites):
                a, b, _ = RED_PLANE
                qi, qz, q = np.array([1, b / 2, -a / 2, 0.]), np.array([np.cos(lac / 2), 0, 0, np.sin(lac / 2)]), np.zeros(4)
                mujoco.mju_mulQuat(q, qi / np.linalg.norm(qi), qz)
                c = spec.worldbody.add_body(name=f"objet{k}", quat=q, pos=[x - a * h / 2, y - b * h / 2, red_z(x, y) + h / 2 + 5e-4])
                c.add_geom(name=f"objet{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, h / 2], rgba=COULEURS[k % 3])
            return spec
        twin_env.construire_spec = avec_objets
        try:
            super().__init__()
        finally:
            twin_env.construire_spec = base
        self.objets_g = {self.model.geom(f"objet{k}").id: k for k in range(len(boites))}

    def contacts_interdits(self):
        out, m, ix = super().contacts_interdits(), self.model, self.ix
        for c in self.data.contact[:self.data.ncon]:
            for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if gb in self.objets_g and (m.geom_bodyid[ga] in ix.robot_b or ga == ix.cube_g):
                    out.append(f"{m.body(m.geom_bodyid[ga]).name} / objet {self.objets_g[gb] + 1}")
        return out


class GenerateurObjets(Generateur):
    """Poses clés vérifiées aussi contre les objets (segments verticaux de prise et de dépose)."""

    def __init__(self, pol):
        super().__init__()
        self.pol, self.boites = pol, None

    def poses_cles(self, det, q0, k):
        L, ob = self.pol.env.L, np.ascontiguousarray(self.boites, np.float64)
        q = np.ascontiguousarray(q0, np.float64)
        L.ec_scene(0, len(ob), P(ob), P(q), P(q), 0.0, 0.0)
        depart = self._poses(det, q0)[0]["depart"]
        rng = np.random.default_rng(k)
        # plusieurs postures du coude : la première libre d'objets sur la descente ET la dépose
        for g in [q0, HOME_Q] + [HOME_Q + rng.uniform(-.6, .6, 7) * [1, .5, 1, .5, 1, .5, 0] for _ in range(6)]:
            pc = super().poses_cles(det, g, k)
            if pc is not None and all(L.ec_loin_objets(0, P(np.ascontiguousarray(x, np.float64)))
                                      for x in pc["descente"] + pc["depose"]):
                pc["P"]["depart"] = depart
                return pc
        return None


def tirer(pol, graine):
    """Scène d'essai du même générateur que l'entraînement, graines jamais vues, chemin direct bloqué."""
    pol.env.L.ec_facile(0.0)
    pol.env.L.ec_reset(0, 2 * 10 ** 7 + graine)
    s = pol.env.etat(0)
    # au départ du transport la pince est au-dessus du cube ; sinon (phase d'approche) scène ignorée
    if s["p"][2] - red_z(*s["p"][:2]) > 0.1:
        return None
    # lacet du cube : celui pour lequel une prise est libre au-dessus des objets (scène faisable)
    phi0 = np.degrees(np.arctan2(pol.R_bas[1, 1], pol.R_bas[0, 1]))
    return {"cube_xy": s["p"][:2].tolist(), "cube_lacet_deg": float((np.degrees(s["ang"]) + phi0) % 90), "cible_xy": s["but"][:2].tolist(),
            **LOIN}, s["ob"].copy()


def jouer(pol, gen, graine, image=None):
    t = tirer(pol, graine)
    if t is None:
        return None
    sc, boites = t
    env = EnvObjets(boites)
    env.reset(seed=graine, options={"scene": sc, "q0": OBS_Q})
    det = env.detection()
    rng = np.random.default_rng(graine)
    vues = boites.copy()
    vues[:, :2] += rng.normal(0, 0.003, (len(boites), 2))     # erreur de perception, comme la planche
    vues[:, 2] += rng.normal(0, np.radians(1.5), len(boites))
    gen.boites = vues
    plan, msg = planifier_rl(pol, gen, det, env.q_cmd.copy(), vues, DEPART)
    if image is not None:
        pas = env.step

        def step(a):
            r = pas(a)
            image(env)
            return r
        env.step = step
    r = executer(env, plan)
    r.update(graine=graine, n=len(boites), h_max=float(boites[:, 5].max()), message=msg)
    return r


def main():
    pol = PolitiqueCarte()
    gen = GenerateurObjets(pol)
    if "--video" in sys.argv:
        import cv2
        for g in sys.argv[sys.argv.index("--video") + 1:]:
            ims, rend = [], []

            def image(env):
                if not rend:
                    rend.append(mujoco.Renderer(env.model, 480, 720))
                    cam = mujoco.MjvCamera()
                    cam.lookat, cam.distance, cam.azimuth, cam.elevation = [.45, 0, .15], 1.65, 150, -32
                    rend.append(cam)
                if env.steps % 2 == 0:
                    rend[0].update_scene(env.data, rend[1])
                    ims.append(rend[0].render()[:, :, ::-1].copy())
            r = jouer(pol, gen, int(g), image)
            print(g, r)
            w = cv2.VideoWriter(os.path.join(HERE, f"scene_{g}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (720, 480))
            for im in ims:
                w.write(im)
            w.release()
        return
    n, R, g = int(sys.argv[1]) if len(sys.argv) > 1 else 100, [], 0
    while len(R) < n:
        r = jouer(pol, gen, g)
        g += 1
        if r is not None:
            R.append(r)
            if not r["succes"]:
                print(r["graine"], "ECHEC", r["message"], r["collision"], flush=True)
    json.dump(R, open(os.path.join(HERE, "resultats_objets.json"), "w"), indent=0)
    ok = sum(r["succes"] for r in R)
    print(f"{ok}/{n} réussis, {sum(bool(r['collision']) for r in R)} collisions, {sum(not r['plan'] for r in R)} sans plan sûr")
    for k in (1, 2, 3):
        L = [r for r in R if r["n"] == k]
        print(f"  {k} objet(s) : {sum(r['succes'] for r in L)}/{len(L)}")


if __name__ == "__main__":
    main()
