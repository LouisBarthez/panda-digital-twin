"""Politique RL sur de VRAIES photos D435 (pas de robot) : transport d'un cube à travers la scène perçue.

Pour chaque photo, N paires (cube, cible) tirées sur la table, dont la ligne droite est bloquée par les
objets réels. La politique reçoit la carte des hauteurs réelle. Les trajets sont vérifiés dans le jumeau
(boîtes détectées + 2 cm) et, pour le spray, contre le nuage de points réel des 6 vues (indépendant).
    python scene_3d_rl/eval_reel.py --n 60 capture1.npz capture2.npz ...
"""
import argparse
import json
import os
import time

import mujoco
import numpy as np

from carte_reelle import NX, NY, lire_capture
from env_carte import P, EnvCarte
from politique_carte import PolitiqueCarte
from twin_env import Indices, construire_spec
from twin_scene import CUBE_HALF, HOME_Q, TARGET_H, red_z

HERE = os.path.dirname(os.path.abspath(__file__))
H = 0.0655              # tcp au-dessus de l'objet posé : +5 mm + 6 cm de survol


class NuageReel:
    """Distance bras <-> points réels d'un scan (nuage_fusion.ply), sans passer par les boîtes."""

    def __init__(self, ply, voxel=0.008):
        with open(ply) as f:
            L = f.read().split("end_header\n")[1].split("\n")
        P_ = np.array([[float(v) for v in x.split()[:3]] for x in L if x.strip()])
        P_ = P_[P_[:, 2] - red_z(P_[:, 0], P_[:, 1]) > 0.02]
        _, i = np.unique(np.floor(P_ / voxel).astype(int), axis=0, return_index=True)
        self.pts = P_[i]
        spec = construire_spec()
        for k, p in enumerate(self.pts):
            spec.worldbody.add_geom(name=f"pt{k}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001, 0, 0], pos=p, margin=0.08,
                                    contype=1, conaffinity=1)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.ix = Indices(self.m)
        self.d.mocap_pos[self.ix.pl_mocap] = [0, 0, -9]
        self.g = {self.m.geom(f"pt{k}").id for k in range(len(self.pts))}

    def dist_min(self, tr, pas=0.02):
        m, d, ix, best = self.m, self.d, self.ix, 0.08
        for a, b in zip(tr[:-1], tr[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / pas)))
            for k in range(n + 1):
                d.qpos[ix.qadr] = a + (b - a) * k / n
                d.qpos[ix.f1] = d.qpos[ix.f2] = 0.02
                mujoco.mj_kinematics(m, d)
                R = d.site_xmat[ix.tcp].reshape(3, 3)
                pc = d.site_xpos[ix.tcp] + R @ [0, 0, 0.005]
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, R.ravel())
                d.qpos[ix.cube_q:ix.cube_q + 7] = np.r_[pc, q]
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                for i in range(d.ncon):
                    c = d.contact[i]
                    g1, g2 = c.geom1, c.geom2
                    if (g1 in self.g) != (g2 in self.g):
                        o = g2 if g1 in self.g else g1
                        if m.geom_bodyid[o] in ix.robot_b or o == ix.cube_g:
                            best = min(best, c.dist)
        return best


def tirages(pol, pl, boites, n, rng):
    """n couples (q au-dessus du cube, q au-dessus de la cible, angle) dont la ligne droite est bloquée."""
    out, essais = [], 0
    while len(out) < n and essais < 4000:
        essais += 1
        c, t = rng.uniform([.38, -.30], [.70, .30]), rng.uniform([.38, -.30], [.70, .30])
        if np.linalg.norm(c - t) < .12:
            continue
        ang = rng.uniform(-45, 45) * np.pi / 180
        R = pl.R_pince(ang)
        qa, ok1 = pl.ik(np.r_[c, red_z(*c) + CUBE_HALF + H], R, HOME_Q)
        qb, ok2 = pl.ik(np.r_[t, red_z(*t) + TARGET_H + CUBE_HALF + .004 + H], R, qa, q_ref=qa)
        if not (ok1 and ok2):
            continue
        ob = np.ascontiguousarray(boites)
        if not pol.env.L.ec_scene(0, len(ob), P(ob), P(qa), P(qb), float(ang), 0.0):
            continue
        if pol.env.L.ec_direct(0):
            continue
        out.append((qa, qb, ang))
    return out, essais


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--nuage", help="nuage_fusion.ply du même objet, à la même place (vérification indépendante)")
    a = ap.parse_args()
    from expert_planche import Planificateur
    pol, pl, bilan = PolitiqueCarte(), Planificateur(0), []
    nuage = NuageReel(a.nuage) if a.nuage else None
    for f in a.captures:
        carte, boites, info = lire_capture(f)
        nom = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
        b3 = boites[:3]
        S, essais = tirages(pol, pl, b3, a.n, np.random.default_rng(0))
        if not S:
            print(nom, ": la ligne droite n'est jamais bloquée (objets trop bas), rien à contourner", flush=True)
            continue
        pol.env.L.ec_scene(0, len(b3), P(np.ascontiguousarray(b3)), P(S[0][0]), P(S[0][1]), 0.0, 0.0)
        sim = pol.env.obs()[0][0].copy()
        deux = (carte[1] == 0) & (sim[1] == 0)
        dif = np.abs(carte[0] - sim[0])[deux]
        r = {"capture": nom, "n": len(S), "accord_1cm_pct": 100 * float((dif < .01).mean()),
             "cases_differentes": int((dif >= .02).sum()), "vu_reel_pct": 100 * float(1 - carte[1].mean()),
             "vu_sim_pct": 100 * float(1 - sim[1].mean())}
        for mode, c in (("carte réelle", carte), ("carte simulée", None)):
            ok, prem, temps, dist = 0, 0, [], []
            for qa, qb, ang in S:
                t = time.time()
                tr, i = pol.trajet(b3, qa, qb, ang, carte=c)
                temps.append(time.time() - t)
                ok += tr is not None
                prem += tr is not None and i["essai"] == 1
                if tr is not None and nuage is not None:
                    dist.append(nuage.dist_min(tr))
            r[mode] = {"reussis": ok, "premier_essai": prem, "ms_median": 1000 * float(np.median(temps))}
            if dist:
                r[mode].update(dist_nuage_min_mm=1000 * min(dist), touche_nuage=int(sum(x < 0 for x in dist)),
                               moins_de_1cm=int(sum(x < .01 for x in dist)))
        bilan.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(bilan, open(os.path.join(HERE, "resultats_reel" + ("_spray" if a.nuage else "") + ".json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
