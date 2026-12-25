"""Pick-and-place COMPLET (physique MuJoCo) sur les 91 scènes de la planche, avec la politique RL carte.

La politique fait l'approche ET le transport ; aucun planificateur de secours. Elle n'est pas informée
qu'il s'agit d'une planche : elle ne reçoit que la carte des hauteurs.
    python scene_3d_rl/eval_planche_rl.py
"""
import json
import os
import sys
import time

import mujoco
import numpy as np

from politique_carte import PolitiqueCarte
from decisions_planche import Generateur, executer
from eval_planche import scenes_eval
from expert_planche import LARGEUR_CUBE, LARGEUR_OUVERTE
from twin_env import TwinPlancheEnv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jumeau"))
from planif_planche import lisser_plan  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DECALAGES = np.array([[0, 0, 0], [0, 0, .08], [-.08, 0, 0], [0, .10, 0], [0, -.10, 0], [-.08, .10, .05], [-.08, -.10, .05],
                      [-.15, 0, .05], [0, .20, 0], [0, -.20, 0]])
TAILLE = {"plat": (.2679, .05, .03), "tranche": (.2679, .015, .10), "debout": (.05, .015, .5358)}


def tours_pince(gen, det, q0):
    """Rotation de pince (degrés) à faire depuis la VRAIE pose de départ pour chaque orientation."""
    pl = gen.pl
    pl._poser_bras(np.asarray(q0, float), LARGEUR_OUVERTE)
    mujoco.mj_kinematics(pl.model, pl.data)
    M = pl.data.site_xmat[pl.ix.tcp].reshape(3, 3) @ pl.R_bas.T
    b = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    return [abs((a - b + 180) % 360 - 180) for a in gen.angles_pince(det)]


def poignet_a_faire(gen, det, q0):
    """Rotation réelle de l'axe 7 (rad) entre le départ et la prise, pour chaque orientation de pince. L'épaule tourne
    aussi : la pince la moins tournée dans la pièce n'est pas toujours celle qui tourne le moins le poignet."""
    pl = gen.pl
    P, _ = gen._poses(det, q0)
    out = []
    for a in gen.angles_pince(det):
        q, ok = pl.ik(P["dessus_cube"], pl.R_pince(np.radians(a)), q0, q_ref=q0)
        out.append(abs(q[6] - q0[6]) if ok else 9.0)
    return out


def planifier_rl(pol, gen, det, q0, boites, decalages=DECALAGES, moins_tourne=True, carte=None):
    """Plan complet (format expert_planche) : poses clés du générateur + trajets de la politique RL.
    moins_tourne=False : ancien ordre des orientations (comparées à home au lieu du départ), pour mesurer.
    carte : carte des hauteurs réelle (carte_reelle.py), sinon simulée à partir des boîtes."""
    pl = gen.pl
    pl.poser_scene(det)
    pl.porte = None
    raison = "aucune prise ou dépose accessible"
    angles = gen.angles_pince(det)
    tours = poignet_a_faire(gen, det, q0) if moins_tourne else [abs(a) for a in angles]
    for k in sorted(range(len(angles)), key=lambda j: tours[j]):
        pl.poser_scene(det)
        pl.porte = None
        pc = gen.poses_cles(det, q0, k)
        if pc is None:
            continue
        d, dp, ang = pc["descente"], pc["depose"], np.radians(angles[k])
        l_pr, l_la = pc["l_prise"], pc["l_lacher"]     # 80 mm, ou 62 mm si un doigt gênerait près de la planche
        # mettre la pince à la verticale et dans la bonne orientation, sur place ou un peu à côté
        qr = None
        for dp_ in decalages:
            q, ok = pl.ik(pc["P"]["depart"] + dp_, pc["R"], q0, q_ref=q0)
            if ok and pl.segment_libre(q0, q, l_pr):
                qr = q
                break
        if qr is None:
            raison = "rotation de la pince au départ impossible"
            continue
        libre = lambda tr: all(pl.segment_libre(a, b, l_pr) for a, b in zip(tr[:-1], tr[1:]))  # noqa: E731
        app, i1 = pol.trajet(boites, qr, d[0], ang, valide=libre, carte=carte)
        if app is None:
            raison = "approche : " + i1["raison"]
            continue
        tenu = None
        if pc.get("decalage"):                        # cube tenu un peu décalé : trajet revérifié avec sa vraie position
            def tenu(t):
                pl.porte = pc["porte"]
                ok = all(pl.segment_libre(a, b, LARGEUR_CUBE) for a, b in zip(t[:-1], t[1:]))
                pl.porte = None
                return ok
        tr, i2 = pol.trajet(boites, d[0], dp[0], ang, valide=tenu, carte=carte)
        if tr is None:
            raison = "transport : " + i2["raison"]
            continue
        ch = lambda nom, q, l: {"type": "chemin", "nom": nom, "q": list(q), "largeur": l}  # noqa: E731, E741
        plan = [{"type": "ouvrir", "largeur": l_pr}, ch("approche", [q0, *app], l_pr), ch("descente", d, l_pr),
                {"type": "saisir"}, ch("montee", d[::-1], LARGEUR_CUBE), ch("transport", tr, LARGEUR_CUBE),
                ch("depose", dp, LARGEUR_CUBE), {"type": "ouvrir", "largeur": l_la}, ch("remontee", dp[::-1], l_la)]
        if moins_tourne:                              # poignet lissé et dépose libre, revérifiés (jumeau/planif_planche.py)
            plan = lisser_plan(gen, plan, det)
        return plan, f"essais {i1['essai']}/{i2['essai']}"
    return None, raison


def boites_planche(det):
    c = det["planche_centre"]
    return np.array([[c[0], c[1], det["planche_lacet"], *TAILLE[det["posture"]]]])


def main():
    pol, gen, env, R = PolitiqueCarte(), Generateur(), TwinPlancheEnv(), []
    for seed, sc in scenes_eval(100):
        env.reset(seed=seed, options={"scene": sc["scene"], "q0": sc["q0"]})
        det, q0, t = env.detection(), env.q_cmd.copy(), time.time()
        plan, msg = planifier_rl(pol, gen, det, q0, boites_planche(det))
        dt = time.time() - t
        r = executer(env, plan)
        r.update(seed=seed, posture=sc["scene"]["posture"], sur_chemin=sc["scene"]["sur_chemin"], message=msg, plan_s=dt)
        R.append(r)
        if not r["succes"]:
            print(seed, r["posture"], "chemin" if r["sur_chemin"] else "ailleurs", "ECHEC", msg, r["collision"], flush=True)
    json.dump(R, open(os.path.join(HERE, "resultats_planche_rl.json"), "w"), indent=0)
    print(f"\n{sum(r['succes'] for r in R)}/{len(R)} réussis, {sum(bool(r['collision']) for r in R)} collisions, "
          f"calcul médian {np.median([r['plan_s'] for r in R]):.2f} s, max {max(r['plan_s'] for r in R):.1f} s")
    for po in TAILLE:
        for ch in (True, False):
            L = [r for r in R if r["posture"] == po and r["sur_chemin"] == ch]
            print(f"  {po:8s} {'sur le chemin' if ch else 'ailleurs':14s} {sum(r['succes'] for r in L)}/{len(L)}")


if __name__ == "__main__":
    main()
