"""PARTIE 5 — Politiques « bras libre » (RL et IL) sur de VRAIES photos D435 du labo (pas de robot).

    python scene_3d_rl/eval_reel_libre.py                 -> les 4 photos ci-dessous, 60 trajets par photo et par phase

Pour chaque photo : des couples (cube, cible) virtuels tirés sur la table, gardés seulement si la ligne droite est
bloquée par le vrai objet. Deux phases : approche (pose perchée -> au-dessus du cube) et transport (cube tenu).
La politique voit soit la carte de la VRAIE photo, soit la carte simulée du même objet : si les scores sont les mêmes,
la vraie photo ne la trouble pas. Les trajets sont vérifiés dans le jumeau (boîtes détectées sur la photo + 2 cm) et, pour
le spray, contre le nuage de points réel des 6 vues, qui ne dépend pas de ces boîtes.
"""
import argparse
import json
import os

import numpy as np
import torch

from carte_reelle import RACINE, lire_capture
from env_libre import OBS_Q, P
from eval_reel import H, NuageReel
from politique_libre import PolitiqueLibre
from twin_scene import CUBE_HALF, HOME_Q, TARGET_H, red_z

HERE = os.path.dirname(os.path.abspath(__file__))
SPRAY = os.path.join(RACINE, "scene_3d", "scans", "2026-11-27_18-01-12")
PHOTOS = {"spray": (os.path.join(SPRAY, "vue_00.npz"), os.path.join(SPRAY, "nuage_fusion.ply")),
          **{f"planche {k}": (os.path.join(RACINE, "perception", "captures_planche", f"0{k}_d435.npz"), None) for k in (1, 2, 3)}}


def tirages(env, pl, boites, n, rng, tenu):
    """n couples (posture de départ, posture d'arrivée, cube) que la ligne droite ne relie pas."""
    out, ob = [], np.ascontiguousarray(boites)
    for _ in range(6000):
        if len(out) == n:
            break
        c, t = rng.uniform([.38, -.30], [.70, .30]), rng.uniform([.38, -.30], [.70, .30])
        R = pl.R_pince(np.radians(rng.uniform(-45, 45)))
        qa, ok1 = pl.ik(np.r_[c, red_z(*c) + CUBE_HALF + H], R, OBS_Q if not tenu else HOME_Q)
        qb, ok2 = pl.ik(np.r_[t, red_z(*t) + TARGET_H + CUBE_HALF + .004 + H], R, qa, q_ref=qa)
        if not (ok1 and ok2) or np.linalg.norm(c - t) < .12:
            continue
        q0, q1 = (qa, qb) if tenu else (OBS_Q, qa)
        q0, q1 = np.ascontiguousarray(q0, float), np.ascontiguousarray(q1, float)
        if env.L.ec_scene(0, len(ob), P(ob), P(q0), P(q1), P(c), int(tenu), 0.0) != 1 or env.L.ec_direct(0):
            continue
        out.append((q0, q1, c))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--modeles", nargs="+", default=["rl_libre.pt", "il_libre.pt"])
    a = ap.parse_args()
    from expert_planche import Planificateur
    torch.set_num_threads(1)
    pl, bilan = Planificateur(0), []
    pol = {}
    env = None
    for m in a.modeles:
        pol[m] = PolitiqueLibre(m, env=env)
        env = pol[m].env
    for nom, (photo, ply) in PHOTOS.items():
        carte, boites, info = lire_capture(photo)
        boites, nuage = boites[:3], NuageReel(ply) if ply else None
        print(f"\n{nom} : {len(boites)} objet(s), hauteur {[round(float(100 * b[5])) for b in boites]} cm, "
              f"cases vues {100 * (1 - carte[1].mean()):.0f} %", flush=True)
        for tenu in (0, 1):
            S = tirages(env, pl, boites, a.n, np.random.default_rng(tenu), tenu)
            phase = "transport" if tenu else "approche"
            if not S:
                print(f"  {phase} : la ligne droite n'est jamais bloquée")
                continue
            for m in a.modeles:
                r = {"photo": nom, "phase": phase, "modele": m, "n": len(S)}
                for vue, c in (("reelle", carte), ("simulee", None)):
                    T = [pol[m].trajet(boites, q0, q1, cu, tenu, carte=c) for q0, q1, cu in S]
                    ok = [t[0] is not None for t in T]
                    r[vue] = [bool(x) for x in ok]
                    r[vue + "_1er_essai"] = [bool(o and t[1] == 1) for o, t in zip(ok, T)]
                    if nuage and tenu and c is not None:
                        r["distance_mm"] = [round(1000 * float(nuage.dist_min(t[0])), 1) for t, o in zip(T, ok) if o]
                bilan.append(r)
                d = f" ; au plus près des points réels : {min(r['distance_mm']):.0f} mm" if r.get("distance_mm") else ""
                print(f"  {phase:9s} {m:13s} vraie photo {sum(r['reelle'])}/{len(S)} (1er essai {sum(r['reelle_1er_essai'])})  |  "
                      f"carte simulée {sum(r['simulee'])}/{len(S)} (1er essai {sum(r['simulee_1er_essai'])}){d}", flush=True)
    json.dump(bilan, open(os.path.join(HERE, "resultats_reel_libre.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
