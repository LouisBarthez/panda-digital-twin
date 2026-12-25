"""v1, v2 et méthodes simples sur LES MÊMES objets (mêmes tirages, une seule décision par objet).

    python prise_rl/eval_v2.py --n 300
Jeux : simples (familles v1, formes nouvelles) ; mug (jamais vu par la v1, vu par la v2) ; spray et etoile (jamais vus
par aucune) ; reels (vrais objets scannés, marques jamais vues par aucune).
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np
import torch

from env_prise import Scene, z_prise
from eval_prise import hasard
from politique_prise import ANGLES, PolitiquePrise, prise_centre, prise_geometrique

HERE = os.path.dirname(os.path.abspath(__file__))
JEUX = {"simples": {}, "mug": {"famille": "mug"}, "spray_etoile": None, "reels": {"inedit": "reels"}}
METHODES = ("hasard", "centre", "geometrique", "v1", "v2")


def bloc(a):
    jeu, graines, m1, m2 = a
    torch.set_num_threads(1)
    pol, R = {"v1": PolitiquePrise(m1), "v2": PolitiquePrise(m2)}, []
    for g in graines:
        rng = np.random.default_rng(5 * 10 ** 8 + g)
        kw = JEUX[jeu] if JEUX[jeu] is not None else {"famille": ("spray", "etoile")[g // 2 % 2]}
        while True:
            try:
                s = Scene(rng, **kw)
            except Exception:
                continue
            if s.stable and s.centre is not None and (s.carte[0] > .012).sum() >= 6:
                break
        r = {"graine": g, "objet": s.famille}
        D = {"hasard": hasard(s.carte, rng), "centre": prise_centre(s.carte), "geometrique": prise_geometrique(s.carte)}
        D.update({k: p.classer(s.carte, 1)[0][:4] for k, p in pol.items()})
        for nom, dec in D.items():
            if dec is None:
                r[nom] = [0.0, "aucune prise trouvée"]
                continue
            i, j, an, p = dec
            xy, z = z_prise(s.carte, s.centre, i, j, p)
            r[nom] = list(s.essayer(xy, ANGLES[an], z))
        R.append(r)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--jeux", nargs="+", default=list(JEUX))
    ap.add_argument("--v1", default="prise_rl_v1.pt")
    ap.add_argument("--v2", default="prise_rl_v2.pt")
    a = ap.parse_args()
    B, f = {}, os.path.join(HERE, "resultats_v2.json")
    with mp.get_context("spawn").Pool(2) as pool:
        for jeu in a.jeux:
            R = sum(pool.map(bloc, [(jeu, list(range(k, a.n, 2)), a.v1, a.v2) for k in range(2)]), [])
            B[jeu] = R
            print(f"{jeu} ({len(R)} objets) : reposé dans la même position / au moins tenu")
            for nom in METHODES:
                x = np.array([r[nom][0] for r in R])
                p = (x >= 1).mean()
                print(f"  {nom:12s} {100 * p:5.1f} % (+/- {196 * np.sqrt(p * (1 - p) / len(x)):.0f}) / {100 * (x > 0).mean():5.1f} %", flush=True)
            json.dump(B, open(f, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
