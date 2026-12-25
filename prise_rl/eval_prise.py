"""Compare la politique RL aux références sur des objets jamais vus (une seule décision par objet).

    python prise_rl/eval_prise.py --n 300              familles d'entraînement, formes nouvelles
    python prise_rl/eval_prise.py --n 300 --inedit     familles jamais vues (mug, spray, étoile)
"""
import argparse
import json
import multiprocessing as mp
import os
from collections import defaultdict

import numpy as np
import torch

from env_prise import NA, PROFS, Scene, z_prise
from politique_prise import ANGLES, PolitiquePrise, candidats, prise_centre, prise_geometrique

HERE = os.path.dirname(os.path.abspath(__file__))


def hasard(carte, rng):
    ij = candidats(carte)
    i, j = ij[rng.integers(len(ij))]
    return int(i), int(j), int(rng.integers(NA)), int(rng.integers(len(PROFS)))


def bloc(args):
    graines, inedit, modele = args
    torch.set_num_threads(1)
    pol, R = PolitiquePrise(modele), []
    for g in graines:
        rng = np.random.default_rng(10 ** 8 + g)
        while True:
            try:
                s = Scene(rng, inedit=inedit)
            except Exception:
                continue
            if s.stable and s.centre is not None and (s.carte[0] > .012).sum() >= 6:
                break
        r = {"graine": g, "famille": s.famille}
        L = pol.classer(s.carte, 1)
        for nom, dec in (("hasard", hasard(s.carte, rng)), ("centre", prise_centre(s.carte)),
                         ("geometrique", prise_geometrique(s.carte)), ("rl", L[0][:4])):
            if dec is None:
                r[nom] = [0.0, "aucune prise trouvée"]
                continue
            i, j, a, p = dec
            xy, z = z_prise(s.carte, s.centre, i, j, p)
            r[nom] = list(s.essayer(xy, ANGLES[a], z))
        r["q"] = L[0][4]
        R.append(r)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--inedit", action="store_true")
    ap.add_argument("--modele", default="prise_rl.pt")
    a = ap.parse_args()
    with mp.get_context("spawn").Pool(2) as pool:
        R = sum(pool.map(bloc, [(list(range(k, a.n, 2)), a.inedit, a.modele) for k in range(2)]), [])
    json.dump(R, open(os.path.join(HERE, f"resultats_prise{'_inedit' if a.inedit else ''}.json"), "w"), ensure_ascii=False, indent=0)
    print(f"{len(R)} objets {'de familles JAMAIS VUES' if a.inedit else 'nouveaux'} : tenu et reposé debout / au moins tenu")
    fam = defaultdict(list)
    for r in R:
        fam[r["famille"]].append(r)
    for nom in ("hasard", "centre", "geometrique", "rl"):
        ok = np.array([r[nom][0] for r in R])
        det = "  ".join(f"{f} {100 * np.mean([r[nom][0] >= 1 for r in L]):.0f}" for f, L in sorted(fam.items()))
        print(f"  {nom:12s} {100 * (ok >= 1).mean():5.1f} % / {100 * (ok > 0).mean():5.1f} %   ({det})")


if __name__ == "__main__":
    main()
