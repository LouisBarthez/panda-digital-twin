"""Versions du RL et méthodes simples sur LES MÊMES objets (mêmes tirages, une seule décision par objet, même lâcher doux).

    python prise_rl/eval_v3.py --n 300
    --jeux reels_app : vrais objets d'ENTRAÎNEMENT, pour les réglages ; ne pas citer comme résultat
Jeux : simples (formes nouvelles) ; mug (famille vue à l'entraînement) ; spray et etoile (jamais vus) ; reels (vrais
objets scannés, marques jamais vues).
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np
import torch

from env_prise import Scene, ouverture, z_prise
from politique_prise import ANGLES, PolitiquePrise, prise_centre, prise_geometrique

HERE = os.path.dirname(os.path.abspath(__file__))
JEUX = {"simples": {}, "mug": {"famille": "mug"}, "spray_etoile": None, "reels": {"inedit": "reels"}, "reels_app": {"inedit": "reels_app"}}


def bloc(a):
    jeu, graines, modeles, mu_reel = a
    torch.set_num_threads(1)
    pol, R = {m: PolitiquePrise("+".join(f"prise_rl_{x}.pt" for x in m.split("+"))) for m in modeles}, []
    for g in graines:
        rng = np.random.default_rng(5 * 10 ** 8 + g)
        kw = JEUX[jeu] if JEUX[jeu] is not None else {"famille": ("spray", "etoile")[g // 2 % 2]}
        while True:
            try:
                s = Scene(rng, mu_reel=mu_reel, **kw)
            except Exception:
                continue
            if s.stable and s.centre is not None and (s.carte[0] > .012).sum() >= 6:
                break
        r = {"graine": g, "objet": s.famille}
        D = {"centre": prise_centre(s.carte), "geometrique": prise_geometrique(s.carte)}
        D.update({k: p.classer(s.carte, 1)[0][:4] for k, p in pol.items()})
        for nom, dec in D.items():
            if dec is None:
                r[nom] = [0.0, "aucune prise trouvée"]
                continue
            i, j, an, p = dec
            xy, z = z_prise(s.carte, s.centre, i, j, p)
            r[nom] = list(s.essayer(xy, ANGLES[an], z, ouverture=ouverture(p)))
        R.append(r)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--jeux", nargs="+", default=["simples", "mug", "spray_etoile", "reels"])
    ap.add_argument("--modeles", nargs="+", default=["v2", "v3"], help="v3 -> prise_rl_v3.pt ; v4+v5 -> moyenne des deux")
    ap.add_argument("--sortie", default="resultats_v3.json")
    ap.add_argument("--debut", type=int, default=0, help="premier tirage (0 à 599 déjà utilisés pour choisir la v4)")
    ap.add_argument("--mu-reel", action="store_true", help="frottement de 0,4 à 0,9 réellement appliqué (PARTIE 10)")
    ap.add_argument("--coeurs", type=int, default=2)
    a = ap.parse_args()
    B, f = {}, os.path.join(HERE, a.sortie)
    with mp.get_context("spawn").Pool(a.coeurs) as pool:
        for jeu in a.jeux:
            R = sum(pool.map(bloc, [(jeu, list(range(a.debut + k, a.debut + a.n, 20)), a.modeles, a.mu_reel) for k in range(20)]), [])
            B[jeu] = R
            print(f"{jeu} ({len(R)} objets) : reposé dans la même position / au moins tenu")
            for nom in ("centre", "geometrique", *a.modeles):
                x = np.array([r[nom][0] for r in R])
                p = (x >= 1).mean()
                print(f"  {nom:12s} {100 * p:5.1f} % (+/- {196 * np.sqrt(p * (1 - p) / len(x)):.0f}) / {100 * (x > 0).mean():5.1f} %", flush=True)
            json.dump(B, open(f, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
