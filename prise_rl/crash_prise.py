"""PARTIE 9 — Crash-test de la prise : à partir de quand ça casse ?

    python prise_rl/crash_prise.py --n 200 --coeurs 3
    python prise_rl/crash_prise.py --bilan

Vrais objets scannés jamais vus à l'entraînement, main seule. La décision est prise sur la photo normale, puis UNE chose est
dégradée pendant l'essai (tout le reste est normal). « normal » : frottement 1,0, 20 N, position exacte, comme dans toutes les mesures
précédentes. Le même objet et la même décision servent pour toutes les lignes.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np
import torch

from env_prise import Scene, ouverture, regler_contact, z_prise
from politique_prise import ANGLES, PolitiquePrise, prise_centre

HERE = os.path.dirname(os.path.abspath(__file__))
SORTIE = os.path.join(HERE, "resultats_crash_prise.json")
ESSAIS = {"normal": [{}],
          "frottement": [{"mu": v} for v in (.9, .7, .6, .5, .4, .3, .2)],
          "serrage (N), frottement 0,6": [{"mu": .6, "force": v} for v in (30, 15, 10, 5)],
          "erreur de position (mm)": [{"mm": v} for v in (3, 5, 8, 10, 15, 20, 30)],
          "erreur d'angle (degrés)": [{"deg": v} for v in (5, 10, 15, 20, 30)],
          "descend trop bas (+) ou trop haut (-) (mm)": [{"dz": v} for v in (-20, -10, -5, 5, 10)]}


def bloc(a):
    graines, modeles = a
    torch.set_num_threads(1)
    pol, R = {m: PolitiquePrise(f"prise_rl_{m}.pt") for m in modeles}, []
    for g in graines:
        rng = np.random.default_rng(6 * 10 ** 8 + g)
        while True:
            try:
                s = Scene(rng, inedit="reels", densite=float(rng.uniform(150, 600)))
            except Exception:
                continue
            if s.stable and s.centre is not None and (s.carte[0] > .012).sum() >= 6:
                break
        fr0, m = s.m.geom_friction.copy(), s.m
        doigts = {m.body(n).id for n in ("left_finger", "right_finger")}
        dirn, sg, r = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1]), {"g": g, "objet": s.famille}
        D = {"centre": prise_centre(s.carte), **{k: p.classer(s.carte, 1)[0][:4] for k, p in pol.items()}}
        for nom, (i, j, an, p) in D.items():
            xy, z = z_prise(s.carte, s.centre, i, j, p)
            r[nom] = {}
            for groupe, L in ESSAIS.items():
                for e in L:
                    m.geom_friction[:] = fr0
                    regler_contact(m, s.o, doigts, e.get("mu"), e.get("force", 20.0))
                    d = e.get("mm", 0) / 1000 * np.array([np.cos(dirn), np.sin(dirn)])
                    note, msg = s.essayer(xy + d, ANGLES[an] + sg * np.radians(e.get("deg", 0)), z - e.get("dz", 0) / 1000, ouverture=ouverture(p))
                    r[nom][json.dumps(e)] = [note, msg]
        R.append(r)
    return R


def bilan(R):
    M = [k for k in R[0] if k not in ("g", "objet")]
    print(f"{len(R)} essais, {len({r['objet'] for r in R})} objets : reposé correctement / au moins tenu\n{'':44s}" + "".join(f"{m:>18s}" for m in M))
    for groupe, L in ESSAIS.items():
        print(groupe)
        for e in L:
            v = str(list(e.values())[-1]) if e else ""
            print(f"  {v:>40s}  " + "".join(f"{100 * np.mean([r[m][json.dumps(e)][0] >= 1 for r in R]):10.0f} /{100 * np.mean([r[m][json.dumps(e)][0] > 0 for r in R]):3.0f} %" for m in M))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--coeurs", type=int, default=2)
    ap.add_argument("--modeles", nargs="+", default=["v4"])
    ap.add_argument("--sortie", default=SORTIE)
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.bilan:
        return bilan(json.load(open(a.sortie, encoding="utf-8")))
    R = []
    with mp.get_context("spawn").Pool(a.coeurs) as pool:
        for r in pool.imap_unordered(bloc, [([g], a.modeles) for g in range(a.n)] if a.n < 8 else [(list(range(k, min(k + 5, a.n))), a.modeles) for k in range(0, a.n, 5)]):
            R += r
            json.dump(sorted(R, key=lambda x: x["g"]), open(a.sortie, "w", encoding="utf-8"), ensure_ascii=False)
            print(len(R), "/", a.n, flush=True)
    bilan(R)


if __name__ == "__main__":
    main()
