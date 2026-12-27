"""PARTIE 8 — L'écart entre IL et RL est-il un coup de chance ? Même entraînement refait avec d'autres tirages au hasard.

    python scene_3d_rl/graines.py --entrainer 2 3 4 5 --paralleles 4     entraîne IL et RL (graines/il_2.pt, graines/rl_2.pt...)
    python scene_3d_rl/graines.py --evaluer                              un essai, 4096 scènes, les mêmes pour tous
    python scene_3d_rl/graines.py --bilan

La graine 1 = les réseaux d'origine (il_libre.pt et rl_libre.pt). Les autres reprennent la même recette :
  IL : 8000 démonstrations, puis 4 tours de DAgger de 2500 épisodes, SANS limite de temps ;
  RL : 491 520 pas, puis 409 600 pas avec plus de planches debout.
Un entraînement interrompu recommence du début ; un entraînement fini n'est pas refait.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "graines")
SORTIE = os.path.join(HERE, "resultats_graines.json")


def recette(algo, g):
    if algo == "rl":
        return [["train_rl_libre.py", "--pas", "6e6", "--arret", "491520", "--yeux", "rl_carte_v2.pt", "--graine", str(100 + g),
                 "--sortie", f"graines/rl_{g}_a.pt"],
                ["train_rl_libre.py", "--pas", "4e6", "--arret", "409600", "--depart", f"graines/rl_{g}_a.pt", "--facile", "0.15", "--debout", "0.5",
                 "--lr", "3e-4", "--graine", str(200 + g), "--sortie", f"graines/rl_{g}_b.pt"]]
    return [["train_il_libre.py", "--minutes", "9999", "--demos", "8000", "--episodes", "2500", "--graine", str(100 + g), "--sortie", f"graines/il_{g}_b.pt"]]


def un(algo, g):
    """Un entraînement complet ; le fichier final n'apparaît qu'à la fin."""
    t = time.time()
    for c in recette(algo, g):
        with open(os.path.join(D, f"{algo}_{g}.log"), "a", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, os.path.join(HERE, c[0]), *c[1:]], stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(HERE))
        if r.returncode:
            return print(f"[ERREUR] {algo} {g}, voir graines/{algo}_{g}.log", flush=True)
    os.replace(os.path.join(D, f"{algo}_{g}_b.pt"), os.path.join(D, f"{algo}_{g}.pt"))
    print(f"{algo} graine {g} fini en {(time.time() - t) / 60:.0f} min", flush=True)


def entrainer(graines, n):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(D, exist_ok=True)
    T = [(a, g) for a in ("rl", "il") for g in graines if not os.path.exists(os.path.join(D, f"{a}_{g}.pt"))]
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda x: un(*x), T))


def evaluer(n):
    import torch
    from env_libre import EnvLibre
    from eval_un_essai import jouer
    from train_il_libre import agir
    from train_rl_libre import ReseauLibre
    env = EnvLibre(256, 1)
    env.L.ec_facile(0.0, 0.45, 0.4)
    R = json.load(open(SORTIE)) if os.path.exists(SORTIE) else {}
    for algo in ("il", "rl"):
        for g in range(1, 20):
            f = os.path.join(HERE, f"{algo}_libre.pt") if g == 1 else os.path.join(D, f"{algo}_{g}.pt")
            if not os.path.exists(f) or f"{algo}_{g}" in R:
                continue
            net = ReseauLibre()
            net.load_state_dict(torch.load(f))
            R[f"{algo}_{g}"] = [int(x) for x in jouer(env, agir(net.eval()), n)[0]]
            json.dump(R, open(SORTIE, "w"))
    bilan()


def bilan():
    import numpy as np
    R = json.load(open(SORTIE))
    P = {}
    for algo in ("il", "rl"):
        P[algo] = 100 * np.array([np.mean(v) for k, v in sorted(R.items()) if k.startswith(algo)])
        p = P[algo]
        print(f"{algo.upper()} : {len(p)} entraînements, " + ", ".join(f"{x:.1f}" for x in p)
              + f"   moyenne {p.mean():.1f} %, écart-type {p.std(ddof=1):.2f}, de {p.min():.1f} à {p.max():.1f}")
    print(f"pire RL {P['rl'].min():.1f} %, meilleur IL {P['il'].max():.1f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrainer", nargs="+", type=int)
    ap.add_argument("--paralleles", type=int, default=4)
    ap.add_argument("--evaluer", action="store_true")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.entrainer:
        entrainer(a.entrainer, a.paralleles)
    if a.evaluer:
        evaluer(a.n)
    elif a.bilan:
        bilan()
