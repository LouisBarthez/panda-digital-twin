"""PARTIE 4 — Le réseau tout seul : UN essai, meilleur choix à chaque pas, sans vérification ni reprise par le jumeau.

    python scene_3d_rl/eval_un_essai.py --n 4096

Mêmes scènes pour toutes les méthodes (tirage de l'entraînement, graines jamais vues, ligne droite toujours bloquée).
C'est la mesure la plus directe de ce qu'un réseau a appris : dans la chaîne complète, 8 essais vérifiés cachent ses erreurs.
"""
import argparse
import json
import os

import numpy as np
import torch

from env_libre import EnvLibre
from train_il_libre import agir
from train_rl_libre import ReseauLibre

HERE = os.path.dirname(os.path.abspath(__file__))


def jouer(env, f, n):
    ok, lon, vus = [], [], 0
    while vus < n:
        for i in range(env.n):
            env.L.ec_reset(i, 6 * 10 ** 8 + vus + i)
        env.obs()
        vivant, r, l = np.ones(env.n, bool), np.zeros(env.n, bool), np.zeros(env.n)
        while vivant.any():
            a = f(env.c, env.v, env.m)
            for i in np.flatnonzero(vivant):
                c = env.L.ec_un(int(i), int(a[i]), .02)
                if c in (1, 3):
                    vivant[i], r[i], l[i] = False, c == 1, env.etat(int(i))["lon"]
            env.obs()
        ok += r.tolist()
        lon += l.tolist()
        vus += env.n
    return np.array(ok), np.array(lon)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4096)
    a = ap.parse_args()
    env = EnvLibre(256, 1)
    env.L.ec_facile(0.0, 0.45, 0.4)
    rng, R = np.random.default_rng(0), {}

    def hasard(c, v, m):
        return np.where(m > 0, -1.0, rng.random(m.shape)).argmax(1).astype(np.int32)
    for nom, fichier in (("hasard", None), ("IL simple (BC)", "il_libre_bc.pt"), ("IL (DAgger)", "il_libre.pt"), ("RL", "rl_libre.pt")):
        f = hasard
        if fichier:
            net = ReseauLibre()
            net.load_state_dict(torch.load(os.path.join(HERE, fichier)))
            f = agir(net.eval())
        ok, lon = jouer(env, f, a.n)
        R[nom] = ok.tolist()
        m = ok.mean()
        print(f"{nom:16s} {100 * m:5.1f} % (+- {196 * np.sqrt(m * (1 - m) / len(ok)):.1f}), trajet médian {np.median(lon[ok]):.2f} rad", flush=True)
    x, y = np.array(R["RL"]), np.array(R["IL (DAgger)"])
    print(f"RL seul à réussir : {int((x & ~y).sum())} scènes ; IL seul à réussir : {int((y & ~x).sum())}")
    json.dump(R, open(os.path.join(HERE, "resultats_un_essai.json"), "w"))


if __name__ == "__main__":
    main()
