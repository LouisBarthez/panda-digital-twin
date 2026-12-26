"""PARTIE 4 — Démonstrations de l'expert pour l'IL, dans le MÊME environnement que le RL (mêmes 35 mouvements).

    python scene_3d_rl/expert_libre.py --test 2000        -> l'expert réussit-il lui-même ? (aucun fichier écrit)

L'expert = une recherche classique (A*, avec un planificateur RRT en dernier recours, dans env_libre.c). Il connaît la
position exacte des obstacles et a le temps d'essayer des centaines de positions. L'élève (IL), lui, ne voit que la
carte D435 et choisit chaque mouvement du premier coup. L'expert ne trouve pas toujours : ses échecs sont jetés.
"""
import argparse
import time

import numpy as np

from env_libre import EnvLibre, P


NMAX = 30                       # mouvements au plus dans un plan


class Expert:
    def __init__(self, env, ouvertures=250):
        self.env, self.ouv = env, ouvertures
        self.plans, self.n = np.zeros((env.n, NMAX), np.int32), np.zeros(env.n, np.int32)

    def planifier(self, qui):
        """Suite de mouvements jusqu'au but, depuis la position actuelle, pour les envs `qui`. n = 0 : échec."""
        self.n[qui] = 0
        self.env.L.ec_experts(P(self.plans), P(self.n), P(np.ascontiguousarray(qui, np.uint8)), NMAX, self.ouv)


def demonstrations(env, n_episodes, eleve=None, rng=None, bavard=True):
    """Épisodes où l'expert joue jusqu'au but ; on note ce que l'élève verrait et le mouvement de l'expert.
    eleve = None : l'expert joue depuis le départ (IL simple).
    eleve = f(c, v, m) : l'élève joue d'abord 1 à 15 mouvements, puis l'expert prend la main LÀ OÙ L'ÉLÈVE EST ARRIVÉ
    (DAgger) : on apprend à se sortir de ses propres erreurs."""
    rng, ex = rng or np.random.default_rng(0), Expert(env)
    N, t0 = env.n, time.time()
    cartes, Ep, V, M, A, reussis, vus = [], [], [], [], [], 0, 0
    env.obs()
    while vus < n_episodes:
        if eleve is not None:
            k = rng.integers(1, 16, N)
            for s in range(15):
                a = eleve(env.c, env.v, env.m)
                for i in np.flatnonzero(s < k):
                    if env.L.ec_un(int(i), int(a[i]), .04) in (1, 3):
                        env.L.ec_reset(int(i), 0)         # arrivé (ou perdu) : on repart d'une autre scène
                        k[i] = 0
                env.obs()
        ex.planifier(np.ones(N, bool))
        base = len(cartes)
        cartes += [x.astype(np.float16) for x in env.c]
        ok, L = ex.n > 0, []
        vivant = ok.copy()
        for s in range(NMAX):
            j = np.flatnonzero(vivant & (s < ex.n))
            if not len(j):
                break
            L.append((j, env.v[j].copy(), env.m[j] > 0, ex.plans[j, s].copy()))
            for i in j:
                c = env.L.ec_un(int(i), int(ex.plans[i, s]), .04)
                if c == 4 or c == 3 or (c == 1) != (s == ex.n[i] - 1):
                    vivant[i] = False                     # contact vu seulement avec le pas fin : épisode jeté
            env.obs()
        for j, v, m, a in L:
            g = vivant[j]
            Ep.append(base + j[g]); V.append(v[g]); M.append(m[g]); A.append(a[g].astype(np.int8))
        reussis, vus = reussis + int(vivant.sum()), vus + N
        for i in range(N):
            env.L.ec_reset(i, 0)
        env.obs()
        if bavard:
            print(f"  {vus}/{n_episodes} épisodes, expert {reussis / vus:.1%}, {sum(map(len, A))} mouvements, {time.time() - t0:.0f} s", flush=True)
    Ep, V, M, A = map(np.concatenate, (Ep, V, M, A))
    return {"cartes": np.stack(cartes), "ep": Ep.astype(np.int32), "v": V, "m": M, "a": A}, reussis / vus


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=2000)
    a = ap.parse_args()
    env = EnvLibre(256, 777)
    env.L.ec_facile(0.0, 0.45, 0.5)
    for i in range(env.n):
        env.L.ec_reset(i, 0)
    D, r = demonstrations(env, a.test)
    print(f"expert : {r:.1%} de réussite ; mouvements : {np.bincount(D['a'], minlength=35).tolist()}")
