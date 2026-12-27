"""Apprentissage par renforcement de la prise : essais / erreurs dans MuJoCo, une décision par essai
(bandit contextuel = Q-learning avec gamma = 0, comme Zeng et al. 2018 pour la partie prise).

    python prise_rl/train_prise.py --essais 60000 --coeurs 2                                   -> v1 (6 familles simples)
    python prise_rl/train_prise.py --essais 110000 --coeurs 2 --varie --depart prise_rl_v1.pt --sortie prise_rl_v2
        v2 : objets creux, longs, à anse, formes au hasard, couchés, et 302 vrais objets scannés ; repart de la v1
    python prise_rl/train_prise.py --essais 150000 --coeurs 2 --varie --grand --depart prise_rl_v3_init.pt --maj 80 --eps0 0.3 --graine 3 --sortie prise_rl_v3
        v3 : lâcher en douceur, 2 ouvertures d'approche, réseau plus grand (préentraîné sur les essais de la v2)
    python prise_rl/train_prise.py --essais 100000 --coeurs 2 --deforme --grand --depart prise_rl_v3.pt --historique prise_rl_v3_memoire.pt.fini
                                   --maj 80 --eps0 0.2 --graine 4 --sortie prise_rl_v4
        v4 : 75 % de vrais objets, étirés / aplatis / en miroir au hasard, contre le surapprentissage
    python prise_rl/train_prise.py --essais 120000 --coeurs 2 --deforme --grand --depart prise_rl_v4.pt --maj 160 --eps0 0.2 --graine 5 --sortie prise_rl_v5
        v5 : 120 000 essais de plus depuis la v4 ; sans l'ancienne mémoire, les mises à jour montent progressivement
        (sinon le réseau apprend par coeur les premiers essais et perd en réussite)
Sorties : <sortie>.pt, <sortie>_log.csv
"""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np
import torch
import torch.nn as nn

from env_prise import NA, PROFS, Scene, ouverture, z_prise
from politique_prise import ANGLES, PolitiquePrise, ReseauPrise, imagettes

HERE = os.path.dirname(os.path.abspath(__file__))
PAR_SCENE = 8                    # essais par objet (la construction de la scène coûte plus cher qu'un essai)


def travail(args):
    """Joue n scènes avec la politique courante : 1 essai glouton, les autres explorent."""
    graine, n, etat, eps, tau, varie, mu_reel = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(graine)
    net = ReseauPrise.depuis(etat)
    pol = PolitiquePrise(net=net)
    out, glouton = [], []
    while n > 0:
        try:
            sc = Scene(rng, inedit={0: False, 1: "v2", 2: "v4"}[varie], mu_reel=mu_reel)
        except Exception:
            continue
        if not sc.stable or sc.centre is None or (sc.carte[0] > .012).sum() < 6:
            continue
        n -= 1
        ij, Q = pol.valeurs(sc.carte, rng=rng)
        for e in range(PAR_SCENE):
            if e == 0:
                k = int(Q.argmax())
            elif rng.random() < eps:
                k = int(rng.integers(Q.size))
            else:                                       # exploration guidée (Boltzmann sur les valeurs)
                w = np.exp((Q.ravel() - Q.max()) / tau)
                k = int(rng.choice(Q.size, p=w / w.sum()))
            c, a, p = np.unravel_index(k, Q.shape)
            ang = ANGLES[a]
            xy, z = z_prise(sc.carte, sc.centre, *ij[c], p)
            r, _ = sc.essayer(xy, ang, z, ouverture=ouverture(p))
            x, h = imagettes(sc.carte, ij[c][None], np.array([ang]))
            out.append((np.round(x[0] * 40).astype(np.int8), np.float32(h[0]), p, np.float32(r)))
            if e == 0:
                glouton.append(r)
    return out, glouton


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essais", type=int, default=60000)
    ap.add_argument("--coeurs", type=int, default=2)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--sortie", default="prise_rl")
    ap.add_argument("--maj", type=int, default=120, help="mises à jour du réseau par tour")
    ap.add_argument("--varie", action="store_const", const=1, default=0)
    ap.add_argument("--deforme", dest="varie", action="store_const", const=2, help="v4 : vrais objets déformés au hasard")
    ap.add_argument("--historique", help="mémoire d'un entraînement précédent (.fini), mélangée aux nouveaux essais")
    ap.add_argument("--depart", help="poids de départ")
    ap.add_argument("--grand", action="store_true", help="v3 : réseau plus grand, 6 choix (2 ouvertures)")
    ap.add_argument("--eps0", type=float, help="part d'essais au hasard au début")
    ap.add_argument("--mu-reel", action="store_true", help="frottement de 0,4 à 0,9 réellement appliqué entre doigts et objet (PARTIE 10)")
    a = ap.parse_args()
    torch.manual_seed(a.graine)
    torch.set_num_threads(a.coeurs)
    net = ReseauPrise((32, 64, 96), 256, 6) if a.grand else ReseauPrise()
    if a.depart:
        net = ReseauPrise.depuis(torch.load(os.path.join(HERE, a.depart)))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    perte = nn.BCEWithLogitsLoss()
    X = np.zeros((a.essais + 5000, 3, 32, 32), np.int8)
    H, A, Rr = np.zeros(len(X), np.float32), np.zeros(len(X), np.int64), np.zeros(len(X), np.float32)
    V = None
    if a.historique:
        V = torch.load(os.path.join(HERE, a.historique), weights_only=False)
    n, tour, t0, moy = 0, 0, time.time(), []
    rng = np.random.default_rng(a.graine)
    # sauvegarde toutes les ~5000 essais : relancer la même commande reprend là où ça s'est arrêté
    memoire = os.path.join(HERE, a.sortie + "_memoire.pt")
    reprise = os.path.exists(memoire)
    if reprise:
        z = torch.load(memoire, weights_only=False)
        n, tour, moy = z["n"], z["tour"], z["moy"]
        X[:n], H[:n], A[:n], Rr[:n] = z["X"], z["H"], z["A"], z["R"]
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        t0 -= 60 * z["min"]
        print(f"reprise à {n} essais", flush=True)
    f = open(os.path.join(HERE, a.sortie + "_log.csv"), "a" if reprise else "w", newline="")
    log = csv.writer(f)
    if not reprise:
        log.writerow(["essais", "reussite_gloutonne", "reussite_exploration", "perte", "minutes"])
    with mp.get_context("spawn").Pool(a.coeurs) as pool:
        while n < a.essais:
            frac = n / a.essais
            eps, tau = max(0.08, (a.eps0 or (0.4 if a.depart else 0.8)) - 2.5 * frac), 0.12
            etat = {k: v.clone() for k, v in net.state_dict().items()}
            res = pool.map(travail, [(a.graine * 10 ** 6 + tour * 100 + k, 40, etat, eps, tau, a.varie, a.mu_reel) for k in range(a.coeurs)])
            for out, gl in res:
                for x, h, p, r in out:
                    if n < len(X):
                        X[n], H[n], A[n], Rr[n] = x, h, p, r
                        n += 1
                moy += gl
            tour += 1
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (1 - 0.9 * frac)
            net.train()
            pertes = []
            for _ in range(max(20, int(a.maj * min(1, n / 30000))) if V is None and a.depart else a.maj if n > 2000 else 30):
                # moitié récent, moitié tout l'historique ; réussites et échecs équilibrés
                k = np.r_[rng.integers(max(0, n - 20000), n, 128), rng.integers(0, n, 128)]
                xk, hk, ak, rk = X[k], H[k], A[k], Rr[k]
                if V is not None:                        # un quart d'anciens essais
                    kv = rng.integers(0, V["n"], 64)
                    xk, hk, ak, rk = (np.concatenate([u[:192], V[c][kv]]) for u, c in ((xk, "X"), (hk, "H"), (ak, "A"), (rk, "R")))
                x = torch.from_numpy(xk.astype(np.float32) / 40)
                if rng.random() < .5:                    # symétrie : miroir gauche/droite impossible (D435), bruit de hauteur
                    x[:, 0] += 0.04 * torch.randn(len(k), 1, 1)
                if a.grand:                              # cases perdues au hasard, comme les trous de la D435
                    trou = torch.rand(len(k), 32, 32) < 0.03
                    x[:, 1][trou] = 1.0
                q = net(x, torch.from_numpy(hk))[torch.arange(len(k)), torch.from_numpy(ak)]
                l_ = perte(q, torch.from_numpy(rk))
                opt.zero_grad()
                l_.backward()
                opt.step()
                pertes.append(l_.item())
            net.eval()
            if tour % 5 == 0:
                g = float(np.mean(np.array(moy[-400:]) >= 1.0))
                e = float(np.mean(Rr[max(0, n - 2400):n] >= 1.0))
                log.writerow([n, round(g, 3), round(e, 3), round(float(np.mean(pertes)), 4), round((time.time() - t0) / 60, 1)])
                f.flush()
                print(f"{n:6d} essais  politique {g:.2f}  exploration {e:.2f}  perte {np.mean(pertes):.3f}  {(time.time() - t0) / 60:.0f} min",
                      flush=True)
                torch.save(net.state_dict(), os.path.join(HERE, a.sortie + ".pt"))
            if tour % 10 == 0:
                torch.save({"n": n, "tour": tour, "moy": moy[-2000:], "X": X[:n], "H": H[:n], "A": A[:n], "R": Rr[:n], "net": net.state_dict(),
                            "opt": opt.state_dict(), "min": (time.time() - t0) / 60}, memoire + ".tmp")
                os.replace(memoire + ".tmp", memoire)
    torch.save(net.state_dict(), os.path.join(HERE, a.sortie + ".pt"))
    if os.path.exists(memoire):
        os.replace(memoire, memoire + ".fini")


if __name__ == "__main__":
    main()
