"""PARTIE 4 — IL « bras libre » : imiter un planificateur, avec les mêmes yeux, le même réseau et les mêmes 35
mouvements que le RL (train_rl_libre.py). Seule la façon d'apprendre change.

    python scene_3d_rl/train_il_libre.py --minutes 40 --yeux rl_carte_v2.pt

1. BC (imitation simple) : l'expert joue, l'élève apprend à prédire son mouvement. -> il_libre_bc.pt
2. DAgger : l'élève joue, l'expert termine depuis là où il est arrivé, on réapprend sur tout. -> il_libre.pt
Le temps total (démonstrations + apprentissage) est limité par --minutes, pour comparer au RL à budget connu.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from env_libre import EnvLibre
from expert_libre import demonstrations
from train_rl_libre import ReseauLibre

HERE = os.path.dirname(os.path.abspath(__file__))


def agir(net, tirer=False):
    def f(c, v, m):
        with torch.no_grad():
            lg = net(torch.from_numpy(c.copy()), torch.from_numpy(v.copy()), torch.from_numpy(m > 0))[0]
        a = torch.multinomial(lg.softmax(1), 1)[:, 0] if tirer else lg.argmax(1)
        return a.numpy().astype(np.int32)
    return f


def tester(net, env, n=1500):
    """Réussite du réseau seul, sans deuxième essai, sur des scènes jamais vues (même tirage que l'entraînement)."""
    for i in range(env.n):
        env.L.ec_reset(i, 5 * 10 ** 8 + i)
    f, codes, vus = agir(net), [], np.zeros(env.n, int)
    k = int(np.ceil(n / env.n))
    env.obs()
    while (vus < k).any():
        env.pas(f(env.c, env.v, env.m), .98)
        for i in np.flatnonzero(env.fin):
            if vus[i] < k:                                # k épisodes par env : pas de biais vers les épisodes courts
                codes.append(env.code[i] == 1)
            vus[i] += 1
    return float(np.mean(codes))


def apprendre(net, D, lr, fin, epoques, graine):
    """Entropie croisée sur les conseils de l'expert ; 5 % des épisodes gardés pour choisir la meilleure époque."""
    rng = np.random.default_rng(graine)
    C, ep, V, M, A = (torch.from_numpy(D[k]) for k in ("cartes", "ep", "v", "m", "a"))
    A, ep = A.long(), ep.long()
    val = torch.from_numpy(rng.random(len(C)) < .05)[ep]
    tr, va = torch.nonzero(~val)[:, 0], torch.nonzero(val)[:, 0][:20000]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n_lots, best = len(tr) // 512, (1e9, None, 0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 2, total_steps=epoques * n_lots + 1)

    def perte(i):
        lg = net(C[ep[i]].float(), V[i], M[i])[0]
        return F.cross_entropy(lg.clamp(min=-50), A[i], label_smoothing=0.02), lg
    for e in range(epoques):
        net.train()
        for i in tr[torch.randperm(len(tr))][:n_lots * 512].split(512):
            l = perte(i)[0]
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            R = [perte(i) for i in va.split(2000)]
            lv = float(np.mean([r[0].item() for r in R]))
            acc = float((torch.cat([r[1] for r in R]).argmax(1) == A[va]).float().mean())
        if lv < best[0]:
            best = (lv, {k: x.clone() for k, x in net.state_dict().items()}, acc)
        print(f"   époque {e + 1}/{epoques} : perte {lv:.3f}, même mouvement que l'expert {acc:.1%}", flush=True)
        if time.time() > fin:
            break
    net.load_state_dict(best[1])
    return best[2]


def joindre(L):
    d, out = 0, []
    for D in L:
        out.append({**D, "ep": D["ep"] + d})
        d += len(D["cartes"])
    return {k: np.concatenate([D[k] for D in out]) for k in out[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--demos", type=int, default=12000, help="épisodes de l'expert pour l'imitation simple")
    ap.add_argument("--tours", type=int, default=4, help="tours de DAgger")
    ap.add_argument("--episodes", type=int, default=4000, help="épisodes par tour de DAgger")
    ap.add_argument("--yeux", default="rl_carte_v2.pt")
    ap.add_argument("--debout", type=float, default=0.4)
    ap.add_argument("--facile", type=float, default=0.2)
    ap.add_argument("--graine", type=int, default=11)
    ap.add_argument("--sortie", default="il_libre.pt")
    a = ap.parse_args()
    torch.manual_seed(a.graine)
    t0, rng = time.time(), np.random.default_rng(a.graine)
    fin = t0 + 60 * a.minutes
    env, net = EnvLibre(256, a.graine), ReseauLibre()
    env.L.ec_facile(a.facile, 0.45, a.debout)
    net.cnn.load_state_dict({k[4:]: x for k, x in torch.load(os.path.join(HERE, a.yeux)).items() if k.startswith("cnn.")})
    log = csv.writer(open(os.path.join(HERE, a.sortie.replace(".pt", "_log.csv")), "w", newline="", buffering=1))
    log.writerow(["etape", "minutes", "pas_etiquetes", "reussite_expert", "meme_mouvement", "reussite_seul_1_essai"])

    def noter(nom, D, r, acc, fichier):
        torch.save(net.state_dict(), os.path.join(HERE, fichier))
        s = tester(net, env)
        for i in range(env.n):
            env.L.ec_reset(i, int(rng.integers(1, 2 ** 40)))
        log.writerow([nom, round((time.time() - t0) / 60, 1), len(D["a"]), round(r, 4), round(acc, 4), round(s, 4)])
        print(f"== {nom} : {len(D['a'])} conseils, expert {r:.1%}, élève seul en 1 essai {s:.1%} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return s
    D, r = demonstrations(env, a.demos)
    acc = apprendre(net, D, 5e-4, fin, 6, 0)
    L, best = [D], noter("BC", D, r, acc, a.sortie.replace(".pt", "_bc.pt"))
    torch.save(net.state_dict(), os.path.join(HERE, a.sortie))
    for k in range(a.tours):
        if time.time() > fin:
            break
        D, r = demonstrations(env, a.episodes, agir(net, True), rng, False)
        L.append(D)
        T = joindre(L)
        acc = apprendre(net, T, 3e-4, fin, 4, k + 1)
        tmp = a.sortie.replace(".pt", f"_d{k + 1}.pt")
        s = noter(f"DAgger {k + 1}", T, r, acc, tmp)
        if s >= best:                                     # le meilleur tour est gardé
            best = s
            torch.save(net.state_dict(), os.path.join(HERE, a.sortie))


if __name__ == "__main__":
    main()
