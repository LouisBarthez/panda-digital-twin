"""PARTIE 10 — IL pour la prise d'objets inconnus : imiter un expert « privilégié », pour comparer au RL à armes égales.

    python prise_rl/train_il_prise.py --essais 100000 --coeurs 3 --graine 1 --sortie prise_rl_eq_il1
    python prise_rl/train_prise.py --essais 100000 --coeurs 3 --maj 180 --deforme --grand --mu-reel --graine 1 --sortie prise_rl_eq_rl1

Même réseau, même photo, mêmes choix possibles (case, 24 angles, 3 profondeurs, 2 ouvertures), mêmes objets, même nombre d'essais
simulés que le RL. Seule la façon d'apprendre change :
  - le RL essaie ses propres prises et apprend de ses réussites ET de ses échecs ;
  - ici, un expert cherche une bonne prise pour chaque objet en l'essayant dans la simulation (l'élève n'a pas ce droit). L'élève ne
    voit que la photo et la prise choisie : « voilà ce qu'il fallait faire ». Il ne sait pas pourquoi les autres étaient mauvaises.
L'expert : prises géométriques d'abord, puis variantes et prises au hasard, 24 essais au plus. Une prise est montrée seulement si elle
marche encore décalée de 4 mm, dans deux directions. Pas de DAgger : une seule décision par objet, l'élève ne peut pas dériver.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from env_prise import N, NA, Scene, ouverture, z_prise
from politique_prise import ANGLES, ReseauPrise, candidats, imagettes, prise_centre, prise_geometrique

HERE = os.path.dirname(os.path.abspath(__file__))
MAX = 24


def expert(s, rng):
    """(décision (i, j, a, p) ou None, nombre d'essais utilisés)."""
    n = [0]

    def essai(dec, dx=(0, 0)):
        n[0] += 1
        i, j, a, p = dec
        xy, z = z_prise(s.carte, s.centre, i, j, p)
        return s.essayer(xy + np.asarray(dx), ANGLES[a], z, ouverture=ouverture(p))[0] >= 1
    ij = candidats(s.carte, 1)
    L = []
    for b in (prise_geometrique(s.carte), prise_centre(s.carte)):
        if b is None:
            continue
        i, j, a, p = b
        L += [(i, j, (a + da) % NA, q) for q in (p, 0, 2, p + 3) for da in (0, NA // 2)]
    L = list(dict.fromkeys(L))
    rng.shuffle(L)
    while len(L) < 60:
        i, j = ij[rng.integers(len(ij))]
        L.append((int(i), int(j), int(rng.integers(NA)), int(rng.integers(6))))
    secours = None
    for dec in L:
        if n[0] >= MAX:
            break
        if not (0 <= dec[0] < N and 0 <= dec[1] < N) or not essai(dec):
            continue
        t = rng.uniform(0, 2 * np.pi)
        d = .004 * np.array([np.cos(t), np.sin(t)])
        k = essai(dec, d) + essai(dec, -d)
        if k == 2:
            return dec, n[0]
        if k == 1 and secours is None:
            secours = dec
    return secours, n[0]


def travail(a):
    graine, n = a
    torch.set_num_threads(1)
    rng, out = np.random.default_rng(graine), []
    while n > 0:
        try:
            s = Scene(rng, inedit="v4", mu_reel=True)
        except Exception:
            continue
        if not s.stable or s.centre is None or (s.carte[0] > .012).sum() < 6:
            continue
        n -= 1
        dec, k = expert(s, rng)
        out.append((s.carte.astype(np.float16), dec, k))
    return out


def lot(C, D, idx, rng, k=20):
    """Pour chaque démonstration : l'imagette de la bonne réponse, puis k autres (case, angle) tirées au hasard, loin de la bonne."""
    X, H = [], []
    for t in idx:
        c = C[t].astype(np.float32)
        i, j, a, _ = D[t]
        ij = candidats(c, 1)
        q, an = ij[rng.integers(len(ij), size=4 * k)], rng.integers(NA, size=4 * k)
        da = np.abs((an - a + NA // 4) % (NA // 2) - NA // 4)      # écart d'angle, demi-tour équivalent
        ok = (np.abs(q - [i, j]).max(1) > 2) | (da > 1)
        q, an = q[ok][:k], an[ok][:k]
        while len(q) < k:
            q, an = np.concatenate([q, q])[:k], np.concatenate([an, an])[:k]
        x, h = imagettes(c, np.r_[[[i, j]], q], ANGLES[np.r_[a, an]])
        X.append(x)
        H.append(h)
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(H).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essais", type=int, default=100000)
    ap.add_argument("--coeurs", type=int, default=3)
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--epoques", type=int, default=25)
    ap.add_argument("--sortie", default="prise_rl_eq_il1")
    a = ap.parse_args()
    torch.manual_seed(a.graine)
    torch.set_num_threads(a.coeurs)
    t0, fdemo = time.time(), os.path.join(HERE, a.sortie + "_demos.npz")
    if os.path.exists(fdemo):
        z = np.load(fdemo)
        C, D, n, vus = z["C"], z["D"], int(z["n"]), int(z["vus"])
    else:
        C, D, n, vus, tour, partiel = [], [], 0, 0, 0, fdemo.replace("_demos.npz", "_partiel.npz")
        if os.path.exists(partiel):                        # calcul coupé : on reprend au dernier point sauvegardé
            z = np.load(partiel)
            C, D, n, vus, tour = list(z["C"]), list(z["D"]), int(z["n"]), int(z["vus"]), int(z["tour"])
            t0 -= 60 * float(z["min"])
            print(f"reprise à {n} essais", flush=True)
        with mp.get_context("spawn").Pool(a.coeurs) as pool:
            while n < a.essais:
                for out in pool.map(travail, [((50 + a.graine) * 10 ** 7 + tour * 100 + k, 30) for k in range(a.coeurs)]):
                    for c, dec, k in out:
                        if n >= a.essais:
                            break
                        n += k
                        vus += 1
                        if dec is not None:
                            C.append(c)
                            D.append(dec)
                tour += 1
                if tour % 5 == 0:
                    print(f"{n} essais, {vus} objets, {len(C)} démonstrations, {(time.time() - t0) / 60:.0f} min", flush=True)
                    np.savez_compressed(partiel + ".tmp.npz", C=np.array(C), D=np.array(D), n=n, vus=vus, tour=tour, min=(time.time() - t0) / 60)
                    os.replace(partiel + ".tmp.npz", partiel)
        C, D = np.array(C), np.array(D)
        np.savez_compressed(fdemo, C=C, D=D, n=n, vus=vus)
        if os.path.exists(partiel):
            os.remove(partiel)
    print(f"expert : {len(C)} démonstrations sur {vus} objets ({100 * len(C) / vus:.0f} %), {n} essais", flush=True)
    rng = np.random.default_rng(a.graine)
    net = ReseauPrise((32, 64, 96), 256, 6)
    va = rng.random(len(C)) < .05
    tr, va = np.flatnonzero(~va), np.flatnonzero(va)
    Xv, Hv = lot(C, D, va, np.random.default_rng(0))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    B, K = 24, 21
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epoques * (len(tr) // B) + 1)
    log = csv.writer(open(os.path.join(HERE, a.sortie + "_log.csv"), "w", newline="", buffering=1))
    log.writerow(["epoque", "perte_validation", "bonne_case_et_angle", "minutes"])
    best = 1e9

    def logits(x, h):
        return net(x, h).reshape(-1, K * 6)
    for e in range(a.epoques):
        net.train()
        for idx in np.array_split(rng.permutation(tr)[:len(tr) // B * B], len(tr) // B):
            x, h = lot(C, D, idx, rng)
            x[:, 0] += .04 * torch.randn(len(x), 1, 1)
            x[:, 1][torch.rand(len(x), 32, 32) < .03] = 1.0
            l_ = F.cross_entropy(logits(x, h), torch.from_numpy(D[idx, 3].astype(np.int64)))      # la bonne réponse est l'imagette 0
            opt.zero_grad()
            l_.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            g = torch.cat([logits(Xv[k:k + K * 100], Hv[k:k + K * 100]) for k in range(0, len(Xv), K * 100)])
        lv = float(F.cross_entropy(g, torch.from_numpy(D[va, 3].astype(np.int64))))
        acc = float((g.argmax(1) < 6).float().mean())
        log.writerow([e + 1, round(lv, 4), round(acc, 3), round((time.time() - t0) / 60, 1)])
        print(f"époque {e + 1}/{a.epoques} : perte {lv:.3f}, bonne case et bon angle parmi {K} : {acc:.0%} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        if lv < best:
            best = lv
            etat = {k: v.clone() for k, v in net.state_dict().items()}
            etat["tete.2.bias"] -= float(g.max(1).values.quantile(.99))    # notes sous 0 : PolitiquePrise les passe dans une sigmoïde
            torch.save(etat, os.path.join(HERE, a.sortie + ".pt"))


if __name__ == "__main__":
    main()
