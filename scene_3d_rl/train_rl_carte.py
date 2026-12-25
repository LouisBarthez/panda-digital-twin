"""RL (PPO) : transporter le cube à travers une scène perçue par la D435, sans expert.

    python scene_3d_rl/train_rl_carte.py [--pas 3e6] [--sans-carte] [--sortie rl_carte.pt]

Récompense : progrès vers le but, moins la longueur articulaire, +5 si le but est atteint,
-3 si le bras ou le cube touche un objet (à 2 cm près) ou la table. --sans-carte : ablation.
    python scene_3d_rl/train_rl_carte.py --pas 4e6 --depart rl_carte.pt --hauts 0.6 --graine 2 --sortie rl_carte_v2.pt
        v2 : repart de la v1, avec plus d'objets hauts (> 30 cm) sur la table, le cas où la v1 échouait le plus
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from env_carte import NACT, NVEC, NX, NY, EnvCarte

HERE = os.path.dirname(os.path.abspath(__file__))


class Reseau(nn.Module):
    """Carte (hauteur relative au bas du cube, jamais vu, pince, but) -> CNN ; + vecteur -> actions et valeur."""

    def __init__(self):
        super().__init__()
        gx = torch.linspace(0.2125, 0.8875, NX).view(1, NX, 1)
        gy = torch.linspace(-0.4375, 0.4375, NY).view(1, 1, NY)
        self.register_buffer("gx", gx)
        self.register_buffer("gy", gy)
        self.cnn = nn.Sequential(nn.Conv2d(5, 16, 4, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(32 * 7 * 9, 128), nn.ReLU())
        self.tronc = nn.Sequential(nn.Linear(128 + NVEC, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.pi, self.val = nn.Linear(256, NACT), nn.Linear(256, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, c, v):
        def tache(x, y):
            return torch.exp(-((self.gx - x.view(-1, 1, 1)) ** 2 + (self.gy - y.view(-1, 1, 1)) ** 2) / (2 * 0.03 ** 2))
        h = c[:, 0]
        x = torch.stack([4 * h, 4 * (h - v[:, -1].view(-1, 1, 1) + 0.03).clamp(-0.5, 0.5), c[:, 1],
                         tache(v[:, 0], v[:, 1]), tache(v[:, 3], v[:, 4])], 1)
        z = self.tronc(torch.cat([self.cnn(x), v], 1))
        return self.pi(z), self.val(z)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", type=float, default=3e6)
    ap.add_argument("--sans-carte", action="store_true")
    ap.add_argument("--sortie", default="rl_carte.pt")
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--depart", help="poids de départ")
    ap.add_argument("--hauts", type=float, default=0.0, help="part des scènes sans objet > 30 cm retirées au sort")
    ap.add_argument("--lr", type=float, default=5e-4)
    a = ap.parse_args()
    torch.manual_seed(a.graine)
    torch.set_flush_denormal(True)
    N, T, GAMMA, LAM = 256, 32, 0.98, 0.95
    env, net = EnvCarte(N, a.graine), Reseau()
    if a.depart:
        net.load_state_dict(torch.load(os.path.join(HERE, a.depart)))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    hasard = np.random.default_rng(a.graine)

    def plus_de_hauts(ids):
        """Retire au sort une part des nouvelles scènes qui n'ont aucun objet haut."""
        for i in map(int, ids):
            if hasard.random() < a.hauts and env.etat(i)["ob"][:, 5].max() < 0.30:
                for _ in range(20):
                    env.L.ec_reset(i, 0)
                    if env.etat(i)["ob"][:, 5].max() >= 0.30:
                        break
    if a.hauts:
        plus_de_hauts(range(N))
    n_maj = int(a.pas // (N * T))
    log = csv.writer(open(os.path.join(HERE, a.sortie.replace(".pt", "_log.csv")), "w", newline=""))
    log.writerow(["pas", "reussite", "collision", "temps_ecoule", "longueur_rad", "minutes"])
    c, v = (torch.from_numpy(x.copy()) for x in env.obs())
    masque = 0.0 if a.sans_carte else 1.0
    t0, codes, lons = time.time(), [], []
    for maj in range(n_maj):
        f = 1 - maj / n_maj
        opt.param_groups[0]["lr"] = a.lr * max(f, 0.05)
        C, V, A, LP, VAL, R, F = [], [], [], [], [], [], []
        for _ in range(T):
            with torch.no_grad():
                lg, val = net(c * masque, v)
                d = torch.distributions.Categorical(logits=lg)
                act = d.sample()
            C.append(c); V.append(v); A.append(act); LP.append(d.log_prob(act)); VAL.append(val)
            env.pas(act.numpy(), GAMMA)
            R.append(torch.from_numpy(env.r.copy())); F.append(torch.from_numpy(env.fin.astype(np.float32)))
            i = env.fin > 0
            codes += env.code[i].tolist()
            lons += env.lon[env.code == 1].tolist()
            if a.hauts and i.any():
                plus_de_hauts(np.flatnonzero(i))
                env.obs()
            c, v = torch.from_numpy(env.c.copy()), torch.from_numpy(env.v.copy())
        with torch.no_grad():
            suiv = net(c * masque, v)[1]
        adv, g = torch.zeros(T, N), torch.zeros(N)
        for t in reversed(range(T)):
            delta = R[t] + GAMMA * suiv * (1 - F[t]) - VAL[t]
            g = delta + GAMMA * LAM * (1 - F[t]) * g
            adv[t], suiv = g, VAL[t]
        ret = (adv + torch.stack(VAL)).flatten()
        adv = adv.flatten()
        C, V, A, LP = torch.cat(C), torch.cat(V), torch.cat(A), torch.cat(LP)
        for _ in range(2):
            for idx in torch.randperm(N * T).split(1024):
                lg, val = net(C[idx] * masque, V[idx])
                d = torch.distributions.Categorical(logits=lg)
                r = (d.log_prob(A[idx]) - LP[idx]).exp()
                ad = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-6)
                perte = (-torch.min(r * ad, r.clamp(0.8, 1.2) * ad).mean() + 0.5 * ((val - ret[idx]) ** 2).mean()
                         - (0.002 + 0.01 * f) * d.entropy().mean())
                opt.zero_grad()
                perte.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if (maj + 1) % 10 == 0 or maj == n_maj - 1:
            k = np.array(codes[-3000:])
            l = [(maj + 1) * N * T, *(round(float((k == j).mean()), 3) for j in (1, 2, 3)),
                 round(float(np.mean(lons[-2000:] or [0])), 2), round((time.time() - t0) / 60, 1)]
            log.writerow(l)
            print("pas {:>8}  réussite {:.1%}  collision {:.1%}  temps écoulé {:.1%}  longueur {} rad  ({} min)".format(*l), flush=True)
            torch.save(net.state_dict(), os.path.join(HERE, a.sortie))


if __name__ == "__main__":
    main()
