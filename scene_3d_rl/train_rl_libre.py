"""PARTIE 2 — RL (PPO) « bras libre » : approche et transport, sans expert.

    python scene_3d_rl/train_rl_libre.py --pas 6e6 --yeux rl_carte_v2.pt --sortie rl_libre.pt

Récompense : progrès vers le but, moins la longueur articulaire, moins la rotation du poignet et l'inclinaison du cube, -0,1 par mouvement refusé, +5 si arrivé.
--yeux : reprend la partie « lecture de la carte » d'un réseau déjà entraîné (le reste part de zéro).
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from env_libre import NACT, NVEC, NX, NY, EnvLibre

HERE = os.path.dirname(os.path.abspath(__file__))


class ReseauLibre(nn.Module):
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

    def forward(self, c, v, interdit=None):
        def tache(x, y):
            return torch.exp(-((self.gx - x.view(-1, 1, 1)) ** 2 + (self.gy - y.view(-1, 1, 1)) ** 2) / (2 * 0.03 ** 2))
        h = c[:, 0]
        x = torch.stack([4 * h, 4 * (h - v[:, -1].view(-1, 1, 1) + 0.03).clamp(-0.5, 0.5), c[:, 1],
                         tache(v[:, 0], v[:, 1]), tache(v[:, 3], v[:, 4])], 1)
        z = self.tronc(torch.cat([self.cnn(x), v], 1))
        lg = self.pi(z)
        if interdit is not None:                           # mouvements déjà refusés ici : probabilité nulle
            plein = interdit.all(1, keepdim=True)
            lg = lg.masked_fill(interdit & ~plein, -1e9)
        return lg, self.val(z)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", type=float, default=3e6)
    ap.add_argument("--sortie", default="rl_libre.pt")
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--depart", help="poids de départ (rl_libre*.pt)")
    ap.add_argument("--yeux", help="reprendre seulement la lecture de la carte (rl_carte*.pt)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--debout", type=float, default=0.3, help="part des scènes avec une planche debout")
    ap.add_argument("--varie", type=float, default=0.0, help="part des scènes avec un objet tenu quelconque, pas le cube (PARTIE 6)")
    ap.add_argument("--facile", type=float, default=0.3, help="part gardée des scènes où tout droit suffit")
    ap.add_argument("--arret", type=float, help="s'arrêter à ce nombre de pas, sans changer les réglages prévus pour --pas (graines.py)")
    a = ap.parse_args()
    torch.manual_seed(a.graine)
    torch.set_flush_denormal(True)
    N, T, GAMMA, LAM = 256, 32, 0.98, 0.95
    env, net = EnvLibre(N, a.graine), ReseauLibre()
    env.L.ec_facile(a.facile, 0.45, a.debout)
    if a.varie:
        env.L.ec_varie(a.varie)
        for i in range(N):
            env.L.ec_reset(i, 0)
    if a.depart:
        net.load_state_dict(torch.load(os.path.join(HERE, a.depart)))
    if a.yeux:
        net.cnn.load_state_dict({k[4:]: x for k, x in torch.load(os.path.join(HERE, a.yeux)).items() if k.startswith("cnn.")})
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    n_maj = int(a.pas // (N * T))
    log = csv.writer(open(os.path.join(HERE, a.sortie.replace(".pt", "_log.csv")), "w", newline="", buffering=1))
    log.writerow(["pas", "reussite", "temps_ecoule", "longueur_rad", "minutes"])
    c, v, m = (torch.from_numpy(x.copy()) for x in env.obs())
    m = m > 0
    t0, codes, lons = time.time(), [], []
    dernier = min(n_maj, int((a.arret or a.pas) // (N * T)))
    for maj in range(dernier):
        f = 1 - maj / n_maj
        opt.param_groups[0]["lr"] = a.lr * max(f, 0.05)
        C, V, M, A, LP, VAL, R, F = [], [], [], [], [], [], [], []
        for _ in range(T):
            with torch.no_grad():
                lg, val = net(c, v, m)
                d = torch.distributions.Categorical(logits=lg)
                act = d.sample()
            C.append(c); V.append(v); M.append(m); A.append(act); LP.append(d.log_prob(act)); VAL.append(val)
            env.pas(act.numpy(), GAMMA)
            R.append(torch.from_numpy(env.r.copy())); F.append(torch.from_numpy(env.fin.astype(np.float32)))
            i = env.fin > 0
            codes += env.code[i].tolist()
            lons += env.lon[env.code == 1].tolist()
            c, v, m = torch.from_numpy(env.c.copy()), torch.from_numpy(env.v.copy()), torch.from_numpy(env.m > 0)
        with torch.no_grad():
            suiv = net(c, v)[1]
        adv, g = torch.zeros(T, N), torch.zeros(N)
        for t in reversed(range(T)):
            delta = R[t] + GAMMA * suiv * (1 - F[t]) - VAL[t]
            g = delta + GAMMA * LAM * (1 - F[t]) * g
            adv[t], suiv = g, VAL[t]
        ret = (adv + torch.stack(VAL)).flatten()
        adv = adv.flatten()
        C, V, M, A, LP = torch.cat(C), torch.cat(V), torch.cat(M), torch.cat(A), torch.cat(LP)
        for _ in range(2):
            for idx in torch.randperm(N * T).split(1024):
                lg, val = net(C[idx], V[idx], M[idx])
                d = torch.distributions.Categorical(logits=lg)
                r = (d.log_prob(A[idx]) - LP[idx]).exp()
                ad = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-6)
                perte = (-torch.min(r * ad, r.clamp(0.8, 1.2) * ad).mean() + 0.5 * ((val - ret[idx]) ** 2).mean()
                         - (0.002 + 0.01 * f) * d.entropy().mean())
                opt.zero_grad()
                perte.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if (maj + 1) % 10 == 0 or maj == dernier - 1:
            k = np.array(codes[-3000:])
            l = [(maj + 1) * N * T, *(round(float((k == j).mean()), 3) for j in (1, 3)),
                 round(float(np.mean(lons[-2000:] or [0])), 2), round((time.time() - t0) / 60, 1)]
            log.writerow(l)
            print("pas {:>8}  réussite {:.1%}  temps écoulé {:.1%}  longueur {} rad  ({} min)".format(*l), flush=True)
            torch.save(net.state_dict(), os.path.join(HERE, a.sortie))


if __name__ == "__main__":
    main()
