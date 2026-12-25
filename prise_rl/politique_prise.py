"""Réseau de prise (Q = récompense attendue de chaque décision) et méthodes géométriques de référence."""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

from env_prise import CASE, N, NA, PROFS, case_vers_monde, hauteur_locale, z_prise  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
TP, PAS_P = 32, 0.006                 # imagette 32 x 32 au pas de 6 mm, tournée avec la pince
_u = (np.arange(TP) - (TP - 1) / 2) * PAS_P
GX, GY = np.meshgrid(_u, _u, indexing="ij")
ANGLES = np.arange(NA) * 2 * np.pi / NA


class ReseauPrise(nn.Module):
    """Imagette (hauteur relative au sommet local, jamais vu, objet/table) + hauteur du sommet -> 3 valeurs
    (une par profondeur). Travailler en hauteur RELATIVE permet de passer d'un cube à un spray de 29 cm."""

    def __init__(self, c=(24, 48, 64), cache=128, sorties=3):
        """v1, v2 : c = (24, 48, 64), cache 128, 3 sorties. v3 : c = (32, 64, 96), cache 256, 6 sorties."""
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, c[0], 5, 2, 2), nn.ReLU(), nn.Conv2d(c[0], c[1], 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(c[1], c[2], 3, 2, 1), nn.ReLU(), nn.Flatten())
        self.tete = nn.Sequential(nn.Linear(c[2] * 16 + 1, cache), nn.ReLU(), nn.Linear(cache, sorties))

    @classmethod
    def depuis(cls, etat):
        """Réseau de la bonne taille pour des poids enregistrés."""
        net = cls([etat[f"conv.{k}.weight"].shape[0] for k in (0, 2, 4)], etat["tete.0.weight"].shape[0], etat["tete.2.weight"].shape[0])
        net.load_state_dict(etat)
        return net

    def forward(self, x, h):
        f = torch.cat([nn.functional.dropout(self.conv(x), 0.15, self.training), h[:, None]], 1)
        return self.tete(f)


def imagettes(carte, cases, angles):
    """Imagettes tournées : cases (n, 2), angles (n,) -> (n, 3, TP, TP), sommet (n,)."""
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    i = cases[:, 0][:, None, None] + (c * GX - s * GY) / CASE
    j = cases[:, 1][:, None, None] + (s * GX + c * GY) / CASE
    ii, jj = np.rint(i).astype(int), np.rint(j).astype(int)
    dehors = (ii < 0) | (ii >= N) | (jj < 0) | (jj >= N)
    ii, jj = ii.clip(0, N - 1), jj.clip(0, N - 1)
    h = np.where(dehors, 0, carte[0][ii, jj])
    inc = np.where(dehors, 0, carte[1][ii, jj])
    top = np.array([hauteur_locale(carte, a, b) for a, b in cases], np.float32)
    x = np.stack([np.clip((h - top[:, None, None]) / 0.05, -2, 2), inc, (h > .012).astype(np.float32)], 1)
    return x.astype(np.float32), np.clip(top / 0.1, 0, 1.5)


def candidats(carte, pas=2):
    """Cases où l'on peut descendre : sur l'objet (et 1 cm autour), une case sur `pas`."""
    haut = (carte[0] > 0.012).astype(np.uint8)
    zone = cv2.dilate(haut, np.ones((3, 3), np.uint8))
    ij = np.argwhere(zone > 0)
    if pas > 1:
        ij = ij[(ij.sum(1) % pas == 0)]
    return ij


class PolitiquePrise:
    def __init__(self, modele="prise_rl.pt", net=None):
        # "a.pt+b.pt" : moyenne des notes de plusieurs réseaux
        self.nets = [net] if net else [ReseauPrise.depuis(torch.load(os.path.join(HERE, f), map_location="cpu")) for f in modele.split("+")]
        self.net = self.nets[0]
        self.ns = self.net.tete[2].out_features
        for r in self.nets:
            r.eval()

    def valeurs(self, carte, pas=2, rng=None, n_max=30):
        """(cases, Q) avec Q (n_cases, NA, sorties) dans [0, 1]. rng : seulement n_max cases au hasard (apprentissage)."""
        ij = candidats(carte, pas)
        if rng is not None and len(ij) > n_max:
            ij = ij[rng.choice(len(ij), n_max, replace=False)]
        if len(ij) == 0:
            return ij, np.zeros((0, NA, self.ns))
        C = np.repeat(ij, NA, 0)
        A = np.tile(ANGLES, len(ij))
        out = []
        with torch.no_grad():
            for k in range(0, len(C), 2048):
                x, h = imagettes(carte, C[k:k + 2048], A[k:k + 2048])
                x, h = torch.from_numpy(x), torch.from_numpy(h.astype(np.float32))
                out.append(sum(torch.sigmoid(r(x, h)) for r in self.nets).numpy() / len(self.nets))
        return ij, np.concatenate(out).reshape(len(ij), NA, self.ns)

    def classer(self, carte, n=1, pas=2):
        """Les n meilleures décisions (i, j, a, p, Q)."""
        ij, Q = self.valeurs(carte, pas)
        o = np.argsort(-Q.ravel())[:n]
        k, a, p = np.unravel_index(o, Q.shape)
        return [(int(ij[x][0]), int(ij[x][1]), int(y), int(z), float(Q[x, y, z])) for x, y, z in zip(k, a, p)]


# ------------------------------------------------------------------------------- références géométriques
def prise_centre(carte):
    """Référence 1 : centre de l'objet, doigts selon le petit côté du rectangle englobant, 3 cm sous le sommet."""
    ij = np.argwhere(carte[0] > 0.012).astype(np.float32)
    (c, (l1, l2), ang) = cv2.minAreaRect(ij)
    # direction du petit côté dans (i, j) = (x, y) du robot ; doigts selon y quand l'angle vaut 0
    t = np.radians(ang) if l1 < l2 else np.radians(ang) + np.pi / 2
    return int(round(c[0])), int(round(c[1])), int(np.rint((t - np.pi / 2) / (2 * np.pi / NA))) % NA, 1


def prise_geometrique(carte):
    """Référence 2 : prise « antipodale » calculée sur la carte. Pour chaque case, angle et profondeur : largeur
    de matière entre les doigts, place libre pour les doigts, dessous de main dégagé ; puis la mieux centrée."""
    ij = candidats(carte, 2)
    mil = np.argwhere(carte[0] > .012).mean(0)
    best, choix = -1e9, None
    y = np.arange(-9, 10)                                    # ± 4,5 cm le long de l'axe des doigts
    for a in range(NA):
        c, s = np.cos(ANGLES[a]), np.sin(ANGLES[a])
        for larg in (0,):
            pass
        ex, ey = np.array([c, s]), np.array([-s, c])         # x et y de la pince dans le plan
        off = y[:, None] * ey[None]                          # doigts le long de y
        prof = np.stack([_lire(carte[0], ij[:, None] + off[None] + dx * ex) for dx in (-1.5, 0, 1.5)], -1).max(-1)
        for p, pr in enumerate(PROFS):
            top = prof[:, 7:12].max(1)
            tip = np.maximum(top - pr, .0165) - .0085          # bas des doigts
            plein = prof > tip[:, None]
            doigts = plein[:, [0, 1, 17, 18]].any(1)           # doigts ouverts : 80 mm + leur épaisseur
            dedans = plein[:, 2:17]
            n = dedans.sum(1)
            cg = (dedans * y[2:17]).sum(1) / np.maximum(n, 1)
            ok = ~doigts & (n > 1) & (n < 14) & (prof.max(1) < tip + .0085 + .045)
            sc = np.where(ok, 0, -1e6) - .5 * np.abs(cg) - .15 * n - .25 * np.linalg.norm(ij - mil, axis=1) + 40 * (top - tip)
            k = int(sc.argmax())
            if sc[k] > best:
                best, choix = sc[k], (int(ij[k][0]), int(ij[k][1]), a, p)
    return choix


def _lire(H, ij):
    k = np.rint(ij).astype(int)
    dehors = ((k < 0) | (k >= N)).any(-1)
    k = k.clip(0, N - 1)
    return np.where(dehors, 0, H[k[..., 0], k[..., 1]])
