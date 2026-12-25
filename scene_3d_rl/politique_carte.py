"""Utilisation de la politique RL : carte de la scène -> points de passage articulaires vérifiés.

    pol = PolitiqueCarte()                                  # rl_carte_v2.pt (25/12) ; "rl_carte.pt" = v1
    tr = pol.trajet(boites, q_depart, q_but, angle_pince)   # points articulaires, ou None

La politique propose, le jumeau vérifie : 1 essai glouton, puis des essais tirés au hasard selon ses
probabilités, tant que la trajectoire (tout le bras + cube, marge 2 cm, pas de 0,01 rad) n'est pas sûre.
AUCUN planificateur de secours : None = la politique n'a rien trouvé de sûr.
"""
import os

import numpy as np
import torch

from env_carte import EnvCarte, P
from train_rl_carte import Reseau

HERE = os.path.dirname(os.path.abspath(__file__))
FIN = 0.01


class PolitiqueCarte:
    def __init__(self, modele="rl_carte_v2.pt", n=1, env=None):
        self.env = env or EnvCarte(n, 12345)
        self.R_bas = self.env.reels[21:30].reshape(3, 3)
        self.net = Reseau()
        self.net.load_state_dict(torch.load(os.path.join(HERE, modele)))
        self.net.eval()
        self.masque = 0.0 if "sans" in modele else 1.0

    def essayer(self, i=0, max_essais=10, graine=0, hasard=False):
        """Joue l'env i depuis son départ. Renvoie (réussi, n° de l'essai, code du 1er essai)."""
        g = torch.Generator().manual_seed(graine)
        premier = None
        for essai in range(max_essais):
            code = 0
            while code in (0, 4):
                c, v = self.env.obs()
                with torch.no_grad():
                    lg, _ = self.net(torch.from_numpy(c[i:i + 1]) * self.masque, torch.from_numpy(v[i:i + 1]))
                a = int(lg.argmax()) if essai == 0 and not hasard else int(torch.multinomial(lg.softmax(1), 1, generator=g))
                code = self.env.L.ec_un(i, a, FIN)
            premier = code if premier is None else premier
            if code == 1:
                return True, essai + 1, premier
            self.env.L.ec_retour(i)
        return False, max_essais, premier

    def raccourcir(self, tr, i=0):
        """Saute les points inutiles : depuis chaque point, le plus loin joignable en ligne droite sûre."""
        out, k = [tr[0]], 0
        while k < len(tr) - 1:
            j = len(tr) - 1
            while j > k + 1 and not self.env.L.ec_seg(i, P(np.ascontiguousarray(tr[k])), P(np.ascontiguousarray(tr[j])), FIN):
                j -= 1
            out.append(tr[j])
            k = j
        return np.array(out)

    def trajet(self, boites, q_depart, q_but, angle, max_essais=10, bruit=1.0, valide=None, carte=None):
        """boites : lignes (x, y, lacet, demi-longueur, demi-largeur, hauteur) des objets du jumeau.
        carte : carte des hauteurs RÉELLE (carte_reelle.py) donnée à la politique ; sinon elle est simulée à
        partir des boîtes. Les boîtes servent toujours à la vérification des collisions.
        valide(points) : contrôle supplémentaire (par ex. ne pas toucher le cube encore posé)."""
        ob = np.ascontiguousarray(np.atleast_2d(boites), np.float64)
        qa, qb = (np.ascontiguousarray(q, np.float64) for q in (q_depart, q_but))
        if not self.env.L.ec_scene(0, len(ob), P(ob), P(qa), P(qb), float(angle), bruit):
            return None, {"raison": "départ ou but en collision"}
        if carte is not None:
            self.env.poser_carte(0, carte)
        raison = "aucun trajet sûr"
        for essai in range(max_essais):
            ok, _, _ = self.essayer(0, 1, essai, hasard=essai > 0)
            if not ok:
                continue
            tr = self.env.traj(0)
            self.env.L.ec_retour(0)
            if np.abs(tr[-1] - qb).max() > 1e-3:          # même pose de pince, mais coude différent
                if not self.env.L.ec_seg(0, P(np.ascontiguousarray(tr[-1])), P(qb), FIN):
                    raison = "posture finale différente"
                    continue
                tr = np.vstack([tr, qb])
            tr = self.raccourcir(tr)
            if valide is not None and not valide(tr):
                raison = "touche le cube posé"
                continue
            return tr, {"essai": essai + 1}
        return None, {"raison": raison}
