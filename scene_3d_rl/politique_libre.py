"""PARTIE 2 — Utiliser la politique « bras libre » : scène détectée -> plan complet de pick-and-place.

    pol = PolitiqueLibre()
    plan, message = planifier_rl_libre(pol, gen, det, q0, boites)      # même format que le planificateur

Qui fait quoi :
  - calcul classique (IK) : OÙ prendre et poser le cube (postures finales possibles) ;
  - RL : COMMENT y aller, pour l'approche et pour le transport ;
  - jumeau : vérifie chaque mouvement, puis tout le trajet avec les marges du planificateur.
AUCUN planificateur de secours ici : si le RL ne trouve rien, le résultat est None.
"""
import os
import sys

import mujoco
import numpy as np
import torch

from env_libre import EnvLibre, P
from train_rl_libre import ReseauLibre

HERE = os.path.dirname(os.path.abspath(__file__))
FIN = 0.01               # rad, pas de vérification des collisions
ESSAIS = 8               # 1 essai « meilleur choix », puis des essais tirés au hasard selon les notes du réseau
VARIANTES = 3            # postures finales essayées par orientation de pince (autres positions du coude)
TOUR_MAX = 150.0         # degrés de poignet, aller et retour (câble de la D435), comme planif_planche.POIGNET_MAX_DEG


class PolitiqueLibre:
    def __init__(self, modele="rl_libre.pt", env=None):
        self.env = env or EnvLibre(1, 12345)
        self.net, self.hasard = ReseauLibre(), modele is None      # modele=None : mouvements au hasard (témoin)
        if modele:
            self.net.load_state_dict(torch.load(os.path.join(HERE, modele)))
        self.net.eval()

    def essayer(self, i, meilleur, gen):
        """Joue l'env i depuis son départ, True si arrivé."""
        while True:
            c, v, m = self.env.obs()
            with torch.no_grad():
                lg, _ = self.net(torch.from_numpy(c[i:i + 1]), torch.from_numpy(v[i:i + 1]), torch.from_numpy(m[i:i + 1] > 0))
            if self.hasard:
                lg = torch.where(lg < -1e8, lg, 0.0)
            a = int(lg.argmax()) if meilleur and not self.hasard else int(torch.multinomial(lg.softmax(1), 1, generator=gen))
            code = self.env.L.ec_un(i, a, FIN)
            if code in (1, 3):
                return code == 1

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

    def trajet(self, boites, q0, qb, cube, tenu, valide=None, carte=None, essais=ESSAIS):
        """Points articulaires de q0 à qb, ou (None, raison). boites : (x, y, lacet, demi-long., demi-larg., hauteur)."""
        ob = np.ascontiguousarray(np.atleast_2d(boites), np.float64)
        a, b, c = (np.ascontiguousarray(x, np.float64) for x in (q0, qb, np.asarray(cube)[:2]))
        r = self.env.L.ec_scene(0, len(ob), P(ob), P(a), P(b), P(c), int(tenu), 1.0)
        if r != 1:
            return None, "départ trop près d'un obstacle" if r == 0 else "posture finale trop près d'un obstacle"
        if carte is not None:
            self.env.poser_carte(0, carte)
        raison = "aucun trajet trouvé"
        g = torch.Generator().manual_seed(0)
        for essai in range(essais):
            ok = self.essayer(0, essai == 0, g)
            tr = self.env.traj(0)
            self.env.L.ec_retour(0)
            if ok:
                self.n_mouvements = len(tr) - 1
                tr = self.raccourcir(tr)
                if valide is None or valide(tr):
                    return tr, essai + 1
                raison = "trajet refusé par le jumeau"
        return None, raison


def planifier_rl_libre(pol, gen, det, q0, boites, carte=None):
    from expert_planche import LARGEUR_CUBE
    from eval_planche_rl import poignet_a_faire
    from planif_planche import _cout_plan, lisser_plan
    pl = gen.pl
    pl.poser_scene(det)
    pl.porte = None
    tours, raison, trouves = poignet_a_faire(gen, det, q0), "aucune prise ou dépose accessible", []
    ordre = sorted(range(len(tours)), key=lambda k: tours[k])

    def verifie(largeur, porte):
        def f(tr):
            pl.porte = porte
            ok = all(pl.segment_libre(a, b, largeur, "prise" if n in (0, len(tr) - 2) and porte is not None or n == len(tr) - 2
                                      else "libre") for n, (a, b) in enumerate(zip(tr[:-1], tr[1:])))
            pl.porte = None
            return ok
        return f
    try:
        for var in range(VARIANTES):
            gen.variante = var
            for k in ordre:
                if trouves and tours[k] * 2 > min(t[0] for t in trouves):
                    continue                            # cette orientation tourne déjà plus que le meilleur plan
                pl.poser_scene(det)
                pl.porte = None
                pc = gen.poses_cles(det, q0, k)
                if pc is None:
                    continue
                d, dp = pc["descente"], pc["depose"]
                app, e1 = pol.trajet(boites, q0, d[0], det["cube"], 0, verifie(pc["l_prise"], None), carte)
                if app is None:
                    raison = f"approche : {e1}"
                    continue
                tr, e2 = pol.trajet(boites, d[0], dp[0], det["cube"], 1, verifie(LARGEUR_CUBE, pc["porte"]), carte)
                if tr is None:
                    raison = f"transport : {e2}"
                    continue

                def ch(nom, q, l):
                    return {"type": "chemin", "nom": nom, "q": list(q), "largeur": l}
                l_pr, l_la = pc["l_prise"], pc["l_lacher"]
                plan = [{"type": "ouvrir", "largeur": l_pr}, ch("approche", app, l_pr), ch("descente", d, l_pr),
                        {"type": "saisir"}, ch("montee", d[::-1], LARGEUR_CUBE), ch("transport", tr, LARGEUR_CUBE),
                        ch("depose", dp, LARGEUR_CUBE), {"type": "ouvrir", "largeur": l_la}, ch("remontee", dp[::-1], l_la)]
                plan = lisser_plan(gen, plan, det)
                cout, tour = _cout_plan(plan, q0)
                if tour > TOUR_MAX:
                    raison = f"poignet trop tourné ({tour:.0f} deg)"
                    continue
                trouves.append((cout, plan, f"essais {e1}/{e2}"))
            if trouves:
                break
    finally:
        gen.variante = 0
    if not trouves:
        return None, raison
    return min(trouves, key=lambda t: t[0])[1:]
