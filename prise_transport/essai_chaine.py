"""PARTIE 12 — Envoyer au vrai robot la prise + transport au milieu d'obstacles (étape 8 de docs/A_TESTER_AU_LABO.md).

    photo D435 -> plan (chaine.py) -> jumeau -> 2e photo : rien n'a bougé ? -> TON accord -> robot -> 3e photo : mesure -> journal

Dans cet ordre au labo, chaque étape seulement si la précédente s'est bien passée :
    python prise_transport/essai_chaine.py --ip <IP> --nom spray --cible 0.55 0.18 --au-dessus    va au-dessus de l'objet et revient
    python prise_transport/essai_chaine.py --ip <IP> --nom spray --cible 0.55 0.18 --a-vide       tout le trajet, SANS l'objet
    python prise_transport/essai_chaine.py --ip <IP> --nom spray --cible 0.55 0.18                le vrai essai
    python prise_transport/essai_chaine.py --bilan
Sans robot (scène simulée, le « robot » a la vraie forme de l'objet, que le plan ne connaît pas) :
    python prise_transport/essai_chaine.py --simuler 30034 --nom test

Options : --objet 1 (numéro affiché), --vitesse 0.05 (0.1 au plus), --penche (autorise la pince penchée), --prise centre,
          --transport rrt, --sans-viewer (ne pas revoir le plan en 3D avant).
Rien ne part au robot sans taper « oui ». Si la prise rate, la pince rouvre, remonte, et le retour évite aussi les obstacles.
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chaine as ch  # noqa: E402  (règle aussi les chemins)
import essai_prise as ep  # noqa: E402
import prise_jumeau3d as pj  # noqa: E402
from eval_bras import OBS_Q  # noqa: E402
from planif_expert import vers_json  # noqa: E402
from politique_prise import PolitiquePrise  # noqa: E402
from trajectoire import continu  # noqa: E402

DOSSIER = os.path.join(HERE, "essais")
COLONNES = ["date", "nom", "mode", "prise", "transport", "penche", "resultat", "mm_cible", "touche", "jumeau", "marge_mm", "robot", "pince_mm",
            "vitesse", "duree_s", "remarque"]
CODES = {"r": "repose", "t": "tenu", "l": "lache", "n": "pas_tenu", "x": "annule"}
VITESSE_MAX = 0.1
BOUGE_MM, BOUGE_PX = 15, 17        # une tache d'au moins 17 x 17 pixels (1,5 cm) qui change de plus de 15 mm : la scène a bougé
BOUGE_CENTRE = .010                # m : ou un objet dont le centre s'est déplacé de plus de 1 cm


# ------------------------------------------------------------------------------- le monde : vrai robot ou simulation
class Reel:
    def __init__(self, a):
        self.a, self.sim = a, False

    def en_place(self):
        """Le bras est-il en pose perchée ? Sinon il y va tout droit, table VIDE : ce trajet ne connaît pas les obstacles."""
        import objets_scan as osc
        from lien_robot import etat
        ecart = np.abs(np.array(etat(self.a.ip)["q"]) - OBS_Q).max()
        if ecart < .02:
            return True
        print(f"\nLe bras n'est pas en pose perchée (écart {ecart:.2f} rad). Il va y aller TOUT DROIT, sans connaître les obstacles.")
        if input("Enlève tous les objets de la table, puis taper « vide » (autre chose = arrêter) : ").strip().lower() != "vide":
            return False
        j = osc.Jumeau()
        ok, c = j.segment_libre(np.array(etat(self.a.ip)["q"]), OBS_Q)
        if not ok:
            print(f"[ERREUR] même table vide, ce trajet touche ({', '.join(c[:2])}) : y aller avec la touche O du jumeau.")
            return False
        if not osc.bouger_reel(self.a.ip, OBS_Q, self.a.vitesse, "aller en pose perchée", True):
            return False
        input("Remets l'objet et les obstacles, puis Entrée : ")
        return True

    def photo(self):
        import objets_scan as osc
        print("  photo D435 (ne rien toucher)...")
        return osc.capture_reelle(self.a.ip)

    def lire(self, z):
        """(pose de la caméra, objets, scans), ou None si le recalage sur le tag et la table a échoué."""
        with open(os.path.join(HERE, "..", "perception", "d435_pose_hand.json")) as f:
            T_ec = np.array(json.load(f)["T_EE_cam"])
        if not pj.recaler(z["prof_m"], z["couleur"], z["K"], z["T_base_EE"] @ T_ec)[1].get("ok"):
            print("[ERREUR] caméra non recalée : le tag ou la table sont mal vus. Dégager le tag.")
            return None
        return pj.lire_photo(z, self.a.sans_scan)

    def jouer(self, traj, pl):
        return ep.envoyer(self.a, traj)


class Simule:
    """Scène de evaluer.py. Le « robot » joue le plan sur la vraie forme de l'objet, avec un frottement et une masse inconnus."""

    def __init__(self, a):
        import evaluer as ev
        self.a, self.sim, self.message = a, True, ""
        s, obst, self.cible, self.c, self.rng = ev.tirer(a.simuler)
        self.w = ev.Monde(s, obst)
        self.T = None

    def en_place(self):
        return True

    def photo(self):
        z, self.T = self.w.photo(self.rng)
        return z

    def lire(self, z):
        return self.T, pj.detecter_objets(z["prof_m"], z["couleur"], z["K"], self.T)[0], None

    def jouer(self, traj, pl):
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, self.w.pose0[3:])
        centre = R0.reshape(3, 3).T @ (np.r_[self.c, self.w.pose0[2]] - self.w.pose0[:3])
        r = ch.jouer(self.w, pl, self.a.cible, centre)
        self.message = r["message"]
        print("   simulé :", r["message"])
        return "ok", None


# ------------------------------------------------------------------------------- contrôles
def scene_changee(z1, z2, avant=(), apres=(), num=None):
    """Deux photos prises de la même pose. Renvoie "" ou ce qui a bougé : une tache de la photo, ou le centre d'un objet.
    Les bords d'objets, bruités, donnent des taches fines : ignorées. Les trous de mesure isolés sont bouchés d'abord, sinon ils
    découpent les vraies taches et tout passe (vu au test du 29/12 : objet déplacé de 5 cm, pas détecté)."""
    a, b = (cv2.medianBlur(z["prof_m"].astype(np.float32), 5) for z in (z1, z2))
    d = ((np.abs(a - b) > BOUGE_MM / 1000) & (a > 0) & (b > 0)).astype(np.uint8)
    d = cv2.morphologyEx(cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((BOUGE_PX, BOUGE_PX), np.uint8))
    if d.any():
        y, x = np.argwhere(d).mean(0)
        return f"quelque chose a bougé dans la photo, vers le pixel ({x:.0f}, {y:.0f})"
    C = [np.array(o["centre_xyz"][:2]) for o in apres]
    for o in avant:
        e = min((np.linalg.norm(c - np.array(o["centre_xyz"][:2])) for c in C), default=1.0)
        # un voisin introuvable n'est pas compté : un vrai objet enlevé fait déjà une grosse tache dans la photo
        if e >= .15 and o["id"] == num:
            return "l'objet à prendre n'est plus vu"
        if BOUGE_CENTRE < e < .15 and not o.get("coupe_par_le_bord") and not o.get("sommet_cache"):
            return f"l'objet {o['id']} a bougé de {1000 * e:.0f} mm"
    return ""


def marge(bras, pl):
    """Plus petite distance (mm) entre le bras (ou l'objet porté) et les obstacles vus, sur tout le trajet. inf : aucun obstacle."""
    m, d = bras.m, bras.ik_d
    obst = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("objet", "obst")) and m.geom_bodyid[g] != bras.o]
    moi = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bras.robot and (m.geom_contype[g] or m.geom_conaffinity[g])]
    objet = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bras.o]
    if not obst:
        return float("inf")
    d.qpos[:], best, ft = bras.d.qpos, .3, np.zeros(6)
    p2 = bras._R_de(pl["q"][1]), bras.ik_d.site_xpos[bras.tcp].copy()
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, bras.pose0[3:])
    porte = p2[0].T @ (bras.pose0[:3] - p2[1]), p2[0].T @ R0.reshape(3, 3)
    for g, T in enumerate(pl["traj"]):
        avant = None
        for q in T:
            if avant is not None and np.abs(q - avant).max() < .04:
                continue
            avant = q
            d.qpos[bras.qa], d.qpos[bras.f] = q, pl["ouv"] if g < 2 else .04
            mujoco.mj_kinematics(m, d)
            if g == 1:
                bras.porte = porte
                d.qpos[bras.qo:bras.qo + 7] = bras.pose_portee(d)
                bras.porte = None
                mujoco.mj_kinematics(m, d)
            for x in moi + (objet if g == 1 else []):
                for y in obst:
                    best = min(best, mujoco.mj_geomDistance(m, d, x, y, best, ft))
    return 1000 * (best + ch.MARGE)                                  # les obstacles du jumeau de calcul sont gonflés de MARGE


def aller_retour(bras, pl, vitesse):
    """(aller jusqu'au-dessus de l'objet, retour), trajets continus vérifiés doigts ouverts à fond. None si un des deux touche."""
    Q, ouv = [np.asarray(q, float) for q in pl["Q"][0][:-1]], bras.ouv
    bras.porte, bras.ouv = None, .04
    try:
        L = [continu(X, vitesse, lambda a, b, pos: bras.segment(a, b, False))[0] for X in (Q, Q[::-1])]
    finally:
        bras.ouv = ouv
    return None if any(P is None for P in L) else L


def etape(nom, P, vitesse):
    return {"type": "traj", "nom": nom, "noms": [nom + " 1"], "points": P, "vitesse": vitesse}


# ------------------------------------------------------------------------------- journal
def journal(sim):
    return os.path.join(DOSSIER, "journal_simulation.csv" if sim else "journal.csv")


def noter(sim, ligne):
    os.makedirs(DOSSIER, exist_ok=True)
    neuf = not os.path.exists(journal(sim))
    with open(journal(sim), "a", encoding="utf-8-sig" if neuf else "utf-8", newline="") as f:
        w = csv.DictWriter(f, COLONNES, delimiter=";")
        if neuf:
            w.writeheader()
        w.writerow(ligne)


def lire_journal(sim):
    if not os.path.exists(journal(sim)):
        return []
    with open(journal(sim), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def bilan(sim):
    L = [x for x in lire_journal(sim) if x["mode"] == "complet" and x["resultat"] != "annule"]
    print(f"\n{'SIMULATION' if sim else 'ROBOT RÉEL'} : {len(L)} essais complets")
    if not L:
        return
    n, r = len(L), sum(x["resultat"] == "repose" for x in L)
    a, b = ep.wilson(r, n)
    print(f"  bien reposé sans rien toucher : {r}/{n} ({100 * r / n:.0f} %, intervalle à 95 % : {100 * a:.0f} à {100 * b:.0f} %)")
    env = [x for x in L if x["resultat"] != "refuse"]
    print(f"  refusés avant de bouger : {n - len(env)} ; envoyés : {len(env)}, dont réussis {r} ; un voisin touché : {sum(x['touche'] == 'oui' for x in env)}")
    mm = [float(x["mm_cible"]) for x in L if x["resultat"] == "repose" and x["mm_cible"]]
    if mm:
        print(f"  distance à la cible quand c'est réussi : {np.median(mm):.0f} mm en médiane, {max(mm):.0f} au pire")


# ------------------------------------------------------------------------------- après le mouvement
def mesurer(monde, avant, num, cible):
    """3e photo : (distance de l'objet à la cible en mm ou None, liste des obstacles qui ont bougé)."""
    vu = monde.lire(monde.photo())
    if vu is None or not vu[1]:
        return None, []
    c = [np.array(o["centre_xyz"][:2]) for o in vu[1]]
    o0 = next(o for o in avant if o["id"] == num)
    # l'objet : celui dont la hauteur ressemble et qui est le plus près de la cible (10 cm au plus)
    P = [(np.linalg.norm(x - cible), abs(o["dims_m"][2] - o0["dims_m"][2])) for x, o in zip(c, vu[1])]
    k = min((i for i in range(len(P)) if P[i][0] < .10 and P[i][1] < .04), key=lambda i: P[i][0], default=None)
    reste = [x for i, x in enumerate(c) if i != k]
    bouge = []
    for o in avant:
        if o["id"] != num and not o.get("coupe_par_le_bord"):
            e = min((np.linalg.norm(x - np.array(o["centre_xyz"][:2])) for x in reste), default=1.0)
            if e > .02:
                bouge.append(f"objet {o['id']} ({'introuvable' if e > .15 else f'{1000 * e:.0f} mm'})")
    return (None if k is None else 1000 * P[k][0]), bouge


def essai(a, monde):
    """Un essai complet. Renvoie le résultat noté dans le journal ("refuse", "repose"...)."""
    if not monde.en_place():
        return "arret"
    mode = "au_dessus" if a.au_dessus else "a_vide" if a.a_vide else "complet"
    z = monde.photo()
    vu = monde.lire(z)
    if vu is None:
        return "arret"
    T_bc, objets, scans = vu
    if monde.sim:
        a.cible = np.array(monde.cible)
        d, a.objet = min(((np.linalg.norm(np.array(o["centre_xyz"][:2]) - monde.c), o["id"]) for o in objets), default=(1, 0))
        a.objet = a.objet if d < .05 else 0                             # caché derrière un obstacle : personne ne pourrait le choisir
    if not any(o["id"] == a.objet for o in objets):
        print("[ERREUR] objet non vu : le déplacer un peu, ou choisir --objet")
        return "arret"
    print(f"Objet {a.objet} -> cible ({a.cible[0]:.2f} ; {a.cible[1]:+.2f}), {len(objets) - 1} autre(s) objet(s). Calcul du plan (jusqu'à 1 min)...")
    ch.INCLINAISONS = (20, -20, 35, -35) if a.penche else ()
    p = ch.planifier(z, T_bc, objets, scans, a.objet, a.cible, PolitiquePrise(), ch.Transport(a.transport), a.prise, vitesse=a.vitesse)
    ligne = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "nom": a.nom, "mode": mode, "prise": a.prise, "transport": a.transport,
             "vitesse": a.vitesse, "jumeau": f"{p['reposes']}/{p['essais']}"}

    def refus(raison):
        print(f"-> REFUSÉ, rien n'est envoyé : {raison}")
        noter(monde.sim, {**ligne, "resultat": "refuse", "robot": "non envoye", "remarque": raison})
        return "refuse"
    if not p["ok"]:
        return refus(p["raison"])
    pl, bras = p["pl"], p["bras"]
    AR = aller_retour(bras, pl, a.vitesse)
    if AR is None:
        return refus("pas de retour sûr si la prise rate")
    m = marge(bras, pl)
    ligne.update(penche=pl.get("penche", 0), marge_mm="" if np.isinf(m) else round(m))
    ouvrir, info = pl["etapes"][0], {"objet": a.nom, "cible": [float(x) for x in a.cible], "bilan_sim": f"{mode}, jumeau {ligne['jumeau']}"}
    trajs = [e for e in pl["etapes"] if e["type"] == "traj"]
    et = {"au_dessus": [ouvrir, etape("aller", AR[0], a.vitesse), etape("retour", AR[1], a.vitesse)],
          "a_vide": [ouvrir, *trajs], "complet": pl["etapes"]}[mode]
    traj = vers_json(et, OBS_Q, a.vitesse, info)
    secours = vers_json([etape("retour", AR[1], a.vitesse)], AR[1][0], a.vitesse, {**info, "bilan_sim": "retour après une prise ratée"})
    ligne["duree_s"] = round(ep.duree(traj), 1)
    base = os.path.join(DOSSIER, f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{''.join(c if c.isalnum() else '_' for c in a.nom)}_{mode}{'_sim' if monde.sim else ''}")
    os.makedirs(DOSSIER, exist_ok=True)
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"traj": traj, "retour_si_prise_ratee": secours}, f)
    if not monde.sim:
        np.savez_compressed(base + ".npz", **z)
    if not a.sans_viewer:
        print("Le plan complet en 3D. Fermer la fenêtre pour continuer.")
        pj.montrer(bras, pl)

    z2 = monde.photo()
    vu2 = monde.lire(z2)
    if vu2 is None:
        return "arret"
    change = scene_changee(z, z2, objets, vu2[1], a.objet)
    if change:
        return refus(change + " depuis le calcul. Relancer.")
    print(f"\n{mode.upper()} : {ligne['duree_s']} s à vitesse {a.vitesse}, jumeau {ligne['jumeau']}, passe à {m:.0f} mm des obstacles vus"
          + (f", pince PENCHÉE de {pl['penche']}°" if pl.get("penche") else ""))
    if mode == "a_vide":
        print(">>> ENLÈVE l'objet à prendre, laisse les obstacles.")
    if not monde.sim and input("Envoyer au robot ? Taper « oui » (autre chose = annuler) : ").strip().lower() != "oui":
        noter(False, {**ligne, "resultat": "annule", "robot": "non envoye"})
        return "annule"
    code, pince = monde.jouer(traj, pl)
    ligne.update(robot=code, pince_mm="" if pince is None else round(pince, 1))
    if code != "ok":
        ratee = not monde.sim and revenir(a, secours)
        noter(monde.sim, {**ligne, "resultat": "pas_tenu" if ratee else "arret", "remarque": "prise ratée, retour fait" if ratee else input("Que s'est-il passé ? ").strip()})
        return "pas_tenu" if ratee else "arret"
    if mode != "complet":
        c = "o" if monde.sim else input("Est-ce passé loin de tout, sans à-coup ? o / n : ").strip().lower()
        noter(monde.sim, {**ligne, "resultat": "ok" if c == "o" else "a_revoir", "remarque": "" if c == "o" else input("Remarque : ").strip()})
        return "ok" if c == "o" else "a_revoir"
    mm, bouge = mesurer(monde, objets, a.objet, a.cible)
    print("Mesuré sur la photo : " + ("objet introuvable près de la cible" if mm is None else f"objet à {mm:.0f} mm de la cible")
          + (f" ; ATTENTION, a bougé : {', '.join(bouge)}" if bouge else " ; les obstacles n'ont pas bougé"))
    if monde.sim:
        msg = monde.message
        res = "repose" if msg.startswith("reposé debout") else "tenu" if msg.startswith(("tenu", "reposé")) else "pas_tenu"
        noter(True, {**ligne, "resultat": res, "mm_cible": "" if mm is None else round(mm), "touche": "oui" if "touche" in msg else "non", "remarque": msg})
        return res
    while True:
        c = input("Résultat ? r = bien reposé (debout, < 3 cm) / t = tenu mais mal reposé / l = lâché en route / n = pas tenu / "
                  "x = ne pas compter (problème extérieur) : ").strip().lower()
        if c in CODES:
            break
    t = "oui" if input("Un autre objet a-t-il été touché ? o / n : ").strip().lower() == "o" else "non"
    res = "tenu" if c == "r" and t == "oui" else CODES[c]                  # réussi = sans rien toucher, comme en simulation
    noter(False, {**ligne, "resultat": res, "mm_cible": "" if mm is None else round(mm), "touche": t, "remarque": input("Remarque (Entrée = rien) : ").strip()})
    return res


def revenir(a, secours):
    """Après une prise ratée, le bras est au-dessus de l'objet : retour par le chemin de l'aller. Vrai si c'est fait."""
    from lien_robot import etat
    try:
        ecart = np.abs(np.array(etat(a.ip)["q"]) - np.array(secours["q_depart"])).max()
    except (OSError, RuntimeError) as e:
        print(f"[ERREUR] {e}")
        return False
    if ecart > .03:
        print("Le bras s'est arrêté en route. NE PAS relancer : regarder ce qu'il touche, puis le dégager à la main.")
        return False
    print("Prise ratée : la pince est ouverte, au-dessus de l'objet. Retour prévu par le même chemin que l'aller.")
    if input("L'objet est-il toujours à peu près à sa place, et le chemin libre ? Taper « oui » pour revenir : ").strip().lower() != "oui":
        return False
    return ep.envoyer(a, secours)[0] == "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="IP de l'Ubuntu (serveur_robot.py lancé)")
    ap.add_argument("--simuler", type=int, metavar="SCENE", help="numéro d'une scène simulée, sans robot")
    ap.add_argument("--n", type=int, default=1, help="avec --simuler : nombre de scènes à la suite")
    ap.add_argument("--nom", help="nom de l'objet dans le journal")
    ap.add_argument("--cible", type=float, nargs=2, help="où poser le centre de l'objet (x y, en m)")
    ap.add_argument("--objet", type=int, default=1)
    ap.add_argument("--prise", choices=("rl", "centre"), default="rl")
    ap.add_argument("--transport", choices=("rl", "rrt"), default="rl")
    ap.add_argument("--vitesse", type=float, default=0.05)
    ap.add_argument("--penche", action="store_true", help="autorise la pince penchée (jamais essayée sur le robot)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--au-dessus", action="store_true")
    g.add_argument("--a-vide", action="store_true")
    ap.add_argument("--sans-scan", action="store_true")
    ap.add_argument("--sans-viewer", action="store_true")
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.bilan:
        for sim in (False, True):
            if lire_journal(sim):
                bilan(sim)
        if not lire_journal(False):
            print("(aucun essai réel pour l'instant)")
        return
    if bool(a.ip) == (a.simuler is not None) or not a.nom:
        ap.error("il faut --nom, et soit --ip soit --simuler")
    if not 0 < a.vitesse <= VITESSE_MAX:
        ap.error(f"vitesse entre 0 et {VITESSE_MAX}")
    if a.simuler is not None:
        g0, a.sans_viewer = a.simuler, a.sans_viewer or a.n > 1
        for k in range(a.n):
            a.simuler = g0 + k
            print(f"\n===== scène simulée {a.simuler} =====")
            print("->", essai(a, Simule(a)), flush=True)
        return bilan(True)
    if a.cible is None:
        ap.error("il faut --cible x y")
    a.cible = np.array(a.cible)
    if not (a.au_dessus or a.a_vide) and not any(x["mode"] == "a_vide" and x["resultat"] == "ok" for x in lire_journal(False)):
        print("CONSEIL : aucun trajet « à vide » réussi dans le journal. Commencer par --au-dessus, puis --a-vide.")
    try:
        essai(a, Reel(a))
    except (OSError, RuntimeError) as e:
        sys.exit(f"[ERREUR] {e}\nLe serveur de l'Ubuntu est-il lancé, la bonne IP, le robot en lumière bleue ?")


if __name__ == "__main__":
    main()
