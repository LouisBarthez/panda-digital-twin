"""PARTIE 3 — Essais réels de prise d'objets : photo -> prise choisie -> jumeau -> TON accord -> robot -> journal.

Question posée : la prise choisie par le RL + le jumeau marche-t-elle mieux, sur le vrai robot, que la prise toute
simple au centre de l'objet ? Chaque objet est essayé par les DEUX méthodes, dans la même position, ordre tiré au sort.

    python prise_rl/essai_prise.py --ip 10.254.79.65 --nom spray --au-dessus     1er test : va au-dessus, ne prend rien
    python prise_rl/essai_prise.py --ip 10.254.79.65 --nom spray                 une paire d'essais (RL et centre)
    python prise_rl/essai_prise.py --bilan                                       tableau des résultats
    python prise_rl/essai_prise.py --simuler scene_3d/scans/2026-11-27_18-01-12/vue_00.npz --nom spray   sans robot

Options : --paires 3, --objet 1 (numéro affiché si plusieurs objets), --vitesse 0.1, --viewer (revoir la prise avant).
Rien ne part au robot sans taper « oui ». Un essai refusé par le jumeau compte comme un échec de la méthode.
Journal : prise_rl/essais/journal.csv (réel) ou journal_simulation.csv ; photo et trajectoire de chaque essai à côté.
"""
import argparse
import csv
import json
import os
import sys
import time
from math import comb, sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prise_jumeau3d as pj  # noqa: E402  (ajoute aussi les dossiers voisins au chemin)

DOSSIER = os.path.join(HERE, "essais")
COLONNES = ["date", "objet", "paire", "ordre", "methode", "resultat", "jumeau", "robot", "pince_mm", "vitesse", "duree_s", "remarque"]
CODES = {"r": "repose", "t": "tenu", "l": "lache", "n": "pas_tenu", "x": "annule"}
NOMS = {"rl": "RL + jumeau", "centre": "centre"}


def journal(sim):
    return os.path.join(DOSSIER, "journal_simulation.csv" if sim else "journal.csv")


def lire(sim):
    if not os.path.exists(journal(sim)):
        return []
    with open(journal(sim), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def noter(sim, ligne):
    os.makedirs(DOSSIER, exist_ok=True)
    neuf = not os.path.exists(journal(sim))
    with open(journal(sim), "a", encoding="utf-8-sig" if neuf else "utf-8", newline="") as f:
        w = csv.DictWriter(f, COLONNES, delimiter=";")          # « ; » : s'ouvre directement dans Excel français
        if neuf:
            w.writeheader()
        w.writerow(ligne)


# ------------------------------------------------------------------------------- bilan
def wilson(k, n):
    """Intervalle à 95 % d'un taux de réussite."""
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, k / n
    c, e = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - e) / (1 + z * z / n), (c + e) / (1 + z * z / n)


def mcnemar(b, c):
    """p du test exact sur les paires où une seule des deux méthodes réussit."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def bilan(sim):
    L = [x for x in lire(sim) if x["resultat"] != "annule"]
    if not L:
        print("Journal vide.")
        return
    print(f"\n{'SIMULATION' if sim else 'ROBOT RÉEL'} — {len(L)} essais, {len({x['objet'] for x in L})} objets")
    print(f"{'méthode':14s} {'essais':>6s} {'bien reposé':>12s} {'(intervalle 95 %)':>19s} {'au moins tenu':>14s} {'refusé':>7s}")
    for m in NOMS:
        X = [x["resultat"] for x in L if x["methode"] == m]
        if X:
            r, t = X.count("repose"), X.count("repose") + X.count("tenu")
            a, b = wilson(r, len(X))
            print(f"{NOMS[m]:14s} {len(X):6d} {r:5d} ({100 * r / len(X):3.0f} %) {100 * a:8.0f} à {100 * b:3.0f} % {t:8d} ({100 * t / len(X):3.0f} %) {X.count('refuse'):7d}")
    paires = {}
    for x in L:
        paires.setdefault((x["objet"], x["paire"]), {})[x["methode"]] = x["resultat"] == "repose"
    P = [p for p in paires.values() if len(p) == 2]
    b, c = sum(p["rl"] and not p["centre"] for p in P), sum(p["centre"] and not p["rl"] for p in P)
    print(f"Paires complètes : {len(P)} ; seul le RL réussit : {b}, seul le centre réussit : {c}, p = {mcnemar(b, c):.2f}")
    print("p < 0,05 : différence nette. Sinon on ne peut PAS dire qu'une méthode est meilleure.")
    print("\nPar objet (bien reposé / essais) :")
    for o in sorted({x["objet"] for x in L}):
        t = [f"{NOMS[m]} {sum(x['resultat'] == 'repose' for x in L if x['objet'] == o and x['methode'] == m)}/"
             f"{sum(x['objet'] == o and x['methode'] == m for x in L)}" for m in NOMS]
        print(f"  {o:20s} {'   '.join(t)}")


# ------------------------------------------------------------------------------- un essai
def photo(a):
    if a.simuler:
        z = np.load(a.simuler)
        return {k: z[k] for k in z.files}
    import objets_scan as osc
    ctx = osc.monde(argparse.Namespace(ip=a.ip, sim=False, vitesse=a.vitesse))   # va en pose perchée si besoin
    return ctx["photo"](ctx["q_act"])


def seulement_au_dessus(traj):
    """Ouvre la pince, va à 12 cm au-dessus de la prise, revient. L'objet n'est pas touché."""
    from trajectoire import continu
    q0 = np.array(traj["q_depart"])
    haut = np.array(traj["info"]["q_approche"])
    et = [traj["etapes"][0]]
    for nom, A, B in (("approche", q0, haut), ("retour", haut, q0)):
        P, inf = continu([A, B], traj["vitesse"])
        et.append({"type": "traj", "nom": nom, "noms": [nom + " 1"], "points": np.round(P, 6).tolist(), "vitesse": traj["vitesse"], **inf})
    return {**traj, "etapes": et}


def duree(traj):
    return sum(len(e["points"]) * .02 for e in traj["etapes"] if e["type"] == "traj")


def envoyer(a, traj):
    """Envoie au serveur de l'Ubuntu, affiche les étapes. Renvoie (code du robot, largeur de pince la plus petite tenue en mm)."""
    import lien_robot
    pinces = []

    def suivi(m):
        if "ligne" in m and not m["ligne"].startswith(("MESURE", "PINCE")):
            print("   robot :", m["ligne"])
        if "pince" in m:
            pinces.append(m["pince"])
    try:
        fin = lien_robot.executer(a.ip, traj, suivi)
    except (OSError, RuntimeError) as e:
        print(f"[ERREUR] {e}")
        return "erreur", None
    print("   fin :", "ok" if fin.get("ok") else " | ".join(fin.get("log", [])[-3:]))
    return "ok" if fin.get("ok") else "arret", (1000 * min(pinces) if pinces else None)


def essai(a, methode, paire, ordre, rng):
    print(f"\n===== {a.nom}, paire {paire}, essai {ordre}/2 : {NOMS[methode]} =====")
    z = photo(a)
    T_bc, objets, scans = pj.lire_photo(z, a.sans_scan)
    ligne = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "objet": a.nom, "paire": paire, "ordre": ordre, "methode": methode, "vitesse": a.vitesse}
    if not any(o["id"] == a.objet for o in objets):
        print("[ERREUR] objet non vu : le replacer ou choisir --objet")
        return False
    r = pj.preparer(z, T_bc, objets, scans, a.objet, a.depose, methode, vitesse=a.vitesse)
    ligne["jumeau"] = f"{r['reposes']}/{r['essais']}"
    if not r["ok"]:
        print(f"-> REFUSÉ par le jumeau : {r['raison']}. Compté comme un échec, rien n'est envoyé.")
        if not a.au_dessus:
            noter(bool(a.simuler), {**ligne, "resultat": "refuse", "robot": "non envoye", "remarque": r["raison"]})
        return True
    traj = r["traj"]
    traj["info"]["q_approche"] = [float(v) for v in r["pl"]["q"][0]]
    if a.au_dessus:
        traj = seulement_au_dessus(traj)
    else:                                             # garde de quoi refaire l'essai : photo + trajectoire
        os.makedirs(DOSSIER, exist_ok=True)
        base = os.path.join(DOSSIER, f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{''.join(c if c.isalnum() else '_' for c in a.nom)}_{methode}{'_sim' if a.simuler else ''}")
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(traj, f)
        if not a.simuler:
            np.savez_compressed(base + ".npz", **z)
    if a.viewer:
        pj.montrer(r["bras"], r["pl"])
    ligne["duree_s"] = round(duree(traj), 1)
    if a.simuler:                                     # « robot » = le jumeau, avec un frottement et une masse inconnus
        wh = z["prof_m"].shape[::-1]
        b = pj.BrasJumeau3D(objets, scans, T_bc, z["K"], wh, a.objet, rng.uniform(.4, .9), rng.uniform(.1, .7))
        note, msg = b.executer(r["pl"])
        print("   simulé :", msg)
        noter(True, {**ligne, "resultat": "repose" if note >= 1 else "tenu" if note > 0 else "pas_tenu", "robot": "simule", "remarque": msg})
        return True
    print(f"Mouvement : {ligne['duree_s']} s à vitesse {a.vitesse}, dépose en x={r['pl']['xy2'][0]:.2f} y={r['pl']['xy2'][1]:+.2f} m (zone libre ?)")
    if input("Envoyer au robot ? Taper « oui » (autre chose = annuler) : ").strip().lower() != "oui":
        if not a.au_dessus:
            noter(False, {**ligne, "resultat": "annule", "robot": "non envoye"})
        return False
    code, pince = envoyer(a, traj)
    if a.au_dessus:
        print("La pince est-elle bien passée au-dessus de l'objet, doigts dans le bon sens ? Si non : ne pas lancer de prise.")
        return code == "ok"
    while True:
        c = input("Résultat ? r = bien reposé (debout, < 2 cm) / t = tenu mais mal reposé / l = lâché en route / "
                  "n = pas tenu / x = ne pas compter (problème extérieur) : ").strip().lower()
        if c in CODES:
            break
    noter(False, {**ligne, "resultat": CODES[c], "robot": code, "pince_mm": "" if pince is None else round(pince, 1),
                  "remarque": input("Remarque (Entrée = rien) : ").strip()})
    if code != "ok" and c != "n":
        print("Le robot s'est arrêté avant la fin : comprendre pourquoi avant de continuer.")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="IP de l'Ubuntu (serveur_robot.py lancé)")
    ap.add_argument("--simuler", help="photo .npz : même déroulé sans robot")
    ap.add_argument("--nom", help="nom de l'objet dans le journal")
    ap.add_argument("--paires", type=int, default=1)
    ap.add_argument("--objet", type=int, default=1)
    ap.add_argument("--depose", type=float, nargs=2)
    ap.add_argument("--vitesse", type=float, default=0.1)
    ap.add_argument("--au-dessus", action="store_true")
    ap.add_argument("--sans-scan", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.bilan:
        for sim in (False, True):
            if os.path.exists(journal(sim)):
                bilan(sim)
        if not os.path.exists(journal(False)):
            print("(aucun essai réel pour l'instant)")
        return
    if bool(a.ip) == bool(a.simuler) or not a.nom:
        ap.error("il faut --nom, et soit --ip soit --simuler")
    rng = np.random.default_rng()
    if a.au_dessus:
        if a.simuler:
            ap.error("--au-dessus est un test du robot : avec --ip")
        essai(a, "rl", 0, 1, rng)
        return
    debut = max([int(x["paire"]) for x in lire(bool(a.simuler)) if x["objet"] == a.nom], default=0) + 1
    for paire in range(debut, debut + a.paires):
        for ordre, m in enumerate(rng.permutation(["rl", "centre"]), 1):
            if a.ip:
                input(f"\nPose « {a.nom} » sur sa marque (même position et même sens pour les 2 essais de la paire), puis Entrée : ")
            if not essai(a, str(m), paire, ordre, rng):
                print("Arrêt de la série. Relancer la même commande pour continuer (nouvelle paire).")
                bilan(bool(a.simuler))
                return
    bilan(bool(a.simuler))


if __name__ == "__main__":
    main()
