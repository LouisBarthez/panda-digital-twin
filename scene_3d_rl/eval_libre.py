"""PARTIES 2 et 4 — Mesure : chaque méthode SEULE (planificateur de secours coupé), sur les mêmes scènes au hasard.

    python scene_3d_rl/eval_libre.py --n 20                     (graine 800000 : mêmes scènes que le tableau de la doc)
    python scene_3d_rl/eval_libre.py --bilan                    (refait le tableau à partir de resultats_il_rl.json)

Chaîne complète : scène mesurée avec des erreurs réalistes -> plan -> trajectoire continue -> physique sur la vraie scène.
Réussi = cube posé à moins de 15 mm de la cible, aucun contact interdit.
"""
import argparse
import json
import os
import sys
import time
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "jumeau"), HERE]
import planif_planche as P  # noqa: E402
import test_il_rl as T  # noqa: E402
from planif_expert import rejouer_tout  # noqa: E402

SORTIE = os.path.join(HERE, "resultats_il_rl.json")
METHODES = ("il_ancien", "rl_ancien", "hasard", "il", "rl", "expert")


def mesurer(n, graine, methodes, pas=1, sortie=None):
    j, R = P.JumeauPlanche(), []
    P.prechauffer()
    pl = P._generateur().pl
    vrai_planificateur = pl.planifier
    for g in range(graine, graine + n * pas, pas):
        vrai, vu, s = T.scene(g)
        r = {"g": g, "posture": s["posture"], "chemin": bool(s["sur_chemin"])}
        for m in methodes:
            pl.planifier = vrai_planificateur if m == "expert" else (lambda *a, **k: (None, "secours coupé"))
            t = time.time()
            et, msg, inf = P.planifier_planche(P.OBS_Q, *vu, m)
            dt, ok = time.time() - t, False
            if et:
                j.poser_planche(vrai[3])
                b = rejouer_tout(j, P.OBS_Q, vrai[0], vrai[1], vrai[2], et)
                ok, msg = bool(b["ok"]), b["message"]
            r[m] = {"ok": ok, "m": msg, "dt": dt, "tour": inf.get("poignet_total_deg"), "incl": inf.get("inclinaison_deg"),
                    "arrets": inf.get("n_arrets"), "cont": inf.get("continu")}
        pl.planifier = vrai_planificateur
        R.append(r)
        if sortie:
            json.dump(R, open(sortie, "w", encoding="utf-8"), ensure_ascii=False)
        print(g, s["posture"], {m: "ok" if r[m]["ok"] else r[m]["m"][:50] for m in methodes}, flush=True)
    return R


def bilan(R):
    M = [m for m in METHODES if m in R[0]]
    F = [r for r in R if any(r[m]["ok"] for m in M)]
    print(f"\n{len(R)} scènes, {len(R) - len(F)} que personne ne réussit (retirées)\n{'':22s}{'scènes':>7s}" + "".join(f"{m:>14s}" for m in M))
    for c in [("plat", True), ("plat", False), ("tranche", True), ("tranche", False), ("debout", True), ("debout", False), None]:
        X = [r for r in F if c is None or (r["posture"], r["chemin"]) == c]
        if X:
            nom = "TOUTES" if c is None else f"{c[0]} {'sur le chemin' if c[1] else 'ailleurs'}"
            print(f"{nom:22s}{len(X):7d}" + "".join(f"{sum(r[m]['ok'] for r in X):8d} {100 * np.mean([r[m]['ok'] for r in X]):3.0f} %" for m in M))
    for m in M:
        K = [r[m] for r in F if r[m]["ok"]]
        print(f"{m:10s} calcul médian {np.median([r[m]['dt'] for r in F]):.1f} s ; poignet total médian {np.median([x['tour'] for x in K]):.0f}°, "
              f"plus de 180° : {sum(x['tour'] > 180 for x in K)} ; collisions : {sum('COLLISION' in str(r[m]['m']) for r in F)}")
    for a in M:
        if a != "rl" and "rl" in M:
            x, y = (sum(r[p]["ok"] and not r[q]["ok"] for r in F) for p, q in (("rl", a), (a, "rl")))
            n = x + y
            p = min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
            print(f"rl contre {a} : {x} scènes gagnées, {y} perdues, p = {p:.2g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--graine", type=int, default=800000)
    ap.add_argument("--methodes", nargs="+", default=["il", "rl", "expert"], choices=METHODES)
    ap.add_argument("--pas", type=int, default=1, help="une scène sur PAS (plusieurs processus)")
    ap.add_argument("--sortie", help="fichier où garder les résultats")
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.bilan:
        R = json.load(open(SORTIE, encoding="utf-8"))
    else:
        R = mesurer(a.n, a.graine, a.methodes, a.pas, a.sortie)
    bilan(R)
