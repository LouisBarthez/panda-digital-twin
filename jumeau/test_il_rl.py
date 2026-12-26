"""Test massif : IL, RL et planificateur (expert) sur les MÊMES scènes tirées au hasard, dans le jumeau.

    python jumeau/test_il_rl.py --n 500 --coeurs 6        -> lance (ou continue) le test, puis affiche le tableau
    python jumeau/test_il_rl.py --bilan                   -> tableau des scènes déjà faites
    options : --sans-erreurs (positions parfaites), --graine 1000 (1re scène), --neuf (efface et recommence)

Chaque scène : cube, cible et planche au hasard (à plat, sur la tranche ou debout), départ en pose perchée.
Erreurs de mesure, comme au labo : le modèle reçoit des positions un peu fausses (écarts-types : cube 1,5 mm et 2,5°,
cible 2 mm, planche 5 mm et 1,5°), mais le mouvement est joué dans la VRAIE scène, avec la physique.
Réussi = aucun contact interdit et cube posé à moins de 15 mm de la cible.
« Seul » = le modèle a trouvé la route lui-même, sans le planificateur de secours.
Les scènes que ni l'IL, ni le RL, ni le planificateur ne réussissent sont comptées à part (souvent impossibles).
Résultats : jumeau/test_il_rl_libre.json (sauvé au fur et à mesure : Ctrl+C puis relancer continue).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

SORTIE = os.path.join(HERE, "test_il_rl_libre.json")
POLITIQUES = ("il", "rl", "expert")
_W = {}


def scene(graine, erreurs=True):
    """(vraie scène, scène mesurée) : chacune = (cube, lacet, cible, planche)."""
    from planche import tirer_scene
    rng = np.random.default_rng(graine)
    s = tirer_scene(rng)
    e = rng.normal(size=8) * (1.0 if erreurs else 0.0)
    vrai = (np.array(s["cube_xy"]), s["cube_lacet_deg"], np.array(s["cible_xy"]),
            {"posture": s["posture"], "x": s["planche_xy"][0], "y": s["planche_xy"][1], "lacet": s["planche_lacet"]})
    c, la, t, p = vrai
    vu = (c + .0015 * e[:2], la + 2.5 * e[2], t + .002 * e[3:5],
          {**p, "x": p["x"] + .005 * e[5], "y": p["y"] + .005 * e[6], "lacet": p["lacet"] + np.radians(1.5) * e[7]})
    return vrai, vu, s


def une_scene(graine, erreurs):
    import planif_planche as P
    from planif_expert import rejouer_tout
    if not _W:
        import torch
        torch.set_num_threads(1)
        _W["j"] = P.JumeauPlanche()
        P.prechauffer()
        # le secours est le même calcul pour les trois : fait une seule fois par scène
        pl = P._generateur().pl
        vrai_plan = pl.planifier
        _W["cache"] = {}

        def planifier(det, q0, retour=False):
            if _W["g"] not in _W["cache"]:
                _W["cache"].clear()
                _W["cache"][_W["g"]] = vrai_plan(det, q0, retour=retour)
            plan, msg = _W["cache"][_W["g"]]
            return (None if plan is None else [dict(st) for st in plan]), msg
        pl.planifier = planifier
    j, _W["g"] = _W["j"], graine
    vrai, vu, s = scene(graine, erreurs)
    r = {"graine": graine, "posture": s["posture"], "lieu": "chemin" if s["sur_chemin"] else "ailleurs"}
    for pol in ("expert", "il", "rl"):
        t = time.time()
        et, msg, info = P.planifier_planche(P.OBS_Q, vu[0], vu[1], vu[2], vu[3], pol)
        dt = time.time() - t
        j.poser_planche(vrai[3])
        b = rejouer_tout(j, P.OBS_Q, vrai[0], vrai[1], vrai[2], et) if et else {"ok": False, "message": "pas de plan : " + msg}
        r[pol] = {"ok": bool(b["ok"]), "seul": pol == "expert" or ("secours" not in info and info.get("rang", 0) >= 0),
                  "poignet": info.get("poignet_total_deg"), "duree_s": round(dt, 2), "mm": b.get("erreur_depose_mm"),
                  "message": b["message"]}
    return r


def bilan(R):
    faisables = [r for r in R if any(r[p]["ok"] for p in POLITIQUES)]
    print(f"\n{len(R)} scènes, dont {len(R) - len(faisables)} que personne ne réussit (retirées du tableau)")
    print("\nRéussi SANS le planificateur de secours (planificateur = l'expert, seul) :")
    print(f"{'':20s}{'scènes':>8s}{'IL':>14s}{'RL':>14s}{'planificateur':>16s}")
    lignes = [(a, b) for a in ("plat", "tranche", "debout") for b in ("chemin", "ailleurs")] + [(None, None)]
    for po, li in lignes:
        L = [r for r in faisables if po is None or (r["posture"], r["lieu"]) == (po, li)]
        if not L:
            continue
        v = {p: sum(r[p]["ok"] and r[p]["seul"] for r in L) for p in POLITIQUES}
        print(f"{(po + ' ' + li) if po else 'TOUTES':20s}{len(L):8d}" + "".join(
            f"{v[p]:>{w - 6}d} {100 * v[p] / len(L):4.0f}%" for p, w in zip(POLITIQUES, (14, 14, 16))))
    print("\nAvec le planificateur de secours : " + ", ".join(
        f"{p.upper()} {100 * np.mean([r[p]['ok'] for r in faisables]):.1f} %" for p in ("il", "rl")))
    a = sum(r["rl"]["ok"] and r["rl"]["seul"] and not (r["il"]["ok"] and r["il"]["seul"]) for r in faisables)
    b = sum(r["il"]["ok"] and r["il"]["seul"] and not (r["rl"]["ok"] and r["rl"]["seul"]) for r in faisables)
    n = a + b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0
    print(f"Le RL réussit seul là où l'IL n'y arrive pas : {a} scènes ; l'inverse : {b} (probabilité que ce soit du hasard : {p:.2g})")
    for q in ("il", "rl"):                                 # le secours n'est calculé qu'une fois par scène : on rajoute son temps
        t = [r[q]["duree_s"] + (0 if r[q]["seul"] else r["expert"]["duree_s"]) for r in faisables]
        print(f"{q.upper():7s} + secours : calcul moyen {np.mean(t):.1f} s (planificateur seul : {np.mean([r['expert']['duree_s'] for r in faisables]):.1f} s)")
    for q in POLITIQUES:
        L = [r[q] for r in faisables if r[q]["ok"] and r[q]["seul"]]
        d = [x["duree_s"] for x in L]
        print(f"{q.upper():7s} calcul médian {np.median(d):5.2f} s, 95 % des cas sous {np.percentile(d, 95):5.1f} s ; "
              f"poignet total médian {np.median([x['poignet'] for x in L]):.0f}° ; dépose à {np.median([x['mm'] for x in L]):.1f} mm")
    for q in POLITIQUES:
        print(f"{q.upper():7s} collisions pendant le mouvement : {sum('COLLISION' in r[q]['message'] for r in faisables)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--coeurs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--graine", type=int, default=1000)
    ap.add_argument("--sans-erreurs", action="store_true")
    ap.add_argument("--neuf", action="store_true")
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    sortie = SORTIE.replace(".json", "_parfait.json") if a.sans_erreurs else SORTIE
    R = {} if a.neuf or not os.path.exists(sortie) else {r["graine"]: r for r in json.load(open(sortie, encoding="utf-8"))}
    if not a.bilan:
        reste = [g for g in range(a.graine, a.graine + a.n) if g not in R]
        print(f"{len(R)} scènes déjà faites, {len(reste)} à faire sur {a.coeurs} cœurs...")
        t = time.time()

        def sauver():
            with open(sortie + ".tmp", "w", encoding="utf-8") as f:
                json.dump([R[g] for g in sorted(R)], f, ensure_ascii=False)
            os.replace(sortie + ".tmp", sortie)
        with ProcessPoolExecutor(a.coeurs) as ex:
            F = [ex.submit(une_scene, g, not a.sans_erreurs) for g in reste]
            try:
                for k, f in enumerate(as_completed(F), 1):
                    r = f.result()
                    R[r["graine"]] = r
                    if k % 20 == 0 or k == len(F):
                        sauver()
                        print(f"  {k}/{len(F)}  ({(time.time() - t) / k * (len(F) - k) / 60:.0f} min restantes)", flush=True)
            except KeyboardInterrupt:
                ex.shutdown(wait=False, cancel_futures=True)
                sauver()
                print("arrêté, résultats gardés : relancer la même commande pour continuer")
    if R:
        bilan([R[g] for g in sorted(R)])


if __name__ == "__main__":
    main()
