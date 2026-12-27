"""PARTIE 9 — Crash-test du transport avec la planche : à partir de quand ça casse ?

    python jumeau/crash_test.py --n 60 --coeurs 3
    python jumeau/crash_test.py --bilan

On planifie sur la scène MESURÉE (erreurs normales du labo + UNE erreur en plus), puis on joue la VRAIE scène avec la physique.
Pour le frottement, le serrage et la masse, le plan est normal et c'est la vraie scène qui est plus difficile.
Une scène gardée = planche debout ou sur la tranche, réussie par le RL sans erreur en plus. Planificateur de secours coupé.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

SORTIE = os.path.join(HERE, "resultats_crash_test.json")
MESURE = {"planche décalée (mm)": ("pl", (5, 10, 15, 20, 30, 40)), "planche tournée (degrés)": ("pla", (3, 6, 10, 15)),
          "cube décalé (mm)": ("cu", (5, 10, 15, 20, 30)), "cube tourné (degrés)": ("cua", (5, 10, 15, 20, 30))}
PHYSIQUE = {"frottement doigts / cube": ("mu", (1.0, .7, .5, .4, .3, .2)), "serrage (part du serrage normal)": ("f", (.5, .25, .1)),
            "masse du cube (fois)": ("ma", (2, 5, 10))}
_W = {}


def une_scene(g):
    import test_il_rl as T
    import planif_planche as P
    from planif_expert import rejouer_tout
    if not _W:
        import torch
        torch.set_num_threads(1)
        P.prechauffer()
        P._generateur().pl.planifier = lambda *a, **k: (None, "secours coupé")
        _W["j"] = P.JumeauPlanche()
        m = _W["j"].model
        _W["m0"] = [m.geom_friction.copy(), m.actuator_gainprm.copy(), m.actuator_biasprm.copy(), m.body_mass.copy(), m.body_inertia.copy()]
    j = _W["j"]
    m = j.model
    vrai, vu, s = T.scene(g)
    if s["posture"] == "plat":
        return None

    def remettre():
        for a, b in zip((m.geom_friction, m.actuator_gainprm, m.actuator_biasprm, m.body_mass, m.body_inertia), _W["m0"]):
            a[:] = b
        mujoco.mj_setConst(m, mujoco.MjData(m))

    def jouer(et):
        j.poser_planche(vrai[3])
        b = rejouer_tout(j, P.OBS_Q, vrai[0], vrai[1], vrai[2], et)
        return [bool(b["ok"]), b["message"][:70]]

    def essai(vu, pol):
        et, msg, _ = P.planifier_planche(P.OBS_Q, *vu, pol)
        return jouer(et) if et else [False, "pas de plan : " + msg[:50]]
    remettre()
    et, _, _ = P.planifier_planche(P.OBS_Q, *vu, "rl")
    base = jouer(et) if et else [False, ""]
    if not base[0]:
        return None
    rng = np.random.default_rng(g)
    u, sg = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1])
    dirn, r = np.array([np.cos(u), np.sin(u)]), {"g": g, "posture": s["posture"], "rl": {"normal": base}, "il": {"normal": essai(vu, "il")}}
    c, la, t, p = vu
    for cle, vals in MESURE.values():
        for v in vals:
            d = v / 1000 * dirn
            x = {"pl": (c, la, t, {**p, "x": p["x"] + d[0], "y": p["y"] + d[1]}), "pla": (c, la, t, {**p, "lacet": p["lacet"] + sg * np.radians(v)}),
                 "cu": (c + d, la, t, p), "cua": (c, la + sg * v, t, p)}[cle]
            for pol in ("rl", "il"):
                r[pol][f"{cle}{v}"] = essai(x, pol)
    doigts = {m.body(n).id for n in ("left_finger", "right_finger")}
    cb = m.body("cube").id
    ag = m.actuator("actuator8").id
    for cle, vals in PHYSIQUE.values():
        for v in vals:
            remettre()
            if cle == "mu":                                   # MuJoCo garde le plus grand des deux : on baisse les deux
                for k in range(m.ngeom):
                    if m.geom_bodyid[k] in doigts:
                        m.geom_friction[k, 0] = .01
                m.geom_friction[m.geom("cube_geom").id, 0] = v
            elif cle == "f":
                m.actuator_gainprm[ag] *= v
                m.actuator_biasprm[ag] *= v
            else:
                m.body_mass[cb] *= v
                m.body_inertia[cb] *= v
                mujoco.mj_setConst(m, mujoco.MjData(m))       # sinon la simulation diverge
            r["rl"][f"{cle}{v}"] = jouer(et)
    remettre()
    return r


def bilan(R):
    print(f"{len(R)} scènes (planche debout {sum(r['posture'] == 'debout' for r in R)}, sur la tranche {sum(r['posture'] != 'debout' for r in R)})")
    f = lambda pol, k: 100 * np.mean([r[pol][k][0] for r in R])          # noqa: E731
    ch = lambda pol, k: sum("COLLISION" in r[pol][k][1] for r in R)      # noqa: E731
    print(f"{'':40s}{'RL réussi':>11s}{'chocs':>7s}{'refus':>7s}{'IL réussi':>12s}{'chocs':>7s}{'refus':>7s}")
    re_ = lambda pol, k: sum(r[pol][k][1].startswith("pas de plan") for r in R)     # noqa: E731
    lignes = [("normal", "normal")] + [(f"{n} {v}", f"{c}{v}") for n, (c, V) in {**MESURE, **PHYSIQUE}.items() for v in V]
    for nom, k in lignes:
        print(f"{nom:40s}{f('rl', k):9.0f} %{ch('rl', k):7d}{re_('rl', k):7d}" + (f"{f('il', k):10.0f} %{ch('il', k):7d}{re_('il', k):7d}" if k in R[0]["il"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60, help="scènes à garder")
    ap.add_argument("--graine", type=int, default=950000)
    ap.add_argument("--coeurs", type=int, default=2)
    ap.add_argument("--sortie", default=SORTIE)
    ap.add_argument("--bilan", action="store_true")
    a = ap.parse_args()
    if a.bilan:
        return bilan(json.load(open(a.sortie, encoding="utf-8")))
    R, vus = [], 0
    with ProcessPoolExecutor(a.coeurs) as ex:
        F, g = {ex.submit(une_scene, a.graine + k) for k in range(2 * a.coeurs)}, a.graine + 2 * a.coeurs
        while F and len(R) < a.n:
            fini = next(as_completed(F))
            F.remove(fini)
            vus += 1
            if fini.result():
                R.append(fini.result())
                json.dump(sorted(R, key=lambda x: x["g"]), open(a.sortie, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"{len(R)}/{a.n} gardées, {vus} tirées", flush=True)
            if len(R) + len(F) < a.n + a.coeurs:
                F.add(ex.submit(une_scene, g))
                g += 1
        for x in F:
            x.cancel()
    bilan(R)


if __name__ == "__main__":
    main()
