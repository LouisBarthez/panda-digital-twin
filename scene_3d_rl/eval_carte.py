"""Évaluation sur des scènes jamais vues (1 à 3 objets quelconques) : python scene_3d_rl/eval_carte.py [500]"""
import json
import os
import sys
import time

import numpy as np

from env_carte import EnvCarte, P
from politique_carte import FIN, PolitiqueCarte

HERE = os.path.dirname(os.path.abspath(__file__))


def par_dessus(env, i):
    """Règle simple : monter au-dessus de l'objet le plus haut vu par la caméra, traverser, redescendre."""
    s = env.etat(i)
    h = env.obs()[0][i, 0].max()
    n_haut = int(np.ceil(max(0.0, h + 0.05) / 0.06))
    code = 0
    for _ in range(n_haut):
        if code in (0, 4):
            code = env.L.ec_un(i, 24, FIN)
    while code in (0, 4):
        s = env.etat(i)
        d = s["but"] - s["p"]
        loin = np.hypot(*d[:2]) > 0.045
        a = 8 + int(np.round(np.arctan2(d[1], d[0]) / (np.pi / 4))) % 8 if loin else 25
        code = env.L.ec_un(i, a, FIN)
    env.L.ec_retour(i)
    return code == 1


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    env = EnvCarte(1, 999)
    env.L.ec_facile(0.3)
    pol = PolitiqueCarte(env=env)
    aveugle = PolitiqueCarte("rl_sans_carte.pt", env=env) if os.path.exists(os.path.join(HERE, "rl_sans_carte.pt")) else None
    R = []
    for k in range(n):
        env.L.ec_reset(0, 10 ** 7 + k)
        s = env.etat(0)
        r = {"seed": 10 ** 7 + k, "n_objets": len(s["ob"]), "h_max": float(s["ob"][:, 5].max())}
        r["direct"] = bool(env.L.ec_direct(0))
        r["par_dessus"] = bool(par_dessus(env, 0))
        t = time.time()
        ok, essai, premier = pol.essayer(0, 10, k)
        r["rl_ms"], r["rl"], r["rl_jumeau"], r["essai"], r["code1"] = 1000 * (time.time() - t), premier == 1, ok, essai, premier
        r["rl_lon"] = env.etat(0)["lon"] if ok else None
        env.L.ec_retour(0)
        if aveugle:
            ok, _, premier = aveugle.essayer(0, 10, k)
            r["sans_carte"], r["sans_carte_jumeau"] = premier == 1, ok
            env.L.ec_retour(0)
        t = time.time()
        ref = env.reference(0, 3000)
        r["ref_ms"], r["reference"], r["ref_lon"] = 1000 * (time.time() - t), ref is not None, ref[0] if ref else None
        R.append(r)
    json.dump(R, open(os.path.join(HERE, "resultats_carte.json"), "w"), indent=0)
    M = [m for m in ("direct", "par_dessus", "sans_carte", "sans_carte_jumeau", "rl", "rl_jumeau", "reference") if m in R[0]]
    fais = [r for r in R if any(r[m] for m in M)]            # au moins une méthode trouve un chemin
    gr = {"toutes": fais, "tout droit bloqué": [r for r in fais if not r["direct"]],
          "objet > 30 cm, bloqué": [r for r in fais if not r["direct"] and r["h_max"] > 0.3]}
    print(f"{len(fais)} scènes faisables sur {n}")
    for m in M:
        print(f"{m:20s} " + "   ".join(f"{g}: {np.mean([r[m] for r in L]):.1%} ({len(L)})" for g, L in gr.items()))
    print("RL temps médian %.0f ms, p95 %.0f ms ; référence médian %.0f ms, p95 %.0f ms" % (
        *np.percentile([r["rl_ms"] for r in fais], [50, 95]), *np.percentile([r["ref_ms"] for r in fais], [50, 95])))


if __name__ == "__main__":
    main()
