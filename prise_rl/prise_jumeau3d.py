"""D435 -> jumeau 3D -> prise choisie par le RL -> trajectoire du Panda vérifiée dans le jumeau (touche E, sans robot).

    python prise_rl/prise_jumeau3d.py --hors-ligne scene_3d/scans/2026-11-27_18-01-12/vue_00.npz --viewer
    options : --objet 1 (numéro affiché), --depose 0.50 0.15 (x y, m), --modele prise_rl.pt, --sans-scan

Le jumeau 3D (scene_3d/jumeau_3d.py) fournit la scène : objets scannés ou formes simples. L'objet choisi devient
mobile, les autres restent des obstacles. La politique ne voit que la photo réelle. Le jumeau essaie ses
meilleures propositions avec plusieurs frottements et masses (on ne les connaît pas) et garde celle qui tient.
Sortie : prise_rl/derniere_prise_rl.json, même format que jumeau/derniere_trajectoire.json. RIEN n'est envoyé au
robot par ce script. Limite : trajets en ligne droite articulaire ; si un autre objet gêne, la prise est refusée.
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("scene_3d", "scene_3d_rl", "jumeau", "perception", "common"):
    sys.path.insert(0, os.path.join(HERE, "..", d))
sys.path.insert(0, HERE)
import jumeau_3d as j3  # noqa: E402
from env_prise import LACHER, carte_locale, ouverture, z_prise  # noqa: E402
from eval_bras import OBS_Q, BrasObjet  # noqa: E402
from objets_d435 import detecter_objets, nuage_base  # noqa: E402
from planif_expert import CORPS_ROBOT, TCP_OFFSET, vers_json  # noqa: E402
from politique_prise import ANGLES, PolitiquePrise  # noqa: E402
from recalage_d435 import recaler  # noqa: E402
from twin_scene import red_z  # noqa: E402


class BrasJumeau3D(BrasObjet):
    """Panda complet dans la scène perçue ; l'objet n° `num` est mobile."""

    def __init__(self, objets, scans, T_bc, K, wh, num, frottement=.6, masse=.3, dec=(0., 0.)):
        s, self.infos = j3.construire_scene(objets, scans, T_bc, K, wh)
        for n in CORPS_ROBOT:
            s.body(n).gravcomp = 1.0
        s.option.cone, s.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
        s.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[.004, 0, 0])
        g = s.geom("d435_boitier")
        g.contype = g.conaffinity = 1
        a = s.actuator("actuator8")
        a.gainprm[0], a.biasprm[0] = 24 / 255, -20
        b = s.body(f"objet{num}")
        b.name = "objet"
        b.add_freejoint()
        solides = [g for g in b.geoms if g.contype]
        for g in b.geoms:
            g.mass = masse / len(solides) if g.contype else 0.0
            g.friction, g.condim = [frottement, .005, .0001], 4
        self.n_corps = np.array([0., 0., 1.])
        b.pos = [b.pos[0] + dec[0], b.pos[1] + dec[1], b.pos[2]]
        self._preparer(s, np.r_[b.pos, b.quat])

    def recaler_sur_photo(self, z, T_bc, centre, n=400, portee=.02):
        """Décalage (dx, dy) qui colle le mieux l'objet virtuel à la profondeur mesurée.

        Le jumeau place le scan d'après le centre vu de dessus, biaisé de 1 cm environ (on ne voit qu'une face).
        On lance les rayons de la caméra sur l'objet virtuel et on compare les distances à la photo."""
        m, d = self.m, self.d
        d.qpos[self.qo:self.qo + 7] = self.pose0
        mujoco.mj_forward(m, d)
        P, _, _ = nuage_base(z["prof_m"], z["K"], T_bc)
        P = P[(np.abs(P[:, :2] - centre) < .10).all(1)]
        P = P[P[:, 2] - red_z(P[:, 0], P[:, 1]) > .02]
        P = P[np.random.default_rng(0).choice(len(P), min(n, len(P)), False)]
        G = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.o and m.geom_contype[g]
             and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        if not G:
            return np.zeros(2), None, None
        cam = T_bc[:3, 3]
        L = np.linalg.norm(P - cam, axis=1)
        dirs = (P - cam) / L[:, None]

        def ecart(dx, dy):
            o, e = cam - [dx, dy, 0], 0.0
            for u, li in zip(dirs, L):
                t = [x for x in (mujoco.mj_rayMesh(m, d, g, o, u) for g in G) if x >= 0]
                e += min(abs(min(t) - li), .03) if t else .03
            return 1000 * e / len(L)
        e0, best = ecart(0, 0), (np.inf, 0., 0.)
        for pas, larg in ((.005, portee), (.002, .004)):
            c = best[1:]
            for x in np.arange(-larg, larg + 1e-6, pas):
                for y in np.arange(-larg, larg + 1e-6, pas):
                    best = min(best, (ecart(c[0] + x, c[1] + y), c[0] + x, c[1] + y))
        return np.array(best[1:]), e0, best[0]


class SceneVue:
    """Ce que la politique voit : la carte des hauteurs de la vraie photo autour de l'objet."""

    def __init__(self, z, T_bc, objet):
        P, u, v = nuage_base(z["prof_m"], z["K"], T_bc)
        c = np.array(objet["centre_xyz"][:2])
        P = P[(u % 4 == 0) & (v % 4 == 0) & (np.abs(P[:, :2] - c) < .17).all(1)]
        self.carte, self.centre = carte_locale(P)


def propositions(pol, vue, bras, xy2, k):
    """Les k meilleures prises du RL faisables par le bras, assez différentes (2 cm, 30° ou autre profondeur)."""
    L = []
    for i, j, a, p, q in pol.classer(vue.carte, 400):
        xy, z = z_prise(vue.carte, vue.centre, i, j, p)
        if any(np.linalg.norm(xy - x) < .02 and abs((a - b + 6) % 12 - 6) * 15 < 30 and p == c for x, b, c in (t[2] for t in L)):
            continue
        # la même prise main retournée de 180° est équivalente pour les doigts : on garde celle qui tourne le moins
        deux = [bras.plan(xy, ANGLES[b], z, ouv=ouverture(p), xy2=xy2) for b in (a, (a + 12) % 24)]
        pl = min((x for x in deux if x is not None), key=lambda x: x["poignet"], default=None)
        if pl is not None:
            L.append((q, pl, (xy, a, p)))
            if len(L) == k:
                break
    return [t[:2] for t in L]


def etapes(pl, largeur):
    q1, q2, q3, q4 = pl["q"]
    return [{"type": "ouvrir", "largeur": 2 * pl["ouv"]}, {"type": "q", "nom": "approche 1", "q": q1},
            {"type": "q", "nom": "descente 1", "q": q2}, {"type": "saisir", "largeur": round(largeur, 4), "force": 20.0},
            {"type": "q", "nom": "montee 1", "q": q1}, {"type": "q", "nom": "transport 1", "q": q3},
            {"type": "q", "nom": "depose 1", "q": q4}, {"type": "ouvrir", "largeur": round(min(.08, largeur + 2 * LACHER), 4)},
            {"type": "q", "nom": "remontee 1", "q": q3}, {"type": "q", "nom": "retour 1", "q": OBS_Q}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hors-ligne", required=True, help="photo D435 (.npz) prise en pose perchée")
    ap.add_argument("--objet", type=int, default=1)
    ap.add_argument("--depose", type=float, nargs=2)
    ap.add_argument("--modele", default="prise_rl.pt")
    ap.add_argument("--sans-scan", action="store_true")
    ap.add_argument("--essais", type=int, default=20)
    ap.add_argument("--candidats", type=int, default=8, help="nombre de propositions du RL essayées dans le jumeau")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    z = np.load(a.hors_ligne)
    with open(os.path.join(HERE, "..", "perception", "d435_pose_hand.json")) as f:
        T_ec = np.array(json.load(f)["T_EE_cam"])
    T_bc, rec = recaler(z["prof_m"], z["couleur"], z["K"], z["T_base_EE"] @ T_ec)
    objets, _, _ = detecter_objets(z["prof_m"], z["couleur"], z["K"], T_bc)
    if not objets:
        raise SystemExit("aucun objet vu")
    for o in objets:
        print(f"objet {o['id']} : {o['forme']}, dims {[round(100 * x, 1) for x in o['dims_m']]} cm, centre {o['centre_xyz'][:2]}")
    objet = next(o for o in objets if o["id"] == a.objet)
    scans = None if a.sans_scan else j3.charger_scans("reel")
    wh = z["prof_m"].shape[::-1]
    bras = BrasJumeau3D(objets, scans, T_bc, z["K"], wh, a.objet)
    print("jumeau :", next(i for i in bras.infos if i["id"] == a.objet), "| recalage", rec.get("ok"))
    dec, e0, e1 = bras.recaler_sur_photo(z, T_bc, np.array(objet["centre_xyz"][:2]))
    if e0 is not None:
        print(f"objet recalé sur la photo de {1000 * np.linalg.norm(dec):.0f} mm (écart moyen {e0:.1f} -> {e1:.1f} mm)")
        bras = BrasJumeau3D(objets, scans, T_bc, z["K"], wh, a.objet, dec=dec)
    t = time.time()
    P = propositions(PolitiquePrise(a.modele), SceneVue(z, T_bc, objet), bras, a.depose, a.candidats)
    if not P:
        raise SystemExit("aucune prise faisable par le bras")

    def essayer(pl, graine, n):
        """n essais dans le jumeau, frottement et masse tirés au hasard."""
        rng, R = np.random.default_rng(graine), []
        for _ in range(n):
            b = BrasJumeau3D(objets, scans, T_bc, z["K"], wh, a.objet, rng.uniform(.4, .9), rng.uniform(.1, .7), dec)
            r = b.executer(pl)
            R.append((r[0], getattr(b, "largeur", np.nan), r[1]))
        return R
    print(f"{len(P)} propositions du RL faisables par le bras, essayées dans le jumeau :")
    notes = []
    for k, (q, pl) in enumerate(P):
        R = essayer(pl, 0, 4)
        notes.append(np.mean([x[0] for x in R]))
        print(f"  n° {k + 1} : note du RL {q:.2f}, poignet {pl['poignet']:3.0f}° -> bien reposé {sum(x[0] >= 1 for x in R)}/4, "
              f"tenu {sum(x[0] > 0 for x in R)}/4")
        if notes[-1] >= 1 and k >= 2:
            break
    k = max(range(len(notes)), key=lambda i: (notes[i], -P[i][1]["poignet"]))
    pl = P[k][1]
    R = essayer(pl, 1, a.essais)                     # essais neufs : pas ceux qui ont servi à choisir
    ok, tenu = sum(x[0] >= 1 for x in R), sum(x[0] > 0 for x in R)
    print(f"-> proposition n° {k + 1} gardée : reposé correctement {ok}/{len(R)}, tenu {tenu}/{len(R)} "
          f"(essais neufs) ; ouverture {2000 * pl['ouv']:.0f} mm, poignet {pl['poignet']:.0f}°, "
          f"dépose {np.round(pl['xy2'], 3)} ; {time.time() - t:.0f} s")
    if ok >= .8 * len(R):
        larg = float(np.median([x[1] for x in R if x[0] > 0]))
        info = {"objet": objet["dims_m"], "reussite_jumeau": ok / len(R), "essais": len(R), "proposition": k + 1}
        with open(os.path.join(HERE, "derniere_prise_rl.json"), "w", encoding="utf-8") as f:
            json.dump(vers_json(etapes(pl, larg), OBS_Q, 0.1, info), f, indent=1)
        print("-> prise_rl/derniere_prise_rl.json (non envoyée au robot)")
    else:
        print("-> REFUSÉ : moins de 80 % de réussite dans le jumeau, aucune trajectoire écrite")
    if a.viewer:
        from mujoco import viewer
        with viewer.launch_passive(bras.m, bras.d) as v:
            n = [0]

            def image():
                n[0] += 1
                if n[0] % 3 == 0:
                    v.sync()
                    time.sleep(.03)
            print(bras.executer(pl, image=image)[1])
            while v.is_running():
                time.sleep(.1)


if __name__ == "__main__":
    main()
