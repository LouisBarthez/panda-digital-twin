"""D435 -> jumeau 3D -> prise choisie par le RL -> trajectoire du Panda vérifiée dans le jumeau (touche E, sans robot).

    python prise_rl/prise_jumeau3d.py --hors-ligne scene_3d/scans/2026-11-27_18-01-12/vue_00.npz --viewer
    options : --methode centre (référence sans RL), --objet 1 (numéro affiché), --depose 0.50 0.15 (x y, m), --modele prise_rl.pt, --sans-scan

Le jumeau 3D (scene_3d/jumeau_3d.py) fournit la scène : objets scannés ou formes simples. L'objet choisi devient
mobile, les autres restent des obstacles. La politique ne voit que la photo réelle. Le jumeau essaie ses
meilleures propositions avec plusieurs frottements et masses (on ne les connaît pas) et garde celle qui tient.
Sortie : prise_rl/derniere_prise_rl.json, même format que jumeau/derniere_trajectoire.json. RIEN n'est envoyé au
robot par ce script (c'est essai_prise.py qui le fait). Trajectoire continue (common/trajectoire.py).
Limite : pas de contournement ; si un autre objet gêne, la prise est refusée.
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
from objets_d435 import detecter_objets, nuage_base, zone_aveugle  # noqa: E402
from planif_expert import CORPS_ROBOT, TCP_OFFSET, vers_json  # noqa: E402
from politique_prise import ANGLES, PolitiquePrise, prise_centre  # noqa: E402
from recalage_d435 import recaler  # noqa: E402
from trajectoire import rendre_continu  # noqa: E402
from twin_scene import red_z  # noqa: E402


class BrasJumeau3D(BrasObjet):
    """Panda complet dans la scène perçue ; l'objet n° `num` est mobile."""

    def __init__(self, objets, scans, T_bc, K, wh, num, frottement=.6, masse=.3):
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
        self._preparer(s, np.r_[b.pos, b.quat])
        self.autres = {g for g in range(self.m.ngeom) if (self.m.geom(g).name or "").startswith("objet") and self.m.geom_bodyid[g] != self.o}

    def executer(self, pl, q0=OBS_Q, image=None):
        """Comme BrasObjet.executer, mais un contact avec un AUTRE objet (bras ou objet tenu) compte comme un échec."""
        touche, m, d = set(), self.m, self.d

        def voir():
            for c in d.contact[:d.ncon]:
                for x, y in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if x in self.autres and c.dist < 0 and (m.geom_bodyid[y] in self.robot or m.geom_bodyid[y] == self.o):
                        touche.add("bras" if m.geom_bodyid[y] in self.robot else "objet tenu")
            if image:
                image()
        note, msg = super().executer(pl, q0, voir if self.autres else image)
        return (0.0, "touche un autre objet (" + ", ".join(sorted(touche)) + ")") if touche else (note, msg)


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


def rendre_lisse(bras, pl, et, vitesse=0.1):
    """Partie 1 appliquée à la prise : 3 mouvements continus (aller, transport, retour), collisions revérifiées, objet
    tenu compris. Renvoie les étapes continues et les range dans pl["traj"] ; None si ça ne passe pas."""
    q2, q4, pose0 = pl["q"][1], pl["q"][3], bras.pose0.copy()
    R2 = bras._R_de(q2)
    p2, Ro = bras.ik_d.site_xpos[bras.tcp].copy(), np.zeros(9)
    mujoco.mju_quat2Mat(Ro, pose0[3:])
    porte = R2.T @ (pose0[:3] - p2), R2.T @ Ro.reshape(3, 3)
    bras._R_de(q4)
    bras.porte = porte
    pose_fin = bras.pose_portee(bras.ik_d)

    def valide(g, noms):
        bras.porte = porte if g == 1 else None
        bras.pose0 = pose_fin if g == 2 else pose0
        bras.ouv = min(.04, pl["ouv"]) if g < 2 else .04
        n = len(noms)
        # près de la table et de l'objet (descente, début de montée, dépose, début de remontée) les doigts peuvent frôler
        pres = {0: lambda x: x > .7, 1: lambda x: x < .7 or x > n - .7, 2: lambda x: x < .7}[g]
        return lambda a, b, pos: bras.segment(a, b, pres(pos))
    try:
        lisse = rendre_continu(et, OBS_Q, vitesse, valide)
    finally:
        bras.porte, bras.pose0, bras.ouv = None, pose0, pl["ouv"]
    if lisse is not None and any(e["type"] == "q" for e in lisse):
        lisse = None                                 # un bout ne passe pas : toute la prise se joue point par point
    if lisse is not None:
        pl["traj"], pl["vitesse"] = [np.asarray(e["points"]) for e in lisse if e["type"] == "traj"], vitesse
    return lisse


def proposition_centre(vue, bras, xy2):
    """Référence sans apprentissage : au centre de l'objet, doigts selon le petit côté."""
    i, j, a, p = prise_centre(vue.carte)[:4]
    xy, z = z_prise(vue.carte, vue.centre, i, j, p)
    deux = [bras.plan(xy, ANGLES[b], z, ouv=ouverture(p), xy2=xy2) for b in (a, (a + 12) % 24)]
    pl = min((x for x in deux if x is not None), key=lambda x: x["poignet"], default=None)
    return [] if pl is None else [(float("nan"), pl)]


def preparer(z, T_bc, objets, scans, num, depose=None, methode="rl", modele="prise_rl.pt", essais=20, candidats=8, vitesse=0.1):
    """Choisit une prise (methode "rl" ou "centre") et l'essaie dans le jumeau. N'envoie rien au robot.
    Renvoie {"ok", "raison", "traj" (json pour le serveur), "pl", "bras", "reposes", "tenus", "essais"}."""
    objet = next(o for o in objets if o["id"] == num)
    wh = z["prof_m"].shape[::-1]
    aveugle = zone_aveugle(z["prof_m"], z["K"], T_bc, objets)
    if aveugle:
        return {"ok": False, "raison": aveugle, "reposes": 0, "tenus": 0, "essais": 0}
    bras = BrasJumeau3D(objets, scans, T_bc, z["K"], wh, num)
    vue, t = SceneVue(z, T_bc, objet), time.time()
    P = (propositions(PolitiquePrise(modele), vue, bras, depose, candidats) if methode == "rl"
         else proposition_centre(vue, bras, depose))
    if not P:
        return {"ok": False, "raison": "aucune prise faisable par le bras", "bras": bras, "reposes": 0, "tenus": 0, "essais": 0}

    def essayer(pl, graine, n):
        """n essais dans le jumeau, frottement et masse tirés au hasard."""
        rng, R = np.random.default_rng(graine), []
        for _ in range(n):
            b = BrasJumeau3D(objets, scans, T_bc, z["K"], wh, num, rng.uniform(.4, .9), rng.uniform(.1, .7))
            r = b.executer(pl)
            R.append((r[0], getattr(b, "largeur", np.nan), r[1]))
        return R
    k, notes = 0, []
    if methode == "rl":
        print(f"{len(P)} propositions du RL faisables par le bras, essayées dans le jumeau :")
        for n, (q, pl) in enumerate(P):
            R = essayer(pl, 0, 4)
            notes.append(np.mean([x[0] for x in R]))
            print(f"  n° {n + 1} : note du RL {q:.2f}, poignet {pl['poignet']:3.0f}° -> bien reposé {sum(x[0] >= 1 for x in R)}/4, "
                  f"tenu {sum(x[0] > 0 for x in R)}/4")
            if notes[-1] >= 1 and n >= 2:
                break
        k = max(range(len(notes)), key=lambda i: (notes[i], -P[i][1]["poignet"]))
    pl = P[k][1]
    lisse = rendre_lisse(bras, pl, etapes(pl, .04), vitesse)
    R = essayer(pl, 1, essais)                       # essais neufs : pas ceux qui ont servi à choisir
    ok, tenu = sum(x[0] >= 1 for x in R), sum(x[0] > 0 for x in R)
    print(f"-> {'proposition n° ' + str(k + 1) if methode == 'rl' else 'prise au centre'} : reposé correctement {ok}/{len(R)}, "
          f"tenu {tenu}/{len(R)} (essais neufs) ; ouverture {2000 * pl['ouv']:.0f} mm, poignet {pl['poignet']:.0f}°, "
          f"dépose {np.round(pl['xy2'], 3)}, trajectoire {'continue' if lisse else 'POINT PAR POINT'} ; {time.time() - t:.0f} s")
    rep = {"ok": True, "raison": "", "pl": pl, "bras": bras, "reposes": ok, "tenus": tenu, "essais": len(R)}
    appuie = [x[2] for x in R if x[2].startswith("appuie")]
    if appuie:
        return {**rep, "ok": False, "raison": f"la main {appuie[0]}"}
    heurte = [x[2] for x in R if x[2].startswith("touche")]
    if heurte:
        return {**rep, "ok": False, "raison": f"dans le jumeau, {heurte[0]}"}
    if methode == "rl" and ok < .8 * len(R):
        return {**rep, "ok": False, "raison": "moins de 80 % de réussite dans le jumeau"}
    larg = [x[1] for x in R if x[0] > 0]
    larg = float(np.median(larg)) if larg else .02
    et = etapes(pl, larg)
    if lisse is not None:                            # mêmes trajectoires, largeur mesurée dans le jumeau
        pince = iter([e for e in et if e["type"] != "q"])
        lisse = [e if e["type"] == "traj" else {**e, **next(pince)} for e in lisse]
    info = {"objet": objet["dims_m"], "methode": methode, "reussite_jumeau": ok / len(R), "essais": len(R), "proposition": k + 1}
    return {**rep, "traj": vers_json(lisse or et, OBS_Q, vitesse, info)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hors-ligne", required=True, help="photo D435 (.npz) prise en pose perchée")
    ap.add_argument("--objet", type=int, default=1)
    ap.add_argument("--depose", type=float, nargs=2)
    ap.add_argument("--methode", choices=("rl", "centre"), default="rl")
    ap.add_argument("--modele", default="prise_rl.pt")
    ap.add_argument("--sans-scan", action="store_true")
    ap.add_argument("--essais", type=int, default=20)
    ap.add_argument("--candidats", type=int, default=8, help="nombre de propositions du RL essayées dans le jumeau")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    z = np.load(a.hors_ligne)
    T_bc, objets, scans = lire_photo(z, a.sans_scan)
    if not objets:
        raise SystemExit("aucun objet vu")
    r = preparer(z, T_bc, objets, scans, a.objet, a.depose, a.methode, a.modele, a.essais, a.candidats)
    if r["ok"]:
        with open(os.path.join(HERE, "derniere_prise_rl.json"), "w", encoding="utf-8") as f:
            json.dump(r["traj"], f, indent=1)
        print("-> prise_rl/derniere_prise_rl.json (non envoyée au robot)")
    else:
        print(f"-> REFUSÉ : {r['raison']}, aucune trajectoire écrite")
    if a.viewer and "pl" in r:
        montrer(r["bras"], r["pl"])


def lire_photo(z, sans_scan=False):
    """Photo D435 -> (pose de la caméra recalée, objets détectés, scans)."""
    with open(os.path.join(HERE, "..", "perception", "d435_pose_hand.json")) as f:
        T_ec = np.array(json.load(f)["T_EE_cam"])
    T_bc, rec = recaler(z["prof_m"], z["couleur"], z["K"], z["T_base_EE"] @ T_ec)
    objets, _, _ = detecter_objets(z["prof_m"], z["couleur"], z["K"], T_bc)
    print(f"{len(objets)} objet(s) vu(s), recalage caméra {'ok' if rec.get('ok') else 'NON (tag ou table mal vus)'}")
    for o in objets:
        print(f"  objet {o['id']} : {o['forme']}, dims {[round(100 * x, 1) for x in o['dims_m']]} cm, centre {o['centre_xyz'][:2]}")
    scans = None if sans_scan else j3.charger_scans("reel")
    if objets:
        j3.recaler_objets(objets, scans, z, T_bc)        # position et rotation du scan calées sur la photo
    return T_bc, objets, scans


def montrer(bras, pl):
    from mujoco import viewer
    with viewer.launch_passive(bras.m, bras.d) as v:
        n = [0]

        def image():
            n[0] += 1
            if n[0] % 3 == 0 and v.is_running():
                v.sync()
                time.sleep(.03)
        print(bras.executer(pl, image=image)[1], "(fermer la fenêtre pour continuer)")
        while v.is_running():
            time.sleep(.1)


if __name__ == "__main__":
    main()
