"""Jumeau avec la planche : la scène détectée (cube, cible, planche) -> décision -> plan -> MuJoCo -> robot.

Branche le travail du 24-26/11 (planche, politique de décision IL, générateur, détection de la planche)
sur le jumeau en direct (jumeau_live.py --planche) :

  1. la planche détectée (perception/detection_planche.py) est placée dans la scène twin ;
  2. la POLITIQUE choisit le trajet :
       "rl", "il" : (26/12) « bras libre », scene_3d_rl/politique_libre.py. Même réseau, mêmes 35 mouvements ; le RL a
                  appris par essais et erreurs, l'IL en imitant une recherche qui connaît les obstacles ;
       "il_ancien" : le réseau de l'IL (il/decision_il.pt) classe les 180 choix, et le générateur
                  teste les choix dans le jumeau dans cet ordre et garde le 1er sûr (mode « jumeau »,
                  92 % en simulation, §7.19) ; si aucun des 10 premiers n'est sûr, le planificateur
                  complet prend le relais (le message le dit) ;
       "rl_ancien" : (23/12) la politique RL de scene_3d_rl/ (rl_carte.pt), apprise sans expert. Elle ne sait
                  pas que c'est une planche : elle voit une carte des hauteurs, calculée ici à partir de la
                  planche détectée, et avance par pas de 6 cm. 10 essais au plus, chacun vérifié ; si aucun
                  n'est sûr, même planificateur complet en secours (le message le dit) ;
       "expert" : le planificateur complet (IK + contournements + RRT, 97 % en simulation) ;
  3. le plan est complété par un RETOUR à la pose de départ (bras hors du champ de la webcam pour la
     mesure finale), chemin libre lui aussi ;
  4. il est converti en points de passage articulaires (même format que planif_expert.planifier) :
     E le rejoue dans MuJoCo (planche comprise : tout contact = refus), R l'envoie au vrai robot.

Test hors ligne (PowerShell, venv activé, dans C:\\Users\\louis\\pfe_mujoco) :
    python jumeau/planif_planche.py                       -> scène de perception/detection_planche.json
    python jumeau/planif_planche.py --test 10             -> 10 scènes tirées au hasard
    python jumeau/planif_planche.py --comparer 20         -> IL et RL sur les mêmes scènes, depuis la pose perchée
    options : --politique il|rl|expert
"""
import json
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "common"))
sys.path.insert(0, os.path.join(ROOT, "avec_obstacle", "common"))
sys.path.insert(0, os.path.join(ROOT, "avec_obstacle", "il"))
from planif_expert import CORPS_ROBOT, HOME_Q, TCP_OFFSET, Jumeau, rejouer_tout  # noqa: E402
from planche import ajouter_planche, pose_planche, tirer_scene  # noqa: E402
from trajectoire import DT as DT_TRAJ, rendre_continu, spline  # noqa: E402
from twin_scene import CUBE_HALF, build_twin_spec, red_z  # noqa: E402

# bras libre (35 mouvements) : "rl" (partie 2), "il" (partie 4), "hasard" (témoin) ; "..._ancien" : versions d'avant le 26/12
LIBRES = {"rl": "rl_libre.pt", "il": "il_libre.pt", "hasard": None}
POLITIQUES = ("il", "rl", "il_ancien", "rl_ancien", "hasard", "expert")
# pose « perchée » d'observation : pince vers le bas, D435 à ~85 cm au-dessus de la table, qui voit
# toute la zone de travail ET le tag 0 (recalage), sans le boîtier de commande Franka (la 1re pose
# le voyait et le prenait pour la planche). Pose choisie par Louis le 26/11 à 17 h (caméra à 0,80 m).
OBS_Q = np.array([-0.107, 0.013, 0.007, -0.868, -0.012, 0.918, 0.72])


# ------------------------------------------------------------------------------- modèle du jumeau
def construire_modele_planche():
    """Scène du jumeau (planif_expert) + planche + boîtier D435 solide + pince et cube réglés comme
    dans twin_env (sinon le cube glisse dans la pince pendant les contournements)."""
    spec = build_twin_spec()
    for n in CORPS_ROBOT:
        spec.body(n).gravcomp = 1.0
    spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.004, 0, 0], rgba=[1, 0, 0, 0])
    g = spec.geom("d435_boitier")
    g.contype, g.conaffinity = 1, 1
    act = spec.actuator("actuator8")
    gp, bp = list(act.gainprm), list(act.biasprm)
    gp[0], bp[0] = 14.0 / 255.0, -10.0
    act.gainprm, act.biasprm = gp, bp
    cg = spec.geom("cube_geom")
    cg.solref = [0.004, 1.0]
    cg.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    # frottement (22/12) : avec le réglage par défaut (cône pyramidal, impratio 1), le cube tenu glisse
    # lentement dans la pince pendant les grandes montées (jusqu'à 19 mm, alors que le vrai robot faisait
    # 5 mm sur la même scène). Cône elliptique + impratio 10 : le glissement disparaît (1,4 mm)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    ajouter_planche(spec)
    return spec.compile()


class JumeauPlanche(Jumeau):
    """Jumeau de planif_expert avec la planche (corps mocap, fixe). Tout le reste est identique :
    poser_bras, poser_objets, tcp_fk, rejouer (qui refuse tout contact du bras avec le décor,
    planche comprise)."""

    def __init__(self):
        import planif_expert
        ancien = planif_expert.construire_modele
        planif_expert.construire_modele = construire_modele_planche
        try:
            super().__init__()
        finally:
            planif_expert.construire_modele = ancien
        m = self.model
        self.pl_mocap = m.body_mocapid[m.body("planche").id]
        self.planche = None
        self.poser_planche(None)

    def poser_planche(self, planche):
        """planche = {"posture", "x", "y", "lacet" (rad)} ou None (rangée sous la table)."""
        d = self.data
        self.planche = planche
        if planche is None:
            d.mocap_pos[self.pl_mocap] = [0.6, 0.0, -0.5]
        else:
            pq = pose_planche(planche["posture"], planche["x"], planche["y"], planche["lacet"])
            d.mocap_pos[self.pl_mocap], d.mocap_quat[self.pl_mocap] = pq[:3], pq[3:]
        mujoco.mj_forward(self.model, d)


# ------------------------------------------------------------------------------- politique
_CACHE = {}
# ouverture de pince autour du cube (40 mm) : 80 mm, ou 62 mm si un doigt gênerait près de la planche
# (22/12). 62 mm = 11 mm de jeu de chaque côté, et au-dessus du seuil de 60 mm de jumeau_live.py
LARGEURS_PINCE = (0.08, 0.062)
# prise un peu décalée le long de la face du cube (23/12) si la prise au centre est refusée : souvent, seul le boîtier
# de la D435 entre de quelques mm dans la marge de la planche, et la pince tournait de 90° pour l'éviter
DECALAGES_PRISE = (0.0, 0.005, -0.005, 0.010, -0.010)
MARGE_RENDUE = 0.005        # descente et dépose : 15 mm de marge à la planche au lieu de 20 (partout ailleurs : 20)


def _generateur():
    if "gen" not in _CACHE:
        from decisions_planche import Generateur
        _CACHE["gen"] = Generateur()
        _CACHE["gen"].pl.largeurs = LARGEURS_PINCE
        _CACHE["gen"].pl.decalages, _CACHE["gen"].pl.marge_rendue = DECALAGES_PRISE, MARGE_RENDUE
    return _CACHE["gen"]


def _politique_il():
    """Classement des 180 choix par le réseau de l'IL (il/decision_il.pt)."""
    if "il_ancien" not in _CACHE:
        cwd, argv = os.getcwd(), list(sys.argv)
        sys.argv = [argv[0]]
        try:
            import train_decision_il as T            # (ce module change de dossier à l'import)
            _CACHE["il_ancien"] = T.fonction(T.charger("decision_il"), sans=False)
        finally:
            os.chdir(cwd)
            sys.argv = argv
    return _CACHE["il_ancien"]


def _politique_rl(nom="rl"):
    """(politique sur carte des hauteurs, fonction de planification) : dossier scene_3d_rl/. Voir LIBRES."""
    if nom not in _CACHE:
        dossier = os.path.join(ROOT, "scene_3d_rl")
        if dossier not in sys.path:
            sys.path.insert(0, dossier)
        from eval_planche_rl import boites_planche, planifier_rl
        if nom in LIBRES:
            from politique_libre import PolitiqueLibre, planifier_rl_libre
            # un seul environnement C par processus : partagé entre les réseaux
            env = next((_CACHE[k][0].env for k in LIBRES if k in _CACHE), None)
            _CACHE[nom] = (PolitiqueLibre(LIBRES[nom], env=env), planifier_rl_libre, boites_planche)
        else:
            from politique_carte import PolitiqueCarte
            _CACHE["rl_ancien"] = (PolitiqueCarte(), planifier_rl, boites_planche)
    return _CACHE[nom]


def prechauffer():
    """Charge le générateur et les réseaux (appelé une fois dans le processus de planification)."""
    _generateur()
    _politique_il()
    try:
        _politique_rl("rl")
        _politique_rl("il")
    except Exception as ex:   # noqa: BLE001              (l'IL doit marcher même sans le RL)
        print(f"[attention] politiques bras libre indisponibles : {ex}")
    return True


def scene_det(cube_xy, lacet_deg, cible_xy, planche):
    """Dictionnaire « détection » au format de TwinPlancheEnv.detection() (entrée du générateur)."""
    pq = pose_planche(planche["posture"], planche["x"], planche["y"], planche["lacet"])
    return {"cube": np.array([cube_xy[0], cube_xy[1], red_z(*cube_xy) + CUBE_HALF]),
            "cube_lacet": float(np.radians(lacet_deg)),
            "cible": np.array([cible_xy[0], cible_xy[1], red_z(*cible_xy)]),
            "planche_centre": pq[:3].copy(), "planche_lacet": float(planche["lacet"]),
            "posture": planche["posture"]}


def ordre_orientations(gen, det, q0):
    """Les 5 orientations de pince k (lacet du cube à 90° près) de la plus proche à la plus éloignée
    du lacet ACTUEL de la pince (vraie pose de départ, pas home : en pose perchée le poignet est à
    ~85° de home). Renvoie (liste des k, tour de pince en degrés pour chaque k)."""
    pl = gen.pl
    pl._poser_bras(np.asarray(q0, float), 0.08)
    mujoco.mj_kinematics(pl.model, pl.data)
    R0 = pl.data.site_xmat[pl.ix.tcp].reshape(3, 3)
    M = R0 @ pl.R_bas.T                                   # rotation actuelle de la pince autour de z
    b = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    tours = [float(abs((a - b + 180) % 360 - 180)) for a in gen.angles_pince(det)]
    return sorted(range(len(tours)), key=lambda k: tours[k]), tours


POIDS_INCLINAISON = 6.0     # par rad au-delà de 10°, quand le cube est tenu
POIDS_POIGNET = 2.0         # 1 rad de poignet coûte comme 2 rad des autres axes en plus
PLANS_PAR_K = 2             # plans sûrs gardés pour chaque orientation de pince
POIGNET_MAX_DEG = 150.0     # au-delà, tour de poignet jugé dangereux pour le câble de la D435


def _cout_plan(plan, q0):
    """(coût, tour de poignet max en degrés) : chemin articulaire total aller + retour, poignet (q7)
    compté 3 fois (c'est lui qui enroule le câble de la D435)."""
    Q = [np.asarray(q0, float)]
    for st in plan:
        if "q" in st:
            Q.extend(np.atleast_2d(np.asarray(st["q"], float)))
    Q.append(np.asarray(q0, float))
    Q = np.vstack(Q)
    dq = np.abs(np.diff(Q, axis=0)).sum(axis=0)
    poignet = float(np.degrees(np.abs(Q[:, 6] - Q[0, 6]).max()))
    return float(dq.sum() + POIDS_POIGNET * dq[6]), poignet


def _cout_inclinaison(pl, plan):
    tr = next(st["q"] for st in plan if st.get("nom") == "transport")
    return POIDS_INCLINAISON * max(0.0, pl.inclinaison(tr) - np.radians(10))


def poignet_total(plan):
    """Rotation totale de q7 sur tout le plan (degrés), retour compris s'il y est."""
    Q = np.vstack([np.atleast_2d(np.asarray(st["q"], float)) for st in plan if "q" in st])
    return float(np.degrees(np.abs(np.diff(Q[:, 6])).sum()))


def _porte_du_plan(pl, plan, det):
    """Pose du cube dans la pince au moment de la prise (pour revérifier le transport)."""
    q_prise = next(st["q"][-1] for st in plan if st.get("nom") == "descente")
    pl._poser_bras(np.asarray(q_prise, float), 0.04)
    mujoco.mj_kinematics(pl.model, pl.data)
    p = pl.data.site_xpos[pl.ix.tcp].copy()
    R = pl.data.site_xmat[pl.ix.tcp].reshape(3, 3).copy()
    Rc = np.zeros(9)
    mujoco.mju_quat2Mat(Rc, pl.cube_pose[3:])
    return R.T @ (pl.cube_pose[:3] - p), R.T @ Rc.reshape(3, 3)


def lisser_poignet(pl, chemin, largeur):
    """Fait tourner q7 régulièrement de sa valeur de départ à sa valeur d'arrivée, au lieu des
    allers-retours dus aux points de passage (IK à orientation fixe, RRT). Les deux bouts ne changent
    pas : la prise et la dépose sont les mêmes. Chaque segment est revérifié dans le jumeau (planche,
    tables, cube) ; si ça touche, on garde une version moins lissée, au pire le chemin d'origine."""
    ch = [np.array(q, float) for q in chemin]
    if len(ch) < 3:
        return ch
    s = np.r_[0.0, np.cumsum([np.abs(b[:6] - a[:6]).max() for a, b in zip(ch[:-1], ch[1:])])]
    if s[-1] < 1e-6:
        return ch
    q7 = np.array([q[6] for q in ch])
    droit = q7[0] + (q7[-1] - q7[0]) * s / s[-1]
    if np.abs(np.diff(q7)).sum() - abs(q7[-1] - q7[0]) < np.radians(1.0):
        return ch                                          # déjà monotone
    for f in (1.0, 0.75, 0.5, 0.25):
        essai = [np.r_[q[:6], (1 - f) * q[6] + f * d] for q, d in zip(ch, droit)]
        if all(pl.segment_libre(a, b, largeur) for a, b in zip(essai[:-1], essai[1:])):
            return essai
    return ch


def _pose_cube_tenu(pl, q, porte):
    """Pose (x, y, z, quaternion) du cube tenu quand le bras est en q."""
    pl._poser_bras(np.asarray(q, float), 0.04)
    mujoco.mj_kinematics(pl.model, pl.data)
    p = pl.data.site_xpos[pl.ix.tcp]
    R = pl.data.site_xmat[pl.ix.tcp].reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (R @ porte[1]).ravel())
    return np.r_[p + R @ porte[0], quat]


def _tourner_depose(pl, Q, dq, porte):
    """Points de dépose Q avec le poignet tourné de dq. Si la prise est décalée, le cube n'est plus sur l'axe du
    poignet : la pince est replacée pour que le cube reste au même endroit. None si l'IK échoue."""
    out = []
    for q in Q:
        q = np.asarray(q, float)
        if np.linalg.norm(porte[0][:2]) < 1e-3:
            out.append(q + dq)
            continue
        poses = []
        for x in (q, q + dq):
            pl._poser_bras(x, 0.04)
            mujoco.mj_kinematics(pl.model, pl.data)
            poses.append((pl.data.site_xpos[pl.ix.tcp].copy(), pl.data.site_xmat[pl.ix.tcp].reshape(3, 3).copy()))
        (p, R), (_, R2) = poses
        x, ok = pl.ik(p + (R - R2) @ porte[0], R2, q + dq, q_ref=q + dq)
        if not ok:
            return None
        out.append(x)
    return out


def liberer_depose(pl, plan, det, porte):
    """Dépose sans contre-tourner le poignet (22/12). Garder la pince à orientation fixe dans la pièce
    oblige q7 à compenser la rotation de l'épaule pendant le transport (~60°), puis à revenir : pour
    rien, la tâche demande le cube SUR la cible, pas son orientation. L'axe 7 passe par le centre des
    doigts : changer q7 ne déplace pas le cube, il le fait seulement tourner sur place. On rapproche donc
    le q7 de dépose de celui de la prise, le plus possible (100, 75, 50, 25 %), si tout reste libre
    (dépose, ouverture, remontée). Renvoie (plan, rotation du cube en degrés)."""
    nom = {st.get("nom"): n for n, st in enumerate(plan)}
    q7_prise = float(plan[nom["descente"]]["q"][-1][6])
    dep, rem = plan[nom["depose"]], plan[nom["remontee"]]
    q7_dep = float(dep["q"][0][6])
    for fr in (1.0, 0.75, 0.5, 0.25):
        d7 = fr * (q7_prise - q7_dep)
        if abs(d7) < np.radians(3):
            break
        dq = np.r_[np.zeros(6), d7]
        q_dep = _tourner_depose(pl, dep["q"], dq, porte)
        q_rem = _tourner_depose(pl, rem["q"], dq, porte)
        if q_dep is None or q_rem is None or not all(pl.lo[6] < q[6] < pl.hi[6] for q in q_dep):
            continue
        pl.porte = porte
        ok = all(pl.libre(q, 0.04, "prise") for q in q_dep[:-1])
        pose = _pose_cube_tenu(pl, q_dep[-1], porte)
        pl.porte = None
        if not ok:
            continue
        avant = pl.cube_pose.copy()
        pl.cube_pose = np.r_[pose[:2], red_z(*det["cible"][:2]) + 0.0015 + CUBE_HALF, pose[3:]]
        l_la = next((l for l in pl.largeurs if all(pl.libre(q, l, "prise") for q in q_rem[1:])), None)
        pl.cube_pose = avant
        if l_la is None:
            continue
        out = [dict(st) for st in plan]
        out[nom["depose"]]["q"], out[nom["remontee"]]["q"] = q_dep, q_rem
        out[nom["remontee"]]["largeur"] = out[nom["remontee"] - 1]["largeur"] = l_la
        tr = [np.array(q, float) for q in plan[nom["transport"]]["q"]]
        s = np.r_[0.0, np.cumsum([np.abs(b[:6] - a[:6]).max() for a, b in zip(tr[:-1], tr[1:])])]
        if s[-1] < 1e-6:
            continue
        # q7 régulier de la prise à la dépose ; sinon, le même décalage ajouté petit à petit
        q7_a, q7_b = tr[0][6], q_dep[0][6]
        for q7 in (q7_a + (q7_b - q7_a) * s / s[-1], np.array([q[6] for q in tr]) + d7 * s / s[-1]):
            essai = [np.r_[q[:6], v] for q, v in zip(tr[:-1], q7)] + [np.array(q_dep[0])]
            pl.porte = porte
            ok = all(pl.segment_libre(a, b, 0.04) for a, b in zip(essai[:-1], essai[1:]))
            pl.porte = None
            if ok:
                out[nom["transport"]]["q"] = essai
                return out, float(np.degrees(d7))
    return plan, 0.0


POSE_LIBRE = True           # False : le cube est posé avec la même orientation qu'à la prise


def lisser_plan(gen, plan, det):
    """Enlève les rotations inutiles du poignet : dépose libre, puis approche et transport lissés."""
    pl = gen.pl
    pl.poser_scene(det)
    pl.porte = None
    porte = _porte_du_plan(pl, plan, det)
    if POSE_LIBRE:
        plan, _ = liberer_depose(pl, plan, det, porte)
    out = []
    for st in plan:
        st = dict(st)
        if st.get("nom") in ("approche", "transport"):
            pl.porte = porte if st["nom"] == "transport" else None
            st["q"] = lisser_poignet(pl, st["q"], st["largeur"])
            pl.porte = None
        out.append(st)
    return out


GAIN_MIN_CHERCHE = 2.0      # rad de coût à gagner au moins pour lancer la recherche de chemin (lente)


def _plan_cherche(gen, det, q0, pc):
    """Plan pour les poses clés pc, avec approche et transport trouvés par le planificateur complet."""
    pl, P, d, dp = gen.pl, pc["P"], pc["descente"], pc["depose"]
    pl.poser_scene(det)
    pl.rng = np.random.default_rng(0)
    pl.poids_poignet, pl.poids_inclinaison = POIDS_POIGNET, POIDS_INCLINAISON
    try:
        pl.porte = pc["porte"]
        tr = pl.chemin_libre(d[0], dp[0], 0.04, R=pc["R"], z_bas=max(P["dessus_cube"][2], P["dessus_cible"][2]))
        pl.porte = None
        app = pl.chemin_libre(q0, d[0], pc["l_prise"], R=pc["R"], z_bas=P["dessus_cube"][2] + 0.05) if tr else None
    finally:
        pl.porte = None
        pl.poids_poignet = pl.poids_inclinaison = 0.0
    if app is None or tr is None:
        return None

    def ch(nom, q, l):
        return {"type": "chemin", "nom": nom, "q": list(q), "largeur": l}
    return [{"type": "ouvrir", "largeur": pc["l_prise"]}, ch("approche", app, pc["l_prise"]),
            ch("descente", d, pc["l_prise"]), {"type": "saisir"}, ch("montee", d[::-1], 0.04),
            ch("transport", tr, 0.04), ch("depose", dp, 0.04), {"type": "ouvrir", "largeur": pc["l_lacher"]},
            ch("remontee", dp[::-1], pc["l_lacher"])]


def choisir_moins_tourne(gen, classement, det, q0):
    """Du classement du réseau à un plan qui ne tourne pas la pince pour rien (22/12).

    Le réseau décide des ROUTES (contourner, passer dessus...) ; l'orientation de pince, elle, ne
    change rien à la tâche (cube symétrique à 90° près), seulement la rotation du poignet. Avant, on
    comparait les 3 premiers plans sûrs du classement : si la bonne orientation demandait une route un
    peu plus loin dans la liste, on gardait une pince tournée de 90° de trop (1 plan sur 6 depuis la
    pose perchée). Maintenant : pour CHAQUE orientation, on garde les PLANS_PAR_K premières routes sûres
    dans l'ordre du réseau, on lisse le poignet, et on prend le plan qui bouge le moins (poignet x 3).
    Une orientation dont le minimum possible dépasse déjà le meilleur plan est sautée.
    Renvoie (plan, message, choix, rang, tour de poignet en degrés)."""
    from decisions_planche import ROUTES
    classement = [tuple(int(v) for v in c) for c in np.atleast_2d(classement)]
    rangs = {c: i for i, c in enumerate(classement)}
    routes = list(dict.fromkeys((ra, rt) for _, ra, rt in classement))
    ordre_k, _ = ordre_orientations(gen, det, q0)
    trouves, sans_route = [], []
    for k in ordre_k:
        gen.pl.poser_scene(det)
        gen.pl.porte = None
        pc = gen.poses_cles(det, q0, k)
        if pc is None:
            continue
        # le moins que cette orientation puisse coûter : aller droit au cube, à la cible, puis revenir
        q_dep = [np.r_[q[:6], pc["descente"][0][6]] if POSE_LIBRE else q for q in pc["depose"]]
        borne, _ = _cout_plan([{"q": pc["descente"]}, {"q": pc["descente"][::-1]}, {"q": q_dep},
                               {"q": q_dep[::-1]}], q0)
        bons = [t for t in trouves if t[4] <= POIGNET_MAX_DEG]
        if bons and borne >= min(t[0] for t in bons):
            continue
        n = 0
        for ra, rt in routes:
            plan, _ = gen.plan_depuis_choix(det, q0, k, ra, rt, verifier=True, pc=pc)
            if plan is None:
                continue
            plan = lisser_plan(gen, plan, det)
            cout, poignet = _cout_plan(plan, q0)
            cout += _cout_inclinaison(gen.pl, plan)
            trouves.append((cout, rangs.get((k, ra, rt), 999), (k, ra, rt), plan, poignet))
            n += 1
            if n >= PLANS_PAR_K:
                break
        if n == 0:
            sans_route.append((borne, k, pc))
    # orientation accessible, nettement moins tournée, mais aucune des 6 routes n'est libre : on cherche
    # un vrai chemin pour elle (contournements + RRT) plutôt que de tourner la pince
    for borne, k, pc in sorted(sans_route, key=lambda t: t[0]):
        bons = [t for t in trouves if t[4] <= POIGNET_MAX_DEG]
        if not bons or borne > min(t[0] for t in bons) - GAIN_MIN_CHERCHE:
            continue                                      # (rien de sûr du tout : c'est le rôle du secours)
        plan = _plan_cherche(gen, det, q0, pc)
        if plan is not None:
            plan = lisser_plan(gen, plan, det)
            cout, poignet = _cout_plan(plan, q0)
            cout += _cout_inclinaison(gen.pl, plan)
            trouves.append((cout, -1, (k, 0, 0), plan, poignet))
    bons = [t for t in trouves if t[4] <= POIGNET_MAX_DEG]
    if not bons:
        # rien de sûr, ou seulement des plans qui retournent le poignet : le planificateur complet
        # prend le relais (planifier_planche)
        detail = (f"seulement des demi-tours de poignet ({min(t[4] for t in trouves):.0f} deg mini)"
                  if trouves else "rien de sûr")
        return None, f"aucun choix sûr dans le jumeau : {detail}", classement[0], 0, None
    cout, rang, choix, plan, poignet = min(bons, key=lambda t: t[0])
    k, ra, rt = choix
    if rang < 0:
        msg = f"k={k}, trajet cherché par le planificateur ({len(trouves)} plans sûrs comparés)"
    else:
        msg = f"k={k}, approche {ROUTES[ra]}, transport {ROUTES[rt]} ({len(trouves)} plans sûrs comparés)"
    return plan, msg, choix, rang, poignet


CONTINU = True              # False : ancien mouvement, avec un arrêt à chaque point de passage


def _en_continu(pl, etapes, q0, det, porte, cube_pose_fin, vitesse):
    """Partie 1 : remplace les points de passage par des trajectoires continues, revérifiées avec les mêmes marges
    que le planificateur (planche, table, cube). None si ça ne passe pas."""
    from expert_planche import LARGEUR_CUBE
    larg = [e.get("largeur", 0.08) for e in etapes if e["type"] == "ouvrir"]
    PRISE = ("descente", "montee", "depose", "remontee")

    def valide(g, noms):
        pl.poser_scene(det)
        pl.porte = porte if g == 1 else None                 # groupe 0 : vers le cube, 1 : cube tenu, 2 : retour
        if g == 2:
            pl.cube_pose = cube_pose_fin
        l = LARGEUR_CUBE if g == 1 else larg[0] if g == 0 else larg[-1]
        pres = [n.startswith(PRISE) for n in noms]

        def ok(a, b, pos):
            # près du cube et de la table, mêmes tolérances que pour les segments verticaux
            k = int(min(max(pos, 0), len(noms) - 1e-6))
            r = portee[0]
            v = [k] + ([k + 1] if pos - k > r and k + 1 < len(noms) else []) + ([k - 1] if pos - k < 1 - r and k > 0 else [])
            return pl.segment_libre(a, b, l, "prise" if any(pres[i] for i in v) else "libre")
        return ok
    try:
        portee, mieux = [0.5], None
        for portee[0] in (0.5, -1.0):
            # 2e essai : la tolérance de prise (15 mm à la planche au lieu de 20) couvre tout le segment voisin de la
            # descente ou de la dépose, comme quand le RL et le planificateur ont accepté ce trajet (26/12, scène 1001)
            ec = rendre_continu(etapes, q0, vitesse, valide)
            if ec is not None:
                mieux = ec
                if not any(e["type"] == "q" for e in ec):
                    break
        return mieux
    finally:
        pl.porte = None


def planifier_planche(q_depart, cube_xy, lacet_deg, cible_xy, planche, politique="il", vitesse=0.1):
    """Renvoie (etapes, message, info) ; etapes au format de planif_expert.planifier (None si
    impossible) ; info = choix retenu, rang, durée."""
    from decisions_planche import caracteristiques
    from expert_planche import LARGEUR_OUVERTE, vers_etapes
    t0 = time.time()
    det = scene_det(cube_xy, lacet_deg, cible_xy, planche)
    q0 = np.array(q_depart, float)
    gen = _generateur()
    pl = gen.pl
    pl.poser_scene(det)
    pl.porte = None
    if not pl.libre(q0, LARGEUR_OUVERTE):
        return None, ("pose de départ du robot trop près de la planche, de la table ou du cube "
                      "(remonter le bras)"), {}
    info = {"politique": politique}
    if politique == "il_ancien":
        # le réseau a été entraîné avec des départs autour de la posture home : on lui donne cette
        # posture (ses décisions portent sur la scène) ; le générateur, lui, part de la VRAIE pose
        classement = _politique_il()(caracteristiques(det, HOME_Q), det, q0, None)
        plan, msg, choix, rang, poignet = choisir_moins_tourne(gen, classement, det, q0)
        info.update(choix=[int(v) for v in choix], rang=int(rang))
        if poignet is not None:
            info["poignet_deg"] = round(poignet)
        if plan is None or "aucun choix sûr" in msg:
            # aucun des choix du réseau n'est sûr (cas rare : poteau qui barre l'approche)
            # -> le planificateur complet prend le relais, et on le dit
            info["secours"] = f"IL sans choix sûr ({msg})"
            politique = "expert"
    if politique in (*LIBRES, "rl_ancien"):
        pol, planifier_rl, boites_planche = _politique_rl(politique)
        plan, detail = planifier_rl(pol, gen, det, q0, boites_planche(det))
        if plan is not None:
            poignet = _cout_plan(plan, q0)[1]
            if poignet > POIGNET_MAX_DEG:
                plan, detail = None, f"demi-tour de poignet ({poignet:.0f} deg)"
            else:
                info["essais_rl"] = detail
        if plan is None:
            info["secours"] = f"{politique.split('_')[0].upper()} sans trajet sûr ({detail})"
            politique = "expert"
    if politique == "expert":
        pl.rng = np.random.default_rng(0)
        pl.poids_poignet, pl.poids_inclinaison = POIDS_POIGNET, POIDS_INCLINAISON   # (22/12)
        try:
            plan, msg = pl.planifier(det, q0, retour=False)
        finally:
            pl.poids_poignet = pl.poids_inclinaison = 0.0
        if plan is not None:
            plan = lisser_plan(gen, plan, det)
    if plan is None:
        return None, msg, info
    # retour à la pose de départ : cube posé sur la cible, chemin libre (contournement si besoin)
    pl.poser_scene(det)
    pl.porte = None
    zc = red_z(*cible_xy) + 0.0015 + CUBE_HALF
    porte = _porte_du_plan(pl, plan, det)
    q_lacher = next(st["q"][-1] for st in plan if st.get("nom") == "depose")
    quat_pose = _pose_cube_tenu(pl, q_lacher, porte)[3:]             # le cube a pu tourner (dépose libre)
    pl.cube_pose = np.r_[cible_xy[0], cible_xy[1], zc, quat_pose]
    pl.poids_poignet, pl.poids_inclinaison = POIDS_POIGNET, POIDS_INCLINAISON
    try:
        l_fin = plan[-1].get("largeur", LARGEUR_OUVERTE)
        ch = None
        if politique in LIBRES:                             # le RL fait aussi le retour (26/12)
            ch, _ = pol.trajet(boites_planche(det), plan[-1]["q"][-1], q0, cible_xy, 0,
                               lambda t: all(pl.segment_libre(a, b, l_fin, "prise" if n == 0 else "libre")
                                             for n, (a, b) in enumerate(zip(t[:-1], t[1:]))))
            info["retour"] = "RL" if ch is not None else "planificateur"
            ch = None if ch is None else list(ch)
        if ch is None:
            ch = pl.chemin_libre(plan[-1]["q"][-1], q0, l_fin)
    finally:
        pl.poids_poignet = pl.poids_inclinaison = 0.0
    if ch is None:
        return None, "pas de chemin libre pour revenir à la pose de départ", info
    ch = lisser_poignet(pl, ch, l_fin)
    plan.append({"type": "chemin", "nom": "retour", "q": ch, "largeur": l_fin})
    info["poignet_deg"] = round(_cout_plan(plan, q0)[1])           # aller + retour, plan final
    info["poignet_total_deg"] = round(poignet_total(plan))
    info["inclinaison_deg"] = round(np.degrees(pl.inclinaison(next(st["q"] for st in plan if st.get("nom") == "transport"))))
    etapes = vers_etapes(plan)
    info["n_points"] = info["n_arrets"] = sum(e["type"] == "q" for e in etapes)
    if CONTINU:
        ec = _en_continu(pl, etapes, q0, det, porte, np.r_[cible_xy[0], cible_xy[1], zc, quat_pose], vitesse)
        if ec is not None:
            etapes = ec
            info["n_arrets"] = sum(1 + e["arrets"] if e["type"] == "traj" else e["type"] == "q" for e in etapes)
        info["continu"] = not any(e["type"] == "q" for e in etapes)
    info["duree_s"] = round(time.time() - t0, 1)
    from decisions_planche import ROUTES
    if politique == "il_ancien" and not info.get("secours"):
        k, ra, rt = info["choix"]
        qui = (f"IL : approche {ROUTES[ra]}, transport {ROUTES[rt]} (choix n°{info['rang'] + 1} du réseau, vérifié)"
               if info["rang"] >= 0 else "orientation la moins tournée, trajet du PLANIFICATEUR (pas de l'IL)")
        msg = (f"{qui}, {info['n_points']} points, {info['duree_s']} s, poignet {info['poignet_deg']} deg")
    elif politique in (*LIBRES, "rl_ancien"):
        msg = (f"{politique.split('_')[0].upper()} : trajet trouvé et vérifié ({info['essais_rl']}), {info['n_points']} points, {info['duree_s']} s, "
               f"poignet {info['poignet_deg']} deg")
    elif info.get("secours"):
        qui = f"{info['politique'].split('_')[0].upper()} : aucun trajet sûr"
        msg = (f"{qui} -> PLANIFICATEUR COMPLET : {msg}, {info['n_points']} points, "
               f"poignet {info['poignet_deg']} deg")
    else:
        msg = f"expert : {msg}, {info['n_points']} points, poignet {info['poignet_deg']} deg"
    if info["poignet_deg"] > POIGNET_MAX_DEG:
        msg += " ATTENTION POIGNET : ne pas faire R"
    return etapes, msg, info


# ------------------------------------------------------------------------------- déplacement simple
def planifier_deplacement(q_depart, q_but, cube_xy=None, lacet_deg=0.0, cible_xy=None, planche=None, vitesse=0.1):
    """Chemin libre (planche et objets connus évités) de q_depart à q_but, en étapes du jumeau.
    Sert à aller en pose d'observation (touche O). Renvoie (etapes, message)."""
    from expert_planche import LARGEUR_OUVERTE, vers_etapes
    gen = _generateur()
    pl = gen.pl
    det = scene_det(cube_xy if cube_xy is not None else (0.9, -0.9), lacet_deg,
                    cible_xy if cible_xy is not None else (0.9, -0.9),
                    planche or {"posture": "plat", "x": 0.6, "y": -2.0, "lacet": 0.0})
    pl.poser_scene(det)
    pl.porte = None
    q0, q1 = np.array(q_depart, float), np.array(q_but, float)
    if not pl.libre(q1, LARGEUR_OUVERTE):
        return None, "pose d'arrivée en collision (planche ?)"
    if not pl.libre(q0, LARGEUR_OUVERTE):
        q_h = pl.degager(q0, LARGEUR_OUVERTE)
        if q_h is None:
            return None, "pose de départ coincée (dégager le bras à la main)"
        ch = [q0] + (pl.chemin_libre(q_h, q1, LARGEUR_OUVERTE) or [None])
        if ch[-1] is None:
            return None, "pas de chemin libre"
    else:
        ch = pl.chemin_libre(q0, q1, LARGEUR_OUVERTE)
        if ch is None:
            return None, "pas de chemin libre"
    et = vers_etapes([{"type": "chemin", "nom": "observation", "q": ch, "largeur": LARGEUR_OUVERTE}])
    if CONTINU:
        coince = not pl.libre(q0, LARGEUR_OUVERTE)          # départ trop près de quelque chose : 1er segment toléré
        et = rendre_continu(et, q0, vitesse, lambda g, noms: lambda a, b, pos: (coince and pos < 1)
                            or pl.segment_libre(a, b, LARGEUR_OUVERTE)) or et
    return et, f"vers la pose d'observation : {len(ch) - 1} point(s)"


def rejouer_deplacement(j, q_depart, etapes):
    """Générateur : rejoue un déplacement dans le jumeau (contacts vérifiés, pas de cube à poser)."""
    from planif_expert import ACCELERE, DT_AFFICHAGE, _contacts_interdits, _duree, _profil
    m, d = j.model, j.data
    n_sub = int(round(DT_AFFICHAGE / m.opt.timestep))
    j.poser_bras(q_depart)
    bilan = {"ok": False, "message": "", "contacts": [], "deplacement": True}
    q_cmd = np.array(q_depart, float)
    for e in etapes:
        if e["type"] == "q":
            q0, q1 = q_cmd.copy(), np.array(e["q"])
            n = max(1, int(round(_duree(q1 - q0) / DT_AFFICHAGE)))
            consignes = (q0 + _profil((k + 1) / n) * (q1 - q0) for k in range(n))
        elif e["type"] == "traj":
            P, acc = np.asarray(e["points"]), ACCELERE * 0.1 / e.get("vitesse", 0.1)
            q1 = P[-1].copy()
            consignes = (spline(P, t * acc) for t in np.arange(DT_AFFICHAGE, len(P) * DT_TRAJ / acc, DT_AFFICHAGE))
        else:
            continue
        for q in consignes:
            d.ctrl[:7] = q
            mujoco.mj_step(m, d, nstep=n_sub)
            for pb in _contacts_interdits(j):
                if pb not in bilan["contacts"] and "cube" not in pb:
                    bilan["contacts"].append(pb)
            yield
        q_cmd = q1
        if bilan["contacts"]:
            bilan["message"] = "COLLISION : " + ", ".join(bilan["contacts"][:3])
            return bilan
    bilan["ok"] = True
    bilan["message"] = "déplacement sans contact"
    return bilan


# ------------------------------------------------------------------------------- tests hors ligne
def _arg(nom, defaut):
    return sys.argv[sys.argv.index(nom) + 1] if nom in sys.argv else defaut


def comparer(j, n, politiques=("il", "rl")):
    """IL et RL sur les mêmes scènes que les tableaux du projet, même départ (pose perchée), même jumeau."""
    from eval_planche import scenes_eval
    R = []
    for seed, s in scenes_eval(100)[:n]:
        sc = s["scene"]
        planche = {"posture": sc["posture"], "x": sc["planche_xy"][0], "y": sc["planche_xy"][1], "lacet": sc["planche_lacet"]}
        lieu = "chemin" if sc["sur_chemin"] else "ailleurs"
        for pol in politiques:
            j.poser_planche(planche)
            et, msg, info = planifier_planche(OBS_Q, sc["cube_xy"], sc["cube_lacet_deg"], sc["cible_xy"], planche, pol)
            b = rejouer_tout(j, OBS_Q, sc["cube_xy"], sc["cube_lacet_deg"], sc["cible_xy"], et) if et else {"ok": False, "message": "pas de plan"}
            R.append({"scene": seed, "posture": sc["posture"], "lieu": lieu, "politique": pol, "ok": bool(b["ok"]), "secours": "secours" in info or info.get("rang", 0) < 0,   # rang < 0 : route cherchée par le planificateur
                     
                      "poignet_total_deg": info.get("poignet_total_deg"), "duree_s": info.get("duree_s"), "message": msg, "jumeau": b["message"]})
            print(f"{seed:2d} {sc['posture']:7s} {lieu:8s} {pol:2s} {'OK   ' if b['ok'] else 'ECHEC'} {msg} | {b['message']}", flush=True)
    print(f"\n{'':22s}" + "".join(f"{p.upper():>28s}" for p in politiques) + "\n(réussis par le modèle seul / avec le secours / scènes)")
    for po, li in [(a, b) for a in ("plat", "tranche", "debout") for b in ("chemin", "ailleurs")] + [(None, None)]:
        ligne = f"{(po + ' ' + li) if po else 'TOUTES':22s}"
        for p in politiques:
            L = [r for r in R if r["politique"] == p and (po is None or (r["posture"], r["lieu"]) == (po, li))]
            ligne += f"{sum(r['ok'] and not r['secours'] for r in L):>18d} / {sum(r['ok'] for r in L)} / {len(L)}"
        print(ligne)
    for p in politiques:
        L = [r for r in R if r["politique"] == p and r["ok"]]
        if L:
            print(f"{p.upper()} : poignet total médian {np.median([r['poignet_total_deg'] for r in L]):.0f} deg, calcul médian "
                  f"{np.median([r['duree_s'] for r in L]):.1f} s (max {max(r['duree_s'] for r in L):.0f} s)")
    with open(os.path.join(HERE, "comparaison_il_rl.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=0, ensure_ascii=False)


def main():
    pol = _arg("--politique", "il")
    if pol not in POLITIQUES:
        raise SystemExit(f"--politique : {' ou '.join(POLITIQUES)}")
    j = JumeauPlanche()
    if "--comparer" in sys.argv:
        return comparer(j, int(_arg("--comparer", 20)))
    if "--test" in sys.argv:
        n = int(_arg("--test", 10))
        rng = np.random.default_rng(int(_arg("--seed", 1)))
        ok = 0
        for k in range(n):
            sc = tirer_scene(rng)
            planche = {"posture": sc["posture"], "x": sc["planche_xy"][0], "y": sc["planche_xy"][1],
                       "lacet": sc["planche_lacet"]}
            j.poser_planche(planche)
            et, msg, _ = planifier_planche(HOME_Q, sc["cube_xy"], sc["cube_lacet_deg"], sc["cible_xy"], planche, pol)
            if et is None:
                print(f"{k:2d} {sc['posture']:7s} {'chemin' if sc['sur_chemin'] else 'ailleurs':8s} -> PAS DE PLAN : {msg}")
                continue
            b = rejouer_tout(j, HOME_Q, sc["cube_xy"], sc["cube_lacet_deg"], sc["cible_xy"], et)
            ok += b["ok"]
            print(f"{k:2d} {sc['posture']:7s} {'chemin' if sc['sur_chemin'] else 'ailleurs':8s} {msg}\n"
                  f"     -> jumeau : {b['message']}")
        print(f"\n{ok}/{n} réussis dans le jumeau (politique {pol})")
        return
    with open(os.path.join(ROOT, "perception", "detection_planche.json")) as f:
        sc = json.load(f)["scene"]
    planche = {"posture": sc["posture"], "x": sc["planche_xy"][0], "y": sc["planche_xy"][1],
               "lacet": sc["planche_lacet"]}
    j.poser_planche(planche)
    et, msg, _ = planifier_planche(HOME_Q, sc["cube_xy"], sc["cube_lacet_deg"], sc["cible_xy"], planche, pol)
    print(msg)
    if et:
        print(rejouer_tout(j, HOME_Q, sc["cube_xy"], sc["cube_lacet_deg"], sc["cible_xy"], et))


if __name__ == "__main__":
    main()
