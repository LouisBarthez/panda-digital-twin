"""Prendre un objet QUELCONQUE vu par la D435, le soulever, le reposer debout (RL, un essai = une décision).

Entrée de la politique : la carte des hauteurs autour de l'objet (48 x 48 cases de 5 mm) et les cases
jamais vues, vues depuis la pose perchée (une seule photo, comme scene_3d/objets_d435.py).
Décision : où descendre la pince (case), avec quelle orientation (24 angles sur 360°, car la D435 dépasse
d'un côté de la main) et à quelle profondeur sous le sommet local (3 choix).
Récompense : 1 = tenu, soulevé, déplacé, reposé debout à moins de 2 cm ; 0,4 = tenu mais mal reposé ; 0 sinon.

Simulation : la vraie main du Panda (maillages + D435) portée par 4 axes (x, y, z, rotation) au lieu du bras
entier, pour faire des milliers d'essais ; la prise est ensuite rejouée avec le bras complet (eval_bras.py).
"""
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from twin_scene import D435_BOX, D435_POS, RED_PLANE, build_twin_spec, centre_boitier_d435, red_z  # noqa: E402,F401

N, CASE = 48, 0.005                       # carte locale 24 x 24 cm
NA = 24                                   # orientations (15°)
PROFS = np.array([0.015, 0.030, 0.045])   # profondeur du centre des doigts sous le sommet local
# v3 : 6 choix = 3 profondeurs x 2 ouvertures d'approche (demi-ouverture de la pince : 80 ou 50 mm au total).
# L'approche étroite sert à passer un doigt dans un mug ou à côté d'une autre partie de l'objet
OUVERTURES = np.array([0.040, 0.025])
LACHER = 0.010                            # au lâcher, chaque doigt s'écarte de 10 mm (pas 40 : ça poussait l'objet)
V_PINCE = 0.08                            # m/s par doigt (la vraie main ferme progressivement)
TCP = 0.1034
OBS_CAM_P = None                          # pose de la D435 en pose perchée (remplie par camera_perchee)
FORCE = 20.0                              # N, comme etapes "saisir" du vrai robot
GARDE = 0.008                             # bout des doigts au moins à 8 mm de la table
APPUI_MAX = 15.0                          # N, appui toléré pendant la descente
OUVERT = 0.04                             # demi-ouverture


def camera_perchee():
    """Position et rotation (colonnes = axes MuJoCo) de la D435 en pose perchée, dans le repère robot."""
    global OBS_CAM_P
    if OBS_CAM_P is None:
        m = build_twin_spec().compile()
        d = mujoco.MjData(m)
        for i, q in enumerate([-0.107, 0.013, 0.007, -0.868, -0.012, 0.918, 0.72]):
            d.qpos[m.joint(f"joint{i + 1}").qposadr[0]] = q
        mujoco.mj_forward(m, d)
        c = m.camera("d435").id
        OBS_CAM_P = d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy()
    return OBS_CAM_P


# ------------------------------------------------------------------------------- objets
FAMILLES = ("boite", "cylindre", "bouteille", "L", "T", "pile")          # entraînement
INEDITES = ("mug", "spray", "etoile")                                      # jamais vues par la v1
# v2 (22/12 au soir) : objets creux, longs, à anse, formes au hasard, et vrais objets scannés. « spray » et
# « etoile » restent hors de l'entraînement, comme les marques de test des objets scannés
FAMILLES_V2 = FAMILLES + ("mug", "bac", "bol", "hasard", "hasard", "long")
PART_REELS, PART_COUCHES = 0.45, 0.35
PART_REELS_V4 = 0.75
_REELS = {}


def objets_reels(test=False):
    """Google Scanned Objects (CC-BY 4.0, Downs et al. 2022, version MuJoCo de K. Zakka) : pièces convexes des
    objets à la taille de la pince. Séparés PAR MARQUE entre entraînement et test. {nom: [sommets, ...]}"""
    if not _REELS:
        z = np.load(os.path.join(HERE, "objets_reels.npz"))
        cle = z["objet"].astype(int) * 256 + z["piece"]
        coupes = np.flatnonzero(np.diff(cle)) + 1
        for v, k in zip(np.split(z["v"], coupes), cle[np.r_[0, coupes]]):
            _REELS.setdefault((bool(z["test"][k // 256]), str(z["noms"][k // 256])), []).append(v.astype(float))
    return {n: v for (t, n), v in _REELS.items() if t == test}


def quat_hasard(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def tirer_objet(rng, famille=None, inedit=False):
    """Liste de formes (type, taille, position, quaternion) ; z = 0 au pied de l'objet."""
    B, C, K = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE
    f = famille or rng.choice(FAMILLES_V2 if inedit in ("v2", "v4") else INEDITES if inedit else FAMILLES)
    U = rng.uniform
    q0 = [1, 0, 0, 0]
    if f == "boite":
        a, b, h = U(.010, .034), U(.012, .07), U(.012, .10)
        g = [(B, [a, b, h], [0, 0, h], q0)]
    elif f == "cylindre":
        r, h = U(.010, .036), U(.012, .11)
        g = [(C, [r, h, 0], [0, 0, h], q0)]
    elif f == "bouteille":
        r, h, rc, hc = U(.022, .045), U(.03, .09), U(.009, .02), U(.012, .04)
        g = [(C, [r, h, 0], [0, 0, h], q0), (C, [rc, hc, 0], [U(-.3, .3) * r, 0, 2 * h + hc], q0)]
    elif f == "L":
        a, L1, L2, h = U(.010, .022), U(.03, .06), U(.03, .06), U(.012, .05)
        g = [(B, [L1, a, h], [0, 0, h], q0), (B, [a, L2, h], [L1 - a, L2 + a, h], q0)]
    elif f == "T":
        a, L1, L2, h1, h2 = U(.010, .022), U(.03, .065), U(.02, .05), U(.012, .05), U(.012, .06)
        g = [(B, [L1, a, h1], [0, 0, h1], q0), (B, [a, L2, h2], [U(-.5, .5) * L1, L2 + a, h2], q0)]
    elif f == "pile":
        a, b, h = U(.02, .05), U(.02, .05), U(.015, .04)
        a2, b2, h2 = U(.010, .03), U(.012, .04), U(.015, .05)
        g = [(B, [a, b, h], [0, 0, h], q0), (B, [a2, b2, h2], [U(-1, 1) * (a - .01), U(-1, 1) * (b - .01), 2 * h + h2],
                                             [np.cos(t := U(0, np.pi)), 0, 0, np.sin(t)])]
    elif f == "mug":
        r, h, e = U(.030, .042), U(.035, .055), .004
        g = [(C, [r, e, 0], [0, 0, e], q0)]
        for k in range(14):                              # paroi creuse
            t = 2 * np.pi * k / 14
            g.append((B, [.003, r * np.tan(np.pi / 14) + .001, h], [(r - .003) * np.cos(t), (r - .003) * np.sin(t), h],
                      [np.cos(t / 2), 0, 0, np.sin(t / 2)]))
        g += [(B, [.012, .005, .005], [r + .010, 0, h + s * .5 * h], q0) for s in (-1, 1)]
        g.append((B, [.005, .005, .5 * h + .005], [r + .022, 0, h], q0))
    elif f == "spray":
        a, b, h, hc = U(.022, .032), U(.035, .05), U(.06, .085), U(.02, .035)
        g = [(B, [a, b, h], [0, 0, h], q0), (C, [.013, hc, 0], [0, U(-.4, .4) * b, 2 * h + hc], q0)]
        yb = g[1][2][1]
        g.append((B, [U(.012, .02), U(.035, .055), .015], [0, yb + U(-.02, .02), 2 * h + 2 * hc + .012], q0))
    elif f == "bac":                                     # boîte creuse
        a, b, h, e = U(.028, .06), U(.035, .075), U(.015, .05), .003
        g = [(B, [a, b, e], [0, 0, e], q0)]
        g += [(B, [e, b, h], [s * (a - e), 0, h], q0) for s in (-1, 1)] + [(B, [a, e, h], [0, s * (b - e), h], q0) for s in (-1, 1)]
    elif f == "bol":                                     # récipient rond creux, sans anse
        r, h, e = U(.03, .065), U(.02, .05), .004
        g = [(C, [r, e, 0], [0, 0, e], q0)]
        for k in range(16):
            t = 2 * np.pi * k / 16
            g.append((B, [.003, r * np.tan(np.pi / 16) + .001, h], [(r - .003) * np.cos(t), (r - .003) * np.sin(t), h],
                      [np.cos(t / 2), 0, 0, np.sin(t / 2)]))
    elif f == "long":                                    # tige + tête (outil, brosse, flacon couché)
        L, a, h, lt = U(.05, .11), U(.007, .018), U(.007, .02), U(.012, .035)
        g = [(B, [L, a, h], [0, 0, h], q0), (B, [U(.01, .025), lt, U(.8, 1.6) * h], [L, U(-.6, .6) * lt, h], q0)]
        zb = min(p[2] - s[2] for _, s, p, _ in g)
        g = [(t_, s, [p[0], p[1], p[2] - zb], q) for t_, s, p, q in g]
    elif f == "hasard":                                  # 2 à 5 formes qui se touchent
        g, c = [], np.array([0., 0., U(.012, .04)])
        for k in range(rng.integers(2, 6)):
            t_ = [B, C, K, mujoco.mjtGeom.mjGEOM_ELLIPSOID][rng.integers(4)]
            s = [U(.009, .035), U(.009, .04), U(.009, .045)]
            g.append((t_, s, c.copy(), quat_hasard(rng) if rng.random() < .4 else [np.cos(t := U(0, np.pi)), 0, 0, np.sin(t)]))
            c = c + rng.uniform(-1, 1, 3) * [.035, .035, .03]
    else:                                                # étoile : 3 branches
        a, L, h = U(.009, .014), U(.035, .055), U(.015, .035)
        g = [(B, [L / 2, a, h], [L / 2 * np.cos(t), L / 2 * np.sin(t), h], [np.cos(t / 2), 0, 0, np.sin(t / 2)])
             for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
    return str(f), [(int(t), list(map(float, s)), list(map(float, p)), list(map(float, q))) for t, s, p, q in g]


# ------------------------------------------------------------------------------- modèle : main + table + objet
def _spec_main():
    base = os.path.join(HERE, "..", "mujoco_menagerie", "franka_emika_panda", "hand.xml")
    return mujoco.MjSpec.from_file(base)


def quat_z_vers(n, lacet):
    """Quaternion : z -> n (normale de la table), puis rotation de lacet autour."""
    ax = np.cross([0, 0, 1], n)
    s = np.linalg.norm(ax)
    q = np.array([1.0, 0, 0, 0])
    if s > 1e-9:
        a = np.arcsin(s) / 2
        q = np.r_[np.cos(a), np.sin(a) * ax / s]
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q, np.array([np.cos(lacet / 2), 0, 0, np.sin(lacet / 2)]))
    return out


NORMALE = np.array([-RED_PLANE[0], -RED_PLANE[1], 1.0]) / np.linalg.norm([-RED_PLANE[0], -RED_PLANE[1], 1.0])


def construire(formes, frottement, densite, maillage=None):
    """maillage : liste de (sommets) convexes à la place des formes simples (objet scanné)."""
    s = _spec_main()
    s.option.timestep = 0.002
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.iterations = 30
    for a in list(s.actuators):
        s.delete(a)
    main = s.body("hand")
    main.gravcomp = 1
    for n in ("left_finger", "right_finger"):
        s.body(n).gravcomp = 1
    main.quat = [0, 1, 0, 0]                                   # paume vers le bas
    main.pos = [0, 0, TCP]
    T = mujoco.mjtJoint
    for nom, ax, ty in (("x", [1, 0, 0], T.mjJNT_SLIDE), ("y", [0, -1, 0], T.mjJNT_SLIDE), ("z", [0, 0, -1], T.mjJNT_SLIDE),
                        ("rot", [0, 0, -1], T.mjJNT_HINGE)):   # axes dans le repère de la main retournée
        j = main.add_joint(name=nom, type=ty, axis=ax, armature=1.0 if nom != "rot" else 0.05)
        j.limited = mujoco.mjtLimited.mjLIMITED_FALSE
        j.range = [0, 0]
        j.damping = [0] * len(np.atleast_1d(j.damping)) if np.ndim(j.damping) else 0
        kp, kv = (8000, 180) if nom != "rot" else (400, 9)
        ac = s.add_actuator(name=nom, target=nom, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        ac.gaintype, ac.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        ac.gainprm[0], ac.biasprm[1], ac.biasprm[2] = kp, -kp, -kv
        ac.ctrllimited = ac.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for n in ("finger_joint1", "finger_joint2"):
        ac = s.add_actuator(name="a_" + n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        ac.gaintype, ac.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        ac.gainprm[0], ac.biasprm[1], ac.biasprm[2] = 2000, -2000, -60
        ac.forcelimited, ac.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-FORCE, FORCE]
        ac.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    main.add_geom(name="d435", type=mujoco.mjtGeom.mjGEOM_BOX, size=D435_BOX,
                  pos=centre_boitier_d435())
    main.add_site(name="tcp", pos=[0, 0, TCP])
    for b in ("hand", "left_finger", "right_finger"):
        for g in s.body(b).geoms:
            if g.contype or g.conaffinity:
                g.contype, g.conaffinity = 1, 2
                g.group = 4
    s.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1], quat=quat_z_vers(NORMALE, 0),
                         pos=[0, 0, RED_PLANE[2]], contype=2, conaffinity=3, friction=[0.8, .005, .0001], group=0)
    o = s.worldbody.add_body(name="objet")
    o.add_freejoint()
    kw = dict(contype=3, conaffinity=3, friction=[frottement, .005, .0001], density=densite, group=0, condim=4)
    if maillage is None:
        for k, (t, si, p, q) in enumerate(formes):
            o.add_geom(name=f"o{k}", type=mujoco.mjtGeom(t), size=si, pos=p, quat=q, **kw)
    else:
        for k, v in enumerate(maillage):
            s.add_mesh(name=f"mo{k}", uservert=np.asarray(v, float).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
            o.add_geom(name=f"o{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"mo{k}", **kw)
    return s.compile()


def regler_contact(m, objet, doigts, frottement=None, force=None):
    """Frottement doigts / objet et serrage VRAIMENT appliqués, sur un modèle déjà compilé (crash_prise.py, 27/12).
    MuJoCo garde le plus grand des deux frottements : avec des doigts à 1,0, tirer celui de l'objet entre 0,4 et 0,9 n'avait
    aucun effet. Ici les doigts passent à presque 0, donc c'est la valeur de l'objet qui compte. La table n'est pas changée."""
    if frottement is not None:
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in doigts:
                m.geom_friction[g] = [.01, .005, .0001]
            elif m.geom_bodyid[g] == objet:
                m.geom_friction[g, 0] = frottement
    if force is not None:
        for n in ("a_finger_joint1", "a_finger_joint2"):
            m.actuator(n).forcerange[:] = [-force, force]


class Scene:
    """Un objet posé sur la table : photo D435 simulée, puis essais de prise (remis en place entre deux)."""

    def __init__(self, rng, inedit=False, famille=None, formes=None, xy=None, lacet=None, maillage=None, frottement=None,
                 densite=None, bruit=1.0, quat=None, mu_reel=False):
        """inedit : False = familles v1, True = mug / spray / étoile, "v2" = mélange d'entraînement des v2 et v3,
        "v4" = idem avec plus de vrais objets, déformés au hasard,
        "reels" = vrais objets scannés de test, "reels_app" = ceux de l'entraînement (mise au point). quat : orientation avant de laisser l'objet se poser.
        mu_reel : le frottement tiré (0,4 à 0,9) agit vraiment entre les doigts et l'objet, voir regler_contact(). Faux par défaut :
        les versions v1 à v5 ont été entraînées et mesurées avec un frottement de 1,0."""
        self.rng = rng
        if inedit in ("v2", "v4", "reels", "reels_app") and formes is None and maillage is None and famille is None:
            if inedit in ("reels", "reels_app") or rng.random() < (PART_REELS if inedit == "v2" else PART_REELS_V4):
                L = objets_reels(test=inedit == "reels")
                famille = sorted(L)[rng.integers(len(L))]
                maillage = L[famille]
                if inedit == "v4" and rng.random() < .85:        # objet étiré, aplati, en miroir : jamais deux fois le même
                    k = np.exp(rng.uniform(np.log(.7), np.log(1.4), 3)) * [rng.choice([-1, 1]), 1, 1]
                    maillage = [v * k for v in maillage]
            if rng.random() < PART_COUCHES:              # lâché de travers : il se pose comme il veut
                quat = quat_hasard(rng)
        if formes is None and maillage is None:
            self.famille, formes = tirer_objet(rng, famille, inedit)
        else:
            self.famille = famille or "donné"
        mu = rng.uniform(0.4, 0.9) if frottement is None else frottement
        rho = rng.uniform(150, 600) if densite is None else densite
        self.m = m = construire(formes, mu, rho, maillage)
        if m.body_mass[m.body("objet").id] > 0.8 and densite is None:           # objets de 800 g au plus
            self.m = m = construire(formes, mu, rho * 0.8 * rng.uniform(.4, 1) / m.body_mass[m.body("objet").id], maillage)
        self.d = d = mujoco.MjData(m)
        self.o = m.body("objet").id
        if mu_reel:
            regler_contact(m, self.o, {m.body(n).id for n in ("left_finger", "right_finger")}, mu)
        self.qo = m.jnt_qposadr[m.body_jntadr[self.o]]
        self.geoms_o = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.o]
        self.site = m.site("tcp").id
        xy = rng.uniform([.42, -.24], [.66, .24]) if xy is None else np.asarray(xy, float)
        lac = rng.uniform(0, 2 * np.pi) if lacet is None else lacet
        d.qpos[:4] = [0, 0, -1.0, 0]                            # main loin au-dessus (axe z vers le bas)
        d.ctrl[:4] = d.qpos[:4]
        d.ctrl[4:6] = OUVERT
        q_pose = quat_z_vers(NORMALE, lac) if quat is None else np.asarray(quat, float)
        d.qpos[self.qo:self.qo + 7] = np.r_[xy, red_z(*xy) + 0.0005, q_pose]
        self.n_corps = np.array([0., 0., 1.])                   # direction « vers le haut » dans le repère de l'objet
        if quat is not None or (maillage is not None and densite is None):
            mujoco.mj_kinematics(m, d)                          # posé au ras de la table, quelle que soit l'origine
            bas = min(self._bas(g) for g in self.geoms_o)
            d.qpos[self.qo + 2] -= bas - 0.002
            mujoco.mj_step(m, d, nstep=900)
            R = d.xmat[self.o].reshape(3, 3)
            self.n_corps = R.T @ NORMALE
            self.stable = np.linalg.norm(d.qvel[-6:]) < 0.05
        else:
            mujoco.mj_step(m, d, nstep=250)
            self.stable = np.linalg.norm(d.qvel[-6:]) < 0.05 and self._incl() < np.radians(6)
        # centre de la boîte englobante, pas l'origine du modèle (quelconque pour un objet scanné)
        c_ = np.array([d.geom_xpos[g] for g in self.geoms_o]).mean(0)
        self.milieu = c_[:2]
        if not (.36 < c_[0] < .74 and abs(c_[1]) < .32):
            self.stable = False
        self.q0, self.v0 = d.qpos.copy(), d.qvel.copy() * 0
        self.pose0 = d.xpos[self.o].copy(), d.xmat[self.o].reshape(3, 3).copy()
        self.bruit, self.maillage = bruit, maillage
        self.carte, self.centre = self.photo()

    def _incl(self):
        return float(np.arccos(np.clip(self.d.xmat[self.o].reshape(3, 3) @ self.n_corps @ NORMALE, -1, 1)))

    def _bas(self, g):
        """Hauteur du point le plus bas de la forme g au-dessus de la table (approchée par sa boîte)."""
        m, d = self.m, self.d
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R = d.geom_xmat[g].reshape(3, 3)
        P = d.geom_xpos[g] + (np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * h + c) @ R.T
        return float((P[:, 2] - red_z(P[:, 0], P[:, 1])).min())

    # --------------------------------------------------------------- photo D435 simulée
    def photo(self):
        """Lancer de rayons depuis la pose perchée -> carte locale (2, N, N) centrée sur l'objet détecté."""
        p, R = camera_perchee()
        rng, b = self.rng, self.bruit
        # rayons dirigés vers une fenêtre de 34 cm autour de l'objet (pas de ~3,6 mm, comme 1 pixel sur 4)
        c0 = self.milieu
        sommet = 0.35
        g = np.arange(-.17, .17, .0036)
        # grille dans le plan image (perspective) : directions de la caméra vers la table
        X, Y = np.meshgrid(c0[0] + np.arange(-.20, .20 + sommet * .3, .0036), c0[1] + g, indexing="ij")
        v = np.c_[X.ravel(), Y.ravel(), red_z(X.ravel(), Y.ravel())] - p
        vc = v @ R
        f = 0.5 / np.tan(np.radians(43.236) / 2)
        ok = (np.abs(vc[:, 1] / -vc[:, 2] * f) < .48) & (np.abs(vc[:, 0] / -vc[:, 2] * f) < .85)
        v = v[ok]
        n = np.linalg.norm(v, axis=1)
        dirs = v / n[:, None]
        dist, gid = np.zeros(len(v)), np.zeros(len(v), np.int32)
        mujoco.mj_multiRay(self.m, self.d, p, dirs.ravel(), np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, gid, dist, None,
                           len(v), 3.0)
        prof = dist * (-(dirs @ R)[:, 2])                      # profondeur le long de l'axe optique
        ok = (gid >= 0) & (prof > 0.28)
        ok &= rng.random(len(v)) > 0.02 * b
        dist = dist + b * 0.003 * dist ** 2 * rng.normal(size=len(v))
        dc = b * rng.normal(0, 0.002, 3)
        P = p + dc + dirs * dist[:, None]
        return carte_locale(P[ok])

    # --------------------------------------------------------------- essai de prise
    def _aller(self, cible, vitesse, attente=0.05):
        """Ligne droite des 4 axes à vitesse donnée (m/s, rad/s x 0,1)."""
        m, d = self.m, self.d
        a = d.ctrl[:4].copy()
        L = max(np.abs(cible[:3] - a[:3]).max(), abs(cible[3] - a[3]) * .1)
        n = max(2, int(L / vitesse / .01))
        for k in range(1, n + 1):
            s = k / n
            d.ctrl[:4] = a + (cible - a) * (3 * s * s - 2 * s ** 3)
            mujoco.mj_step(m, d, nstep=5)
        mujoco.mj_step(m, d, nstep=int(attente / .002))

    def _pince(self, cible, attente=0.1):
        """Amène les doigts à la demi-ouverture `cible` à vitesse limitée."""
        a = float(self.d.ctrl[4])
        n = max(1, int(abs(cible - a) / V_PINCE / 0.01))
        for k in range(1, n + 1):
            self.d.ctrl[4:6] = a + (cible - a) * k / n
            mujoco.mj_step(self.m, self.d, nstep=5)
        mujoco.mj_step(self.m, self.d, nstep=int(attente / 0.002))

    def essayer(self, xy, angle, z, trace=None, reposer=True, ouverture=OUVERT):
        """Descend en (x, y, z), ferme, soulève de 12 cm, déplace, repose. Renvoie (récompense, détail)."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:], d.act[:] = self.q0, 0, 0
        haut = z + 0.13
        depart = np.array([xy[0], xy[1], -haut, angle])
        depart[2] = haut
        self._poser_main(depart, ouverture)
        mujoco.mj_forward(m, d)
        if any(self._touche(c) for c in d.contact[:d.ncon]):
            return 0.0, "main dans l'objet au départ"
        # hors de portée du sommet : on part d'assez haut, descente verticale
        self._aller(np.array([xy[0], xy[1], z, angle]), 0.35)
        dep = d.xpos[self.o][:2] - self.pose0[0][:2]
        pousse = float(np.linalg.norm(dep))
        # la main, un doigt ou la D435 appuie sur l'objet pendant la descente : le vrai Panda s'arrêterait
        # (seuil de collision libfranka : 20 N)
        appui = self._appui()
        if appui > APPUI_MAX or abs(d.site_xpos[self.site][2] - z) > 0.006:
            return 0.0, f"appuie sur l'objet en descendant ({appui:.0f} N)"
        self._pince(-0.01, 0.15)                               # fermer (force limitée à FORCE)
        larg = float(d.qpos[4] + d.qpos[5])
        z0 = d.xpos[self.o][2]
        self._aller(np.array([xy[0], xy[1], z + .12, angle]), 0.35)
        # tenu = il monte avec la pince. (Avant le 23/12, une largeur < 4 mm était aussi un échec : faux pour les
        # objets minces, pourtant bien soulevés.)
        if d.xpos[self.o][2] - z0 < 0.07 or not any(self._touche(c) for c in d.contact[:d.ncon]):
            return 0.0, f"pas tenu (poussé de {pousse * 1000:.0f} mm, largeur {larg * 1000:.0f} mm)"
        if not reposer:
            return 1.0, "tenu"
        dx = 0.10 if xy[1] < 0 else -0.10
        self._aller(np.array([xy[0], xy[1] + dx, z + .12, angle + .5 * np.sign(dx)]), 0.5)
        if d.xpos[self.o][2] - z0 < 0.05:
            return 0.0, "lâché pendant le déplacement"
        dz = red_z(xy[0], xy[1] + dx) - red_z(*xy)
        self._aller(np.array([xy[0], xy[1] + dx, z + dz + .003, angle + .5 * np.sign(dx)]), 0.25)
        d.ctrl[4:6] = max(0.0, 0.5 * (d.qpos[4] + d.qpos[5]))
        self._pince(min(OUVERT, d.ctrl[4] + LACHER), 0.15)
        self._aller(np.array([xy[0], xy[1] + dx, z + .15, angle + .5 * np.sign(dx)]), 0.35, .3)
        incl = np.degrees(self._incl())
        # position voulue : l'objet a tourné de 0,5 rad autour de la pince et avancé de dx
        c, s = np.cos(.5 * np.sign(dx)), np.sin(.5 * np.sign(dx))
        rel = self.pose0[0][:2] - xy
        voulu = np.array([xy[0], xy[1] + dx]) + [c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]]
        err = float(np.linalg.norm(d.xpos[self.o][:2] - voulu))
        if incl < 10 and err < 0.02:
            return 1.0, f"reposé à {err * 1000:.0f} mm"
        return 0.4, f"tenu, mal reposé ({err * 1000:.0f} mm, penché de {incl:.0f}°)"

    def _poser_main(self, c, ouverture=OUVERT):
        self.d.qpos[:4] = c
        self.d.qvel[:] = 0
        self.d.ctrl[:4] = c
        self.d.qpos[4:6] = ouverture
        self.d.ctrl[4:6] = ouverture

    def _appui(self):
        """Force de contact totale entre la main et l'objet (N)."""
        f, tot = np.zeros(6), 0.0
        for k in range(self.d.ncon):
            if self._touche(self.d.contact[k]):
                mujoco.mj_contactForce(self.m, self.d, k, f)
                tot += abs(f[0])
        return tot

    def _touche(self, c):
        b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
        return (b1 == self.o) != (b2 == self.o) and 0 not in (b1, b2) and c.dist < 0


def carte_locale(P, h_min=0.012, centre=None):
    """Points (repère robot) -> carte (2, N, N) : hauteur max par case et cases jamais vues, centrée sur
    l'objet. Même fonction pour la simulation et pour les vraies photos (photo_reelle.py)."""
    h = P[:, 2] - red_z(P[:, 0], P[:, 1])
    if centre is None:
        # sommets d'abord (les flancs vus en biais décaleraient le centre), ramenés au sol
        haut = h > max(h_min, 0.35 * np.percentile(h[h > h_min], 95)) if (h > h_min).sum() > 5 else h > 1e9
        if haut.sum() < 5:
            return np.zeros((2, N, N), np.float32), None
        a, b = np.percentile(P[haut][:, :2], 2, axis=0), np.percentile(P[haut][:, :2], 98, axis=0)
        centre = (a + b) / 2
    ij = np.floor((P[:, :2] - centre) / CASE + N / 2).astype(int)
    ok = ((ij >= 0) & (ij < N)).all(1)
    ij, h = ij[ok], np.where(h[ok] < h_min, 0, h[ok])
    c = np.zeros((2, N, N), np.float32)
    c[1] = 1
    np.maximum.at(c[0], (ij[:, 0], ij[:, 1]), h.astype(np.float32))
    c[1][ij[:, 0], ij[:, 1]] = 0
    return c, centre


def case_vers_monde(centre, i, j):
    return np.asarray(centre) + (np.array([i, j]) + 0.5 - N / 2) * CASE


def hauteur_locale(carte, i, j, r=2):
    """Sommet autour de la case (fenêtre 5 x 5)."""
    return float(carte[0, max(0, i - r):i + r + 1, max(0, j - r):j + r + 1].max())


def z_prise(carte, centre, i, j, p):
    """Hauteur du centre des doigts : PROFS[p % 3] sous le sommet local, sans toucher la table."""
    xy = case_vers_monde(centre, i, j)
    h = max(hauteur_locale(carte, i, j) - PROFS[p % 3], GARDE + 0.0085)
    return xy, red_z(*xy) + h


def ouverture(p):
    """Demi-ouverture d'approche du choix p (0-2 : 80 mm, 3-5 : 50 mm)."""
    return float(OUVERTURES[p // 3])
