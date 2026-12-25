"""Scan multi-vues d'un objet avec la D435 au poignet (projet 3, scene_3d) : nuages de points fusionnés.

Une seule vue de dessus ne donne qu'une carte des hauteurs (2,5D) : ni les flancs cachés, ni les
surplombs. Ici, le bras fait le tour de l'objet et on fusionne les nuages de tous les points de vue.

Déroulé :
  1. VUE DE DESSUS depuis la pose perchée (OBS_Q, la pose de la touche O du jumeau) : photo D435,
     recalage sur le tag 0 + la table, détection de tous les objets (objets_d435.py) ;
  2. on choisit l'objet à scanner (--objet N, sinon on le demande) ;
  3. PLANIFICATION dans le jumeau MuJoCo : points de vue autour de l'objet (caméra à --rayon de son
     centre, plusieurs élévations, un azimut tous les 45°), chacun résolu par IK pour la CAMÉRA
     (T_base_EE = T_base_cam . T_EE_cam^-1), sans collision avec les tables ni avec les objets vus
     (boîtes gonflées de 3 cm), caméra à plus de 30 cm de l'objet (portée mini de la D435) ;
     trajet vue -> vue en ligne droite articulaire vérifiée dans le jumeau, sinon détour par OBS_Q ;
  4. le tour est montré dans le viewer MuJoCo, puis exécuté vue par vue (Entrée avant chaque
     mouvement), une photo D435 à chaque arrêt, retour à la pose perchée à la fin ;
  5. FUSION dans le repère robot :
       - pose de chaque vue = O_T_EE x main-oeil (la main-oeil recalée de d435_recalage.json),
         recalage tag + table si le tag est vu, sinon correction par le plan de la table vu autour
         de l'objet (inclinaison + hauteur) ;
       - option --icp : ICP (point à point) de chaque vue sur les vues précédentes. Désactivé par
         défaut : en simulation, avec une main-oeil fausse de 0,5° / 4 mm, il rapproche un peu les
         dimensions de la vérité (6,7 au lieu de 7,1 cm pour 6,4) mais fait tourner les vues de
         1 à 1,7° autour de l'objet (objet presque symétrique, vue de dessus qui ne voit que le haut) ;
       - grille de voxels de 3 mm + « sculpture de l'espace libre » : un voxel à travers lequel une
         autre vue voit plus loin (la table derrière) est supprimé -> enlève les pixels qui bavent ;
  6. RÉSULTATS : dimensions (vue de dessus seule vs fusion), tour de l'objet vu (%), profil de
     largeur par tranche de hauteur, nuage .ply, objet MuJoCo (enveloppe convexe) + son volume.

Usage (PowerShell, venv activé, depuis pfe_mujoco) :
    python scene_3d\\objets_scan.py --sim
        tout en simulation (objet « spray » virtuel, photos rendues par MuJoCo) : à lancer d'abord
    python scene_3d\\objets_scan.py --ip 10.254.79.65
        vrai robot : robot en lumière bleue, serveur_robot.py lancé sur l'Ubuntu, bras en pose
        perchée (sinon le script propose d'y aller)
    python scene_3d\\objets_scan.py --rejouer scene_3d\\scans\\2026-11-27_18-01-12
        refait la fusion à partir des photos d'un scan déjà fait (sans robot)
    Options : --objet N, --vues 6, --rayon 0.45, --vitesse 0.1, --sans-viewer, --auto (pas
              d'Entrée entre les vues), --icp, --sans-sculpture
Sorties : scene_3d/scans/<date>/ (vue_XX.npz, scan.json, scan.png, nuage_fusion.ply,
          objet_mujoco.xml) ; copie de scan.png dans rapport/figures/.
"""
import argparse
import json
import os
import shutil
import sys
import time

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))           # scene_3d/
RACINE = os.path.dirname(HERE)
PERCEPTION = os.path.join(RACINE, "perception")
sys.path.insert(0, HERE)
sys.path.insert(0, PERCEPTION)
sys.path.insert(0, os.path.join(RACINE, "common"))
sys.path.insert(0, os.path.join(RACINE, "jumeau"))
import objets_d435 as od  # noqa: E402
from twin_scene import HOME_Q, red_z  # noqa: E402

OBS_Q = np.array([-0.107, 0.013, 0.007, -0.868, -0.012, 0.918, 0.72])   # = planif_planche.OBS_Q
DOSSIER = os.path.join(HERE, "scans")
PROF_MIN = 0.30          # m : la D435 ne mesure rien plus près (~28 cm en 1280x720)
PROF_MAX = 0.90          # m : au-delà, bruit de profondeur trop fort pour la fusion
GONFLE = 0.03            # m : marge autour des objets vus pour la planification
MARGE_CONTACT = 0.015    # m : distance mini robot / décor acceptée
VOXEL = 0.003            # m
CORPS = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand",
         "left_finger", "right_finger"]


# =============================================================================== outils
def T_inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R.T, -R.T @ t
    return out


def rot_entre(a, b):
    """Rotation qui amène le vecteur unitaire a sur b (Rodrigues)."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def T_EE_cam_reel():
    """Main-oeil : celle recalée au dernier passage sur le tag (meilleure), sinon la calibration."""
    p = os.path.join(PERCEPTION, "d435_recalage.json")
    if os.path.exists(p):
        with open(p) as f:
            return np.array(json.load(f)["T_EE_cam"]), "d435_recalage.json"
    return od.T_EE_cam(), "d435_pose_hand.json"


# =============================================================================== scène MuJoCo
def objet_spray(spec, xy):
    """Objet de test pour --sim : flacon de spray (corps Ø 6,4 cm, épaule, goulot, tête + gâchette)."""
    z0 = float(red_z(*xy))
    b = spec.worldbody.add_body(name="spray", pos=[xy[0], xy[1], z0])
    blanc, bleu = [0.92, 0.92, 0.9, 1], [0.15, 0.35, 0.85, 1]
    C, B = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    b.add_geom(name="spray_corps", type=C, size=[0.032, 0.075, 0], pos=[0, 0, 0.075], rgba=blanc)
    b.add_geom(name="spray_epaule", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.032, 0.032, 0.02],
               pos=[0, 0, 0.15], rgba=blanc)
    b.add_geom(name="spray_goulot", type=C, size=[0.013, 0.015, 0], pos=[0, 0, 0.18], rgba=bleu)
    b.add_geom(name="spray_tete", type=B, size=[0.03, 0.014, 0.018], pos=[0.012, 0, 0.212], rgba=bleu)
    b.add_geom(name="spray_gachette", type=B, size=[0.006, 0.01, 0.025], pos=[0.03, 0, 0.17], rgba=bleu)
    return {"nom": "spray (sim)", "xy": list(xy), "hauteur": 0.23, "diametre_corps": 0.064,
            "volume_cm3_approx": round((np.pi * 0.032 ** 2 * 0.15 + 4 / 3 * np.pi * 0.032 ** 2 * 0.02 * 0.5
                                        + np.pi * 0.013 ** 2 * 0.03 + 0.06 * 0.028 * 0.036
                                        + 0.012 * 0.02 * 0.05) * 1e6)}


def objet_mug(spec, xy):
    """2e objet de test pour --sim : mug Ø 8 cm, 9,5 cm de haut, avec une anse (détail que l'enveloppe
    convexe d'un seul bloc ne rend pas)."""
    z0 = float(red_z(*xy))
    b = spec.worldbody.add_body(name="mug", pos=[xy[0], xy[1], z0])
    jaune = [0.95, 0.75, 0.15, 1]
    B = mujoco.mjtGeom.mjGEOM_BOX
    b.add_geom(name="mug_corps", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.04, 0.0475, 0], pos=[0, 0, 0.0475],
               rgba=jaune)
    b.add_geom(name="mug_anse_h", type=B, size=[0.018, 0.006, 0.005], pos=[0.052, 0, 0.078], rgba=jaune)
    b.add_geom(name="mug_anse_b", type=B, size=[0.018, 0.006, 0.005], pos=[0.052, 0, 0.022], rgba=jaune)
    b.add_geom(name="mug_anse_v", type=B, size=[0.005, 0.006, 0.033], pos=[0.065, 0, 0.05], rgba=jaune)
    return {"nom": "mug (sim)", "xy": list(xy), "hauteur": 0.095, "diametre_corps": 0.08, "anse_cm": 3.0}


class Jumeau:
    """Scène twin + objets vus (boîtes gonflées) pour la planification ; + objet réel en --sim."""

    def __init__(self, objets=(), sim_objet_xy=None, sim_mug_xy=None):
        from twin_scene import build_twin_spec
        from planif_expert import TCP_OFFSET
        spec = build_twin_spec(cube_xy=(0.85, 0.40), target_xy=(0.85, 0.35))
        for n in CORPS:
            spec.body(n).gravcomp = 1.0
        spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.004, 0, 0], rgba=[1, 0, 0, 0])
        g = spec.geom("d435_boitier")
        g.contype, g.conaffinity = 1, 1
        self.info_sim = objet_spray(spec, sim_objet_xy) if sim_objet_xy is not None else None
        self.info_mug = objet_mug(spec, sim_mug_xy) if sim_mug_xy is not None else None
        for i, o in enumerate(objets):                 # obstacles = objets vus, boîtes gonflées
            L, l, h = o["dims_m"]
            cx, cy = o["centre_xyz"][:2]
            a = np.radians(o["lacet_deg"])
            z = float(red_z(cx, cy))
            b = spec.worldbody.add_body(name=f"obstacle{i}", pos=[cx, cy, z + (h + GONFLE) / 2],
                                        quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])
            b.add_geom(name=f"obstacle{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[L / 2 + GONFLE, l / 2 + GONFLE, (h + GONFLE) / 2],
                       rgba=[1, 0.5, 0, 0.35], group=1)
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.qadr = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.dadr = np.array([m.jnt_dofadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self.f = [m.jnt_qposadr[m.joint(n).id] for n in ("finger_joint1", "finger_joint2")]
        ids = [m.joint(f"joint{i}").id for i in range(1, 8)]
        self.q_lo, self.q_hi = m.jnt_range[ids, 0] + 0.05, m.jnt_range[ids, 1] - 0.05
        self.tcp = m.site("tcp").id
        self.cam = m.camera("d435").id
        self.robot_b = {m.body(n).id for n in CORPS}
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for gi in range(m.ngeom):                      # contacts détectés dès MARGE_CONTACT
            if m.geom_bodyid[gi] in self.robot_b:
                m.geom_margin[gi] = MARGE_CONTACT
        self.largeur = 0.08

    def poser(self, q):
        d = self.data
        d.qpos[self.qadr] = q
        d.qpos[self.f[0]] = d.qpos[self.f[1]] = self.largeur / 2
        mujoco.mj_forward(self.model, d)

    def collisions(self, q):
        self.poser(q)
        m, d, out = self.model, self.data, []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self.robot_b) == (b2 in self.robot_b):
                continue
            autre = c.geom2 if b1 in self.robot_b else c.geom1
            if m.geom(autre).name == "floor" or m.geom_bodyid[autre] == m.body("link0").id:
                continue
            if c.dist < MARGE_CONTACT:
                out.append(m.geom(autre).name or m.body(m.geom_bodyid[autre]).name)
        return out

    def T_tcp(self, q):
        self.poser(q)
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self.tcp].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.tcp]
        return T

    def T_cam_sim(self, q):
        """Pose de la caméra d435 du modèle, convention OpenCV (x droite, y bas, z devant)."""
        self.poser(q)
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[self.cam].reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = self.data.cam_xpos[self.cam]
        return T

    def ik(self, T_but, q_init, iters=300):
        m, d = self.model, self.data
        q = np.array(q_init, float)
        p_but, R_but = T_but[:3, 3], T_but[:3, :3]
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, R = d.site_xpos[self.tcp], d.site_xmat[self.tcp].reshape(3, 3)
            e = np.r_[p_but - p, 0.5 * sum(np.cross(R[:, i], R_but[:, i]) for i in range(3))]
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.tcp)
            J = np.vstack([self.jacp[:, self.dadr], self.jacr[:, self.dadr]])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.05 * (HOME_Q - q) * np.r_[np.ones(6), 0])
            dq *= min(1.0, 0.2 / max(np.abs(dq).max(), 1e-9))
            q = np.clip(q + dq, self.q_lo, self.q_hi)
        T = self.T_tcp(q)
        return q, np.linalg.norm(T[:3, 3] - p_but) * 1000, angle_deg(R_but.T @ T[:3, :3])

    def segment_libre(self, q0, q1, pas=0.03):
        n = max(1, int(np.ceil(np.abs(q1 - q0).max() / pas)))
        for k in range(1, n + 1):
            c = self.collisions(q0 + (q1 - q0) * k / n)
            if c:
                return False, c
        return True, []

    def rendre(self, q, w=1280, h=720, bruit=True, rng=None):
        """Photo D435 simulée : couleur BGR + profondeur (m) + K (pour --sim)."""
        self.poser(q)
        r = mujoco.Renderer(self.model, h, w)
        r.update_scene(self.data, camera="d435")
        coul = r.render()[:, :, ::-1].copy()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera="d435")
        prof = r.render().astype(np.float32).copy()
        r.close()
        fy = h / 2 / np.tan(np.radians(self.model.cam_fovy[self.cam]) / 2)
        K = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
        if bruit:
            rng = rng or np.random.default_rng(0)
            prof += rng.normal(0, 1, prof.shape).astype(np.float32) * 0.0015 * (prof / 0.5) ** 2
            prof[rng.random(prof.shape) < 0.005] = 0
        prof[(prof < 0.2) | (prof > 3.0)] = 0
        return coul, prof, K


# =============================================================================== points de vue
def points_de_vue(j, objet, T_ec, n_vues=6, rayon=0.45, elevations=(50, 35, 65), q_ref=OBS_Q):
    """Poses du bras qui regardent le centre de l'objet depuis tout autour. Renvoie une liste de
    dicts {q, az, el, rayon, T_bc} triée pour faire le tour."""
    L, l, h = objet["dims_m"]
    c = np.array(objet["centre_xyz"], float)               # centre de la boîte (mi-hauteur)
    coins = od.coins_boite(objet)
    T_ce = T_inv(T_ec)
    cands = []
    for az in np.arange(0, 360, 45):
        trouve = None
        for el in elevations:
            for r in (rayon, rayon + 0.05, rayon + 0.10):
                d = np.array([np.cos(np.radians(el)) * np.cos(np.radians(az)),
                              np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el))])
                pc = c + r * d
                if np.linalg.norm(coins - pc, axis=1).min() < PROF_MIN + 0.01:
                    continue                                # trop près pour la profondeur
                zc = -d
                x0 = np.cross(zc, [0, 0, 1.0])
                x0 /= np.linalg.norm(x0)
                y0 = np.cross(zc, x0)
                meilleurs = []
                for roll in (0, 90, 180, 270, 45, 135, 225, 315):
                    a = np.radians(roll)
                    xc, yc = np.cos(a) * x0 + np.sin(a) * y0, -np.sin(a) * x0 + np.cos(a) * y0
                    T_bc = np.eye(4)
                    T_bc[:3, :3] = np.c_[xc, yc, zc]
                    T_bc[:3, 3] = pc
                    T_be = T_bc @ T_ce
                    for q0 in (q_ref, HOME_Q):
                        q, ep, er = j.ik(T_be, q0)
                        if ep < 1.0 and er < 0.5 and not j.collisions(q):
                            meilleurs.append((float(np.abs(q - q_ref).sum()), q, T_bc))
                            break
                if meilleurs:
                    meilleurs.sort(key=lambda t: t[0])
                    _, q, T_bc = meilleurs[0]
                    trouve = {"q": q, "az": float(az), "el": float(el), "rayon": float(r), "T_bc": T_bc}
                    break
            if trouve:
                break
        if trouve:
            cands.append(trouve)
    if len(cands) > n_vues:                          # garder des azimuts bien répartis
        idx = np.round(np.linspace(0, len(cands), n_vues, endpoint=False)).astype(int)
        cands = [cands[i] for i in idx]
    if not cands:
        return []
    # commencer par la vue la plus proche de la pose perchée, puis faire le tour
    k0 = int(np.argmin([np.abs(v["q"] - q_ref).sum() for v in cands]))
    return cands[k0:] + cands[:k0]


def planifier_tour(j, vues, q_depart=OBS_Q):
    """Trajets entre vues (ligne droite articulaire, sinon détour par OBS_Q). Renvoie la liste des
    mouvements [(nom, [q...])] et les vues gardées."""
    mouvements, gardees, q = [], [], np.array(q_depart, float)
    for k, v in enumerate(vues):
        ok, _ = j.segment_libre(q, v["q"])
        if ok:
            chemin = [v["q"]]
        else:
            ok1, _ = j.segment_libre(q, OBS_Q)
            ok2, c2 = j.segment_libre(OBS_Q, v["q"])
            if not (ok1 and ok2):
                print(f"  [vue az {v['az']:.0f}°] pas de trajet sans contact ({', '.join(c2[:2])}) : abandonnée")
                continue
            chemin = [OBS_Q, v["q"]]
        mouvements.append((f"vue {len(gardees) + 1}", chemin))
        gardees.append(v)
        q = v["q"]
    ok, c = j.segment_libre(q, OBS_Q)
    if ok:
        mouvements.append(("retour pose perchee", [OBS_Q]))
    else:
        print(f"  [attention] retour direct à la pose perchée en contact ({', '.join(c[:2])}) : "
              "le bras restera à la dernière vue (revenir avec la touche O du jumeau)")
    return mouvements, gardees


def montrer_tour(j, mouvements, q_depart):
    """Rejoue le tour dans le viewer MuJoCo (caméra libre : souris)."""
    import mujoco.viewer
    m, d = j.model, j.data
    print("Viewer : le tour est rejoué en boucle. Fermer la fenêtre pour continuer.")
    with mujoco.viewer.launch_passive(m, d) as v:
        v.opt.geomgroup[1] = 1
        while v.is_running():
            q = np.array(q_depart, float)
            for _, chemin in mouvements:
                for q1 in chemin:
                    n = max(2, int(np.abs(q1 - q).max() / 0.01))
                    for s in np.linspace(0, 1, n):
                        if not v.is_running():
                            return
                        j.poser(q + (q1 - q) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5))
                        v.sync()
                        time.sleep(0.01)
                    q = q1
                time.sleep(0.4)


# =============================================================================== fusion
def nuage_vue(vue, T_bc):
    """Points (base) + couleurs d'une vue, sans les pixels de bord ni les points trop loin."""
    prof = vue["prof_m"].copy()
    prof[prof > PROF_MAX] = 0
    P, u, v = od.nuage_base(prof, vue["K"], T_bc)
    return P, vue["couleur"][v, u][:, ::-1] / 255.0, u, v       # RGB 0-1


def zone(P, objet, marge=0.10):
    c = np.array(objet["centre_xyz"][:2])
    R = max(objet["dims_m"][:2]) / 2 + marge
    h = (P[:, 2] - red_z(P[:, 0], P[:, 1])) * od.normale_table()[2]
    return (np.linalg.norm(P[:, :2] - c, axis=1) < R) & (h > -0.02) & (h < objet["dims_m"][2] + 0.10), h


def correction_plan(P, h, objet, T_bc):
    """Corrige inclinaison + hauteur de la vue avec la table vue autour de l'objet."""
    c = np.array(objet["centre_xyz"][:2])
    d = np.linalg.norm(P[:, :2] - c, axis=1)
    rin = max(objet["dims_m"][:2]) / 2 + 0.02
    sel = (d > rin) & (d < rin + 0.12) & (np.abs(h) < 0.015)
    if sel.sum() < 300:
        return T_bc, {"plan": "pas assez de table"}
    Q = P[sel]
    g = Q.mean(axis=0)
    nm = np.linalg.svd(Q - g, full_matrices=False)[2][2]
    nm = nm if nm[2] > 0 else -nm
    n = od.normale_table()
    R = rot_entre(nm, n)
    Q2 = (Q - g) @ R.T + g
    dh = float(np.median((Q2[:, 2] - red_z(Q2[:, 0], Q2[:, 1])) * n[2]))
    if angle_deg(R) > 2.0 or abs(dh) > 0.02:
        return T_bc, {"plan": f"correction refusée ({angle_deg(R):.2f}°, {dh * 1000:.1f} mm)"}
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = g - R @ g - n * dh
    return T @ T_bc, {"plan_deg": round(angle_deg(R), 2), "plan_mm": round(-dh * 1000, 1)}


def plus_proches(A, B, morceau=600):
    """Pour chaque point de A, distance et indice du plus proche voisin dans B (force brute)."""
    dmin, imin = np.empty(len(A)), np.empty(len(A), int)
    for s in range(0, len(A), morceau):
        D = ((A[s:s + morceau, None, :] - B[None, :, :]) ** 2).sum(-1)
        imin[s:s + morceau] = D.argmin(1)
        dmin[s:s + morceau] = np.sqrt(D[np.arange(len(D)), imin[s:s + morceau]])
    return dmin, imin


def icp(src, dst, iters=20, seuil0=0.02, rng=None):
    """ICP point à point (Kabsch), seuil de rejet décroissant. Renvoie T (4x4), rms avant / après."""
    rng = rng or np.random.default_rng(0)
    if len(src) > 2500:
        src = src[rng.choice(len(src), 2500, replace=False)]
    if len(dst) > 12000:
        dst = dst[rng.choice(len(dst), 12000, replace=False)]
    T = np.eye(4)
    S = src.copy()
    d0, _ = plus_proches(S, dst)
    rms0 = float(np.sqrt(np.mean(np.minimum(d0, seuil0) ** 2)))
    for it in range(iters):
        seuil = max(0.006, seuil0 * (1 - it / iters))
        d, i = plus_proches(S, dst)
        ok = d < seuil
        if ok.sum() < 100:
            break
        a, b = S[ok], dst[i[ok]]
        ga, gb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ga).T @ (b - gb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        t = gb - R @ ga
        S = S @ R.T + t
        Ti = np.eye(4)
        Ti[:3, :3], Ti[:3, 3] = R, t
        T = Ti @ T
    d1, _ = plus_proches(S, dst)
    rms1 = float(np.sqrt(np.mean(np.minimum(d1, seuil0) ** 2)))
    return T, rms0, rms1


def sculpter(centres, vues_T, garder_min_occ=1):
    """Votes par vue : « libre » si la vue voit plus loin que le voxel (on voit à travers),
    « occupé » si la surface vue est sur le voxel. On garde les voxels plus occupés que libres."""
    occ = np.zeros(len(centres), int)
    libre = np.zeros(len(centres), int)
    for vue, T_bc in vues_T:
        Tcb = T_inv(T_bc)
        C = centres @ Tcb[:3, :3].T + Tcb[:3, 3]
        K, prof = vue["K"], vue["prof_m"]
        hh, ww = prof.shape
        z = C[:, 2]
        u = np.round(K[0, 0] * C[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * C[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
        dans = (z > 0.1) & (u >= 0) & (u < ww) & (v >= 0) & (v < hh)
        D = np.zeros(len(C))
        D[dans] = prof[v[dans], u[dans]]
        val = dans & (D > 0.1) & (D < PROF_MAX + 0.1)
        libre += val & (D > z + 0.015)
        occ += val & (np.abs(D - z) < 0.008)
    garde = (occ >= garder_min_occ) & (libre < np.maximum(2, occ))
    return garde, occ, libre


def voxeliser(P, C, taille=VOXEL):
    cle = np.floor(P / taille).astype(np.int64)
    _, inv, cnt = np.unique(cle, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    n = cnt.size
    centres = np.zeros((n, 3))
    coul = np.zeros((n, 3))
    np.add.at(centres, inv, P)
    np.add.at(coul, inv, C)
    return centres / cnt[:, None], coul / cnt[:, None], cnt


def mesures_objet(P, objet0, h_min=0.012):
    """Dimensions, tour vu, profil de largeur des points de l'objet (P : points de l'objet, base)."""
    n = od.normale_table()
    h = (P[:, 2] - red_z(P[:, 0], P[:, 1])) * n[2]
    sol = P[:, :2] - np.outer(np.maximum(h, 0), n[:2])
    if len(P) < 30:
        return None
    centre, (L, l), ang = od.rect_robuste(sol)
    H = float(np.percentile(h, 99.5))
    # tour vu : secteurs de 10° autour de l'axe vertical, sur la partie centrale en hauteur
    mid = (h > 0.2 * H) & (h < 0.8 * H)
    az = np.degrees(np.arctan2(sol[mid, 1] - centre[1], sol[mid, 0] - centre[0])) % 360
    cnt = np.bincount((az // 10).astype(int), minlength=36)
    tour = float((cnt >= 5).mean() * 100)
    # profil : largeur par tranche de 2 cm (axes de la boîte)
    a = np.radians(ang)
    ax, ay = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    profil = []
    for z0 in np.arange(0, H, 0.02):
        s = (h >= z0) & (h < z0 + 0.02)
        if s.sum() < 30:
            profil.append([round(z0 * 100, 1), None, None, int(s.sum())])
            continue
        pu, pv = (sol[s] - centre) @ ax, (sol[s] - centre) @ ay
        profil.append([round(z0 * 100, 1), round(float(np.ptp(np.percentile(pu, (1, 99)))) * 100, 1),
                       round(float(np.ptp(np.percentile(pv, (1, 99)))) * 100, 1), int(s.sum())])
    return {"centre_xy": [round(float(centre[0]), 4), round(float(centre[1]), 4)],
            "dims_cm": [round(L * 100, 1), round(l * 100, 1), round(H * 100, 1)], "lacet_deg": round(ang, 1),
            "tour_vu_pct": round(tour), "points": int(len(P)),
            "profil_cm": profil}


def fusionner(vues, objet, T_ec, icp_on=True, sculpture=True, sim=False):
    """vues : liste de dicts (prof_m, couleur, K, T_base_EE [, T_bc_vrai en sim]). Renvoie le nuage
    fusionné de l'objet, ses mesures et le bilan par vue."""
    import recalage_d435 as rc
    bilan, nuages, vues_T = [], [], []
    acc = None
    for k, vue in enumerate(vues):
        b = {"vue": k}
        T_bc = vue["T_base_EE"] @ T_ec
        T_rc, info = rc.recaler(vue["prof_m"], vue["couleur"], vue["K"], T_bc)
        if info.get("ok"):
            T_bc = T_rc
            b["recalage_tag"] = {"mm": info.get("correction_mm"), "deg": info.get("correction_deg")}
        P, C, _, _ = nuage_vue(vue, T_bc)
        sel, h = zone(P, objet)
        if not info.get("ok"):
            T_bc, ip = correction_plan(P[sel], h[sel], objet, T_bc)
            b.update(ip)
            P, C, _, _ = nuage_vue(vue, T_bc)
            sel, h = zone(P, objet)
        P, C, h = P[sel], C[sel], h[sel]
        if icp_on and acc is not None and len(P) > 500:
            # ICP sur l'objet + un anneau de table (contraint la hauteur et l'inclinaison)
            T_icp, r0, r1 = icp(P, acc)
            dt, dr = float(np.linalg.norm(T_icp[:3, 3])), angle_deg(T_icp[:3, :3])
            if r1 < r0 and dt < 0.015 and dr < 2.0:
                P = P @ T_icp[:3, :3].T + T_icp[:3, 3]
                T_bc = T_icp @ T_bc
                b["icp"] = {"mm": round(dt * 1000, 1), "deg": round(dr, 2),
                            "rms_mm": [round(r0 * 1000, 2), round(r1 * 1000, 2)]}
            else:
                b["icp"] = {"refuse": True, "mm": round(dt * 1000, 1), "deg": round(dr, 2),
                            "rms_mm": [round(r0 * 1000, 2), round(r1 * 1000, 2)]}
        if sim and "T_bc_vrai" in vue:
            Tv = vue["T_bc_vrai"]
            b["erreur_pose_vs_verite"] = {"mm": round(float(np.linalg.norm(T_bc[:3, 3] - Tv[:3, 3])) * 1000, 1),
                                          "deg": round(angle_deg(Tv[:3, :3].T @ T_bc[:3, :3]), 2)}
        b["camera_xyz"] = [round(float(x), 3) for x in T_bc[:3, 3]]
        b["points_zone"] = int(len(P))
        b["points_objet"] = int((h > 0.012).sum())
        nuages.append((P, C, h))
        vues_T.append((vue, T_bc))
        acc = P if acc is None else np.vstack([acc, P])
        bilan.append(b)

    P = np.vstack([n[0] for n in nuages])
    C = np.vstack([n[1] for n in nuages])
    centres, coul, cnt = voxeliser(P, C)
    info_s = {"voxels": int(len(centres))}
    if sculpture and len(vues) > 1:
        garde, occ, libre = sculpter(centres, vues_T)
        info_s.update(voxels_supprimes=int((~garde).sum()))
        centres, coul = centres[garde], coul[garde]
    n = od.normale_table()
    h = (centres[:, 2] - red_z(centres[:, 0], centres[:, 1])) * n[2]
    # objet = composante (au sol) la plus proche du centre de l'objet de la vue de dessus
    obj = h > 0.012
    sol = centres[obj, :2] - np.outer(h[obj], n[:2])
    c0 = np.array(objet["centre_xyz"][:2])
    o, cell = sol.min(0) - 0.01, 0.004
    ij = ((sol - o) / cell).astype(int)
    grille = np.zeros(ij.max(0)[::-1] + 1, np.uint8)
    grille[ij[:, 1], ij[:, 0]] = 255
    grille = cv2.morphologyEx(grille, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    nl, lab = cv2.connectedComponents(grille)
    lab_pt = lab[ij[:, 1], ij[:, 0]]
    meilleur, dmin = 0, 1e9
    for k in range(1, nl):
        s = lab_pt == k
        if s.sum() < 30:
            continue
        dk = np.linalg.norm(np.median(sol[s], axis=0) - c0)
        if dk < dmin:
            meilleur, dmin = k, dk
    idx = np.nonzero(obj)[0][lab_pt == meilleur]
    info_s["vues_T"] = vues_T
    return centres[idx], coul[idx], centres, coul, bilan, info_s


# =============================================================================== sorties
def ecrire_ply(chemin, P, C):
    with open(chemin, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(P, (np.clip(C, 0, 1) * 255).astype(int)):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")


def _dilater(a):
    """Dilatation 3D (26 voisins) d'une grille booléenne."""
    p = np.pad(a, 1)
    out = np.zeros_like(a)
    nx, ny, nz = a.shape
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            for dz in (0, 1, 2):
                out |= p[dx:dx + nx, dy:dy + ny, dz:dz + nz]
    return out


def remplir_tranches(occ):
    """Remplit l'intérieur de chaque tranche horizontale. Le nuage ne donne que la SURFACE vue, et le
    côté de l'objet opposé au robot n'est pas vu (hors d'atteinte) : le contour d'une tranche est
    souvent ouvert. Pour chaque morceau de la tranche : intérieur du contour s'il est fermé, sinon
    son enveloppe convexe (un morceau séparé, comme l'anse d'un mug, garde sa propre enveloppe)."""
    out = np.zeros_like(occ)
    noyau = np.ones((3, 3), np.uint8)
    for k in range(occ.shape[2]):
        sl = occ[:, :, k].astype(np.uint8)
        if not sl.any():
            continue
        sl = cv2.morphologyEx(sl, cv2.MORPH_CLOSE, noyau, iterations=2)
        n, lab = cv2.connectedComponents(sl)
        res = np.zeros_like(sl)
        for i in range(1, n):
            mi = (lab == i).astype(np.uint8)
            dehors = np.pad(mi, 1).copy()
            cv2.floodFill(dehors, None, (0, 0), 2)
            plein = (dehors[1:-1, 1:-1] != 2).astype(np.uint8)
            pts = np.argwhere(mi)[:, ::-1].astype(np.int32)
            coque = np.zeros_like(mi)
            if len(pts) >= 3:
                cv2.fillConvexPoly(coque, cv2.convexHull(pts), 1)
            else:
                coque = mi
            res |= plein if plein.sum() > 0.85 * max(coque.sum(), 1) else (coque | mi)
        out[:, :, k] = res.astype(bool)
    return out


def sculpture_volume(P, vues_T, taille, base, marge=0.006):
    """Volume de l'objet par SCULPTURE DE L'ESPACE : on part d'un bloc plein (la boîte englobante du
    nuage, de la table jusqu'au sommet) et on enlève tous les voxels à travers lesquels une vue voit
    plus loin (la table ou le fond derrière). Ce qui reste est forcément plein ou jamais vu : le
    volume est fermé, les creux vus (anse, goulot) sont creusés, les faces jamais vues restent
    prudemment pleines."""
    V = P - base
    lo, hi = V.min(0) - 0.01, V.max(0) + 0.005
    lo[2] = 0.0
    n = np.ceil((hi - lo) / taille).astype(int)
    ii = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    W = lo + (ii + 0.5) * taille + base
    libre = np.zeros(len(W), bool)
    for vue, T_bc in vues_T:
        Tcb = T_inv(T_bc)
        Cc = W @ Tcb[:3, :3].T + Tcb[:3, 3]
        K, prof = vue["K"], vue["prof_m"]
        hh, ww = prof.shape
        # profondeur minimale sur 3x3 (un pixel isolé trop loin ne doit pas percer l'objet)
        pm = cv2.erode(np.where(prof > 0.1, prof, 10.0).astype(np.float32), np.ones((3, 3), np.uint8))
        z = Cc[:, 2]
        u = np.round(K[0, 0] * Cc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * Cc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
        dans = (z > 0.1) & (u >= 0) & (u < ww) & (v >= 0) & (v < hh)
        D = np.full(len(W), 10.0)
        D[dans] = pm[v[dans], u[dans]]
        libre |= dans & (D < PROF_MAX + 0.2) & (D > z + marge)
    occ = (~libre).reshape(n)
    # tout près de la table, la vue voit la table « sur » le voxel (écart < marge) : rien n'y est
    # creusé -> plaque parasite au pied. On n'y garde que les colonnes pleines juste au-dessus.
    k_min = int(np.ceil((marge + 0.004) / taille))
    if occ.shape[2] > k_min:
        for k in range(k_min):
            occ[:, :, k] &= occ[:, :, k_min]
    return occ, lo


def modele_detaille(P, C, taille=0.004, tranche=0.02, lissage=2, vues_T=None):
    """Modèle détaillé de l'objet à partir de son nuage fusionné (repère robot) :
      - grille de voxels (4 mm), trous bouchés (fermeture 3D), intérieur rempli tranche par tranche,
        prolongée jusqu'à la table (les points à moins de 12 mm de la table ne sont pas des objets) ;
      - VISUEL : surface de la grille (faces des voxels pleins qui touchent un voxel vide), lissée ;
      - COLLISION : une enveloppe convexe par tranche de 2 cm (suit le profil : goulot, anse...),
        car MuJoCo ne fait des collisions qu'entre formes convexes.
    Tout est exprimé par rapport à « base » (centre de l'objet, au niveau de la table)."""
    c = np.median(P[:, :2], axis=0)
    base = np.array([c[0], c[1], float(red_z(c[0], c[1]))])
    if vues_T:
        occ, mn = sculpture_volume(P, vues_T, taille, base)
        occ = np.pad(occ, 1)
        mn = mn - taille
        methode = "sculpture de l'espace"
    else:                                                    # secours : surface du nuage, remplie
        V = P - base
        mn = V.min(0) - 2 * taille
        mn[2] = -taille
        ijk = np.floor((V - mn) / taille).astype(int)
        occ = np.zeros(ijk.max(0) + 3, bool)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        occ = ~_dilater(~_dilater(occ))
        occ[:, :, :] = remplir_tranches(occ)
        ks = np.nonzero(occ.any(axis=(0, 1)))[0]
        if len(ks) == 0:
            return None
        pied = occ[:, :, ks[0]] | occ[:, :, min(ks[0] + 1, occ.shape[2] - 1)]
        for k in range(1, ks[0]):
            occ[:, :, k] |= pied
        methode = "surface remplie"
    if not occ.any():
        return None
    # ---- surface (faces des voxels pleins au bord)
    pad = np.pad(occ, 1)
    quads = []
    carre = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for a in range(3):
        b, cc = (a + 1) % 3, (a + 2) % 3
        for sgn in (1, -1):
            sh = [slice(1, -1)] * 3
            sh[a] = slice(1 + sgn, pad.shape[a] - 1 + sgn)
            face = occ & ~pad[tuple(sh)]
            idx = np.argwhere(face)
            if not len(idx):
                continue
            coins = np.repeat(idx[:, None, :], 4, axis=1)
            ordre = carre if sgn > 0 else carre[::-1]
            coins[:, :, a] += 1 if sgn > 0 else 0
            coins[:, :, b] += ordre[None, :, 0]
            coins[:, :, cc] += ordre[None, :, 1]
            quads.append(coins)
    quads = np.concatenate(quads)
    sommets, inv = np.unique(quads.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 4)
    faces = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]])
    Vs = mn + sommets * taille
    for _ in range(lissage):                                 # lissage de Laplace (adoucit les marches)
        somme = np.zeros_like(Vs)
        nb = np.zeros(len(Vs))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.add.at(somme, faces[:, i], Vs[faces[:, j]])
            np.add.at(nb, faces[:, i], 1)
        moy = somme / np.maximum(nb, 1)[:, None]
        bas = Vs[:, 2] < taille * 0.5                        # le dessous reste posé sur la table
        Vs = np.where(bas[:, None], Vs, 0.5 * Vs + 0.5 * moy)
    # ---- tranches convexes pour les collisions
    n_t = max(1, int(round(tranche / taille)))
    pleins = np.argwhere(occ)
    tranches = []
    huit = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    for k0 in range(0, occ.shape[2], n_t):
        s_ = pleins[(pleins[:, 2] >= k0) & (pleins[:, 2] < k0 + n_t)]
        if len(s_) < 2:
            continue
        # un morceau convexe par partie séparée de la tranche (l'anse d'un mug n'est pas fusionnée
        # avec le corps : le trou de l'anse reste libre pour les collisions)
        proj = occ[:, :, k0:k0 + n_t].any(axis=2).astype(np.uint8)
        nlab, lab = cv2.connectedComponents(proj, connectivity=8)
        lab_s = lab[s_[:, 0], s_[:, 1]]
        for c_ in range(1, nlab):
            part = s_[lab_s == c_]
            if len(part) < 2:
                continue
            coins = np.unique((part[:, None, :] + huit[None]).reshape(-1, 3), axis=0)
            tranches.append(mn + coins * taille)
    rgba = np.r_[np.clip(np.median(C, 0) * 1.2, 0.05, 1), 1]
    return {"base": base, "sommets": Vs, "faces": faces, "tranches": tranches, "rgba": rgba, "methode": methode,
            "volume_voxels_cm3": round(float(occ.sum()) * taille ** 3 * 1e6, 1), "taille_voxel_m": taille}


def xml_objet(md, nom="objet_scan"):
    """Corps MuJoCo : maillage détaillé (visuel, sans collision) + tranches convexes (collisions,
    groupe 3 : masquées par défaut dans le viewer, touche 3 pour les voir)."""
    f = lambda a: " ".join(f"{x:.4f}" for x in np.asarray(a).ravel())          # noqa: E731
    r = md["rgba"]
    lignes = [f'<mujoco model="{nom}">', "  <asset>",
              f'    <mesh name="{nom}_visuel" inertia="convex" vertex="{f(md["sommets"])}" '
              f'face="{" ".join(str(int(i)) for i in md["faces"].ravel())}"/>']
    for k, t in enumerate(md["tranches"]):
        lignes.append(f'    <mesh name="{nom}_c{k}" vertex="{f(t)}"/>')
    b = md["base"]
    lignes += ["  </asset>", "  <worldbody>", f'    <body name="{nom}" pos="{b[0]:.4f} {b[1]:.4f} {b[2]:.4f}">',
               f'      <geom name="{nom}" type="mesh" mesh="{nom}_visuel" contype="0" conaffinity="0" group="0" '
               f'density="0" rgba="{r[0]:.2f} {r[1]:.2f} {r[2]:.2f} 1"/>']
    for k in range(len(md["tranches"])):
        lignes.append(f'      <geom name="{nom}_c{k}" type="mesh" mesh="{nom}_c{k}" group="3" density="1" '
                      f'rgba="1 0.5 0 0.4"/>')
    lignes += ["    </body>", "  </worldbody>", "</mujoco>", ""]
    return "\n".join(lignes)


def objet_mujoco(chemin, P, C, vues_T=None):
    """Écrit l'objet MuJoCo détaillé et renvoie les volumes (cm³) : enveloppe convexe d'un seul bloc,
    tranches convexes (ce que voit la physique), voxels pleins."""
    rng = np.random.default_rng(0)
    Ps = P[rng.choice(len(P), 1500, replace=False)] if len(P) > 1500 else P
    xml_env = ('<mujoco><asset><mesh name="m" vertex="' + " ".join(f"{x:.4f}" for x in (Ps - Ps.mean(0)).ravel())
               + '"/></asset><worldbody><body name="b"><geom type="mesh" mesh="m" density="1"/></body></worldbody></mujoco>')
    vols = {}
    try:
        m = mujoco.MjModel.from_xml_string(xml_env)
        vols["enveloppe_1_bloc"] = round(float(m.body_mass[m.body("b").id]) * 1e6, 1)
    except Exception as ex:                                  # noqa: BLE001
        print(f"[attention] enveloppe convexe impossible : {ex}")
    md = modele_detaille(P, C, vues_T=vues_T)
    if md is None:
        return vols
    xml = xml_objet(md)
    with open(chemin, "w") as f:
        f.write(xml)
    try:
        m = mujoco.MjModel.from_xml_string(xml)
        vols["tranches_convexes"] = round(float(m.body_mass[m.body("objet_scan").id]) * 1e6, 1)
        vols["faces_visuel"] = int(len(md["faces"]))
        vols["tranches"] = len(md["tranches"])
    except Exception as ex:                                  # noqa: BLE001
        print(f"[attention] objet MuJoCo non compilable : {ex}")
    vols["voxels"] = md["volume_voxels_cm3"]
    vols["methode"] = md["methode"]
    return vols


def projections(P, C, mes, taille=420):
    """Trois vues du nuage de l'objet : dessus, face, côté (axes de la boîte), fond blanc."""
    n = od.normale_table()
    h = (P[:, 2] - red_z(P[:, 0], P[:, 1])) * n[2]
    a = np.radians(mes["lacet_deg"])
    ax, ay = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array(mes["centre_xy"])
    pu, pv = (P[:, :2] - c) @ ax, (P[:, :2] - c) @ ay
    etendue = max(np.ptp(pu), np.ptp(pv), np.ptp(h), 0.05) * 1.15
    ech = taille / etendue
    panneaux = []
    for nom, X, Y in (("dessus", pu, pv), ("face (long. / haut.)", pu, h), ("cote (larg. / haut.)", pv, h)):
        img = np.full((taille, taille, 3), 255, np.uint8)
        xs = (taille / 2 + (X - (X.max() + X.min()) / 2) * ech).astype(int)
        ys = (taille / 2 - (Y - (Y.max() + Y.min()) / 2) * ech).astype(int)
        ordre = np.argsort(-h if nom == "dessus" else (pv if "face" in nom else -pu))
        ordre = ordre[::-1]
        for i in ordre:
            if 0 <= xs[i] < taille and 0 <= ys[i] < taille:
                col = tuple(int(255 * x) for x in C[i, ::-1])
                cv2.circle(img, (xs[i], ys[i]), 2, col, -1)
        cv2.putText(img, nom, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        barre = int(0.05 * ech)
        cv2.line(img, (10, taille - 15), (10 + barre, taille - 15), (0, 0, 0), 3)
        cv2.putText(img, "5 cm", (14 + barre, taille - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.rectangle(img, (0, 0), (taille - 1, taille - 1), (180, 180, 180), 1)
        panneaux.append(img)
    return np.hstack(panneaux)


def figure(vues, mes0, mes, P_obj, C_obj, P0, C0, titre):
    vignettes = []
    for k, v in enumerate(vues):
        im = cv2.resize(v["couleur"], (315, 177))
        cv2.putText(im, f"vue {k}" + (" (dessus)" if k == 0 else ""), (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2)
        vignettes.append(im)
    while len(vignettes) % 4:
        vignettes.append(np.zeros_like(vignettes[0]))
    lignes = [np.hstack(vignettes[i:i + 4]) for i in range(0, len(vignettes), 4)]
    haut = np.vstack(lignes)
    p0 = projections(P0, C0, mes0) if mes0 else np.full((420, 1260, 3), 255, np.uint8)
    p1 = projections(P_obj, C_obj, mes)
    def bandeau(txt, w):
        b = np.full((34, w, 3), 255, np.uint8)
        cv2.putText(b, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 160), 2)
        return b
    t0 = (f"VUE DE DESSUS SEULE : {mes0['dims_cm'] if mes0 else '-'} cm (L x l x h), tour de l'objet vu "
          f"{mes0['tour_vu_pct'] if mes0 else 0} %")
    t1 = f"FUSION DES {len(vues)} VUES : {mes['dims_cm']} cm (L x l x h), tour de l'objet vu {mes['tour_vu_pct']} %"
    bas = np.vstack([bandeau(t0, p0.shape[1]), p0, bandeau(t1, p1.shape[1]), p1])
    w = max(haut.shape[1], bas.shape[1])

    def pad(a):
        return np.pad(a, ((0, 0), (0, w - a.shape[1]), (0, 0)), constant_values=255)
    entete = np.full((40, w, 3), 255, np.uint8)
    cv2.putText(entete, titre, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([entete, pad(haut), pad(bas)])


# =============================================================================== acquisition
def capture_reelle(ip):
    from detection_planche import capturer_d435
    prof_m, couleur, K, T_base_EE = capturer_d435(ip)
    return {"prof_m": prof_m, "couleur": couleur, "K": K, "T_base_EE": T_base_EE}


def bouger_reel(ip, q_cible, vitesse, nom, auto):
    from lien_robot import etat, executer
    if not auto:
        r = input(f"  Entrée = {nom} (main sur l'arrêt d'urgence), q = arrêter : ").strip().lower()
        if r == "q":
            return False
    q0 = etat(ip)["q"]
    traj = {"q_depart": [float(x) for x in q0], "vitesse": float(vitesse),
            "etapes": [{"type": "q", "nom": nom, "q": [round(float(x), 5) for x in q_cible]}],
            "info": {"bilan_sim": "scan multi-vues : trajet vérifié dans le jumeau"}}
    res = executer(ip, traj)
    if not res.get("ok"):
        print(f"[ERREUR] mouvement refusé ou interrompu : {' | '.join(res.get('log', [])[-2:])}")
        print("    Robot en lumière BLEUE (prêt) ? (après un guidage à la main, il faut le remettre en mode prêt)")
        return False
    q1 = np.array(etat(ip)["q"])
    if np.abs(q1 - q_cible).max() > 0.01:
        print(f"[attention] pose atteinte à {np.abs(q1 - q_cible).max():.3f} rad de la consigne")
    time.sleep(0.5)                                   # laisser le bras se stabiliser avant la photo
    return True


# =============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="IP de l'Ubuntu (vrai robot)")
    ap.add_argument("--sim", action="store_true", help="tout en simulation (objet spray virtuel)")
    ap.add_argument("--rejouer", help="dossier d'un scan déjà fait : refaire seulement la fusion")
    ap.add_argument("--objet", type=int, help="numéro de l'objet à scanner (liste de la vue de dessus)")
    ap.add_argument("--vues", type=int, default=6)
    ap.add_argument("--rayon", type=float, default=0.45, help="distance caméra - centre de l'objet (m)")
    ap.add_argument("--vitesse", type=float, default=0.1)
    ap.add_argument("--sans-viewer", action="store_true")
    ap.add_argument("--auto", action="store_true", help="pas d'Entrée entre les vues (vrai robot)")
    ap.add_argument("--icp", action="store_true", help="recaler chaque vue sur les précédentes par ICP (à comparer)")
    ap.add_argument("--sans-sculpture", action="store_true")
    ap.add_argument("--spray-xy", type=float, nargs=2, default=[0.58, 0.10], help="--sim : position du spray")
    args = ap.parse_args()
    if not (args.ip or args.sim or args.rejouer):
        raise SystemExit("[ERREUR] --sim, --ip <IP Ubuntu> ou --rejouer <dossier>")

    # ------------------------------------------------------------ rejouer un scan enregistré
    if args.rejouer:
        dos = args.rejouer
        with open(os.path.join(dos, "acquisition.json"), encoding="utf-8") as f:
            ancien = json.load(f)
        vues = []
        n_vues = len([f for f in os.listdir(dos) if f.startswith("vue_") and f.endswith(".npz")])
        for k in range(n_vues):
            z = np.load(os.path.join(dos, f"vue_{k:02d}.npz"))
            v = {n: z[n] for n in z.files}
            vues.append(v)
        objet = ancien["objet_vue_dessus"]
        T_ec = np.array(ancien["T_EE_cam"])
        sim = ancien.get("mode") == "sim"
        return finir(dos, vues, objet, T_ec, args, sim, ancien.get("verite"), ancien.get("plan", {}))

    ctx = monde(args)
    vue0, T_bc0, objets, carte = vue_dessus(ctx)
    if args.objet:
        num = args.objet
    elif args.sim:
        num = min(objets, key=lambda o: np.linalg.norm(np.array(o["centre_xyz"][:2]) - args.spray_xy))["id"]
    else:
        num = int(input("   Numéro de l'objet à scanner : "))
    objet = next(o for o in objets if o["id"] == num)
    scanner(ctx, objet, objets, vue0, T_bc0, carte, args)


def monde(args):
    """Le « monde » : vrai robot (--ip) ou simulation (--sim). Renvoie un contexte avec la fonction
    photo(q), la main-oeil et la pose actuelle du bras (amené en pose perchée si besoin)."""
    ctx = {"sim": bool(args.sim), "ip": args.ip}
    if args.sim:
        jv = Jumeau(sim_objet_xy=getattr(args, "spray_xy", (0.58, 0.10)), sim_mug_xy=(0.46, -0.17))
        T_ec = T_inv(jv.T_tcp(OBS_Q)) @ jv.T_cam_sim(OBS_Q)
        rng = np.random.default_rng(1)

        def photo(q):
            coul, prof, K = jv.rendre(q, rng=rng)
            return {"prof_m": prof, "couleur": coul, "K": K, "T_base_EE": jv.T_tcp(q), "q": q,
                    "T_bc_vrai": jv.T_cam_sim(q)}
        ctx.update(jv=jv, T_ec=T_ec, src_T="modèle MuJoCo (sim)", photo=photo, q_act=OBS_Q.copy(),
                   verite={"spray": jv.info_sim, "mug": jv.info_mug})
        return ctx
    from lien_robot import etat
    T_ec, src_T = T_EE_cam_reel()
    q_act = np.array(etat(args.ip)["q"])
    if np.abs(q_act - OBS_Q).max() > 0.05:
        j0 = Jumeau()
        ok, c = j0.segment_libre(q_act, OBS_Q)
        print(f"Le bras n'est pas en pose perchée (écart {np.abs(q_act - OBS_Q).max():.2f} rad).")
        if not ok:
            raise SystemExit(f"[ERREUR] trajet direct vers la pose perchée en contact ({', '.join(c[:2])}) : "
                             "y aller avec la touche O du jumeau")
        print("  Trajet direct vérifié dans le jumeau (tables seulement : les objets ne sont pas encore vus,"
              " regarder le bras).")
        if not bouger_reel(args.ip, OBS_Q, args.vitesse, "aller en pose perchée", False):
            raise SystemExit("arrêt")
        q_act = OBS_Q.copy()

    def photo(q):
        print("  photo D435 (ne pas toucher le bras)...")
        v = capture_reelle(args.ip)
        v["q"] = q
        return v
    ctx.update(T_ec=T_ec, src_T=src_T, photo=photo, q_act=q_act, verite=None)
    return ctx


def vue_dessus(ctx):
    """Photo depuis la pose actuelle (perchée) + recalage + détection de tous les objets."""
    print(f"Main-oeil : {ctx['src_T']}")
    print("\n1) Vue de dessus depuis la pose perchée")
    vue0 = ctx["photo"](ctx["q_act"])
    import recalage_d435 as rc
    T_bc0, info_rc = rc.recaler(vue0["prof_m"], vue0["couleur"], vue0["K"], vue0["T_base_EE"] @ ctx["T_ec"])
    print(f"   recalage tag + table : {info_rc}")
    objets, carte, info = od.detecter_objets(vue0["prof_m"], vue0["couleur"], vue0["K"], T_bc0)
    if not objets:
        raise SystemExit("[ERREUR] aucun objet vu sur la table depuis la pose perchée")
    for o in objets:
        L, l, h = (100 * x for x in o["dims_m"])
        print(f"   {o['id']}: {o['forme']:8s} {L:5.1f} x {l:5.1f} x {h:5.1f} cm  centre ({o['centre_xyz'][0]:.3f} ; "
              f"{o['centre_xyz'][1]:.3f})  [{o['nature_probable']}]" + ("  coupé par le bord" if o["coupe_par_le_bord"] else ""))
    return vue0, T_bc0, objets, carte


def scanner(ctx, objet, objets, vue0, T_bc0, carte, args):
    """Tour de l'objet (planification dans le jumeau, photos), fusion, modèle détaillé. Renvoie le
    dossier du scan. Le bras revient en pose perchée à la fin."""
    sim, T_ec, q_act = ctx["sim"], ctx["T_ec"], ctx["q_act"]
    dos = os.path.join(DOSSIER, time.strftime("%Y-%m-%d_%H-%M-%S") + ("_sim" if sim else ""))
    os.makedirs(dos, exist_ok=True)
    cv2.imwrite(os.path.join(dos, "vue_dessus_objets.png"),
                np.hstack([od.annoter(vue0["couleur"], objets, vue0["K"], T_bc0),
                           od.vue_dessus(carte, objets, vue0["couleur"].shape[0])]))
    print(f"   -> objet {objet['id']} : {objet['dims_m']} m")
    print("\n2) Points de vue (IK de la caméra + collisions dans le jumeau)...")
    t0 = time.time()
    j = Jumeau(objets=objets)
    vues_plan = points_de_vue(j, objet, T_ec, args.vues, args.rayon)
    mouvements, vues_plan = planifier_tour(j, vues_plan, q_act)
    print(f"   {len(vues_plan)} vue(s) en {time.time() - t0:.1f} s :")
    for k, v in enumerate(vues_plan, 1):
        print(f"   vue {k} : azimut {v['az']:3.0f}°, élévation {v['el']:2.0f}°, caméra à {v['rayon']:.2f} m du centre")
    if not vues_plan:
        print("[ERREUR] aucun point de vue atteignable sans contact (objet trop loin ? essayer --rayon 0.40)")
        return None
    plan = {"vues": [{"az": v["az"], "el": v["el"], "rayon": v["rayon"], "q": [round(float(x), 5) for x in v["q"]]}
                     for v in vues_plan]}
    if not args.sans_viewer:
        montrer_tour(j, mouvements, q_act)
    print("\n3) Tour de l'objet")
    vues = [vue0]
    for nom, chemin in mouvements:
        for q in chemin:
            if sim:
                pass
            elif not bouger_reel(ctx["ip"], q, args.vitesse, nom if q is chemin[-1] else f"{nom} (détour)", args.auto):
                print("Arrêt : fusion avec les vues déjà prises.")
                chemin = None
                break
        if chemin is None:
            break
        if nom.startswith("vue"):
            vues.append(ctx["photo"](chemin[-1]))
            print(f"   {nom} : photo prise")
    for k, v in enumerate(vues):
        np.savez_compressed(os.path.join(dos, f"vue_{k:02d}.npz"), **v)
    verite = ctx.get("verite")
    with open(os.path.join(dos, "acquisition.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": "sim" if sim else "reel", "T_EE_cam": np.round(T_ec, 6).tolist(),
                   "source_main_oeil": ctx["src_T"], "objet_vue_dessus": objet, "objets_vue_dessus": objets,
                   "plan": plan, "verite": verite}, f, indent=1, ensure_ascii=False, default=float)
    finir(dos, vues, objet, T_ec, args, sim, verite, plan)
    return dos


def finir(dos, vues, objet, T_ec, args, sim, verite, plan):
    print("\n4) Fusion")
    t0 = time.time()
    # vue de dessus seule (même chaîne de traitement, une seule vue)
    P0, C0, _, _, _, info0 = fusionner(vues[:1], objet, T_ec, icp_on=False, sculpture=False, sim=sim)
    mes0 = mesures_objet(P0, objet)
    P, C, Pall, Call, bilan, info_s = fusionner(vues, objet, T_ec, args.icp, not args.sans_sculpture, sim)
    vues_T, vues_T0 = info_s.pop("vues_T"), info0.pop("vues_T")
    mes = mesures_objet(P, objet)
    print(f"   fusion en {time.time() - t0:.1f} s ; voxels {info_s}")
    for b in bilan:
        print(f"   vue {b['vue']} : " + ", ".join(f"{k} {v}" for k, v in b.items() if k != "vue"))
    if mes is None:
        raise SystemExit("[ERREUR] objet introuvable après fusion")
    vol = objet_mujoco(os.path.join(dos, "objet_mujoco.xml"), P, C, vues_T)
    vol0 = objet_mujoco(os.path.join(dos, "objet_mujoco_vue_dessus.xml"), P0, C0, vues_T0) if mes0 else {}
    ecrire_ply(os.path.join(dos, "nuage_fusion.ply"), P, C)
    ecrire_ply(os.path.join(dos, "nuage_scene.ply"), Pall, Call)
    print("\n   RÉSULTAT                 vue de dessus seule      fusion")
    print(f"   dimensions (cm)          {str(mes0['dims_cm'] if mes0 else '-'):24s} {mes['dims_cm']}")
    print(f"   tour de l'objet vu       {(mes0['tour_vu_pct'] if mes0 else 0):3d} %                    {mes['tour_vu_pct']} %")
    print(f"   volume, 1 enveloppe      {str(vol0.get('enveloppe_1_bloc')) + ' cm3':24s} {vol.get('enveloppe_1_bloc')} cm3")
    print(f"   volume, tranches convexes{str(vol0.get('tranches_convexes')) + ' cm3':24s} {vol.get('tranches_convexes')} cm3 "
          f"({vol.get('tranches')} tranches, collisions)")
    print(f"   volume, voxels pleins    {str(vol0.get('voxels')) + ' cm3':24s} {vol.get('voxels')} cm3 "
          f"({vol.get('methode')}, maillage visuel {vol.get('faces_visuel')} faces)")
    if verite:
        v = verite if "hauteur" in verite else min(
            (x for x in verite.values() if x),
            key=lambda x: np.linalg.norm(np.array(x["xy"]) - np.array(objet["centre_xyz"][:2])))
        print(f"   vérité (sim) : {v.get('nom', '')} hauteur {v['hauteur'] * 100:.1f} cm, corps Ø {v['diametre_corps'] * 100:.1f} cm"
              + (f", volume ~{v['volume_cm3_approx']} cm3" if "volume_cm3_approx" in v else ""))
    print("   profil (hauteur cm : longueur x largeur cm, fusion) :")
    for z, a, b, npt in mes["profil_cm"]:
        print(f"     {z:5.1f} : " + (f"{a:5.1f} x {b:5.1f}" if a is not None else "   (pas vu)") + f"   ({npt} pts)")
    titre = (f"Scan multi-vues D435 ({'simulation' if sim else 'reel'}) - objet {objet['id']} - "
             f"{len(vues)} vues - {time.strftime('%d/%m/%Y %H:%M')}")
    img = figure(vues, mes0, mes, P, C, P0, C0, titre)
    cv2.imwrite(os.path.join(dos, "scan.png"), img)
    fig_dir = os.path.join(RACINE, "rapport", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    shutil.copy(os.path.join(dos, "scan.png"),
                os.path.join(fig_dir, time.strftime("%Y-%m-%d_") + ("scan_sim.png" if sim else "scan_reel.png")))
    sortie = {"mode": "sim" if sim else "reel", "date": time.strftime("%Y-%m-%d %H:%M:%S"),
              "T_EE_cam": np.round(T_ec, 6).tolist(), "objet_vue_dessus": objet, "plan": plan,
              "vues": bilan, "voxels": info_s, "mesures_vue_dessus": mes0, "mesures_fusion": mes,
              "volumes_cm3": {"vue_dessus": vol0, "fusion": vol}, "verite": verite,
              "options": {"icp": args.icp, "sculpture": not args.sans_sculpture}}
    with open(os.path.join(dos, "scan.json"), "w", encoding="utf-8") as f:
        json.dump(sortie, f, indent=1, ensure_ascii=False, default=float)
    print(f"\n-> {dos} (scan.png, scan.json, nuage_fusion.ply, objet_mujoco.xml, vue_XX.npz)")
    if not args.sans_viewer:
        cv2.imshow("Scan (une touche pour fermer)", cv2.resize(img, None, fx=0.6, fy=0.6))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
