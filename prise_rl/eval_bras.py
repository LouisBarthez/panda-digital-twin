"""La prise choisie est-elle faisable par le BRAS ENTIER ? (IK, butées, collisions, puis physique complète)

Départ en pose perchée. On prend les décisions dans l'ordre de la politique et on garde la première que le
Panda peut exécuter (descente et remontée verticales, objet et table évités), en tournant le moins possible
le poignet entre décisions presque équivalentes. L'objet est ensuite reposé 10 cm plus loin.
    python prise_rl/eval_bras.py --n 100 [--inedit]
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for d in (("common",), ("avec_obstacle", "common"), ("jumeau",)):
    sys.path.insert(0, os.path.join(HERE, "..", *d))
from env_prise import APPUI_MAX, LACHER, NORMALE, V_PINCE, Scene, ouverture, red_z, z_prise  # noqa: E402
from planif_expert import CORPS_ROBOT, HOME_Q, TCP_OFFSET, _duree, _profil  # noqa: E402
from politique_prise import ANGLES, PolitiquePrise  # noqa: E402
from trajectoire import DT as DT_TRAJ, spline  # noqa: E402
from twin_scene import build_twin_spec  # noqa: E402

OBS_Q = np.array([-0.107, 0.013, 0.007, -0.868, -0.012, 0.918, 0.72])
TOLERANCE_Q = 0.05          # valeur que l'on accepte de perdre pour tourner moins le poignet


class BrasObjet:
    def __init__(self, scene):
        """Même objet, même pose que `scene` (env_prise.Scene), avec le Panda complet du jumeau."""
        s = build_twin_spec()
        for n in CORPS_ROBOT:
            s.body(n).gravcomp = 1.0
        s.option.cone, s.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
        s.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[.004, 0, 0])
        g = s.geom("d435_boitier")
        g.contype = g.conaffinity = 1
        a = s.actuator("actuator8")                           # ~20 N par doigt comme sur le vrai robot
        a.gainprm[0], a.biasprm[0] = 24 / 255, -20
        o = s.worldbody.add_body(name="objet")
        o.add_freejoint()
        m0 = scene.m
        self.n_corps = scene.n_corps
        for k, v in enumerate(scene.maillage or []):             # objet scanné : mêmes pièces convexes
            s.add_mesh(name=f"mo{k}", uservert=np.asarray(v, float).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
            o.add_geom(name=f"o{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"mo{k}", friction=m0.geom_friction[scene.geoms_o[0]],
                       mass=m0.body_mass[scene.o] / len(scene.maillage), condim=4)
        for k, gi in enumerate(scene.geoms_o if scene.maillage is None else []):
            o.add_geom(name=f"o{k}", type=mujoco.mjtGeom(int(m0.geom_type[gi])), size=m0.geom_size[gi], pos=m0.geom_pos[gi],
                       quat=m0.geom_quat[gi], friction=m0.geom_friction[gi], mass=m0.body_mass[scene.o] / len(scene.geoms_o), condim=4)
        self._preparer(s, scene.q0[scene.qo:scene.qo + 7].copy())

    def _preparer(self, s, pose0):
        self.m = m = s.compile()
        self.d = d = mujoco.MjData(m)
        self.ik_d = mujoco.MjData(m)
        J = [m.joint(f"joint{i}") for i in range(1, 8)]
        self.qa, self.da = np.array([j.qposadr[0] for j in J]), np.array([j.dofadr[0] for j in J])
        self.lo, self.hi = np.array([j.range for j in J]).T + np.array([[.05], [-.05]])
        self.f = [m.joint(n).qposadr[0] for n in ("finger_joint1", "finger_joint2")]
        self.tcp, self.o = m.site("tcp").id, m.body("objet").id
        self.qo = m.jnt_qposadr[m.body_jntadr[self.o]]
        self.robot = {m.body(n).id for n in CORPS_ROBOT}
        self.doigts = {m.body(n).id for n in ("left_finger", "right_finger")}
        for n in ("cube",):                                    # le cube du jumeau est rangé
            q = m.jnt_qposadr[m.body_jntadr[m.body(n).id]]
            d.qpos[q:q + 7] = [.9, -.9, 1.5, 1, 0, 0, 0]
            m.body_gravcomp[m.body(n).id] = 1
        self.pose0, self.ouv, self.porte = pose0, .04, None
        d.qpos[self.qo:self.qo + 7] = self.pose0
        d.qpos[self.qa] = HOME_Q
        mujoco.mj_kinematics(m, d)
        self.R_bas = d.site_xmat[self.tcp].reshape(3, 3).copy()
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def R(self, angle):
        """Pince verticale dont les doigts s'écartent selon y tourné de `angle` (convention d'env_prise)."""
        phi = np.arctan2(self.R_bas[1, 1], self.R_bas[0, 1]) + np.pi / 2     # lacet des doigts à home
        a = angle - phi
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ self.R_bas

    def ik(self, p, R, q, q_ref=None):
        m, d = self.m, self.ik_d
        d.qpos[:] = self.d.qpos
        q, q_ref = np.array(q, float), HOME_Q if q_ref is None else q_ref
        for _ in range(200):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rc = d.site_xmat[self.tcp].reshape(3, 3)
            ep, er = p - d.site_xpos[self.tcp], .5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 2e-3 and np.trace(Rc.T @ R) > 2.9:
                return q
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.tcp)
            J = np.vstack([self.jp[:, self.da], self.jr[:, self.da]])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            r = .05 * (q_ref - q)
            r[6] = 0
            dq = Jp @ np.r_[ep, er] + (np.eye(7) - Jp @ J) @ r
            q = np.clip(q + dq * min(1, .2 / max(np.abs(dq).max(), 1e-9)), self.lo, self.hi)
        return None

    def libre(self, q, doigts_ok):
        """Bras hors de la table et de l'objet (doigts autorisés à frôler l'objet si doigts_ok).
        Si self.porte = (position, rotation) de l'objet dans la pince, l'objet suit la main et ne doit rien toucher non plus."""
        m, d = self.m, self.ik_d
        d.qpos[:] = self.d.qpos
        d.qpos[self.qo:self.qo + 7] = self.pose0
        d.qpos[self.qa], d.qpos[self.f] = q, self.ouv
        mujoco.mj_kinematics(m, d)
        if self.porte is not None:
            d.qpos[self.qo:self.qo + 7] = self.pose_portee(d)
            mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r = [x in self.robot for x in b]
            if self.porte is not None and self.o in b:
                if any(r) or doigts_ok or c.dist >= 0:       # objet tenu : contact normal avec la pince
                    continue
                return False
            if r[0] != r[1] and c.dist < 0:
                moi, autre = (b[0], b[1]) if r[0] else (b[1], b[0])
                if not (doigts_ok and moi in self.doigts and autre == self.o):
                    return False
        return True

    def pose_portee(self, d):
        R = d.site_xmat[self.tcp].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ self.porte[1]).ravel())
        return np.r_[d.site_xpos[self.tcp] + R @ self.porte[0], quat]

    def segment(self, a, b, doigts_ok):
        n = max(1, int(np.ceil(np.abs(b - a).max() / .03)))
        return all(self.libre(a + (b - a) * k / n, doigts_ok) for k in range(1, n + 1))

    def consigne(self, demi):
        """Consigne (0-255) de l'actionneur de la pince pour une demi-ouverture en m."""
        a = self.m.actuator("actuator8")
        return float(np.clip(-(a.biasprm[0] + a.biasprm[1] * demi) / a.gainprm[0], 0, 255))

    def plan(self, xy, angle, z, q0=OBS_Q, ouv=.04, xy2=None):
        """Approche -> descente -> montée -> déplacement (10 cm, ou vers xy2) -> dépose. None si impossible."""
        self.ouv = ouv
        R = self.R(angle)
        haut = z + .12
        q1 = self.ik(np.r_[xy, haut], R, q0)
        if q1 is None or not self.segment(q0, q1, False):
            return None
        q2 = self.ik(np.r_[xy, z], R, q1, q1)
        if q2 is None or not self.segment(q1, q2, True):
            return None
        dy = .10 if xy[1] < 0 else -.10
        xy2 = xy + [0, dy] if xy2 is None else np.asarray(xy2, float)
        q3 = self.ik(np.r_[xy2, haut], R, q1, q1)
        if q3 is None:
            return None
        # poignet libre pendant le déplacement : l'objet tourne avec le bras (cf. jumeau/planif_planche.py)
        q3[6] = q1[6]
        q4 = self.ik(np.r_[xy2, z + red_z(*xy2) - red_z(*xy) + .003], self._R_de(q3), q3, q3)
        if q4 is None:
            return None
        return {"q": [q1, q2, q3, q4], "poignet": float(np.degrees(abs(q1[6] - q0[6]))), "xy2": xy2, "ouv": ouv}

    def _R_de(self, q):
        self.ik_d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, self.ik_d)
        return self.ik_d.site_xmat[self.tcp].reshape(3, 3).copy()

    def _appui(self):
        """Force de contact totale entre le robot et l'objet (N)."""
        f, tot = np.zeros(6), 0.0
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            b = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if self.o in b and (b[0] in self.robot or b[1] in self.robot):
                mujoco.mj_contactForce(self.m, self.d, k, f)
                tot += abs(f[0])
        return tot

    def executer(self, pl, q0=OBS_Q, image=None):
        m, d = self.m, self.d
        q1, q2, q3, q4 = pl["q"]
        d.qvel[:] = 0
        d.qpos[self.qa], d.qpos[self.f], d.qpos[self.qo:self.qo + 7] = q0, pl["ouv"], self.pose0
        d.ctrl[:7], d.ctrl[7] = q0, self.consigne(pl["ouv"])
        av = -m.actuator_biasprm[:7, 2] / m.actuator_gainprm[:7, 0]

        def bouger(a, b, vit=1.0):
            T = _duree(b - a) / vit
            n = int(T / .01)
            prec = a
            for k in range(1, n + 1):
                c = a + _profil(k / n) * (b - a)
                d.ctrl[:7] = np.clip(c + av * (c - prec) / .01, m.actuator_ctrlrange[:7, 0], m.actuator_ctrlrange[:7, 1])
                prec = c
                mujoco.mj_step(m, d, nstep=5)
                if image:
                    image()
            attendre(.15)

        def jouer(P):
            """Trajectoire continue (common/trajectoire.py), la même que celle envoyée au robot, à la même vitesse
            (jouée 3 fois plus vite, l'objet glisse dans les doigts : 15/20 au lieu de 20/20)."""
            prec, haut = P[0], d.xpos[self.o][2]
            for t in np.arange(.01, (len(P) - 1) * DT_TRAJ + .01, .01):
                c = spline(P, t)
                d.ctrl[:7] = np.clip(c + av * (c - prec) / .01, m.actuator_ctrlrange[:7, 0], m.actuator_ctrlrange[:7, 1])
                prec = c
                mujoco.mj_step(m, d, nstep=5)
                haut = max(haut, d.xpos[self.o][2])
                if image:
                    image()
            attendre(.15)
            return haut

        def attendre(t):
            for _ in range(int(t / .01)):
                mujoco.mj_step(m, d, nstep=5)
                if image:
                    image()
        attendre(.2)
        z0 = d.xpos[self.o][2]
        T = pl.get("traj")                                     # 3 trajectoires continues, ou point par point
        if T:
            jouer(T[0])
        else:
            bouger(q0, q1)
            bouger(q1, q2, .8)
        appui = self._appui()
        if appui > APPUI_MAX:                                  # le vrai Panda s'arrêterait (seuil 20 N)
            return 0.0, f"appuie en descendant ({appui:.0f} N)"
        # fermeture à vitesse limitée (comme grasp), puis serrage ; avant le 23/12 la pince claquait et poussait l'objet
        n = max(1, int(pl["ouv"] / V_PINCE / .01))
        for k in range(1, n + 1):
            d.ctrl[7] = self.consigne(pl["ouv"] * (1 - k / n))
            attendre(.01)
        for c in np.linspace(d.ctrl[7], 0, 15):
            d.ctrl[7] = c
            attendre(.01)
        attendre(.3)
        rel0 = self._rel()
        if T:
            if jouer(T[1]) - z0 < .07:
                return 0.0, "pas tenu"
            if np.linalg.norm(self._rel()[0] - rel0[0]) > .05:
                return 0.0, "lâché en route"
        else:
            bouger(q2, q1)
            if d.xpos[self.o][2] - z0 < .07:
                return 0.0, "pas tenu"
            bouger(q1, q3)
            if d.xpos[self.o][2] - z0 < .05:
                return 0.0, "lâché en route"
            bouger(q3, q4, .8)
        glisse = np.linalg.norm(self._rel()[0] - rel0[0])
        pos = d.xpos[self.o][:2].copy()
        # lâcher en douceur : 10 mm de plus par doigt, pas toute l'ouverture (elle poussait l'objet)
        self.largeur = float(d.qpos[self.f].sum())
        c0, c1 = self.consigne(self.largeur / 2), self.consigne(min(.04, self.largeur / 2 + LACHER))
        for k in range(1, 13):
            d.ctrl[7] = c0 + (c1 - c0) * k / 12
            attendre(.01)
        attendre(.3)
        jouer(T[2]) if T else bouger(q4, q3)
        attendre(.3)
        incl = np.degrees(np.arccos(np.clip(d.xmat[self.o].reshape(3, 3) @ self.n_corps @ NORMALE, -1, 1)))
        err = np.linalg.norm(d.xpos[self.o][:2] - pos) + glisse
        if incl < 10 and err < .02:
            return 1.0, f"reposé debout ({err * 1000:.0f} mm)"
        return .4, f"tenu, mal reposé (penché {incl:.0f}°, {err * 1000:.0f} mm)"

    def _rel(self):
        R = self.d.site_xmat[self.tcp].reshape(3, 3)
        return R.T @ (self.d.xpos[self.o] - self.d.site_xpos[self.tcp]), R


def choisir(pol, scene, bras, n=60, moins_tourne=True, xy2=None):
    """Meilleure décision faisable ; à valeur presque égale (TOLERANCE_Q), celle qui tourne le moins le poignet."""
    L = pol.classer(scene.carte, n)
    bon = []
    for i, j, a, p, q in L:
        if bon and (q < bon[0][0] - TOLERANCE_Q or not moins_tourne):
            break
        xy, z = z_prise(scene.carte, scene.centre, i, j, p)
        pl = bras.plan(xy, ANGLES[a], z, ouv=ouverture(p), xy2=xy2)
        if pl is not None:
            bon.append((q, pl))
    if not bon:
        return None
    return min(bon, key=lambda t: t[1]["poignet"])[1] if moins_tourne else bon[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--inedit", action="store_true")
    ap.add_argument("--reels", action="store_true", help="vrais objets scannés de test")
    ap.add_argument("--modele", default="prise_rl.pt")
    ap.add_argument("--sortie")
    a = ap.parse_args()
    pol, R = PolitiquePrise(a.modele), []
    mode = "reels" if a.reels else a.inedit
    for g in range(a.n):
        rng = np.random.default_rng(2 * 10 ** 8 + g)
        while True:
            s = Scene(rng, inedit=mode)
            if s.stable and s.centre is not None and (s.carte[0] > .012).sum() >= 6:
                break
        r = {"famille": s.famille}
        for nom, mt in (("premier", False), ("moins_tourne", True)):
            b = BrasObjet(s)
            pl = choisir(pol, s, b, moins_tourne=mt)
            res = (0.0, "aucune prise faisable") if pl is None else b.executer(pl)
            r[nom] = [float(res[0]), res[1], None if pl is None else pl["poignet"]]
        R.append(r)
        if g % 20 == 19:
            print(g + 1, {k: f"{np.mean([x[k][0] >= 1 for x in R]):.2f}" for k in ("premier", "moins_tourne")}, flush=True)
    json.dump(R, open(a.sortie or os.path.join(HERE, f"resultats_bras{'_reels' if a.reels else '_inedit' if a.inedit else ''}.json"), "w"), ensure_ascii=False, indent=0)
    for k in ("premier", "moins_tourne"):
        w = [x[k][2] for x in R if x[k][2] is not None]
        print(f"{k:13s} reposé debout {100 * np.mean([x[k][0] >= 1 for x in R]):.0f} %, tenu {100 * np.mean([x[k][0] > 0 for x in R]):.0f} %, "
              f"infaisable {sum(x[k][2] is None for x in R)}, poignet médian {np.median(w):.0f}° (max {max(w):.0f}°)")


if __name__ == "__main__":
    main()
