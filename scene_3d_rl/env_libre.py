"""PARTIE 2 — Enveloppe Python de env_libre.c : approche du cube et transport, bras libre (35 mouvements).

La politique reçoit la carte des hauteurs de la table (28 x 36 cases de 2,5 cm, zones jamais vues), la pose de la
pince, la posture du bras et la posture à atteindre. Elle choisit un mouvement parmi 35 :
    0-25 déplacer la pince de 6 cm | 26-27 la tourner de 20° | 28-31 l'incliner de 14° | 32-33 bouger le coude
    34 aller tout droit vers la posture finale (fini si tout le segment est libre, sinon avancer de 0,3 rad)
Un mouvement qui toucherait est refusé et masqué (interdit) jusqu'au prochain déplacement.
"""
import ctypes
import glob
import os
import subprocess
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "avec_obstacle", "common"))
from twin_env import Indices, construire_spec  # noqa: E402
from twin_scene import HOME_Q  # noqa: E402

NX, NY, NVEC, NACT, NOB = 28, 36, 35, 35, 3
OBS_Q = np.array([-0.107, 0.013, 0.007, -0.868, -0.012, 0.918, 0.72])   # pose perchée (jumeau/planif_planche.py)
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731


def _compiler():
    """Module C compilé au besoin. Linux : gcc. Windows : _env_libre_<version de mujoco>.dll, fournie pour
    3.17.0 ; pour une autre version, elle est recompilée si zig est là (python -m pip install ziglang)."""
    d = os.path.dirname(mujoco.__file__)
    src = os.path.join(HERE, "env_libre.c")
    if sys.platform == "win32":
        so = os.path.join(HERE, f"_env_libre_{mujoco.__version__}.dll")      # la structure mjModel change selon la version
        if not os.path.exists(so):
            cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-O3", "-mcpu=x86_64_v3", "-shared",
                   "-I", os.path.join(d, "include"), src, os.path.join(d, "mujoco.dll"), "-o", so]
            if subprocess.run(cmd, cwd=HERE).returncode:
                raise RuntimeError(f"module RL absent pour mujoco {mujoco.__version__} : python -m pip install ziglang, puis relancer")
        os.add_dll_directory(d)
        return ctypes.CDLL(so)
    so = os.path.join(HERE, f"_env_libre_{mujoco.__version__}.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        lib = sorted(glob.glob(os.path.join(d, "libmujoco.so*")))[0]
        subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-I", os.path.join(d, "include"),
                        src, lib, "-Wl,-rpath," + d, "-lm", "-o", so + ".tmp"], check=True)
        os.replace(so + ".tmp", so)              # remplacement atomique (un entraînement peut utiliser l'ancien)
    return ctypes.CDLL(so)


class EnvLibre:
    """n environnements en parallèle. Un seul objet par processus (état global côté C)."""

    def __init__(self, n, seed=1):
        spec = construire_spec()
        for g in ("cube_geom", "table_blanche"):
            spec.geom(g).margin = 0.0
        for g in spec.geoms:                           # marge de 1 cm aux tables, avant compilation
            if g.name.startswith(("table_", "bague")):
                g.margin = 0.01
        for k in range(NOB):
            b = spec.worldbody.add_body(name=f"obs{k}", mocap=True, pos=[0, 0, -5 - k])
            b.add_geom(name=f"obs{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.05, .05, .05], contype=0, conaffinity=0)
        spec.memory = 2 * 2 ** 20                      # 2 Mo par environnement au lieu de 14 : Windows réserve tout (3,6 Go pour 256)
        m = spec.compile()
        d = mujoco.MjData(m)
        ix = Indices(m)
        d.mocap_pos[ix.pl_mocap] = [0, 0, -9]
        d.qpos[ix.qadr] = HOME_Q
        mujoco.mj_kinematics(m, d)
        R_bas = d.site_xmat[ix.tcp].copy()
        d.qpos[ix.qadr] = OBS_Q
        mujoco.mj_forward(m, d)
        cam = m.camera("d435").id
        reels = np.r_[ix.q_lo + .05, ix.q_hi - .05, HOME_Q, R_bas, d.cam_xpos[cam], d.cam_xmat[cam]].astype(np.float64)
        ids = np.r_[ix.qadr, ix.dadr, ix.f1, ix.f2, ix.cube_q, ix.tcp, ix.cube_g].astype(np.int32)
        corps = m.geom_bodyid
        solide = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
        rg = np.array([0 if not solide[g] else 3 if g == ix.cube_g else 2 if corps[g] in ix.doigts_b else
                       1 if corps[g] in ix.robot_b else 0 for g in range(m.ngeom)], np.int32)
        tg = np.array([int(g in ix.table_g or m.geom(g).name == "table_blanche") for g in range(m.ngeom)], np.int32)
        rob = np.flatnonzero(rg).astype(np.int32)
        obg = np.array([m.geom(f"obs{k}").id for k in range(NOB)], np.int32)
        f = os.path.join(HERE, f"_modele_{os.getpid()}.mjb")
        mujoco.mj_saveModel(m, f, None)
        self.L = L = _compiler()
        L.ec_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64] + [ctypes.c_void_p] * 4 + [ctypes.c_int] + [ctypes.c_void_p] * 2
        L.ec_init(f.encode(), n, seed, P(ids), P(reels), P(rg), P(tg), len(rob), P(rob), P(obg))
        os.remove(f)
        V = ctypes.c_void_p
        L.ec_reset.argtypes = [ctypes.c_int, ctypes.c_uint64]
        L.ec_pas.argtypes = [V] * 8 + [ctypes.c_double]
        L.ec_facile.argtypes = [ctypes.c_double] * 3
        L.ec_un.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double]
        L.ec_seg.argtypes = [ctypes.c_int, V, V, ctypes.c_double]
        L.ec_scene.argtypes = [ctypes.c_int, ctypes.c_int, V, V, V, V, ctypes.c_int, ctypes.c_double]
        L.ec_varie.argtypes = [ctypes.c_double]
        L.ec_objet.argtypes = [ctypes.c_int, V, V, ctypes.c_double, ctypes.c_double]
        L.ec_carte_poser.argtypes = [ctypes.c_int, V]
        L.ec_experts.argtypes = [V, V, V, ctypes.c_int, ctypes.c_int]
        self.n, self.model, self.reels = n, m, reels
        self.c = np.zeros((n, 2, NX, NY), np.float32)
        self.v = np.zeros((n, NVEC), np.float32)
        self.m = np.zeros((n, NACT), np.uint8)               # 1 = mouvement refusé depuis cette position
        self.r, self.lon = np.zeros(n, np.float32), np.zeros(n, np.float32)
        self.fin, self.code = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
        for i in range(n):
            L.ec_reset(i, 0)

    def obs(self):
        self.L.ec_obs(P(self.c), P(self.v), P(self.m))
        return self.c, self.v, self.m

    def poser_carte(self, i, carte):
        """Carte réelle (2, NX, NY) : hauteurs (m) et cases jamais vues (1 = inconnue)."""
        c = np.ascontiguousarray(carte, np.float32)
        assert c.shape == (2, NX, NY)
        self.L.ec_carte_poser(i, P(c))

    def pas(self, a, gamma):
        a = np.ascontiguousarray(a, np.int32)
        self.L.ec_pas(P(a), P(self.r), P(self.fin), P(self.code), P(self.c), P(self.v), P(self.m), P(self.lon), gamma)

    def etat(self, i):
        o = np.zeros(41)
        self.L.ec_etat(i, P(o))
        return {"p": o[:3], "but": o[3:6], "lon": o[6], "ang": o[8], "ob": o[9:27].reshape(3, 6)[:int(o[7])],
                "q": o[27:34], "qb": o[34:41]}

    def traj(self, i):
        t = np.zeros((50, 7))
        return t[:self.L.ec_traj(i, P(t))].copy()
