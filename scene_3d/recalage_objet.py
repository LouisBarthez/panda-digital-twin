"""Recale un objet déjà scanné sur la photo D435 du moment : translation (dx, dy) et rotation à plat.

Avant, jumeau_3d.py plaçait le scan d'après le centre de l'objet vu de dessus. Ce centre est faux d'environ
1 cm, car on ne voit qu'une face de l'objet, et la rotation n'était pas prise en compte.
Ici on lance les rayons de la caméra sur l'objet virtuel et on compare les distances à la profondeur mesurée :
  - point mesuré SUR l'objet : le rayon doit toucher l'objet virtuel à la même distance ;
  - point mesuré sur la TABLE à côté : l'objet virtuel ne doit pas cacher ce point.
L'erreur est la moyenne des deux (mm, écrêtée à 30 mm par rayon).
"""
import mujoco
import numpy as np

from objets_d435 import nuage_base
from twin_scene import red_z

ECRETE = 0.03             # m
ERREUR_MAX = 12.0         # mm : au-delà, l'objet vu n'est pas celui du scan (à revoir avec d'autres objets réels)
GAIN_ROTATION = 0.9       # une grosse rotation n'est gardée que si elle réduit l'erreur d'au moins 10 %


class _Rayons:
    def __init__(self, scan, prof_m, K, T_bc, centre, rayon, n=300):
        s = mujoco.MjSpec()
        b = s.worldbody.add_body(name="o")
        visuels = [g for g in scan["geoms"] if g.get("contype", "1") == "0"] or scan["geoms"]
        for k, g in enumerate(visuels):
            V, F = scan["meshes"][g["mesh"]]
            kw = {"name": f"m{k}", "uservert": V.ravel().tolist()}
            if F is not None:
                kw["userface"] = F.ravel().tolist()
                kw["inertia"] = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
            s.add_mesh(**kw)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}")
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.base, self.pivot = scan["base"], np.r_[scan["centre_xy"], 0.0]
        P, _, _ = nuage_base(prof_m, K, T_bc)
        P = P[np.linalg.norm(P[:, :2] - centre, axis=1) < rayon]
        h = P[:, 2] - red_z(P[:, 0], P[:, 1])
        rng = np.random.default_rng(0)

        def tirer(X):
            return X[rng.choice(len(X), min(n, len(X)), False)]
        obj, table = tirer(P[h > 0.02]), tirer(P[np.abs(h) < 0.006])
        self.sur = np.r_[np.ones(len(obj), bool), np.zeros(len(table), bool)]
        P = np.r_[obj, table]
        self.cam = T_bc[:3, 3]
        self.L = np.linalg.norm(P - self.cam, axis=1)
        self.u = (P - self.cam) / self.L[:, None]
        self.gid, self.t = np.zeros(len(P), np.int32), np.zeros(len(P))

    def erreur(self, dx, dy, a):
        """Erreur (mm) si le scan est tourné de a (rad) autour de son centre puis déplacé de (dx, dy)."""
        # on ramène la caméra dans le repère du scan plutôt que de bouger l'objet
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        x, y = self.pivot[0] + dx, self.pivot[1] + dy
        dz = red_z(x, y) - red_z(*self.pivot[:2])
        o = (self.cam - [x, y, dz]) @ R + self.pivot - self.base
        mujoco.mj_multiRay(self.m, self.d, o, (self.u @ R).ravel(), None, 1, -1, self.gid, self.t, None, len(self.L), 5.0)
        touche = self.gid >= 0
        e = np.where(self.sur, np.where(touche, np.abs(self.t - self.L), ECRETE),
                     np.where(touche, np.maximum(self.L - self.t, 0), 0.0))
        e = np.minimum(e, ECRETE)
        return 500 * (e[self.sur].mean() + (e[~self.sur].mean() if (~self.sur).any() else 0.0))


def _chercher(r, x0, pas, demi, pas_a=0.0, demi_a=0.0):
    A = np.arange(-demi_a, demi_a + 1e-9, pas_a) if pas_a else [0.0]
    G = np.arange(-demi, demi + 1e-9, pas)
    return min((r.erreur(x0[0] + x, x0[1] + y, x0[2] + a), x0[0] + x, x0[1] + y, x0[2] + a) for a in A for x in G for y in G)


def recaler_objet(objet, scan, prof_m, K, T_bc):
    """-> {dx, dy, angle (rad), erreur_avant_mm, erreur_mm, ok}. dx, dy, angle : par rapport à la pose du scan."""
    centre = np.array(objet["centre_xyz"][:2])
    d0 = centre - scan["centre_xy"]
    r = _Rayons(scan, prof_m, K, T_bc, centre, 0.6 * max(scan["dims_cm"][:2]) / 100 + 0.04)
    if r.sur.sum() < 30:
        return None
    avant = r.erreur(*d0, 0.0)
    deg = np.radians

    def affiner(x):
        b = _chercher(r, x, .004, .008, deg(4), deg(8))
        b = _chercher(r, b[1:], .002, .002, deg(2), deg(2))
        return _chercher(r, b[1:], .001, .001, deg(1), deg(1))
    b = affiner(_chercher(r, (*d0, 0.0), .005, .02)[1:])
    # l'objet a pu être tourné sur place : on essaie aussi tout le tour
    L = sorted(_chercher(r, (*d0, a), .01, .02) for a in np.arange(deg(15), 2 * np.pi - .01, deg(15)))
    b2 = min(affiner(x[1:]) for x in L[:3])
    if b2[0] < GAIN_ROTATION * b[0]:
        b = b2
    e, dx, dy, a = map(float, b)
    a = float((a + np.pi) % (2 * np.pi) - np.pi)
    return {"dx": dx, "dy": dy, "angle": a, "erreur_avant_mm": round(float(avant), 1), "erreur_mm": round(e, 1),
            "ok": e < ERREUR_MAX}
