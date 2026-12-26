"""PARTIE 1 — Trajectoire continue : le robot ne s'arrête plus à chaque point de passage.

Avant : chaque point du trajet était un mouvement séparé (départ arrêté, arrivée arrêtée), soit ~9 arrêts.
Maintenant : un seul mouvement lisse entre deux arrêts UTILES (prise, lâcher, fin).

Comment, en 4 étapes :
  1. arrondir  : chaque coin du trajet est remplacé par une petite courbe (Bézier) ;
  2. minuter   : on roule aussi vite que possible sans dépasser la vitesse ni l'accélération permises
                 (passe avant puis passe arrière, comme une voiture qui freine avant un virage) ;
  3. lisser    : moyenne glissante deux fois, l'accélération devient continue (pas d'à-coup) ;
  4. vérifier  : toute la courbe est testée contre les collisions ; si un coin arrondi touche, on l'arrondit
                 moins, au pire on s'y arrête comme avant.

Le résultat est une liste de points tous les DT = 20 ms. Le jumeau (Python) et le robot (jumeau_robot.cpp)
passent la MÊME courbe entre ces points (B-spline cubique) : ce qu'on vérifie est ce qui est joué.

    python common/trajectoire.py            -> auto-test (limites respectées, départ et arrivée exacts)
"""
import numpy as np

DT = 0.02                                             # s, écart entre deux points envoyés
V_MAX = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5])  # rad/s à vitesse = 1 (mêmes valeurs que MotionGenerator)
A_MAX = 5.0                                           # rad/s² à vitesse = 1 (idem)
LISSAGE = 0.25                                        # s, largeur de chaque moyenne glissante
ARRONDIS = (0.45, 0.3, 0.2, 0.1, 0.05, 0.0)           # part du segment utilisée pour arrondir ; 0 = arrêt au point


def spline(P, t):
    """Valeur au temps t (s) de la B-spline cubique de points P (n x 7) espacés de DT. Même formule en C++."""
    n = len(P)
    x = min(max(t / DT, 0.0), n - 1.0)
    i = min(int(x), n - 2)
    u = x - i
    p = [P[max(0, min(n - 1, i + k))] for k in (-1, 0, 1, 2)]
    return ((1 - u) ** 3 * p[0] + (3 * u ** 3 - 6 * u ** 2 + 4) * p[1]
            + (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) * p[2] + u ** 3 * p[3]) / 6.0


def _courbe(Q, f):
    """Ligne brisée Q avec le coin k arrondi sur la part f[k] de ses deux segments. -> (points serrés, position
    le long du trajet : 2,5 = milieu du 3e segment)."""
    pts, ou = [], []

    def ajouter(p, s):
        pts.append(p)
        ou.append(s)
    n = len(Q)
    for k in range(n - 1):
        a, b = f[k], f[k + 1]
        L = np.linalg.norm(Q[k + 1] - Q[k])
        for u in np.linspace(a, 1 - b, max(3, int(L * (1 - a - b) / 0.004) + 2)):
            ajouter(Q[k] + u * (Q[k + 1] - Q[k]), k + u)
        if k + 1 < n - 1 and b > 0:                    # l'arrondi du coin k+1
            A, B, C = Q[k + 1] + b * (Q[k] - Q[k + 1]), Q[k + 1], Q[k + 1] + b * (Q[k + 2] - Q[k + 1])
            m = max(8, int((np.linalg.norm(B - A) + np.linalg.norm(C - B)) / 0.004))
            for u in np.linspace(0, 1, m + 1)[1:-1]:
                ajouter((1 - u) ** 2 * A + 2 * u * (1 - u) * B + u * u * C, k + 1 - b + 2 * b * u)
    pts, ou = np.array(pts), np.array(ou)
    garde = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9]
    return pts[garde], ou[garde]


def _minuter(pts, arrets, vmax, amax):
    """Temps de passage à chaque point, sans dépasser vmax (par axe) ni amax."""
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(ds)]
    d1 = np.gradient(pts, s, axis=0)
    d2 = np.gradient(d1, s, axis=0)
    a1, a2 = np.abs(d1) + 1e-9, np.abs(d2) + 1e-9
    v2 = np.minimum((vmax / a1).min(1), np.sqrt((0.6 * amax / a2).min(1))) ** 2     # (vitesse le long du trajet)²
    v2[0] = v2[-1] = 0.0
    v2[arrets] = 0.0

    def acc(i):
        return max(((amax - a2[i] * v2[i]) / a1[i]).min(), 0.05 * amax)
    for i in range(len(s) - 1):
        v2[i + 1] = min(v2[i + 1], v2[i] + 2 * ds[i] * acc(i))
    for i in range(len(s) - 1, 0, -1):
        v2[i - 1] = min(v2[i - 1], v2[i] + 2 * ds[i - 1] * acc(i))
    v = np.sqrt(v2)
    return np.r_[0, np.cumsum(2 * ds / np.maximum(v[1:] + v[:-1], 1e-6))]


def _lisser(X, m):
    """Moyenne glissante de m points, deux fois ; les bouts restent immobiles et exacts."""
    X = np.vstack([np.repeat(X[:1], m, 0), X, np.repeat(X[-1:], m, 0)])
    k = np.convolve(np.ones(m) / m, np.ones(m) / m)
    return np.stack([np.convolve(c, k, "valid") for c in np.vstack([np.repeat(X[:1], m, 0), X, np.repeat(X[-1:], m, 0)]).T], 1)


def continu(Q, vitesse=0.1, valide=None):
    """Q : points de passage (le premier = position actuelle). Renvoie (P, infos).
    P : points tous les DT (n x 7), départ et arrivée à l'arrêt.
    valide(q1, q2, position) -> bool : le petit morceau q1 -> q2 est-il sans collision ?
    None si même la version avec arrêts à chaque point ne passe pas."""
    Q = [np.asarray(q, float) for q in Q]
    Q = np.array([q for k, q in enumerate(Q) if k == 0 or np.abs(q - Q[k - 1]).max() > 1e-4])
    if len(Q) < 2:
        return np.repeat(Q[:1], 2, 0), {"arrets": 0, "duree_s": DT}
    vmax, amax = vitesse * V_MAX, vitesse * A_MAX
    niveau = np.zeros(len(Q), int)                     # indice dans ARRONDIS, un par point
    for _ in range(len(Q) * len(ARRONDIS)):
        f = np.array([ARRONDIS[k] for k in niveau])
        f[0] = f[-1] = 0.0
        pts, ou = _courbe(Q, f)
        arrets = [int(np.argmin(np.abs(ou - k))) for k in range(1, len(Q) - 1) if f[k] == 0]
        t = _minuter(pts, arrets, vmax, amax)
        fin = np.arange(0, t[-1] + 0.002, 0.002)
        X = np.stack([np.interp(fin, t, c) for c in np.c_[pts, ou].T], 1)
        X = _lisser(X, int(LISSAGE / 0.002))[::int(round(DT / 0.002))]
        P, pos = X[:, :7], X[:, 7]
        P, pos = np.vstack([Q[:1], P, np.repeat(Q[-1:], 2, 0)]), np.r_[0, pos, [len(Q) - 1] * 2]
        mauvais = None
        if valide is not None:
            q = P[0]
            for i in range(1, len(P)):
                if np.abs(P[i] - q).max() > 0.02 or i == len(P) - 1:
                    if not valide(q, P[i], pos[i]):
                        mauvais = pos[i]
                        break
                    q = P[i]
        if mauvais is None:
            return P, {"arrets": len(arrets), "duree_s": round(len(P) * DT, 1)}
        # le coin le plus proche qu'on peut encore arrondir moins
        k = [i for i in range(1, len(Q) - 1) if niveau[i] < len(ARRONDIS) - 1]
        if not k:
            return None, {"raison": f"collision vers le point {mauvais:.1f}", "ou": mauvais}
        niveau[min(k, key=lambda i: abs(i - mauvais))] += 1
    return None, {"raison": "arrondis épuisés"}


def _morceaux(Q, vitesse, valide, d=0):
    """Trajet Q en morceaux [(premier point, dernier point, P ou None, infos)]. Si un segment ne passe pas la
    vérification fine, lui seul garde ses arrêts (P = None) ; ce qui est avant et après reste fluide."""
    P, inf = continu(Q, vitesse, (lambda a, b, pos: valide(a, b, pos + d)) if valide else None)
    n = len(Q) - 1
    if P is not None or n == 1 or "ou" not in inf:
        return [(d, d + n, P, inf)]
    k = min(int(inf["ou"]), n - 1)                        # numéro du segment refusé
    avant = _morceaux(Q[:k + 1], vitesse, valide, d) if k > 0 else []
    apres = _morceaux(Q[k + 1:], vitesse, valide, d + k + 1) if k + 1 < n else []
    return avant + [(d + k, d + k + 1, None, {})] + apres


def rendre_continu(etapes, q_depart, vitesse=0.1, valide=None):
    """Étapes du jumeau (points « q ») -> mêmes étapes, avec un seul « traj » entre deux actions de la pince.
    valide(groupe, noms) -> fonction de vérification pour continu(), ou None.
    Un segment qui ne passe pas garde ses arrêts, le reste est fluide. None si rien ne passe."""
    out, q, i, g = [], np.asarray(q_depart, float), 0, 0
    while i < len(etapes):
        if etapes[i]["type"] != "q":
            out.append(dict(etapes[i]))
            i += 1
            continue
        k = i
        while k < len(etapes) and etapes[k]["type"] == "q":
            k += 1
        noms = [e["nom"] for e in etapes[i:k]]
        points = [q] + [np.asarray(e["q"], float) for e in etapes[i:k]]
        morceaux = _morceaux(points, vitesse, valide(g, noms) if valide else None)
        # si la prise rate, le robot rouvre et remonte tout droit au dernier point avant la descente
        if k < len(etapes) and etapes[k]["type"] == "saisir" and k - i >= 2:
            etapes = [*etapes[:k], {**etapes[k], "repli": np.asarray(etapes[k - 2]["q"], float)}, *etapes[k + 1:]]
        for a, b, P, inf in morceaux:                     # segment n : du point n au point n + 1, étape i + n
            if P is None:
                out += [dict(e) for e in etapes[i + a:i + b]]
                continue
            nm = noms[a:b]
            out.append({"type": "traj", "nom": f"{nm[0].rsplit(' ', 1)[0]}..{nm[-1].rsplit(' ', 1)[0]}", "noms": nm,
                        "points": P, "vitesse": vitesse, **inf})
        q, i, g = np.asarray(etapes[k - 1]["q"], float), k, g + 1
    return out if any(e["type"] == "traj" for e in out) else None


def main():
    rng = np.random.default_rng(0)
    pire_v = pire_a = pire_j = pire_bout = 0.0
    gains = []
    for essai in range(200):
        n = rng.integers(2, 7)
        Q = np.cumsum(np.vstack([rng.uniform(-.5, .5, 7), rng.uniform(-.6, .6, (n - 1, 7))]), 0)
        P, inf = continu(Q, 0.1)
        t = np.arange(0, (len(P) - 1) * DT, 0.004)
        X = np.array([spline(P, x) for x in t])
        v, a = np.diff(X, axis=0) / .004, np.diff(X, 2, axis=0) / .004 ** 2
        pire_v, pire_a = max(pire_v, (np.abs(v) / (.1 * V_MAX)).max()), max(pire_a, np.abs(a).max() / (.1 * A_MAX))
        pire_j = max(pire_j, np.abs(np.diff(a, axis=0)).max() / .004)
        pire_bout = max(pire_bout, np.abs(spline(P, 0) - Q[0]).max(), np.abs(spline(P, 1e9) - Q[-1]).max())
        gains.append(sum(continu(Q[k:k + 2], 0.1)[1]["duree_s"] for k in range(n - 1)) / inf["duree_s"])
    print(f"200 trajets au hasard : vitesse max {100 * pire_v:.0f} % de la limite, accélération {100 * pire_a:.0f} %, "
          f"à-coup max {pire_j:.1f} rad/s³ (limite du robot : 3750), écart départ/arrivée {pire_bout:.1e} rad")
    print(f"durée avec arrêts / durée continue : x{np.median(gains):.2f} en médiane")
    ok = pire_v < 1.05 and pire_a < 1.1 and pire_bout < 1e-9
    print("OK" if ok else "PROBLEME")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
