r"""Jumeau 3D : la scène vue par la D435 est construite automatiquement dans MuJoCo (projet 3, E4).

Plus besoin de décrire les objets à l'avance (cube, cible, planche) : tout ce que la D435 voit sur la
table devient un objet du jumeau, avec sa géométrie mesurée, dans le repère du robot.

Déroulé :
  1. une photo D435 (bras immobile, idéalement en pose perchée) ; pose de la caméra =
     O_T_EE x main-oeil recalée, puis recalage sur le tag 0 + la table ;
  2. détection de tous les objets (objets_d435.detecter_objets) ;
  3. avec --scanner-nouveaux : chaque objet qui n'a pas encore de scan (nouveau, ou déplacé de plus
     de 3 cm) est scanné automatiquement (tour du bras, objets_scan.py), puis :
     chaque objet devient un corps MuJoCo :
       - s'il a été SCANNÉ et n'a pas bougé (centre à moins de 3 cm) : son modèle détaillé (maillage
         visuel tiré de la sculpture de l'espace + tranches convexes pour les collisions) ;
       - sinon une forme simple tirée de la vue de dessus : cylindre ou boîte orientée (prudent :
         la vue de dessus remplit tout sous l'objet) ;
     les objets sont solides (collisions) : le planificateur et les contrôles du jumeau les voient ;
  4. VALIDATION : une caméra virtuelle est placée exactement à la pose recalée de la D435 ; on
     compare, objet par objet, la silhouette du jumeau et celle de l'objet réel sur la photo (IoU) ;
  5. viewer MuJoCo (avec --suivre : le bras virtuel suit le vrai robot en direct).

Usage (PowerShell, venv activé, depuis pfe_mujoco) :
    python scene_3d\jumeau_3d.py --ip 10.254.79.65 --scanner-nouveaux --suivre
        vrai robot : vue de dessus depuis la pose perchée, scan des objets nouveaux (Entrée avant chaque
        mouvement), jumeau construit, puis bras suivi en direct
    python scene_3d\jumeau_3d.py --hors-ligne scene_3d\scans\2026-11-27_18-01-12\vue_00.npz
        à partir d'une photo enregistrée (vue de dessus d'un scan, capture de objets_d435...)
    python scene_3d\jumeau_3d.py --sim --scanner-nouveaux
        tout en simulation (spray + mug virtuels)
    python scene_3d\jumeau_3d.py --hors-ligne perception\captures_planche\03_d435.npz --sans-scan --webcam
        s'aide aussi de la webcam pour l'épaisseur des objets dont la D435 ne voit pas le sommet (forme_webcam.py)
    Options : --sans-scan (formes simples seulement), --sans-viewer, --webcam (marche aussi avec --ip)
Sorties (scene_3d/) :
    scene_percue.xml    scène MuJoCo complète (labo + robot + objets perçus), chargeable telle quelle
    scene_percue.json   objets (position, dimensions, source : scan ou vue de dessus), IoU, recalage
    jumeau_3d.png       photo réelle + contours du jumeau | rendu MuJoCo du même point de vue
"""
import argparse
import glob
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(HERE)
PERCEPTION = os.path.join(RACINE, "perception")
for p in (HERE, PERCEPTION, os.path.join(RACINE, "common"), os.path.join(RACINE, "jumeau")):
    sys.path.insert(0, p)
import objets_d435 as od  # noqa: E402
import objets_scan as osc  # noqa: E402
from recalage_objet import recaler_objet  # noqa: E402
from twin_scene import build_twin_spec, red_z  # noqa: E402

DIST_SCAN = 0.03          # m : un scan est réutilisé si l'objet n'a pas bougé de plus de 3 cm
MIN_Z = 0.33              # m : sommet à moins de 33 cm de la D435 = hors de portée, hauteur mesurée trop petite
H_INCONNUE = 0.65         # m : hauteur prise pour les collisions dans ce cas (infranchissable par le dessus)
DOSSIER_SCANS = os.path.join(HERE, "scans")


# =============================================================================== scans existants
def charger_scans(mode):
    """Scans faits avec objets_scan.py (du plus récent au plus ancien), du même mode (sim / réel).
    Chaque scan fournit son modèle MuJoCo (objet_mujoco.xml) : maillage détaillé + tranches convexes
    (anciens scans : une seule enveloppe convexe)."""
    scans = []
    for d in sorted(glob.glob(os.path.join(DOSSIER_SCANS, "*")), reverse=True):
        try:
            with open(os.path.join(d, "scan.json"), encoding="utf-8") as f:
                sc = json.load(f)
            if sc.get("mode") != mode or not sc.get("mesures_fusion"):
                continue
            racine = ET.parse(os.path.join(d, "objet_mujoco.xml")).getroot()
            meshes = {}
            for me in racine.find("asset").findall("mesh"):
                V = np.array(me.get("vertex").split(), float).reshape(-1, 3)
                F = np.array(me.get("face").split(), int).reshape(-1, 3) if me.get("face") else None
                meshes[me.get("name")] = (V, F)
            corps = racine.find("worldbody/body")
            geoms = [dict(g.attrib) for g in corps.findall("geom")]
            scans.append({"dossier": os.path.basename(d), "centre_xy": np.array(sc["mesures_fusion"]["centre_xy"]),
                          "dims_cm": sc["mesures_fusion"]["dims_cm"], "meshes": meshes, "geoms": geoms,
                          "base": np.array(corps.get("pos").split(), float),
                          "detaille": any(F is not None for _, F in meshes.values())})
        except (OSError, ValueError, KeyError, AttributeError, ET.ParseError):
            continue
    return scans


def scan_pour(objet, scans):
    """Scan utilisable pour cet objet, ou None. Après recaler_objets(), un scan qui ne colle pas est refusé."""
    if objet.get("pose_scan") and not objet["pose_scan"]["ok"]:
        return None
    c = np.array(objet["centre_xyz"][:2])
    for s in scans:
        if np.linalg.norm(s["centre_xy"] - c) < DIST_SCAN and abs(s["dims_cm"][2] / 100 - objet["dims_m"][2]) < 0.03:
            return s
    return None


def recaler_objets(objets, scans, vue, T_bc):
    """Cale chaque objet scanné sur la photo (translation + rotation à plat), résultat dans objet["pose_scan"].
    Sans ça, le centre vu de dessus place l'objet à environ 1 cm de sa vraie position."""
    for o in objets:
        s = scan_pour(o, scans or [])
        if s is None:
            continue
        r = recaler_objet(o, s, vue["prof_m"], vue["K"], T_bc)
        if r is None:
            continue
        o["pose_scan"] = r
        print(f"  objet {o['id']} calé sur la photo : erreur {r['erreur_avant_mm']} -> {r['erreur_mm']} mm, "
              f"tourné de {np.degrees(r['angle']):.0f}° depuis le scan"
              + ("" if r["ok"] else "  -> ne colle pas : scan ignoré, à rescanner"))


# =============================================================================== scène MuJoCo
def quat_mj_depuis_cv(R_cv):
    """Orientation MuJoCo d'une caméra (regarde selon -z, y vers le haut) à partir de R OpenCV."""
    R = R_cv @ np.diag([1, -1, -1])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def construire_scene(objets, scans, T_bc, K, img_wh):
    """Scène twin + objets perçus + caméra 'd435_reel' à la pose recalée de la D435."""
    spec = build_twin_spec(cube_xy=(0.88, 0.43), target_xy=(0.88, 0.43))
    # le cube et la cible « connus » du jumeau sont rangés sous la table : ici, tout vient de la D435
    spec.body("cube").pos = [0.5, 0.0, -0.6]
    spec.body("target").pos = [0.5, 0.0, -0.6]
    w, h = img_wh
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, w)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, h)
    fovy = float(np.degrees(2 * np.arctan(h / 2 / K[1, 1])))
    spec.worldbody.add_camera(name="d435_reel", pos=T_bc[:3, 3].tolist(),
                              quat=quat_mj_depuis_cv(T_bc[:3, :3]).tolist(), fovy=fovy)
    infos = []
    for o in objets:
        nom = f"objet{o['id']}"
        L, l, hh = o["dims_m"]
        cx, cy = o["centre_xyz"][:2]
        rgba = list(np.r_[np.clip(np.array(o["couleur_bgr"][::-1]) / 255.0 * 1.3, 0.1, 1.0), 1.0])
        s = scan_pour(o, scans) if scans is not None else None
        if s is not None:
            d = np.r_[np.array([cx, cy]) - s["centre_xy"], 0.0]          # translation depuis le scan
            p_ = o.get("pose_scan")
            angle = 0.0
            if p_:                                                       # calé sur la photo (recalage_objet.py)
                d, angle = np.array([p_["dx"], p_["dy"], 0.0]), p_["angle"]
            piv = np.r_[s["centre_xy"], s["base"][2]]
            ca, sa = np.cos(angle), np.sin(angle)
            base = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]) @ (s["base"] - piv) + piv + d
            base[2] = float(red_z(base[0], base[1]))
            noms = {}
            for k, (mn_, (V, F)) in enumerate(s["meshes"].items()):
                noms[mn_] = f"{nom}_m{k}"
                kw = {"name": noms[mn_], "uservert": V.ravel().tolist()}
                if F is not None:
                    kw["userface"] = F.ravel().tolist()
                    kw["inertia"] = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
                spec.add_mesh(**kw)
            b = spec.worldbody.add_body(name=nom, pos=base.tolist(), quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
            visuel_fait = False
            for gk, g in enumerate(s["geoms"]):
                coll = g.get("contype", "1") != "0"
                gnom = nom if (not coll or not s["detaille"]) and not visuel_fait else f"{nom}_c{gk}"
                visuel_fait |= gnom == nom
                b.add_geom(name=gnom, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=noms[g["mesh"]],
                           contype=1 if coll else 0, conaffinity=1 if coll else 0,
                           group=int(g.get("group", 0)),
                           rgba=rgba if gnom == nom else [1, 0.5, 0, 0.4])
            infos.append({"id": o["id"], "source": f"scan {s['dossier']}",
                          "forme": "maillage détaillé" if s["detaille"] else "enveloppe convexe",
                          "decalage_depuis_scan_mm": round(float(np.linalg.norm(d)) * 1000, 1),
                          "rotation_depuis_scan_deg": round(float(np.degrees(angle)), 1)})
            continue
        z0 = float(red_z(cx, cy))
        a = np.radians(o["lacet_deg"])
        b = spec.worldbody.add_body(name=nom, pos=[cx, cy, z0 + hh / 2], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])
        if o["forme"] == "cylindre":
            b.add_geom(name=nom, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[(L + l) / 4, hh / 2, 0], rgba=rgba)
        else:
            b.add_geom(name=nom, type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, l / 2, hh / 2], rgba=rgba)
        # sommet trop près de la caméra : la D435 ne le mesure pas (planche debout vue à 48 cm au lieu de 54)
        # ou sommet coupé par le bord de l'image (sommet_cache)
        trop_haut = o.get("sommet_cache") or T_bc[2, 3] - (z0 + hh) < MIN_Z
        if trop_haut:                                    # volume de sécurité au-dessus, invisible (groupe 3)
            b.add_geom(name=f"{nom}_haut", type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, l / 2, (H_INCONNUE - hh) / 2],
                       pos=[0, 0, H_INCONNUE / 2], group=3, rgba=[1, 0, 0, 0.3])
        infos.append({"id": o["id"], "source": "D435 + webcam" if o.get("webcam") == "ok" else "vue de dessus", "forme": o["forme"], "sommet_hors_portee": bool(trop_haut)})
    return spec, infos


def poser_bras(m, d, q):
    for i in range(7):
        d.qpos[m.jnt_qposadr[m.joint(f"joint{i + 1}").id]] = q[i]
    for f in ("finger_joint1", "finger_joint2"):
        d.qpos[m.jnt_qposadr[m.joint(f).id]] = 0.04
    mujoco.mj_forward(m, d)


# =============================================================================== validation
def masques_reels(vue, T_bc, carte_info, objets, h_min=0.012):
    """Silhouette de chaque objet réel dans l'image : pixels dont le point 3D est un objet de la carte
    (sans le filtre des pixels de bord, qui rognerait la silhouette)."""
    P, u, v = od.nuage_base(vue["prof_m"], vue["K"], T_bc, filtrer_bords=False)
    n = od.normale_table()
    h = (P[:, 2] - red_z(P[:, 0], P[:, 1])) * n[2]
    sol = P[:, :2] - np.outer(np.maximum(h, 0), n[:2])
    o0, pas = carte_info["origine_xy"], carte_info["pas"]
    lab = carte_info["etiquettes"]
    ix = ((sol[:, 0] - o0[0]) / pas).astype(int)
    iy = ((sol[:, 1] - o0[1]) / pas).astype(int)
    ok = (ix >= 0) & (ix < lab.shape[1]) & (iy >= 0) & (iy < lab.shape[0]) & (h > h_min)
    et = np.zeros(len(P), int)
    et[ok] = lab[iy[ok], ix[ok]]
    masques = {}
    for o in objets:
        mk = np.zeros(vue["prof_m"].shape, np.uint8)
        s = et == o["id"]
        mk[v[s], u[s]] = 255
        mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        masques[o["id"]] = mk
    return masques


def rendu(m, d, w, h, camera="d435_reel"):
    r = mujoco.Renderer(m, h, w)
    r.update_scene(d, camera=camera)
    rgb = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=camera)
    seg = r.render().copy()
    r.close()
    return np.ascontiguousarray(rgb[:, :, ::-1]), seg


def comparer(vue, T_bc, m, d, carte_info, objets):
    """IoU silhouette réelle / silhouette du jumeau, objet par objet ; figure de superposition."""
    K = vue["K"]
    hh, ww = vue["prof_m"].shape
    # l'image réelle est décalée pour que son point principal soit au centre (caméra MuJoCo idéale)
    dx, dy = ww / 2 - K[0, 2], hh / 2 - K[1, 2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    reel = cv2.warpAffine(vue["couleur"], M, (ww, hh))
    masques = {k: cv2.warpAffine(mk, M, (ww, hh), flags=cv2.INTER_NEAREST)
               for k, mk in masques_reels(vue, T_bc, carte_info, objets).items()}
    rgb, seg = rendu(m, d, ww, hh)
    ids, types = seg[:, :, 0], seg[:, :, 1]
    out, scores = reel.copy(), {}
    for o in objets:
        g = m.geom(f"objet{o['id']}").id
        ms = ((ids == g) & (types == int(mujoco.mjtObj.mjOBJ_GEOM))).astype(np.uint8) * 255
        mr = masques[o["id"]]
        inter, union = np.count_nonzero(ms & mr), np.count_nonzero(ms | mr)
        scores[o["id"]] = round(inter / union, 3) if union else None
        col = od.COULEURS[(o["id"] - 1) % len(od.COULEURS)]
        cr, _ = cv2.findContours(mr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs, _ = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cr, -1, (255, 255, 255), 2)
        cv2.drawContours(out, cs, -1, col, 2)
        if cs:
            x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
            cv2.putText(out, f"{o['id']} IoU {scores[o['id']]}", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 0), 4)
            cv2.putText(out, f"{o['id']} IoU {scores[o['id']]}", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, col, 2)
    cv2.putText(out, "reel : blanc = objet vu (profondeur), couleur = contour du jumeau", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(rgb, "jumeau MuJoCo, meme point de vue (D435 recalee)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.hstack([out, rgb]), scores


# =============================================================================== main
def objets_a_scanner(objets, scans):
    """Objets sans scan (nouveaux ou déplacés de plus de 3 cm), assez gros et entiers dans l'image."""
    return [o for o in objets if scan_pour(o, scans or []) is None and not o["coupe_par_le_bord"]
            and o["dims_m"][2] > 0.02 and o["aire_cm2"] >= 6 and not o.get("mal_vu")]      # planche debout : obstacle, pas à scanner


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="IP de l'Ubuntu (photo en direct, pose du bras)")
    ap.add_argument("--hors-ligne", help="photo D435 enregistrée (.npz avec prof_m, couleur, K, T_base_EE)")
    ap.add_argument("--sim", action="store_true", help="tout en simulation (spray + mug virtuels)")
    ap.add_argument("--scanner-nouveaux", action="store_true",
                    help="scanner (tour du bras) chaque objet qui n'a pas encore de scan, puis construire le jumeau")
    ap.add_argument("--sans-scan", action="store_true", help="ne pas réutiliser les scans multi-vues")
    ap.add_argument("--webcam", nargs="?", const="auto",
                    help="s'aider de la webcam pour l'épaisseur des objets au sommet caché (photo enregistrée : même nom en _webcam.png, "
                         "ou donner le fichier)")
    ap.add_argument("--suivre", action="store_true", help="avec --ip : le bras virtuel suit le vrai")
    ap.add_argument("--sans-viewer", action="store_true")
    ap.add_argument("--auto", action="store_true", help="pas d'Entrée entre les mouvements")
    # options des scans (mêmes que objets_scan.py)
    ap.add_argument("--vues", type=int, default=6)
    ap.add_argument("--rayon", type=float, default=0.45)
    ap.add_argument("--vitesse", type=float, default=0.1)
    ap.add_argument("--icp", action="store_true")
    ap.add_argument("--sans-sculpture", action="store_true")
    args = ap.parse_args()
    args.spray_xy = (0.58, 0.10)

    mode = "sim" if args.sim else "reel"
    if args.sim or args.ip:
        ctx = osc.monde(args)
        vue, T_bc, objets, carte_info = osc.vue_dessus(ctx)
        info_rc = {"ok": True}
        scans = None if args.sans_scan else charger_scans(mode)
        recaler_objets(objets, scans, vue, T_bc)
        if args.scanner_nouveaux and not args.sans_scan:
            nouveaux = objets_a_scanner(objets, scans)
            print(f"\n{len(nouveaux)} objet(s) sans scan : {[o['id'] for o in nouveaux]}")
            for o in nouveaux:
                if not (args.sim or args.auto):
                    r = input(f"Scanner l'objet {o['id']} ({o['forme']}, {100 * o['dims_m'][2]:.0f} cm de haut) ? "
                              "Entrée = oui, n = non : ").strip().lower()
                    if r == "n":
                        continue
                osc.scanner(ctx, o, objets, vue, T_bc, carte_info, args)
            scans = charger_scans(mode)
            for o in objets:
                o.pop("pose_scan", None)
            recaler_objets(objets, scans, vue, T_bc)
    elif args.hors_ligne:
        z = np.load(args.hors_ligne)
        vue = {k: z[k] for k in z.files}
        T_ec, _ = osc.T_EE_cam_reel()
        import recalage_d435 as rc
        T_bc, info_rc = rc.recaler(vue["prof_m"], vue["couleur"], vue["K"], vue["T_base_EE"] @ T_ec)
        print(f"recalage tag + table : {info_rc}")
        objets, carte_info, _ = od.detecter_objets(vue["prof_m"], vue["couleur"], vue["K"], T_bc)
        scans = None if args.sans_scan else charger_scans(mode)
        recaler_objets(objets, scans, vue, T_bc)
    else:
        raise SystemExit("[ERREUR] --ip, --hors-ligne ou --sim")

    if args.webcam and args.sim:
        print("[INFO] --webcam ignoré en simulation (voir eval_forme.py)")
    elif args.webcam:
        import forme_webcam as fw
        fichier = None if args.webcam == "auto" else args.webcam
        if args.hors_ligne and fichier is None:
            fichier = args.hors_ligne.replace("_d435.npz", "_webcam.png")
            if fichier == args.hors_ligne:
                raise SystemExit("[ERREUR] pas de photo webcam avec cette photo D435 : --webcam FICHIER.png")
        img_w, Kw, T_bw = fw.photo_webcam(fichier)
        for ligne in fw.affiner_objets(objets, vue["prof_m"], vue["K"], T_bc, img_w, Kw, T_bw) or ["aucun objet au sommet caché : webcam inutile"]:
            print("  " + ligne)
    aveugle = od.zone_aveugle(vue["prof_m"], vue["K"], T_bc, objets)
    if aveugle:
        print(f"[ATTENTION] {aveugle} : le jumeau ne le contient pas, ne pas s'y fier")
    t0 = time.time()
    spec, infos = construire_scene(objets, scans, T_bc, vue["K"], vue["prof_m"].shape[::-1])
    m = spec.compile()
    d = mujoco.MjData(m)
    q = np.array(vue["q"]) if "q" in vue else osc.OBS_Q
    poser_bras(m, d, q)
    print(f"\njumeau construit en {time.time() - t0:.1f} s : {len(objets)} objet(s)"
          + (f", {len(scans)} scan(s) disponibles" if scans is not None else ""))
    img, scores = comparer(vue, T_bc, m, d, carte_info, objets)
    for o, inf in zip(objets, infos):
        inf.update(centre_xyz=o["centre_xyz"], dims_m=o["dims_m"], lacet_deg=o["lacet_deg"], iou=scores[o["id"]])
        L, l, h = (100 * x for x in o["dims_m"])
        print(f"  {o['id']}: {inf['source']:32s} {inf['forme']:18s} {L:5.1f} x {l:5.1f} x {h:5.1f} cm  "
              f"centre ({o['centre_xyz'][0]:.3f} ; {o['centre_xyz'][1]:.3f})  IoU silhouette {scores[o['id']]}")
    if args.sim:
        print("  (vérité sim : spray en (0.580 ; 0.100), Ø 6,4 cm, 23 cm ; mug en (0.460 ; -0.170), Ø 8 cm, 9,5 cm, anse)")

    with open(os.path.join(HERE, "scene_percue.xml"), "w", encoding="utf-8") as f:
        f.write(spec.to_xml())
    with open(os.path.join(HERE, "scene_percue.json"), "w", encoding="utf-8") as f:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "recalage": info_rc,
                   "objets": infos}, f, indent=1, ensure_ascii=False, default=float)
    cv2.imwrite(os.path.join(HERE, "jumeau_3d.png"), img)
    fig = os.path.join(RACINE, "rapport", "figures")
    os.makedirs(fig, exist_ok=True)
    cv2.imwrite(os.path.join(fig, time.strftime("%Y-%m-%d_") + f"jumeau_3d_{mode}.png"), img)
    print("-> scene_3d/scene_percue.xml, scene_percue.json, jumeau_3d.png")

    if args.sans_viewer:
        return
    cv2.imshow("Jumeau 3D : reel | MuJoCo (une touche pour ouvrir le viewer)", cv2.resize(img, None, fx=0.5, fy=0.5))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    from mujoco import viewer
    print("Viewer MuJoCo (touche 3 : afficher les tranches de collision)"
          + (" ; le bras suit le vrai robot" if args.suivre and args.ip else "") + " (fermer pour quitter)")
    with viewer.launch_passive(m, d) as v:
        while v.is_running():
            if args.suivre and args.ip:
                from lien_robot import etat
                try:
                    poser_bras(m, d, np.array(etat(args.ip, timeout=2.0)["q"]))
                except (OSError, RuntimeError):
                    pass
            v.sync()
            time.sleep(0.2)


if __name__ == "__main__":
    main()
