# Projet 3 : scène 3D quelconque (D435 au poignet) → jumeau construit automatiquement

Suite demandée par le tuteur (mail du 27/11) : utiliser la RealSense pour une représentation 3D,
métrique et à jour de l'environnement, et synchroniser automatiquement la scène réelle avec MuJoCo,
sans se limiter à des objets décrits à l'avance. Ensuite : RL sur ces scènes, puis sim-to-real.

Choix : **D435 au poignet** (déjà calibrée, recalée sur le tag 0 et la table à chaque photo) →
« observer depuis la pose perchée → reconstruire → agir », et scan multi-vues possible.

```
scene_3d/
├── objets_d435.py      détection d'objets QUELCONQUES sur une vue de dessus (carte des hauteurs 2,5D)
├── objets_scan.py      scan multi-vues d'un objet : le bras fait le tour, nuages fusionnés (3D)
├── jumeau_3d.py        jumeau construit à partir de la D435 (objets scannés ou formes simples) + validation
├── captures_objets/    photos de objets_d435.py (--ip), rejouables
├── scans/              un dossier par scan (photos, nuages .ply, objet MuJoCo, scan.json, scan.png)
└── sorties             objets_d435.json/.png, objets_carte.npz, scene_percue.xml/.json, jumeau_3d.png
```

Partagé avec les autres projets : `common/twin_scene.py` (scène du labo), `perception/`
(calibrations, `recalage_d435.py`, capture D435 dans `detection_planche.py`), `jumeau/lien_robot.py`.

## Commandes (PowerShell, venv activé, depuis pfe_mujoco)

```powershell
# 1. objets vus depuis la pose perchée (bras immobile, serveur_robot.py lancé sur l'Ubuntu)
python scene_3d\objets_d435.py --ip 10.254.79.65
python scene_3d\objets_d435.py --hors-ligne perception\captures_planche\02_d435.npz

# 2. scan multi-vues d'un objet (d'abord en simulation)
python scene_3d\objets_scan.py --sim
python scene_3d\objets_scan.py --ip 10.254.79.65
python scene_3d\objets_scan.py --rejouer scene_3d\scans\2026-11-27_18-01-12 [--icp]

# 3. jumeau construit automatiquement (réutilise les scans des objets qui n'ont pas bougé)
python scene_3d\jumeau_3d.py --ip 10.254.79.65 --scanner-nouveaux --suivre   # scanne les objets nouveaux
python scene_3d\jumeau_3d.py --hors-ligne scene_3d\scans\2026-11-27_18-01-12\vue_00.npz
python scene_3d\jumeau_3d.py --sim --scanner-nouveaux
```

## Résultats (27/11)

- Vue de dessus, captures du 26/11 : hauteurs au mm, empreintes +0,5 à 1 cm (la profondeur bave
  au pied des objets). Éléments fixes ignorés : bague du passe-câbles, bande au bord de l'image.
- Scan du spray réel (6 vues) : tour de l'objet vu 53 % → 100 %, dimensions 11,8 × 6,6 × 28,8 cm.
  Simulation (spray virtuel Ø 6,4 cm) : corps retrouvé à 6,4–6,5 cm, tour vu 69 % → 100 %.
- Modèle détaillé d'un objet scanné : **sculpture de l'espace** (bloc plein, on enlève tout voxel à
  travers lequel une vue voit la table derrière) → maillage visuel détaillé (gâchette du spray, anse
  du mug) + une forme convexe par tranche de 2 cm et par partie séparée pour les collisions.
  Volumes en simulation : spray 674 cm³ (vrai ≈ 614), mug 531 cm³ (vrai ≈ 490).
- Jumeau 3D : spray réel intégré par son modèle scanné, silhouette jumeau / réel IoU 0,77 (0,68 avec
  une seule enveloppe convexe, 0,65 avec la boîte de la vue de dessus). Un objet nouveau apparaît
  d'abord comme une boîte / un cylindre ; avec `--scanner-nouveaux`, il est scanné automatiquement.
