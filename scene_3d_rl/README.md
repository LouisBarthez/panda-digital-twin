# RL sur la scène 3D perçue

> **26/12 : version « bras libre »** (`env_libre.*`, `train_rl_libre.py`, `politique_libre.py`, `eval_libre.py`, `rl_libre.pt`), utilisée
> par défaut dans le jumeau. Explications et mesures : `docs/PARTIE_2_RL_BRAS_LIBRE.md`. Ce qui suit décrit la version d'avant
> (`--politique rl_ancien`).

Une politique apprise par renforcement (PPO, sans expert) déplace la pince par pas de 6 cm à travers une scène
d'objets quelconques. Elle ne reçoit que la carte des hauteurs que donnerait la D435 depuis la pose perchée
(28 x 36 cases de 2,5 cm, zones cachées comprises), la position de la pince, le but et la posture du bras.
Le jumeau vérifie ensuite toute la trajectoire. Aucun planificateur de secours.

| fichier | rôle |
| --- | --- |
| `env_carte.c`, `env_carte.py` | environnement rapide (MuJoCo en C) : scènes, carte D435 simulée, collisions de tout le bras |
| `train_rl_carte.py` | entraînement PPO (`--sans-carte` : ablation) |
| `politique_carte.py` | politique -> points de passage articulaires vérifiés |
| `eval_carte.py` | trajets seuls, avec comparaisons |
| `eval_planche_rl.py` | pick-and-place complet sur les 91 scènes de la planche |
| `scene_objets.py` | pick-and-place complet sur des objets jamais vus, `--video 29` pour une vidéo |
| `rl_carte.pt` | politique entraînée (4 M de pas, 39 min sur 2 cœurs) |

Linux : il faut `gcc`. Windows : le module est fourni déjà compilé (`_env_carte_3.17.0.dll`, pour mujoco 3.17.0). Pour une autre
version de mujoco : `python -m pip install ziglang`, il se recompile tout seul au lancement.

**Dans le jumeau en direct** (23/12) : `python jumeau\jumeau_live.py --planche --politique rl`, ou touche M pour passer de l'IL au RL.
Comparaison sans webcam : `python jumeau\planif_planche.py --comparer 20`.

    python3 scene_3d_rl/scene_objets.py 100
    python3 scene_3d_rl/eval_planche_rl.py
    python3 scene_3d_rl/train_rl_carte.py --pas 4e6

Placer ce dossier à la racine de `pfe_mujoco`, à côté de `avec_obstacle/` et `common/`.
Dépendances : mujoco, torch, gymnasium, numpy (opencv pour les vidéos).
Simulation seulement : rien n'a encore été exécuté sur le vrai robot ni sur une vraie capture D435.

## Vraies photos D435 (22/12)
`carte_reelle.py` transforme une photo D435 (npz) en carte pour la politique ; `eval_reel.py` rejoue 60 transports
dont la ligne droite est bloquée par l'objet réel. Carte réelle / carte simulée : spray 51 et 54 / 52 et 54 (deux
photos), planche sur la tranche 58 / 58, planche debout 57 / 58. Les deux cartes sont d'accord à 1 cm près sur 98 à 99 % des
cases vues des deux côtés. Contre le nuage de points réel du spray (6 vues), le bras reste à au moins 14 mm.
La planche debout est mesurée à 48 cm au lieu de 54 (sommet trop près de la D435) : un tel objet est maintenant
considéré comme infranchissable par le dessus.

Depuis la pose perchée, `planifier_rl` (eval_planche_rl.py) tourne beaucoup moins le poignet (237° -> 53° au total, médiane), mêmes
81/91 réussites : les orientations étaient comparées à home au lieu de la vraie pose de départ.
