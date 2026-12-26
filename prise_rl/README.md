# Prise d'un objet quelconque par RL (v4, 23/12, simulation seulement)

> **26/12 : essais réels préparés** (`essai_prise.py`), trajectoire continue. Voir `docs/PARTIE_3_ESSAIS_PRISE.md`.

Le Panda voit un objet inconnu avec la D435 (une photo depuis la pose perchée), choisit où et comment le
prendre, le soulève et le repose. Aucun expert : la politique apprend par essais et erreurs dans MuJoCo.

- **Entrée** : carte des hauteurs autour de l'objet (48 x 48 cases de 5 mm) + cases jamais vues.
- **Décision** (une par essai) : case, orientation (24 angles), profondeur (15, 30 ou 45 mm sous le sommet),
  ouverture de la pince à l'approche (80 ou 50 mm).
- **Récompense** : 1 = tenu puis reposé dans la même position, à moins de 2 cm et 10° ; 0,4 = tenu mais mal
  reposé ; 0 sinon, y compris si la main appuie à plus de 15 N sur l'objet en descendant.
- **Méthode** : bandit contextuel (Q-learning avec gamma = 0), dans l'esprit de Zeng et al. 2018.

## Branchement sur le jumeau 3D : `prise_jumeau3d.py`
Photo D435 -> jumeau (objet scanné ou forme simple) -> le RL propose 8 prises -> le jumeau les essaie avec plusieurs
frottements et masses -> la meilleure est rejouée 20 fois avec d'autres tirages -> `derniere_prise_rl.json`, au format du
serveur du robot. **Rien n'est envoyé au robot.** Sous 80 % de réussite, aucune trajectoire n'est écrite.
L'objet virtuel est d'abord recalé sur la photo : `jumeau_3d.py` le plaçait à 1 cm de sa vraie position.

## Ce qui a changé
- **v2 -> v3** : 1) *lâcher en douceur*. L'objet arrivait décalé surtout parce que les doigts s'ouvraient d'un coup à
  80 mm et le poussaient ; ils s'ouvrent maintenant de 10 mm chacun. 2) approche possible à 50 mm d'ouverture.
  3) réseau plus grand. 150 000 essais.
- **v3 -> v4** : 100 000 essais de plus, 75 % sur de vrais objets étirés, aplatis ou en miroir au hasard. La v3
  réussissait 72 % sur les objets de l'entraînement et 57 % sur les nouveaux.
- **Bras complet** (`eval_bras.py`) : la pince se fermait d'un coup, elle ferme maintenant à vitesse limitée ; une
  prise où la main appuie à plus de 15 N est refusée.

## Résultats (critère strict, mêmes objets pour toutes les méthodes, TOUTES avec le lâcher en douceur)
Reposé correctement / au moins tenu, main seule :

| méthode | formes simples (300) | mug (300, vus à l'entraînement) | spray et étoile (300, jamais vus) | vrais objets (600 essais, 116 objets jamais vus) |
|---|---|---|---|---|
| centre + petit côté | 73 % / 81 % | 13 % / 13 % | **86 %** / 97 % | 56 % / 60 % |
| calcul géométrique | 73 % / 73 % | 62 % / 62 % | 83 % / 97 % | 48 % / 54 % |
| RL v2 | 98 % / 99 % | 88 % / 92 % | 85 % / 99 % | 51 % / 64 % |
| RL v3 | 99 % / 100 % | 100 % / 100 % | 88 % / 100 % | 62 % / 72 % |
| **RL v4** | **98 % / 100 %** | **100 % / 100 %** | 84 % / 99 % | **65 % / 72 %** |

- Vrais objets : v4 - centre = +8 points, intervalle à 95 % [2,6 ; 14,1] (tirage par objet). Spray et étoile : pas de
  différence entre les méthodes.
- La v4 a été choisie après un premier test de la v3 sur ces mêmes objets : son avance de 3 points sur la v3 est à
  prendre avec prudence.
- Bras complet, 100 vrais objets : 55 % bien reposés, 71 % tenus, poignet tourné de 12° (médiane).
- Photo réelle du spray, politique seule : tenu 12/12 mais bien reposé 0/12 (décalé de 32 mm) ; prise au centre 11/12.
  Avec le jumeau qui choisit parmi les propositions du RL : 20/20, poignet 45°.

## Limites
Simulation seulement, rien n'a été essayé sur le robot. Sur les vrais objets, les échecs restants : pas tenus 14 %, la
main appuie 13 %, tenus mais mal reposés 8 %. Certains objets n'ont sans doute aucune bonne prise verticale.
Le jumeau de `prise_jumeau3d.py` a besoin d'un scan, ou suppose une boîte / un cylindre.

## Commandes (PowerShell, venv activé, depuis pfe_mujoco)
```powershell
python prise_rl\prise_jumeau3d.py --hors-ligne scene_3d\scans\2026-11-27_18-01-12\vue_00.npz --viewer
python prise_rl\eval_bras.py --n 20 --reels                    # bras complet, vrais objets
python prise_rl\eval_v3.py --n 100 --modeles v2 v4             # comparaison des méthodes
python prise_rl\photo_reelle.py scene_3d\scans\2026-11-27_18-01-12
```
Entraînement : commandes en tête de `train_prise.py`. Il se sauvegarde tout seul : relancer la même commande reprend.
La v4 mélangeait les essais de la v3 (`--historique`, 600 Mo, fichier non copié ici) : enlever cette option pour relancer.

## Fichiers
`prise_rl.pt` = v4 (par défaut), `prise_rl_v1.pt` à `prise_rl_v4.pt` = versions. `objets_reels.npz` = formes de
collision de 418 objets du jeu Google Scanned Objects (Downs et al. 2022, licence CC-BY 4.0, version MuJoCo de K.
Zakka) : à citer dans le rapport et sur GitHub. `resultats_v3.json`, `resultats_v4_*.json`, `resultats_bras_v4_reels.json` :
chiffres ci-dessus. Les résultats plus anciens utilisent l'ouverture brusque : ne plus les comparer à ceux-ci.
