# Partie 2 : RL « bras libre »

## Le problème
Avec une planche debout, le RL échouait 4 fois sur 10 et un planificateur classique prenait le relais. Le réseau n'était
pas mal entraîné : **on lui interdisait la solution**. Pince toujours verticale, orientation fixée avant de partir, coude imposé.

## Ce qui change
À chaque pas, le réseau choisit un mouvement parmi 35 :

| Mouvements | Nombre |
| --- | --- |
| déplacer la pince de 6 cm | 26 |
| tourner la pince de 20° | 2 |
| incliner la pince de 14° | 4 |
| bouger le coude (la pince ne bouge pas) | 2 |
| aller tout droit vers la posture finale | 1 |

Un mouvement qui toucherait est refusé. Le réseau fait l'approche, le transport et le retour.

**Qui fait quoi**
- calcul classique : où prendre et poser le cube (postures finales possibles) ;
- **RL : comment y aller** ;
- jumeau : vérifie tout le trajet. Le RL a droit à 8 essais par trajet.

**Récompense** : se rapprocher du but, moins la distance parcourue, moins un peu si la pince tourne ou penche avec le cube,
moins 0,1 par mouvement refusé, +5 à l'arrivée. Aucun expert.

## Mesures (simulation, planificateur de secours COUPÉ)
300 scènes jamais vues, départ perché, erreurs de mesure ajoutées. 42 scènes que personne ne réussit sont retirées.

| réussi seul | scènes | IL | ancien RL | **RL bras libre** | planificateur |
| --- | --- | --- | --- | --- | --- |
| plat | 25 | 25 | 25 | 25 | 25 |
| tranche | 65 | 65 | 62 | 65 | 65 |
| debout sur le chemin | 84 | 48 | 31 | **83** | 74 |
| debout ailleurs | 84 | 79 | 76 | 81 | 82 |
| **toutes** | **258** | 217 (84 %) | 194 (75 %) | **254 (98 %)** | 246 (95 %) |
| calcul médian | | 1,6 s | 0,3 s | 0,6 s | 2,7 s |
| rotation totale du poignet (médiane) | | 60° | 63° | 72° | 64° |

- Contre l'ancien RL : 60 scènes gagnées, 0 perdue. Contre l'IL : 37 gagnées, 0 perdue.
- Contre le planificateur : 12 gagnées, 4 perdues (p = 0,08) : **on ne peut pas dire qu'il est meilleur**, seulement qu'il fait au moins jeu égal et répond plus vite.

## Est-ce vraiment l'apprentissage ?
Test sur 120 scènes difficiles (l'ancien RL y faisait 0) :

| | réussies | inclinaison du cube (moyenne) | calcul |
| --- | --- | --- | --- |
| ancien RL | 0 | | |
| mêmes mouvements, choisis **au hasard** | 72 | 39° | 6,3 s |
| réseau entraîné (version à 8 min d'entraînement) | **115** | 14° | 2,2 s |

Donc une grosse partie du gain vient de la **liberté** donnée au bras (avec 8 essais et le jumeau qui vérifie), et le reste de
l'**apprentissage**. C'est un point à dire honnêtement à la soutenance.

## Limites
- Il tourne un peu plus le poignet : 19 trajets sur 254 dépassent 180° au total (10 sur 194 pour l'ancien).
- Une collision pendant le mouvement sur 258. La touche E vérifie la scène *mesurée* : si la mesure est fausse,
  elle ne le voit pas. D'où la vitesse lente et les seuils de collision du robot.
- La planche est connue ici (sa carte est calculée). Pas encore testé sur de vraies photos D435 ni avec plusieurs objets.
- L'IL n'a pas eu cette liberté : comparer IL et RL ici compare aussi deux jeux de mouvements différents.

## Où est le code (`scene_3d_rl/`)
`env_libre.c` et `env_libre.py` (l'environnement), `train_rl_libre.py` (l'entraînement), `politique_libre.py` (l'utilisation),
`eval_libre.py` (la mesure), `rl_libre.pt` (le réseau).

## Commandes (PowerShell, depuis pfe_mujoco)
```powershell
python scene_3d_rl\eval_libre.py --bilan                         # le tableau ci-dessus
python scene_3d_rl\eval_libre.py --n 10                          # refaire 10 scènes
python jumeau\demo_il_rl.py --debout --politiques rl_ancien rl   # voir la différence (3 scènes)
python jumeau\jumeau_live.py --planche --politique rl            # dans le jumeau (touche M : IL / RL)
```
Réentraîner : les deux commandes utilisées, à la suite (environ 20 min de calcul en tout sur 2 cœurs, arrêtées à la main).
```powershell
python scene_3d_rl\train_rl_libre.py --pas 6e6 --yeux rl_carte_v2.pt --sortie rl_essai.pt
python scene_3d_rl\train_rl_libre.py --pas 4e6 --depart rl_essai.pt --facile 0.15 --debout 0.5 --lr 3e-4 --graine 2 --sortie rl_essai2.pt
```
La pénalité de rotation et d'inclinaison a été ajoutée entre les deux : la première commande ne redonnera pas exactement le même réseau.
