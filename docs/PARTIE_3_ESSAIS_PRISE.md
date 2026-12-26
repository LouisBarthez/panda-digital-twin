# Partie 3 : essais réels de prise d'objets

## La question
Sur le vrai robot, la prise choisie par **RL + jumeau** marche-t-elle mieux que la prise **au centre** de l'objet (une règle
simple, sans apprentissage) ? En simulation : 63 % contre 55 % sur de vrais objets scannés jamais vus (main seule).

## Ce que fait le script
`prise_rl/essai_prise.py` : photo D435 → prise choisie → 20 essais dans le jumeau → **tu tapes « oui »** → robot → tu notes le résultat.
- Les deux méthodes passent sur le même objet, même position, ordre tiré au sort.
- Un essai refusé par le jumeau compte comme un échec de la méthode. Pour la prise au centre, refus seulement si le bras ne
  peut pas y aller ou si la main appuie sur l'objet ; le RL doit en plus réussir 80 % des essais dans le jumeau.
- Tout est noté dans `prise_rl/essais/journal.csv` (s'ouvre dans Excel), avec la photo et la trajectoire.

## Protocole
1. **6 objets**, 4 paires chacun = 48 essais. Changer l'objet de place et de sens entre deux paires, pas dans une paire.
2. Bien reposé = debout, à moins de 2 cm de l'endroit prévu.
3. Ne pas changer les réglages au milieu de la série.
4. Avec si peu d'essais, seul un gros écart sera visible (par exemple 6 paires gagnées à 0). Sinon, on dit « pas de différence montrée ».

## Choisir les objets
Moins de 7 cm de large d'un côté, 5 à 30 cm de haut, moins de 700 g, incassables, ni transparents ni brillants (la D435 les voit mal).
Proposition : le spray (déjà scanné), une boîte en carton, un gobelet en plastique, un rouleau de scotch large, une petite
bouteille opaque vide, une pièce imprimée en 3D. Scanner chaque objet avant (`jumeau_3d.py --scanner-nouveaux`).

## Commandes
```powershell
# à la maison, sans robot : même déroulé, le jumeau joue le robot
python prise_rl\essai_prise.py --simuler scene_3d\scans\2026-11-27_18-01-12\vue_00.npz --nom spray

# au labo (serveur_robot.py lancé sur l'Ubuntu, installé comme dans la partie 1)
python prise_rl\essai_prise.py --ip <IP> --nom spray --au-dessus --vitesse 0.05   # va au-dessus, ne prend rien
python prise_rl\essai_prise.py --ip <IP> --nom spray --vitesse 0.05               # première vraie prise
python prise_rl\essai_prise.py --ip <IP> --nom spray --paires 4                   # la série, vitesse 0.1
python prise_rl\essai_prise.py --bilan                                            # le tableau
```

## Ce qui a été vérifié, et pas
- Déroulé complet avec le vrai serveur et un faux robot, photo réelle du spray : les deux essais passent et sont notés.
- Spray dans le jumeau, trajectoire continue : RL + jumeau 20/20 bien reposé, centre 1/20 (tenu 20/20, mais reposé à environ 26 mm).
  Un seul objet, une seule photo : ça ne prouve rien pour les autres.
- Le 23/12, avant le recalage de l'objet et la trajectoire continue, la prise au centre faisait 11/12 : le résultat change
  beaucoup avec de petits détails du jumeau. Il n'est pas assez sûr pour trancher, d'où les essais réels.
- **Pas testé** : la caméra en direct dans ce script, et le robot.

## À voir avec le tuteur à la rentrée
1. D'accord pour des contacts avec des objets quelconques, force de prise 20 N ?
2. D'accord pour le nouveau programme de trajectoire continue (partie 1) ?
3. Ces 6 objets et ce critère lui conviennent ?
4. Est-ce bien la prise d'objets qu'il veut comme sujet principal du RL ?
