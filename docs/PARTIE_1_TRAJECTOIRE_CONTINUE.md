# Partie 1 : trajectoire continue

## Le problème
Le trajet est une liste de points de passage. Chaque point était un mouvement séparé : le robot démarrait, freinait,
s'arrêtait, repartait. Environ 9 arrêts par pick-and-place.

## L'idée
Trois arrêts suffisent : prendre, lâcher, finir. Entre deux arrêts, un seul mouvement lisse.
1. **Arrondir** les coins du trajet.
2. **Minuter** : aller aussi vite que permis et freiner avant les virages, comme une voiture.
3. **Lisser** pour que l'accélération ne saute pas.
4. **Revérifier les collisions** sur la courbe. Si un coin arrondi touche, on l'arrondit moins ; au pire on s'y arrête.

Le jumeau et le robot calculent la même courbe entre les points (un point toutes les 20 ms).

## Où est le code
| Fichier | Rôle |
| --- | --- |
| `common/trajectoire.py` | les 4 étapes ci-dessus |
| `jumeau/planif_planche.py` | `CONTINU = True` : remplace les points de passage (`False` = comme avant) |
| `ubuntu/serveur_robot.py` | refuse une trajectoire trop rapide ou qui ne part pas du bon endroit |
| `ubuntu/jumeau_robot.cpp` | joue la courbe à 1 kHz ; si la prise rate, rouvre et remonte |

## Mesures (simulation)
| 55 scènes avec la planche | avant | continu |
| --- | --- | --- |
| réussies | 54 | 54 |
| arrêts (médiane) | 9 | 3 |
| durée estimée sur le robot, vitesse 0.1 | 31 s | 25 s |

- Auto-test sur 200 trajets : vitesse et accélération dans les limites (1 % de dépassement au pire sur l'accélération choisie, très en dessous de celle du Panda).
- Le programme C++ compile avec libfranka 0.8.0. Joué sur un **faux robot** (un programme qui refuse ce que le Panda
  refuserait), il suit exactement la courbe du jumeau.
- **Corrigé le 26/12 après un essai de Louis (scène 1001)** : le nouveau RL y bougeait encore par à-coups. La vérification
  de la courbe demandait 20 mm de marge à la planche là où le trajet avait été accepté avec 15 mm (près de la prise et de la
  dépose) : tout repassait en points avec arrêts. Les deux vérifications utilisent maintenant la même marge. Et si un petit
  bout ne passe vraiment pas, lui seul garde ses arrêts. Trajets concernés : 17 sur 911 ; 16 rejoués : 3 à 5 arrêts au
  lieu de 10 environ, tous réussis.
- **Le jumeau rejoue 3 fois plus vite que le robot** pour ne pas attendre, et le cube glisse alors un peu plus : scène 1001,
  14 mm de la cible en accéléré, 4,8 mm à la vitesse du robot (en simulation).

## Installer sur l'Ubuntu (hôte, `mea@`)
Il faut changer les deux fichiers ensemble : le nouveau serveur a besoin du nouveau programme.
```bash
cd ~/dependencies
cp jumeau/serveur_robot.py jumeau/serveur_robot_avant_continu.py
cp libfranka-0.8.0/examples/jumeau_robot.cpp jumeau/jumeau_robot_avant_continu.cpp
B=https://raw.githubusercontent.com/LouisBarthez/panda-digital-twin/travail-en-cours/ubuntu
curl -fL $B/serveur_robot.py -o jumeau/serveur_robot.py
curl -fL $B/jumeau_robot.cpp -o libfranka-0.8.0/examples/jumeau_robot.cpp
cd libfranka-0.8.0/build && cmake --build . -j1 --target jumeau_robot
python3 ~/dependencies/jumeau/serveur_robot.py --confirmer
```

## Premier essai
Sans planche, à vitesse 0.05 (Windows) : `python jumeau\jumeau_live.py --robot <IP> --vitesse 0.05`, puis E, puis R.
Regarder : aucun arrêt entre la prise et la dépose, pas de vibration. Ensuite 0.1, puis avec la planche.
