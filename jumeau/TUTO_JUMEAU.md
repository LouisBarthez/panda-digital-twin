# Tuto : lancer le jumeau numérique

## 0. Avant de commencer
- Partage de connexion du téléphone activé.
- Windows **et** Ubuntu connectés dessus (pas eduroam : il bloque la liaison entre les deux PC).
- Robot allumé, freins débloqués dans Desk, dispositif d'activation en main.
- Le bras dans une pose qui ne cache ni le cube ni la cible à la webcam. Il revient dans cette pose à la fin.

## 1. Ubuntu : le serveur du robot
```bash
python3 ~/dependencies/jumeau/serveur_robot.py --confirmer
```
- Il affiche son **IP Wi-Fi** : note-la.
- Avec `--confirmer`, le robot ne bouge qu'après Entrée dans ce terminal. Sans l'option, il part dès la touche R.

## 2. Windows : recaler la webcam (en début de séance)
PowerShell, dans `C:\Users\louis\pfe_mujoco`, venv activé (`.\venv\Scripts\Activate.ps1`) :
```powershell
python perception/recaler_webcam.py
```
- Le tag doit être dégagé.
- Si la webcam a été débranchée, lance d'abord `python perception/webcam_index.py`.

## 3. Windows : le jumeau
```powershell
python jumeau/jumeau_live.py --robot 10.254.79.65
```
⚠️ Remplace `10.254.79.65` par l'IP affichée par le serveur à l'étape 1 (avec le même téléphone, c'est en général la même).
Sans `--robot`, tu as la simulation seule.
Si la ligne « Robot » affiche `getaddrinfo failed`, l'adresse tapée n'est pas une IP valide.

Clique sur la fenêtre « Jumeau », puis :

| Touche | Action |
|---|---|
| **E** | l'expert joue le pick-and-place dans MuJoCo |
| **R** | le vrai robot rejoue la même trajectoire (seulement après « SIMULATION OK ») |
| **L** | retour à la vue en direct |
| **V** | démarrer / arrêter la vidéo réel \| jumeau (`jumeau/videos/`) |
| **C** | changer la vue du jumeau dans la vidéo |
| **Q** | quitter |

Dans le viewer MuJoCo, les flèches gauche/droite changent de caméra.

**À vérifier avant E** : « STABLE » sur la ligne Détection, et « écart pince sim/réel » proche de 0 mm.

Les résultats de chaque essai sont dans `jumeau/essais_reels.json` et `jumeau/essais_img/`.

## Si ça coince
- **Robot « en attente » ou timeout** : un des deux PC est retombé sur eduroam. Vérifie l'IP avec `ipconfig` sur le Windows et `ip -4 addr show wlp2s0` sur l'Ubuntu.
- **E refusé** : le message dit ce qui bouge. Ne touche à rien pendant 2 s.
- **R refusé** : la scène ou le robot a bougé depuis la simulation. Refais E.
