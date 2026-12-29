"""PARTIE 10 — Lance les 3 IL et les 3 RL de prise, puis les compare sur les mêmes objets. Relancer la même commande reprend après une coupure.

    python prise_rl/comparer_il_rl_prise.py                 entraîne ce qui manque (3 à la fois), puis évalue
    python prise_rl/comparer_il_rl_prise.py --essais 300 --suffixe test --n 6       petit test
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def fini(nom):
    return os.path.exists(os.path.join(HERE, nom + ".fini"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--essais", type=int, default=100000)
    ap.add_argument("--suffixe", default="eq")
    ap.add_argument("--paralleles", type=int, default=3)
    ap.add_argument("--coeurs", type=int, default=3)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    if os.name == "nt":                                    # pas de mise en veille automatique tant que ce programme tourne
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    noms, base = [], [sys.executable, "-u"]
    for g in (1, 2, 3):
        commun = ["--essais", str(a.essais), "--coeurs", str(a.coeurs)]
        noms += [(f"prise_rl_{a.suffixe}_il{g}", ["train_il_prise.py", *commun, "--graine", str(g)]),
                 (f"prise_rl_{a.suffixe}_rl{g}", ["train_prise.py", *commun, "--maj", "180", "--deforme", "--grand", "--mu-reel", "--graine", str(60 + g)])]
    attente, en_cours, essais = [x for x in noms if not fini(x[0])], [], {}
    while attente or en_cours:
        while attente and len(en_cours) < a.paralleles:
            nom, cmd = attente.pop(0)
            essais[nom] = essais.get(nom, 0) + 1
            f = open(os.path.join(HERE, nom + ".log"), "a", encoding="utf-8")
            en_cours.append(((nom, cmd), subprocess.Popen([*base, os.path.join(HERE, cmd[0]), *cmd[1:], "--sortie", nom], stdout=f, stderr=f, cwd=HERE)))
            print(time.strftime("%d/%m %H:%M"), "départ", nom, flush=True)
        time.sleep(3)
        for x in list(en_cours):
            if x[1].poll() is not None:
                en_cours.remove(x)
                print(time.strftime("%d/%m %H:%M"), "fin", x[0][0], "code", x[1].returncode, flush=True)
                if x[1].returncode == 0:
                    open(os.path.join(HERE, x[0][0] + ".fini"), "w").close()
                    gros = os.path.join(HERE, x[0][0] + "_memoire.pt.fini")       # 400 Mo, inutile une fois fini
                    if os.path.exists(gros):
                        os.remove(gros)
                elif essais[x[0][0]] < 3:
                    attente.append(x[0])
    manque = [n for n, _ in noms if not fini(n)]
    if manque:
        sys.exit(f"pas fini : {manque}")
    r = subprocess.run([*base, os.path.join(HERE, "eval_v3.py"), "--n", str(a.n), "--debut", "5000", "--mu-reel", "--coeurs", str(a.coeurs * 2), "--jeux", "simples", "reels",
                        "--modeles", *[n[9:] for n, _ in noms], "v4", "--sortie", f"resultats_il_rl_prise{'' if a.suffixe == 'eq' else '_' + a.suffixe}.json"], cwd=HERE)
    print(time.strftime("%d/%m %H:%M"), "évaluation code", r.returncode, flush=True)


if __name__ == "__main__":
    main()
