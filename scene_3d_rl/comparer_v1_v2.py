"""v1 / v2 du transport sur les mêmes scènes neuves : python scene_3d_rl/comparer_v1_v2.py 4000 rl_carte rl_carte_v2"""
import sys;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from env_carte import EnvCarte
from politique_carte import PolitiqueCarte
env=EnvCarte(1,999);env.L.ec_facile(.3)
P={m:PolitiqueCarte(m+'.pt',env=env) for m in sys.argv[2:]};R=[]
for k in range(int(sys.argv[1])):
    env.L.ec_reset(0,5*10**7+k);s=env.etat(0);r={'h':float(s['ob'][:,5].max()),'direct':bool(env.L.ec_direct(0))}
    for m,p in P.items():
        ok,e,c=p.essayer(0,10,k);r[m]=c==1;r[m+'+j']=ok;r[m+'_lon']=env.etat(0)['lon'] if ok else None;env.L.ec_retour(0)
    if k%50==49: print(f'{k+1} scènes',flush=True)
    r['ref']=env.reference(0,3000) is not None;R.append(r)
F=[r for r in R if r['ref'] or any(r[m+'+j'] for m in P)]
for nom,G in (('toutes',F),('bloqué',[r for r in F if not r['direct']]),('haut et bloqué',[r for r in F if not r['direct'] and r['h']>.3])):
    print(nom,len(G),{m+x:round(100*np.mean([r[m+x] for r in G]),1) for m in P for x in ('','+j')})
ms=list(P)
if len(ms)==2:
    print('longueur médiane (réussies par les deux)',[round(float(np.median([r[m+'_lon'] for r in F if all(r[x+'+j'] for x in ms)])),2) for m in ms])
    for x in ('','+j'): print(x,'gagnées/perdues',sum(r[ms[1]+x] and not r[ms[0]+x] for r in F),sum(r[ms[0]+x] and not r[ms[1]+x] for r in F))
