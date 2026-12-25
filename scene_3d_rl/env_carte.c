// env_carte.c : environnement RL rapide « transporter le cube a travers une scene PERCUE ».
// Politique = suite de petits deplacements de la pince (26 directions) ; entree = carte des
// hauteurs que donnerait la D435 (occlusions, bruit, portee mini). La collision est testee sur
// TOUT le bras avec MuJoCo, obstacles gonfles de MARGE (2 cm), comme expert_planche.py.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>
#ifdef _WIN32                                    // DLL Windows (compilee avec zig, voir env_carte.py)
#define API __declspec(dllexport)
#else
#define API
#endif
#define NOB 3
#define NX 28
#define NY 36
#define CELL 0.025
#define X0 0.20
#define Y0 (-0.45)
#define PAS 0.06
#define NACT 26
#define NVEC 27
#define MAXPAS 30
#define MARGE 0.02
static const double PL[3] = {-0.0369, -0.0062, 0.0178};
static double red_z(double x, double y) { return PL[0]*x + PL[1]*y + PL[2]; }
typedef struct { double x, y, yaw, hx, hy, h; } Ob;            // boite posee sur la table (demi-tailles, hauteur)
typedef struct {
  mjData* d; mjModel m; uint64_t s; int n_ob; Ob ob[NOB];
  double q[7], p[3], R[9], qb[7], but[3], ang; float carte[2*NX*NY];
  int pas; double lon; int n_traj; double traj[(MAXPAS+3)*7];
} Env;
static mjModel* M; static Env* E; static int N;
static int qa[7], da[7], f1, f2, cq, site, cube_g, *gr, *gt; static double lo[7], hi[7], home[7], Rbas[9];
static double cam_p[3], cam_R[9]; static int ng_rob, *rob; static int og[NOB], om[NOB]; static double FACILE = 0.3; static int SANS_TABLE = 0;

static uint64_t nx(uint64_t* s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
static double U(uint64_t* s, double a, double b) { return a + (b-a) * ((nx(s) >> 11) * (1.0/9007199254740992.0)); }
static double G(uint64_t* s) { double u = U(s,1e-12,1), v = U(s,0,1); return sqrt(-2*log(u))*cos(2*mjPI*v); }

static void fk(mjData* d, const double* q, double larg) {
  for (int i=0;i<7;i++) d->qpos[qa[i]] = q[i];
  d->qpos[f1] = d->qpos[f2] = larg/2; mj_kinematics(M, d);
}
// moindres carres amortis, garde la posture du coude (rappel leger vers q initial)
static int ik(mjData* d, const double* pb, const double* Rb, double* q, int iters) {
  static _Thread_local double *jp=0,*jr=0; if(!jp){jp=malloc(sizeof(double)*3*M->nv);jr=malloc(sizeof(double)*3*M->nv);}
  double q0[7]; memcpy(q0,q,sizeof q0);
  for (int it=0; it<=iters; it++) {
    fk(d,q,0.04); const double *p=d->site_xpos+3*site,*R=d->site_xmat+9*site; double e[6];
    for(int i=0;i<3;i++) e[i]=pb[i]-p[i]; e[3]=e[4]=e[5]=0;
    for(int c=0;c<3;c++){double a[3]={R[c],R[3+c],R[6+c]},b[3]={Rb[c],Rb[3+c],Rb[6+c]},x[3];mju_cross(x,a,b);for(int i=0;i<3;i++)e[3+i]+=0.5*x[i];}
    if (mju_norm(e,3)<5e-4 && mju_norm(e+3,3)<3e-3) return 1;
    if (it==iters) return 0;
    mj_comPos(M,d); mj_jacSite(M,d,jp,jr,site); double J[42],A[36],y[6],r[7],Jr[6];
    for(int i=0;i<3;i++)for(int k=0;k<7;k++){J[i*7+k]=jp[i*M->nv+da[k]];J[(i+3)*7+k]=jr[i*M->nv+da[k]];}
    mju_mulMatMatT(A,J,J,6,7,6); for(int i=0;i<6;i++)A[i*7]+=1e-4; mju_cholFactor(A,6,1e-12);
    for(int k=0;k<7;k++) r[k]=0.05*(q0[k]-q[k]); r[6]=0;
    mju_mulMatVec(Jr,J,r,6,7); for(int i=0;i<6;i++)e[i]-=Jr[i];
    mju_cholSolve(y,A,e,6); double dq[7],mx=0; mju_mulMatTVec(dq,J,y,6,7);
    for(int k=0;k<7;k++){dq[k]+=r[k]; if(fabs(dq[k])>mx)mx=fabs(dq[k]);}
    double g=mx>0.2?0.2/mx:1; for(int k=0;k<7;k++) q[k]=mju_clip(q[k]+g*dq[k],lo[k],hi[k]);
  }
  return 0;
}
static int libre(Env* e, const double* q) {
  mjData* d=e->d; fk(d,q,0.04);
  const double *p=d->site_xpos+3*site,*R=d->site_xmat+9*site; double quat[4]; mju_mat2Quat(quat,R);
  for(int i=0;i<3;i++) d->qpos[cq+i]=p[i]+0.005*R[3*i+2];
  for(int i=0;i<4;i++) d->qpos[cq+3+i]=quat[i];
  mj_kinematics(M,d); mj_collision(M,d);
  for(int i=0;i<d->ncon;i++){ int a=d->contact[i].geom1,b=d->contact[i].geom2; double dist=d->contact[i].dist;
    int ra=gr[a],rb=gr[b]; // 1 bras, 2 doigt, 3 cube tenu
    if(!ra&&!rb) continue; if((ra==3&&rb==2)||(rb==3&&ra==2)) continue;
    int o=ra?b:a; if(ra&&rb){ if(dist<0) return 0; } else if(gt[o]&&!SANS_TABLE){ if(dist<0.01) return 0; } }
  for(int k=0;k<e->n_ob;k++){ int g=og[k];
    Ob* o=&e->ob[k]; double ro=sqrt((o->hx+MARGE)*(o->hx+MARGE)+(o->hy+MARGE)*(o->hy+MARGE)+(o->h/2+MARGE)*(o->h/2+MARGE));
    // la boite de cet env : distance exacte a la boite orientee, via sphere puis GJK
    for(int r=0;r<ng_rob;r++){ const double* x=d->geom_xpos+3*rob[r]; double cc[3]={o->x,o->y,red_z(o->x,o->y)+o->h/2};
      if(mju_dist3(x,cc)>ro+M->geom_rbound[rob[r]]) continue;
      if(mj_geomDistance(&e->m,d,g,rob[r],0.02,0)<=0) return 0; } }
  return 1;
}
static int seg(Env* e,const double* a,const double* b,double fin){ double mx=0; for(int k=0;k<7;k++)mx=mju_max(mx,fabs(a[k]-b[k]));
  int n=(int)ceil(mx/fin); for(int i=1;i<=n;i++){double q[7];for(int k=0;k<7;k++)q[k]=a[k]+(b[k]-a[k])*i/n; if(!libre(e,q))return 0;} return 1; }
static double dmax(const double*a,const double*b){double m=0;for(int k=0;k<7;k++)m=mju_max(m,fabs(a[k]-b[k]));return m;}

static double dist_ob(const Ob* o,double x,double y){ double dx=x-o->x,dy=y-o->y,c=cos(o->yaw),s=sin(o->yaw);
  double u=mju_max(fabs(c*dx+s*dy)-o->hx,0),v=mju_max(fabs(-s*dx+c*dy)-o->hy,0); return sqrt(u*u+v*v); }
// carte des hauteurs vue par la D435 depuis la pose perchee : lancer de rayons (table + boites)
static void carte(Env* e, double bruit){ float* H=e->carte; for(int i=0;i<NX*NY;i++){H[i]=-1;H[NX*NY+i]=1;}
  const int W=213,L=120; double f=0.5/tan(43.24*mjPI/360); // focale en hauteurs d'image
  double dc[3]={0,0,0}; if(bruit>0) for(int i=0;i<3;i++) dc[i]=0.002*G(&e->s);
  for(int j=0;j<L;j++)for(int i=0;i<W;i++){ double v[3]={(i+0.5-W/2.0)/L/f,-(j+0.5-L/2.0)/L/f,-1},w[3]; mju_mulMatVec3(w,cam_R,v);
    double den=w[2]-PL[0]*w[0]-PL[1]*w[1], t=(red_z(cam_p[0],cam_p[1])-cam_p[2])/den; if(!(t>0)) t=1e9;
    for(int k=0;k<e->n_ob;k++){Ob*o=&e->ob[k];double c=cos(o->yaw),s=sin(o->yaw),z0=red_z(o->x,o->y),dx=cam_p[0]-o->x,dy=cam_p[1]-o->y;
      double pc[3]={c*dx+s*dy,-s*dx+c*dy,cam_p[2]-z0-o->h/2},dd[3]={c*w[0]+s*w[1],-s*w[0]+c*w[1],w[2]},hh[3]={o->hx,o->hy,o->h/2},a=0,b=1e9;int ok=1;
      for(int m=0;m<3&&ok;m++){ if(fabs(dd[m])<1e-9){if(fabs(pc[m])>hh[m])ok=0;continue;} double t1=(-hh[m]-pc[m])/dd[m],t2=(hh[m]-pc[m])/dd[m]; if(t1>t2){double q=t1;t1=t2;t2=q;} a=mju_max(a,t1);b=mju_min(b,t2); if(a>b)ok=0;}
      if(ok&&a<t) t=a; }
    if(t<0.28||t>3) continue; // portee mini de la D435
    if(bruit>0){ if(U(&e->s,0,1)<0.02) continue; t+=bruit*0.003*t*t*G(&e->s); }
    double x=cam_p[0]+dc[0]+t*w[0],y=cam_p[1]+dc[1]+t*w[1],z=cam_p[2]+dc[2]+t*w[2]; int a=(int)floor((x-X0)/CELL),b=(int)floor((y-Y0)/CELL);
    if(a<0||a>=NX||b<0||b>=NY) continue; float h=(float)(z-red_z(x,y)); if(h<0.012f)h=0; int id=a*NY+b; if(h>H[id])H[id]=h; H[NX*NY+id]=0; }
  for(int i=0;i<NX*NY;i++) if(H[i]<0) H[i]=0; }

static void poser(Env* e){ mjData*d=e->d;
  for(int k=0;k<e->n_ob;k++){Ob*o=&e->ob[k];double*z=e->m.geom_size+3*og[k];z[0]=o->hx+MARGE;z[1]=o->hy+MARGE;z[2]=o->h/2+MARGE;e->m.geom_rbound[og[k]]=mju_norm3(z);}
  for(int k=0;k<NOB;k++){int m=om[k];
    if(k<e->n_ob){Ob*o=&e->ob[k];d->mocap_pos[3*m]=o->x-PL[0]*o->h/2;d->mocap_pos[3*m+1]=o->y-PL[1]*o->h/2;d->mocap_pos[3*m+2]=red_z(o->x,o->y)+o->h/2;} // perpendiculaire a la table inclinee
    else {d->mocap_pos[3*m]=0;d->mocap_pos[3*m+1]=0;d->mocap_pos[3*m+2]=-5-k;}
    double yw=k<e->n_ob?e->ob[k].yaw:0; double qi[4]={1,PL[1]/2,-PL[0]/2,0},qz[4]={cos(yw/2),0,0,sin(yw/2)};mju_normalize4(qi);mju_mulQuat(d->mocap_quat+4*m,qi,qz);} }

static void Rz(double a,double*R){double c=cos(a),s=sin(a),Z[9]={c,-s,0,s,c,0,0,0,1};mju_mulMatMat(R,Z,Rbas,3,3,3);}
static void tirer_ob(Env*e,Ob*o,const double*c,const double*t,int chemin){ uint64_t*s=&e->s; double r=U(s,0,1);
  if(r<0.4){ int po=(int)U(s,0,3); if(po==0){o->hx=.2679;o->hy=.05;o->h=.03;} else if(po==1){o->hx=.2679;o->hy=.015;o->h=.10;} else {o->hx=.05;o->hy=.015;o->h=.5358;} }
  else {o->hx=U(s,.02,.12);o->hy=U(s,.02,.12);o->h=U(s,0,1)<.5?U(s,.03,.20):U(s,.20,.50);}
  if(chemin){double k=U(s,.35,.65);o->x=c[0]+k*(t[0]-c[0])+.02*G(s);o->y=c[1]+k*(t[1]-c[1])+.02*G(s);o->yaw=atan2(t[1]-c[1],t[0]-c[0])+mjPI/2+.35*G(s);}
  else {o->x=U(s,.30,.85);o->y=U(s,-.45,.40);o->yaw=U(s,0,mjPI);} }

static int reset(Env* e){ uint64_t*s=&e->s; for(int es=0;es<400;es++){ double c[2]={U(s,.40,.68),U(s,-.25,.25)},t[2]={U(s,.40,.68),U(s,-.25,.25)};
    if(hypot(c[0]-t[0],c[1]-t[1])<.15) continue; e->n_ob=1+(int)U(s,0,NOB); int ch=U(s,0,1)<.65,ok=1;
    for(int k=0;k<e->n_ob&&ok;k++){Ob*o=&e->ob[k];tirer_ob(e,o,c,t,k==0&&ch); if(dist_ob(o,c[0],c[1])<.075||dist_ob(o,t[0],t[1])<.075||dist_ob(o,0,0)<.28)ok=0;}
    if(!ok) continue;
    poser(e); e->ang=U(s,-mjPI/4,mjPI/4)+(U(s,0,1)<.3?(U(s,0,1)<.5?-1:1)*mjPI/2:0); Rz(e->ang,e->R);
    e->p[0]=c[0];e->p[1]=c[1];e->p[2]=red_z(c[0],c[1])+.085;
    if(U(s,0,1)<.35){e->p[0]=U(s,.33,.62);e->p[1]=U(s,-.28,.28);e->p[2]=U(s,.25,.62);} // phase d'approche : depart en hauteur
    e->but[0]=t[0];e->but[1]=t[1];e->but[2]=red_z(t[0],t[1])+.0855;
    for(int k=0;k<7;k++)e->q[k]=home[k]+U(s,-.3,.3)*(k<4); e->q[6]=mju_clip(home[6]-e->ang,lo[6],hi[6]);
    if(!ik(e->d,e->p,e->R,e->q,80)||!libre(e,e->q)) continue; memcpy(e->qb,e->q,56);
    if(!ik(e->d,e->but,e->R,e->qb,80)||!libre(e,e->qb)) continue;
    if(FACILE<1&&U(s,0,1)>FACILE&&seg(e,e->q,e->qb,.04)) continue; // garder une part seulement des scenes ou tout droit suffit
    e->pas=0;e->lon=0;e->n_traj=1;memcpy(e->traj,e->q,56); carte(e,1.0); return 1; } return 0; }

static void dir(int a,double*v){ if(a<24){double g=(a%8)*mjPI/4;v[0]=PAS*cos(g);v[1]=PAS*sin(g);v[2]=(a/8-1)*PAS;} else {v[0]=v[1]=0;v[2]=a==24?PAS:-PAS;} }
static double pot(Env*e){ return mju_dist3(e->p,e->but); }
// 0 continue, 1 reussi, 2 collision, 3 temps ecoule, 4 impossible (IK) mais continue
static int avancer(Env* e,int a,double* cout,double fin){ double v[3],p[3],q[7]; dir(a,v); for(int i=0;i<3;i++)p[i]=e->p[i]+v[i];
  double zb=red_z(p[0],p[1])+.055; if(p[2]<zb)p[2]=zb; memcpy(q,e->q,56); e->pas++; *cout=0;
  if(p[2]>.80||!ik(e->d,p,e->R,q,30)||dmax(q,e->q)>.8) return e->pas>=MAXPAS?3:4;
  if(!seg(e,e->q,q,fin)) return 2;
  *cout=dmax(q,e->q); memcpy(e->q,q,56);memcpy(e->p,p,24);memcpy(e->traj+7*e->n_traj++,q,56);
  if(hypot(e->p[0]-e->but[0],e->p[1]-e->but[1])<.10&&fabs(e->p[2]-e->but[2])<.13){ memcpy(q,e->q,56);
    if(ik(e->d,e->but,e->R,q,40)&&dmax(q,e->q)<1.0&&seg(e,e->q,q,fin)){*cout+=dmax(q,e->q);memcpy(e->q,q,56);memcpy(e->traj+7*e->n_traj++,q,56);e->lon+=*cout;return 1;} }
  e->lon+=*cout; return e->pas>=MAXPAS?3:0; }
static void vec(Env*e,float*v){ int n=0; for(int i=0;i<3;i++)v[n++]=e->p[i]; for(int i=0;i<3;i++)v[n++]=e->but[i]; for(int i=0;i<3;i++)v[n++]=3*(e->but[i]-e->p[i]);
  v[n++]=cos(e->ang);v[n++]=sin(e->ang);v[n++]=e->pas/(float)MAXPAS; for(int k=0;k<7;k++)v[n++]=e->q[k]-home[k]; for(int k=0;k<7;k++)v[n++]=e->qb[k]-e->q[k];
  v[n++]=(e->p[2]-red_z(e->p[0],e->p[1])); }

API void ec_init(const char* f,int n,uint64_t seed,const int* ids,const double* reels,const int* rg,const int* tg,int nr,const int* rl,const int* obg){
  char er[500]; M=mj_loadModel(f,0); (void)er; N=n; E=calloc(n,sizeof(Env));
  for(int i=0;i<7;i++){qa[i]=ids[i];da[i]=ids[7+i];lo[i]=reels[i];hi[i]=reels[7+i];home[i]=reels[14+i];} f1=ids[14];f2=ids[15];cq=ids[16];site=ids[17];cube_g=ids[18];
  memcpy(Rbas,reels+21,72);memcpy(cam_p,reels+30,24);memcpy(cam_R,reels+33,72);
  gr=malloc(4*M->ngeom);gt=malloc(4*M->ngeom);memcpy(gr,rg,4*M->ngeom);memcpy(gt,tg,4*M->ngeom);ng_rob=nr;rob=malloc(4*nr);memcpy(rob,rl,4*nr);
  for(int k=0;k<NOB;k++){og[k]=obg[k];om[k]=M->body_mocapid[M->geom_bodyid[og[k]]];}
  for(int i=0;i<n;i++){E[i].d=mj_makeData(M);E[i].m=*M;E[i].m.geom_size=malloc(24*M->ngeom);memcpy(E[i].m.geom_size,M->geom_size,24*M->ngeom);
    E[i].m.geom_rbound=malloc(8*M->ngeom);memcpy(E[i].m.geom_rbound,M->geom_rbound,8*M->ngeom);E[i].s=seed*1000003ULL+7919ULL*i+88172645463325252ULL;for(int k=0;k<20;k++)nx(&E[i].s);} }

// configuration loin des objets (table ignoree) : pour les segments verticaux de prise et de depose
API int ec_loin_objets(int i,const double*q){SANS_TABLE=1;int r=libre(&E[i],q);SANS_TABLE=0;return r;}
API void ec_facile(double f){FACILE=f;}
API void ec_reset(int i,uint64_t graine){ if(graine){E[i].s=graine*2654435761ULL+88172645463325252ULL;for(int k=0;k<20;k++)nx(&E[i].s);} reset(&E[i]); }
API void ec_obs(float* c,float* v){ for(int i=0;i<N;i++){memcpy(c+i*2*NX*NY,E[i].carte,sizeof E[i].carte);vec(&E[i],v+i*NVEC);} }
// un pas de tous les envs ; recompense = progres vers le but - longueur articulaire ; reset automatique
API void ec_pas(const int* a,float* r,uint8_t* fin,uint8_t* code,float* c,float* v,float* lon,double gamma){
  #pragma omp parallel for schedule(dynamic,4)
  for(int i=0;i<N;i++){Env*e=&E[i];double co,p0=pot(e);int k=avancer(e,a[i],&co,0.04);
    double rr=-0.05-0.25*co+(k==4?-0.15:0); int f=k==1||k==2||k==3; rr+=3.0*((f?0:-gamma*pot(e))+p0); if(k==1)rr+=5;if(k==2)rr-=3;
    r[i]=rr;fin[i]=f;code[i]=k;lon[i]=e->lon; if(f)reset(e); memcpy(c+i*2*NX*NY,e->carte,sizeof e->carte);vec(e,v+i*NVEC);} }
API int ec_un(int i,int a,double fin){double c;return avancer(&E[i],a,&c,fin);}
API int ec_traj(int i,double* t){memcpy(t,E[i].traj,56*E[i].n_traj);return E[i].n_traj;}
API void ec_etat(int i,double* o){Env*e=&E[i];memcpy(o,e->p,24);memcpy(o+3,e->but,24);o[6]=e->lon;o[7]=e->n_ob;o[8]=e->ang;for(int k=0;k<NOB;k++)memcpy(o+9+6*k,&e->ob[k],48);memcpy(o+27,e->q,56);memcpy(o+34,e->qb,56);}
API int ec_libre(int i,const double* q){return libre(&E[i],q);}
API int ec_seg(int i,const double*a,const double*b,double f){return seg(&E[i],a,b,f);}
// remet l'env i au depart de son episode (memes scene et carte)
API void ec_retour(int i){Env*e=&E[i];memcpy(e->q,e->traj,56);fk(e->d,e->q,.04);memcpy(e->p,e->d->site_xpos+3*site,24);e->pas=0;e->lon=0;e->n_traj=1;}
// scene imposee : boites, depart q, but q ; R = orientation de pince (lacet ang). 0 si depart ou but en collision
API int ec_scene(int i,int n,const double* ob,const double* q0,const double* qb,double ang,double bruit){Env*e=&E[i];e->n_ob=n;memcpy(e->ob,ob,48*n);poser(e);e->ang=ang;Rz(ang,e->R);
  memcpy(e->qb,qb,56);fk(e->d,qb,.04);memcpy(e->but,e->d->site_xpos+3*site,24);memcpy(e->q,q0,56);fk(e->d,q0,.04);memcpy(e->p,e->d->site_xpos+3*site,24);
  e->pas=0;e->lon=0;e->n_traj=1;memcpy(e->traj,q0,56);carte(e,bruit);return libre(e,q0)&&libre(e,qb);}
// reference : recherche A* (gourmande) sur les memes actions. Renvoie 1 si un chemin existe, longueur dans *lon
typedef struct{double q[7],p[3];float g,f;int ferme;}Noeud;
API int ec_ref(int i,int maxn,double* lon,double* tr,int* ntr){Env*e=&E[i];Noeud*T=malloc(sizeof(Noeud)*(maxn+30));int*par=malloc(4*(maxn+30));int n=1,exp=0,ok=0;
  memcpy(T[0].q,e->q,56);memcpy(T[0].p,e->p,24);T[0].g=0;T[0].f=mju_dist3(e->p,e->but);T[0].ferme=0;par[0]=-1; double q0[7],p0[3];memcpy(q0,e->q,56);memcpy(p0,e->p,24);
  while(n<maxn&&exp<maxn){int b=-1;for(int k=0;k<n;k++)if(!T[k].ferme&&(b<0||T[k].f<T[b].f))b=k; if(b<0)break;T[b].ferme=1;exp++;
    for(int a=0;a<NACT&&!ok;a++){double v[3];dir(a,v);double x=T[b].p[0]+v[0],y=T[b].p[1]+v[1],z=mju_max(T[b].p[2]+v[2],red_z(x,y)+.055);int dj=0;for(int k=0;k<n;k++)if(fabs(T[k].p[0]-x)+fabs(T[k].p[1]-y)+fabs(T[k].p[2]-z)<.035){dj=1;break;} if(dj)continue;
      memcpy(e->q,T[b].q,56);memcpy(e->p,T[b].p,24);e->pas=0;e->lon=0;e->n_traj=1;double co;int k=avancer(e,a,&co,.04); if(k!=0&&k!=1)continue;
      memcpy(T[n].q,k==1?e->traj+7:e->q,56);memcpy(T[n].p,e->p,24);T[n].g=T[b].g+e->lon;T[n].f=T[n].g+2.5*mju_dist3(e->p,e->but);T[n].ferme=0;par[n]=b;n++;
      if(k==1){ok=1;*lon=T[n-1].g;int c=0,j=n-1;while(j>=0){c++;j=par[j];}*ntr=c+1;j=n-1;for(int m=c-1;m>=0;m--){memcpy(tr+7*m,T[j].q,56);j=par[j];}memcpy(tr+7*c,e->q,56);} } if(ok)break;}
  memcpy(e->q,q0,56);memcpy(e->p,p0,24);e->pas=0;e->lon=0;e->n_traj=1;memcpy(e->traj,q0,56);free(T);free(par);return ok;}
// remplace la carte des hauteurs de l'env i par une carte REELLE (D435) ; les boites restent pour les collisions
API void ec_carte_poser(int i,const float* c){memcpy(E[i].carte,c,sizeof E[i].carte);}
API int ec_direct(int i){Env*e=&E[i];return seg(e,e->q,e->qb,.01);}
