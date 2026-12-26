// env_libre.c : PARTIE 2, version « bras libre » de env_carte.c (approche du cube ET transport).
// Ce qui change par rapport a env_carte.c :
//   - 35 mouvements au lieu de 26 : deplacer la pince (26), la tourner (2), l'incliner (4), changer le coude (2),
//     aller tout droit vers la posture finale (1) ;
//   - depart = vraie posture du bras (pince pas forcement droite) ; cube tenu seulement pendant le transport ;
//   - un mouvement qui toucherait est REFUSE par le jumeau et interdit jusqu'au prochain deplacement
//     (masque), au lieu de terminer l'essai.
// Carte des hauteurs D435 et test de collision de tout le bras : comme env_carte.c (marge 2 cm ; 1,5 cm tout
// pres de la prise et de la depose, comme le planificateur).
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
#define NACT 35
#define NVEC 35
#define MAXPAS 40
#define MARGE 0.02
static const double PL[3] = {-0.0369, -0.0062, 0.0178};
static double red_z(double x, double y) { return PL[0]*x + PL[1]*y + PL[2]; }
typedef struct { double x, y, yaw, hx, hy, h; } Ob;            // boite posee sur la table (demi-tailles, hauteur)
typedef struct {
  mjData* d; mjModel m; uint64_t s; int n_ob; Ob ob[NOB];
  double q[7], p[3], R[9], qb[7], but[3], ang; float carte[2*NX*NY];
  int pas; double lon; int n_traj; double traj[(MAXPAS+3)*7];
  int tenu; double cube[2], Rb[9], q0[7], p0[3]; uint8_t interdit[NACT]; double extra;
  int obj; double oh[3],oc[3],ol,haut,R0[9];                  // objet tenu quelconque (PARTIE 6) : demi-tailles, centre et lacet dans la pince ; obj = 0 : cube
} Env;
static mjModel* M; static Env* E; static int N;
static int qa[7], da[7], f1, f2, cq, site, cube_g, *gr, *gt; static double lo[7], hi[7], home[7], Rbas[9];
static double cam_p[3], cam_R[9]; static int ng_rob, *rob; static int og[NOB], om[NOB]; static double FACILE = 0.3;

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
static double dmax(const double*a,const double*b){double m=0;for(int k=0;k<7;k++)m=mju_max(m,fabs(a[k]-b[k]));return m;}
// dessous de l'objet tenu, sous le centre des doigts (cube : 2,5 cm)
static double pend(const Env*e){ return e->obj?e->oc[2]+e->oh[2]:.025; }
static void pose_obj(Env*e,const double*p,const double*R,double*x,double*Ro){ double c=cos(e->ol),s=sin(e->ol),Z[9]={c,-s,0,s,c,0,0,0,1}; mju_mulMatVec3(x,R,e->oc); for(int i=0;i<3;i++)x[i]+=p[i]; mju_mulMatMat(Ro,R,Z,3,3,3); }
static double RED0=.198;                                                       // table blanche (z = 0) avant ce x
static int libre(Env* e, const double* q) {
  mjData* d=e->d; fk(d,q,e->tenu?0.04:0.08);
  if(e->obj){ double x[3],Ro[9],quat[4];                                       // objet tenu, ou encore pose a sa place (approche)
    if(e->tenu) pose_obj(e,d->site_xpos+3*site,d->site_xmat+9*site,x,Ro);
    else { int dep=e->haut<0; const double*b=dep?e->p0:e->but; double g[3]={b[0],b[1],b[2]-fabs(e->haut)}; pose_obj(e,g,dep?e->R0:e->Rb,x,Ro); }
    mju_mat2Quat(quat,Ro); memcpy(d->qpos+cq,x,24); memcpy(d->qpos+cq+3,quat,32);
    if(e->tenu) for(int k=0;k<8;k++){ double v[3]={(k&1?1:-1)*e->oh[0],(k&2?1:-1)*e->oh[1],(k&4?1:-1)*e->oh[2]},w[3]; mju_mulMatVec3(w,Ro,v); double X=x[0]+w[0],Y=x[1]+w[1],Z=x[2]+w[2]; if(Z<(X<RED0?mju_max(0,red_z(X,Y)):red_z(X,Y))+.01) return 0; } }
  else if(e->tenu){ const double *p=d->site_xpos+3*site,*R=d->site_xmat+9*site; double quat[4]; mju_mat2Quat(quat,R);
    for(int i=0;i<3;i++) d->qpos[cq+i]=p[i]+0.005*R[3*i+2];
    for(int i=0;i<4;i++) d->qpos[cq+3+i]=quat[i]; }
  else { d->qpos[cq]=e->cube[0];d->qpos[cq+1]=e->cube[1];d->qpos[cq+2]=red_z(e->cube[0],e->cube[1])+.02;d->qpos[cq+3]=1;d->qpos[cq+4]=d->qpos[cq+5]=d->qpos[cq+6]=0; }
  mj_kinematics(M,d); mj_collision(M,d);
  double pres=(dmax(q,e->q0)<.25||dmax(q,e->qb)<.25)?-.005:0;            // marge rendue pres des bouts
  for(int i=0;i<d->ncon;i++){ int a=d->contact[i].geom1,b=d->contact[i].geom2; double dist=d->contact[i].dist;
    int ra=gr[a],rb=gr[b]; if(!e->tenu){ if(ra==3)ra=0; if(rb==3)rb=0; }   // 1 bras, 2 doigt, 3 cube tenu
    if(e->obj&&(gr[a]==3||gr[b]==3)) continue; if(!ra&&!rb) continue; if((ra==3&&rb==2)||(rb==3&&ra==2)) continue;
    int o=ra?b:a; if(ra&&rb){ if(dist<0) return 0; } else if(o==cube_g){ if(dist<0) return 0; } else if(gt[o]){ if(dist<0.01) return 0; } }
  if(e->obj) { double rb=mju_norm3(e->oh); for(int r=0;r<ng_rob;r++){ int g=gr[rob[r]]; if(g==3||(e->tenu&&g==2)) continue;      // objet contre bras (tenu : la paume peut l'effleurer)
      if(mju_dist3(d->geom_xpos+3*rob[r],d->geom_xpos+3*cube_g)<M->geom_rbound[rob[r]]+rb+.02&&mj_geomDistance(&e->m,d,cube_g,rob[r],.02,0)<(e->tenu?-.006:.008)) return 0; } }
  else if(!e->tenu) for(int r=0;r<ng_rob;r++) if(gr[rob[r]]!=3&&mju_dist3(d->geom_xpos+3*rob[r],d->geom_xpos+3*cube_g)<M->geom_rbound[rob[r]]+.05&&mj_geomDistance(M,d,cube_g,rob[r],.02,0)<.008) return 0;
  for(int k=0;k<e->n_ob;k++){ int g=og[k];
    Ob* o=&e->ob[k]; double ro=sqrt((o->hx+MARGE)*(o->hx+MARGE)+(o->hy+MARGE)*(o->hy+MARGE)+(o->h/2+MARGE)*(o->h/2+MARGE));
    for(int r=0;r<ng_rob;r++){ if(!e->tenu&&gr[rob[r]]==3) continue; const double* x=d->geom_xpos+3*rob[r]; double cc[3]={o->x,o->y,red_z(o->x,o->y)+o->h/2};
      if(mju_dist3(x,cc)>ro+e->m.geom_rbound[rob[r]]) continue;
      if(mj_geomDistance(&e->m,d,g,rob[r],0.02,0)<=pres) return 0; } }
  return 1;
}
static int seg(Env* e,const double* a,const double* b,double fin){ double mx=0; for(int k=0;k<7;k++)mx=mju_max(mx,fabs(a[k]-b[k]));
  int n=(int)ceil(mx/fin); for(int i=1;i<=n;i++){double q[7];for(int k=0;k<7;k++)q[k]=a[k]+(b[k]-a[k])*i/n; if(!libre(e,q))return 0;} return 1; }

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

static double VARIE=0;                                                         // part des scenes avec un objet quelconque
static void taille(Env*e){ double*z=e->m.geom_size+3*cube_g; if(e->obj) memcpy(z,e->oh,24); else memcpy(z,M->geom_size+3*cube_g,24); e->m.geom_rbound[cube_g]=e->obj?mju_norm3(z):M->geom_rbound[cube_g]; }
static void tirer_objet(Env*e){ uint64_t*s=&e->s; e->obj=VARIE>0&&U(s,0,1)<VARIE; if(e->obj){ e->oh[0]=U(s,.01,.09)*(U(s,0,1)<.5?.5:1); e->oh[1]=U(s,.008,.036); e->oh[2]=U(s,0,1)<.5?U(s,.02,.06):U(s,.06,.15);
    double pr=mju_min(U(s,.012,.045),2*e->oh[2]-.012); e->oc[0]=.3*e->oh[0]*U(s,-1,1); e->oc[1]=0; e->oc[2]=e->oh[2]-pr; e->ol=.15*G(s); e->haut=.06; } taille(e); }
static double HAUT=0.45, DEBOUT=0.3;                               // part des scenes a objet haut / planche debout
static void fixer(Env*e){ fk(e->d,e->q,.04); memcpy(e->p,e->d->site_xpos+3*site,24); memcpy(e->R,e->d->site_xmat+9*site,72);
  memcpy(e->q0,e->q,56); memcpy(e->p0,e->p,24); memcpy(e->R0,e->R,72); fk(e->d,e->qb,.04); memcpy(e->but,e->d->site_xpos+3*site,24); memcpy(e->Rb,e->d->site_xmat+9*site,72);
  e->pas=0;e->lon=0;e->n_traj=1;memcpy(e->traj,e->q,56);memset(e->interdit,0,NACT); }
static const double PERCHE[7]={-0.107,0.013,0.007,-0.868,-0.012,0.918,0.72};
static int reset(Env* e){ uint64_t*s=&e->s; for(int es=0;es<600;es++){ double c[2]={U(s,.40,.68),U(s,-.25,.25)},t[2]={U(s,.40,.68),U(s,-.25,.25)};
    if(hypot(c[0]-t[0],c[1]-t[1])<.15) continue; e->n_ob=1+(int)U(s,0,NOB); int ch=U(s,0,1)<.65,ok=1,deb=U(s,0,1)<DEBOUT;
    if(deb&&U(s,0,1)<.6) e->n_ob=1;
    for(int k=0;k<e->n_ob&&ok;k++){Ob*o=&e->ob[k];tirer_ob(e,o,c,t,k==0&&ch); if(k==0&&deb){o->hx=.05;o->hy=.015;o->h=.5358;}
      if(dist_ob(o,c[0],c[1])<.075||dist_ob(o,t[0],t[1])<.075||dist_ob(o,0,0)<.28)ok=0;}
    if(!ok) continue;
    if(!deb&&U(s,0,1)<HAUT){ double hm=0; for(int k=0;k<e->n_ob;k++)hm=mju_max(hm,e->ob[k].h); if(hm<.3) continue; }
    poser(e); if(VARIE>0) tirer_objet(e); else if(e->obj){e->obj=0;taille(e);} e->tenu=U(s,0,1)<.5; memcpy(e->cube,c,16); e->ang=U(s,-mjPI/4,mjPI/4)+(U(s,0,1)<.3?(U(s,0,1)<.5?-1:1)*mjPI/2:0);
    double R[9],pc[3]={c[0],c[1],red_z(c[0],c[1])+.085+(pend(e)-.025)},pt[3]={t[0],t[1],red_z(t[0],t[1])+.0855+(pend(e)-.025)}; Rz(e->ang,R);
    double d0[7]; { const double*b=U(s,0,1)<.6?PERCHE:home; double br=U(s,0,1)<.7?.12:.4; for(int k=0;k<7;k++)d0[k]=mju_clip(b[k]+br*G(s),lo[k]+.05,hi[k]-.05); }
    double qc[7]; memcpy(qc,d0,56); if(U(s,0,1)<.3) for(int k=0;k<7;k++) qc[k]=mju_clip(qc[k]+.6*G(s),lo[k],hi[k]);
    if(!ik(e->d,pc,R,qc,120)) continue;
    if(e->tenu){ memcpy(e->q,qc,56); memcpy(e->qb,qc,56); if(U(s,0,1)<.3) for(int k=0;k<7;k++) e->qb[k]=mju_clip(e->qb[k]+.6*G(s),lo[k],hi[k]); if(!ik(e->d,pt,R,e->qb,120)) continue; }
    else { memcpy(e->q,d0,56); memcpy(e->qb,qc,56); }
    fixer(e); if(e->p[2]<.12+(e->tenu?-.12:0)||!libre(e,e->q)||!libre(e,e->qb)) continue;
    if(FACILE<1&&U(s,0,1)>FACILE&&seg(e,e->q,e->qb,.04)) continue;
    carte(e,1.0); return 1; } return 0; }

static void dir(int a,double*v){ if(a<24){double g=(a%8)*mjPI/4;v[0]=PAS*cos(g);v[1]=PAS*sin(g);v[2]=(a/8-1)*PAS;} else {v[0]=v[1]=0;v[2]=a==24?PAS:-PAS;} }
static double pot(Env*e){ return mju_dist3(e->p,e->but)+.15*dmax(e->q,e->qb); }
// direction articulaire qui bouge le coude sans bouger la pince (noyau de la jacobienne)
static void coude(Env*e,double*n){ static _Thread_local double *jp=0,*jr=0; if(!jp){jp=malloc(sizeof(double)*3*M->nv);jr=malloc(sizeof(double)*3*M->nv);}
  fk(e->d,e->q,.04); mj_comPos(M,e->d); mj_jacSite(M,e->d,jp,jr,site); double J[42],A[36],y[6],v[7]={0,0,0,0,0,0,0};
  for(int i=0;i<3;i++)for(int k=0;k<7;k++){J[i*7+k]=jp[i*M->nv+da[k]];J[(i+3)*7+k]=jr[i*M->nv+da[k]];}
  mju_mulMatMatT(A,J,J,6,7,6); for(int i=0;i<6;i++)A[i*7]+=1e-6; mju_cholFactor(A,6,1e-12);
  double best=0; for(int b=0;b<7;b++){ double u[7]={0},w[6],z[7]; u[b]=1; mju_mulMatVec(w,J,u,6,7); mju_cholSolve(y,A,w,6); mju_mulMatTVec(z,J,y,6,7);
    double no=0; for(int k=0;k<7;k++){z[k]=u[k]-z[k];no+=z[k]*z[k];} if(no>best+1e-3){best=no;memcpy(v,z,56);} }
  double m=0; for(int k=0;k<7;k++)m=mju_max(m,fabs(v[k])); double sg=fabs(v[0])>.1*m?v[0]:-v[2]; for(int k=0;k<7;k++)n[k]=v[k]/(m+1e-9)*(sg<0?-1:1); }
// 0 continue, 1 reussi, 3 temps ecoule, 4 refuse (contact ou IK) : la position ne change pas
static int avancer(Env* e,int a,double* cout,double fin){ double q[7]; memcpy(q,e->q,56); e->pas++; *cout=0; e->extra=0; int ok=1;
  if(a==34){ if(seg(e,e->q,e->qb,fin)){ *cout=dmax(e->qb,e->q); e->extra=.15*fabs(e->qb[6]-e->q[6]); memcpy(e->q,e->qb,56); memcpy(e->traj+7*e->n_traj++,e->qb,56); memcpy(e->p,e->but,24); e->lon+=*cout; return 1; }
    double m=dmax(e->qb,e->q),g=.3/mju_max(m,.3); for(int k=0;k<7;k++)q[k]=e->q[k]+g*(e->qb[k]-e->q[k]); }
  else if(a>=32){ double n[7]; coude(e,n); for(int k=0;k<7;k++)q[k]=mju_clip(q[k]+(a==32?.25:-.25)*n[k],lo[k],hi[k]); ok=ik(e->d,e->p,e->R,q,30); }
  else { double p[3],R[9]; memcpy(p,e->p,24); memcpy(R,e->R,72);
    if(a<26){ double v[3]; dir(a,v); for(int i=0;i<3;i++)p[i]+=v[i]; double zb=red_z(p[0],p[1])+.055+(pend(e)-.025); if(p[2]<zb)p[2]=zb; if(p[2]>.85)ok=0; }
    else { double t=(a-26)%2?-1:1,ax[3]={0,0,0},qr[4],D[9]; int w=(a-26)/2; ax[w==0?2:w==1?0:1]=1; mju_axisAngle2Quat(qr,ax,t*(w==0?.35:.25)); mju_quat2Mat(D,qr); mju_mulMatMat(R,D,e->R,3,3,3);
      if(R[8]>-.35) ok=0; }                                                 // pince jamais a plus de 70 deg de la verticale
    ok=ok&&ik(e->d,p,R,q,30); }
  double saut=dmax(q,e->q); if(!ok||saut>.9||saut<1e-4||!seg(e,e->q,q,fin)){ e->interdit[a]=1; return e->pas>=MAXPAS?3:4; }
  *cout=saut; e->extra=.15*fabs(q[6]-e->q[6]); memcpy(e->q,q,56); fk(e->d,q,.04); memcpy(e->p,e->d->site_xpos+3*site,24); memcpy(e->R,e->d->site_xmat+9*site,72);
  memcpy(e->traj+7*e->n_traj++,q,56); if(e->tenu) e->extra+=.15*mju_max(0,acos(mju_clip(-e->R[8],-1,1))-.17);     // cube tenu : rester droit (10 deg toleres)
  memset(e->interdit,0,NACT); e->lon+=*cout; return e->pas>=MAXPAS?3:0; }
static void vec(Env*e,float*v){ int n=0; for(int i=0;i<3;i++)v[n++]=e->p[i]; for(int i=0;i<3;i++)v[n++]=e->but[i]; for(int i=0;i<3;i++)v[n++]=3*(e->but[i]-e->p[i]);
  for(int i=0;i<3;i++){v[n++]=e->R[3*i];v[n++]=e->R[3*i+2];} for(int i=0;i<3;i++)v[n++]=e->Rb[3*i];
  v[n++]=e->pas/(float)MAXPAS; for(int k=0;k<7;k++)v[n++]=e->q[k]-home[k]; for(int k=0;k<7;k++)v[n++]=e->qb[k]-e->q[k];
  v[n++]=e->tenu; v[n++]=(e->p[2]-red_z(e->p[0],e->p[1]))-(pend(e)-.025); }

API void ec_init(const char* f,int n,uint64_t seed,const int* ids,const double* reels,const int* rg,const int* tg,int nr,const int* rl,const int* obg){
  char er[500]; M=mj_loadModel(f,0); (void)er; N=n; E=calloc(n,sizeof(Env));
  for(int i=0;i<7;i++){qa[i]=ids[i];da[i]=ids[7+i];lo[i]=reels[i];hi[i]=reels[7+i];home[i]=reels[14+i];} f1=ids[14];f2=ids[15];cq=ids[16];site=ids[17];cube_g=ids[18];
  memcpy(Rbas,reels+21,72);memcpy(cam_p,reels+30,24);memcpy(cam_R,reels+33,72);
  gr=malloc(4*M->ngeom);gt=malloc(4*M->ngeom);memcpy(gr,rg,4*M->ngeom);memcpy(gt,tg,4*M->ngeom);ng_rob=nr;rob=malloc(4*nr);memcpy(rob,rl,4*nr);
  for(int k=0;k<NOB;k++){og[k]=obg[k];om[k]=M->body_mocapid[M->geom_bodyid[og[k]]];}
  for(int i=0;i<n;i++){E[i].d=mj_makeData(M);E[i].m=*M;E[i].m.geom_size=malloc(24*M->ngeom);memcpy(E[i].m.geom_size,M->geom_size,24*M->ngeom);
    E[i].m.geom_rbound=malloc(8*M->ngeom);memcpy(E[i].m.geom_rbound,M->geom_rbound,8*M->ngeom);E[i].s=seed*1000003ULL+7919ULL*i+88172645463325252ULL;for(int k=0;k<20;k++)nx(&E[i].s);} }

API void ec_facile(double f,double haut,double debout){FACILE=f;HAUT=haut;DEBOUT=debout;}
API void ec_reset(int i,uint64_t graine){ if(graine){E[i].s=graine*2654435761ULL+88172645463325252ULL;for(int k=0;k<20;k++)nx(&E[i].s);} reset(&E[i]); }
API void ec_obs(float* c,float* v,uint8_t* m){ for(int i=0;i<N;i++){memcpy(c+i*2*NX*NY,E[i].carte,sizeof E[i].carte);vec(&E[i],v+i*NVEC);memcpy(m+i*NACT,E[i].interdit,NACT);} }
// un pas de tous les envs ; recompense = progres vers le but - longueur articulaire ; reset automatique
API void ec_pas(const int* a,float* r,uint8_t* fin,uint8_t* code,float* c,float* v,uint8_t* m,float* lon,double gamma){
  #pragma omp parallel for schedule(dynamic,4)
  for(int i=0;i<N;i++){Env*e=&E[i];double co,p0=pot(e);int k=avancer(e,a[i],&co,0.04);
    double rr=-0.05-0.25*co-e->extra+(k==4?-0.10:0); int f=k==1||k==3; rr+=3.0*((f?0:-gamma*pot(e))+p0); if(k==1)rr+=5;
    r[i]=rr;fin[i]=f;code[i]=k;lon[i]=e->lon; if(f)reset(e); memcpy(c+i*2*NX*NY,e->carte,sizeof e->carte);vec(e,v+i*NVEC);memcpy(m+i*NACT,e->interdit,NACT);} }
API int ec_un(int i,int a,double fin){double c;return avancer(&E[i],a,&c,fin);}
API int ec_traj(int i,double* t){memcpy(t,E[i].traj,56*E[i].n_traj);return E[i].n_traj;}
API void ec_etat(int i,double* o){Env*e=&E[i];memcpy(o,e->p,24);memcpy(o+3,e->but,24);o[6]=e->lon;o[7]=e->n_ob;o[8]=e->ang;for(int k=0;k<NOB;k++)memcpy(o+9+6*k,&e->ob[k],48);memcpy(o+27,e->q,56);memcpy(o+34,e->qb,56);}
API int ec_libre(int i,const double* q){return libre(&E[i],q);}
API int ec_seg(int i,const double*a,const double*b,double f){return seg(&E[i],a,b,f);}
// remet l'env i au depart de son episode (memes scene et carte)
API void ec_retour(int i){Env*e=&E[i];memcpy(e->q,e->q0,56);fk(e->d,e->q,.04);memcpy(e->p,e->d->site_xpos+3*site,24);memcpy(e->R,e->d->site_xmat+9*site,72);e->pas=0;e->lon=0;e->n_traj=1;memset(e->interdit,0,NACT);}
// scene imposee : boites, depart q0, but qb, cube pose (x, y), tenu. 0 si le depart touche, -1 si le but touche
API int ec_scene(int i,int n,const double* ob,const double* q0,const double* qb,const double* cube,int tenu,double bruit){Env*e=&E[i];e->n_ob=n;memcpy(e->ob,ob,48*n);poser(e);
  e->tenu=tenu;memcpy(e->cube,cube,16);memcpy(e->q,q0,56);memcpy(e->qb,qb,56);fixer(e);carte(e,bruit);return !libre(e,q0)?0:libre(e,qb)?1:-1;}
// remplace la carte des hauteurs de l'env i par une carte REELLE (D435) ; les boites restent pour les collisions
API void ec_carte_poser(int i,const float* c){memcpy(E[i].carte,c,sizeof E[i].carte);}
API int ec_direct(int i){Env*e=&E[i];return seg(e,e->q,e->qb,.01);}

// ---------------------------------------------------------------- PARTIE 4 : expert pour l'imitation (IL)
// Recherche A* parmi les 35 mouvements (essaie, revient en arriere) : l'expert connait les obstacles exacts et a le temps
// de chercher. Trois tentatives ; la derniere est guidee par le chemin d'un planificateur RRT-Connect sur les 7 angles.
#define NCH 400
#define NARB 1500
typedef struct { int n; double q[NCH*7], reste[NCH]; } Chemin;
static Chemin* CH; static double INCL; static int ITER_RRT=600, TIRS_RRT=3;
static double pas_cout(const double*a,const double*b){ return dmax(a,b)+.15*fabs(a[6]-b[6]); }
static int droit(Env*e,const double*q){ fk(e->d,q,.04); return e->d->site_xmat[9*site+8]<=(e->tenu?INCL:-.35); }     // cube tenu : 41 deg au plus
static int seg_ok(Env*e,const double*a,const double*b){ double m[7]; for(int k=0;k<7;k++)m[k]=.5*(a[k]+b[k]); return droit(e,b)&&droit(e,m)&&seg(e,a,b,.04); }
static int proche(const double*T,int n,const double*q){ int b=0; double m=1e9; for(int i=0;i<n;i++){double x=dmax(T+7*i,q); if(x<m){m=x;b=i;}} return b; }
static int rrt(Env*e,double*out){          // chemin brut q -> qb, 0 si echec
  static _Thread_local double *T[2]={0,0}; static _Thread_local int *Pa[2]={0,0}; if(!T[0]) for(int k=0;k<2;k++){T[k]=malloc(56*NARB);Pa[k]=malloc(4*NARB);}
  int n[2]={1,1}; memcpy(T[0],e->q,56); memcpy(T[1],e->qb,56); Pa[0][0]=Pa[1][0]=-1; uint64_t*s=&e->s; int A=0;
  for(int it=0;it<ITER_RRT&&n[0]<NARB-60&&n[1]<NARB-60;it++,A=1-A){ int B=1-A; double z[7]; 
    if(U(s,0,1)<.7){double u=U(s,0,1); for(int k=0;k<7;k++)z[k]=mju_clip(e->q[k]+u*(e->qb[k]-e->q[k])+.5*G(s),lo[k],hi[k]);} else for(int k=0;k<7;k++)z[k]=U(s,lo[k],hi[k]);
    int i=proche(T[A],n[A],z); double*p=T[A]+7*i,m=dmax(p,z),q[7]; double g=m>.25?.25/m:1; for(int k=0;k<7;k++)q[k]=p[k]+g*(z[k]-p[k]);
    if(!seg_ok(e,p,q)) continue; int nv=n[A]++; memcpy(T[A]+7*nv,q,56); Pa[A][nv]=i;
    int j=proche(T[B],n[B],q); for(int c=0;c<50;c++){ double*r=T[B]+7*j,mm=dmax(r,q),w[7]; double h=mm>.25?.25/mm:1; for(int k=0;k<7;k++)w[k]=r[k]+h*(q[k]-r[k]);
      if(!seg_ok(e,r,w)) break; if(h==1){ int L=0,ia=A==0?nv:j,ib=A==0?j:nv,tmp[NARB]; for(int x=ia;x>=0;x=Pa[0][x])tmp[L++]=x; if(L>150)return 0; int o=0; for(int x=L-1;x>=0;x--)memcpy(out+7*o++,T[0]+7*tmp[x],56);
          for(int x=ib;x>=0&&o<300;x=Pa[1][x]) memcpy(out+7*o++,T[1]+7*x,56); return o; }
      int nw=n[B]++; memcpy(T[B]+7*nw,w,56); Pa[B][nw]=j; j=nw; } }
  return 0; }
static int planifier(int i){ Env*e=&E[i]; Chemin*c=&CH[i]; double best=1e9; c->n=0; static _Thread_local double *b=0; if(!b)b=malloc(56*320);
  if(seg_ok(e,e->q,e->qb)){ memcpy(b,e->q,56); memcpy(b+7,e->qb,56); best=0; c->n=-2; double x[14]; memcpy(x,b,112); memcpy(c->q,x,112); }
  else for(int t=0;t<TIRS_RRT;t++){ int n=rrt(e,b); if(!n){ if(best>1e8&&t>=1) break; continue; } uint64_t*s=&e->s;
    for(int r=0;r<80&&n>2;r++){ int u=(int)U(s,0,n),v=(int)U(s,0,n); if(u>v){int w=u;u=v;v=w;} if(v-u<2||!seg_ok(e,b+7*u,b+7*v)) continue; memmove(b+7*(u+1),b+7*v,56*(n-v)); n-=v-u-1; }
    double co=0; for(int k=1;k<n;k++){co+=pas_cout(b+7*(k-1),b+7*k); if(e->tenu){fk(e->d,b+7*k,.04);co+=.15*mju_max(0,acos(mju_clip(-e->d->site_xmat[9*site+8],-1,1))-.17);}}
    if(co<best&&n<60){best=co;c->n=-n;memcpy(c->q,b,56*n);} }
  if(!c->n) return 0; int n=-c->n,o=0; static _Thread_local double *f=0; if(!f)f=malloc(56*NCH);         // points serres tous les 0,1 rad
  for(int k=1;k<n;k++){ int m=(int)ceil(dmax(c->q+7*(k-1),c->q+7*k)/.1); if(m<1)m=1; for(int r=0;r<m&&o<NCH-1;r++){for(int x=0;x<7;x++)f[7*o+x]=c->q[7*(k-1)+x]+(c->q[7*k+x]-c->q[7*(k-1)+x])*r/m;o++;} }
  memcpy(f+7*o++,c->q+7*(n-1),56); memcpy(c->q,f,56*o); c->n=o; c->reste[o-1]=0; for(int k=o-2;k>=0;k--)c->reste[k]=c->reste[k+1]+pas_cout(c->q+7*k,c->q+7*(k+1)); return 1; }
static double suivre(const Chemin*c,const double*q,double*ecart){ double b=1e9; for(int k=0;k<c->n;k++){double x=dmax(q,c->q+7*k),v=2*x+c->reste[k]; if(v<b){b=v;*ecart=x;}} return b; }
#define NNO 12000
static double INCL=-.75; static _Thread_local double PH=6; static _Thread_local int GUIDE=2;
static double heur(Env*e,const Chemin*c,const double*q,const double*p){ double x; return GUIDE==1?suivre(c,q,&x):GUIDE==2?2*mju_dist3(p,e->but)+.6*dmax(q,e->qb):mju_min(suivre(c,q,&x),2*mju_dist3(p,e->but)+dmax(q,e->qb)); }
typedef struct { double q[7],p[3],R[9],g,f; int pere,prof; int8_t a; uint8_t ferme; } No;
// suite de mouvements jusqu'au but depuis la position actuelle ; renvoie leur nombre (0 : pas trouve). L'env ne bouge pas.
static int chercher(int i,int*acts,int maxi,int ouvertures){ Env*e=&E[i]; Chemin*c=&CH[i]; if(GUIDE!=2&&!planifier(i)) return 0;
  static _Thread_local No*T=0; if(!T)T=malloc(sizeof(No)*NNO); Env sv=*e; int n=1,res=0; No*o=T; memcpy(o->q,e->q,56);memcpy(o->p,e->p,24);memcpy(o->R,e->R,72);o->g=0;o->f=PH*heur(e,c,e->q,e->p);o->pere=-1;o->prof=0;o->a=-1;o->ferme=0;
  for(int it=0;it<ouvertures&&n<NNO-40;){ int b=-1; for(int k=0;k<n;k++) if(!T[k].ferme&&(b<0||T[k].f<T[b].f)) b=k; if(b<0) break; o=&T[b]; o->ferme=1;
    if(o->pere>=0&&!seg(e,T[o->pere].q,o->q,.04)){ o->ferme=2; continue; }                       // contact verifie seulement pour les positions retenues
    it++; if(o->prof<maxi-1&&seg(e,o->q,e->qb,.02)){ int m=o->prof; res=m+1; acts[m]=34; for(int k=b;T[k].pere>=0;k=T[k].pere)acts[--m]=T[k].a; break; }
    if(o->prof>=maxi-1) continue;
    for(int a=0;a<NACT;a++){ if(o->pere<0&&sv.interdit[a]) continue; memcpy(e->q,o->q,56);memcpy(e->p,o->p,24);memcpy(e->R,o->R,72);e->pas=0;e->n_traj=1; double y; if(avancer(e,a,&y,50)==4) continue; if(e->tenu&&e->R[8]>INCL) continue;
      int deja=0; for(int k=0;k<n&&!deja;k++) if(T[k].ferme!=2&&dmax(T[k].q,e->q)<.06) deja=1; if(deja) continue; No*w=&T[n++]; memcpy(w->q,e->q,56);memcpy(w->p,e->p,24);memcpy(w->R,e->R,72);w->g=o->g+y+e->extra+.05;w->f=w->g+PH*heur(e,c,e->q,e->p);w->pere=b;w->prof=o->prof+1;w->a=a;w->ferme=0; } }
  uint64_t g=e->s; memcpy(e,&sv,sizeof(Env)); e->s=g; fk(e->d,e->q,.04); return res; }
// plans[i] = suite de mouvements (NMAX par env) depuis la position actuelle, si faire[i] ; n[i] = longueur, 0 si echec
API void ec_experts(int*plans,int*n,const uint8_t*faire,int nmax,int ouvertures){ if(!CH)CH=calloc(N,sizeof(Chemin));
  #pragma omp parallel for schedule(dynamic,1)
  for(int i=0;i<N;i++) if(faire[i]){ static const double Ph[3]={6,12,3}; static const int Gu[3]={2,2,1};      // 1, 2 : tout droit vers le but ; 3 : le long du chemin RRT
    n[i]=0; for(int k=0;k<3&&!n[i];k++){ PH=Ph[k]; GUIDE=Gu[k]; n[i]=chercher(i,plans+i*nmax,nmax,k==1?2*ouvertures:ouvertures); } } }
API void ec_varie(double part){VARIE=part;}
// objet quelconque pour l'env i (a appeler avant ec_scene) : demi-tailles h, centre c et lacet dans la pince, hauteur d'approche
// (negative : l'objet est pose sous le DEPART, pour le retour). h = NULL : cube
API void ec_objet(int i,const double*h,const double*c,double lacet,double haut){Env*e=&E[i]; e->obj=h!=0; if(h){memcpy(e->oh,h,24);memcpy(e->oc,c,24);e->ol=lacet;e->haut=haut;} taille(e);}
// chemin du planificateur classique (RRT) pour l'env i, points tous les 0,1 rad ; 0 si rien trouve
API int ec_rrt(int i,double*q){ if(!CH)CH=calloc(N,sizeof(Chemin)); int r=planifier(i); if(r)memcpy(q,CH[i].q,56*CH[i].n); return r?CH[i].n:0; }
