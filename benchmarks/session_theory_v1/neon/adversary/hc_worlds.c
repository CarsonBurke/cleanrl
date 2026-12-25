/* HalfCheetah returns for many worlds x many policies (deterministic, fixed start, control step 0.05 s).
 * World vector w[20] multiplies: 7 body masses+inertias, 6 gears, 6 joint dampings, 1 friction.
 * Policy: 18 -> 20 tanh -> 6 tanh, same layout as hc_policy_v5.c. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"
#define NO 18
#define H1 20
#define NTH (H1*NO+H1+6*H1+6)

static double c5(double v){return v>5?5:(v<-5?-5:v);}
static void act(const double*th,const mjData*d,double*u){
  double o[NO],h[H1];
  o[0]=c5(d->qpos[1]*2);o[1]=sin(d->qpos[2]);o[2]=cos(d->qpos[2]);
  for(int j=0;j<6;j++)o[3+j]=c5(d->qpos[3+j]*1.25);
  o[9]=c5(d->qvel[0]*.04);o[10]=c5(d->qvel[1]*.2);o[11]=c5(d->qvel[2]/15);
  for(int j=0;j<6;j++)o[12+j]=c5(d->qvel[3+j]*.05);
  const double*b1=th+H1*NO,*W2=b1+H1,*b2=W2+6*H1;
  for(int i=0;i<H1;i++){double a=0;for(int j=0;j<NO;j++)a+=th[i*NO+j]*o[j];h[i]=tanh(a/sqrt(NO)+b1[i]);}
  for(int k=0;k<6;k++){double a=0;for(int i=0;i<H1;i++)a+=W2[k*H1+i]*h[i];u[k]=tanh(a/sqrt(H1)+b2[k]);}
}
static mjModel* world(const mjModel*m0,const double*w){
  mjModel*m=mj_copyModel(NULL,m0);
  for(int b=0;b<7;b++){m->body_mass[b+1]*=w[b];for(int k=0;k<3;k++)m->body_inertia[3*(b+1)+k]*=w[b];}
  for(int a=0;a<6;a++)m->actuator_gear[6*a]*=w[7+a];
  for(int j=0;j<6;j++)m->dof_damping[3+j]*=w[13+j];
  for(int g=0;g<m->ngeom;g++)m->geom_friction[3*g]*=w[19];
  mjData*d=mj_makeData(m);mj_setConst(m,d);mj_deleteData(d);
  return m;
}
/* ret[Nw][Nx][ncp]: return up to step cp[k] (NaN on simulator failure). */
int returns(const char*xml,const double*W,int Nw,const double*TH,int Nx,const int*cp,int ncp,int nthr,double*ret){
  char err[1000]="";mjModel*m0=mj_loadXML(xml,NULL,err,1000);if(!m0)return -1;
  #pragma omp parallel for num_threads(nthr) schedule(dynamic,1)
  for(int i=0;i<Nw;i++){
    mjModel*m=world(m0,W+20*i);mjData*d=mj_makeData(m);
    for(int x=0;x<Nx;x++){
      mj_resetData(m,d);double c=0;int k=0,bad=0;
      for(int t=0;t<cp[ncp-1];t++){
        double x0=d->qpos[0];act(TH+(size_t)NTH*x,d,d->ctrl);
        for(int j=0;j<6;j++)c-=.1*d->ctrl[j]*d->ctrl[j];
        for(int s=0;s<5;s++)mj_step(m,d);
        c+=(d->qpos[0]-x0)/.05;
        if(d->warning[mjWARN_BADQPOS].number||d->warning[mjWARN_BADQVEL].number||d->warning[mjWARN_BADQACC].number)bad=1;
        if(t+1==cp[k])ret[((size_t)i*Nx+x)*ncp+k++]=bad?NAN:c;
      }
    }
    mj_deleteData(d);mj_deleteModel(m);
  }
  mj_deleteModel(m0);return 0;
}
/* Nominal world: growth of a small initial perturbation, and transitions.
 * dist[Nx][2][H]: state distance (excluding x position) with policy feedback (0) or with the actions replayed (1).
 * tr[Nx][H][17+6+18]: qpos[1:],qvel,ctrl -> change of qpos,qvel. */
int probe(const char*xml,const double*TH,int Nx,int H,double eps,int nthr,double*dist,double*tr,double*dret){
  char err[1000]="";mjModel*m=mj_loadXML(xml,NULL,err,1000);if(!m)return -1;
  #pragma omp parallel for num_threads(nthr) schedule(dynamic,1)
  for(int x=0;x<Nx;x++){
    mjData*d[3];for(int q=0;q<3;q++){d[q]=mj_makeData(m);if(q)d[q]->qpos[4]+=eps;}
    const double*th=TH+(size_t)NTH*x;double c[3]={0,0,0};
    for(int t=0;t<H;t++){
      act(th,d[0],d[0]->ctrl);act(th,d[1],d[1]->ctrl);memcpy(d[2]->ctrl,d[0]->ctrl,6*sizeof(double));
      double*r=tr+((size_t)x*H+t)*41;double q0[18];memcpy(q0,d[0]->qpos,72);memcpy(q0+9,d[0]->qvel,72);
      memcpy(r,d[0]->qpos+1,64);memcpy(r+8,d[0]->qvel,72);memcpy(r+17,d[0]->ctrl,48);
      for(int q=0;q<3;q++){double x0=d[q]->qpos[0];for(int s=0;s<5;s++)mj_step(m,d[q]);
        c[q]+=(d[q]->qpos[0]-x0)/.05;for(int j=0;j<6;j++)c[q]-=.1*d[q]->ctrl[j]*d[q]->ctrl[j];}
      for(int j=0;j<9;j++){r[23+j]=d[0]->qpos[j]-q0[j];r[32+j]=d[0]->qvel[j]-q0[9+j];}
      for(int q=1;q<3;q++){double a=0;for(int j=0;j<9;j++){if(j)a+=pow(d[q]->qpos[j]-d[0]->qpos[j],2);a+=pow(d[q]->qvel[j]-d[0]->qvel[j],2);}
        dist[((size_t)x*2+q-1)*H+t]=sqrt(a);}
    }
    dret[3*x]=c[0];dret[3*x+1]=c[1];dret[3*x+2]=c[2];
    for(int q=0;q<3;q++)mj_deleteData(d[q]);
  }
  mj_deleteModel(m);return 0;
}
