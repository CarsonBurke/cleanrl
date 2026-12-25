// Exact loss of the rules of BamdpNear/BamdpPlan against the exact best agent. T=2,S=2,A=2, start in state 0, K worlds, pay 0/1.
// targets (formal 1+TSA=9): 0 none, 1+a (step 0), 3+2s+a (step 1); never reachable: step 0 in state 1. plans: a0,(a1|s0),(a1|s1): 8. outcomes r1,s2,r2: 8.
#include <bits/stdc++.h>
using namespace std; typedef double D; typedef vector<D> V;
const int J=7,P=8,O=8; int K; const D FJ=9,FR=5; const D INF=1e300;
struct W{ D pr[8], lik[8][P][O], reach[8][P][J], cost[8][P], best[8]; D mv[8][2], q0[8][2], q1[8][2][2]; };
mt19937_64 rng; D U(){return uniform_real_distribution<D>(0,1)(rng);}
void build(W&w){ D s=0; for(int k=0;k<K;k++) s+=w.pr[k]; for(int k=0;k<K;k++) w.pr[k]/=s;
 for(int k=0;k<K;k++){ w.best[k]=-1; D v[P]; for(int p=0;p<P;p++){int a=p&1,b[2]={(p>>1)&1,(p>>2)&1}; v[p]=w.q0[k][a];
  for(int j=0;j<J;j++) w.reach[k][p][j]=0; w.reach[k][p][0]=1; w.reach[k][p][1+a]=1;
  for(int s2=0;s2<2;s2++){D m=s2?w.mv[k][a]:1-w.mv[k][a]; w.reach[k][p][3+2*s2+b[s2]]=m; v[p]+=m*w.q1[k][s2][b[s2]];
   for(int r1=0;r1<2;r1++)for(int r2=0;r2<2;r2++) w.lik[k][p][r1+2*s2+4*r2]=(r1?w.q0[k][a]:1-w.q0[k][a])*m*(r2?w.q1[k][s2][b[s2]]:1-w.q1[k][s2][b[s2]]);}
  w.best[k]=max(w.best[k],v[p]);} for(int p=0;p<P;p++) w.cost[k][p]=max(0.0,w.best[k]-v[p]); } }
D ext(){ D u=U(); return u<.3?0:u<.6?1:u<.8?U():(U()<.5?pow(10,-4*U()):1-pow(10,-4*U())); }
void rnd(W&w,bool known){ for(int k=0;k<K;k++){ w.pr[k]=pow(10,-3*U()); for(int a=0;a<2;a++){ w.mv[k][a]=(known&&k)?w.mv[0][a]:ext(); w.q0[k][a]=ext(); for(int s=0;s<2;s++) w.q1[k][s][a]=ext(); } } }
void tweak(W&w,bool known){ int n=1+rng()%3; while(n--){ int k=rng()%K,a=rng()%2,s=rng()%2; switch(rng()%4){case 0:w.pr[k]*=exp(2*U()-1);break; case 1:{D x=ext(); if(known) for(int i=0;i<K;i++) w.mv[i][a]=x; else w.mv[k][a]=x;}break; case 2:w.q0[k][a]=ext();break; default:w.q1[k][s][a]=ext();} } }
// unnormalised belief b (joint). opt = least expected joint loss
D opt(const W&w,const D*b,int n){ if(!n) return 0; D r=INF; for(int p=0;p<P;p++){ D c=0; for(int k=0;k<K;k++) c+=b[k]*w.cost[k][p]; if(n>1) for(int o=0;o<O&&c<r;o++){ D nb[8],t=0; for(int k=0;k<K;k++) t+=nb[k]=b[k]*w.lik[k][p][o]; if(t>1e-14) c+=opt(w,nb,n-1);} r=min(r,c);} return r; }
int mode; D e; unsigned salt; long bad=0;
D noise(const D*b,int p){ if(salt==0) return 0; // m = loss + e + delta, delta in {0,2e}, fixed by the belief and the plan
 unsigned long h=salt*1000003ul+p; D t=0; for(int k=0;k<K;k++) t+=b[k]; for(int k=0;k<K;k++) h=(h^(unsigned long)llround(b[k]/t*1e6))*1099511628211ul; h^=h>>29; if(salt==1){D c=0; return 2*e;} return (h&1)?2*e:0; }
// modes: 0 exact prices, keep; 1 exact prices, no keep; 2 estimates (taxed); 3 split rule; 4 nominal: quotient by R=reach in world 0, keep
D rule(const W&w,const D*b,int n,const int*old){ if(!n) return 0; D t=0,l[P]={0}; for(int k=0;k<K;k++) t+=b[k]; if(t<1e-14) return 0;
 for(int p=0;p<P;p++) for(int k=0;k<K;k++) l[p]+=b[k]/t*w.cost[k][p];
 int s[J]; D m[J],pj[J]; bool ok[J]; D est[P]; for(int p=0;p<P;p++) est[p]=(mode==2)?l[p]+e+noise(b,p):(mode==3)?l[p]+noise(b,p)-(salt?e*0:0):l[p];
 for(int j=0;j<J;j++){ D pr[P]; for(int p=0;p<P;p++){ if(mode<=1){ pr[p]=0; for(int k=0;k<K;k++){ D c=b[k]*w.cost[k][p]; if(c>1e-15*t){ if(w.reach[k][p][j]<=0) pr[p]=INF; else pr[p]+=c/t/w.reach[k][p][j]; } } if(pr[p]>INF) pr[p]=INF; }
    else { D R=w.reach[0][p][j]; pr[p]= R>0? est[p]/R : (est[p]<=1e-15?0:INF); } }
  int q=0; for(int p=1;p<P;p++) if(pr[p]<pr[q]) q=p; if((mode==0||mode==4)&&old&&!(pr[q]<pr[old[j]]*(1-1e-12))) q=old[j]; s[j]=q; ok[j]=pr[q]<INF; m[j]=est[q]; }
 int z=-1; D S=0; for(int j=0;j<J;j++) if(ok[j]&&m[j]<=1e-13) z=j; if(mode==3){ int g=-1; for(int j=0;j<J;j++) if(ok[j]&&(g<0||m[j]<m[g])) g=j; if(m[g]<=3*e) z=g; }
 if(z>=0) for(int j=0;j<J;j++) pj[j]=(j==z); else { for(int j=0;j<J;j++) S+=pj[j]=ok[j]?1/m[j]:0; for(int j=0;j<J;j++) pj[j]/=S; }
 D r=0; for(int j=0;j<J;j++) if(pj[j]>0){ int p=s[j]; D c=t*l[p]; if(n>1) for(int o=0;o<O;o++){ D nb[8],u=0; for(int k=0;k<K;k++) u+=nb[k]=b[k]*w.lik[k][p][o]; if(u>1e-14) c+=rule(w,nb,n-1,s);} r+=pj[j]*c; } return r; }
int main(int c,char**v){ mode=atoi(v[1]); K=atoi(v[2]); int N=atoi(v[3]); int steps=atoi(v[4]); rng.seed(atoi(v[5])); e=atof(v[6]); int NF=atoi(v[7]); bool known=(mode==2||mode==3||mode==5); if(mode==5){known=true; mode=0;}
 D top=0; W best; D maxfrac=0; for(int rs=0;rs<8;rs++){ W w; D cur=0; for(int i=0;i<steps;i++){ W x; if(i<steps/8){rnd(x,known);} else {x=w; tweak(x,known);} build(x); D ck=1; if(mode==4){ bool good=true; for(int k=0;k<K;k++)for(int p=0;p<P;p++)for(int j=0;j<J;j++){ D a=x.reach[0][p][j],b=x.reach[k][p][j]; if((a>0)!=(b>0)) good=false; else if(a>0) ck=max(ck,max(a/b,b/a)); } if(!good||ck>3) continue; }
   D L=opt(x,x.pr,N); if(L<1e-9&&e==0) continue; D bf,rr=0; for(int q=0;q<(e>0?4:1);q++){ salt=e>0?q:0; rr=max(rr,rule(x,x.pr,N,nullptr)); }
   if(mode==2) bf=9*FJ*FR*(L+N*e); else if(mode==3) bf=4*FJ*FR*L+4*N*e; else bf=FJ*FR*pow(ck,6)*L; if(rr>bf*(1+1e-9)) bad++; maxfrac=max(maxfrac,rr/bf);
   D sc=e>0?rr/(L+N*e):rr/L; if(sc>cur){cur=sc; w=x;} } if(cur>top){top=cur;best=w;} }
 D L=opt(best,best.pr,NF); D rr=0; for(int q=0;q<(e>0?4:1);q++){salt=e>0?q:0; rr=max(rr,rule(best,best.pr,NF,nullptr));}
 printf("mode %s K %d N %d e %g: worst ratio %.4f, largest share of the bound %.5f, violations %ld; same world N=%d: rule %.5g best %.5g ratio %.4f\n",v[1],K,N,e,top,maxfrac,bad,NF,rr,L,e>0?rr/(L+NF*e):rr/L); }
