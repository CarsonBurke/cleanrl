// Build: gcc -O3 -march=native -fopenmp -o ratio_small ratio_small.c -lm. Add -DH=.125 for half the integration step.
// Exact DP of loss(rule)/loss(Bayes) in worlds whose pay depends on one Gaussian theta=c.w. State: count vector, z=mean/sd of theta.
// loss of arm a = al*E theta^- + be*E theta^+ + C.  Arm 0's count is implied by the time.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define KM 7
#define DM 7
#define Z 8.0
#define Q 15
enum{BAY,BAL,LOGB,CAP,SDL,GRD,IDS,RIDS,PRICE,COMB,ALL,WRAP,BALR,PW,SHA,ROL,WTH,TAK,R};
static const char*nm[R]={"bayes","balance","logbon","capped","sdleft","greedy","ids","ids-rand","price","comb","comb+bal","cap|bal","bal-hor","price|bal","share","look","worth","agent"};
static int K,D,N,G; static double x[KM][DM],P0[DM],c[DM],al[KM],be[KM],C[KM],v=1,z0=0; static int cap[KM];
static int MB=0;static double xi[Q],wt[Q];
#ifndef H
#define H .25
#endif
#define NM 2000
static double phi(double x){return exp(-x*x/2)*.3989422804014327;} static double Phi(double x){return .5*erfc(-x*.7071067811865476);}
static double psi(double z){return phi(z)+z*Phi(z);} static double hb(double p){return (p<=0||p>=1)?0:-p*log(p)-(1-p)*log(1-p);}
static double hz(double z){return hb(Phi(-fabs(z)));}
// nodes for z1 = m + q*xi: fixed ones for a dull step, else a uniform grid in z1 with the tails lumped at +-Z
static int nodes(double m,double q,const double*xi,const double*wt,double*zz,double*ww){int n=0;if(q<.55){for(int i=0;i<Q;i++){zz[n]=m+q*xi[i];ww[n++]=wt[i];}return n;}
  int c=(int)(2*Z/H+.5);double sw=0;for(int i=0;i<=c;i++){double z1=-Z+i*H,w;if(i==0)w=Phi((z1+H/2-m)/q);else if(i==c)w=Phi(-(z1-H/2-m)/q);else w=phi((z1-m)/q)/q*H;if(w<1e-18)continue;zz[n]=z1;ww[n++]=w;sw+=w;}
  for(int i=0;i<n;i++)ww[i]/=sw;return n;}
int main(int ac,char**av){ // args: world N params
  const char*w=av[1]; N=atoi(av[2]); double p[8]={0}; for(int i=3;i<ac&&i<11;i++)p[i-3]=atof(av[i]); int m=0;
  if(!strcmp(w,"one")){K=2;D=1;x[0][0]=1;P0[0]=p[0];z0=p[1];c[0]=1;al[0]=1;be[1]=1;cap[0]=cap[1]=N;}
  else if(!strcmp(w,"two")){K=2;D=2;x[0][0]=1;x[1][1]=1;P0[0]=p[0];P0[1]=p[1];z0=p[2];c[0]=1;c[1]=-1;al[0]=1;be[1]=1;cap[0]=cap[1]=N;}
  else { // chain s0 L C m kmax ndecoy : probe i reads L*(eta_{i-1}+eta_i), eta_0=theta, last probe reads L*eta_{m-1}; m=1 is the plain probe
    m=(int)p[3];int dec=(int)p[5];K=2+m+dec;D=m+dec;for(int i=0;i<D;i++)P0[i]=i==0?p[0]:(p[6]>0?p[6]:100)*p[0];c[0]=1;x[0][0]=1;x[1][0]=-1;al[0]=2;be[1]=2;cap[0]=cap[1]=N;
    for(int i=0;i<m;i++){x[2+i][i]=p[1];if(i+1<m)x[2+i][i+1]=p[1];} for(int i=0;i<dec;i++)x[2+m+i][m+i]=p[1];
    for(int i=2;i<K;i++){al[i]=be[i]=1;C[i]=p[2];cap[i]=(int)p[4];} }
  if(!strcmp(w,"bet")){MB=1;for(int a=1;a+1<K;a++){for(int i=0;i<D;i++)x[a][i]=x[a+1][i];al[a]=al[a+1];be[a]=be[a+1];C[a]=C[a+1];cap[a]=cap[a+1];}K--;}
  double dz=.025; G=(int)(2*Z/dz)+1; double sw=0;for(int i=0;i<Q;i++){xi[i]=-4.9+9.8*i/(Q-1);wt[i]=exp(-xi[i]*xi[i]/2);sw+=wt[i];}for(int i=0;i<Q;i++)wt[i]/=sw;
  long S=1,rad[KM]={0};for(int a=1;a<K;a++){rad[a]=S;S*=cap[a]+1;}
  float*V=calloc(S*G*R,4),*W=calloc(S*G*R,4); double t0=sqrt(N),vmax=0;for(int a=0;a<K;a++){double s=0;for(int i=0;i<D;i++)s+=x[a][i]*x[a][i]*P0[i];if(s>vmax)vmax=s;}
  double lcap=log(K)+log(1+t0*sqrt(vmax))+1;
  for(int t=N-1;t>=0;t--){ int r=N-t;
    #pragma omp parallel for schedule(dynamic,4)
    for(long i=0;i<S;i++){ int n[KM];long q=i;int sum=0;for(int a=1;a<K;a++){n[a]=q%(cap[a]+1);q/=cap[a]+1;sum+=n[a];} n[0]=t-sum; if(n[0]<0)continue;
      double P[DM][DM]={{0}};for(int j=0;j<D;j++)P[j][j]=P0[j];
      for(int a=0;a<K;a++)if(n[a]){double g[DM],vv=0;for(int j=0;j<D;j++){g[j]=0;for(int l=0;l<D;l++)g[j]+=P[j][l]*x[a][l];}for(int j=0;j<D;j++)vv+=g[j]*x[a][j];for(int j=0;j<D;j++)for(int l=0;l<D;l++)P[j][l]-=g[j]*g[l]/(v/n[a]+vv);}
      double s=0;for(int j=0;j<D;j++)for(int l=0;l<D;l++)s+=c[j]*P[j][l]*c[l]; double rs=sqrt(s);
      double va[KM],qa[KM],cv[KM],ra[KM],sq[KM];int ok[KM];
      for(int a=0;a<K;a++){va[a]=cv[a]=0;for(int j=0;j<D;j++)for(int l=0;l<D;l++){va[a]+=x[a][j]*P[j][l]*x[a][l];cv[a]+=c[j]*P[j][l]*x[a][l];}
        if(va[a]<0)va[a]=0; qa[a]=cv[a]*cv[a]/(v+va[a]);double s1=fmax(s-qa[a],1e-14*s);ra[a]=sqrt(s/s1);sq[a]=sqrt(qa[a]/s1);ok[a]=n[a]<cap[a];}
      double lg=log(r+1.);
      for(int g=0;g<G;g++){ double z=-Z+g*dz,mu=z*rs,em=rs*psi(-z),ep=rs*psi(z),l[KM],E[KM][R],I[KM];
        for(int a=0;a<K;a++){l[a]=MB&&a==0?2*fmin(em,ep):al[a]*em+be[a]*ep+C[a]; if(!ok[a])continue; for(int j=0;j<R;j++)E[a][j]=0;I[a]=hz(z); if(I[a]<0)I[a]=0;
          const float*B=V+(i+(a?rad[a]:0))*G*R;
          if(qa[a]<=1e-300){for(int j=0;j<R;j++)E[a][j]=B[g*R+j];I[a]=0;continue;}
          double zz[NM],wt_[NM];int nn=nodes(z*ra[a],sq[a],xi,wt,zz,wt_);
          for(int k=0;k<nn;k++){double z1=zz[k];I[a]-=wt_[k]*hz(z1);if(z1<-Z)z1=-Z;if(z1>Z)z1=Z;double u=(z1+Z)/dz;int o=(int)u;if(o>G-2)o=G-2;double f=u-o;
            if(o<1||o>G-3)for(int j=0;j<R;j++)E[a][j]+=wt_[k]*(B[o*R+j]*(1-f)+B[(o+1)*R+j]*f);
            else{double c0=-f*(1-f)*(2-f)/6,c1=(1-f*f)*(2-f)/2,c2=f*(1+f)*(2-f)/2,c3=-f*(1-f*f)/6;for(int j=0;j<R;j++)E[a][j]+=wt_[k]*(c0*B[(o-1)*R+j]+c1*B[o*R+j]+c2*B[(o+1)*R+j]+c3*B[(o+2)*R+j]);}}
          if(I[a]<1e-15)I[a]=0;}
        int ch[R];for(int j=0;j<R;j++)ch[j]=-1; double bb[R];for(int j=0;j<R;j++)bb[j]=1e300;
        #define TRY(j,val) {double _y=val;if(_y<bb[j]-1e-13){bb[j]=_y;ch[j]=a;}}
        // information still missing about the pays, in nats, if each arm could be pulled r more times: crude total
        double miss=0;for(int a=0;a<K;a++)miss=fmax(miss,.5*log(1+r*va[a]/v)); double lmin=1e300;int gr=0;for(int a=0;a<K;a++)if(ok[a]&&l[a]<lmin){lmin=l[a];gr=a;}
        double lam=miss>0?r*lmin/miss:0;
        for(int a=0;a<K;a++)if(ok[a]){ double sd=sqrt(va[a]);
          TRY(BAY,l[a]+E[a][BAY]) TRY(BAL,(n[a]+1)*l[a]) TRY(LOGB,l[a]-sqrt(2*lg)*sd) TRY(CAP,l[a]-fmin(t0/2*va[a]+log(K)/t0,sqrt(2*lcap)*sd))
          TRY(SDL,l[a]-sqrt(2*fmax(0,log((r+1)*va[a]/v)))*sd) TRY(GRD,l[a]) TRY(IDS,I[a]>0?l[a]*l[a]/I[a]:(l[a]<=0?0:1e200*l[a])) TRY(PRICE,l[a]-lam*.5*log(1+va[a]/v)) }
        // horizon balance: cheapest exploration vs all that is left to lose
        {double b=1e300;int e=-1;for(int a=0;a<K;a++)if(ok[a]&&a!=gr&&(va[a]>0)&&(n[a]+1)*l[a]<b){b=(n[a]+1)*l[a];e=a;} ch[BALR]=(e>=0&&b<r*lmin)?e:gr;}
        {double b=(n[ch[BAL]]+1)*l[ch[BAL]];int a=ch[CAP];ch[WRAP]=(n[a]+1)*l[a]<=4*b?a:ch[BAL];a=ch[PRICE];ch[PW]=(n[a]+1)*l[a]<=4*b?a:ch[BAL];}
        // randomised ids
        double rp=1;int r1=ch[IDS],r2=ch[IDS];{double b=bb[IDS];for(int a=0;a<K;a++)for(int d=0;d<a;d++)if(ok[a]&&ok[d])for(int u=1;u<20;u++){double y=u/20.,L=y*l[a]+(1-y)*l[d],J=y*I[a]+(1-y)*I[d];if(J>0&&L*L/J<b){b=L*L/J;rp=y;r1=a;r2=d;}}}
        // plans: rule for life, or try a m times then settle on the sign
        double pl=V==0?0:l[ch[LOGB]]+E[ch[LOGB]][LOGB],pc=l[ch[CAP]]+E[ch[CAP]][CAP],pb=l[ch[BAL]]+E[ch[BAL]][BAL],ts=1e300;int ta=0;double sc=(al[0]);
        for(int a=0;a<K;a++)if(ok[a])for(int mm=1;mm<=r;mm=mm<4?mm+1:mm*1.3+1){ if(n[a]+mm>cap[a])break;double q2=cv[a]*cv[a]/(v/mm+va[a]);double y=mm*l[a]+(r-mm)*sc*(q2>0?rs*psi(z)-sqrt(q2)*psi(mu/sqrt(q2)):fmin(em,ep));if(y<ts-1e-13){ts=y;ta=a;}}
        ch[COMB]=ta;{double b=ts;if(pc<b){b=pc;ch[COMB]=ch[CAP];}if(pl<b){b=pl;ch[COMB]=ch[LOGB];} ch[ALL]=ch[COMB];if(pb<b)ch[ALL]=ch[BAL];}
        double ws=0,sh=0;for(int a=0;a<K;a++)if(ok[a])ws+=1/fmax(l[a],1e-280);for(int a=0;a<K;a++)if(ok[a])sh+=(l[a]+E[a][SHA])/fmax(l[a],1e-280)/ws;
        {double y1=1e300,y2=1e300;for(int a=0;a<K;a++)if(ok[a]){double y=l[a]+E[a][SHA];if(y<y1-1e-13){y1=y;ch[ROL]=a;}y=l[a]+E[a][WTH];if(y<y2-1e-13){y2=y;ch[TAK]=a;}}}ch[SHA]=ch[WTH]=0;
        float*O=W+(i*G+g)*R;for(int j=0;j<R;j++)if(j!=RIDS)O[j]=l[ch[j]]+E[ch[j]][j]; O[SHA]=sh;O[WTH]=fmin(sh,fmin(ts,fmin(pc,pl)));O[RIDS]=rp*(l[r1]+E[r1][RIDS])+(1-rp)*(l[r2]+E[r2][RIDS]);
      }}
    float*T=V;V=W;W=T;}
  int g=(int)((z0+Z)/dz+.5);float*O=V+g*R; for(int i=1;i<ac;i++)printf("%s ",av[i]); printf("| bayes %.4g |",O[0]);for(int j=1;j<R;j++)printf(" %s %.2f",nm[j],O[j]/O[0]);printf("\n");}
