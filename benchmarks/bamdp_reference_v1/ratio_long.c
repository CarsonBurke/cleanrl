// Build: gcc -O3 -march=native -fopenmp -o ratio_long ratio_long.c -lm. Add -DH=.125 for half the integration step.
// Same worlds as "bet" in ratio_small.c, N to 1e8: bets on the sign in blocks (relative size 1/BL), a probe costs C and no time.
// args: N s0 L C m kmax ndecoy nuis
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define KM 8
#define DM 8
#define Z 8.0
#define Q 15
#define BL 100
enum{BAY,BAL,LOGB,CAP,GRD,PRICE,COMB,ALL,WRAP,PW,SHA,R};
static const char*nm[R]={"bayes","balance","logbon","capped","greedy","price","comb","comb+bal","cap|bal","price|bal","share"};
#ifndef H
#define H .25
#endif
#define NM 2000
static double phi(double x){return exp(-x*x/2)*.3989422804014327;} static double Phi(double x){return .5*erfc(-x*.7071067811865476);}
static double psi(double z){return phi(z)+z*Phi(z);}
static long SS[1000000];
// nodes for z1 = m + q*xi: fixed ones for a dull step, else a uniform grid in z1 with the tails lumped at +-Z
static int nodes(double m,double q,const double*xi,const double*wt,double*zz,double*ww){int n=0;if(q<.55){for(int i=0;i<Q;i++){zz[n]=m+q*xi[i];ww[n++]=wt[i];}return n;}
  int c=(int)(2*Z/H+.5);double sw=0;for(int i=0;i<=c;i++){double z1=-Z+i*H,w;if(i==0)w=Phi((z1+H/2-m)/q);else if(i==c)w=Phi(-(z1-H/2-m)/q);else w=phi((z1-m)/q)/q*H;if(w<1e-18)continue;zz[n]=z1;ww[n++]=w;sw+=w;}
  for(int i=0;i<n;i++)ww[i]/=sw;return n;}
int main(int ac,char**av){ long N=atol(av[1]);double s0=atof(av[2]),L=atof(av[3]),C=atof(av[4]);int m=atoi(av[5]),km=atoi(av[6]),dec=atoi(av[7]);double nu=atof(av[8]);
  int K=1+m+dec,D=m+dec;double x[KM][DM]={{0}},P0[DM];for(int i=0;i<D;i++)P0[i]=i?nu*s0:s0;x[0][0]=1;for(int i=0;i<m;i++){x[1+i][i]=L;if(i+1<m)x[1+i][i+1]=L;}for(int i=0;i<dec;i++)x[1+m+i][m+i]=L;
  double dz=.05;int G=(int)(2*Z/dz)+1;double xi[Q],wt[Q],sw=0;for(int i=0;i<Q;i++){xi[i]=-4.9+9.8*i/(Q-1);wt[i]=exp(-xi[i]*xi[i]/2);sw+=wt[i];}for(int i=0;i<Q;i++)wt[i]/=sw;
  long S=1,rad[KM]={0};for(int a=1;a<K;a++){rad[a]=S;S*=km+1;} long nb=0;for(long n=0;n<N;){SS[nb++]=n;long h=n/BL;if(h<1)h=1;if(n+h>N)h=N-n;n+=h;}SS[nb]=N;
  double*V=calloc(S*G*R,8),*W=calloc(S*G*R,8);double t0=sqrt(N),vmax=0;for(int a=0;a<K;a++){double s=0;for(int i=0;i<D;i++)s+=x[a][i]*x[a][i]*P0[i];if(s>vmax)vmax=s;}double lcap=log(K+1)+log(1+t0*sqrt(vmax))+1;
  for(long b=nb-1;b>=0;b--){long t=SS[b];double h=SS[b+1]-t,r=N-t,lg=log(r+1);
   for(long i=S-1;i>=0;i--){double n[KM];long q=i;for(int a=1;a<K;a++){n[a]=q%(km+1);q/=km+1;}n[0]=t;
    double P[DM][DM]={{0}};for(int j=0;j<D;j++)P[j][j]=P0[j];
    for(int a=0;a<K;a++)if(n[a]>0){double g[DM],vv=0;for(int j=0;j<D;j++){g[j]=0;for(int l=0;l<D;l++)g[j]+=P[j][l]*x[a][l];}for(int j=0;j<D;j++)vv+=g[j]*x[a][j];for(int j=0;j<D;j++)for(int l=0;l<D;l++)P[j][l]-=g[j]*g[l]/(1/n[a]+vv);}
    double s=P[0][0],rs=sqrt(s),va[KM],cv[KM],ra[KM],sq[KM];int ok[KM];double mx=0;
    for(int a=0;a<K;a++){va[a]=cv[a]=0;for(int j=0;j<D;j++){cv[a]+=P[0][j]*x[a][j];for(int l=0;l<D;l++)va[a]+=x[a][j]*P[j][l]*x[a][l];}if(va[a]<0)va[a]=0;double qq=cv[a]*cv[a]/((a?1:1/h)+va[a]),s1=fmax(s-qq,1e-14*s);ra[a]=sqrt(s/s1);sq[a]=sqrt(qq/s1);ok[a]=a==0||n[a]<km;mx=fmax(mx,.5*log(1+r*va[a]));}
    #pragma omp parallel for schedule(static)
    for(int g=0;g<G;g++){double z=-Z+g*dz,mu=z*rs,l0=2*fmin(rs*psi(z),rs*psi(-z)),lp=rs*psi(z)+rs*psi(-z)+C,l[KM],T[KM][R];
      for(int a=0;a<K;a++){l[a]=a?lp:l0;if(!ok[a])continue;double*B=a?W+(i+rad[a])*G*R:V+i*G*R;for(int j=0;j<R;j++)T[a][j]=(a?1:h)*l[a];
        double zz[NM],wt_[NM];int nn=nodes(z*ra[a],sq[a],xi,wt,zz,wt_);
        for(int k=0;k<nn;k++){double z1=zz[k];if(z1<-Z)z1=-Z;if(z1>Z)z1=Z;double u=(z1+Z)/dz;int o=(int)u;if(o>G-2)o=G-2;double f=u-o;
          if(o<1||o>G-3)for(int j=0;j<R;j++)T[a][j]+=wt_[k]*(B[o*R+j]*(1-f)+B[(o+1)*R+j]*f);
          else{double c0=-f*(1-f)*(2-f)/6,c1=(1-f*f)*(2-f)/2,c2=f*(1+f)*(2-f)/2,c3=-f*(1-f*f)/6;for(int j=0;j<R;j++)T[a][j]+=wt_[k]*(c0*B[(o-1)*R+j]+c1*B[o*R+j]+c2*B[(o+1)*R+j]+c3*B[(o+2)*R+j]);}}}
      int ch[R]={0};double bb[R];for(int j=0;j<R;j++)bb[j]=1e300;double lam=mx>0?r*l0/mx:0;
      for(int a=0;a<K;a++)if(ok[a]){double sd=sqrt(va[a]);
        #define TR(j,val) {double _y=val;if(_y<bb[j]){bb[j]=_y;ch[j]=a;}}
        TR(BAY,T[a][BAY]) TR(BAL,(n[a]+1)*l[a]) TR(LOGB,l[a]-sqrt(2*lg)*sd) TR(CAP,l[a]-fmin(t0/2*va[a]+log(K+1)/t0,sqrt(2*lcap)*sd)) TR(GRD,l[a]) TR(PRICE,l[a]-lam*.5*log(1+va[a]))}
      double bm=bb[BAL];ch[WRAP]=(n[ch[CAP]]+1)*l[ch[CAP]]<=4*bm?ch[CAP]:ch[BAL];ch[PW]=(n[ch[PRICE]]+1)*l[ch[PRICE]]<=4*bm?ch[PRICE]:ch[BAL];
      double pl=T[ch[LOGB]][LOGB],pc=T[ch[CAP]][CAP],pb=T[ch[BAL]][BAL],ts=1e300;int ta=0;
      for(int a=0;a<K;a++)if(ok[a])for(double mm=1;mm<=(a?km-n[a]:r);mm=a?mm+1:mm*2){double q2=cv[a]*cv[a]/(1/mm+va[a]),y=mm*l[a]+(r-(a?0:mm))*2*(q2>0?rs*psi(z)-sqrt(q2)*psi(mu/sqrt(q2)):fmin(rs*psi(z),rs*psi(-z)));if(y<ts){ts=y;ta=a;}}
      if(r*l0<=ts){ts=r*l0;ta=0;}
      ch[COMB]=ta;double bst=ts;if(pc<bst){bst=pc;ch[COMB]=ch[CAP];}if(pl<bst){bst=pl;ch[COMB]=ch[LOGB];}ch[ALL]=ch[COMB];if(pb<bst)ch[ALL]=ch[BAL];
      double*O=W+(i*G+g)*R;for(int j=0;j<R;j++)O[j]=T[ch[j]][j];
      {double lp1=2*rs*psi(-z),lm1=2*rs*psi(z),ib=1/fmax(lp1,1e-280)+1/fmax(lm1,1e-280),ip=0,ep=0;for(int a=1;a<K;a++)if(ok[a]){ip+=1/l[a];ep+=T[a][SHA]/l[a];}
       double f=ip/(ip+ib),st=pow(1-f,h),lb=2/ib;/*mean loss of a bet*/double nbet=f>0?(1-f)/f*(1-st):h;if(f<1e-12)nbet=h;
       O[SHA]=st*(T[0][SHA]-h*l0)+nbet*lb+(ip>0?(1-st)*ep/ip:0);}}}
   double*Y=V;V=W;W=Y;}
  double*O=V+(G/2)*R;for(int i=1;i<ac;i++)printf("%s ",av[i]);printf("| bayes %.4g |",O[0]);for(int j=1;j<R;j++)printf(" %s %.2f",nm[j],O[j]/O[0]);printf("\n");}
