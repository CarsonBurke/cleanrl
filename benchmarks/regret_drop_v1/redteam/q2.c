// Exact backward evaluation of bandit policies (Bernoulli, uniform priors). States at pull t: n1,s1,s2 with n2=t-n1.
#include <stdlib.h>
#include <math.h>
#include <string.h>
enum {OPT, GREEDY, TS, JR, SHARE, SQRT, FIXK, ADAPT_ETC, ADAPT_INF, KGSTAR, ORACLEK, INDEX};
#define MAXK 40
static double lf[4000];
static int GK[MAXK], ng;
static double pmf1(int n,int s,int k,int x){ // beta-binomial
  return exp(lf[k]-lf[x]-lf[k-x]+lf[s+x]+lf[n-s+k-x]-lf[n+k+1]-lf[s]-lf[n-s]+lf[n+1]);}
static void init(int H){ lf[0]=0; for(int i=1;i<4000;i++) lf[i]=lf[i-1]+log(i);
  int g[]={1,2,3,4,5,6,8,10,12,16,20,24,32,40,50,64,80,100,128,160,200,256}; ng=0; for(int i=0;i<22;i++) if(g[i]<=H) GK[ng++]=g[i]; }
// p[s1][s2]=P(imagined arm1 better), and optionally E[max of the two imagined means]
static void imag(int n1,int n2,int k,double*p,double*em,double*A,double*G,double*M){
  int w=n2+1; memset(p,0,sizeof(double)*(n1+1)*w); if(em) memset(em,0,sizeof(double)*(n1+1)*w);
  for(int s2=0;s2<=n2;s2++){ double b[k+1],tail[k+2],tm[k+2],c[k+2]; c[0]=0; tail[k+1]=tm[k+1]=0;
    for(int x=0;x<=k;x++){b[x]=pmf1(n2,s2,k,x); c[x+1]=c[x]+b[x];}
    for(int x=k;x>=0;x--){tm[x]=tm[x+1]+b[x]*(s2+x+1)/(double)(n2+k+2);}
    for(int u=0;u<=k;u++) A[u]=0;
    for(int x=0;x<=k;x++) G[x*w+s2]=0;
    // thresholds depend on s1 too, so index G by total u1=s1+x
    for(int u=0;u<=n1+k;u++){ long num=(long)(u+1)*(n2+k+2); int d=n1+k+2; long lo=num/d; // u2+1<num/d  strictly below
      long below=(num%d==0)?lo-1:lo; long eq=(num%d==0); // number of (u2+1) values in 1..below strictly less
      long cnt=below-s2; if(cnt<0)cnt=0; if(cnt>k+1)cnt=k+1; double q=c[cnt];
      long xe=lo-1-s2; double e=(eq&&xe>=0&&xe<=k)?b[xe]:0;
      G[u*w+s2]=q+.5*e; if(em) M[u*w+s2]=(u+1)/(double)(n1+k+2)*q+tm[cnt]; } }
  for(int s1=0;s1<=n1;s1++) for(int x=0;x<=k;x++){ double a=pmf1(n1,s1,k,x); double*g=G+(s1+x)*w,*o=p+s1*w; for(int j=0;j<w;j++)o[j]+=a*g[j];
    if(em){double*m=M+(s1+x)*w,*e=em+s1*w; for(int j=0;j<w;j++)e[j]+=a*m[j];} } }
// E[max(own mean after k pulls, c)] for arm (n,s)
static double emax(int n,int s,int k,double c){ double r=0; for(int x=0;x<=k;x++){double m=(s+x+1)/(double)(n+k+2); r+=pmf1(n,s,k,x)*(m>c?m:c);} return r;}
// table of the same against every rival (n2,s2): out[s1][s2]
static void emaxtab(int n1,int n2,int k,double*out){ for(int s1=0;s1<=n1;s1++){ double c[k+2],t[k+2]; c[0]=0;t[k+1]=0; double b[k+1];
    for(int x=0;x<=k;x++){b[x]=pmf1(n1,s1,k,x);c[x+1]=c[x]+b[x];} for(int x=k;x>=0;x--)t[x]=t[x+1]+b[x]*(s1+x+1)/(double)(n1+k+2);
    int i=0; for(int s2=0;s2<=n2;s2++){double m=(s2+1)/(double)(n2+2); while(i<=k&&(s1+i+1)/(double)(n1+k+2)<=m)i++; out[s1*(n2+1)+s2]=m*c[i]+t[i];} } }
static double cmp(double a,double b){double d=a-b; return fabs(d)<1e-10?.5:(d>0);}
// idx: [npolidx][m][n][s] with dims (H+1)^3, m = pulls left
void two(int H,int np,const int*kind,const double*par,const double*idx,double*res){
  init(H); long off[H+2],tot=0; for(int n=0;n<=H;n++){off[n]=tot; tot+=(long)(n+1)*(H-n+1);}
  double**V=malloc(np*sizeof*V); for(int i=0;i<np;i++)V[i]=calloc(tot,sizeof(double));
  size_t W=(size_t)(H+2)*(H+2)*2; double*p=malloc(W*8),*em=malloc(W*8),*A=malloc(W*8),*G=malloc(W*8),*M=malloc(W*8),*P=malloc(W*8*np);
  double*pk=malloc(W*8*MAXK),*ek=malloc(W*8*MAXK),*g1=malloc(W*8*MAXK),*g2=malloc(W*8*MAXK),*tmp=malloc(W*8);
  int needk=0,needg=0,neede=0; for(int i=0;i<np;i++){ if(kind[i]==ADAPT_ETC)needk=neede=1; if(kind[i]==ADAPT_INF)needk=needg=1; if(kind[i]==KGSTAR)needg=1; if(kind[i]==ORACLEK)needk=1; }
  long N=H+1;
  for(int t=H-1;t>=0;t--) for(int n1=0;n1<=t;n1++){ int n2=t-n1,m=H-t,w=n2+1; long sz=(long)(n1+1)*w; int K=0; while(K<ng&&GK[K]<=m-1)K++;
    if(needk)for(int j=0;j<K;j++)imag(n1,n2,GK[j],pk+j*sz,neede?ek+j*sz:0,A,G,M);
    if(needg)for(int j=0;j<K;j++){emaxtab(n1,n2,GK[j],g1+j*sz); emaxtab(n2,n1,GK[j],tmp); for(int a=0;a<=n1;a++)for(int b=0;b<=n2;b++)g2[j*sz+a*w+b]=tmp[b*(n1+1)+a];}
    double g1one[1];(void)g1one;
    for(int i=0;i<np;i++){ double*q=P; int kd=kind[i],k=-1;
      if(kd==SHARE)k=(int)ceil(par[i]*(m-1)); if(kd==SQRT)k=(int)ceil(par[i]*sqrt(m-1)); if(kd==FIXK)k=(int)par[i]; if(k>m-1)k=m-1;
      if(k>=0)imag(n1,n2,k,q,0,A,G,M);
      double*Va=V[i]+off[n1+1],*Vb=V[i]+off[n1]; int wa=H-n1; int wb=H-n1+1;
      double thrB=0; 
      for(int s1=0;s1<=n1;s1++){ double m1=(s1+1.)/(n1+2);
        if(kd==TS){ // P(theta1>theta2), a=s1+1,b=n1-s1+1,c,d : sum over i<a of B(c+i,b+d)/((b+i)B(1+i,b)B(c,d))
        }
        for(int s2=0;s2<=n2;s2++){ double m2=(s2+1.)/(n2+2); long z=s1*w+s2; double pr=0;
          double q1=m1+m1*Va[(s1+1)*wa+s2]+(1-m1)*Va[s1*wa+s2], q2=m2+m2*Vb[s1*wb+s2+1]+(1-m2)*Vb[s1*wb+s2];
          switch(kd){
            case OPT: pr=cmp(q1,q2);break; case GREEDY: pr=cmp(m1,m2);break;
            case SHARE:case SQRT:case FIXK: pr=q[z];break;
            case TS:{ int a=s1+1,b=n1-s1+1,c=s2+1,d=n2-s2+1; double S=0; // P(theta1>theta2)=sum_{i<a}...
               // P(theta2 < theta1): sum_{i=0}^{a-1} B(c+i,b+d)/((b+i)B(1+i,b)B(c,d)) gives P(theta1>theta2)
               for(int j=0;j<a;j++) S+=exp(lf[c+j-1]+lf[b+d-1]-lf[c+j+b+d-1]-log(b+j)-(lf[j]+lf[b-1]-lf[j+b])-(lf[c-1]+lf[d-1]-lf[c+d-1]));
               pr=S; break;}
            case JR:{ double J1=m1*fmax((s1+2.)/(n1+3),m2)+(1-m1)*fmax((s1+1.)/(n1+3),m2),J2=m2*fmax((s2+2.)/(n2+3),m1)+(1-m2)*fmax((s2+1.)/(n2+3),m1);
               pr=cmp(m1+(m-1)*J1,m2+(m-1)*J2);break;}
            case INDEX:{ const double*I=idx+(long)par[i]*N*N*N+(long)m*N*N; pr=cmp(I[n1*N+s1],I[n2*N+s2]);break;}
            case ORACLEK:{ double lo=cmp(m1,m2),hi=lo; for(int j=0;j<K;j++){double x=pk[j*sz+z]; if(x<lo)lo=x; if(x>hi)hi=x;} pr=q1>q2?hi:lo;break;}
            case ADAPT_ETC:{ double best=m*fmax(m1,m2)+1e-10; pr=cmp(m1,m2); for(int j=0;j<K&&2*GK[j]<=m;j++){double g=GK[j]*(m1+m2)+(m-2*GK[j])*ek[j*sz+z]; if(g>best){best=g;pr=pk[j*sz+z];}} break;}
            case ADAPT_INF:{ double best=m*fmax(m1,m2)+1e-10; pr=cmp(m1,m2); for(int j=0;j<K;j++){ double g= m1<m2? GK[j]*m1+(m-GK[j])*g1[j*sz+z]:GK[j]*m2+(m-GK[j])*g2[j*sz+z];
                 if(fabs(m1-m2)<1e-12)g=fmax(g,GK[j]*m1+(m-GK[j])*g1[j*sz+z]); if(g>best){best=g;pr=pk[j*sz+z];}} break;}
            case KGSTAR:{ double b1=m*m1,b2=m*m2; for(int j=0;j<K;j++){b1=fmax(b1,GK[j]*m1+(m-GK[j])*g1[j*sz+z]);b2=fmax(b2,GK[j]*m2+(m-GK[j])*g2[j*sz+z]);} pr=cmp(b1,b2);break;}
          }
          tmp[s2]=pr*q1+(1-pr)*q2; }
        // Vb row s1 is only read at the same s1, so it can be overwritten once the row is finished
        for(int s2=0;s2<=n2;s2++) Vb[s1*wb+s2]=tmp[s2]; } } }
  for(int i=0;i<np;i++){res[i]=H*2./3-V[i][0];free(V[i]);} }
void known(int H,double c,int np,const int*kind,const double*par,const double*idx,double*res){
  init(H); long N=H+1; double*V=calloc(N*N*4,8);
  for(int i=0;i<np;i++){ memset(V,0,N*N*8); int kd=kind[i];
    for(int t=H-1;t>=0;t--)for(int n=0;n<=t;n++)for(int s=0;s<=n;s++){ int m=H-t,k=-1; double m1=(s+1.)/(n+2),pr=0;
      double q1=m1+m1*V[(n+1)*N+s+1]+(1-m1)*V[(n+1)*N+s],q2=c+V[n*N+s];
      if(kd==SHARE)k=(int)ceil(par[i]*(m-1)); if(kd==SQRT)k=(int)ceil(par[i]*sqrt(m-1)); if(kd==FIXK)k=(int)par[i]; if(k>m-1)k=m-1;
      double best=m*fmax(m1,c)+1e-10,bk=m*m1,lo=cmp(m1,c),hi=lo; int ks=0;
      if(kd==ADAPT_INF||kd==ADAPT_ETC||kd==KGSTAR||kd==ORACLEK)for(int j=0;j<ng&&GK[j]<=m-1;j++){ int K=GK[j];
        if(kd==ORACLEK){double x=0;for(int u=0;u<=K;u++)x+=pmf1(n,s,K,u)*cmp((s+u+1.)/(n+K+2),c); lo=fmin(lo,x);hi=fmax(hi,x);}
        else {double g=K*m1+(m-K)*emax(n,s,K,c); bk=fmax(bk,g); if(m1<=c&&g>best){best=g;ks=K;}} }
      if(kd==ADAPT_INF||kd==ADAPT_ETC)k=ks;
      if(k>=0){for(int u=0;u<=k;u++)pr+=pmf1(n,s,k,u)*cmp((s+u+1.)/(n+k+2),c);}
      else if(kd==OPT)pr=cmp(q1,q2); else if(kd==GREEDY)pr=cmp(m1,c); else if(kd==ORACLEK)pr=q1>q2?hi:lo; else if(kd==KGSTAR)pr=cmp(bk,m*c);
      else if(kd==JR)pr=cmp(m1+(m-1)*(m1*fmax((s+2.)/(n+3),c)+(1-m1)*fmax((s+1.)/(n+3),c)),c+(m-1)*fmax(m1,c));
      else if(kd==INDEX)pr=cmp(idx[(long)par[i]*N*N*N+(long)m*N*N+n*N+s],c);
      else if(kd==TS){double S=0; for(int j=0;j<=s;j++)S+=exp(lf[n+1]-lf[j]-lf[n+1-j]+j*log(c)+(n+1-j)*log1p(-c)); pr=S;} // P(theta>c)
      V[n*N+s]=pr*q1+(1-pr)*q2; }
    res[i]=H*(c+(1-c)*(1-c)/2)-V[0]; } }
// finite-horizon Gittins index by calibration against a known arm on a grid of L rates
void gittins(int H,int L,double*idx){ long N=H+1; double*V=malloc(N*N*8),*prev=malloc(N*N*N*8);
  for(int l=0;l<L;l++){ double lam=(l+.5)/L; for(int d=1;d<=H;d++){ for(int s=0;s<=d;s++)V[s]=0;
      for(int n=d-1;n>=0;n--){ int m=d-n; double*I=idx+(long)m*N*N+n*N,*R=prev+(long)m*N*N+n*N; for(int s=0;s<=n;s++){ double mu=(s+1.)/(n+2),a=mu+mu*V[s+1]+(1-mu)*V[s],D=a-lam*m;
          if(D>0)I[s]=lam+.5/L; else if(l==0)I[s]=lam; else if(R[s]>0)I[s]=lam-1./L*(-D)/(R[s]-D); R[s]=D; V[s]=D>0?a:lam*m; } } } }
  free(V);free(prev);}
