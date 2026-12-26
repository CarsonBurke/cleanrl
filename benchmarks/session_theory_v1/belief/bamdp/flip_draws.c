// The body `flip` of BamdpDelayedConstant: x' = a - x on two lines, no kicks, paid x'v - x'^2/2 - S(S-1)a^2/2.
// The loss is `lacks`, summed; Y = 1, prior N(0,1), start 0, 192 worlds. Run by flip_draws.py.
// Agents 0-3: coins held 1, 3, 2S, 6S acts.  4: certainty.  5: swings set anew after 2, 4, 8, .. pairs.
// 6-8: the swings of `swings_most`, told N = 1e4, 1e5, 1e6.
// 9: the line by stretches of BamdpStretch: stretch T has T acts; the strays with the least of
//    S^2 sum d^2 / 2 + n/2 e tr C after it, n the acts done by its end. Sought by L-BFGS from noise, 60 steps, one start.
// 10: the same with every stretch 8 acts long.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define W 192
#define JM 1500
#define MEM 8
typedef struct {uint64_t s; int has; double g;} Rng;
static uint64_t nx(Rng*r){uint64_t z=(r->s+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
static double un(Rng*r){return ((nx(r)>>11)+0.5)/9007199254740992.0;}
static double gs(Rng*r){if(r->has){r->has=0;return r->g;}double a=sqrt(-2*log(un(r))),b=6.283185307179586*un(r);r->g=a*sin(b);r->has=1;return a*cos(b);}

// The score of the strays d[2*J] from y off the rest of the mean, and its slope.
static double score(int J,const double*d,double*gr,double S,double e,const double*m,const double*y,const double*P,double n){
  double bk=-(1-1/S),z0[2*JM],w0=y[0],w1=y[1],a=P[0],b=P[1],c=P[2],pr=0;
  for(int t=0;t<J;t++){w0=bk*w0+d[2*t];w1=bk*w1+d[2*t+1];double u=e*m[0]+w0,v=e*m[1]+w1;z0[2*t]=u;z0[2*t+1]=v;a+=u*u;b+=u*v;c+=v*v;pr+=d[2*t]*d[2*t]+d[2*t+1]*d[2*t+1];}
  double D=a*c-b*b,i0=c/D,i1=-b/D,i2=a/D,q0=i0*i0+i1*i1,q1=i1*(i0+i2),q2=i1*i1+i2*i2,p0=0,p1=0,k=n*e;
  for(int t=J-1;t>=0;t--){double u=z0[2*t],v=z0[2*t+1];p0=bk*p0-k*(q0*u+q1*v);p1=bk*p1-k*(q1*u+q2*v);gr[2*t]=S*S*d[2*t]+p0;gr[2*t+1]=S*S*d[2*t+1]+p1;}
  return S*S*pr/2+k*(i0+i2)/2;
}
static double dot(int n,const double*a,const double*b){double s=0;for(int i=0;i<n;i++)s+=a[i]*b[i];return s;}
static void plan(int J,double*d,double S,double e,const double*m,const double*y,const double*P,double n,double size,Rng*r,double*buf){
  int N=2*J; double*g=buf,*x2=g+N,*g2=x2+N,*dir=g2+N,*s=dir+N,*yy=s+MEM*N,rho[MEM],al[MEM];
  for(int i=0;i<N;i++)d[i]=size*gs(r);
  double f=score(J,d,g,S,e,m,y,P,n); int k=0;
  for(int it=0;it<60;it++){
    memcpy(dir,g,N*sizeof(double));
    int lo=k>MEM?k-MEM:0;
    for(int j=k-1;j>=lo;j--){int q=j%MEM;al[q]=rho[q]*dot(N,s+q*N,dir);for(int i=0;i<N;i++)dir[i]-=al[q]*yy[q*N+i];}
    double h=1/(S*S); if(k){int q=(k-1)%MEM;h=1/(rho[q]*dot(N,yy+q*N,yy+q*N));}
    for(int i=0;i<N;i++)dir[i]*=h;
    for(int j=lo;j<k;j++){int q=j%MEM;double be=rho[q]*dot(N,yy+q*N,dir);for(int i=0;i<N;i++)dir[i]+=(al[q]-be)*s[q*N+i];}
    double gd=dot(N,g,dir); if(!(gd>0)){memcpy(dir,g,N*sizeof(double));for(int i=0;i<N;i++)dir[i]/=S*S;gd=dot(N,g,dir);k=0;}
    if(gd<1e-9*f)break;
    double st=1,f2; int ok=0;
    for(int l=0;l<30;l++){for(int i=0;i<N;i++)x2[i]=d[i]-st*dir[i];f2=score(J,x2,g2,S,e,m,y,P,n);if(f2<=f-1e-4*st*gd){ok=1;break;}st*=.5;}
    if(!ok)break;
    int q=k%MEM; for(int i=0;i<N;i++){s[q*N+i]=x2[i]-d[i];yy[q*N+i]=g2[i]-g[i];}
    double sy=dot(N,s+q*N,yy+q*N); memcpy(d,x2,N*sizeof(double));memcpy(g,g2,N*sizeof(double));f=f2;
    if(sy>0){rho[q]=1/sy;k++;}
  }
}
int main(int argc,char**argv){
  const long T[3]={10000,100000,1000000}; const double Ss[4]={2,5,10,20};
  int lo=argc>1?atoi(argv[1]):0,hi=argc>2?atoi(argv[2]):11;
  for(int si=0;si<4;si++){ double S=Ss[si], e=1/((2*S-1)*(2*S-1));
    int hold[4]={1,3,(int)(2*S),(int)(6*S)};
    for(int ag=lo;ag<hi;ag++){
      static double L[W][3]; memset(L,0,sizeof L);
      #pragma omp parallel for schedule(dynamic,1)
      for(int w=0;w<W;w++){
        Rng wr={1000003ULL*(w+1)+1,0,0}; double v[2]={gs(&wr),gs(&wr)};
        Rng r={777767777ULL*(w+1)+31337ULL*ag+(uint64_t)si*99991ULL,0,0};
        double *ls=ag>8?malloc(sizeof(double)*2*JM*(6+2*MEM)):0;
        double m[2]={0,0},c00=1,c01=0,c11=1,x[2]={0,0},q[2]={0,0},U[2]={0,0},f00=1,f10=0,f11=1,loss=0;
        long end=(ag<6||ag>8)?T[2]:T[ag-6]; long P=(long)ceil(18*S*S); double a=sqrt(sqrt(e*end/2)/P);
        long bs=0,bl=1,ss=0,sl=0; int ti=0;
        for(long t=0;t<end;t++){
          double act[2];
          if(ag<4&&t%hold[ag]==0){double l00=sqrt(c00),l10=c01/l00,l11=sqrt(fmax(c11-l10*l10,0));int b=nx(&r)>>62;double e0=b&1?1:-1,e1=b&2?1:-1;q[0]=m[0]+l00*e0;q[1]=m[1]+l10*e0+l11*e1;}
          if(ag==4){q[0]=m[0];q[1]=m[1];}
          if(ag<5) for(int j=0;j<2;j++) act[j]=q[j]/(S*(2*S-1))+x[j]/S;
          else if(ag<9){ long p=t/2; int od=t&1;
            if(!od){ q[0]=m[0];q[1]=m[1];
              if(ag==5){ if(p==bs+2*bl){bs=p;bl*=2;}
                if(p==bs){f00=sqrt(c00);f10=c01/f00;f11=sqrt(fmax(c11-f10*f10,0));}
                double s1=p<bs+bl?1:-1; U[0]=sqrt(e)*f00;U[1]=sqrt(e)*(f10+s1*f11);
              } else { U[0]=p<P?a:0;U[1]=(p>=P&&p<2*P)?a:0; } }
            for(int j=0;j<2;j++) act[j]=x[j]+e*q[j]+(od?U[j]:-U[j]);
          } else { if(t==ss+sl){ ss=t; sl=ag==9?sl+1:8; q[0]=m[0];q[1]=m[1];
              double D=c00*c11-c01*c01,Pi[3]={c11/D,-c01/D,c00/D},y[2]={x[0]-e*m[0],x[1]-e*m[1]};
              plan((int)sl,ls,S,e,m,y,Pi,(double)(ss+sl),sqrt(e*(c00+c11)/2)/S,&r,ls+2*JM); }
            for(int j=0;j<2;j++) act[j]=q[j]/(S*(2*S-1))+x[j]/S+ls[2*(t-ss)+j]; }
          double y=gs(&r);
          for(int j=0;j<2;j++){double d=act[j]-(v[j]/(S*(2*S-1))+x[j]/S);loss+=S*S/2*d*d;x[j]=act[j]-x[j];}
          y+=x[0]*v[0]+x[1]*v[1];
          double k0=c00*x[0]+c01*x[1],k1=c01*x[0]+c11*x[1],s=1+x[0]*k0+x[1]*k1,er=(y-x[0]*m[0]-x[1]*m[1])/s;
          m[0]+=k0*er;m[1]+=k1*er;c00-=k0*k0/s;c01-=k0*k1/s;c11-=k1*k1/s;
          if((ag<6||ag>8)&&t+1==T[ti]) L[w][ti++]=loss;
        }
        if(ag>=6&&ag<9) L[w][ag-6]=loss;
        free(ls);
      }
      printf("S=%g agent=%d",S,ag);
      for(int i=0;i<3;i++) if(ag<6||ag>8||i==ag-6){double M=0,q=0;for(int w=0;w<W;w++){M+=L[w][i]/W;q+=L[w][i]*L[w][i]/W;}printf("  N=%ld %.1f (%.1f)",T[i],M,sqrt(fmax(q-M*M,0)/W));}
      printf("\n");fflush(stdout);
    }}
}
