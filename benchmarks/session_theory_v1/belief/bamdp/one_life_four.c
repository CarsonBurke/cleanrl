// As one_life_exact.c, but the learner keeps four numbers: one upper limit (act, R) for each sign of the act; the estimate is where the two lines cross:
// |h(a) - U z| <= sqrt((1-U^2)(1-z^2)).  Excess cost over the agent that knows w, same discs.   gcc -O2 one_life_four.c -lm; ./a.out w0 w1 lives
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define T 16384
static const double al=.25, s=.25, L=2., pi=3.14159265358979323846;
static double gain[T][2];
static void step(double*c,double w0,double w1,double*g){double A=c[0],b=c[1],B=c[2],D=1+al*al*A,k=D+L+(A-B)*w1*w1/4,l=al*b+w1*((A-B)*w0+al*s*A)/4;
  c[0]=D-D*D/k;c[1]=al*b-D*l/k;c[2]=D;g[0]=D/k;g[1]=l/k;}
static int cut(double P[][2],int n,double c0,double c1,double c){static double Q[4000][2];int m=0;
  for(int i=0;i<n;i++){double*p=P[i],*q=P[(i+1)%n],f=c0*p[0]+c1*p[1]-c,F=c0*q[0]+c1*q[1]-c;
    if(f<=0){Q[m][0]=p[0];Q[m++][1]=p[1];}
    if((f<0&&F>0)||(f>0&&F<0)){double r=f/(f-F);Q[m][0]=p[0]+r*(q[0]-p[0]);Q[m++][1]=p[1]+r*(q[1]-p[1]);}}
  for(int i=0;i<m;i++){P[i][0]=Q[i][0];P[i][1]=Q[i][1];}return m;}
static void disc(double*U,double*V){double r=sqrt(drand48()),p=2*pi*drand48();*U=r*cos(p);*V=r*sin(p);}
int main(int n_,char**v){double w0=atof(v[1]),w1=atof(v[2]);int N=atoi(v[3]);srand48(1);double c[3]={0,0,0},g[2];
  for(int i=0;i<T;i++){step(c,w0,w1,g);gain[T-1-i][0]=g[0];gain[T-1-i][1]=g[1];}
  double ex[12]={0},ex2[12]={0},er[12]={0};int lost=0,Q=0;static double P[4000][2];
  for(int n=0;n<N;n++){P[0][0]=0;P[0][1]=0;P[1][0]=.5;P[1][1]=-.5;P[2][0]=1;P[2][1]=0;P[3][0]=.5;P[3][1]=.5;int k=4,q=0;double wa[2]={-1,1},wr[2]={1,1},q0=1,q1=0;
    double x[2]={0},m[2]={0},cost[2]={0},e0=.5,e1=0,pa=0,pz=0,U,V,U2,V2;c[0]=c[1]=c[2]=0;disc(&U,&V);
    for(int i=0;i<T;i++){disc(&U2,&V2);step(c,e0,e1,g);
      for(int j=0;j<2;j++){double t=al*x[j]+m[j],a=j?-(g[0]*t+g[1]):-(gain[i][0]*t+gain[i][1]),h=w0+w1*a,z=h*U2+sqrt(1-h*h)*V2;
        x[j]=al*x[j]+a+U+s*z;cost[j]+=x[j]*x[j]+L*a*a;
        if(!j)m[0]=h*z;else{if(i){double R=sqrt((1-U*U)*(1-pz*pz))+1e-13;double hi=U*pz+R;int S=pa>0;if(pa!=0&&q0+q1*pa>hi){wa[S]=pa;wr[S]=hi;q1=(wr[1]-wr[0])/(wa[1]-wa[0]);q0=wr[1]-wa[1]*q1;}
            e0=q0;e1=q1;double b0=e0,b1=e1;if(!(fabs(e1)<=e0&&fabs(e1)<=1-e0)){double best=1e9,C[5][2]={{0,0},{.5,.5},{1,0},{.5,-.5},{0,0}};
              for(int o=0;o<4;o++){double vx=C[o+1][0]-C[o][0],vy=C[o+1][1]-C[o][1],r=((e0-C[o][0])*vx+(e1-C[o][1])*vy)/(vx*vx+vy*vy);r=r<0?0:r>1?1:r;
                double X=C[o][0]+r*vx,Y=C[o][1]+r*vy,dd=(X-e0)*(X-e0)+(Y-e1)*(Y-e1);if(dd<best){best=dd;b0=X;b1=Y;}}}e0=b0;e1=b1;}
          m[1]=(e0+e1*a)*z;pa=a;pz=z;}}
      U=U2;V=V2;
      if(i+1==(16<<q)){double d=cost[1]-cost[0];ex[q]+=d;ex2[q]+=d*d;er[q]+=(e0-w0)*(e0-w0)+(e1-w1)*(e1-w1);q++;}}Q=q;}
  printf("w=(%g,%g), %d lives, polygons lost to rounding %d\n   turns ",w0,w1,N,lost);for(int q=0;q<Q;q++)printf("%8d",16<<q);
  printf("\n   excess");for(int q=0;q<Q;q++)printf(" %.4f",ex[q]/N);printf("  se %.4f",sqrt((ex2[Q-1]/N-pow(ex[Q-1]/N,2))/N));
  printf("\n   err w ");for(int q=0;q<Q;q++)printf(" %.1e",er[q]/N);printf("\n   power of n between marks ");for(int q=1;q<Q;q++)printf(" %.2f",log2(er[q]/er[q-1]));puts("");}
