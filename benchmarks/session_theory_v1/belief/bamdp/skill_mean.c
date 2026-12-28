// Body of ACTS_THAT_KEEP_A_SKILL.md, w told, d unknown, prior uniform on [dmin,.35].  The learner acts on the exact posterior MEAN of d (likelihood of every completed
// pair, not just the support); beside it the smallest d still allowed.  Excess over the agent told d, same discs.   gcc -O3 -ffast-math skill_mean.c -lm; ./a.out w dmin lives seed [fixed d]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define T 4096
#define G 48
static double mn(double a,double b){return a<b?a:b;} static double mx(double a,double b){return a>b?a:b;}
int main(int c,char**v){double w=atof(v[1]),lo=atof(v[2]),k=1.1;int N=atoi(v[3]);srand48(atoi(v[4]));static double R2[T],rr[T];
  double ex[3][9]={0},ex2[3][9]={0},er[2][9]={0},ov[9]={0};
  for(int n=0;n<N;n++){double d=c>5?atof(v[5]):lo+(.35-lo)*drand48(),m[3]={0},cost[3]={0},L[3],H[3],est[3]={d,(lo+.35)/2,lo},pz[3],pr[3],U,V;int q=0,cnt=0;
    for(int j=0;j<3;j++)L[j]=lo,H[j]=.35;
    {double r=sqrt(drand48()),p=2*M_PI*drand48();U=r*cos(p);V=r*sin(p);}
    for(int i=0;i<T;i++){double r=sqrt(drand48()),p=2*M_PI*drand48(),U2=r*cos(p),V2=r*sin(p);
      for(int j=0;j<3;j++){double dh=est[j],s=mn(mx(dh,fabs(m[j])/k),1),a=m[j]>0?-s:s;cost[j]+=(a+U)*(a+U)+.1*a*a;
        double h=w*mn(s/d,1),y=h*U2+sqrt(1-h*h)*V2;m[j]=w*mn(s/dh,1)*y;
        if(j){if(i){double Q=sqrt((1-U*U)*(1-pz[j]*pz[j]))+1e-13,a1=U*pz[j]-Q,b1=U*pz[j]+Q;   // h(pr) in [a1,b1]
            if(b1<w)L[j]=mx(L[j],w*pr[j]/b1); if(a1>0)H[j]=mn(H[j],mx(L[j],w*pr[j]/a1));        // h falls in d; a1 <= w always
            if(j==2)est[2]=L[2];
            else{rr[cnt]=pr[1];R2[cnt++]=w*w*pr[1]*pr[1];double x[G],lp[G],big=-1e300,S=0,M=0;for(int g=0;g<G;g++){x[g]=L[1]+(H[1]-L[1])*(g+.5)/G;lp[g]=0;}
              for(int g=0;g<G;g++){double P=1,o=1/(x[g]*x[g]),sat=1-w*w,X=x[g];int e=0;
                for(int u=0;u<cnt;u++){P*=rr[u]<X?(1-R2[u]*o)/sat:1;if((u&63)==63){lp[g]-=.5*log(P);P=1;}}lp[g]-=.5*log(P);if(lp[g]>big)big=lp[g];}
              for(int g=0;g<G;g++){double W=exp(lp[g]-big);S+=W;M+=W*x[g];}est[1]=M/S;}}
          pz[j]=y;pr[j]=s;}}
      U=U2;V=V2;
      if(i+1==(16<<q)){for(int j=1;j<3;j++){double e=cost[j]-cost[0];ex[j][q]+=e;ex2[j][q]+=e*e;er[j-1][q]+=fabs(est[j]-d);}ov[q]+=est[1]-d;q++;}}}
  printf("w %g dmin %g %s, %d lives\n",w,lo,c>5?v[5]:"d from prior",N);
  for(int j=1;j<3;j++){printf("  %-9s excess",j==1?"mean":"smallest");for(int q=0;q<9;q++)printf(" %.3f",ex[j][q]/N);printf(" se %.3f | turns x |err|",sqrt((ex2[j][8]/N-pow(ex[j][8]/N,2))/N));for(int q=0;q<9;q++)printf(" %.2f",er[j-1][q]/N*(16<<q));puts("");}
  printf("  mean - d, turns x bias");for(int q=0;q<9;q++)printf(" %.2f",ov[q]/N*(16<<q));puts("");}
