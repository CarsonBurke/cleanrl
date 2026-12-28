// Body of ACTS_THAT_KEEP_A_SKILL.md with w and d unknown.  Astra's learner keeps two numbers, w_lo and B_hi >= w/d:
// d_hat = max(dmin, w_lo/B_hi), act size max(d_hat, t|z|/k), both updated from completed pairs.  Excess over the agent told w and d,
// same discs.   gcc -O2 skill_ends.c -lm; ./a.out w d dmin lives      (w is known to be in [.8,1]; the proof has dmin = .28, d <= .35)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define T 65536
static double mn(double a,double b){return a<b?a:b;} static double mx(double a,double b){return a>b?a:b;}
int main(int c,char**v){double w=atof(v[1]),d=atof(v[2]),lo=atof(v[3]),k=1.1;int N=atoi(v[4]);srand48(1);
  double ex[13]={0},ex2[13]={0},ed[13]={0},ew[13]={0};
  for(int n=0;n<N;n++){double m[2]={0},a[2]={0},cost[2]={0},wl=.8,B=1/lo,z[2]={0},pz=0,pr=0,U=0,V=0;int q=0,have=0;
    {double r=sqrt(drand48()),p=2*M_PI*drand48();U=r*cos(p);V=r*sin(p);}
    for(int i=0;i<T;i++){double r=sqrt(drand48()),p=2*M_PI*drand48(),U2=r*cos(p),V2=r*sin(p);
      for(int j=0;j<2;j++){double dh=j?mx(lo,wl/B):d,wh=j?wl:w,s=mn(mx(dh,fabs(m[j])/k),1);a[j]=m[j]>0?-s:s;
        cost[j]+=(a[j]+U)*(a[j]+U)+.1*a[j]*a[j];double h=w*mn(s/d,1),y=h*U2+sqrt(1-h*h)*V2;
        if(j){if(have){double R=sqrt((1-U*U)*(1-pz*pz))+1e-13,L=U*pz-R,H=U*pz+R;     // U seen: pairs with last act and cue
                 wl=mx(wl,mn(L,1)); if(pr>0)B=mn(B,H/pr);}
              have=1;pz=y;pr=(s<=dh+1e-15)?s:0;}
        m[j]=wh*mn(s/dh,1)*y;}
      U=U2;V=V2;
      if(i+1==(16<<q)){double e=cost[1]-cost[0];ex[q]+=e;ex2[q]+=e*e;ed[q]+=fabs(d-mx(lo,wl/B));ew[q]+=fabs(w-wl);q++;}}}
  printf("w %g d %g dmin %g\n  excess",w,d,lo);for(int q=0;q<13;q++)printf(" %.3f",ex[q]/N);printf("  se %.3f\n  turns x |d err|",sqrt((ex2[12]/N-pow(ex[12]/N,2))/N));
  for(int q=0;q<13;q++)printf(" %.2f",ed[q]/N*(16<<q));printf("\n  turns x |w err|");for(int q=0;q<13;q++)printf(" %.2f",ew[q]/N*(16<<q));puts("");}
