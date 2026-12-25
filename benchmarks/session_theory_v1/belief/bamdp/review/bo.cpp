// Belief-only rule vs Bayes optimum on random worlds with deterministic outcomes. Belief = subset of worlds left (unnormalised prior mass).
// usage: bo seed seconds mode(0=proved weights,1=equal shares over 15) nworlds narms
#include <bits/stdc++.h>
using namespace std; typedef double D;
struct W{int m,a; vector<D> pr; vector<vector<D>> c; vector<vector<int>> o;};
const int LN=14, NM=1<<LN, KM=60;
struct R{D ratio; int N; D rb; int Nb; D gmax;}; int mode;
R eval(const W&w,bool full,D tiny){
  int F=1<<w.m; vector<vector<D>> cost(F,vector<D>(w.a)); vector<vector<vector<int>>> part(F,vector<vector<int>>(w.a));
  // reachable subsets only
  vector<char> rc(F,0); rc[F-1]=1; vector<int> ord;
  for(int S=F-1;S>0;S--) if(rc[S]){ ord.push_back(S); for(int a=0;a<w.a;a++){D s=0; map<int,int> p; for(int i=0;i<w.m;i++) if(S>>i&1){s+=w.pr[i]*w.c[a][i]; p[w.o[a][i]]|=1<<i;} cost[S][a]=s; for(auto&x:p){part[S][a].push_back(x.second); rc[x.second]=1;}}}
  sort(ord.begin(),ord.end(),[](int x,int y){return __builtin_popcount(x)<__builtin_popcount(y)||(__builtin_popcount(x)==__builtin_popcount(y)&&x<y);});
  // rule
  vector<vector<D>> q(F,vector<D>(w.a,0)); vector<D> tail(F);
  vector<vector<D>> share(F,vector<D>(w.a,0)); vector<D> L(F);
  int K=mode?15:KM; 
  for(int k=0;k<K;k++){ D r=ldexp(1.0,-k),g=1-r; D wt=mode?1.0/15:(k==K-1?1.0/(k+1):1.0/((k+1.0)*(k+2)));
    for(int S:ord){D b=1e300;int ba=0; for(int a=0;a<w.a;a++){D v; if(part[S][a].size()==1) v=cost[S][a]/r; else {v=cost[S][a]; for(int T:part[S][a]) v+=g*L[T];} if(v<b*(1-1e-13)){b=v;ba=a;}} L[S]=b; share[S][ba]+=wt;}}
  for(int S:ord){int z=-1; for(int a=0;a<w.a;a++) if(cost[S][a]<=0){z=a;break;} if(z>=0) q[S][z]=1; else {D t=0; for(int a=0;a<w.a;a++) t+=q[S][a]=share[S][a]/cost[S][a]; for(auto&x:q[S]) x/=t;}}
  R out{0,0,0,0,0}; vector<D> V(F,0),U(F,0),V2(F),U2(F),G(F,0),G2(F); vector<int> gr(F);
  for(int S:ord) gr[S]=min_element(cost[S].begin(),cost[S].end())-cost[S].begin();
  int top=F-1;
  for(int n=1;n<=NM;n++){ for(int S:ord){D b=1e300,u=0; for(int a=0;a<w.a;a++){D v=cost[S][a],x=v; for(int T:part[S][a]){v+=V[T];x+=U[T];} b=min(b,v); u+=q[S][a]*x; if(a==gr[S]){D y=cost[S][a]; for(int T:part[S][a]) y+=G[T]; G2[S]=y;}} V2[S]=b;U2[S]=u;} swap(V,V2);swap(U,U2);swap(G,G2);
    int l=31-__builtin_clz(n); D B=mode?90:6.0*(l+1)*(l+2);
    if(V[top]>tiny){D r=U[top]/V[top]; if(r>out.ratio){out.ratio=r;out.N=n;} if(r/B>out.rb){out.rb=r/B;out.Nb=n;} out.gmax=max(out.gmax,G[top]/V[top]/n);}
    else if(U[top]>1e-9&&V[top]<=0){puts("VIOLATION");}
  } return out;}
mt19937_64 rg; D un(){return uniform_real_distribution<D>(0,1)(rg);} 
D lg(){return exp(-un()*un()*14);} 
W rnd(int m,int a){W w;w.m=m;w.a=a;w.pr.resize(m);for(auto&x:w.pr)x=lg();w.c.assign(a,vector<D>(m));w.o.assign(a,vector<int>(m));for(int i=0;i<a;i++)for(int j=0;j<m;j++){w.c[i][j]=un()<.25?0:lg();w.o[i][j]=un()<.4?0:rg()%m;}return w;}
void norm(W&w){D s=0;for(D x:w.pr)s+=x;for(D&x:w.pr)x/=s; D t=0;for(auto&v:w.c)for(D x:v)t=max(t,x); if(t>0)for(auto&v:w.c)for(D&x:v)x/=t;}
W mut(W w){int k=1+rg()%3;while(k--){int i=rg()%w.a,j=rg()%w.m;switch(rg()%5){case 0:w.pr[j]*=exp((un()-.5)*(un()<.3?6:.6));break;case 1:case 2:w.c[i][j]=w.c[i][j]==0?lg():(un()<.08?0:w.c[i][j]*exp((un()-.5)*(un()<.3?6:.4)));break;case 3:w.o[i][j]=rg()%w.m;break;case 4:for(int t=0;t<w.m;t++)w.c[i][t]*=exp((un()-.5));}}norm(w);return w;}
int main(int c,char**v){rg.seed(atoll(v[1]));double sec=atof(v[2]);mode=atoi(v[3]);int m=atoi(v[4]),a=atoi(v[5]);int obj=atoi(v[6]);auto t0=chrono::steady_clock::now();auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};
 long ev=0;D br=0,bb=0,gg=0;W best;int bn=0,bn2=0;
 while(el()<sec){W w;R r;D s=-1;for(int i=0;i<25;i++){W x=rnd(m,a);norm(x);R y=eval(x,0,1e-7);ev++;D z=obj?y.rb:y.ratio;if(z>s){s=z;w=x;r=y;}}
  int fail=0;while(fail<250&&el()<sec){W x=mut(w);R y=eval(x,0,1e-7);ev++;if(y.ratio>br){br=y.ratio;bn=y.N;if(!obj)best=x;}if(y.rb>bb){bb=y.rb;bn2=y.Nb;if(obj)best=x;}gg=max(gg,y.gmax);D z=obj?y.rb:y.ratio;if(z>s*(1+1e-9)){s=z;w=x;fail=0;}else fail++;}}
 printf("mode %d m %d a %d obj %d evals %ld  best ratio %.4f at N=%d  best ratio/bound %.4f at N=%d  greedy ratio/N max %.6f\n",mode,m,a,obj,ev,br,bn,bb,bn2,gg);
 printf(" prior");for(D x:best.pr)printf(" %.6g",x);puts("");for(int i=0;i<a;i++){printf(" arm %d cost",i);for(D x:best.c[i])printf(" %.6g",x);printf(" | shows");for(int x:best.o[i])printf(" %d",x);puts("");}
}
