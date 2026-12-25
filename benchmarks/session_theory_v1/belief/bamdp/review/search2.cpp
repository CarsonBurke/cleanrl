// Exact Bayes optimum vs the share rule, T=2 S=2 A=2 episodic problems, K worlds, own code.
// outcome at step 0: y=(x',r) in 0..3, at step 1: y=r in 0..1 (state irrelevant). First outcome = first state.
#include <bits/stdc++.h>
using namespace std;
typedef double D; const D INF=numeric_limits<D>::infinity();
typedef mt19937_64 R;
struct W{int K; D mu[4]; D rho[4]; D p0[4][2][2][4]; D p1[4][2][2][2]; D pay0[2][2][4]; D pay1[2][2][2];};
struct Plan{int a0[2]; int a1[2][4];};
vector<Plan> plans(bool mem){vector<Plan> v; if(mem){for(int c=0;c<1024;c++){Plan p;int b=c;for(int x=0;x<2;x++){p.a0[x]=b&1;b>>=1;for(int y=0;y<4;y++){p.a1[x][y]=b&1;b>>=1;}}v.push_back(p);}}
 else for(int c=0;c<16;c++){Plan p;for(int x=0;x<2;x++){p.a0[x]=c>>x&1;for(int y=0;y<4;y++)p.a1[x][y]=c>>(2+(y>>1))&1;}v.push_back(p);} return v;}
// target ids: 0 none; 1+2x+a step0; 5+2x+a step1
struct Solver{
 const W&w; bool mem; vector<Plan> P; int K; vector<array<D,4>> cost; vector<array<array<D,4>,9>> reach; array<D,4> vs;
 vector<array<D,4>> bel; map<array<long long,4>,int> ix;
 struct Node{bool r=false,o=false; D loss; vector<pair<D,int>> nxt; vector<D> tab; vector<int> opt;/*x0,a0,y1,a1,r*/ vector<D> optp; vector<D> memoR,memoO;};
 vector<Node> nd; size_t cap;
 Solver(const W&w,bool mem,size_t cap):w(w),mem(mem),P(plans(mem)),K(w.K),cap(cap){
  cost.resize(P.size());reach.resize(P.size());vector<array<D,4>> ret(P.size());
  for(size_t s=0;s<P.size();s++)for(int k=0;k<4;k++){ret[s][k]=0;for(int j=0;j<9;j++)reach[s][j][k]=0;if(k>=K)continue;reach[s][0][k]=1;
   for(int x=0;x<2;x++){D q=x?w.rho[k]:1-w.rho[k];int a=P[s].a0[x];reach[s][1+2*x+a][k]+=q;
    for(int y=0;y<4;y++){D q1=q*w.p0[k][x][a][y];ret[s][k]+=q1*w.pay0[x][a][y];int x1=y>>1,a1=P[s].a1[x][y];reach[s][5+2*x1+a1][k]+=q1;
     for(int r=0;r<2;r++)ret[s][k]+=q1*w.p1[k][x1][a1][r]*w.pay1[x1][a1][r];}}}
  for(int k=0;k<K;k++){vs[k]=-1;for(auto&r:ret)vs[k]=max(vs[k],r[k]);for(size_t s=0;s<P.size();s++){cost[s][k]=vs[k]-ret[s][k];if(cost[s][k]<1e-11)cost[s][k]=0;}}
 }
 int id(array<D,4> b,D&m){m=0;for(int k=0;k<K;k++)m+=b[k];if(m<=1e-300)return -1;array<long long,4> key{};for(int k=0;k<K;k++){b[k]/=m;key[k]=llround(b[k]*1e13);}
  auto it=ix.find(key);if(it!=ix.end())return it->second;int i=bel.size();if((size_t)i>=cap)throw 1;bel.push_back(b);nd.emplace_back();ix[key]=i;return i;}
 int childPlan(const array<D,4>&b,const Plan&p,int x,int y,int r,D&m){array<D,4> c{};int a=p.a0[x],x1=y>>1,a1=p.a1[x][y];for(int k=0;k<K;k++)c[k]=b[k]*(x?w.rho[k]:1-w.rho[k])*w.p0[k][x][a][y]*w.p1[k][x1][a1][r];return id(c,m);}
 vector<pair<D,int>> kids(int i,int s){vector<pair<D,int>> v;auto b=bel[i];for(int x=0;x<2;x++)for(int y=0;y<4;y++)for(int r=0;r<2;r++){D m;int c=childPlan(b,P[s],x,y,r,m);if(c>=0)v.push_back({m,c});}return v;}
 void rule(int i,array<D,9>*pp=0,array<int,9>*ss=0){auto b=bel[i];array<int,9> s;array<D,9> l,p{};
  for(int j=0;j<9;j++){D best=INF;int bs=-1;D wc=-1;int ws=0;for(size_t q=0;q<P.size();q++){D e=0,c=0;for(int k=0;k<K;k++)if(b[k]>0){c+=b[k]*cost[q][k];if(cost[q][k]>0)e+=reach[q][j][k]>0?b[k]*cost[q][k]/reach[q][j][k]:INF;}
    if(e<best){best=e;bs=q;} if(c>wc){wc=c;ws=q;}}
   if(bs<0)bs=ws; s[j]=bs;l[j]=0;for(int k=0;k<K;k++)l[j]+=b[k]*cost[bs][k];}
  int z=-1;for(int j=0;j<9;j++)if(l[j]<=0){z=j;break;}
  if(z>=0)p[z]=1;else{D t=0;for(int j=0;j<9;j++)t+=1/l[j];for(int j=0;j<9;j++)p[j]=1/l[j]/t;}
  if(pp)*pp=p;if(ss)*ss=s;
  D L=0;map<int,D> m;for(int j=0;j<9;j++)if(p[j]>0){L+=p[j]*l[j];if(z>=0)break;for(auto&q:kids(i,s[j]))m[q.second]+=p[j]*q.first;}
  nd[i].loss=L;for(auto&q:m)nd[i].nxt.push_back({q.second,q.first});nd[i].r=true;}
 D VR(int n,int i){if(n==0)return 0;if(!nd[i].r)rule(i);auto&M=nd[i].memoR;if((int)M.size()>=n&&!isnan(M[n-1]))return M[n-1];
  D v=nd[i].loss;auto nx=nd[i].nxt;for(auto&q:nx)v+=q.first*VR(n-1,q.second);auto&M2=nd[i].memoR;if((int)M2.size()<n)M2.resize(n,NAN);M2[n-1]=v;return v;}
 D VO(int n,int i){if(n==0)return 0;{auto&M=nd[i].memoO;if((int)M.size()>=n&&!isnan(M[n-1]))return M[n-1];}
  auto b=bel[i];D v;
  if(mem){ // backward induction inside the episode
   D tot=0;for(int k=0;k<K;k++)tot+=b[k]*vs[k];
   for(int x=0;x<2;x++){D ba=INF;for(int a=0;a<2;a++){D c=0;for(int y=0;y<4;y++){int x1=y>>1;D by=INF;for(int a1=0;a1<2;a1++){D d=0;for(int r=0;r<2;r++){array<D,4> q{};D m;for(int k=0;k<K;k++)q[k]=b[k]*(x?w.rho[k]:1-w.rho[k])*w.p0[k][x][a][y]*w.p1[k][x1][a1][r];int ci=id(q,m);if(ci>=0)d+=m*(VO(n-1,ci)-w.pay0[x][a][y]-w.pay1[x1][a1][r]);}by=min(by,d);}c+=by;}ba=min(ba,c);}tot+=ba;}
   v=max(tot,0.0);
  } else v=VOenum(n,i);
  auto&M=nd[i].memoO;if((int)M.size()<n)M.resize(n,NAN);M[n-1]=v;return v;}
 D VOenum(int n,int i){auto b=bel[i];D best=INF;for(size_t s=0;s<P.size();s++){D c=0;for(int k=0;k<K;k++)c+=b[k]*cost[s][k];if(c>=best)continue;for(auto&q:kids(i,s))c+=q.first*VO(n-1,q.second);best=min(best,c);}return best;}
};
D rat(const W&w,bool mem,int N,size_t cap,D*lr=0,D*lo=0){for(int k=0;k<w.K;k++)if(w.mu[k]<1e-5)return -1;try{Solver s(w,mem,cap);D m;array<D,4> b{};for(int k=0;k<w.K;k++)b[k]=w.mu[k];int i=s.id(b,m);D o=s.VO(N,i);D r=s.VR(N,i);if(lr)*lr=r;if(lo)*lo=o;if(o<1e-6)return r<1e-7?1:(r/max(o,1e-300)>1e6?-2:-1);return r/o;}catch(int){return -1;}}
D U(R&g){return uniform_real_distribution<D>(0,1)(g);} int I(R&g,int n){return g()%n;}
void rl(R&g,D*p,int n,int mode){if(mode==0){int c=I(g,n);for(int i=0;i<n;i++)p[i]=i==c;}else if(mode==1){int c=I(g,n),d=I(g,n);D e=pow(10,-3*U(g));for(int i=0;i<n;i++)p[i]=0;p[c]+=1-e;p[d]+=e;}else{D t=0;for(int i=0;i<n;i++)t+=p[i]=-log(U(g)+1e-12);for(int i=0;i<n;i++)p[i]/=t;}}
D rp(R&g){int m=I(g,4);return m==0?0:m==1?1:m==2?1-pow(10,-4*U(g)):U(g);}
W rnd(R&g,int style){W w;w.K=2+I(g,3);D t=0;for(int k=0;k<4;k++)t+=w.mu[k]=k<w.K?(I(g,3)?1:pow(10,-2*U(g))):0;for(int k=0;k<4;k++)w.mu[k]/=t;
 D r0=I(g,2)?0:U(g);for(int k=0;k<4;k++)w.rho[k]=I(g,3)?r0:(style?U(g):r0);
 for(int x=0;x<2;x++)for(int a=0;a<2;a++){int same=I(g,2),mo=style==0?0:style==1?I(g,2):2;for(int k=0;k<4;k++){if(k&&same)memcpy(w.p0[k][x][a],w.p0[0][x][a],sizeof(D)*4);else rl(g,w.p0[k][x][a],4,mo);}
  same=I(g,2);for(int k=0;k<4;k++){if(k&&same)memcpy(w.p1[k][x][a],w.p1[0][x][a],sizeof(D)*2);else rl(g,w.p1[k][x][a],2,mo);}
  for(int y=0;y<4;y++)w.pay0[x][a][y]=I(g,3)?0:rp(g);for(int y=0;y<2;y++)w.pay1[x][a][y]=rp(g);}
 return w;}
W mut(R&g,W w,int style){int n=1+I(g,3);W z=rnd(g,style);while(n--){int x=I(g,2),a=I(g,2),k=I(g,w.K);switch(I(g,7)){case 0:memcpy(w.p0[k][x][a],z.p0[k][x][a],sizeof(D)*4);break;case 1:memcpy(w.p1[k][x][a],z.p1[k][x][a],sizeof(D)*2);break;case 2:{int y=I(g,4);w.pay0[x][a][y]=z.pay0[x][a][y];break;}case 3:{int y=I(g,2);w.pay1[x][a][y]=z.pay1[x][a][y];break;}
  case 4:{int y=I(g,2);D&p=w.pay1[x][a][y];p=1-(1-p)*pow(10,U(g)*2-1);if(p<0)p=0;break;}case 5:{D t=0;for(int q=0;q<w.K;q++){w.mu[q]*=exp(2*U(g)-1);t+=w.mu[q];}for(int q=0;q<w.K;q++)w.mu[q]/=t;break;}case 6:{for(int q=0;q<w.K;q++)w.rho[q]=min(1.0,z.rho[q]);break;}}}return w;}
void show(const W&w){printf("K=%d mu",w.K);for(int k=0;k<w.K;k++)printf(" %.4g",w.mu[k]);printf(" rho");for(int k=0;k<w.K;k++)printf(" %.4g",w.rho[k]);puts("");
 for(int x=0;x<2;x++)for(int a=0;a<2;a++){printf(" step0 x%d a%d pay",x,a);for(int y=0;y<4;y++)printf(" %.5g",w.pay0[x][a][y]);for(int k=0;k<w.K;k++){printf(" |w%d",k);for(int y=0;y<4;y++)printf(" %.3g",w.p0[k][x][a][y]);}puts("");}
 for(int x=0;x<2;x++)for(int a=0;a<2;a++){printf(" step1 x%d a%d pay",x,a);for(int y=0;y<2;y++)printf(" %.6g",w.pay1[x][a][y]);for(int k=0;k<w.K;k++){printf(" |w%d",k);for(int y=0;y<2;y++)printf(" %.3g",w.p1[k][x][a][y]);}puts("");}}
W hand(D c,D d,D eta){W w;memset(&w,0,sizeof w);w.K=2;w.mu[0]=w.mu[1]=.5;for(int k=0;k<4;k++){w.rho[k]=eta;
  for(int a=0;a<2;a++){w.p0[k][0][a][a?2:0]=1;w.p0[k][1][a][0]=1;}
  w.p1[k][0][0][0]=1; w.p1[k][0][1][k&1]=1; for(int a=0;a<2;a++)w.p1[k][1][a][a==(k&1)]=1;}
 w.pay1[0][0][0]=w.pay1[0][0][1]=1-d;w.pay1[0][1][0]=w.pay1[0][1][1]=1-c;for(int a=0;a<2;a++){w.pay1[1][a][0]=0;w.pay1[1][a][1]=1;}return w;}
W tiny(){W w;memset(&w,0,sizeof w);w.K=2;w.mu[0]=w.mu[1]=.5;for(int k=0;k<4;k++){for(int x=0;x<2;x++)for(int a=0;a<2;a++){w.p0[k][x][a][(a==(k&1))?2:0]=1;w.p1[k][x][a][x]=1;w.pay1[x][a][1]=1;}}return w;}
int main(int c,char**v){string m=v[1];
 if(m=="check"){D r,o;for(int N:{1,2,5}){D q=rat(tiny(),false,N,1000,&r,&o);printf("tiny N=%d rule %.6f opt %.6f ratio %.4f\n",N,r,o,q);}
  R g(5);D worst=0;int n=0;for(int t=0;t<60;t++){W w=rnd(g,t%3);try{Solver s(w,true,20000);D mm;array<D,4> b{};for(int k=0;k<w.K;k++)b[k]=w.mu[k];int i=s.id(b,mm);D a=s.VO(2,i),e=s.VOenum(2,i);worst=max(worst,fabs(a-e));n++;}catch(int){}}printf("in-episode DP vs best over 1024 memory plans, N=2: %d worlds, max diff %.3g\n",n,worst);
  for(D cc:{1e-1,1e-2,1e-3})for(int N:{10,1000,20000}){D q=rat(hand(cc,cc/300,.01),true,N,1000,&r,&o);D q2=rat(hand(cc,cc/300,.01),false,N,1000);printf("hand c=%g N=%d rule %.6g opt %.6g ratio %.4f (markov plans %.4f)\n",cc,N,r,o,q,q2);}return 0;}
 // search: seed seconds mem fromhand
 R g(atoi(v[2]));D sec=atof(v[3]);bool mem=atoi(v[4]);int fh=atoi(v[5]);auto t0=chrono::steady_clock::now();auto el=[&]{return chrono::duration<D>(chrono::steady_clock::now()-t0).count();};
 D best=0;W bw;int bN=0;long ev=0,skip=0,bad=0;D hist[6]={0};
 while(el()<sec){int st=I(g,3);W w=fh?hand(1e-3,3e-6,.01):rnd(g,st);auto NN=[&]{if(st==2)return 1+I(g,mem?2:3);int q=I(g,3);return q==0?1+I(g,4):q==1?1+I(g,40):(int)pow(10,1+3*U(g));};int N=fh?20000:NN();size_t cap=st==2?200000:60;
  D cur=rat(w,mem,N,cap);ev++;if(cur==-2)bad++;int fail=0;while(fail<(fh?100000:250)&&el()<sec){W z=mut(g,w,st);int M=I(g,4)?N:(fh?N:NN());D q=rat(z,mem,M,cap);ev++;if(q==-2){bad++;show(z);printf("BAD N=%d\n",M);}if(q<0)skip++;if(q>0)hist[q>1.5?q>2?q>4?q>8?4:3:2:1:0]++;if(q>cur+1e-9){cur=q;w=z;N=M;fail=0;}else fail++;}
  if(cur>best){best=cur;bw=w;bN=N;}}
 D r,o;rat(bw,mem,bN,200000,&r,&o);printf("best ratio %.5f N=%d rule %.6g opt %.6g evals %ld skipped %ld zero-opt-violations %ld hist(<1.5,2,4,8,>8) %g %g %g %g %g\n",best,bN,r,o,ev,skip,bad,hist[0],hist[1],hist[2],hist[3],hist[4]);show(bw);}
