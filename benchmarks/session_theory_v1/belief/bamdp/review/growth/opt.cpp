// Exact optimum of one life with an endless supply of ways, drawn alike, that pay by their own practice (no noise beyond rounding of what is seen).
// Kept in memory: the best way whose curve has ended (its level), and up to M unfinished ways with all they showed. M=1: a dropped unfinished way is forgotten.
// Practice is exchangeable in time (`counts`), so doing the finished best way can wait to the end: "commit" is the last choice.
// input: N M ; number of types ; per type: weight, length J, J pays seen as integer codes, then J true pays (constant after J)
#include <cstdio>
#include <vector>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
using namespace std;
struct Ty{double w;int J;vector<int>c;vector<double>r;};
struct Ch{double p;double pay;int node;int lev;};          // node>=0 unfinished; else level
struct Node{vector<int>ty;int j;vector<Ch>ch;};
vector<Ty>T;vector<Node>nd;vector<double>lev;int N,M;
int level(double v){for(size_t i=0;i<lev.size();i++)if(abs(lev[i]-v)<1e-12)return i;lev.push_back(v);return lev.size()-1;}
int build(vector<int>ty,int j){
  int id=nd.size();nd.push_back({ty,j,{}});double W=0;for(int t:ty)W+=T[t].w;
  map<int,vector<int>>g;for(int t:ty)g[T[t].c[min(j,T[t].J-1)]].push_back(t);
  vector<Ch>cs;
  for(auto&k:g){double w=0,pay=0;bool done=true;double v=-1;
    for(int t:k.second){w+=T[t].w;pay+=T[t].w*T[t].r[min(j,T[t].J-1)];
      if(j+1<T[t].J)done=false;double e=T[t].r[T[t].J-1];if(v<0)v=e;else if(abs(v-e)>1e-12)done=false;}
    Ch c{w/W,pay/w,-1,-1};if(done||j>400){double e=0;for(int t:k.second)e+=T[t].w*T[t].r[T[t].J-1];c.lev=level(e/w);}else c.node=build(k.second,j+1);
    cs.push_back(c);}
  nd[id].ch=cs;return id;}
struct Va{double v,b;};unordered_map<uint64_t,Va>memo;
Va V(int t,int best,vector<int>o){
  if(t==0)return{0,0};
  sort(o.begin(),o.end());uint64_t k=t;k=k<<6|(best+1);for(int i=0;i<M;i++)k=k<<14|(i<(int)o.size()?o[i]:0);
  auto it=memo.find(k);if(it!=memo.end())return it->second;
  Va r{best<0?0:lev[best]*t,0};
  auto act=[&](int n,const vector<int>&rest){Va a{0,1};
    for(auto&c:nd[n].ch){int b=best;auto q=rest;if(c.node>=0)q.push_back(c.node);else if(b<0||lev[c.lev]>lev[b])b=c.lev;
      Va x=V(t-1,b,q);a.v+=c.p*(c.pay+x.v);a.b+=c.p*x.b;}
    if(a.v>r.v+1e-12)r=a;};
  for(size_t i=0;i<o.size();i++){if(i&&o[i]==o[i-1])continue;auto q=o;q.erase(q.begin()+i);act(o[i],q);}
  if((int)o.size()<M)act(0,o);else for(size_t i=0;i<o.size();i++){auto q=o;q.erase(q.begin()+i);act(0,q);}
  memo[k]=r;return r;}
int main(){int n;if(scanf("%d %d %d",&N,&M,&n)!=3)return 1;T.resize(n);vector<int>all;
  for(int i=0;i<n;i++){scanf("%lf %d",&T[i].w,&T[i].J);T[i].c.resize(T[i].J);T[i].r.resize(T[i].J);for(auto&x:T[i].c)scanf("%d",&x);for(auto&x:T[i].r)scanf("%lf",&x);all.push_back(i);}
  build(all,0);if(nd.size()>=16384||lev.size()>62){printf("too big %zu %zu\n",nd.size(),lev.size());return 1;}
  Va a=V(N,-1,{});printf("%.5f %.4f %zu %zu\n",a.v/N,a.b/N,nd.size(),memo.size());}
