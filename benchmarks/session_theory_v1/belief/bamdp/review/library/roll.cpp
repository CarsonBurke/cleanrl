// Rollout from small libraries against Bayes. K skills, each with T types; type tau of skill i has a non-increasing loss course (certain given the type), outcomes = losses.
// Library stay: {stay with i}. Library switch: {practise i until its count is s, then j for good}. Library stop: {practise i; at count s, go to j for good unless the course seen so far is of type set "good"} is left to Bayes.
// State: per skill (count, set of types still possible). Exact.
#include <bits/stdc++.h>
using namespace std; typedef double D;
int K,N; const int T=2; mt19937_64 rng;
struct Inst{D p[3]; D l[3][T][24];};   // p = chance of type 0
Inst I;
// per-skill info state: count n, k in {0 both possible,1 type0,2 type1}
D pi0(int i,int k){return k==0?I.p[i]:k==1?1.:0.;}
int nextk(int i,int n,int k,int ty){ if(k) return k; return fabs(I.l[i][0][n]-I.l[i][1][n])<1e-12?0:1+ty; }
D sum_from(int i,int n,int m,int k){ D a=0,b=0; for(int t=0;t<m;t++){a+=I.l[i][0][n+t]; b+=I.l[i][1][n+t];} D q=pi0(i,k); return q*a+(1-q)*b; }
struct S{int n[3],k[3];};
long key(const S&s){long h=0; for(int i=0;i<K;i++) h=h*(3*(N+1))+s.n[i]*3+s.k[i]; return h;}
unordered_map<long,D> mb,m1,m2;
int used(const S&s){int u=0; for(int i=0;i<K;i++)u+=s.n[i]; return u;}
template<class F> D step(const S&s,int i,F f){ D q=pi0(i,s.k[i]),v=0; for(int ty=0;ty<2;ty++){ D w=ty?1-q:q; if(w<=0)continue; S r=s; r.k[i]=nextk(i,s.n[i],s.k[i],ty); r.n[i]++; v+=w*(I.l[i][ty][s.n[i]]+f(r)); } return v; }
D bayes(const S&s){ if(used(s)==N) return 0; long h=key(s); auto it=mb.find(h); if(it!=mb.end()) return it->second; D b=1e18; for(int i=0;i<K;i++) b=min(b,step(s,i,bayes)); return mb[h]=b; }
int choose_lib(const S&s,int lib){ int R=N-used(s),bi=0; D b=1e18; for(int i=0;i<K;i++){ for(int m=lib?1:R;m<=R;m++) for(int j=0;j<(lib?K:1);j++){ D v=sum_from(i,s.n[i],m,s.k[i]); if(lib&&m<R){ if(j==i)continue; v+=sum_from(j,s.n[j],R-m,s.k[j]); } if(v<b-1e-12){b=v;bi=i;} } } return bi; }
D roll1(const S&s){ if(used(s)==N) return 0; long h=key(s); auto it=m1.find(h); if(it!=m1.end()) return it->second; return m1[h]=step(s,choose_lib(s,0),roll1); }
D roll2(const S&s){ if(used(s)==N) return 0; long h=key(s); auto it=m2.find(h); if(it!=m2.end()) return it->second; return m2[h]=step(s,choose_lib(s,1),roll2); }
array<D,2> eval(){ mb.clear();m1.clear();m2.clear(); S s{}; D b=bayes(s); if(b<1e-9) return {1,1}; return {roll1(s)/b,roll2(s)/b}; }
D U(){return uniform_real_distribution<D>(0,1)(rng);}
void randi(){ for(int i=0;i<K;i++){ I.p[i]=U()<.5?U():pow(10,-3*U()); if(U()<.3)I.p[i]=1-I.p[i]; for(int t=0;t<T;t++){ D v=U()<.5?1:U()*U(); for(int n=0;n<N;n++){ I.l[i][t][n]=v; D r=U(); if(r<.15) v*=U(); else if(r<.2) v=0; } } if(U()<.7) for(int n=0;n<min(N,1+(int)(U()*3));n++) I.l[i][1][n]=I.l[i][0][n]; for(int t=0;t<T;t++) for(int n=1;n<N;n++) I.l[i][t][n]=min(I.l[i][t][n],I.l[i][t][n-1]); } }
int main(int c,char**v){ K=atoi(v[1]);N=atoi(v[2]); int secs=atoi(v[3]); rng.seed(atoi(v[4])); auto t0=chrono::steady_clock::now(); auto el=[&]{return chrono::duration<D>(chrono::steady_clock::now()-t0).count();};
 size_t cnt=0; D best[2]={0,0}; Inst bi[2]; vector<D> r[2]; while(el()<secs*.4){ randi(); auto e=eval(); for(int q=0;q<2;q++){ if(r[q].size()<500000) r[q].push_back(e[q]); cnt+=!q; if(e[q]>best[q]){best[q]=e[q];bi[q]=I;} } }
 for(int q=0;q<2;q++){ sort(r[q].begin(),r[q].end()); D m=0; for(D x:r[q])m+=x; printf("K %d N %d lib %s random %zu (kept %zu): mean %.4f 99%% %.4f worst %.4f\n",K,N,q?"switch":"stay",cnt,r[q].size(),m/r[q].size(),r[q][r[q].size()*99/100],best[q]); }
 for(int q=0;q<2;q++){ D lim=secs*(.4+.3*(q+1)); D cur=best[q]; Inst cu=bi[q]; while(el()<lim){ I=cu; int i=rng()%K; D u=U(); if(u<.3) I.p[i]=min(1.,max(0.,U()<.5?I.p[i]*exp(U()-.5):1-(1-I.p[i])*exp(U()-.5))); else if(u<.9){ int t=rng()%T,a=rng()%N,b=a+rng()%(N-a); D f=U()<.2?0:U()<.3?1/max(1e-9,I.l[i][t][a]):exp((U()-.5)); for(int n=a;n<=b;n++) I.l[i][t][n]=min(1.,I.l[i][t][n]*f); if(U()<.3) for(int n=0;n<=a;n++) I.l[i][1-t][n]=I.l[i][t][n]; for(int s=0;s<T;s++)for(int n=1;n<N;n++) I.l[i][s][n]=min(I.l[i][s][n],I.l[i][s][n-1]); } else { Inst k=I; randi(); Inst z=I; I=k; I.p[i]=z.p[i]; memcpy(I.l[i],z.l[i],sizeof z.l[i]); }
   D e=eval()[q]; if(e>=cur){ cur=e; cu=I; } }
  printf("K %d N %d lib %s climbed worst %.4f\n",K,N,q?"switch":"stay",cur); for(int i=0;i<K;i++){ printf("  p0 %.4f",cu.p[i]); for(int t=0;t<T;t++){printf(" |"); for(int n=0;n<N;n++)printf(" %.3f",cu.l[i][t][n]);} puts(""); } } }
