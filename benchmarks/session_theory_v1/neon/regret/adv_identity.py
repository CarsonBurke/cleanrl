# exact enumeration on a full history tree: 3 acts, 2 landings, T=4, random history-dependent acts/landings/pay/claims
import numpy as np, itertools
r=np.random.default_rng(1); T=4; A=3; W=2
tab={}
def node(h):
    if h not in tab:
        tab[h]=(r.dirichlet(np.ones(A)), r.dirichlet(np.ones(W),A), r.normal(size=(A,W)), r.normal(size=A), r.normal())
    return tab[h]
def V(h):
    if len(h)==T: return 0.
    return node(h)[0]@Q(h)
def Q(h):
    p,L,pay,_,_=node(h)
    return np.array([sum(L[a,w]*(pay[a,w]+V(h+((a,w),))) for w in range(W)) for a in range(A)])
Vh=lambda h: 0. if len(h)==T else node(h)[4]          # claimed V, free; claimed Q = Vh + centred adv
def adv(h): p,_,_,q,_=node(h); return q-p@q
P=[];G=[];S=[];Y=[];act=land=0.; actQ=0.
def walk(h,pr,g,s,y):
    global act,land
    if len(h)==T: P.append(pr);G.append(g);S.append(s);Y.append(y);return
    p,L,pay,_,_=node(h); q=Q(h); v=p@q; ad=adv(h)
    act+=pr*(p@(ad-(q-v))**2)
    for a in range(A):
        nxt=np.array([pay[a,w]+V(h+((a,w),)) for w in range(W)])
        land+=pr*p[a]*(L[a]@(nxt-q[a])**2)
        # b = e_t - E[v_{t+1}|h,a], e=Qhat-Q, Qhat centred adv + Vh, v=Vh-V
        b=(Vh(h)+ad[a]-q[a])-sum(L[a,w]*(Vh(h+((a,w),))-V(h+((a,w),))) for w in range(W))
        for w in range(W): walk(h+((a,w),),pr*p[a]*L[a,w],g+pay[a,w],s+ad[a],y+b)
walk((),1.,0.,0.,0.)
P,G,S,Y=map(np.array,(P,G,S,Y)); var=lambda x:P@(x-P@x)**2
print("sum P",P.sum())
print("Var(G-sum adv)",var(G-S)," act err + landing luck",act+land," act",act," luck",land)
print("Astra: act err",act,"<= Var(Y)",var(Y))
