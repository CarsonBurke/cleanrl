"""Critic = least loss of a few rules played out from the present belief (best_of). H = 2 N as in rate_and_factor. Everything exact but for noise put in on purpose.
World 1: good/bad world of critic_grid.py (safe, try, probe). World 2: the arm with noisy estimates."""
import numpy as np
from scipy.special import betainc
rng=np.random.default_rng(1)
# ---------- world 1
X=80;xs=np.arange(-X,X+1);R=np.log(1.5)
def w1(p0):
    p=1/(1+np.exp(-(np.log(p0/(1-p0))+R*xs)));C=[];T=[];n=len(xs);i=np.arange(n)
    for cg,cb,s in ((.1,0,0),(0,.1,1),(.3,.3,6)):
        u=1.5**s/(1+1.5**s);pu=p*u+(1-p)*(1-u);C.append(p*cg+(1-p)*cb);M=np.zeros((n,n))
        if s==0: M=np.eye(n)
        else: np.add.at(M,(i,np.minimum(i+s,n-1)),pu);np.add.at(M,(i,np.maximum(i-s,0)),1-pu)
        T.append(M)
    return p,np.array(C),T
def val(pol,C,T,g):
    n=C.shape[1];i=np.arange(n);P=np.array([T[pol[j]][j] for j in i]);return np.linalg.solve(np.eye(n)-g*P,C[pol,i])
def loss(pol,C,T,N,x0):
    n=C.shape[1];i=np.arange(n);P=np.array([T[pol[j]][j] for j in i]);c=C[pol,i];o=np.zeros(n);o[x0]=1;L=0
    for _ in range(N): L+=o@c;o=o@P
    return L
def opt(C,T,N,x0):
    U=np.zeros(C.shape[1])
    for _ in range(N): U=(C+np.array([M@U for M in T])).min(0)
    return U[x0]
print('GOOD/BAD WORLD: loss over optimum for each rule alone, and for the best of the list at each belief')
for p0 in (.5,.1):
    p,C,T=w1(p0);n=len(p);i=np.arange(n);v=p*(1-p)
    for N in (16,64,256,1024,4096):
        H=2*N;g=1-1/H;o=opt(C,T,N,X)
        greedy=np.argmin(C,0)
        # Lai bonus: sd of the next value of a plan = sd of its loss over the belief here (losses 0/.1), info = LR of one try
        sd=np.sqrt(2*np.log1p(H*v*.16))*.1*np.sqrt(v);lai=np.argmin(C-np.array([0*sd,sd,0*sd]),0)
        camp=[]
        for z in (2,4,6,9,12,15):       # probe until the odds pass (3/2)^z either way, then greedy
            camp.append(np.where(np.abs(np.log(p/(1-p)))<z*R,2,greedy))
        P=[greedy,lai]+camp;J=np.array([val(q,C,T,g) for q in P]);k=J.argmin(0);S=np.array(P)[k,i]
        r=[loss(q,C,T,N,X)/o for q in P];b=loss(S,C,T,N,X)
        assert b<=2*J[:,X].min()*(1+1e-9)
        print(f"start {p0} N={N:5d} greedy {r[0]:6.2f} lai {r[1]:6.2f} best probing campaign {min(r[2:]):5.2f} worst {max(r[2:]):6.2f} | best of list {b/o:5.2f} | bound 2 min J / optimum {2*J[:,X].min()/o:5.2f}",flush=True)
# ---------- world 2
lam=.6;NM=1024;nn=[np.arange(c+1.) for c in range(NM+1)];mean=[(1+nn[c])/(2+c) for c in range(NM+1)]
def losses(a,b):
    F=betainc(a,b,lam);F1=betainc(a+1,b,lam);m=a/(a+b);return np.maximum(lam*F-m*F1,0),np.maximum(m*(1-F1)-lam*(1-F),0)
CA,CS=zip(*[losses(1+nn[c],1+c-nn[c]) for c in range(NM+1)])
sd=[np.sqrt(mean[c]*(1-mean[c])/(c+3)) for c in range(NM+1)]
def optN(N):
    V=np.zeros(N+1)
    for c in range(N-1,-1,-1): V=np.minimum(CA[c]+mean[c]*V[1:]+(1-mean[c])*V[:-1],CS[c]*(N-c))
    return V[0]
print('ARM with noise: every estimate J_i(belief) is off by a factor 1 + delta z, z normal, drawn once per belief and rule. mean of 20 draws')
ks=(4,16,64)
for N in (64,256,1024):
    H=2*N;g=1-1/H;now=[np.minimum(CS[c],CA[c])*H for c in range(NM+1)];Js=[now];go=[[CA[c]<CS[c] for c in range(NM+1)]]
    for kap in ks:
        W=[None]*(NM+1);A=[None]*(NM+1);W[NM]=now[NM];A[NM]=CA[NM]<CS[NM]
        for c in range(NM-1,-1,-1):
            A[c]=CA[c]-np.sqrt(2*np.log1p(H/(c+3.)/kap))*sd[c]<CS[c];W[c]=np.where(A[c],CA[c]+g*(mean[c]*W[c+1][1:]+(1-mean[c])*W[c+1][:-1]),now[c])
        Js.append(W);go.append(A)
    o=optN(N)
    for dl in (0,.03,.1,.3,1.):
        res=[]
        for _ in range(1 if dl==0 else 20):
            E=[[Js[i][c]*np.maximum(1+dl*rng.standard_normal(c+1),0) for c in range(NM+1)] for i in range(len(Js))]
            V=[];arm=[]
            for c in range(NM+1):
                e=np.array([E[i][c] for i in range(len(Js))]);k=e.argmin(0);V.append(e.min(0));arm.append(np.array([go[i][c] for i in range(len(Js))])[k,np.arange(c+1)])
            m=np.ones(1);L=0;D=0;rl=0;rd=0
            for c in range(N):
                st=m*~arm[c];ar=m*arm[c];rl+=(st*CS[c]).sum();rd+=(st*np.maximum(CS[c]+g*V[c]-V[c],0)).sum();L+=rl+(ar*CA[c]).sum()
                nx=mean[c]*V[c+1][1:]+(1-mean[c])*V[c+1][:-1];D+=rd+(ar*np.maximum(CA[c]+g*nx-V[c],0)).sum()
                q=np.zeros(c+2);q[1:]+=ar*mean[c];q[:-1]+=ar*(1-mean[c]);m=q
            assert g**N*L<=V[0][0]+D+1e-9
            res.append((L/o,D/o,2*(V[0][0]+D)/o))
        r=np.mean(res,0);print(f"N={N:5d} delta {dl:4.2f}: loss/optimum {r[0]:5.2f} own-path d/optimum {r[1]:6.2f} bound/optimum {r[2]:6.2f}",flush=True)
