"""Rule with learned critics on a problem whose exact belief is one number. World good/bad. safe: loses .1 if good, shows nothing. try: loses .1 if bad, likelihood ratio 3/2.
probe: loses .3, likelihood ratio (3/2)^6. Critics by policy iteration on a coarse grid of the belief. Everything else (path means, optimum for each N) is exact on the lattice of log odds."""
import numpy as np, sys
X=80; xs=np.arange(-X,X+1); R=np.log(1.5); KS=range(0,14)
def world(p0):
    p=1/(1+np.exp(-(np.log(p0/(1-p0))+R*xs)))
    acts=[]
    for name,cg,cb,s in (('safe',.1,0,0),('try',0,.1,1),('probe',.3,.3,6)):
        u=1.5**s/(1+1.5**s); pu=p*u+(1-p)*(1-u)
        acts.append((p*cg+(1-p)*cb,pu,s))
    return p,acts
def nxt(V,a):   # mean of V after action, on the lattice
    c,pu,s=a
    return V if s==0 else pu*V[np.minimum(np.arange(len(V))+s,len(V)-1)]+(1-pu)*V[np.maximum(np.arange(len(V))-s,0)]
def trans(a):
    c,pu,s=a;n=len(pu);T=np.zeros((n,n));i=np.arange(n)
    if s==0: return np.eye(n)
    np.add.at(T,(i,np.minimum(i+s,n-1)),pu);np.add.at(T,(i,np.maximum(i-s,0)),1-pu);return T
def pi(C,Ts,g):
    pol=np.argmin(C,0);n=C.shape[1];i=np.arange(n)
    for _ in range(200):
        V=np.linalg.solve(np.eye(n)-g*np.array([Ts[pol[j]][j] for j in i]),C[pol,i])
        Q=C+g*np.array([T@V for T in Ts]);new=np.where(Q[pol,i]<=Q.min(0)+1e-12,pol,np.argmin(Q,0))
        if (new==pol).all(): break
        pol=new
    return V
def interp(gr,q,mode):
    """rows: weights of grid points for belief q"""
    W=np.zeros((len(q),len(gr)));j=np.clip(np.searchsorted(gr,q)-1,0,len(gr)-2);f=(q-gr[j])/(gr[j+1]-gr[j]);f=np.clip(f,0,1)
    if mode=='near': f=(f>.5).astype(float)
    i=np.arange(len(q));W[i,j]+=1-f;W[i,j+1]+=f;return W
def coarse(m,mode,k,acts):
    gr=np.linspace(0,1,m);C=[];Ts=[]
    for (cg,cb,s) in ((.1,0,0),(0,.1,1),(.3,.3,6)):
        u=1.5**s/(1+1.5**s);C.append(gr*cg+(1-gr)*cb);pu=gr*u+(1-gr)*(1-u)
        up=gr*u/np.maximum(pu,1e-300);dn=gr*(1-u)/np.maximum(1-pu,1e-300)
        Ts.append(np.eye(m) if s==0 else pu[:,None]*interp(gr,up,mode)+(1-pu)[:,None]*interp(gr,dn,mode))
    return gr,pi(np.array(C),Ts,1-2.0**-k)
def run(p0,crit,label,opt,exactV):
    p,acts=world(p0);C=np.array([a[0] for a in acts]);Ts=[trans(a) for a in acts];n=len(p)
    V=[crit(k) for k in KS];S=[];Nx=[]
    for k in KS:
        nx=np.array([nxt(V[k],a) for a in acts]);Nx.append(nx);S.append(np.argmin(C+(1-2.0**-k)*nx,0))
    q=np.zeros_like(C)
    for s in S: q[s,np.arange(n)]+=1/len(KS)/np.maximum(C[s,np.arange(n)],1e-12)
    q/=q.sum(0);P=sum(q[i][:,None]*Ts[i] for i in range(3));l=(q*C).sum(0)
    # path of the rule
    NM=2**KS[-1];o=np.zeros(n);o[X]=1;L=[0.];occ=np.zeros(n);O={0:occ.copy()};vt={k:[] for k in KS}
    for t in range(NM+1):
        for k in KS:
            if t<=2**k: vt[k].append(o@V[k])
        if t==NM: break
        occ+=o;L.append(L[-1]+o@l);o=o@P
        if (t+1)&t==0: O[t+1]=occ.copy()
    out=[]
    for k in KS:
        N=2**k;g=1-2.0**-k;i=np.arange(n);nx=Nx[k]
        d=np.maximum(0,C[S[k],i]+g*nx[S[k],i]-V[k]);e=np.maximum(0,nx-V[k]);b=np.maximum(0,V[k]-C-g*nx)
        dig=(q*np.where(np.arange(3)[:,None]==S[k],d,e)).sum(0)
        D=O[N]@dig;E=O[N]@(q*e).sum(0)
        lo,oc,ocg,vN=opt[k]  # optimum loss, occupancy by action, discounted occupancy
        B=(oc*b).sum();E2=(oc*e).sum()
        bound=len(KS)*(2*(2*lo+2*B+E2)+D+E)
        paid=O[N]@(q[S[k],i]*C[S[k],i]);v=np.array(vt[k])
        sD=max(0,paid+g*v[1:].sum()-v[:-1].sum());sE=max(0,v.max()-v[0])
        sB=max(0,(ocg*(V[k]-C-g*nx)).sum());sE2=max(0,vN@V[k]-v[0])
        sb=len(KS)*(2*(2*lo+2*sB+sE2)+sD+sE)
        out.append((L[N]/lo,L[N],lo,D,E,B,E2,bound/lo,sD,sE,sB,sE2,sb/lo,np.abs(V[k]-exactV[k])[p>1e-3].max()))
    out=np.array(out);j=int(np.argmax(out[:,0]));z=out[12]
    print(f"{label:14s} worst ratio {out[j,0]:7.2f} at N=2^{j:<2d} | N=4096: ratio {z[0]:7.2f} sup|V err| {z[13]:7.3f} optimum {z[2]:6.3f} rule: own-plan+rise {z[3]:7.3f} rise {z[4]:7.3f}  other: claim {z[5]:7.3f} rise {z[6]:7.3f} bound/opt {z[7]:8.1f} | life sums {z[8]:.3f} {z[9]:.3f} {z[10]:.3f} {z[11]:.3f} bound/opt {z[12]:6.1f}",flush=True)
    assert (out[:,0]<=out[:,7]*(1+1e-9)).all() and (out[:,0]<=out[:,12]*(1+1e-9)).all()
def optimum(p0):
    p,acts=world(p0);C=np.array([a[0] for a in acts]);Ts=[trans(a) for a in acts];n=len(p);i=np.arange(n);res={}
    NM=2**KS[-1];U=np.zeros(n);pol=np.zeros((NM+1,n),int);val={}
    for t in range(1,NM+1):
        Q=C+np.array([nxt(U,a) for a in acts]);pol[t]=np.argmin(Q,0);U=Q.min(0);val[t]=U[X]
    for k in KS:
        N=2**k;g=1-2.0**-k;o=np.zeros(n);o[X]=1;oc=np.zeros((3,n));ocg=np.zeros((3,n))
        for t in range(N):
            a=pol[N-t];new=np.zeros(n)
            for j in range(3):
                w=o*(a==j)
                if w.any():
                    oc[j]+=w;ocg[j]+=w*g**t;new+=w@Ts[j]
            o=new
        res[k]=(val[N],oc,ocg,o)
    return res
for p0 in (.5,.1):
    p,acts=world(p0);C=np.array([a[0] for a in acts]);Ts=[trans(a) for a in acts]
    ex=[pi(C,Ts,1-2.0**-k) for k in KS];opt=optimum(p0);print('start',p0,flush=True)
    run(p0,lambda k:ex[k],'exact',opt,ex)
    for mode in ('lin','near'):
        for m in (129,33,17,9,5,3):
            def cr(k):
                gr,v=coarse(m,mode,k,acts);return interp(gr,p,mode)@v
            run(p0,cr,f'{mode} {m}',opt,ex)
