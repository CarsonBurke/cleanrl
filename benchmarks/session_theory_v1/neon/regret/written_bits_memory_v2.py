"""One objective for all: (loss of predicting the next report) + nu * (nats really written per row), steady state,
known stream x' = Ax + w, y = Cx + v. Exact covariances, no sampling.
 belief: J (precision of the memory), J <= B(J) = (A J^-1 A' + Q)^-1 + C'R^-1C; written = 516.
   starts: (a) the best at a straight price on precision (508, convex), same nu; (b) nearly empty; (c) random; (d) rich: nearly all kept.
 net: M' = F M + G y + unit noise, K = D numbers, free F, G, best linear read; written = .5 ld(I + cov(FM+Gy)).
Guess: belief never above the best net; empty starts sometimes rest high; (a) mostly does not."""
import numpy as np, torch, time
from scipy.optimize import minimize
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
inv=torch.linalg.inv; ld=lambda a:torch.linalg.slogdet(a)[1]; T=torch.tensor
SLOPE=[]
def lyap(A,Q):
    n=len(A); return torch.linalg.solve(torch.eye(n*n)-torch.kron(A,A),Q.reshape(-1)).reshape(n,n)
def go(f,x0,it=600):
    def fg(x):
        t=T(x).requires_grad_(); v=f(t)
        if not torch.isfinite(v): return 1e12,np.zeros_like(x)
        v.backward(); g=t.grad.numpy(); return (float(v),g) if np.isfinite(g).all() else (1e12,np.zeros_like(x))
    x=x0; v0=np.inf
    for _ in range(6):               # restart (fresh curvature) until the slope is flat
        r=minimize(fg,x,jac=True,method="L-BFGS-B",options=dict(maxiter=it,ftol=1e-14,gtol=1e-8,maxls=40)); x=r.x
        s=abs(np.asarray(r.jac)).max()
        if s<1e-5 or v0-r.fun<1e-12: break
        v0=r.fun
    SLOPE.append(s if r.fun<1e11 else np.inf); return r.fun,x
def stream(rng,D,p,rad):
    A=rng.normal(size=(D,D)); A*=rad/abs(np.linalg.eigvals(A)).max(); q=rng.normal(size=(D,D)); Q=q@q.T/D+.05*np.eye(D)
    A,Q=T(A),T(Q); X=lyap(A,Q); C=T(rng.normal(size=(p,D))); C=C/torch.sqrt(torch.diag(C@X@C.T))[:,None]; return A,Q,C,.1*torch.eye(p),X
def msqrt(S): w,v=np.linalg.eigh((S+S.T)/2); return (v*np.sqrt(np.maximum(w,0)))@v.T
def solve(rng,A,Q,C,R,X,nu):
    D=len(A); p=len(C); I=torch.eye(D); P=inv(X); Pc=torch.linalg.cholesky(P); H=C@A; row=C.T@inv(R)@C
    base=float(torch.trace(H@X@H.T)); n=lambda t:t.detach().numpy()
    ny=dict(A=n(A),Q=n(Q),row=n(row),X=n(X))
    # belief writer: M = W * (Bayes mean before the cut) + unit noise, W free D x D: every allowed J, always allowed
    def pre(Cp): return inv(inv(A@Cp@A.T+Q)+row)
    def cut(Cp,W): G=X-pre(Cp); K=G@W.T; return X-K@torch.linalg.solve(W@K+I,K.T)
    def settle(W):
        c=ny["X"]; i=np.linalg.inv
        for k in range(4000):
            G=ny["X"]-i(i(ny["A"]@c@ny["A"].T+ny["Q"])+ny["row"]); K=G@W.T; new=ny["X"]-K@np.linalg.solve(W@K+np.eye(D),K.T)
            if abs(new-c).max()<1e-13: break
            c=new
        if abs(new-c).max()>1e-9: raise FloatingPointError
        return new
    def belief(x):                  # exact slope through the steady state (implicit)
        W=x.reshape(D,D)
        try: Cs=T(settle(n(W)))
        except (FloatingPointError,np.linalg.LinAlgError): return (x*0).sum()+float("inf")
        G=X-pre(Cs)
        if float(ld(I+W@G@W.T))<0 or float(torch.linalg.eigvalsh(Cs)[0])<0 or float(abs(W).max())>1e4: return (x*0).sum()+float("inf")
        y=Cs.clone().requires_grad_(); g=cut(y,W)
        val=lambda c:torch.trace(H@c@H.T)+nu*.5*ld(I+W@(X-pre(c))@W.T)
        Jc=torch.autograd.functional.jacobian(lambda c:cut(c,W.detach()),Cs).reshape(D*D,D*D)
        v=torch.autograd.grad(val(y),y)[0].reshape(-1)          # slope wrt the steady state
        lam=torch.linalg.solve(torch.eye(D*D)-Jc.T,v)
        return val(Cs)+(lam.detach()*(cut(Cs,W)-Cs).reshape(-1)).sum()
    def W_of(j):
        Cj=np.linalg.inv(j); E=n(pre(T(Cj))); L=msqrt(ny["X"]-E); Li=np.linalg.pinv(L); U=Li@(ny["X"]-Cj)@Li
        w,v=np.linalg.eigh((U+U.T)/2); w=np.clip(w,0,1-1e-6); return ((v*np.sqrt(w/(1-w)))@v.T@Li).reshape(-1)
    # straight price on precision (508): convex in J, inside barrier, from a surely allowed J
    def straight(mu):
        def f(x):
            F=x.reshape(D,D); j=P+Pc@F@F.T@Pc.T; g=inv(A@inv(j)@A.T+Q)+row-j; c,info=torch.linalg.cholesky_ex((g+g.T)/2)
            if info: return (x*0).sum()+float("inf")
            return torch.trace(H@inv(j)@H.T)+nu*.5*torch.trace(X@(j-P))-2*mu*torch.log(torch.diag(c)).sum()
        return f
    j=np.linalg.inv(settle(3*np.eye(D))); q=n(inv(Pc)); x=msqrt(q@(j-n(P))@q.T).reshape(-1)
    for mu in (.1,.01,.001,1e-4): v,x=go(straight(mu),x,200); assert v<1e11
    F=x.reshape(D,D); W0=W_of(n(P)+n(Pc)@F@F.T@n(Pc).T); prec=float(belief(T(W0)))
    E_=lambda x0:(lambda v:[v,SLOPE[-1]])(go(belief,x0,150)[0]); a=E_(W0)
    e=[E_(s*rng.normal(size=D*D)) for s in (.01,.01)]; c=[E_(s*rng.normal(size=D*D)) for s in (.5,2.)]
    full=[E_(3*np.eye(D).reshape(-1))]
    pre_=prec; bad=lambda x:(x*0).sum()+float("inf")
    K=D
    def scaled(s):          # start with the memory step's radius at most .9, so no start is unstable
        F=s*rng.normal(size=(K,K)); m=abs(np.linalg.eigvals(F)).max(); F*=min(1,.9/m); return np.r_[F.reshape(-1),s*rng.normal(size=K*p)]
    starts=[scaled(s) for s in (.05,.1,.3,.3,.6,.6)]
    def net(x):
        F=x[:K*K].reshape(K,K); G=x[K*K:].reshape(K,p); W=torch.zeros(D+K,D+K); 
        Z=torch.cat([torch.cat([A,torch.zeros(D,K)],1),torch.cat([G@C@A,F],1)],0)
        n=torch.cat([torch.cat([Q,Q@C.T@G.T],1),torch.cat([G@C@Q,G@(C@Q@C.T+R)@G.T+torch.eye(K)],1)],0)
        if float(torch.linalg.eigvals(F).abs().max())>=.9999: return bad(x)
        S=lyap(Z,n); c=S[:D,D:]; m=S[D:,D:]; E=X-c@torch.linalg.solve(m,c.T)
        return torch.trace(H@E@H.T)+nu*.5*ld(m)     # cov(FM+Gy) = m - I
    r=[(lambda v:[v,SLOPE[-1]])(go(net,x0,200)[0]) for x0 in starts]
    richv=full; full=X
    for _ in range(400): full=inv(inv(A@full@A.T+Q)+row)
    return dict(nothing=base,all_kept=float(torch.trace(H@full@H.T)),precision_only=pre_,belief=[a],empty=e,random=c,rich=richv,net=r)
if __name__=="__main__":
    import sys,json; from concurrent.futures import ProcessPoolExecutor as Pool
    k=int(sys.argv[1]); t0=time.time(); out=[]
    for nu in (.02,.1):
        rng=np.random.default_rng(100+k); s=stream(rng,3+k%2,1+k//2%2,(.9,.98)[k//4%2]); d=solve(rng,*s,nu); d.update(k=k,nu=nu); out.append(d)
    print("RES",json.dumps(out)); print("seconds",round(time.time()-t0))
