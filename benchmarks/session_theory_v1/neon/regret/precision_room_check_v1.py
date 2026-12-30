"""Room counted as total precision (sum of signal-to-noise of the memory's numbers), not as a count of numbers.
What memory t knows of the state is a precision matrix J_t; S_t=J_t-P0 >= 0. Allowed: J_t <= step(J_{t-1}) + row,
trace(X S_t) <= rho. (1) midpoint test: is a halfway mix of two allowed lives allowed, and pays at least the
mean? (2) Astra's stream (b,c): the trap (keep U, then Z)
against keeping V, blended in precision: does pay rise at once, and is every blend allowed?"""
import numpy as np
rng=np.random.default_rng(1); inv=np.linalg.inv
def psd(n,k,s=1.): 
    a=rng.normal(size=(n,k)); return s*a@a.T
def sq(S): w,v=np.linalg.eigh((S+S.T)/2); return (v*np.sqrt(np.maximum(w,0)))@v.T
def life(D,A,Q,rows,P0,rho):
    """random allowed life: each J below what Bayes gives, room obeyed"""
    J=P0.copy(); out=[]
    for t,R in enumerate(rows):
        F=inv(A@inv(J)@A.T+Q)+R if t else P0+R
        L=sq(F-Xi[t]); c=np.diag(rng.random(D)); q,_=np.linalg.qr(rng.normal(size=(D,D))); S=L@q@c@q.T@L
        S*=min(1,rho/np.trace(X[t]@S)); J=Xi[t]+S; out.append(J)
    return out
bad=pay=0; n=0
for _ in range(400):
    D=3; A=rng.normal(size=(D,D))*.6; Q=psd(D,D,.3)+.05*np.eye(D); T=4; rows=[psd(D,1,4.) for _ in range(T)]
    X=[psd(D,D)+.2*np.eye(D)]
    for t in range(T-1): X.append(A@X[-1]@A.T+Q)
    Xi=[inv(x) for x in X]; P0=Xi[0]; H=[psd(D,1) for _ in range(T)]
    a,b=life(D,A,Q,rows,P0,3.),life(D,A,Q,rows,P0,3.); m=[(x+y)/2 for x,y in zip(a,b)]
    for t in range(T):
        F=inv(A@inv(m[t-1])@A.T+Q)+rows[t] if t else P0+rows[0]
        n+=1; bad+=np.linalg.eigvalsh(F-m[t])[0]<-1e-8 or np.trace(X[t]@(m[t]-Xi[t]))>3+1e-8
        e=lambda J:np.trace(H[t]@inv(J)); pay+=e(m[t])>(e(a[t])+e(b[t]))/2+1e-8
print(f"midpoints of allowed lives: {n} writes, not allowed {bad}, worse than the mean {pay}")

I=np.eye(3); E1=np.diag([1e6,1e6,0.]); E2=np.diag([1.,0,1e6])
def pay2(J1,J2,b,c): C1,C2=inv(J1),inv(J2); return (1-C1[0,0])+b*b*(1-C2[1,1])+c*c*(1-C2[2,2])
def ok(J1,J2,rho): return min(np.linalg.eigvalsh(I+E1-J1)[0],np.linalg.eigvalsh(J1+E2-J2)[0],rho-np.trace(J1-I)+1e-9,rho-np.trace(J2-I)+1e-9)>-1e-8
print("room, blend share of 'keep V': pay (b=2,c=1); whole-number memory falls at once from the trap")
for rho in (1.,5.,50.,1e4):
    trap=(I+np.diag([rho,0,0]),I+np.diag([0,0,rho])); good=(I+np.diag([0,rho,0]),)*2
    r=[]
    for s in (0,.01,.1,.5,.9,1):
        J=[(1-s)*x+s*y for x,y in zip(trap,good)]; assert ok(*J,rho); r.append(pay2(*J,2.,1.))
    print(f"  room {rho:7.0f}: "+"  ".join(f"{s}:{v:.3f}" for s,v in zip((0,.01,.1,.5,.9,1),r)))
