"""355: 353 with the landing of the BELIEF learnt as one law shared over places (the belief's own write does not know the place); h still reads place and belief together.
shared: landing of (m,u) from (1,m,u) for each act, own rows with no renewal; worth of an act = pay + (how the act moves the landed belief) . h at this place.  joint: 353's place+belief reader (landing learnt for all products).
Guess before running (after Astra's rank count): 'four' .6 or more against joint's .27, 'mix' about .8 and faster than joint early.
Usage: belief_place_v2.py four|mix [pay shift]"""
import sys, numpy as np
kind=sys.argv[1]; T,n=10000,400; F=np.array([(.1,1,.4),(.3,.1,.6),(.3,1,.4),(.6,1,.4)]); out={}
c0=float(sys.argv[2]) if len(sys.argv)>2 else 0.; ks=("now","joint","shared","ideal")
def draw(g): 
    if kind=="four": i=g.integers(0,4,n); return i,F[i]
    return np.zeros(n,int),np.stack([g.uniform(0,.8,n),g.uniform(0,2,n),g.uniform(.2,.7,n)],1)
def ph(k,m,i,z):
    u=m*(1-m); s,c=z[:,1],z[:,2]
    if k=="belief": return np.stack([m,u],1)
    if k in("joint","shared"): return np.stack([p*b for p in (1+0*s,s,c,s*c) for b in (1+0*m,m,u)][1:],1)
    if k=="bins": b=np.where(m==0,0,np.where(m==1,1,2)); f=np.zeros((n,12)); f[np.arange(n),3*i+b]=1; return f[:,1:]
    return np.zeros((n,0))
for k in ks:
    g=np.random.default_rng(1); i,z=draw(g); bit=g.random(n)<z[:,0]; m=z[:,0].copy(); known=np.zeros(n,bool); D=ph(k,m,i,z).shape[1]
    A=np.zeros((n,1+D,1+D)); A[:]=np.diag([1e-6]+[1.]*D); b=np.zeros((n,1+D)); X=np.tile(np.eye(2*(1+D)),(n,1,1)); Y=np.zeros((n,2*(1+D),D)); R=np.zeros(n); rec=[]; fr=np.zeros((4,2)); Xb=np.tile(np.eye(6),(n,1,1)); Yb=np.zeros((n,6,2)); st=np.zeros(n)
    for t in range(1,T+1):
        f=ph(k,m,i,z); one=np.concatenate([np.ones((n,1)),f],1); gain=z[:,1]*(m-z[:,2])
        if k=="shared" and t>1:
            w=np.linalg.solve(A,b[:,:,None])[:,1:,0] if (t<100 or t%10==0) else w; be=np.linalg.solve(Xb,Yb)[:,3:] if (t<100 or t%10==0) else be
            ob=np.stack([1+0*m,m,m*(1-m)],1); dl=np.einsum('ni,nij->nj',ob,be); P4=np.stack([1+0*m,z[:,1],z[:,2],z[:,1]*z[:,2]],1); hb=np.concatenate([np.zeros((n,1)),w],1).reshape(n,4,3)[:,:,1:]
            gain=gain+(st/(t-1))*np.einsum('np,npj,nj->n',P4,hb,dl)
        elif D and t>1:
            if t<100 or t%10==0: W=np.einsum('nij,nj->ni',np.linalg.solve(X,Y)[:,1+D:],np.linalg.solve(A,b[:,:,None])[:,1:,0])      # after 100 turns the read is refreshed every 10th turn, for speed only
            gain=gain+(one*W).sum(1)
        a=(gain>0) if k!="ideal" else np.where(known,bit,m-z[:,2]+m*(1-z[:,2])>0); mu=a*z[:,1]*(bit-z[:,2]); R+=mu; pay=mu+a*g.choice([-1.,1.],n)+c0
        if t>T//2 and kind=="four": np.add.at(fr,(i[fresh],a[fresh].astype(int)),1)
        o0=np.stack([1+0*m,m,m*(1-m)],1); known|=a; m=np.where(known,bit,m); new=g.random(n)<.5; i2,z2=draw(g); nb=g.random(n)<z2[:,0]; i=np.where(new,i2,i); z=np.where(new[:,None],z2,z); bit=np.where(new,nb,bit); m=np.where(new,z2[:,0],m); known&=~new; fresh=new; st+=~new; xb=np.concatenate([o0,a[:,None]*o0],1)*(~new)[:,None]; Xb+=xb[:,:,None]*xb[:,None]; Yb+=xb[:,:,None]*np.stack([m,m*(1-m)],1)[:,None]
        if D:
            f2=ph(k,m,i,z); A+=one[:,:,None]*np.concatenate([np.ones((n,1)),f-f2],1)[:,None]; b+=one*pay[:,None]; x=np.concatenate([one,a[:,None]*one],1); X+=x[:,:,None]*x[:,None]; Y+=x[:,:,None]*f2[:,None]
        if t in (300,3000,T): rec.append(R.copy())
    out[k]=rec; print(f"{kind} {k:13} pay a turn at 300/3000/{T}: "+" ".join(f"{r.mean()/t:.4f}" for r,t in zip(rec,(300,3000,T)))+"  ahead of now by: "+" ".join(f"{(r-z0).mean()/1:.0f}" if 0 else f"{((r.mean()-z0.mean())):.0f}" for r,z0 in zip(rec,out[ks[0]]))+(f"  tries on fresh kinds {(fr[:,1]/fr.sum(1)).round(2)}" if kind=="four" else ""),flush=True)
for j in (0,1,2): print("share at",(300,3000,T)[j],{k:round(float((out[k][j]-out["now"][j]).mean()/(out["ideal"][j]-out["now"][j]).mean()),2) for k in ks[1:-1]},"±",round(float((out[ks[2]][j]-out["now"][j]).std()/n**.5/(out["ideal"][j]-out["now"][j]).mean()),2))
