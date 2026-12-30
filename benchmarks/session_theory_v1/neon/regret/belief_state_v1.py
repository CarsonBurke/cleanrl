"""352: 340's facts memory with the belief itself as part of the state, on 351's hidden bits.  No bonus, no added luck, no reach.
A bit is on with chance q (shown); drawn anew with a new q half the time (seen).  Act 1 pays bit-2/5 plus luck +-1 and shows the bit; act 0 pays 0.  pay shift c is added to every turn.
Belief: m = chance it is on, u = m(1-m).  The reader knows pay from its belief.  It learns from its own rows only: how m,u land after each act (effect of the act starts at 0) and h over (m,u), average pay, least squares on lived rows.
Act = best of pay + landing worth.  readers: now (pay only), h(m), h(m,u), ideal (try when q > 1/4, exact).
Guess before running: with q spread over [0,.8] the h(m,u) reader wins over 80% of the gap between now and ideal, h(m) under 20%, unchanged by c; with q always 1/3 nothing starts and all but ideal earn 0.
Usage: belief_state_v1.py spread|narrow|one c"""
import sys, numpy as np
kind,c=sys.argv[1],float(sys.argv[2]); T,n=10000,600; lo,hi={"spread":(0,.8),"narrow":(.2,.45),"one":(1/3,1/3)}[kind]
ks=("now","h(m)","h(m,u)","ideal"); out={}
for k in ks:
    g=np.random.default_rng(1); d={"h(m)":1,"h(m,u)":2}.get(k,0); ph=lambda m:np.stack([m,m*(1-m)][:d],1) if d else np.zeros((n,0))
    q=g.uniform(lo,hi,n); bit=g.random(n)<q; m=q.copy(); known=np.zeros(n,bool); A=np.tile(np.eye(1+d)*1e-6,(n,1,1)); b=np.zeros((n,1+d)); X=np.tile(np.eye(2*(1+d)),(n,1,1)); Y=np.zeros((n,2*(1+d),d)); R=np.zeros(n); tr=np.zeros((3,n)); lx=np.zeros(n); rec=[]
    A[:,1:,1:]+=np.eye(d)
    for t in range(1,T+1):
        f=ph(m); one=np.concatenate([np.ones((n,1)),f],1); gain=m-.4
        if d and t>1:
            w=np.linalg.solve(A,b[:,:,None])[:,1:,0]; be=np.linalg.solve(X,Y)[:,1+d:]; gain=gain+np.einsum('ni,nij,nj->n',one,be,w)
        a=(gain>0) if k!="ideal" else np.where(known,bit,m>.25); luck=g.choice([-1.,1.],n); pay=a*(bit-.4+luck)+c; R+=a*(bit-.4)
        mid=(~known)&(m>.25)&(m<.4); tr[0]+=mid&(t>T//2); tr[1]+=mid&a&(t>T//2)
        known|=a; m=np.where(known,bit,m); new=g.random(n)<.5; q=g.uniform(lo,hi,n); nb=g.random(n)<q; bit=np.where(new,nb,bit); m=np.where(new,q,m); known&=~new
        if d:
            f2=ph(m); A+=one[:,:,None]*np.concatenate([np.ones((n,1)),f-f2],1)[:,None]; b+=one*pay[:,None]; x=np.concatenate([one,a[:,None]*one],1); X+=x[:,:,None]*x[:,None]; Y+=x[:,:,None]*f2[:,None]
        if t in (300,3000,T): rec.append(R.copy())
    out[k]=(rec,tr[1].sum()/max(tr[0].sum(),1),np.median(np.linalg.solve(A,b[:,:,None])[:,:,0],0).round(2) if d else "")
for i,t in enumerate((300,3000,T)): z,o=out["now"][0][i],out["ideal"][0][i]; print(f"{kind} c={c} turns {t}: "+"  ".join(f"{k} {out[k][0][i].mean()/t:.4f}" for k in ks)+"  | share of the gap: "+"  ".join(f"{k} {((out[k][0][i]-z).mean()/(o-z).mean()):.2f}±{((out[k][0][i]-z).std()/n**.5/(o-z).mean()):.2f}" for k in ks[1:3]))
print("  tries when 1/4<q<2/5, second half:",{k:round(float(out[k][1]),2) for k in ks},"| pay rate, worth of m,u:",out["h(m)"][2],out["h(m,u)"][2],flush=True)
