# How much of the climb that the later critic sees at old places did the real later actor take, against acts free at each place and against the local-hill formula? (Kept lives, keep_lives.py.)
import sys, numpy as np, torch
sys.argv=["x"]; src=open("benchmarks/session_theory_v1/belief/update_price/exact_doubt.py").read().split("ns = [int")[0]; exec(src)
for n,n2 in ((30000,100000),(100000,300000)):
    for life in range(2):
        kept,net,_=load(n,life); _,net2,_=load(n2,life); rows=kept["rows"][life].to(dev).double()
        dice=np.random.default_rng(3); S=rows[torch.tensor(dice.integers(0,n,3000),device=dev),:17]; E=torch.eye(6,device=dev,dtype=torch.double)
        with torch.no_grad(): u1,u2=acting(net,S),acting(net2,S)
        q=lambda u: layers(net2,S,u)[0]
        m1=layers(net,S,u1)[1]; m2=layers(net2,S,u1)[1]
        K=-torch.stack([(layers(net2,S,u1+h*x)[1]-layers(net2,S,u1-h*x)[1])[:,j]/(2*h) for j,x in enumerate(E)],1); hill=(K>.1).double(); K=K.clamp(min=.1)
        z=torch.minimum(torch.maximum(m2/K,-1-u1),1-u1); foreseen=((m2*z-K*z*z/2)*hill).sum(1).mean()
        # best acts for the later critic, each place free, by plain climbing from both actors
        best=None
        for start in (u1,u2):
            u=start.clone()
            for i in range(150): g=layers(net2,S,u)[1]; u=(u+.03*torch.sign(g)*(1-i/150)).clamp(-1,1)
            best=q(u) if best is None else torch.maximum(best,q(u))
        one=q(u2)-q(u1); free=best-q(u1)
        print(f"{n}->{n2} life {life}: later critic's gain on old places, a turn: by the later actor {one.mean():.2f} (sd of mean {one.std()/3000**.5:.2f}), acts free at each place {free.mean():.2f}, local hills formula {foreseen:.2f}; actor's share of free {one.mean()/free.mean():.2f}; actor left {(best-q(u2)).mean():.2f}; acts moved rms {(u2-u1).square().mean().sqrt():.2f}",flush=True)
