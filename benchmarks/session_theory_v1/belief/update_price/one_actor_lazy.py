# How much of the measured movement of the act slopes can ONE set of actor weights follow? (Astra's projection, on held-out episodes.)
# z*(s) = shift of the best act after the slopes moved by dm, locally: argmax over the box of (m+dm) z - K z^2/2 less that of m. Fit z* by the actor's own tangent (all actor weights, units of their
# block's spread), ridge chosen on one part, judged on another. Share = 1 - E K|z*-Jd|^2 / E K|z*|^2, K = bend (hills only).
import sys, numpy as np, torch
sys.argv=["x"]; src=open("benchmarks/session_theory_v1/belief/update_price/exact_doubt.py").read().split("ns = [int")[0]; exec(src)
from cleanrl.shared.td7_stack import avg_l1_norm
def actor_layers(net,s):
    p=net["actor"]; zs=zs_net(net["fixed_encoder"],s[None])[0]; w=want.expand(len(s),-1); one=torch.ones(len(s),1,device=dev,dtype=torch.double)
    x0=torch.cat([s,w],1); y0=x0@p[0][0]+p[1][0]; k0=avg_l1_norm(y0); x1=torch.cat([k0,zs,w],1); y1=x1@p[2][0]+p[3][0]; k1=F.relu(y1); y2=k1@p[4][0]+p[5][0]; k2=F.relu(y2); y3=k2@p[6][0]+p[7][0]
    mu=torch.tanh(y3[:,:6]); out=[]
    for j in range(6):
        d=torch.autograd.grad(mu[:,j].sum(),(y0,y1,y2,y3),retain_graph=True); out.append([([x.detach(),one],e) for x,e in zip((x0,x1,k1,k2),d)])
    return mu.detach(),out
def ker(A,B,sc):
    return sum((d@e.T)*(sc[2*l]**2*(x[0]@y[0].T)+sc[2*l+1]**2) for l,((x,d),(y,e)) in enumerate(zip(A,B)))
for n,n2 in ((30000,100000),(100000,300000)):
    for life in range(2):
        kept,net,born=load(n,life); _,net2,_=load(n2,life); rows=kept["rows"][life].to(dev).double()
        for p in net["actor"]: p.requires_grad_()
        dice=np.random.default_rng(3); eps=dice.permutation(n//1000)[:30]; at=torch.tensor((eps[:,None]*1000+np.arange(0,1000,12)).ravel(),device=dev); S=rows[at,:17]; per=len(S)//len(eps)
        mu,T=actor_layers(net,S); m=layers(net,S,mu)[1]; m2=layers(net2,S,mu)[1]; E=torch.eye(6,device=dev,dtype=torch.double)
        K=-torch.stack([(layers(net,S,mu+h*x)[1]-layers(net,S,mu-h*x)[1])[:,j]/(2*h) for j,x in enumerate(E)],1); hill=(K>.1).double(); K=K.clamp(min=.1)
        best=lambda g: torch.minimum(torch.maximum(g/K,-1-mu),1-mu)
        z=(best(m2)-best(m)); sc=[x.detach().square().mean().sqrt().item() for x in net["actor"]]
        N=len(S); tr=torch.arange(N,device=dev)<18*per; va=(~tr)&(torch.arange(N,device=dev)<24*per); te=torch.arange(N,device=dev)>=24*per
        G=torch.cat([torch.cat([ker(T[i],T[j],sc) for j in range(6)],1) for i in range(6)]); W=(K*hill).T.reshape(-1); y=z.T.reshape(-1); R=lambda q:q.repeat(6)
        keep=W>0; a=R(tr)&keep; res=[]
        A=G[a][:,a]; sw=W[a].sqrt()
        for lam in (1e-3,1e-2,.1,1,10,100):
            c=sw*torch.linalg.solve(sw[:,None]*A*sw+lam*G.diagonal().mean()*W[a].mean()*torch.eye(len(sw),device=dev,dtype=torch.double),sw*y[a])
            f=G[:,a]@c; sh=lambda q:(1-(W*(y-f)**2)[q].sum()/(W*y**2)[q].sum()).item(); res.append((sh(R(va)&keep),sh(R(te)&keep),sh(a),lam))
        b=max(res); g=dict(all=((m2-m)**2).mean().item())
        now=(m*z-K*z*z/2+(m2-m)*z)  # value of the free local move under the later slopes
        best_free=((m2*best(m2)-K*best(m2)**2/2)-(m2*best(m)-K*best(m)**2/2))*hill
        print(f"{n}->{n2} life {life}: hills {hill.mean():.2f} | followed by one actor: held-out episodes {b[1]:.3f} (chosen ridge {b[3]}), fitted rows {b[2]:.3f} | all ridges held-out {[round(r[1],3) for r in res]} | free local gain a turn {best_free.sum(1).mean():.3g}, rms move {z.square().mean().sqrt():.2f}",flush=True)
        torch.cuda.empty_cache()
