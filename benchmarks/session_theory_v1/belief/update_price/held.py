# Weights truly held: 32 separate lives of 4000 turns, no resets inside. Lives are independent by construction, so <a,b> across lives is the true slope squared and the rest is leak.
import sys,numpy as np,torch,gymnasium as gym
from concurrent.futures import ThreadPoolExecutor
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics,circle_coordinates,sense
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1);at=int(sys.argv[1]);E,T,B=32,4000,50;C=T//B
c=torch.load(P+'step_%d.cleanrl_model'%(at*1000),map_location=dev,weights_only=False)
A=Actor(18,6,state_dependent=True).to(dev);A.load_state_dict(c['actor']);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev);Q.load_state_dict(c['critic'])
for p in[*N.parameters(),*Q.parameters()]:p.requires_grad_(False)
envs=[gym.make('HalfCheetah-v4',exclude_current_positions_from_observation=True,max_episode_steps=10**9) for _ in range(E)];circ=circle_coordinates(envs[0].unwrapped.model)
o=np.stack([e.reset(seed=1000+i)[0] for i,e in enumerate(envs)]);S=np.zeros((T,E,18),'f4');U=np.zeros((T,E,6),'f4');Rw=np.zeros((T,E),'f4')
with ThreadPoolExecutor(2) as pool,torch.no_grad():
    for t in range(T):
        s=sense(o,circ);x=torch.tensor(s,device=dev);m,l=A(x,N.zs(x));a=(m+l.exp()*torch.randn_like(m)).clamp(-1,1).cpu().numpy()
        z=[f for q in pool.map(lambda I:[envs[i].step(a[i]) for i in I],(range(0,E//2),range(E//2,E))) for f in q]
        S[t],U[t]=s,a;Rw[t]=[f[1] for f in z];o=np.stack([f[0] for f in z])
q=Rw.reshape(4,1000,E).mean(1);print('held at %dk; pay a turn by thousand turns, mean over lives'%at,q.mean(1).round(2),'spread between lives',q.std(1).round(2),'| lives below half the median:',[int((k<np.median(k)/2).sum()) for k in q])
ap=list(A.parameters());G=[];SS=torch.tensor(S,device=dev)
for e in range(E):
    for k in range(C):
        s=SS[k*B:(k+1)*B,e];zs=N.zs(s);m,l=A(s,zs);u=m+l.exp()*torch.randn_like(m)
        G.append(torch.cat([z.flatten() for z in torch.autograd.grad(Q(s,u,N.zsa(zs,u),zs).mean(),ap)]))
G=torch.stack(G);G0=G
for name in('raw','adam'):
    if name=='adam':G=G0/(G0.pow(2).mean(0).sqrt()+1e-12)
    K=(G@G.T).double().cpu().numpy().reshape(E,C,E,C)
    def run(keep,tag):
        n0=len(keep);KK=K[np.ix_(keep,range(C),keep,range(C))]
        same=np.einsum('iajb->ab',KK*np.eye(n0)[:,None,:,None])/n0;cross=(KK.sum((0,2))-same*n0)/(n0*(n0-1));D=same-cross;out=[]
        for n,gap in((1,0),(1,1),(1,4),(1,16),(1,40),(4,0),(10,0),(20,0),(20,20)):
            l=v=m=0;st=range(4,C-2*n-gap+1)
            for i in st:a,b=slice(i,i+n),slice(i+n+gap,i+2*n+gap);l+=D[a,b].mean();v+=D[a,a].mean();m+=cross[a,b].mean()
            out.append('%d+%d %+.3f %+.2f'%(n*B,gap*B,l/v,l/m))
        print(' ',name,tag,' | '.join(out))
    run(list(range(E)),'all lives   ')
    ok=np.nonzero(q[1:].min(0)>np.median(q[1:])*.7)[0]
    if 3<len(ok)<E:run(list(ok),'%d good lives'%len(ok))
