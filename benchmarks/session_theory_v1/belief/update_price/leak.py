# How much of a stretch's slope noise is still there in the stretch after it? One recorded life, weights held at a checkpoint, slopes on the 30 episodes lived next.
# leak = <a,b> within an episode minus <a,b'> with b' the same turns of the neighbouring episode (place in the episode and drift of the acting weights cancel).
import sys,numpy as np,torch,torch.nn.functional as F
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(0)
L=np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44);E,T,B=30,1000,25;C=T//B
def table(G,name):
    for metric in('raw','adam'):
        g=G/(G.pow(2).mean(0).sqrt()+1e-12) if metric=='adam' else G
        K=(g@g.T).double().cpu().numpy().reshape(E,C,E,C);out=[]
        def pair(n,gap):
            l=v=m=0.;k=0
            for s in range(4,C-2*n-gap+1,max(1,n//2)):
                a=slice(s,s+n);b=slice(s+n+gap,s+2*n+gap)
                X=np.array([[K[i,a,j,b].mean() if abs(i-j)<2 else 0 for j in range(E)] for i in range(E)])
                Y=np.array([[K[i,a,j,a].mean() if abs(i-j)<2 else 0 for j in range(E)] for i in range(E)])
                nb=(np.diag(X,1).mean()+np.diag(X,-1).mean())/2
                l+=np.diag(X).mean()-nb;m+=nb;v+=np.diag(Y).mean()-np.diag(Y,1).mean();k+=1
            return l/k,v/k,m/k
        for n,gap in((1,0),(1,1),(1,4),(1,16),(4,0),(4,4),(8,0),(16,0)):
            l,v,m=pair(n,gap);out.append('%d+%d: %+.3f %+.2f'%(n*B,gap*B,l/v,l/m))
        print('  %-14s %-4s'%(name,metric),' | '.join(out),flush=True)
print('each cell: stretch+gap: leak/noise  leak/true slope squared')
for at in(100,300,500,700,900):
    c=torch.load(P+'step_%d.cleanrl_model'%(at*1000),map_location=dev,weights_only=False)
    A=Actor(18,6,state_dependent=True).to(dev);A.load_state_dict(c['actor']);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev);Q.load_state_dict(c['critic'])
    for p in[*N.parameters(),*Q.parameters()]:p.requires_grad_(False)
    X=torch.tensor(np.array(L[at*1000:at*1000+E*T]),device=dev);eps=torch.randn(E*T,6,device=dev)
    ap=list(A.parameters());cp=[Q.q2.weight,Q.q2.bias,Q.q3.weight,Q.q3.bias];Ga,Gc=[],[]
    for k in range(E*C):
        x=X[k*B:(k+1)*B];s,u,s2,r=x[:,:18],x[:,18:24],x[:,24:42],x[:,42:43];zs=N.zs(s)
        mu,ls=A(s,zs);act=mu+ls.exp()*eps[k*B:(k+1)*B]
        Ga.append(torch.cat([z.flatten() for z in torch.autograd.grad(Q(s,act,N.zsa(zs,act),zs).mean(),ap,allow_unused=True)]))
        with torch.no_grad():
            z2=N.zs(s2);m2,l2=A(s2,z2);a2=(m2+l2.exp()*torch.randn_like(m2)).clamp(-1,1);y=r+.99*Q(s2,a2,N.zsa(z2,a2),z2).min(1,keepdim=True)[0]
        for p in cp:p.requires_grad_(True)
        Gc.append(torch.cat([z.flatten() for z in torch.autograd.grad(-.5*((Q(s,u,N.zsa(zs,u),zs)-y)**2).mean(),cp)]))
        for p in cp:p.requires_grad_(False)
    old=torch.tensor(np.array(L[at*1000-30000:at*1000]),device=dev);ms,sd=old[:,:24].mean(0),old[:,:24].std(0)+1e-3;ds=(old[:,24:42]-old[:,:18]).std(0)+1e-6
    W=torch.randn(24,256,device=dev)*.5/6**.5;b=torch.rand(256,device=dev)*3-1.5
    f=lambda x:torch.cat([torch.tanh((x[:,:24]-ms)/sd@W+b),(x[:,:24]-ms)/sd,torch.ones(len(x),1,device=dev)],1).double();t=lambda x:((x[:,24:42]-x[:,:18])/ds).double()
    H=f(old);M=torch.linalg.solve(H.T@H+.1*torch.eye(H.shape[1],device=dev),H.T@t(old));h=f(X);e=t(X)-h@M
    Gb=torch.einsum('kbi,kbj->kij',h.view(E*C,B,-1),e.view(E*C,B,-1)).flatten(1)/B
    print('weights held from step %dk'%at);table(torch.stack(Ga),'acting');table(torch.stack(Gc),'value');table(Gb.float(),'body forecast')
