# Is the critic wrong, or only met just after an encoder swap? Its slopes with the encoder it was trained under against the one saved beside it. Directions as in why.py; truths from its log.
import sys,json,numpy as np
src=open('/home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/belief/update_price/price.py').read().replace('E,T,T0=32,1500,500','E,T,T0=16,1200,400');exec(src[:src.index("print('held at %dk, pay a turn")])
Tr={300:[.117,.022,.023,-.125,-.009,-.089,-.028,-.033],500:[.052,.035,.055,.061,.078,.103,.058,.066],700:[-.189,-.086,.015,.023,.075,.041,.091,.001],900:[.08,.045,-.003,.008,-.022,.027,.086,-.053]};truth=np.array(Tr[at])
D=dict(ascent=dirs['ascent'],adam=dirs['adam-like']);r=torch.Generator(dev).manual_seed(11)
for i in range(6):D['rand%d'%i]={k:torch.randn(v.shape,device=dev,generator=r)*v.std() for k,v in g.items()}
step={}
for name,d in D.items():
    e=1e-6/max(x.abs().max().item() for x in d.values())
    for _ in range(12):
        with torch.no_grad():rms=(act({k:w[k]+e*d[k] for k in w},S0)-act(w,S0)).pow(2).mean().sqrt().item()
        e*=np.clip(.01/max(rms,1e-9),.02,50)
    step[name]={k:e*d[k] for k in w}
lay=json.load(open(P+'tape.json'))['layout'];size=sum(int(np.prod(s)) for _,s in lay);sw=np.fromfile(P+'swaps.i64',dtype='i8').reshape(-1,2);tape=np.memmap(P+'encoders.f32',dtype='f4',mode='r').reshape(-1,size)
def enc(j):
    m=Encoder(18,6).to(dev);o=0;d={}
    for k,s in lay:n=int(np.prod(s));d[k]=torch.tensor(np.array(tape[j,o:o+n]),device=dev).view(s);o+=n
    m.load_state_dict(d);return m.requires_grad_(False)
now=torch.cat([c['fixed_encoder'][k].flatten() for k,_ in lay]).cpu().numpy();cand=np.nonzero(sw[:,0]<=at*1000+1000)[0][-12:]
j=min(cand,key=lambda j:abs(tape[j]-now).max());print('held at %dk: saved encoder is swap %d (max diff %.1e), made at lived step %d, training step %d; last swap before this point %d'%(at,j,abs(tape[j]-now).max(),*sw[j],np.nonzero(sw[:,0]<=at*1000)[0][-1]))
print('  true                 ',truth)
for tag,M in(('encoder saved beside it',N),('the one before',enc(j-1)),('two before',enc(j-2))):
    def qq(p,s):
        m,l=functional_call(A,p,(s,N.zs(s)));a=(m+l.exp()*eps).clamp(-1,1);z=M.zs(s);return Q(s,a,M.zsa(z,a),z).mean(1)
    s=np.array([jvp(lambda x:qq(x,S0).mean(),(w,),(step[n],))[1].item() for n in D])
    print('  %-23s'%tag,s.round(3),'| random: right sign %d/6 corr %+.2f err %.3f'%((np.sign(s[2:])==np.sign(truth[2:])).sum(),np.corrcoef(s[2:],truth[2:])[0,1],abs(s-truth)[2:].mean()))
