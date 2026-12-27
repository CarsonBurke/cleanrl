# How much memory does near-best looking need? Second part: weights and two numbers of doubt (along the best guess, and sideways), the exact write squeezed back to that shape with its total kept (d+2 numbers). Pay only: y = th'u - |u|^2/2 + noise 1, th ~ N(0,I). Acts: best guess plus a sideways step of energy r = (d-1)/sqrt(2t), the size at which the life-length-free rule settles, in an arbitrary direction (doubt is even, so directions tie). Best guess from: exact memory (d^2 numbers); fixed-step weights and their running mean (2d); fixed-step weights alone (d). Step is c/|u|^2-ish; several c shown. Twice the loss.
import numpy as np,sys
d=int(sys.argv[1]);B=200;Ns=[100,1000,10000]
def run(kind,c=0.):
    g=np.random.default_rng(1);th=g.normal(size=(B,d));m=np.zeros((B,d));w=np.zeros((B,d));P=np.tile(np.eye(d),(B,1,1)) if kind=='exact' else None;L=np.zeros(B);out=[];ps=np.ones(B);pa=np.ones(B);own=0.
    for t in range(1,Ns[-1]+1):
        z=g.normal(size=(B,d));n=np.linalg.norm(m,axis=1,keepdims=True)
        if t>1:z-=m*(z*m).sum(1,keepdims=True)/np.maximum(n*n,1e-12)
        z/=np.linalg.norm(z,axis=1,keepdims=True);r=(d-1)/(2*t)**.5;u=m+min(r,d)**.5*z;L+=((u-th)**2).sum(1);y=(u*th).sum(1)+g.normal(size=B)
        if kind=='exact':
            Pu=np.einsum('bij,bj->bi',P,u);s=1+(u*Pu).sum(1);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];P-=Pu[:,:,None]*Pu[:,None,:]/s[:,None,None]
        elif kind=='two':
            nn=np.linalg.norm(m,axis=1,keepdims=True);h=np.where(nn>1e-9,m/np.maximum(nn,1e-9),0);hu=(h*u).sum(1);Pu=ps[:,None]*u+((pa-ps)*hu)[:,None]*h;s=1+(u*Pu).sum(1);m=m+Pu*((y-(u*m).sum(1))/s)[:,None]
            tr=(d-1)*ps+pa-(Pu**2).sum(1)/s;h2=m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-12);a=ps+(pa-ps)*(h*h2).sum(1)**2-(Pu*h2).sum(1)**2/s;pa=a;ps=(tr-a)/(d-1);Dt=(d-1)*ps+pa
        else:
            w=w+c/(1+(u*u).sum(1,keepdims=True))*u*(y-(u*w).sum(1))[:,None];m=m+(w-m)*(2/(t+1)) if kind=='mean' else w
        if t in Ns:out.append('%.0f +- %.0f, error %.4f thought %.4f'%(L.mean(),L.std()/B**.5,((m-th)**2).sum(1).mean(),(Dt.mean() if kind=='two' else np.trace(P,axis1=1,axis2=2).mean())))
    print('d %d %-6s c %-4s | %s'%(d,kind,c or '',' | '.join(out)),flush=True)
print('d %d at N = 100, 1,000, 10,000 | floor %s | sqrt2 x 2k sqrt N %s'%(d,[round((d-1)*(2*N**.5-1)) for N in Ns],[round(2**1.5*(d-1)*N**.5) for N in Ns]))
run('exact')
run('two')
