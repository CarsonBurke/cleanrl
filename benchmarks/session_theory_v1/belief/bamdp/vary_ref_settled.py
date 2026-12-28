import numpy as np
# D. honest reading y=l-(a-z)^2/2+noise, moving target; exact grid memory or Kalman memory
def honest(kind,c,w,T,n=600,p0=None,W0=None,level=0.,burst=0.,seed=2):
    r=np.random.default_rng(seed);f=(2*w)**(1/3) if w else 0;p0=p0 or f;z=np.sqrt(p0)*r.standard_normal(n);acc=np.zeros(n);warm=T//4 if w else 0
    if kind[0]=='K':
        lu=kind=='Kunknown';lev=level;M=np.zeros((n,2));M[:,1]=0 if lu else level;S=np.zeros((n,2,2));S[:,0,0]=p0;S[:,1,1]=25. if lu else 0
        for t in range(T):
            p=S[:,0,0];x=np.sqrt(c*p)*r.standard_normal(n);a=M[:,0]+x;L=(a-z)**2;acc+=L*(t>=warm);y=lev-L/2+r.standard_normal(n)
            h=np.stack([x,np.ones(n)],1);Sh=np.einsum('nij,nj->ni',S,h);q=1+(h*Sh).sum(1);inn=y+x*x/2+p/2-M[:,1]
            M=M+Sh*(inn/q)[:,None];S=S-Sh[:,:,None]*Sh[:,None,:]/q[:,None,None];S[:,0,0]+=w;z=z+np.sqrt(w)*r.standard_normal(n)
        return acc/(T-warm)
    dx=np.sqrt(w) if w else .03;G=161 if w else 341;off=(np.arange(G)-G//2)*dx;cen=np.zeros(n);ph=np.exp(-off**2/2/p0)[None].repeat(n,0);ph/=ph.sum(1,keepdims=True)
    k=np.exp(-np.arange(-4,5)**2/2.);k/=k.sum()
    for t in range(T):
        mu=ph@off;e=off[None]-mu[:,None];p=(ph*e*e).sum(1);k3=(ph*e**3).sum(1);sg=np.where(r.random(n)<.5,1,-1)
        if kind=='skew':sg=np.where(abs(k3)>1e-9,-np.sign(k3),sg)
        if kind=='thompson':x=off[(np.cumsum(ph,1)>r.random((n,1))).argmax(1)]-mu
        else:x=sg*np.sqrt(c*p)
        if burst and t==0:x=np.full(n,np.sqrt(burst))
        a=cen+mu+x;L=(a-z)**2;acc+=L*(t>=warm);y=-L/2+r.standard_normal(n)
        ll=-(y[:,None]+(a[:,None]-cen[:,None]-off[None])**2/2)**2/2;ph=ph*np.exp(ll-ll.max(1,keepdims=True));ph/=ph.sum(1,keepdims=True)
        if w:
            z=z+np.sqrt(w)*r.standard_normal(n);pad=np.pad(ph,((0,0),(4,4)));ph=sum(k[j]*pad[:,j:j+G] for j in range(9))
            sh=np.rint((ph@off)/ph.sum(1)/dx).astype(int);far=abs(sh)>10
            for i in np.where(far)[0]:
                ph[i]=np.roll(ph[i],-sh[i]);cen[i]+=sh[i]*dx
                if sh[i]>0:ph[i,-sh[i]:]=0
                else:ph[i,:-sh[i]]=0
            ph/=ph.sum(1,keepdims=True)
    return acc.mean()/(T-warm)

for p0 in(1.,.3,.1):
    for k in('Kknown','Kunknown'):
        n=bad=0;good=[]
        for sd in range(4):
            r=honest(k,1,0.,1500,n=5000,p0=p0,level=2.,seed=sd);b=~(r*1500<1e4);bad+=b.sum();n+=len(r);good.append(r[~b].mean()*1500/2/1500**.5)
        print('p0/s',p0,k,'runaway lives',bad,'of',n,'others: ratio to 2 s sqrtT',np.mean(good).round(3))
