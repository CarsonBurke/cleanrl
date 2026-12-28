"""One direction, honest reading y = level - (a-z)^2/2 + noise, level a random walk. v = s^2+r^2/4 = 1, rho = r/sqrt(r^2+4s^2)."""
import numpy as np,time
t0=time.time()
def life(rule,mem,rho,w,T,p0,n=1500,seed=1,c=1.,H=10):
    r=np.random.default_rng(seed);R2=4*rho**2;s2=1-rho**2;z=np.sqrt(p0)*r.standard_normal(n);M=np.zeros((n,2));S=np.zeros((n,2,2));S[:,0,0]=p0
    q2=dict(joint=R2,fixed=0.,white=0.)[mem];sv=dict(joint=s2,fixed=s2,white=1.)[mem]
    if mem!='joint':S[:,1,1]=25.
    L=np.zeros(n);acc=np.zeros(n);warm=T//4 if w else 0;X=0
    for t in range(T):
        L+=np.sqrt(R2)*r.standard_normal(n);S[:,1,1]+=q2;p=S[:,0,0];sg=1-2*(t%2)
        if rule=='fresh':x=np.sqrt(c*p)*r.standard_normal(n)
        elif rule in('hold','flip'):
            if t%H==0:X=r.standard_normal(n)
            x=np.sqrt(c*p)*X*(sg if rule=='flip' else 1)
        elif rule=='pair':
            if t%2==0:X=r.standard_normal(n)
            x=np.sqrt(c*p)*X*sg
        else:x=np.sqrt(c*p)*sg
        a=M[:,0]+x;e2=(a-z)**2;acc+=e2*(t>=warm);y=L-e2/2+np.sqrt(s2)*r.standard_normal(n)
        h=np.stack([x,np.ones(n)],1);Sh=np.einsum('nij,nj->ni',S,h);q=sv+(h*Sh).sum(1);inn=y+x*x/2+p/2-M[:,1]
        M=M+Sh*(inn/q)[:,None];S=S-Sh[:,:,None]*Sh[:,None,:]/q[:,None,None];S[:,0,0]+=w;z=z+np.sqrt(w)*r.standard_normal(n)
    return acc.mean()/(T-warm),acc.std()/n**.5/(T-warm)
w=5e-4;f=1.5*(2*w)**(1/3)
for rho in(.1,.5,.9,1.):
    k0=(1-rho)/(1-rho**2) if rho<1 else .5                      # information per x^2, fresh draws
    print('MOVING rho',rho,'predicted fresh c=1 %.3f c=1/2 %.3f'%(1.0583/k0**(1/3),1/k0**(1/3)))
    for ru,m,c in(('fresh','joint',1),('fresh','joint',.5),('pair','joint',1),('flip','joint',1),('alt','joint',.5),('hold','joint',1),('fresh','fixed',1),('fresh','white',1)):
        a,b=life(ru,m,rho,w,2400,.1,n=500,c=c);print('   %-6s %-6s c=%.1f  %.3f +- %.3f'%(ru,m,c,a/f,b/f),flush=True)
T=4000;p0=.5
for rho in(.1,.9,1.):
    vd=1+rho;pr=lambda vv,c:(1+c)*(vv/c)*(np.sqrt(1/p0**2+2*c*T/vv)-1/p0)/2/T**.5
    print('SETTLED rho',rho,'floor main term 1; finite-T predictions: fresh %.3f, flip %.3f'%(pr(vd,1),pr(1.,1)),'long-life limits %.3f 1.414'%(1.4142*vd**.5))
    for ru in('fresh','flip','hold'):
        a,b=life(ru,'joint',rho,0.,T,p0,n=500);print('   %-6s %.3f +- %.3f'%(ru,a*T/2/T**.5,b*T/2/T**.5),flush=True)
# small level walk: when does the square stop being hidden? condition (7): r^2 >> p^2
# exact information per turn (R^-1 forms) against closed forms
for rho in(.1,.5,.9):
    n=400;C=np.tril(np.ones((n,n)));s2=1-rho**2;R=s2*np.eye(n)+4*rho**2*C@C.T;Ri=np.linalg.inv(R);k=slice(100,300);d0=np.diag(Ri)[k].mean();d1=np.diag(Ri,1)[k].mean();sg=(-1.)**np.arange(n)
    print('information per x^2: fresh',d0.round(4),1/(1+rho),'pair',(d0-d1).round(4),'alternating',(sg@Ri@sg/n).round(4),'max eig',np.linalg.eigvalsh(Ri)[-1].round(4),'held 10',round(np.mean([Ri[i:i+10,i:i+10].sum()/10 for i in range(100,300,10)]),4))
print('time',round(time.time()-t0))
