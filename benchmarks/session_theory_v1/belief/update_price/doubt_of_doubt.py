# Does act spread drawn from the doubt keep the learner looking when the size of that doubt must itself be learnt? One weight, unit bend, noise 1. The best act e drifts by N(0,q) a turn, q unknown. Reading y = a (e - m) + noise, a the act's move from the mean m.
# Memory: one Kalman filter for each q on a log grid, weighted by its evidence. Draws: 'whole' from the mixture (doubt about q counted); 'best guess' from the single likeliest q's filter; 'told' knows q now. Loss a turn (a + m - e)^2/2. Told steady loss is (q)^(1/3).
import numpy as np,sys
seed=int(sys.argv[1]);B=200;Q=np.geomspace(1e-9,1e-1,33)
def life(rule,qs,N,hop):
    R=np.random.default_rng(seed);G=len(Q);lw=np.zeros((B,G));m=np.zeros((B,G));P=np.full((B,G),1.);e=R.normal(size=B);M=np.zeros(B);V=np.ones(B);out=[];seg=len(qs);loss=np.zeros((seg,B));dead=0
    for t in range(N*seg):
        q=qs[t//N]
        if rule=='told':
            a=np.sqrt(V)*R.normal(size=B);c=M
        else:
            w=np.exp(lw-lw.max(1,keepdims=True));w/=w.sum(1,keepdims=True);c=(w*m).sum(1)
            if rule=='whole':i=(w.cumsum(1)>R.random((B,1))).argmax(1)
            else:i=lw.argmax(1);c=m[np.arange(B),i]
            r=np.arange(B);a=m[r,i]-c+np.sqrt(P[r,i])*R.normal(size=B)
        loss[t//N]+=.5*(a+c-e)**2/N;n=R.normal(size=B)
        # reading of the slope: y = a*(e-c)+n
        if rule=='told':
            y=a*(e-c)+n;k=V*a/(1+a*a*V);M=M+k*y;V=V*(1-k*a)+q
        else:
            y=(a*(e-c)+n)[:,None];A=a[:,None];z=y-A*(m-c[:,None]);S=1+A*A*P;lw+=-.5*(z*z/S+np.log(S));k=P*A/S;m=m+k*z;P=P*(1-k*A)+Q
            if hop:x=np.exp(lw-lw.max(1,keepdims=True));x/=x.sum(1,keepdims=True);lw=np.log((1-hop)*x+hop/G)
        e=e+np.sqrt(q)*R.normal(size=B)
    return loss
N=6000
for name,qs in(('steady q 1e-3',[1e-3]),('steady q 1e-6',[1e-6]),('still for 6,000 turns, then q 1e-3',[0.,1e-3]),('q 1e-3, still, q 1e-3',[1e-3,0.,1e-3])):
    print('seed %d %s, loss a turn by stretch of %d turns'%(seed,name,N))
    for rule,hop in(('told',0),('whole',0),('best guess',0),('whole',1e-3),('best guess',1e-3)):
        x=life(rule,qs,N,hop);print('   %-10s %s: '%(rule,'q thought fixed      ' if not hop else 'q may change (1e-3)  ')+' | '.join('%.4f (+-%.4f, worst %.2f)'%(v.mean(),v.std()/B**.5,v.max()) for v in x),flush=True)
