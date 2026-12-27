# doubt_of_doubt.py put right: when the drift rate q may change, each filter takes over the mixed mean and variance of those it may have come from (moments matched), and q=0 is on the grid. Is a chance of change of 1/age as good as one set by hand, whatever the length of the still stretch?
import numpy as np,sys
still,q1=int(float(sys.argv[1])),float(sys.argv[2]);B=120;Q=np.concatenate([[0.],np.geomspace(1e-8,1e-1,22)]);G=len(Q);N2=4000
def life(rule):
    R=np.random.default_rng(7);w=np.full((B,G),1/G);m=np.zeros((B,G));P=np.ones((B,G));e=R.normal(size=B);r=np.arange(B);loss=np.zeros((2,B));told=rule=='told';V=np.ones(B);M=np.zeros(B)
    for t in range(still+N2):
        q=q1 if t>=still else 0.;n=R.normal(size=B);x=R.normal(size=B)
        if told:
            a=np.sqrt(V)*x;loss[int(t>=still)]+=.5*(a+M-e)**2;k=V*a/(1+a*a*V);M=M+k*(a*(e-M)+n);V=V*(1-k*a)+q
        else:
            c=(w*m).sum(1);i=(w.cumsum(1)>R.random((B,1))).argmax(1);a=m[r,i]-c+np.sqrt(P[r,i])*x;loss[int(t>=still)]+=.5*(a+c-e)**2
            y=(a*(e-c)+n)[:,None];A=a[:,None];z=y-A*(m-c[:,None]);S=1+A*A*P;w=w*np.exp(-.5*z*z/S)/np.sqrt(S);w/=w.sum(1,keepdims=True);k=P*A/S;m=m+k*z;P=P*(1-k*A)
            h={'hand 1e-3':1e-3,'hand 1e-5':1e-5,'one over age':1/(t+2),'never':0.}[rule]
            if h:
                g=(w*m).sum(1,keepdims=True);v=(w*(P+(m-g)**2)).sum(1,keepdims=True);nw=(1-h)*w+h/G;f=(1-h)*w/nw;nm=f*m+(1-f)*g;P=f*(P+(m-nm)**2)+(1-f)*(v+(g-nm)**2);m=nm;w=nw
            P=P+Q
        e=e+np.sqrt(q)*R.normal(size=B)
    return loss
o=[]
for rule in('told','one over age','hand 1e-3','hand 1e-5','never'):
    x=life(rule);T=(x[0].mean(),x.sum(0).mean(),x[1].mean())
    if rule=='told':b=T
    o.append('%s: still x%.2f, after x%.2f, whole x%.2f, worst life after x%.1f'%(rule,T[0]/b[0],T[2]/b[2],T[1]/b[1],x[1].max()/b[2]))
print('still %6d turns then q %.0e for %d, loss over the rule told q | '%(still,q1,N2)+' | '.join(o[1:]),flush=True)
