import numpy as np
def run(n,M,see,seed=1):
    r=np.random.default_rng(seed); i=np.arange(n)
    J=r.choice([-1,1],n); S=np.zeros((n,2,2)); C=np.zeros((n,2,2)); w=np.ones(n); reg=np.zeros(n); neg=np.zeros(n); out={}
    for m in range(1,M+1):
        H=r.choice([-1,1],n); known=r.random(n)<.5; z=r.choice([-2.,-.5,2.],n)
        o=(~known).astype(int) if see else np.zeros(n,int)
        f=np.divide(S,C,out=np.zeros_like(S),where=C>0)
        d=z+f[i,o,1]-f[i,o,0]; a=np.where(np.abs(d)<1e-12,z>0,d>0).astype(int)
        X=np.where(known|(a==1),J*H,0); y=w*X*H
        best=np.maximum(z+1,known*1.); reg+=best-(a*z+y); neg+=y<0
        S[i,o,a]+=y; C[i,o,a]+=1; w=np.where(X!=0,J,w)
        if m in(10,40,200,1000): out[m]=(round(reg.mean(),3),round(reg.std()/n**.5,3),neg.max())
    return out
print('sees memory',run(100000,1000,True)); print('blind',run(20000,1000,False)); print('M/12',[round(m/12,2) for m in(10,40,200,1000)])
