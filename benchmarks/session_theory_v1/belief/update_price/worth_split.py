# What frees the bodies where worth_steady.py sticks: knowing the length, or plans that change on the way? Same price, doubt held, H- lived. 2x2: critic steady or over a finite stretch; stretch = turns left, or turns lived.
import numpy as np,sys
here=__file__.rsplit('/',1)[0];src=open(here+'/worth_steady.py').read();exec(src[:src.rindex("g=np.random.default_rng(int(sys.argv[1]))")])
def live_(T,f,c,H,J0,N,st,told):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;V=np.zeros(K);Hs=0*J0;out=[]
    for t in range(1,N+1):
        n=N-t if told else t;P=np.linalg.inv(J);Hx=np.einsum('k,kij->ij',x,H);Hs+=Hx;Hb=Hs/t if t>1 else H.mean(0);fP=f@P;s=np.einsum('kai,ij,kaj->ka',fP,Hb,fP)/(1+(fP*f).sum(2));e=np.einsum('kij,ji->k',H,P)[:,None]
        if st:pi,V=steady(T,-c-e+n*s,V)
        else:pi=best(T,-c-e+np.arange(n,-1,-1.)[:,None,None]*s,n+1)[0][0]
        m=np.zeros((K,A));m[np.arange(K),pi]=x;tot+=(m*c).sum()+np.trace(Hx@P);J=J+np.einsum('ka,kai,kaj->ij',m,f,f);x=np.einsum('ka,kaj->j',m,T)
    return tot
g=np.random.default_rng(int(sys.argv[1]));N=100;K,A,d=8,3,4
for r in range(3):
    T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
    for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    b=descend(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A),150)[0]
    print('body %s.%d steady,lived %.2f steady,left %.2f stretch,lived %.2f stretch,left %.2f'%(sys.argv[1],r,*[live_(T,f,c,H,J0,N,a,z)/b for a,z in((1,0),(1,1),(0,0),(0,1))]),flush=True)
