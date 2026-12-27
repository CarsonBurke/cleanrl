# Why worth_lived.py fails: is it the averaging, or that a young life has no past? Same rule fed the plain averages of the best plan's own future ('ahead'); and past averages ('lived') after the first 5 turns are acted by the best plan ('good start').
# worth_flow.py's bodies, but the coming fall of doubt is not planned from the body's law: it is read off the life so far. F- and H- = mean reading and mean exposure lived until now, P_j = (J + j F-)^-1, Lam_j = sum_{i>j} P_i H- P_i. The critic (still worked out from the law here) gets -c - tr(H_s P_j) + tr(Lam_j F).
# 'half': the same with the means over the last half of the life only.
import numpy as np,sys
src=open(__file__.rsplit('/',1)[0]+'/worth_flow.py').read();exec(src[:src.rindex("g=np.random.default_rng(int")].replace("/var/tmp/oab/leak",__file__.rsplit('/',1)[0]))
def lived(T,f,c,H,J0,N,half):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;Fs=[];Hs=[]
    for t in range(N):
        n=N-t;k=t//2 if half else 0;d=len(J);Fb=np.mean(Fs[k:],0) if t else np.zeros((d,d));Hb=np.mean(Hs[k:],0) if t else H.mean(0)
        P=np.linalg.inv(J+np.arange(n)[:,None,None]*Fb);p=P@Hb@P;Lam=np.cumsum(p[::-1],0)[::-1]-p
        pi=best(T,price(Lam,P,f,c,H),n)[0][0];m=np.zeros((K,A));m[np.arange(K),pi]=x;Hx=np.einsum('k,kij->ij',x,H)
        tot+=(m*c).sum()+np.trace(Hx@P[0]);F=np.einsum('ka,kai,kaj->ij',m,f,f);J=J+F;Fs.append(F);Hs.append(Hx);x=np.einsum('ka,kaj->j',m,T)
    return tot
def bestmu(T,f,c,H,J0,mu,it=300):
    N,K,A=mu.shape
    for i in range(it):
        C,Lam,P=cost(mu,f,c,H,J0);R=price(Lam,P,f,c,H);pi,V=best(T,R,N)
        if V[0]-(mu*R).sum()<1e-3*C:break
        nu=law(T,pi,N,K,A);z=np.r_[0,np.geomspace(1e-3,1,14)];v=[cost(mu+q*(nu-mu),f,c,H,J0)[0] for q in z];k=int(np.argmin(v))
        if k==0:break
        mu=mu+z[k]*(nu-mu)
    return C,mu
def mixed(T,f,c,H,J0,N,mu,start,ahead):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;Fs=[];Hs=[];FA=np.einsum('tka,kai,kaj->tij',mu,f,f);HA=np.einsum('tka,kij->tij',mu,H);part=[]
    for t in range(N):
        n=N-t;P0=np.linalg.inv(J)
        if t<start:m=mu[t]
        else:
            Fb,Hb=(FA[t:].mean(0),HA[t:].mean(0)) if ahead else (np.mean(Fs,0),np.mean(Hs,0)) if t else (0*J,H.mean(0))
            P=np.linalg.inv(J+np.arange(n)[:,None,None]*Fb);p=P@Hb@P;Lam=np.cumsum(p[::-1],0)[::-1]-p;pi=best(T,price(Lam,P,f,c,H),n)[0][0];m=np.zeros((K,A));m[np.arange(K),pi]=x
        Hx=np.einsum('k,kij->ij',x,H);tot+=(m*c).sum()+np.trace(Hx@P0);F=np.einsum('ka,kai,kaj->ij',m,f,f);J=J+F;Fs.append(F);Hs.append(Hx);x=np.einsum('ka,kaj->j',m,T);part.append(tot)
    return tot,part[4]
g=np.random.default_rng(int(sys.argv[1]));N=60;K,A,d=8,3,4
for r in range(3):
    T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
    for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    b,mu=bestmu(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A));M=lambda *a:mixed(T,f,c,H,J0,N,mu,*a)
    l,l5=M(0,False);_,b5=M(N,False)
    print('N 60 | best %.1f (%.0f%% of it in 5 turns) | lived %.2f (%.0f%% of its excess in 5 turns) | good start, then lived %.2f | averages ahead %.2f'%(b,100*b5/b,l/b,100*(l5-b5)/max(l-b,1e-9),M(5,False)[0]/b,M(0,True)[0]/b),flush=True)
