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
g=np.random.default_rng(int(sys.argv[1]));N=60;K,A,d=8,3,4
for r in range(3):
    T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
    for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    b,gap=descend(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A),300)
    q=[forward(T,f,c,H,J0,N,'both')/b,lived(T,f,c,H,J0,N,0)/b,lived(T,f,c,H,J0,N,1)/b,flow(T,f,c,H,J0,N,1)/b]
    print('N %d dear %s | best %.1f | doubt held %.2f | fall read off the life %.2f, off its last half %.2f | planned from the law %.2f'%(N,sys.argv[2],b,*q),flush=True)
