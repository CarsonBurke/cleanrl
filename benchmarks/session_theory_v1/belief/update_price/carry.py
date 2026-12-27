# Astra's carried vector: did the writes of turns N/4..N/2 lower the error for good? Read from later pay only. 4 directions, pay = th'u - |u|^2/2 + noise 1, u = mean + jiggle .3. Three writers: exact memory; fixed step; keeps only the last 40 turns' worth (exact write with doubt put back each turn). K used to carry: the writer's own, or a fresh exact memory's. 4000 lives.
import numpy as np
B,N,d=4000,2000,4
def run(writer,carry,seed=0,wrong=1.):
    g=np.random.default_rng(seed);th=g.normal(size=(B,d));m=np.zeros((B,d));P=np.tile(np.eye(d),(B,1,1));PK=P.copy();Q=np.zeros((B,d));S=np.zeros(B);T=np.zeros(B);pe=np.zeros(B);A=np.zeros(B);pr=np.zeros(B)
    for t in range(N):
        w=float(N//4<=t<N//2);u=m+.3*g.normal(size=(B,d));e=g.normal(size=B);y=(u*th).sum(1)+e;inn=y-(u*m).sum(1)
        f=lambda P:np.einsum('bij,bj->bi',P,u)
        Pu=f(P);k=Pu/(1+(u*Pu).sum(1))[:,None]
        if writer=='fixed step':k=.05*u
        P=P-k[:,:,None]*Pu[:,None,:] if writer!='fixed step' else P
        if writer=='forgets':P=P+2e-3*np.eye(d)
        PKu=f(PK);kk=PKu/(1+(u*PKu).sum(1))[:,None];PK=PK-kk[:,:,None]*PKu[:,None,:]
        K=k if carry=='own' else kk
        D=k*inn[:,None];p=(K*Q).sum(1);b=Q-u*p[:,None]*wrong
        S+=w*(D**2).sum(1)/2+p*inn*wrong+(b*D).sum(1);pe+=p*e*wrong;T+=w*(((th-m)**2).sum(1)-((th-m-D)**2).sum(1))/2;pr+=w*(D**2).sum(1)/2
        m=m+D;Q=b+w*D
    end=(Q*(th-m)).sum(1);print('%-11s carried by %-6s | true lasting fall %+.4f (sd over lives %.4f) | read %+.4f +- %.4f | one-life miss %.4f, of it noise %.4f, endpoint %.4f (mean %+.4f) | identity off %.0e | half square of moves alone %.3f'%(writer,carry,T.mean(),T.std(),S.mean(),(S-T).std()/B**.5,((S-T)**2).mean()**.5,pe.std(),end.std(),end.mean(),abs(T-S-end+pe).max(),pr.mean()),flush=True)
import sys
for c in('own','fresh'):run(sys.argv[1],c)
