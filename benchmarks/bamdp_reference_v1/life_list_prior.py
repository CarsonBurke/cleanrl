"""1 ten gambles, no rule for giving up. 2 the wall: invest M practices, then theta. 3 growth of others not in the model: error e. 4 wants sharing a course."""
import numpy as np
def lin(psi,pay,N,d,s0,v,beta,rng,noise=0.,m0=None):
    """psi(t-state k counts, n)->(K,d); returns pay, counts, list of picks"""
    P=np.eye(d)*s0; mu=np.zeros(d) if m0 is None else m0.copy(); k=np.zeros(psi.K,int); tot=0; seq=[]
    for t in range(N):
        X=psi(k,N-t); U=X@mu+beta*np.sqrt(np.einsum('ij,jk,ik->i',X,P,X)); i=int(np.argmax(U)); a=X[i]; k[i]+=1; b=psi(k,N-t-1)[i]; f=a-b
        r=pay(i,k[i]-1); tot+=r; y=r+noise*rng.standard_normal(); Pf=P@f; s=v+f@Pf; mu=mu+Pf*(y-f@mu)/s; P=P-np.outer(Pf,Pf)/s; seq.append(i)
    return tot,k,seq
class Steady:
    def __init__(s,K): s.K=K
    def __call__(s,k,n): return np.eye(s.K)*n
class Invest:
    """want i pays 0 for M practices, then theta_g(i). rows of features: G[i]"""
    def __init__(s,G,M): s.G,s.M,s.K=G,M,len(G)
    def __call__(s,k,n): return s.G*np.maximum(0,n-np.maximum(0,s.M-k))[:,None]
def main():
    rng=np.random.default_rng(0)
    for v in (.01,.1,1.):
        for beta in (1.,2.,3.):
            for N in (100,1000):
                L=[];C=[]
                for rep in range(200):
                    q=np.r_[(rng.random(10)<.5)*1.,.7]; tot,k,_=lin(Steady(11),lambda i,j:q[i],N,11,1.,v,beta,rng,m0=np.r_[np.full(10,.5),.7]); L.append(q.max()*N-tot); C.append(k[:10][q[:10]==0].max() if (q[:10]==0).any() else 0)
                print(f'gambles pay 1 or 0, safe .7: v={v} beta={beta} N={N} loss to best {np.mean(L):.2f} most tries of a bad one {max(C)} bound 4b2v/.49+1={4*beta**2*v/.49+1:.1f}',flush=True)
    for N in (100,400,1600):
        M=N//4
        for th in (0.,1.):
            G=np.array([[1.,0.],[0.,1.]])
            class P(Invest):
                def __call__(s,k,n): return np.array([[max(0,n-max(0,M-k[0])),0.],[0.,n]])
            p=P(G,M); tot,k,_=lin(p,lambda i,j:(th*(j>=M) if i==0 else .5),N,2,1.,.01,2.,rng,m0=np.array([.5,.5]))
            print(f'wall N={N} M={M} good={th}: loss {max(.5*N,th*(N-M))-tot:.1f} = {(max(.5*N,th*(N-M))-tot)/N:.3f} N, practices of the gamble {k[0]}',flush=True)
    # K investments, own directions against one shared course (d=2): all bad
    for K in (1,2,4,8):
        N,M=800,50
        for shared in (0,1):
            d=K+1 if not shared else 2; G=np.zeros((K+1,d)); 
            for i in range(K): G[i,0 if shared else i]=1
            G[K,-1]=1
            class Q(Invest):
                def __call__(s,k,n): return np.r_[[G[i]*max(0,n-max(0,M-k[i])) for i in range(K)],[G[K]*n]]
            tot,k,_=lin(Q(G,M),lambda i,j:(0. if i<K else .5),N,d,1.,.01,2.,rng,m0=np.full(d,.5)); print(f'{K} bad investments of {M}, shared direction={shared}: loss {.5*N-tot:.0f} practices {k[:K]}',flush=True)
main()
