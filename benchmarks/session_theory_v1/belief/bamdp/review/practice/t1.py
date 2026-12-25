import random,sys
from fractions import Fraction as Fr
from solve import *
def inst(r,K,M,D,fore=True,vals=(0,0,1,1,2,4,8)):
    w=[Fr(r.choice([1,1,2,3,5,8])) for _ in range(M)]; t=sum(w); w=[a/t for a in w]
    y=[[[r.randrange(2) for _ in range(M)] for _ in range(D)]+[[0]*M] for _ in range(K)]
    f=[]
    for i in range(K):
        F=[]
        for k in range(D+1):
            tab={}
            if fore: F.append([Fr(tab.setdefault(tuple(y[i][j][o] for j in range(k)),r.choice(vals))) for o in range(M)])
            else: F.append([Fr(r.choice(vals)) for o in range(M)])
        f.append(F)
    return w,y,f
def ratio(I,N,D,e=True):
    s=tape(*I,D); b=s.bayes(s.start,N); g=s.greedy(s.start,N,e); return b,g,s
# literal check of one agent on lists, world by world: the greedy agent's loss equals the sum over worlds of what it pays in episodes 0..N-1
def literal(I,N,D,e):
    w,y,f=I;K=len(y); s=tape(*I,D); tot=0
    for o in range(len(w)):
        H=((0,)*K,tuple(range(len(w)))); A=None; pay=0; eps=0
        for t in range(N):
            n=N-t; a=None if A is None else A.get((H,n))
            if a is None: A=s.price(H,n,e)[1]; a=A['root']
            c,m=H; k=c[a]; pay+=f[a][k][o]; eps+=1
            H=(c[:a]+(min(k+1,D),)+c[a+1:],tuple(q for q in m if y[a][k][q]==y[a][k][o]))
        assert eps==N; tot+=w[o]*pay
    return tot
if __name__=='__main__':
    r=random.Random(1); worst=(0,None); n=0
    for it in range(int(sys.argv[1])):
        K,M,D,N=r.randint(2,4),r.randint(3,8),r.randint(1,3),r.randint(2,9)
        I=inst(r,K,M,D)
        for e in (True,False):
            b,g,s=ratio(I,N,D,e)
            if it<150: assert literal(I,N,D,e)==g
            assert g<=4*b and g>=b
            if b>0 and g/b>worst[0]: worst=(g/b,(K,M,D,N,e))
        n+=1
    print('foreseen tied random',n,'worst ratio',float(worst[0]),worst[1])
