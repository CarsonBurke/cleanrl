# Best one-bit memory in the sharing life (479), exact sums over all write rules (Astra's recursion). N new endings, a fair bit each, all the same
# with chance q. Guess right 1, wrong 0, safe 3/4; the bit is seen either way. Afterwards, with chance p, one ending drawn evenly is asked again.
# argv q p Nmax. Prints: full memory, best 1 bit, and fixed rules. child order: (code, bit).
import sys
from functools import lru_cache
from itertools import product
q=float(sys.argv[1]); p=float(sys.argv[2]); NM=int(sys.argv[3])
def step(st):                                                                  # st: per code (a+,a-,b,[c]); returns fresh pay, children
    pay=0; ch=[]
    for (ap,am,b,c) in st:
        P=ap+b/2; M=am+b/2; pay+=max(P,M,.75*(ap+am+b))
        ch.append((ap,0.,b/2,tuple(ap+(x-ap)/2 for x in c)+(P,))); ch.append((0.,am,b/2,tuple((x-ap)/2 for x in c)+(0.,)))
    return pay,ch
def end(st,N):
    return p/N*sum(max(x,(a+m+b)-x,.75*(a+m+b)) for (a,m,b,c) in st for x in c)
def merge(ch,f,K):
    o=[]
    for k in range(K):
        g=[ch[i] for i in range(len(ch)) if f[i]==k]
        if g: o.append((sum(x[0] for x in g),sum(x[1] for x in g),sum(x[2] for x in g),tuple(map(sum,zip(*[x[3] for x in g])))))
    return o
def best(st,n,N):
    pay,ch=step(st)
    if n+1==N:
        B=(-1,None)
        for f in product((0,1),repeat=len(ch)):
            if f[0]==0:
                v=end(merge(ch,f,2),N)
                if v>B[0]+1e-12: B=(v,[f])
        return pay+B[0],B[1]
    B=(-1,None)
    for f in product((0,1),repeat=len(ch)):
        if f[0]==0:
            v,r=best(merge(ch,f,2),n+1,N)
            if v>B[0]+1e-12: B=(v,[f]+r)
    return pay+B[0],B[1]
def fixed(rule,N):
    st=[(q/2,q/2,1-q,())]; t=0
    for n in range(N):
        pay,ch=step(st); t+=pay
        st=merge(ch,rule(n,len(ch)),2)
    return t+end(st,N)
first=lambda n,L:(0,1) if n==0 else (0,0,1,1)                                  # keep the first ending's bit for ever
last=lambda n,L:(0,1) if n==0 else (0,1,0,1)                                   # always the newest bit
def full(N):
    st=[(q/2,q/2,1-q,())]; t=0
    for n in range(N): pay,st=step(st); t+=pay
    return t+end(st,N)
for N in range(2,NM+1):
    v,r=best([(q/2,q/2,1-q,())],0,N); F=full(N)
    print(f'q {q} p {p} N {N}: loss against full memory: best 1 bit {F-v:.4f}, keep first {F-fixed(first,N):.4f}, keep newest {F-fixed(last,N):.4f} | writes',' '.join(''.join(map(str,x)) for x in r),flush=True)
