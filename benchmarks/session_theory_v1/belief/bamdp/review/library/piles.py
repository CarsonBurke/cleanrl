"""Review of `signals`: the real worst case of the two-pile rule on the worlds of `signals_needed`, and noisy signs with and without a test."""
import random, math
from collections import deque
random.seed(5)
def two(K,N,step,shown):
    """step(i,k)->loss, shown(i,k)->bool; ties at random"""
    k=[0]*K; U=[0]*K; S=[0]*K; s=[False]*K; tot=0; su=ss=0
    for t in range(N):
        g=[j for j in range(K) if s[j]]; u=[j for j in range(K) if not s[j]]
        if not g or (u and (su<ss or (su==ss and random.random()<.5))):
            m=min(U[j] for j in u); j=random.choice([j for j in u if U[j]==m]); l=step(j,k[j]); U[j]+=l; su+=l
        else:
            m=min(S[j] for j in g); j=random.choice([j for j in g if S[j]==m]); l=step(j,k[j]); S[j]+=l; ss+=l
        tot+=l
        if shown(j,k[j]): s[j]=True
        k[j]+=1
        if l==0: break
    return tot
print("K m M F | rule worst of draws | lower old | lower new | theorem | rule/new  theorem/new")
for K,m,M,F in [(10,10,200,1),(10,10,200,3),(10,0,1,1),(10,0,5,1),(40,0,3,1),(10,200,200,10),(10,100,100,5),(10,20,200,1),(10,22,200,1),(20,10,200,1),(10,199,200,1),(5,40,200,2),(100,2,200,1)]:
    LB=(K-F)*(m+1)+F*(M+1)-1; w=0
    for _ in range(300 if K*M<=2000 else 40):
        A=set(random.sample(range(K),F)); g=random.choice(sorted(A))
        w=max(w,two(K,10**6,lambda i,k:0 if i==g and k>=M else 1,lambda i,k:i in A and k>=m))
    U=2*K*(m+1)+2*F*(M+1)+3
    print(K,m,M,F,"|",w,"|",(K-F)*m+F*M,"|",LB,"|",U,"| %.2f %.2f"%(w/LB,U/LB),flush=True)
print("noise: K 10, m 10, M 200, F 1; each reading is wrong with chance e; mean loss of 200 lives. single = first positive reading, window = more than half of the last n")
for e in (0,.001,.01,.05,.25):
    for n in (1,5,15,45):
        r=[]
        for _ in range(200):
            K,m,M=10,10,200; g=random.randrange(K); q=[deque(maxlen=n) for _ in range(K)]
            def shown(i,k):
                x=(i==g and k>=m)!=(random.random()<e); q[i].append(x); return len(q[i])==n and 2*sum(q[i])>n
            r.append(two(K,10**6,lambda i,k:0 if i==g and k>=M else 1,shown))
        print("  e",e,"n",n,"mean %.0f"%(sum(r)/len(r)),"max",max(r),flush=True)
print("equal practice loses at most",10*200+9)
