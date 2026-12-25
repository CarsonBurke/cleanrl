"""K skills start at pay 0; after 10 practices a sign shows whether the skill leads anywhere (chance q); if so it pays 2 from practice M on.
Running pays 1 for sure. Loss against the best pay in the world. Rules: price (discount N/(N+1)), 1/(predicted loss) for one practice, Thompson (plays the best skill
of a drawn world), and the known-running rule. Also the three-skill example without monotone practice."""
import random,sys,math
def price(state,b,q,M,S):  # discounted best mean pay per practice of a fresh / promising skill
    if state=="run": return 1.
    if state=="dead": return 0.
    k=state
    def ratio(n,p): # pay stream 0 until M then 2 for ever, with chance p of surviving the sign after n more practices
        pay=p*b**(M-k)*2/(1-b); time=(1-b**n)/(1-b)+p*b**n/(1-b); return pay/time
    return (2*b**max(M-k,0)) if k>=S else ratio(S-k,q)
def life(rule,K,q,M,S,N,R):
    good=[R.random()<q for _ in range(K)]; k=[0]*K; best=2 if any(good) else 1; loss=0; b=N/(N+1); spent=0
    st=lambda i:"dead" if k[i]>=S and not good[i] else k[i]
    pr={s:price(s,b,q,M,S) for s in list(range(S+1))}
    for t in range(N):
        s=[st(i) for i in range(K)]
        alive=[i for i in range(K) if s[i]!="dead"]; sure=any(k[i]>=S and good[i] for i in range(K)); fresh=sum(1 for i in alive if k[i]<S)
        pg=1. if sure else 1-(1-q)**fresh; El=1+pg
        if rule=="price":
            v=[(pr[min(k[i],S)] if k[i]<S else 2*b**max(M-k[i],0)) if s[i]!="dead" else 0 for i in range(K)]; j=max(range(K),key=v.__getitem__); a=j if v[j]>1 else -1
        elif rule=="share":
            L=[El-(2 if (s[i]!="dead" and k[i]>=M) else 0) for i in range(K)]+[El-1]
            z=[i for i in range(K+1) if L[i]<=1e-12]
            a=z[0] if z else R.choices(range(K+1),[1/x for x in L])[0]; a=-1 if a==K else a
        elif rule=="thompson":
            w=[i for i in alive if (k[i]>=S) or R.random()<q]; a=R.choice(w) if w else -1
        else: a=-1
        pay=1 if a<0 else (2 if good[a] and k[a]>=M else 0); loss+=best-pay
        if a>=0: k[a]+=1
        if a<0 and rule=="share" and pg==0: loss+=0
    return loss
if __name__=="__main__":
    for K,q in ((34,.05),(34,.2),(5,.2)):
        for N in (500,3000):
            out={}
            for r in ("price","share","thompson","run"):
                R=random.Random(1); out[r]=sum(life(r,K,q,50,10,N,R) for _ in range(150))/150
            print(K,q,N,{a:round(b,1) for a,b in out.items()},flush=True)
    import practice_index as idx
    for N in (4,8,16,32):
        D=N; big=float(10*N) # pays = -loss; free for N-1 then cliff; N/2 once then free; 1 always
        arms=[([1.],[[0.]*(N-1)+[-big]*2],[[0]*D]),([1.],[[-N/2]+[0.]*D],[[0]*D]),([1.],[[-1.]*(D+1)],[[0]*D])]
        print("without monotone practice, N",N,"Bayes loss, rule loss",idx.solve(arms,N,N/(N+1),"N",D))
