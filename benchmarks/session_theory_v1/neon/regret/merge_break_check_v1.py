"""Astra's body: M blocks x K colours, equal cells. Private act 1 on its cell; block act 1-d on its block;
colour act 1-e on its colour. Cheapest-first merging, every merged code free to take ANY act, down to
3K codes, against the K colour acts; and growing codes one act at a time (487) from the same acts."""
import itertools, numpy as np
def run(K,M,e=.05):
    d=e/(2*K); n=K*M; blk=np.arange(n)//K; col=np.arange(n)%K
    acts=np.vstack([np.eye(n),(1-d)*(blk==np.arange(M)[:,None]),(1-e)*(col==np.arange(K)[:,None])])
    g=[acts[:,i].copy() for i in range(n)]; v=[x.max() for x in g]
    C={}; ids=dict(enumerate(g)); val=dict(enumerate(v)); nxt=n
    import heapq; h=[(val[i]+val[j]-(ids[i]+ids[j]).max(),i,j) for i,j in itertools.combinations(ids,2)]; heapq.heapify(h)
    while len(ids)>3*K:
        c,i,j=heapq.heappop(h)
        if i not in ids or j not in ids: continue
        s=ids.pop(i)+ids.pop(j)
        for k in ids: heapq.heappush(h,(val[k]+s.max()-(ids[k]+s).max(),k,nxt))
        ids[nxt]=s; val[nxt]=s.max(); nxt+=1
    opt=(1-e)*n; merged=sum(val[i] for i in ids); cur=np.zeros(n); gr=[]
    for _ in range(3*K):
        a=np.maximum(acts,cur).sum(1).argmax(); cur=np.maximum(cur,acts[a]); gr.append(cur.sum()/opt)
    return merged/opt,gr[K-1],gr[-1]
for K,M in ((2,20),(2,150),(3,20),(3,100),(5,60)):
    print(f"K={K} blocks={M:3d}: merging to 3K codes %.3f   growing to K %.3f, to 3K %.3f   (1/K=%.3f)"%(*run(K,M),1/K))
