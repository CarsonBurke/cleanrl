import torch,glob,os,numpy as np
from concurrent.futures import ThreadPoolExecutor as X
def f(p):
    try:
        d=torch.load(p,weights_only=False,mmap=True); r=np.array([float(x if not isinstance(x,(tuple,list)) else x[-1]) for x in d['ep_returns']]); a=d.get('args'); a=a if isinstance(a,dict) else vars(a) if a is not None else {}
        return os.path.basename(os.path.dirname(p)),r,a
    except Exception as e: return os.path.basename(os.path.dirname(p)),None,repr(e)[:80]
if __name__=='__main__':
    with X(12) as x: R=list(x.map(f,glob.glob('/var/tmp/oab/lead/*/life_rows.pt')))
    bad=[r for r in R if r[1] is None]; print('unread',len(bad),bad[:2])
    R=[r for r in R if r[1] is not None and len(r[1])>=99]; print('lives of 100 episodes',len(R))
    s=sorted(R,key=lambda r:-r[1][:100].sum())
    for n,r,a in s[:14]+s[len(s)//2:len(s)//2+4]: print(f'{n[:52]:54} 50k:{r[:50].sum()/1e3:.0f}k 100k:{r[:100].sum()/1e3:.0f}k by tens',[round(r[i:i+10].mean()) for i in range(0,100,10)])
    t=np.array([r[:100].sum() for _,r,_ in R])/1e3; h=np.array([r[:50].sum() for _,r,_ in R])/1e3
    print('median 100k',np.median(t),'max',t.max(),'median 50k',np.median(h),'max',h.max()); print({k:v for k,v in list(s[0][2].items())[:40]})
