"""Whole-life pay after 50k, 100k and 200k turns, from logged runs only."""
import glob,re,sys,torch
from concurrent.futures import ProcessPoolExecutor as X
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
def f(d):
    e=E(d,size_guidance={'scalars':0}).Reload()
    if 'life/total_pay' not in e.Tags()['scalars']: return None
    p=[(i.step,i.value) for i in e.Scalars('life/total_pay')]
    s=[(i.step,i.value) for i in e.Scalars('life/total_pay_steps')] if 'life/total_pay_steps' in e.Tags()['scalars'] else None
    g=lambda t:min(p,key=lambda q:abs(q[0]-t))
    return re.sub(r'.*v4__|__\d+$','',d),[g(t) for t in (50000,100000,200000)],(s[-1] if s else None),p[-1]
if __name__=='__main__':
    ds=[d for k in ('td7_rate_stack','td7_streams','td7_practice_control','td7_practice_stack_v5_control') for d in glob.glob(f'runs/HalfCheetah-v4__{k}*')]
    with X(12) as x: r=[a for a in x.map(f,ds) if a]
    for n,g,s,l in sorted(r,key=lambda a:-a[1][1][1]): print(f'{n[:44]:46}',*[f'{t//1000}k:{v/1000:.0f}k' for t,v in g],s and tuple(map(round,s)))
    print('lives saved')
    for k in ('natural','old'):
        L=torch.load(f'/var/tmp/oab/lead/how_unsure/{k}.pt',weights_only=False)['lives']
        it=L.items() if isinstance(L,dict) else enumerate(L)
        for n,v in it:
            print(k,n if not isinstance(v,dict) else v.get('name',n), list(v)[:12] if isinstance(v,dict) else type(v)); break
