"""Item 204: how much can ONE life show about what acts teach, from real later pay alone?
Model: one unit (1 sd) of a single prechosen feature of the act's own luck z_t, fresh and fair each turn, adds
c * worth(t) to later pay, worth(t) = rate(end) - rate(t) from item 199 (the whole turn's learning). Because z is
fresh, the weighted fit of real pay-to-go on that feature is honest and its terms are uncorrelated, so
information on c = sum_t worth(t)^2 / Var(pay-to-go after t, best baseline). Baseline = the life's OWN smooth curve
(uses the future: generous). Second line is kinder still: residuals
about a curve drawn through the same episodes cancel when summed. Within-episode pay noise after the act is included through the episode residuals."""
import numpy as np, torch
D='/var/tmp/oab/neon/'
A={'b512':D+'one_life_shared_q_v1/one_life_shared_q_v1_full/metrics.pt','b256':D+'one_life_shared_q_v2/one_life_shared_q_v2_b256/metrics.pt'}
for n,f in A.items():
    m=torch.load(f,map_location='cpu',weights_only=False); R=np.asarray(m['hist']['ret'],float)
    S=np.stack([np.convolve(np.pad(x,5,mode='edge'),np.ones(11)/11,'valid') for x in R]); e=R-S
    end=S[:,-5:].mean(1,keepdims=True); worth=np.maximum(end-S,0)/1000                      # pay per learnt turn
    for nm,v in (('episodes vary apart',np.cumsum((e**2)[:,::-1],1)[:,::-1]),('as they summed in fact',np.cumsum(e[:,::-1],1)[:,::-1]**2)):
        info=(1000*worth**2/v.mean(0,keepdims=True)).sum(1); se=1/np.sqrt(info)
        print(f"{n} {nm}: pay-to-go sd at ep 0/25/75 = {np.sqrt(v.mean(0))[[0,25,75]].round(0)} | SE of c, as a share of a whole turn's worth: {np.median(se):.2f} (lives {se.round(2)})")
