"""What one turn of learning is worth inside a reach of H turns, read off saved pay curves.
Assumption (stated, not tested): the pay rate depends on the count of turns learnt from. Then a life that
skips learning at turn t lives the same curve one turn late, and loses
  sum_{k=1..H} [rate(t+k) - rate(t+k-1)] = rate(t+H) - rate(t).
Whole-turn worth (row and updates), averaged over acts; what one ACT teaches beyond another is a part of it.
"""
import torch, numpy as np
P='/var/tmp/oab/neon/one_life_shared_q_v1/one_life_shared_q_v1_full/metrics.pt'
m=torch.load(P,map_location='cpu',weights_only=False)
def arr(v):
    v=np.asarray(v,dtype=float); return v if v.shape[0]==8 else v.T
if __name__=='__main__':
    import sys
    if len(sys.argv)<2:
        for k,v in m.items(): print(k,getattr(v,'shape',None) or (np.shape(v) if isinstance(v,(list,tuple)) else type(v)))
        sys.exit()
    m.update(m['hist'])
    for k in sys.argv[1:]:
        R=arr(m[k]); T=R.shape[1]; x=np.arange(T)/T; print(k,R.shape,'mean first/last 10:',R[:,:10].mean().round(0),R[:,-10:].mean().round(0))
        # smooth rising curve a life: running mean over 11 episodes
        S=np.stack([np.convolve(np.pad(r,5,mode='edge'),np.ones(11)/11,'valid') for r in R])/1000
        for t in (5,10,25,50,75):
            end=S[:,-5:].mean(1)-S[:,t]; near=(S[:,min(t+5,T-1)]-S[:,max(t-5,0)])/10/1000*100
            print(f" ep {t:3d}: rate {S[:,t].mean():.2f}/turn | worth of a learnt turn: rest of life {end.mean():+.2f}±{end.std(ddof=1)/8**.5:.2f} (lives>0 {int((end>0).sum())}/8), within 100 turns {near.mean():+.4f}±{near.std(ddof=1)/8**.5:.4f}")
