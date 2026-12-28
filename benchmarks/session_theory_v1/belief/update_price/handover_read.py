"""Replayed stuck lives in which a supplied rule acted for some episodes and the learner learnt from it (cleanrl/one_life_handover_v1.py), against the untouched life."""
import glob, os, numpy as np, torch
L="/var/tmp/oab/lead/"
ref={"v5n2":"one_life_neural_v5_lives_v5_g99_nudge2","c0n0":"one_life_windows_v5_windows_v5_carry0_n0","c0n1":"one_life_windows_v5_windows_v5_carry0_n1","c0n2":"one_life_windows_v5_windows_v5_carry0_n2","c0n3":"one_life_windows_v5_windows_v5_carry0_n3","c1n0":"one_life_windows_v5_windows_v5_carry1_n0","c1n3":"one_life_windows_v5_windows_v5_carry1_n3"}
def get(p):
    r=torch.load(p+"_s1_std0.1/life_rows.pt",weights_only=False,mmap=True)
    return r,(np.cos(r["S"][:,1].numpy())<0).reshape(-1,1000).mean(1),r["R"].numpy().reshape(-1,1000).sum(1)
for p in sorted(glob.glob(L+"one_life_handover_v1_handover_*_s1_std0.1/life_rows.pt")):
    p=os.path.dirname(p)[:-len("_s1_std0.1")]; name=p.split("_v1_handover_")[1]; r,b,R=get(p); q,b0,R0=get(L+ref[name.split("_")[0]])
    a=r["args"]; F=a["donor_from"]; E=F+a["donor_episodes"]
    same=torch.equal(r["S"][:F*1000],q["S"][:F*1000]) and torch.equal(r["A"][:F*1000],q["A"][:F*1000])
    c=np.cos(r["S"][80000:,1].numpy()); print(f"{name:14s} last 20 episodes: within 60 degrees of level {(c>.5).mean():.2f}, tilted 60 to 90 {((c>=0)&(c<=.5)).mean():.2f}")  # not past 90 degrees is not yet running
    n=100-20; d=R-R0; c=np.cumsum(d[F:])
    print(f"{name:14s} same before fork {same} | donor pay {R[F:E].mean():5.0f} back {b[F:E].mean():.2f} | alone: next5 {R[E:E+5].mean():5.0f} ({R0[E:E+5].mean():5.0f}) last20 {R[n:].mean():5.0f} ({R0[n:].mean():5.0f}) back {b[n:].mean():.2f} ({b0[n:].mean():.2f}) | upright eps alone {(b[E:]<.5).sum()}/{100-E} (ref {(b0[E:]<.5).sum()}) | back share by 5s:"," ".join(f"{b[i:i+5].mean():.2f}" for i in range(E,96,5)))
    print(f"{'':14s} life pay less the untouched life, fork to end {d[F:].sum():8.0f} = donor block {d[F:E].sum():7.0f} + alone {d[E:].sum():8.0f}; lowest running sum {c.min():6.0f}")
