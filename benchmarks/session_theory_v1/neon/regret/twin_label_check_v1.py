"""Check of Astra's break of 365's reading: three labels, two always show 0, one always shows 1; the world is static and shows 0 for ever.  A redraw is uniform over labels.  Carried count, h = average count / rows.  Claim: h falls like t^(-1/3) from every birth.  Exact: uniform prior on h, by integral (enough points near 0)."""
import numpy as np
z=np.geomspace(1e-9,1,4000); 
def run(h0,T=10**6):
    q=h0; out=[]; loss=0.
    for t in range(1,T+1):
        h=q/t; p0=1-h/3; loss-=np.log(p0)            # two twin labels, equal weight 1/2 each; after a 0 they stay equal
        a=(h*2/3)/((1-h)+h*2/3); q=q+a               # both twins carry the same count
        if t in(10**3,10**4,10**5,10**6): out.append((t,q/(t+1),loss))
    return out
for h0 in(.5,.01,.0001):
    o=run(h0); print(f"birth {h0}: "+"  ".join(f"T {t:.0e} h {h:.2e} loss {l:.1f}" for t,h,l in o)+f"  slopes h {np.log10(o[-1][1]/o[-2][1]):+.3f} loss {np.log10(o[-1][2]/o[-2][2]):+.3f}")
for T in(10**3,10**6):
    ev=3*(1-(2/3)**(T+1))/(T+1); print(f"exact uniform prior T {T:.0e} loss {-np.log(ev):.1f}")
