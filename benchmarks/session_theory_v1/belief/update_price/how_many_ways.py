"""Where every try can be made again (fresh starts), being stuck is not one lost fork but a search.
One of N equally likely ways runs; one way tried per episode at outlay c; finding it lifts pay by g for this and later episodes.
Exact sums, no fitting. Only g/c matters for whether to start: set so one try breaks even at 1 in 200 with 90 episodes left
(measured on saved lives, onset_hazard_audit.py; there c is about 1,215)."""
import numpy as np
c = 1215.; g = 200*c/90
def best(N, H, told_apart):
    """most to be had over staying, and tries made if all fail; told_apart: a failed way is remembered and not repeated"""
    j = np.arange(H); alive = np.maximum(1-j/N, 0) if told_apart else (1-1/N)**j
    p = np.where(alive > 0, (1/N)/np.maximum(alive, 1e-300), 0) if told_apart else np.full(H, 1/N)
    tot = np.r_[0, np.cumsum(alive*(p*g*(H-j)-c*(alive > 0)))]
    return tot.max(), int(tot.argmax())
for H in (90, 50, 10):
    out = []
    for told in (True, False):
        N = 1
        while best(N+1, H, told)[0] > 0: N += 1
        out.append(N)
    print(f"{H} episodes left: worth starting up to N = {out[0]} ways if failed ways are remembered, {out[1]} if not")
for N in (1, 3, 10, 30, 100, 300, 1000):
    v, n = best(N, 90, True); w, k = best(N, 90, False)
    print(f"N={N:5d}  lost against being told {g*90-c-v:9,.0f} (tries if all fail {n:2d})   not remembering {g*90-c-w:9,.0f} ({k:2d})")
