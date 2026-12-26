"""Why was the undiscounted claim of history_claims_v1 zero (job 47769)? The same rows and the same solve, with one more column: the acts left themselves.

If the equations were wrong somewhere, `acts left x mean pay` wouldn't fit them either. If they are right, that one column gives the claim its level.
And how even over states would the network's own claim have to be? By the noise it leaves on each claim, against the size of the claim.
Forecast before running: with the column the claim is .8 to 1.0 of the pay to come (as now), .9; without it 0. No bug."""
import glob
import numpy as np, torch
from cleanrl.whole_life.history_claims_v1 import STRETCH, Config, Learner
FIT, LIFE = 100_000, 200_000
stack = [(301, 1), (301, 2), (302, 1), (302, 2)]
L = Learner(Config(arms=("a",) * 4, seeds=tuple(s for _, s in stack), life=LIFE, next_act="lived")); size = []
for e, (life, _) in enumerate(stack):
    x = np.load(sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_control_{life}__1__*"))[-1] + "/steps.npy", mmap_mode="r")[: LIFE + 1]
    o, seen = x["obs"], np.concatenate([x["change"], x["pay"][:, None]], 1)[:LIFE]; sd = seen[:25000].std(0); size.append(sd[-1])
    L.s[e] = torch.from_numpy(np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]], 1)).cuda(); L.a[e] = torch.from_numpy(x["action"][:LIFE].copy()).cuda(); L.y[e] = torch.from_numpy(seen / sd).cuda(); L.pay[e] = L.y[e, :, -1:]
L.T = FIT; i = torch.arange(FIT, device="cuda")[None]; cut = lambda x: x.view(FIT // STRETCH, STRETCH, -1)
def look(u):
    L.rebuild()
    for e, (life, seed) in enumerate(stack):
        p = {n: [x[e : e + 1] for x in part] for n, part in L.judge.items()}; at = lambda x: x[e : e + 1, :FIT]
        with torch.no_grad():
            here = L.claim_key(p, at(L.s), at(L.a), at(L.z), L.left(i))[0].double(); then = L.claim_key(p, L.s[e : e + 1, 1 : FIT + 1], at(L.a2), at(L.z2), L.left(i + 1))[0].double()
        n = (LIFE - i[0, :, None]).double(); pay = L.pay[e, :FIT].double(); W = L.whiten.double(); came = L.pay[e, FIT - 1 : LIFE].double().sum(); out = []
        keep = slice(0, FIT // STRETCH - 1)
        for name, x, x2 in (("network", here, then), ("acts left alone", n / 1000, (n - 1) / 1000), ("both", torch.cat([here, n / 1000], 1), torch.cat([then, (n - 1) / 1000], 1))):
            r, y = (W @ cut(x - x2))[keep].flatten(0, 1), (W @ cut(pay))[keep].flatten(0, 1); A = r.T @ r + torch.eye(r.shape[1], device="cuda", dtype=torch.float64)
            if name == "acts left alone": A = r.T @ r
            w = torch.linalg.solve(A, r.T @ y); left = (y - r @ w).square().mean().sqrt()
            out.append(f"{name}: claim/came {(x[-1] @ w)[0] / came:.3f}, noise a claim {left:.0f}")
        print(f"{u} updates, {life} {seed}: pay to come {came:.0f} units | " + " | ".join(out), flush=True)
for u in range(2001):
    if u in (0, 2000): look(u)
    elif u % 250 == 0: L.rebuild()
    L.update(climb=False)
