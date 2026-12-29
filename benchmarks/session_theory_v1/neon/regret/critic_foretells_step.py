"""Kill test for Astra's proposal (item 55): does the old rule's own critic, read on its own places, foretell what a learnt change is worth?

For each neighbouring pair of saved rules in 16 lives (short_tells_long.py), from the OLD checkpoint and the rows before it alone:
  landing slope   mean over the old rule's places of d/da [r(s,a) + V(s + f(s,a))] at its act, times (new act - old act)
  landing finite  the same worth at the new act less that at the old
  act slope, act finite   controls: q(s,a) itself in place of r + V(landing)
V(x) = mean q(x, old act there).  f and r: the mean of one turn, one net a pair taught on the life's rows before the old checkpoint.
The proposal is the landing slope; the first draft had only the controls, which cannot kill it (Astra).
under the old rule's noise of .1 (8 draws).  These critics are taught with the pay rate taken off and no discount where the saved args
say gamma = 1 (printed), so the mean is a foretold gain in pay a turn, but for the places the new rule goes to.
Truth: gain a turn over 1,000 turns in the simulator from 24 places.  Pairs are compared within an age, across lives, both centred,
so the common climb earns nothing.  Score 2cY - c^2, summed (nought for no claim).  Range over lives redrawn.
Rule fixed by Astra before running: drop the cheap transfer if the score is not above nought even without falls.
Guess (lead), landing slope: centred correlation under .3 (50%), score at or under nought (55%); act slope: 60%, 60%.
"""
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.getcwd()]
from torch.func import functional_call, stack_module_state, vmap  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

configure_runtime()
dev, FIT, BATCH = torch.device("cuda"), 3000, 256
HOME, EPS = "/var/tmp/oab/lead", (2, 5, 10, 15, 19, 29, 39, 49)
lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"]
z, g, rng = np.load(f"{HOME}/short_tells_long.npz"), torch.Generator(device=dev).manual_seed(0), np.random.default_rng(0)
gain = z["D"][-1].mean(-1) / 1000
keep = z["up"].all(0)                                                       # pairs, places: neither rule fell
B = z["blocks"].astype(float).mean(0)
nofall = np.where(keep.sum(-1) >= 8, np.where(keep, B[1] - B[0], 0).sum(-1) / np.maximum(keep.sum(-1), 1), np.nan)
gammas, old, new, rows = [], [], [], []
for i, n in enumerate(lives):
    D = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
    rows.append([D[k][:41000].float() for k in ("S", "A", "R", "Sn")])
    K = [torch.load(f"{HOME}/{n}/ckpt_ep{e:02d}.pt", map_location="cpu", weights_only=False) for e in EPS]
    gammas.append(K[0]["args"].get("gamma")); old += K[:-1]; new += K[1:]
S, A, R, Sn = (torch.stack(x).to(dev) for x in zip(*rows))                    # lives, turns, ...
J, own = len(old), torch.arange(len(old), device=dev) // (len(EPS) - 1)
end = torch.tensor([k["step"] for k in old], device=dev)


def stack(make, key, ks):
    ms = []
    for k in ks: m = make(); m.load_state_dict(k[key]); ms.append(m.net.to(dev))
    P = {a: b.detach() for a, b in stack_module_state(ms)[0].items()}
    f = vmap(lambda p, x: functional_call(ms[0], (p, {}), (x,)))
    return lambda x: f(P, x)


st = lambda ks, k: torch.stack([c[k].float() for c in ks]).to(dev)[:, None]
no, nn_ = ((lambda s, m=st(ks, "obs_mean"), d=st(ks, "obs_std"): ((s - m) / d).clamp(-10, 10)) for ks in (old, new))
fa, fb, fq = stack(lambda: ActorNet(17, 6, 128), "actor", old), stack(lambda: ActorNet(17, 6, 128), "actor", new), stack(lambda: WorthNet(17, 6, 256), "worth", old)
rule_old, rule_new = (lambda s: fa(no(s)).clamp(-1, 1)), (lambda s: fb(nn_(s)).clamp(-1, 1))
q = lambda s, u: fq(torch.cat((no(s), u), -1))[..., 0]

torch.manual_seed(1)
nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(dev) for _ in range(J)]
F = {k: v.detach().clone() for k, v in stack_module_state(nets)[0].items()}
says = lambda p, x: functional_call(nets[0], (p, {}), (x,))
grad = vmap(torch.func.grad(lambda p, x, y: (says(p, x) - y).square().mean()))
take = lambda n: (torch.rand(J, n, device=dev, generator=g) * end[:, None]).long()                 # rows before the old checkpoint only
lane = own[:, None]
i0 = take(3000)
Y = lambda i: torch.cat((Sn[lane, i] - S[lane, i], R[lane, i][..., None]), -1)
y0, y1 = Y(i0).mean(1, True), Y(i0).std(1, keepdim=True)
M1, M2 = ({k: torch.zeros_like(v) for k, v in F.items()} for _ in range(2))
with torch.no_grad():
    for t in range(1, FIT + 1):
        i = take(BATCH)
        G, lr = grad(F, torch.cat((no(S[lane, i]), A[lane, i]), -1), (Y(i) - y0) / y1), 1e-3 * (1 - (t - 1) / FIT)
        for k, x in G.items():
            M1[k].lerp_(x, .1); M2[k].lerp_(x * x, .001)
            F[k] -= lr * (M1[k] / (1 - .9 ** t)) / ((M2[k] / (1 - .999 ** t)).sqrt() + 1e-8)
    late = end[:, None] + torch.arange(1000, device=dev)
    y = (Y(late) - y0) / y1
    fit = 1 - (vmap(says)(F, torch.cat((no(S[lane, late]), A[lane, late]), -1)) - y).square().mean(1) / y.var(1)
fit = fit.view(len(lives), -1, 18).median(0).values.cpu().numpy()
print("body on the next 1,000 rows, share told, median life: change of place", fit[:, :17].mean(1).round(2), "pay", fit[:, 17].round(2))


def through(s, u, e):
    y = vmap(says)(F, torch.cat((no(s), u), -1)) * y1 + y0
    x = s + y[..., :17]; m = rule_old(x)
    return y[..., 17] + sum(q(x, (m + w).clamp(-1, 1)) for w in (e, -e)) / 2


out = []
for _ in range(8):
    i = (end[:, None] - 1 - (torch.rand(J, 1000, device=dev, generator=g) * end[:, None].clamp(max=5000)).long())
    s, e, e1 = S[lane, i], .1 * torch.randn(J, 1000, 6, device=dev, generator=g), .1 * torch.randn(J, 1000, 6, device=dev, generator=g)
    with torch.no_grad(): ua, ub = (rule_old(s) + e).clamp(-1, 1), (rule_new(s) + e).clamp(-1, 1)
    c = []
    for w in (lambda v: through(s, v, e1), lambda v: q(s, v)):
        v = ua.clone().requires_grad_(True); a = w(v); d = torch.autograd.grad(a.sum(), v)[0]
        with torch.no_grad(): c += [((ub - ua) * d).sum(-1).mean(1), (w(ub) - a).mean(1)]
    out.append(torch.stack(c + [(ub - ua).abs().mean((1, 2))], 1))
C = torch.stack(out).mean(0).double().cpu().numpy()
NAMES = ("landing slope", "landing finite", "act slope", "act finite")
age, life = np.tile(np.arange(len(EPS) - 1), len(lives)), np.repeat(np.arange(len(lives)), len(EPS) - 1)
print("gamma of the lives:", gammas)
print("age: mean gain | claims: " + ", ".join(NAMES) + " | act moved")
for k in range(len(EPS) - 1): print(f"  ep {EPS[k]:2d}-{EPS[k+1]:2d}: {gain[age == k].mean():6.3f} | " + " ".join(f"{x:7.3f}" for x in C[age == k].mean(0)[:4]) + f" | {C[age == k, 4].mean():.3f}")


def read(c, y, ix):
    c, y, k = c[ix], y[ix], age[ix]; ok = ~np.isnan(y); c, y, k = c[ok], y[ok], k[ok]
    for j in np.unique(k): c[k == j] -= c[k == j].mean(); y[k == j] -= y[k == j].mean()
    return (2 * c * y - c * c).sum() / (y * y).sum(), np.corrcoef(c, y)[0, 1], (c * y).sum() / (c * c).sum()


for tag, y in (("all places", gain), ("no fall", nofall)):
    for j, nm in enumerate(NAMES):
        for part, m in (("all ages", age >= 0), ("from ep 15", age >= 3)):
            r = read(C[:, j], y, np.flatnonzero(m))
            bs = np.array([read(C[:, j], y, np.concatenate([np.flatnonzero((life == l) & m) for l in rng.integers(0, len(lives), len(lives))])) for _ in range(1000)])
            lo, hi = np.nanquantile(bs, .05, 0), np.nanquantile(bs, .95, 0)
            print(f"{tag:10s} {nm:14s} {part:10s}: score, share of what could be had {r[0]:6.2f} ({lo[0]:.2f} to {hi[0]:.2f}); corr {r[1]:5.2f} ({lo[1]:.2f} to {hi[1]:.2f}); best factor {r[2]:.2f}")
