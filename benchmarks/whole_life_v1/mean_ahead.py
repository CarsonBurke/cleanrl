"""S(h, a, m): the mean of what comes over the next m acts, m read as a number. Offline, on recorded lives.

    python benchmarks/whole_life_v1/mean_ahead.py T [updates]        (through mlq)

    S(h, a, 1) = what came;   S(h_t, a_t, i+j) = (i S(h_t, a_t, i) + j S(h_{t+i}, a_{t+i}, j)) / (i+j)

18 outputs: the 17 changes of the body and pay. Memory and keys of cleanrl/whole_life/history_claims_v1.py: M, P over f(state, act), f learnt by how well it
foretells the next act's outcome; S reads the state, the act, and what the memory of that very moment says there. S doesn't see the time. All acts as lived.
Lengths log-uniform to 128k, one row in eight of length 1; i uniform within m, as far as lived. The right side is read by a slow copy.
Error: plain square, all targets being of the size of one act's outcome. (First run, 47785: the log of the mean square by doubling of m. There 'form' fell to
0 everywhere: long lengths that agree with their own copy near 0 have a tiny error, so the log gives them all the weight and pay at m = 1 none. That was the
fault of that error and not of the form, hence this one. Also added then: 4.)
Arms, on the same memories:
  form    as above, both parts from S
  lived   the first part is what came over the i acts, not S's word for it
  came    no equation: the mean that came over m, for lengths that fit into the record
(47785 also stopped near 5000 updates: the sums of the memory in single precision; now double.)
Read after T, over the next 1000 acts t (weights from before T, memory written as lived), m = 1k, 10k, 100k, against the mean that then came:
  1. miss as share of the truth, rms over lives, against 'as now', the mean of the 5000 acts before t.
  2. cosine between two first weights of the slope of S's pay along the act, m = 10, 100, 1000.
  4. within the 1000 moments: share of the variance of the mean that came which S leaves unexplained at m = 1, 10, 100, 1000 (its level taken out), and the cosine
     of its own slope at m = 10 with that at 1000 (1 would mean it doesn't tell lengths apart).
  3. pay read through the movement S foretells: ridge of pay on the 17 mean changes over lived windows of that length (at most T/4), put on the foretold
     changes; and on the changes that came, which is the most this way could give.
Lives: 301 to 306 (three controls, three held acts), the ones without a roll of job 47768. All ten recorded lives share first weights and random phase, so six
lives are far fewer than six chances.

Forecast, before running. 1: at 1k no arm beats 'as now' (.75 sure); at 100k acts ahead an arm does at T = 100k (.35), at all three T (.1). 'form' is worst.
2: about .5 at m = 10, .3 at 100, .15 at 1000. 3: worse than direct (.9): the mean change over m is (state then - state now) / m, near 0 for all but pitch, and
these bodies run and don't turn; so even the changes that came say little."""
import glob, sys, time
import numpy as np, torch
import torch.nn.functional as F
from cleanrl.whole_life.history_claims_v1 import ACT, SEEN, STATE, STRETCH, Z, evidence, net, reader
T, UPDATES = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8000
SEE, FAR, KEYS, WIDE, ROWS, D = T + 1000, 131072, 128, 256, 2048, "cuda"
LIVES, SEEDS, ARMS, AHEAD = (301, 302, 303, 304, 305, 306), (1, 2), ("form", "lived", "came"), (1000, 10000, 100000)
mem = [(l, s) for l in LIVES for s in SEEDS]; E = len(mem); G = E * len(ARMS)
s, a, y, truth, size = [torch.zeros(E, SEE, n, device=D) for n in (STATE, ACT, SEEN)] + [torch.zeros(E, T + 101001, SEEN, device=D, dtype=torch.float64), torch.zeros(E, device=D)]
for e, (life, _) in enumerate(mem):
    x = np.load(sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_*_{life}__1__*"))[-1] + "/steps.npy", mmap_mode="r")[: T + 101000]
    o, seen = x["obs"][:SEE], np.concatenate([x["change"], x["pay"][:, None]], 1).astype(np.float64); sd = seen[:25000].std(0)
    s[e] = torch.from_numpy(np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]], 1)); a[e] = torch.from_numpy(x["action"][:SEE].copy()); y[e] = torch.from_numpy(seen[:SEE] / sd)
    truth[e, 1:] = torch.from_numpy(seen / sd).cumsum(0); size[e] = sd[-1]          # running sums
gen = [torch.Generator(D).manual_seed(q) for _, q in mem]
def weights(sizes, gens): return [v for i, o in zip(sizes, sizes[1:]) for v in (torch.stack([torch.empty(i, o, device=D).normal_(generator=g) * i**-.5 for g in gens]), torch.zeros(len(gens), 1, o, device=D))]
f, scale = weights((STATE + ACT, WIDE, WIDE, KEYS), gen), torch.ones(E, 1, 1, device=D)
S = weights((STATE + ACT + Z + 1, WIDE, WIDE, SEEN), [torch.Generator(D).manual_seed(100 + q) for _ in ARMS for _, q in mem])   # same first weights in all arms and lives of a seed
slow = [v.clone() for v in S]; every = [v.requires_grad_() for v in f + S]; scale.requires_grad_()
opt = torch.optim.Adam([dict(params=every, lr=3e-4), dict(params=[scale], lr=1e-2)], fused=True)
key = lambda f, scale, s, a: F.normalize(net(f, torch.cat([s, a], 2)), dim=2) * scale.exp()
def say(S, s, a, z, m): return net(S, torch.cat([s, a, z, m[..., None].float().log() / 3], 2))
z = torch.zeros(E, SEE, Z, device=D); three = lambda x: x.repeat(len(ARMS), 1, 1)
eye = torch.eye(KEYS, device=D, dtype=torch.float64)
@torch.no_grad()
def rebuild():
    global fj, scalej, M0, P0
    fj, scalej, M0, P0 = [v.detach().clone() for v in f], scale.detach().clone(), [], []
    for e in range(E):
        C = SEE // STRETCH; k = key([v[e : e + 1] for v in fj], scalej[e : e + 1], s[e : e + 1], a[e : e + 1]).view(C, STRETCH, -1); yy = y[e].view(C, STRETCH, -1)
        A, b = (torch.cat([torch.zeros_like(x[:1]), x.double()]).cumsum(0)[:-1] for x in (k.double().mT @ k.double(), k.double().mT @ yy.double())); R = torch.linalg.cholesky(A + eye)
        P, M = torch.cholesky_inverse(R).float(), torch.cholesky_solve(b, R).float(); z[e] = reader(k, yy, M, P)(k).view(SEE, Z); M0.append(M[T // STRETCH :]); P0.append(P[T // STRETCH :])
    M0, P0 = torch.cat(M0), torch.cat(P0)                                          # of the stretches read after T
def update():
    pick = lambda x, i: x.gather(1, i[..., None].expand(-1, -1, x.shape[2]))
    t = torch.stack([torch.randint(T - 1, (ROWS,), device=D, generator=g) for g in gen]); u = torch.stack([torch.rand(2, ROWS, device=D, generator=g) for g in gen], 1)
    loss = evidence(key(f, scale, pick(s, t), pick(a, t))[:, None].double(), pick(y, t)[:, None].double()).sum().float()
    m = (FAR ** u[0]).round().long(); m[:, : ROWS // 8] = 1
    fit = (((T - t).double() ** u[0].double()).round().long()).clamp(min=1); fit[:, : ROWS // 8] = 1            # lengths that were lived whole
    i = torch.minimum((m * u[1]).long().clamp(min=1), T - 1 - t).clamp(min=1); i = torch.where(m > 1, torch.minimum(i, m - 1), i); j = (m - i).clamp(min=1); one = (m == 1)[..., None]
    mean = lambda n: ((pick(truth, t + n) - pick(truth, t)) / n[..., None]).float()
    with torch.no_grad():
        two = [v[: 2 * E] for v in slow]; twice = lambda x: x.repeat(2, *[1] * (x.dim() - 1)); then = say(two, twice(pick(s, t + i)), twice(pick(a, t + i)), twice(pick(z, t + i)), twice(j)).chunk(2)
        first = (say([v[:E] for v in slow], pick(s, t), pick(a, t), pick(z, t), i), mean(i)); share = (i / m.clamp(min=2))[..., None].float()
        aim = torch.cat([torch.where(one, mean(torch.ones_like(m)), share * p + (1 - share) * q) for p, q in zip(first, then)] + [mean(fit)])
    n = torch.cat([m, m, fit]); off = (say(S, three(pick(s, t)), three(pick(a, t)), three(pick(z, t)), n) - aim).square()
    loss = loss + off.mean(1).sum()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad(): torch._foreach_lerp_(slow, [v.detach() for v in S], .01)
t0 = torch.arange(T, SEE, device=D); came = {m: ((truth[:, t0 + m] - truth[:, t0]) / m).mean(1).float() for m in AHEAD}
now = ((truth[:, t0] - truth[:, t0 - 5000]) / 5000).mean(1).float()
def through(m):
    """ridge of pay on the 17 mean changes, over lived windows; a function of (E, 17)"""
    L = min(m, T // 4); at = torch.arange(0 if L > 25000 else 26000, T - L, 100, device=D); w = ((truth[:, at + L] - truth[:, at]) / L).float(); x, p = w[..., :-1], w[..., -1:]
    mu, sd, pm = x.mean(1, keepdim=True), x.std(1, keepdim=True), p.mean(1, keepdim=True); q = (x - mu) / sd; c = torch.linalg.solve(q.mT @ q + .1 * len(at) * torch.eye(17, device=D), q.mT @ (p - pm))
    return lambda v: (((v[:, None] - mu) / sd) @ c + pm)[:, 0, 0]
def report(u):
    pay = lambda v: v * size
    W = SEE - T; ss, aa = s[:, T:SEE], a[:, T:SEE]
    print(f"-- T {T}, {u} updates. pay an act: came | now | " + ", ".join(ARMS) + " (two first weights)", flush=True); miss = {}
    for m in AHEAD:
        with torch.no_grad(): v = say(S, three(ss), three(aa), three(z[:, T:SEE]), torch.full((G, W), m, device=D)).mean(1).view(len(ARMS), E, SEEN)
        g = through(m); rel = lambda x: ((x - came[m][:, -1]) / came[m][:, -1])
        rows = {"now": rel(now[:, -1]), **{n: rel(v[r, :, -1]) for r, n in enumerate(ARMS)}, **{n + " through movement": rel(g(v[r, :, :-1])) for r, n in enumerate(ARMS)}, "movement that came": rel(g(came[m][:, :-1]))}
        for e in range(0, E, 2): print(f"   m {m:6d} {mem[e][0]}: {pay(came[m][:, -1])[e]:5.1f} | {pay(now[:, -1])[e]:5.1f} | " + ", ".join(f"{pay(v[r, :, -1])[e]:5.1f} {pay(v[r, :, -1])[e + 1]:5.1f}" for r in range(len(ARMS))))
        rms = lambda x: x.view(-1, 2).square().mean(0).sqrt().tolist()
        print(f"   m {m:6d} miss, rms share by first weights (mean miss): " + " | ".join(f"{n} {rms(x)[0]:.3f} {rms(x)[1]:.3f} ({x.mean():+.3f})" for n, x in rows.items()), flush=True)
    C = W // STRETCH; ag = aa.clone().requires_grad_(); cut = lambda x: x.reshape(E * C, STRETCH, -1)
    with torch.no_grad(): then = reader(cut(key(fj, scalej, ss, aa)), cut(y[:, T:SEE]), M0, P0)
    zz = then(cut(key(fj, scalej, ss, ag))).view(E, W, Z); assert (zz.detach() - z[:, T:SEE]).abs().max() < 1e-2 * z[:, T:SEE].abs().max(), "the memory read twice differs"
    g10 = {}
    for m in (1, 10, 100, 1000):
        out = []; tr = ((truth[:, t0 + m] - truth[:, t0]) / m)[..., -1].float(); tr = tr - tr.mean(1, keepdim=True)
        for r, n in enumerate(ARMS):
            q = say([v[r * E : (r + 1) * E] for v in S], ss, ag, zz, torch.full((E, W), m, device=D))[..., -1]; g = torch.autograd.grad(q.sum(), ag, retain_graph=True)[0]
            q = q.detach(); q = q - q.mean(1, keepdim=True); un = ((q - tr).square().mean(1) / tr.square().mean(1)).mean(); g10.setdefault(n, g) if m == 10 else None
            same = F.cosine_similarity(g, g10[n], dim=2).mean().item() if n in g10 else float("nan")
            out.append(f"{n} {F.cosine_similarity(g[0::2], g[1::2], dim=2).mean():.2f} (size {g.norm(dim=2).mul(size[:, None]).mean():.2f}, unexplained {un:.2f}, with own at 10 {same:.2f})")
        print(f"   slopes of pay at m {m}, cosine of two first weights: " + " | ".join(out), flush=True)
began = time.time()
for u in range(UPDATES):
    if u % 250 == 0:
        if u in (1000, 4000): report(u)
        rebuild()
    update()
    if u == 300: torch.cuda.synchronize(); c0 = time.time()
    if u == 400: torch.cuda.synchronize(); print(f"update: {10 * (time.time() - c0):.1f} ms for {E} memories and {G} S, {ROWS} rows each", flush=True)
report(UPDATES); print(f"{time.time() - began:.0f} s, most memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
