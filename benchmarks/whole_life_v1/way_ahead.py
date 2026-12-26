"""mean_ahead.py with the learner's way of acting as something S reads, and on two practising lives. Offline, on recorded lives.

    python benchmarks/whole_life_v1/way_ahead.py T life,life,... [updates]        (through mlq)

Same memory. Arms, each without and with the way (47798 had the halving arms of mean_ahead.py instead of `links`; dropped after BamdpFarHalves):
  came    S(h, a, m) is trained on the mean that came over m acts, for lengths that were lived whole. Gradient steps, plain square.
  links   single links of totals, G(h, a, m) = m S(h, a, m), G(., 0) = 0:   G(h_t, a_t, m) - G(h_{t+1}, a_{t+1}, m-1) = what act t brought.
          Chains of 250 lived acts from a length m drawn log-uniform to 128k, down to 0 where m is shorter. Noise on the totals (as history_claims_v1.py),
          last layer solved over the whole life with 8 lengths a chain, the layers below learnt by the likelihood of 16 chains an update. No slow copy, which
          would carry the end only one act an update.
The way of an act:
  the want it was acted under (18 numbers; plain pay in the lives without practice, so there it is a constant and says nothing), and
  the policy's own acts at 4 fixed states: no recording keeps the policies, so a straight line from state to act, ridge over the last 1000 acts lived, read
  at 4 states of the life. 24 numbers. Without the way: 0 in their place, same first weights.
Lives: 301 to 306 plain. 308: held practice, one random want from 125k to 413k. b1: v8's life relived to 100k, then half pay, half bare forward pitch to 140k
(practice_price/pay_fork.py); its wants are drawn again from the same seeds. Later, 40k to 60k acts after its end, forward pitch did come to pay.
Reading, for practising lives: the last 1000 acts of a way before T: S there at m = 1k, 10k, 100k against what the way pays on them. For the practised way (the
want, with its variations of cosine .85, most lived up to T), the pay self, and all other wants. If S says as much more for every way, it speaks of the life
and not of the way: an act's want is dropped after about 100 acts in b1, and what is foretold is the life's pay. Beside it 'as now' for the same way, and what
the way then paid: on its own acts in the next m, and for b1 at 140k noiseless in the runs that went on with it (`on`, `bare`: 8 after 20k, 12 after 40k, 17 after 60k).

Forecast before running: on plain lives the way changes the miss by under .01 (.8). b1: S far ahead says more for forward pitch than it pays now (.85), but by
as much as for other wants of that pay (.8). 308 at 150k: S says at least 1 an act more than the way pays (.6), wrongly, as it came to nothing."""
import glob, json, sys, time
import numpy as np, torch
import torch.nn.functional as F
from cleanrl.whole_life.history_claims_v1 import ACT, SEEN, STATE, STRETCH, Z, evidence, net, reader
T, UPDATES = int(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 8000
SEE, FAR, KEYS, WIDE, ROWS, D = T + 1000, 131072, 128, 256, 2048, "cuda"
LIVES, SEEDS, ARMS, AHEAD, WAY = sys.argv[2].split(","), (1, 2), ("came", "links", "came way", "links way"), (1000, 10000, 100000), 42
mem = [(l, s) for l in LIVES for s in SEEDS]; E = len(mem); H = 2 * E
s, a, y, want, truth, size = [torch.zeros(E, SEE, n, device=D) for n in (STATE, ACT, SEEN, 18)] + [torch.zeros(E, T + 101001, SEEN, device=D, dtype=torch.float64), torch.zeros(E, device=D)]
def relived():
    """states, acts, changes, pay and wants of the 140k acts of b1"""
    d = torch.load("/var/tmp/infogain/pay/start_b1.full", map_location="cpu", weights_only=False)["storage"].numpy(); w = np.zeros((140000, 18), np.float32)
    for r in map(json.loads, open(glob.glob("runs/*practice_value_v8__1__*")[0] + "/stretches.jsonl")):
        if r["step"] <= 100000 and r["coord"] is not None: v = np.zeros(18); v[0] = r["want"][0]; v[1 + r["coord"]] = r["want"][1]; w[r["step"] - r["steps"] : r["step"]] = v / np.linalg.norm(v)
        elif r["step"] <= 100000: w[r["step"] - r["steps"] : r["step"], 0] = 1
    w[:26000] = 0; rng, now = np.random.default_rng(101), None                    # as `live` draws them: the want, then the noise of the act
    for t in range(100000, 140000):
        if now is None or (t % 1000 and rng.random() < .01): now = np.eye(18)[2] if rng.random() < .5 and (rng.random() < 1. or True) else np.eye(18)[0]
        w[t] = now; rng.standard_normal((1, 6), dtype=np.float32)
    turn = lambda m: d[100000:][m[100000:], 57].mean() * 1000 / 2 / np.pi
    print(f"b1: turns forward in 1000 acts under forward pitch {turn(w[:, 2] > .9):.1f}, under pay {turn(w[:, 0] > .9):.1f}", flush=True)
    return d[:, :25], d[:, 25:31], d[:, 56:73], d[:, 73], w
wants = {}
for e, (life, _) in enumerate(mem):
    if life == "b1": st, ac, ch, pa, wa = relived()
    else:
        run = sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_*_{life}__1__*"))[-1]; x = np.load(run + "/steps.npy", mmap_mode="r")[: T + 101000]
        o, ch, pa, ac = x["obs"][:SEE], x["change"], x["pay"], x["action"]; st = np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]], 1); n_all = min(len(ch), T + 101000); wa = np.zeros((n_all, 18), np.float32); wa[26000:, 0] = 1
        if "practice" in run: h = np.asarray(x["hold"][:n_all]); wa[h >= 0] = np.load(run + "/holds.npz")["w"][h[h >= 0]]
    seen = np.concatenate([ch, pa[:, None]], 1).astype(np.float64)[: T + 101000]; sd = seen[:25000].std(0); n = min(SEE, len(st)); assert np.isfinite(seen).all()
    s[e, :n] = torch.from_numpy(st[:n].copy()); a[e, :n] = torch.from_numpy(ac[:n].copy()); y[e, :n] = torch.from_numpy(seen[:n] / sd); want[e, :n] = torch.from_numpy(wa[:n].copy())
    wants[life] = torch.from_numpy(wa).to(D)
    truth[e, 1 : len(seen) + 1] = torch.from_numpy(seen / sd).cumsum(0); truth[e, len(seen) + 1 :] = float("nan"); size[e] = sd[-1]
way = torch.zeros(E, SEE, WAY, device=D); way[..., :18] = want                    # the policy's acts at 4 fixed states, by stretch, from the 1000 acts before it
for e in range(E):
    fix = s[e, torch.randint(T - 20000, T, (4,), device=D, generator=torch.Generator(D).manual_seed(7))]; one = lambda x: torch.cat([x, torch.ones_like(x[..., :1])], -1)
    X, A = (v[e].unfold(0, 1000, STRETCH).mT for v in (one(s), a)); c = torch.linalg.solve(X.mT @ X + 10 * torch.eye(26, device=D), X.mT @ A)
    acts = (one(fix) @ c).clamp(-2, 2).flatten(1); way[e, 1000:, 18:] = acts[: (SEE - 1000) // STRETCH].repeat_interleave(STRETCH, 0)
way = torch.cat([0 * way, way])                                                     # H, SEE, WAY: without, with
gen = [torch.Generator(D).manual_seed(q) for _, q in mem]
def weights(sizes, gens): return [v for i, o in zip(sizes, sizes[1:]) for v in (torch.stack([torch.empty(i, o, device=D).normal_(generator=g) * i**-.5 for g in gens]), torch.zeros(len(gens), 1, o, device=D))]
f, scale = weights((STATE + ACT, WIDE, WIDE, KEYS), gen), torch.ones(E, 1, 1, device=D)
seeds = [torch.Generator(D).manual_seed(100 + q) for _ in range(2) for _, q in mem]                      # same first weights with and without, and in all lives of a seed
IN = STATE + ACT + Z + 1 + WAY; S, Q = weights((IN, WIDE, WIDE, SEEN), seeds), weights((IN, WIDE, WIDE, WIDE), seeds); size_q = torch.zeros(H, 1, 1, device=D)
every = [v.requires_grad_() for v in f + S + Q]; scales = [scale.requires_grad_(), size_q.requires_grad_()]
opt = torch.optim.Adam([dict(params=every, lr=3e-4), dict(params=scales, lr=1e-2)], fused=True)
turns = torch.eye(STRETCH, STRETCH + 1, dtype=torch.float64) - torch.eye(STRETCH + 1, dtype=torch.float64)[1:]; whiten = torch.linalg.inv(torch.linalg.cholesky(turns @ turns.mT)).to(D)
key = lambda f, scale, s, a: F.normalize(net(f, torch.cat([s, a], 2)), dim=2) * scale.exp()
sight = lambda s, a, z, m, v: torch.cat([s, a, z, m[..., None].float().clamp(min=1).log() / 3, v], 2)
def say(S, *x): return net(S, sight(*x))
def total(Q, size_q, m, *x): return m[..., None].double() * (F.normalize(net(Q, sight(x[0], x[1], x[2], m, x[3])), dim=2) * size_q.exp()).double()
def chains(Q, size_q, ways, seen, at, M):
    """rows and what came for chains at stretch `at` (H, B) from length M (H, B), whitened; rows past the end of a chain are 0"""
    B = at.shape[1]; k = torch.arange(STRETCH, device=D); t = (at[..., None] * STRETCH + k).flatten(1); m = (M[..., None] - k).flatten(1); on = ((m >= 1) & (t < T - 1))[..., None]; m = m.clamp(min=1)
    pick = lambda x, i: x.gather(1, i[..., None].expand(-1, -1, x.shape[2])); view = lambda i: [pick(x, i) for x in seen] + [pick(ways, i)]
    ss, aa, zz, yy, ww = view(t); s2, a2, z2, _, w2 = view(t + 1); cut = lambda x: (whiten @ (x * on).view(-1, B, STRETCH, x.shape[2])) * on.view(-1, B, STRETCH, 1)
    return cut(total(Q, size_q, m, ss, aa, zz, ww) - total(Q, size_q, m - 1, s2, a2, z2, w2)), cut(yy.double())
twice = lambda x: x.repeat(2, 1, 1)
z = torch.zeros(E, SEE, Z, device=D); last = torch.zeros(H, WIDE, SEEN, device=D)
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
    n = (((T - t).double() ** u[0].double()).round().long()).clamp(min=1); aim = ((pick(truth, t + n) - pick(truth, t)) / n[..., None]).float()          # lengths that were lived whole
    loss = loss + (say(S, twice(pick(s, t)), twice(pick(a, t)), twice(pick(z, t)), n.repeat(2, 1), pick(way, t.repeat(2, 1))) - twice(aim)).square().mean(1).sum()
    at = torch.stack([torch.randint(T // STRETCH, (16,), device=D, generator=g) for g in gen]).repeat(2, 1); M = torch.stack([FAR ** torch.rand(16, device=D, generator=g) for g in gen]).round().long().repeat(2, 1)
    loss = loss + evidence(*chains(Q, size_q, way, [twice(x) for x in (s, a, z, y)], at, M)).sum().float()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
@torch.no_grad()
def solve():
    C = T // STRETCH; g = torch.Generator(D).manual_seed(5)
    for h in range(H):
        one = lambda v: [x[h : h + 1] for x in v]; A, b = torch.eye(WIDE, device=D, dtype=torch.float64), 0
        for r in range(8):
            M = (FAR ** ((r + torch.rand(1, C, device=D, generator=g)) / 8)).round().long(); x, yy = chains(one(Q), size_q[h : h + 1], way[h : h + 1], [v[h % E][None] for v in (s, a, z, y)], torch.arange(C, device=D)[None], M)
            A = A + x.flatten(0, 2).mT @ x.flatten(0, 2); b = b + x.flatten(0, 2).mT @ yy.flatten(0, 2)
        last[h] = torch.linalg.solve(A, b).float()
@torch.no_grad()
def pays(ss, aa, zz, m, ww):
    """pay an act S foretells over the next m, (arms, E, moments), in the units of the life"""
    x = (ss, aa, zz, torch.full(ss.shape[:2], m, device=D), ww); q = ((F.normalize(net(Q, sight(*x)), dim=2) * size_q.exp()) @ last)[..., -1]; v = net(S, sight(*x))[..., -1]
    return torch.stack([v[:E], q[:E], v[E:], q[E:]]) * size[:, None]
t0 = torch.arange(T, SEE, device=D); came = {m: ((truth[:, t0 + m] - truth[:, t0]) / m).mean(1).float() for m in AHEAD}
now = ((truth[:, t0] - truth[:, t0 - 5000]) / 5000).mean(1).float()
def report(u):
    solve(); print(f"-- T {T}, {u} updates. pay an act: came | now | " + ", ".join(ARMS) + " (two first weights)", flush=True)
    if T != 140000:
        for m in AHEAD:
            v = pays(*[twice(x[:, T:SEE]) for x in (s, a, z)], m, way[:, T:SEE]).mean(2); c, no = came[m][:, -1] * size, now[:, -1] * size; plain = torch.tensor([l[:2] == "30" and l < "307" for l, _ in mem], device=D)
            for e in range(0, E, 2): print(f"   m {m:6d} {mem[e][0]:>3}: {c[e]:5.1f} | {no[e]:5.1f} | " + ", ".join(f"{v[r, e]:5.1f} {v[r, e + 1]:5.1f}" for r in range(len(ARMS))))
            rms = lambda x: ((x - c) / c)[plain].view(-1, 2).square().mean(0).sqrt().tolist()
            print(f"   m {m:6d} miss, plain lives, rms share by first weights: now {rms(no)[0]:.3f} | " + " | ".join(f"{n} {rms(v[r])[0]:.3f} {rms(v[r])[1]:.3f}" for r, n in enumerate(ARMS)), flush=True)
    for e in range(0, E, 2):
        if mem[e][0] < "307": continue
        w = want[e, :T]; ok = w.norm(dim=1) > .5; me = w[:, 0] > .999; kinds, n = torch.unique(w[ok & ~me], dim=0, return_counts=True)
        kin = (kinds @ kinds.T >= .85).float() @ n.float(); top = kinds[kin.argmax()] if mem[e][0] != "b1" else torch.eye(18, device=D)[2]; its = ok & (w @ top >= .85)
        later = wants[mem[e][0]]; paid = truth[e, T + 1 : T + 1 + len(later) - T, -1] - truth[e, T : len(later), -1]; ahead = later[T:]; aok = ahead.norm(dim=1) > .5
        print(f"   {mem[e][0]} the practised way: {int(its.sum())} own acts, pay part {top[0]:+.2f}, forward pitch part {top[2]:+.2f}")
        for name, mask, then in (("practised way", its, aok & (ahead @ top >= .85)), ("pay self", me, ahead[:, 0] > .999), ("other wants", ok & ~me & ~its, aok & (ahead[:, 0] <= .999) & (ahead @ top < .85))):
            i = torch.where(mask)[0]; long = y[e, i[-5000:], -1].mean() * size[e]; i = i[-1000:]; q = i[None].expand(H, -1); out = []; big = lambda x: x[e, i].expand(H, -1, -1)
            for m in AHEAD:
                v = pays(big(s), big(a), big(z), m, way[torch.arange(2, device=D).repeat_interleave(E) * E + e][:, i])[:, e : e + 2].mean(2); v = v * size[e] / size[e : e + 2]
                k = then[:m]; got = f"{(paid[:m][k].mean() * size[e]).item():.1f} on {int(k.sum())} own acts" if k.any() else "not lived"
                out.append(f"m {m // 1000}k " + ", ".join(f"{v[r, 0]:.1f} {v[r, 1]:.1f}" for r in range(len(ARMS))) + f" (the way then paid {got}{'' if len(ahead) >= m else ', record ends'})")
            print(f"      {name:14} last at {int(i[-1]) / 1e3:.0f}k, pays now {y[e, i, -1].mean() * size[e]:5.1f}, over its last 5k {long:5.1f} | " + " | ".join(out), flush=True)
began = time.time()
for u in range(UPDATES):
    if u % 250 == 0:
        if u in (1000, 4000): report(u)
        rebuild()
    update()
    if u == 300: torch.cuda.synchronize(); c0 = time.time()
    if u == 400: torch.cuda.synchronize(); print(f"update: {10 * (time.time() - c0):.1f} ms for {E} memories and {2 * H} S", flush=True)
report(UPDATES); print(f"{time.time() - began:.0f} s, most memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
