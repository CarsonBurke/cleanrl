# Is the slope carried BACK along the path actually lived a right direction for the actor's weights? A probe, varied lives after 10,000 rows. The simulator only measures (and gives A's derivatives, the ceiling).
# Backward along lived rows, discount .99 as in the measured return: p_t = r_x + pi_x' m (r_a + .99 F_a' p') + .99 F_x' p', p = 0 at each stretch's end; the gradient is the mean over turns of pi_w' m (r_a + .99 F_a' p').
#   r pay, F landing, both at the lived place and act; pi the 10,000-row rule at the lived place; m = 0 where the lived act (rule + its noise) sat on the box's edge, as moving the rule doesn't move it. No learnt world is rolled: a forecast gives derivatives only.
# Directions (plain gradients, the actor's own weights only; the state encoder and the spread stay): stretches of H = 1, 5, 20, 50, 200, laid end to end
#   A  true derivatives, central differences of 1e-5 spreads.   Aw the same with steps of .05 (act) and .05 spreads (place): the slope over the size of step taken; description.
#   B  derivatives of the exact Matern belief's landing and pay (moves_box.py's laws; pay law as in acts_worth.py), all 10,000 rows.
#   C  TD7's critic, twins' mean, slope at the rule's act, same rows.
# Rows: the last 1,000 (episode 9), nearest to the rule being changed. All 10,000 as description ('all'; it is also grad_shift_worth.py's choice for the critic).
# Each direction is scaled as rule_dir_worth.py scales: rms act change .05 (main) and .02 over the 10,000 lived places, + and - exact opposites in the weights.
# Truth: 200-turn return, discount .99, rule's .1 noise, on rule_dir_worth.py's 256 + 256 places, 4 draws, same noise in every branch, policy run in C at full precision. Slope part S = (gain of + less gain of -) / 2, mean of the two place sets.
#   SE over clusters: 10 blocks of 100 turns in the next episode, episodes in 10-49. Unit: spread of rule_dir_worth.py's 30 random shifts of the head at .05 (x .4 at .02).
# BARS, set before running, on S at .05 from the last 1,000 rows:
#   A HOLDS at H if S > 2 SE in both lives. If it holds at no H, the slope along the lived path is the wrong object and is dropped.
#   B is WORTH BUILDING ON if at one and the same H, in both lives, S > 2 SE, S is at least C's, and S at .02 is above 0. It is clearly better than C only if the paired gap is over 2 SE. Five H are tried, so H is reported, never picked by eye.
#   lived_slope.py LIFE | read
import sys, math, time, copy, os, numpy as np, torch
LEAK = "/var/tmp/oab/leak/"; HS = (1, 5, 20, 50, 200)
if sys.argv[1] == "read":
    R = [torch.load(LEAK + f"lived_slope_{l}.pt", weights_only=False)["S"] for l in (0, 1)]; ok = lambda r, k: r[k, .05][0] > 2 * r[k, .05][1]
    for w in ("A", "Aw", "B"): print(f"{w}: above 2 SE in both lives at H =", [h for h in HS if all(ok(r, f"{w} {h}") for r in R)], "; by life", [[h for h in HS if ok(r, f"{w} {h}")] for r in R])
    print("C above 2 SE by life", [ok(r, "C") for r in R]); good = [h for h in HS if all(ok(r, f"B {h}") and r[f"B {h}", .05][0] >= r["C", .05][0] and r[f"B {h}", .02][0] > 0 for r in R)]
    print("VERDICT A:", "holds" if any(all(ok(r, f"A {h}") for r in R) for h in HS) else "fails at every H: drop it", "| B:", f"worth building on, H = {good}" if good else "not worth building on")
    # Added after the run, description: how often rule_dir_worth.py's random head shifts, both signs, pass the same bars. The SE says how well one direction's worth is known, not whether the way of choosing it beats chance.
    far = [torch.load(LEAK + f"local_varied_{l}_10000.pt", weights_only=False, map_location="cpu")["at"].numpy() for l in (0, 1)]; good, worth = [], []
    for l in (0, 1):
        dice = np.random.default_rng(1234 + l); who = ((np.sort(dice.choice(1000, size=256, replace=False))) // 100, far[l][np.sort(dice.choice(len(far[l]), size=256, replace=False))] // 1000); T = torch.load(f"/var/tmp/oab/neon/rule_dir_worth_life{l}.pt", weights_only=False)["truth"]; m, v = 0, 0
        for name, w in zip(("ep10", "ep10_49"), who): q = T[name, "head257x6", .05]; q = (.5 * (q[:30] - q[30:])).mean(2); u = np.stack([(q - q.mean(1, keepdims=True))[:, w == i].sum(1) for i in np.unique(w)]) / 256; m, v = m + q.mean(1) / 2, v + (u ** 2).sum(0) * len(u) / (len(u) - 1) / 4
        m, se = np.concatenate([m, -m]), np.sqrt(np.concatenate([v, v])); good.append((m > 2 * se, (m > 2 * se) & (m >= R[l]["C", .05][0]))); worth.append(m.std())
        print(f"random shifts, life {l}: spread {worth[-1]:.2f}, middle SE {np.median(se):.2f}, above 2 SE {good[-1][0].mean():.2f}, beyond 2 SE either way {2 * good[-1][0].mean():.2f}, above 2 SE and at least C {good[-1][1].mean():.2f}")
    for name, i in (("A's bar", 0), ("B's bar", 1)): c = good[0][i].mean() * good[1][i].mean(); print(f"{name}: a random shift per life passes both lives with chance {c:.2f}; at least one of five unrelated ones {1 - (1 - c) ** 5:.2f}")
    for w in ("A", "Aw", "B"): q = np.array([[r[f"{w} {h}", .05][0] / g for h in HS] for r, g in zip(R, worth)]); print(f"{w}: worth in this spread, by life and H {np.round(q, 2).tolist()}, mean {q.mean():.2f}; above 0 in {(q > 0).sum()} of 10")
    print("C:", [round(r["C", .05][0] / g, 2) for r, g in zip(R, worth)]); sys.exit()
import gymnasium as gym, mujoco; from mujoco import rollout as mj_rollout; from concurrent.futures import ThreadPoolExecutor; from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime(); torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32 = False
from cleanrl.shared.hc_lives import Life, _library; from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; life = int(sys.argv[1]); OUT = LEAK + f"lived_slope_{life}.pt"; assert not os.path.exists(OUT); dd, dev, G, H, STD, THREADS, n = torch.double, "cuda", .99, 200, .1, 8, 10000; begun = time.time(); clock = lambda: f"{time.time() - begun:.0f} s"
log = SummaryWriter(f"runs/HalfCheetah-v4__lived_slope_life{life}__1__{int(begun)}"); kept = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False, map_location="cpu"); o = torch.load(LEAK + f"local_varied_{life}_10000.pt", weights_only=False, map_location="cpu"); every = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double(); rows = every[:n]
rule = kept["rules"][10][life].copy(); ENC = 18 * 256 + 2 * 257 * 256; mx, sx = rows[:8000, :23].mean(0), rows[:8000, :23].std(0); say = lambda q: " ".join(f"{x:.2g}" for x in q); LAST = slice(9000, n)

# --- the rule, double, differentiable in place and weights
def pi(w, s):
    at, want = 0, torch.zeros(18, device=s.device, dtype=s.dtype); want[0] = 1; want = want.expand(*s.shape[:-1], 18); norm = lambda z: z / z.abs().mean(-1, keepdim=True).clamp(min=1e-8); elu, relu = torch.nn.functional.elu, torch.relu
    def dense(z, out): nonlocal at; m = z.shape[-1]; W, b = w[at : at + m * out].view(m, out), w[at + m * out : at + (m + 1) * out]; at += (m + 1) * out; return z @ W + b
    z = norm(dense(elu(dense(elu(dense(s, 256)), 256)), 256)); y = norm(dense(torch.cat([s, want], -1), 256)); y = relu(dense(relu(dense(torch.cat([y, z, want], -1), 256)), 256)); out = dense(y, 12); assert at == len(w); return out[..., :6].tanh()
w0 = torch.tensor(rule).double().to(dev); S, ACT = rows[:, :17].to(dev), rows[:, 17:23].to(dev); free = (ACT.abs() < 1).double(); base = pi(w0, S)
Px = torch.zeros(n, 6, 17, device=dev, dtype=dd); q = S.clone().requires_grad_(); out = pi(w0, q)
for i in range(6): Px[:, i] = torch.autograd.grad(out[:, i].sum(), q, retain_graph=True)[0]
def to_weights(g, at):  # mean over rows of pi_w' g; the encoder and the spread's columns stay
    w = w0.clone().requires_grad_(); (pi(w, S[at]) * g).sum().div(len(g)).backward(); v = w.grad; v[:ENC] = 0; v[-257 * 12 :].view(257, 12)[:, 6:] = 0; return v

# --- A: true derivatives
body = gym.make("HalfCheetah-v4").unwrapped; body.reset(seed=0); model, dt, SKIP = body.model, body.dt, body.frame_skip; datas = [mujoco.MjData(model) for _ in range(THREADS)]; pool = ThreadPoolExecutor(THREADS)
def step(s, a):
    """(m, 17), (m, 6) -> forward shift and landing (m, 18), one turn"""
    start = np.concatenate([np.zeros((len(s), 1)), s], 1); u = np.repeat(a[:, None], SKIP, 1); cuts = np.linspace(0, len(s), THREADS + 1).astype(int); go = lambda i: mj_rollout.rollout(model, datas[i], start[cuts[i] : cuts[i + 1]], u[cuts[i] : cuts[i + 1]])[0][:, -1].copy(); return np.concatenate(list(pool.map(go, [i for i in range(THREADS) if cuts[i + 1] > cuts[i]])))
def slopes(at, small):
    s, a = rows[at, :17].numpy(), rows[at, 17:23].numpy(); m = len(s); J = np.zeros((m, 18, 23))
    for j in range(23):
        if j < 17: hi, lo = s.copy(), s.copy(); h = small * sx[j].item(); hi[:, j] += h; lo[:, j] -= h; J[:, :, j] = (step(hi, a) - step(lo, a)) / (hi[:, j] - lo[:, j])[:, None]
        else: hi, lo = a.copy(), a.copy(); hi[:, j - 17] = np.minimum(a[:, j - 17] + small, 1); lo[:, j - 17] = np.maximum(a[:, j - 17] - small, -1); J[:, :, j] = (step(s, hi) - step(s, lo)) / (hi - lo)[:, j - 17][:, None]
    return torch.tensor(J).to(dev)
nominal = step(rows[:, :17].numpy(), rows[:, 17:23].numpy()); pay = nominal[:, 0] / dt - .1 * (rows[:, 17:23] ** 2).sum(1).numpy(); print(f"== life {life}: landing off the rows' by {np.abs(nominal[:, 1:] - rows[:, 23:40].numpy()).max():.0e}, pay by {np.abs(pay - rows[:, 57].numpy()).max():.0e}; lived acts on the box's edge {1 - free[LAST].mean().item():.2f}; {clock()}", flush=True)
true, finer, wide = slopes(slice(0, n), 1e-5), slopes(LAST, 1e-4), slopes(LAST, .05); unit = torch.cat([sx[:17]]).to(dev); inside = lambda J: J[:, 1:] * sx.to(dev) / unit[:, None]; gapof = lambda a, b, c: ((inside(a) - inside(b))[..., c].flatten(1).norm(dim=1) / inside(b)[..., c].flatten(1).norm(dim=1)); PLACE, DEED = slice(0, 17), slice(17, 23)
print(f"   true derivatives, step 1e-5 against 1e-4: relative gap by row, middle {gapof(true[LAST], finer, slice(0, 23)).median():.1e}, over .1 in {(gapof(true[LAST], finer, slice(0, 23)) > .1).double().mean():.3f} of rows; {clock()}", flush=True)
rough = {k: gapof(true[LAST], wide, c) > .5 for k, c in (("place", PLACE), ("act", DEED))}
def touching(d): return {(d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon)}
strike, d = [], mujoco.MjData(model)
for r in rows[LAST].numpy():
    mujoco.mj_resetData(model, d); d.qpos[1:], d.qvel[:], d.ctrl[:] = r[:8], r[8:17], r[17:23]; mujoco.mj_forward(model, d); first, seen = touching(d), set()
    for _ in range(SKIP): mujoco.mj_step(model, d); mujoco.mj_fwdPosition(model, d); seen |= touching(d)
    strike.append(bool(seen - first))
strike = torch.tensor(strike, device=dev); print(f"   turns with a new touch of the ground {strike.double().mean():.2f}; turns whose slope over .05 differs from the slope at the point by over half: in the place {rough['place'].double().mean():.2f}, in the act {rough['act'].double().mean():.2f} (of turns with a new touch {rough['act'][strike].double().mean():.2f}, of the others {rough['act'][~strike].double().mean():.2f})", flush=True)

# --- B: the belief's derivatives at the lived rows
code = open(FOLDER + "moves_matern.py").read(); env2 = dict(torch=torch, math=math, dev=dev, dd=dd, NEAR=128); exec(code[code.index("class Matern"):code.index("def solve")], env2); Matern, gap2, climb = env2["Matern"], env2["gap2"], env2["climb"]
change = rows[:, 23:40] - rows[:, :17]; my, sy = change[:8000].mean(0), change[:8000].std(0); x, y = ((rows[:, :23] - mx) / sx).to(dev), ((change - my) / sy).to(dev); ulp = lambda v: 2. ** (v.abs().clamp(min=1e-30).log2().floor() - 23); e2 = ulp(rows).square() / 12; rounding = ((e2[:, 23:40] + e2[:, :17]).mean(0) / sy ** 2 + (e2[:, :23].mean(0) / sx ** 2).sum()).tolist()
def bend(l, v, t, noise, name):
    X = x / l; K = Matern.apply(gap2(X, X), v); K.diagonal().add_(noise); a = torch.cholesky_solve(t[:, None], torch.linalg.cholesky(K))[:, 0]; del K
    def mean(z): return Matern.apply(gap2(z / l, X), v) @ a
    out = torch.zeros(n, 23, device=dev, dtype=dd)
    for i in torch.arange(n, device=dev).split(1000):
        d2 = gap2(X[i], X).requires_grad_(); g = torch.autograd.grad((Matern.apply(d2, v) @ a).sum(), d2)[0]; out[i] = 2 * (X[i] * g.sum(1, keepdim=True) - g @ X) / l
    i = torch.arange(9005, n, 100, device=dev); u = torch.randn(len(i), 23, device=dev, dtype=dd, generator=torch.Generator(dev).manual_seed(3)); h = 1e-5; fd = (mean(x[i] + h * u) - mean(x[i] - h * u)) / (2 * h); off = ((out[i] * u).sum(1) - fd).norm() / fd.norm(); assert off < .05, (name, off); return out, off.item()
belief, offs = torch.zeros(n, 18, 23, device=dev, dtype=dd), []; sd, sg = sx.to(dev), sy.to(dev)
for k in range(17): L = o["laws"][k]; b, off = bend(L["lengths"].to(dev), L["index"], y[:, k], rounding[k] + L["jitter"], k); belief[:, k + 1] = b * sg[k] / sd; belief[:, k + 1, k] += 1; offs.append(off); log.add_scalar("progress/outputs_done", k + 1, k)
speed = rows[:, 57] + .1 * rows[:, 17:23].square().sum(1); ms, ss = speed[:8000].mean(), speed[:8000].std(); t = ((speed - ms) / ss).to(dev); best = None
for v in (1.5, 2.5):
    w = climb(lambda w: x / w[:23].exp(), o["laws"][8]["lengths"].to(dev).log(), t, n // 2, n, v, 150, False)[0]
    with torch.no_grad():
        X = x / w.exp(); K = Matern.apply(gap2(X, X), v); K.diagonal().add_(1e-10); C = torch.linalg.cholesky(K); del K; e, s = torch.linalg.solve_triangular(C, t[:, None], upper=False)[n // 2 :, 0], C.diagonal()[n // 2 :].square(); loss = .5 * (e.square().mean().log() + s.log().mean()).item(); best = min(best or (9e9,), (loss, v, w), key=lambda q: q[0]); del C
b, off = bend(best[2].exp(), best[1], t, 1e-10, "speed"); belief[:, 0] = b * ss.item() / sd * dt; torch.cuda.empty_cache()
off2 = lambda c, out, B: ((B[LAST][:, out][..., c] - true[LAST][:, out][..., c]) * sd[c]).square().sum() / ((true[LAST][:, out][..., c]) * sd[c]).square().sum()
offw = lambda c, out: ((belief[LAST][:, out][..., c] - wide[:, out][..., c]) * sd[c]).square().sum() / (wide[:, out][..., c] * sd[c]).square().sum()
print(f"   belief's slopes against its own differences: off by at most {max(offs + [off]):.0e}; pay law index {best[1]:g}. Squared error over true square, last 1,000 rows, slope at the point | over .05: landing by place {off2(PLACE, slice(1, 18), belief):.2f} | {offw(PLACE, slice(1, 18)):.2f}, landing by act {off2(DEED, slice(1, 18), belief):.2f} | {offw(DEED, slice(1, 18)):.2f}, pay by place {off2(PLACE, slice(0, 1), belief):.2f} | {offw(PLACE, slice(0, 1)):.2f}, pay by act {off2(DEED, slice(0, 1), belief):.2f} | {offw(DEED, slice(0, 1)):.2f}; {clock()}", flush=True)

# --- backward along the lived rows
def back(J, at, h):
    m, f = len(J), free[at]; Fx, Fa, rx, ra, P = J[:, 1:, :17], J[:, 1:, 17:], J[:, 0, :17] / dt, J[:, 0, 17:] / dt - .2 * ACT[at], Px[at]; g = torch.zeros(m, 6, device=dev, dtype=dd); p = torch.zeros(m // h, 17, device=dev, dtype=dd); T = lambda M, v: torch.einsum("boi,bo->bi", M, v)
    for k in reversed(range(h)): i = slice(k, m, h); g[i] = f[i] * (ra[i] + G * T(Fa[i], p)); p = rx[i] + T(P[i], g[i]) + G * T(Fx[i], p)
    return g
def growth(J, at):
    """rms and largest of |p| in spreads, k turns before the end, over ends 10 turns apart in the last 1,000 rows"""
    f = free[at]; ends = torch.arange(200, 1001, 10, device=dev); p = torch.zeros(len(ends), 17, device=dev, dtype=dd); T = lambda M, v: torch.einsum("boi,bo->bi", M, v); out = {}
    for k in range(1, 201):
        i = ends - k; g = f[i] * (J[i, 0, 17:] / dt - .2 * ACT[at][i] + G * T(J[i, 1:, 17:], p)); p = J[i, 0, :17] / dt + T(Px[at][i], g) + G * T(J[i, 1:, :17], p); q = (p * sd[:17]).norm(dim=1)
        if k in HS or k == 100: out[k] = (q.median().item(), q.square().mean().sqrt().item(), q.max().item())
    return out
def check(h):
    """the whole chain against the simulator: stretches lived again under a slightly moved rule, noise and starts as lived"""
    at = LAST; v = to_weights(back(true[at], at, h), at); v = v / torch.autograd.functional.jvp(lambda w: pi(w, S[at]), w0, v)[1].square().mean().sqrt(); size = 1e-6; got = []
    for sign in (1, -1):
        s = rows[at, :17].numpy()[::h].copy(); total = np.zeros(1000 // h)
        for k in range(h):
            i = torch.arange(9000 + k, n, h); a = ACT[i] + free[i] * (pi(w0 + sign * size * v, torch.tensor(s).to(dev)) - base[i]); a = a.cpu().numpy(); end = step(s, a); total += G ** 0 * (end[:, 0] / dt - .1 * (a ** 2).sum(1)) * G ** k; s = end[:, 1:]
        got.append(total)
    g = back(true[at], at, h); told = torch.einsum("ti,ti->t", g, torch.autograd.functional.jvp(lambda w: pi(w, S[at]), w0, v)[1]).view(-1, h) @ (G ** torch.arange(h, device=dev, dtype=dd)); return told.cpu().numpy(), (got[0] - got[1]) / (2 * size)
for h in (1, 5, 20): a, b = check(h); print(f"   check, H {h}: slope by the backward pass against the simulator's own difference over whole stretches: correlation {np.corrcoef(a, b)[0, 1]:.4f}, middle relative gap {np.median(np.abs(a - b) / np.abs(b)):.1e}, sums {a.sum():.4g} {b.sum():.4g}", flush=True)
for name, J in (("A", true[LAST]), ("Aw", wide), ("B", belief[LAST])): q = growth(J, LAST); print(f"   |p| in spreads, {name}, k turns before the end, middle / rms / largest: " + "; ".join(f"{k}: {say(v)}" for k, v in q.items()), flush=True); [log.add_scalar(f"size_of_p_middle/{name}", v[0], k) for k, v in q.items()]

# --- the exact error formula (ONE_LIFE_BOUNDED_LOSS.md, last section), description: how far an act's push carries, and what the belief's error is made of
def push(J, at, longest=200):
    """by turns ahead k: size (largest stretch, in spreads) of (whole-loop slopes of turns t+1..t+k-1) times the act slope of turn t; the rows' own order"""
    f, m = free[at], len(J); Fa = J[:, 1:, 17:] / sd[:17, None] * f[:, None]; A = J[:, 1:, :17] + (J[:, 1:, 17:] * f[:, None]) @ Px[at]; A = A * sd[:17] / sd[:17, None]; Phi = Fa.clone(); sizes = [torch.linalg.matrix_norm(Phi, 2)]
    for k in range(1, longest): Phi = A[k:] @ Phi[: m - k]; sizes.append(torch.linalg.matrix_norm(Phi, 2))
    return sizes, A
KS = (1, 2, 3, 5, 10, 20, 50, 100, 200)
for name, J in (("true", true[LAST]), ("true, over .05", wide), ("belief", belief[LAST])):
    z, A = push(J, LAST); first = z[0]; print(f"   push of an act, {name}, turns ahead: middle / 90th percentile / share smaller than at 1 turn: " + "; ".join(f"{k}: {z[k - 1].median():.2g} / {z[k - 1].quantile(.9):.2g} / {(z[k - 1] < first[: len(z[k - 1])]).double().mean():.2f}" for k in KS)); mid = torch.stack([q.median() for q in z]); big = torch.stack([q.quantile(.9) for q in z]); below = lambda q, c: next((k + 1 for k in range(len(q)) if bool((q[k:] < c * q[0]).all())), None)
    print(f"      stays under half its start from turn: middle {below(mid, .5)}, 90th {below(big, .5)}; under a tenth: middle {below(mid, .1)}, 90th {below(big, .1)} (None: not within 200); growth a turn between 20 and 100 ahead {((mid[99] / mid[19]).log() / 80).exp():.3f}, and the discount gives .99")
    jump = [(z[k] / z[k - 1][: len(z[k])], strike[k:]) for k in range(1, 20)]; r, hit = torch.cat([q for q, _ in jump]), torch.cat([h for _, h in jump]); print(f"      one turn more than doubles it in {(r > 2).double().mean():.3f} of turns (first 20 ahead): with a new touch {(r[hit] > 2).double().mean():.3f}, without {(r[~hit] > 2).double().mean():.3f}; more than halves it {(r < .5).double().mean():.3f}; middle factor with a new touch {r[hit].median():.2f}, without {r[~hit].median():.2f}", flush=True)
    for k in KS: log.add_scalar(f"push_middle/{name.replace(' ', '_').replace(',', '')}", mid[k - 1], k); log.add_scalar(f"push_90th/{name.replace(' ', '_').replace(',', '')}", big[k - 1], k)
def parts(h):
    """belief's act slope less the true one, split exactly: errors of the pay's slope and of the landing's, each carried back by the true tangents"""
    at, T = LAST, lambda M, v: torch.einsum("boi,bo->bi", M, v); f, P = free[at], Px[at]; J, K = true[at], belief[at]; gB, gA = back(K, at, h), back(J, at, h); pB = torch.zeros(1000 // h, 17, device=dev, dtype=dd); d = {q: torch.zeros_like(pB) for q in ("pay", "landing")}; out = {q: torch.zeros_like(gB) for q in d}
    for k in reversed(range(h)):
        i = slice(k, 1000, h); D = K[i] - J[i]; src = dict(pay=(D[:, 0, 17:] / dt, D[:, 0, :17] / dt), landing=(G * T(D[:, 1:, 17:], pB), G * T(D[:, 1:, :17], pB)))
        for q in d: e = f[i] * (src[q][0] + G * T(J[i, 1:, 17:], d[q])); d[q] = src[q][1] + T(P[i], e) + G * T(J[i, 1:, :17], d[q]); out[q][i] = e
        pB = K[i, 0, :17] / dt + T(P[i], gB[i]) + G * T(K[i, 1:, :17], pB)
    whole = gB - gA; assert (out["pay"] + out["landing"] - whole).norm() < 1e-6 * max(whole.norm(), gA.norm()); size = lambda q: (q.square().sum() / gA.square().sum()).item(); mid = lambda q: (q.norm(dim=1).median() / gA.norm(dim=1).median()).item(); w = {q: to_weights(v, at) for q, v in dict(out, true=gA, whole=whole).items()}; sw = lambda q: (w[q].norm() / w["true"].norm()).item()
    print(f"      H {h}: whole {size(whole):.3g}, pay slope {size(out['pay']):.3g}, landing slope {size(out['landing']):.3g} | middle turn's size {mid(whole):.2g}, {mid(out['pay']):.2g}, {mid(out['landing']):.2g} | in the summed gradient {sw('whole'):.2g}, {sw('pay'):.2g}, {sw('landing'):.2g}", flush=True); [log.add_scalar(f"error_of_act_slope/{q}", size(out[q]), h) for q in out]
print("   belief's error in the act slope by H, split exactly: squared error over true square | middle size over middle true size | size in the summed weight gradient over the true one's; each: whole, from the pay's slope, from the landing's")
for h in HS: parts(h)

# --- C, and the directions
shapes = layouts(17, 6, 18, 256, 256); nets = {q: [w.double() for w in views(kept["nets"][q].to(dev), shapes[k][0], m)] for q, k, m in (("fixed_encoder", "encoder", 2), ("critic", "critic", 4))}
def critic_slope(at):
    s, a = S[at], base[at].detach().clone().requires_grad_(); s2, a2 = s[None].expand(2, -1, -1), a[None].expand(2, -1, -1); w = torch.zeros(2, len(s), 18, device=dev, dtype=dd); w[..., 0] = 1; e = nets["fixed_encoder"]; z = zs_net(e, s2); return torch.autograd.grad(critic_net(nets["critic"], s2, a2, zsa_net(e, z, a2), z, w)[life, :, :, 0].mean(0).sum(), a)[0]
ALL = slice(0, n); acts = {}; dirs = {}
for h in HS: acts.update({f"A {h}": (back(true[LAST], LAST, h), LAST), f"Aw {h}": (back(wide, LAST, h), LAST), f"B {h}": (back(belief[LAST], LAST, h), LAST), f"A {h} all": (back(true, ALL, h), ALL), f"B {h} all": (back(belief, ALL, h), ALL)})
acts |= {"C": (critic_slope(LAST), LAST), "C all": (critic_slope(ALL), ALL)}; moved = {}; halves = {}; heavy = {}
for k, (g, at) in acts.items():
    v = to_weights(g, at); v = v / v.norm(); lin = torch.autograd.functional.jvp(lambda w: pi(w, S), w0, v)[1]; dirs[k], moved[k] = v, lin; mid = len(g) // 2; rowsof = range(*at.indices(n)); one, two = to_weights(g[:mid], slice(rowsof[0], rowsof[0] + mid)), to_weights(g[mid:], slice(rowsof[0] + mid, rowsof[-1] + 1)); halves[k] = (one @ two / one.norm() / two.norm()).item()
    part = (g * lin[at]).sum(1); size = part.abs().sort(descending=True)[0]; heavy[k] = ((size[: len(g) // 100].sum() / size.sum()).item(), (part[strike].abs().sum() / size.sum()).item() if len(g) == 1000 else float("nan"))
cos = lambda a, b: f"{(dirs[a] @ dirs[b]).item():.2f} ({(moved[a] * moved[b]).sum().item() / (moved[a].norm() * moved[b].norm()).item():.2f})"
print("   cosines in the weights (and of the act changes at the 10,000 places), by H: A with B | A with Aw | A with C | B with C | A 200 with A")
for h in HS: print(f"      H {h}: {cos(f'A {h}', f'B {h}')} | {cos(f'A {h}', f'Aw {h}')} | {cos(f'A {h}', 'C')} | {cos(f'B {h}', 'C')} | {cos('A 200', f'A {h}')}"); log.add_scalar("cosine_A_B", (dirs[f"A {h}"] @ dirs[f"B {h}"]).item(), h)
print("   direction from the first half of the rows against the second half, cosine | share of the direction's own slope held by the heaviest 1% of rows | by rows with a new touch\n      " + "; ".join(f"{k}: {halves[k]:.2f} | {heavy[k][0]:.2f} | {heavy[k][1]:.2f}" for k in dirs), flush=True)

# --- truth
want = np.eye(18, dtype=np.float32)[0].copy(); LOGIT = math.atanh((math.log(STD) + 5) / 2.5 - 1); energy = copy.deepcopy(model); energy.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY; M, DRAWS = 256, 4; data, scratch = [mujoco.MjData(model) for _ in range(M * DRAWS)], [mujoco.MjData(energy) for _ in range(M * DRAWS)]
dice = np.random.default_rng(1234 + life); next10 = 10000 + np.sort(dice.choice(1000, size=M, replace=False)); far = o["at"].numpy(); far = far[np.sort(dice.choice(len(far), size=M, replace=False))]; PLACES = {"next episode": (every[next10, :17].numpy(), (next10 - 10000) // 100), "episodes 10-49": (every[far, :17].numpy(), far // 1000)}; noise = np.random.default_rng(777 + life).standard_normal((M * DRAWS, H, 6), dtype=np.float32); disc = G ** np.arange(H)
def lived(w, places):
    p = w.copy(); head = p[-257 * 12 :].reshape(257, 12); head[:256, 6:], head[256, 6:] = 0, LOGIT; m = M * DRAWS; pays, ends = np.zeros((m, H)), np.zeros((2, m, 17)); s = np.repeat(places, DRAWS, 0); lives = (Life * m)()
    for i, l in enumerate(lives):
        mujoco.mj_resetData(model, data[i]); data[i].qpos[1:], data[i].qvel[:] = s[i, :8], s[i, 8:]; l.model, l.data, l.energy_model, l.scratch, l.wants, l.first, l.final = model._address, data[i]._address, energy._address, scratch[i]._address, want.ctypes.data, ends[0, i].ctypes.data, ends[1, i].ctypes.data
        l.steps, l.frame_skip = H, SKIP; l.obs, l.positions, l.act, l.want, l.zs, l.hidden = 17, 0, 6, 18, 256, 256; l.policy, l.noise, l.rewards = p.ctypes.data, noise[i].ctypes.data, pays[i].ctypes.data
    _library().cleanrl_live(lives, m, THREADS); return (pays @ disc).reshape(M, DRAWS).mean(1)
def scaled(v, eps):
    lo, hi = 0., 1.; rms = lambda c: math.sqrt(sum((pi(w0 + s * c * v, S) - base).square().mean().item() for s in (1, -1)) / 2)
    while rms(hi) < eps: hi *= 2
    for _ in range(24): mid = (lo + hi) / 2; lo, hi = (mid, hi) if rms(mid) < eps else (lo, mid)
    return hi
held = {k: lived(rule, s) for k, (s, _) in PLACES.items()}; print("   return of the rule as it is: " + ", ".join(f"{k} {v.mean():.2f}" for k, v in held.items()) + f"; {clock()}", flush=True)
random = torch.load(f"/var/tmp/oab/neon/rule_dir_worth_life{life}.pt", weights_only=False)["truth"]; units = [np.std(.5 * (q[:30] - q[30:]).mean((1, 2)), ddof=1) for q in (random["ep10", "head257x6", .05], random["ep10_49", "head257x6", .05])]; UNIT = float(np.mean(units)); print(f"   unit, spread of random head shifts at .05: next episode {units[0]:.2f}, episodes 10-49 {units[1]:.2f}, mean {UNIT:.2f}")
def mean_se(q, who): u = np.array([(q[who == i] - q.mean()).sum() for i in np.unique(who)]) / len(q); return q.mean(), math.sqrt((u ** 2).sum() * len(u) / (len(u) - 1))
def pooled(q): a = [mean_se(q[k], PLACES[k][1]) for k in PLACES]; return (a[0][0] + a[1][0]) / 2, math.hypot(a[0][1], a[1][1]) / 2, a
odd, even, Sout = {}, {}, {}; jobs = [(k, e) for e in (.05, .02) for k in dirs if e == .05 or not k.endswith("all")]
for j, (k, eps) in enumerate(jobs):
    c = scaled(dirs[k], eps); up, down = [(w0 + s * c * dirs[k]).float().cpu().numpy() for s in (1, -1)]; got = {q: (lived(up, s) - held[q], lived(down, s) - held[q]) for q, (s, _) in PLACES.items()}
    odd[k, eps], even[k, eps] = {q: (a - b) / 2 for q, (a, b) in got.items()}, {q: (a + b) / 2 for q, (a, b) in got.items()}; Sout[k, eps] = pooled(odd[k, eps])[:2]; log.add_scalar("progress/directions_done", j + 1, j + 1); parts = k.split(); h = int(parts[1]) if len(parts) > 1 and parts[1] != "all" else 0; tag = parts[0] + ("_all" if "all" in parts else ""); log.add_scalar(f"slope_part_{eps}/{tag}", Sout[k, eps][0] / (UNIT * eps / .05), h)
    if j % 10 == 0: print(f"   {j + 1} of {len(jobs)} directions; {clock()}", flush=True)
print("PRESET TABLE: slope part S in worth +- SE, (in units of random shifts) | next episode | episodes 10-49 | bend part | less C's, paired")
for eps in (.05, .02):
    print(f" size {eps}")
    for k in dirs:
        if (k, eps) not in odd: continue
        m, se, a = pooled(odd[k, eps]); ref = "C all" if k.endswith("all") else "C"; gap = pooled({q: odd[k, eps][q] - odd[ref, eps][q] for q in PLACES}); print(f"   {k:<10} {m:+7.2f} +- {se:4.2f} ({m / UNIT * .05 / eps:+5.2f}) {'above 2 SE' if m > 2 * se else 'below -2 SE' if m < -2 * se else '':<11} | {a[0][0]:+6.2f} +- {a[0][1]:.2f} | {a[1][0]:+6.2f} +- {a[1][1]:.2f} | {pooled(even[k, eps])[0]:+6.2f} | {gap[0]:+6.2f} +- {gap[1]:.2f}")
torch.save(dict(S=Sout, odd=odd, even=even, unit=UNIT, dirs={k: v.float().cpu() for k, v in dirs.items()}, acts={k: g.cpu() for k, (g, _) in acts.items()}, halves=halves, heavy=heavy, strike=strike.cpu()), OUT); log.close(); print(f"done; {clock()}")
