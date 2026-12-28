# Can 10,000 lived rows teach the difference in worth between two acts at one place, far apart in the box? Varied lives; the simulator only measures.
# Verdict line, set before running, on acts uniform on the box: a route KNOWS SOMETHING if squared error of the difference / its true square is below 1 by 2 se over episodes; NO BETTER THAN "no difference" if it is 1 or more; else undecided. One route beats another only if the paired gap in error is over 2 se.
# A: Q(s, a') - Q(s, a), the life's own TD7 critic after 10,000 rows (mean of the twins, wanting pay). B: pay forecast + .99 V(landing forecast), a' less a, V(s) = Q(s, mean act there) of the same critic, so A and B differ only in reading the first turn through the belief.
#   Landing: raw's exact Matern mean as moves_box.py saved it. Pay: mean speed over the turn, the same exact Matern fitted here on the 10,000 rows, less .1 |a|^2. Only means enter V; the landing's spread is left out.
# Also B with the true landing, B with true landing and true pay (all that is left is V's error), and the pay forecast alone.
# Truth: the place set, the act taken, then the rule that lived rows 10,000 to 10,999 (keep_rules_varied.py, bit for bit), its .1 spread kept, same noise in both branches; discounted by .99 over 200 turns, 8 draws. Squares are read across two halves of the draws, so noise in the truth does not count as signal or error.
# Places: 25 of moves_box.py's turns in each of episodes 10 to 49, unseen by belief and critic; later rules lived most of them, so the first five episodes are shown apart.
# Added after the first run (8 draws, life 0), as description only, the line above unchanged: a row that says the same number for every other act (the true mean over the other episodes), each route's error with its own mean and the true mean taken out, and gains in worth a choice. The first run's critic passed the line while its differences had no correlation with the true ones.
#   acts_worth.py LIFE [DRAWS]
import sys, math, time, ctypes, numpy as np, torch, gymnasium as gym, mujoco
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime()
from cleanrl.shared.hc_lives import Life, _library
from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; LEAK = "/var/tmp/oab/leak/"; life = int(sys.argv[1]); dd, dev, n, G, H, DRAWS, THREADS = torch.double, "cuda", 10000, .99, 200, int(sys.argv[2]) if len(sys.argv) > 2 else 8, 8; say = lambda x: " ".join(f"{y:.2g}" for y in x); begun = time.time()
log = SummaryWriter(f"runs/HalfCheetah-v4__acts_worth_life{life}__1__{int(time.time())}"); kept = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False); BOX = torch.load(LEAK + f"box_varied_{life}.pt", weights_only=False); o = torch.load(LEAK + f"local_varied_{life}_10000.pt", weights_only=False)
rows = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double(); pick = torch.arange(4000).view(40, 100)[:, ::4].flatten(); at, WHICH = o["at"][pick], [0, 4, 5, 6, 7, 8]; N, P = len(pick), len(WHICH); acts = BOX["acts"][pick][:, WHICH]; place = rows[at][:, :17]; ep = at // 1000
r = rows[:8000]; change = r[:, 23:40] - r[:, :17]; my, sy, mx, sx = change.mean(0), change.std(0), r[:, :23].mean(0), r[:, :23].std(0); landing = lambda q: place[:, None] + my + sy * q[pick][:, WHICH]
source = open(FOLDER + "keep_lives_varied.py").read(); env = dict(np=np, torch=torch, math=math, pay=np.eye(18, dtype=np.float32)[0], logit=math.atanh((math.log(.1) + 5) / 2.5 - 1)); exec(source[source.index("def spread"):source.index("means, pays =")], env); rule = kept["rules"][10][life]; acting = env["spread"](rule)

# --- truth
body = gym.make("HalfCheetah-v4").unwrapped; body.reset(seed=0); model = body.model; import copy; energy = copy.deepcopy(model); energy.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY; PART = max(160 // DRAWS, 1); POOL = P * DRAWS * PART; data, scratch = [mujoco.MjData(model) for _ in range(POOL)], [mujoco.MjData(energy) for _ in range(POOL)]; want = np.eye(18, dtype=np.float32)[0].copy()
def follow(places, first, noise):
    """(lives, H) pay of the first act, then the rule"""
    m = len(places); pays = np.zeros((m, H)); act = first.astype(np.float32)[:, None].copy(); ends = np.zeros((2, m, 17))
    for i in range(m): mujoco.mj_resetData(model, data[i]); data[i].qpos[1:], data[i].qvel[:] = places[i, :8], places[i, 8:]
    for part in (0, 1):
        lives = (Life * m)()
        for i, l in enumerate(lives):
            l.model, l.data, l.energy_model, l.scratch, l.wants = model._address, data[i]._address, energy._address, scratch[i]._address, want.ctypes.data; l.first, l.final = ends[0, i].ctypes.data, ends[1, i].ctypes.data; l.steps, l.frame_skip = (1, H - 1)[part], body.frame_skip; l.obs, l.positions, l.act, l.want, l.zs, l.hidden = 17, 0, 6, 18, 256, 256
            if part: l.policy, l.noise, l.rewards = acting.ctypes.data, noise[i].ctypes.data, pays[i, 1:].ctypes.data
            else: l.actions, l.rewards = act[i].ctypes.data, pays[i].ctypes.data
        _library().cleanrl_live(lives, m, THREADS)
        if not part: landed = ends[1].copy()
    return pays, landed
dice = np.random.default_rng(77); pay = np.zeros((N, P, DRAWS, H)); landed = np.zeros((N, P, 17))
for a in range(0, N, PART):
    b = min(PART, N - a); noise = np.broadcast_to(dice.standard_normal((b, 1, DRAWS, H - 1, 6), dtype=np.float32), (b, P, DRAWS, H - 1, 6)).reshape(-1, H - 1, 6).copy(); wide = lambda q: np.broadcast_to(q, (b, P, DRAWS, q.shape[-1])).reshape(-1, q.shape[-1]).copy()
    got, end = follow(wide(place[a : a + b].numpy()[:, None, None]), wide(acts[a : a + b].numpy()[:, :, None]), noise); pay[a : a + b], landed[a : a + b] = got.reshape(b, P, DRAWS, H), end.reshape(b, P, DRAWS, 17)[:, :, 0]
    if a // PART % 5 == 0: log.add_scalar("progress/places_followed", a, a)
true_land = landing(BOX["true"]); print(f"== life {life}: {N} places, {P - 1} other acts each, {DRAWS} draws of {H} turns; landing off moves_box.py's by {np.abs(landed - true_land.numpy()).max():.0e}, pay of the lived act off the row's by {np.abs(pay[:, 0, 0, 0] - rows[at, 57].numpy()).max():.0e}; {time.time() - begun:.0f} s", flush=True)

# --- the critic
shapes = layouts(17, 6, 18, 256, 256); nets = {q: views(kept["nets"][q].to(dev), shapes[kind][0], members) for q, kind, members in (("fixed_encoder", "encoder", 2), ("critic", "critic", 4))}
def Q(s, a):
    out = []
    with torch.no_grad():
        for x, y in zip(s.float().to(dev).split(8000), a.float().to(dev).split(8000)): x, y = x[None].expand(2, -1, -1), y[None].expand(2, -1, -1); w = torch.zeros(*x.shape[:2], 18, device=dev); w[..., 0] = 1; e = nets["fixed_encoder"]; z = zs_net(e, x); out.append(critic_net(nets["critic"], x, y, zsa_net(e, z, y), z, w)[life, :, :, 0].mean(0))
    return torch.cat(out).double().cpu()
mean_act = lambda s: env["mean_act"](rule, s.float()).double(); V = lambda s: Q(s.flatten(0, 1), mean_act(s.flatten(0, 1))).view(s.shape[:2]); q = Q(place[:, None].expand(N, P, 17).flatten(0, 1), acts.flatten(0, 1)).view(N, P)

# --- the pay forecast: mean speed over the turn by the same exact Matern
code = open(FOLDER + "moves_matern.py").read(); env2 = dict(torch=torch, math=math, dev=dev, dd=dd, NEAR=128); exec(code[code.index("class Matern"):code.index("def solve")], env2); Matern, gap2, climb = env2["Matern"], env2["gap2"], env2["climb"]
speed = rows[:n, 57] + .1 * rows[:n, 17:23].square().sum(1); ms, ss = speed[:8000].mean(), speed[:8000].std(); x, t = ((rows[:n, :23] - mx) / sx).to(dev), ((speed - ms) / ss).to(dev); best = None; floor = 1e-10
for v in (1.5, 2.5):
    w = climb(lambda w: x / w[:23].exp(), o["laws"][8]["lengths"].to(dev).log(), t, n // 2, n, v, 150, False)[0]
    with torch.no_grad():
        X = x / w.exp(); K = Matern.apply(gap2(X, X), v); K.diagonal().add_(floor); C = torch.linalg.cholesky(K); del K; out = torch.linalg.solve_triangular(C, t[:, None], upper=False); e, s = out[n // 2 :, 0], C.diagonal()[n // 2 :].square(); loss = .5 * (e.square().mean().log() + s.log().mean()).item()
        if best is None or loss < best[0]: best = (loss, v, w, torch.linalg.solve_triangular(C.T, out, upper=True)[:, 0])
        del C
_, v, w, alpha = best; z = ((torch.cat([place[:, None].expand(N, P, 17), acts], 2) - mx) / sx).flatten(0, 1).to(dev)
with torch.no_grad(): told = torch.cat([Matern.apply(gap2(b / w.exp(), x / w.exp()), v) @ alpha for b in z.split(1000)]).cpu().view(N, P) * ss + ms
cost = .1 * acts.square().sum(2); first = torch.tensor(pay[:, :, 0, 0]); print(f"   mean speed forecast (index {v:g}): squared error / spread^2 on these turns, act taken {((told - cost - first)[:, 0].square().mean() / first[:, 0].var()):.3f}, uniform acts {((told - cost - first)[:, 2:].square().mean() / first[:, 2:].var()):.3f}; {time.time() - begun:.0f} s", flush=True)

# --- the routes
routes = {"A  critic": q, "B  belief": told - cost + G * V(landing(BOX["mean"])), "B  true landing": told - cost + G * V(true_land), "B  true landing, true pay": first + G * V(true_land), "pay forecast alone": told - cost, "true pay alone": first}
gone = lambda h: torch.tensor((pay[..., :h] * G ** np.arange(h)).sum(-1)); full = gone(H); level = full[:, 0].mean(1); print(f"   worth of the act taken: true {level.mean():.1f}, spread {level.std():.1f}; critic says {q[:, 0].mean():.1f}, spread {q[:, 0].std():.1f}, correlation {torch.corrcoef(torch.stack([level, q[:, 0]]))[0, 1]:.2f}")
def ratio(p, r, who):
    p, r, who = [k.reshape(-1) for k in (p, r, who)]; c = p.sum() / r.sum(); u = torch.stack([(p - c * r)[who == i].sum() for i in who.unique()]) / r.sum(); return c.item(), (u.square().sum() * len(u) / max(len(u) - 1, 1)).sqrt().item()
pm = lambda p: f"{p[0]:.2f} +- {p[1]:.2g}"; GROUPS = {"uniform on the box": slice(2, 6), "a step of 1": slice(1, 2)}; found = {}
def table(h, title, side, group, s, save=False):
    W = gone(h); D = W[:, s] - W[:, :1]; h1, h2, both = D[..., ::2].mean(-1)[side], D[..., 1::2].mean(-1)[side], D.mean(-1)[side]; who = ep[side][:, None].expand_as(h1); top = ((h1 > 0) * h2 + (h2 > 0) * h1) / 2; print(f"   {group}, {title}: true difference, root mean square {(h1 * h2).mean().clamp(min=0).sqrt():.2f} (share of a half's square that is noise {(1 - (h1 * h2).mean() / ((h1 ** 2 + h2 ** 2) / 2).mean()):.2f}); a' better in {(both > 0).double().mean():.2f}; truth would gain {top.mean():.2f} a choice")
    same = torch.stack([both[who[:, 0] != i].mean() for i in who[:, 0]])[:, None].expand_as(both); centre = both.mean(); print(f"      the truth's gain lies between {top.mean():.2f} (chosen on half the draws, read on the other) and {both.clamp(min=0).mean():.2f} (chosen and read on all)")
    for name, est in [*routes.items(), ("same number everywhere", None)]:
        d = same if est is None else (est[:, s] - est[:, :1])[side]; apart = (d - d.mean() - h1 + centre) * (d - d.mean() - h2 + centre); err = (d - h1) * (d - h2); a = ratio(err, h1 * h2, who); right = ((d > 0) == (both > 0)).double(); gain = ratio((d > 0) * both, top, who); c = (d * both).sum() / d.square().sum(); fit = 1 - (c * (d * both).sum() / (h1 * h2).sum()).item()
        word = "KNOWS SOMETHING" if a[0] + 2 * a[1] < 1 else "no better than 'no difference'" if a[0] >= 1 else "undecided"; print(f"      {name:<26} error^2 / true^2 {pm(a)} | sign right {pm(ratio(right, torch.ones_like(right), who))} | gains {pm(gain)} of the truth's | if its size were put right {fit:.2f} (x {c:.2f}) | means taken out {pm(ratio(apart, (h1 - centre) * (h2 - centre), who))}, correlation {torch.corrcoef(torch.stack([d.flatten(), both.flatten()]))[0, 1]:.2f} | picks a' in {(d > 0).double().mean():.2f}, gains {((d > 0) * both).mean():.2f} a choice" + (f" -> {word}" if save else ""))
        if save: found[name] = (err, who, h1 * h2); tag = name.replace(" ", "_").replace(",", ""); [log.add_scalar(f"{key}/{tag}", val, life) for key, val in (("error_over_true", a[0]), ("sign_right", ratio(right, torch.ones_like(right), who)[0]), ("share_of_true_gain", gain[0]))]
everywhere = torch.ones(N, dtype=torch.bool)
for group, s in GROUPS.items(): table(H, f"{H} turns", everywhere, group, s, group.startswith("uniform"))
for name in ("B  belief", "B  true landing"): err, who, true2 = found[name]; print(f"   uniform acts, error^2 of {name} less A's, over true^2: {pm(ratio(err - found['A  critic'][0], true2, who))}")
table(H // 2, f"{H // 2} turns", everywhere, "uniform on the box", GROUPS["uniform on the box"]); table(H, f"{H} turns, first five episodes", ep < ep.min() + 5, "uniform on the box", GROUPS["uniform on the box"])
print(f"   value of places at landings, against what the rule then earned (undiscounted by one turn), correlation of differences a' less a: true landing {torch.corrcoef(torch.stack([((V(true_land) - V(true_land)[:, :1])[:, 2:]).flatten(), ((full.mean(-1) - first) / G - ((full.mean(-1) - first) / G)[:, :1])[:, 2:].flatten()]))[0, 1]:.2f}; {time.time() - begun:.0f} s")
torch.save(dict(routes=routes, pay=torch.tensor(pay).float(), at=at, acts=acts), LEAK + f"acts_worth_{life}_{DRAWS}.pt"); log.close()
