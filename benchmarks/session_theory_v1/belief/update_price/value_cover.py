# Does a learnt value fail to tell far acts apart because its TARGETS are bad, or because 10,000 lived places don't COVER where other acts lead? A probe: true targets from value_targets.py, never part of a method.
# A value of places is fitted to 10,000 pairs (landing, true worth of it) and scored on acts_worth.py's held-out pairs, uniform acts, as pay forecast + .99 V(landing), a' less a, with the true landing and with the belief's.
# VERDICT, set before running. A fit PASSES on a life if, with the TRUE landing, all pairs kept, the error of the difference over its true square, means taken out, is below 1 by 2 se over episodes, AND the gain a choice is above 0 by 2 se; a ratio that passes with a gain above 0 but within 2 se is 'open'; else it fails.
#   'targets'  : one learner, the same on both lives, passes from the lived landings.  'coverage' : none does, but one, the same on both lives, passes from places other acts reach.  'neither' : both fail.  Anything else (one life only, or open) is reported as undecided, with what is missing.
#   Places other acts reach: 'reached', uniform acts at episodes 10 to 49, each test place judged by a fit that saw no row of its episode (three folds, 10,000 rows or so each). 'other' (uniform acts at the lived rows' places) splits that, as description: other - lived is what other acts buy, reached - other what other places buy.
# Two learners. net: the TD7 critic's own shape with its encoder (twins, act = the rule's mean act, want = pay), from fresh weights, squared error, Adam 3e-4, 256 a step; length of training read off a fifth of the training episodes, then fitted afresh on all of them. kernel: exact Matern, 17 lengths, index of {.5, 1.5, 2.5}, amplitude and noise by exact evidence on 4,000 of the training rows, then solved on all.
# A branch FALLS if at least half its 24 draws end going backward (mean speed over turns 150 to 200 below 0). Figures without pairs where either branch falls, and how a fit ranks falls, are description; the verdict stays on all pairs.
#   value_cover.py LIFE | read
import sys, math, time, numpy as np, torch
LEAK = "/var/tmp/oab/leak/"
if sys.argv[1] == "read":
    P = [torch.load(LEAK + f"value_cover_{l}.pt", weights_only=False)["passes"] for l in (0, 1)]; both = lambda s: [k for k in ("net", "kernel") if all(p[s, k] == "passes" for p in P)]; some = lambda s: [(l, k, P[l][s, k]) for l in (0, 1) for k in ("net", "kernel") if P[l][s, k] != "fails"]
    print("VERDICT:", f"targets ({both('lived')})" if both("lived") else f"undecided: from lived landings {some('lived')}" if some("lived") else f"coverage ({both('reached')})" if both("reached") else f"undecided: from reached places {some('reached')}" if some("reached") else "neither"); sys.exit()
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime()
from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; life = int(sys.argv[1]); dd, dev, G = torch.double, "cuda", .99; begun = time.time(); T = torch.load(LEAK + f"value_targets_{life}.pt", weights_only=False); W = torch.load(LEAK + f"acts_worth_{life}_24.pt", weights_only=False); BOX = torch.load(LEAK + f"box_varied_{life}.pt", weights_only=False); kept = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False)
log = SummaryWriter(f"runs/HalfCheetah-v4__value_cover_life{life}__1__{int(time.time())}"); rows = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double(); r = rows[:8000]; change = r[:, 23:40] - r[:, :17]; my, sy = change.mean(0), change.std(0)
pick = torch.arange(4000).view(40, 100)[:, ::4].flatten(); at, ep = W["at"], W["at"] // 1000; place = rows[at][:, :17]; land = {k: place[:, None] + my + sy * BOX[q][pick][:, [0, 4, 5, 6, 7, 8]] for k, q in (("true", "true"), ("belief's", "mean"))}; N, P = 1000, 6
source = open(FOLDER + "keep_lives_varied.py").read(); env = dict(np=np, torch=torch, math=math, pay=np.eye(18, dtype=np.float32)[0], logit=math.atanh((math.log(.1) + 5) / 2.5 - 1)); exec(source[source.index("def spread"):source.index("means, pays =")], env); rule = kept["rules"][10][life]; mean_act = lambda s: env["mean_act"](rule, s.float())
code = open(FOLDER + "moves_matern.py").read(); env2 = dict(torch=torch, math=math, dev=dev, dd=dd, NEAR=128); exec(code[code.index("class Matern"):code.index("def solve")], env2); Matern, gap2 = env2["Matern"], env2["gap2"]

# --- the two learners: (places, worths, episodes, name) -> a function of places
TABLES = {k: v for k, v in layouts(17, 6, 18, 256, 256).items() if k in ("encoder", "critic")}
def fresh(seed):
    g = torch.Generator(dev).manual_seed(seed); out = {}
    for kind, members in (("encoder", 1), ("critic", 2)):
        table, size = TABLES[kind]; flat = torch.empty(members * size, device=dev); fan = lambda n: 2 * 256 + 18 + 256 if n.startswith("q1.") or n.startswith("q1_both") else table[n.split(".")[0] + ".weight"][1][0]
        for name, w in zip(table, views(flat, table, members)): w.uniform_(-fan(name) ** -.5, fan(name) ** -.5, generator=g)
        out[kind] = flat.requires_grad_()
    return out
def twins(p, s, a):
    e, c = views(p["encoder"], TABLES["encoder"][0], 1), views(p["critic"], TABLES["critic"][0], 2); w = torch.zeros(1, len(s), 18, device=dev); w[..., 0] = 1; s, a = s[None], a[None]; z = zs_net(e, s); return critic_net(c, s, a, zsa_net(e, z, a), z, w)[0, :, :, 0]
def net(s, y, who, name, most=10000, every=250):
    m, d = y.mean(), y.std(); S, A, Y = s.float().to(dev), mean_act(s).to(dev), ((y - m) / d).float().to(dev); eps = who.unique(); held = eps[torch.randperm(len(eps), generator=torch.Generator().manual_seed(1))[: round(len(eps) / 5)]]; out = torch.isin(who, held).to(dev)
    def train(keep, steps, seed, watch=None):
        p = fresh(seed); opt = torch.optim.Adam(list(p.values()), lr=3e-4, fused=True); g = torch.Generator(dev).manual_seed(seed); i = keep.nonzero()[:, 0]; seen = []
        for t in range(steps):
            b = i[torch.randint(len(i), (256,), device=dev, generator=g)]; opt.zero_grad(); (twins(p, S[b], A[b]) - Y[b]).square().sum(0).mean().backward(); opt.step()
            if watch is not None and (t + 1) % every == 0:
                with torch.no_grad(): seen.append(((twins(p, S[watch], A[watch]).mean(0) - Y[watch]).square().mean() / Y[watch].var()).item()); log.add_scalar(f"held_out_error/{name}", seen[-1], t + 1)
        return p, seen
    seen = train(~out, most, 1, out)[1]; best = (int(np.argmin(seen)) + 1) * every; p = train(torch.ones_like(out), best, 2)[0]; print(f"   net on {name}: {len(y)} rows, {best} steps, error / spread^2 on a fifth of its own episodes {min(seen):.3f} (at the end {seen[-1]:.3f}); {time.time() - begun:.0f} s", flush=True)
    def V(q):
        with torch.no_grad(): return twins(p, q.float().to(dev), mean_act(q).to(dev)).mean(0).double().cpu() * d + m
    return V
def kernel(s, y, who, name):
    m, d, ms, ss = y.mean(), y.std(), s.mean(0), s.std(0); x, t = ((s - ms) / ss).to(dev), ((y - m) / d).to(dev); i = torch.randperm(len(y), generator=torch.Generator().manual_seed(1))[:4000].to(dev); eye = torch.eye(len(i), device=dev, dtype=dd); best = None
    for v in (.5, 1.5, 2.5):
        w = torch.cat([torch.full((17,), 1.5), torch.tensor([0., -3.])]).to(dev, dd).requires_grad_(); opt = torch.optim.Adam([w], lr=.1, betas=(.9, .99))
        for step in range(100):
            opt.param_groups[0]["lr"] = .1 * min(1, 2 * (1 - step / 100)); X = x[i] / w[:17].exp(); L = torch.linalg.cholesky(w[17].exp() * Matern.apply(gap2(X, X), v) + w[18].exp() * eye); loss = (.5 * torch.linalg.solve_triangular(L, t[i, None], upper=False).square().sum() + L.diagonal().log().sum()) / len(i); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): w[:17].clamp_(-3, 7); w[17:].clamp_(-14, 8)
        if best is None or loss.item() < best[0]: best = (loss.item(), v, w.detach())
    e, v, w = best; X = x / w[:17].exp(); K = w[17].exp() * Matern.apply(gap2(X, X), v); K.diagonal().add_(w[18].exp()); alpha = torch.cholesky_solve(t[:, None], torch.linalg.cholesky(K))[:, 0]; del K
    print(f"   kernel on {name}: index {v:g}, amplitude {w[17].exp():.2g}, noise {w[18].exp():.3f} of the spread^2, evidence {-e:.3f} a row, lengths {' '.join(f'{k:.2g}' for k in w[:17].exp().tolist())}; {time.time() - begun:.0f} s", flush=True)
    def V(q): return torch.cat([w[17].exp() * Matern.apply(gap2(b / w[:17].exp(), X), v) @ alpha for b in ((q - ms) / ss).to(dev).split(1000)]).cpu() * d + m
    return V

# --- fit and read
forecast = W["routes"]["pay forecast alone"]; values = {}; said = {}
for size in ("lived", "other", "reached"):
    t = T[size]; s, y, who = t["landing"], t["worth"].mean(1), t["at"] // 1000
    for learner, fit in (("net", net), ("kernel", kernel)):
        if size != "reached": V = fit(s, y, who, size); got = {k: V(q.flatten(0, 1)).view(N, P) for k, q in land.items()}
        else:
            got = {k: torch.zeros(N, P, dtype=dd) for k in land}
            for f in range(3):
                train, test = who % 3 != f, ep % 3 == f; assert not set(who[train].tolist()) & set(ep[test].tolist()); V = fit(s[train], y[train], who[train], f"reached, fold {f}")
                for k, q in land.items(): got[k][test] = V(q[test].flatten(0, 1)).view(-1, P)
        for k in land: values[size, learner, k] = got[k]
for k, q in (("true", "B  true landing"), ("belief's", "B  belief")): values["life's own critic", "", k] = (W["routes"][q] - forecast) / G
pay = W["pay"].double(); full = (pay * G ** torch.arange(200)).sum(-1); tail = (pay[..., 1:] * G ** torch.arange(199)).sum(-1).mean(-1); fell = (pay[..., 150:].mean(-1) < 0).double().mean(-1) >= .5
D = full[:, 2:] - full[:, :1]; h1, h2, true = D[..., ::2].mean(-1), D[..., 1::2].mean(-1), D.mean(-1); who = ep[:, None].expand_as(h1); stay = ~(fell[:, 2:] | fell[:, :1])
def ratio(p, r, w): c = p.sum() / r.sum(); u = torch.stack([(p - c * r)[w == i].sum() for i in w.unique()]) / r.sum(); return c.item(), (u.square().sum() * len(u) / (len(u) - 1)).sqrt().item()
pm = lambda p: f"{p[0]:.3f} +- {p[1]:.2g}"; passes = {}; everywhere = torch.ones_like(stay)
print(f"== life {life}: branches that fall, act taken {fell[:, 0].double().mean():.3f}, uniform acts {fell[:, 2:].double().mean():.3f}; pairs with no fall {stay.double().mean():.2f}")
for title, m in (("ALL PAIRS", everywhere), ("NO FALL IN EITHER", stay)):
    a, b, c, w = h1[m], h2[m], true[m], who[m]; top = ((a > 0) * b + (b > 0) * a) / 2; one = torch.ones_like(a); mid = c.mean(); base = (a - mid) * (b - mid)
    print(f"{title}: {m.sum()} pairs, true difference mean {mid:.2f}, root mean square {(a * b).mean().clamp(min=0).sqrt():.2f}, a' better in {(c > 0).double().mean():.2f}, the truth would gain {top.mean():.2f} to {c.clamp(min=0).mean():.2f} a choice")
    lines = [(k, (forecast + G * v)[:, 2:] - (forecast + G * v)[:, :1]) for k, v in values.items()] + [(("same number everywhere", "", ""), torch.stack([c[w != i].mean() if (w != i).any() else mid for i in ep])[:, None].expand_as(h1))]
    for key, d in lines:
        d = d[m]; plain = ratio((d - a) * (d - b), a * b, w); apart = ratio((d - d.mean() - a + mid) * (d - d.mean() - b + mid), base, w); right = ratio(((d > 0) == (c > 0)).double(), one, w); gain = ratio((d > 0) * c, one, w); word = ""
        if title == "ALL PAIRS" and key[2] == "true" and key[1]: ok = apart[0] + 2 * apart[1] < 1; word = "passes" if ok and gain[0] > 2 * gain[1] else "open" if ok and gain[0] > 0 else "fails"; passes[key[:2]] = word; tag = "_".join(key[:2]); log.add_scalar(f"error_over_true_means_out/{tag}", apart[0], life); log.add_scalar(f"gain_a_choice/{tag}", gain[0], life); word = " -> " + word
        print(f"   {' '.join(key[:2]):<24}{key[2] + ' landing' if key[2] else '':<18} error/true {pm(plain)} | means out {pm(apart)} | corr {torch.corrcoef(torch.stack([d, c]))[0, 1]:.2f} | sign {pm(right)} | picks a' {(d > 0).double().mean():.2f} | gain a choice {gain[0]:.2f} +- {gain[1]:.2g}{word}")
print("VALUE ITSELF at the tested true landings: error over spread^2, act taken | uniform acts; chance a fallen branch is ranked below an unfallen one, any two branches | taken against uniform at one place, just one of them fallen")
apart = fell[:, 2:] != fell[:, :1]
for (size, learner, k), v in values.items():
    e = [((v - tail)[:, s].square().mean() / tail[:, s].var()).item() for s in (slice(0, 1), slice(2, 6))]; x, y = v[fell], v[~fell]; auc = ((x[:, None] < y[None]).double().mean() + .5 * (x[:, None] == y[None]).double().mean()).item(); near = (((v[:, 2:] < v[:, :1]) == fell[:, 2:])[apart]).double()
    print(f"   {size + ' ' + learner:<24}{k + ' landing':<18} {e[0]:.3f} | {e[1]:.3f} | {auc:.3f} | {near.mean():.3f} +- {ratio(near, torch.ones_like(near), who[apart])[1]:.2g} of {len(near)}")
print("this life:", ", ".join(f"{' '.join(k)} {v}" for k, v in passes.items()), f"; {time.time() - begun:.0f} s"); torch.save(dict(passes=passes, values=values, fell=fell), LEAK + f"value_cover_{life}.pt"); log.close()
