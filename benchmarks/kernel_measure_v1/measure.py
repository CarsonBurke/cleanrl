"""Tangent-kernel measurements on frozen policies. Ordinary forward episodes only; no simulator state is restored."""
import argparse, functools, glob, json, pathlib, time
import numpy as np, torch, torch.nn.functional as F
from torch.distributions import Beta
from torch.func import functional_call, jvp, vjp
from cleanrl import ppo_continuous_action_lifetime_q_v1 as m
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
p = argparse.ArgumentParser(); p.add_argument("--policy"); p.add_argument("--step", type=float, default=0); p.add_argument("--eps", type=int, default=8)
p.add_argument("--actual", type=int, default=12); p.add_argument("--ng", type=int, default=12); o = p.parse_args()
configure_runtime(); torch.manual_seed(1); t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:4.0f}s]", *a, flush=True); dev = "cuda"
N, E, H = 64, o.eps, 1000; T = (E + 1) * H; kda = "lifetime" in o.policy; rng = np.random.default_rng(11)
env = make_mujoco_vector_env("HalfCheetah-v4", N, num_threads=4); sp = env.single_action_space; sampler = make_beta_sampler(N, 6, sp.low, sp.high)
obs, _ = env.reset(seed=31_337); R = np.zeros((T, N), np.float32); A_ = np.zeros((T, N, 6), np.float32); O_ = np.zeros((T, N, 17), np.float32)
# ---- policies and acting
if kda:
    m.kda_sequence = functools.partial(m.kda_sequence, chunk=8); W = 200
    ck = torch.load(sorted(glob.glob(f"runs/*__{o.policy.split(':')[0]}__1__*/{o.policy.split(':')[1]}.pt"))[-1], map_location="cpu", weights_only=False); args = m.Args(**ck["args"]); D = 25
    net = m.Agent(D, 6, args.width, args.layers, args.heads, args.head_dim).to(dev); net.load_state_dict(ck["agent"]); net.requires_grad_(False)
    params = {k: v.detach().clone() for k, v in net.named_parameters()}; live = [t.to(dev).repeat(N // 16, *[1] * (t.dim() - 1)) for t in ck["state"]]
    mean, sd = (np.tile(z, (N // 16, 1)) for z in (ck["obs_mean"], np.sqrt(ck["obs_variance"] + ck["obs_epsilon"]))); gamma, lam, lr, epochs, clip = args.gamma, args.actor_lambda, args.learning_rate, args.update_epochs, (.2, .2)
    graph = m.make_step_graph(net, live, T, D, True); X = np.empty((T, N, D), np.float32); snaps = [torch.empty(T // W, *t.shape, device=dev) for t in live]; graph.reset()
    norm = lambda z: np.clip((z - mean) / sd, -10, 10).astype(np.float32); x = m.encode_input(np.zeros((N, D), np.float32), norm(obs), np.full((N, 6), .5), np.zeros(N), np.ones(N))
    for t in range(T):
        if t % W == 0:
            for b, s in zip(snaps, live): b[t // W].copy_(s)
        X[t] = x; O_[t] = obs; nat, act = sampler(graph.step(x), rng); A_[t] = nat; obs, r, te, tr, _ = env.step(act); R[t] = r; m.encode_input(x, norm(obs), nat, r, np.logical_or(te, tr))
    V = (graph.outputs["value"].float() * net.value_scale + net.value_mean).clone(); where = ck["global_step"]; del graph
    st = [s.unflatten(0, (E + 1, H // W))[1:].permute(0, 2, 1, *range(3, s.dim() + 1)).flatten(0, 1) for s in snaps]   # (ep, window, ...)
    XE = torch.as_tensor(X, device=dev)[H:].unflatten(0, (E, H)).permute(0, 2, 1, 3).flatten(0, 1)                       # (ep, 1000, D)
    def out(pr, i, st=st):
        s = [z[i].flatten(0, 1) for z in st]; lo, v, _ = functional_call(net, pr, (XE[i].unflatten(1, (-1, W)).flatten(0, 1), ((s[0], s[1]), (s[2], s[3])), True))
        return lo.unflatten(0, (len(i), -1)).flatten(1, 2), v.unflatten(0, (len(i), -1)).flatten(1, 2)
else:
    a = torch.load(sorted(glob.glob(f"runs/*prior_gate_log_v1_{o.policy}__1__*"))[-1] + "/actors.pt", map_location="cpu", weights_only=False); c = min(a["checkpoints"], key=lambda c: abs(c["step"] - o.step)); where = c["step"]
    params = {k: v.to(dev) for k, v in c["actor"].items()}; mean, sd = (np.tile(z, (N // 16, 1)) for z in (c["mean"], np.sqrt(c["variance"] + 1e-8))); g_ = a["args"]
    gamma, lam, epochs, clip = g_["gamma"], g_["gae_lambda"], g_["update_epochs"], (g_["clip_coef"], g_["clip_coef_upper"]); lr = g_["learning_rate"] * (1 - where / 8e6)
    norm = lambda z: np.clip((z - mean) / sd, -10, 10).astype(np.float32)
    def base(q, x):
        stage = lambda x, n: F.normalize(situ_glu(x @ q[f"{n}.0.gate.weight"].T, x @ q[f"{n}.0.up.weight"].T) @ q[f"{n}.0.down.weight"].T, dim=-1)
        h = stage(x, "first"); return q["readout_gain"] * (8 * F.normalize(h + stage(8 * h, "second"), dim=-1) @ q["head.0.weight"].T + q["head.0.bias"])
    X = np.empty((T, N, 17), np.float32)
    for t in range(T):
        X[t] = norm(obs); O_[t] = obs
        with torch.no_grad(): lo = base(params, torch.as_tensor(X[t], device=dev)).cpu().numpy()
        nat, act = sampler(lo, rng); A_[t] = nat; obs, R[t], *_ = env.step(act)
    XE = torch.as_tensor(X, device=dev)[H:].unflatten(0, (E, H)).permute(0, 2, 1, 3).flatten(0, 1); out = lambda pr, i: (base(pr, XE[i]), None)
    # critic fitted to lambda-returns of these streams (the trainer's critic was not saved)
    xs = torch.as_tensor(X, device=dev); rs = torch.as_tensor(R, device=dev); V = torch.zeros(T, N, device=dev); vm = rs.mean() / (1 - gamma)
    q = torch.nn.Sequential(torch.nn.Linear(17, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 1)).to(dev); opt = torch.optim.Adam(q.parameters(), 1e-3, fused=True); scale = None
    for k in range(8):
        tgt = torch.empty_like(V); acc = V[-1] + (vm if k == 0 else 0)
        for t in reversed(range(T)):
            nv = V[t + 1] if t + 1 < T else V[-1]
            acc = rs[t] + gamma * ((1 - .97) * (nv if k else vm) + .97 * acc); tgt[t] = acc
        scale = scale or tgt.std().item()
        for _ in range(250):
            i = torch.randint(T, (4096,), device=dev), torch.randint(N, (4096,), device=dev); l = (q(xs[i])[:, 0] - (tgt[i] - vm) / scale).square().mean(); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): V = q(xs)[..., 0] * scale + vm
env.close(); M = E * N; Rt = torch.as_tensor(R, device=dev)
# ---- advantages, returns, features (episodes 1..E; episode 0 is burn-in)
adv = torch.zeros(T, N, device=dev); acc = torch.zeros(N, device=dev)
for t in reversed(range(T)):
    nv = V[t + 1] if t + 1 < T else V[-1]; acc = Rt[t] + gamma * nv - V[t] + gamma * lam * acc; adv[t] = acc
ep = lambda z: z[H:].unflatten(0, (E, H)).transpose(1, 2).flatten(0, 1); adv, act = ep(adv), torch.as_tensor(A_, device=dev)[H:].unflatten(0, (E, H)).permute(0, 2, 1, 3).flatten(0, 1)
ret = ep(Rt).sum(1).double(); raw = torch.as_tensor(O_, device=dev)[H:].unflatten(0, (E, H)).permute(0, 2, 1, 3).flatten(0, 1); inv = (raw[:, 200:, 1].cos() < 0).float().mean(1)
ft = raw.clone(); ft[..., 1] = raw[..., 1].cos(); ft = torch.cat((ft.mean(1), ft.std(1), act.mean(1), act.std(1)), 1); ft = (ft - ft.mean(0)) / (ft.std(0) + 1e-6); dist = torch.cdist(ft, ft)
adv = (adv - adv.mean()) / adv.std(); batch = torch.arange(M, device=dev).view(E, N).view(E, N // 16, 16).flatten(0, 1); B = len(batch); inb = torch.zeros(B, M, dtype=torch.bool, device=dev); inb.scatter_(1, batch, True)
say(f"{o.policy} @ {where}: {M} rollouts, return mean {ret.mean():.0f} p10/50/90 {np.percentile(ret.cpu(), [10,50,90]).round()}, inverted {(inv>.8).float().mean():.2f} upright {(inv<.2).float().mean():.2f}; {B} batches")
res = dict(policy=o.policy, step=int(where), ret=ret.tolist(), inv=inv.tolist())
def logp(lo, i): a, b = (1 + F.softplus(lo)).chunk(2, -1); return Beta(a, b, validate_args=False).log_prob(act[i]).sum(-1)
with torch.no_grad():
    lp0, sur, lo0 = [], [], []
    for i in torch.arange(M, device=dev).split(64): lo = out(params, i)[0]; lo0.append(lo); a, b = (1 + F.softplus(lo)).chunk(2, -1); d = Beta(a, b); lp0.append(d.log_prob(act[i]).sum(-1)); sur.append((lp0[-1] + d.entropy().sum(-1)).sum(1))
    lp0, sur, lo0 = torch.cat(lp0), torch.cat(sur).double(), torch.cat(lo0)
names = [k for k in params if not (kda and k.startswith("critic"))]; flat = lambda g: torch.cat([x.reshape(-1) for x in g]); P = sum(params[k].numel() for k in names)
def grads(i, weight, **kw):   # gradient of sum_t weight_t log pi_t for ONE rollout
    pr = {k: v.clone().requires_grad_(k in names) for k, v in params.items()}; l = (logp(out(pr, i, **kw)[0], i) * weight).sum(); return flat(torch.autograd.grad(l, [pr[k] for k in names]))
def table(**kw): return torch.stack([grads(torch.tensor([j], device=dev), 1.0, **kw) for j in range(M)])
G = table(); U = torch.stack([grads(torch.tensor([j], device=dev), adv[j]) for j in range(M)]); say(f"gradients done, P={P}")
def clean(D, mask):           # residualise each row over held-out rollouts on [1, surprise]; mask True = excluded
    w = (~mask).double(); n = w.sum(1, keepdim=True); c = lambda z: z - (z * w).sum(1, keepdim=True) / n; s, d = c(sur.expand_as(D)), c(D.double()); return d - s * (s * d * w).sum(1, keepdim=True) / (s * s * w).sum(1, keepdim=True)
def corr(a, b, mask):         # per row over held-out
    w = (~mask).double(); c = lambda z: z - (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True); a, b = c(a.double()), c(b.double()); return (a * b * w).sum(1) / ((a * a * w).sum(1) * (b * b * w).sum(1)).sqrt()
good, bad = ret >= ret.quantile(.75), ret <= ret.quantile(.25); Aroll = ret - ret.mean(); z = lambda v: v.expand(B, M)
def boot(f, rows, n=1000):    # two-way bootstrap of a statistic of per-(row, rollout) arrays
    g = torch.Generator(device=dev).manual_seed(0); s = torch.stack([f(torch.randint(rows, (rows,), device=dev, generator=g), torch.randint(M, (M,), device=dev, generator=g)) for _ in range(n)]); return s.nanquantile(.025).item(), s.nanquantile(.975).item()
def summary(D, mask, tag):    # D: change (rows, rollouts); returns fall rate of good, corr with return
    C = clean(D, mask).float(); w = (~mask).float(); neg = (C < 0).float(); Az = Aroll.float()
    fall = lambda r, c: (neg[r][:, c] * w[r][:, c] * good[c].float()).sum() / (w[r][:, c] * good[c].float()).sum()
    def cr(r, c): a, ww = C[r][:, c], w[r][:, c]; q = Az[c]; q = q - (q * ww).sum() / ww.sum(); return (a * q * ww).sum() / ((a * a * ww).sum() * (q * q * ww).sum()).sqrt()
    al = torch.arange(len(D), device=dev), torch.arange(M, device=dev); d = dict(fall_good=fall(*al).item(), fall_ci=boot(fall, len(D)), corr_ret=cr(*al).item(), corr_ci=boot(cr, len(D))); say(f"{tag:34s} P(fall|good) {d['fall_good']:.3f} [{d['fall_ci'][0]:.3f},{d['fall_ci'][1]:.3f}]  corr(change,return) {d['corr_ret']:+.3f} [{d['corr_ci'][0]:+.3f},{d['corr_ci'][1]:+.3f}]"); return d
def persist(D, mask, tag):    # valleys that persist across disjoint updates, good rollouts only
    C = clean(D, mask).masked_fill(mask, float("nan")); h = torch.arange(len(D), device=dev) % 2 == 0; a, b = C[h].nanmean(0), C[~h].nanmean(0); r = torch.corrcoef(torch.stack((a, b)))[0, 1].item(); rg = torch.corrcoef(torch.stack((a[good], b[good])))[0, 1].item()
    mu = C.nanmean(0); n = (~mask).sum(0); se = (torch.where(mask, 0., (C - mu) ** 2).nansum(0) / (n - 1) / n).sqrt(); tt = (mu / se)[good].cpu().numpy(); from scipy import stats as S; pv = np.sort(S.t.cdf(tt, n[good].cpu().numpy() - 1)); k = np.flatnonzero(pv <= .1 * np.arange(1, len(pv) + 1) / len(pv)); d = dict(split_corr=r, split_corr_good=rg, both_neg=((a < 0) & (b < 0))[good].double().mean().item(), fdr_valleys=(int(k[-1]) + 1 if len(k) else 0) / len(pv)); say(f"{tag:34s} split-half corr {r:+.3f} (good only {rg:+.3f}); good falling in both halves {d['both_neg']:.3f}; FDR valleys {d['fdr_valleys']:.3f}"); return d
# ---- first-order updates for every batch, real and shuffled
Ar = (Aroll / Aroll.std()).float(); perm = torch.stack([batch[b][torch.randperm(16, device=dev)] for b in range(B)])
def pg(adv_): return torch.stack([sum(grads(batch[b][k:k+1], adv_[b, k]) for k in range(16)) for b in range(B)])
sums = lambda S: torch.stack([S[batch[b]].sum(0) for b in range(B)]); vhat = (sums(U).square().mean(0) + 1e-16).sqrt()
upd = {"formula: rollout K, rollout A": torch.stack([(Ar[batch[b]][:, None] * G[batch[b]]).sum(0) for b in range(B)]), "per-step GAE gradient": sums(U), "GAE, Adam-scaled": sums(U) / vhat}
upd["shuffled rollout A"] = torch.stack([(Ar[perm[b]][:, None] * G[batch[b]]).sum(0) for b in range(B)]); upd["shuffled GAE"] = pg(adv[perm]); upd["shuffled GAE, Adam-scaled"] = upd["shuffled GAE"] / vhat
lin = {k: v @ G.T for k, v in upd.items()}; say("first-order updates")
res["first_order"] = {k: dict(**summary(v, inb, k), **persist(v, inb, k)) for k, v in lin.items()}
# in-batch: own push against everyone else's
K = G @ G.T; own = K.diag() * Ar; tot = torch.stack([lin["formula: rollout K, rollout A"][b][batch[b]] for b in range(B)]); ow = own[batch]; gb = good[batch] & (Ar[batch] > 0)
res["in_batch"] = dict(good_fall=(tot[gb] < 0).float().mean().item(), others_over_own=((tot - ow).abs()[gb] / ow[gb]).median().item()); say("in-batch good rollouts: ", res["in_batch"])
# ---- kernel structure
Cn = lambda G: (lambda Q: Q @ Q.T)(G / G.norm(dim=1, keepdim=True)); off = ~torch.eye(M, dtype=torch.bool, device=dev)
def structure(G, tag):
    C = Cn(G); qs = dist[off].quantile(torch.tensor([.25, .5, .75], device=dev)) if M < 3000 else None; d = dict(mean=C[off].mean().item(), rms=C[off].square().mean().sqrt().item()); pr = 1 / d["rms"] ** 2
    for n, mk in (("near", (dist <= qs[0]) & off), ("far", (dist > qs[2]) & off)): d[f"rms_{n}"], d[f"mean_{n}"] = C[mk].square().mean().sqrt().item(), C[mk].mean().item()
    up, iv = inv < .2, inv > .8; pair = lambda a, b: a[:, None] & b[None] & off
    if iv.sum() >= 8:
        for n, mk in (("up_up", pair(up, up)), ("inv_inv", pair(iv, iv)), ("up_inv", pair(up, iv))): d[f"rms_{n}"], d[f"mean_{n}"] = C[mk].square().mean().sqrt().item(), C[mk].mean().item()
        g = torch.Generator(device=dev).manual_seed(0); s = []
        for _ in range(500):
            i = torch.randint(M, (M,), device=dev, generator=g); c, u, v = C[i][:, i], up[i], iv[i]; ne = i[:, None] != i[None]; r = lambda a, b: c[a[:, None] & b[None] & ne].square().mean().sqrt(); s.append(torch.stack((r(u, u), r(v, v), r(u, v), r(u, v) / (r(u, u) * r(v, v)).sqrt())))
        s = torch.stack(s); d["gait_ci"] = torch.stack((s.nanquantile(.025, 0), s.nanquantile(.975, 0)), 1).tolist(); d["cross_ratio"] = d["rms_up_inv"] / (d["rms_up_up"] * d["rms_inv_inv"]) ** .5
    d["n_inv"] = int(iv.sum()); say(f"K [{tag}] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items() if k != "gait_ci"), "CI(uu,ii,ui,ratio)", [[round(x, 3) for x in y] for y in d.get("gait_ci", [])], f"eff. rank {pr:.0f}"); return d
res["structure"] = {"own": structure(G, "own context" if kda else "memoryless")}
# ---- who pushes suppressed good rollouts down
near = dist <= dist.masked_fill(~off, 1e9).quantile(.25, dim=1, keepdim=True); sh = []; C0 = clean(lin["formula: rollout K, rollout A"], inb)
KA = (K * Ar[None]).masked_fill(~off, 0); neg = KA.clamp(max=0); sup = good & (torch.where(inb, 0., C0).sum(0) < 0); kinds = dict(near_share=(neg * near).sum(1) / neg.sum(1), lookalike_failed=(neg * (K > 0)).sum(1) / neg.sum(1))
bs = lambda v: (lambda q: (v.mean().item(), q.quantile(.025).item(), q.quantile(.975).item()))(v[torch.randint(len(v), (2000, len(v)), device=dev)].mean(1).float())
res["who"] = {k: bs(v[sup]) for k, v in kinds.items()} | {"n": int(sup.sum()), "near_share_not_suppressed": bs(kinds["near_share"][good & ~sup])}; bw = dist[off].quantile(.1); w = (-(dist / bw) ** 2 / 2).exp()
nb = torch.stack([(w[:, batch[b]] * Ar[batch[b]]).sum(1) / w[:, batch[b]].sum(1) for b in range(B)]); nb = torch.nan_to_num(nb); r = {k: corr(clean(lin[k], inb), nb, inb) for k in ("formula: rollout K, rollout A", "per-step GAE gradient", "GAE, Adam-scaled")}
res["neighbour_corr"] = {k: (v.mean().item(), v.std().item() / B ** .5 * 1.96) for k, v in r.items()}; say("suppressed good:", {k: np.round(v, 3).tolist() for k, v in res["who"].items()}); say("neighbour advantage predicts change:", {k: np.round(v, 3).tolist() for k, v in res["neighbour_corr"].items()})
if kda:   # ---- context swaps, same actions re-scored
    sN = lambda s: s.view(E, N, *s.shape[1:]).roll(17, 1).flatten(0, 1); G2 = {"other stream's context": table(st=[sN(s) for s in st]), "blank context": table(st=[torch.zeros_like(s) for s in st])}; C1 = Cn(G)[off]
    for k, g in G2.items(): res["structure"][k] = structure(g, k); r = torch.corrcoef(torch.stack((C1, Cn(g)[off])))[0, 1].item(); res["structure"][k]["corr_with_own_K"] = r; say(f"   K entries vs own context: corr {r:.3f}")
    del G2
# ---- natural gradient on the batch's own states, damped, CG
def fisher_mv(i, v, damp):
    sub = {k: x for k, x in zip(names, v.split([params[k].numel() for k in names]))}; tan = {k: sub[k].view_as(params[k]) if k in sub else torch.zeros_like(params[k]) for k in params}; f = lambda pr: out(pr, i)[0]
    lo, dl = jvp(f, (params,), (tan,)); (a, b), (da, db) = (1 + F.softplus(lo)).chunk(2, -1), (dl * lo.sigmoid()).chunk(2, -1); tg = lambda x: torch.polygamma(1, x); c = tg(a + b); fa, fb = tg(a) * da - c * (da + db), tg(b) * db - c * (da + db)
    g = vjp(f, params)[1](torch.cat((fa, fb), -1) * lo.sigmoid())[0]; return flat([g[k] for k in names]) / (len(i) * H) + damp * v
def cg(i, g, damp, it):
    x, r = torch.zeros_like(g), g.clone(); q = r.clone(); rs = r @ r
    for _ in range(it): Aq = fisher_mv(i, q, damp); al = rs / (q @ Aq); x += al * q; r -= al * Aq; n = r @ r; q = r + n / rs * q; rs = n
    return x
nb_ = min(o.ng, B); pick = torch.linspace(0, B - 1, nb_, device=dev).round().long(); res["natural"] = {}; ngdir = {}
with torch.no_grad():
    for c in (.1, .01):
        rows = []
        for b in pick: i = batch[b][:8] if kda else batch[b]; g = upd["per-step GAE gradient"][b] / (16 * H); cur = g @ fisher_mv(i, g, 0.) / (g @ g); rows.append(cg(i, g, c * cur, 12 if kda else 25))
        ngdir[c] = torch.stack(rows); say(f"natural directions, damping {c}")
heldadv = lambda D: None
for k, d in [("plain", upd["per-step GAE gradient"][pick]), ("Adam-scaled", upd["GAE, Adam-scaled"][pick]), ("natural .1", ngdir[.1]), ("natural .01", ngdir[.01])]:
    gain = torch.stack([d[j] @ U[~inb[b]].sum(0) for j, b in enumerate(pick)]); q = []
    with torch.no_grad():
        for j, b in enumerate(pick): i = batch[(b + 1) % B][:4]; q.append((d[j] @ fisher_mv(i, d[j], 0.)).sqrt())
    eff = gain / (torch.stack(q) * (M - 16) * H); res["natural"][k] = dict(**summary(d @ G.T, inb[pick], f"[{nb_} batches] {k}"), **persist(d @ G.T, inb[pick], k), heldout_gain_per_sqrtKL=(eff.mean().item(), 1.96 * eff.std().item() / nb_ ** .5)); say(f"   held-out policy improvement per sqrt(KL) {eff.mean():.4f} ± {1.96*eff.std()/nb_**.5:.4f}")
# ---- actual trainer updates
ap = torch.linspace(0, B - 1, o.actual, device=dev).round().long(); tgtv = None
if kda: Vn = ep(V); tgtv = ((Vn + ep(torch.zeros_like(V))) - net.value_mean) / net.value_scale; al = torch.zeros(T, N, device=dev); acc = torch.zeros(N, device=dev)
if kda:
    for t in reversed(range(T)): nv = V[t + 1] if t + 1 < T else V[-1]; acc = Rt[t] + gamma * nv - V[t] + gamma * args.critic_lambda * acc; al[t] = acc
    tgtv = (ep(al + V) - net.value_mean) / net.value_scale
warm = {}
def trainer(b, vf, steps=None, shuf=False):
    pr = {k: v.clone().requires_grad_(True) for k, v in params.items() if vf or k in names}; fix = {k: v for k, v in params.items() if k not in pr}; opt = torch.optim.Adam(pr.values(), lr=0., eps=1e-5, fused=True)
    def loss(i, w):
        lo, v = out({**pr, **fix}, i); lr_ = (logp(lo, i) - lp0[i]); a = badv[i]; ra = lr_.exp(); L = -torch.minimum(a * ra, a * ra.clamp(1 - clip[0], 1 + clip[1])); L = L + (.25 * (v - tgtv[i]).square() if vf else 0)
        return (L * w).sum() / w.sum()
    full = torch.ones(16, H, device=dev); others = [(b + j) % B for j in (3, 7, 11, 17)]; badv = torch.zeros_like(adv)
    def mb(i, e):      # trainer minibatches: 10 of 80 windows (KDA) or the whole batch
        if not kda: yield i, full; return
        for s in torch.randperm(80, device=dev).split(10): w = torch.zeros(80, device=dev); w[s] = 1; u = (s // 5).unique(); yield i[u], w.view(16, 5)[u].repeat_interleave(W, 1)
    def run(bb, ep_, stop=None, sh=False):
        i = batch[bb]; x = adv[i[torch.randperm(16, device=dev)]] if sh else adv[i]; badv[i] = (x - x.mean()) / x.std(); n = 0
        for e in range(ep_):
            for ii, w in mb(i, e):
                opt.zero_grad(set_to_none=False); loss(ii, w).backward(); torch.nn.utils.clip_grad_norm_(pr.values(), .5); opt.step(); n += 1
                if not kda and opt.param_groups[0]["lr"] > 0:
                    with torch.no_grad():
                        for s in ("first", "second"):
                            for nm, dm in (("gate", 1), ("up", 1), ("down", 0)): q = pr[f"{s}.0.{nm}.weight"]; q.div_(q.norm(dim=dm, keepdim=True))
                        q = pr["head.0.weight"]; q.div_(q.norm(dim=1, keepdim=True))
                if stop and n >= stop: return
    if vf not in warm:   # Adam second moments measured once at the frozen policy, lr 0
        for bb in others: run(bb, 1 if kda else 5)
        warm[vf] = (n_ := next(iter(opt.state.values()))["step"].clone(), [s["exp_avg_sq"].clone() for s in opt.state.values()])
    else: run(b, 1, 1)   # allocate state
    for s, v in zip(opt.state.values(), warm[vf][1]): s["exp_avg"].zero_(); s["exp_avg_sq"].copy_(v); s["step"].copy_(warm[vf][0])
    opt.param_groups[0]["lr"] = lr; run(b, epochs, steps, shuf); return {**{k: v.detach() for k, v in pr.items()}, **fix}
@torch.no_grad()
def change(pn, i=None):
    d, kl = [], []
    for i in torch.arange(M, device=dev).split(64):
        lo = out(pn, i)[0]; d.append(logp(lo, i) - lp0[i]); f = lambda l: Beta(*(1 + F.softplus(l)).double().chunk(2, -1), validate_args=False); kl.append(torch.distributions.kl_divergence(f(lo0[i]), f(lo)).sum(-1))
    return torch.cat(d), torch.cat(kl)
res["actual"] = {}; arms = [("one step", dict(vf=0, steps=1)), ("full update, policy loss only", dict(vf=0)), ("full update, SHUFFLED advantages", dict(vf=0, shuf=True))] + ([("full update as trained (+value)", dict(vf=1))] if kda else []) + [("natural .1 at the same KL", None)]
klref = {}
for tag, kw in arms:
    act_, tan_, kls, ps, stepcorr, klr = [], [], [], [], [], []
    for j, b in enumerate(ap):
        if kw is not None: pn = trainer(int(b), **kw)
        else:
            jj = (pick - b).abs().argmin(); bb = pick[jj]; g = ngdir[.1][jj]; ap2 = bb
            if bb != b: continue
            s = (2 * klref[int(b)] / (g @ fisher_mv(batch[b][:4], g, 0.))).sqrt(); sub = {k: x for k, x in zip(names, (s * g).split([params[k].numel() for k in names]))}; pn = {k: v + sub[k].view_as(v) if k in sub else v for k, v in params.items()}
        d, kl = change(pn); disp = flat([pn[k] - params[k] for k in names]); act_.append(d.double().sum(1)); tan_.append((G @ disp).double()); klr.append(kl.double().sum(1)); kls.append(kl[~inb[b]].mean().item()); ps.append(int(b))
        if "policy loss only" in tag: klref[int(b)] = kls[-1]
        if j < 4:
            i = torch.nonzero(~inb[b])[:, 0][torch.randperm(M - 16, device=dev)[:32]]; tn = {k: pn[k] - params[k] if k in names else torch.zeros_like(params[k]) for k in params}
            with torch.no_grad(): _, dl = jvp(lambda pr: logp(out(pr, i)[0], i), (params,), (tn,))
            stepcorr.append((torch.corrcoef(torch.stack((dl.flatten(), d[i].flatten())))[0, 1].item(), (dl.sign() == d[i].sign()).float().mean().item()))
    act_, tan_, q = torch.stack(act_), torch.stack(tan_), torch.tensor(ps, device=dev); mk = inb[q]; Ca, Ct = clean(act_, mk), clean(tan_, mk); w = ~mk; r = corr(Ca, Ct, mk); n = len(q); ci = lambda v: (v.mean().item(), 1.96 * v.std().item() / n ** .5)
    d = dict(kl=float(np.mean(kls)), tangent_r=ci(r), sign=((Ca.sign() == Ct.sign()) & w).sum().item() / w.sum().item(), slope=((Ca * Ct * w).sum() / (Ct * Ct * w).sum()).item(), step_r=float(np.mean([s[0] for s in stepcorr])), step_sign=float(np.mean([s[1] for s in stepcorr])), mean_shift=(act_[w].mean().item(), tan_[w].mean().item()), spread=Ca[w].std().item())
    for k in ("formula: rollout K, rollout A", "per-step GAE gradient", "GAE, Adam-scaled"): d["r " + k] = ci(corr(Ca, clean(lin[k][q], mk), mk))
    d["neighbour_r"] = ci(corr(Ca, nb[q], mk)); say(f"ACTUAL {tag}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in d.items()})); d.update(summary(act_, mk, "   actual"), **persist(act_, mk, "   actual"))
    # expected change over action noise at the same states is exactly -KL(old||new); add it back so only the noise-specific part is left
    ce = act_ + torch.stack(klr); Cc = clean(ce, mk); e = dict(tangent_r=ci(corr(Cc, Ct, mk)), sign=((Cc.sign() == Ct.sign()) & w).sum().item() / w.sum().item(), neighbour_r=ci(corr(Cc, nb[q], mk)), kl_vs_return=corr(torch.stack(klr), z(ret)[q], mk).mean().item())
    for k in ("formula: rollout K, rollout A", "per-step GAE gradient", "GAE, Adam-scaled"): e["r " + k] = ci(corr(Cc, clean(lin[k][q], mk), mk))
    say(f"   KL-removed {tag}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in e.items()})); e.update(summary(ce, mk, "   KL-removed"), **persist(ce, mk, "   KL-removed")); d["kl_removed"] = e; res["actual"][tag] = d
pathlib.Path(__file__).with_name(f"result_{o.policy.replace(':','_')}_{int(where)}.json").write_text(json.dumps(res)); say("done", f"peak {torch.cuda.max_memory_reserved()/2**30:.1f} GiB")
