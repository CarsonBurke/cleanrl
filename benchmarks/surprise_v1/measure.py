"""Surprise of ordinary and rolling HalfCheetah experience under k-feature classes. See CRITERIA.md. Run through mlq."""
import argparse, json, pathlib, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, ".")
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.td7.selves.td7_selves_v2 import Actor, Encoder, sense

p = argparse.ArgumentParser(); p.add_argument("--widths", type=int, nargs="+", default=[16, 64, 256, 1024])
p.add_argument("--steps", type=int, default=6000); p.add_argument("--out", default="benchmarks/surprise_v1/result.json"); o = p.parse_args()
configure_runtime(); torch.manual_seed(1); rng = np.random.default_rng(1); dev = "cuda"; t0 = time.time(); out = {}
GAMMA, S, A = 0.99, 18, 6
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
newest = lambda pat: sorted(pathlib.Path("runs").glob(pat))[-1]

# ---------- data: every segment is episodes (E, T, .) of state, action, next state, reward ----------
def rollouts(degrees, episodes_each, N=96):
    ck = torch.load(newest("*__td7_selves_v4b_sincos_oracle__1__*/*_step400000.cleanrl_model"), map_location=dev, weights_only=False)
    enc, act = Encoder(S, A).to(dev), Actor(S, A, S + 1, state_dependent=True).to(dev)
    enc.load_state_dict(ck["fixed_encoder"]); act.load_state_dict(ck["actor"])
    ang = torch.tensor(np.radians(np.resize(degrees, N)), device=dev, dtype=torch.float32)
    want = torch.zeros(N, S + 1, device=dev); want[:, 0] = ang.cos(); want[:, 12] = ang.sin()   # sensor 11 is pitch rate
    envs = make_mujoco_vector_env("HalfCheetah-v4", N, num_threads=4); obs, _ = envs.reset(seed=50_001); parts = []
    for _ in range(episodes_each):
        X = np.empty((1000, N, S + A + 1), np.float32); last = np.empty((N, S), np.float32)
        for t in range(1000):
            x = sense(np.asarray(obs)); s = torch.as_tensor(x, device=dev)
            with torch.no_grad():
                mu, ls = act(s, enc.zs(s), want); a = (mu + ls.exp() * torch.randn_like(mu)).clamp(-1, 1).cpu().numpy()
            X[t, :, :S], X[t, :, S:S + A] = x, a; obs, r, te, tr, info = envs.step(a); X[t, :, -1] = r
        assert np.all(tr); parts.append(np.swapaxes(X, 0, 1))
    envs.close(); X = np.concatenate(parts)
    # The state after the last step is a reset, so that step is dropped.
    return X[:, :-1, :S], X[:, :-1, S:S + A], X[:, 1:, :S], X[:, :-1, -1]

def early():
    segs = [np.fromfile(newest(f"*__td7_stream_v1_{k}__1__*/stream.f32"), np.float32).reshape(-1, 1000, 2 * S + A + 2) for k in ("plain", "roll")]
    X = np.concatenate(segs); return X[..., :S], X[..., S:S + A], X[..., S + A:2 * S + A], X[..., -2]

def life(per=60):
    raw = np.fromfile(newest("*__sepclip_record_v1__1__*/stream.f32"), np.float32).reshape(-1, 16, 25); T = len(raw); segs = []
    done = raw[..., -1] > 0
    for e in range(16):
        ends = np.flatnonzero(done[:, e]); full = [(a + 1, b) for a, b in zip(ends[:-1], ends[1:]) if b - a == 1000]
        segs += [(a, e) for a, b in full]
    segs.sort(); pick = [segs[i] for i in np.linspace(0, len(segs) - 1, per * 10).astype(int)]
    X = np.stack([raw[a:a + 1000, e] for a, e in pick]); s = sense(X[..., :17])
    return s[:, :-1], X[:, :-1, 17:23], s[:, 1:], X[:, :-1, 23]

seg = {"early": early(), "life": life(), "run": rollouts([0, -15, -30, -45, -60, -75], 2), "roll": rollouts([15, 30, 45, 60, 75, 90], 2)}
for k, (s, a, n, r) in seg.items():
    assert all(np.isfinite(z).all() for z in (s, a, n, r)), k
    ph = np.unwrap(np.arctan2(s[..., 1], s[..., 2]), axis=1); turns = (ph[:, -1] - ph[:, 0]) / (2 * np.pi)
    out[f"data_{k}"] = d = dict(episodes=len(s), steps=int(r.size), ret=float(r.sum(1).mean() * 1000 / r.shape[1]), ret_max=float(r.sum(1).max()),
        turns_mean=float(turns.mean()), turns_absmax=float(np.abs(turns).max()), inverted=float((s[..., 2] < 0).mean()), rate_q99=float(np.quantile(np.abs(s[..., 11]), .99)))
    log(k, d)

g = lambda z: torch.as_tensor(np.ascontiguousarray(z), device=dev)
def mc(r):
    G = np.zeros_like(r); acc = np.zeros(len(r), np.float32)
    for t in range(r.shape[1] - 1, -1, -1): acc = r[:, t] + GAMMA * acc; G[:, t] = acc
    return G
split = {k: rng.permutation(len(v[0])) for k, v in seg.items()}
def rows(k, part, T=None):      # held-out by whole episode: train 70%, test 30%
    idx = split[k]; c = int(0.7 * len(idx)); e = np.sort(idx[:c] if part == "train" else idx[c:]); T = T or seg[k][0].shape[1]
    return [g(z[e][:, :T].reshape(-1, *z.shape[2:])) for z in seg[k]]
ORD = ("early", "life", "run"); cat = lambda ks, part: [torch.cat(z) for z in zip(*(rows(k, part) for k in ks))]
tr_ord, te_ord, tr_roll, te_roll = cat(ORD, "train"), cat(ORD, "test"), rows("roll", "train"), rows("roll", "test")
allx = torch.cat((torch.cat(tr_ord[:2], 1), torch.cat(tr_roll[:2], 1))); 
xm, xs = torch.cat(tr_ord[:2], 1).mean(0), torch.cat(tr_ord[:2], 1).std(0); dm, ds = (tr_ord[2] - tr_ord[0]).mean(0), (tr_ord[2] - tr_ord[0]).std(0)
rm, rs = tr_ord[3].mean(), tr_ord[3].std()

def fit(net, X, Y, steps, wd=1e-4):
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd, fused=True); f = torch.compile(lambda x, y: F.mse_loss(net(x), y))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for i in range(steps):
        j = torch.randint(len(X), (8192,), device=dev)
        with torch.autocast("cuda", torch.bfloat16): l = f(X[j], Y[j])
        opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sch.step()
    return float(l.detach())
mlp = lambda i, h, k: nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.LayerNorm(h), nn.Linear(h, k), nn.Tanh())

# ---------- yardstick V: Monte Carlo return, last 300 steps of each episode left out ----------
Vx = [g(v[0][:, :690].reshape(-1, S)) for v in seg.values()]; Vy = [g(mc(v[3])[:, :690].reshape(-1)) for v in seg.values()]
Vx, Vy = torch.cat(Vx), torch.cat(Vy); vm, vs = Vy.mean(), Vy.std(); vnet = nn.Sequential(mlp(S, 512, 256), nn.Linear(256, 1)).to(dev)
l = fit(vnet, (Vx - xm[:S]) / xs[:S], ((Vy - vm) / vs)[:, None], o.steps); log("V fit, unexplained share", round(l, 4)); out["V_unexplained"] = l
@torch.no_grad()
def V(s): return torch.cat([vnet((c - xm[:S]) / xs[:S])[:, 0].float() * vs + vm for c in s.split(200_000)])
target = lambda d: (d[3] + GAMMA * V(d[2])).double()
norm = lambda d: (torch.cat(d[:2], 1) - xm) / xs
Y = {n: target(d) for n, d in dict(tr_ord=tr_ord, te_ord=te_ord, tr_roll=tr_roll, te_roll=te_roll).items()}
base = {n: float((Y[n] - V(d[0]).double()).std()) for n, d in dict(te_ord=te_ord, te_roll=te_roll).items()}; out["error_without_action"] = base; log("std of r + gamma V(s') - V(s)", base)
Q = lambda e: [round(float(x), 3) for x in torch.quantile(e.abs()[torch.randperm(len(e), device=dev)[:1_000_000]], torch.tensor([.5, .9, .99, .999, 1.], device=dev, dtype=torch.double))]

# ---------- online order: early life, PPO life by time, running rollouts, rolling rollouts ----------
online = []
for k in seg:
    s, a, n, r = seg[k]; m = min(len(s), 200); e = np.linspace(0, len(s) - 1, m).astype(int)      # 200 episodes a segment at most
    online.append((k, [g(np.swapaxes(z[e], 0, 1).reshape(-1, *z.shape[2:]) if k in ("run", "roll") else z[e].reshape(-1, *z.shape[2:])) for z in (s, a, n, r)]))

@torch.no_grad()
def feats(net, x): return torch.cat([torch.cat((net[0](c).double(), torch.ones(len(c), 1, device=dev, dtype=torch.double)), 1) for c in x.split(100_000)])

def ridge(P, y, lam=1e-2): G = P.T @ P; G.diagonal().add_(lam); L = torch.linalg.cholesky(G); return torch.cholesky_solve((P.T @ y)[:, None], L)[:, 0], L

@torch.no_grad()
def surprise(net, omega, B=64, lam=1e-2):
    k = net[0][-2].out_features + 1; C = torch.eye(k, device=dev, dtype=torch.double) / lam; w = torch.zeros(k, device=dev, dtype=torch.double); I = torch.eye(B, device=dev, dtype=torch.double); res = {}
    for name, d in online:
        Pm, y = feats(net, norm(d)), target(d); hit = []
        for i in range(0, len(y) - B + 1, B):
            ph = Pm[i:i + B]; e = y[i:i + B] - ph @ w; m = (e.abs() > omega).double(); hit.append(m); ph = ph * m[:, None]
            K = torch.linalg.solve(I + ph @ C @ ph.T, ph @ C); w = w + K.T @ (m * e); C = C - (ph @ C).T @ K; C = 0.5 * (C + C.T)
        h = torch.cat(hit); n = len(h) // 10; res[name] = [round(float(h[j * n:(j + 1) * n].mean()), 5) for j in range(10)] + [int(h.sum())]
    # what the surprise-only learner ends up knowing, on everything it saw
    res["final_err"] = {name: Q(target(d) - feats(net, norm(d)) @ w) for name, d in online}; return res

for source in ("ordinary", "ordinary+rolling"):
    for k in o.widths:
        X, D = (norm(tr_ord), tr_ord) if source == "ordinary" else (torch.cat((norm(tr_ord), norm(tr_roll))), [torch.cat(z) for z in zip(tr_ord, tr_roll)])
        T = torch.cat(((D[2] - D[0] - dm) / ds, ((D[3] - rm) / rs)[:, None]), 1); net = nn.Sequential(mlp(S + A, 1024, k), nn.Linear(k, S + 1)).to(dev); l = fit(net, X, T, o.steps)
        P = {n: feats(net, norm(d)) for n, d in dict(tr_ord=tr_ord, te_ord=te_ord, tr_roll=tr_roll, te_roll=te_roll).items()}
        w, L = ridge(P["tr_ord"], Y["tr_ord"]); lev = lambda Z: torch.cat([torch.linalg.solve_triangular(L, c.T, upper=False).norm(dim=0) for c in Z.split(100_000)])
        eo, er = Y["te_ord"] - P["te_ord"] @ w, Y["te_roll"] - P["te_roll"] @ w; lo, lr = lev(P["te_ord"]), lev(P["te_roll"])
        beta = torch.quantile((eo.abs() / lo)[torch.randperm(len(eo), device=dev)[:1_000_000]], .99)
        rnd = te_ord[0], torch.rand_like(te_ord[1]) * 2 - 1; lj = lev(feats(net, norm(rnd)))
        wu, _ = ridge(torch.cat((P["tr_ord"], P["tr_roll"])), torch.cat((Y["tr_ord"], Y["tr_roll"])))
        hind = {"ord": Q(Y["te_ord"] - P["te_ord"] @ wu), "roll": Q(Y["te_roll"] - P["te_roll"] @ wu)}; eps = max(hind["ord"][2], hind["roll"][2])
        r = dict(one_step_unexplained=l, ordinary_only=dict(ord=Q(eo), roll=Q(er)), hindsight=hind, eps99=eps, price_per_step=eps * (1 + (8 * (k + 1)) ** .5),
                 roll_covered=float((er.abs() <= beta * lr).double().mean()), band_width=dict(ord=float(beta * lo.median()), roll=float(beta * lr.median()), random_action=float(beta * lj.median())),
                 online={str(om): surprise(net, om) for om in (1.0, 3.0, 10.0)})
        out[f"{source}|{k}"] = r; log(source, "k", k, json.dumps(r)); json.dump(out, open(o.out, "w"), indent=1)
