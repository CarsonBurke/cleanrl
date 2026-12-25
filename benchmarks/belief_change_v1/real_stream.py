"""With/without-block slope on a real, forward-only HalfCheetah stream from a frozen lifetime_q_v1 agent.

No saved simulator state is ever restored. Recorded inputs are replayed through the memory only.
  skip : S as it was before the block, own recent inputs (conv lags) kept
  sub  : the block's writes come from another stream's equal-length block instead
Outcomes: discounted return (real rewards for H steps, then the average level) and next reward
(ridge probe on the final features, fitted on other streams).
"""
import argparse, json, pathlib, time
import numpy as np, torch
from cleanrl import ppo_continuous_action_lifetime_q_v1 as m
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler

p = argparse.ArgumentParser(); p.add_argument("--exp-name", default="lifetime_q_v1"); p.add_argument("--checkpoint", default="final")
p.add_argument("--streams", type=int, default=64); p.add_argument("--episodes", type=int, default=14); o = p.parse_args()
configure_runtime(); torch.manual_seed(1); start = time.time()
path = sorted(pathlib.Path("runs").glob(f"*__{o.exp_name}__1__*/{o.checkpoint}.pt"))[-1]
ck = torch.load(path, map_location="cpu", weights_only=False); args = m.Args(**ck["args"]); N, T = o.streams, o.episodes * 1000 // 64 * 64
envs = make_mujoco_vector_env(args.env_id, N, num_threads=4)
od, ad = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]; D = od + ad + 2
agent = m.Agent(D, ad, args.width, args.layers, args.heads, args.head_dim).cuda(); agent.load_state_dict(ck["agent"]); agent.requires_grad_(False)
flat = [t.cuda().repeat(N // t.shape[0], *[1] * (t.dim() - 1)) for t in ck["state"]]; init = [t.clone() for t in flat]
# Normalizers are per training stream; tile them exactly like S.
tile = lambda z: np.tile(z, (N // len(z), 1)); mean, scale = tile(ck["obs_mean"]), tile(np.sqrt(ck["obs_variance"] + ck["obs_epsilon"])); norm = lambda s: np.clip((s - mean) / scale, -10, 10).astype(np.float32)
sampler, rng = make_beta_sampler(N, ad, envs.single_action_space.low, envs.single_action_space.high), np.random.default_rng(7)
graph = m.make_step_graph(agent, flat, T, D, True)
obs, _ = envs.reset(seed=20_001)
x = m.encode_input(np.zeros((N, D), np.float32), norm(obs), np.full((N, ad), 0.5), np.zeros(N), np.ones(N)); R = np.zeros((T, N), np.float32)
X = np.empty((T, N, D), np.float32); graph.reset()
for t in range(T):
    X[t] = x; native, action = sampler(graph.step(x), rng); obs, r, te, tr, _ = envs.step(action); R[t] = r
    m.encode_input(x, norm(obs), native, r, np.logical_or(te, tr))
envs.close(); online_v = graph.outputs["value"].clone()
print(f"{path.parent.name} {o.checkpoint} step {ck['global_step']} gamma {args.gamma}: {T*N} real steps, mean episode return {R.mean()*1000:.0f}, recorded in {time.time()-start:.0f}s", flush=True)
X, R = torch.as_tensor(X, device="cuda").transpose(0, 1), torch.as_tensor(R, device="cuda").double().T   # (N,T,.)
del graph

def run(xs, state):
    h, nxt = agent.embed(xs), []
    for mem, nm, mlp, st in zip(agent.memories, agent.memory_norms, agent.mlps, state):
        a, st = mem.sequence(nm(h), st); h = h + a; h = h + mlp(h); nxt.append(st)
    h = agent.norm(h); return h, (agent.critic(h).squeeze(-1) * agent.value_scale + agent.value_mean).double(), tuple(nxt)

G, OFF, E, CONT = 64, (0, 256, 1024), 64, 1088
with torch.no_grad():
    state = tuple(zip(init[::2], init[1::2])); snaps, H_, V_ = [], [], []
    for i in range(0, T, G):
        snaps.append(state); h, v, state = run(X[:, i:i + G], state); H_.append(h); V_.append(v)
    feat, V = torch.cat(H_, 1), torch.cat(V_, 1)
    print(f"replay vs acting value, mean abs diff {(V.T - (online_v*agent.value_scale+agent.value_mean)).abs().mean():.3g}")
    g = args.gamma; Hr = 4000 if g > 0.995 else 500; rbar = R.mean()
    c = R - rbar; ret = torch.zeros(N, T - Hr, device="cuda", dtype=torch.float64)
    w = g ** torch.arange(Hr, device="cuda", dtype=torch.float64)
    for a in range(0, N, 16): ret[a:a+16] = c[a:a+16].unfold(1, Hr, 1)[:, :T - Hr] @ w
    ret += rbar / (1 - g)
    # Next-reward probe, two-fold across streams.
    fold = torch.arange(N, device="cuda") % 2; probes = []
    for f in (0, 1):
        F = feat[fold != f][:, ::4].flatten(0, 1).double(); y = R[fold != f][:, ::4].flatten(); F1 = torch.cat((F, torch.ones_like(F[:, :1])), 1)
        probes.append(torch.linalg.solve(F1.mT @ F1 + 1e-3 * len(F1) * torch.eye(F1.shape[1], device="cuda", dtype=torch.float64), F1.mT @ y))
    W = torch.stack(probes)[fold]
    rew = lambda h: (h.double() * W[:, None, :-1]).sum(-1) + W[:, None, -1]
    rp = rew(feat); print(f"R^2 on the recorded stream: value {1-(ret-V[:, :T-Hr]).var()/ret.var():.3f}, next reward {1-(R-rp).var()/R.var():.3f}", flush=True)

    def stats(y, q0, q1, phase, ids):
        """Clustered over ids (rows): raw slope, and slope after removing episode-phase means."""
        ch, r = q1 - q0, y - q0; res = {}
        for lab in ("raw", "centered"):
            a, b = ch, r
            if lab == "centered":
                bins = (phase // 100).flatten(); cnt = torch.zeros(10, device="cuda", dtype=torch.float64).index_add_(0, bins, torch.ones_like(bins, dtype=torch.float64)).clamp_min(1)
                de = lambda z: z - (torch.zeros(10, device="cuda", dtype=torch.float64).index_add_(0, bins, z.flatten()) / cnt)[bins].view_as(z)
                a, b = de(ch), de(r)
            u, inv = ids.unique(return_inverse=True); k = len(u)
            nu = torch.zeros(k, device="cuda", dtype=torch.float64).index_add_(0, inv.flatten(), (a * b).sum(-1).flatten()); d = torch.zeros_like(nu).index_add_(0, inv.flatten(), (a * a).sum(-1).flatten())
            idx = torch.randint(k, (2000, k), device="cuda"); bs = nu[idx].sum(1) / d[idx].sum(1)
            res[lab] = ((nu.sum() / d.sum()).item(), bs.quantile(.025).item(), bs.quantile(.975).item(), bs.std().item())
        return res, (ch.var() / (y - q1).var()).item(), ch.square().mean().sqrt().item()

    table = []; zres = []
    print(f"\n{'outcome':8}{'arm':6}{'block':>6}{'gap':>6}{'rms chg':>9}{'var ratio':>10}  {'raw slope [95% rollouts]':28}{'centered slope [rollouts]':28}{'[streams]':18}{'steps for 1 vs 0':>16}")
    for L in (64, 256, 1024):
        starts = list(range(0, T - Hr - L - CONT, 448)); acc = {}
        for t0 in starts:
            j = (t0 + L) // G; base = snaps[t0 // G]; lags = [s[1] for s in snaps[j]]; seg = X[:, t0 + L:t0 + L + CONT]
            other = torch.roll(X[:, t0:t0 + L], 1 + t0 // 448 % (N - 1), 0)
            subst = run(other, base)[2]
            for arm, st in (("skip", base), ("sub", subst)):
                h, v, _ = run(seg, tuple((s[0], l) for s, l in zip(st, lags)))
                for off in OFF:
                    s = slice(off, off + E); q = slice(t0 + L + off, t0 + L + off + E)
                    acc.setdefault((arm, off), []).append((v[:, s], V[:, q], ret[:, q], rew(h[:, s]), rp[:, q], R[:, q], torch.arange(q.start, q.stop, device="cuda") % 1000, torch.full((N,), q.start // 1000, device="cuda"), h[:, off].double()))
        for (arm, off), rows in acc.items():
            cols = [torch.stack(z) for z in zip(*[r[:6] for r in rows])]; ph = torch.stack([r[6] for r in rows])[:, None].expand(-1, N, -1)
            stream = torch.arange(N, device="cuda").expand(len(rows), N); roll = torch.stack([r[7] for r in rows]) * 1000 + stream
            for name, (q0, q1, y) in (("return", cols[:3]), ("reward", cols[3:])):
                res, ratio, rms = stats(y, q0, q1, ph, roll); rs, _, _ = stats(y, q0, q1, ph, stream)
                a, b = res["raw"], res["centered"]; sb = rs["centered"]; used = len(starts) * 448 * N; need = used * (max(b[3], sb[3]) / 0.357) ** 2
                table.append(dict(outcome=name, arm=arm, block=L, gap=off, rms=rms, ratio=ratio, raw=a, centered=b, centered_streams=sb, steps_needed=need))
                f3 = lambda z: f"{z[0]:7.2f} [{z[1]:6.2f},{z[2]:6.2f}]"
                print(f"{name:8}{arm:6}{L:6d}{off:6d}{rms:9.3g}{ratio:10.2g}  {f3(a):28}{f3(b):28}[{sb[1]:6.2f},{sb[2]:6.2f}]   {need:14.3g}", flush=True)
            if arm == "skip":   # Z: predict log change^2 from the query features before the block is learned
                hq = torch.stack([r[8] for r in rows]); ch = (cols[1] - cols[0])[..., 0]; gains = []
                for f in range(4):
                    tr = stream[0] % 4 != f; A = hq[:, tr].flatten(0, 1); B = hq[:, ~tr].flatten(0, 1); mu, sd = A.mean(0), A.std(0) + 1e-6
                    A, B = (torch.cat(((z - mu) / sd, torch.ones_like(z[:, :1])), 1) for z in (A, B)); ct, ce = ch[:, tr].flatten(), ch[:, ~tr].flatten()
                    ly = (ct.square() + 1e-6 * ct.square().mean()).log(); co = torch.linalg.solve(A.mT @ A + 0.3 * len(A) * torch.eye(A.shape[1], device="cuda", dtype=torch.float64), A.mT @ ly)
                    lt, le = A @ co, B @ co; lz = le + (ct.square() * (-lt).exp()).mean().log(); lc = ct.square().mean().log()
                    gains.append((0.5 * (lc + ce.square() * (-lc).exp()) - 0.5 * (lz + ce.square() * (-lz).exp())).view(len(rows), -1).mean(0))
                gg = torch.cat(gains); zres.append((L, off, gg.mean().item(), 1.96 * gg.std().item() / len(gg) ** 0.5))
    print("\nZ vs constant spread on held-out streams, nats per block (value change)\n" + "\n".join(f"block {a:5d} gap {b:5d}: {c_:6.3f} ± {d:.3f}" for a, b, c_, d in zres))
out = pathlib.Path(__file__).with_name(f"real_{o.exp_name}_{o.checkpoint}.json"); out.write_text(json.dumps(dict(table=table, z=zres), indent=1)); print(f"total {time.time()-start:.0f}s")
