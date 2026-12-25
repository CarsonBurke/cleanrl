"""Do shared policy directions have effects on return that are real, additive and lasting? (A diagnostic on saved actors, not a method.)

Actors come from stream_record_v1. Direction kinds: 8 random (weight tensors drawn at each tensor's own scale, the same draw at every update) and 8
from the learner's own path (principal directions of its last 40 updates, taken at the first update of each triple and kept for the other two).
Every push is scaled so the mean action moves by `size` rms on recorded states, so directions are compared at equal size. Ordinary full episodes from reset.
Cells per update and size: base, +/- each direction, 24 mixes of four same-kind directions with coefficients +/-1/2 (never used to fit).
usage: effects.py [episodes]"""
import glob, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from cleanrl.ppo_continuous_action_stream_record_v1 import ResidualMLP
from cleanrl.shared.mujoco_env import make_mujoco_vector_env

E = int(sys.argv[1]) if len(sys.argv) > 1 else 16
dev, K, M, SIZES = "cuda", 8, 24, (0.05, 0.15)
TRIPLES = ((60, 65, 80), (240, 245, 260)); ats = [t for tr in TRIPLES for t in tr]
start = time.time(); rng = np.random.default_rng(1); torch.manual_seed(1); torch.set_float32_matmul_precision("highest")
z = np.load(sorted(glob.glob("runs/HalfCheetah-v4__stream_record_v1__1__*/stream.npz"))[-1])
W = {k[6:]: z[k] for k in z.files if k.startswith("actor.")}; names = list(W); shapes = [W[n].shape[1:] for n in names]; sizes = [int(np.prod(s)) for s in shapes]
flat = torch.tensor(np.concatenate([W[n].reshape(len(W[n]), -1) for n in names], 1), device=dev)
obs_mean, obs_var, observations = z["obs_mean"], z["obs_var"], z["obs"]
net = ResidualMLP(17, 12, 0.01).to(dev)
assert {n for n, _ in net.named_parameters()} == set(names), "saved weights must be exactly the actor's parameters"

def unflat(v):
    return {n: p.reshape(*v.shape[:-1], *s) for n, p, s in zip(names, v.split(sizes, -1), shapes)}

forward = torch.vmap(lambda p, x: F.softplus(torch.func.functional_call(net, p, (x,))) + 1)

def mean_action(v, x):
    a, b = forward(unflat(v), x.expand(len(v), *x.shape)).chunk(2, -1)
    return 2 * a / (a + b) - 1

scale = torch.cat([flat[ats[0]][o:o + n].std().clamp_min(1e-3).expand(n) for o, n in zip(np.cumsum([0] + sizes[:-1]), sizes)])
random_dirs = torch.randn(K, flat.shape[1], device=dev) * scale
mixes = np.zeros((M, 2 * K), np.float32)
for i in range(M):
    mixes[i, rng.choice(K, 4, replace=False) + K * (i % 2)] = rng.choice([-0.5, 0.5], 4)
coef = torch.tensor(np.concatenate([np.zeros((1, 2 * K)), np.eye(2 * K), -np.eye(2 * K), mixes]).astype(np.float32), device=dev); C = len(coef)

policies, stats, pushes = [], [], []
for triple in TRIPLES:
    steps = flat[triple[0] - 39:triple[0] + 1] - flat[triple[0] - 40:triple[0]]
    path_dirs = torch.linalg.svd(steps, full_matrices=False).Vh[:K]
    dirs = torch.cat([random_dirs, path_dirs])
    for t in triple:
        o = observations[t].reshape(-1, 17); o = o[rng.choice(len(o), 2048, replace=False)]
        x = torch.tensor(((o - obs_mean[t].mean(0)) / np.sqrt(obs_var[t].mean(0) + 1e-8)).clip(-10, 10), device=dev, dtype=torch.float32)
        with torch.no_grad():
            base = mean_action(flat[t][None], x)
            for size in SIZES:
                s = torch.full((2 * K, 1), 1e-2, device=dev) / dirs.norm(dim=1, keepdim=True) * flat[t].norm()
                for _ in range(12):
                    moved = 0.5 * sum((mean_action(flat[t] + g * s * dirs, x) - base).square().mean((1, 2)).sqrt() for g in (1, -1))
                    s = s * (size / moved.clamp_min(1e-6))[:, None].clamp(0.2, 5)
                policies.append(flat[t] + coef @ (s * dirs)); pushes.append((s * dirs).cpu().numpy()); stats.append((t, size, float((moved / size - 1).abs().max())))
policies = torch.cat(policies); cells = len(policies); params = unflat(policies)
which = np.repeat([t for t, _, _ in stats], C)
mu = torch.tensor(np.stack([obs_mean[t].mean(0) for t in which]), device=dev, dtype=torch.float32)[:, None]
sd = torch.tensor(np.stack([np.sqrt(obs_var[t].mean(0) + 1e-8) for t in which]), device=dev, dtype=torch.float32)[:, None]
env = make_mujoco_vector_env("HalfCheetah-v4", cells * E, num_threads=16); obs, _ = env.reset(seed=1); ret = np.zeros(cells * E)
with torch.no_grad():
    for _ in range(1000):
        x = ((torch.as_tensor(obs, dtype=torch.float32).to(dev).view(cells, E, 17) - mu) / sd).clamp(-10, 10)
        a, b = forward(params, x).chunk(2, -1); g1, g2 = torch._standard_gamma(a), torch._standard_gamma(b)
        obs, r, _, _, _ = env.step((2 * g1 / (g1 + g2) - 1).view(cells * E, 6).cpu().numpy()); ret += r
R = ret.reshape(len(ats), len(SIZES), C, E); np.savez(Path(__file__).with_name("effects.npz"), R=R, coef=coef.cpu().numpy(), ats=ats, sizes=SIZES, pushes=np.stack(pushes).reshape(len(ats), len(SIZES), 2 * K, -1))

def corr(a, b): return float(np.corrcoef(a, b)[0, 1])
rows = []; kinds = {"random": slice(0, K), "path": slice(K, 2 * K)}
odd = lambda r: (r[..., 1:1 + 2 * K, :].mean(-1) - r[..., 1 + 2 * K:1 + 4 * K, :].mean(-1)) / 2
print(f"{cells} policies x {E} episodes, {time.time() - start:.0f}s; worst size error {max(s[2] for s in stats):.1%}")
print("kind   update size | base  sd/ep | effect sd (noise-free)  half-half r | curvature | mix: r with sum of parts, rmse vs 'no change' | r with effect 5, 20 updates later")
for name, sl in kinds.items():
    for i, t in enumerate(ats):
        for j, size in enumerate(SIZES):
            r = R[i, j]; h1, h2 = odd(r[:, ::2])[sl], odd(r[:, 1::2])[sl]; full = odd(r)[sl]; base = r[0].mean()
            signal = float(np.mean(h1 * h2)); even = (r[1:1 + 2 * K].mean(-1) + r[1 + 2 * K:1 + 4 * K].mean(-1))[sl] / 2 - base
            pick = np.arange(M) % 2 == (name == "path"); c = mixes[pick][:, sl]; true = r[1 + 4 * K:][pick].mean(-1) - base
            pred = c @ full + (c ** 2) @ even; per = float(r.std(-1, ddof=1).mean())
            later = [corr(full, odd(R[i + d, j])[sl]) for d in (1, 2)] if i % 3 == 0 else None
            row = dict(kind=name, update=t, size=size, base=float(base), episode_sd=per, effect_sd=float(np.sqrt(max(signal, 0))), half_r=corr(h1, h2), curvature=float(even.mean()),
                       mix_r=corr(pred, true), mix_r_odd=corr(c @ full, true), mix_rmse=float(np.sqrt(np.mean((pred - true) ** 2))), none_rmse=float(np.sqrt(np.mean(true ** 2))), later=later); rows.append(row)
            print(f"{name:6s} {t:4d} {size:5.2f} | {base:5.0f} {per:5.0f} | {row['effect_sd']:6.0f} {row['half_r']:6.2f} | {row['curvature']:6.0f} | {row['mix_r']:5.2f} (first order only {row['mix_r_odd']:5.2f}) {row['mix_rmse']:5.0f} vs {row['none_rmse']:5.0f} | " + (" ".join(f"{q:5.2f}" for q in later) if later else ""))
Path(__file__).with_name("effects.json").write_text(json.dumps(rows, indent=1)); print(f"total {time.time() - start:.0f}s")
