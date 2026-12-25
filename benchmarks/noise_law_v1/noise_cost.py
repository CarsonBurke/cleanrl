"""What does action noise cost the recorded HalfCheetah learner over its life, and what does jitter in its own updates cost?

Ordinary full episodes from reset, 8 per cell, for actors saved by stream_record_v1:
  sampled   as trained          mean   the Beta mean instead of a draw          half   mean + half the deviation of the draw
  average   Beta mean of the network whose weights are averaged over the last 10 updates (what removing update jitter would buy)
noise cost = mean - sampled. Diagnostic only; nothing here is part of a method."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); from cleanrl.ppo_continuous_action_stream_record_v1 import ResidualMLP; from cleanrl.shared.mujoco_env import make_mujoco_vector_env
z = np.load(sorted(glob.glob("runs/HalfCheetah-v4__stream_record_v1__1__*/stream.npz"))[-1]); dev = "cuda"; E, modes = 8, ("sampled", "mean", "half", "average")
at = np.linspace(20, len(z["reward"]) - 1, 20).astype(int); W = {k[6:]: z[k] for k in z.files if k.startswith("actor.")}
stack = {k: torch.tensor(np.stack([(v[t - 9:t + 1].mean(0) if m == "average" else v[t]) for t in at for m in modes]), device=dev) for k, v in W.items()}
mu, sd = (torch.tensor(np.stack([z[k][t].mean(0) for t in at for _ in modes]), device=dev)[:, None] for k in ("obs_mean", "obs_var")); sd = (sd + 1e-8).sqrt(); net = ResidualMLP(17, 12, 0.01).to(dev)
f = torch.vmap(lambda p, x: torch.func.functional_call(net, p, (x,))); C = len(at) * len(modes); mode = torch.arange(C, device=dev) % len(modes)
env = make_mujoco_vector_env("HalfCheetah-v4", C * E, num_threads=8); obs, _ = env.reset(seed=1); ret, spread = np.zeros(C * E), 0; torch.manual_seed(1)
with torch.no_grad():
    for t in range(1000):
        x = ((torch.tensor(obs, device=dev, dtype=torch.float32).view(C, E, 17) - mu) / sd).clamp(-10, 10); a, b = (F.softplus(f(stack, x)) + 1).chunk(2, -1); m = 2 * a / (a + b) - 1; d = 2 * torch.distributions.Beta(a, b).sample() - 1; k = torch.tensor([1.0, 0.0, 0.5, 0.0], device=dev)[mode][:, None, None]
        spread = spread + (4 * a * b / ((a + b) ** 2 * (a + b + 1))).sqrt().mean((1, 2)); obs, r, _, _, _ = env.step((m + k * (d - m)).view(C * E, 6).cpu().numpy()); ret += r
ret = ret.reshape(len(at), len(modes), E); spread = (spread / 1000).cpu().numpy().reshape(len(at), len(modes)); print("update  sd  " + "  ".join(f"{m:>12s}" for m in modes) + "   noise cost  share of mean  jitter cost")
rows = []
for i, t in enumerate(at):
    v, se = ret[i].mean(1), ret[i].std(1, ddof=1) / E ** 0.5; rows.append(dict(update=int(t), sd=float(spread[i, 0]), **{m: float(x) for m, x in zip(modes, v)}, se=[float(x) for x in se])); print(f"{t:5d} {spread[i, 0]:.3f} " + "  ".join(f"{a:6.0f}±{b:4.0f}" for a, b in zip(v, se)) + f"   {v[1] - v[0]:8.0f} {(v[1] - v[0]) / max(v[1], 1):10.1%} {v[3] - v[1]:10.0f}")
Path(__file__).with_name("noise_cost.json").write_text(json.dumps(rows))
