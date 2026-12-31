"""Does sharpening help by preventing stumbles, and from how far off is a stumble settled?  Measurement only; the restarts are never used by an agent.

usage: stumbles.py CHECKPOINT
Part 1: 24,576 runs of 200 steps at the policy's concentration and as many at twice it, same starts.  stumble = some 10 steps in a row earning on average
under half the median pay; onset = the first step of the first such ten.  Gain is split into runs without a stumble and the rest.
Part 2: from stumbled runs (first 40 with onset past 60), restart 64 times k steps before onset with fresh acts: chance of a stumble in the next 60 steps.
Guess: stumbles halve at twice the concentration but are under half of the gain; the restart chance is over .5 at k = 5 and under .1 at k = 40.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mujoco import rollout
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import FastEnsAgent
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
torch.cuda.set_per_process_memory_fraction(.12)  # the card is shared
torch.set_grad_enabled(False)
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
args = SimpleNamespace(**ck["args"])
envs = make_training_env(args, "concentration_truth")
agent = FastEnsAgent(envs, args).cuda()
agent.load_state_dict(ck["agent"])
model = envs._bases[0].model
THREADS = 4
norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()


name = f"{ck['global_step'] / 1e6:.2f}M"
dt = 5 * model.opt.timestep


def live(raw, who, c, steps, keep=False):
    """Rewards (steps, runs), and every raw state if kept."""
    N = len(raw)
    state = np.concatenate((np.zeros((N, 1)), raw), 1)
    data, shards, warm = [mujoco.MjData(model) for _ in range(THREADS)], np.array_split(np.arange(N), THREADS), np.zeros((N, model.nv))

    def go(i, ctrl):
        k = shards[i]
        return k, rollout.rollout(model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1), initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k])[0][:, -1]

    pay, seen = np.zeros((steps, N), np.float32), np.zeros((steps, N, 17), np.float32) if keep else None
    with ThreadPoolExecutor(THREADS) as pool:
        for t in range(steps):
            if keep:
                seen[t] = state[:, 1:]
            a, b = agent.policy(norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who))
            u, before = draw(a * c, b * c).double().cpu().numpy(), state[:, 0].copy()
            for k, out in pool.map(go, range(THREADS), [u] * THREADS):
                state[k] = out
            pay[t] = (state[:, 0] - before) / dt - .1 * np.square(u).sum(1)
    return pay, seen


def onset(pay, line):
    s = np.cumsum(np.concatenate((np.zeros((1, pay.shape[1])), pay)), 0)
    low = (s[10:] - s[:-10]) / 10 < line
    return np.where(low.any(0), low.argmax(0), -1)


pick = torch.randperm(len(raw_all), device="cuda")[:2048].repeat(12)
raw, who = raw_all[pick].double().cpu().numpy(), who_all[pick]
c = torch.ones(2 * len(raw), 1, device="cuda")
c[len(raw):] = 2
pay, seen = live(np.concatenate((raw, raw)), who.repeat(2), c, 200, True)
n = len(raw)
line = .5 * np.median(pay[50:, :n])
at, disc = onset(pay, line), args.gamma ** np.arange(200)
start_bad = at == 0
ret = disc @ pay
ok = lambda k: ~start_bad[k]
one, two = slice(0, n), slice(n, 2 * n)
f1, f2 = (((at[k] > 0) & ok(k)).sum() / ok(k).sum() for k in (one, two))
gain = ret[two].mean() - ret[one].mean()
r1, r2 = (ret[k][at[k] < 0].mean() for k in (one, two))
e = lambda f: (f * (1 - f) / n) ** .5
print(f"{name} runs with a stumble in 200 steps: x1 {f1:.4f} +-{e(f1):.4f}, x2 {f2:.4f} +-{e(f2):.4f} (already low at the start: {start_bad.mean():.3f}, left out)")
print(f"{name} gain from x2: {gain:+.1f}; among runs with no stumble {r2 - r1:+.1f}")
late = np.flatnonzero((at[one] > 60))[:40]
for k in (0, 5, 10, 20, 40):
    p, _ = live(np.repeat(seen[at[late] - k, late].astype(np.float64), 64, 0), who[torch.as_tensor(late, device="cuda")].repeat_interleave(64), 1.0, 60)
    x = (onset(p, line) >= 0).reshape(len(late), 64).mean(1)
    print(f"{name} restarted {k:2d} steps before ({len(late)} stumbles): chance of a stumble in 60 steps {x.mean():.2f}, quartiles {np.percentile(x, [25, 50, 75]).round(2)}")
print(f"{name} usual chance in 60 steps: {((at[one] > 60) & (at[one] <= 110)).sum() / (~start_bad[one]).sum():.4f}")
