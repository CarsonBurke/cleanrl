"""Does the critic's predicted policy gain match simulated return?

usage: critic_truth.py CHECKPOINT [--starts 768] [--horizon 400]
Policies: the actor before its last step (the reference), the accepted step at several scales (negative = reversed), and +- random head-layer
directions at a fixed KL from the reference. Each runs in MuJoCo from the same visited states. For policy p:
  real       discounted return of p minus the reference's, paired by start state
  predicted  sum_t gamma^t [Q(s_t, p) - Q(s_t, ref)] along p's own trajectory; equals `real` if Q is the reference's
             true value (performance-difference lemma)
  local      the same Q difference at the start states / (1 - gamma): what the actor step maximizes
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mujoco import rollout
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import exact_beta_kl_dimensions, make_training_env
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import FastEnsAgent, eval_heads_from_terms, precompute_ensemble_state_terms
from cleanrl.shared.runtime import configure_runtime

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--starts", type=int, default=768)
parser.add_argument("--horizon", type=int, default=400)
parser.add_argument("--directions", type=int, default=4)
parser.add_argument("--kl", type=float, default=0.1)
parser.add_argument("--q-every", type=int, default=10)
parser.add_argument("--reference-copies", type=int, default=4)
opt = parser.parse_args()

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
ckpt = torch.load(opt.checkpoint, map_location="cuda", weights_only=False)
args = SimpleNamespace(**ckpt["args"])
envs = make_training_env(args, "critic_truth")
agent = FastEnsAgent(envs, args).cuda()
agent.load_state_dict(ckpt["agent"])
model = envs._bases[0].model
FRAME_SKIP, DT, GAMMA = 5, 5 * model.opt.timestep, args.gamma
rng = torch.randperm(len(ckpt["raw_observations"]), device="cuda")[: opt.starts]
raw0, owner0 = ckpt["raw_observations"][rng].float(), ckpt["env_ids"][rng].flatten().long()
parameters = list(agent.actor.parameters())
new = [p.detach().clone() for p in parameters]
ref = [w.float() for w in ckpt["actor_before_step"]]


def normalize(raw, owner):
    return ((raw - ckpt["obs_means"][owner]) / ckpt["obs_scales"][owner]).clamp(-10.0, 10.0)


@torch.no_grad()
def law(weights, obs):
    for p, w in zip(parameters, weights):
        p.copy_(w)
    return agent.policy(obs)


@torch.no_grad()
def q_value(obs, alpha, beta, draws=16):
    """Head-mean Q at Beta draws, per state."""
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    actions = 2 * Beta(alpha, beta).sample((draws,)).clamp(1e-6, 1 - 1e-6) - 1
    return eval_heads_from_terms(
        agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32
    ).mean((0, 2))


obs0 = normalize(raw0, owner0)
law_ref = law(ref, obs0)
kl = lambda w: exact_beta_kl_dimensions(*law_ref, *law(w, obs0)).sum(-1).mean().item()  # noqa: E731
policies = {"reference": ref}
for scale in (-0.5, 0.125, 0.25, 0.5, 1.0, 2.0):
    policies[f"step x{scale}"] = [a + scale * (b - a) for a, b in zip(ref, new)]
for k in range(opt.directions):
    noise = [torch.randn_like(ref[4]) * ref[4].std(), torch.randn_like(ref[5]) * ref[5].std()]
    for sign in (1, -1):
        make = lambda s: ref[:4] + [ref[4] + s * sign * noise[0], ref[5] + s * sign * noise[1]] + ref[6:]  # noqa: E731
        lo, hi = 0.0, 1.0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if kl(make(mid)) < opt.kl else (lo, mid)
        policies[f"random {'+-'[sign < 0]}{k}"] = make(lo)
kls = {name: kl(w) for name, w in policies.items()}
runs = [(name, w) for name, w in policies.items() for _ in range(opt.reference_copies if name == "reference" else 2 if name.startswith("step") else 1)]

S, N = opt.starts, opt.starts * len(runs)
raw, owner = raw0.repeat(len(runs), 1), owner0.repeat(len(runs))
state = np.concatenate((np.zeros((N, 1)), raw.double().cpu().numpy()), 1)
threads = len(os.sched_getaffinity(0))
data = [mujoco.MjData(model) for _ in range(threads)]
shards = np.array_split(np.arange(N), threads)
warm = np.zeros((N, model.nv))


def simulate(i, ctrl):
    rows = shards[i]
    out, _ = rollout.rollout(model, data[i], state[rows], np.repeat(ctrl[rows, None], FRAME_SKIP, 1), initial_time=np.zeros((len(rows), 1)), initial_warmstart=warm[rows])
    return rows, out[:, -1]


returns, predicted = np.zeros(N), torch.zeros(N, device="cuda")
local, reward_sum = [], np.zeros(N)
with ThreadPoolExecutor(threads) as pool:
    for t in range(opt.horizon):
        obs = normalize(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), owner)
        laws = [law(w, obs[i * S : (i + 1) * S]) for i, (_, w) in enumerate(runs)]
        alpha, beta = (torch.cat(x) for x in zip(*laws))
        if t % opt.q_every == 0:
            r_alpha, r_beta = law(ref, obs)
            weight = sum(GAMMA ** (t + j) for j in range(opt.q_every))
            diff = torch.cat([q_value(o, a, b) - q_value(o, ra, rb) for o, a, b, ra, rb in zip(*(x.split(4096) for x in (obs, alpha, beta, r_alpha, r_beta)))])
            predicted += weight * diff
            if t == 0:
                local = diff / (1 - GAMMA)
        action = (2 * Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6) - 1).double().cpu().numpy()
        before = state[:, 0].copy()
        for rows, out in pool.map(simulate, range(threads), [action] * threads):
            state[rows] = out
        reward = (state[:, 0] - before) / DT - 0.1 * np.square(action).sum(1)
        returns += GAMMA**t * reward
        reward_sum += reward

per = lambda x: np.asarray(x.cpu() if torch.is_tensor(x) else x, dtype=np.float64).reshape(len(runs), S)  # noqa: E731
returns, predicted, local, reward_sum = map(per, (returns, predicted, local, reward_sum))
c = opt.reference_copies
base = returns[:c].mean(0)
with torch.no_grad():
    q0 = q_value(obs0, *law(ref, obs0)).double().cpu().numpy()
tail = GAMMA**opt.horizon
print(f"{opt.checkpoint.name}: reward/step {reward_sum[:c].mean() / opt.horizon:.2f}; reference return over {opt.horizon} steps {base.mean():.1f}, "
      f"/(1-gamma^H) {base.mean() / (1 - tail):.1f}, critic Q {q0.mean():.1f}, per-state corr {np.corrcoef(q0, base)[0, 1]:.2f}; trainer's Q gain {ckpt['estimated_q_gain']:.4f}")
rows = []
names = np.array([name for name, _ in runs])
for name in list(policies)[1:]:
    i = names == name
    gain, pred = returns[i].mean(0) - base, predicted[i].mean(0)
    rows.append(dict(policy=name, kl=kls[name], real=gain.mean(), sem=gain.std(ddof=1) / S**0.5, predicted=pred.mean(),
                     predicted_sem=pred.std(ddof=1) / S**0.5, local=local[i].mean()))
    print("  {policy:12s} KL {kl:7.3f}  real {real:8.1f} +- {sem:5.1f}   predicted {predicted:8.1f} +- {predicted_sem:4.1f}   local {local:8.1f}".format(**rows[-1]))
noise = [r for r in rows if r["policy"].startswith("random")]
x, y, e = (np.array([r[k] for r in noise]) for k in ("predicted", "real", "sem"))
print(f"random directions: corr(real, predicted) {np.corrcoef(x, y)[0, 1]:.2f}, slope {np.cov(x, y)[0, 1] / x.var(ddof=1):.2f}, real spread {y.std(ddof=1):.1f} (noise {np.sqrt((e**2).mean()):.1f}), better than reference by > 2 sem: {(y > 2 * e).sum()}/{len(y)}")
Path(opt.checkpoint.with_suffix(".truth.json")).write_text(json.dumps(dict(rows=rows, q0=q0.mean(), reference=base.mean(), tail=tail)))
envs.close()
