"""Is a saved policy's concentration justified, and can a slope/curvature test on its own actions tell?  Measurement only.

usage: concentration_truth.py CHECKPOINT
Truth: keep each Beta's mean, multiply its concentration by c, run in MuJoCo from the same visited states (discounted return, paired by start).
Test (z = (a - mean) / sd, A = Q - V):  g1 = Cov(A, z),  g2 = -Cov(A, z^2 - 1),  charge = g1^2 / (g1^2 + max(0, g2)^2).
For A quadratic in one action, g1 / g2 is the distance from the mean to the peak in sds, and -g2 is the ordinary policy gradient for log sd.
Both are taken per state (regression over 192 draws, critic heads) and pooled over the rollout (one action a state, as a PPO batch would).
Guesses: pooled |g1| under a fifth of the per-state one; sharpening (c=2) truly raises return at .5M and does nothing clear by 5M.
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
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import FastEnsAgent, eval_heads_from_terms, precompute_ensemble_state_terms
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
torch.set_grad_enabled(False)
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
args = SimpleNamespace(**ck["args"])
envs = make_training_env(args, "concentration_truth")
agent = FastEnsAgent(envs, args).cuda()
agent.load_state_dict(ck["agent"])
model = envs._bases[0].model
SCALES, S, H, D, THREADS = (1.0, 1.0, 0.25, 0.5, 2.0, 4.0), 768, 400, 192, 4
norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()


def heads(obs, actions):
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    return eval_heads_from_terms(agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32)


G1, G2, P = [], [], []
for i in torch.arange(len(raw_all), device="cuda").split(512):
    obs = norm(raw_all[i], who_all[i])
    a, b = agent.policy(obs)
    mean, sd = 2 * a / (a + b) - 1, 2 * (a * b / ((a + b).square() * (a + b + 1))).sqrt()
    act = draw(a, b, (D,))
    z = (act - mean) / sd
    q = heads(obs, act)  # draws, states, heads
    X = torch.cat((torch.ones_like(z[..., :1]), z, z.square() - 1), -1).transpose(0, 1).double()
    w = torch.linalg.solve(X.mT @ X, X.mT @ q.transpose(0, 1).double())
    # regression slopes to covariances for near-normal z: Var z = 1, Var(z^2 - 1) = 2
    G1.append(w[:, 1:7]), G2.append(-2 * w[:, 7:])
    P.append((z[0], (q[0] - q.mean(0)).mean(-1)))
g1, g2 = torch.cat(G1), torch.cat(G2)  # states, dims, heads
m1, m2 = g1.mean(-1), g2.mean(-1)
charge = lambda x, y: x.square() / (x.square() + y.clamp_min(0).square())
agree = lambda g: (g.sign().sum(-1).abs() == g.shape[-1]).double().mean().item()
z, A = torch.cat([p[0] for p in P]).double(), torch.cat([p[1] for p in P]).double()
p1, p2 = (A[:, None] * z).mean(0), -(A[:, None] * (z.square() - 1)).mean(0)
se1, se2 = ((A[:, None] * f).std(0) / len(A) ** .5 for f in (z, z.square() - 1))
name = f"{ck['global_step'] / 1e6:.2f}M"
alpha, beta = agent.policy(norm(raw_all, who_all))
print(f"{name} concentration {(alpha + beta).mean():.0f}")
print(f"{name} per state: charge mean {charge(m1, m2).mean():.2f}; |g1/g2| median {(m1 / m2).abs().median():.2f} sds; g2<=0 in {(m2 <= 0).double().mean():.2f}; "
      f"all heads agree on sign of g1 {agree(g1):.2f}, g2 {agree(g2):.2f}")
print(f"{name} pooled: charge by action {charge(p1, p2).cpu().numpy().round(2)}; |g1| pooled / per state {(p1.abs().mean() / m1.abs().mean()):.3f}; "
      f"g1 in standard errors {(p1 / se1).cpu().numpy().round(1)}, g2 {(p2 / se2).cpu().numpy().round(1)}; true pooled g2 {m2.mean(0).cpu().numpy().round(4)} vs seen {p2.cpu().numpy().round(4)}")

pick = torch.randperm(len(raw_all), device="cuda")[:S]
R = len(SCALES)
N, who = R * S, who_all[pick].repeat(R)
c = torch.tensor(SCALES, device="cuda").repeat_interleave(S)[:, None]
state = np.concatenate((np.zeros((N, 1)), raw_all[pick].repeat(R, 1).double().cpu().numpy()), 1)
data, shards = [mujoco.MjData(model) for _ in range(THREADS)], np.array_split(np.arange(N), THREADS)
warm, ret, dt = np.zeros((N, model.nv)), np.zeros(N), 5 * model.opt.timestep


def go(i, ctrl):
    k = shards[i]
    out, _ = rollout.rollout(model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1), initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k])
    return k, out[:, -1]


with ThreadPoolExecutor(THREADS) as pool:
    for t in range(H):
        a, b = agent.policy(norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who))
        act = draw(a * c, b * c).double().cpu().numpy()
        before = state[:, 0].copy()
        for k, out in pool.map(go, range(THREADS), [act] * THREADS):
            state[k] = out
        ret += args.gamma ** t * ((state[:, 0] - before) / dt - .1 * np.square(act).sum(1))
ret = ret.reshape(R, S)
ref = ret[:2].mean(0)
print(f"{name} truth: return {ref.mean():.0f}; change with concentration " + ", ".join(
    f"x{s:g}: {(r - ref).mean():+.1f} +-{(r - ref).std() / S ** .5:.1f}" for s, r in zip(SCALES[2:], ret[2:]))
      + f"; same again {(ret[0] - ret[1]).mean():+.1f} +-{(ret[0] - ret[1]).std() / S ** .5:.1f}")
