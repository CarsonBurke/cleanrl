"""Does one belief fitted to lived equations, never to its own guesses, know the critic's error?  Measurement only; no act is chosen by it.

usage: critic_belief.py CHECKPOINT
True Q = saved critic + w . f(s, a), f = 3,000 random cosines, w Gaussian.  Each lived row says  leftover = w . (f(s, a) - gamma E f(s', a')),
both sides unknown together, no target network.  Four sizes (reach over states, reach over acts, height, part f cannot say) and a level's height are set by the evidence of
2,000 of the rows, nothing by hand.  Fitted on 16,000 fresh rows of the policy (64 runs of 250); judged on the states and acts of critic_error.py.
Guess: claimed within 2 times of true for level and for choice at .5M; choice error itself falls by less than a fifth.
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
torch.cuda.set_per_process_memory_fraction(.25)  # the card is shared
torch.set_grad_enabled(False)
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
args = SimpleNamespace(**ck["args"])
envs = make_training_env(args, "concentration_truth")
agent = FastEnsAgent(envs, args).cuda()
agent.load_state_dict(ck["agent"])
model = envs._bases[0].model
S, C, H, THREADS = 512, 16, 400, 4
norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()


def heads(obs, actions):
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    return eval_heads_from_terms(agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32)


name = f"{ck['global_step'] / 1e6:.2f}M"
perm = torch.randperm(len(raw_all), device="cuda")
pick, T, E = perm[:S], 250, 64
N = S * 2 * C + E
who = torch.cat((who_all[pick].repeat(2 * C), who_all[perm[-E:]]))
state = np.concatenate((np.zeros((N, 1)), torch.cat((raw_all[pick].repeat(2 * C, 1), raw_all[perm[-E:]])).double().cpu().numpy()), 1)
data, shards = [mujoco.MjData(model) for _ in range(THREADS)], np.array_split(np.arange(N), THREADS)
warm, ret, dt = np.zeros((N, model.nv)), np.zeros(N), 5 * model.opt.timestep
W = 2 * S  # the first run of each act is read by the critic all along


def go(i, ctrl):
    k = shards[i]
    out, _ = rollout.rollout(model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1), initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k])
    return k, out[:, -1]


rows = []
with ThreadPoolExecutor(THREADS) as pool:
    for t in range(H):
        obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)
        a, b = agent.policy(obs)
        act = draw(a, b)
        if t == 0:
            act[:N - E] = act[:W].repeat(C, 1)
            o_test, a_test = obs[:W], act[:W].clone()
            q0 = heads(o_test, a_test[None])[0].double().mean(-1)
        u, before = act.double().cpu().numpy(), state[:, 0].copy()
        for k, out in pool.map(go, range(THREADS), [u] * THREADS):
            state[k] = out
        rew = (state[:, 0] - before) / dt - .1 * np.square(u).sum(1)
        ret += args.gamma ** t * rew
        if t <= T:
            many = draw(a[-E:], b[-E:], (16,))
            rows.append((obs[-E:], act[-E:], many, heads(obs[-E:], act[None, -E:])[0].mean(-1), heads(obs[-E:], many).mean((0, 2)), torch.as_tensor(rew[-E:], device="cuda")))
obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)[:N - E]
a, b = agent.policy(obs)
end = torch.cat([heads(o, draw(x, y, (8,))).mean((0, 2)) for o, x, y in zip(obs.split(2048), a.split(2048), b.split(2048))])
G = (torch.as_tensor(ret[:N - E], device="cuda") + args.gamma ** H * end.double()).view(C, 2, S)
O, A, M, Q, V, R = (torch.stack(v).double() for v in zip(*rows))
left = (R[:-1] + args.gamma * V[1:] - Q[:-1]).flatten()
F, g = 3000, args.gamma
so, sa = O.flatten(0, 1).std(0).clamp_min(1e-3), A.flatten(0, 1).std(0)
Wo, Wa, ph = torch.randn(17, F, device="cuda", dtype=torch.float64), torch.randn(6, F, device="cuda", dtype=torch.float64), torch.rand(F, device="cuda", dtype=torch.float64) * 6.2832
# log of: reach over states, reach over acts, height, level's height, leftover the features cannot say
h = torch.tensor([1.5, 1.5, 1.0, 3.0, 1.0], device="cuda", dtype=torch.float64, requires_grad=True)


def feats(o, a, h):
    f = torch.cos(o / so @ Wo * (-h[0]).exp() + a / sa @ Wa * (-h[1]).exp() + ph) * (2 / F) ** .5 * h[2].exp()
    return torch.cat((f, h[3].exp().expand(*f.shape[:-1], 1)), -1)


def design(i, h):
    t, e = i // E, i % E
    nxt = feats(O[t + 1, e].expand(16, -1, -1), M[t + 1, :, e].transpose(0, 1), h).mean(0)  # M indexed so is (rows, 16, acts)
    return feats(O[t, e], A[t, e], h) - g * nxt


few, opt = torch.randperm(len(left), device="cuda")[:2000], torch.optim.Adam([h], .1)
with torch.enable_grad():
    for _ in range(70):
        X = design(few, h)
        K = X @ X.mT + ((2 * h[4]).exp() + 1e-6) * torch.eye(len(few), device="cuda", dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        z = torch.linalg.solve_triangular(L, left[few][:, None], upper=False)
        cost = .5 * z.square().sum() + L.diagonal().log().sum()
        opt.zero_grad()
        cost.backward()
        opt.step()
h = h.detach()
P, r = torch.eye(F + 1, device="cuda", dtype=torch.float64), torch.zeros(F + 1, device="cuda", dtype=torch.float64)
noise = (2 * h[4]).exp()
for i in torch.arange(len(left), device="cuda").split(1000):
    X = design(i, h)
    P += X.mT @ X / noise
    r += X.mT @ left[i] / noise
L = torch.linalg.cholesky(P)
w = torch.cholesky_solve(r[:, None], L)[:, 0]
f = feats(o_test.double(), a_test.double(), h)
sd = lambda x: torch.linalg.solve_triangular(L, x.mT, upper=False).square().sum(0).mean().sqrt().item()
q1 = q0 + f @ w
root = lambda x: x.mean().clamp_min(0).sqrt().item()
half = [G[k::2].mean(0) for k in (0, 1)]
err = lambda q: root((q.view(2, S) - half[0]) * (q.view(2, S) - half[1]))
dif = lambda q: q.view(2, S)[0] - q.view(2, S)[1]
derr = lambda q: root((dif(q) - (half[0][0] - half[0][1])) * (dif(q) - (half[1][0] - half[1][1])))
corr = lambda q: torch.corrcoef(torch.stack((dif(q), G.mean(0)[0] - G.mean(0)[1])))[0, 1].item()
print(f"{name} set by evidence: reach states {h[0].exp():.1f}, acts {h[1].exp():.1f} sds, height {h[2].exp():.1f}, level {h[3].exp():.1f}, unsaid {h[4].exp():.2f}; leftover size {root(left.square()):.2f}")
print(f"{name} level: critic's error {err(q0):.1f}; belief's error {err(q1):.1f}, claimed {sd(f):.1f}")
print(f"{name} choice: critic's error {derr(q0):.1f} (corr with truth {corr(q0):.2f}); belief's error {derr(q1):.1f} (corr {corr(q1):.2f}), claimed {sd(f[:S] - f[S:]):.1f}, belief's size {root(dif(q1).square()):.1f}")

# The same belief with no limit on features (exact kernel, same sizes, 8,000 rows, 4 next acts): is false sureness only the features running out?
# Guess: claimed level rises at least 5 times; choice error still does not fall.
del P, L, X
i = torch.randperm(len(left), device="cuda")[:8000]
t, e = i // E, i % E
pts = [(1.0, O[t, e], A[t, e])] + [(-g / 4, O[t + 1, e], M[t + 1, j, e]) for j in range(4)]
coat = lambda o, a: torch.cat((o / so * (-h[0]).exp(), a / sa * (-h[1]).exp()), -1)
pts = [(c, coat(o, a)) for c, o, a in pts]
k = lambda x, y: (2 * h[2]).exp() * torch.exp(-.5 * torch.cdist(x, y).square()) + (2 * h[3]).exp()
K = noise * torch.eye(len(i), device="cuda", dtype=torch.float64)
for c, x in pts:
    for d, y in pts:
        K += c * d * k(x, y)
L = torch.linalg.cholesky(K)
xt = coat(o_test.double(), a_test.double())
Kt = sum(c * k(xt, x) for c, x in pts)
q2 = q0 + Kt @ torch.cholesky_solve(left[i][:, None], L)[:, 0]
v = torch.linalg.solve_triangular(L, Kt.mT, upper=False)
own = (2 * h[2]).exp() + (2 * h[3]).exp()
cross = k(xt[:S], xt[S:]).diagonal()
print(f"{name} no feature limit, level: error {err(q2):.1f}, claimed {(own - v.square().sum(0)).mean().sqrt():.1f}; "
      f"choice: error {derr(q2):.1f} (corr {corr(q2):.2f}), claimed {(2 * (own - cross) - (v[:, :S] - v[:, S:]).square().sum(0)).mean().sqrt():.1f}")
size = left.abs().sort().values.square()
print(f"{name} share of all squared leftover held by the largest 1% of rows: {size[-len(size) // 100:].sum() / size.sum():.2f}; "
      f"share of squared choice held by the top 1% of states: {(lambda x: x[-S // 100:].sum() / x.sum())(dif(q0).mul(0).add(G.mean(0)[0] - G.mean(0)[1]).square().sort().values):.2f}")
