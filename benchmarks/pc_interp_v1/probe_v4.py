"""Is pc_v4's critic right about sigma, about its update and about individual weight draws?  probe_v4.py TAG CHECKPOINT.pt SEED

Every truth value is a simulated 500-step discounted return from states the policy visits, with common random numbers.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_critic_v4 as pc
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)
MODEL = gym.make("HalfCheetah-v4").unwrapped.model
GAMMA, T, N, H = 0.99, 500, 1536, 64
tag, path, seed = sys.argv[1:]
torch.manual_seed(int(seed))
s = torch.load(path, map_location="cuda", weights_only=False)
actor = pc.PerceptronActor(17, 6).cuda()
actor.load_state_dict(s["actor"])
critic = pc.PlainPerceptronCritic(17, 134).cuda()
critic.load_state_dict(s["critic"])
for p in (*actor.parameters(), *critic.parameters()):
    p.requires_grad_(False)
mean, std = (torch.as_tensor(s[k], device="cuda").float() for k in ("obs_mean", "obs_std"))
mus, sigma, SL = [m.detach() for m in actor.mus], actor.sigma.detach(), actor.layer_slices
norm = lambda r: ((r - mean) / std).clamp(-10, 10)  # noqa: E731
aug = lambda h: torch.cat([h, torch.ones_like(h[..., :1])], -1)  # noqa: E731


def forward(W, raw):
    h, us = norm(raw), []
    for w in W:
        us.append(torch.bmm(w, aug(h)[:, :, None])[:, :, 0])
        h = torch.tanh(us[-1])
    return h, torch.cat(us, -1)


def simulate(W, raw0=None, steps=T, keep=0, marks=()):
    n = len(W[0])
    e = HalfCheetahVector(MODEL, n, torch.float64)
    if raw0 is None:
        obs = e.reset(1).clone().float()
    else:
        e.state.zero_()
        e.state[:, 1:18] = raw0.double()
        e.ages.zero_()
        obs = raw0.clone()
    partial = {}
    total, kept, undiscounted = torch.zeros(n, device="cuda", dtype=torch.float64), [], 0.0
    for t in range(steps):
        if keep and t % keep == 0:
            kept.append(obs.clone())
        o, r, _, _ = e.step(forward(W, obs)[0].contiguous())
        obs = o.clone().float()
        total += GAMMA**t * r
        undiscounted = undiscounted + r.mean()
        if t + 1 in marks:
            partial[t + 1] = total.clone()
    if marks:
        return partial
    return (total, torch.cat(kept), float(undiscounted)) if keep else total


def draw(n):
    e = [torch.randn(n // 2, *m.shape, device="cuda") for m in mus]
    return [torch.cat([a, -a]) * (sigma[L] / m.shape[1] ** 0.5)[None, :, None] for a, m, L in zip(e, mus, SL)]


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-12))


def stat(d):
    return [round(float(d.mean()), 2), round(float(d.std() / len(d) ** 0.5), 2)]


def q_of(W, raw):
    x, du, _, _ = actor.compute_local_perturbations(raw, forward(W, raw)[1], mean, std)
    return critic.q_value(x, du)


out = {"tag": tag, "step": s["global_step"], "sigma": [round(float(sigma[L].mean()), 4) for L in SL]}
_, raw_all, ret = simulate([m + d for m, d in zip(mus, draw(256))], steps=1000, keep=5)
out["episode_return"] = ret
raw_all = raw_all[torch.randperm(len(raw_all), device="cuda")]
raw0, xi, base = raw_all[:N], draw(N), [m.expand(N, -1, -1) for m in mus]


def evaluate(plan):  # each entry is (per-layer mean shift, per-layer noise multiplier)
    J, Q = [], []
    for i in range(0, len(plan), 10):
        part = plan[i : i + 10]
        W = [torch.cat([m[None] + D[l] + k[l] * xi[l] for D, k in part]) for l, m in enumerate(mus)]
        raw = raw0.repeat(len(part), 1)
        J += simulate(W, raw).view(-1, N)
        Q += q_of(W, raw).view(-1, N)
    return J, Q


# 1. Noise scale: change in return and in Q against zero noise in the layer(s) being scaled.
zero, plan, names = [0.0, 0.0, 0.0], [([0.0] * 3, [0, 0, 0])], []
for name, on in (("l1", (1, 0, 0)), ("l2", (0, 1, 0)), ("l3", (0, 0, 1)), ("all", (1, 1, 1))):
    for k in (1, 2, 4):
        plan.append((zero, [k * v for v in on]))
        names.append(f"{name} x{k}")
J, Q = evaluate(plan)
out["noise_effect: true [mean, se], critic"] = {n: [stat(J[i + 1] - J[0]), stat(Q[i + 1] - Q[0])] for i, n in enumerate(names)}
out["Q_level_vs_truth_across_states"] = [round(corr(J[0], Q[0]), 3), float(J[0].mean()), float(Q[0].mean())]

# 2. Ranking weight draws from the same state, at the sigma in use and at larger ones.
B, P = 128, 48
eps = draw(2 * P * B)
raw_rep = raw_all[N : N + B].repeat(2 * P, 1)
out["draws"] = {}
for k in (1, 4):
    W = [m + k * e for m, e in zip(mus, eps)]
    odd = lambda z: (lambda o: o - o.mean(0))((lambda y: (y[0] - y[1]) / 2)(z.view(2, P, B)))  # noqa: E731, B023
    v, q = simulate(W, raw_rep, marks=(5, 15, 50, 500)), odd(q_of(W, raw_rep))
    # Control: the same draws from almost the same state. Its correlation bounds what any critic of (s, W) could reach.
    again = simulate(W, raw_rep + 1e-3 * std * torch.randn_like(raw0[:B]).repeat(2 * P, 1), marks=(5, 15, 50, 500))
    out["draws"][f"x{k} critic corr by horizon"] = [round(corr(odd(z), q), 3) for z in v.values()]
    out["draws"][f"x{k} repeat corr by horizon"] = [round(corr(odd(z), odd(again[t])), 3) for t, z in v.items()]
    out["draws"][f"x{k} std true, std critic"] = [round(float(odd(v[500]).std()), 2), round(float(q.std()), 2)]
out["draws"]["corr standard error"] = round((B * (P - 1)) ** -0.5, 3)
out["sigma_td"] = round(float(s["tracker"]["td_mse_ema"]) ** 0.5, 2)

# 3. The mean update: learned credit against the critic's own output credit sent through the actor.
x = norm(raw_all[:8192])
g, _, _, mc, _ = pc.compute_detached_actor_gradients(actor, critic, x, actor_eval_pairs=8)
scale = mc["base_scale"]


def shifted(du):
    h1 = torch.tanh(mc["u_bars"][0] + du[:, SL[0]])
    h2 = torch.tanh(aug(h1) @ mus[1].T + du[:, SL[1]])
    return torch.cat([torch.zeros_like(du[:, : 2 * H]), aug(h2) @ mus[2].T + du[:, SL[2]] - mc["u_bars"][2]], -1)


gb = torch.zeros_like(g)
for z in torch.randn(8, *g.shape, device="cuda"):
    for sign in (1, -1):
        du = (sign * scale * z).requires_grad_(True)
        gb += torch.autograd.grad(critic.q_value(x, shifted(du)).sum(), du)[0] / 16


def step(credit, layers=(0, 1, 2)):
    credit = credit.clone()
    for l in range(3):
        if l not in layers:
            credit[:, SL[l]] = 0
    i = pc.solve_joint_natural_step(mc["h_augs"], credit, torch.zeros_like(sigma), mc["var_u"], SL, mc["r_layers"], sigma, actor_kl_target=0.09)
    return [(e * d).float() for e, d in zip(i["etas"], i["d_mats"])], [round(v / 0.09, 3) for v in i["proposed_kl_mu"]]


cand, out["kl_share"] = {}, {}
for name, args in {"learned": (g,), "backprop": (gb,), "learned hidden": (g, (0, 1)), "backprop hidden": (gb, (0, 1)),
                   "output only": (g, (2,)), "random": (torch.randn_like(g) * g.std(0),)}.items():
    cand[name], out["kl_share"][name] = step(*args)
out["cos_with_backprop_l1_l2"] = [round(float(torch.cosine_similarity(g[:, L].flatten(), gb[:, L].flatten(), 0)), 3) for L in SL[:2]]
plan, names = [(zero, [1, 1, 1])], []
for name, D in cand.items():
    for k in (1, 5, 20):
        for sign in (1, -1):
            plan.append(([sign * k * d for d in D], [1, 1, 1]))
        names.append(f"{name} x{k}")
J, Q = evaluate(plan)
out["update: gain, odd part, critic's predicted gain"] = {
    n: [stat(J[1 + 2 * i] - J[0]), stat((J[1 + 2 * i] - J[2 + 2 * i]) / 2), stat(Q[1 + 2 * i] - Q[0])[0]] for i, n in enumerate(names)}
text = json.dumps(out, indent=1).replace("\n   ", " ").replace("\n  ]", " ]")
(Path(__file__).parent / "results" / f"v4_{tag}_s{seed}.json").write_text(json.dumps(out, indent=1))
print(text)
