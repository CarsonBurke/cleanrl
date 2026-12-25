"""Which part of the critic's form costs policy-gradient quality? Refit critics on one frozen replay, score in MuJoCo.

usage: critic_forms.py SNAPSHOT.pt ARM   (snapshot from snapshot.py; writes results/forms/<snapshot>_<arm>.json)

ARM = <input>_<form>_<target>
  input   du: 134 local perturbations   a: executed action   adu: both
  form    split: V(s) + g(s).c + q(s,c) - q(s,0), pc_v1's critic   mono: q(s,c) alone, as in QSD
  target  traj: next action/perturbation the trajectory really had   fresh: resampled from the current policy, as in QSD
du_split_traj is pc_v1. a_mono_fresh is QSD's setup without its ensemble. Every arm shares width, optimizer, data and step count.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch
import torch.nn.functional as F

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_critic_v1 as pc
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

path, arm = Path(sys.argv[1]), sys.argv[2]
inputs, form, target_kind = arm.split("_")
STEPS, BATCH, GAMMA, H = 8000, 1024, 0.99, 64
LAYERS = (slice(0, H), slice(H, 2 * H), slice(2 * H, 2 * H + 6))
configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
s = torch.load(path, map_location="cuda", weights_only=False)
actor = pc.PerceptronActor(17, 6).cuda()
actor.load_state_dict(s["actor"])
actor.requires_grad_(False)
mus, sigma, frame = [m.detach() for m in actor.mus], actor.sigma.detach(), (s["obs_mean"], s["obs_std"])
norm = lambda r: ((r - frame[0]) / frame[1]).clamp(-10, 10)  # noqa: E731
aug = lambda h: torch.cat([h, torch.ones_like(h[..., :1])], -1)  # noqa: E731


def act(x, du):
    """Real actor under local perturbations; differentiable in du."""
    h = torch.tanh(aug(x) @ mus[0].T + du[:, LAYERS[0]])
    h = torch.tanh(aug(h) @ mus[1].T + du[:, LAYERS[1]])
    return torch.tanh(aug(h) @ mus[2].T + du[:, LAYERS[2]])


def ctrl(a, du, scale):
    one = torch.ones_like(a)
    return {"du": (du, scale), "a": (a, one), "adu": (torch.cat([a, du], -1), torch.cat([one, scale], -1))}[inputs]


def value(net, x, c, sc):
    if form == "split":
        q, _, _, _, _, z = net.forward_full(x, c, sc)
        return q, z
    zs = net.encode_state(x)
    z = net.encode_perturbation(zs, c / sc)
    return net._q_nl_raw(x, c / sc, z, zs), z


r = {k: v.float() for k, v in s["replay"].items()}
with torch.no_grad():
    parts = []
    for raw, u in ((r["raw_obs"], r["u_exec"]), (r["raw_next"], r["u_next"])):
        x, du, sc, _ = actor.compute_local_perturbations(raw, u, *frame)
        parts.append((x, torch.tanh(u[:, LAYERS[2]]), du, sc))
(x, a, du, sc), (x2, a2, du2, sc2) = parts
c, csc = ctrl(a, du, sc)
c2, csc2 = ctrl(a2, du2, sc2)
fresh_scale = actor.forward_mean_detached(x2)["scale_u"]
net, target = (pc.PerceptronAdvantageCritic(17, c.shape[1]).cuda() for _ in range(2))
target.load_state_dict(net.state_dict())
target.requires_grad_(False)
opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5, fused=True)


def loss_fn(x, c, csc, x2, c2, csc2, rew, term):
    with torch.no_grad():
        y = rew + GAMMA * (1 - term) * value(target, x2, c2, csc2)[0]
        z2 = net.encode_state(x2)
    q, z = value(net, x, c, csc)
    hat_z, hat_c = net.predict_aux(z, z2)
    aux = F.mse_loss(hat_z, z2) + F.mse_loss(hat_c, c2 / csc2)
    return F.huber_loss(q, y) + aux, (y - q).detach()


step_loss = torch.compile(loss_fn)
params, tparams = list(net.parameters()), list(target.parameters())
td = torch.zeros((), device="cuda")
for i in range(STEPS):
    j = torch.randint(len(x), (BATCH,), device="cuda")
    n2 = c2[j], csc2[j]
    if target_kind == "fresh":
        d = fresh_scale[j] * torch.randn(BATCH, 134, device="cuda")
        n2 = ctrl(act(x2[j], d), d, fresh_scale[j])
    loss, err = step_loss(x[j], c[j], csc[j], x2[j], *n2, r["rew"][j], r["term"][j])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 10.0, foreach=True)
    opt.step()
    torch._foreach_lerp_(tparams, params, 0.005)
    if i >= STEPS - 500:
        td += err.square().mean() / 500
net.requires_grad_(False)
out = {"snapshot": path.stem, "arm": arm, "td_rms": float(td.sqrt())}

# Critic decomposition over states and current-policy noise.
raw_all = s["raw_obs"].float()
X = norm(raw_all)
mc = actor.forward_mean_detached(X)
SC = mc["scale_u"]


def q_of(x, d, sc):
    return value(net, x, *ctrl(act(x, d), d, sc))[0]


noise_q = torch.stack([q_of(X, SC * torch.randn_like(SC), SC) for _ in range(32)])
out["std_over_states"] = float(noise_q.mean(0).std())
out["std_over_noise"] = float(noise_q.std(0).square().mean().sqrt())
if form == "split":
    v = net.state_value(X)
    out["V_minus_mean_Q"] = {"mean": float((v - noise_q.mean(0)).mean()), "std": float((v - noise_q.mean(0)).std())}

# Smoothed per-perceptron credit (through the real actor wherever the critic sees the action), then the trainer's own solver.
g = torch.zeros_like(SC)
for _ in range(16):
    z = torch.randn_like(SC)
    for sign in (1, -1):
        d = (sign * SC * z).requires_grad_()
        g += torch.autograd.grad(q_of(X, d, SC).sum(), d)[0] / 32
D, eta, _, _ = pc.solve_layer_natural_steps(mc["h_augs"], g, mc["var_u"], actor.layer_slices, r_layers=mc["r_layers"], sigma=mc["sigma"])
D = [(e * d).float() for e, d in zip(eta, D)]

MODEL = gym.make("HalfCheetah-v4").unwrapped.model


def rollout(raw0, W, horizon=500):
    e = HalfCheetahVector(MODEL, len(raw0), torch.float64)
    e.state.zero_()
    e.state[:, 1:18] = raw0.double()
    e.ages.zero_()
    obs, total = raw0.clone(), torch.zeros(len(raw0), device="cuda", dtype=torch.float64)
    for t in range(horizon):
        h = norm(obs)
        for w in W:
            h = torch.tanh(torch.bmm(w, aug(h)[:, :, None])[:, :, 0])
        o, rew, _, _ = e.step(h.contiguous())
        obs = o.clone()
        total += GAMMA**t * rew
    return total


fan = (18, 65, 65)
sample = lambda n: [torch.randn(n, *m.shape, device="cuda") * (sigma[L] / d**0.5)[None, :, None] for m, L, d in zip(mus, LAYERS, fan)]  # noqa: E731
gen_state = torch.cuda.get_rng_state()
torch.manual_seed(2)  # same start states and weight draws for every arm
N = 4096
raw0 = raw_all[torch.randperm(len(raw_all), device="cuda")[:N]]
noise = [torch.cat([w, -w]) for w in sample(N // 2)]
plan = [("all", (0, 1, 2)), ("l1", (0,)), ("l2", (1,)), ("l3", (2,))]
out["gain"] = {}
for name, on in plan:
    W = [torch.cat([m + sign * 4 * D[l] * (l in on) + noise[l] for sign in (1, -1)]) for l, m in enumerate(mus)]
    up, down = rollout(raw0.repeat(2, 1), W).view(2, N)
    diff = (up - down) / 2
    out["gain"][name] = [round(float(diff.mean()), 2), round(float(diff.std() / N**0.5), 2)]

# Per-draw accuracy: predicted vs simulated return difference between +W and -W, within state.
B, P = 256, 32
raw = raw_all[:: len(raw_all) // B][:B].repeat(2 * P, 1)
dW = [torch.cat([w, -w]) for w in sample(P * B)]
W = [m + w for m, w in zip(mus, dW)]
hs = norm(raw)
us = []
for w in W:
    us.append(torch.bmm(w, aug(hs)[:, :, None])[:, :, 0])
    hs = torch.tanh(us[-1])
xx, dd, ss, _ = actor.compute_local_perturbations(raw, torch.cat(us, -1), *frame)
pred, true = value(net, xx, *ctrl(hs, dd, ss))[0].double(), rollout(raw, W)
odd = lambda v: (lambda o: (o - o.mean(0)).flatten())(v.view(2, P, B)[0] - v.view(2, P, B)[1])  # noqa: E731
level = lambda v: v.view(2 * P, B).mean(0)  # noqa: E731
pear = lambda p, q: float(torch.corrcoef(torch.stack([p, q]))[0, 1])  # noqa: E731
out["corr_draws"] = round(pear(odd(pred), odd(true)), 3)
out["corr_states"] = round(pear(level(pred), level(true)), 3)
out["true_std_over_draws"] = float(true.view(2 * P, B).std(0).mean())
dest = Path(__file__).parent / "results/forms"
dest.mkdir(parents=True, exist_ok=True)
(dest / f"{path.stem}_{arm}.json").write_text(json.dumps(out))
print(json.dumps(out), flush=True)
