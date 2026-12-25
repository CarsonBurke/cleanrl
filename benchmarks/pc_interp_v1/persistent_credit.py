"""Is persistent weight credit worth having? True-physics ceiling against local dQ/da, on one frozen replay.

usage: persistent_credit.py SNAPSHOT.pt [hold|once|model]   (writes results/persistent/<snapshot>[_<part>].json)

W -> action is known, so credit for a weight draw held for h steps needs dynamics, not a critic over perturbations:
  J_h(W) = sum_{t<h} gamma^t r_t + gamma^h Q(s_h, a), a from the current policy with fresh noise.
Arms are update directions, all put through one natural-gradient solve at one KL and scored by simulated return:
  local     dQ/da through the actor (the 6D baseline)
  es_h0     the same objective estimated by weight perturbation, which prices the estimator's own noise
  es_h{h}   J_h with the draw held for h steps in the real simulator
  random    control
Parts, sharing critic seed, start states and scoring draws:
  hold   the arms above
  once   the draw acts for one step, then the current policy with fresh noise: real h-step values without persistence
  model  the draw is held, but in a dynamics ensemble fitted to the same replay instead of the simulator
The critic is critic_forms' best arm, a_mono_fresh.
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

path, part = Path(sys.argv[1]), (sys.argv[2:] or ["hold"])[0]
STEPS, BATCH, GAMMA, H, KL = 8000, 1024, 0.99, 64, 0.03
MARKS, CHUNKS, PAIRS = (1, 5, 15, 50), 16, 32768
SCALES, N = (4, 12), 8192
LAYERS, FAN = (slice(0, H), slice(H, 2 * H), slice(2 * H, 2 * H + 6)), (18, 65, 65)
configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
s = torch.load(path, map_location="cuda", weights_only=False)
actor = pc.PerceptronActor(17, 6).cuda()
actor.load_state_dict(s["actor"])
actor.requires_grad_(False)
mus, sigma, frame = [m.detach() for m in actor.mus], actor.sigma.detach(), (s["obs_mean"], s["obs_std"])
norm = lambda r: ((r - frame[0]) / frame[1]).clamp(-10, 10)  # noqa: E731
aug = lambda h: torch.cat([h, torch.ones_like(h[..., :1])], -1)  # noqa: E731
MODEL = gym.make("HalfCheetah-v4").unwrapped.model


def act(x, du):
    h = torch.tanh(aug(x) @ mus[0].T + du[:, LAYERS[0]])
    h = torch.tanh(aug(h) @ mus[1].T + du[:, LAYERS[1]])
    return torch.tanh(aug(h) @ mus[2].T + du[:, LAYERS[2]])


def act_w(x, W):
    for w in W:
        x = torch.tanh(torch.bmm(w, aug(x)[:, :, None])[:, :, 0])
    return x


def value(net, x, a):
    zs = net.encode_state(x)
    z = net.encode_perturbation(zs, a)
    return net._q_nl_raw(x, a, z, zs), z


# Critic: a_mono_fresh.
r = {k: v.float() for k, v in s["replay"].items()}
with torch.no_grad():
    x, a = norm(r["raw_obs"]), torch.tanh(r["u_exec"][:, LAYERS[2]])
    x2, a2 = norm(r["raw_next"]), torch.tanh(r["u_next"][:, LAYERS[2]])
    scale2 = actor.forward_mean_detached(x2)["scale_u"]
net, target = (pc.PerceptronAdvantageCritic(17, 6).cuda() for _ in range(2))
target.load_state_dict(net.state_dict())
target.requires_grad_(False)
opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5, fused=True)


def loss_fn(x, a, x2, a_fresh, a2, rew, term):
    with torch.no_grad():
        y = rew + GAMMA * (1 - term) * value(target, x2, a_fresh)[0]
        z2 = net.encode_state(x2)
    q, z = value(net, x, a)
    hat_z, hat_a = net.predict_aux(z, z2)
    return F.huber_loss(q, y) + F.mse_loss(hat_z, z2) + F.mse_loss(hat_a, a2)


step_loss = torch.compile(loss_fn)
params, tparams = list(net.parameters()), list(target.parameters())
for _ in range(STEPS):
    j = torch.randint(len(x), (BATCH,), device="cuda")
    with torch.no_grad():
        fresh = act(x2[j], scale2[j] * torch.randn(BATCH, 134, device="cuda"))
    loss = step_loss(x[j], a[j], x2[j], fresh, fresh, r["rew"][j], r["term"][j])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 10.0, foreach=True)
    opt.step()
    torch._foreach_lerp_(tparams, params, 0.005)
net.requires_grad_(False)

raw_all = s["raw_obs"].float()
X = norm(raw_all)
mc = actor.forward_mean_detached(X)
SC, unit = mc["scale_u"], [sigma[L][:, None] / d**0.5 for L, d in zip(LAYERS, FAN)]


def solve(G):
    """Per-layer natural step with KL/3 each, as in the trainer's solver, from a weight-space gradient."""
    out = []
    for g, h, rl, L in zip(G, mc["h_augs"], mc["r_layers"], LAYERS):
        h, var = h.double(), mc["var_u"][:, L].double()
        hw = h / rl.double().clamp_min(1e-6)
        C = hw.T @ hw / len(h)
        C += (1e-3 * C.trace() / len(C)).clamp_min(1e-4) * torch.eye(len(C), device="cuda", dtype=torch.float64)
        d = sigma[L].double().square()[:, None] * torch.cholesky_solve(g.double().T, torch.linalg.cholesky(C)).T
        d *= (KL / 3 / (0.5 * ((h @ d.T).square() / var).sum(-1).mean())).sqrt()
        out.append(d.float())
    return out


if part == "model":
    # Five members, each on its own (environment, rollout)-agnostic bootstrap; residual next observation and reward.
    M, WIDTH = 5, 512
    dy = torch.cat([r["raw_next"] - r["raw_obs"], r["rew"].view(-1, 1)], -1)
    inp = torch.cat([x, a], -1)
    dy_mean, dy_std = dy.mean(0), dy.std(0) + 1e-6
    held = torch.rand(len(x), device="cuda") < 0.05
    train_rows = (~held).nonzero()[:, 0]
    boot = train_rows[torch.randint(len(train_rows), (M, len(train_rows)), device="cuda")]
    dims = (23, WIDTH, WIDTH, 18)
    dyn = [torch.nn.Parameter(torch.randn(M, i, o, device="cuda") / i**0.5) for i, o in zip(dims, dims[1:])]
    dyn_b = [torch.nn.Parameter(torch.zeros(M, 1, o, device="cuda")) for o in dims[1:]]

    def predict(z):  # (M, n, 23) -> (M, n, 18), standardized
        for k, (w, b) in enumerate(zip(dyn, dyn_b)):
            z = torch.baddbmm(b, z, w)
            z = F.silu(z) if k < 2 else z
        return z

    dyn_opt = torch.optim.Adam([*dyn, *dyn_b], lr=1e-3, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(dyn_opt, STEPS)
    fit = torch.compile(lambda z, y: (predict(z) - y).square().mean((1, 2)).sum())
    for _ in range(STEPS):
        j = boot.gather(1, torch.randint(boot.shape[1], (M, 512), device="cuda"))
        dyn_opt.zero_grad(set_to_none=True)
        fit(inp[j], (dy[j] - dy_mean) / dy_std).backward()
        dyn_opt.step()
        sched.step()
    with torch.no_grad():
        err = predict(inp[held].expand(M, -1, -1)).mean(0) - (dy[held] - dy_mean) / dy_std
        model_r2 = [round(1 - float(v), 3) for v in err.square().mean(0)]


def imagine(raw, W, marks):
    """simulate() in the learned ensemble; each start keeps one member for the whole rollout, shared by its pair."""
    n = len(raw) // M // 2 * M  # pairs per rollout, a multiple of M
    obs, total, seen = raw.clone(), torch.zeros(len(raw), device="cuda", dtype=torch.float64), {}
    lo, hi = x.amin(0), x.amax(0)
    order = torch.arange(len(raw), device="cuda").view(2, -1)[:, :n].reshape(2, M, -1).transpose(0, 1).reshape(M, -1)
    for t in range(max(marks)):
        xo = norm(obs)
        z = torch.cat([xo, act_w(xo, W)], -1)[order]
        d = predict(z) * dy_std + dy_mean
        step = torch.zeros(len(raw), 18, device="cuda")
        step[order.flatten()] = d.flatten(0, 1)
        obs = ((norm(obs + step[:, :17])).clamp(lo, hi) * frame[1] + frame[0]).float()
        total += GAMMA**t * step[:, 17].double()
        if t + 1 in marks:
            seen[t + 1] = (total.clone(), obs.clone())
    return total, seen


def simulate(raw, W, horizon, marks=(), hold=None):
    e = HalfCheetahVector(MODEL, len(raw), torch.float64)
    e.state.zero_()
    e.state[:, 1:18] = raw.double()
    e.ages.zero_()
    obs, total, seen = raw.clone(), torch.zeros(len(raw), device="cuda", dtype=torch.float64), {}
    for t in range(horizon):
        xo = norm(obs)
        if hold is None or t < hold:
            u = act_w(xo, W)
        else:  # current policy, noise shared within the pair
            sc = actor.forward_mean_detached(xo)["scale_u"]
            u = act(xo, sc * torch.randn(len(raw) // 2, 134, device="cuda").repeat(2, 1))
        o, rew, _, _ = e.step(u.contiguous())
        obs = o.clone()
        total += GAMMA**t * rew
        if t + 1 in marks:
            seen[t + 1] = (total.clone(), obs)
    return total, seen


g_u = torch.zeros_like(SC)
for _ in range(16):
    z = torch.randn_like(SC)
    for sign in (1, -1):
        d = (sign * SC * z).requires_grad_()
        g_u += torch.autograd.grad(value(net, X, act(X, d))[0].sum(), d)[0] / 32
G = {"local": [[g_u[:, L].T @ h / len(X) for L, h in zip(LAYERS, mc["h_augs"])]]}

# Weight-perturbation gradients, kept as two halves so their own repeatability is known.
names = ["es_h0"] + [f"es_h{h}" for h in MARKS]
half = {n: [[torch.zeros_like(m) for m in mus] for _ in range(2)] for n in names}
torch.cuda.empty_cache()
with torch.no_grad():
    for c in range(CHUNKS):
        raw = raw_all[torch.randint(len(raw_all), (PAIRS,), device="cuda")].repeat(2, 1)
        eps = [torch.randn(PAIRS, *m.shape, device="cuda") for m in mus]
        W = [torch.cat([m + u * e, m - u * e]) for m, u, e in zip(mus, unit, eps)]
        if part == "model":
            _, seen = imagine(raw, W, MARKS)
        else:
            _, seen = simulate(raw, W, max(MARKS), MARKS, hold=1 if part == "once" else None)
        J = {"es_h0": value(net, norm(raw), act_w(norm(raw), W))[0]}
        for h, (total, obs) in seen.items():
            xh = norm(obs)
            sc = actor.forward_mean_detached(xh)["scale_u"]
            tail = torch.zeros(len(xh), device="cuda")
            for _ in range(4):
                z = sc[:PAIRS] * torch.randn(PAIRS, 134, device="cuda")  # common noise within the pair
                for sign in (1, -1):
                    tail += value(net, xh, act(xh, sign * z.repeat(2, 1)))[0] / 8
            J[f"es_h{h}"] = total + GAMMA**h * tail
        for n, v in J.items():
            up, down = v.float().view(2, PAIRS).nan_to_num()
            odd = (up - down) / 2
            for acc, e, u in zip(half[n][c % 2], eps, unit):
                acc += torch.einsum("n,noi->oi", odd, e) / PAIRS / u / (CHUNKS / 2)
        del W, eps
for n in names:
    G[n] = [[(p + q) / 2 for p, q in zip(*half[n])], *half[n]]
G["random"] = [[torch.randn_like(m) for m in mus]]

flat = lambda D: torch.cat([(d / u).flatten() for d, u in zip(D, unit)])  # noqa: E731
cos = lambda p, q: round(float(F.cosine_similarity(flat(p), flat(q), 0)), 3)  # noqa: E731
D = {n: solve(g[0]) for n, g in G.items()}
out = {"snapshot": path.stem, "part": part, "cos_local": {n: cos(d, D["local"]) for n, d in D.items()}}
out["half_cos"] = {n: cos(solve(G[n][1]), solve(G[n][2])) for n in names}

if part == "model":
    out["model_holdout_r2"] = model_r2
torch.manual_seed(2)  # same starts and weight draws for every arm
raw0 = raw_all[torch.randint(len(raw_all), (N,), device="cuda")]
z = [torch.randn(N // 2, *m.shape, device="cuda") * u for m, u in zip(mus, unit)]
noise = [torch.cat([w, -w]) for w in z]
out["gain"] = {}
with torch.no_grad():
    base = simulate(raw0, [m + w for m, w in zip(mus, noise)], 500)[0]
    for n, d in D.items():
        for k in SCALES:
            up, down = (simulate(raw0, [m + sg * k * v + w for m, v, w in zip(mus, d, noise)], 500)[0] for sg in (1, -1))
            stat = lambda v: [round(float(v.mean()), 2), round(float(v.std() / N**0.5), 2)]  # noqa: E731
            out["gain"][f"{n} x{k}"] = {"forward": stat(up - base), "odd": stat((up - down) / 2)}
            print(path.stem, n, k, out["gain"][f"{n} x{k}"], flush=True)
dest = Path(__file__).parent / "results/persistent"
dest.mkdir(parents=True, exist_ok=True)
(dest / f"{path.stem}{'' if part == 'hold' else '_' + part}.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "gain"}), flush=True)
