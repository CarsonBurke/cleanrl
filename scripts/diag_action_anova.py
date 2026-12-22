"""How separable is a trained HalfCheetah critic over its 6 action dimensions?

Analysis only (no training). For each critic, roll out its own deterministic
actor in gymnasium HalfCheetah-v4 and, at every visited state s, measure:

1. Decision error of a separable maximizer at one evaluation budget.
   Coordinate-wise: per actuator, a 32-point line search (31-point grid on
   [-1, 1] plus pi_i) with the others held at pi(s); assemble the 6 argmaxes.
   Same-budget joint: best of 192 joint candidates (64 uniform, 64 and 63
   local draws at sigma 0.1 and 0.3, plus pi). Ceiling: projected Adam on a
   from 64 restarts (pi, assembled, joint-best, 61 uniform), maxed with all
   other evaluated actions.
2. Separable-surrogate prediction error at the assembled action: predicted
   sum_i [Q(a_i*, pi_-i) - Q(pi)] versus actual Q(a_asm) - Q(pi).
3. The action Hessian at pi and at the ceiling action: off-diagonal Frobenius
   share, and the slack -1/2 d'(H - L)d at d = a_asm - pi of the best diagonal
   L with H - L PSD (Gershgorin, a scaled-Gershgorin direction search, and the
   sign-enumeration dual bound that brackets the SDP optimum).
4. Functional ANOVA (Saltelli pick-freeze, first-order and closed pairwise
   indices) under global U[-1, 1]^6 and local clip(pi + N(0, 0.1^2)).

Critics: cleanrl SAC (min of twin Q, ReLU, raw observations; its action Hessian
is zero almost everywhere, so only the finite-difference Hessian is
informative) and Q-SALE v46 (TD7 critic with SALE zs/zsa encoders, mean of twin
Q, as its actor uses; checkpoint end-of-rollout pooled observation statistics).
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DIM = 6
NAMES = ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot")
PAIRS = tuple(combinations(range(DIM), 2))
ROW_CHUNK = 1 << 18


# --------------------------------------------------------------------------- critics

class SacActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(17, 256), nn.Linear(256, 256)
        self.fc_mean, self.fc_logstd = nn.Linear(256, DIM), nn.Linear(256, DIM)
        self.register_buffer("action_scale", torch.ones(1, DIM))
        self.register_buffer("action_bias", torch.zeros(1, DIM))

    def forward(self, x):
        mean = self.fc_mean(F.relu(self.fc2(F.relu(self.fc1(x)))))
        return torch.tanh(mean)*self.action_scale + self.action_bias


class SacQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(17+DIM, 256), nn.Linear(256, 256), nn.Linear(256, 1)

    def forward(self, x, a):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(torch.cat([x, a], -1))))))


class SacCritic:
    name, smooth = "SAC", False

    def __init__(self, path, device):
        actor_sd, q1_sd, q2_sd = torch.load(path, map_location="cpu", weights_only=False)
        self.actor, self.q1, self.q2 = SacActor(), SacQ(), SacQ()
        for module, sd in ((self.actor, actor_sd), (self.q1, q1_sd), (self.q2, q2_sd)):
            module.load_state_dict(sd, strict=True)
            module.to(device).eval().requires_grad_(False)

    def prep(self, raw):
        return raw

    def policy(self, obs):
        return self.actor(obs)

    def q(self, obs, actions):
        return torch.minimum(self.q1(obs, actions), self.q2(obs, actions)).squeeze(-1)


class QSaleCritic:
    name, smooth = "Q-SALE v46", True

    def __init__(self, path, device):
        source = ROOT/"cleanrl/ppo_continuous_action_q_sale_matched_actor_precision_v46.py"
        spec = importlib.util.spec_from_file_location("q_sale_v46", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["version"] != 46 or ckpt["implementation_sha256"] != module.IMPLEMENTATION_SHA256:
            raise RuntimeError("checkpoint was not produced by this v46 source")
        envs = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (DIM,), np.float32),
                               single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64))
        self.agent = module.Agent(envs, SimpleNamespace(**ckpt["args"]))
        self.agent.load_state_dict(ckpt["agent"], strict=True)
        self.agent.to(device).eval().requires_grad_(False)
        norms = ckpt["normalizers"]
        means, variances = norms["obs_means"], norms["obs_variances"]
        assert np.allclose(means, means[0]) and np.allclose(variances, variances[0]), "pooled stats expected"
        self.mean = torch.as_tensor(means[0], dtype=torch.float64, device=device)
        self.scale = torch.as_tensor(np.sqrt(variances[0] + 1e-8), dtype=torch.float64, device=device)
        self.global_step = int(ckpt["counters"]["global_step"])

    def prep(self, raw):
        return ((raw.double() - self.mean)/self.scale).clamp(-10., 10.).float()

    def policy(self, obs):
        alpha, beta = self.agent.policy(obs)
        return 2*alpha/(alpha + beta) - 1

    def q(self, obs, actions):
        return self.agent.q_values(obs, actions).mean(-1)


def q_eval(critic, obs, actions):
    """Q at obs [n, 17] for actions [n, ..., 6], chunked over rows; returns [n, ...]."""
    n, shape = obs.shape[0], actions.shape[1:-1]
    k = math.prod(shape)
    flat_a = actions.reshape(n*k, DIM)
    flat_s = obs[:, None].expand(n, k, obs.shape[1]).reshape(n*k, -1)
    out = torch.cat([critic.q(flat_s[i:i+ROW_CHUNK], flat_a[i:i+ROW_CHUNK])
                     for i in range(0, n*k, ROW_CHUNK)])
    return out.view(n, *shape)


# --------------------------------------------------------------------------- states

@torch.no_grad()
def collect_states(critic, episodes, device):
    env = gym.make("HalfCheetah-v4")
    raws, returns = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=1 + episode)
        total, done = 0.0, False
        while not done:
            raws.append(obs)
            o = critic.prep(torch.as_tensor(obs, device=device)[None].double())
            action = critic.policy(o.float())[0].cpu().numpy().astype(np.float64)
            obs, reward, term, trunc, _ = env.step(action)
            total += reward
            done = term or trunc
        returns.append(total)
    env.close()
    raw = torch.as_tensor(np.asarray(raws), device=device, dtype=torch.float64)
    return critic.prep(raw).float(), returns


# --------------------------------------------------------------------------- ANOVA

@torch.no_grad()
def sobol(critic, obs, pi, n, local_sigma, gen):
    """Saltelli first-order and closed pairwise indices per state."""
    m = obs.shape[0]

    def draw():
        if local_sigma is None:
            return torch.rand(m, n, DIM, device=obs.device, generator=gen)*2 - 1
        noise = torch.randn(m, n, DIM, device=obs.device, generator=gen)*local_sigma
        return (pi[:, None] + noise).clamp(-1, 1)

    a, b = draw(), draw()
    mats = [a, b]
    for subset in [(i,) for i in range(DIM)] + list(PAIRS):
        mix = a.clone()
        mix[..., list(subset)] = b[..., list(subset)]
        mats.append(mix)
    f = q_eval(critic, obs, torch.stack(mats, 1))  # [m, 23, n]
    fa, fb = f[:, 0], f[:, 1]
    var = torch.cat([fa, fb], 1).var(1)
    closed = (fb[:, None]*(f[:, 2:] - fa[:, None])).mean(2)
    first = closed[:, :DIM]
    inter = torch.stack([closed[:, DIM + k] - first[:, i] - first[:, j]
                         for k, (i, j) in enumerate(PAIRS)], 1)
    return first.sum(1)/var, inter/var[:, None], var


# --------------------------------------------------------------------------- maximizers

def coordinate_search(critic, obs, pi):
    m = obs.shape[0]
    grid = torch.linspace(-1, 1, 31, device=obs.device)
    values = torch.cat([grid.expand(m, DIM, 31), pi[:, :, None]], 2)  # [m, 6, 32]; index 31 is pi_i
    cand = pi[:, None, None, :].expand(m, DIM, 32, DIM).clone()
    for i in range(DIM):
        cand[:, i, :, i] = values[:, i]
    q = q_eval(critic, obs, cand)  # [m, 6, 32]
    q_pi = q[:, :, 31].mean(1)
    best = q.argmax(2)
    a_star = values.gather(2, best[..., None]).squeeze(2)
    line_gain = q.gather(2, best[..., None]).squeeze(2) - q[:, :, 31]
    return a_star, line_gain, q_pi, q.amax((1, 2))


def joint_search(critic, obs, pi, gen):
    m = obs.shape[0]
    uni = torch.rand(m, 64, DIM, device=obs.device, generator=gen)*2 - 1
    loc1 = (pi[:, None] + 0.1*torch.randn(m, 64, DIM, device=obs.device, generator=gen)).clamp(-1, 1)
    loc3 = (pi[:, None] + 0.3*torch.randn(m, 63, DIM, device=obs.device, generator=gen)).clamp(-1, 1)
    cand = torch.cat([uni, loc1, loc3, pi[:, None]], 1)  # 192
    q = q_eval(critic, obs, cand)
    idx = q.argmax(1)
    return cand[torch.arange(m), idx], q.amax(1)


def ceiling(critic, obs, starts, steps, gen):
    """Projected Adam on a with many restarts; returns best action and value seen."""
    m, r = obs.shape[0], starts.shape[1] + 61
    a = torch.cat([starts, torch.rand(m, 61, DIM, device=obs.device, generator=gen)*2 - 1], 1)
    flat_s = obs[:, None].expand(m, r, obs.shape[1]).reshape(m*r, -1)
    mom, sq = torch.zeros_like(a), torch.zeros_like(a)
    best_q = torch.full((m,), -math.inf, device=obs.device)
    best_a = a[:, 0].clone()
    for t in range(1, steps + 1):
        a.requires_grad_(True)
        with torch.enable_grad():
            q = critic.q(flat_s, a.reshape(m*r, DIM)).view(m, r)
            (g,) = torch.autograd.grad(q.sum(), a)
        a = a.detach()
        with torch.no_grad():
            qmax, idx = q.max(1)
            better = qmax > best_q
            best_q = torch.where(better, qmax, best_q)
            best_a[better] = a[torch.arange(m), idx][better]
            lr = 5e-4 + 0.5*(0.05 - 5e-4)*(1 + math.cos(math.pi*(t - 1)/steps))
            mom.mul_(0.9).add_(g, alpha=0.1)
            sq.mul_(0.999).addcmul_(g, g, value=0.001)
            step = (mom/(1 - 0.9**t))/((sq/(1 - 0.999**t)).sqrt() + 1e-8)
            a = (a + lr*step).clamp(-1, 1)
    with torch.no_grad():
        q = critic.q(flat_s, a.reshape(m*r, DIM)).view(m, r)
        qmax, idx = q.max(1)
        better = qmax > best_q
        best_q = torch.where(better, qmax, best_q)
        best_a[better] = a[torch.arange(m), idx][better]
    return best_a, best_q


# --------------------------------------------------------------------------- Hessians

def autograd_hessian(critic, obs, a):
    def f(action, state):
        return critic.q(state[None], action[None])[0]
    return torch.func.vmap(torch.func.hessian(f))(a, obs)


@torch.no_grad()
def fd_hessian(critic, obs, a, h):
    m, eye = a.shape[0], torch.eye(DIM, device=a.device)*h
    pts = [a]
    pts += [a + eye[i] for i in range(DIM)] + [a - eye[i] for i in range(DIM)]
    for i, j in PAIRS:
        for si, sj in product((1, -1), repeat=2):
            pts.append(a + si*eye[i] + sj*eye[j])
    q = q_eval(critic, obs, torch.stack(pts, 1))
    hess = torch.zeros(m, DIM, DIM, device=a.device)
    for i in range(DIM):
        hess[:, i, i] = (q[:, 1 + i] - 2*q[:, 0] + q[:, 1 + DIM + i])/h**2
    base = 1 + 2*DIM
    for k, (i, j) in enumerate(PAIRS):
        pp, pm, mp, mm = q[:, base + 4*k: base + 4*k + 4].unbind(1)
        hess[:, i, j] = hess[:, j, i] = (pp - pm - mp + mm)/(4*h*h)
    return hess


SIGNS = torch.tensor(list(product((1., -1.), repeat=DIM)))


def hessian_metrics(hess, delta, search_steps=150):
    """Off-diagonal share and minorizer slack -1/2 d'(H - L)d, H - L PSD, L diagonal.

    H - L = O + D with O the off-diagonal part and D = diag(d) >= 0 free. The
    minimal d'Dd subject to O + D PSD is an SDP; we bracket it between the
    sign-enumeration dual bound max_s -(s.d)'O(s.d) and a primal search over
    scaled-Gershgorin directions d = t(u) u, t(u) = lambda_max(-U^-1/2 O U^-1/2)+.
    """
    hess = hess.double()
    delta = delta.double()
    diag = torch.diagonal(hess, dim1=1, dim2=2)
    off = hess - torch.diag_embed(diag)
    share = off.square().sum((1, 2))/hess.square().sum((1, 2)).clamp_min(1e-30)
    inter = torch.einsum("bi,bij,bj->b", delta, off, delta)
    d2 = delta.square()
    gersh = (off.abs().sum(2)*d2).sum(1)

    def primal(log_u):
        u = log_u.exp()
        r = u.rsqrt()
        t = torch.linalg.eigvalsh(-(r[:, :, None]*off*r[:, None, :]))[:, -1].clamp_min(0)
        return t*(u*d2).sum(1)

    log_u = off.abs().sum(2).clamp_min(1e-12).log().clone().requires_grad_(True)
    opt = torch.optim.Adam([log_u], lr=0.05)
    best = torch.minimum(gersh, primal(log_u.detach()))
    for _ in range(search_steps):
        with torch.enable_grad():
            value = primal(log_u)
            opt.zero_grad()
            value.sum().backward()
        opt.step()
        best = torch.minimum(best, value.detach())
    best = torch.minimum(best, primal(log_u.detach()))
    sv = SIGNS.to(delta)[None]*delta[:, None]  # [m, 64, 6]
    dual = (-torch.einsum("bki,bij,bkj->bk", sv, off, sv)).amax(1).clamp_min(0)
    return {"offdiag_share": share, "interaction_quad": 0.5*inter,
            "slack_gershgorin": -0.5*(inter + gersh), "slack_search": -0.5*(inter + best),
            "slack_sdp_bound": -0.5*(inter + dual)}


# --------------------------------------------------------------------------- driver

def pct(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return {"p10": float(np.percentile(x, 10)), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "n": int(x.size)}


def analyse(critic, args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    obs, returns = collect_states(critic, args.episodes, device)
    with torch.no_grad():
        pi = critic.policy(obs)
    rec = {k: [] for k in (
        "add_global", "add_local", "var_global", "var_local", "q_pi", "q_asm", "q_joint", "q_ceil",
        "q_coordmax", "pred_gain", "actual_gain", "move_l2")}
    inter_g, inter_l, hess_rec = [], [], {}
    for start in range(0, obs.shape[0], args.chunk):
        s, p = obs[start:start + args.chunk], pi[start:start + args.chunk]
        ag, ig, vg = sobol(critic, s, p, args.sobol_n, None, gen)
        al, il, vl = sobol(critic, s, p, args.sobol_n, 0.1, gen)
        with torch.no_grad():
            a_star, line_gain, q_pi, q_coordmax = coordinate_search(critic, s, p)
            q_asm = q_eval(critic, s, a_star[:, None])[:, 0]
            a_joint, q_joint = joint_search(critic, s, p, gen)
        a_ceil, q_ceil = ceiling(critic, s, torch.stack([p, a_star, a_joint], 1), args.ascent_steps, gen)
        q_ceil = torch.maximum(q_ceil, torch.maximum(torch.maximum(q_asm, q_joint), q_coordmax))
        delta = a_star - p
        for where, point in (("pi", p), ("ceil", a_ceil)):
            hs = {f"fd{h:g}": fd_hessian(critic, s, point, h) for h in args.fd_steps}
            if critic.smooth:
                hs["autograd"] = autograd_hessian(critic, s, point).detach()
            for kind, h in hs.items():
                for key, val in hessian_metrics(h, delta).items():
                    hess_rec.setdefault(f"{where}/{kind}/{key}", []).append(val.float().cpu())
        for key, val in (("add_global", ag), ("add_local", al), ("var_global", vg), ("var_local", vl),
                         ("q_pi", q_pi), ("q_asm", q_asm), ("q_joint", q_joint), ("q_ceil", q_ceil),
                         ("q_coordmax", q_coordmax), ("pred_gain", line_gain.sum(1)),
                         ("actual_gain", q_asm - q_pi), ("move_l2", delta.norm(dim=1))):
            rec[key].append(val.float().cpu())
        inter_g.append(ig.cpu())
        inter_l.append(il.cpu())
        print(f"  {critic.name}: {start + s.shape[0]}/{obs.shape[0]} states", flush=True)
    r = {k: torch.cat(v).double().numpy() for k, v in rec.items()}
    hr = {k: torch.cat(v).double().numpy() for k, v in hess_rec.items()}
    ig, il = torch.cat(inter_g).numpy(), torch.cat(inter_l).numpy()
    avail = r["q_ceil"] - r["q_pi"]
    pred, act = r["pred_gain"], r["actual_gain"]
    ok = np.abs(pred) > 1e-6
    out = {
        "critic": critic.name, "states": int(obs.shape[0]), "episode_returns": returns,
        "q_pi": pct(r["q_pi"]),
        "anova": {
            "global_additive_fraction": pct(r["add_global"]),
            "local_additive_fraction": pct(r["add_local"]),
            "global_pair_share_median": {f"{NAMES[i]}x{NAMES[j]}": float(np.median(ig[:, k]))
                                         for k, (i, j) in enumerate(PAIRS)},
            "global_pair_share_mean": {f"{NAMES[i]}x{NAMES[j]}": float(ig[:, k].mean())
                                       for k, (i, j) in enumerate(PAIRS)},
            "local_pair_share_median": {f"{NAMES[i]}x{NAMES[j]}": float(np.median(il[:, k]))
                                        for k, (i, j) in enumerate(PAIRS)},
            "global_max_pair_share": pct(ig.max(1)), "global_std_q": pct(np.sqrt(r["var_global"])),
            "local_std_q": pct(np.sqrt(r["var_local"])),
        },
        "decision": {
            "available_gain_ceil_minus_pi": pct(avail),
            "gap_ceil_minus_assembled": pct(r["q_ceil"] - r["q_asm"]),
            "gap_ceil_minus_joint192": pct(r["q_ceil"] - r["q_joint"]),
            "gap_ceil_minus_best_single_line": pct(r["q_ceil"] - r["q_coordmax"]),
            "assembled_captured_fraction": pct((r["q_asm"] - r["q_pi"])/np.maximum(avail, 1e-9)),
            "joint192_captured_fraction": pct((r["q_joint"] - r["q_pi"])/np.maximum(avail, 1e-9)),
            "assembled_beats_joint192": float(np.mean(r["q_asm"] > r["q_joint"])),
            "assembled_worse_than_pi": float(np.mean(act < 0)),
            "assembled_move_l2": pct(r["move_l2"]),
        },
        "surrogate": {
            "predicted_gain": pct(pred), "actual_gain": pct(act),
            "actual_over_predicted": pct(act[ok]/pred[ok]),
            "predicted_minus_actual": pct(pred - act),
            "overestimate_fraction": float(np.mean(pred > act)),
        },
        "hessian": {k: pct(v) for k, v in hr.items()},
    }
    out["anova"]["top3_global_pairs"] = sorted(out["anova"]["global_pair_share_mean"].items(),
                                               key=lambda kv: -kv[1])[:3]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sac", default=str(ROOT/".cache/hc_reference/sac.pt"))
    parser.add_argument("--qsale", default=str(
        ROOT/"runs/HalfCheetah-v4__qs_stream_control46_paced__1__1797025043/checkpoint_3014272.pt"))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--sobol-n", type=int, default=1024)
    parser.add_argument("--ascent-steps", type=int, default=300)
    parser.add_argument("--fd-steps", type=float, nargs="+", default=[0.05])
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=str(ROOT/"benchmarks/hc_action_anova_v1.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    results = {"config": vars(args), "samples_per_state": {
        "sobol_per_distribution": 23*args.sobol_n, "coordinate": 6*32, "joint": 192,
        "ascent": 64*(args.ascent_steps + 1), "fd_hessian_per_point": 73}}
    for cls, path in ((SacCritic, args.sac), (QSaleCritic, args.qsale)):
        t0 = time.time()
        critic = cls(path, device)
        results[critic.name] = analyse(critic, args, device)
        results[critic.name]["seconds"] = time.time() - t0
        print(json.dumps({k: results[critic.name][k] for k in ("decision", "surrogate")}, indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
