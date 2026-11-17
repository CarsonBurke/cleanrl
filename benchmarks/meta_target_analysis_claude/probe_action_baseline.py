"""Probe 2: does an action-baselined teacher output (move minus its mean over K redrawn actions) turn the same
measured meta-gradient fields into advantage-aligned moves? Shares setup code with probe_meta_gradient.py.

Runs HalfCheetah with v4's components. The student is trained by v2's frozen hand rule (eta 0.5, the 4703 arm) to
reach realistic policies; at checkpoints the analysis branches off without touching the training state:

  1. A leaf per-state move M (the v4 init teacher's output) defines the target lambda + M. The student distils it with
     v4's exact differentiable 10-step clipped Adam, giving theta'. R independent next rollouts are collected with
     theta', each giving the pg meta-gradient field t_r = d(-A' log pi_theta') / dM.
  2. The field is decomposed: per-rollout directional derivatives along the hand-rule move H = A F^-1 s / sqrt(1+q),
     along the common mode C, and along a random field Z (noise reference); consistency across rollouts; common-mode
     share; how much a linear map of the teacher's own input features explains; the best per-sample cosine with H.
  3. The same in the teacher's parameter space: the meta-gradient g_phi per rollout, its cross-rollout consistency,
     and the change of the teacher's output under a step along it (SGD-normalized and Adam-first-step sign).
  4. Student velocity: per-update KL as the target move is scaled (does the clipped Adam saturate?).
Finally the teacher's learnability: a fresh v4 teacher regressed (Adam, meta lr) directly onto H, versus trained on the
fixed meta-gradient fields (linear surrogate <M, t>), for the same 490 steps a lifetime gives.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Beta
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("mt4", ROOT / "cleanrl/meta_target/ppo_continuous_action_meta_target_v4.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)

from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.ppo_loop import TruncationBootstrapCache, get_gae_fn  # noqa: E402
from cleanrl.shared.rollout_transfer import RolloutTransfer  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.sampling import make_beta_sampler  # noqa: E402
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup  # noqa: E402
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoints", default="1,25,60")
p.add_argument("--next-rollouts", type=int, default=6)
p.add_argument("--fit-steps", type=int, default=490)
p.add_argument("--out", default=str(Path(__file__).parent / "results/probe_action_baseline.json"))
cli = p.parse_args()
CHECKPOINTS = sorted(int(x) for x in cli.checkpoints.split(","))
R = cli.next_rollouts

configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
torch.manual_seed(1)
np.random.seed(1)
dev = torch.device("cuda")
args = mt.Args()
E, T = args.num_envs, args.num_steps
envs = make_mujoco_vector_env("HalfCheetah-v4", E, backend="native", num_threads=2)
space = envs.single_action_space
low, high = np.asarray(space.low, np.float32), np.asarray(space.high, np.float32)
D = int(np.prod(space.shape))
obs_shape = envs.single_observation_space.shape
log_action_scale = torch.as_tensor(np.log(high - low), device=dev)

actor = mt.ResidualMLP(obs_shape[0], 2 * D, output_std=0.01).to(dev)
critic = mt.Critic(obs_shape[0]).to(dev)
mt.normalize_module(actor)
mt.normalize_module(critic.trunk)
critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5)
params = {n: q.detach().clone() for n, q in actor.named_parameters()}
actor_opt = mt.DifferentiableAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)
gae_fn = get_gae_fn(compiled=False)
host = mt.ResidualHostMirror(actor, E)
rng = np.random.default_rng(1)
sample = make_beta_sampler(E, D, low, high)
transfer = RolloutTransfer(T, E, obs_shape, dev, fields={"observations": obs_shape, "native_actions": (D,)})
boots = TruncationBootstrapCache(T, E, obs_shape)
obs_norm, rew_norm = VectorObsNorm(E, obs_shape), VectorRewardNorm(E, args.gamma)


def act(o):
    native, action = sample(host(o), rng)
    return native, action.reshape((E,) + space.shape)


horizon = episode_horizon("HalfCheetah-v4")
warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda o: act(o)[1], horizon=horizon,
                        phase_offsets=compute_phase_offsets(E, horizon, 1), seed=1)
next_obs = warm.next_obs
returns_log = []


def set_actor(prm):
    with torch.no_grad():
        for n, q in actor.named_parameters():
            q.copy_(prm[n])
    host.refresh()


def collect(prm):
    """One rollout with policy prm; returns v4's teacher data dict (owned copies) plus obs/returns."""
    global next_obs
    set_actor(prm)
    boots.reset()
    for step in range(T):
        o = next_obs
        native, a = act(o)
        raw_obs, raw_r, terms, truncs, infos = envs.step(a)
        r = rew_norm.normalize(raw_r, terms)
        next_obs, tobs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
        boots.push_normalized(step, truncs, tobs)
        transfer.push(step, r, terms, truncs, observations=o, native_actions=native)
        for info in infos.get("final_info", ()):
            if info and "episode" in info:
                returns_log.append(float(info["episode"]["r"]))
    with torch.no_grad():
        b = transfer.upload()
        obs = b.fields["observations"].clone()
        native = b.fields["native_actions"].clone()
        logits = functional_call(actor, prm, (obs.flatten(0, 1),)).view(T, E, -1)
        values = critic(obs.flatten(0, 1)).view(T, E)
        tail = critic(transfer.observation(next_obs)).flatten()
        tv = boots.resolve(critic, dev)
        raw_adv, rets = gae_fn(b.rewards, values, b.terminations, b.truncations, tv, tail, args.gamma,
                               args.gae_lambda)
        adv = (raw_adv - raw_adv.mean()) / (raw_adv.std() + 1e-8)
        nv = torch.cat((values[1:], tail[None]))
        nv = torch.where(b.truncations.bool(), tv, nv)
        deltas = b.rewards + args.gamma * (1.0 - b.terminations) * nv - values
        al, be = mt.beta_parameters(logits)
        dim_logp = Beta(al, be, validate_args=False).log_prob(native) - log_action_scale
        data = {"logits": logits, "native": native, "advantages": adv, "raw_advantages": raw_adv, "deltas": deltas,
                "values": values, "next_values": nv, "rewards": b.rewards.clone(),
                "terminations": b.terminations.clone(), "truncations": b.truncations.clone(), "dim_logp": dim_logp}
    return data, obs, rets


def train_critic(obs, rets, values):
    fo, fr, fv = obs.flatten(0, 1), rets.flatten(), values.flatten()
    for _ in range(args.critic_epochs):
        loss = mt.critic_loss(critic, fo, fr, fv, args.value_clip)
        critic_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
        critic_opt.step()
        mt.normalize_module(critic.trunk)


def hand_rule(data):
    step, q, _ = mt.natural_score(data["logits"], data["native"])
    return data["advantages"][..., None, None] * step / torch.sqrt(1.0 + q)[..., None]


def features(data):
    """The teacher's raw per-(t, e, d) inputs (v4 MetaTarget.forward), plus a bias column."""
    logits, native, adv = data["logits"], data["native"], data["advantages"]
    step, q, _ = mt.natural_score(logits, native)
    al, be = mt.beta_parameters(logits)
    tot = al + be
    done = torch.maximum(data["terminations"], data["truncations"])
    sl = mt.sign_log
    ps = torch.stack((adv, sl(data["raw_advantages"]), sl(data["deltas"]), sl(data["values"]),
                      sl(data["next_values"]), data["rewards"], done), -1)
    pd = torch.stack((2 * native - 1, al.log(), be.log(), al / tot, tot.log(), data["dim_logp"].clamp_min(-20) / 4,
                      sl(step[..., 0]), sl(step[..., 1]), sl(q)), -1)
    x = torch.cat((ps[:, :, None].expand(-1, -1, D, -1), pd, torch.ones_like(pd[..., :1])), -1)
    return x.reshape(-1, x.shape[-1])


def r2(y, x):
    """Fraction of ||y||^2 explained by least squares on x (columns), y (N, 2)."""
    sol = torch.linalg.lstsq(x.double(), y.double()).solution
    res = y.double() - x.double() @ sol
    return float(1 - res.square().sum() / y.double().square().sum())


def cos(a, b):
    return float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


def common_share(field):
    """Share of ||field||^2 in its per-(action dim, alpha/beta channel) batch mean: a state-independent shift."""
    mean = field.mean((0, 1), keepdim=True)
    return float(mean.expand_as(field).square().sum() / field.square().sum())


def update_kl(data, obs, move, opt):
    al, be = mt.beta_parameters(data["logits"])
    target = (al + move[..., 0], be + move[..., 1])
    new, _, norms = mt.distil(actor, opt.clone(), params, obs, target, args.update_epochs, create_graph=False)
    with torch.no_grad():
        a2, b2 = mt.beta_parameters(functional_call(actor, new, (obs,)))
        return float(mt.beta_kl(al, be, a2, b2).sum(-1).mean()), float(norms[0])



K_CF = 4


def counterfactual(data, generator):
    """The same rollout with every action redrawn from the behaviour policy; advantages etc. untouched."""
    al, be = mt.beta_parameters(data["logits"])
    native = torch.distributions.Beta(al, be).sample().clamp(1e-6, 1 - 1e-6)
    dim_logp = Beta(al, be, validate_args=False).log_prob(native) - log_action_scale
    return {**data, "native": native, "dim_logp": dim_logp}


def teacher_move(teacher, data, cfs, kind, memory, progress, prm=None):
    call = (lambda d: teacher(d, memory, progress)[2]["move"]) if prm is None else \
        (lambda d: functional_call(teacher, prm, (d, memory, progress))[2]["move"])
    move = call(data)
    if kind == "action_baselined":
        move = move - torch.stack([call(c) for c in cfs]).mean(0)
    return move


def analyse(it, data, obs):
    res = {"iteration": it}
    H = hand_rule(data)
    memory = torch.zeros(1, args.lifetime_hidden, device=dev)
    progress = torch.tensor(0.0, device=dev)
    torch.manual_seed(100 + it)
    cfs = [counterfactual(data, None) for _ in range(K_CF)]
    teachers = {}
    for kind in ("v4", "action_baselined"):
        torch.manual_seed(7)
        teachers[kind] = mt.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, args.head_init_std).to(dev)
    al, be = mt.beta_parameters(data["logits"])
    M = teacher_move(teachers["v4"], data, cfs, "v4", memory, progress).detach().requires_grad_()
    written, _, _ = mt.distil(actor, actor_opt.clone(), {n: v.detach().requires_grad_() for n, v in params.items()},
                              obs, (al + M[..., 0], be + M[..., 1]), args.update_epochs)
    fields = []
    for r in range(R):
        nd, nobs, _ = collect({n: v.detach() for n, v in written.items()})
        a2, b2 = mt.beta_parameters(functional_call(actor, written, (nobs,)))
        logp = (Beta(a2, b2, validate_args=False).log_prob(nd["native"]) - log_action_scale).sum(-1)
        fields.append(torch.autograd.grad(-(nd["advantages"] * logp).mean(), M, retain_graph=True)[0])
    fields = torch.stack(fields)
    tbar = fields.mean(0)
    x = features(data)
    for kind, teacher in teachers.items():
        names = [n for n, _ in teacher.named_parameters()]
        tparams = list(teacher.parameters())
        sizes = [q.numel() for q in tparams]
        Mk = teacher_move(teacher, data, cfs, kind, memory, progress)
        G = []
        for f in fields:
            g = torch.autograd.grad(Mk, tparams, grad_outputs=f, retain_graph=True, allow_unused=True)
            G.append(torch.cat([(a if a is not None else torch.zeros_like(q)).flatten() for a, q in zip(g, tparams)]))
        G = torch.stack(G)
        base = {n: q.detach().clone() for n, q in teacher.named_parameters()}
        out = {"move_cos_H": cos(Mk.detach(), H), "move_common_share": common_share(Mk.detach()),
               "gphi_pairwise_cos": float(np.mean([cos(G[i], G[j]) for i in range(R) for j in range(i + 1, R)]))}
        with torch.no_grad():
            def step_change(direction, eps=1e-3):
                moved = {n: base[n] - eps * part.view_as(base[n]) for n, part in zip(names, direction.split(sizes))}
                return teacher_move(teacher, data, cfs, kind, memory, progress, moved) - Mk.detach()
            dm_mean = step_change(G.mean(0).sign())
            out["mean_step"] = {"cos_H": cos(dm_mean, H), "common_share": common_share(dm_mean),
                                "R2_features_linear": r2(dm_mean.reshape(-1, 2), x),
                                "outer_change_along_mean_field": float((dm_mean * tbar).sum())}
            per = [step_change(g.sign()) for g in G]
            out["per_rollout_step_cos_H"] = [cos(d, H) for d in per]
        res[kind] = out
    return res, (data, cfs, fields, H)


def fit_tests(stored):
    """Fresh teachers trained (Adam, meta lr, 490 steps) on the linear surrogate <move, t_r>, cycling over every
    measured single-rollout field: what one-step meta-gradients teach when the student is held at the checkpoints."""
    out = {}
    progress = torch.tensor(0.0, device=dev)
    items = [(d, cfs, f, H) for d, cfs, fields, H in stored for f in fields]
    for kind in ("v4", "action_baselined"):
        torch.manual_seed(7)
        teacher = mt.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, args.head_init_std).to(dev)
        opt = torch.optim.Adam(teacher.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        trace = []
        order = np.random.default_rng(0).permutation(cli.fit_steps + 1) % len(items)
        for k, idx in enumerate(order):
            data, cfs, f, H = items[idx]
            memory = torch.zeros(1, args.lifetime_hidden, device=dev)
            M = teacher_move(teacher, data, cfs, kind, memory, progress)
            if k % 70 == 0 or k == cli.fit_steps:
                held = [cos(teacher_move(teacher, d, c, kind, memory, progress).detach(), h)
                        for d, c, _, h in stored]
                trace.append((k, held, common_share(M.detach()), float(M.detach().square().mean().sqrt())))
            opt.zero_grad()
            (M * f).sum().backward()
            opt.step()
        out[kind] = trace
    return out


results, stored = [], []
it = 0
while it < CHECKPOINTS[-1]:
    it += 1
    data, obs, rets = collect(params)
    if it in CHECKPOINTS:
        res, item = analyse(it, data, obs)
        res["recent_return"] = float(np.mean(returns_log[-16:])) if returns_log else None
        print(json.dumps(res), flush=True)
        results.append(res)
        stored.append(item)
    train_critic(obs, rets, data["values"])
    al, be = mt.beta_parameters(data["logits"])
    move = 0.5 * hand_rule(data)
    params, _, _ = mt.distil(actor, actor_opt, params, obs, (al + move[..., 0], be + move[..., 1]),
                             args.update_epochs, create_graph=False)
    params = {n: v.detach() for n, v in params.items()}
    if it % 10 == 0:
        print(f"iter {it} hand-rule return {np.mean(returns_log[-16:]):.1f}", flush=True)
fits = fit_tests(stored)
print(json.dumps(fits), flush=True)
Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
Path(cli.out).write_text(json.dumps({"checkpoints": results, "fits": fits}, indent=1))
envs.close()
transfer.close()
