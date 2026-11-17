"""What does the meta-target v4 meta-gradient actually ask of the teacher?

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
p.add_argument("--out", default=str(Path(__file__).parent / "results/probe_meta_gradient.json"))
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


def analyse(it, data, obs):
    res = {"iteration": it}
    al, be = mt.beta_parameters(data["logits"])
    res["concentration"] = float((al + be).mean())
    res["entropy"] = float((Beta(al, be).entropy() + log_action_scale).sum(-1).mean())
    H = hand_rule(data)
    C = torch.ones_like(H)
    Z = torch.randn_like(H)
    teacher = mt.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, args.head_init_std).to(dev)
    memory = torch.zeros(1, args.lifetime_hidden, device=dev)
    progress = torch.tensor(0.0, device=dev)
    _, _, info = teacher(data, memory, progress)
    M0_graph = info["move"]
    M = M0_graph.detach().clone().requires_grad_()
    res["teacher_move_rms"] = float(M.square().mean().sqrt())
    res["teacher_cos_H"] = cos(M, H)
    res["teacher_common_share"] = common_share(M.detach())
    # 4. student velocity under target scaling
    res["velocity"] = {}
    for name, field in (("teacher", M.detach()), ("H", 0.5 * H), ("common", 0.05 * C)):
        res["velocity"][name] = [(s, *update_kl(data, obs, s * field, actor_opt)) for s in (0.25, 1, 4, 16)]
    # 1. meta-gradient fields
    target = (al + M[..., 0], be + M[..., 1])
    written, _, norms = mt.distil(actor, actor_opt.clone(), {n: v.detach().requires_grad_() for n, v in params.items()},
                                  obs, target, args.update_epochs)
    res["distil_pre_clip_norm_first"] = float(norms[0])
    fields, ent_fields, gphis = [], [], []
    tparams = [q for q in teacher.parameters()]
    for r in range(R):
        nd, nobs, nrets = collect({n: v.detach() for n, v in written.items()})
        a2, b2 = mt.beta_parameters(functional_call(actor, written, (nobs,)))
        pol = Beta(a2, b2, validate_args=False)
        logp = (pol.log_prob(nd["native"]) - log_action_scale).sum(-1)
        outer = -(nd["advantages"] * logp).mean()
        ent = pol.entropy().sum(-1).mean()
        t, = torch.autograd.grad(outer, M, retain_graph=True)
        te, = torch.autograd.grad(-args.meta_ent_coef * ent, M, retain_graph=True)
        fields.append(t)
        ent_fields.append(te)
        g = torch.autograd.grad(M0_graph, tparams, grad_outputs=t, retain_graph=True, allow_unused=True)
        gphis.append(torch.cat([(x if x is not None else torch.zeros_like(q)).flatten() for x, q in zip(g, tparams)]))
    fields = torch.stack(fields)
    tbar = fields.mean(0)
    unit = lambda f: f / f.norm()  # noqa: E731
    dirs = {"H": unit(H), "common": unit(C), "random": unit(Z), "teacher_M0": unit(M.detach())}
    res["directional"] = {}
    for name, d in dirs.items():
        vals = (fields * d).flatten(1).sum(1)
        res["directional"][name] = {"mean": float(vals.mean()), "std": float(vals.std()),
                                    "snr": float(vals.mean() / (vals.std() + 1e-30))}
    ent_c = (torch.stack(ent_fields) * dirs["common"]).flatten(1).sum(1)
    res["directional"]["common_entropy_term"] = float(ent_c.mean())
    res["field_rms"] = float(fields.square().mean().sqrt())
    pair = [cos(fields[i], fields[j]) for i in range(R) for j in range(i + 1, R)]
    res["field_pairwise_cos_mean"] = float(np.mean(pair))
    res["field_cos_H_per_rollout"] = [cos(-f, H) for f in fields]
    res["field_mean_cos_H"] = cos(-tbar, H)
    res["field_common_share"] = common_share(tbar)
    res["field_common_share_per_rollout"] = float(np.mean([common_share(f) for f in fields]))
    x = features(data)
    y = tbar.reshape(-1, 2)
    hcols = H.reshape(-1, 2)
    res["field_R2"] = {"bias": r2(y, x[:, -1:]), "features_linear": r2(y, x),
                       "H_only": r2(y, hcols), "features_plus_H": r2(y, torch.cat((x, hcols), 1))}
    # field is action independent per state: the part explained by H is the batch-level inner product
    # 3. teacher parameter space
    G = torch.stack(gphis)
    gp = [cos(G[i], G[j]) for i in range(R) for j in range(i + 1, R)]
    res["gphi_pairwise_cos_mean"] = float(np.mean(gp))
    gbar = G.mean(0)
    res["gphi_snr_norm"] = float(gbar.norm() / ((G - gbar).norm(dim=1).mean() / math.sqrt(R)))
    sizes = [q.numel() for q in tparams]
    names = [n for n, _ in teacher.named_parameters()]
    shares = {}
    for n, part in zip(names, gbar.split(sizes)):
        shares[n.split(".")[0]] = shares.get(n.split(".")[0], 0.0) + float(part.square().sum())
    total = sum(shares.values())
    res["gphi_norm_share_by_module"] = {k: v / total for k, v in shares.items()}
    res["teacher_step"] = {}
    base = {n: q.detach().clone() for n, q in teacher.named_parameters()}
    with torch.no_grad():
        for kind, eps in (("sgd_unit", 1e-2), ("adam_first_sign", 1e-3)):
            direction = gbar / gbar.norm() if kind == "sgd_unit" else gbar.sign()
            moved = {n: base[n] - eps * part.view_as(base[n]) for n, part in zip(names, direction.split(sizes))}
            M1 = functional_call(teacher, moved, (data, memory, progress))[2]["move"]
            dM = M1 - M.detach()
            res["teacher_step"][kind] = {"dmove_rms": float(dM.square().mean().sqrt()), "cos_H": cos(dM, H),
                                         "cos_minus_field": cos(dM, -tbar), "common_share": common_share(dM),
                                         "R2_features_linear": r2(dM.reshape(-1, 2), x)}
    return res, tbar.detach(), H.detach()


def fit_tests(datasets):
    """Fresh v4 teachers, Adam lr = meta lr, cycling the stored datasets for the lifetime's 490 steps:
    (a) supervised MSE onto 0.5 H (the hand rule is representable?), (b) linear surrogate <M, t> on the measured
    meta-gradient fields (what the meta-gradient teaches with the student held fixed)."""
    out = {}
    progress = torch.tensor(0.0, device=dev)
    for mode in ("supervised_H", "meta_field_surrogate"):
        torch.manual_seed(2)
        teacher = mt.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, args.head_init_std).to(dev)
        opt = torch.optim.Adam(teacher.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        trace = []
        for k in range(cli.fit_steps + 1):
            data, tbar, H = datasets[k % len(datasets)]
            memory = torch.zeros(1, args.lifetime_hidden, device=dev)
            M = teacher(data, memory, progress)[2]["move"]
            if k % 35 == 0 or k == cli.fit_steps:
                trace.append((k, cos(M.detach(), H), common_share(M.detach()), float(M.detach().square().mean().sqrt())))
            loss = (M - 0.5 * H).square().mean() if mode == "supervised_H" else (M * tbar).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        out[mode] = trace
    return out


results, stored = [], []
it = 0
while it < CHECKPOINTS[-1]:
    it += 1
    data, obs, rets = collect(params)
    if it in CHECKPOINTS:
        res, tbar, H = analyse(it, data, obs)
        res["recent_return"] = float(np.mean(returns_log[-16:])) if returns_log else None
        print(json.dumps(res), flush=True)
        results.append(res)
        stored.append((data, tbar, H))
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
