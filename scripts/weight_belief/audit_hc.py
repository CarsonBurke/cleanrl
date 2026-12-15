"""Reconstruct early HC checkpoints, then test marginal values in paired physics forks.

Run via mlq. The intervention holds physical state, evidence and normalization
fixed and changes the incoming policy weights. The frozen target writer still
updates those weights after each action. No angle or payoff enters training.
"""
import argparse
import json
import random
import time
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, run_phase_warmup
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm
from cleanrl.shared.weight_bellman import WeightBellman, direct_gradient, policy
from cleanrl.shared.weight_bellman_v2 import ProximalWeightBellman
from cleanrl.weight_belief import weight_bellman_hc_v1 as v1, weight_bellman_hc_v2 as v2
from scripts.audit_sepclip_physics import integration_state, set_integration_state
from scripts._runs import load_scalars

SOURCES = {1: "HalfCheetah-v4__weight_bellman_hc_v1_recursive__1__1797046349",
           2: "HalfCheetah-v4__weight_bellman_hc_v2_recursive__1__1797046424"}
CHECKS = (32, 128, 512, 1536, 3072)
LENGTHS = (1, 8, 32, 128, 512)
N = 96


def collect(version, args, agent, env, folder, log):
    trainer = v1 if version == 1 else v2
    n = args.num_envs
    pi = trainer.make_policy(agent, n, (17,), "cuda")
    on, rn = VectorObsNorm(n, (17,)), VectorRewardNorm(n, args.gamma)
    warm = run_phase_warmup(env, obs_norm=on, rew_norm=rn, act_fn=pi.step, horizon=1000,
                            phase_offsets=compute_phase_offsets(n, 1000, args.seed), seed=args.seed)
    obs, step = warm.next_obs, warm.transitions
    agent.reset()
    advance, update = make_rollout_step(env), None
    original = load_scalars(Path("runs") / SOURCES[version])
    errors = []
    for i in range(1, max(CHECKS) + 1):
        action = pi.step(obs)
        raw, r, term, trunc, infos = advance(action)
        reward = rn.normalize(r, term)
        obs, endpoint = on.normalize_step(raw, term, trunc, infos)
        fields = reward, endpoint, term, trunc
        if update is None:
            update = trainer.OnlineUpdate(agent, pi, fields)
        update(*fields)
        step += n
        if i % args.log_interval == 0:
            for tag, value in zip(agent.metric_names, agent.metrics.cpu().tolist()):
                log.add_scalar("reproduction/" + tag, value, step)
                steps, values = original[tag]
                prior = values[steps == step]
                if len(prior):
                    errors.append(abs(value - prior[0]))
        if i in CHECKS:
            # Select ages before looking at actions or critic outputs. No fork
            # crosses the real 1,000-step reset in the next 512 transitions.
            valid = np.flatnonzero(env._episode_lengths + max(LENGTHS) < 1000)
            rows = valid[np.linspace(0, len(valid)-1, N, dtype=int)]
            assert len(set(rows)) == N
            state = dict(w=agent.w[rows].cpu(), obs=obs[rows].copy(),
                         physics=np.stack([integration_state(env._bases[j]) for j in rows]),
                         target=agent.target.state_dict(), target_writer=agent.target_writer.state_dict(),
                         step=step, rows=rows, age=env._episode_lengths[rows].copy())
            for key, norm in (("obs_norm", on), ("rew_norm", rn)):
                state[key] = {k: getattr(norm, k)[rows].copy() for k in ("means", "variances", "counts", "returns")
                              if hasattr(norm, k)}
            torch.save(state, folder / f"state_{i}.pt")
    print("reproduction", version, len(errors), "maximum absolute log difference", max(errors), flush=True)
    return float(max(errors))


def directions(agent, obs, w):
    z = w.detach().requires_grad_()
    a = policy(obs, z)
    q1, q2, h = agent.target(obs, z, a)
    q = torch.minimum(q1, q2)
    exact, da = torch.autograd.grad(q.sum(), (z, a))
    direct = direct_gradient(obs, w, da)
    fixed = exact - direct
    h = h.detach()
    full = direct + h
    def cosine(x, y):
        return F.cosine_similarity(x.flatten(1), y.flatten(1), dim=1)
    data = {"tail_vs_qw": cosine(h, fixed), "full_vs_q": cosine(full, exact),
            "direct_vs_full": cosine(direct, full), "tail_size": h.flatten(1).norm(dim=1),
            "direct_size": direct.flatten(1).norm(dim=1)}
    return {"full": full, "direct": direct, "value": exact, "tail": h,
            "action_only": full, "hold_full": full, "random": torch.randn_like(w), "zero": torch.zeros_like(w)}, data


@torch.no_grad()
def branch(env, advance, state, agent, direction, radius, mode, horizon):
    count = N
    for i, base in enumerate(env._bases):
        mujoco.mj_resetData(base.model, base.data)
        set_integration_state(base, state["physics"][i])
    env._episode_lengths[:] = state["age"]
    env._episode_returns.fill(0)
    on, rn = VectorObsNorm(count, (17,)), VectorRewardNorm(count, agent.args.gamma)
    for key, norm in (("obs_norm", on), ("rew_norm", rn)):
        for k, value in state[key].items():
            np.copyto(getattr(norm, k), value)
    obs = torch.as_tensor(state["obs"], device="cuda")
    base = state["w"].cuda()
    u = F.normalize(direction.flatten(1), dim=1).reshape_as(direction)
    w = base + radius * u
    action = policy(obs, base if mode in ("tail", "hold_full") else w)
    if mode == "action_only":
        w = base
    q1, q2, _ = agent.target(obs, w, action)
    q = torch.minimum(q1, q2).cpu().numpy()
    result = {"q": q.copy()}
    total = np.zeros((2, count), dtype=np.float64)
    for t in range(horizon):
        if t:
            action = policy(obs, w)
        raw, reward, term, trunc, _ = advance(action.cpu().numpy())
        if term.any() or trunc.any():
            raise RuntimeError("Unexpected fork reset")
        r = rn.normalize(reward, term)
        successor = torch.as_tensor(on.normalize(raw), device="cuda")
        w, _ = agent.target_writer(w, obs, action, torch.as_tensor(r, device="cuda"), successor)
        obs = successor
        total += agent.args.gamma**t * np.stack((r, reward))
        if t+1 in LENGTHS:
            for name, x in zip(("norm", "raw"), total):
                result[f"{name}_{t+1}"] = x.copy()
    return result


def pair(env, advance, state, agent, direction, radius, mode, horizon):
    plus = branch(env, advance, state, agent, direction, radius, mode, horizon)
    minus = branch(env, advance, state, agent, direction, -radius, mode, horizon)
    return {k: (v - minus[k]) / (2 * radius) for k, v in plus.items()}


def audit(agent, folder, log):
    summaries = {}
    with closing(make_mujoco_vector_env("HalfCheetah-v4", N, num_threads=8)) as env:
        env.reset(seed=1)
        advance = make_rollout_step(env)
        for i in CHECKS:
            state = torch.load(folder / f"state_{i}.pt", map_location="cpu", weights_only=False)
            agent.target.load_state_dict(state["target"])
            agent.target_writer.load_state_dict(state["target_writer"])
            obs, w = torch.as_tensor(state["obs"], device="cuda"), state["w"].cuda()
            dirs, diagnostics = directions(agent, obs, w)
            result = {k: v.cpu().numpy() for k, v in diagnostics.items()}
            dirs = {"zero": dirs.pop("zero"), **dirs}
            for name, direction in dirs.items():
                for radius in ((.01, .05) if name in ("full", "tail") else (.01,)):
                    horizon = 32 if name in ("action_only", "hold_full") else max(LENGTHS)
                    data = pair(env, advance, state, agent, direction, radius, name, horizon)
                    if name == "zero":
                        assert all(np.max(np.abs(x)) < 1e-6 for x in data.values()), {k: float(np.max(abs(x))) for k,x in data.items()}
                    if name in ("tail", "hold_full"):
                        assert np.max(np.abs(data["raw_1"])) == 0
                    label = name if radius == .01 else name + "_large"
                    for key, values in data.items():
                        result[f"{label}_{key}"] = values
            np.savez(folder / f"fork_{i}.npz", **result)
            summaries[i] = {}
            for key, values in result.items():
                assert np.isfinite(values).all()
                summary = dict(mean=float(values.mean()), win=float((values > 0).mean()),
                               se=float(values.std(ddof=1)/np.sqrt(N)))
                summaries[i][key] = summary
                log.add_scalar("audit/" + key, summary["mean"], state["step"])
            print("updates", i, {k: round(summaries[i][k]["mean"], 5) for k in
                  ("tail_vs_qw", "full_vs_q", "full_q", "full_norm_32", "full_norm_512", "tail_norm_512")}, flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, choices=(1, 2), required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    version = args.version
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    cfg = (v1 if version == 1 else v2).Args()
    folder = args.resume or Path("runs") / f"Audit__hc_weight_slope_v{version}__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as log:
        with closing(make_mujoco_vector_env(cfg.env_id, cfg.num_envs, num_threads=8)) as env:
            cls = WeightBellman if version == 1 else ProximalWeightBellman
            learner = cls(17, 6, cfg, "cuda")
            if args.resume:
                saved = load_scalars(folder)
                reference = load_scalars(Path("runs") / SOURCES[version])
                diff = max(float(abs(saved["reproduction/"+k][1] - reference[k][1][:24]).max())
                           for k in learner.metric_names)
            else:
                diff = collect(version, cfg, learner, env, folder, log)
        results = audit(learner, folder, log)
        (folder / "results.json").write_text(json.dumps(dict(max_log_error=diff, checkpoints=results), allow_nan=False))


if __name__ == "__main__":
    main()
