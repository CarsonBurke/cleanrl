"""Critic staleness audit for the SepClip control: does PPO's pre-update critic hurt the actor?

PPO computes GAE once with V_k, which was fit to rollouts of pi_{k-1}, then trains the actor on
those frozen advantages. Fitting the critic to the new rollout first could remove that lag, or it
could memorise each sample's return: V(s_t) then absorbs part of Q(s_t, a_t) and the advantage
the actor needs shrinks.

Cross-fitting separates the two on saved control snapshots, with no environment steps. The
rollout's 16 envs are split into halves; replaying the critic's real update (saved Adam moments,
learning rate and clip) on one half gives a critic that has seen fresh pi_k data, but not the
other half. Actor and critic have disjoint parameters, so a critic-only replay is exact.

Critics, each evaluated per half:
- ``pre``: the critic PPO actually used.
- ``cross_e``: ``e`` critic steps on the other half (out of sample).
- ``full_e``: ``e`` critic steps on the whole batch (in sample), i.e. what recomputing GAE after
  epoch ``e`` would use. ``full_10`` must reproduce the saved post-update critic.

Readouts:
- MC error. ``G_t``, a discounted reward sum over K steps with gamma^K < 1% plus a 1%-weight
  ``pre`` bootstrap, is an unbiased sample of V^{pi_k}(s_t). Differences in E(V - G)^2 between
  critics are differences in squared error to V^{pi_k}, because the Var(G | s) noise cancels.
  They are reported as a fraction of Var(A_pre), with standard errors over envs. In-sample
  critics fit the noise too, so their MC error is optimistic.
- Advantages: correlation and std ratio against ``A_pre``; the actor's policy gradient at ratio 1
  and its cosine to the ``A_pre`` gradient. ``noise_floor`` is the cosine between the two halves'
  ``A_pre`` gradients, i.e. what sampling noise alone does to the direction.

Decision rules, fixed before the first run:
- Negligible: cross_10 cuts held-out MC error by < 5% of Var(A_pre) and its gradient cosine to
  pre is > 0.95. Keep PPO's order.
- Material (MC cut >= 10% of Var(A_pre), or cosine < 0.9) and full_e matches cross_e (std
  ratio within 5%, gradient cosine > 0.95): per-epoch GAE recompute captures it. Run that.
- Material but full_e diverges from cross_e: leakage, so the variant needs cross-fitted
  advantages instead.
Limitation: cross critics see half the data, and these are states the control reached.

    python scripts/audit_sepclip_critic_staleness.py OUTPUT_JSON RUN_DIR [RUN_DIR ...]
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl import ppo_continuous_action_sepclip_transition_microscopy_v12 as v12
from cleanrl.shared.ppo_loop import compute_gae
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
STEPS = (1, 2, 5, 10)
MC_RESIDUAL = 0.01


def fake_envs():
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32))


def adam_parameters(agent, args):
    """Parameters in the order the run's Adam saw them (v12.make_optimizers)."""
    if args["actor_optimizer"] == "adam":
        return list(agent.parameters())
    if args["normuon_network"] != "actor":
        raise ValueError("critic matrices are not on Adam; an exact critic replay is impossible")
    matrices = {id(layer.weight) for stage in (agent.actor.first, agent.actor.second)
                for layer in (stage[0].gate, stage[0].up, stage[0].down)}
    return [p for p in agent.parameters() if id(p) not in matrices]


def critic_values(agent, obs):
    with torch.no_grad():
        return agent.critic(obs).flatten()


def gae(agent, data, gamma, lam):
    T, N = data["rewards"].shape
    values = critic_values(agent, data["obs"]).view(T, N)
    transition = critic_values(agent, data["transition_obs"].flatten(0, 1)).view(T, N)
    tail = critic_values(agent, data["next_obs"][-1])
    advantages, _ = compute_gae(data["rewards"], values, data["terminations"], data["truncations"],
                                transition, tail, gamma, lam)
    return advantages, values


def replay_critic(agent, snapshot, data, columns):
    """The run's critic update restricted to env ``columns``; returns critic states at STEPS."""
    agent.load_state_dict(snapshot["model"])
    args = snapshot["args"]
    optimizer = torch.optim.Adam(adam_parameters(agent, args), lr=args["learning_rate"], eps=1e-5, fused=True)
    optimizer.load_state_dict(snapshot["optimizer"])
    obs = data["obs"].view(*data["rewards"].shape, -1)[:, columns].flatten(0, 1)
    returns = data["returns"].view(data["rewards"].shape)[:, columns].flatten()
    critic = tuple(agent.critic.parameters())
    states = {}
    for step in range(1, args["update_epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        value = agent.critic(obs).flatten()
        (args["vf_coef"] * 0.5 * (value - returns).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(critic, args["max_grad_norm"], foreach=True)
        optimizer.step()
        agent.normalize_matrices()
        if step in STEPS:
            states[step] = {k: v.detach().clone() for k, v in agent.critic.state_dict().items()}
    return states


def mc_targets(data, pre_values, gamma):
    """K-step discounted sums with a gamma^K < 1% ``pre`` bootstrap, and their validity mask."""
    rewards, T = data["rewards"], data["rewards"].shape[0]
    K = int(np.ceil(np.log(MC_RESIDUAL) / np.log(gamma)))
    boundary = torch.maximum(data["terminations"], data["truncations"])
    discounts = gamma ** torch.arange(K, device=DEVICE, dtype=torch.float64)
    targets = torch.zeros_like(rewards, dtype=torch.float64)
    valid = torch.zeros_like(rewards, dtype=torch.bool)
    for t in range(T - K):
        window = slice(t, t + K)
        targets[t] = (discounts[:, None] * rewards[window].double()).sum(0) + gamma ** K * pre_values[t + K].double()
        valid[t] = boundary[window].sum(0) == 0
    return targets, valid, K


def policy_gradient(agent, data, advantages, columns):
    """Actor gradient of PPO's surrogate at ratio 1 on ``columns``."""
    shape = data["rewards"].shape
    obs = data["obs"].view(*shape, -1)[:, columns].flatten(0, 1)
    native = data["native"].view(*shape, -1)[:, columns].flatten(0, 1)
    alpha, beta = (F.softplus(agent.actor(obs)) + 1.0).chunk(2, dim=-1)
    logprob = agent.action_logprob(alpha, beta, native)
    agent.zero_grad(set_to_none=True)
    (-(advantages[:, columns].flatten().detach() * logprob).mean()).backward()
    gradient = torch.cat([p.grad.flatten() for p in agent.actor.parameters()])
    agent.zero_grad(set_to_none=True)
    return gradient


def mc_error(values, targets, valid, columns):
    """Per-env mean squared error to the MC target on valid steps, (envs,)."""
    error = (values.double() - targets).square()
    mask = valid[:, columns]
    return (error[:, columns] * mask).sum(0) / mask.sum(0).clamp_min(1)


def paired(reference, other, scale):
    """Mean and env-level standard error of (reference - other) / scale."""
    difference = (reference - other) / scale
    return {"mean": difference.mean().item(), "se": (difference.std() / difference.numel() ** 0.5).item()}


def audit_snapshot(path, agent):
    snapshot = torch.load(path, map_location=DEVICE, weights_only=False)
    args = snapshot["args"]
    if args["num_minibatches"] != 1 or args["clip_vloss"]:
        raise ValueError("replay assumes full-batch updates without value clipping")
    gamma, lam = args["gamma"], args["gae_lambda"]
    tr = snapshot["transitions"]
    T, N = tr["rewards"].shape
    data = {"rewards": tr["rewards"], "terminations": tr["terminations"], "truncations": tr["truncations"],
            "obs": snapshot["batch"]["obs"].float(), "native": snapshot["batch"]["native"],
            "returns": snapshot["batch"]["returns"],
            "transition_obs": torch.as_tensor(tr["normalized_transition_obs"], device=DEVICE),
            "next_obs": torch.as_tensor(tr["normalized_next_obs"], device=DEVICE)}
    halves = (torch.arange(N // 2, device=DEVICE), torch.arange(N // 2, N, device=DEVICE))

    agent.load_state_dict(snapshot["model"])
    a_pre, v_pre = gae(agent, data, gamma, lam)
    saved = snapshot["batch"]["advantages"].view(T, N)
    report = {"run": path.parent.name, "global_step": snapshot["global_step"],
              "gae_reproduction_max_abs": (a_pre - saved).abs().max().item(),
              "advantage_std": saved.std().item()}
    targets, valid, K = mc_targets(data, v_pre, gamma)
    report.update(mc_horizon=K, mc_valid_fraction=valid.float().mean().item())
    var_a = a_pre.var()

    full = replay_critic(agent, snapshot, data, torch.arange(N, device=DEVICE))
    after = torch.load(path.with_name(path.name.replace("diagnostic_snapshot", "diagnostic_updates")),
                       map_location=DEVICE, weights_only=False)["model_after_update"]
    report["full_replay_max_abs_vs_saved"] = max(
        (full[args["update_epochs"]][k] - after[f"critic.{k}"]).abs().max().item() for k in full[args["update_epochs"]])
    cross = [replay_critic(agent, snapshot, data, halves[1 - h]) for h in range(2)]

    agent.load_state_dict(snapshot["model"])
    g_pre = [policy_gradient(agent, data, a_pre, columns) for columns in halves]
    report["noise_floor_gradient_cosine"] = F.cosine_similarity(g_pre[0], g_pre[1], dim=0).item()
    pre_err = torch.cat([mc_error(v_pre, targets, valid, c) for c in halves])

    arms = {}
    for kind in ("cross", "full"):
        for step in STEPS:
            advantages, values, errors, cosines = [], [], [], []
            for h, columns in enumerate(halves):
                agent.critic.load_state_dict(cross[h][step] if kind == "cross" else full[step])
                a, v = gae(agent, data, gamma, lam)
                advantages.append(a[:, columns])
                errors.append(mc_error(v, targets, valid, columns))
                cosines.append(F.cosine_similarity(policy_gradient(agent, data, a, columns), g_pre[h], dim=0).item())
            a = torch.cat(advantages, 1).flatten()
            base = torch.cat([a_pre[:, c] for c in halves], 1).flatten()
            arms[f"{kind}_{step}"] = {
                "mc_error_cut_over_var_adv": paired(pre_err, torch.cat(errors), var_a),
                "adv_corr_to_pre": torch.corrcoef(torch.stack((a, base)))[0, 1].item(),
                "adv_std_ratio_to_pre": (a.std() / base.std()).item(),
                "actor_gradient_cosine_to_pre": float(np.mean(cosines)),
            }
    # In sample against out of sample at matched steps: the leakage readout.
    for step in STEPS:
        c_adv, f_adv = [], []
        for h, columns in enumerate(halves):
            agent.critic.load_state_dict(cross[h][step])
            c_adv.append(gae(agent, data, gamma, lam)[0])
            agent.critic.load_state_dict(full[step])
            f_adv.append(gae(agent, data, gamma, lam)[0])
        cos = [F.cosine_similarity(policy_gradient(agent, data, f_adv[h], c),
                                   policy_gradient(agent, data, c_adv[h], c), dim=0).item()
               for h, c in enumerate(halves)]
        c_all = torch.cat([c_adv[h][:, c] for h, c in enumerate(halves)], 1)
        f_all = torch.cat([f_adv[h][:, c] for h, c in enumerate(halves)], 1)
        arms[f"full_{step}"]["vs_cross"] = {"adv_std_ratio": (f_all.std() / c_all.std()).item(),
                                            "actor_gradient_cosine": float(np.mean(cos))}
    agent.load_state_dict(snapshot["model"])
    report["arms"] = arms
    return report


def main():
    output, runs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    agent = v12.Agent(fake_envs()).to(DEVICE)
    results = []
    for run in runs:
        for path in sorted(run.glob("diagnostic_snapshot_*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[1])):
            report = audit_snapshot(path, agent)
            results.append(report)
            print(json.dumps({k: v for k, v in report.items() if k != "arms"}))
            for name, arm in report["arms"].items():
                mc = arm["mc_error_cut_over_var_adv"]
                extra = arm.get("vs_cross", {})
                print(f"  {name:8s} mc_cut={mc['mean']:+.4f}±{mc['se']:.4f} corr={arm['adv_corr_to_pre']:.3f} "
                      f"std={arm['adv_std_ratio_to_pre']:.3f} gcos={arm['actor_gradient_cosine_to_pre']:.3f}"
                      + (f" | vs_cross std={extra['adv_std_ratio']:.3f} gcos={extra['actor_gradient_cosine']:.3f}"
                         if extra else ""))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
