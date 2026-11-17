"""Attribute saved v9 GAE actor gradients to rewards and Q-value bootstraps.

Run through mlq. Restores the behavior actor and first actual CUDA shuffle;
does not train, collect new data, or attribute causal improvements in returns.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cleanrl.shared.ppo_loop import device_minibatches, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime

RUN = ROOT / "runs/HalfCheetah-v4__q_sale_v9_fresh_gae__1__1794630623"
COMPONENTS = ("total", "reward", "value", "current_baseline", "future_bootstrap")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_components(labels, indices, normalize):
    """Every component gets its own mean and the SAME total-label std.

    Centering is a linear operation. Dividing each component by its own
    standard deviation would destroy the original PPO gradient decomposition.
    """
    selected = labels[:, indices]
    if not normalize:
        return selected, torch.ones((), device=labels.device)
    scale = selected[0].std() + 1e-8
    return (selected-selected.mean(-1, keepdim=True))/scale, scale


def flat_gradients(losses, parameters):
    return torch.stack([
        torch.cat([part.reshape(-1) for part in torch.autograd.grad(
            loss, parameters, retain_graph=i < len(losses)-1)])
        for i, loss in enumerate(losses.unbind())
    ]).detach()


def relative_error(left, right):
    return float(((left-right).norm()/right.norm().clamp_min(1e-12)).detach().cpu())


def gradient_statistics(gradients, max_grad_norm):
    g = np.asarray(gradients, dtype=np.float64)
    norms = np.linalg.norm(g, axis=1)
    denominator = float(g[0]@g[0])
    shares = g@g[0]/denominator if denominator > 0 else np.full(len(g), np.nan)
    cosines = (g@g.T)/np.maximum(norms[:, None]*norms[None], 1e-30)
    return {
        "norms": dict(zip(COMPONENTS, norms.tolist())),
        "signed_projection_shares": dict(zip(COMPONENTS, shares.tolist())),
        "cosine_matrix": cosines.tolist(),
        "reward_plus_value_share": float(shares[1]+shares[2]),
        "reward_plus_baseline_plus_future_share": float(shares[1]+shares[3]+shares[4]),
        "reward_plus_value_gradient_relative_error": float(np.linalg.norm(g[1]+g[2]-g[0])/max(norms[0], 1e-30)),
        "three_component_gradient_relative_error": float(np.linalg.norm(g[1]+g[3]+g[4]-g[0])/max(norms[0], 1e-30)),
        "clip_factor_if_this_objective_were_stepped": float(min(1., max_grad_norm/(norms[0]+1e-6))),
    }


def make_loss_fn(agent):
    def objective(observations, native, old_logprobs, weights):
        alpha, beta = agent.policy(observations)
        distribution = Beta(alpha, beta, validate_args=False)
        logprobs = (distribution.log_prob(native)-agent.log_action_scale).sum(-1)
        ratio = (logprobs-old_logprobs).exp()
        # Inside the PPO clipping interval the true surrogate equals this
        # linear objective, including at ratio=1. Clipping is checked below.
        return -(weights*ratio[None]).mean(-1), ratio
    return graph_compile(objective)


def behavior_reconstruction(agent, observations, native, batch):
    def statistics(obs, actions):
        alpha, beta = agent.policy(obs)
        logprobs = (Beta(alpha, beta, validate_args=False).log_prob(actions)-agent.log_action_scale).sum(-1)
        return alpha, beta, logprobs
    with torch.no_grad():
        reconstructed = graph_compile(statistics)(observations, native)
        reference = (batch["alpha"], batch["beta"], batch["old_logprobs"])
        report = {}
        for name, actual, saved in zip(("alpha", "beta", "old_logprobs"), reconstructed, reference):
            atol = 1e-5 if name == "old_logprobs" else 1e-6
            torch.testing.assert_close(actual, saved, rtol=1e-6, atol=atol,
                                       msg=f"saved behavior {name} does not reconstruct under training precision")
            report[name] = {"maximum_absolute_error": float((actual-saved).abs().max().cpu()),
                            "bitwise_equal": torch.equal(actual, saved), "rtol": 1e-6, "atol": atol}
    return report


def audit_checkpoint(path, module, out_dir):
    started = time.monotonic()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    module_hash = sha(module.__file__)
    if checkpoint.get("implementation_sha256") != module_hash:
        raise ValueError("checkpoint implementation hash does not match selected module")
    if not checkpoint.get("prefit_matches_audit") or not checkpoint.get("prefit"):
        raise ValueError("checkpoint lacks the behavior actor matching its saved rollout")
    saved = checkpoint["args"]
    args = module.Args(**{f.name: saved[f.name] for f in fields(module.Args) if f.name in saved})
    if args.actor_mode != "gae" or args.ent_coef != 0:
        raise ValueError("this decomposition requires the GAE actor and zero entropy bonus")
    batch = {k: v.cuda() for k, v in checkpoint["audit_batch"].items() if isinstance(v, torch.Tensor)}
    observations = batch["observations"]
    native = batch["native_actions"]
    count, state_dim = observations.shape
    action_dim = native.shape[-1]
    if count != args.num_steps*args.num_envs or count % args.num_minibatches:
        raise ValueError("saved flattened rollout does not match configured minibatches")
    minibatch_size = count//args.num_minibatches
    spaces = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1., 1., (action_dim,), dtype=np.float32))
    agent = module.Agent(spaces, args).cuda()
    agent.load_state_dict(checkpoint["agent"])
    agent.actor.load_state_dict(checkpoint["prefit"]["actor"])
    agent.requires_grad_(False)
    agent.actor.requires_grad_(True)
    parameters = tuple(agent.actor.parameters())
    reconstruction = behavior_reconstruction(agent, observations, native, batch)
    generator = torch.Generator(device="cuda")
    if checkpoint.get("actor_shuffle_state") is None:
        raise ValueError("actual initial minibatch cannot be recovered without shuffle state")
    generator.set_state(checkpoint["actor_shuffle_state"].cpu())
    minibatches = device_minibatches(count, minibatch_size, "cuda", generator)
    permutation = torch.cat(minibatches)
    zeros = torch.zeros((args.num_steps, args.num_envs), device="cuda")
    gae = get_gae_fn(compiled=True, mode="default", explicit_next_values=True)
    with torch.no_grad():
        reward, _ = gae(batch["rewards"].view_as(zeros), zeros,
                        batch["terminations"].view_as(zeros), batch["truncations"].view_as(zeros),
                        zeros, args.gamma, args.gae_lambda)
        total = batch["gae_advantages"]
        reward = reward.flatten().clone()
        value = total-reward
        baseline = -batch["mc_baseline"]
        future = value-baseline
        labels = torch.stack((total, reward, value, baseline, future))
        if not torch.equal(batch["actor_advantages"], total):
            raise ValueError("saved actor labels are not the saved GAE labels")
        value_consistency = (batch["gae_returns"]-total+baseline).abs().max()
        if float(value_consistency.cpu()) > 2e-4:
            raise ValueError("saved GAE returns and value baseline do not agree")
        weights = torch.empty_like(labels)
        scales = []
        for index in minibatches:
            normalized, scale = normalized_components(labels, index, args.norm_adv)
            weights[:, index] = normalized
            scales.append(scale)
        first_weights = weights[:, minibatches[0]]
    objective = make_loss_fn(agent)
    actual_objective = graph_compile(lambda obs, acts, lp, advantages:
        module.actor_loss(agent, obs, acts, lp, advantages, args)[0])
    arrays = {
        "permutation": permutation.cpu().numpy(),
        "component_advantages": labels.cpu().numpy(),
        "component_normalized_weights": weights.cpu().numpy(),
        "normalizer_scales": torch.stack(scales).cpu().numpy(),
    }
    result = {}
    for scope, index, selected_weights in (
        ("actual_first_minibatch", minibatches[0], first_weights),
        ("all_initial_minibatch_objectives_mean", permutation, weights[:, permutation]),
    ):
        losses, ratios = objective(observations[index], native[index], batch["old_logprobs"][index], selected_weights)
        ratio_error = float((ratios.detach()-1).abs().max().cpu())
        if ratio_error >= args.clip_coef or ratio_error > 1e-3:
            raise ValueError(f"restored behavior ratio is not one: max error {ratio_error}")
        gradients = flat_gradients(losses, parameters)
        stats = gradient_statistics(gradients.cpu().numpy(), args.max_grad_norm)
        stats.update({"rows": len(index), "maximum_behavior_ratio_error": ratio_error,
                      "component_loss_values": dict(zip(COMPONENTS, losses.detach().cpu().tolist()))})
        if stats["reward_plus_value_gradient_relative_error"] > 1e-4 or stats["three_component_gradient_relative_error"] > 1e-4:
            raise AssertionError("gradient decomposition failed linearity contract")
        if scope == "actual_first_minibatch":
            actual_loss = actual_objective(observations[index], native[index], batch["old_logprobs"][index], total[index])
            actual_gradient = flat_gradients(actual_loss[None], parameters)[0]
            stats["actual_clipped_ppo_gradient_relative_error"] = relative_error(gradients[0], actual_gradient)
            if stats["actual_clipped_ppo_gradient_relative_error"] > 1e-4:
                raise AssertionError("linear component objective differs from actual first PPO objective")
            arrays["actual_first_clipped_ppo_gradient"] = actual_gradient.cpu().numpy()
        arrays[f"{scope}_component_gradients"] = gradients.cpu().numpy()
        result[scope] = stats
    arrays["saved_values"] = (-baseline).cpu().numpy()
    arrays["saved_rewards"] = batch["rewards"].cpu().numpy()
    arrays["saved_terminations"] = batch["terminations"].cpu().numpy()
    arrays["saved_truncations"] = batch["truncations"].cpu().numpy()
    step = checkpoint["counters"]["global_step"]
    stem = out_dir/f"gae_signal_{step}"
    np.savez_compressed(str(stem)+"_arrays.npz", **arrays)
    report = {
        "checkpoint": str(Path(path).resolve()), "checkpoint_sha256": sha(path),
        "module": module.__name__, "module_sha256": module_hash, "script_sha256": sha(__file__),
        "global_step": step, "component_order": COMPONENTS,
        "parameter_layout": [{"name": n, "shape": list(p.shape), "numel": p.numel()} for n, p in agent.actor.named_parameters()],
        "protocol": {
            "actor_source": "saved prefit behavior actor", "policy_ratio": "verified near one, clipping inactive",
            "reward_component": "GAE(actual saved normalized rewards, zero values, zero next values)",
            "value_component": "saved total GAE minus reward-only GAE",
            "current_baseline_component": "negative saved Monte Carlo V_Q(s_t)",
            "future_bootstrap_component": "value component plus saved V_Q(s_t)",
            "normalization": ("each actual shuffled minibatch: subtract each component mean, divide all by total advantage std + 1e-8"
                              if args.norm_adv else "no advantage centering or scaling"),
            "gradient_sign": "training loss descent gradient, before global norm clipping and Adam",
            "aggregate_scope": "average of all initial minibatch objectives at the SAME behavior actor; not sequential PPO optimizer updates",
            "gamma": args.gamma, "gae_lambda": args.gae_lambda, "norm_adv": args.norm_adv,
            "num_minibatches": args.num_minibatches, "minibatch_size": minibatch_size,
            "ent_coef": args.ent_coef, "max_grad_norm": args.max_grad_norm,
        },
        "interpretation_limits": [
            "GAE has no independent Q(s,a)-minus-baseline actor term; Q enters through state-value baseline and bootstraps.",
            "Signed projection shares sum to one, can be negative or above one, and are not percentages of causal return improvement or Adam updates.",
            "A state baseline has zero expected score gradient before sample normalization, but a finite rollout and sample centering can give nonzero gradients.",
            "Reward-only and value-only components cancel large terms; relative norms alone do not measure useful actor signal.",
        ],
        "dependencies": {"torch": str(torch.__version__), "numpy": np.__version__,
                         "shared_gae_sha256": sha(ROOT/"cleanrl/shared/ppo_loop.py"),
                         "graph_compile_sha256": sha(ROOT/"cleanrl/shared/rollout_graph.py"),
                         "runtime_sha256": sha(ROOT/"cleanrl/shared/runtime.py")},
        "precision": precision_metadata(),
        "behavior_reconstruction": reconstruction,
        "saved_value_consistency_max_error": float(value_consistency.cpu()),
        "advantage_standard_deviations": dict(zip(COMPONENTS, labels.std(-1).cpu().tolist())),
        "scopes": result, "elapsed_seconds": time.monotonic()-started,
    }
    Path(str(stem)+".json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def math_contracts(module):
    """CUDA compiled differentiation, GAE linearity, common scaling, shuffle replay."""
    torch.manual_seed(1)
    count, state_dim, action_dim = 128, 5, 2
    args = module.Args()
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), dtype=np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (action_dim,), dtype=np.float32))
    agent = module.Agent(spaces, args).cuda()
    parameters = tuple(agent.actor.parameters())
    observations = torch.randn(count, state_dim, device="cuda")
    native = torch.rand(count, action_dim, device="cuda").clamp(.01, .99)
    with torch.no_grad():
        alpha, beta = graph_compile(agent.policy)(observations)
        old_lp = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1).clone()
    rewards = torch.randn(8, 16, device="cuda")
    values, next_values = torch.randn_like(rewards), torch.randn_like(rewards)
    terms = torch.zeros_like(rewards, dtype=torch.bool)
    truncs = terms.clone()
    terms[3, 0], truncs[4, 1] = True, True
    gae = get_gae_fn(compiled=True, mode="default", explicit_next_values=True)
    total, _ = gae(rewards, values, terms, truncs, next_values, .99, .95)
    total = total.clone()
    reward, _ = gae(rewards, torch.zeros_like(values), terms, truncs, torch.zeros_like(values), .99, .95)
    reward = reward.clone()
    value_direct, _ = gae(torch.zeros_like(rewards), values, terms, truncs, next_values, .99, .95)
    value_direct = value_direct.clone()
    gae_error = relative_error(total, reward+value_direct)
    total, reward, baseline = total.flatten().clone(), reward.flatten().clone(), -values.flatten()
    labels = torch.stack((total, reward, total-reward, baseline, total-reward-baseline))
    objective = make_loss_fn(agent)
    errors = {}
    for normalize in (False, True):
        weights, _ = normalized_components(labels, torch.arange(count, device="cuda"), normalize)
        expected_total = (total-total.mean())/(total.std()+1e-8) if normalize else total
        torch.testing.assert_close(weights[0], expected_total)
        losses, _ = objective(observations, native, old_lp, weights)
        gradients = flat_gradients(losses, parameters)
        stats = gradient_statistics(gradients.cpu().numpy(), .5)
        errors[str(normalize)] = stats
        assert stats["reward_plus_value_gradient_relative_error"] < 1e-4
        assert stats["three_component_gradient_relative_error"] < 1e-4
        assert abs(stats["reward_plus_value_share"]-1) < 1e-4
        assert abs(stats["reward_plus_baseline_plus_future_share"]-1) < 1e-4
        if normalize:
            actual = graph_compile(lambda obs, acts, lp, advantages:
                module.actor_loss(agent, obs, acts, lp, advantages, args)[0])
            actual_gradient = flat_gradients(actual(observations, native, old_lp, total)[None], parameters)[0]
            error = relative_error(gradients[0], actual_gradient)
            assert error < 1e-4
            stats["actual_clipped_ppo_gradient_relative_error"] = error
    gen = torch.Generator(device="cuda").manual_seed(1)
    state = gen.get_state()
    first = torch.cat(device_minibatches(count, 32, "cuda", gen))
    gen.set_state(state)
    second = torch.cat(device_minibatches(count, 32, "cuda", gen))
    assert torch.equal(first, second)
    assert gae_error < 1e-5
    return {"passed": True, "gae_linearity_relative_error": gae_error,
            "gradient_contracts": errors, "cuda_shuffle_replay_exact": True}


def plot_reports(reports, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    names = ("reward", "current_baseline", "future_bootstrap")
    for ax, scope in zip(axes, ("actual_first_minibatch", "all_initial_minibatch_objectives_mean")):
        positions = np.arange(len(reports))
        for i, name in enumerate(names):
            values = [100*r["scopes"][scope]["signed_projection_shares"][name] for r in reports]
            ax.bar(positions+(i-1)*.24, values, .24, label=name)
        ax.set_xticks(positions, [f"{r['global_step']/1e6:.1f}M" for r in reports])
        ax.axhline(0, color="black", linewidth=.7)
        ax.set_title("Actual first minibatch" if scope.startswith("actual") else "All initial minibatch objectives")
        ax.set_ylabel("Signed share of total loss gradient (%)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir/"gae_signal_projection_shares.png", dpi=160)
    plt.close(fig)


def precision_metadata():
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "gae_compile_mode": "default"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=Path)
    parser.add_argument("--module", default="cleanrl.ppo_continuous_action_q_sale_fast_v9")
    parser.add_argument("--out-dir", type=Path, default=ROOT/"benchmarks/q_sale_v9/gae_signal")
    parser.add_argument("--contracts-only", action="store_true")
    cli = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this audit requires CUDA; CPU model execution is not supported")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    module = importlib.import_module(cli.module)
    cli.out_dir.mkdir(parents=True, exist_ok=True)
    if cli.contracts_only:
        report = math_contracts(module)
        report.update({"script_sha256": sha(__file__), "module_sha256": sha(module.__file__),
                       "precision": precision_metadata()})
        (cli.out_dir/"gae_signal_contracts.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report), flush=True)
        return
    paths = cli.checkpoint or [RUN/f"checkpoint_{step}.pt" for step in (1015424, 3014272, 7011968)]
    reports = [audit_checkpoint(path, module, cli.out_dir) for path in paths]
    plot_reports(reports, cli.out_dir)
    (cli.out_dir/"gae_signal_index.json").write_text(json.dumps({"checkpoints": [r["checkpoint"] for r in reports],
        "steps": [r["global_step"] for r in reports], "script_sha256": sha(__file__)}, indent=2)+"\n")
    for report in reports:
        print(json.dumps({"step": report["global_step"], "scopes": report["scopes"]}), flush=True)


if __name__ == "__main__":
    main()
