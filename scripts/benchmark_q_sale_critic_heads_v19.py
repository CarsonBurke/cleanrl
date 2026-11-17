"""Scalar critic-head reduction candidate; CUDA-only execution belongs in mlq.

Keeps the exact eight Linear parameters, initialization, state and saved Adam
layout. Only the scalar heads change from narrow GEMM to elementwise reduction.
Require FP32/FP64 value/input/parameter/SALE-gradient and saved-Adam parity before
measuring complete 1024-update critic bursts in paired ABBA order.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_fast_v19 as module
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from scripts.profile_q_sale_critic_v19 import digest, restore_checkpoint, snapshot, restore, timed_rollout
from scripts.benchmark_q_sale_critic_fast_v19 import difference, optimizer_difference


class ReductionHeadCritic(module.Critic):
    def forward(self, state, action, zsa, zs):
        features = self.features(state, action, zsa, zs)
        values = (features*self.head_weight[:, None, :]).sum(-1)+self.head_bias[:, None]
        return values.T


def replace_heads(agent, args):
    for name in ("critic", "critic_target"):
        original = getattr(agent, name)
        changed = ReductionHeadCritic(agent.state_dim, agent.action_dim, args.zs_dim, args.hidden_dim).cuda()
        changed.load_state_dict(original.state_dict())
        for parameter, old in zip(changed.parameters(), original.parameters()):
            parameter.requires_grad_(old.requires_grad)
        setattr(agent, name, changed)


def compare(actual, expected, dtype):
    atol, rtol, relative_limit = (2e-4, 3e-5, 5e-4) if dtype == torch.float32 else (2e-9, 2e-9, 2e-8)
    message = None
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as error:
        message = str(error)
    error = float((actual-expected).norm()/expected.norm().clamp_min(1e-30))
    return {"passed": bool(message is None and np.isfinite(error) and error <= relative_limit),
            "max_abs": float((actual-expected).abs().max()), "relative_l2": error,
            "actual_norm": float(actual.norm()), "reference_norm": float(expected.norm()),
            "atol": atol, "rtol": rtol, "relative_l2_limit": relative_limit, "assertion": message}


def failures(value, prefix=""):
    result = []
    if isinstance(value, dict):
        if value.get("passed") is False or "runtime_error" in value:
            result.append(prefix)
        for key, child in value.items():
            if isinstance(child, (dict, list)):
                result.extend(failures(child, prefix+"/"+str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            result.extend(failures(child, prefix+"/"+str(index)))
    return result


def clean(value):
    if isinstance(value, dict):
        return {key: clean(child) for key, child in value.items()}
    if isinstance(value, list):
        return [clean(child) for child in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def contracts(checkpoint, args, agent, dtype):
    left = module.Critic(agent.state_dim, agent.action_dim, args.zs_dim, args.hidden_dim).cuda().to(dtype)
    right = ReductionHeadCritic(agent.state_dim, agent.action_dim, args.zs_dim, args.hidden_dim).cuda().to(dtype)
    saved = agent.critic.state_dict()
    left.load_state_dict(saved); right.load_state_dict(saved)
    assert list(left.state_dict()) == list(right.state_dict())
    history = checkpoint["training_history"]
    states = torch.as_tensor(history["observations"][0], device="cuda", dtype=dtype)
    actions = torch.as_tensor(history["actions"][0], device="cuda", dtype=dtype)
    encoder = copy.deepcopy(agent.fixed_encoder).to(dtype).requires_grad_(False)
    with torch.no_grad():
        zs = encoder.zs(states); zsa = encoder.zsa(zs, actions)
    originals = [value.detach().clone().requires_grad_() for value in (states, actions, zsa, zs)]
    proposed = [value.detach().clone().requires_grad_() for value in originals]
    forward_left, forward_right = graph_compile(left), graph_compile(right)
    lq, rq = forward_left(*originals), forward_right(*proposed)
    report = {"q_values": compare(rq, lq, dtype),
              "parameter_names": [name for name, _ in left.named_parameters()],
              "data_scope": "Matched canonical observations, physical actions and TD targets from training_history[0]. Features recomputed with current saved fixed encoder; a conditional current-model counterfactual, not historical gradient reconstruction."}
    targets = torch.as_tensor(checkpoint["training_history"]["targets"][0], device="cuda", dtype=dtype)
    lloss = module.lap_huber((lq-targets).abs(), args.min_priority)
    rloss = module.lap_huber((rq-targets).abs(), args.min_priority)
    lg = torch.autograd.grad(lloss, (*originals, *left.parameters()))
    rg = torch.autograd.grad(rloss, (*proposed, *right.parameters()))
    report["loss"] = compare(rloss, lloss, dtype)
    report["input_derivatives"] = [compare(actual, expected, dtype) for actual, expected in zip(rg[:4], lg[:4])]
    report["parameter_derivatives"] = [compare(actual, expected, dtype) for actual, expected in zip(rg[4:], lg[4:])]
    sale_gradients = []
    for critic in (left, right):
        current = actions.detach().clone().requires_grad_()
        fixed_zs = encoder.zs(states)
        q = critic(states, current, encoder.zsa(fixed_zs, current), fixed_zs).mean()
        sale_gradients.append(torch.autograd.grad(q, current)[0])
    report["full_sale_action_derivative"] = compare(sale_gradients[1], sale_gradients[0], dtype)
    opts = []
    for critic in (left, right):
        optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, fused=True, eps=1e-8)
        optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizers"]["critic"]))
        opts.append(optimizer)
    before = [{name: parameter.detach().clone() for name, parameter in critic.named_parameters()} for critic in (left, right)]
    for critic, gradients, optimizer in zip((left, right), (lg[4:], rg[4:]), opts):
        for parameter, gradient in zip(critic.parameters(), gradients):
            parameter.grad = gradient.detach().clone()
        optimizer.step()
    report["adam_parameters"] = [compare(actual, expected, dtype) for actual, expected in zip(right.parameters(), left.parameters())]
    report["adam_update_deltas"] = [compare(rp.detach()-before[1][name], lp.detach()-before[0][name], dtype)
                                      for (name, lp), (_, rp) in zip(left.named_parameters(), right.named_parameters())]
    report["adam_moments"] = []
    for lp, rp in zip(left.parameters(), right.parameters()):
        for key in ("exp_avg", "exp_avg_sq", "step"):
            report["adam_moments"].append(compare(opts[1].state[rp][key], opts[0].state[lp][key], dtype))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v19/head_reductions")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--contracts-only", action="store_true")
    cli = parser.parse_args()
    if cli.pairs < 2:
        parser.error("use at least two ABBA pairs")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; queue through mlq")
    torch.manual_seed(1)
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    def factory(heads):
        def create(agent, buffer, args, device):
            args.critic_autotune = cli.autotune
            if heads:
                replace_heads(agent, args)
            return module.CriticTrainer(agent, buffer, args, device)
        return create
    _, args, agent, _, reference = restore_checkpoint(checkpoint, module.__name__, factory(False))
    report = {"checkpoint": str(cli.checkpoint.resolve()), "checkpoint_sha256": digest(cli.checkpoint),
              "script_sha256": digest(__file__), "source_sha256": digest(module.__file__), "autotune": cli.autotune,
              "precision": "highest_FP32_TF32False", "contracts": {}}
    for dtype in (torch.float64, torch.float32):
        try:
            report["contracts"][str(dtype)] = contracts(checkpoint, args, agent, dtype)
        except Exception as error:
            report["contracts"][str(dtype)] = {"passed": False, "runtime_error": repr(error)}
    failed = failures(report["contracts"], "contracts")
    report["failed_contracts"], report["passed"] = failed, not failed
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    path = cli.output_dir/"head_reductions.json"
    path.write_text(json.dumps(clean(report), indent=2, allow_nan=False))
    if failed:
        print(json.dumps({"output": str(cli.output_dir), "passed": False, "failed_contracts": failed}), flush=True)
        raise SystemExit(2)
    if not cli.contracts_only:
        torch.manual_seed(7001)
        reference.capture(); initial = snapshot(reference)
        reference.train_rollout()
        _, _, _, _, changed = restore_checkpoint(checkpoint, module.__name__, factory(True))
        torch.cuda.set_rng_state(initial["rng"])
        changed.capture(); changed_initial = snapshot(changed)
        changed.train_rollout()
        restore(reference, initial); restore(changed, changed_initial)
        changed.refresh_feature_cache(refresh_policy=True)
        reference.graph.replay(); reference_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(changed_initial["rng"]); changed.graph.replay()
        torch.cuda.synchronize()
        parity = difference(reference, changed)
        parity["rng_equal"] = bool(torch.equal(reference_rng, torch.cuda.get_rng_state()))
        parity["optimizers"] = optimizer_difference(reference, changed)
        rows = []
        for pair in range(cli.pairs):
            for label, trainer, state in (("baseline", reference, initial), ("candidate", changed, changed_initial),
                                          ("candidate", changed, changed_initial), ("baseline", reference, initial)):
                restore(trainer, state)
                rows.append({"pair": pair, "arm": label, **timed_rollout(trainer)})
        base = [row["wall_s"] for row in rows if row["arm"] == "baseline"]
        fast = [row["wall_s"] for row in rows if row["arm"] == "candidate"]
        ratios = [np.mean([row["wall_s"] for row in rows if row["pair"] == pair and row["arm"] == "baseline"])
                  /np.mean([row["wall_s"] for row in rows if row["pair"] == pair and row["arm"] == "candidate"])
                  for pair in range(cli.pairs)]
        report.update({"single_step_parity": parity, "mean_wall_speedup": float(np.mean(base)/np.mean(fast)),
                       "abba_pair_mean_speedups": ratios, "timings": rows,
                       "scope": "Complete1024-SGD critic bursts on the production19 cache/fusion path, all refresh/sample/optimizer work retained. No aggregate or E2E speed claim."})
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(report), indent=2, allow_nan=False))
    print(json.dumps({key: value for key, value in report.items() if key not in ("timings", "contracts")}), flush=True)


if __name__ == "__main__":
    main()
