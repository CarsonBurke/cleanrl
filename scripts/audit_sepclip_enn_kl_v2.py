"""CUDA checkpoint audit: exact KL, sampled-estimator tails and mean/scale motion.

Run through mlq. This is fixed-state distribution analysis, not a return test.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Beta, kl_divergence

from cleanrl import ppo_continuous_action_sepclip_enn_author_init_v3 as enn
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.runtime import configure_runtime
from scripts._runs import find_runs, load_scalars


def summary(x):
    x = x.detach().double().flatten()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite diagnostic values")
    q = torch.quantile(x, torch.tensor([0., .05, .5, .95, .99, 1.], device=x.device, dtype=x.dtype))
    return dict(mean=float(x.mean()), rms=float(x.square().mean().sqrt()),
                min=float(q[0]), p05=float(q[1]), median=float(q[2]),
                p95=float(q[3]), p99=float(q[4]), max=float(q[5]))


def tail_share(x, fraction):
    x = x.detach().double().flatten()
    count = max(1, int(np.ceil(len(x) * fraction)))
    return float(x.topk(count).values.sum() / x.sum().clamp_min(1e-30))


def log_beta(a, b):
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def correlation(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30))


class Inspector:
    def __init__(self, module):
        envs = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                               single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32))
        self.agent = module.Agent(envs).cuda().eval()
        def forward(obs):
            return self.agent.actor(obs)
        self.forward = torch.compile(forward, fullgraph=True, options={"triton.cudagraphs": False})

    @torch.no_grad()
    def inspect(self, old_state, new_state, batch, num_envs):
        obs, native = batch["obs"], batch["native"]
        self.agent.load_state_dict(old_state)
        old_logits = self.forward(obs).clone()
        a32, b32 = (F.softplus(old_logits) + 1).chunk(2, -1)
        old_logprob32 = (Beta(a32, b32, validate_args=False).log_prob(native) - self.agent.log_action_scale).sum(-1)
        a, b = a32.double(), b32.double()
        self.agent.load_state_dict(new_state)
        new_logits = self.forward(obs)
        na32, nb32 = (F.softplus(new_logits) + 1).chunk(2, -1)
        new_logprob32 = (Beta(na32, nb32, validate_args=False).log_prob(native) - self.agent.log_action_scale).sum(-1)
        na, nb = na32.double(), nb32.double()
        old, new = Beta(a, b), Beta(na, nb)
        dimension_kl = kl_divergence(old, new)
        exact = dimension_kl.sum(-1)
        logratio = (new.log_prob(native.double()) - old.log_prob(native.double())).sum(-1)
        sample = torch.expm1(logratio) - logratio
        production_logratio = new_logprob32 - batch["logprob"]
        production_sample = (production_logratio.exp() - 1) - production_logratio

        old_c, new_c = a + b, na + nb
        old_m, new_m = a / old_c, na / new_c
        mean_only = Beta(new_m * old_c, (1 - new_m) * old_c)
        scale_only = Beta(old_m * new_c, (1 - old_m) * new_c)
        mean_kl = kl_divergence(old, mean_only).sum(-1)
        scale_kl = kl_divergence(old, scale_only).sum(-1)

        # For the unclamped continuous Beta law, E_old[(p_new/p_old)^2]
        # is finite iff 2*a_new>a_old and 2*b_new>b_old for every action.
        valid = ((2 * na > a) & (2 * nb > b)).all(-1)
        moment = log_beta(a[valid], b[valid]) + log_beta(2 * na[valid] - a[valid], 2 * nb[valid] - b[valid]) - 2 * log_beta(na[valid], nb[valid])
        result = dict(states=len(obs),
                      old_policy_saved_logprob_max_error=float((old_logprob32 - batch["logprob"]).abs().max()),
                      exact_kl=summary(exact), exact_kl_top1_share=tail_share(exact, .01),
                      exact_kl_top5_share=tail_share(exact, .05),
                      exact_kl_fraction_above={str(t): float((exact > t).double().mean()) for t in (.01, .05, .1, .3, 1.)},
                      sampled_k3=summary(sample), sampled_k3_top1_share=tail_share(sample, .01),
                      sampled_k3_top5_share=tail_share(sample, .05),
                      production_sampled_k3_mean=float(production_sample.mean()),
                      logratio=summary(logratio), exact_vs_sample_state_correlation=correlation(exact, sample),
                      old_concentration=summary(old_c), new_concentration=summary(new_c),
                      physical_mean_change_rms=float((2 * (new_m - old_m)).square().mean().sqrt()),
                      concentration_ratio=summary(new_c / old_c),
                      physical_variance_ratio=summary((4 * na * nb / (new_c.square() * (new_c + 1)))
                                                     / (4 * a * b / (old_c.square() * (old_c + 1)))),
                      mean_only_kl=summary(mean_kl), concentration_only_kl=summary(scale_kl),
                      dimension_kl_means=dimension_kl.mean(0).cpu().tolist(),
                      unclamped_importance_second_moment_infinite_state_fraction=float((~valid).double().mean()),
                      unclamped_finite_log_second_moment=summary(moment.sum(-1)) if valid.any() else None,
                      actual_native_boundary_fraction=float(((native <= 1e-6) | (native >= 1 - 1e-6)).double().mean()),
                      advantage_abs=summary(batch["advantages"].abs()),
                      abs_advantage_exact_kl_correlation=correlation(batch["advantages"].abs(), exact),
                      return_minus_value_vs_advantage_max_error=float((batch["returns"] - batch["values"] - batch["advantages"]).abs().max()),
                      env_exact_kl_means=exact.reshape(-1, num_envs).mean(0).cpu().tolist(),
                      env_sampled_k3_means=sample.reshape(-1, num_envs).mean(0).cpu().tolist())
        return result


def scalar_history():
    rows, histories = {}, {}
    patterns = ["__sepclip_enn_dct_v1_", "__sepclip_enn_free_bandwidth_v2__", "__sepclip_enn_author_init_v3__"]
    for path in find_runs([Path("runs")], patterns):
        data = load_scalars(path, {"losses/approx_kl"})
        steps, values = data["losses/approx_kl"]
        histories[path.name] = steps, values
    common_end = min(int(steps[-1]) for steps, _ in histories.values())
    for name, (steps, values) in histories.items():
        row = {}
        for label, end in (("full_duration", int(steps[-1])), ("common_window", common_end)):
            keep = (steps >= 250_000) & (steps <= end)
            s, v = steps[keep], values[keep]
            largest = np.argsort(v)[-8:][::-1]
            row[label] = dict(first_step=250000, last_step=end, samples=len(v), median=float(np.median(v)),
                              p95=float(np.quantile(v, .95)), p99=float(np.quantile(v, .99)),
                              fraction_over_0p1=float(np.mean(v > .1)),
                              largest=[dict(step=int(s[i]), kl=float(v[i])) for i in largest])
        rows[name] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="append", type=Path, required=True)
    parser.add_argument("--historical-control-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(1)
    inspect_enn, inspect_control = Inspector(enn), Inspector(control)
    result = dict(scope="Actual saved full-update endpoints on their own recorded rollout states, not a benchmark test.",
                  qualifications=["The sampled training metric is recorded before the tenth step; endpoint metrics here follow all ten steps.",
                                  "Mean-only/concentration-only distribution-coordinate probes are nonadditive and need not be realizable by the actor.",
                                  "Importance second-moment conditions concern the continuous, unclamped Beta law; sampler clipping bounds actual native actions.",
                                  "Return-minus-old-value equals saved GAE advantage by construction and is not an independent critic-quality test.",
                                  "Historical SiTU checkpoints are from the older8454-return control, not the fresh8923-return run.",
                                  "Isolated TensorBoard peak updates have no saved checkpoints, so their exact KL cannot be reconstructed."],
                  scalar_history=scalar_history(), checkpoints=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in args.snapshot:
        snapshot = torch.load(path, map_location="cuda", weights_only=False)
        row = dict(kind="enn_v3", path=str(path), step=snapshot["global_step"],
                   metrics=inspect_enn.inspect(snapshot["pre_update"]["model"], snapshot["model"], snapshot["batch"], snapshot["args"]["num_envs"]))
        result["checkpoints"].append(row)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(dict(kind=row["kind"], step=row["step"], exact_kl=row["metrics"]["exact_kl"]["mean"])), flush=True)
    for step in (4013696, 7995008):
        path = args.historical_control_dir / f"diagnostic_snapshot_{step}.pt"
        after_path = args.historical_control_dir / f"diagnostic_updates_{step}.pt"
        if not path.exists() or not after_path.exists():
            raise FileNotFoundError("missing true historical pre/post pair")
        snapshot = torch.load(path, map_location="cuda", weights_only=False)
        after = torch.load(after_path, map_location="cuda", weights_only=False)
        if snapshot["global_step"] != after["global_step"]:
            raise ValueError("control pair step mismatch")
        row = dict(kind="historical_situ", path=str(path), post_path=str(after_path), step=step,
                   metrics=inspect_control.inspect(snapshot["model"], after["model_after_update"], snapshot["batch"], snapshot["args"]["num_envs"]))
        result["checkpoints"].append(row)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(dict(kind=row["kind"], step=row["step"], exact_kl=row["metrics"]["exact_kl"]["mean"])), flush=True)


if __name__ == "__main__":
    main()
