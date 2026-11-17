"""Characterize the unedited SepClip control before proposing any edit.

Closed loop: returns under sampled / mean / mode actions (matched seeds), and a
frozen-vs-live normalization check. Open loop over the visited states: unit
activity, nonlinearity saturation, action saturation, and the policy KL caused
by mean-ablating each actor hidden unit. Writes JSON plus an npz of states.

Usage: python -m analysis.weight_space.diagnose OUT_DIR [--episodes N]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from analysis.weight_space import core


def unit_stats(trace, prefix):
    gate, up, product = (trace[f"{prefix}.{k}"] for k in ("gate", "up", "product"))
    return {
        "product_rms": product.pow(2).mean(0).sqrt().tolist(),
        "product_mean": product.mean(0).tolist(),
        "product_std": product.std(0).tolist(),
        "gate_mean": gate.mean(0).tolist(), "gate_std": gate.std(0).tolist(),
        "frac_gate_neg2": (gate < -2).float().mean(0).tolist(),       # silu nearly off
        "frac_gate_cap": (gate.abs() > 8).float().mean(0).tolist(),   # 4 tanh(g/4) past 90%
        "frac_up_cap": (up.abs() > 25).float().mean(0).tolist(),
        "up_std": up.std(0).tolist(),
    }


@torch.no_grad()
def ablation_kl(agent, obs, stage_name, base_alpha, base_beta):
    """KL(base || ablated) when one hidden unit's product is replaced by its mean."""
    stage = getattr(agent.actor, stage_name)[0]
    trace = core.trace_trunk(agent.actor, obs)
    means = trace[f"{stage_name}.product"].mean(0)
    results = []
    for unit in range(stage.hidden_dim):
        def hook(module, inputs, unit=unit):
            product = inputs[0].clone()
            product[:, unit] = means[unit]
            return (product,)
        handle = stage.down.register_forward_pre_hook(hook)
        alpha, beta = core.policy_params(agent, obs)
        handle.remove()
        kl = kl_divergence(Beta(base_alpha, base_beta), Beta(alpha, beta)).sum(-1)
        shift = (core.beta_mean(alpha, beta) - core.beta_mean(base_alpha, base_beta)) * 2
        results.append({"unit": unit, "kl_mean": float(kl.mean()), "kl_p99": float(kl.quantile(0.99)),
                        "mean_action_shift_rms": shift.pow(2).mean(0).sqrt().tolist()})
    return results


def gait(log):
    """Dominant period and cross-joint phase from joint angles (mean policy)."""
    angles = log["raw_obs"][:, 200:, 2:8]  # discard the start transient
    centered = angles - angles.mean(1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centered, axis=1)).mean((0, 2))
    freqs = np.fft.rfftfreq(centered.shape[1], d=0.05)
    peak = int(spectrum[1:].argmax() + 1)
    corr = np.corrcoef(centered.reshape(-1, 6).T)
    return {"dominant_hz": float(freqs[peak]), "period_steps": float(1 / freqs[peak] / 0.05),
            "joint_angle_corr": corr.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=128)
    args = parser.parse_args()
    core.configure()
    ckpt = core.load_control()
    agent = core.build_agent(ckpt.model)
    report = {"checkpoint": str(ckpt.path), "file_sha256": ckpt.file_sha256,
              "global_step": ckpt.global_step, "closed_loop": {}}

    logs = {}
    for mode in core.ACTION_MODES:
        start = time.time()
        result = core.rollout(agent, ckpt, episodes=args.episodes, mode=mode, record=mode != "mode")
        logs[mode] = result.pop("log", None)
        report["closed_loop"][mode] = {k: core.summarize(v) for k, v in result.items()}
        report["closed_loop"][mode]["returns"] = result["return"].tolist()
        report["closed_loop"][mode]["seconds"] = time.time() - start
        print(mode, report["closed_loop"][mode]["return"], flush=True)
    live = core.rollout(agent, ckpt, episodes=args.episodes, mode="sample", live_norm=True)
    report["closed_loop"]["sample_live_norm"] = {k: core.summarize(v) for k, v in live.items()}
    report["closed_loop"]["live_minus_frozen"] = core.paired(
        live["return"], np.array(report["closed_loop"]["sample"]["returns"]))
    print("live-frozen", report["closed_loop"]["live_minus_frozen"], flush=True)

    # Open loop over states the stochastic policy actually visits (the benchmark's
    # distribution), subsampled for the per-unit scans.
    obs_all = torch.as_tensor(logs["sample"]["obs"].reshape(-1, 17), device=core.DEVICE)
    obs = obs_all[torch.randperm(len(obs_all), generator=torch.Generator().manual_seed(0))[:32768].to(core.DEVICE)]
    with torch.no_grad():
        trace = core.trace_trunk(agent.actor, obs)
        alpha, beta = core.policy_params(agent, obs)
    report["obs_clip_frac"] = (obs.abs() >= core.OBS_CLIP).float().mean(0).tolist()
    report["obs_std_normalized"] = obs.std(0).tolist()
    report["units"] = {s: unit_stats(trace, s) for s in ("first", "second")}
    report["stage_norm"] = {s: [float(trace[f"{s}.norm"].quantile(q)) for q in (0.01, 0.5, 0.99)]
                            for s in ("first", "second")}
    report["residual_norm"] = [float(trace["residual.norm"].quantile(q)) for q in (0.01, 0.5, 0.99)]
    kappa = alpha + beta
    mean_action = 2 * core.beta_mean(alpha, beta) - 1
    report["policy"] = {
        "kappa_median": kappa.median(0).values.tolist(),
        "mean_action_abs_median": mean_action.abs().median(0).values.tolist(),
        "frac_mean_beyond_0.9": (mean_action.abs() > 0.9).float().mean(0).tolist(),
        "phys_std_median": (2 * (alpha * beta / (kappa ** 2 * (kappa + 1))).sqrt()).median(0).values.tolist(),
        "head_logit_mean": trace["output"].mean(0).tolist(),
        "head_logit_std": trace["output"].std(0).tolist(),
        "head_bias": agent.actor.head[0].bias.tolist(),
        "readout_gain": agent.actor.readout_gain.tolist(),
    }
    report["ablation"] = {s: ablation_kl(agent, obs, s, alpha, beta) for s in ("first", "second")}
    report["gait"] = {mode: gait(logs[mode]) for mode in ("sample", "mean")}
    core.write_json(args.out / "diagnose.json", report)
    np.savez_compressed(args.out / "states.npz",
                        **{f"{mode}_{key}": logs[mode][key][:16] for mode in ("sample", "mean")
                           for key in ("obs", "raw_obs", "action", "alpha", "beta")})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
