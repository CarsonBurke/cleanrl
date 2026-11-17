"""Trained-weight behavior/learner policy and staging audit; submit through mlq.

No training or environment rollouts. Host inference intentionally uses the
production host mirror; all learner/distribution computations use CUDA.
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

from cleanrl import ppo_continuous_action_sepclip_enn_author_init_v3 as model
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler


def summary(x):
    x = x.detach().double().flatten()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite result")
    q = torch.quantile(x, torch.tensor([0., .5, .95, 1.], device="cuda", dtype=torch.float64))
    return dict(mean=float(x.mean()), rms=float(x.square().mean().sqrt()),
                min=float(q[0]), median=float(q[1]), p95=float(q[2]), max=float(q[3]))


def host_outputs(mirror, sampler, observations):
    logits = np.empty((len(observations), 12), dtype=np.float32)
    alpha, beta = np.empty((len(observations), 6), np.float32), np.empty((len(observations), 6), np.float32)
    for start in range(0, len(observations), 16):
        stop = start + 16
        local = mirror(observations[start:stop])
        logits[start:stop] = local
        if sampler.fused:
            a, b = sampler._graph.concentration(local)
        else:
            a, b = beta_concentrations_host(local)
        alpha[start:stop], beta[start:stop] = a, b
    return tuple(torch.as_tensor(x, device="cuda") for x in (logits, alpha, beta))


@torch.no_grad()
def staging_check(agent, mirror, sampler, observations):
    transfer = RolloutTransfer(3, 16, (17,), "cuda", fields={"observations": (17,), "native_actions": (6,)})
    expected_obs, expected_native, physical_error = [], [], []
    rng = np.random.default_rng(1)
    try:
        for step in range(3):
            obs = observations[16 * step:16 * (step + 1)].copy()
            native, physical = sampler(mirror(obs), rng)
            expected_obs.append(obs.copy())
            expected_native.append(native.copy())
            physical_error.append(float(np.max(np.abs(physical - (-1 + 2 * native)))))
            transfer.push(step, np.zeros(16, np.float32), np.zeros(16, bool), np.zeros(16, bool),
                          observations=obs, native_actions=native)
            # Exercise the real ownership contracts: both sources may now be reused.
            obs.fill(99)
            sampler(mirror(observations[48:64]), rng)
        batch = transfer.upload()
        obs_error = (batch.fields["observations"] - torch.as_tensor(np.stack(expected_obs), device="cuda")).abs().max()
        native_error = (batch.fields["native_actions"] - torch.as_tensor(np.stack(expected_native), device="cuda")).abs().max()
        if obs_error != 0 or native_error != 0:
            raise AssertionError("staged fields were overwritten by source reuse")
        return dict(observation_max_error=float(obs_error), native_action_max_error=float(native_error),
                    physical_rescaling_max_error=max(physical_error))
    finally:
        transfer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(1)
    envs = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                           single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32))
    agent = model.Agent(envs).cuda().eval()

    def policy(observations, native):
        logits = agent.actor(observations)
        alpha, beta = (F.softplus(logits) + 1).chunk(2, -1)
        return logits, alpha, beta, agent.action_logprob(alpha, beta, native)
    gpu_policy = torch.compile(policy, fullgraph=True, options={"triton.cudagraphs": False})
    report = dict(scope="trained saved-batch behavior/learner agreement and buffer ownership; no return inference", snapshots=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in args.snapshots:
        snapshot = torch.load(path, map_location="cuda", weights_only=False)
        batch = snapshot["batch"]
        observations = batch["obs"].detach().cpu().numpy().copy()
        sampler = make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
        row = dict(snapshot=str(path), step=snapshot["global_step"], fused_sampler=sampler.fused,
                   source_matches_current=snapshot["source"] == Path(model.__file__).read_text(), phases={})
        agent.load_state_dict(snapshot["pre_update"]["model"])
        mirror = model.ResidualHostMirror(agent.actor, 16)
        first_host = mirror(observations[:16]).copy()
        for phase, state in (("pre", snapshot["pre_update"]["model"]), ("post", snapshot["model"])):
            agent.load_state_dict(state)
            if phase == "post":
                row["unrefreshed_mirror_still_matches_pre"] = bool(np.array_equal(mirror(observations[:16]), first_host))
                mirror.refresh()
            with torch.no_grad():
                logits, alpha, beta, logprob = gpu_policy(batch["obs"], batch["native"])
                host_logits, host_a, host_b = host_outputs(mirror, sampler, observations)
                gpu_dist, host_dist = Beta(alpha.double(), beta.double()), Beta(host_a.double(), host_b.double())
                gpu_lp = gpu_dist.log_prob(batch["native"].double()).sum(-1)
                host_lp = host_dist.log_prob(batch["native"].double()).sum(-1)
                logratio = gpu_lp - host_lp
                metrics = dict(logit_error=summary(host_logits - logits), alpha_error=summary(host_a - alpha),
                               beta_error=summary(host_b - beta), true_behavior_to_learner_kl=summary(kl_divergence(host_dist, gpu_dist).sum(-1)),
                               native_logprob_error_fp64=summary(logratio),
                               sample_approx_kl_from_host_mismatch=summary(torch.expm1(logratio) - logratio),
                               native_lower_clip_count=int((batch["native"] <= 1e-6).sum()),
                               native_upper_clip_count=int((batch["native"] >= 1 - 1e-6).sum()))
                if phase == "pre":
                    metrics["saved_gpu_old_logprob_error_fp32"] = summary(logprob - batch["logprob"])
                row["phases"][phase] = metrics
            print(json.dumps(dict(step=row["step"], phase=phase,
                                 kl_mean=metrics["true_behavior_to_learner_kl"]["mean"],
                                 max_logit_error=max(abs(metrics["logit_error"]["min"]), abs(metrics["logit_error"]["max"])))), flush=True)
        row["staging"] = staging_check(agent, mirror, sampler, observations)
        report["snapshots"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.out), snapshots=len(report["snapshots"]))), flush=True)


if __name__ == "__main__":
    main()
