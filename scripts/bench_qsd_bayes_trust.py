"""Component timings (and an optional kernel table) for qsd_bayes_trust v7/v8 actor pieces.

Builds the agent and trainers on synthetic HalfCheetah-shaped data (no envs), perturbs the
zero-init heads so the policy is non-degenerate, then times each actor component with
CUDA events. Timing only.

  .venv/bin/python scripts/bench_qsd_bayes_trust.py MODULE [--kernels]
"""
import argparse
import importlib
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch


def build(module, extra=()):
    import tyro

    args = module.validate_args(tyro.cli(module.Args, args=[
        "--num-envs", "16", "--critic-graph-block-size", "2", "--actor-gradient-batch-size", "1024",
        "--target", "ens_pess", *extra,
    ]))
    module.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
    )
    device = torch.device("cuda")
    agent = module.EnsembleAgent(envs, args).to(device)
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
        agent.critic.td_ms.fill_(1.0)
    trainer = module.EnsembleActorTrainer(agent, args, device)
    n = args.batch_size
    obs = torch.randn(n, 17, device=device)
    native = torch.rand(n, 6, device=device).clamp(0.05, 0.95)
    with torch.no_grad():
        alpha, beta = agent.policy(obs)
        logp = (torch.distributions.Beta(alpha, beta).log_prob(native) - agent.log_action_scale).sum(-1)
    return args, agent, trainer, (obs, native, logp, alpha, beta)


class Kappa:
    def socp_parameters(self):
        return 0.5, 0.5


def timed(label, fn, repeat=1):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    ms = 1e3 * (time.perf_counter() - start) / repeat
    print(f"{label:40s} {ms:9.2f} ms")
    return ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module")
    parser.add_argument("--kernels", action="store_true")
    options = parser.parse_args()
    module = importlib.import_module(options.module)
    args, agent, trainer, (obs, native, logp, alpha, beta) = build(module)
    trainer.socp_source = Kappa()
    generator = torch.Generator(device="cuda").manual_seed(0)
    run = lambda: trainer.train_rollout(obs, native, logp, generator, critic_observations=obs, old_alpha=alpha,
                                        old_beta=beta, encoder_version=0, skip_distill=False)
    run()
    run()
    timed("train_rollout (distill + socp)", run, 3)
    graphs = trainer.graphs
    if graphs[0] is not None:
        timed("gradient graph replay", graphs[0].replay, 50)
    else:
        timed("accumulate_gradient", trainer._accumulate_gradient, 5)
    timed("cg graph replay", graphs[1].replay, 100)
    n = trainer.mean_rows
    states = obs
    reference = (alpha, beta)
    candidate = (alpha * 1.01, beta)
    timed("paired_stats", lambda: trainer.paired_stats(states, reference, candidate, 3), 3)
    full_alpha, full_beta = alpha.repeat(2, 1), beta.repeat(2, 1)
    timed("expected_q_gain", lambda: trainer.expected_q_gain(full_alpha, full_beta, full_alpha * 1.01, full_beta, 3), 3)
    timed("candidate_kl", lambda: trainer._candidate_kl(trainer.cg_x, 0.0, full_alpha, full_beta), 20)
    if options.kernels:
        from torch.profiler import ProfilerActivity, profile

        vector = torch.randn_like(trainer.cg_x) * 1e-3
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                trainer.fisher_product(vector)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
        if graphs[0] is not None:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    trainer._gradient_step()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
        else:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                trainer._accumulate_gradient()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            trainer.paired_stats(states, reference, candidate, 3)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=70))


if __name__ == "__main__":
    main()
