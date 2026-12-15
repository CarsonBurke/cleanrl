"""Compare complete Bellman-residual refits on one matched HalfCheetah-size window via mlq."""
import statistics
import time

import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_fast_v2 as fast
from cleanrl.shared.runtime import configure_runtime


@torch.no_grad()
def main():
    configure_runtime()
    torch.manual_seed(1)
    torch.backends.cuda.preferred_linalg_library("cusolver")
    args = fast.Args()
    agent = fast.Agent(17, 6, args).cuda()
    rows, samples = args.num_envs * args.num_steps * args.window, args.num_envs - 1

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    obs = rand(rows, 17)
    nxt = obs + 0.1 * rand(rows, 17)
    agent.features.start(obs[:args.posterior_chunk])
    codes = rand(samples, args.code_dim)
    # Simulate collected actions with nearly on-policy data and a second set
    # of behavior codes, instead of independent uniform actions.
    behavior = rand(samples + 1, args.code_dim)
    action = agent.thompson(obs, behavior.repeat(rows // args.num_envs, 1))
    action[::args.num_envs] = agent.exploit(obs[::args.num_envs])
    data = dict(obs=obs, next_obs=nxt, action=action, reward=rand(rows),
                discount=torch.full((rows,), args.gamma, device="cuda"), noise=rand(rows, samples))
    cell, successor = agent.features.cell(obs), agent.features.cell(nxt)
    prior = 200 * rand(samples, agent.features.cells, agent.features.block)

    def mixed(agent, obs, codes):
        return fast.bootstrap_chunk(agent, obs, codes, bf16=True)

    bootstrap = {name: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
                 for name, fn in (("fp32", fast.bootstrap_chunk), ("mixed", mixed))}
    modes = ["fp32-direct", "fp32-cg", "mixed-direct", "mixed-cg"]
    stats = {mode: fast.SolveStats() for mode in modes}
    timings = {mode: [] for mode in modes}

    def fit(mode):
        precision, solver = mode.split("-")
        return fast.fit_draws(agent, bootstrap[precision], data, cell, successor, prior, 0.2, 1e-6,
                              args.solve_group, args.posterior_chunk, codes, stats=stats[mode],
                              initial=prior if solver == "cg" else None)[0]

    off = torch.rand_like(action[:4096]) * 2 - 1
    print(torch.cuda.get_device_name(), torch.__version__, f"{rows=} {samples=}")
    for mode in modes:
        fitted = fit(mode)
        if mode == "fp32-direct":
            reference = fitted
        diff = fitted - reference
        delta = fast.epistemic(diff, cell[:4096], agent.features.hats(action[:4096]))
        delta_off = fast.epistemic(diff, cell[:4096], agent.features.hats(off))
        print(mode, "relative weights", float(diff.norm()/reference.norm()),
              "on-data prediction RMS", float(delta.square().mean().sqrt()),
              "uniform prediction RMS", float(delta_off.square().mean().sqrt()))
    for _ in range(len(modes)):
        for mode in modes:
            torch.cuda.synchronize()
            start = time.perf_counter()
            fitted = fit(mode)
            torch.cuda.synchronize()
            timings[mode].append(time.perf_counter() - start)
            assert fitted.isfinite().all()
        modes = modes[1:] + modes[:1]
    for mode, times in timings.items():
        print(mode, f"median={statistics.median(times):.4f}s range={min(times):.4f}-{max(times):.4f}s",
              stats[mode].scalars())


if __name__ == "__main__":
    main()
