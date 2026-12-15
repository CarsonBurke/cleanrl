"""Matched full-window v3 refit timings and deviations. Run through mlq."""
import statistics
import time

import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_fast_v1 as fast
from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v3 as ref
from cleanrl.shared.runtime import configure_runtime


def relative(value, reference):
    return float((value - reference).norm() / reference.norm().clamp_min(1e-12))


@torch.no_grad()
def main():
    configure_runtime()
    torch.manual_seed(1)
    args = fast.Args()
    agent = fast.Agent(17, 6, args).cuda()
    n, k, batch = 131072, 15, args.posterior_chunk

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    obs, action = rand(n, 17), torch.rand(n, 6, device="cuda") * 0.4
    agent.features.start(obs[:batch])
    nxt, codes = obs + 0.05, rand(k, args.code_dim)
    cell, successor = agent.features.cell(obs), agent.features.cell(nxt)
    hats = agent.features.hats(action)
    data = dict(obs=obs, action=action, next_obs=nxt, reward=rand(n), discount=torch.full((n,), 0.99, device="cuda"),
                noise=rand(n, k), hats=hats)
    gram = sum(ref.block_gram(cell[i:i+batch], hats[i:i+batch], agent.features.cells) for i in range(0, n, batch))
    prior = 200 * rand(k, agent.features.cells, agent.features.block)

    def mixed(model, state, code):
        return fast.bootstrap_chunk(model, state, code, bf16=True)

    def compile_fn(fn):
        return torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    variants = {"v3": (ref, compile_fn(ref.bootstrap_chunk)), "shared": (fast, compile_fn(fast.bootstrap_chunk)),
                "mixed": (fast, compile_fn(mixed)), "shared-eager": (fast, fast.bootstrap_chunk)}
    weights = prior.clone()

    def fit(mode, sweeps):
        module, bootstrap = variants[mode]
        weights.copy_(prior)
        return module.fit_draws(agent, bootstrap, data, cell, successor, gram, weights, codes, prior, 0.2,
                                1e-6, sweeps, batch)

    print(torch.cuda.get_device_name(), torch.__version__, n, k, batch)
    for mode, (_, fn) in variants.items():
        fitted = fit(mode, args.sweeps).clone()
        a, q = fn(agent, nxt[:batch], codes)
        if mode == "v3":
            a_ref, q_ref, w_ref = a, q, fitted
        print(f"{mode} relative errors action={relative(a,a_ref):.5g} Q={relative(q,q_ref):.5g} "
              f"weights={relative(fitted,w_ref):.5g} Q_rms={(q-q_ref).square().mean().sqrt().item():.5g}")
        assert fitted.isfinite().all()
    # Replay the same Bellman design for all modes and isolate propagation of
    # the forward error from one sweep to the next. Use the full-window fit.
    for count in (1, 2, 4):
        baseline = fit("v3", count).clone()
        scale = float(baseline.norm() / prior.norm())
        for mode in ("shared", "mixed"):
            candidate = fit(mode, count)
            print(f"sweep={count} {mode} relative_weights={relative(candidate,baseline):.5g} "
                  f"v3_norm_over_prior={scale:.5g}")
    order = list(variants)
    for sweeps in (0, args.sweeps):
        times = {name: [] for name in order}
        for _ in range(len(order)):
            for mode in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                fit(mode, sweeps)
                torch.cuda.synchronize()
                times[mode].append(time.perf_counter() - start)
            order = order[1:] + order[:1]
        for mode, values in times.items():
            print(f"{mode} sweeps={sweeps} median={statistics.median(values):.4f}s range={min(values):.4f}-{max(values):.4f}s")


if __name__ == "__main__":
    main()
