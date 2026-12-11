"""ROCm cost and numerical checks for one shared-design RLSVI window, via mlq.

The standalone workload uses a separable Fourier product until a trainer
supplies its own map. Times include synchronization and exclude data generation.
"""
import argparse
import math
import statistics
import time

import torch

from cleanrl.sbopo.ppo_continuous_action_sbopo_rlsvi_v2 import Actor
from cleanrl.shared.rlsvi_refit import WindowGram, full_precision, ridge_solve, spectral_solve
from cleanrl.shared.runtime import configure_runtime


def measure(name, fn, repeats):
    result = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        del result
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    print(f"{name:32s} median={statistics.median(times):9.3f} ms min={min(times):9.3f} ms")
    return result


def relative(actual, expected):
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-12))


def fourier(rows, directions, phase):
    return math.sqrt(2 / directions.shape[1]) * torch.cos(rows @ directions + phase)


def product(state, action):
    return (state.unsqueeze(2) * action.unsqueeze(1)).flatten(1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=4096)
    options = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    device = torch.device("cuda")
    batch, slots, samples, code_dim, width = 16384, 8, 15, 16, 64
    rows, dim = batch * slots, width**2
    print(torch.cuda.get_device_name(), torch.__version__, f"{rows=} {dim=} {samples=} {options.chunk=}")
    print("Proxy map: tensor product of 64 state and 64 action Fourier features")

    def rand(*shape):
        return torch.randn(*shape, device=device)

    def bench(label, fn):
        return measure(label, fn, options.repeats)

    actor = Actor(17, code_dim, 6, 256).to(device)
    # Nonzero code columns exercise the 15 distinct next actions of a trained policy.
    actor.net[0].weight[:, 17:].normal_(std=0.1)
    codes = rand(samples, code_dim)
    obs, next_obs, action = rand(rows, 17), rand(rows, 17), rand(rows, 6).tanh()
    state_dirs, action_dirs = rand(17, width) / math.sqrt(17), rand(6, width)
    state_phase, action_phase = rand(width), rand(width)
    state = fourier(obs, state_dirs, state_phase)
    next_state = fourier(next_obs, state_dirs, state_phase)
    act = fourier(action, action_dirs, action_phase)
    targets, prior = rand(rows, samples), rand(dim, samples)
    cache = WindowGram(slots, dim, device)
    for slot in range(slots):
        part = slice(slot * batch, (slot + 1) * batch)
        cache.replace(slot, product(state[part], act[part]))
    fresh = product(state[:batch], act[:batch])
    reference = cache.gram.clone()
    cache.rebase_every = 10000
    incremental = bench("Gram subtract/add + GEMM", lambda: cache.replace(0, fresh))
    print(f"relative Gram drift={relative(incremental, reference):.3g}")
    cache.rebase_every = 1
    gram = bench("Gram resummed + GEMM", lambda: cache.replace(0, fresh))

    def moments():
        result = torch.zeros(dim, samples, device=device)
        for start in range(0, rows, batch):
            part = slice(start, start + batch)
            result.addmm_(product(state[part], act[part]).T, targets[part])
        return result

    rhs = bench("15 RHS incl feature assembly", moments)
    ridge = 0.01
    chol = bench("Cholesky + 15 solves", lambda: ridge_solve(gram, rhs, prior, ridge))
    weights, kept = bench("eigh + 15 solves", lambda: spectral_solve(gram, rhs, prior, ridge, 1e-6))
    print(f"kept={int(kept)} ridge vs thresholded relative weight difference={relative(chol, weights):.3g}")

    def forward(bf16=False, explicit=False):
        out = torch.empty(rows, samples, device=device)
        actions = torch.empty(rows, samples, 6, device=device)
        w = weights.T.contiguous().view(samples, width, width)
        for start in range(0, rows, options.chunk):
            part = slice(start, start + options.chunk)
            n = next_obs[part].shape[0]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                a = actor(next_obs[part].repeat(samples, 1), codes.repeat_interleave(n, dim=0))
            a = a.float()
            actions[part] = a.view(samples, n, 6).transpose(0, 1)
            af = fourier(a, action_dirs, action_phase).view(samples, n, width)
            if explicit:
                features = next_state[part][None, :, :, None] * af[:, :, None, :]
                values = torch.bmm(features.flatten(2), w.view(samples, dim, 1)).squeeze(-1)
            else:
                # (s tensor a) dot vec(W_k) = (s @ W_k) dot a
                values = ((next_state[part] @ w) * af).sum(-1)
            out[part] = values.T
        return actions, out

    _, naive = bench("actor + explicit psi dot w", lambda: forward(explicit=True))
    a, values = bench("actor + factorized psi dot w", forward)
    torch.testing.assert_close(values, naive, rtol=2e-4, atol=2e-4)
    b, approx = bench("BF16 actor + FP32 factors", lambda: forward(bf16=True))
    f = fourier(a.flatten(0, 1), action_dirs, action_phase)
    g = fourier(b.flatten(0, 1), action_dirs, action_phase)
    print(f"relative BF16 error: actions={relative(b,a):.5g} action_features={relative(g,f):.5g} "
          f"predictions={relative(approx,values):.5g}")
    print(f"peak allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    with full_precision():
        main()
