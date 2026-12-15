"""Forward-only HalfCheetah test of the Gaussian update on random behavior data.

The first block sets normalization and a pilot linear regression. The second
sets output scales from the pilot's prediction errors. Discard the pilot fit.
Score each evidence block before assimilating it once. Hold the last two
blocks out of all fitting. Each block spans one complete episode in 16 lanes.
NLL uses raw units and averages marginal scores per output. A standardized
MSE of one indicates agreement in scale, without implying Gaussian errors.
"""
import math
import statistics
import time
from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.gaussian_condition import GaussianWeights
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime


def collect():
    rng = np.random.default_rng(1)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", 16, num_threads=2)) as env:
        state, _ = env.reset(seed=1)
        box = env.single_action_space
        actions = rng.uniform(box.low, box.high, size=(10, 1000, 16, *box.shape)).astype(np.float32)
        rows = np.empty((10, 1000, 16, 41), dtype=np.float64)
        for episode, batch in zip(rows, actions):
            for step, (row, action) in enumerate(zip(episode, batch)):
                nxt, reward, terminated, truncated, info = env.step(action)
                if terminated.any() or not np.all(truncated == (step == 999)):
                    raise RuntimeError("expected 1000-step HalfCheetah episodes")
                final = np.stack(info["final_observation"]) if truncated.all() else nxt
                row[:, :17], row[:, 17:23] = state, action
                row[:, 23], row[:, 24:] = reward, final - state
                state = nxt
    return torch.as_tensor(rows.reshape(10, 16000, 41), device="cuda")


def calibrate(rows):
    inputs, targets = rows.split((23, 18), -1)
    x = (inputs - inputs[0].mean(0)) / inputs[0].std(0).clamp_min(1e-8)
    x = torch.nn.functional.pad(x, (0, 1), value=1)
    centered = targets - targets[0].mean(0)
    pilot = torch.linalg.solve(x[0].T @ x[0], x[0].T @ centered[0])
    scale = (centered[1] - x[1] @ pilot).square().mean(0).sqrt().clamp_min(1e-8)
    prior = GaussianWeights(x.new_zeros(24, 18), torch.eye(24, device=x.device, dtype=x.dtype) / 24)
    return prior, x, centered / scale, scale


def score(label, belief, x, y, scale):
    predicted, variance = belief.predict(x, 1.0)
    squared = (y - predicted).square()
    raw = squared * scale.square()
    standardized = squared / variance[:, None]
    nll = 0.5 * (math.log(2 * math.pi) + standardized + variance.log()[:, None]) + scale.log()
    for name, columns in (("reward", slice(0, 1)), ("delta", slice(1, None))):
        metrics = torch.stack([raw[:, columns].mean(), nll[:, columns].mean(),
                               standardized[:, columns].mean(), (standardized[:, columns] <= 1.96**2).double().mean(),
                               (variance - 1).mean()])
        if not torch.isfinite(metrics).all():
            raise FloatingPointError(f"nonfinite scores at {label}")
        print(f"{label:16} {name:6}", *(f"{v:.7g}" for v in metrics.tolist()))


@torch.no_grad()
def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    prior, x, y, scale = calibrate(collect())
    print(torch.cuda.get_device_name(), "FP64, 24 features, 18 outputs, 16000 transitions per block")
    print("stage            output raw_mse raw_nll standardized_mse coverage95 latent_variance_scaled")
    belief = prior
    for block in range(2, 8):
        score(f"before_{block+1}", belief, x[block], y[block], scale)
        belief = belief.condition_batch(x[block], y[block], 1.0)
    for label, model in (("prior_holdout", prior), ("post_holdout", belief)):
        score(label, model, x[8:].flatten(0, 1), y[8:].flatten(0, 1), scale)

    # Time the same update from the same input belief. No duplicate assimilation.
    elapsed = []
    for _ in range(31):
        torch.cuda.synchronize()
        start = time.perf_counter()
        prior.condition_batch(x[2], y[2], 1.0)
        torch.cuda.synchronize()
        elapsed.append(1e3 * (time.perf_counter() - start))
    print(f"median_ms={statistics.median(elapsed):.4f} over 31 warmed, synchronized batch updates")


if __name__ == "__main__":
    main()
