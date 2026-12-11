# GPTD-TS update performance

[fast_v1](../cleanrl/sbopo/ppo_continuous_action_sbopo_gptd_ts_fast_v1.py)
defaults to v4's objective and FP32 arithmetic. It captures eager losses in
CUDA graphs and keeps the two-replay limit. Switching away from compiled
losses can change floating-point rounding. The comparison uses seed 1 and
16 HalfCheetah-v4 environments with two physics threads.

| Desired run | Additional flags |
| --- | --- |
| v4 | none |
| v5 | `--no-actor-mean` |
| v4 with only exploit behavior | `--no-thompson-behavior` |
| v5 with only exploit behavior | `--no-thompson-behavior --no-actor-mean` |

Both ablations keep posterior fitting enabled. For the v5 objective the
zero-zeta rows have zero bonus and zero bonus derivative for every action.
Only the other half of the batch needs Fourier features. Both actor halves
share the fixed encoder's state embedding. They require separate state-action
embeddings because their actions may differ.

## Measurements

Job 720 compared graph replays on a shared AMD GPU. Each entry is a median
over eight rotating timing blocks after warmup. The last column extrapolates
1,024 critic and 256 actor replays. It excludes target copies, posterior
work, rollout and startup. The job preceded the posterior reuse change.

| Update path | Critic ms | Actor ms | Replay seconds per rollout |
| --- | ---: | ---: | ---: |
| v4 compiled | 2.103 | 4.875 | 3.401 |
| v4 eager | 2.097 | 4.090 | 3.194 |
| fast FP32 | 1.909 | 3.997 | 2.978 |
| fast BF16 in both trunks | 2.530 | 2.361 | 3.195 |

The fast FP32 estimate is 12.5% shorter than compiled v4. Critic
replays dominate because they occur four times as often. The eager v4
and fast FP32 critic execute the same model, so their timing difference
gives a sense of contention noise. Do not extrapolate these measurements
to a whole-run speedup.

Use `.venv/bin/python scripts/compare_sbopo_runs.py --overlap --targets 1000 5000 7500`
to compare the paired runs. It excludes the first interval and uses the same
step endpoint for both learning curves. The overlap section separately
reports throughput during concurrent wall time. Check the competing jobs
with `mlq`. Comparisons at different training ages can include different
window fill levels, especially during the first eight iterations.

## What changes during fitting

The posterior design rows are differences of fixed Fourier features of
the observed and discounted successor state-action pairs. Between the two
posterior fits the critic changes and the actor stays fixed. Only the
residual vector changes. The second fit reuses the Gram eigensystem, selected
hyperparameters and posterior sketch, and recomputes the projected residual
with the original chunk boundaries. Recompute the full fit if the window,
normalization, feature map, next actions or discounts change.

The optional `--target-block 16` samples sixteen successive minibatches with
the original random draw shapes. It computes the fixed embeddings and twin
target values together. The online encoder still computes its own next-state
target every step. The block length must divide the target refresh period
and critic step count. The graph reads a device cursor, and each block
starts a fresh cursor before its first optimizer step.

| Experimental flag | Scope |
| --- | --- |
| `--action-grad-only` | FP32 actor backward skips the fixed state columns of linear layers |
| `--actor-bf16` | BF16 encoder and critic trunks during actor optimization. Actor policy, Q readouts, normalization reductions and belief stay FP32 |
| `--critic-bf16` | BF16 trunks during critic fitting, retained for timing comparisons |

The [benchmark](../scripts/benchmark_sbopo_updates.py) rotates variants and
restores per-variant generator state between timing blocks. Run it through
`mlq`. The batch2 and batch4 cases keep sampled row counts and the target
refresh period in samples fixed. They take half or a quarter as many Adam
steps. Treat both as algorithm experiments and check their learning curves
before adopting them.
