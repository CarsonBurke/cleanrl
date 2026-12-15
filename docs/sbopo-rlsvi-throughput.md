# RLSVI performance on AMD ROCm

[fast_v2](../cleanrl/sbopo/ppo_continuous_action_sbopo_rlsvi_fast_v2.py) uses
the v4 per-draw Bellman-residual posterior. [fast_v1](../cleanrl/sbopo/ppo_continuous_action_sbopo_rlsvi_fast_v1.py)
preserves v3's fitted value iteration for comparisons only. The v3 reference
diverged at its first posterior fit. The earlier dense Fourier benchmark
(job 739) used a different feature map and does not measure either trainer.

## Forward computation

The 15 draws share each successor state. Split the input projections at
the boundary between fixed and varying inputs and add their contributions
before activation. This evaluates the state encoder and state-only columns
of the wide critic layers once per state. The action-dependent terms and both
Q heads are still evaluated for each draw. Floating-point reduction order
changes. The merged actor loss keeps separate observation samples, networks,
losses and optimizers. It shares one target-critic call across both batches.

Job 756 rotated four forward implementations on a synthetic 131,072-row
window with 15 codes, using the same agent and inputs. Times include the
current-action Q pass. Errors are relative norms against compiled v3 on the
first chunk. These measurements precede the v4 solver change.

| Bootstrap | Median seconds | Relative action error | Relative Q error |
| --- | ---: | ---: | ---: |
| Compiled v3 | 1.2564 | 0 | 0 |
| Shared projections, compiled FP32 | 0.8597 | 3.03e-7 | 6.72e-7 |
| Shared projections, eager FP32 | 0.9583 | 3.05e-7 | 6.76e-7 |
| Compiled with `--bootstrap-bf16` | 0.3231 | 3.03e-7 | 3.39e-3 |

Mixed precision is experimental. It applies to wide target network layers.
Actions, readouts and posterior solves keep their original precision.
Job 753 measured 1.008 s per 256 merged eager actor updates versus 1.251 s
for compiled v3 under changing contention. The original v4 trainer already
includes the shared FP32 forward, so these gains cannot be added together
or attributed to fast_v2 versus v4.

## Posterior solve

The [shared solver](../cleanrl/shared/rlsvi_sparse.py) scatters the lower
triangle and right-hand side directly in FP64. If both endpoints touch
the same column, the two cross terms both contribute to its diagonal.
A zero diagonal means the column is unobserved. The solver copies that
coordinate of the prior unchanged. Active indices stay sorted to preserve
the stored triangle. On this ROCm stack a separate factorization per draw
is much faster than batching large FP64 matrices.

The trainer selects the hipSOLVER preference once at startup. Job 773 found
an unchanged matrix with minimum eigenvalue 9.999988e-7 that failed one
factorization under the MAGMA preference and succeeded on five identical
retries. Even successful factorizations occasionally exceeded the desired
residual. The direct solver verifies the FP64 equation including the prior
term before casting the weights for the actor. It allows two refinement
steps per factorization and up to three attempts with unchanged ridge.
Exhaustion raises. `solver/failures` counts rejected attempts, `solver/retries`
counts additional attempts, and `solver/max_residual` is the largest accepted
relative residual in the rollout.

Optional `--block-cg` uses 30-column cell blocks as a preconditioner and
stores cross-cell couplings only for observed transitions. The solver checks
the full stored system independently before accepting the candidate and
falls back to checked Cholesky on failure. Job 791 measured 0.378 s direct
versus 0.135 s in 48 iterations starting at the prior. A seven-slot warm
start took 0.114 s in 40 iterations. Default 1,024-step rollouts span
a 1,000-step episode, so every draw normally refreshes and starts at its
prior. The timings cover 15 systems at once. The trainer groups draws to
bound memory. A small equation residual alone does not bound prediction
error tightly for ill-conditioned systems.

Use `scripts/benchmark_rlsvi_posterior.py` via mlq for complete refits and
`scripts/benchmark_rlsvi_sparse.py --checked` or `--pcg` for isolated solves.
The isolated workload uses synthetic features and targets. Use
`.venv/bin/python scripts/compare_sbopo_runs.py sbopo_rlsvi_fast_v2` for
actual phase times, solver counters and returns. All measurements above
used mlq with a concurrency limit of three.

## Complete posterior comparison

Job 797 used 131,072 synthetic rows and 15 codes with policy-generated
actions, five draws per solve group, and four rotating timing rounds.
Prediction errors are RMS differences in the posterior term against FP32
bootstrap plus direct FP64 solve. Neither CG mode fell back to a direct solve.

| Bootstrap and solve | Median seconds | On-data RMS | Uniform-action RMS |
| --- | ---: | ---: | ---: |
| FP32 direct | 1.3367 | 0 | 0 |
| FP32 CG | 1.1337 | 0.0000041 | 0.0000073 |
| Mixed direct | 0.7750 | 0.00200 | 0.00179 |
| Mixed CG | 0.5534 | 0.00200 | 0.00179 |

Job 786 ran the default FP32 direct trainer. Through step 999,040 it averaged
3,635 SPS after the first rollout. Thirteen rejected attempts recovered on
retry, with fifteen refinement steps and a maximum accepted residual of
3.64e-11. At 1M the windowed return was 5,260 compared with 8,338 for job
736. The run was culled. The optional precision and CG settings have only
been benchmarked on synthetic data. Their effect on learning is unknown.
