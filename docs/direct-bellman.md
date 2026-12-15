# Direct Bellman on HalfCheetah

The experiment asks how much of Q-SALE's training time we can remove by solving smaller problems directly. Both variants use fresh data once per rollout, without replay, target networks, encoder distillation or iterative minibatch optimization. They change the learning algorithm. The native MuJoCo environment and rollout mirror run on the host. The learner runs on CUDA.

## One policy iteration

1. Sample a bounded Beta policy under a fixed observation normalization snapshot for 16 lanes. Retain the true successor at time limits.
2. Fit a state value with regularized least-squares TD(0). For features x and successor features y, solve E[x (x − γy)ᵀ] w = E[x r] with ridge on nonconstant features. Center both sides to eliminate the intercept, then recover it from the mean TD residual. This solves a projected Bellman equation within the sampled feature space. It does not recover a nonlinear action-value function. The constant discount assumption requires a continuing task, so the trainer rejects true terminals.
3. Compute GAE from those values. Project standardized advantages onto the policy score. Each independent action has a joint Fisher block for the mode and precision readouts. Solve six damped systems in parallel.
4. V1 freezes the tanh features. V2 also updates the hidden weights using a Kronecker-factored empirical Fisher, scaling the hidden direction relative to the readout in the policy metric. V2 requires positive linearized gain and checks the full nonlinear candidate against a mean joint Beta KL budget of 0.03. This check covers the sampled states at the rollout's normalization snapshot. The next normalization refresh can move the policy further.

## Measurements

HalfCheetah-v4, seed 1. Scores average the last 20 completed training episodes. Thresholds use the first complete rollout above the specified trailing average. Trainer seconds use cumulative SPS and exclude process startup and final checkpointing. The 8M budget ends at 7,995,008 steps after phase warmup and whole rollouts. Job 713 stopped early. These are single runs with varying machine load and different thread counts (2 for Q-SALE, 8 for direct).

| Job | Method | Steps per lane | Trainer seconds at 7,749,248 | Seconds to 4k | Seconds to 6k | Seconds to 8k | Final return |
|---|---|---:|---:|---:|---:|---:|---:|
| 713 | Q-SALE stream fast v2 with v1 critic | 1024 | 1702.3 | 97.9 | 139.1 | 240.8 | 13,256 |
| 752 | Frozen v1 | 1024 | 62.5 | 12.6 | 53.7 | — | 5,778 |
| 754 | Frozen v1 | 512 | 87.6 | 7.0 | 18.8 | — | 6,737 |
| 763 | Adaptive v2 | 512 | 64.7 | 6.0 | 14.1 | — | 7,455 |

Full process wall times including startup and saving were 67.11 s (752), 92.39 s (754) and 69.86 s (763). Job 763 reached 7k at 26.4 trainer seconds vs 195.8 for job 713. All 974 adaptive steps had positive measured KL with maximum 0.02947. The speedup at equal steps does not extend to the best scores. Q-SALE reached 8k in 240.8 trainer seconds and the direct runs never reached that threshold.

The frozen cadence sweep traded solve count for learning speed. Job 757 at 256 steps per lane was cancelled at 4.36M with 4,724 return. Use 512 for a matched comparison against adaptive v2. The 1024-step runs (713 and 752) logged median critic phase times of 1184 ms and 5.6 ms respectively. The earlier Q-SALE run also did separate consolidation work. Phase timings are for attribution and need not sum to wall time.

## Reproduce

Run from the repository root with the shared supervisor active in a separate terminal.

```bash
.venv/bin/python scripts/autocull.py --ref qs_stream_v1_paced16 --only directbell_ --enforce all --yes --watch 600
```

```bash
mlq submit --name directbell_adaptive_v2 --max-parallel-runs 3 --time-limit 180s \
  --cwd "$PWD" --env PYTHONFAULTHANDLER=1 --env OMP_NUM_THREADS=1 \
  --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 -- \
  bash -c 'time -p "$@"' qs .venv/bin/python -u \
  cleanrl/ppo_continuous_action_direct_bellman_adaptive_v2.py \
  --seed 1 --exp-name directbell_adaptive_v2 --total-timesteps 8000000 \
  --env-id HalfCheetah-v4 --env-threads 8 --save-model
```

For the original local jobs, compare time to score with `.venv/bin/python scripts/q_sale_wall.py 713 752 754 763 --thresholds 4000 6000 7000 8000`. Use the job IDs printed by mlq for new runs. The actor checkpoint includes the last observation normalization snapshot. The numerical tests in `tests/test_direct_bellman_v1.py` cover both versions.


## Action-conditioned experiment

[Direct Bellman Q v3](../cleanrl/ppo_continuous_action_direct_bellman_q_v3.py) keeps the v2 value solve and regresses GAE onto action features. For each action, standardize its Beta sample to z using the rollout policy. Fit state-dependent coefficients of z and z² − 1 by one joint ridge solve. Both terms have zero conditional mean under that policy. Differentiate their exact expectations while holding the fitted coefficients and normalization fixed. This integrates the fitted action dependence analytically. The fitted coefficients still depend on sampled data, and the model omits interactions between actions.

This is a Q(λ) approximation built on a state-value bootstrap. It tests one way to recover action gradients without the repeated neural Q backups in Q-SALE. The Q fit is timed in the update phase. Job 801 checked the moment derivative against autodiff and recovered a known quadratic model on CUDA.

The default estimator (job 800) reached 4,027 at 1M and about 4,700 at 2M against v2's 5,183 and 6,331. It was stopped at 2.38M. Job 802 uses the same configuration with `--residual 1`, adding the policy score times the unexplained part of GAE. The fit and correction share the rollout, so finite-sample bias can remain.

The corrected estimator finished at **8,082** after 72.93 s process wall (70.3 s trainer time). It reached 6k, 7k and 8k in 10.8, 21.3 and 55.6 trainer seconds. For reproduction use the v2 command above with `cleanrl/ppo_continuous_action_direct_bellman_q_v3.py`, both run names set to `directbell_q_corrected_v3`, and append `--residual 1`. Prefer that setting for future comparisons. The default preserves job 800 as the uncorrected ablation.

## Joint Q and consequence features

[Joint v4](../cleanrl/ppo_continuous_action_direct_bellman_joint_v4.py) uses a single projected expected-SARSA equation with 266 V features, 408 action features and an unpenalized intercept. For state features x and action features d, the observed row is [x, d] and the expected successor row is [x′, 0]. Independent standardized Beta actions give both z and z² − 1 zero conditional mean. The rollout critic solves the nonsymmetric system once with separate ridge strengths for each block. GAE enters the residual policy gradient only. No transition history is retained.

The optional prior evaluates the previous advantage at the current states with the old actor and normalization. It rewrites the old quadratic in the new standardized coordinates and removes its new conditional mean. The action block then penalizes differences in centered predictions over this rollout. This preserves action contrasts up to observation clipping. It carries the previous advantage function for one iteration and leaves V unconstrained. Its effects can propagate through subsequent fits.

[Consequence v5](../cleanrl/ppo_continuous_action_direct_bellman_consequence_v5.py) fits a dynamics model by ridge regression on state features and state-dependent linear action terms. It computes the derivative J of the predicted next tanh features at the policy mean with respect to standardized actions. The 96 additional action features Jz still have zero expectation. They let the critic weight a shared predicted consequence across joints. This approximates the local slope of the learned dynamics. It does not model nonlinear contact changes across the full action range.

Use the v2 command above with the corresponding trainer file, a matching supervisor prefix `dbsolve_`, the run name in both places and a 300s time limit. All runs use HalfCheetah-v4 seed 1 and 512 steps per lane. The v4 and v5 runs shared the machine with two other learners. Differences between jobs include machine load. Treat first crossings as noisy.

| Job | Run | 1M | 2M | 4M | Final 20 | Final 1,000 | Process seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| 802 | directbell_q_corrected_v3 | 5,574 | 6,462 | 7,439 | 8,082 | 7,850 | 72.93 |
| 830 | dbsolve_joint_v4 | 5,326 | 6,361 | 6,947 | 8,026 | 7,986 | 97.28 |
| 832 | dbsolve_prior_v4 with `--prior 2` | 4,660 | 5,943 | — | — | — | cancelled at 2.50M |
| 837 | dbsolve_tangent_v5 | 5,400 | 6,786 | 7,195 | 7,517 | 7,205 | 117.02 |

V4 crossed 8k at 49.1 trainer seconds. V5 never reached that mark. Keep corrected v3 as the wall-clock baseline. V4 is useful for studying direct Q evaluation. The stronger prior was behind at both early landmarks and was culled. Only one prior strength was tested.

Over 6–8M steps the median cosine between analytic and residual output-layer gradients was −0.60 for v4 and −0.48 for v5, before Fisher preconditioning. The median ratio of residual to analytic gradient norms was 1.33 and 1.31. Median squared error against standardized GAE on the fitting rollout was 0.983 and 0.971 respectively. The models explain little of the observed GAE variation, which includes continuation noise. These numbers cannot measure true Q accuracy. The first v5 attempt (835) failed on a dimension mismatch before training. The corrected Jacobian and both prior paths are covered by [CUDA tests](../tests/test_direct_bellman_joint_v4.py).
