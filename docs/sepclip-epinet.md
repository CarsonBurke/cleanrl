# Epinet and the actor's bootstrap horizon

HalfCheetah-v4, seed 1, 16 lanes, 8M budget (7,995,008 steps), two physics threads, mlq limit 6. Each run uses the editable SepClip v5 optimizer and the same scalar critic trained on GAE(0.95). Only the actor receives a mixture of GAE(0.95) and GAE(0.99). All scores are training episode returns. The final million uses every episode ending at or after step 7M.

| Job | Actor | 1M | 2M | 4M | 6M | Final million | Last 20 | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 743 | Base | 2871 | 4698 | 6127 | 6884 | 7559 | 7506 | 99.71 |
| 742 | v2, mean of clipped weights | 3345 | 4876 | 5886 | 6529 | 7022 | 7156 | 104.10 |
| 744 | v3, fixed 31% | 2419 | 4524 | 5870 | 6545 | 7025 | 7086 | 98.65 |
| 745 | v4, ratio of predicted moments | 3258 | 4985 | 6534 | 7125 | 7596 | 7714 | 98.07 |
| 749 | v5, fixed 10% | 3428 | 5479 | 7045 | 8003 | 8444 | 8501 | 93.56 |

**Use [fixed v5](../cleanrl/ppo_continuous_action_sepclip_epinet_fixed_v5.py) as the next comparison point.** It keeps the critic unchanged and uses a second scalar GAE pass. The fixed weights approximate the learned gates’ averages through 3.2M (v2) and 4M (v4). The 31% pair landed within four points on the final million. The 10% fixed blend beat the adaptive v4 by 849. These are post-hoc controls on one seed. They support investigating the actor’s horizon mixture and give little evidence for the benefit of state-specific epistemic weighting.

## How it works

[Epinet v4](../cleanrl/ppo_continuous_action_sepclip_epinet_moments_v4.py) adds a 16-dimensional loading u to the original critic. A single standard normal index z gives V(s,z) = V(s) + u(s)·z. The same index applies at every step, so the shared CUDA GAE recurrence can propagate the loadings as extra lanes. Every rollout gets one regularized solve for the randomized critic residual and the next rollout's gate. The actor, rollout sampler and PPO minibatch graph have no extra parameters.

For short and long return loadings S and L, let d = S − L and g be the difference between scalar advantages. The proxy risk change for long weight w is w² (||d||² + g²) − 2w S·d. The g² term penalizes large changes to the actor signal. It mixes sampling noise with real differences in credit assignment. The loadings use randomized TD residuals and a fixed prior. Their calibration as posterior uncertainty is unverified.

V2 predicts the clipped optimum of each individual observation. V4 predicts S·d and ||d||² + g² separately, then divides and clips. This preserves the relative cost of mistakes. Both use estimates fitted on the preceding rollout. V4 also evaluates the v2 predictor on its own trajectories. The v2 predictor beat a fixed 31% weight on its regression target by 0.0106 mean squared error, yet the risk scores after 2M slightly favored the v2 rule. These diagnostics cannot establish that minimizing this proxy improves control.

## Reproduction and timing

Use the sweep profile with checkpoint saving. For example, run
`.venv/bin/python scripts/sepclip.py submit sepclip_epinet_moments_v4 --profile sweep -- --save-model`.
For the base, job 743 sets `torch._inductor.config.unroll_reductions_threshold = 3` before running the original v5 script. All completed variants use that setting. Job 730 and its instrumented repeat 740 stopped during startup. Repeated stack samples on 740 showed AMD code generation for a fused six-action Beta log-probability kernel. Limiting unrolling retains the two-component Beta reduction and avoids duplicating six lgamma expressions.

The median GAE phase cost rose from 2.04 to 4.29 ms per rollout in v4. Shared-machine environment and update timing varied more than this difference. Wall times include startup, compilation and checkpoint saving. GPU tests ran under jobs 728 and 748. The shorter 0.80/0.95 trace pair (746) scored 2,351 against 3,966 at 1.5M and was cancelled at 1.82M.

## Coordinated action probes

The action experiments perturb the log odds of a sampled Beta action. The shift is a direction of length 0.55 in local Fisher units. Its observed conditional KL is about 0.15 per joint action vector. The rollout stores the underlying native action and freezes the map for PPO updates. The common change of variables cancels in the conditional likelihood ratio. This evaluates a behavior policy with exploration enabled. Checkpoint returns with the warp removed have not been measured.

The [first probe](../cleanrl/ppo_continuous_action_sepclip_epinet_probe_v6.py) uses the v5 advantage mixture for both policy updates and estimating the action gradient. The estimated gradient uncertainty comes from a 16-dimensional wild bootstrap over blocks of score residuals. It can miss common function approximation bias. Candidate sign utility uses a local Gaussian approximation and a pooled curvature estimate. The information term assumes a scalar Gaussian observation model with unit noise after target normalization.

- Job 765 combined sign utility and information. At 2M it scored 4,362 and was stopped.
- Job 767 permuted the utility-weighted action axes. It averaged 8,327 over the final million and 8,265 over the last 20 episodes.
- Job 768 used only covariance. It averaged 8,821 over the final million and 9,080 over the last 20 episodes in 111.47 seconds. It differs from 767 in both utility weighting and permutation. In v6 the latent can span an episode reset, and the state-only value function omits its hidden context.

### Direct Bellman evaluation

Versions 7 through 10 omit GAE entirely. Each rollout solves a regularized projected Bellman equation for Q with an intercept, neural and random state features, and centered linear and quadratic Beta action features. The action features integrate to zero exactly under the frozen behavior law. The first-order coefficients give the local gradient for the Fisher-normalized action shift. The value network distills the state component. Bootstrap perturbations reuse the Bellman factorization. Each row's bootstrap uses the true final observation at timeouts and zero at a terminal.

| Variant | Job | Policy signal | 1M | 2M |
| --- | ---: | --- | ---: | ---: |
| v7, fresh probe | 776 | Projected Q minus V | 646 | Stopped at 1.96M |
| v7, unshifted | 777 | Projected Q minus V | 586 | 1,459 |
| v8, fresh probe | 778 | Observed one-step TD error | 27 | 331 |
| v8, unshifted | 779 | Observed one-step TD error | 497 | 576 |
| v9, fresh probe | 788 | Projected 16-step Q minus V | 2,658 | 2,406 |
| v9, fresh probe | 787 | Observed 16-step difference | 2,914 | 3,989 |
| v9, unshifted | 789 | Observed 16-step difference | 3,505 | 4,818 |

Jobs 776–779, 787 and 788 were cancelled for weak learning. Job 789 finished at 8,117. A small linear-system residual establishes numerical accuracy alone. A fitted advantage can still discard action effects or overfit noisy observations, and scaling a low-signal estimate to unit standard deviation can produce large policy updates.

[Version 10](../cleanrl/ppo_continuous_action_sepclip_epinet_probe_context_v10.py) restores eight-step persistence with resets and includes the sampled index and remaining block fraction in projected state features. The index is independent across lanes. The distilled neural value sees only the observation. The observed 16-step policy signal uses the context-conditioned projected value. This comparison keeps the action weighting rule fixed across the two nonzero probes.

All action jobs used mlq limit 6. The CUDA contracts in [test_epinet_action_probe.py](../tests/test_epinet_action_probe.py) ran under jobs 783, 790 and 795, with nine passing in the final set.

| V10 treatment | Job | 2M | 4M | 6M | Final million | Last 20 | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned directions | 792 | 4873 | 6493 | 7338 | 7790 | 8094 | 128.36 |
| Permuted directions | 793 | 4199 | 5622 | 6353 | 6685 | 6186 | 127.49 |
| Zero shift | 796 | 5204 | 5947 | 6712 | 7164 | 7455 | 107.30 |

The zero-shift v10 retains the index as a nuisance regressor. The simpler v9 zero-shift run omits those columns and averaged 7,942 over the final million. All these comparisons use one seed. V10 gives evidence of sensitivity to direction assignment, with no clear improvement over the simpler v9 control. Probing added roughly 16 ms to median host rollout time per 16,384 transitions. Other activity on the machine also affected wall times.

### Action preference calibration

[Audit script](../scripts/epinet_preference_audit.py). Use the fixed v5 checkpoint from job 749. Freeze the unshifted policy and its observation statistics. The audit uses raw rewards to keep prediction errors and simulated action gaps in the same units. Refit the projected Bellman critic on 12 independent on-policy samples of 960 transitions per lane. No policy updates or GAE enter these refits. The representation comes from a trained policy and value network, so this test isolates the estimator under a fixed feature map. It does not measure calibration through the changing policies of training.

At each of six episode ages across 16 lanes, compare two actions drawn from the policy. Restore identical positions, velocities, simulator time and solver warm start. After the first action, use the same sequence of uniforms for both continuations with each conditional Beta inverse CDF. This coupling reduces noise while preserving each action law. Discount at 0.99 for 448 steps, leaving a continuation weight of about 0.011. The critic predicts infinite-horizon differences, so tail error remains possible.

Job 798 used 32 paired samples per state. Job 799 repeats this first batch and adds three more for 128 pairs per state. Both used mlq limit 6. The 96 contrasts share trajectories and recur across refits. The reported percentile intervals resample whole lanes and whole fits. They describe panel variability conditional on this policy. Fit-to-fit spread estimates variation across datasets. The bootstrap standard deviation estimates that spread from one dataset. Neither captures a systematic error common to every refit.

| Horizon | Sign agreement | Lane and fit interval | Refit SD | Bootstrap SD | Noise-corrected MSE | Nominal 95% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 49.6% | 44.0–55.3% | 1.30 | 1.12 | 23.79 | 84.2% |
| 16 | 50.2% | 45.1–55.4% | 4.19 | 3.87 | 42.37 | 86.6% |

The 128-pair audit resolved 17 of 96 comparisons at more than two Monte Carlo standard errors. On those the one-step and 16-step estimates agreed with the simulated sign 56.9% and 43.1% of the time. These small subsets are inconclusive. Coverage combines estimated Monte Carlo variance and the fitted bootstrap variance. Noise-corrected MSE uses the product of errors against independent half-panel means. Its approximate intervals were 6.35–42.07 and 23.30–63.99. For one step, this implies an estimated RMS prediction error of 4.88 versus 1.12 bootstrap SD. This is evidence that the current uncertainty estimate misses common errors. The next useful criterion for a richer action-value model is held-out preference accuracy and interval coverage on the same paired panel.

Reproduce from the repo root with the original local checkpoint path.

```bash
mlq submit --name epinet_preference_precision --max-parallel-runs 6 --cwd "$PWD" \
  --time-limit 10m --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u scripts/epinet_preference_audit.py \
  --checkpoint runs/HalfCheetah-v4__sepclip_epinet_fixed_v5__1__1797029372/sepclip_epinet_fixed_v5.cleanrl_model
```

## V11 nonlinear Epinet with one-step targets

The [original ENN paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/07fbde96bee50f4e09303fd4f877c2f3-Paper-Conference.pdf) motivates evaluating joint predictions. The [RL experiments, sections 2.4 and 6.2](https://proceedings.mlr.press/v216/osband23a/osband23a.pdf) use discrete actions. This experiment adapts their method to a continuous conditional Beta policy. The previous linear critic experiments do not establish how a nonlinear Epinet would perform.

The [Q network](../cleanrl/shared/epinet_q.py) has a two-layer base, a learned 50-unit indexed MLP with detached features and an independent frozen indexed MLP on the input. Each MLP receives z as an input and projects its two outputs onto z. Training draws 20 Gaussian indices per 128 replay rows and keeps each index fixed on both sides of the one-step Bellman equation. The persistent target network moves 3% toward the learner each update. The prior scale sets the initial standard deviation across inputs and indices. It gives no guarantee on the spread of differences between actions at one state.

### Can the critic predict which action is better?

The [audit](../scripts/epinet_neural_audit.py) uses the same held-out action pairs and 128 matched continuations from the previous section. The original first-fit contrasts and perturbations reproduced exactly. Each fit saw 184,320 transitions from the fixed policy, interleaved in chunks of 256 with 184,320 optimizer updates on a 10,000-row replay buffer. The target used the observed next action. The evaluation draws 1,024 functions. Gap SD is the RMS across pairs of each pair's SD over functions. Coverage includes estimated Monte Carlo noise. The intervals resample 16 simulator lanes and condition on one fitted network.

| Job | Inputs and prior | Sign agreement (95% interval) | Correct of 17 resolved | Corrected MSE | Gap SD | 95% coverage | Joint NLL per pair, shared / shuffled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 810 | Native, unit prior | 55.2% (45.8–64.6) | 10 | 23.42 | 0.099 | 82.3% | 3.628 / 3.607 |
| 810 | Native, zero prior | 50.0% (41.7–57.3) | 8 | 30.23 | <0.001 | 81.3% | 3.702 / 3.701 |
| 814 | Policy-standardized, unit prior | 52.1% (42.7–62.5) | 7 | 33.84 | 0.385 | 76.0% | 3.873 / 3.804 |
| 815 | Standardized plus persistent bootstrap, unit prior | 54.2% (43.8–63.5) | 9 | 32.02 | 0.441 | 81.3% | 3.689 / 3.555 |

The native unit-prior fit had an estimated 4.84 RMS gap error after correcting for Monte Carlo noise. Relative to predicting every gap as zero, the MSE difference was +1.31 (95% interval −2.30 to +4.70). Paired predictions gave 0.099 gap SD. Independently permuting the second action's indices within each pair preserved the marginal predictions and increased that to 0.674. Shared indices worsened joint negative log likelihood by 0.022 per pair (interval +0.007 to +0.039). This score groups six ages per lane and assumes Gaussian noise on simulated means. Shuffling also breaks correlations across states. The comparison suggests overconfidence in action differences, and cannot distinguish common approximation error from errors in the learned covariance. The 448-step simulation truncates the continuing target. Its RMS standard error is 5.12.

### Does the online update budget explain this?

Job 825 used 1,440 updates on the same 184,320 transitions (one per 128 transitions). The unit-prior fit got 60/96 signs right (62.5%, interval 54.2–69.8%), the zero-prior fit 58/96 (60.4%, interval 53.1–67.7%). They agreed on **94 of 96** rankings. On the 17 resolved pairs they got 10 and 9 right. The unit-prior gap SD was 0.092, corrected MSE 24.91 and coverage 85.4%. Its MSE relative to predicting zero was +2.80 (interval −6.35 to +11.36). The larger budget did little to close the uncertainty gap. The sign difference between budgets was inconclusive (paired interval −3.1 to +17.7 percentage points for fast minus full). All intervals are exploratory given the repeated comparisons.

### Online control without GAE

The [v11 trainer](../cleanrl/ppo_continuous_action_sepclip_epinet_neural_v11.py) holds each environment’s Gaussian index fixed for an episode and resamples it at reset. It samples each next action from the current policy conditional on the target index. For policy improvement two fresh Beta actions at each rollout state give a Q difference, with PPO clipping on the first action. The mean control averages the difference over 10 antithetic pairs while retaining the conditional actor. These updates approximate policy improvement and differ from greedy discrete action selection. The online learner uses normalized rewards, a 32,768-row replay buffer and 128 captured updates per 16,384 transitions. Its index affects both the policy being evaluated and the Q hypothesis. Online spread therefore mixes policy variation with model uncertainty. The audit isolates a single policy in raw reward units.

| Job | Policy signal | 500k | 1M | 2M | 3M | Last logged episode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 821 | Episode index | −15 | 298 | — | — | 1.146M |
| 824 | Episode index, zero prior | 232 | 667 | — | — | 1.326M |
| 823 | Index average | 337 | 2,611 | 3,753 | 4,178 | 3.636M |
| 749 | Fixed v5 with GAE, historical reference | — | 3,428 | 5,479 | 6,437 | 7.995M |

At 999,040 steps, reversing the index flipped 41.8% of sampled action rankings on 821 and 0.9% on 824. This measures sensitivity, not accuracy. Averaging suppressed the impact of index-dependent preferences on the update. The three online runs diverge in data and random draws, so one seed cannot establish causality. All three were stopped for lagging returns. Median critic time per rollout from 500k to 1M was 586, 109 and 520 ms respectively under different machine loads. The critic dominated the cost of scoring preferences (7, 3 and 16 ms respectively). No controlled speedup claim follows.

All jobs used mlq limit 6. GPU tests ran in jobs 811 and 822, with all eight passing in the final suite. Reproduce the full audit with the command below. Append `--updates-per-batch 120` for job 825, or `--prior-scales 1 --local` for job 814 and add `--bootstrap` for 815.

```bash
mlq submit --name epinet_neural_panel_v11 --max-parallel-runs 6 --cwd "$PWD" \
  --time-limit 20m --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u scripts/epinet_neural_audit.py \
  --checkpoint runs/HalfCheetah-v4__sepclip_epinet_fixed_v5__1__1797029372/sepclip_epinet_fixed_v5.cleanrl_model
.venv/bin/python scripts/sepclip.py submit sepclip_epinet_neural_v11 --profile sweep -- --save-model
.venv/bin/python scripts/sepclip.py submit sepclip_epinet_neural_v11 --profile sweep --name sepclip_epinet_neural_mean_v11 -- --posterior-mean --save-model
.venv/bin/python scripts/sepclip.py submit sepclip_epinet_neural_v11 --profile sweep --name sepclip_epinet_neural_noprior_v11 -- --prior-scale 0 --save-model
```
