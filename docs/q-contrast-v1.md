# Fast on-policy Q with uncertainty in action comparisons

The target is an on-policy Q critic that supports policy improvement as well as
a replay-trained critic. CRAM-Q's search did not have a demonstrated return
benefit, and its rollout path was expensive. This experiment keeps the idea of
state-conditioned action-polynomial Q coefficients, removes energy inference,
and introduces a learned Beta actor.

Active implementation: `cleanrl/ppo_continuous_action_q_contrast_trust_fp32_v6.py`.
The frozen v1 file records the first implementation. V2 replaces dynamic Beta
KL dispatch with its closed-form expression; the algorithm is unchanged.

## What changes

The actor samples through the existing host mirror and native Beta sampler.
Physics uses the native vector environment with 16 environments and two
threads. There is no Gibbs chain, action grid, multi-action chunk, or per-step
GPU synchronization. The complete rollout is uploaded once. CUDA handles
network training, policy statistics, action integration, and the uncertainty
fit. Phase timing includes the uncertainty work.

The critic emits coefficients for `[1, x_i, P2(x_i), x_i*x_j]`, with physical
actions `x=2*u-1`. A learned 16-dimensional state representation feeds a linear
coefficient head. Independent Beta moments give the exact expectation of this
quadratic Q under the actor, including interactions. This is a smaller,
quadratic, single-critic architecture; it does not preserve CRAM-Q's twin
256-wide SALE architecture or its quartic unary terms. Consequently the speed
comparison measures the whole replacement, not a kernel optimization alone.

Every critic arm uses the same one-step expected-SARSA target:

`y = normalized_reward + gamma*(1-terminated)*E_current_actor[Q_target(next_state,a)]`

Truncations bootstrap from the actual final observation. The target critic
stays fixed throughout an update and refreshes once per rollout. Both data arms
fit the same number of samples for ten epochs. Fresh-only discards transitions
after the update. Replay samples uniformly from 262,144 stored transitions.
Replay stores raw states, next states, rewards, and environment IDs; both arms
apply the current per-environment normalization snapshot when fitting Q.

## What uncertainty means here

A point estimate is not a claim of confidence, but an actor that treats every
estimated slope and curvature as exact effectively grants it that confidence.
Pointwise return NLL would not directly establish whether those action
comparisons are identified.

Before updating the neural representation, freeze its features and solve a
ridge linear fit around its existing coefficient head. The design is the
outer product of state features plus a bias and the action polynomial. In
HalfCheetah this is a 476-parameter linear system. FP64 is used for the solve;
network execution remains FP32.

Uncertainty combines episode-cluster residual scores and prior sensitivity:

`A = X'X + precision*I`

`C = inverse(A) * (cluster_score_covariance + precision*I) * inverse(A)`

The prior term is independent of fitted residual variance. An unobserved
direction retains variance `1/precision` even if all observed targets fit
perfectly. Grouping by entire environment episodes avoids pretending adjacent
TD errors are independent. Few clusters and nonlinear misspecification remain
limitations; this is conditional linear uncertainty, not a calibrated
posterior over the entire neural critic.

At each state, transform coefficients into degree-one and degree-two action
features orthonormal under the frozen behavior policy. Propagate the full
coefficient covariance through that transform. This separates local slopes,
curvature, and action interactions, and removes uncertainty in the state-only
Q offset from the actor's decision.

The uncertainty arm uses:

`supported_coefficient = sign(mean)*max(abs(mean)-confidence*standard_error, 0)`

Unsupported curvature becomes zero. Its sign does not reverse. This does not
subtract an action-dependent uncertainty cost from raw Q, which could itself
favor a narrow policy. It also does not automatically restore exploration
after a policy has already become narrow.

The fitted representation, coefficient head, and covariance are frozen
together and used only by the next rollout's actor update. Current actor
coefficients are copied before fitting. Thus the actor never uses a Q fit
trained on that same rollout's sampled actions and returns.

## Residual-corrected arm

For fixed Q, the unclipped identity is:

`gradient = E[score(a)*(return-Q)] + gradient E_actor[Q]`

The first term supplies fresh-return evidence where Q is wrong; the second
integrates the complete polynomial analytically. Action-independent confidence
weights preserve the identity. The implementation uses GAE and clips the
sampled residual surrogate, so it does not claim an unbiased overall PPO
gradient. An analytic old-to-new Beta KL penalty of 1.0 applies to all Q/CV
actor arms; it is not a hard KL bound.

The derivation follows the add/subtract control-variate argument in
[Q-Prop](https://arxiv.org/abs/1611.02247v3), extending the integrated term to
the complete quadratic. [Expected Policy Gradients](https://www.jmlr.org/papers/v21/18-012.html)
motivates integrating polynomial critics, while the Beta integral here follows
directly from Beta raw moments. Both papers use replay for their experimental
critics; neither establishes the desired fresh-only result. Good actor return
with residual correction alone would not demonstrate that Q has improved.

## First ablation

All runs use HalfCheetah-v4, seed 1, 8M requested transitions, 16 environments,
two physics threads, and the standard 0.5 gradient norm. The new trainer's
queue limit is 1 until its resource use is characterized. The existing PPO
trainer uses its established limit of 6. All jobs have a 30-minute ceiling.

| Job | Experiment | Critic data | Actor | Confidence | Queue limit |
| --- | --- | --- | --- | --- | --- |
| 20180 | `q_contrast_v1_ppo_ref` | fresh | existing PPO with scalar V | n/a | 6 |
| 20191 | `q_contrast_v2_fresh_q` | fresh | integrated Q | 0 | 1 |
| 20192 | `q_contrast_v2_fresh_uncertain` | fresh | integrated Q | 1 SE | 1 |
| 20193 | `q_contrast_v2_fresh_cv` | fresh | residual-corrected Q | 1 SE | 1 |
| 20194 | `q_contrast_v2_replay_q` | replay | integrated Q | 0 | 1 |

The existing PPO control is `ppo_continuous_action_sepclip_covreg_v1.py` with
`--cov-method none`; its defaults match the established scalar-V reference.
The new trainer's optional `actor_mode=ppo` uses Q's expected value as its
baseline and is therefore a different internal control.

CUDA mathematical contracts: job 20178, limit 1, **7 passed**. They verify exact
Beta integration and gradients, cancellation of deliberately wrong curvature,
sparse covariance propagation against a dense calculation, uncertainty in an
unseen direction despite a perfect fit, correlated-error clustering, and raw
replay/final-observation handling. No shortened training run is used as evidence.

Autocull watches only `q_contrast_v2_` experiments against the new PPO
reference, with `--enforce all --yes --watch 600` and standard grace periods.

## Predictions and interpretation

- If unsupported negative curvature is driving collapse, confidence weighting
  should reduce contraction when fresh-return concentration evidence disagrees
  with Q, preserve entropy, and improve matched-step return over plain fresh Q.
- If residual correction improves return without improved held-out Q evidence,
  it demonstrates a more robust actor, not successful Q identification.
- If replay still wins, uncertainty alone is insufficient. Coverage, bootstrapped
  target bias, and credit propagation remain candidates. One target refresh per
  16,384 transitions may limit one-step TD independently of uncertainty.
- If uncertainty consumes substantial wall time, the linear state dimension or
  covariance calculation needs a new version. Per-phase timing decides this;
  raw rollout SPS alone does not.

Log held-out prefit TD error, advantage-label error, support fractions,
uncertainty/signal ratio, episode-cluster count, entropy, and noisy fresh-return
agreement in actor mean/concentration directions. GAE labels are noisy and
bootstrapped: these diagnostics are not ground-truth curvature calibration.

The separate algorithm runs generate different trajectories. Their return
comparison tests the algorithms, but does not by itself isolate critic quality
on a shared state distribution. A same-policy shadow-critic comparison is the
next attribution experiment if these methods warrant it.

## Results

PPO reference job 20180 succeeded at 7,995,008 collected transitions. Its last
20 episode returns averaged 7,698.3 (episode CI95 72.3; this is not a multi-seed
confidence interval). Trainer-reported SPS was 71,031, including its timed warmup/compilation but
excluding earlier process/network setup. The managed attempt lasted 118.9
seconds, approximately 67.2k SPS across that full interval. The matched-step ±50k-window returns
were 845.6 at 500k, 3,307.8 at 1M, and 4,891.7 at 2M.

V1 job 20181 failed at the first actor update: PyTorch could not compile its
generic `kl_divergence` dispatcher. No learning conclusion is drawn from it.
Queued v1 jobs 20183–20185 were cancelled before starting. V2 uses a directly
compiled analytic KL, with contract job 20189 adding value/gradient comparison
and compiled actor forward/backward parity for all three actor modes. Job
20189 succeeded: **11 passed in 29.49 seconds**, at queue limit 1.

The v2 fresh-Q arm demonstrates the speed improvement: its steady interval
throughput was approximately 62–66k SPS, with about 11 ms for the uncertainty
fit per 16,384-transition rollout. At one sampled interval, physics took
161 ms, host rollout 43 ms, targets 4 ms, and neural updates 14 ms. Unlike the
original CRAM-Q path, uncertainty is not evaluated inside each environment step.
These are single-run measurements, not a new aggregate-concurrency benchmark.

Learning failed in that arm. At 2M its matched return was 5.1 versus PPO's
4,891.7. Entropy was still 2.65, and mean/concentration evidence cosines were
0.021/0.015. Low TD MSE did not imply useful action comparisons. This is not
evidence of variance collapse: the policy remained broad. The job was manually
cancelled after the poor curve was inspected. Its completed data remain in
TensorBoard; cancellation is not successful completion.

The v2 uncertainty TD(0) arm was also cancelled after remaining flat: final
logged step 2.454M, last-20 return -16.7, entropy 3.09. The v2 CV arm succeeded
at 7,995,008 steps, last-20 return 3,225.5, managed-attempt duration 144.5 s,
and final interval throughput 75.9k SPS. Its supported coefficient fraction
fell to 0.00111, so by the end it was predominantly a fresh-return policy
update. This does not demonstrate successful Q learning.

The v2 replay job was cancelled before starting once the actor-unit confound
below was established. A new replay control uses the corrected actor objective.

## Credit-propagation ablation: v3

`cleanrl/ppo_continuous_action_q_contrast_credit_v3.py` adds `--q-target lambda`
for fresh-only Q training. It uses the existing GAE/return implementation with
the frozen expected-SARSA target critic as its state-value baseline and the
same current normalization snapshot as TD(0). This propagates fresh on-policy
credit over multiple transitions. At lambda zero, the target reduces to the
same one-step expected-SARSA target. Real terminations cut both the bootstrap
and trace; time limits retain the final-state bootstrap and cut the trace.

The actor still improves the fitted Q analytically; it does not receive
sampled return advantages unless `actor_mode=cv` or `ppo` is selected. Compare
confidence zero versus one with the same lambda targets to isolate uncertainty.
This is a target-estimator ablation, not a matched fresh-versus-replay-data
comparison: replay retains TD(0), and uncorrected replay lambda targets are
explicitly rejected.

The hypothesis is that TD(0)'s credit propagation may be too slow at one target
refresh per 16k transitions. However, another confound was identified before
v3 ran: actor step size changed with Q's signal scale. The v3 jobs were held
and then skipped after their queued contract dependency was cancelled. V4
retains both targets and controls actor units first.

## Reward-scale-invariant actor: v4

At 1.9–2.0M steps, PPO's sampled approximate KL was 0.01815. Plain Q's exact KL
was 0.000122, and uncertain Q's was 0.000064. Q advantage RMS was 0.01434 and
0.01119 respectively. With a reward-unit KL coefficient of one, the local
quadratic prediction `KL approximately 0.5*advantage_variance` gives 0.000103
and 0.000063, close to those observations. This is strong evidence of a policy
step-size confound, not proof that it is the only reason Q failed.

V4 divides the entire actor improvement objective by a frozen analytic signal
scale and uses penalty `KL/sqrt(2*policy_kl_scale)`, default scale 0.02. Since
the behavior-local action features are orthonormal,
`signal_scale² = mean_s sum_k coefficient(s,k)²`. It uses unshrunk coefficients
for this scale in both confidence arms, preserving uncertainty's intended
attenuation. CV uses the larger of this scale and fresh GAE RMS and rescales
both terms together. The objective and its gradients are invariant to a change
of reward units. The penalty predicts a step scale; it does not enforce a hard
KL budget. V4 explicitly logs post-update analytic KL to judge the intervention.

| Job | Critic data | Q target | Confidence | Queue limit |
| --- | --- | --- | --- | --- |
| 20217 | fresh | TD(0) | 0 | 1 |
| 20218 | fresh | TD(0) | 1 SE | 1 |
| 20219 | replay | TD(0) | 0 | 1 |
| 20220 | fresh | lambda | 0 | 1 |
| 20221 | fresh | lambda | 1 SE | 1 |

All request 8M HalfCheetah transitions with seed 1 and depend on CUDA contract
job 20215, limit 1. That short contract job used priority 3 because it gates the
new experiment branch. Training priorities remain zero. Autocull watches only
`q_contrast_v6_` against the completed PPO reference, with standard thresholds.

V4 contract job 20206 found a dtype mismatch: the NumPy scalar in the KL
coefficient made the compiled scalar loss float64 while eager remained float32.
Its five dependent runs were skipped before starting. V6 uses Python scalar
math in model paths; the intended objective is unchanged. Job 20215 succeeded:
**14 passed in 22.34 seconds**, including eager/compiled forward-backward parity
and complete actor objective/gradient invariance to reward units. Validation
kept strict dtype checks rather than weakening the assertion.

## Limits of the prior

The regularized uncertainty retains a unit prior in unidentified directions,
but its mean is the learned neural head. A strong, wrong neural prior can still
look supported if its magnitude exceeds that unit standard error. The model
does not yet solve this broader misspecification problem. A neutral
action-contrast prior and prequential calibration are worthwhile future
controls, rather than treating the linear uncertainty as certified confidence.

An optional, unrun v5 draft separates scalar V and centered advantage-Q into
independent networks. V learns frozen-baseline lambda returns; Q's contrast
branch learns the corresponding advantages. Pure-Q actor updates still use
only the fitted action-contrast model. This tests whether state-value errors
dominate the shared Q representation. It is not evidence of an improvement;
no v5 training job has been submitted.


## Background closeout snapshot, 2026-11-14

The reward-scaled v6 fresh TD(0) control (20217) was cancelled by the standard
supervisor after two poor matched checkpoints. Its final logged step was
5.439M and last-20 return 1,086.9. The ±50k-step-window return was 327.7 at 2M and
789.2 at 4M. Post-update KL at 2M was 0.0111, versus roughly 0.0001 for the v2
control: correcting actor units materially changes the experiment, but this
arm still did not approach the PPO reference. Entropy at 2M was -1.58; the
result does not isolate uncertainty as the cause of the remaining gap.

The four remaining v6 controls are queued. Their outcomes remain unknown;
queue waiting is not evidence of either learning failure or successful
completion. Machine-readable queue states and matched metrics are recorded
in `benchmarks/q_contrast_v6/results.json`.

The optional separate-V/A v5 passed its queued CUDA contracts: job 20231,
limit 1, **18 passed in 23.58 seconds**. Its fresh advantage fit centers action
features under the actual behavior-policy moments recorded during rollout,
rather than recomputing the actor on end-of-rollout normalized observations.
This matters because those normalization coordinates change during collection.
Replay instead evaluates current-policy moments in the current coordinates.
No v5 training has started. It is reserved for a controlled follow-up if v6's
fresh multi-step arms establish that fixing credit propagation alone is
insufficient. The value-level interference hypothesis remains unproven.
