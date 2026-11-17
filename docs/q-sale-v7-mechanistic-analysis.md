# SALE Q: implementation and mechanistic analysis

The strongest completed fresh-Q run now reaches 10,016 final return with the
v12 pathwise actor. The earlier score-function Q actor has a large fresh-data
gap. With raw rewards, unclipped TD7
critic/encoder updates and 16 sampled passes, replay Q reaches 7,696 final
return, versus 7,698 for PPO and 7,288 for the Q-baseline GAE control. Fresh Q
with the score actor and same 16-pass budget plateaus near 2,148 at 3M steps. These are
single-seed comparisons; matching PPO is not evidence of calibrated uncertainty.
Actor capture raises measured
per-run throughput from about 27–29k to 40–42k SPS without changing the learning
objective. The mechanism audit finds active predictive SALE features, weakly
identified contraction pressures, target-unit drift, and significant fitting
residuals. Independent physical probes do not yet establish calibrated total
critic uncertainty. Four-pass raw-reward controls activate Huber/LAP but plateau
near 2.3k return in both data arms. No confidence gate is enabled in the baseline,
and fresh pathwise leads its matched replay arm after 2M in this seed.

This revision restores TD7's critic learning machinery before testing additional
uncertainty controls. The previous Q-contrast versions changed too many parts
of the original critic: they removed SALE, restricted Q to a quadratic action
polynomial, reduced its state representation, and replaced its readout with a
linear fit. Those results cannot establish a limitation of a normal TD7 critic.

The original `cramq_chunk_v7` used Q-guided Gibbs action search and a replay
buffer; it did not have a learned on-policy actor. This study replaces that
search with a learned stochastic PPO actor and evaluates fresh versus replay
critic data explicitly. Both energy/search machinery and its implicit search
policy are absent from the new trainers. Calling the new actor on-policy
therefore describes this implementation, not a property inherited from CRAM-Q.

The fast normalized baseline is `cleanrl/ppo_continuous_action_q_sale_fast_v9.py`.
Its learning math matches `q_sale_graph_v8`; v9 also captures actor optimizer
steps. The completed raw, unclipped `q_sale_td7_update_v11` replay run with 16
sampled passes establishes the score-actor base. The stronger completed
fresh-Q run is `q_sale_pathwise_v12`. At 3M it scores 7,778.5, versus 5,977.1
for replay pathwise and 5,788.9 for the fresh post-fit score control.
Version 7 is preserved as the failed CUDA-graph lifecycle version. The reference
is the [author's TD7 implementation](https://github.com/sfujim/TD7), with the
[SALE paper](https://arxiv.org/abs/2306.02451) supplying the representation
design. Frozen earlier versions remain unchanged.

## Learning machinery and deliberate adaptations

| Component | Treatment | What the audit checks |
| --- | --- | --- |
| SALE state and state-action encoders | Restored, including both embeddings in unrestricted Q | Prediction skill, rank, drift, action derivative routing |
| AvgL1 normalization and 256-wide TD7 critic | Restored | Activation scales, effective rank, layer gradients |
| Separate encoder/critic optimization | Restored | Which gradients reach each module and actual update sizes |
| Staged fixed and target encoders | Restored, with the old fixed encoder copied to the target before installing the online encoder | Q jumps, version lag, and compatible target features |
| Twin-min TD bootstrap | Restored as overestimation control | Bias and disagreement; disagreement is not called epistemic uncertainty |
| Huber loss and LAP sampling | Restored | Linear-tail fraction, priority floor, ESS and sampled objective |
| Observed-target range control | Restored | Clipping frequency and its effect on targets |
| Target refresh interval | Counted in sampled examples: author 250 updates of 256 examples = 64k | Actual update/data ratio and encoder/target lag |
| Actor | State-only stochastic Beta; PPO score surrogate through v11, direct reparameterized expected Q in v12 | Actual policy KL, mean/concentration directions, and clipping |
| Next policy in Q target | Current stochastic actor, fixed through the critic burst | Current-policy evaluation rather than an undisclosed old actor target |
| Actor policy checkpoint selection, deterministic exploration noise, target-action smoothing | Omitted | These are not needed for the stochastic on-policy comparison |
| Polynomial Q, linear mean replacement, confidence gates, fixed entropy target | Omitted from the baseline | Uncertainty is audited before it is allowed to change the actor |

The independent actor avoids an encoder refresh changing the physical policy
while its weights remain fixed. That is an explicit adaptation, rather than a
claim to reproduce all of TD7. Both critic data arms use the same actor and
optimization budget. Historical replay stores raw states and rewards and uses
the current normalization snapshot. Fresh data is discarded after its update.

“On policy” here describes data collection and fresh-data retention, not an
exact policy-evaluation oracle. The pre-fit Q actor labels come from the critic
available before fitting the current rollout, so they have policy lag. The
critic's new TD targets use the rollout behavior actor; that actor is held fixed
through the critic burst. Repeated PPO epochs are the usual clipped-surrogate
approximation to an on-policy actor update. These lags must be measured rather
than hidden by the label “on policy.”

Through v11, the actor uses score-function gradients of fixed Q advantages, not gradients
through sampled actions into Q. The Gaussian reparameterization argument in
the original discussion therefore motivates a diagnostic, but is not an exact
description of this implementation. Beta mean and concentration score moments
are the appropriate quantities to audit. A wrong action shape can still drive
the score update toward an erroneously narrow distribution.

LAP is not described as an unbiased correction to uniform MSE. Sampling by a
power of the maximum twin TD error changes the fitted objective; Huber's
gradient does not generally cancel that change. Reward normalization can also
place every residual below the author threshold of one, making Huber quadratic
and LAP uniform. The measurements must say whether those components are active.

## Independent action evidence

The physics audit captures complete MuJoCo integration states from independent
fresh evaluation episodes. Each state is forked into a center action and
positive/negative action perturbations at 0.5, 1 and 2 behavior standard
deviations. Continuations share inverse-CDF Beta uniforms across the branches
of a pair; continuation replicates are independent.

The audit records returns at horizons 32, 128 and 512, along with actual action
steps when a requested radius approaches a bound. Curvature uses unequal-step
weights where required. Independent finite returns do not use the critic as a
target. Critic-tail bootstraps are reported separately as a sensitivity check:
even at horizon 512 the omitted discount weight is approximately 0.0058.

Continuation Monte Carlo error is distinct from uncertainty about the critic.
Coverage includes both, and calibration confidence intervals resample source
episodes, not individual action probes or two states from the same episode.
Raw integration states, actions, uniforms/seeds, returns and predictions are
saved so route ablations can use the identical physical evidence.

## What uncertainty is being tested

The original conditional linear posterior is audited on the completed v2 CV
checkpoint. It is evaluated as a model of action contrasts and curvature, not
judged by its own regression loss or by actor return. The audit separates
support fractions, spectral geometry, state-only value uncertainty, and action
contrast uncertainty. It also measures how much of the CV actor gradient
actually comes from Q rather than the fresh-return correction.

For unrestricted SALE Q, the diagnostic head approximation conditions on the
learned features. With `Q = w' h(s,a) + b`, the uncertainty features are:

- Action contrasts: `h(s,a) - h(s,b)`.
- Action slopes: the action Jacobian of `h`.
- Directional curvature: the corresponding directional Hessian of `h`.
- Actor update: feature contrasts weighted by the policy-score projection onto
  the actual actor parameter movement.

The head covariance must match the fitted loss. Huber's conditional bread uses
inlier-weighted feature outer products; episode scores use clipped residuals.
The joint twin covariance includes cross-covariance of their residual scores.
Actual LAP-sampled history is not weighted by LAP a second time. Uniform fresh
held-out performance and the sampled fitting objective are reported separately.

This approximation excludes uncertainty in SALE, the nonlinear features, and
bootstrapped target bias. It is not treated as a certified posterior. A strong
wrong neural prior, a rank-deficient design, or a head far from a stationary
fit can all invalidate a simple confidence interpretation. Head score moments
and an implied fixed-feature Newton correction test the stationarity premise.
The default diagnostic also uses analyst-chosen prior precision one: unit
coefficient variance before seeing the data. Those intervals are not purely
learned confidence. A prior-precision sensitivity check at 0.01 and 100 uses
the identical physical bank and model; it changes no trained policy.

## Gradient and representation attribution

Freezing an encoder's parameters must not remove derivatives with respect to
its action input. The audit decomposes action gradients into the direct raw
action route and the `zsa` route, checks that they sum to the full gradient, and
compares derivatives with finite differences. For a stronger causal check, it
holds `zsa` at the center action while changing the raw action and compares that
prediction with the same physical action-pair returns.

Per-module analysis covers raw gradient norms, clipping scales, actual actor
movement across the stored update burst, and virtual one-step Adam responses
using saved optimizer state. A virtual step on a chosen diagnostic batch is
not presented as an exact reconstruction of a historical update. Actor mean
and concentration directions are analyzed separately, as are MC baseline
noise, the Q signal, return-score controls, and PPO clipping.

SALE is compared against persistence and mean prediction baselines, with
latent variance, covariance rank, and online/fixed/target representation drift.
Low encoder MSE alone is insufficient: a near-constant representation could
predict a near-constant target well.

## Interpretation criteria

1. A useful uncertainty estimate should rank held-out action errors and have
   reasonable interval coverage without merely producing enormous intervals.
   Constant-width and policy-density/leverage baselines help assess that claim.
2. Useful critic gradients should agree with independently measured effects
   after aggregation. Tiny per-sample cosine against noisy returns is not a
   diagnosis of wrong action shape.
3. Confidence in a wrong-sign contrast, or contraction toward a model peak
   absent from the physical probes, is evidence directly relevant to the
   proposed collapse mechanism.
4. Inactive LAP/Huber, representation collapse, stale target features, severe
   clipping, or an under-optimized head are alternative mechanisms to examine
   before attributing a performance gap to missing epistemic uncertainty.

## Results and execution

The restored implementation passed **19 CUDA contracts**, job 20243, limit 1.
They include compiled Beta draws inside a manual CUDA graph, warmup restoration,
SALE gradient routing, target staging/cadence, and defined max-reduction of
duplicate LAP priority writes. The latter avoids nondeterministic CUDA indexed
writes when duplicate samples receive different stochastic bootstrap targets.

| Job | Work | Declared limit | Verified outcome |
| --- | --- | --- | --- |
| 20242 | Frozen-source legacy mechanism audit | 1 | Completed successfully |
| 20243 | Restored SALE implementation contracts | 1 | 19 passed |
| 20245 | SALE v7, fresh Q, 8M steps | 1 | Failed, second critic burst |
| 20246 | SALE v7, replay Q, 8M steps | 1 | Failed, second critic burst |
| 20247 | SALE v7, fresh GAE actor control, 8M steps | 1 | Failed, second critic burst |
| 20248 | Initial SALE mechanism audit contracts | 1 | Failed, compiled forward-mode autodiff |
| 20251 | Legacy interval/gradient control analysis | 1 | Completed successfully |
| 20260 | Reproduce v7 full graph lifecycle | 1 | Reproduced illegal-memory replay failure |
| 20261 | v8 CUDA contracts including full graph lifecycle | 1 | 21 passed |
| 20262 | Exact tangent and normalized-gradient audit contracts | 1 | Passed; queue succeeded |
| 20263 | SALE v8, fresh Q, 8M steps | 1 | Cancelled at 4.456M for plateau; signal checkpoint saved |
| 20264 | SALE v8, replay Q, 8M steps | 1 | Cancelled before start |
| 20265 | SALE v8, fresh GAE actor control, 8M steps | 1 | Cancelled before start |
| 20273 | v8 fresh-Q 1M mechanism audit | 1 | Completed successfully |
| 20274 | v8 fresh-Q 3M mechanism audit | 1 | Completed successfully |
| 20275 | v9 actor capture and lifecycle contracts | 1 | 25 passed |
| 20276 | Precise physics-audit contracts | 1 | Passed |
| 20277 | Own-behavior 3M targeted and Beta physics banks | 1 | 11.55M transitions completed |
| 20281 | v9 replay-Q, 8M steps | 1 | Completed, return 5,326 |
| 20282 | v9 fresh GAE, 8M steps | 1 | Completed, return 7,288 |
| 20284 | v8 3M mechanism and physics join | 1 | Completed successfully |
| 20286 | Beta-bank estimator contracts | 1 | 7 passed |
| 20287 | First Beta-bank join | 1 | Failed: precision mismatch caught by policy guard |
| 20288 | Beta-bank join with matched precision | 1 | Failed: unregistered dynamically imported helper |
| 20289 | Constant-width/noise-only interval controls | 1 | Completed successfully |
| 20290 | v9 fresh-Q, matched implementation control | 1 | Cancelled at 6.979M; signal checkpoint saved |
| 20291 | Beta helper-import integration contracts | 1 | 8 checks passed |
| 20292 | Beta-bank join with import fix | 1 | Completed successfully, 16 states |
| 20293 | v9 replay-Q 8M mechanism audit | 1 | Completed successfully |
| 20294 | Raw-unit trainer and final-snapshot contracts | 1 | 31 passed |
| 20295 | Late normalized fresh-Q 6M mechanism audit | 1 | Completed successfully |
| 20296 | Raw fresh-Q, 8M requested | 1 | Culled at 7.306M, return 2,322 |
| 20297 | Raw replay-Q, 8M requested | 1 | Culled at 5.980M, return 2,306 |
| 20298/20299 | Prior-precision sensitivity, 0.01/100 | 1 each | Completed successfully |
| 20300 | Unit-aware main-audit contracts | 1 | 15 passed |
| 20301 | Initial unit-aware Beta contracts | 1 | 11 passed |
| 20302 | Learning/speed study figure | 1 | Generated and visually inspected |
| 20303 | Beta units and export-schema contracts | 1 | 12 passed |
| 20304 | Corrected-unit/export Beta join | 1 | Completed successfully |
| 20305 | Raw fresh-Q 6M mechanism audit | 1 | Completed successfully |
| 20309 | Unclipped TD7 trainer contracts | 1 | 34 passed |
| 20312/20313 | Exact GAE gradient attribution, contracts/full audit | 1 each | Passed; 1M/3M/7M snapshots reconstructed |
| 20310/20311 | Four-pass unclipped fresh/replay Q | 1 each | Culled near 2.3k return |
| 20314 | Sixteen-pass fresh Q | 1 | Culled at 3.014M, return 2,148.5 |
| 20315 | Sixteen-pass replay Q | 1 | Completed, return 7,696.3 |
| 20316–20319 | Gradient-rule contracts and matched v11 mechanism audits | 1 each | Passed/completed |
| 20320–20323 | Replay v11 physics contracts, probes, calibration and Beta bank | 1 each | Passed/completed |
| 20328 | Pathwise v12 CUDA contracts | 1 | 39 passed |
| 20329 | Pathwise-safe mechanism helper contracts | 1 | 19 checks passed |
| 20331 | Fresh pathwise actor | 1 | Completed, return 10,016.1 |
| 20332 | Replay pathwise actor | 1 | Cancelled at user's request at 4.046M; last-20 return 6,361.9 |
| 20333 | Fresh post-fit Q-score actor control | 1 | Cancelled at 3.702M; last-20 return 5,971.2 |
| 20339 | Fresh pathwise, four critic passes | 1 | Culled at 3.309M; last-20 return 1,818.7 |
| 20334/20335 | v12 physics contracts and preselected fresh 3M probes | 1 each | Passed/completed |
| 20336 | v12 fresh 3M critic/representation mechanisms | 1 | Completed |
| 20337 | Dedicated pathwise-gradient audit contracts | 1 | Six passed |
| 20338 | Dedicated fresh 3M pathwise-gradient audit | 1 | Completed |
| 20341/20348 | v12 physical calibration and matched Beta joins | 1 each | Completed |
| 20342 | Superseded Beta join submission | 1 | Cancelled before start; dependency corrected in 20348 |

All training uses HalfCheetah-v4, seed 1, 16 environments and two physics
threads. The first SALE training run has priority 2 because its checkpoints
gate the new-version mechanism probes. V9 comparison controls use priority one
because they gate the ongoing actor-label analysis. Short validation/analysis
jobs use priority 3. Queue outcomes are kept
separate from TensorBoard progress. Machine-readable submission metadata is in
`benchmarks/q_sale_v7/jobs.json`.

The v7 runs failed around 48k steps and produced no checkpoints. They provide
no learning comparison. The initial contracts missed an interaction between
compiled GAE and an already captured critic graph. Automatic CUDA graph trees
clear cached cuBLAS workspaces while recording; a manually captured graph can
still hold those workspace addresses. V8 keeps manual capture for the critic
and compiles other kernels without automatic graph trees. A production-shaped
regression now interleaves real GAE, buffer refill, target refresh, actor
updates, and three critic bursts. The paired v7/v8 result is required before
calling the resource-policy fix validated. Job 20260 reproduced the old
illegal-memory replay failure; job 20261 passed all 21 contracts, including
the full three-burst lifecycle. This validates the fix for the reproduced
sequence. It does not directly instrument the hypothesized freed workspace.

The first mechanism-audit contract also exposed a compiler/autodiff failure,
before checkpoint analysis. Its replacement propagates exact first and second
CUDA tangents through Linear, ELU and AvgL1 operations and checks them against
autograd and finite differences. Normalized advantage uncertainty includes
the derivative of centering and sample standard deviation: uncertainty in a
global positive Q scale should not be reported as actor-direction uncertainty
after advantage normalization.

### Restored SALE: first training observations

Fresh-Q job 20263 reached 4,456,064 steps and was gracefully culled by the
performance supervisor. Its last-million slope was -6% per million steps and
its progress score was 0.54 times the reference. This is an underperformance
decision, not a diagnosis of critic collapse. The cancellation saved a final
checkpoint; periodic checkpoints retain matched pre-fit models, optimizer
states, and fitting histories for the mechanism audit.

| Steps | Fresh SALE Q | PPO reference |
| --- | --- | --- |
| 1M | 1,248 | 3,308 |
| 2M | 2,643 | 4,892 |
| 3M | 3,447 | 5,726 |
| 4M | 3,282 | 6,466 |

These means use a ±50k-step window (100k total span) from one seed. The trajectory improves
substantially before plateauing; its endpoint alone does not show how it
failed. The 1M and 3M archives were selected before counterfactual evaluation.
Checkpoint identities and the selection rule are saved in
`benchmarks/q_sale_v8/audit_selection.json`.

At 1M, Q-advantage RMS was 0.00476, MC-baseline standard error was 0.00131,
and Q-level RMS was 0.722. The baseline integration noise is appreciable
relative to the action signal. Neither its Monte Carlo SE nor twin disagreement
is epistemic confidence. Huber's linear-tail fraction was zero and LAP's
priority ESS fraction was one through the observed run: with these reward
units and the author's threshold, the restored components were effectively
quadratic regression and uniform sampling. Target clipping was also inactive
in the reported later snapshots. SALE's participation rank was about seven;
that number alone cannot establish representation collapse.

Steady-state throughput was about 27–29k SPS. A representative 16k-step
interval spent 0.138 seconds in physics, 0.023 in host rollout, 0.018 in target
construction, 0.168 in critic updates, and 0.223 in actor updates. The actor
launch path is a material runtime cost even after critic capture. This
measurement motivated v9's separately validated actor optimizer capture.

V9's 25 CUDA contracts passed, including parameter/Adam-state equivalence,
learning-rate annealing through zero, checkpoint reload, and four interleaved
critic bursts with full 320-step PPO bursts. It preserves minibatch shuffle
consumption and checkpoints a portable float LR while keeping the live LR
tensor's address fixed. Long RL trajectories need not remain bitwise identical.
On completed controls, steady throughput is about 40–42k SPS and actor-update
time about 0.049 seconds versus 0.237 in the late v8 snapshot. End-to-end
trainer SPS is 38.4k for replay-Q and 36.7k for fresh-GAE. These are measured
per-run results; aggregate concurrency scaling has not been characterized.

| Completed arm | Last 20 episode mean | Final entropy | Steps |
| --- | --- | --- | --- |
| PPO reference | 7,698 | -4.65 | 8M |
| SALE fresh GAE, v9 | 7,288 | -4.11 | 8M |
| SALE replay Q, v9 | 5,326 | -9.59 | 8M |
| SALE fresh Q, v8 | 3,272 | -7.26 | 4.46M, culled |

Endpoint rows of different length are not a matched-step comparison. At 4M,
the windowed means are 5,481 for fresh-GAE, 4,166 for replay-Q, and 3,282 for
fresh-Q v8. The fresh-Q v9 run reproduced the earlier prefix, including the
same 1M window mean 1,248.1959, and plateaued again. It was stopped at 6.979M
with last-20 return 2,785. Thus actor capture improves speed without rescuing
this learning trajectory.
All are seed one; episode intervals are not across-seed uncertainty. The GAE
control uses the Q-derived baseline and is not an independent plain-V PPO
replica. Its strong learning nevertheless shows that this SALE training loop
can support an effective on-policy actor when supplied fresh-return labels.
Specifically, `HalfCheetah-v4__q_sale_v9_fresh_gae__1__1794630623` uses fresh
critic data and fresh rollout actor data, with no historical replay. Its actor
reads Q through the integrated state-value baseline in GAE; it does not use
`Q(s,a) - E[Q]` as its actor label. Its strong return therefore demonstrates a
useful on-policy Q-derived baseline, not accurate action advantages or
calibrated uncertainty. Target-network lag and multiple PPO epochs remain
ordinary approximation details.
Differential entropy depends on both action means and concentration; its gap
alone does not identify a variance-collapse mechanism. The Beta bank below
measures actual variance and concentration changes separately.

### How much actor signal comes from Q in the successful GAE arm?

There is zero independent `Q(s,a) - E[Q]` term in its actor objective. Its
entire label is GAE, with `V_Q(s)` estimated by integrating Q over the policy.
That does not mean the critic contributes zero: every TD error is
`r + gamma * V_Q(next) - V_Q(current)`.

Jobs 20312/20313 reconstruct the saved 1M, 3M and 7M behavior actors, exact
first CUDA minibatch shuffle, and recorded labels. Reconstructed alpha, beta
and old log probabilities match bit for bit. Define reward-only advantages
by running the same GAE recurrence with actual rewards and zero values; the
value correction is saved total GAE minus that reward component. Center each
component within each actual 512-row minibatch and divide every component by
the same total-advantage standard deviation. Component gradients then sum to
the actual initial PPO gradient, with checked relative errors below `3e-6`.

For each component, report the signed projection
`dot(component_gradient, total_gradient) / dot(total_gradient, total_gradient)`.
Averaging all 32 initial minibatch objectives at the same saved behavior actor:

| Checkpoint | Reward component | Q-derived value correction |
| --- | --- | --- |
| 1M | 54.97% | 45.03% |
| 3M | 59.73% | 40.27% |
| 7M | 68.34% | 31.66% |

These are signed directional attributions, not learned mixture coefficients,
causal return contributions or shares of final Adam movement. They can be
negative or exceed 100%. At 3M, for example, the current-state baseline
contributes -104.54%, future Q-value terms +144.81%, and rewards +59.73%.
The actual first minibatch has a different finite-sample attribution: reward
-8.16%, Q-value correction +108.16%. This is why a single global “Q percentage”
would be misleading.

The reward and value gradients also have substantial cancellation. At 7M
their norms are 0.548 and 0.513, their cosine is -0.825, and the combined norm
is 0.316. A baseline can have zero expected score gradient before sample
normalization while giving a nonzero finite-batch component. These numbers
show meaningful use of the learned values inside GAE; they do not show that
the actor is using Q's action advantages or that those advantages are accurate.
The audit does not replay the later sequential PPO/Adam updates.

![GAE actor gradient attribution](../benchmarks/q_sale_v9/gae_signal_precision/gae_signal_projection_shares.png)

![Learning and measured phase costs](../benchmarks/q_sale_study/sale_learning_and_speed.png)

The matched 1M–4M median actor-update cost falls from 0.2178 to 0.04843 seconds
per rollout, a 4.50-fold reduction. Critic cost remains essentially unchanged,
0.1670 versus 0.1664 seconds. This is the main systems attribution for the
roughly 1.5-fold total throughput gain. The figure's smoothing uses disjoint
100k-step bins; the tables use centered ±50k windows. Selected phase medians
exclude logging, checkpoint writes and other overhead, so their sum is not
the inverse of total trainer SPS.

### Reward units and optimizer work are material confounds

The restored components are not a reproduction of TD7's original learning
regime. Its reward thresholds were designed in raw reward units. Here the
checkpoint's 16 reward scales range from 52.43 to 54.61 at 1M (sample CV 1.21%), but
from 84.78 to 144.63 at 3M (sample CV 17.22%). A normalized threshold of one therefore
means a raw residual of roughly 85–145 at 3M. Huber and LAP being inactive is
consistent with that scale mismatch.

The per-environment scale is not an explicit Q input. Different normalization
owners can assign different target units to the same physical action effect;
scales also drift over time. This is an observed nonstationarity confound,
not proof that normalization caused the plateau. It must be separated from
epistemic uncertainty before interpreting a large covariance or a wrong
action comparison as a property of on-policy data alone.

The author uses 256 sampled rows per new transition; this implementation uses
four, a 64-fold reduction in sampled work. Both refresh after 64k sampled rows,
so refresh age in new environment transitions changes from about 250 to
16,000. Fresh and replay arms share the same budget, making their comparison
controlled, but throughput against the older TD7-derived trainer also includes
this compute-budget reduction. It cannot all be credited to kernel efficiency.

V10 tests the author-aligned raw-reward critic in
`cleanrl/ppo_continuous_action_q_sale_raw_v10.py`. It keeps the same optimizer,
four-pass budget, target cadence and actor loss. GAE converts raw current and
next values and raw rewards using one frozen owner-scale snapshot per rollout;
raw Q cannot directly bootstrap normalized rewards. The original streaming
normalized rewards and the actual GAE inputs are both recorded. Reward clipping
was zero. Thirty-one CUDA contracts cover these boundaries and the final
nonperiodic checkpoint's matched prefit snapshot.

| Steps | Raw fresh Q | Raw replay Q | Normalized fresh Q | Normalized replay Q |
| --- | --- | --- | --- | --- |
| 1M | 1,698 | 1,653 | 1,248 | 1,467 |
| 2M | 1,966 | 1,934 | 2,643 | 1,877 |
| 3M | 2,131 | 2,093 | 3,447 | 2,914 |
| 4M | 2,220 | 2,211 | 3,282 | 4,166 |

Both raw arms plateau near 2.3k. Fresh was gracefully stopped at 7.306M and
replay at 5.980M. Huber's linear fraction is 18.4% and 22.6%, respectively;
final LAP ESS fractions are 0.985 and 0.733. Thus the intended robust/prioritized
regimes are genuinely active, especially in replay, without solving learning.
Activating them through raw rewards did not close the gap; this control does
not isolate their contribution from the accompanying optimizer-regime change.

Raw units change optimizer behavior: late critic gradient norms are about 33
before clipping to the common 0.5 threshold. At the raw fresh 6M diagnostic,
the critic's norm is 27.72, clip multiplier 0.0180, and cloned Adam movement
cosine with the negative current gradient is only 0.0058. The old-moment
contribution has 1.27 times the norm of the new-gradient contribution, and
mixed momentum opposes 59.5% of current gradient energy. The corresponding
normalized fresh diagnostic opposes only 0.22%. These are cloned one-step
diagnostics on specified data, not a reconstruction of every training step.
They identify a serious optimization-regime difference, rather than a pure
unit transformation. They motivate optimizer/target-lag controls before
attributing the raw failure to confidence alone.

The raw fixed-head IRLS diagnostic reduces its continuous Huber-plus-ridge
objective from 11,998 to 10,587 in 12 iterations, but its last coefficient
movement remains 0.0142. It has not converged; it should not be described as
the stationary optimum. SALE remains predictive (97.4% skill versus
persistence), so the audited raw fresh failure cannot be attributed merely to
a dead representation. The raw model is not recommended over the stronger normalized
baseline on these results.

### What TD7 does differently in reward units and optimization

The author's online implementation places the environment reward directly in
replay and uses it directly in the TD target. Its Huber/LAP threshold is one
in raw units. AvgL1 normalizes learned features; it does not normalize rewards.
The encoder and critic call Adam after backpropagation with no gradient-norm
clipping. The `noise_clip = 0.5` setting clips target-action noise, not
gradients. Sources: [online reward path](https://github.com/sfujim/TD7/blob/c1c280de1513f474488061b4cf39642b75dd84bd/main.py),
[critic and encoder updates](https://github.com/sfujim/TD7/blob/c1c280de1513f474488061b4cf39642b75dd84bd/TD7.py).

V10's raw rewards therefore did not completely match that learning rule:
the common PPO-family 0.5 cap was still applied to encoder and critic. V11,
`cleanrl/ppo_continuous_action_q_sale_td7_update_v11.py`, removes those two
caps and retains actor clipping at 0.5. It passes 34 CUDA contracts, including
captured Adam-moment checks proving large critic/encoder gradients remain
unclipped. No uncertainty intervention is added.

At four passes, this correction still reproduces the raw plateau: fresh-Q
ends near 2,308 at 7.012M, replay-Q near 2,292 at 5.242M. True pre/post gradient
norms are equal. Thus removing the cap alone has not rescued this low-work
base. It also does not make the implementation a complete TD7 reproduction:
the stochastic PPO actor and four-versus-256 sampled-example budget remain
deliberate adaptations.

The matched higher-work base control uses 1,024 critic updates per rollout, or 16
sampled passes, on both fresh and replay data. Its target-refresh interval
remains 64k sampled examples, giving four target refreshes per rollout rather
than one. It tests optimization and bootstrap-clock effects together, with
actor updates fixed at 320. These controls have 8M requested steps, seed one,
and declared concurrency limit one; their managed IDs are 20314 and 20315.
Their results must be kept separate from the completed four-pass controls.

### Sixteen-pass results and the remaining on-policy gap

Replay job 20315 completes 7,995,008 steps with last-20-episode mean return
7,696.3. Fresh job 20314 is cancelled at 3,014,272 steps with return 2,148.5
after its plateau becomes clear. At matched 1M and 2M windows (±50k steps),
replay scores 3,896.4 and 5,031.2; fresh scores 1,710.5 and 1,993.6.
Replay's final return matches the single-seed PPO reference, but takes about
18.4k trainer SPS versus PPO's 71.0k. Its critic consumes 127.7M sampled rows.
The extra critic work helps replay strongly and does not rescue fresh data.
This establishes a useful replay base; it does not isolate whether coverage,
forgetting, bootstrap feedback or policy lag explains the fresh-data failure.

The matched 3M audits use the rule-aware frozen helper
`.q_sale_mechanism_rules_0ae10605.py` (17 CUDA contracts; jobs 20316–20319).
Their [saved fresh results](../benchmarks/q_sale_v11/fresh_u16_3M/sale_mechanisms.json)
and [saved replay results](../benchmarks/q_sale_v11/replay_u16_3M/sale_mechanisms.json)
show Q-versus-noisy-GAE actor-gradient cosine −0.120 and +0.631 respectively.
SALE prediction skill remains high in both (97.9% and 97.5%); latent
participation rank is 7.09 and 10.33. The critic's reconstructed diagnostic
gradient norms, 26.6 and 344.0, remain unclipped as intended. Those gradients
use a specified diagnostic batch and saved Adam moments, not an exact replay
of the final historical optimizer step. Good representation prediction alone
does not establish useful action derivatives.

Independent replay physics was selected before generating its new bank.
Jobs 20320–20323 use 16 fresh behavior episodes, 128 shared-randomness
continuations per directional probe and 11,552,672 integration steps. All
state restore/replay errors are zero. At horizon 512, raw action-contrast
prediction RMSE is 4.877, prediction correlation 0.196, and the conditional
head interval combined with continuation noise covers 78.1% of probes at a
nominal 90% level (episode bootstrap interval 70.3–86.0%). Head uncertainty
does not resolve useful error ranking: correlation with absolute error is
0.106 with interval −0.146 to +0.353. Mean head SE is 0.146 versus continuation
MC SE 3.330. The conditional feature-fixed approximation misses substantial
error on these selected probes; it is not a model of total critic uncertainty.
See the [physical calibration output](../benchmarks/q_sale_v11/replay_physics_3M/sale_mechanisms.json).

The independent first-action Beta bank gives raw score-gradient direction
cosine 0.052 (interval −0.186 to +0.279), and sign agreement 46.9% (36.5–57.3%).
Its first-order physical projection onto the actual saved actor movement is
−0.157 raw return units with interval −0.408 to +0.054; the sign is unresolved.
Concentration increases in 70.8% of coordinates, but movement of policy means
offsets that pressure: total variance after/before averages 1.00085, versus
0.99759 when only concentration changes. Strong replay returns therefore do
not imply that every local actor step is physically beneficial or that Q's
uncertainty is calibrated. The [Beta-bank output](../benchmarks/q_sale_v11/replay_beta_3M/sale_beta_bank.json)
keeps independent returns and critic-tail sensitivity results separate.

### SALE mechanism results: early versus leading checkpoint

Jobs 20273 and 20274 successfully audited the immutable 1M and 3M archives.
Each used 16,384 actual sampled-history rows, 64 action-derivative states, and
a 1,024-row actor-gradient subset. The covariance uses 32 episode clusters at
1M and 33 at 3M, rather than pretending resampled rows are
independent. Source hashes, raw arrays, and per-layer results are in
`benchmarks/q_sale_v8/fresh_q_1M/` and `fresh_q_3M/`.

| Diagnostic | 1M | 3M |
| --- | --- | --- |
| Mean twin stored-target MSE | 0.000488 | 0.000495 |
| After diagnostic frozen-head refit | 0.000299 | 0.000356 |
| MSE reduction from refitting head only | 38.7% | 28.0% |
| Head correction / current head parameter norm | 0.370 | 0.627 |
| Head gradient / clustered score-noise norm | 4.73 | 4.48 |
| Conditional head covariance participation rank | 24.5 | 87.2 |
| SALE participation rank | 7.18 | 7.81 |
| SALE prediction skill versus persistence | 96.5% | 96.0% |
| Initial actor-subset gradient norm | 1.56 | 10.17 |
| Initial actor-subset clipping multiplier | 0.320 | 0.0491 |
| Actual whole-burst actor parameter movement norm | 0.575 | 0.284 |
| Movement cosine with initial negative gradient | 0.140 | 0.0393 |
| Q-score cosine with noisy GAE reference | -0.104 | 0.500 |

The frozen-head refit is a diagnostic on stored, partly mixed-version targets
and the final feature basis. It does not show that changing the head this way
would improve return. It does show that the fitted head is not near the
stationary solution of this reconstructed final-feature, mixed-historical-target
objective. It does not reconstruct the exact objective seen by the last SGD
step. That distinction weakens a simple M-estimator confidence interpretation.
The score/noise ratios near 4.5 reinforce that warning. Large covariance or
small signal/SE alone is therefore insufficient to claim calibrated uncertainty.

The same diagnostic refit is not a wholesale reversal of the actor signal.
Using identical saved 256-action score moments, its 3M mean-score direction
has cosine 0.978 with the original and relative change 21.2%; concentration
cosine is 0.985 with relative change 17.7%. Their norm ratios are 1.003 and
1.034. Thus a sizeable point-target fitting improvement can largely preserve
the existing policy pressures. These are fixed-feature counterfactuals, not
the result of retraining a policy.

SALE is not merely predicting a constant embedding. At 1M its prediction MSE
is 0.0426 versus persistence 1.2084 and a mean predictor 0.9383. At 3M its
relative skill remains about 96%. Its rank is low relative to 256 coordinates,
but has substantial variance and strong predictive skill. Whether those
features improve action credit is a separate question.

Both routes through Q matter. Mean action-gradient norms from the raw-action
route and the SALE `zsa` route are 0.0170 and 0.0155 at 1M, then 0.0222 and
0.0391 at 3M. Their mean cosine changes from -0.032 to 0.115. The route sum
matches the full derivative within numerical precision. A frozen encoder
therefore still supplies an active action derivative; it has not accidentally
been detached from the action input.

Encoder replacement can change action comparisons even while policy weights
stay fixed. Holding the current critic fixed and swapping old/current fixed
encoders produces action-versus-zero contrast changes with standard deviation
0.00390 at 1M and 0.01424 at 3M. The contemporaneous actor-advantage RMS is
about 0.005. These are different action contrasts and sampling distributions,
so their ratio is not an error estimate, but their scales show that feature
drift deserves measurement. This swap is not an exact reconstruction of the
instant of historical target refresh.

### Concavity, contraction pressure, and uncertainty

About 94.9% of sampled local curvature directions are negative at 1M and
91.3% at 3M. Their conditional head intervals exclude zero on the negative
side in only 2.46% and 3.57% of directions. Negative curvature is consistent
with a contraction incentive, but is also expected around a genuinely good
action. Independent action effects are needed to distinguish those cases.

The actual actor is Beta, so the audit also integrates its exact policy scores.
For `m = alpha / (alpha + beta)` and `k = alpha + beta`, the two coordinates
are `eta = logit(m)` and `rho = log(k)`. A positive return gradient in rho
encourages greater concentration and lower variance at fixed mean. This sign
is the reverse of a Gaussian standard-deviation coordinate; the two must not
be conflated.

Across 64 states and six action coordinates, the estimated concentration
gradient is positive in 74.5% of coordinates at 1M and 74.7% at 3M. Only 1.30%
and 3.39% respectively have a positive 95% conditional-head interval. These
fractions exclude integration MC error and feature uncertainty. They describe
weakly identified contraction pressure under the diagnostic head model, not
proof that the physical task prefers more exploration.

By contrast, the scalar Q-score projection along the observed whole-burst
actor direction looks much better identified: normalized projected objective
0.1273 with conditional SE 0.0166 at 1M, then 0.1170 with SE 0.0251 at 3M.
Many coordinatewise uncertain slopes can combine into a more certain scalar
projection. This is precisely why confidence about every Q coefficient is a
poor substitute for confidence about the actor's chosen update. However, the
direction was selected by the learning process, the head is nonstationary,
and the calculation excludes feature/target bias; these are not certified
policy-improvement intervals.

The normalized projection differentiates centering and standard deviation.
Its residual derivative in a global Q-scale direction is about `2.2e-7` at 3M,
matching the expected epsilon-only term. A covariance concentrated entirely
along that scale contributes only about `4.7e-14` to the scalar variance.
Counting the raw Q-scale variance here would invent uncertainty that
advantage normalization removes. The reconstructed projection uses fresh
32-draw baselines; the historical eight baseline actions were not saved, so
it is not the exact historical minibatch gradient.

### Gradients, Adam, clipping, and numerical resolution

At 3M the actor's diagnostic initial gradient norm is 10.17, versus the common
0.5 clip threshold. The resulting multiplier is 0.0491. Its actual movement
over 320 PPO steps has cosine only 0.039 with that one initial subset gradient.
This is not automatically an optimizer defect: minibatches, PPO clipping,
Adam preconditioning, and later gradients differ. It establishes that a
single initial-gradient arrow cannot stand in for the actual parameter update.

Cloned one-step critic Adam checks show no global clipping at either
checkpoint. At 3M the current critic-gradient norm is 0.110, the virtual
movement has cosine 0.032 with the negative raw gradient, and momentum opposes
only 0.12% of current gradient energy. The low cosine therefore cannot simply
be blamed on momentum moving against a large fraction of the gradient;
coordinatewise preconditioning and module-scale imbalance also matter. This
counterfactual uses stored post-burst moments and a specified historical-data
subset, not a reconstructed training step.

The analogous encoder diagnostic is more affected by clipping and momentum:
at 3M its gradient norm is 1.114, clip multiplier 0.449, and old momentum norm
is 1.34 times the new-gradient contribution. About 9.4% of gradient energy
lies in coordinates where the mixed first moment opposes the current gradient.
Conditional head covariance excludes both this representation-learning path
and the optimizer/clipping trajectory.

FP32 cancellation is not currently a convincing explanation. One Q ULP is
only about `1.3e-5` of historical actor-advantage RMS at 1M and `4.1e-5` at 3M.
CUDA double copies agree closely on Q contrasts and action gradients. Small
FP32 second differences are much less reliable; the audit exports them as a
numerical warning, checks analytic tangents against CUDA autodiff, and reports
double finite differences over multiple radii. Occasional large finite-radius
discrepancies also reflect crossing ELU/AvgL1 derivative boundaries.

### Prior sensitivity and the later plateau

Jobs 20298/20299 change only the diagnostic prior precision, keeping the
trained 3M checkpoint and physical bank fixed:

| Prior precision | Mean contrast SE | Normalized update-projection SE | Positive concentration gradients with 95% head interval | Contrast combined 90% coverage |
| --- | --- | --- | --- | --- |
| 0.01 | 0.00132 | 0.01057 | 39.6% | 85.9% |
| 1 | 0.00435 | 0.02508 | 3.39% | 96.9% |
| 100 | 0.00550 | 0.04470 | 2.08% | 96.9% |

The point Q, actor, observed errors and physical returns are identical. A
coordinatewise confidence rule would permit very different contractions
depending on a parameter not learned from those returns. This is a direct
reason to avoid treating the displayed intervals as validated critic
confidence.

The estimator is a regularized clustered sandwich with explicit random-prior
sensitivity, not a Bayesian posterior sweep. Precision changes both its
inverse bread and its prior-noise contribution, so uncertainty in a particular
functional need not change monotonically with precision. For example, the
full coefficient-covariance trace is about 4,569 at precision 0.01 versus 73.6
at precision one, even while the action-contrast SE is smaller. Global
parameter uncertainty is a poor proxy for uncertainty in the action
functional being used. Error-ranking correlations remain weak and unresolved
through this sensitivity check.

The 6M normalized fresh-Q checkpoint adds a useful late-stage observation.
Negative curvature falls to 79.7% of sampled directions, but negative 95%
conditional intervals rise to 26.8%, versus 3.57% at 3M. The actor gradient
still has norm 9.64 and clip multiplier 0.0519; its Q-versus-GAE gradient cosine
is 0.241. The reconstructed fixed-head MSE improves only about 14.6% under
refitting, compared with 28.0% at 3M, and SALE's predictive skill remains 97.6%.
Confidence in local concavity can therefore increase while benchmark learning
plateaus. There is no independent 6M physics bank here, so this is a pattern
to test, not proof that those more confident directions are wrong.

The completed 8M replay audit covers 277 source-episode clusters, versus 33
in the 3M fresh fitting history. Its diagnostic head refit reduces mean twin
MSE by about 33.5%, and its head gradient/clustered-score norm ratio is 15.1.
Better replay return does not imply a stationary conditional head model.
That v9 final archive lacks a matched prefit snapshot, so its actor analysis
uses the saved post-update actor and cannot reconstruct the historical burst.
V10 fixes final-snapshot instrumentation; periodic v9 archives retain matched
snapshots. These differences are not hidden as an exact actor-gradient
comparison.

### Independent SALE action effects and calibration controls

Job 20277 collected 16 fresh whole episodes from the saved behavior actor,
with one exact age-250 source state per episode. Fresh return was 3,389.5
(episode SD 682.0). It completed 11,552,672 integration transitions in
180.6 seconds: 128 shared-quantile continuations for 64 targeted derivative
queries, plus a separate 64-action by four-continuation Beta bank. Full
integration-state restoration, observation restoration, and repeated-step
replay all had maximum absolute error zero. No normalized rewards or first
Beta actions were clipped. The earlier legacy occupancy was not reused here.

The target directions were locked before physics: observed actor mean change
and the critic's most negative policy-whitened Hessian direction. Radii were
0.5 and one behavior standard deviation. These are decision-relevant selected
directions, not a representative random sample of every action direction.

At horizon 512, using independent finite returns:

| Quantity | Contrast | Slope | Finite-scale curvature |
| --- | --- | --- | --- |
| RMSE | 0.00890 | 0.00651 | 0.06383 |
| Prediction/return-mean correlation | 0.152 | 0.104 | -0.344 |
| Conditional SE/error Spearman | 0.175 | 0.056 | 0.182 |
| Episode-bootstrap 95% ranking interval | [-0.164, 0.428] | [-0.243, 0.280] | [-0.147, 0.486] |
| Head + continuation nominal 90% coverage | 96.9% | 96.9% | 84.4% |
| Continuation-noise-only 90% coverage | 84.4% | 84.4% | 84.4% |
| MC variance / observed error MSE | 2.11 | 2.57 | 1.10 |

The last row can exceed one in a finite audit. It means subtracting the
estimated MC variance gives a negative error-variance estimate, not a negative
true critic error. These data do not resolve the expected-return errors well
enough to validate ranking or confidently blame curvature mismatch. The 90%
curvature coverage interval is [71.9%, 93.8%], and its head contribution is
tiny relative to continuation noise. A nominal combined coverage number is
therefore not evidence that the conditional head model captures total critic
uncertainty.

The interval controls in job 20289 fit a constant variance only on the other
15 source episodes. For contrast, that constant is floored at zero because
the noise-debiased error estimate is negative. Conditional-head Gaussian
predictive NLL is -3.433 versus -3.364 for noise-only; lower is better. For
curvature the scores are -2.123 versus -2.119, effectively very close in this
small audit. These Gaussian scores condition on estimated MC variances and
finite-horizon targets; they are not exact infinite-horizon likelihoods.

A zero action-contrast predictor is another useful control. Q's contrast MSE
exceeds zero's by `1.20e-5`, with episode-bootstrap interval
`[-9.50e-6, 4.02e-5]`. Its curvature MSE excess is `8.87e-5`, interval
`[-4.84e-6, 2.52e-4]`. Neither difference is resolved. It would be misleading
to call the weak raw correlation either useful action knowledge or conclusive
proof that Q's shape is wrong.

Refitting the head lowers the training objective, but barely improves the
independent contrast RMSE: 0.00890 becomes 0.00878. The prefit actor-label
critic has RMSE 0.00874 against the same behavior bank. Thus this particular
probe supplies no clear evidence that one-burst lag, or the final-layer fit
alone, explains the actor gap. It also does not establish that lag is harmless
at every later policy. Holding SALE's action embedding at the center gives
RMSE 0.00811; that apparent improvement remains subject to the same MC noise
and is not grounds to remove SALE.

### Independent Beta-score evidence

The separate bank tests the exact Beta policy-score identity, rather than
substituting a Gaussian curvature formula. It uses 64 IID first actions at
each source state and four independent continuation streams shared across
those actions. An unbiased sample covariance with divisor 63 removes the
finite-bank baseline bias. Action-integration and continuation variance are
estimated as a crossed design; negative estimated components are retained.
Four streams provide only three continuation-variance degrees of freedom.

Job 20292 passed the full join after two implementation defects were fixed:
the consumer initially enabled TF32 while the bank used strict FP32, then its
dynamically loaded helper was not registered for compilation. The final
consumer preserves the strict policy guard; recomputed alpha and beta now
match the bank exactly. Eight contracts cover estimator algebra, normalization,
cross-stream subtraction and actual compiled helper import. No physics was
discarded or resimulated to get these checks to pass.

On the 16 source states, Q's estimated concentration pressure favors
contraction in 68.8% of coordinates, but only 3.13% have positive 95%
conditional-head intervals. The actual saved actor update increases
concentration in 65.6% of coordinates (episode interval [56.3%, 76.0%]) and
contracts total action variance in 68.8% ([61.5%, 77.1%]). Its mean variance
ratio after/before is 0.9970. This is a small contraction for one update burst,
not a sudden collapse. Repeated small contractions can still accumulate.

At horizon 512, Q and independent concentration-score point estimates agree
in sign in 47.9% of coordinates, with episode interval [38.5%, 57.3%]. Their
mean per-state direction cosine is 0.105, interval [-0.182, 0.362]. Conservative
four-stream t intervals resolve neither positive nor negative concentration
pressure in any coordinate. The near-chance point agreement is therefore
inconclusive about the true gradient. It is not evidence that every critic
sign is wrong.

Aggregation tells a different story. The independent first-order projection
onto the observed actor-output movement is positive on average in normalized
units: `0.000550`, source-episode interval `[0.000134, 0.000990]`. Postfit Q
predicts `0.000591`; prefit Q predicts `0.000430`. This is a finite-action,
finite-horizon, first-order diagnostic at fresh source states. It does not
predict the return of the whole nonlinear policy change, and the interval
does not fully model uncertainty in the four-stream variance estimates. Still,
it prevents a tidy but unsupported story that the audited 3M actor update was
uniformly moving in the wrong direction.

The corresponding plot uses vertical conditional-head bars; horizontal
physics estimates also have substantial MC error, quantified in the arrays
and crossed-variance panels. Point displacement from the diagonal is not by
itself calibrated evidence of overconfidence.

The final regenerated bank export is
`benchmarks/q_sale_v8/beta_pressure_3M_units_export/`. Its NPZ distinguishes
reward-normalized gradients from advantage-standardized pressures, variances
and Jacobians. An earlier export reused an ambiguous key; job 20303 adds a
packing contract and job 20304 regenerates the corrected schema. The verified
JSON statistics above are unchanged.

![Independent Beta-score diagnostic](../benchmarks/q_sale_v8/beta_pressure_3M_units_export/sale_beta_pressure.png)

### Next base control: a pathwise actor

The next actor change is pathwise differentiation, holding the SALE/TD7
critic design fixed. With an action draw written conceptually as
`a = f_theta(s, epsilon)`, optimize `mean Q(s, a)` by differentiating through
`a`. Critic parameter views are detached; derivatives with respect to the
critic's action input, including the SALE action route, remain active.
The existing Beta policy uses implicit reparameterized samples.

Here epsilon denotes parameter-independent randomness and a is the resulting
physical action. Holding the base randomness fixed during differentiation
allows policy parameters to change the action. A Gaussian example would be
`a = mu_theta(s) + sigma_theta(s) * epsilon`; the Beta implementation does not
use that additive formula.

The current Q actor instead uses fixed rollout actions and a likelihood-ratio
PPO surrogate weighted by Q advantages. Both estimate the same ideal gradient
with an accurate critic, but their sampling variance and sensitivity to critic
shape differ. Pathwise gradients directly expose the action slopes and
curvatures relevant to the original variance-collapse hypothesis. They do not
guarantee better return, and can exploit incorrect derivatives more strongly.

The pathwise base adds no uncertainty loss, entropy prescription, candidate
search or new critic objective. It reads the current post-fit critic. A
post-fit score-function control is needed to separate that policy-alignment
change from the gradient estimator itself: the earlier Q labels were prefit.
Raw reward units, gradient rules, data arms and training work remain explicit.
Behavior-policy KL is logged; the pathwise expected-Q objective is not PPO's
clipped surrogate. Thus even the within-v12 control compares optimization
rules, not solely two estimators of an identical objective throughout an
update burst: the score control still normalizes its advantages and clips
the PPO surrogate. At the behavior policy, an unnormalized, unclipped score
estimator and a pathwise estimator target the same frozen-Q expectation.
The earlier unimplemented score-moment and replicated-error
learner proposals are not part of this variant.

V12 passes all 39 CUDA contracts (job 20328), including analytic quadratic-Q
Beta gradients, action-derivative routing, live detached-weight visibility,
graph RNG advancement and isolation of critic gradients/Adam state. The
v12-safe mechanism helper passes its contracts in job 20329. An independent
read-only review finds no blocker. Jobs 20331/20332 request fresh/replay
pathwise learning; 20333 is the fresh post-fit score control. Each requests
8M steps, seed one, 16 sampled critic passes, and maximum concurrency one.
The fresh pathwise run completes 7,995,008 steps at last-20 return 10,016.1.
Its completed ±50k windows are 4,356.9
at 1M, 6,599.4 at 2M and 7,778.5 at 3M, versus fresh v11's
1,710.5 and 1,993.6 at 1M/2M. The old fresh plateau is absent so far.
This comparison changes both actor optimization and prefit/postfit Q timing;
job 20333 is needed to test the latter. The result exceeds the earlier replay
score-actor run and PPO in this seed; the matched replay-pathwise comparison
has not yet run. Large policy moves accompany learning:
post-update KL is about 18–20 near 1M/2M and returns have temporary sharp dips.
At 3.29M, physical action std averages 0.091 and concentration 51.5. Those
numbers establish policy contraction and instability, not that either caused
a failure. The 3M archive was selected for physics before that archive existed;
its hash is locked in `benchmarks/q_sale_v12/physics_selection.json`.
The validation contracts themselves are not learning evidence.

The critic still costs roughly 0.65 seconds per rollout, with pathwise actor
updates around 0.11 seconds. Job 20339 tests four critic passes in the same
frozen trainer. Keeping the 64k sampled-example target cadence means this also
reduces target refreshes per rollout from roughly four to one. Current timings
predict about 1.8 times throughput if learning survives; that is a prediction,
not a measured speedup. Trainer SPS excludes queue waits and is not a measure
of aggregate shared-machine throughput.

### Pathwise 3M critic and representation mechanisms

The [matched critic audit](../benchmarks/q_sale_v12/fresh_core_3M/sale_mechanisms.json)
uses 16,384 sampled-history rows from 33 episode clusters. SALE remains
predictive: skill versus persistence is 97.45%, with latent participation rank
5.46. Mean action-gradient norm is 11.94, versus 6.43 through the direct raw
action route and 10.57 through SALE. Their average cosine is −0.213; the routes
often partly oppose each other. Their derivative sum agrees with the full
gradient within 6.7e−6. The actor is using both routes, rather than bypassing
the learned action embedding.

Negative directional curvature occurs in 78.6% of the audited directions.
Only 6.7% have negative conditional 95% head intervals excluding zero. This
diagnostic approximation is broad: joint head covariance trace is 2.29M,
dominated by a few directions, and only about 14% of sampled residuals lie
in the quadratic Huber region. Those intervals depend on the chosen prior
precision, fitted nonlinear features and mixed-version bootstrap targets.
They are not confidence learned by the critic and cannot be turned into a
calibrated actor gate without independent validation.

Mean-Q TD MSE on that sampled history is 688.7 in raw squared reward units.
A 12-iteration frozen-head IRLS diagnostic reduces the standard Huber-plus-ridge
objective from 282,509 to 248,100, with coefficient movement 3.92 times the
original head norm and a nonzero last step. The local one-step Newton proposal
is 148 times the head norm, making it a warning about the approximation,
not a credible optimizer update or evidence that taking it would improve
return. The reconstructed head score/noise ratio is 4.02. Thus even this
successful policy does not make the stationary, fixed-feature covariance
premise safe to assume.

The saved-moment virtual critic step retains gradient norm 87.45 without
clipping; its Adam movement has cosine 0.104 with negative current gradient.
This uses a chosen diagnostic batch and historical optimizer moments, not
an exact reconstruction of the final training step. The old PPO actor audit
explicitly skips this checkpoint. A dedicated pathwise audit instead compares
same-objective Monte Carlo gradients, routing, head sensitivity, saturation,
Adam geometry and finite frozen-Q policy changes. Its six CUDA contracts and
independent review pass; its full result completes as job 20338.

The preselected physics bank completes in job 20335, followed by calibration
and Beta joins 20341/20348. No claim about pathwise uncertainty calibration
follows from the 10,016 training return alone.

This bank contains 11,552,672 integration transitions. All integration-state,
observation-restore and paired-step replay errors are zero; no normalized
rewards are clipped. The separate 16-episode behavior-policy evaluation at
the 3M snapshot averages 6,809.7, with standard deviation 2,047.4 and one
517-return episode retained. It is a new evaluation sample, not the matched
training window or the final 8M actor's score. Wall time before export is
235.7 seconds, including 185.7 seconds for directional physics and 37.5 for
the independent first-action bank.

At the same 512 sampled rollout states and same frozen Q objective, the
[dedicated actor audit](../benchmarks/q_sale_v12/fresh_pathwise_3M/sale_pathwise.json)
finds score-gradient action-sampling variance 9.70 times pathwise variance
(paired-replicate bootstrap interval 7.67–12.22). Mean gradient cosine is
0.99768 across 128 replicates. This is evidence for lower action-sampling
noise at that fixed critic, not a variance ratio between the actual training
algorithms: the old score actor also standardizes advantages and clips PPO.
The direct and SALE routes add within 6.4e−6, with mean parameter-gradient
norms 6.92 and 18.20 respectively, versus 17.54 combined.

The whole saved actor burst changes its local geometry substantially.
Expected-Q gradient norm falls from 17.13 to 8.29 and initial/post gradient
cosine is only 0.0199. Mean model-predicted finite policy gain is 2.144 raw
Q units, versus 2.973 from the initial linearization and 0.792 from the final
gradient projected onto the same parameter movement. These are predictions
under one frozen Q, not observed return gains. The saved pre-burst Adam
moments oppose 71.7% of fresh gradient energy in the diagnostic next-step
calculation; that step is almost orthogonal to the eventual burst movement.
An explanation based only on the first gradient or first optimizer step
would miss most of the actual update trajectory.

The 512-state behavior-to-post KL averages 8.05. Physical mean movement RMS
is 0.216. Mean action std falls 0.1017→0.09535, yet the average per-coordinate
variance ratio is 1.133: ratios and absolute differences weight coordinates
differently, and changes in means also affect Beta variance. About 54.4% of
coordinates contract, versus 78.6% with positive initial concentration
pressure. Hidden-layer saturation is already substantial (47.6% of second
Tanh activations exceed absolute 0.99) and changes little. This is not a
uniform variance-collapse story.

Uncertainty about model shape remains distinct from that low sampling noise.
The initial expected-Q derivative along the unit actual movement is
2.026±0.0116 action-MC SEM, but conditional head SE is 8.53. The latter uses
the feature-fixed approximation and chosen prior; it is not a calibrated
probability that the policy update is beneficial.

At horizon 512, independent contrast RMSE is 13.19 with continuation noise
accounting for much of the squared error. Combined nominal 90% intervals cover
85.9% (episode-bootstrap interval 76.6–93.8%), which does not resolve
undercoverage. Error-ranking correlation is 0.089 with interval −0.185 to
0.388. Noise-debiased curvature squared error is negative, so curvature error
is unresolved by this bank. The independent raw Beta score bank has gradient
cosine 0.008 (−0.235 to +0.260) and sign agreement 53.6% (44.8–62.0%). These
physical probes do not establish calibrated derivatives or uncertainty.

### November 14 follow-ups

The user requested a 50M fresh-pathwise run, a distribution-input critic, a
joint KL limit of 0.03, and actual policy-ratio clipping as a separate control.
Job 20350 is the from-scratch 50M frozen-v12 baseline (16 critic passes,
seed one, limit one), with LR annealing stretched across the requested budget.
It is held temporarily while correctness review of the new short controls
finishes, so it cannot monopolize their validation slot. The user explicitly
authorized scheduling priority for these runs.

The four-pass run is substantially worse despite roughly 23–24k interval SPS:
it reaches about 1,597 at 2M and is culled at 3.309M near 1,819. Job 20351
tests four passes with critic LR 0.0012, retaining encoder LR 0.0003. A separate
v15 full-batch control visits every rollout row once per step and takes
16 steps, preserving the expected LAP-weighted gradient with detached row
weights. This retains 16 row passes but reduces Adam steps from 1,024 to 16.
Those are separate changes in optimization, not interchangeable learning
rates or epochs.

V13 proposes actual captured actor bursts and verifies exact FP64 joint
`KL(behavior || candidate)` on all rollout states. Rejected trials restore
parameters, Adam moments/steps, LR/gradient/metric storage and CUDA/shuffle
RNG in place, then rerun at a calibrated rate. The rate can grow when the
budget is underused. No parameter or Adam-moment interpolation is used.
Independent action samples check frozen-Q gain; only clearly negative gain
is rejected, rather than rejecting every noisy estimate below zero. Jobs
20354/20355 compare ordinary actor minibatches with one full actor batch,
after CUDA gate 20352.

V14 implements `U(s, mean_vector, std_vector)` for one distribution-selected
first action, with the current behavior policy thereafter. For HalfCheetah
the inputs are six physical means and six standard deviations. Each recorded
row retains its actual host behavior distribution; next-distribution targets
use a frozen behavior actor. The actor differentiates U directly without an
action sample or MC baseline. One distribution vector per state leaves its
off-manifold derivatives poorly identified; valid Bellman targets alone do
not remove that ambiguity. CUDA gate 20353 precedes learning job 20356.

Review caught an inherited state-coordinate mismatch before these new jobs
started: critic fitting re-normalizes raw states using the end snapshot,
while actor Q queries used historical rollout-normalized states. New versions
are being amended to keep policy/KL inputs historical but provide consistently
normalized critic inputs separately. Nonidentity-normalization contracts are
required. The queued test/learning jobs are held during that correction.
Frozen trained v12 is preserved, so comparisons with it must disclose this
additional correction.

The requested v16 ratio-clipped pathwise control uses the genuine PPO-Q
surrogate through a change of sampling measure:
`E_old[min(r*A, clip(r)*A)] = E_new[min(A, clip(r)*A/r)]`.
The action is reparameterized under the new policy; densities use the original
native sample and Q uses the physical action. All action, Q and ratio
derivatives remain active. The KL controller is disabled in this control.
The low-ratio negative-advantage branch can have high inverse-ratio variance,
which must be measured rather than hidden by an extra weight cap.

### Completed legacy audit: protocol and validity

The audited checkpoint is the completed v2 CV run. Its fresh 16-episode mean
return was 3,159.0. This is a new evaluation sample, not its training-score
estimate. The audit collected 32 states from those 16 episodes, generated 576
paired action queries, and used eight independent continuation replicates.
It performed 4,849,664 fork transitions plus collection and replay checks.
Runner wall time was 93.3 seconds, including 78.9 seconds of physics.

Complete-integration-state restoration, restored observations, and repeated
one-step physics all matched exactly: maximum absolute error zero. No reward
clipping occurred in the fork evaluations. The polynomial Hessian also matched
autodiff exactly. These checks remove several implementation artifacts as
explanations for the observed discrepancies; they do not validate Q itself.

An initial audit job, 20240, was cancelled because final source edits overlapped
its execution. Its results are not used. Job 20242 executed the frozen copy
with SHA256 `4353e028e08408d8617579cede2c0c30b3f3bacd6e1cd9efc2be01a83af6a2d1`.
The complete records and arrays are under
`benchmarks/q_sale_v7/legacy_verified/`.

### What drives the old actor update?

These are first-objective gradients on a fresh full-episode batch under the
fixed checkpoint. Historical optimizer state and the original training batch
were not saved in this legacy version, so this does not reconstruct its past
Adam updates.

| Gradient | Parameter norm | Cosine with fresh GAE gradient |
| --- | --- | --- |
| Fresh GAE score | 0.034867 | 1 |
| Raw Q integral, before confidence weighting | 0.013944 | 0.1756 |
| Supported Q integral | 0.000293 | -0.2250 |
| Supported residual score | 0.034938 | 0.99996 |
| Complete CV objective | 0.034871 | 0.999998 |

Confidence weighting removes **97.9% of the Q-integral gradient norm**. The
retained integral is only **0.84% of the GAE-gradient norm**. The complete CV
gradient differs from GAE by 0.198% in relative norm.

Matching GAE's expected gradient is a design property of a control variate and
is not evidence of failure by itself. The additional test is variance: the
episode-gradient covariance-trace ratio CV/GAE is **0.999944**, with an
independent episode-bootstrap 95% interval **[0.999564, 1.000163]**. There is no
resolved benefit in this proxy. Without confidence weighting the ratio is
1.00353, also not evidence of a useful reduction.

This is an episode-level proxy containing state-occupancy and return noise.
It is not a repeated-action, fixed-state variance estimate. The supported
conclusion is narrower: the confidence mechanism contributes very little to
this checkpoint's first update and has not demonstrated a variance benefit
here. It does not establish that all historical updates were identical to PPO.

At the behavior distribution, KL's first derivative should vanish. Its measured
parameter-gradient norm was approximately `9.6e-8`; the entropy bonus gradient
was zero because its coefficient was zero. Global gradient clipping was
inactive for this diagnostic batch. The KL penalty can still matter after
moving away from the behavior policy; its zero initial gradient does not make
it irrelevant across multiple PPO epochs.

### Does uncertainty identify wrong action comparisons?

At horizon 512, the omitted discount weight is 0.00582. Return contrasts remain
finite-horizon observations; the original legacy checkpoint also lacks its
pre-update actor, so its exact training continuation policy cannot be
reconstructed. These are current-checkpoint-policy probes, not certified
coverage of the old target policy.

| Quantity | Contrast | Slope | Finite-scale curvature |
| --- | --- | --- | --- |
| RMSE against continuation means | 0.06283 | 0.04146 | 0.21697 |
| Prediction/continuation-mean correlation | -0.0062 | -0.0022 | 0.0072 |
| SE/absolute-error Spearman | -0.0108 | -0.0077 | -0.0287 |
| Nominal Gaussian 90% combined coverage | 90.63% | 90.45% | 82.99% |

The contrast ranking interval from source-episode bootstrap is
**[-0.077, 0.074]**. Useful error discrimination has not been demonstrated.
However, this is not proof of independence from true expected-return error:
estimated continuation Monte Carlo noise accounts for about **82.0% of
observed contrast squared error** and **86.3% of curvature squared error**.

The curvature coverage interval is **[73.61%, 90.45%]**. Eight replicates also
mean the MC standard errors themselves are uncertain. A Welch-t sensitivity
calculation raises the curvature coverage estimate to about 87.7%, with an
episode interval around [80.0%, 93.8%]. This is a sensitivity check, not an
exact combined confidence law. The apparent 83% normal-z coverage therefore
cannot be attributed entirely to missing critic uncertainty.

To test overall dispersion, independently bootstrap entire source episodes for
`D = mean(error² - continuation_MC_variance - predicted_variance)`:

| Quantity | D | Episode-bootstrap 95% interval |
| --- | --- | --- |
| Contrast | -0.001512 | [-0.004638, 0.000417] |
| Curvature | 0.005759 | [-0.010783, 0.025300] |

Neither discrepancy is resolved. The curvature point estimate motivates a
more precise probe, but does not establish undercoverage. A targeted follow-up
uses fewer model-selected directions and many more continuation replicates
before making a decision about confidence weighting.

### Geometry and leverage

The old conditional covariance has 476 parameters but effective rank about
49.9. Its positive-spectrum condition number is approximately `1.64e9`.
The state-offset block contributes only 0.98% of its trace, so it is not simply
large uncertainty in a state-only value offset.

One source episode, ID 10, contributes **66.5% of predicted contrast variance**
and **95.3% of predicted curvature variance** across the probes. This is a
leverage diagnosis, not a reason to delete that episode. It makes aggregate
calibration highly sensitive to one trajectory.

On the fresh evaluation batch, the mean absolute coefficient/SE ratio is 0.194
for slopes, 0.205 for curvature, and 0.112 for interactions. The one-SE rule
retains 0.63% of slope coefficients, 0.0875% of curvature coefficients, and no
interactions. No local coefficient has 95% sign confidence in this batch. The
resulting caution does not by itself distinguish a well-calibrated uncertain
critic from an uninformative critic with broad intervals.

### Provisional implication

The previous mechanism is not evidence that on-policy Q uncertainty is solved.
It suppresses most of a weak Q signal, leaving the return correction to provide
the update. Restoring the critic learning machinery is warranted before adding
more policy restrictions. The restored SALE audits above use their own
loss-matched conditional head geometry and independent action effects, rather
than inheriting the old covariance as an assumed uncertainty model.
