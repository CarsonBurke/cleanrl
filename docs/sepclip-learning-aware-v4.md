# Learning-aware self-reading on SepClip

Train the weight-aware component to select experience and critic configurations
that improve the next policy. Previous attached self-reading optimized the
ordinary PPO objective. This version adds explicit credit from fresh
post-update environmental returns back to the preceding collection decision.

## Objective and estimator

The inner learner retains attached own-weight inputs in its actor and critic,
and uses SepClip PPO with Adam and matrix retraction. Two separate explorers
read their respective learner's weights and their own parameters:

```text
z ~ actor_explorer(pre-update actor weights, own explorer weights)
xi ~ critic_explorer(pre-update critic weights, own explorer weights)
D = collect with actor conditioned on z
learner_next = PPO_Adam(learner, D, z, xi)
R = fresh complete-episode return of learner_next with z=xi=0

meta_loss = -stop_gradient((R - baseline_before_sampling) / horizon)
            * (log_prob(z | saved_actor_context)
               + log_prob(xi | saved_critic_context))
```

The actor latent perturbs residual branch gains coherently throughout the probe
rollout. The critic latent perturbs the critic used to construct advantages
and perform the inner update. Thus the critic explorer is rewarded for the
downstream quality of the actor update, rather than only value regression.
The ordinary learner's value loss remains part of the inner PPO update.

Explorer parameters occur only in the two sampling distributions. Given
recorded data and latent values, the learner update and assessment have no
remaining dependence on those parameters. The score estimator therefore
includes the complete explorer gradient for this conditional one-update
objective. It does not differentiate the full future training trajectory.

The learner-weight contexts and baseline are captured before sampling and
held fixed. Each explorer's own weights remain attached in its probability
computation. One global latent per explorer is shared across all sixteen
environments, so its log-probability is counted once, not sixteen times.
The baseline is the preceding assessment's mean return. Horizon scaling is
fixed and does not normalize away the single observed meta reward.

This follows the collection-credit principle in Xu et al.,
[Learning to Explore via Meta-Policy Gradient](https://proceedings.mlr.press/v80/xu18d.html),
Section 4.1, equations 3–5 and Algorithm 1. This implementation uses PPO,
weight-conditioned persistent latents and a separate critic meta-action;
it does not reproduce the paper's DDPG algorithm.

## Interaction protocol

The probe pool uses sixteen native MuJoCo environments, two physics threads,
vector observation/reward normalization and stochastic episode-age warmup.
Assessment uses a separate pool freshly reset before every assessment, with
zero perturbation and sixteen complete 1000-step episodes. Assessment
normalizers start from copied probe statistics. Its environmental returns
are scored before its data is reused for PPO. Assessment return does not
come from changes in the critic's predictions.

The main `charts/episodic_return` metric contains zero-latent assessment
episodes only, so TensorWatch and autocull compare a defined assessment
policy rather than a mixture. `charts/probe_return` records exploratory
episodes and `charts/all_episodic_return` records both phases. Probe costs
remain visible and every transition counts toward the declared budget.

An initial assessment establishes the first baseline and supplies a PPO batch.
Thereafter each round is probe collection, inner PPO, fresh assessment, outer
explorer update, then PPO on assessment data. Every physical transition counts
toward the budget, including warmup and assessment. For the standard defaults:

```text
16,000 probe warmup transitions
+ 16,000 initial assessment transitions
+ 246 * (16,384 probe + 16,000 assessment transitions)
= 7,998,464 transitions
```

The actor and critic explorers each sample four Gaussian coordinates. Their
fixed orthonormal maps perturb 128 branch gains with scale 0.2. Both
Gaussian heads begin at zero mean and unit standard deviation. The meta
learning rate is 0.0001; the inner rate and clipping budgets retain the matched
SepClip settings. No post-training finetuning or uncounted assessment runs
are part of this protocol.

## Comparisons

| Arm | Explorer update | Learner-weight context |
|---|---|---|
| `meta` | Post-update return objective | Current pre-update weights |
| `frozen` | None; same initial sampler | Current pre-update weights |
| `initial_context` | Post-update return objective | Initial learner weights |

All arms have the same architecture, initial parameters, latent random stream,
assessment allocation and inner learner. The frozen arm tests the outer
objective against the added exploration mechanism alone. Initial context
tests whether current learner weights help the outer learner. Explorers still
read their own current parameters in that arm. Existing SepClip TensorBoard
results remain the benchmark reference; the base control is not rerun.

Runs must use `mlq`, priority 100 as authorized, and maximum concurrency 1
until aggregate throughput is characterized. The launcher keeps autocull in
the foreground process group and passes only this family's prefix. Explicit
environment: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
`CLEANRL_ENV_SPIN=5000`, `XDG_RUNTIME_DIR=/run/user/1000`.

The main uncertainty is statistical efficiency: only 246 outer feedback
observations are available. An unbiased conditional score estimator can still
be too noisy, or the selected perturbation family can be unhelpful. These
comparisons test those limits; the objective change does not guarantee a win.

`meta/improvement` is a difference from the previous assessment, whose data
has since also trained PPO. It is a valid action-independent baseline
difference, not a paired measurement of the current probe update's gain.
Exploration can affect assessment through the probe's copied normalization
statistics as well as network parameters. This version credits improvement
of that broader learner state; it does not isolate parameter-only learning.

| Job | Purpose | Priority | Maximum concurrent jobs |
|---|---|---:|---:|
| 19333 | CUDA contract tests | 100 | 1 |
| 19334 | Learned explorers, current weights | 100 | 1 |
| 19335 | Frozen explorers | 100 | 1 |
| 19336 | Learned explorers, initial learner-weight context | 100 | 1 |

All three training jobs depend on the contracts succeeding. Frozen versions
and shared runtime modules are unchanged.

Contracts passed: six CUDA tests in 27.77 seconds. They verify the Gaussian
score gradient by analytic differentiation, finite differences and exact
Gauss-Hermite expectation; pre-update context retention; inner/outer
parameter isolation; conditional host likelihood and truncation bootstrap;
compiled PPO/meta gradients; and matching ablation initialization/budgets.
An independent source review found no blocking estimator or protocol bugs.

## Observed outcome and update distortion

The current-context run was culled for sustained performance below the
reference after assessments through 7,966,080 transitions. Its final logged
assessment-window return was 6562. The frozen and initial-context jobs were
cancelled by request after assessments through 3,756,160 and 3,659,008
transitions. Their cancellation origin is not established by queue metadata;
they were not restarted. No full-budget ranking is valid for those arms.

At the common 3M point:

| Arm | Mean assessment return | Median | Episodes below 1000 |
|---|---:|---:|---:|
| Current-context meta | 4492 | 4760 | 2 of 48 |
| Frozen explorer | 4387 | 4393 | 0 of 48 |
| Initial-context meta | 4520 | 4527 | 0 of 48 |
| Existing SepClip reference | 5934 | — | — |

The current-context arm had stronger typical episodes but a worse lower
tail in this window. There is no demonstrated reliable gain from current
learner-weight information. The explorers did adapt: by the last current
context update, expected latent power was 81.1% of initialization for the
actor and 83.4% for the critic. Distribution change alone does not establish
useful learning credit.

About 82% of outer gradients exceeded the 0.5 clipping budget. Job 19373
audits this mathematically using 65,536-point Gaussian quadrature, without
training. At the initial Gaussian head, feedback independent of the latent
must have zero expected score gradient. For constant positive advantage
0.0486, every sample clips, and the expected clipped ascent coefficient
for each log-scale row is -0.005154 instead of zero. Negative constant
feedback reverses the artifact. This establishes a clipping-induced credit
distortion before Adam; it does not prove that clipping alone caused the
benchmark deficit.

Artifacts: `benchmarks/sepclip_learning_aware_v4/scores.txt`,
`metrics_summary.json`, and `clipping_audit.json`.
