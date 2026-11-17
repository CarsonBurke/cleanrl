# ENN on the SepClip control

Test whether learned DCT nonlinearities improve HalfCheetah returns under the
existing SepClip PPO learning rule. Source: Martinez-Gost et al.,
[Efficient Neural Networks with Discrete Cosine Transform Activations](https://arxiv.org/html/2511.03531v1).
The paper evaluates supervised classification and image regression, not RL.

## Author implementation for reference

The author's public repository is [marcmartinezgost/enn](https://github.com/marcmartinezgost/enn),
cloned unmodified at `.references/enn`, commit
`2adbc06a56ae179cad60b2eb20385f7f32f0f670` (2024-09-20).
The reference directory is locally gitignored. The repository cites the
foundational 2024 ENN paper; a separate implementation of the 2025 extension
was not found. The earlier search missed this available author repository.

`helloenn.ipynb` contains the PyTorch model. Its implemented odd-frequency basis
and `2*scaled-1` phase agree with our implementation. Unlike our single-mode
initialization, it initializes all six coefficients to approximate a straight
line. It uses ordinary learnable affine weights and includes a DCT activation
at the output layer. The shown tutorial training uses SGD at 0.001.

`ENNwithLMS.ipynb` provides NumPy forward and explicit backward implementations.
Its input-weight update divides by a running per-neuron power estimate of the
activation-derivative-weighted input, a relevant conditioning difference from
our PPO/Adam setup. These are static code observations; no upstream notebook
was executed or imported, and the RL variants were not changed by this clone.

## Implementation

`cleanrl/ppo_continuous_action_sepclip_enn_dct_v1.py` replaces each complete
SiTU-GLU branch with an affine projection, ENN activation and down projection.
Each projected neuron has its own six learned coefficients and phase bias.
Substituting the paper's Eq. 2 into Eq. 4 gives:

```text
z = W x + b
activation(z)[m] = sum(q=1..6) F[m,q] cos((pi/2)(2q-1)(z[m]+1-1/512))
```

The first coefficient starts at -1 and the other five at zero, giving a smooth
lowest-frequency response without blocking input-weight gradients. Every
coefficient can learn from the first step. The paper specifies no initializer.
Coefficients and biases are not retracted with the weight matrices.

For HalfCheetah's 17 inputs, hidden widths are 48 and 61. Both branches together
have 12,459 parameters per network versus the control's 12,470. The residual
stream remains width 64, with the same normalization, skip and readout scaling.
The host mirror evaluates affine operations with `make_host_mirror` and the DCT
with permanent FP32 NumPy buffers. Rollout collection, Beta sampling, transfer,
GAE, truncation bootstrap and the compiled PPO objective follow the control.
Only the new version is changed; shared modules and frozen trainers are untouched.

This compares branch architectures: removing the gated product, changing hidden
widths and adding phase biases are part of the ENN replacement. It does not isolate
activation adaptivity alone. Unit matrix retraction is retained, fixing input
projection scale unlike the paper's freely learned weights. Coefficients use the
control's Adam learning rate, rather than the image experiment's 10x multiplier.
The Beta parameter mapping and scalar value head remain as in the control.

## Runs and checks

Both arms use HalfCheetah-v4, seed 1, 8M requested transitions, 16 environments,
two environment threads, compilation, Adam LR 0.0024, ten full-batch epochs,
symmetric ratio clipping at 0.2, separate gradient budgets of 0.5, no advantage
normalization and no value clipping. Episode staggering counts toward the budget;
as in the control, complete rollouts leave the actual total just below 8M.

| Job | Purpose | Maximum concurrent jobs |
|---|---|---|
| 18472 | CUDA contract tests | 1 |
| 18473 | Fresh SepClip control | 6 |
| 18474 | ENN replacement | 1 |

Both training jobs depend on 18472 succeeding. The control uses the measured
standard-trainer limit of six; the novel architecture is initially run alone
because its aggregate throughput has not been characterized. Every job runs
through `mlq`, with a 15-minute test limit or 30-minute training limit. Explicit
environment: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; training additionally sets
`CLEANRL_ENV_SPIN=5000`.

`scripts/run_sepclip_enn_dct_v1.sh` starts the required autocull supervisor in the
same foreground process group, watches only this experiment prefix, and cleans
it up when the trainer exits. Its reference is the previously matched
`sepclip_control_head_619441fc`; the fresh control is explicitly protected.
The ENN arm saves a final checkpoint with weights, observation statistics,
configuration and source. Both arms write the usual TensorBoard metrics to `runs/`.
Each successful launcher also records a score report under
`benchmarks/sepclip_enn_dct_v1/`.

Job 18472 passed all five CUDA contract tests in 14.57 seconds. Contracts cover
the literal paper equation, input/coefficient derivatives,
per-neuron independence, nonzero coefficient gradients at initialization,
parameter matching and matrix retraction, host refresh/buffer reuse, host versus
CUDA likelihoods, and full-graph compiled PPO gradients. Two independent static
reviews found no blocking design or implementation defect. Both training jobs
completed their full budgets successfully.

## Results and interpretation

| Arm | @1M | @2M | @4M | @6M | Last 20 episodes |
|---|---|---|---|---|---|
| Fresh control (18473) | 2457 | 4626 | 6773 | 8309 | 8923 |
| ENN (18474) | 760 | 1251 | 2790 | 2810 | 3875 |

The control reproduces the historical reference. ENN is 57% lower at the end
and is behind throughout. Neither run was stopped early or failed numerically.
The autocull process launched, but its log reports that it could not reach the
daemon socket inside the job. It therefore did not provide the intended culling.
That supervision failure does not explain the score gap: both arms reached
7,995,008 transitions.

The following metrics average logged scalars over the trailing 250k transitions
at each checkpoint; they are not individual noisy minibatches. The extracted
values are in `benchmarks/sepclip_enn_dct_v1/diagnostics.json`.

| Metric | Control @1M | ENN @1M | Control @2M | ENN @2M |
|---|---|---|---|---|
| Approximate policy KL | 0.0236 | 0.2180 | 0.0192 | 0.1923 |
| Ratio clip fraction | 0.179 | 0.512 | 0.142 | 0.444 |
| Actor gradient norm before clipping | 0.0296 | 0.2306 | 0.0292 | 0.2026 |

Observed: under the same parameter-space learning rate, ENN produced much larger
policy changes and spent more samples outside the PPO ratio interval. Its second
actor stage quickly learned substantial high-frequency coefficients: at 1M the
mean coefficient energy for odd index 11 was 0.096, against 0.807 for index 1.
The mean activation derivative bound rose from its initialized 1.571 to 11.918.
This bound is not the actual observed derivative. Approximately 34-36% of actor
preactivations were outside [-1,1] around 1M, and 36-38% near the end.

Interpretation: excessive policy sensitivity is a leading explanation. Learned
high frequencies make projection changes more consequential, and matrix
retraction prevents the input-weight magnitude from shrinking to adjust the
bandwidth. Periodic folding across the observed input range is another plausible
contributor. Neither mechanism has been causally isolated. The critic's high
explained variance (about 0.97-0.98) is not proof that its advantages were good;
nor can its normalized value loss be compared as a common-target fit error,
because the two policies generated different data and reward statistics.

This is a valid negative result for a parameter-matched ENN replacement under
the control's existing geometry and optimizer. It is not a broad verdict on
ENN/DCT. Fixing each projection row norm to one was an initial design concern:
the paper learns those norms, which set the activation's spectral scale. The
subsequent free-bandwidth experiment did not resolve the failure.
The branch architecture, residual normalization and coefficient optimizer also
differ from the paper's supervised setup. In particular, its image experiment
uses a 10x activation learning rate. The present evidence does not show that
raising that rate would help; the coefficients already learned strong high modes.

The v2 experiment below tested that missing bandwidth freedom while keeping the
coefficient LR unchanged. A one-seed failure cannot resolve ENN's general potential.

## Activation details from the complete source comparison

Both author notebooks' complete code, our v3/v4 trainers and the SepClip control
were inspected, including the control's imported SiTU-GLU implementation.
The scalar basis agrees with the author code: there is no missing DCT amplitude
normalization or factor of two in the phase. V3 also matches its six initial
coefficients. Agreement on this formula does not ensure the same operating range
or update conditioning.

For every coefficient vector, the implemented activation obeys:

```text
f(z + 4) = f(z)
f(1/512 + t) = -f(1/512 - t)
f(1 + 1/512 + t) = f(1 + 1/512 - t)
f'(-1 + 1/512) = f'(1 + 1/512) = 0
```

These follow from using only frequencies 1, 3, 5, 7, 9 and 11. The initializer is
approximately linear on the central interval; beyond its ends,
the response reflects and repeats. Learning coefficients cannot remove those
symmetries. Affine biases move their locations relative to the input, and several
different projections can resolve ambiguities, so a scalar fold is not proof of
whole-network information loss. The odd-only basis also omits an independent DC
term and even functions around its center; changing a phase bias changes this
local restriction in input coordinates.

The reference's NumPy model uses row norm 0.5, zero hidden biases and two input
coordinates in [-1,1], keeping initial hidden preactivations within about
[-0.707,0.707]. The PyTorch tutorial uses the same weights but leaves the hidden
Linear bias randomly initialized, so that whole-preactivation bound does not
apply there. Our startup row norms are one. The second-stage input has norm eight
in 64 dimensions, restoring coordinate RMS to one, rather than fitting the DCT's
central interval. Initial folding and later learned curvature therefore need
measurement on visited inputs; matching coefficients alone does not match this
activation's behavior.

Differentiation multiplies a mode's contribution by its frequency, and twice
differentiation by its squared frequency. The highest mode therefore has 11x
the slope weighting and 121x the curvature weighting of the fundamental at equal
coefficient amplitude. A bounded activation can still be highly sensitive to
moving preactivations. In contrast, the direct derivative with respect to each
coefficient is just its cosine basis value, with no frequency multiplier. The
coefficient optimizer can therefore create a much stiffer input map without
seeing equivalently large direct coefficient gradients. Following sphere
normalization removes common output
amplitude, not changes in feature direction. The weight and actual-update audits
below measure that sensitivity; folding as a cause of poor returns remains a
separate hypothesis.

The control computes `down((4*tanh(g/4)*sigmoid(g))*(25*tanh(u/25)))` with separate
gate and up projections. We replaced that complete product with one affine
projection, DCT activation and down projection. Near zero, the control's leading
term is `0.5*g*u`, whereas the author-initialized DCT branch starts approximately
affine inside its central interval. Thus a cleaner activation comparison would
preserve the gate/up scaffold and change its scalar nonlinearity. The existing
results cannot distinguish that architectural difference from the DCT's range
and derivative behavior.

## Weight audit: where the KL sensitivity comes from

CUDA audit job 18551 (maximum concurrency one) inspected the saved final ENN
weights and an older saved SiTU control that scored 8454. The fresh matched
8923 control did not save weights. Results are in
`benchmarks/sepclip_enn_dct_v1/weight_audit_v1.json`; the audit script is
`scripts/audit_sepclip_enn_weights_v1.py`. Attempt one reached a compiler
specialization limit; a joint parameter/input Jacobian pass resolved it, and
attempt two completed successfully. An independent review checked the formulas
and interpretation.

The audit collected 32,768 new final-policy transitions using frozen saved
per-environment observation statistics and retained the last 16,384 states.
Activation summaries use 1024 sampled states; Jacobians use 64. Synthetic
perturbation KL uses 1024 states and eight random directions per condition.
Both models are evaluated on the same normalized observation vectors within
each population, with a second population from the historical control's saved
training batch. These are not matched physical states under a common normalizer.

The second actor activation has learned the following RMS values on new ENN
states:

| Quantity | Fundamental mode | Highest odd mode (11) |
|---|---|---|
| Coefficient | 0.936 | 0.312 |
| Contribution to activation derivative | 1.020 | 3.813 |
| Contribution to activation curvature | 1.665 | 65.675 |

The highest coefficient is only a third as large, but differentiation multiplies
it by 11 relative to the fundamental; curvature multiplies by 121. Total actual
derivative RMS is 4.640 and curvature RMS is 73.226. These are measurements on
visited inputs, rather than coefficient-based worst-case bounds.

The chain-rule intervention keeps all policy outputs and all direct coefficient
derivatives unchanged, but suppresses the high-frequency input derivatives of
the second activation. This reduces the local parameter Fisher trace after
the real matrix retraction from 72,305 to 7,049, a 90.25% net decrease. The older
SiTU model's trace is 8,670. On historical-control observations the corresponding
ENN decrease is 126,393 to 12,717. This is a sensitivity-path decomposition,
not an alternate forward policy or an additive attribution of Fisher energy.

About 94% of the ENN parameter Fisher trace lies in the first input projection,
second input projection and first down projection. Direct DCT coefficient
parameter derivatives account for about 2.5%. Thus the coefficients create
stiff features, and most sensitivity appears when the surrounding matrices move.

Actual finite perturbations corroborate this: random per-coordinate RMS changes
of 0.0024, followed by the same matrix retraction as training, give mean exact
KL 0.1684 for ENN versus 0.02128 for SiTU on the common ENN observation sample.
At 0.00024 the values are 0.002006 and 0.0002038. Equal-total-L2 perturbations
show the same order of gap. Distribution KL is evaluated in float64 after an
FP32 network forward; zero-change/retraction floors are around 1e-11.
These perturbations are synthetic: 0.0024 is the initial LR, not the much
smaller final annealed LR or a measured Adam step.

Other candidate amplifiers lack evidence at this checkpoint. The ENN's actor
second-branch raw norm has median 7.76 versus 4.65 for SiTU, so its sphere
normalization is not amplifying via a smaller denominator. Its residual sum
norm never falls below 1.09 in the 1024-state sample. Output gain RMS is lower
(2.39 versus 2.81), and mean Beta logit-metric diagonals are comparable
(0.060 versus 0.063). Maximum sampled host/CUDA logit disagreement is 3.6e-5.

The supported mechanism is strong local sensitivity through the second actor
stage's high-frequency input derivatives: trunk changes shift cosine phases,
which sharply change features and the policy. This makes the observed large
training KL plausible under the same optimizer settings. Final weights do not
reconstruct early Adam directions or prove how much of the return deficit this
caused. They also do not prove that fixing row norms caused the high modes to
develop, or that releasing those norms will solve the conditioning problem.

## Follow-up: free bandwidth v2

`cleanrl/ppo_continuous_action_sepclip_enn_free_bandwidth_v2.py` removes repeated
input-row normalization, allowing the existing projection weights to learn
their magnitudes freely. It retains v1's startup normalization, including the
compiled implementation, so different initial bandwidth is not an intended
change. Down columns, readout rows, DCT coefficients, network widths and all
PPO/Adam settings remain as in v1. New diagnostics record input-row norm ranges.
This still tests the whole-branch ENN adaptation; it is not a scalar-only
replacement inside the original SiTU-GLU product.

Job 18533 queues the five existing CUDA contracts plus three new contracts for
compiled startup parity, preservation of learned bandwidth, and radial learning
with host parity. Job 18534 queues HalfCheetah-v4, 8M steps, seed 1, dependent on
18533 succeeding. Both declare maximum concurrency one. Validation job 18533
passed all eight CUDA tests in 15.04 seconds. Training 18534 completed the full
7,995,008 transitions successfully: last-20 return 3939 versus v1's 3875 and
the control's 8923. Returns at 1M/2M/4M/6M were 749/1568/2083/3134. This does
not show a substantial benefit from releasing the constraint on this seed.
The final actor input-row norms averaged 1.005 in stage one and 1.091 in stage
two (second-stage range 0.915-1.333). Stage-two highest-mode coefficient energy
was 0.114 and its slope bound was 11.46, so substantial high-frequency sensitivity
remained. Static review and syntax checks passed. The launcher explicitly inherits `XDG_RUNTIME_DIR` and
preflights daemon access to address v1's autocull socket failure.

## Follow-up: author initialization v3

`cleanrl/ppo_continuous_action_sepclip_enn_author_init_v3.py` changes only v2's
DCT initialization to the author's approximately linear six-coefficient
initializer. Literal coefficients and factor `2/N` match `helloenn.ipynb` at
upstream commit `2adbc06`. Input bandwidth remains freely learned; architecture,
PPO, Adam and coefficient LR 0.0024 remain unchanged. This tests the initializer,
not the upstream output activation, SGD tutorial or power-normalized LMS rule.
V2 is the comparator for isolating initialization; v1 and the SiTU control
remain additional references.

CUDA validation is queued as 18593, checking upstream coefficients/phase,
approximate linearity on an interior interval, v2 weight/RNG isolation, compiled
PPO gradients, retained bandwidth and host parity. Training job 18594 depends on
18593 succeeding: HalfCheetah-v4, 8M steps, seed 1, 16 envs, two env threads,
compiled execution. Both declare maximum concurrency one. Static review and
syntax checks passed. Job 18593 passed all three CUDA tests in 19.24 seconds.
Training 18594 was followed at priority one and cancelled gracefully by the
configured performance culler at 5,642,000 recorded transitions. The rule found
two consecutive reference-progress deficits at 3M and 4M. This was a performance
decision, not a numerical or infrastructure failure; no 8M result exists for v3.

| Arm | @1M | @2M | @4M | @5.5M |
|---|---|---|---|---|
| SiTU control | 2457 | 4626 | 6773 | 7800 |
| Original ENN v1 | 760 | 1251 | 2790 | 3148 |
| Free-bandwidth v2 | 749 | 1568 | 2083 | 3134 |
| Author-initialized v3 | 612 | 1182 | 2053 | 2666 |

The author initializer showed no benefit at these matched checkpoints. At 2M,
averaging logged diagnostics over the preceding 250k transitions, approximate
KL was 0.302 for v3 versus 0.179 for v2. Highest-mode coefficient energy in the
second actor stage had reached 0.134 versus 0.131, with slope bounds 13.31 and
12.95. The initialization therefore did not prevent high-mode growth or resolve
the early policy-update sensitivity in this setup. These observations do not
test the author's LMS conditioning, output activation or complete supervised
architecture. Full-length future performance is unknown because v3 was culled.
Scores and averaged diagnostics are recorded in
`benchmarks/sepclip_enn_author_init_v3/scores.txt` and `matched_diagnostics.json`.

The launcher saves pre/post-update weights, Adam state, shuffle RNG and the used
batch near 1M, 2M and 4M steps, plus the final checkpoint. This allows future
analysis to replay actual updates. TensorBoard and autocull follow the existing
protocol, scoped to the v3 prefix and referencing the fresh SiTU control.
All three early update snapshots were saved at 1,015,424, 2,014,848 and
4,013,696 transitions; cancellation occurred before a final checkpoint was saved.

## Actual update replay: scale and phase motion

CUDA job 18642 (maximum concurrency one) replayed each saved ten-step PPO update
from its pre-update weights, Adam state and shuffle RNG. All three post-update
models and all three Adam states matched the saved endpoints exactly: maximum
absolute error zero. Old-policy log-probability reconstruction differed by at
most 1.9e-6; old values matched exactly. The numerical and indexing checks passed.
The analysis code is `scripts/audit_sepclip_enn_updates_v1.py`; full measurements
are in `benchmarks/sepclip_enn_author_init_v3/update_audit_v1.json`.

On the same saved batches, a quarter-rate optimizer replay gave the following
actor results after ten steps:

| Checkpoint | Recorded-update KL | Quarter-rate KL | Change in clipped surrogate gain |
|---|---|---|---|
| 1.02M | 0.3297 | 0.1136 | +26.0% |
| 2.01M | 0.3229 | 0.1044 | +23.1% |
| 4.01M | 0.1647 | 0.0497 | +1.5% |

This is evidence of poor update scaling on these batches. It is not objective
divergence: every recorded step improved the clipped surrogate and every raw
gradient paired with its retracted displacement was a descent direction. The
same full endpoint displacement scaled to one half, with output retraction,
also improved the surrogate at all three checkpoints while reducing KL by about
73%. That ray intervention is distinct from a lower-LR optimizer trajectory.

Actual within-update activation changes localize the mechanism. In the first
step of the 1.02M update, the second actor stage changed by RMS 0.0757 through
preactivation/phase movement, versus 0.00129 through direct coefficient changes.
The highest-mode phase moved by RMS 0.255 radians in that one step. Changes
propagated from the first stage contributed preactivation RMS 0.01036; the
second projection's own update contributed 0.00672. The upstream term includes
the projection/feature interaction, so the two RMS magnitudes are not additive.
Moving existing sharp features, rather than changing their coefficients within
this update, is the main effect. Freezing actor coefficients still left KL
0.310 versus the recorded 0.330 at 1.02M; it retained their already-learned shape.

At 2.01M, recorded importance-weight ESS was 31% of batch size; quarter-rate
replay raised it to 74%. Sign-aware active clipping fell from 45% to 35%.
Output-weight retraction preserved 97-99.5% of the gradient/displacement pairing
across the inspected updates and never reversed its sign. This does not support
a retraction-induced ascent explanation for these particular updates.

The supported diagnosis is an inefficient PPO/Adam trajectory through sharp
learned DCT features. Initializer changes and free input norms did not repair
that step-scale mismatch. A clean next benchmark would reduce only actor LR to
one quarter, preserving critic learning, to test whether the fixed-batch benefit
translates to on-policy returns. Derivative/power or policy-Fisher conditioning
is a separate algorithmic hypothesis and should be compared with that control;
it needs to handle upstream feature motion as well as the second input matrix.

The LR replay scales both networks, but actor/critic parameters and clipping are
separate and advantages remain fixed, so its actor trajectory is the same as
actor-only scaling on these batches. Freeze replays also reallocate the available
gradient-clipping budget. Block-alone and leave-one-out effects are nonadditive.
No replay result establishes a counterfactual benchmark score or held-out
generalization, and three selected updates do not characterize every update.

![Recorded and counterfactual optimizer trajectories on saved batches](../benchmarks/sepclip_enn_author_init_v3/update_audit_v1.png)

## Independent implementation and KL checks

CUDA audit 18656 (maximum concurrency one) checked the production host mirror,
fused Beta sampler, uploaded buffers and learner on all three saved v3 batches,
both before and after their updates. Mean host-to-learner distribution KL was
2.3e-11 to 3.1e-11; maximum absolute logit disagreement was below 8.6e-5.
Reconstructed old learner log-probabilities matched the saved values exactly.
Observation/native-action staging and physical rescaling had maximum error zero,
including checks after subsequent calls overwrote the source buffers. This
provides no evidence that host policy disagreement or buffer ownership explains
the observed training KL. Results:
`benchmarks/sepclip_enn_author_init_v3/enn_impl_policy_agreement_v1.json`.

CUDA audit 18657 (maximum concurrency one) separated exact distribution KL from
the sampled estimator. At 2.01M, exact endpoint KL had mean 0.32294 and median
0.18675, with 70.3% of states above 0.1; the top 1% contributed only 9.6% of the
mean. Per-environment means ranged from 0.283 to 0.354, and all six action
dimensions contributed. Sampled KL was 0.32903. Thus this checkpoint exhibits
broad policy movement, rather than a few outliers or an estimator artifact.

An action-mean-only distribution probe retained KL 0.31385; a concentration-only
probe gave 0.02190. Physical action means moved by RMS 0.100 on [-1,1], while
average concentration changed from 9.260 to 9.313. These coordinate probes are
nonadditive and need not correspond to realizable network updates. They suggest
that movement of action means dominates this update, rather than a global
concentration collapse. At 4.01M, v3 endpoint KL was 0.16471 versus 0.01550 in the
older saved SiTU control; the fresh control did not save that checkpoint.

Across the same 329 logged updates from 250k to 5.636M, median approximate KL was
0.01777 for the fresh control, 0.1160 for v1, 0.1404 for v2 and 0.1925 for v3.
The fractions above 0.1 were 0.3%, 57%, 76% and 95%, respectively. The control
also had one larger isolated peak (1.717). The ENN issue is therefore persistent
excessive movement, not simply the largest observed spike. Full tail/history
measurements are in `benchmarks/sepclip_enn_author_init_v3/kl_tail_audit_v2.json`.

## Actor-rate control v4

`cleanrl/ppo_continuous_action_sepclip_enn_actor_quarter_v4.py` preserves the v3
architecture and activation initializer, reducing only actor Adam LR from
0.0024 to 0.0006 before the common annealing schedule. Critic LR stays at 0.0024.
CUDA contract job 18658 passed all three tests in 5.09 seconds: initialization
parity, parameter-group coverage and scheduling, exact fused-Adam parity at
scale one, and exact critic parameter/moment parity under actor-only scaling.
Training job 18660 completed HalfCheetah-v4, 8M requested steps, seed one, 16 envs and
two env threads, with compilation and saved early updates. Both jobs declare
maximum concurrency one. The launcher runs the required scoped autoculler against
the fresh control and preflights daemon access. This is a step-scale control;
even a successful result would not isolate folding or the GLU replacement.

| Arm | @1M | @2M | @4M | @6M | Last 20 episodes |
|---|---|---|---|---|---|
| SiTU control | 2457 | 4626 | 6773 | 8309 | 8923 |
| Author-initialized v3 | 612 | 1182 | 2053 | — | — |
| Actor-quarter v4 | 1071 | 1850 | 3034 | 3673 | 3891 |

V4 reached all 7,995,008 transitions. The LR change improves matched-step
learning over v3, but v3 was culled before 6M and has no final comparison.
V4's final return remains in the 3875–3939 range of the completed v1/v2 variants,
far below control. These variants differ in initialization or input constraints,
so their similar endpoints do not establish a common hard ceiling.

Over the 250k transitions preceding 4M, v4 approximate KL averaged 0.03082 versus
v3's 0.16808 and control's 0.01786. V4's stage-two highest-mode energy was 0.0444
versus 0.1237 for v3, and its mean slope bound was 7.17 versus 12.39. Lower actor
LR therefore reduced both coefficient growth and policy movement, but did not
recover control performance. Excessive KL is part of the failure, not a complete
explanation. This result does not isolate residual geometry, operating range or
the removed gate/up product. Scores and averaged metrics are saved in
`benchmarks/sepclip_enn_actor_quarter_v4/`.

## Measured activation range and interior curvature

CUDA diagnostic 18659 (maximum concurrency one) reconstructed the initial v3
policy's stochastic warmup and first rollout, then evaluated the saved trained
batches. Initial range summaries use that reconstructed initial-policy
population, rather than feeding later-policy states into the initial network.
Balanced subsampling rotates through all 16 environments.

| Actor stage two, gain one | Initial policy | Saved 1.02M | Saved 2.01M | Saved 4.01M |
|---|---|---|---|---|
| Preactivations outside [-1+1/512, 1+1/512] | 32.2% | 38.2% | 38.1% | 39.7% |
| Negative slope among inputs inside that interval | 0% | 42.3% | 42.3% | 41.4% |
| Input derivative RMS | 0.984 | 5.12 | 5.52 | 5.17 |
| Curvature RMS | 3.39 | 80.67 | 87.90 | 82.61 |

The mismatch starts before learning: although the initializer is approximately
linear on its central interval, roughly a third of initial inputs fall outside
it in both stages. The trained second activation is also sharp within the
interval. At 2.01M, derivative RMS was 5.45 inside versus 5.65 outside, and
curvature RMS was 86.55 versus 90.07. Keeping inputs in the central interval alone
therefore would not remove the learned interior oscillations at these weights.
Negative slope is not itself a defect; together with the measured phase-motion
sensitivity, it identifies the operating regime of this learned activation.

Fixed gains 0.5 and 0.25 reduce initial fold occupancy, but alter the forward
policy and the effective scale of parameter perturbations. They do not isolate
folding or establish a better training configuration. At initialization, gain
0.25 lowers stage-one activation effective rank from 36 to 14 and makes the
whole policy much less responsive to synthetic radial input rescaling. Thus
shrinking the range also changes feature geometry; it is not a free correction.

The first attempt saved the initial, 1M and 2M measurements, then stopped on one
4M forward-parity element differing by 2.23e-5 against an eager reference. The
retry succeeded with a compiled reference: maximum discrepancies at 1M, 2M and
4M were 2.38e-6, 1.91e-6 and 3.81e-6. Data and curve arrays are under
`benchmarks/sepclip_enn_author_init_v3/geometry_audit_v2*`.

![Learned scalar activations and their derivatives at 2.01M, with visited input densities](../benchmarks/sepclip_enn_author_init_v3/activation_curves_2014848_v1.png)

## Red-team iteration: DCT GLU residual v5

Independent reviewers challenged the inference from sharp activations to poor
returns. The sensitivity interventions describe the learned poor-run policy;
they do not establish how that policy became poor. V4 reduced KL and high-mode
growth without recovering the control's final score. Negative slopes and scalar
folding also do not by themselves establish a bad representation: the original
GLU and normalized stream have their own nonmonotonic and noninjective maps.
The earlier whole-branch replacements changed multiplicative features, widths,
biases and both networks alongside activation choice.

Another source-level nuance concerns the first warmup action. The author basis
is centered at `z=1/512`, so zero affine bias gives v3 a nonzero scalar intercept
`f(0)=-0.0018766`. Fresh per-environment observation statistics make each first
normalized coordinate smaller than 0.01 in magnitude. That intercept can
therefore dominate the first ENN feature direction before sphere normalization.
The control instead starts with quadratic angular features. Both policies can
produce order-one logits near zero input because both normalize their branch
outputs; it would be wrong to claim only ENN amplifies a tiny output. Observation
statistics persist through later resets, so this guaranteed small-input regime
applies to the very first action, not every episode. Its effect on benchmark
returns has not been measured. All recorded training batches follow 1000 warmup
vector steps with persistent normalization statistics; this startup observation
does not directly explain later KL spikes through repeatedly fresh normalizers.

V5 tests adaptive DCT capacity inside the working control branch instead:

```text
g = W_gate x; u = W_up x; t = tanh(g/4)
correction(t) = sum(q=1..6) theta[q] cos((pi/2)(2q-1)(t+1))
branch(x) = down((4*t + correction(t))*sigmoid(g)*25*tanh(u/25))
theta starts at zero
```

Only the actor receives the correction. The critic, 43-wide gate/up branches,
matrix retractions, residual normalization and original LR 0.0024 remain as in
the control. No input phase bias or gain is added. The coordinate `t` is the
existing control cap; substituting author-basis input `z=t+1/N` produces the
displayed phase and keeps it within one principal interval. Keeping the sigmoid
outside preserves the original gate's even component, which the author odd-only
basis cannot directly represent. The correction adds 516 actor parameters
rather than reducing widths to force a parameter match.

The implementation uses two shared-down passes: original SiTU output plus the
DCT correction output. The host retains the original native fused SiTU base.
At zero coefficients, this preserves the original initial policy and common
raw gradients. Added coefficient gradients can still change the actor's shared
clipping factor, so v5 logs their squared gradient-norm share. Diagnostics measure
physical scalar-gate slopes and curvature with all tanh/sigmoid chain factors.

`--no-learn-dct` freezes the coefficients at zero while using the same trainer
and host mirror. That full-budget companion checks the new execution path.
The primary comparator is this companion and the original SiTU control; v4 is
descriptive because its branch family, critic and optimizer rate differ.
Recovery of control-level performance would show compatibility, not a benefit
from added adaptability. A benefit requires an improvement over the control.
Neither outcome isolates which earlier replacement caused the deficit.

| Job | Purpose | Maximum concurrency |
|---|---|---|
| 18683 | CUDA parity, gradients, host ownership and compiled PPO contracts | 1 |
| 18684 | Frozen-zero control, HalfCheetah 8M requested steps, seed 1 | 1 |
| 18685 | Learned actor DCT correction, same budget and seed | 1 |

The jobs form a success-dependent chain and run at priority two for the current
interactive iteration. They use 16 environments, two env threads and compilation;
the launcher preflights daemon access and supervises only the v5 prefix, protecting
the frozen control. Source: `cleanrl/ppo_continuous_action_sepclip_dct_glu_residual_v5.py`.
This is a DCT adapter experiment, not a pure author-ENN replication.

CUDA job 18683 passed all six tests in 46.40 seconds. Checks include exact common
weights/RNG after production compiled startup normalization, initial native-host
parity, common/input gradients, gradients for every correction mode, learned-host
likelihood and buffer ownership, compiled PPO/Adam/retraction, and frozen-zero
update parity against the original trainer. Two independent full implementation
reviews found no blocking issue. These checks validate the comparison machinery;
the full frozen and adaptive runs supply the performance evidence.

Frozen job 18684 completed all 7,995,008 transitions with last-20 return 8923.0.
Its 7,964 episode returns and lengths, plus all 487 values of each shared loss,
KL, actor/critic gradient norm and learning-rate tag, match the original control
exactly at identical steps. The maximum error is zero for every compared tag.
`benchmarks/sepclip_dct_glu_residual_v5/frozen_trajectory_parity.json` records the
comparison. This reproduces the full trajectory through the new execution path,
including the original control's isolated KL spike.

Adaptive job 18685 also completed all 7,995,008 transitions successfully.
The table's matched-step return means use the score helper's ±50k windows;
diagnostic averages below use the preceding 250k transitions.

| Arm | @1M | @2M | @4M | @6M | Last 20 episodes |
|---|---|---|---|---|---|
| Frozen-zero v5 / original control | 2457 | 4626 | 6773 | 8309 | 8923 |
| Adaptive DCT GLU residual v5 | 2544 | 4399 | 6406 | 7881 | 8446 |
| Whole-branch actor-quarter v4 | 1071 | 1850 | 3034 | 3673 | 3891 |

The adaptive arm finishes 5.3% below the control on this seed. It recovers much
of the performance lost by the previous ENN adaptations, but is not an
improvement over the working architecture. This shows that DCT corrections can
train stably in the control's GLU setup; it does not establish noninferiority.
It does not establish
that restoring the GLU alone caused the recovery: v5 also changes the domain,
initial function, critic and activation parameterization relative to v4.

At 4M, averaging the preceding 250k transitions, KL was 0.02542 versus 0.01786
for frozen control. Scalar-gate derivative RMS was 0.676 versus 0.534 and
curvature RMS 1.57 versus 0.327, evaluated on each arm's own rollout inputs.
At the end, correction RMS was 0.242 in stage one and 0.292 in stage two;
second-stage highest-mode energy was 0.0282. The added capacity was actively
used, rather than staying near zero. These full-gate derivative metrics include
the sigmoid/cap factors and should not be directly equated with v3's raw DCT
activation derivatives.

Coefficient parameters accounted for about 2.0% of actor squared gradient norm
on average. Actor clipping was inactive for every optimizer step in the adaptive
run, so reallocation of a binding clipping budget does not explain this result.
This does not establish why the added adaptability lost performance. One seed
does not quantify across-seed uncertainty, and episode-level confidence intervals
are not training-seed confidence intervals.

Both arms saved early pre/post-update snapshots and final checkpoints. In
particular, v5's frozen checkpoint supplies weights from an exactly reproduced
8923 control, which were unavailable in the original run. Saved `args.learn_dct`
must be honored when restoring parameter gradient flags. The older replay
script hardcodes v3 and must not be used unchanged on these two-group v5
optimizer snapshots.

Full scores, matched diagnostics and the trajectory-parity report are under
`benchmarks/sepclip_dct_glu_residual_v5/`. The control remains the benchmark winner;
v5 is retained as an informative activation ablation.

![Full-budget DCT correction and frozen-control comparison](../benchmarks/sepclip_dct_glu_residual_v5/comparison.png)

## Curvature-scaled coefficient coordinates v6

V6 tests whether v5's added high-mode curvature reflects poor coefficient
learning geometry. It preserves the exact initial function, six-mode function
family, GLU, critic, learning rates, Adam epsilon and matrix retractions. The
only algorithm change is the trainable coordinate:

```text
k = [1, 3, 5, 7, 9, 11]
physical_coefficient[q] = spectral_weight[q] / k[q]^2
spectral_weight starts at zero
```

This introduces a finite-budget smoothness bias rather than a curvature bound.
The original coefficient-to-basis-curvature factor grows as k squared, so this
parameterization cancels that leading growth per equal raw-coordinate step.
Physical gate curvature also contains tanh/sigmoid chain-rule terms proportional
to k and to one; total policy curvature and Fisher sensitivity are not normalized.

Red-team review identified an important Adam qualification. At a matched physical
gradient history, with scale `s=1/k^2`, the effective physical step is:

```text
delta_theta = -lr*s*m_hat / (sqrt(v_hat) + epsilon/s)
```

Relative to direct-coordinate Adam, step suppression approaches s when gradients
dominate epsilon and s squared when epsilon dominates. For the highest mode that
can approach 1/121 or 1/14641, respectively. The existing epsilon 1e-5 is retained
intentionally; this experiment tests the coordinate change, not an exact per-mode
LR schedule. After trajectories diverge, their gradient histories also differ.

Forward computation, host refresh and activation diagnostics use the effective
physical coefficients. Freezing, optimizer registration, retraction exclusions
and raw gradient norms use the leaf `spectral_weights` parameter. An additional
metric recovers physical coefficient-gradient norm by dividing raw gradients by
s. Raw-coordinate gradient shares are not directly comparable with v5's physical
shares. Actor clipping is logged even though it was inactive throughout v5.

CUDA contract job 18686 precedes training job 18687; both declare maximum
concurrency one and priority two for this interactive experiment. Training uses
HalfCheetah-v4, 8M requested steps, seed 1, 16 envs, two threads and compilation.
The scoped supervisor references the winning original control. Checks cover
compiled initialization parity, physical gradients and Adam steps in both
epsilon regimes, learned-coefficient host refresh and staging, compiled PPO,
matrix retraction and frozen flags. No v5 checkpoint is loaded for training.

Prediction: lower high-mode physical energy and gate curvature, with less excess
KL than v5, and improved matched-step returns. Reduced curvature without better
returns would weaken the claim that v5's extra curvature explains its score loss.
An improvement would support this optimization choice on one seed, not establish
curvature as the sole causal mediator.

Job 18686 passed all three CUDA contracts in 34.30 seconds. A manual invocation
of the standard performance culler cancelled training 18687 gracefully at 5,562,000 recorded
transitions after two consecutive reference-progress deficits at 3M and 4M.
It did not fail numerically. The 1M, 2M and 4M snapshots were saved; no final
8M checkpoint or final-budget score exists.
The decision was copied from `runs/.autocull.jsonl` into this experiment's
`culling_decisions.json`; the launcher's background supervisor log contains its
earlier startup check.

| Arm | @1M | @2M | @4M | @5.5M |
|---|---|---|---|---|
| Original control / frozen v5 | 2457 | 4626 | 6773 | 7800 |
| Adaptive v5 | 2544 | 4399 | 6406 | 7603 |
| Curvature-scaled v6 | 2409 | 3838 | 4922 | 5240 |

Returns use ±50k windows. At 4M, preceding-250k mean KL was 0.01510 for v6,
versus 0.02542 for v5 and 0.01786 for control. Observed second-stage gate
curvature was 0.328 versus 1.570 for v5. Actor clipping remained inactive at
every recorded optimizer step. Thus this intervention lowered curvature and
policy movement but made the observed learning trajectory worse.

CUDA audit 18690 (maximum concurrency one) succeeded after training stopped.
It evaluated saved physical coefficients on the same 1025-point raw-g grid,
with normalized N(0,1) quadrature weights, bypassing surrounding matrices.
At the matched 4.01M snapshots, second-stage gate-curvature RMS was 1.84095 for
v5 versus 0.36658 for v6, an 80.1% decrease. Stage-one values were 0.93384 versus
0.36348. The reduction therefore reflects the learned scalar shapes rather than
only different visited-input distributions. It is not a full-policy Jacobian or
Fisher comparison, and does not establish a causal effect on returns.

V6's second-stage highest-mode physical energy at that snapshot was 3.81e-8,
versus 0.0323 for v5. The coordinate change heavily suppressed learning those
modes; it did not merely hold their curvature fixed while preserving identical
adaptation. Adam epsilon and the reduced high-mode learning timescale remain
part of the tested intervention. Reduced curvature without improved returns
contradicts the prediction that this conditioning change would repair v5.
It weakens the earlier account of curvature as the main explanation for the
score gap; it does not show that curvature is irrelevant or necessarily helpful.
The full-length counterfactual for v6 is unknown because the run was culled.

Audit data, matched diagnostics and scores are in
`benchmarks/sepclip_dct_curvature_scaled_v6/`. The scalar-shape audit script is
`scripts/audit_sepclip_dct_curvature_scaled_v6.py`. The run is retained as a
negative ablation; neither v5 nor v6 supersedes the original control.

![Curvature-scaled v6: reduced curvature without improved learning](../benchmarks/sepclip_dct_curvature_scaled_v6/comparison.png)

## What to look for

Compare matched-step returns at 1M, 2M, 4M and 6M, then the last 20 completed
episodes. One seed on one task cannot establish a general improvement. The
historical matched control's last-20 return is 8923; the fresh control checks
whether that trajectory reproduces in the current environment.

The odd basis has period four in preactivation space. Aliasing outside its
principal interval is a plausible failure mechanism, not a measured cause.
Each log interval samples up to roughly 256 rollout observations, records the
fraction with |z| > 1, and logs per-frequency coefficient energies and the mean
per-neuron derivative bound `sum(abs(Fq) * (pi/2)(2q-1))`. Bounded cosine values
do not imply uniformly small learned derivatives. Interpret any high-frequency
growth alongside policy KL, entropy, actor/critic gradient norms and value error.

To inspect state and compare scores:

```sh
mlq show 18472
mlq show 18473
mlq show 18474
.venv/bin/python scripts/score_runs.py sepclip_enn_dct_v1 \
  --env HalfCheetah-v4 --last 20 --at 1M,2M,4M,6M
```
