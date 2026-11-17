# Own-weight inputs on the SepClip control

Test whether giving the actor and critic differentiable access to their own
parameter values improves learning. Each network reads only itself. The two
arms have identical initialization and forward equations; they differ only
in whether gradients follow the observed-parameter input edge.

The base is `cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py` with
the matched settings: no advantage normalization, no value clipping, symmetric
policy clipping at 0.2, Adam LR 0.0024, ten full-batch epochs, and separate
actor/critic gradient clipping at 0.5. The SiTU-GLU branches, width 64 spherical
residual stream, matrix retraction, learned output gains and Beta head remain.

## Intervention

The versioned trainer is
`cleanrl/weight_aware/ppo_continuous_action_sepclip_weight_inputs_v1.py`.
For each actor/critic forward:

```text
theta = concatenate(all own parameters, including the reader's parameters)
code = LayerNorm(fixed_signed_projection(theta))
delta_first, delta_second = Linear(code).reshape(2, 64)
h = normalize(first(state) * (1 + delta_first))
b = normalize(second(8 * h) * (1 + delta_second))
output = readout_gain * head(8 * normalize(h + b))
```

The projection has 64 rows of independent fixed signs scaled by
`1 / sqrt(parameter_count)`. It compresses weight values; it does not preserve
the entire weight vector. LayerNorm has no learned affine parameters. The
reader is a bias-free 64-to-128 linear map, initialized orthogonally with gain
0.01. It is outside the control's matrix retraction. Reader/projection setup
preserves the control's random stream and all common initial parameters.

`attached` differentiates through `theta`. `detached` uses `theta.detach()`
only at that input edge: the reader still learns through its ordinary
connections. The detached update is a semigradient of the self-conditioned
policy. Both arms rebuild the code on every forward, including each PPO
minibatch; neither freezes context for an optimizer epoch or rollout update.

The host mirror computes current branch gains on CUDA during refresh and
uses permanent FP32 host buffers during collection. No parameters change
during collection. Uploaded-rollout old log-probabilities and values therefore
use the same weight context as the sampling policy. Collection, normalization,
sampling, transfer, truncation bootstrap and GAE follow the control.

At a fixed checkpoint, channel gains can be absorbed into the branch output
matrices. Gains would support a parameterization or optimization advantage;
they would not establish increased fixed-checkpoint expressivity, calibrated
uncertainty, or learned self-assessment. This pair isolates the input gradient
path. A learned constant-gain control would be needed to isolate the benefit
of reading weights from the added modulation capacity.

## Evaluation

Both arms use HalfCheetah-v4, seed 1 and 8M requested transitions, with 16
environments and two environment threads. Full rollouts end at 7,995,008
transitions, including stochastic phase warmup. They log to the shared `runs/`
directory and save final weights, observation normalization, configuration
and source. Reader gradient norms and modulation RMS are logged separately.

The completed matched reference `sepclip_enn_dct_v1_control` (job 18473)
reproduces `sepclip_control_head_619441fc` (job 16257). Trailing-20 returns:

| Step | Control |
|---|---:|
| 1M | 2456.9 |
| 2M | 4626.0 |
| 4M | 6773.4 |
| 6M | 8309.4 |
| 7,995,008 | 8923.0 |

Submit CUDA contract tests through `mlq` before the two full-budget runs.
Use priority 100, as authorized, and maximum concurrency 1 until the novel
reader's aggregate throughput is characterized. The launcher's required
autocull process watches only `sepclip_weight_inputs_v1`, compares with the
matched reference, and stays in the job's foreground process group.

Use the existing TensorBoard control, as requested. The working tree contains
pre-existing shared environment, normalization and host-kernel changes; no
claim is made that replaying the historical trainer on this stack would be
bit-identical. The fresh control job was cancelled before it started.

| Job | Purpose | Priority | Maximum concurrent jobs |
|---|---|---:|---:|
| 19282 | CUDA contract tests | 100 | 1 |
| 19283 | Attached, 8M steps | 100 | 1 |
| 19288 | Detached, 8M steps | 100 | 1 |

Both ablations depended on the contract tests succeeding.

CUDA contracts passed: 8 tests in 32.59 seconds (job 19282). They check common
control initialization, identical attached/detached forward values, inclusion
of the reader's own parameters, the total-gradient decomposition and finite
differences for both networks, host/CUDA likelihood agreement and permanent
rollout buffers, and compiled PPO backward/Adam/retraction in both modes.

Jobs explicitly set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and
`CLEANRL_ENV_SPIN=5000`. The detached/control submissions also carry
`XDG_RUNTIME_DIR=/run/user/1000` so the in-job supervisor can reach `mlqd`.
Earlier queued IDs 19284/19285 were cancelled before starting and
replaced with 19288/19289. The replacement control 19289 was subsequently
cancelled before starting at the user's request. The attached supervisor initially lacked the
runtime directory; a working external autocull supervisor was started while
that run remained active. The launcher now checks daemon access before
starting any training.

Both trainers reached 7,995,008 transitions and saved final checkpoints.
Detached job 19288 succeeded. Attached job 19283 is marked failed (exit 127):
the launcher was edited while its shell was executing, which caused a
`--total-timesteps: command not found` error after the trainer had completed
and saved its checkpoint. This is a wrapper failure, not a successful queue
outcome; the final-step TensorBoard records and checkpoint support the
completed-training statement. Do not rerun training to repair bookkeeping.

## Results

Returns use `score_runs.py`'s matched-step windows and the final 20 episodes.
These are single-seed observations; episode-level intervals do not measure
uncertainty across training seeds.

| Arm | 1M | 2M | 4M | 6M | Final 20 |
|---|---:|---:|---:|---:|---:|
| Existing control | 2457 | 4626 | 6773 | 8309 | 8923 |
| Attached | 2948 | 4708 | 6166 | 7372 | 8131 |
| Detached | 2898 | 4656 | 6175 | 6823 | 7103 |

Both arms learn faster early and fall behind after 2M. Attached ends 8.9%
below the existing control; detached ends 20.4% below it and 12.6% below
attached. This implementation provides no benchmark improvement.

Final 20 PPO-iteration means:

| Metric | Control | Attached | Detached |
|---|---:|---:|---:|
| Actor gradient norm before clipping | 0.04803 | 0.05725 | 0.05830 |
| Critic gradient norm before clipping | 0.00583 | 0.01010 | 0.00712 |
| Approximate KL | 0.00408 | 0.00451 | 0.00478 |
| Clip fraction | 0.02074 | 0.02377 | 0.02658 |
| Policy differential entropy | -4.3646 | -3.9612 | -4.4729 |
| Critic explained variance | 0.94431 | 0.94591 | 0.93456 |
| Value loss | 0.00245 | 0.00333 | 0.00394 |
| Actor modulation RMS | — | 0.53783 | 1.35579 |
| Critic modulation RMS | — | 1.53692 | 1.60410 |

These metrics show different learning dynamics. Modulation RMS alone does
not measure its functional importance: common positive scaling disappears
under branch normalization. Reader gradient norms also combine ordinary
reader gradients and the extra self-input path. The checkpoint audit below
measures the latter at identical weights and observations, rather than
comparing gradients from two different trained models.

## Checkpoint mechanism audit

Job 19294 succeeded, priority 100, maximum concurrency 1. Script:
`scripts/audit_sepclip_weight_inputs_v1.py`. Full results:
`benchmarks/sepclip_weight_inputs_v1/mechanism_audit.json`.
It verifies complete checkpoints and records source/checkpoint hashes.
For each policy it collects 32k diagnostic transitions with frozen saved
observation normalization, discards the first 16k, and retains normalized
states. Both models are probed on the same equally mixed population: 1024
observations for interventions and 64 for exact local Jacobians.

Interventions hold final forward weights and reader connections fixed,
changing only the observed code. They are not training ablations or return
measurements. Replacing code with initial values may be out of distribution.

| Diagnostic | Attached actor | Detached actor |
|---|---:|---:|
| Initial/final normalized-code cosine | 0.443 | 0.728 |
| Mean Beta KL with initial code | 0.1769 | 0.1372 |
| Mean Beta KL with initial backbone observed, final reader observed | 0.0581 | 0.1213 |
| Mean Beta KL with initial reader observed, final backbone observed | 0.0546 | 0.00043 |
| Mean Beta KL without modulation | 1.4308 | 2.0438 |
| Extra/direct local Fisher-Jacobian norm ratio | 2.98% | 1.33% |

Weight context materially affects both final actors. For attached, the
reader's own changing parameters are an important part of that context:
their projected change has norm 0.852 versus 0.406 and 0.458 for the first
and second branches. Contribution norms are not additive; the JSON includes
their cross-group inner products. For detached, replacing only observed
reader values has much less effect. This supports different self-coupling,
not a claim that either actor has learned calibrated self-knowledge.

| Diagnostic | Attached critic | Detached critic |
|---|---:|---:|
| Initial/final normalized-code cosine | 0.969 | 0.882 |
| Relative value RMS change with initial code | 0.176% | 3.002% |
| Relative value RMS change without modulation | 16.00% | 25.05% |
| Extra/direct local value-Jacobian norm ratio | 1.36% | 4.22% |

The attached critic's final function depends strongly on modulation but
very little on the difference between initial and final codes. This is
consistent with mostly learning channel gains from a nearly constant input.
The actor does not show the same insensitivity to changing code.

The local norm ratios compare attached and detached derivatives at the
same checkpoint and on identical observations. Actor norms use the exact
Beta Fisher metric; critic norms use the Euclidean value Jacobian. They
are raw parameter sensitivities, not observed PPO gradient contributions
or Adam updates. No optimizer moments or historical rollout targets were
saved. These measurements do not show a large omitted-gradient effect at
the final checkpoint and cannot reconstruct the cause of late divergence.

## Fixed-initial-code ablation

The versioned follow-up is
`cleanrl/weight_aware/ppo_continuous_action_sepclip_weight_inputs_fixed_code_v2.py`.
Capture each normalized code once after initial matrix retraction, save it
as a buffer, and keep the same reader trainable. Initialization, parameter
count, projection, PPO and optimizer settings match v1; the initial forward
matches both dynamic arms. Compare with detached to test evolving context
without replacing the reader by a differently scaled direct gain vector.

Changing code also rotates the reader's gradients and interacts with Adam
moments. A fixed-code improvement would show that evolving context hurts
this implementation; it would not establish that weight information is
generally useless. No fresh baseline training is needed.

Fixed-code jobs: CUDA contracts 19299 and full 8M run 19300, both priority
100 and maximum concurrency 1. Training requires the contracts to succeed.
The same explicit thread/spin/runtime-directory environment is used.

Both jobs succeeded. Four CUDA contracts passed in 16.25 seconds, verifying
initial forward equality, initial raw-gradient equality to detached, frozen
code despite changing parameters, reader learning, checkpoint restoration,
and compiled PPO/Adam/retraction. Training reached 7,995,008 transitions.

| Arm | 1M | 2M | 4M | 6M | Final 20 |
|---|---:|---:|---:|---:|---:|
| Existing control | 2457 | 4626 | 6773 | 8309 | 8923 |
| Fixed initial code | 2816 | 4655 | 6299 | 7823 | 8536 |
| Dynamic attached | 2948 | 4708 | 6166 | 7372 | 8131 |
| Dynamic detached | 2898 | 4656 | 6175 | 6823 | 7103 |

The fixed-code result recovers 1433 points versus detached and exceeds
attached by 404, while remaining 387 points below control. This supports
evolving context being harmful in this implementation. Differentiating the
context partly recovers performance relative to omitting its derivative,
but provides no observed advantage over fixed conditioning. One seed does
not establish the size or repeatability of these effects.

This v1 reader compresses all weights into a single global 64D code and
uses it for global channel gains. It never queries weight structure based
on the current observation. These results concern that parameterization;
they do not test structured, state-dependent access to weight tensors or
establish that weight-aware RL cannot help.

The late return gap is sustained, rather than just an unlucky final window.
Over 6M–8M, each run records 1996 episodes:

| Arm | Mean | Median | Episodes below 1000 | Episodes below 5000 |
|---|---:|---:|---:|---:|
| Existing control | 8442 | 8666 | 0.90% | 2.96% |
| Fixed initial code | 8185 | 8256 | 0.10% | 0.60% |
| Dynamic attached | 7745 | 7900 | 0.40% | 2.81% |
| Dynamic detached | 6995 | 7265 | 1.40% | 4.26% |

Even excluding episodes below 5000, detached averages 7222 versus attached
7890 and fixed code 8218. Detached learned a poorer ordinary return
distribution as well as suffering more bad episodes. Episode counts do not
provide independent training-seed replications. Raw reduced statistics and
run provenance are in `benchmarks/sepclip_weight_inputs_v1/late_episode_stats.json`.

Gain magnitude alone does not explain the ranking: final 20-iteration actor
modulation RMS is 1.506 for fixed code, 1.356 for detached and 0.538 for
attached. Fixed code has the largest modulation and the best return among
the three interventions.

The evidence supports stopping this global-sketch/gain version. The actor
uses changing context, but it has provided no observed learning advantage.
Fixed conditioning performs best within the family. A future architectural
test should preserve weight structure and let state features query it;
that would be a different hypothesis from globally conditioning channel
gains on a compressed parameter vector.

Prediction before the fixed-code run: if evolving context is the main cost
of detached mode, freezing it should recover some of the late return gap.
If fixed code also falls behind, evolving context alone cannot explain the
problem. This does not predict a win over the existing PPO control.

The reader also changes optimization in gain space. For a fixed code `z`,
each output gain is `R[i] dot z`; its row gradient is proportional to `z`.
Ignoring Adam's epsilon, moments and clipping, the first Adam update can
change that gain by about `learning_rate * sum(abs(z))`, rather than a
single parameter's learning rate. Frozen and dynamic arms retain the same
reader parameterization to avoid introducing this additional confound into
their comparison. None is equivalent to adding direct scalar gains with
the control's nominal learning rate.

Load a trusted local ablation checkpoint with
`torch.load(path, weights_only=False)` and restore its `agent` state into an
`Agent` constructed with the recorded `weight_input_mode`. Observation
normalization arrays and the fixed projection buffers are saved with it.
