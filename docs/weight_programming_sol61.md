# Programmed HalfCheetah controllers

The best frozen full-reset controller is `weights/orbit_ladder_landing_endpoint_v1.pt`.
It averaged 9906 across 160 fresh matched resets, +469 [344, 596] over the
strongest frozen source rule on that block. The fused loader preserves all
160 returns at 125 µs per batch of 16 versus 214 µs for the reference loader.
See the realized speed ladder section for evidence and deployment details.

The original compact sampler is `benchmarks/weight_programming_sol61/weights/compiled_latent_c8.pt`.
It inherits locomotion from the frozen 8M-step SepClip PPO control. Algebraic
compilation removes 13.6% of its weights, and an exact concentration circuit
improves sampled evaluation return by 952 points on a fresh 128-episode block.
No additional policy training, regression, or reward fitting was performed.

## Endpoint evidence

Job **16971**, seeds **720000–720127**, HalfCheetah-v4, full 1000-step episodes.
All arms use identical environment settings, action bounds, and frozen checkpoint
normalization rows. Values are return mean ± SEM.

| Actor | Sampled Beta actions | Beta mean | Beta mode |
|---|---:|---:|---:|
| Original PPO control | 8310 ± 27 | 9281 ± 15 | 9294 ± 87 |
| Original actor + exact concentration 8 | 9341 ± 31 | 9423 ± 20 | 9423 ± 19 |
| Compiled actor + exact concentration 8 | **9263 ± 68** | 9344 ± 81 | **9420 ± 21** |

Compiled sampled return improves by **952**, paired bootstrap 95% interval
**[810, 1062]**, over original sampled play. Against the source actor at the same
concentration, its sampled difference is −78 [−235, +43]. Two compiled sampled
episodes score below 5000; the original and source-concentration arms have none
on this block. Rare-failure equivalence remains unestablished.

An earlier independent block, job **16967**, seeds **710000–710127**, scores
9362 ± 20 for the uncompiled concentration-8 sampler versus 8349 ± 31 for the
original sampler. Its deterministic mean scores 9453 ± 21. Concentration 8 was
chosen on exploratory seeds 610000+ before either held-out block.

The gain comes from executing the existing gait with less action noise. These
experiments do not establish improved locomotion knowledge or superiority over
the original policy's best deterministic action rule.

## The executable program

The source actor computes a 43-coordinate SiTU activation `a`, then expands it
through a 64×43 matrix `D` and normalizes: `h = D a / norm(D a)`. Its next gate and
up projections multiply `8 h` by two 43×64 matrices. The compiler writes each
matrix as `W' = W D`, then evaluates `W' (8 a / norm(D a))` directly. The residual
path retains `D a`. This removes two redundant 43×21 blocks without a learned
approximation.

For each action, the Beta excess parameters are `A = softplus(z_alpha)` and
`B = softplus(z_beta)`. The programmed activation writes
`z' = inverse_softplus(8 softplus(z))`. Thus `(A', B') = (8 A, 8 B)` and the Beta
mode `A / (A + B)` is preserved in real arithmetic. Both shape parameters still
include the original +1. This circuit uses one configuration scalar and avoids
the previous experiment's fitted affine approximation.

FP32 reassociation and inverse-softplus rounding change individual trajectories
in this chaotic simulator. On 32,384 cached states, maximum native-action error
against the same-concentration source is 0.00000119 for mode and 0.00000113 for
mean. The preregistered 0.00005 logit-error prediction failed: measured maximum
is 0.000137. The action-error prediction passed. Identical mathematical modes do
not imply bit-identical closed-loop returns.

| Cost | Original | Compiled concentration 8 |
|---|---:|---:|
| FP32 actor weight scalars | 13,262 | 11,456 |
| Additional configuration scalars | 0 | 1 |
| Weight tensor bytes | 53,048 | 45,824 |
| Dense matrix MACs per action | 13,238 | 11,432 |
| Eager CUDA actor, batch 16 | 177 µs | 192 µs |

MAC counts exclude activation functions, normalization, concentration conversion,
and sampling. The measured eager implementation is slightly slower despite fewer
matrix operations; kernel-launch overhead dominates these small networks. Final
128-episode evaluations take approximately 1.7–2.9 seconds per action rule.
The standalone artifact is about 451 KB including source, lineage, and frozen
normalization, with 45,824 bytes of actor weights.

The optional `graph.CapturedActor` wrapper replays this fixed network through a
CUDA graph without an optimizing compiler. Job **16978** measures **68 µs** per
batch-16 compiled forward including the input device copy, versus 177 µs eager
in that job. Capture takes 0.062 seconds and adds approximately 32 MiB of CUDA
allocations; replay logits match eager logits exactly on the checked input.
The original actor also benefits from graph replay (55 µs), so compression does
not establish a throughput advantage over an equally optimized original.

## Reproduce and use

The artifact includes its normalizer, bounds, source snapshots, dependency
versions, checkpoint hash, and PPO training step. Loading it for inference does
not require the original checkpoint:

```python
import torch
import torch.nn.functional as F
from analysis.weight_programming_sol61.compiled import load_compiled, normalize_observations

policy, metadata = load_compiled(
    "benchmarks/weight_programming_sol61/weights/compiled_latent_c8.pt"
)
obs = torch.as_tensor(normalize_observations(raw_observations, policy), device="cuda")
with torch.no_grad():
    alpha, beta = (F.softplus(policy.actor(obs)) + 1).chunk(2, -1)
    native = (alpha - 1) / (alpha + beta - 2).clamp_min(1e-12)
    action = policy.action_low + policy.action_scale * native
```

For a fixed batch shape, retain and reuse a captured actor after loading:

```python
from analysis.weight_programming_sol61.graph import CapturedActor
policy.actor = CapturedActor(policy.actor, obs)
```

Its output buffer is overwritten by the next forward call. The wrapper keeps
the captured weight allocations alive and requires the original batch shape,
dtype, and CUDA device.

For a matched evaluation against the original PPO checkpoint in this repository:

```bash
mlq submit --name weight_programming_sol61_replay --priority -10 \
  --max-parallel-runs 2 --time-limit 60s \
  --cwd /home/marvin/Documents/repositories/cleanrl \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u -m analysis.weight_programming_sol61.compiled \
  benchmarks/weight_programming_sol61/replay.json \
  --load benchmarks/weight_programming_sol61/weights/compiled_latent_c8.pt \
  --episodes 128 --seed 730000 --modes sample,mean,mode
```

## Other interventions and review

Raw per-candidate evidence is preserved in
`benchmarks/weight_programming_sol61/*.json`. Mechanical clock scaling, physical
speed/pitch/height offsets, kinematic phase leads, spherical residual ratios,
joint-posture readout biases, and joint-energy pumping all failed to improve the
exploratory control's mode return reliably. Analytic tangent atlases reduced
weights further but collapsed in closed-loop control, even after adding startup
coverage and smooth interpolation. They are rejected candidates.

An independent reviewer found an environment-slot sampling alias in the first
atlas, incomplete event identities, and missing artifact-loading/provenance
details; these were corrected. The reviewer proposed and implemented the exact
latent compiler. The atlas results establish failure of these approximations,
not an impossibility of further controller compression.

TensorWatch events live in the canonical watched directory:
`runs/HalfCheetah-v4__weight_programming_sol61_eval__1__1793733539`.
Finalization job **16973** verified **80** chronological return points, candidate
indices 0–79, covering **3424** full episodes. Tags distinguish exploratory and
held-out evaluation, action rules, episode count, return spread, time, and model
size. The horizontal axis is candidate index; it does not represent PPO training.

This work follows the program–evaluate–inspect approach in
[Sparks of Weight-Space Programming, experiment 6](https://rikiyat.github.io/blog/weight-space-programming/),
while retaining the actual PPO lineage explicitly.

## Continuation toward faster locomotion

The resident GPT-6.1 Sol session is `d3debdd6-68b6-4d83-9c36-d81861c5ce00` in
the cagents channel **HalfCheetah weight programming · GPT-6.1 Sol**
(`bc403e5b-59f9-4d26-994f-b7f42a353877`). Work remains in the main checkout.
This section records the first continuation from the original concentration-8 artifact.

### Phase and contact corrections

The forward score of the deterministic concentration-8 reference was 9842
on resets 610256–610279. Its actuator cost was −371, for a return of 9471.
A substantial gain on this block requires increasing forward progress.

- **Pulse response, jobs 17003 and 17004.** On 92 running states, change one
  motor command for one interval and then resume the frozen policy. Use the
  paired return difference to write a five-feature phase correction. All six
  variants trailed the comparator. The best had a paired difference of −50
  [−251, +91]. Across joints, the 80th percentile response magnitude rose from
  0.32–0.76 at four steps to 40–68 at 32 steps. This is consistent with longer
  branches being sensitive to contact and phase changes. The two-sided secant
  does not establish whether either pulse beats the center action.
  Job 17003 saved calibration before failing on a Beta-parameter broadcast.
  Job 17004 reused that calibration after the shape correction.
- **Contact force, job 17008.** Read capsule and actuator geometry from the
  installed MuJoCo model and map a virtual stance force through its sagittal
  Jacobian. The first hand-entered geometry failed parity in job 17006. Model
  extraction reduced the largest clearance or lever-arm discrepancy to
  0.000000084 m over 25 saved poses. In two reference trajectories sampled
  during steady running, the rear foot accounted for 76% of sampled normal
  load. The three positive horizontal thrust variants reduced mean forward
  progress. The best overall correction, adding lift at both feet, was +11
  [−66, +90] paired over the comparator.
- **Steady-stride feedback, jobs 17009 and 17011.** Gate the phase correction
  on speed and separate front from rear actuation. Two 32-step response fields
  gained about 56–57 points on 16 exploratory resets. On 48 different resets,
  the same rear field gained +5 [−52, +62] and the front field lost −134
  [−313, +5]. Combining the measured fields with four rounds of full-episode
  shooting gave a best confirmation gain of +32 [−29, +92]. The source
  weights remained frozen. This experiment optimizes the new feedback
  coefficients using return. The first batched run, job 17007, failed during
  graph capture on host-backed index creation. The retry indexed the two phase
  coordinates directly and completed.
- **Fourier primitive, job 17010.** Fit 84 coefficients from a saved gait trace
  and shoot from six real running states with the source policy out of the
  loop. Best return per step improved from 2.87 to 4.07 during shooting,
  compared with 9.85 from the source at those same states. From standard
  resets, the shot primitive scored −42 alone and 2938 with speed-gated PPO
  takeoff and recovery. The source scored 9475 on the same resets. Two
  thigh-plane phases plus torso state did not encode enough information to
  replace the source feedback in this design.

Intervals are paired bootstrap 95% intervals. All full resets in this section
are exploratory. Raw returns, parameters and source checkpoint hashes are in
`benchmarks/weight_programming_sol61/`.

### A faster orbit in the unmodified simulator

The saved source trajectories show a stride of roughly six or seven control
decisions, with substantial timing variation. Six-tick tape shooting with a
section recurrence penalty found 10.81 return per step over four cycles from
one source-reached state. The same tape drifted to 4.24 over twenty cycles,
compared with 9.86 for the source feedback from the same state (job 17012).

In job 17013, direct shooting adjusted the 17-coordinate initial state and
36 bounded motor commands together, penalizing the normalized difference
between initial and terminal state. The six-tick solutions reached 11.00,
11.70 and **12.40 return per step**, with normalized closure RMS 0.000045,
0.000091 and 0.000331, respectively. This uses original physics, control bounds,
and reward. It is a synthesized gait measured from a constructed orbit state.

A periodic Riccati controller derived from MuJoCo finite differences kept four
of twelve 12.4-orbit branches above 12.38 per step over 384 decisions. The
remaining branches lost the gait, bringing the mean to 4.99. The open-loop
mean was 1.34. Branches start around one phase of the solved orbit, including
the exact nominal state. The result identifies a fast, locally stabilizable
orbit. Standard-reset acquisition remains the benchmark test.

Job **17014** tested all three saved orbits on 32 standard resets. A phase
tracker used the source policy for takeoff and recovery and switched to local
orbit feedback near a reference phase. The best hybrid scored 7811 against
9477 for the concentration-8 source mode, with paired difference −1666
[−2562, −910]. It spent 6.2% of decisions on orbit feedback. The other five
hybrids scored lower. Their linearized cycle spectral radii were below one,
which establishes local linear stability and does not quantify the usable
basin in MuJoCo's contact dynamics.

Job **17015** shot six-command transition tapes from ten real source states
selected by their nearest approach to the 12.4 orbit. The terminal median
normalized error fell from 0.34 to 0.12 relative to using the nominal tape.
Over the full 246-step branch, the shot bridges plus local feedback averaged
1.93 return per step, versus 1.68 with the nominal tape and 10.00 with the
source policy. The tighter terminal match still left the states outside a
reliable feedback basin. The bridge uses complete simulator state offline.

Job **17016** fit contact-smoothed transition slopes around each orbit phase
and solved a six-motor box-constrained feedback step. Its best controller
averaged 7.48 per step across 24 exact or perturbed starts. On ten naturally
reached states, the best mean across the sixteen feedback variants was 2.19,
compared with 10.00 for the source over 246 decisions. The feedback branches
ran for 240 decisions. The box solver improved some local results, but it
did not provide an acquisition basin on those states.

Job **17017** fit an 18-command bridge in three six-command segments from the
five closest natural starts. Four fits put the last independent segment
within 0.027 normalized RMS of the target. When the simulator replayed the
entire tape continuously, terminal errors were 0.82–1.81 and subsequent
tracking scored 0.66–1.07 per step. The solver restored each interior segment independently and penalized only
the 17 observed state coordinates. Residual mismatch carried into later
contacts in the uninterrupted replay. Four of the five solves hit the
evaluation cap. The current blocker is
a bridge that reaches the feedback basin under continuous execution. The
recorded fits do not establish that the target orbit is unreachable. A
future bridge should enforce continuity tightly and validate the complete
tape from every source state during optimization.

All continuation jobs use priority −10 and declare a concurrency limit of 3.

To reproduce the orbit chain after obtaining the source checkpoint, submit
these modules serially through `mlq` with `--priority -10
--max-parallel-runs 3` from the repository root. Use the same output directory
for the three JSON files.

```text
.venv/bin/python -u -m analysis.weight_programming_sol61.cyclic_tape_v1 cyclic_tape_v1.json
.venv/bin/python -u -m analysis.weight_programming_sol61.periodic_lqr_v1 periodic_lqr_v1.json cyclic_tape_v1.json
.venv/bin/python -u -m analysis.weight_programming_sol61.orbit_capture_v2 orbit_capture_v2.json periodic_lqr_v1.json
```

Use `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`
as queue environment overrides. The original TensorWatch evaluation run
continues to use full-reset candidate indices. The cyclic tape and LQR
diagnostics use separate watched runs with branch-specific tags. Final
discovery checks verified 133 contiguous full-reset evaluation points
covering 4712 episodes and five separate branch diagnostic runs. The fresh
endpoint seed block remains unused in this continuation.

## Full-reset steering and recovery

The next continuation tested feedback that keeps the source in the loop.
All full-reset rows below used the original 1,000-decision horizon and
matched reset seeds and frozen normalization rows. The comparator is the
higher mean return of concentration-8 source mean and mode on that block.
Intervals are paired 95% bootstrap intervals. Candidate choice within a row
is exploratory unless marked as an endpoint.

| Job | Controller | Candidate | Comparator | Paired interval |
|---|---|---:|---:|---:|
| 17018 | Source-regularized tracking tube | 9456 | 9465 | [−62, +47] |
| 17020 | Source feedback with fitted periodic motor bias | 9449 | 9440 | [−35, +56] |
| 17029 | Motor response over three complete strides | 9456 | 9487 | [−80, +20] |
| 17030 | Source feedback recentered on an exact orbit | 9415 | 9445 | [−122, +69] |
| 17031 | Phase-specific speed ladder | 9386 | 9473 | [−174, +13] |
| 17037 | Inverse control of the reachable section state | 9315 | 9474 | [−226, −93] |
| 17038 | Two-stride speed authority by phase | 9438 | 9473 | [−110, +39] |
| 17039 | Transverse feedback from 30 substep references | 9437 | 9406 | [−40, +104] |
| 17040 | Value-guided motor field | 9473 | 9441 | [−42, +103] |
| 17041 | Frozen value field on a second block | 9451 | 9472 | [−67, +24] |
| 17042 | Value field restricted to counterfactually favorable phases | 9436 | 9466 | [−82, +20] |
| 17046 | Stance/swing torque scaling calibrated over 72 decisions | 9451 | 9389 | [−47, +226] |
| 17049 | Center-of-mass impulse with a posture penalty | 9417 | 9359 | [−67, +246] |

The 12.4 orbit's approach states matched much of its joint posture at phase
zero while root speed was about 1.5 m/s lower. Interpolating 11.0, 11.7 and
12.4 phase references removed the large instantaneous speed target change.
A positive speed lead still degraded full-reset performance. The source-plus-
bias solve reached 11.41 for one cycle with a 0.029 RMS motor bias, then
averaged 10.32 over 84 decisions from perturbed starts. Dense transverse
feedback matched the native six-phase physics exactly at the nominal sample
times. Held commands at fractional phases still left median normalized
transverse error of about 0.08. Time spent within the reported geometric
radius is a proximity metric. It does not measure controller occupancy or
establish sustained tracking.

The section inverse identified weak forward-speed authority compared with
changes in transverse shape at the chosen descending rear-thigh crossing.
Moving to other measured phases or using whole-body center-of-mass impulse
instead of torso speed gave no clear reset gain. The value field explained
36% of next-window variation on four episodes excluded from its regression.
Its first-block gain against source mode disappeared on new resets. In two
phases, reversing the predicted correction produced the stronger
counterfactual response. The resulting restricted field also fell short
when applied repeatedly.

Job 17028 completed the section calibration and comparator runs before a
reporting key error. Job 17029 corrected the reporting path and completed
the full evaluation.

### Takeoff and delayed pitch failure

The launch-only field uses 42 fitted coefficients. Its calibration compares
bounded motor pulses through 24 steps with the frozen source mean in the
loop. The +0.20 controller reached 8 m/s sooner in both exploratory blocks.
The fresh endpoint froze the field and used the reloaded artifact, resets
740000–740127 (job 17045).

| Action rule | Full return | First 8 m/s, decisions | Returns below 5000 |
|---|---:|---:|---:|
| Source concentration-8 mode | 9360 | 55.03 | 1 |
| Source concentration-8 mean | 9456 | 53.27 | 0 |
| Programmed launch, then concentration-8 mean | 9376 | 51.46 | 1 |
| Original sampled Beta | 8258 | — | 2 |
| Source concentration-8 sampled Beta | 9142 | — | 3 |

Relative to mean, the launch was 1.80 decisions faster to 8 m/s, paired
interval [0.29, 3.40] sooner. First-100 return was +7.6 [−0.8, +16.8],
and full return was −80.5 [−232.1, +8.2]. The first-crossing metric assigns
1000 to an episode that never crosses. This is an acceleration result with
a negative full-return point estimate. The experimental artifact
`weights/launch_c8_mean_v1.pt` reproduces the endpoint and requires the
repository loader in `launch_endpoint_v1.py`. Its timer assumes a lockstep
batch. Reset the actor after graph capture and at each episode start.
The launch artifact was retained for diagnosis. The later two-phase ramp supersedes it for deterministic evaluation.

Exact forensic replay (17047) found that seed 740050 reached 8 m/s at
decision 50, then dipped repeatedly below the launch taper. The policy was
behind by 47 return at decision 100 and lost forward locomotion around
decision 150, after the launch correction had switched off. The pitch
excursion and delay motivate separate handover and recovery tests. They
do not establish that a particular launch command caused the flip.

Using peak speed to make the taper monotone (17048) gave +14.0 first-100
return [4.8, 23.2] against the stronger source mode on 96 exploratory resets.
Its whole-episode difference was +28 [−27, +74]. The sparse pitch guard
(17050) uses 36 coefficients fitted on 56 actual high-risk states. It
activated on about 0.6% of decisions. Combining it with monotone takeoff
(17051) gave 9461 against 9421 for source mean, +40 [−21, +123], with no
returns below 5000 in either arm. The worst combined episode scored 8257,
versus 5597 for mean on the same 128-seed block. This is an exploratory
tail result.

Job 17059 restored five exact pre-flip states from the used endpoint seed.
The original sparse guard reduced peak pitch in all five cases but still
lost locomotion. A second guard allocates bounded motor changes from a
fitted one-step pitch model and solves a small scalar dual problem. See
`pitch_barrier_v2.json` for restored-state and full-reset results. Restored
states selected from the failure are mechanism diagnostics.

All continuation jobs use `mlq` priority −10 and declare a concurrency
limit of 3. Reproduce each row with the matching module under
`analysis/weight_programming_sol61/` and the input reports recorded by
the job and JSON lineage. The full-reset TensorWatch ledger remains
separate from the pitch witness and earlier orbit diagnostics.

### Sparse one-step pitch barrier

Job 17067 fit a one-step MuJoCo model of forward pitch and angular velocity.
The controller uses that model to distribute a bounded correction across
motors with available headroom. It only acts when the model predicts that a
positive pitch excursion will exceed the threshold. The bound and local
linear model make the correction best-effort. In exploratory resets it
changed four of 96 returns. The largest change was a recovery from 2250 to
8191. It did not recover the five saved states from the failed launch.

The frozen authority-1.0, threshold-0.70 barrier was reloaded from its
artifact and compared on 160 fresh resets, seeds 750000–750159 (job 17068).
Full-episode means were **9457** for the barrier, **9446** for source mean and
**9405** for source mode. The paired differences were **+11.3 [1.9, 26.5]**
and **+52.3 [3.4, 117.3]**, respectively. There were zero returns below
5000 in all three arms. The guard acted on 22 of 160,000 decisions. It
changed nine returns, with seven improvements and two losses relative to
mean. One +1058 episode contributed 59% of the total paired improvement.

The later 96-reset exploratory comparison (job 17071) gave the same
one-step barrier −42 [−137, +8] against source mean, with one return below
5000 versus zero for mean. Both two-decision forecast variants performed
worse and failed to recover the five selected pre-flip states. This
supports a small full-reset gain on the frozen endpoint block and a
mechanism worth testing. Reliability across reset blocks remains uncertain.

The artifact is `benchmarks/weight_programming_sol61/weights/pitch_barrier_c8_mean_v2.pt`.
It contains frozen source weights, normalization, bounds, and 63 guard
coefficients. The PyTorch loader is in `pitch_barrier_endpoint_v2.py`.
For CUDA/Triton deployment, use `load_fused` in
`pitch_barrier_fused_v2.py` and pass a float32 CUDA batch containing the
17 frozen-normalized observations followed by the same 17 raw coordinates.
The first six output columns are the bounded physical motor commands.
The fused loader reuses the artifact and repository code.

The fused motor solver matched **3584/3584** test states exactly, including
701 active states, and reproduced all 160 endpoint returns exactly (job
17070). Warmed batch-16 graph replay including device input copy was
**109 µs** for the fused guard, **213 µs** for the Torch guard and **78 µs**
for the source mean. A fully fused estimator changed 297 test outputs by
at most 0.00000018 and changed three reset returns, with a maximum gap of
77 points (job 17072). It also ran slower in that timing interval. The
verified fused motor solver is the retained fast path.

### Acquiring a faster gait from ordinary resets

The actuator-reserve experiment (17073) changed the nominal shooting
constraint. Every nominal motor command was bounded by 0.85 so the
feedback controller retained authority in both directions. The 11.3
solution closed with normalized RMS 0.00019. Feedback sustained about
11.24 return per decision from two naturally reached states. Across all
ten natural starts, unconditional takeover averaged 4.20 versus about
10 for the source. This led to a conditional handoff based on both
pose error and required correction, with early exit and a cooldown.

The fixed 11.3 controller was evaluated from ordinary resets. On its
frozen 160-seed endpoint (17075), it scored **9548** versus **9479** for
source mean, paired **+68.7 [34.6, 106.3]**. It gained +174.0 [94.1,
273.7] against source mode. Ten episodes tracked for 400 consecutive
decisions. Forward return accounted for +64.7 of the +68.7 against mean.
This artifact is `weights/orbit_reserve_capture_v1.pt`.

Starting from that reserve orbit, job 17076 solved continuation targets
at 11.7 and 12.2 under a 0.95 nominal motor limit. Feedback advanced the
reference only after 30 tracking decisions and while state error stayed
small. All six nominal phase starts and both previously successful
natural starts advanced to the final stage. They settled near **11.89**
return per decision in late branch replay, versus **11.30** with the
reference fixed. The 12.2 value is a nominal shooting score.

The ramp's independent 160-reset endpoint (17079) gave **9483** versus
**9352** for source mean and **9445** for fixed tracking. Paired
differences were **+130.8 [76.2, 189.6]** and **+38.1 [22.1, 55.6]**.
Eleven episodes tracked the final stage for 400 consecutive decisions.
The phase-zero ramp artifact is `weights/orbit_ramp_capture_v1.pt`.

### Best full-reset result

The independent phase scan (17080) found stable phase-five entries
outside the phase-zero gate. The wider phase-five gate replicated on
the untouched 160-reset block 780000–780159 (job 17082).

| Controller | Mean return | Forward return | Control cost | Top stage for 400 consecutive decisions | Below 5000 |
|---|---:|---:|---:|---:|---:|
| Source concentration-8 mode | 9354 | 9727 | −373 | — | 2 |
| Source concentration-8 mean | 9412 | 9775 | −362 | — | 0 |
| Ramp with phase-zero entry | 9538 | 9896 | −358 | 14 | 0 |
| **Ramp with phases zero and five** | **9651** | **10006** | **−355** | **25** | **0** |

The best controller gains **+239 [166, 318]** versus source mean,
**+297 [155, 466]** versus source mode, and **+113 [56, 176]** versus
the phase-zero ramp. It spent 13.85% of decisions in orbit feedback,
versus 7.66% for phase zero. Forward return increased by 232 versus
source mean, with 7 points from lower actuator cost. The stronger
result comes from greater access to sustained fast locomotion. The
PPO checkpoint remains frozen and supplies takeoff and fallback
commands. The orbit bank and feedback are programmed from MuJoCo.

The added phase-three gates changed neither the top-stage count nor
the paired full-reset result convincingly (17084). The tighter and
wider candidates differed from the two-phase controller by +6
[approximately 0, +17] and +1 [−46, +46], respectively, on 96 further
exploratory resets.

The best artifact is
`benchmarks/weight_programming_sol61/weights/orbit_ramp_two_phase_v2.pt`.
It is about 574 KB including source and lineage. Its unique FP32 actor
tensors consist of the 13,262 source scalars plus 4,751 orbit-bank
scalars. The Torch implementation materializes some bank slices again
for the reserve gate, so the evaluation manifest reports 19,592 runtime
configuration and tensor scalars. Batch state is separate.

Load with `load_policy(path, episodes)` in `orbit_ramp_endpoint_v1.py`.
For the verified packed fast path, use `load_packed(path, episodes)`
in `orbit_ramp_packed_v1.py`. It expects a fixed float32 CUDA batch of
34 columns, frozen-normalized observations followed by raw
observations. Use the first six outputs as physical motor commands.
The state machine is for lockstep batches. Reset the actor after CUDA
graph capture and before starting a new batch of episodes.

The packed implementation exactly matched 3072 pointwise evaluations,
including 3021 active tracks, and reproduced all 160 endpoint returns
and top-stage streaks. The first timing comparison used different metric
counter settings. With counters disabled in both actors (17087), warmed
batch-16 CUDA graph replay including device input copy took **219 µs**
versus **249 µs** unpacked and **84 µs** for source mean. In the full-reset
endpoint, the two-phase arm took 6.42 seconds versus 6.00 seconds for
source mean on the same 160 episodes. A separate Triton orbit solver
changed 40 replay returns despite small pointwise errors and was
rejected. Its speed figures do not transfer to the retained controller.


The extra nominal 12.49 stage lost locomotion in the eight continuation
branches (17085). Capping the interpolation below that stage did not
restore long-run tracking (17086). The best usable ramp therefore stops
at the verified top stage. The original 12.4 orbit and this higher target
remain simulation diagnostics.

For a lockstep batch using the verified packed implementation:

```python
import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import normalize_observations
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import load_packed

policy, metadata = load_packed(
    "benchmarks/weight_programming_sol61/weights/orbit_ramp_two_phase_v2.pt",
    episodes=16,
)
example = torch.zeros((16, 34), device="cuda", dtype=torch.float32)
actor = CapturedActor(policy.actor, example)
policy.actor.reset()

# raw_observations has 16 rows in the original normalization slot order.
normalized = normalize_observations(raw_observations, policy)
inputs = np.concatenate((normalized, raw_observations.astype(np.float32)), axis=-1)
actions = actor(torch.as_tensor(inputs, device="cuda"))[:, :6]
```

Consume the action tensor before the next graph replay, which overwrites
its storage. The reset clears all controller slots together.

Exact replay of the two-phase endpoint (17088) measured **11.885**
actual reward per decision over 17,504 top-stage decisions across
39 episodes. The 25 episodes with at least 400 consecutive top-stage
decisions averaged 11.885 during that stage as well. Source mean earned
9.944 at the same episode indices and decision times. This conditional
comparison describes where the paired full-episode gain arose.

## Landing prediction and inference dispatch

The first recovery tests targeted different points in the failure sequence.
Job 17089 allowed a half-stage retreat after an established track exceeded
its ordinary tolerance. Neither retreat variant fired in 96 resets, and
all returns matched the two-phase controller. Job 17091 tested an early
phase repair and shorter abort cooldown. The repair never fired.
The shorter cooldown changed one episode by −71 and left the top-stage
count at 18. The short acquisition streaks remain the larger source of
lost coverage.

Job 17093 restored 66 naturally reached phase-five states before choosing
an action. Four of 13 states inside the old gate and four of 53 frontier
states tracked for all 180 decisions under the programmed feedback.
A ridge fit estimates phase-zero error after applying the phase-five
command. Leave-one-environment-row-out mean absolute RMS error was 0.014.
The predicted-RMS threshold admitted 11 frontier states, including three
of the four successful ones. These branch measurements select a gate.
They do not estimate its full-reset benefit.

The resulting gate leaves existing entries intact and adds an entry when
current RMS is below 0.30, effort is below 0.28, and predicted successor
RMS is below 0.17. On 128 independent exploratory resets (17097), return
rose from 9775 to 9910, paired +134 [52, 224], and top-stage streaks of at
least 400 decisions rose from 24 to 35. The gate adds 306 FP32 coefficients
and an extra local matrix-vector prediction per decision. Its frozen
endpoint is job 17104 on seeds 790000–790159.

Precomputing the exactly reachable ramp stages reproduced all 160 previous
endpoint returns and top-stage streaks (17092). It added 460,776 bytes of
device storage and moved the matched batch-16 median from 205 to 200 µs,
with source mean at 76 µs in the same job. That modest gain does not
justify making the stage table the default. The first timing attempt ran
out of CUDA memory while holding three graphs. The retry captured them one
at a time. The two conditional-graph attempts crashed in instantiation
(17094 and 17100). Neither produces deployment or performance evidence.

### Realized speed ladder

The frozen landing gate scored 9852 on seeds 790000–790159 (17104). It
gained +489 [373, 617] over source mean and +214 [133, 300] over the
two-phase controller. Forty-one resets held the top stage for at least
400 decisions, compared with 21 for the two-phase controller.

The speed ladder recenters each continuation on the motion the feedback
controller actually settles into. All six restored phases held the
12.397, 12.647, and 12.897 return-per-step stages. The 13.2 continuation
failed under feedback. Pruning redundant stages left nine and retained
the 12.897 result on eight restored starts, including two naturally
captured states. The shortened controller averaged 10030 on exploratory
resets (17119), +142 [107, 178] over the landing gate on the same block.

On fresh standard resets (17121, seeds 800000–800159), the frozen controller
averaged 9906 ± 69 with a minimum of 5705. The matched source mean scored
9436, source mode 9344, landing controller 9786, and intermediate recentered
controller 9823. The paired gains were +469 [344, 596] over source mean,
+119 [90, 150] over landing, and +82 [62, 104] over the intermediate
controller. Eighteen episodes sustained the new top stage for at least
400 decisions. That count uses a higher and later stage than the landing
controller, so it does not measure acquisition coverage on its own.

The native multiple-shooting runs found tapes near 20 return per decision
on isolated periods. The best contiguous replay reached 19.856 for one
period with normalized closure RMS 0.049. Feedback lost the gait. A
staggered front-leg initialization also approached 20 in shooting and
failed to sustain it. These are captured-state diagnostics. The measured
full-reset score is 9906.

Job 17122 verified the fused loader against the frozen ladder artifact.
It matches actions, tracking flags, and state on 3072 probes, and exactly
matches all 160 endpoint returns and top-stage streaks. The matched
batch-16 graph timings were 71 µs for source, 214 µs for the reference
ladder loader, and 125 µs for the fused loader. The speedup pairs source
projections, fuses state updates, and preserves the measured FP32
accumulation order in the five-step action projection. Use
`orbit_landing_gate_v1.load_landing` as the reference and
`orbit_landing_projector_v1.load_fast` for the verified CUDA stack.
The artifact embeds the frozen source actor and remains a hybrid of
PPO-derived fallback and programmed orbit feedback.

A separate batch-16 replay (17128) matched all 16 returns and streaks on
exploratory seeds 615680–615695. It measured 128 µs versus 216 µs for the
reference loader. These timings use a warmed inactive batch. The report
records implementation hashes and the RTX 5090, PyTorch 2.12 CUDA 13.0,
and Triton 3.7.0 stack. The reference loader is the portability baseline.
The canonical TensorWatch run contains 315 verified candidate return points.
Contact and fast replay diagnostics have separate runs.

### Front touchdown boundary

The open-loop native contact trace (17127) reproduced the settled 12.897
gait. Its front-foot impact repeats on the second integration substep of
phase zero and delivers about 4.99 N·s forward. The 13.2 candidate begins
with a 4.67 N·s front-foot impulse. Its second cycle makes contact one
substep earlier and delivers 1.66 N·s despite comparable vertical impulse.
Normalized tracking error grows from 0.004 just before the impact to 0.090
after it. The next shooting probe places the closure seam after that
impact and puts more weight on physical closure.

Landing, intermediate, and ladder controllers each spend 22.1% of decisions
under orbit feedback on this held-out block, with 1.056 entries per reset.
The higher ladder raises speed after acquisition. It leaves the acquisition
bottleneck measurable and substantial.

The next two bounded probes are queued at priority −10 with declared
parallel limit 3. Job 17133 tests the post-impact closure seam under
feedback from six restored phases. Job 17134 uses exact native
finite-difference action authority on natural phase-five approaches.
The latter asks whether improving the first successor state actually
improves 180-decision tracking before attempting to compile a cheap
state-feedback rule. Its per-state simulator branches are diagnostic
and are outside the deployment path.

### TensorBoard comparison views

Use the Scalars or HParams tab for runs under
`HalfCheetah-v4__weight_programming_sol61_native_comparisons`.
Every evaluation is a native one-point scalar series. Filter runs by
`/exploratory/` for unconnected points or by a `/heldout/<seed-range>`
prefix for a matched comparison. The HParams table exposes the reset
block, controller, action rule, episode count, return mean, and SEM.
The original connected scalar remains historical. New results publish
their native scalar series when their evaluation process exits.
To regenerate the view from recorded events and the ledger, run
`.venv/bin/python -m analysis.weight_programming_sol61.evaluation_views`.

### Independent reset oscillator

Job 17186 tests a torque program initialized with alternating leg
extension and recovery. It uses native trajectory finite differences on
four ordinary resets to adjust two harmonics per motor. A torso attitude
reflex runs at each decision. The program receives no PPO actions or
captured gait and needs only 48 stored command values at inference.
The PPO checkpoint is loaded after the oscillator is fixed for the
matched 64-reset comparison. This is an exploratory test of a new
reset-to-running design.

### Millisecond-scale contact checks

`touchdown_microprobe_v1.py` restores a stored contact state and
differentiates the impulse with respect to six bounded motor commands.
The ordinary contact check takes 2.41 ms for 14 five-substep native
transitions. It predicts a forward impulse of 4.81 N·s and measures
4.80 N·s, compared with 4.67 N·s before the correction.

The same test from the preceding decision takes 3.09 ms. It shifts the
failed impact from substeps zero and one to substep one alone, raising
forward impulse from 1.66 to 3.34 N·s. The local linear prediction of
12.49 N·s fails at the contact switch. The derivative samples identify
the motor and branch responsible for the discontinuity. These are
isolated native physics checks, with timings excluding import and
environment construction.

The contact-repaired tape seeds a bounded six-decision closure solve in
`touchdown_closure_v1.py`. The measured solve took 745 ms and 607 native
stride evaluations. It reduced first-stride closure RMS to 0.00106 at
13.131 return per decision. In uninterrupted open-loop replay the motion
still fell apart, ending at −0.66 on stride 20. First-cycle residual and
return remain insufficient criteria for a usable controller.

Affine periodic feedback in `touchdown_feedback_v1.py` compensates
the measured successor defect as well as the observed state error.
The 71 ms diagnostic includes local derivatives and replay from all
six phases. At stride 10 the feedback arms still score 13.05–13.08
per decision while open-loop arms are down to 6.70–6.89. All feedback
arms subsequently collapse by stride 30.

### Twelve-decision gait and transfer experiments

The post-impact closure solve (17133) yielded at best 12.764 sustained
return per decision, below the established 12.897. The independent
oscillator (17186) scored 655 over 64 ordinary resets against 9456 for
the strongest matched frozen source. It is an independent controller
with a 48-value torque table and no PPO fallback.

The simulator-oracle handoff correction (17134) increased uninterrupted
180-decision entries from 8 to 11 among 66 captured approaches. It
rescued five and broke two. The guarded affine compilation (17214) left
the existing entries intact and made 133 additional entry attempts on
128 exploratory resets. It scored 9796 versus 9813 for the ladder,
paired −16 [−138, 123]. Orbit coverage fell from 21.5% to 20.2%.
The correction remains an exploratory artifact.

A twelve-decision candidate (17215) sustained 13.99 per decision in
seven of eight 180-decision restored-state trials. The original feedback
degraded during longer replay. Recentered projected feedback (17227)
held 13.9896 from all twelve exact restored phases in 420-decision
replays. The same front and rear contact substeps occur in both halves
of the cycle, with different impulse magnitudes. In its two halves,
front impulses were +4.20 and +4.54 N·s and rear impulses were −4.07
and −4.37 N·s. The captured-state result raises the sustained speed
ceiling for this project. The full-reset best remains 9906.

Both linear blend rates failed to transfer the 12.9 gait into 13.99.
A finite single-shot bridge (17228) ended at RMS 0.080 for 12 commands
and failed under subsequent tracking. The 24-command solve stopped
after three objective evaluations. Sparse collocation (17229) reduced
its local transition residual to 0.0080 or 0.0042, but uninterrupted
feedback replay missed the terminal state and all branches collapsed.
A 53 ms geometric check reduced the phase-six touchdown feature error
from 1.34 to 0.40 using two bounded torque pulses. The full state moved
farther from the target and the capture failed. In this trial, matching
those five touchdown coordinates was insufficient for a handoff.

Job 17232 polishes the finite bridge through its actual feedback loop.
Job 17234 separately tests whether the 13.99 gait's own contact branch
extends to lower speeds that are easier to reach or higher stable speeds.
Both use priority −10 and declared parallel limit 3. The exploratory
oscillator and guarded-entry results are visible in the native TensorWatch
comparison runs. The held-out blocks remain unchanged.


A 40 ms check tested four consecutive six-decision corrections, each
using native sensitivities at the state actually reached. The first
stride retained 12.91 reward per decision but hardly raised forward
speed. Later corrections lost speed and posture. The result gives a
second failure mode beyond a large single transition: a small
progression can still leave the contact branch after its first stride.

The measured twelve-decision branch continues downward at 13.66, 13.31,
12.91, 12.51, 12.02, 11.54, 11.05, 10.55, 10.02, 9.52, and 9.03 local
return per decision. Each accepted state passed a longer hold from
all twelve restored phases. Its upper verified pace is 14.23.
These paces are distinct from ordinary-reset episodic return.

The equal-speed join (17237) failed before it reached the new branch
from all twelve starting phases. No twelve-phase reset artifact was
promoted. The prepared loader now validates its phase count to prevent
a six-phase loader silently accepting a twelve-phase program.

Job 17241 evaluates the autonomous 9.03-to-14.23 program for 32 ordinary
full-length resets, with matched frozen source mean and mode comparisons.
It reads raw observations, uses its full bounded torque authority, and
has no PPO fallback. Job 17242 tests smaller downward continuations
after the direct 9.03-to-8.0 attempt collapsed. Both are bounded
priority −10 jobs with declared parallel limit 3.

Native scalar comparison runs expose actual episode means under
`charts/episodic_return` and their SEM under `eval/return_sem`.
Local per-decision orbit diagnostics remain separately labelled.

The autonomous-reset acquisition check (36 ms, 120 decisions on one
exploratory reset) failed for both clocked and pose-selected initial
phase. A separate source-free Cartesian launch prototype then tested
support-force programming, committed swing, inverse-kinematic swing,
retained stance springs, and floating-base inverse dynamics. Each
120-decision diagnostic took 15–28 ms. Several variants maintained
bounded pitch and low forward motion, but none accelerated toward the
running branch. The queued 16-reset Cartesian benchmark was cancelled
before start (17248) because these diagnostics did not justify it.
The geometry-based prototype uses CPU scratch-model Jacobians, and its
inference cost is not comparable to the existing fused CUDA actor.

Actual full-reset measurements remain queued as 17241. Local branch
descent and period-adjusted contact continuations are queued as 17242
and 17245. They are serialized and retain priority −10.

### Full-reset outcome and high-speed model checks

The autonomous branch averaged −724 over 32 full episodes on seeds
616256–616287 (17241). Frozen source mean scored 9321 and mode 9163
on that same block. The lower-frequency-independent 8.6 continuation
failed, as did the 14-decision slower stride (17242, 17245).

The plant-derived reciprocal spring mode moved mostly backward.
Adding torso stabilization bounded its pitch but did not create forward
locomotion. A non-reciprocal two-coordinate foot ellipse maintained
backward motion. Seven physically interpreted parameters were then
programmed from native sensitivities on four calibration resets.
On 32 independent exploratory resets (17258), the derived ellipse
scored −1192 and the programmed version −20. The parameter solve
shrunk the movement instead of finding a useful gait. These actual
full-reset results are in native `charts/episodic_return` series.

Time compression from twelve to ten decisions achieved a nominal 16.31
but failed continuous tracking (17260). Soft-contact design homotopy
reached nominal 20 and returned to default contact parameters (17261).
Its native restored-state tracking failed. Removing design priors
and using an exact trust-region solve did not close the high-speed
trajectory (17262). None is a 20k benchmark performer.

A 1.4 ms causal check zeroed and synchronized `qacc_warmstart` at
each of twelve native transitions. Effects on normalized successors
were at most 6.5e−16. Solver memory is not the cause of this candidate's
closure failure. The derivative audit (17263) instead found that the
2e−4 central perturbation predicts a correction that increases native
error even when reduced to a 1e−5 step. A 1e−6 derivative perturbation
matches tiny native changes to about 0.2% relative error at 1e−5
and 0.011% at 1e−7 (17264). The corrected derivative and centered
trust-region coordinates still reached a contact-boundary stall with
cycle RMS 0.02353 (17265). This identifies a model-locality failure
without establishing a successful high-speed cycle.

Job 17267 tests the separate 9.03-to-14.23 branch on source states
naturally reached in sixteen exploratory resets. The first attempt,
17266, failed because the capture callback tried to stack an empty
selection. The guarded retry preserves the prescribed seeds and
selection rule. Its branch results will remain distinct from
full-reset scores.

### Exact native inverse dynamics

The 0.73 ms discrete inverse audit reconstructs actual generalized actuator
forces at eight native substeps, including impacts, to about 1.4e−11.
The maximum discrepancy without implicit-damping correction was about
6095 in mixed generalized-force coordinates. Translational coordinates
carry N and hinges carry N·m.

The exact discrete inverse cycle program (17271) reconstructs the measured
seed, then solves periodic kinematics and held bounded torques. Its
14.5 m/s candidate closed natively at RMS 0.00029. A larger 15.5 m/s
step left residual 0.0022 and failed native continuity.

Adaptive steps (17272) yielded local feedback paces up to 14,536 per
1,000 decisions. Native settling and all-twelve-phase 720-decision
holds confirmed 14,535.9 pace with recurrence RMS 7.9e−7 (17274).
The higher 14,689 candidate failed this confirmation (17273), including
when its feedback used smaller derivative perturbations (17275).
The confirmed pace improves on the previous 14,230 local result.
Ordinary-reset best performance is still 9906.

The force constraints reconstruct a captured feasible source trajectory
to about 2e−10 before synthesis (17276). Direct endpoint constraints
still did not find an acquisition bridge. Gradually moving the terminal
boundary toward the new branch also failed native replay (17278).
The next bounded solve (17281) eliminates nearly-fixed boundary
variables, removes trajectory priors, and tightens the sparse linear
solve so the objective is physical feasibility alone. The source
trajectory is a feasible starting point. It is not an architectural
constraint on the optimized bridge.

### Restart continuation: current evidence

The deployment scope is now explicit: fixed programmed weights and activation
rules, without a runtime simulator, optimizer or trajectory planner. The
online-planned v5/v6 results below are retained as diagnostics and **do not
qualify as pure weight-programming endpoints**. The prior 9905.52 artifact uses
fixed tensors and program state without online physics. New stateless circuits
and explicitly recurrent circuits are reported separately; none has reached
20–30k from a reset.

The user's subsequent challenge exposes a further distinction: absence of an
online optimizer is not sufficient evidence of pure weight programming. The
rotary circuits contain hand-written geometry, foot selection and force
allocation in their forward graph. They are fixed analytic controllers, and
should not be presented as a demonstrated weight-only locomotion solution.
The directly programmed concentration change is an actual neural parameter
edit, but improves sampling around an existing gait rather than creating a
new high-scoring gait. The project has not delivered a pure weight-programmed
20–30k performer.

The best large held-out full-reset endpoint remains **9905.52** over 160 resets.
The continuation has not produced a 20–30k controller. Its first full-reset experiment (17330) scored
**9459.30 ± 66.31** over eight exploratory episodes, exactly matching its frozen
source because the entry gate never fired. These actual scores are published
under native `charts/episodic_return` comparison runs for seeds 617088–617095.

Job **17393** measured **11528.44 ± 307.84 SEM** over eight exploratory full
1000-decision resets, compared with **9459.30 ± 66.31** for the deterministic
source. Seven episodes entered the programmed gait; the eighth stayed with
the source. This is a provisional small-block improvement, not a replacement
held-out endpoint. The matched previous-best comparison, job **17394**, scored
**9812.30 ± 253.96**. The paired candidate gain over that comparator was
**1716.14**, bootstrap 95% interval **[1011.81, 2303.54]**.

The candidate uses a finite-precision hybrid program, a corrected observation
gate, and public-observation reconstruction of its planning state. Its 20.93 s
evaluation included 19.19 s of entry planning, so this version does not meet the
cheap-inference objective. Accepted entry arrays are saved in
`native_program_reset_v5_entries.npz`. Job 17391 failed on an excessively strict
absolute torque-QP tolerance; version 5 uses a scale-aware KKT check. Its
maximum relative KKT residual was 7.09e−15. Job 17392 was consequently skipped.
Jobs 17369 and 17378 were cancelled/skipped before either started, to replace
the simulator-clone warm-start helper with this observation-only version.
No full-reset result is inferred from restored-state motion tests. No fresh held-out
endpoint has been used in this continuation. The previous endpoint used seed
800000; later confirmations must reserve a genuinely unused block.

#### Cheap execution and acquisition coverage

The fused native hybrid CUDA kernel passed action, state-error, age and flag
parity across waiting, entry, hybrid and terminal phases at batches 8 and 16.
Maximum action error was 1.79e−7. Measured graph latency was 102–142 µs in the
terminal phase, versus 332–346 µs for the reference hybrid implementation;
the frozen source was 97–101 µs in those measurements. These are separate
shared-machine timing observations, not an exact subtraction of kernel cost.

Job **17403** reused the seven accepted entry programs with native public-model
verification. It reproduced **11528.41** on their calibration resets in 1.43 s
including certificates; each isolated certificate took about 8–10 ms. On new
exploratory resets 617216–617223, job **17404** accepted no entries and scored
**9513.93 ± 60.23**, identical to its source. The saved entries therefore do not
establish general acquisition coverage. A 139 ms bounded tape repair and an
85 ms route-cut-in probe also failed at one off-library observation; route
positive controls passed. These failures argue against simply adding more
distance-gated copies of the same local controller.

Job **17405** completed the adaptive planner on that new exploratory block:
**10054.18 ± 1022.40** versus source **9513.93 ± 60.23**. Five episodes improved,
two stayed with the source, and one collapsed to **3233.51**. Its paired interval
included no gain. A 48.4 ms native audit reproduced the negative case and a
positive control: both acquisition programs tracked their saved FP32 paths,
but the negative case later diverged in the stage 2→4 hybrid bridge. A small
terminal acquisition error was therefore insufficient to certify the whole
program.

Version 6 checks each newly planned entry through the entire hybrid program
and 96 final-gait decisions before handing over control. It uses only the
public observation and scratch native dynamics. The predeclared certificate
margins remain unchanged. Job **17455**, priority −10, parallel limit 3, measured
**10850.12 ± 357.39** on the same eight exploratory resets. The paired gain over
source was **1336.19**, 95% interval **[560.52, 2015.83]**. The unsafe handoff was
rejected; its actual return became **9601.08**. The other seven returns matched
version 5 exactly. Six certificates cost **49.94 ms** total, but entry planning
still cost **27.36 s** and the full candidate evaluation **32.68 s**. This fixes a
demonstrated failure without establishing general basin coverage or cheap
adaptive planning. These are already-used exploratory seeds, not a held-out
confirmation.

#### Capturing the separate running branch

Native forward trajectory programming resolved one acquisition failure. It
uses actual simulator rollouts, raw-coordinate 1e−6 derivatives, bounded motor
QPs, and nonlinear line search. Intermediate poses and rotations are free.
It does not introduce free-state continuity defects.

From one naturally reached source state, six decisions reduced terminal RMS
to 0.0354 (17313), but native tracking failed (17314). Another optimization
reached 0.0182 and still failed tracking (17315). A subsequent six-decision
correction reached 0.00000217 RMS and held the 9.0294-per-decision gait for
720 uninterrupted decisions (17317). These are captured-state results.

Explicit native transitions joined the verified speed stages through 14.2305
pace (17318–17319). The resulting 144-decision program was only nominally
successful: action rounding, observation rounding, weight rounding, or a
normalized state perturbation of 1e−5 each caused collapse. Fresh whole-path
tracking LQR and exact bounded QP feedback also failed. Changing numerical
precision alone would not address this sensitivity.

Short intervals of actual captured-gait feedback between transitions produced
a different program. Job 17364 reached stage 4 through a 30-decision prefix:
six bridge decisions, twelve feedback-controlled gait decisions, and twelve
new bridge decisions from the actual unsettled state. Its entire FP32 prefix
and one specified initial perturbation of scale 1e−4 both passed the final hold.

Jobs **17365–17366** extended and verified a **102-decision hybrid prefix**.
It reaches stage 8, phase 5, and holds **12.90937** reward per decision over the
subsequent 720-decision check. Maximum perturbed prefix error was 0.00667 RMS.
Both direct stage 8→10 and fallback 8→9 failed their bounded attempts. The
perturbation check covers one recorded direction, not an arbitrary noise ball.

The usable local artifact is
`benchmarks/weight_programming_sol61/native_short_dwell_ladder_v1.npz`.
Its `program_opcode` selects signed bridge feedback or the existing five-step
projected gait feedback. All policy arrays are FP32. It stores source/target
phases, per-decision paths, torques and matrices, terminal stage/phase, and the
continuous native history. The deployment experiment is
`analysis/weight_programming_sol61/native_program_reset_v6.py`.

Its frozen PPO actor supplies launch behavior. A public-model planning burst
captures stage 0 from actual observations; the compiled hybrid program then
takes over, without source fallback after entry. Planning latency and dynamic
entry-program storage are reported separately. The fused library reduces
execution latency but has not solved acquisition.

The source-only gate audit (17345) separated two defects. Among the same eight
source episodes, dense nearest-template distances ranged from 0.1198 to 0.2041;
sampling only every twelve decisions missed both states below the old 0.15
gate. Six episodes never passed that distance threshold even with dense
sampling. Version 3 evaluates every decision, uses the exploratory 0.23 gate,
and permits a second attempt only at a materially closer observed state.

#### Higher-speed and alternative-motion diagnostics

The interrupted passive rolling result had completed before restart. Its
neutral flexible seed completed only 0.008 turns, and the one nonzero pulse
removed 22 J. This does not rule out active rolling. New body-angle and
joint-event cams derived from an actual source-free powered roll completed
about 1.5 turns, then stalled. Neither justified a full-reset benchmark.
Their large joint-shape closure seam remains unresolved.

A 14 ms contact-compatible velocity lift reduced braking at actual touchdown
states restored to 20 m/s. This supplies possible contact geometry, not a
reachable gait. The residual energy budget includes numerical integration
error and must not be read as pure impact dissipation.

The native closed-cycle adjoint matched a small perturbation's measured slope
to 0.49%. A 1e−3 step collapsed; a 1e−4 step remained periodic. Slow ramping also
lost the fixed-controller branch, so abrupt entry alone did not explain the
failure. Recentring and six accepted continuation steps reached **14.540303
pace**, including FP32 replay, a gain of about four points per 1000 decisions.
Further feedback synthesis crossed a derivative-locality boundary and failed.
The saved accepted controller remains distinct from that failed new gain.

The low-bounce cadence audit tests whether faster strides can retain useful
centroidal accelerations by reducing position oscillations. Preserving every
original swing-foot path made faster seeds unreachable; relaxing unloaded feet
removed that artificial workspace restriction. A stance-only COM construction
then exposed excessive joint excursions and unintended ground contacts.

Eight bounded analytic steps (100.6 ms) reduced the smooth eight-decision seed's
geometry cost from 13943 to 18.44. Stance error is 1.13 mm, clearance violation
3.79 mm, nominal joint-range excess 0.034 rad, and mean COM lowering 4.8 cm.
This remains a dynamically infeasible seed: contact velocity and wrench errors
are large. The momentum audit also shows that shrinking torso pitch does not
shrink total angular momentum when faster limbs dominate. The generic queued
seed solve (17382) was cancelled before starting; no duplicate solve ran.
No 20k performance follows from this kinematic construction.

The subsequent native force-closure formulation removes the kinematic pose
priors. All 40 native-substep positions are free, apart from root-x gauge and
the specified 22.31 m/s displacement per cycle. Discrete velocities and
accelerations follow exactly from adjacent positions. Held motor commands
are eliminated as clipped means of the native inverse-dynamics requirements.
A noncyclic source trajectory reconstructs native forces within 2e−9.
The first three bounded calculations reduced normalized force RMS from
47.23 to **1.20787**. This is still far from a dynamically feasible cycle.

The last rejected Newton proposal was a local descent direction: a 1e−4 step
reduced actual cost by 0.04203, matching its linear prediction. Larger steps
introduced a front-foot contact at native phase 0. Thus the old finite
backtracking floor cannot establish stationarity or a speed limit. Contact
mode restoration is being tested separately; no high-speed forward gait or
full-reset score is claimed from inverse residual reduction.

The contact restoration crossed that barrier and reduced force RMS to 1.14180
in 121.9 ms; unconstrained continuation reached 1.12399 in 241.4 ms. A complete
Fourier coordinate basis then improved the trust metric slightly, to 1.12096.
These candidates remain infeasible. Independent review found no defect in the
current zero-winding discrete dynamics, but flagged loss of nonzero-winding
metadata in older continuations and the limited contact-mode diagnostics.

The next-position formulation instead measures actual native one-step pose
defects, with bounded held torques optimized jointly. Its noncyclic positive
control reproduces source positions within 9.44e−16. Schur elimination and BVLS
give checked torque steps; physical-coordinate directional derivatives are
checked before accepting native nonlinear descent. Lower pose defect need not
mean lower inverse-force error away from feasibility. Neither is a gait score.

Keeping the original 0.6 s period and lifting speed to 22.31 m/s produced a much
better seed than compressing cadence. Two bounded calculations reached
normalized next-position RMS **0.000868**. A 9.5 ms contact audit identified the
remaining mechanism: all support impulse came from forward-sliding feet, with
normal-weighted slip **+6.15 m/s** and mean horizontal ground force **−41.40 N**.
The original gait's mean horizontal ground force was **−0.29 N**. A local solver
on this saturated friction branch can reduce joint defects while retaining
net braking.

The contact-timed seed accelerates source shape phase during loaded stance and
slows it in flight, preserving total period while allowing a longer stride.
Its 3.4 ms construction restored nearly balanced horizontal impulse: mean
ground force **−0.80 N**, weighted slip **−1.14 m/s**. This seed is dynamically
infeasible; gravity and retiming torques still need closure. Two subsequent
bounded calculations reduced its next-position RMS from **0.04378** to
**0.002819**, and a third reached **0.001858**. No forward-stable 22.31 m/s
controller has been demonstrated.

Four global linear-momentum restoration steps reduced the normalized cycle
momentum residual from **0.25637** to **0.01180** in 170.3 ms, while pose defect
increased to **0.005894**. Actual pre-step horizontal ground force remained
**−20.05 N**. Finite Euler steps do not conserve physical COM momentum exactly:
their discrete momentum change includes integration drift. Thus the contact
audit identifies braking, but that force alone cannot disprove a native
periodic gait. The new equality is redundant at exact state closure; its
partial satisfaction is not proof of balanced external impulse.

An affine periodic controller tested whether feedback could stabilize a
nearby gait before exact collocation closure. The linear Floquet radius was
0.458, but actual FP32 bounded feedback collapsed within seven decisions.
Five projected torque iterations had substantial KKT error. Replaying exactly
the same controller with an accurate motor QP also collapsed, despite KKT
residual below 2e−15. The first-step actual/model discrepancy was 0.125
normalized RMS from the exact reference state: the required affine correction
was already outside the model's local neighborhood. Neither Floquet stability
nor a small native-substep pose defect established usable control.

Decision-node closure instead uses actual five-native-step control intervals,
with all observed positions and velocities free and an explicit native
displacement constraint. This removes hidden intermediate collocation defects
from the interval that the controller must actually execute. Two bounded
calculations reduced its normalized transition defect **0.06375 → 0.03885 →
0.02234**, while measured independent-segment speed reached **22.30990 m/s**.
The second stopped on an 11% directional derivative mismatch, retaining the
last accepted state. The 7.2 ms audit found a 1e−6 m root-height perturbation
crossing first-substep front-foot contact at a nominal 0.655 µm gap. A 1e−7 m
perturbation restored the directional prediction below 1e−6 relative error.
Automatic phase-local refinement restored derivatives twice but approached
the same barrier with negligible objective progress. A separate explicitly
contact-active restoration also failed to beat the original point, which was
retained. This diagnoses this local branch, not a physical speed limit.
Independent segments are not an executable trajectory or episodic return.

Winding-aware native closure now preserves an integer torso-rotation seam.
Its cyclic-relabel and global 2π identities passed below 9e−15 on an actual
winding-one seed. The seed had exact geometric closure over 0.3 s and a freely
chosen 6.693 m displacement, but failed physics badly: 17/30 phases required
downward ground force, and joint damping work exceeded the bounded motor-work
upper bound. Those failures reject this repaired powered-roll shape and timing,
not full-rotation locomotion. A separate source-free radial-support construction
avoids inheriting its large joint-motion cost.

#### Source-free centrifugal support circuits

The new construction keeps six body-frame joint angles constant during
rotation. Exact COM freefall separates joint shape maintenance from gravity;
native inverse dynamics verifies negligible unactuated force and the identity
`u_air = A * omega² + B`. This is twelve programmed coefficients, with no PPO
input. Constant joint shape has zero ideal joint damping and motor work; it
cannot by itself replace dissipative contact losses.

The first feasible shape has rear/front support radii **1.0620 / 0.9901 m** and
fits motor bounds at **20.944 rad/s**. Its ballistic support events have positive
impulses and pass sampled capsule clearance. Air feasibility does not establish
impact recovery: estimated joint-velocity kicks reach 18 rad/s. A later shape
restoration improved the front radius to **1.0308 m** while preserving air motor
feasibility; its compatibility with opposite slip signs permits forward speeds
**21.488–22.281 m/s**. This is an analytic interval, not a measured running speed.

An uninterrupted restored-state native replay of the original twelve-weight
rule rotated **6.32 turns**, then stopped. Adding the six exact native viscous
compensation coefficients extended that to **10.80 turns**. It delivered
**839 J** of motor work but lost **3369 J** through measured Euler joint damping;
late reward remained negative. Both completed 720 decisions in under 100 ms.
The initial 22.31 m/s state is restored, not acquired from a reset.

A predictive-work prototype then exposed an action-response error. It used
joint displacement forecast under the base action to request replacement work
under a changed action. Before contact, the forecast had only 9.65e−6 J of held
work authority, yet the altered command produced 166 J. The resulting policy
largely excited lossy internal motion. Its 164/180-decision partial replay is
explicitly marked as budget-limited; neither its positive late pace nor its
turn count is an episodic-return result. Future probes must model how changed
actions alter displacement and distinguish coherent body motion from joint
energy.

#### Fixed circuits after the runtime constraint clarification

The observation-only spoke circuits use frozen coefficients, arithmetic and
activations. A 42-scalar version adds first/second-harmonic body-angle features
to the original angular-speed and joint-velocity features. Its phase weights
are synthesized offline against full native cycle equations; the deployed
forward function has no model calls or external phase clock. Actual accepted
weight updates improved one-cycle residuals, but the best tested continuation
still rotated only **13.79 turns**, then stopped. These restored-state probes
are not full-reset scores.

An exact mechanical feature compiler also writes fixed trig-network weights
directly from masses and orientation offsets, without fitting. Its 21 relative
joint-angle frequencies give 43 features and seven centroidal connection
outputs. FP64 momentum error was below 3e−13 on 726 checks; FP32 error was
2.92e−5. This is a deployed arithmetic circuit, not an online physics query.
Using its current-inertia gradient in the torque head did not sustain motion;
feature correctness alone did not solve the contact-energy problem.

A larger fixed activation circuit compiles foot/COM geometry and momentum,
then applies gated stance and swing torque heads. It contains 1651 fixed scalar
entries, 608 nonzero, with no learned parameters or runtime model calls. Its
first bounded NumPy run was partial and exposed a capsule-radius omission in
the target height. Version 2 corrects that constant and emits a C mirror of the
same arithmetic graph. NumPy/C maximum action difference on 128 recorded states
was 2.32e−6, not bit-exact parity.

The **complete seed-1, 1000-decision reset** then scored **−292.81**: forward
reward **57.27**, control cost **−350.08**. It moved only 2.86 m and barely
rotated. The C actor took 2.18 µs median; actual episode execution took 93.02 ms.
Preparation took 775 ms and the invocation through artifact output 899 ms, so
93 ms is not an end-to-end cold-start claim. The actual completed score is
published under native `charts/episodic_return`; the partial attempts are not.
This is a failed policy, despite fast and purely fixed-weight execution.

Three small contact readouts have since been compiled offline from actual
native action-to-body-momentum responses. Their rotary-contact validation is
local, with about 0.15% error; the standing case has 16% error. Replacing the
load-based torque head with these fixed readout weights is a hypothesis being
tested, not an established explanation of the stationary failure.

The completed decoder-policy test scored **−318.71** on the same development
reset. Its standing expert dominated 99.3% of actions and extrapolated far
beyond the local requests used to validate the readout. An offline bounded
decoder audit improved its linear prediction but had mixed native transfer;
that audit does not justify claiming an improved launch policy.

A contact-aligned positive-work activation supplied **1409.99 J** of additional
net motor work on its new trajectory but still scored **−312.97**. Useful body
energy fell rather than increasing. Although the requested rank-one torque has
nonnegative instantaneous power, actuator clipping reversed its marginal
power on 5.4% of decisions; held actions introduce another mismatch. The
complete failed score is published. A three-neuron recurrent pressure circuit
then tested support/recovery ordering; its evaluation remained partial at 195
decisions, so it has no published episodic return.

The smallest active-elasticity circuit is only six weights:
`u_j = tanh((2 D_j / gear_j) * joint_velocity_j)`. Its complete development reset
scored **5.69** despite roughly **96.9 kJ** of motor work. A restored high-speed
replay rotated 13.33 turns, then lost its useful momentum. These failures show
that supplying joint energy is insufficient in these circuits; they do not
establish which new coordination mechanism will reach the target.

#### Numerical integrity and logging

The early handwritten periodic torque QP failed KKT checks for correlated
constraints. Cholesky-transformed BVLS replaces it; a 100-case numerical check
reached maximum KKT residual 1.74e−14. The planner uses the same accurate
active-set solution to select the free feedback coordinates.

`native_forward_transfer_v2.json` contains aliased per-attempt iteration
histories. Do not use those histories. Its independently saved endpoints,
costs, RMS and commands remain usable; the `_integrity.json` sidecar records
this limitation. Version 3 copies each history and wraps terminal torso pitch.

Partial native trajectories are published under diagnostic tags, never as
`charts/episodic_return`. Restored-state pace is expressed on a 1000-decision
scale only when explicitly labelled as pace. Every queued continuation job
uses priority −10 and declared parallel limit 3. CPU-only physical microprobes
report their measured native computation time separately from import overhead.
