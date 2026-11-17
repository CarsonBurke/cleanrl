# Stream AC(lambda)-RTU v1 results, 2026-11-01

**Scope: within-stack evidence only.** These runs use a separate tanh/LayerNorm, RTU32, Gaussian, ObGD, one-env stack. They are not a Stream AC version of SepClip and do not answer the SepClip question. 16213 `stream_ac_v1_masked_off` was cancelled at 290k on request and is not evidence. No further runs in this stack.

One seed (seed 1) on HalfCheetah-v4. Nothing here establishes a ranking between close arms, a learning advantage for any device, or anything about Hopper or Walker2d.

Trainer: `cleanrl/ppo_continuous_action_rtu_stream_ac_v1.py`. Tests: `tests/test_rtu_stream_ac_v1.py`. Diagnostics: `device_parity.py` and `memory_diagnostic.py` in this directory.

## What is true streaming and what deviates

True streaming: one environment, one parameter update after every environment step, eligibility traces, ObGD, no replay, rollout, epochs or Adam. The update follows Farr Alg. 2. Elsayed v2's ObGD (Alg. 3) was checked against the PDF and agrees with the design.

Deviations from Farr:
- 32 complex units with input dimension 16, not 192 (per the design, for cost).
- Trace reset on truncation as well as termination. Farr's Alg. 2 only names termination.
- Peek at `v(S_{t+1})` from h_t under w_t. Alg. 2 does not specify this.
- 90% sparse init is also applied to W, drawn per output unit.
- Non-affine LayerNorm. Farr does not state whether it is affine; this choice comes from memory of the stream-x code and was not checked against it.
- The observation mask is pure velocities, from v4. The reference audit (`docs/stream-ac-reference-audit-20261101.md`, another agent's) flags that this may not be Farr's mask, so the masked arms may not be Farr's task.

Normalizers clip at 10, and the reward trace does not reset on truncation.

## Tests

Job 16195: 35 passed. Job 16191 had failed one test, FP32 compiled-versus-eager on CUDA. The test was then changed to FP64, where the gap at step 149 is at most 2e-10. The FP32 gap is explained by the parity section below, not by a graph bug.

## Step cost

Jobs 16196 (CUDA) and 16197 (CPU), 100k steps, 1 env, compiled, loaded box.

| Device | SPS | env span (includes the action read on CUDA) | rollout | update |
|---|---|---|---|---|
| CUDA | 4600-5400 | 121-151 us | 11-12 us | 49-52 us |
| CPU, single thread | 7500-7700 | 36-38 us | 6-7 us | 85-88 us |

CUDA reached about 3.45M steps in 15 min with two jobs running, and 6488 SPS at the end of S3. No host exception was needed. The design's 1.05-1.83 ms GPU estimate did not hold, because gradients are hand-derived and one graph runs per step. CPU is about 1.5x faster than CUDA here; the runs stayed on CUDA per the repo rule.

## Learning

**S1 and S2 are truncated.** They hit the 900 s limit at 3.47M and 3.44M of a requested 4M (mlq state failed, logs intact). S3 was resubmitted at 3.2M after its first submission was skipped, and it finished.

Mean of the last 20 episodes at each step, seed 1. S3 was not in the original arm list; it is the design's unmasked arm, run because the B arms are unmasked.

| Arm | Job | Obs | @500k | @1M | @1.5M | @2M | @3M | Last-20 | Steps | Wall to 2M |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 rtrl | 16198 | masked | 1044 | 1306 | 1751 | 1840 | 2227 | 2227 | 3.47M | 8.6 min |
| S2 onestep | 16199 | masked | 923 | 1348 | 1588 | 1735 | 1799 | 1870 | 3.44M | 8.7 min |
| S3 rtrl | 16204 | unmasked | 1630 | 1771 | 2030 | 2485 | 2877 | 3127 | 3.2M | 6.6 min |
| rtuaudit_B_off | existing | unmasked | 667 | 2792 | 4068 | 4721 | 5937 | 8516 | 8M | 1.4 min |
| rtuaudit_B_critic | existing | unmasked | 885 | 2973 | 4204 | 5147 | not read | 9674 | 8M | 0.8 min |
| rtu_rtrl_v1_maskp_rtrl | existing | masked | 775 | 1996 | | 3058 | | 4738 | 8M | |

Wall times are measured from the first episode, on different box loads, so they are indicative only.

- Unmasked: S3 leads B at 500k and trails from 1M, by 2236-3060 at 2M-3M. These comparisons change the update rule, stack and policy family together, so it is a package difference that cannot be attributed to streaming.
- S1 against S2: 105 at 2M and 427 at 3M. S2 leads at 1M. One pair per arm sets no threshold, and both arms carry h, so this compares credit only. Unresolved, not "no effect".

## Device parity

Job 16203. Verdict: **(a) numerical trajectory divergence**, not a backend bug and not incomparable runs.

Prompted by final episode return 790 (16196, CUDA) against 244 (16197, CPU) at the same 100k config. Those are single episodes from one seed, and this is no evidence of a CUDA learning advantage.

Shared between the trainers, bitwise: initial parameters (built on CPU, then moved), PCG64 host noise, env reset plus 500 same-action steps. Same-device repeats on CUDA were bitwise identical, and a CPU replay reproduced the recording's actions.

Not shared at the op level:
- FP32 exp, tanh, cos, sin and sqrt differ between CPU and CUDA on 15-30% of inputs, by at most 2 ulp.
- Fused multiply-add appears in CUDA compiled code only (residual -1.49e-8 against 0).
- Denormals are preserved on both. TF32 is off.

Open-loop results on one fixed recorded sequence of 6000 steps, with no environment feedback:
- First gaps are rounding sized: at most 3.2 eps at step 0 and at most 8.2 eps at step 1, in both FP32 and FP64.
- The action gap passes 1024 eps at step 83-96 in both precisions, so growth tracks eps rather than a fixed quantity. FP32 reaches 8e-4 at step 100, against 7e-14 to 1e-12 for FP64.
- Action gap doubling time is about 16-22 steps across CPU-CUDA pairs during onset, then it saturates near 0.02-0.07. Fitted rates depend on the segment, so treat them as rough.
- theta_pi saturates near 0.03-0.08 relative.
- The critic does not amplify: theta_v stays at about 1e-6 in FP32 (largest one-step jump x1.2) under fixed inputs.
- No sign(delta) or ObGD branch flip occurred in any pair. The discontinuity check was computed on theta_v only; for theta_pi and action the evidence is the checkpoints and first-crossing steps.
- Compiled against eager on the same device diverges the same way, so this is not specific to the device.

Closed-loop, 16196 and 16197 already differ at the first episode: -326 against -319.

Not resolved: why the actor amplifies rounding while the critic does not. Whether devices differ in distribution would need seeds, which this task excludes.

## Why timescales do not move

Job 16205: S1 config, 500k steps, 1953 sampled updates. S1-S3 logs for the long horizon. Timescale tau = 1/nu, in steps.

Measured:
- Quantiles barely move. Actor init p10/p50/p90/max 0.91/2.69/10.36/37.5, final at 500k 0.91/2.68/10.34/37.2. Critic init 0.72/2.64/10.07/20.1, final 0.72/2.64/10.06/20.1. Median at about 3.3M: actor 2.62, critic 2.54.
- Max |drift nu_log| at 500k is 0.010 (actor) and 0.024 (critic), with mean signed drift about 0 (+0.0008, -0.0003).
- ObGD is always on its clipped branch: `over` = 1.00 at every logged point in S1 and S2, with M in the hundreds to thousands. So `||dtheta||_1 = |delta| / (kappa delta_bar)`. The logged critic step equals logged |delta| (0.0149 and 0.0149), giving a mean L1 budget of about 0.014 (actor) and 0.021 (critic) per step across about 7800 entries.
- nu_log gets 0.07-0.08% of that step. Per entry that is about 3.5-4x below head_w (actor 2.2e-5 against 7.9e-5 share per entry). Per-unit |dnu_log| per step is 7e-8 to 7e-7.
- Coherence (net drift over summed sampled |step|) is 0.003-0.044, so nu walks more than it climbs.
- rms|h| does not scale with tau over the range present: actor 0.22, 0.34, 0.35 and critic 0.29, 0.32, 0.20 for bins [0,2), [2,8), [8,64). rms|S_nu| and rms|g_nu| show no consistent penalty for longer units either, except the critic's top bin, where g_nu is about 3-6x lower.

Inferred:
- nu is limited by a small shared L1 step spread over thousands of entries, combined with low gradient coherence. The per-entry deficit relative to other weights is only about 4x, so "nu specifically starved" is too strong.
- A 1/(1-rho) gain penalty is not supported up to tau about 37. Longer units do not exist here, so it was not tested above that.

Not tested: LayerNorm saturation directly, the effect of the eligibility horizon (gamma lambda = 0.792, about 5 steps) on nu credit, and state retention or impulse response. Those were to be v2 metrics. The hold stopped new arms and the trainer is unchanged.

## Task memory demand

Same job, last 30000 steps of the 500k policy. Held-out ridge R2 from k stacked masked observations:

| k | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| velocity | 0.174 | 0.810 | 0.875 | 0.888 | 0.893 | 0.894 | 0.894 | 0.893 |
| return-to-go, positions | 0.037 | 0.050 | 0.070 | 0.083 | 0.116 | 0.139 | 0.143 | 0.132 |
| return-to-go, full obs + stack | 0.111 | 0.121 | 0.132 | 0.140 | 0.159 | 0.172 | 0.172 | 0.161 |

Velocity demand is 2-3 steps, saturated by about 8. Linear return-to-go gain stops by about 16, at low absolute R2. The existing timescale range (p90 about 10, max 20-37) spans this measured demand, so median 2.6 is **not** shown to be inadequate on this task. No long-horizon arm was run.

Limits:
- Weak early policy, not the 3.4M policy (no checkpoints saved).
- Linear probes only, so nonlinear demand is not ruled out.
- The return target is noisy and low R2.
- Stacks ignore episode cuts.
- This demand is what a window of observations can recover. It is not a retention measure of h, and with random phases a slow unit is band-pass, not a plain average.
- It says nothing about Farr's mask if that differs.

## Boundaries, kept distinct

1. **Carry inside a continuing trajectory.** Streaming has no chunks. In the trainer, `clear` is called only from `update`, with `live = 1 - done`. No optimizer step clears h, S or z, because each update happens inside the same continuing trajectory. For comparison, v4 PPO carries h and S across rollout boundaries (`carry_*`, `start_re/im`), cleared only by the done flag, or by `reset_state` after warmup.
2. **Intra-episode credit.** Recurrent state h has its reach set by Lambda. RTRL sensitivity S has the same horizon as Lambda. TD eligibility z has gamma lambda 0.792, about 5 steps, on parameter credit. PPO arms use GAE instead of z.
3. **Across independent episodes.** Only parameters and normalizer statistics persist. `done` covers termination and time-limit autoreset (`terms or truncs`), which clears z, h and S after that step's update. Truncation still bootstraps from the true final observation. Farr Alg. 2 resets at termination; the truncation reset is the design's choice, because a new env state begins.

## Not resolved

- Why S3 trails batched arms from 1M; it cannot be attributed from these runs.
- Actor rounding amplification.
- S1 `staleness_pi` reads 1.0 at the first logged interval and falls to 0.14, against about 0.01 for S2 and the critic. It was not investigated. `eq3_entry_max_proxy` reached 1.01 on one sample, a proxy from consecutive gradients only.
- The reference-code audit is in progress and may change what the masked arms mean.
