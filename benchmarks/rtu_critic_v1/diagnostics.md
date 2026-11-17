# What the recurrent critic contributes in regime B

HalfCheetah-v4, seed 1, 8M steps. Analysis of saved TensorBoard scalars only; no job was run. Each arm is one run, so nothing here separates an effect from trajectory divergence.

- **C**: `rtuaudit_B_critic__1__1793560485`, job 16038, Markov actor, recurrent critic
- **O**: `rtuaudit_B_off__1__1793559535`, job 16005, control
- **R**: `rtuaudit_B_rtu__1__1793559535`, job 16006, recurrent actor and critic

**Answer:** C has a higher median return than O throughout and a higher explained variance from about 1M. C also has more collapsed episodes. The artifacts do not show that the critic's value error fell in absolute terms, that its memory matters, or that actor gradients were denoised. The last-20 lead of 1158 is mostly a window effect.

Definitions used below:

- T20 and T160: mean or median of the trailing 20 or 160 episodes with step <= S. T20 reproduces the verified numbers.
- Fall: an episode after 1M with return below 0.5 of the trailing-200 median. This is a descriptive label, not a noise bound.
- A fall rollout is one that holds any part of a fall episode: the rollout it ended in or the one before.
- Phases are step ranges. Gaps are C minus O unless stated.

## Return

All rows are measured from `charts/episodic_return`, except the frozen-policy row.

| Final-window gap, C minus O | Points |
|---|---|
| T20 mean, as reported | +1158 |
| T20 mean, O without its two lowest episodes (-184, 3785) | +412 |
| T20 median | +344 |
| T160 median | +334 |
| T160 mean | **-11** |
| Non-fall mean, 6-7.8M | +312 |
| Non-fall mean, 7.8M to end | +352 |

- **Falls cut both ways.** O's two falls land in the last 20. C has 15 falls in its last 196 episodes against O's 2, and none in its last 20.
- **C falls most often.** Falls from 6M on, of 1996 episodes: C 88, O 52, R 12. The order C > O > R holds with the cutoff at 0.3, 0.5, 0.7 and 0.8 of the median. The 5th percentile from 6M on is 5350 for C and 7961 for O.
- **Frozen policy.** C 9614 (std 306), O 8426 (std 2195), R 8849 (std 807), 16 episodes each, `ablation/full_return_*`. C's measured training fall rate would predict about one fall in 16 episodes (inferred), so this eval cannot settle the tail.

Timing of the lead, T160 median, measured:

| Step | 0.5M | 1M | 2M | 3.5M | 5M | 6M | 7M | 8M |
|---|---|---|---|---|---|---|---|---|
| C minus O | +154 | +310 | +427 | **+723** | +375 | +246 | +308 | +334 |
| C minus R | +150 | +963 | +897 | +804 | +488 | +522 | +535 | +511 |

- The lead is present from the 0.5M bin onward, in all 31 bins from 0.5M to 8M. It peaks at 3.5M and settles near +300. It does not come from the late plateau (measured).
- O needs about 0.5M more steps than C to reach the same T160 median at 3-6M, and C reaches O's final peak (9341) at 6.88M (measured).
- O never reaches C's levels from 7M. The learning rate is annealing to zero by then, so O may simply have run out of steps, and this is not evidence of a higher asymptote (inferred).

## Critic quality

| Median 1 - EV, `losses/explained_variance` (measured) | 1-2M | 2-4M | 4-6M | 6-8M |
|---|---|---|---|---|
| C | .031 | .022 | .018 | .017 |
| O | .048 | .063 | .028 | .038 |
| R | .079 | .080 | .069 | .073 |

**EV is not a clean measure of value error here.**

- Rollouts holding a fall have a quarter to a half of the clean-rollout residual in all three runs at 4-8M: fall against clean is C .016/.048, O .018/.074, R .037/.080 (measured). The gap is wider at 1-4M. Added target variance from the fall is the likely cause (inferred).
- C has more fall rollouts: 194 of 244 at 4-8M, against 153 for O and 84 for R (measured). Some of C's EV lead is therefore composition (inferred).
- The gap survives stratifying. C's clean-rollout residual is 0.65x O's at 4-8M and 0.47x at 1-4M, but fall rollouts show only about 0.88x (measured).
- It also survives matching on return. C's EV is above O's at 8 of 9 levels from 2000 to 9000, the exception being 2000 (measured). So higher return alone does not explain it.

**Absolute error is unresolved.**

- `losses/value_loss` is not lower for C: .0041 against .0019 at 1-2M, .0032 against .0018 at 2-4M, then level at .0033 and .0026 against .0034 and .0029 (measured medians). It is post-update, on the last minibatch, in normalized units.
- `diag_snr/critic_head_grad_rms`, taken before the update, is also no lower for C (measured).
- High EV with unchanged loss has two readings: larger target variance, or a smaller gap between fit on training data and prediction on the next rollout (inferred). No tag separates them: Var(returns), pre-update residual and advantage scale are not logged.
- Advantages and bootstraps have no direct tags, so any effect on them is **not measured**. The tail and truncation bootstraps use z in the code (v4:1411-1420), but their values are not logged.

**A recurrent critic is not sufficient for the EV gain.** R has the same critic branch and has worse EV than O at most phases and at 7 of 9 return levels (measured). Whether R's recurrent actor or its doubled early KL causes that is not established.

**Non-recurrent readings rise too.** `diag_info/actor_return_r2_hidden`, from an actor with no z, is .80 against .45 at 4-6M and .89 against .47 at 1-2M (measured, about 4-8 samples per phase, very noisy). So return predictability may rise because of the targets or the behaviour rather than the critic alone (inferred).

## Lead-lag

- **The return lead comes before the persistent EV lead.** In 262k bins the return gap is +173 at 0.52M and +244 at 0.79M, while EV is .920/.912 and .807/.899. EV stays ahead of O from about 1.05M, with brief exceptions (measured).
- EV is +.073 at iteration 2 and then mixed: +.031, +.028, -.012, +.030 (measured). These rollouts are not identical across arms, since episode returns diverge from step 33008.
- **Cross-correlation resolves no lag.** Using 8-rollout means of the log(1 - EV) gap against the return gap, r is about 0 at lags from -8 to +16 rollouts. It reaches .375 at 0.5-4M and .245 at 1-8M only at +32, the edge of the grid, against a circular-shift null of .31 and .22 (measured). With 45 correlations scanned, I do not count that as a lead.

## Actor

Measured; C against O by phase, except where noted.

- `grad/actor_preclip_norm`: +26% at 1-2M, +24% at 2-4M, then -10% at 4-8M.
- `diag_adam/actor_*_net_per_step_lr`: about equal, so actor travel did not change.
- `diag_kl/actor_full`: .060 against .040 at 2-4M, with one .17 outlier among few samples, and .019 against .020 at 6-8M. `losses/clipfrac` is within about .02 in every phase.
- `losses/entropy` is higher at matched return: -5.02 against -5.35 at 9000. Entropy coefficient is 0. A link between that and C's falls is untested (inferred).
- **Denoising is not supported.** `diag_snr/actor_first_cos_half` is .05 against .19 at 1-2M, the opposite direction, while the lead was growing. It is .085 against .008 at 4-6M and .072 against .076 at 6-8M. `diag_fresh/actor_head_update_descent_cos` is lower for C in every phase. Samples are few and single cosines are noisy, so this fails to show denoising; it does not rule it out.

## The cell

Measured from `rtu/critic_*` in C unless noted.

- **The gate opens early and then stops moving.** |gate| is .11 at 0.26M, .19 at 0.79M and .19-.20 afterwards. `branch_share` holds at about .108.
- **Branch share says little.** It is gated norm over mixed-direction norm, so it mostly restates the gate (inferred from v4:829-831). It is not output variance.
- **Output variance through the branch is not measured.** `diag_branch/*` exists only for a recurrent actor, and v4 rejects `--save-model` with recurrence (v4:1181), so there is no model to analyze and no GPU job was justified.
- **Memory stays near initialization.** `memory_p50` goes from 3.27 to 2.89 and `memory_max` from 57 to 46.
- **z adds little linear information about return.** `diag_info/critic_return_r2_hidden_z` minus `_hidden` is +.002, +.014, +.004 and +.027 from 1M onward. This is a linear probe, and it cannot rule out a nonlinear use of z.
- **Staleness and traces are milder than in R's critic.** `state_shift` is .045-.18 against .066-.21. `omega_trace_norm` is 59-148 against 207-330. `linearization_error` is .03-.11 against .04-.14.

## Actor recurrence and cost

- **C against R is the one cell with the same critic setting and a different actor.** The median lead is +1137 at 1.25M and about +500 from 5M, but the final T160 mean lead is only +139 and R has far fewer falls (measured). R's `diag_kl/actor_full` is .092 and .102 against C's .053 and .059 before 2M (measured). This supports "no actor recurrence cost" for median return, not for tail stability (inferred).
- **The run-level wall times are not model cost.** C took 191 s at 41.8k SPS and O took 298 s at 26.8k, but `timing/env_s` shows O under about 2.2x the load: .353 against .161 s (measured).
- **Load-matched cost.** C's env time, .1607 s, matches the 1M cost jobs: `rtuaudit_cost_B_off` .1609 and `rtuaudit_cost_B_rtu` .1621. Using those as a load proxy (inferred):

| Arm | Per-rollout total | Update | Traces | Median interval SPS |
|---|---|---|---|---|
| Control | .261 s | .042 s | | 57.9k |
| Critic only | .294 s (+13%) | .064 s | .007 s | 50.3k (-13%) |
| Both | .322 s (+24%) | .073 s | .013 s | 47.4k (-18%) |

## Next experiment

Rerun C's exact command with `--no-memory` added. It needs no new code and takes one job. `--no-memory` keeps the same branch and budgets but cuts every recurrent link, so the branch becomes a feedforward function of the current observation.

Compare it with C and O on clean-rollout 1 - EV, EV at matched return, fall rate and T160 median:

- If it keeps C's profile, memory is not the cause and a streaming critic has no support from this run.
- If it falls back to O's profile, memory is implicated. One run cannot make this conclusive, because arms diverge chaotically after the first update.
- If it lands between them, the result is unresolved.

Var(returns), pre-update residual and advantage std would answer the absolute-error question directly, but they need a new version with those tags, since v4 is frozen.

## Result of the no-memory run (16201)

Same command as the critic run with `--no-memory`: same branch and budgets, every recurrent link cut. The first attempt, 16193, omitted the flag by my error and reproduced the critic run exactly at 9674.0.

| Run | 1-EV by fifth of training | Median return at 2M, 4M, 6M, 7.7M | Last-20 | Trailing-160 median, mean | Falls after 6M |
|---|---|---|---:|---|---:|
| Control, off | .244 .092 .058 .045 .041 | 5069, 7193, 8673, 9336 | 8516 | 9326, 9149 | 52 |
| Critic, memory | .222 .049 .032 .029 .025 | 5485, 7749, 9065, 9647 | 9674 | 9660, 9138 | 88 |
| Critic, no memory | .256 .043 .059 .049 .044 | 5309, 6917, 8179, 8819 | 8846 | 8861, 8746 | 50 |

Measured: without memory, 1-EV returns to control level from the third fifth, median return falls below both other runs from 4M, and the fall count returns to the control's. Inferred: recurrent links, not just the extra branch, carry the later explained-variance gain and the rise in falls. This is the outcome that implicates memory without proving it: one run per arm, and the no-memory run sits below the control, so the branch without memory may also cost return. How better value fit would reach returns is still unmeasured, since advantages and bootstraps are not logged.
