# Intentional AC port: independent red-team review, 2026-11-01

Under review: `cleanrl/stream_intentional/ppo_continuous_action_sepclip_stream_intentional_v1.py` ("port"), `tests/test_sepclip_stream_intentional_v1.py`, `docs/intentional-ac-port-report-20261101.md` ("report"). Source: `Intentional_RL` at e86e26fd; paper: arXiv 2604.19033v1.

## Verdict

**One bounded run may be submitted as-is.** I found no defect in the learning rule, its order, the captured graph, the reset or the serialized statistics. Every verified defect below is in a diagnostic, a test or the report, and none changes what the run does.

The strongest evidence is a differential probe (job 16366) against the source's real `optimizer.py`, in FP32, on 4096 real HalfCheetah transitions.

```fish
mlq submit --name sepclip_stream_intentional_v1 --max-parallel-runs 2 --time-limit 15m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u cleanrl/stream_intentional/ppo_continuous_action_sepclip_stream_intentional_v1.py \
  --env-id HalfCheetah-v4 --exp-name sepclip_stream_intentional_v1 --total-timesteps 8000000 \
  --wall-limit-s 870 --seed 1 --env-threads 2 --compile --compile-mode reduce-overhead
```

`--wall-limit-s 870` is required. It defaults to `None` (port:94), and without it the 15m limit kills the job before `final_state.pt` is written.

## What was executed

| Job | What | Result |
|---|---|---|
| 16360 | Probe, first attempt | Failed on a bug in my script, before any step |
| 16361 | `score_runs.py` on S0 and control | Succeeded |
| 16366 | Probe, `/var/tmp/intentional_review/probe.py` | Succeeded, 46 s |

**A boundary call you should know about.** The brief said no training. The probe took 4096 updates on real env transitions, about four times the 1024 steps of the existing production-path test, to answer the real-data questions. It reports update mechanics only and supports no claim about return. It did not call `main`, and wrote nothing to `runs/`, the repo or the source checkout.

Each transition went to four learners, plus diagnostics on the first:

- the port, captured in FP32, which chose the actions
- the port, eager in FP32
- a twin using the actual `optimizer.py`, with autograd through `torch.distributions.Beta`, the source's `update_params` order and a retraction after each step
- S0, eager, as a scale reference
- `BoundDiagnostics`, for windows at steps 0-47, 1024-1055 and 4064-4095 (112 rows)

## 1. The production step, traced by hand

| Step | Source | Port | Match |
|---|---|---|---|
| delta from V(s), V(s') at current weights, no bootstrap on termination | `intentional_ac.py:85-87` | 448-449, 422-425 | Yes. The tape was computed after the last retraction, so its weights are current |
| g_critic = grad V(s) | `:96` | 430 | Yes |
| g_actor = grad(log pi + xi H sign(delta)), raw signed delta | `:92-93, 97` | 278-289, 431-432 | Yes. xi .01. The paper writes sign(A-tilde), which has the same sign |
| t + 1, RMS, d, A | `optimizer.py:78, 89-92` | 357-364 | Yes. d includes the current g |
| e, then B | `:105-108` | 362, 365 | Yes |
| sigma sees A from the full g (score plus entropy), never B | `:115-116` | 368-369 | Yes |
| step with floor | `:117, 122` | 370 | Yes |
| clip against an EMA already holding delta, then actor scale | `:57-75` | 339-353 | Yes |
| w += step * processed * e/d | `:133` | 374, 383-385 | Yes |
| Retraction | none | 455 | Listed departure |
| trace cleared after the update; statistics persist | `:135-136` | 442, 389 | Yes |
| Next delta and logits use post-retraction weights | new forward | 443, 457 | Yes |

`plan` computes the delta processing after the step size, as the source does. `plan` is pure, so the order only matters at commit.

**Does the test share assumptions with the code?** Partly. `SourceReference` is a hand transcription of `optimizer.py`, by the same reader, run in FP64. It does not import the source. `learner_agrees` is more independent, because it uses autograd and a hand retraction, but it still goes through that transcription. The 36 mutations show the tests are sensitive, not that the transcription is right.

The probe removes that shared assumption:

| Quantity, FP32, real stream | Port vs actual source |
|---|---|
| `t_step`, `clip_t`, `norm_t` at 1, 2, 5, ... 4096 | Identical at every checkpoint, both networks. Critic `norm_t` stays 0 |
| sigma at 4096, critic | 814.3485 vs 814.3465 |
| sigma at 4096, actor | 1977.786 vs 1977.785 |
| `clip_ema_sq` at 4096 | .1656264 vs .1656265 |
| `delta_abs_ema` at 4096 | .2042460 vs .2042461 |
| Largest delta gap over 4096 steps | 1.05e-5 |
| Largest parameter gap at 4096, actor | 1.82e-5 |

Port captured against port eager shows a parameter gap of 1.89e-5, the same size. The gap to the source is therefore no larger than the port's own captured-versus-eager rounding. The trace also clears at the step-1000 truncation in both.

## 2. FP32 and the captured graph

- **Frozen counters: not present.** Counters are device tensors, and bias corrections are computed from them inside the graph (292-294, 361, 369, 342, 351). They advance and match the source through 4096 replays.
- **Python floats captured:** only true constants (eta, decay, betas).
- **Dtypes on device after capture:** sigma, `clip_ema_sq` and `delta_abs_ema` are FP64; `rms_ema` and `trace` are FP32; counters are int64, all on `cuda:0`.
- **Branches:** reset and `unit_vjp` are arithmetic masks. The only Python branch is the static `normalize_delta`.
- **Restore:** `_capture` restores every mutated tensor through `copy_`, so captured addresses stay valid. The existing FP32 test covers this (port test:793).
- **Captured and eager are not bitwise equal in FP32**, from step 1 (sigma differs by 2.5e-5 at t = 1). The gap is rounding-sized and grows slowly. This is expected, and the report does not claim otherwise.
- **One real FP32 issue:** defect 1 below.

## 3. Retraction

- **Convention.** g, RMS, e and sigma are all ambient, and only the update is retracted. Nothing transports e or projects g. The source has no counterpart, so "source-faithful" can only mean the formulas are left unmodified. Report 4 says this plainly. I agree with the disclosure.
- **Diagnostics.** They apply the plan's own update, retract, measure and restore. They measure sampled log-prob, Beta KL and TD change on the pending transition. Yes, the projected check uses the actual update: `moved = tangent(update)` against `actual` (633-634).
- **Limit of the cosine.** It compares a vector to its own retraction, so it equals 1 up to second order. Minimum on real data: .99976, at the largest step. It catches implementation errors and says nothing about whether the update is good. Do not cite it as fidelity.
- **Real-data readings** (n = 32-48 per window, one stream, near init):

| Window | Critic actual/intended, p50 | Actor actual/intended, p50 | Critic aggregate, p50 / max | Actor aggregate, p50 / max | KL p50 | KL max |
|---|---|---|---|---|---|---|
| 0-47 | .63 | .57 | .90 / 1.01 | .93 / 1.28 | 2.7e-5 | 6.9e-4 |
| 1024-1055 | .56 | .54 | .91 / 1.14 | .91 / 1.13 | 1.9e-5 | 1.1e-4 |
| 4064-4095 | .59 | .50 | .98 / 1.22 | .91 / 1.59 | 2.2e-5 | 2.7e-4 |

Over all 112 rows: TD sign flips 0; radial share of update L1 about .10; largest projected-versus-actual gap .37 of intent for the critic and .019 for the actor. So the critic's first-order prediction can miss noticeably on real data, which the synthetic reading in the report did not show.

The aggregate sits near 1 and well under the 2.19 worst case. It exceeds 1 in some rows, consistent with no bound being claimed.

## 4. The author's choices

**Raw critic L1 5.90 on real data.** It is typical, not an outlier, but the first real step is far larger.

| Steps | Critic L1 p50 / max | Actor L1 p50 / max | \|delta\| p50 |
|---|---|---|---|
| 0-15 | 7.08 / 69.5 | .288 / 1.27 | 1.73 |
| 16-255 | 2.71 / 12.1 | .156 / .64 | .92 |
| 256-1023 | 1.83 / 9.73 | .127 / .88 | .49 |
| 1024-4095 | 1.15 / 8.59 | .112 / .78 | .24 |

The sum runs over 12,536 entries, so 5.90 averages 4.7e-4 per entry. The worst single step moved one entry by .0098 and one unit row by .044. That is large but not destructive.

Median L1 against the S0 shadow learner, on the same stream:

| Window | Critic, port / S0 | Actor, port / S0 |
|---|---|---|
| 0-47 | 9.0x | .56x |
| 1024-1055 | 4.3x | .45x |
| 4064-4095 | 7.4x | 1.4x |

S0 had its own weights and its own delta, and was off-policy on this stream, so these ratios are indicative only. The direction is what matters: **most of the immediate change is a larger critic update, not a larger actor update.** The report's hypothesis section emphasizes the actor and concentration.

**Early blowup risk.** None seen in 4096 steps: value stayed in [-3.2, 2.0], `delta_clipped` was 0, critic gain drifted from .99 to .87, actor gain stayed at 1.001. No unlisted clip is warranted by this evidence. Risk on trained weights, and with late outliers, is unmeasured.

**Non-finite handling is loud and fast.**

- A NaN reward poisoned parameters, sigma and logits within one step.
- The sampler returned NaN actions for both NaN and inf logits, without raising.
- `main` then raises `FloatingPointError` on the next action (870-871). `writer.close` runs; `final_state.pt` is not written. That is acceptable.
- Finite divergence has no guard, as in the source.

**FP64 for sigma and EMAs.** Sound. It reproduces the source's Python floats. A = `sum().double()` is summed in FP32 first (364), and sigma differed from the source by about 1e-7 relative at t = 1. Harmless. Cost not separately measured.

**Constants vs flags.** Sound, and consistent with the no-tuning rule. Only the two etas are flags, as in the source.

**Dropped tags.** `stream/unclipped_frac_*` has no meaning here and no consumer under `scripts/`. `rtu/*` is off in S0 as well. Two cautions:

- `stream/step_*_mean` keeps its name with different units, and is duplicated by `intentional/*_step_algorithm_mean` (735, 740). Do not compare it with S0.
- S0 has no `stream/update_l1_*`, so L1 comparison with job 16300 needs per-sample data that was not logged.

**Budget share.** The formula matches S0's, as L1 of the update. Here nothing is budgeted, and rho flattens entries, so it nearly reports parameter counts. First reading: first .3362 and second .6586 for the critic, against count fractions 4214/12536 = .3362 and 8256/12536 = .6586. At step 4095 the critic reads first .318, second .623, head .058. Do not read these tags as functional allocation.

**The sigma-not-a-bound claim.** The arithmetic holds: 1.8 against 1.4, and the Cauchy-Schwarz value in the report is sqrt(2.475 * 1.4) = 1.86. It is a valid counterexample, with two limits:

- rho = (1, .1) requires RMS history out of line with the current g. At t = 1 the rule gives rho = (1, .5), where P leaves rho g unchanged and both sides equal 3.
- It shows the bound can fail, not how often. On real data |projected/intended| exceeded 1 in 1 of 112 critic rows and 11 of 112 actor rows. EMA sigma alone can also produce this, so these rows do not isolate the retraction's share.

"No bound claimed" is the right position. Eq. 11 against EMA is labelled, and the literal step is logged unapplied. The 2.19 algebra checks out.

## 5. Verified defects, most severe first

None blocks the run.

**1. `bound/policy_kl` is computed at FP32 noise in production. port:683-684, covered only in FP64 at test:651.**
Evidence: 2 of 112 real KL readings are negative (minimum -2.6e-7), which an exact KL cannot be. 18 of 112 are below 3e-6. Medians near 2e-5 are probably usable; the low tail is not. The report calls this "exact Beta KL".
Fix in a later version: compute the KL from `.double()` concentrations, in diagnostics only. Same for the log-prob change if small-intent ratios matter. Until then, read p50, p99 and max, and treat values near 1e-6 as zero.

**2. The report omits the largest early-training effect of the normalizer departure. Report 4 (line 121) and port header line 10.**
Evidence: the first raw reward -.4324 normalizes to -10 (the clip), giving delta -11.78. `VectorRewardNorm` has count init 1e-4 and clip 10. The source's `ScaleReward` uses var = 1 at n = 1 (`normalization_wrappers.py:21`) and no clip, so its first reward stays near -.43.
Consequences: first critic L1 69.5, against S0's capped .5; this single sample was 35% of `clip_ema_sq` at t = 100 and 7% at t = 4096. S0 and the control share the normalizer, so the code should stay. S0's `max(|delta|, 1)` absorbs the outlier, and this rule does not until the clip has data; the clip stayed inactive throughout the probe. The header only says "normalizers".
Fix: add a sentence to the report. No code change.

**3. `final_state.pt` cannot continue a run, and the round-trip test hides that. test:458, port:304, 769-779.**
The test copies tapes from the live learner out of band. Tapes, sampler state and env state are not saved. The audited statistics (sigma, counters, error EMAs, RMS, trace) are all saved, so the requested property holds. "Roundtrip continues bitwise" overstates it. `main` has no resume path, so the run is unaffected.
Fix: rename the test, or save the tapes.

**4. Report attribution errors, all small.**

- Line 64: "PPO (2048)" is labelled [paper], but 2048 appears nowhere in `paper.md` or `visual.md`. SAC 256 is in Appendix E, not the cited sections.
- Line 53: "the same construction applies" is in quotes but is not verbatim. The paper says "we apply this construction to action values".
- Line 90: the rule did not beat StreamAC at Hopper without input normalization, 1067 ± 74 vs 1092 ± 78. "Survived better" needs that exception.
- Line 80: Table 3 covers Ant, Humanoid and HumanoidStandup only, unstated there, though the report is careful about this for Table 2.
- Line 58: "neither form bounds the moved target [paper, Section 8]" is an inference. Section 8 says Intentional TD controls change at the sampled input. Label it [derived].

**5. Test gaps the probe closed once, but the suite still has.** Captured-versus-eager agreement is asserted only in FP64 (test:744). Functional diagnostics equal to the real update are asserted only in FP64 eager (test:627). Nothing runs against the real `optimizer.py`.
Fix: add an FP32 captured-versus-eager test at rounding tolerance, and a differential test loading the source when it is available.

## 6. Report accuracy, sampled

**Correct:**

- All Table 1 cells used, including the LayerNorm ablation
- Table 2 ranges and the lambda = 0 caveat
- Table 3 values
- Table 4, with lambda .8 in training and 0 in measurement
- Table 5, and the 140x FLOP ratio
- Eq. 11 sum against the Algorithm's EMA, and rho in Section 4 against Alg. 1
- eta sweep values, the time feature in D.1, and the V critic and Q comparison
- `intentional_q_minatar.py:89`, and the source line references
- 30 runs per curve, stated with an honest hedge about PPO and SAC
- All 12 PPO and SAC figure reads, from my own render of Fig. 1
- The 2.8x HalfCheetah gap to SAC, and "on par" as the abstract's wording

**Baseline numbers.** Endpoints match: S0 1454 at 4.93M, control 8923. Matched-step values differ from `score_runs.py --at`:

| Run | Report (1M / 2M / 3M / 5M) | `score_runs.py --at` |
|---|---|---|
| S0 | 319 / 1209 / 1474 / - | 336 / 1210 / 1434 / - |
| Control | 2460 / 4693 / 5758 / 7849 | 2457 / 4626 / 5934 / 7787 |

The report says trailing-20 and the tool uses its own window, and I did not reconcile them. The gap reaches 3%. Read the new run with `score_runs.py --at` and compare it to the `--at` row, not the report's numbers.

**Portability section.** Its caution is well placed. Its synthetic reading is correctly labelled, but actor 1.25 was not representative: on real data the actor p50 is .50-.57, and the critic is .56-.63 against the reported .674.

## 7. Production readiness

| Item | State |
|---|---|
| Wall limit | Correct, once passed. Checked at most every 256 steps; final log and state after the break |
| `final_state.pt` | Weights, all 8 per-head state items, normalizers, step, args, source commit |
| Tags | `charts/*` and `timing/*` kept for scripts. New tags under `intentional/`, `functional/` |
| Log and diagnostic intervals | Same defaults as S0 |
| Threads | `min(2, 1)` = 1 physics thread. OMP and MKL caps via `--env`. `CLEANRL_ENV_SPIN` deliberately unset |
| Code unchanged since tests | Files stamped 22:17:10, job 16357 started right after; only the report changed later |

**Autocull (my recommendation).** Project rules require it while runs are in flight. Use `--only sepclip_stream_intentional_v1 --ref sepclip_stream_ac_v1_off`. The question here is against S0, and culling against the control could end the run before the S0 comparison at 3-5M. I read the autocull header but did not replay it on this case.

## 8. What the run can conclude

**Against S0 (job 16300, 1454 at 4.93M; 336 / 1210 / 1434 / 1519 at 1 / 2 / 3 / 4M).** Same seed and init. The first action is pinned identical by test. It can show whether this rule, on this stack, at seed 1, sits above or below S0 at matched steps up to its reach. S0 averaged about 5.6k SPS. Reach here is unmeasured, so compare at matched steps only.

**Against the control (`rtuaudit_A_off`; 2457 / 4626 / 5934 / 7787 at 1 / 2 / 3 / 5M).** It sets the bar: is the curve close, or still far below? The control is PPO on a different update regime, so this is not a like-for-like algorithm test, and an 8M comparison is not available in 15 minutes.

**Mechanistic reads that are available:** `functional/*` on trained weights, radial share over training, concentration, and whether `delta_clipped` ever fires.

**It cannot conclude:**

- **Which component caused a difference.** rho, the absence of `max(|delta|, 1)`, eta scale, adaptive clip and A-bar all change at once, and critic and actor L1 shift by different factors. The header's "functional units beat the L1 budget" hypothesis is not isolated by this arm.
- **Seed robustness.** One seed; the ±CI in `score_runs.py` is across episodes within a run.
- **Hopper or Walker2d**, or anything about 8M.
- **Replication or refutation of the paper.** Beta, retraction, network and normalizers all differ.
- **Any bound.**

## 9. Not checked

- `main` end to end, beyond reading it and the existing tests
- Real SPS for this trainer on a real env under load
- Functional diagnostics against the real update in FP32 captured mode
- `--compile-mode default`
- Anything past 4096 steps, on trained weights, or on other tasks
- Appendix A and the Eq. 13 derivation, the FLOP derivation, DM Control, MinAtar and Atari sections, and the Section 4 RMSProp typo claim
- Whether the window definitions explain the matched-step differences in section 6
