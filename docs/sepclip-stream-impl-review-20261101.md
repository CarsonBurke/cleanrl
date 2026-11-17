# Red-team review: SepClip Stream AC v1 implementation, 2026-11-01

Reviews `cleanrl/ppo_continuous_action_sepclip_stream_ac_v1.py` ("trainer") and `tests/test_sepclip_stream_ac_v1.py` ("tests") against `docs/sepclip-stream-matched-design-20261101.md` ("design") and V4 (`cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py`) as run by job 16003.

**Verdict: S0 and S1 may be submitted as-is.** I found no defect in the production learning path, on either arm. The defects below are in the design's text, the tests and the readout. None changes a trajectory. Two judgment items (J1, J2) are worth deciding first, because J1's data can't be recovered after the run.

## Method

- Hand trace of the main loop against V4 and `streaming-drl` `origin/2024:stream_ac_continuous.py` ("SD").
- Three mlq jobs on synthetic transitions, with no environment and no returns, at production sizes (32 units, input 16). Scripts are in `/var/tmp/sepclip_stream_review/`.
  - 16265 failed from a bug in my script, after sections A-C of the off arm.
  - 16266 is the full check and 16267 is the FP32 against FP64 comparison.
- Synthetic means AR(1) observations and small rewards. Median |delta| was .10-.27, against the control's .015. Timings are from an idle box with nothing else leased, and exclude the env.
- I did not re-run the test suite. I read the logs of 16261 (86 passed) and 16262 (18 mutants killed).

## Verified defects, most severe first

None of these touches the learning path.

### V1. A departure from the paper rule is not listed

**Where:** design:103, 110 and 238 (D16).

**Evidence:** Elsayed v2, the optimizer's named source (design 2.4), treats truncation as done with no bootstrap: SD l78, l84 and l124 (`terminated or truncated`). The stream arms bootstrap from the final observation. This matches SepClip, and contract row 41 correctly says so, but no D-row says it departs from the paper. D16 lists the time feature that makes v2's choice workable, and not the choice itself. The reference audit has it (l172-173), and v3 does bootstrap.

**Fix:** add a clause to D16. No code change.

### V2. The production wiring has no value-level test

**Where:** trainer:938; tests:954-991.

**Evidence:** the three `main()` tests assert tag presence, the last step and episode length. Test 13 pins `stage` against `learner.step`, but nothing pins what `main()` passes to `stage`. By reading, swapping `next_obs_np` and `transition_obs`, or `terms` and `done_step`, at trainer:938 fails no test. I did not run that mutation. The 18 mutants exclude this call, and none targets capture. I checked line 938 by hand and it is correct today.

**Fix:** a fake `envs` with a scripted truncation and termination, driving `main()`, with assertions on the staged values.

### V3. Ring contents, and some other checks, are effectively untested

**Where:** tests:726-727; tests:217-228; tests:765-771.

**Evidence:**
- Tests:726-727 assert `isfinite` on a zero-initialized ring plus the index, so an all-zero ring passes.
- `test_05_same_stream...` compares `make_beta_sampler` with itself, so it doesn't count. The bounds and alpha-then-beta tests do.
- Capture restoration is tested on the off arm only.

**Independent result:** none of these hides a bug. Job 16266 on both arms, FP64:
- ring rows against eager differ by at most 1.5e-12
- 60 of 60 deltas are distinct
- capture restores all state tensors exactly

**Fix:** assert the ring against eager rows, and parametrize restoration over both arms.

### V4. `score_runs --at` does not produce the design's readout

**Where:** design:300; `scripts/score_runs.py:309-313`.

**Evidence:** the design reads trailing-20 at step <= S and quotes control numbers that way. `--at` is a centered ±50k window mean, and `--last` only reads the end of a run. Numbers from `--at` are not comparable with 595, 2460, 3592, 4693 and 5758.

**Fix:** read the series through `scripts/_runs.py` (`load_run(...).series("charts/episodic_return")`), taking the last 20 episodes at step <= S for both runs. Or quote `--at` numbers for both runs and don't mix them with the design's table.

### V5. Compile time is not logged, and `timing/setup_s` looks like it covers it

**Where:** trainer:880, 888-894; design:331.

**Evidence:** `start_time` is taken after `StepRunner` is built, so `timing/setup_s` covers only reset and first forward. The design calls compile "unmeasured", and these runs would leave it so. Measured here: 4.4 s (off) and 13.2 s (rtrl) with a cold compile, .45 s (off) from cache.

**Fix:** log `timing/compile_s = start_time - entered`.

### V6. Small factual errors in the design

- **Contract row 45, "arithmetic does not" differ.** FP32 eager against captured logits differ by 6e-7 at step 1 and 5e-6 at step 1000 (16266). That is immaterial, and test 13 already concedes it. Say "agrees to rounding".
- **Section 6 and line 9, reach.** The graph replays in 107 us (off) and 202 us (rtrl), host work is 10 us, and sampled diagnostics add about 12%. With the design's 37 us env, I infer about 4.8M steps for S0 and about 3.0M for S1 in 870 s on an idle box, above the estimated 1.5-3.1M and 1.1-2.4M. No real env was timed. The control's quoted checkpoints already reach 3M, so the readout still works; update the numbers after S0.
- **Section 6 and D12, parameter count.** "12.5-13.3k" is per network without RTU. S1 has 46536 parameters in total against 25798, so about 1.8x as many entries share each L1 budget. D12 should say so.

## Answers

### 1. Does the revised design resolve the earlier review?

Yes, all ten items and judgments A and B:

| Earlier item | Now |
|---|---|
| 1 kappa rule | Gone; 3/2 |
| 2 constants and label | .8, .01, 3/2; pinned by test 15 |
| 3 autocull | Dry-run, with the correct reason |
| 4 difference-in-differences | Removed |
| 5 identity | Reworded; tests 8a and 8b. 8a's reference is V4's `gae_fn` and autograd, so it is not a self-comparison |
| 6 unavoidable | D9, D10 |
| 7 spin | D13 |
| 8 topology | D17 |
| 9 norms | D6 |
| 10 hash | Audit l28 corrected |
| A, B | D16, section 2.5 |

**New drift:** V1 is the only unlisted departure from the paper. I found no unlisted departure from SepClip. Against SD l84-98 the rule matches: delta under one set of weights, trace, then step, then reset; sign of delta on entropy; `max(|delta|, 1)`; L1 norm; lr 1. Retraction is stated in the contract table and 2.3, though not in D14; adding it there would be tidier.

### 2. Does the production path match the design?

Yes. One step, in order:

| Step | Line | Check |
|---|---|---|
| Sample from `logits` | 928 | The pinned buffer holds logits from the previous step's updated actor, or `begin` on the first step. Read before the next replay overwrites it; event sync at 640-641 |
| Env step | 933 | Same call as V4 |
| Reward norm, then obs norm, final before reset | 840-841 | V4's order; reward keyed on `terms` |
| Stage | 938 | Field order matches `_packed`:595-596 and `learner.step` |
| Diagnostics if in window | 939-945 | Uses the pending transition; no stage, no state change |
| Replay: delta | 534, 492-497 | `V(x_t; w_t)` from the tape; `V(x_transition; w_t)`; RTU peek from committed z, live 1; `(1 - terminated)` |
| Gradients, trace | 535 | Tape and influence at t, under w_t; entropy sign from this delta |
| ObGD, step | 536-542 | Per network, L1, matches SD; raw z |
| Retract | 518 | Inside the graph; restored only from in-place writes, so captured addresses stay valid |
| Clear trace, advance | 520-526 | Trace cleared after the update; `live` cuts state and influence at x_next; tape, z and S under w_{t+1} |
| Copy logits, ring | 602-604 | Device-side index; `log_interval` zeroes it on the replay stream after sync |

**Specific bug hunts that failed to break it:**
- **RTRL in the captured graph.** 60 steps with boundaries match eager in ring rows to 1.5e-12. The author's FP64 state comparison covers the rest. Hand checks of the omega, nu and complex-W recursions also agree.
- **Stale buffers.** One sync per step; staging copies at once; `native` is consumed before the next sample.
- **Capture.** All state restored exactly, on both arms. It consumes no RNG the trainer uses, since the sampler is NumPy and is seeded after capture. Nothing rebinds a tensor after capture.
- **FP32 stagnation.** My strongest hypothesis: L1-bounded steps fall below half an ulp. At |delta| .015, 1-2% of entries don't move on the off arm and 10-33% on rtrl. At |delta| .002, the rounding error is 6-14% of the matrix L1 moved in one step. Over 16384 steps, though, FP32 and FP64 displacements agree per block: ratio at most .001 on the off arm and at most .05 on nearly all RTU blocks. The exception is `nu_log`, at .14 (critic) and .35 (actor), which moves almost nothing either way. This was at synthetic |delta| of about .1. Rounding should matter more at .015, which I did not run over a long sequence. Not a defect on this evidence.
- **NaN in the sampler.** By reading numpy's sampler (not run), NaN concentrations terminate and return NaN rather than hang, so trainer:929 raises before the env sees them.
- **CLI.** `tyro` parses the design's exact argv on both arms, including `--wall-limit-s 870` to a float. No test exercises this path.
- **Digamma and trigamma.** Series coefficients checked by hand, and the entropy derivative re-derived. `Agent` is built in V4's order after the env.

### 3. Are the logs sufficient, compatible and harmless?

- **Sufficient:** everything in design 2.5 is logged. But see J1 for what limits interpretation.
- **Compatible:** `charts/episodic_return`, `charts/episodic_length`, `losses/entropy` (same definition as V4) and run naming `env__exp__seed__ts` all parse. `exp_name_of` handles `--exp-name X`. V4 tags such as `losses/approx_kl` will show `--`. See V4 above for `--at`. I read the scripts but did not run them on a stream run, as none exists.
- **Distortion of returns:** none found. The author's bitwise test on the captured rtrl path is sound, and the sampler stream is separate.
- **Distortion of timing:** yes, see J2. Interval metrics cost about 1 ms when warm and 200-740 ms on the first cold call. The finite check costs under 1 ms.
- **`xi` noise:** the FP32 against FP64 gap on `xi_measured` has p50 5e-7, p99 4e-5, max 8e-4, so rounding won't drive the logged p99.

### 4. Standards, CPU contract and wall limit

- **CLAUDE.md:** all items the design applies are wired. The stated exclusions (staggered, mirror, transfer, `ppo_loop` GAE) follow from one env and no rollout. No `.item()` in the path. CUDA is required. Autocull is the one departure from an instruction, and it is stated (J3).
- **CPU:** `configure_runtime` gives 1 torch thread (printed in 16266), OMP and MKL are limited by the job, `min(2, 1)` physics threads, no spin. Real core use was not measured. `Event.synchronize` will probably occupy one core.
- **Wall limit:** checked every 256 steps at most (925-926), inside a diagnostics window at most about 2.4 s. It counts compile. On break, `log_interval` runs and `finally` closes the writer and envs. Exit is 0, so `--after-success` chains. The 30 s margin covers imports and teardown. There is no SIGTERM handler, so if the cap ever fired first, up to 120 s of scalars would be lost. I don't expect that, but imports weren't timed under cold disk.

### 5. The author's choices

| Choice | Assessment |
|---|---|
| `--wall-limit-s` | Right. With no anneal it doesn't alter the trajectory |
| One-graph capture | Right; verified above |
| xi linearization in rtrl | Acceptable, but label it. `xi_measured` in S1 uses `z + S dpsi`, which excludes state curvature, and the rule's next real step uses committed z anyway. So it measures neither true overshoot nor the next real delta. It tracked first-order xi closely here (.0316 vs .0318). Add a sentence to design 2.5 |
| E_pi score only | Right; it is the design's definition, and the entropy term is small |
| First-step eager tape | Harmless. The gap is 6e-7, the same order as later rounding |
| Dropped flags | Right. V4 defaults that matter (`topology residual`, `memory`, heads both, no mask) match A_rtu's argv by construction. Only `--save-model` has any cost (J4) |

## Judgment calls

**J1. Critic level and policy change are not logged, and can't be recovered after the run.** If S0 is flat, the logs show |delta|, concentration and gain, but not V or how far the policy moves. A small |delta| can come from a converged critic or a flat one with low-variance rewards. The control logs `approx_kl` and explained variance, and D1 names the lack of KL control as the main unknown. Design 2.3 even states the per-sample `|d log pi|` budget, but nothing measures it. Cheap additions:
- a ring column for `V(x_t)` from the tape, plus mean signed delta at log time
- in `measure`, an actor move (critic-style save and restore) giving `|d log pi(u|x)|` and KL at x

Not a blocker. I recommend it if S0 will be read as more than a return curve. It costs a test re-run, and it should be done before the 30 minutes are spent.

**J2. Diagnostics take about 11-12% of wall time.** `measure` costs 5.2 ms (off) and 9.1 ms (rtrl). 256 of them per 65536 steps is 1.33 s and 2.33 s, against about 10.4 s and 16.6 s of base time, using the design's 37 us env figure. `charts/SPS` includes this; `timing/diagnostics_s` separates it. Keep it for a first read, since these logs are the point of the arm. `--diag-interval-steps 131072` halves the cost if reach matters more.

**J3. Autocull.** The dry-run reasons hold. `--ref sepclip_stream_ac_v1_off` protects S0, so S0 gets no verdict at all; `--ref rtuaudit_A_off` would give verdicts on both, still with no action. "Verdicts are recorded" needs its output sent to a file. This remains a departure from a CLAUDE.md instruction, so tell the user. I did not run autocull.

**J4. No saved weights.** "E on trained weights" and any later landscape work on these arms would need a re-run. A final `torch.save` at exit is cheap. Low value unless a follow-up is likely.

**J5. RTU timescales look frozen under one L1 budget.** On synthetic data, over 16384 steps, `nu_log` moved 2e-4 (critic) and 3e-5 (actor) and `omega_log` 2e-3 and 4e-3, against .05-.44 for trunk blocks. Gate moved .022 and .006. If that holds on real data, S1 is close to a fixed random reservoir with a slowly opening gate. D12 calls this "L1 share", and section 5's "not engaged" reading covers the gate but not the timescales. `budget/*_nu_log_share` will show it. Read S1 with those shares.

## Submission

Tests passed on the code as reviewed, and the working tree file is what they ran on as far as I can tell (I did not hash it against job 16261's start). Run these from the repo root. Replace `S0_JOB` with S0's job ID.

```bash
mlq submit --name sepclip_stream_ac_v1_off --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_stream_ac_v1.py \
  --env-id HalfCheetah-v4 --exp-name sepclip_stream_ac_v1_off --total-timesteps 8000000 \
  --wall-limit-s 870 --seed 1 --env-threads 2 --compile --compile-mode reduce-overhead \
  --history off

mlq submit --name sepclip_stream_ac_v1_rtrl --after-success S0_JOB --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  .venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_stream_ac_v1.py \
  --env-id HalfCheetah-v4 --exp-name sepclip_stream_ac_v1_rtrl --total-timesteps 8000000 \
  --wall-limit-s 870 --seed 1 --env-threads 2 --compile --compile-mode reduce-overhead \
  --history rtrl --recurrent-heads both
```

Dry-run autocull, as the design has it (not an mlq job, and with no `--yes`):

```bash
.venv/bin/python scripts/autocull.py --ref sepclip_stream_ac_v1_off --only sepclip_stream_ac_v1 --enforce all --watch 600
```

The design writes out only the S0 command. S1 above is derived from its arm table (section 4) and its `--after-success` sentence.

## Not checked

- Any real environment stepping or any return; no learning run was made, so real step cost, real E, xi and |delta|, and VRAM are all unmeasured.
- FP32 rounding over long sequences at |delta| near .015.
- Behaviour under GPU contention, and CPU core use of a real run.
- Autocull and `score_runs` on a stream run, and mlq's kill path at the time limit.
- The native sampler and normalizer kernels themselves, beyond the existing tests.
- The mutation driver source (`/tmp/sepclip_mut/drive.py`); I read its output only.
- Farr's rule beyond what the design and earlier audit state; the paper texts were not re-read.
- V4's `MechanismDiagnostics` and other paths the control does not use.
