# tPC-RTRL v1 implementation review (queue step A6)

Static reading only. Nothing was executed. At review time A2 (15966), A1 (15965), A3 (15970) and A4 (15971) were
still queued and had no logs, so every "will fail" below is a prediction from the code, not an observed result.
`T` is the trainer `cleanrl/ppo_continuous_action_sepclip_tpc_rtrl_v1.py`, `TT` is
`tests/test_sepclip_tpc_rtrl_v1.py`, and `SOP` is `benchmarks/tpc_rtrl_v1/select_operating_point.py`.

Verdict: do not start A7. C1 stops every PC arm on its first update. C2 means the default inference is not the BP
limit the plan assumes. H1 and H2 stop A4 and A1 from producing results. The BP arms, the energies, the fixed-prediction path,
the capture refresh and the arm configuration all read correct.

## Critical

### C1. `pc_audit` crashes on the first update of every PC arm

- Where: T:932-936, called from T:1295-1296.
- Failure: `@torch.no_grad()` covers `ppo_loss` at T:935, so `loss` has no graph and `torch.autograd.grad` at T:936 raises
  "element 0 of tensors does not require grad". The condition at T:1295 is true at iteration 1, epoch 0, with the default
  interval of 16. All five PC arms and all five parametrizations of `test_trainer_runs_compiled_through_truncation` stop here.
- Fix: wrap T:935-936 in `with torch.enable_grad():`, or move the decorator to `compare`.

### C2. Default inference does not reach BP at small nudge in this graph

- Where: T:830-846 (inference) and T:851-856 (forward-update errors); claims at T:6-7, T:144,
  `ppo_derivation.md:25-29`, queue doc line 51.
- Cause: the derivation treats x_hat - g(FF inputs) as the local error. That holds only while the node's parents have not moved.
  Here h moves on the first step because `combine` reads it directly, unlike the paper's chains, where a parent moves only on
  the last step. The contamination is linear in nudge, so nudge -> 0 and the division by nudge do not remove it.
- Derivation (DERIVED, by hand). Linearize with D = displacement from feedforward, n = nudge, g = dE/ddirection,
  J = dbranch/dh, Dz = dz/dh (encoder path), R = dread/dz, c = gate. Step size 1, no momentum:

  ```
  Dh' = J^T(Db - J Dh) + Dz^T(Dz_lat - Dz Dh) - n g
  Db' = J Dh - n g
  Dz_lat' = Dz Dh + R^T(Dr - R Dz_lat)
  Dr' = R Dz_lat - n c g
  ```

  With `--history off` and three steps, the force on the branch parameters is

  ```
  -Db3/n = g + J g + J J^T g - J J^T J g      reverse pass: g
  ```

  and the force on h is `g + J^T g - J^T J J^T g + J^T J J^T J g`; reverse pass: `g + J^T g`.
  Scalar check with two steps, J = j, g = 1: h1 = b1 = -n, then b2 = -n(1 + j), against the correct -n.
  With the recurrent unit, z picks up Dz g on step 2 and r picks up R Dz g on step 3, neither of which BP has.
- Size: the Jg term alone needs ||J|| below about 0.045 to keep cosine above 0.999. J contains the 8x input scale, unit-norm
  matrices and division by the branch norm, and my rough estimate is order 1 or more. That estimate is unmeasured.
- Failing scenario: `test_small_nudge_recovers_every_reverse_pass_gradient` should fail on `second`, `first` and the recurrent
  groups for all three histories. If A2 were bypassed, A7 would report "tPC" returns from a rule whose distance from BP
  comes from this term, and the test's limit could not explain them. The audit would show it, but only after the run.
- Not a departure from the paper's written rule: T:851 follows the forward update as `paper_review.md:20` reads it, and that
  review marks the intermediate-layer case as uncertain. The defect is the claimed equivalence and everything planned on it.
- Fix, one of:
  1. Keep BP as the first-order limit, keep live Jacobians and output force, and fix prediction values: eps_b = b - b0,
     eps_z = z - z0 - 0, eps_r = r - r0, with Jacobians from `branch(h)`, `read(z)` and `encode(h)` at the moved latents.
     The nudge then controls only nonlinear departure, which is the plan's stated meaning. This is a new rule and should be
     named as such.
  2. Run A7 with `--pc-fixed-prediction`, which is exact but has no departure from BP to test.
  3. Keep the current rule, rewrite the derivation and queue rows to say it is not the BP limit, and judge it by the audit only.

  Option 1 fits the plan best. Any option needs `ppo_derivation.md` corrected and A2's expectations restated first.

### C3. "One iteration gives first-stage parameters zero credit" is false

- Where: TT:88, queue doc line 52, T:834 and T:842.
- Failure: the output energy depends on h directly through `combine` (T:462), so step 1 moves h by -n dE/dh. T:851 then gives
  `first` nonzero credit. `pairs["actor.first.0.gate.weight"][0].abs().max() == 0` should fail, independent of the size of J and
  also under fixed prediction. The other assertions hold: `nu_log` and `inject` are zero after one step.
- Fix: remove `first` from that list and correct line 52. Also correct A4's description at queue doc line 79-80, which calls
  one iteration starved for "the first stage". It starves only the recurrent unit.

## High

### H1. `select_operating_point.py` crashes on its first environment step

- Where: SOP:40, with T:474 and T:437.
- Failure: `agent.actor(obs)` with obs of shape (16, 17) reaches `rollout_state`, then `phantom`, where `x - x_anchor` is
  16 rows against 16384 stored rows, a size-mismatch RuntimeError. A4 cannot produce a result. Job 15971 uses this script.
- Fix: gate is zero during this rollout, so use
  `agent.actor.forward_step(obs, zeros, zeros, zeros)` with zeros of shape (16, 32), (16, 32) and (16, 1).

### H2. All copy-task tests fail on a dtype error, and one has a wrong expectation

- Where: `tests/test_tpc_copy_task.py:19` makes the model double; `copy_task.py:60`, `:100` make `u` float32; `:51` multiplies them.
- Failure: `u @ self.W_a.T` raises on float against double, so all three tests error during the first gradient. A1 fails, and A3 (15970)
  depends on it.
- Fix: use `F.one_hot(...).to(self.W_in.dtype)` and allocate `state`, `M` and `M_w` in that dtype at `copy_task.py:61`, `:102-105`.
- Second defect, `tests/test_tpc_copy_task.py:50-53`: with one iteration o moves off o0 and x does not, so `read.weight` has nonzero
  credit wherever the ReLU is active, while the docstring and assertion say zero. The correct assertion is that `Lambda` and
  the other recurrent parameters are exactly zero and `read.weight` is not.

### H3. The audit samples the point where alignment is easiest and pools the exact head

- Where: T:1295 (epoch 0 only); T:948 and SOP:89 (cosine over `trunk_parameters`, which includes `head` and `readout_gain`).
- Failure: at epoch 0 the ratio is exactly 1, so the clip cannot be active, and the phantom displacement is zero. The other nine
  epochs, where those effects exist, are never audited. The head and gain gradients are exact at any nudge (T:858), so a large head
  gradient can hold the pooled cosine high while `first` and `second` are wrong. `paper_review.md:26` raised the same concern about
  the paper's figure. A4 selects its operating point on this pooled number, and queue doc line 56 reads it as alignment during training.
- Fix: report `head+gain`, `second` and `first` separately, select A4 on the non-head groups, and audit at both the first and last
  epoch. Log them under separate tags.

### H4. The tests do not protect the arm that A7 runs

- `test_fixed_prediction_is_exact_at_any_nudge` (TT:71) covers a path no A7 arm uses. It also runs K = 8, while the file claims
  3 and `paper_review.md:50` says trunk layers need 5. My trace of T:796-806 gives exact adjoints at K = 3 with step 1, so assert K = 3.
- `test_metrics_match_ppo_loss_with_clipped_terms` (TT:105) has no clipped terms. `old_logprobs` differs by 0.05 randn (TT:43), so
  ratios almost never leave [0.8, 1.2] and `clipfrac` is about zero. Yet clipping is live in A7, at `--clip-coef-upper 0.2`. Swapping
  max for min at T:751 is the plausible bug that passes the gradient and metric tests. Widen the spread to about 0.5 and assert clipfrac above 0.1.
- `test_large_nudge_leaves_the_bp_limit...` (TT:94): the head half is exact by construction, and the cosine half passes on C2's
  error at any nudge, so it does not show that the nudge is what moved the rule.
- `test_cuda_graph_replays...` (TT:112) changes only one input and one weight. It never calls `track`, so stale traces, z, anchors or
  x would pass. It also skips `optimizer.zero_grad`, clipping, Adam and `normalize_matrices`, and zeroes differently from T:1121.
  It runs nudge 1e-7 in FP32, where latent moves are a few ulps, so non-head gradients are mostly quantization. `atol=1e-5` is near the
  recurrent gradient RMS of 3e-5 at `paper_review.md:74`. Use the trainer's function at nudge 1e-2, retrack with new data, take an Adam step, then compare, with relative tolerance per group.
- `test_trainer_runs_compiled_through_truncation` (TT:152): asserts the critic pooled cosine above 0.9 only, with no actor or recurrent bound, and
  has no `--credit bp` parametrization, so two of the seven arms get no new smoke coverage.
- Missing mutant from `paper_review.md:117`: inferred inputs in place of feedforward values at T:851 would not be caught at small nudge.

## Medium

### M1. A8's VRAM number cannot be read from these runs, and the audit would contaminate it

- Nothing in T or `scripts/` or `cleanrl/shared/` logs driver memory (no matches for `nvidia-smi`, `pynvml` or `memory_reserved`).
  Queue doc line 66 requires peak whole-process VRAM from the driver.
- T:1296 runs an eager reverse pass in PC processes only. Its tape stays in the allocator cache, so a PC peak includes the reverse
  pass whose removal is being measured. The `bp` arms have no audit.
- Fix: log driver process memory per interval, and take A8's memory from `--pc-audit-interval 0` cost runs.

### M2. Update timing has a PC-only audit and a compiler confound

- The audit is inside `timer.span("update")` (T:1271-1296). Medians are safe, since it runs on 1 of 16 rollouts, but the "same wall time" readout at
  queue doc line 64 charges PC for it. Fix: give it its own span and subtract, or use audit-free cost runs.
- BP runs Inductor (T:1114) and PC replays unfused eager kernels (T:1281-1283). A PC-minus-BP cost difference therefore mixes the credit rule with the
  compiler. The queue states this arrangement, but it should not be read as the rule's cost. Fix: add a cost-only BP measurement through the same manual capture,
  and report both.
- Load: seven arms under one limit are not concurrent at the standard limit of 6, D1 is released on A7's submission, and faster arms exit
  first, which leaves slower arms a lighter box later. Fix: compare pairs only over intervals when both were running, or do A8 on dedicated pairs.

### M3. A7 can silently run the wrong objective or operating point

- The file's defaults are `norm_adv=True`, `clip_vloss=True` and `clip_coef_upper=0.28` (T:93, T:97, T:99). Every comparator ran `--no-norm-adv
  --no-clip-vloss --clip-coef-upper 0.2`, confirmed from its tfevents hyperparameters. The queue's "beyond the control's" wording is right, but
  a submission that lists only the table's flags gets a different objective with no error. Paper-review line 92 records this.
- The table has no slot for A4's result. Unless A4 changes the defaults, A7 runs nudge 1e-2 and momentum 0 regardless of what A4 selects.
- Fix: write the full command per arm into the queue before submission and log the selected values.

## Low

- L1. At iteration 1 the gate is 0, so recurrent gradients are all zero and T:943 logs cosine 0. This is an artifact, not misalignment. Skip it or log it as undefined.
- L2. Queue doc A8 reads trailing 100k return, while the comparator numbers are last-20 means (`docs/sepclip-rtu-rtrl-results.md:5`). Compute the same readout for both.
- L3. v1 `rtrl` and `onestep` comparators come from the v1 file, and v2 reproduced only the masked `rtrl` result. The v1 to v2 removed lines I read are telemetry, mask and state-handling refactors, not an obvious numeric change, and I did not trace all of them.
- L4. `--compile-mode` does not reach the PC path (T:1278 checks only `--compile`). No A7 arm is affected.
- L5. FP32: errors are divided by nudge at T:859, so rounding in latents is amplified by 1/nudge. Tests use double. At 1e-2 or above and after batch averaging I expect it to be small (unmeasured); A4 runs in FP32 and would show it once H1 is fixed.

## Checks that found nothing

**Energies, signs, scales.** Per-sample sum at T:842 with mean at T:859 gives batch scale. Surrogate sign descends. `vf_coef` and `ent_coef` match
`ppo_loss`. Metrics are the same quantities. Actor and critic decouple. No gradient leaks through inference: `autograd.grad` writes no `.grad`, and latents carry no history into T:851-856.
`encoder_drive` uses the anchor gamma and anchor W, as `phantom` does. Jacobian signs in T:799-804 are right. `fixed_prediction_inference` gives exact adjoints by my trace, including displaced parameters.

**Arm parity.** The model, Adam, clip groups (including the separate gate group), LR schedule, normalization and GAE are the same code for both credit
rules. PC consumes no RNG, so `bp` and `pc` runs share initial weights and the first rollout. After that their data diverge, so "same inputs" holds per generator, not per sample after iteration 1.
With `--history off`, `device_minibatches` still advances its generator in PC and the indices are ignored. With one minibatch that is only a permutation for BP.

**CUDA graph.** No staleness found.
- Inputs are refreshed by `copy_` at T:1285-1286, including on the first rollout.
- Traces, z, x and anchors are written in place in `track` (T:367-404), and stores are permanent Parameters. Links and the scan are not in the PC path, since `refreshed` is rejected at T:1003.
- `set_to_none=False` with preallocated grads (T:1121, T:1276-1277) keeps grad addresses stable; backward accumulates in place, and the zeroing is in the graph.
- Clipping (T:1309-1310), Adam and `normalize_matrices` run outside the graph on live values, and in place. LR changes are therefore live.
- All Python branches in the capture depend only on fixed `args` or graph structure. `norm_adv` normalization is inside the graph and recomputed. Clip coefficients are constant.
- The audit does not disturb replay: it reads `.grad` before clipping and writes nothing to replayed state.
- `target_kl` reads on the host. `pc_metrics` is an in-graph copy into a permanent tensor.

**Arms.** All seven pass `validate_args` by reading, including critic-only and masked. Comparator tfevents match on LR, rollout shape, epochs, clip flags, `ent_coef`, compile mode, units,
input width, topology, epoch state, history, mask and heads, except for the credit rule. Args defaults match v2 exactly apart from the added fields. Job IDs and scores match
`docs/sepclip-rtu-rtrl-results.md`.

**Timer placement.** `PhaseTimer` uses GPU events recorded in stream order, with sync only at `summary` (T:1341), after metric gathering. The `update` span ends after Adam and normalization,
so asynchronous work is included for both arms and the spans are the same code path. First-iteration compile and capture fall inside `update` for each rule, which medians exclude.

## Suggested order

1. Fix C1, then decide C2 and rewrite `ppo_derivation.md` and queue rows 51-52, 79-80 to match.
2. Fix C3, H1 and H2 with the test changes in H4.
3. Add H3's per-group audit before A4 selects anything.
4. Add M1 and M2's measurement changes before A7. Jobs 15965, 15966, 15970 and 15971 run the code as it stands, so they are expected to fail. I did not touch them.
