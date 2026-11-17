# RG-LRU tPC v1 red-team (queue step A6)

Static reading; I submitted and ran nothing. `T` is `cleanrl/ppo_continuous_action_sepclip_rglru_tpc_v1.py`, `TT` is
`tests/test_sepclip_rglru_tpc_v1.py`, `CT` is `tests/test_tpc_copy_task.py`.

Evidence labels: OBSERVED is a log from a job someone else submitted. TRACED is by hand against the code or the installed
torch source. ESTIMATED is a hand estimate, unmeasured.

The target moved during the review. Job 15975 ran at 11:20 and `TT` was edited at 11:23. `T` has not changed since 11:17.
Line numbers are from the files as of 11:31. Job 16009 is the rerun of the current `TT`, still queued.

## Verdict

- No crash or undefined name in `main` on any path the arms use. All six compiled trainer parametrizations passed in 15975.
- `T` is safe to run. Arm C will not test what the queue says it tests, because of finding 2. Read A4's block cosines before spending A7 on it.
- `CT` still fails and has blocked A3 (finding 1).

## Findings, ranked

### 1. Copy-task test fails on the default cosine epsilon, not on the rule (blocks A1 and A3)

- Where: `CT:37`, `CT:70`, `benchmarks/tpc_rtrl_v1/debug/cosines.py:27`.
- OBSERVED: 15965 failed at `CT:37` with cosine 3.7419e-05 and candidate entries near 1e-15. 15970 (A3) is now `skipped` because of it.
- Cause: `F.cosine_similarity` divides by max(norm, 1e-8) (its docstring in the installed torch). TRACED: with momentum 0 and K=2,
  eps_x = -(alpha^2 / (R C)) J^T W^T (y_hat - y) exactly, which is parallel to the reference's adjoint at any alpha. The only change is
  the scale: alpha^2/(R C H) is about 9e-12 here. A candidate norm of about 3.7e-13 clamped at 1e-8 gives 3.7e-5 with a true cosine of 1.
  That the observed number comes from this clamp is my inference. Nothing printed the norm directly.
- `CT:70` should hit the same clamp on `Lambda`: alpha/(C H) is 8e-7, so any reference block norm below about 1e-2 is clamped (ESTIMATED).
- `debug/cosines.py` (job 15996) uses the same call, so its low cosines at step 1e-4 and 1e-2 will be artifacts. They would look like alignment improving with step size. Read its printed norms instead.
- Fix: pass `eps=1e-30` at all three sites, as `T:775` does. Resubmit 15965, then 15970, since a skipped job will not run by itself.
- With that fix, I trace all five `CT` tests as passing.

### 2. Arm C mostly measures moved-parent contamination of the trunk, not credit on the cell

- Where: `T:677-699`, `ppo_derivation.md:30-39`, queue doc lines 40, 43, 53-54.
- The force formulas in `ppo_derivation.md:34-35` are correct (TRACED). The file omits arm C's momentum case, which is
  b: 1.9 g + J g; h: 1.9 g + J^T g - J^T J g; r: 1.9 g_r; z: R^T g_r. Note dE/dh = dE/db = g at the feedforward point, because `combine` reads only their sum.
- ESTIMATED size of J = d branch / d h: input scale 8, gate and up singular values about 1.3 to 2.2, branch output norm about 5, so singular values of about 3 to 6.
  Then:
  - `second` force is about 3 to 4 times larger through J g than through g, and cosine to BP is near 0.25 to 0.3 at beta 0.
  - `first` force norm is dominated by J^T J g, about 10 to 30 |g|. BP is g + J^T g. The expected inner product is about |g|^2, so cosine to BP is near 0.02 with noise of either sign.
- These are falsifiable: A4's `actor_second` and `actor_first` rows should show them at K=2. If they do not, this finding is wrong.
- Consequences for reading the results:
  - C against B compares a mostly non-gradient trunk update with BP, whatever the cell's credit does. The cell blocks are exact at K=2.
  - F (K=1) has exact `second`, head and readout, and `first` lacks only the relay. So F has the cleaner trunk and a starved cell. C against F confounds both, and F could beat C for that reason alone.
  - D against C stays clean: same trunk rule, only the trace differs.
  - `first`, `second`, head and gain share one clip group (`T:895`). Inflated `first` and `second` forces shrink the head's share of the 0.5 budget, so B and C do not get the same effective head step. Adam absorbs only constant rescaling.
- Dropping the paper's 1/R weights is what makes this term large, and that is not stated as a deviation in `T` (TRACED). With weight w on the trunk errors in inference only, beta 0:
  b force = (2 - w) g + w J g; h force = (2 - w) g + w J^T g - w J^T J g. At w = 1/64 the `second` contamination is about 3 percent and `first` is near cosine 0.3 (ESTIMATED).
  `paper_review.md:74` chose unit weights to protect Adam's eps. That holds for the M-step scale only, and weights can apply in inference while the M-step divides them back out.
- Fix: look at A4 first. If the estimate holds, add a new versioned arm with per-node inference weights or fixed prediction on the trunk only, keeping live inference on the cell. Either isolates cell credit. Also state the deviation in the header at `T:5`, which currently says the flags are "the paper's K, beta, alpha".

### 3. `recurrent_metrics` runs with autograd on, outside every timer

- Where: `T:1118`, called with no `no_grad`; the scan and `rollout_state` at `T:791-792` build a graph over all recurrent parameters.
- Failure: `gather_metrics` detaches, so results are right. Each rollout pays for an eager forward and scan plus graph memory, and nothing charges it to a timing phase. Whole-loop cost and peak VRAM for A8 both include it. Both arms pay it, so pairs stay comparable. Size is unmeasured.
- Fix: wrap the call in `torch.no_grad()` and give it its own `timer.span`.

### 4. `select_operating_point.py:77` uses the default cosine epsilon

- The trainer audit uses 1e-30 and A4 does not, so a block with norm below 1e-8 would read as misaligned in A4. Likely only an issue on `decay_scale` at low gate, unmeasured. Fix: `eps=1e-30`.

### 5. Stale or wrong statements (docs only)

- Queue doc 123-124 says one iteration starves the first stage and "not run in A7". Lines 43 and 92 contradict it.
- Queue doc 113 says Inductor for BP. Line 48 and `T:927-928` say both arms replay a captured graph.
- Queue doc 63-64 says head-side nodes get 1.9x. Head, gain and gate are 1x exactly (`T:698`). `second` is 1.9 g + J g, not 1.9x BP.
- Queue doc 94 lists a "nudge 1.0, first-stage cosine" test. None exists; `TT:262` compares `W_in` against the fixed rule.
- Queue doc 38 "control 8923" is a last-20 score. Its jobs are 15802 and 15835 (`docs/sepclip-rtu-rtrl-results.md:30`). `mlq` job 8923 is an unrelated V-MPO debug run.
- Queue doc rows A2b and A4 still name 15975 and 15976, now replaced by 16009 and 16010. Row A1 and A3 states are stale (failed, skipped).
- `T:136` says two steps reach "z and h"; h is reached in one.
- `ppo_derivation.md` has no K=3 force. With beta 0.9 the cell's is 2.8 R^T g - R^T R R^T g (TRACED). Arm G's `first` and `second` are worse than K=2's.

### 6. Low

- `T:326`: `a.square() / gamma` is inf when `log_a` underflows FP32, which needs a gate near 1e-42. The trace becomes NaN and the run stops at `T:1123`. Rare; clamp gamma if it ever fires.
- Coverage gaps, all clean by my reading but unpinned by a test: truncation bootstrap state (`T:1045-1047`), `observe_done` order against `link_flags` in the real loop (the host test sets live directly), `--no-memory`, `--history off` and `--recurrent-heads` through `main`.
- `TT` now asserts Adam only on the first step of exact blocks, with five steps reported. That is a fair reading of OBSERVED below, but the five-step contract is now gone.

## Predictions against `TT` as of 11:31

I expect all 37 to pass in 16009. Basis:

- OBSERVED in 15975 (older `TT`): 33 passed, 4 failed. The passes are all 7 finite-difference traces, chunk carry, re-anchoring, host mirror, 6 fixed-prediction, 2 small-nudge, moved-parent term, 1.9 ratio, E/M-step, large nudge, audit, one iteration, clipped metrics, CUDA graph, driver memory and 6 compiled trainers. My traces had also predicted all 33.
- The two `rtol` without `atol` failures (`TT:94`, `TT:127`): I predicted them from `torch/testing/_comparison.py:152` before reading the log. Now fixed in `TT`. TRACED to pass.
- Adam: I got this wrong. I predicted exact blocks would hold above 0.98 over five steps and that `first` might lose its sign. OBSERVED: `actor.readout_gain` 0.9754 at beta 0 and `actor.head.0.weight` 0.9785 at beta 0.9, while `first` and `second` blocks evaluated before the failure kept a positive cosine. Drift through contaminated trunk steps is larger than I estimated. I read this as real behaviour and not a bug, though I did not isolate the cause. The current one-step form should pass: gradients are near-equal, and at 1.9x scale Adam's step is close to sign-invariant.

## Checked and found clean

- Cell: Eq. 20-24 and C.1, C.2 match `terms`. Immediate terms for all seven parameters are correct. Trace recursion matches Eq. 27 and C.11, including cuts.
- Doubling scan: window and indexing with time-varying factors are right. Truncated early entries are never read at offsets that need them. T=2, 37, 768 and 1024 cover the window. Trailing dimensions broadcast. `carry` enters at t=0 with `f_0`, so a cut at t=0 clears it.
- Appendix B: E-step re-evaluates at moved latents, M-step targets are detached against feedforward values, and no gradient passes through inference. Signs and batch scale match `ppo_loss`. The fixed-prediction path converges in exactly 2 steps with beta 0.
- Ordering: `observe_done` runs after the env step and affects the next act; `link_flags` gives the same cut. `last_done` is read after `live`. Traces are tracked before `rollout_statistics`, so old log-probs and values are at phantom zero. Stored observations are those the host saw. Warmup leaves z = 0 and live = 1, matching zero `states` and `last_done`.
- Bootstraps: tail uses the end state and `tail_live`; truncation uses z at the slot with live = memory, on the pre-reset final observation. Slot indexing matches `flatten(0, 1)`.
- CUDA graph: grads are preallocated and `zero_grad(set_to_none=False)` is recorded in the graph; backward accumulates in place since grad mode is off. Traces, z and anchors are written in place in permanent Parameters; inputs are refreshed with `copy_`. Nothing reads the host during capture. Clipping, Adam and normalization happen outside. The audit reads `.grad` before clipping and writes nothing. Capture is not mixed with Inductor: `ppo_loss` is called eagerly, and `loss_model` is only used by `--history off --credit bp`.
- `np.sqrt(self.units) * ...` under `torch.compile`: Dynamo's handling looked risky by reading, but v2 has the same expression at `..._rtu_rtrl_v2.py:322, 329` and 15975's compiled trainers passed.
- Forking leftovers: no undefined names. `b_inputs`, `live`, `starts` and `cut_links` are defined on every path that reads them. `recurrent_metrics` is only evaluated when recurrent. `cell_slots` matches `clip_groups` for all three `--recurrent-heads`. No removed flag is referenced, and no import is unused. `--history off` works with both credits by reading (no job has run it).
- `select_operating_point.py`: the earlier crash is gone, because it uses the cell-free `_output`. Reads clean apart from finding 4.
- Copy model: confirmed. Appendix G.2 says "RNN with tanh recurrence and a linear readout and hidden size 128", and PC methods use "a single inference iteration with step size 1.0". So K=1 has a direct readout. Appendix C.1 loosely groups the copy task with the ReLU-readout models; 4.1 and G.2 are the specific description. `copy_task.py`'s use of an RG-LRU is a deviation, and its docstring says so.
- Matching across B-G: objective defaults, seed, init order, sampler, clip groups, LR schedule and capture path are the same code. PC consumes no RNG. Data diverge after iteration 1, as they must. The cell is built after the trunks, so trunk init is independent of it. I did not trace the control's file against this for arm A.
- Tags: `charts/episodic_return` (`T:1017`) and `losses/value_loss` (`T:1112`) persist under the names autocull reads. `FloatingPointError` on nonfinite metrics stops NaN runs.

## Not checked

- Lambda and gate initial values against the paper's choices.
- Any wall-time claim: whether arms fit `--time-limit 15m` at 8M steps, or whether `copy_task.py` fits it at 6000 batches and four rules (my rough estimate is about 20 minutes, unmeasured, which would hit the limit on 15970's successor).
