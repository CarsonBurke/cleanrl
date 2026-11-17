# Red-team review: SepClip Stream AC design and reference audit, 2026-11-01

Reviews `docs/sepclip-stream-matched-design-20261101.md` ("the design") and `docs/stream-ac-reference-audit-20261101.md` ("the audit").

**Verdict: do not implement the design as written.** Its network, gradient and contract work holds up, and no re-architecture is needed. Three things must change first:

1. The kappa rule. It sets the step size and fails on the paper's own kind of stack.
2. The "paper version" label on S0. S0 uses non-paper lambda, tau and kappa.
3. The autocull decision. Its stated reason is backwards.

After those edits and the smaller fixes below, implementation can start.

`V4` = `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py`. `SD` = streaming-drl, `MX` = memorax at `94dd21db`.

## Method and limits

No mlq jobs, training or environment steps. I ran these directly, on one CPU thread:

- reading TensorBoard scalars and snapshot tensors
- comparing a V4 `Agent` init with the v12 initial checkpoint
- a small autograd script on freshly initialized networks with synthetic observations (AR(1), per-dimension step rms 1.15, the design's 1.1-1.2 range)

The script is not the design's bound measurement. **All E values labelled "synthetic" are at initialization on fake inputs.** They show scale and like-for-like ratio only. I did not compute E on saved control weights, because that is the design's mlq job. The reference trainers were not run; the paper stacks in the script are my re-implementations from source.

## Verified defects, most severe first

### 1. The kappa rule fails its own identity on a paper-like stack

The design says the rule "restores Eq. 3's assumption" and that "if E <= 1, this is exactly the paper's value". It treats the paper-like stack as being at about 1: "reached 1.01 on one sample" (design 2.3, from `benchmarks/rtu_stream_ac_v1/results.md:132`).

Evidence:

| Stack | Source | Median | p90 | Max |
|---|---|---|---|---|
| v1 S1 | logged `stream/eq3_entry_max_proxy`, 211 samples | .61 | 1.44 | 2.90 |
| v1 S2 | same, 210 samples | .64 | 1.12 | 2.85 |
| v1 S3 | same, 195 samples | .69 | 1.58 | 5.61 |

So 1.01 is not the maximum. The proxy passes 1 by p90 in all three runs, which learned at fixed kappa.

Like-for-like critic E at init on the same synthetic inputs:

| Stack | E_v p50 | E_v p99 |
|---|---|---|
| Elsayed 128, LeakyReLU, LayerNorm, sparse | 2.31 | 3.73 |
| Farr-shaped 64, tanh, LayerNorm, sparse, no RTU | 1.91 | 3.17 |
| SepClip | 3.43 (projected) | 5.20 (projected), 5.29 (raw) |
| SepClip actor, E_pi | 2.08 | 8.0 |

Applied to those numbers, the rule gives kappa_v about 10.6 and kappa_pi about 24, against the paper's 2 and 3. The like-for-like critic ratio against paper stacks is only 1.4-1.7.

The design itself shows kappa is the effective step size: with `M > 1`, the L1 step is `|delta|/kappa`. I confirmed that branch: synthetic `||z||_1` is about 4500 at lambda .95, so the critic is clipped whatever alpha is.

**Consequence.** The rule could cut both step sizes 5-8x below the paper on an arm that only reaches 1.5-3M steps. It would apply a correction the paper stacks never received, then present S0 as the paper rule. A low return would then most likely reflect this constant. The real number needs the bound job, but the logic fails regardless of its value: an E-based correction anchored at 1 is not anchored to any stack that actually runs ObGD.

**Is it a sweep or an arbitrary threshold?**

- Not a sweep. It yields one value, fixed before returns.
- Not a result threshold.
- It is a new hyperparameter derivation: p99, `max(1, .)`, and "larger of two states" are unanchored choices that together set the learning rate.
- Both measurement states are also off-trajectory. One is an Adam-trained 4M critic the stream will not reach.
- The actor half has no derivation, as the design concedes.

**Fix.** Use the paper constants, kappa_pi = 3 and kappa_v = 2 (`SD origin/2024:stream_ac_continuous.py` l149-150, F.4), in both arms. Farr's 1.5/1 is specific to masked tasks. Keep E and signed xi as logs only. If an arm then shows sustained xi > 1, that is measured evidence for a later version. The saved-state E job becomes optional reporting, and if it runs it should measure a paper stack with the same estimator.

### 2. S0 is not the paper version, and the choice is filed as preservation

The design calls S0 "the paper version of the control". S0 changes all three learning-rule constants the papers specify:

| Constant | Elsayed v2 code | Farr Table 4 | S0 |
|---|---|---|---|
| lambda | .8 (l146) | .8 | .95 |
| entropy tau | .01 (l148) | .01 | 0 |
| kappa | 3/2 (l149-150) | 1.5/1 | rule |

The section heading calls these "departures made to preserve SepClip". The user's preserve list is observations, network, activation, normalization, action distribution and execution settings. The intended change is learning rule and temporal credit. These constants sit inside the intended change, so holding them at control values narrows the request without saying so.

**lambda .95.** The mathematics survives my attempts to break it (item 5), so the design's argument is coherent. It answers a different question, though: "ObGD applied to the control's credit estimator". Three further points:

- Elsayed's Fig. 8 ablates only lambda 0 vs .8.
- The match is to the first epoch only. Control clipfrac is .12-.28 through 3M, averaged across the 10 epochs [run], so later epochs are not this gradient.
- Farr's .95 is on a designed memory chain. It offers no MuJoCo support.

**tau 0.** Restoring the paper's tau costs little, and it would remove a listed departure. But tau .01 is not the same pressure on Beta. dH/da is -.012 at a = b = 20, -.077 at a = b = 2, and (-.044, +.285) at (20, 2). Against cotangent rms about .24, that makes the term about .05-1% of the score, usually weaker than Gaussian's dH/dlog_std = 1 against a score rms of about 1.4. So paper tau would be faithful and nearly inert at high concentration. Report it that way, not as entropy control. The update also needs trigamma in the graph.

**Fix.** S0 uses lambda .8, tau .01 and kappa 3/2. Do not add matched-constant arms, as that would become a sweep. If the main agent prefers .95 and tau 0, it must rename S0 ("ObGD on control credit") and put the choice to the user at the top of the document.

### 3. The autocull rationale is backwards

The design picks `--enforce health` because "plateau culling can fire from 1.5M" under `--enforce all`. But `enforceable()` returns true for plateau under both modes (`scripts/autocull.py:704`; the comment at l885 says "`plateau` IS enforced"). `--enforce all` adds only `dead` (600k-1M, below .35x) and `behind` (from 3M).

The other claim fails too, at least for S0: "health reaping still removes NaN or stalled runs". `--ref` is appended to `protect` (l1034-1035), and protected jobs skip judgment (l865-867). So S0 gets no reaping. The default `--stall` of 900 s (l1001) equals the 15-minute job cap, so it cannot fire first in practice.

**What the proposed command actually does:** it can cancel S1 from 1.5M if its slope is below 2%/1M and it sits below .75x of S0's progress, and little else. That is the kind of result threshold the user barred, and it would cut the curve the arm exists to produce. v1's S1 rose only 1751 to 1840 from 1.5M to 2M, so flat stretches on this rule are plausible.

**Fix.** Run autocull without `--yes` so verdicts are recorded and nothing is cancelled. State the reason plainly: the user's no-threshold constraint overrides CLAUDE.md's `--enforce all` for this campaign, the mlq time limit bounds compute, and the trainer raises on nonfinite parameters.

### 4. The RTU comparison cannot conclude what section 5 offers

Section 5 says (S1 - S0) vs (A_rtu - A_off) can show "whether the sign and persistence of RTU's gap differ". Trailing-20 values [run]:

| Step | A_rtu - A_off | v12 - A_off (same settings) |
|---|---|---|
| 500k | +228 | +387 |
| 1M | +593 | +491 |
| 1.5M | +358 | +469 |
| 2M | -78 | +155 |
| 3M | -461 | +139 |

The batched gap flips sign inside the reachable window. The -1871 deficit the design cites is at 8M. The same-settings difference is as large as the RTU gap through 1.5M, and the design quotes only the 469 at the end of the run as its example of that variation. The difference-in-differences therefore has no stable batched term to compare with.

**Fix.** Show the four curves side by side and remove this row's "can say". Do not imply any link to the 8M deficit.

### 5. The frozen-parameter identity is stated for a step the rule does not take

The identity `sum delta_t z_t = sum A_t grad_t` is correct at constant step. I reproduced it to 1e-15. Under ObGD the coefficient of g_k is `sum_t s_t (gamma lambda)^(t-k) delta_t`, with `s_t = 1/(kappa ||z_t||_1)`, so it is a reweighted advantage and not A_k.

**I tried to make this matter and could not at init.** The cosine to the forward view was 1.000 at both lambdas, with `||z||_1` p5-p95 within about 7% of its median (4187-4791 at .95). The exception is the episode start, where `||z||_1` is about 731 and rises as the trace fills, so steps there are up to 6x larger. This is a statement and test defect, not an algorithm defect, and it could differ on trained weights.

**Fix.** Reword 2.2. Test 8 as written cannot pass on the trainer's real update path. Assert the constant-step identity on a dedicated path, plus the weighted form above on the real ObGD path.

### 6. "Unavoidable" contains avoidable differences

The user asked for unavoidable differences to be identified.

- **One env.** D5 is filed as unavoidable, and D9, the same difference, as removable. It is a choice in favour of the paper. Merge them under removable-and-kept.
- **No warmup.** D5 says V4:1231 disables warmup at one env. That line gates staggering. A 16000-step normalizer warmup with stochastic actions and no updates is possible and would match the control's learning start. The paper learns from step 1, so keeping no warmup is defensible, but it must be listed as a decision.
- **Physics threads.** Effective threads falling from 2 to 1 follows from one env; it is not independent.

### 7. Execution match: closes an open item, and one row is missing

Job 16003's recorded env (`attempts/12779/command.json`) has `CLEANRL_ENV_SPIN=5000`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. It ran with `maxParallelRuns` 6 and `--env-threads 2`, recorded in the run text.

So the control is matched on threads flags and BLAS limits, and **not** on spin, which the design omits from the contract table and lists as unknown. Spin should only affect timing [inferred from `cleanrl/shared/mujoco_env.py` and `mujoco_batch.c`; not tested for returns]. The stream's no-spin choice is right under the shared CPU limits. Add a table row, delete the "not established" item, and note that the 330 us env figure in the 16-env estimate was measured with spin on.

### 8. D14 omits topology, so S1 is not "Farr's RTU"

Farr inserts the RTU "between the input and output blocks" (`paper.md` l549). S1 uses V4's zero-gated residual branch, while V4 also has `--topology insert` (V4:131-132). Keeping the residual form is the right choice for preserving SepClip and matches A_rtu, but D14 does not list it. Section 4's "What Farr's RTU credit adds" reads as isolated, although section 5 correctly treats it as a package.

Also unlisted:

- no Taylor correction (absent from MX too)
- Farr's attribution of higher sensitivity staleness to large ObGD steps (`paper.md` l428-436), which matters for this rule

**Fix.** Add these to D14 and reword the question as "V4's RTU branch and credit under this rule". Treat gate and `branch_share` curves as required reading. S1 starts identical to S0 apart from dilution of the L1 budget, so a gate that barely opens means "RTU was not engaged", not "RTU adds nothing".

### 9. D7's range is wrong for the reachable window

"Pre-clip norms .007-.06" comes from later points. Critic means are .44 at 32k and .24 at 500k. Actor means are .11 and .07. None exceeds .5 through 3M, so "little" probably survives, but these are means over updates and per-update maxima were not logged. Correct the range.

### 10. The audit's `optim.py` provenance is wrong

The audit says `optim.py` last changed in `ba54877` (2024-11-12). With `--full-history` the only commit touching it on `origin/2024` is `40bd4a6` (2024-11-10). `ba54877` changes only `normalization_wrappers.py`. Its conclusion, that the file predates arXiv v2, still holds. Correct the hash.

## Judgment calls

**A. The scale check and D13 understate how normalization acts under ObGD.** On the clipped branch `||z||_1` cancels and `|delta|` does not, so the L1 step is `|delta|/kappa`. Any reward-scale difference is therefore a step-size difference, unlike under Adam. That matters in three places:

- D13 calls the normalizer differences "likely minor". The audit also records that the paper's reward trace resets at truncation (SD v2 `normalization_wrappers.py` l79-80, v3 `obs_reward_transforms.py` l60-63), while SepClip's never resets on HalfCheetah, which has no terminations.
- The normalizer's cumulative variance depends on the learner's own return history, so a slower learner sees larger normalized rewards. In the 4M control batch r has mean .031 and std .0076.
- The design's scale check uses delta from a 4M Adam critic.

I would not change the normalizer, since the user required it preserved. Log |delta| and reward std over the whole run, and read S0 with them.

**B. Actor output scale under one L1 budget.** The v12 actor at 4M has gains of 1.9-2.6 (from 1) and biases of .2-.6. Concentrations of about 20 need y of about 20, which unit head rows reach only with gain growth. Under Adam these scalars get per-coordinate steps. Under ObGD their share of about 13k entries is small (the critic's bias-entry share is about 2e-4 of `||z||_1` at .95 at init). The design worries about concentration collapse with tau 0. The opposite failure, concentration that cannot grow, is at least as plausible. Log gain and bias trajectories. This is hypothesis, not measured.

**C. Two arms is the right set,** given paper constants. A critic-only arm and a 16-env arm should stay held.

**D. Reach.** The design's limits are honest: 1.5-3M is where the control is at 3592-5758 of 8923, so only an early-curve read is available. The user should hear that up front, since this cap cannot yield an 8M verdict.

**E. Cost estimate.** The arithmetic reproduces. The basis is weak: a judgment multiplier applied to a GPU share that includes fixed launch and read latency, likely biasing it pessimistic, and S3's 6488 SPS at run end goes unused. It decides nothing, because S0 measures itself, so it needs no job.

## What I tried to break and could not

**Contract table.** Every V4, HA and VN citation I opened matches, except that V4:1364 is only a weak citation for "no mask". The control's flags in section 0 match job 16003's argv and hyperparameter text. Also confirmed:

- checkpoints 595, 2460, 3592, 4693, 5758 and last-20 8923
- `rtu_rtrl_v1_true_control` identical at the eight checkpoints I read
- v12 at 8454, with the same settings on the flags compared
- `rtuaudit_B_off` at `num_minibatches=4`
- entropy from 3.40 to -4.39
- deltas: median .015/.014, p99.9 .32/.26, max .75/.95, none above 1

I did not open V4's `track` to the end of its scan or the full RTU influence code; I sampled V4:296-298, 330-347, 376-395 and 413. They match 2.6's description.

**Gradients.** The VJP in 2.1 matches autograd to 3e-15 for critic and actor Beta score (actor 13262 and critic 12536 parameters, FP64). Fisher values .026, .0013 and .10 reproduce, the last two per unit (1,1) and (1,-1).

**Control objective.** At ratio 1 the actor gradient is -A grad log pi / N, because `torch.max` splits a tie evenly between two equal gradients. The critic's is -.5 A grad V / N (V4:776-787), as the design states. Termination and truncation handling match `ppo_loop.py:61-75`.

**ObGD bound.** `|xi| <= E/(kappa delta_bar)` holds on both branches. Alpha cancels when clipped. The paper's sign convention is as the design says (Eq. 2 subtracts the update). `z^T P v` satisfies Hölder on `Pv`.

**Retraction.** Projection barely changed E (5.20 vs 5.29), so P is correct but not material at init. The radial L1 charge is conservative, and it matches the control's raw-gradient-then-retract order at V4:1472-1476.

**v12 snapshot.** Its Agent init matches a V4 seed-1 CPU build within 1.2e-7 after normalization. Snapshot keys contain what the E job needs (`normalized_transition_obs`, flags, `native`). The v12 file's `matrix_method=anvil2` is inert when `actor_optimizer=adam` (`..._transition_microscopy_v12.py:213`, by reading that branch's first lines only).

**Feasibility.** Feasible. The departures from `staggered_envs`, `make_host_mirror`, `RolloutTransfer` and `ppo_loop` follow from having one env and no rollout, and they are stated. Triton has no digamma entry (confirmed by grep), though `lgamma` exists. `--time-limit` exists in mlq.

**"Not established" on Inductor digamma.** The control's compiled loss differentiates Beta log-prob, so a digamma appears in its AOTAutograd backward path and it ran [inferred, not inspected]. Not a blocker; the hand approximation stands.

## Test gaps

Tests 1-7 and 9-16 are sound in intent. Add or change:

- **Test 8:** split as in item 5.
- **Entropy:** if tau is restored, the hand trace term and trigamma against `Beta.entropy` autograd, and sign(delta) applied before the trace.
- **Trainer order:** one integration test on recorded transitions asserting delta uses `V(x_t; w_t)` and `V(x_transition; w_t)`, the next tape uses updated weights, and logits used for sampling come from the updated actor. The unit tests cover parts, not this sequence.
- **Pin constants:** test 15 should pin lambda, tau and kappa to whichever decision is made.
- **Test 16 becomes optional** if the kappa rule is dropped.

## B. Reference audit: sampled claims

**Verified**

| Claim | Evidence |
|---|---|
| v2 mapping | `origin/2024` tip `407dca7` 2025-03-01. ObGD at `optim.py` l3-31. `AdaptiveObGD` at l33 not imported (`stream_ac_continuous.py` l8). Defaults lambda .8, tau .01, kappa 3/2. The reading list's edition is arXiv v2 by manifest |
| v3 mapping | `origin/2026`: `b676826`, `9326fc3`, both 2026-09-21. `optimizer.py` per-element `max_v`, defaults 1e-4 and .99995, reset zeroes e only. Defaults 1e-4/2e-4, 128, .95, 5M |
| Non-affine LayerNorm | v2 `F.layer_norm(x, x.size())`, v3 `elementwise_affine=False`. This also closes `results.md`'s unverified note |
| HC P mask | `MX memorax/environments/brax.py:17` is `[0,1,2,3,8,9,10,11,12]`, V at l18. Hopper and Walker are pure splits at l22-29. Paper text says "masked velocities" (`paper.md` l344) |
| 192 | Table 4 and l549 say "RTU hidden dimension 192". `rtu.py` l58-74 and l103: complex, 2H outputs. Paper's 192 as `hidden_dim` remains inference, as the audit labels it |
| h, S, z | `rnn.py` l110-119 resets carry and S on done, retained otherwise. `rtu.py` l181-182: stale recursion with tanh'. `stream_ac.py` l225-231, l307-313, l273. Alg. 2 says "episode terminated". Init matches l17-24, form l99-102, dense B l65-74 |
| Gradient averaging | None in SD (single sample). MX `.mean(axis=0)` l215, with per-env `z_sum` and step at l196-201. `examples/stream_ac_gymnasium.py:19` is CartPole with 16 envs and passes `gamma` only to the head. MinAtar is 1 env |
| Commits | `e5b04d86` ancestor of main, `v1.0.0` = `076afb3e`, `6c24fca0` and `d7abaf4e` 2026-04-14, `7fdbe288` 2026-03-16 and titled as stated. No `taylor` in MX tree or commit messages |

**Defect:** item 10 above.

**Not verified**

- figure reads (Fig 1b, 3, 14, 17)
- the upstream Brax observation order, since no local source was found, so "4 positions, 5 velocities" stays inference
- `assets/paper.pdf` against arXiv v3
- `paper.md` l172 and l1306
- audit section 2.3's drift numbers and 2.5's ridge numbers
- whether any Memorax commit is Farr's: still unknowable from these sources, as the audit says

**Missed, bearing on the design**

- Farr's statement that ObGD's step size drives staleness (item 8).
- The MX multi-env form is `mean_i(s_i delta_i z_i)` with a per-env budget. The design's 16-env discussion writes `mean_i delta_i z_i`. Use the code's form if that arm is ever revisited.
- `stream_rac_continuous.py` in v3 is unmentioned. It uses a Q function and reparameterized actor, 256 wide, tau .025. No bearing on AC here. It does rule out "v3 is only AC".
- The audit's "reward trace: likely minor" needs judgment A's caveat.

## Decisions needed before implementation

1. Paper constants for S0 and S1 (recommended) or an explicitly renamed matched-credit S0. This is the one scope call worth putting to the user.
2. Autocull in dry-run, stating the departure from CLAUDE.md.

Everything else is a document or test edit.
