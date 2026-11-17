# RTU mechanism audit, 2026-11-01

Why does the RTU branch lose to its control, and do smaller or fresher updates help? All runs are HalfCheetah-v4, seed 1, with lr 0.0024 unless stated.

## Conclusions

- **The deficit depends strongly on the update regime.** At the saved config the RTU loses 1871 points. With minibatches of 4096 and 40 steps per rollout (B) it is level with its control, and this holds at 4M, 6M and 7.8M.
- **RTU improved in both first-matrix regimes.** RTU went from 7052 to 8768 in B and 8429 in C. It reached parity at best; RTU on both networks never clearly beat a matched control.
- **This is not denoising.** Gradient agreement between batches is lower at size 4096, not higher. Smaller batches help despite more noise per step, and the cause is not established.
- **No bug was found.** There are real gradient approximations, listed in the audit below, but none tracks the score pattern across cells.
- **One open lead:** a recurrent critic with a Markov actor under B scored 9674, the best number here. Trailing-20 before 2M, 4M, 6M and 7.8M is 5358, 7086, 8955, 9291 against the control's 4630, 6467, 8419, 9024, so the lead is positive across the curve. The final 1158 is partly a control tail dip. Mechanism unresolved; artifact diagnostics are in `benchmarks/rtu_critic_v1/diagnostics.md`.

One seed cannot settle any of this. A same-config control moved 469 points once, and the BP rule on the RG-LRU trunk later moved 1301 points (`benchmarks/tpc_rtrl_v1/results.md`). Single pairs set no noise bound, so no fixed threshold is used here; gaps are read by persistence along the curve and by mechanism.

## Verified semantics

Line numbers refer to `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v2.py`.

| Item | Behaviour | Line |
|---|---|---|
| Update shape | 16 x 1024 = 16384 samples, 1 minibatch, 10 epochs: 10 full-batch Adam steps per rollout | 80, 88, 90 |
| Order | Recurrent runs use the whole rollout in order; they never shuffle | 1075 |
| Minibatch limit | Rejected by validation, not by theory: stored z and traces are per-transition, so v4 indexes them | 829 |
| Behaviour z | Host mirror advances z during the rollout; `track` rescans the same observations and start state | 596-603, 350-390 |
| Old log-probs and values | Computed once after `track`, at the anchor, where the phantom term is zero up to float noise | 1044 |
| Between epochs | z and traces are not rebuilt. `linearized` uses anchor z + S*(psi - anchor) + one-step encoder term | 415-418 |
| LR anneal | Per rollout, starting at full lr and linear in iteration count; steps within a rollout share one lr | 995 |
| Clip | With the control's flags, ratio clip is 0.2 both ways and value clip is off | 730 |
| KL | No KL stop (`target_kl` None). `approx_kl` is the last update only; clipfrac averages all updates | 1097, 1104 |
| Grad clip | Separate 0.5 budget for each of 6 groups. Observed actor pre-clip norms stay at or below about 0.13, so it was inactive | 902-906, 1090 |

## Static audit against arXiv 2605.24709

**No concrete bugs found** in v1-v3 for:

- Mirror and device recurrence: the kernel matches, and v2 tests pin it across resets.
- Trace recursions: I re-derived the nu, omega and W terms.
- Reset handling: link t-1 to t is cut when the env ended at t-1.
- Truncation bootstrap: it advances one step from the stored z_t (1047-1056).
- Value targets and old log-probs: both use behaviour z.
- Rollout-boundary carry.

v4's A arms reproduce v1's 8923 and 7052 exactly, with diagnostics on, so telemetry leaves the baseline trajectory unchanged. A bypasses slicing, so only v4's tests cover the slicing itself.

**Undocumented deviations.** `docs/sepclip-rtu-rtrl-results.md` calls the recurrence "paper Eq. 5", but:

- Eq. 5 is h = Lambda h + W x. The code adds an LRU-style gamma = sqrt(1 - r^2) (v2:233-234, 336).
- The code L2-normalizes x and z (v2:322, 328).

The results doc already lists the Beta policy, 32 units, batched PPO and the truncation reset.

**Observation-norm drift: not a problem.** The largest per-dimension shift of the running mean over one diagnostic interval (16 rollouts at T=1024) is about 0.03 std late in training and about 0.45 std before 1M. Median memory is 3-4 steps and maximum about 36-48 across cells, so the shift within z's window is far smaller.

**v3 input fusion** (separate from the residual branch measured here): z joins the observation in unit-L2 rows with 64 of 81 input columns. By column count, a random row starts with most of its energy on z. This is arithmetic, not a measurement.

### Coordinator's audit items

**Stale anchor after refreshed rescans** (v2:408-413, v3:399-402, v1:394).

- Forward z is rescanned, but the q, nu and omega traces stay from rollout start. This is confirmed.
- Synthetic FP64 finite differences with psi moved 5%: relative error is 0.80 for nu, 0.45 for omega and 0.59 for inject.
- In real training the error is much smaller. Refreshed against BPTT cosine is 0.99-1.00 for nu and inject after 1M, across A, B and C.
- Most of the stale gradient error therefore comes from stale z, not stale traces. Stale against BPTT is about 0.31-0.90 for nu, omega and inject after 1M across A, B and C.

**Historical encoder credit** (v2:399-401, v3:388).

- `project` and the first stage get current-step credit only. This is confirmed.
- FD relative error at the anchor is 1.34 for `project` and 0.22 for `first`. Other blocks are about 1e-9, so the existing exactness claim does not cover the whole network.
- In real training, `project` one-step against BPTT cosine is 0.51-0.90 with norm ratio 0.53-0.89.
- `first` cosine is 0.93-0.99 because its direct path dominates.

**The RTU paper does not freeze its encoder; the frozen embeddings the review named belong to the tPC paper.** arXiv 2602.18131 keeps pretrained embeddings frozen in its WikiText and translation models, so that reasoning does not transfer to the RTU paper, where I found no such statement. A search for frozen, freeze and embedding finds nothing, and the Methodology section describes an encoder trained with this same one-step approximation ("backpropagating through the head, a single step of the recurrence, and the encoder"). One-step encoder credit is the paper's method, not an extra approximation here.

## Experiments

### Arms

Every run uses `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py` with the shared flags `--env-id HalfCheetah-v4 --num-envs 16 --total-timesteps 8000000 --seed 1 --env-threads 2 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 --compile --compile-mode reduce-overhead --learning-rate 0.0024`.

Each cell then adds `--num-steps`, `--num-minibatches`, `--update-epochs`, and `--history off` or `--history rtrl`. All are submitted with `--time-limit 15m --max-parallel-runs 6`. `scripts/audit_rtu_matrix.py` defines them and produces the tables.

| Cell | T | MB | Size | Epochs | Steps/rollout | Reuse | Adam travel vs A | Predicted before running |
|---|---|---|---|---|---|---|---|---|
| A | 1024 | 1 | 16384 | 10 | 10 | 10 | 1x | Reproduces 8923 and 7052 |
| B | 1024 | 4 | 4096 | 10 | 40 | 10 | 4x | Gap narrows if update regime matters |
| C | 256 | 1 | 4096 | 10 | 10 | 10 | 4x | Narrows if freshness matters |
| O40 | 1024 | 1 | 16384 | 40 | 40 | 40 | 4x | Second stage: steps alone |
| M4E3 | 1024 | 4 | 4096 | 3 | 12 | 3 | 1.2x | Second stage: batch size at about A's steps |

**Reading the outcomes**

- A to B changes batch statistics and step count together, plus Adam travel.
- B to C changes freshness and also GAE segment length, so the two are confounded.
- A and C alone are only a package screen.

**Deviations from the queue doc**

- O40 and M4E3 replace its second-stage cells because they form a near 2x2 with A and B at one batch size. M4E3 is 12 steps, not 10, and reuse differs across the 2x2.
- `--recurrent-heads critic` was repeated for B only.
- L1 and the refreshed arms were not run, so Adam travel is not separated.
- The earlier P128-first plan was withdrawn before anything was submitted, so no earlier job confounds a factor.

### Results

Returns are windowed means at matched steps. CI is the 95% interval over the last 20 episodes.

| Cell | Arm | Job | Last 20 | CI | @4M | @6M | @7.8M |
|---|---|---|---|---|---|---|---|
| A | off | 16003 | 8923 | 113 | 6818 | 8171 | 8691 |
| A | rtrl | 16004 | 7052 | 224 | 5801 | 6495 | 6976 |
| B | off | 16005 | 8516 | 1058 | 6814 | 8310 | 9056 |
| B | rtrl | 16006 | 8768 | 826 | 6914 | 8283 | 9029 |
| B | critic | 16038 | 9674 | 70 | 7130 | 8583 | 9176 |
| C | off | 16007 | 9078 | 1048 | 6243 | 7746 | 9087 |
| C | rtrl | 16008 | 8429 | 389 | 6745 | 7658 | 8398 |
| O40 | off | 16034 | 7457 | 545 | 6476 | 7064 | 7561 |
| O40 | rtrl | 16035 | 6831 | 100 | 5313 | 6168 | 6798 |
| M4E3 | off | 16036 | 7628 | 579 | 5994 | 7138 | 7767 |
| M4E3 | rtrl | 16037 | 7275 | 209 | 5604 | 6653 | 7187 |

rtrl minus off, in points:

| Cell | Last 20 | @4M | @6M | @7.8M |
|---|---|---|---|---|
| A | -1871 | -1017 | -1676 | -1715 |
| B | +252 | +100 | -27 | -27 |
| C | -649 | +502 | -88 | -689 |
| O40 | -627 | -1163 | -896 | -763 |
| M4E3 | -352 | -390 | -485 | -580 |

**What these support**

- **A to B is the most stable effect.** The gap moves by about 1100-1700 at 4M onward; at 2M it does not narrow (A -201, B -430).
- **A to C** is larger than one observed drift of 469, but the C gap is unstable across steps.
- **B to C is not resolved.** It is 662 at 7.8M but 61 at 6M and reversed at 4M, and it carries the GAE confound.
- **O40 and M4E3 narrow the gap mostly because the control fell.** Control drops 1466 and 1295 from A while RTU moves only -221 and +223. Only B raises RTU a lot (+1716 last-20) while its control stays about level (-407 last-20, +139 at 6M, +365 at 7.8M). Neither more steps alone nor smaller batches alone reproduced that.
- **Post hoc, unverified pattern:** for the control, cells with sample reuse 10 (A, B, C) beat reuse 3 and 40, so the saved config may sit on a tuned ridge. This does not hold cleanly for RTU, where M4E3 (reuse 3) edges A.
- **Adam travel is not separated.** B and C carry 4x the nominal travel per sample, so B's benefit could be travel rather than batch size. O40 has the same 4x and did not help.

### Diagnostics

Each phase mean covers few samples, about 4-11 diagnostics, and single cosines are noisy. Values below are 6-8M unless noted.

| Measure | A off | A rtrl | B off | B rtrl | C off | C rtrl | O40 rtrl | M4E3 rtrl |
|---|---|---|---|---|---|---|---|---|
| Actor KL per rollout | .010 | .008 | .020 | .021 | .023 | .029 | .034 | .010 |
| Branch params moved alone (not a partition of the row above) | | .002 | | .009 | | .004 | .021 | .002 |
| Entropy | -4.22 | -4.76 | -5.32 | -5.45 | -5.98 | -7.39 | -5.65 | -3.35 |
| Explained variance | .951 | .929 | .957 | .933 | .974 | .936 | .921 | .949 |
| Branch share | | .45 | | .36 | | .46 | .37 | .48 |
| Trunk gain | | .80 | | .86 | | .80 | .86 | .71 |
| Recurrent participation | | 3.8 | | 7.9 | | 3.5 | 6.0 | 5.3 |
| Stale-z KL | | .0002 | | .0023 | | .0004 | .0082 | .0005 |
| Stale vs refreshed, readout grad | | .90 | | .67 | | .86 | .15 | .93 |
| Median memory, steps | | 3.6 | | 4.3 | | 3.0 | 4.0 | 3.5 |

Gradient cosine between independent env halves, by phase (<1M, 1-3M, 3-6M, 6-8M):

| Block | A rtrl | B rtrl |
|---|---|---|
| Trunk `first` | .13 .04 .07 .02 | .06 .07 .07 .09 |
| Branch `readout` | .14 .03 .04 .02 | .01 .02 .01 .02 |
| Branch `inject` | .09 .00 .06 .03 | .01 .04 .03 .01 |

- At B's own 4096 size, `first` is .00 .00 .03 .05 and `readout` is .00 .01 .00 .00.
- A's control `first` is .09 .15 .08 -.03.
- Previous update against fresh-rollout gradient cosine is about 0 in every trunk and branch block after 3M, in control too.

End-of-run frozen-policy ablation, 16 episodes per mode. Standard deviations were large for some modes (B control's full-policy std is 2195), so differences of a few hundred are unresolved.

| Mode | A | B | C | O40 | M4E3 |
|---|---|---|---|---|---|
| Full policy | 6842 | 8849 | 8632 | 6978 | 7221 |
| Branch removed | 5727 | 7846 | 2903 | 5564 | 3842 |
| Mean recurrent direction | 5083 | 8180 | 5063 | 6249 | 3971 |
| Another env's direction | 2043 | 4809 | 458 | 3760 | 831 |
| Links cut | 6164 | 8568 | 7330 | 5797 | 5306 |

The trained policy depends on the branch per state: scrambling the direction costs more than cutting links everywhere. How much of the branch's value is memory varies by cell. Cutting links costs 23-28% of the branch-removal loss in C and B, but 57-84% in A, M4E3 and O40.

Controls at the same evaluation scored 8821, 8426 and 9489 for A, B and C.

Return R^2 from the actor's direction rises when z is added (A: .26 to .51, B: .64 to .75), but this probe is linear over a representation not built to predict returns. In the critic, h + z at A (.89) only about matches the control's h alone (.91).

## Verdicts

| Hypothesis | Verdict | Why |
|---|---|---|
| 1. Information: z hides observations | **Not supported for the residual branch, one seed** | The trunk path is preserved and the same branch reaches parity in B. |
| 1b. Information: z adds nothing useful | **Unresolved** | HalfCheetah is nearly fully observed, and no RTU arm on both networks clearly beat its control. Memory stays at 3-4 steps. This needs an arm where memory can pay. |
| 2a. Branch gradients noisier than trunk, causing the A deficit | **Not supported** | In A their cosines are similar and within sampling noise; pre-clip norms are small. |
| 2b. Smaller batches denoise RTU | **Not supported, one seed** | Agreement at 4096 is lower than at larger batch, yet the score rises. |
| 2c. The deficit depends on optimizer regime | **Supported, one seed, mechanism unknown** | The A-to-B gap change is about 1100-1700 at matched steps from 4M. Batch size, step count and Adam travel are not separated, and they interact. |
| 2d. Branch inflates the function-space step | **Not supported for A late, one seed** | RTU KL is at or below control. B's early KL is higher, yet B scores better. |
| 3. z staleness | **Partly unresolved** | Apparently not necessary: B is staler than A and reaches parity, and M4E3's stale gradient cosine is the highest without recovery (its stale KL is about A's and C's). But v1 `refreshed` at A gained 1154 at 6M over rtrl (`docs/sepclip-rtu-rtrl-results.md`), which v4 did not rerun. |
| 4. Trunk interference | **Not sufficient; unresolved as contributor** | C has A's share, gain and rank but +1377. O40 has B's share and gain but scores 6831. Branch-path gradient into `first` is 0.36-0.70 of the direct path and nearly orthogonal; its effect is unknown. |
| 5. Bug | **None found** | Static audit, exact reproduction and 18 tests. Approximations are real but stable across cells. |
| Smaller or fresher updates help RTU | **Supported in absolute score, parity at best** | One seed. Part of the narrowing in other cells is control decline, and B and C are packages. |
| Encoder-credit truncation causes the A deficit | **Not supported** | Cosine is similar or worse in B, where parity returns. Whether it limits learning long memory is unresolved, and it is the paper's approximation too. |

## Limitations

- **Load.** Arms 16003-16008 ran at host load 73-80 with other projects' builds, about 165k aggregate SPS and about 2.1 GiB swapped per process. Compare returns at matched steps only. Their wall time and SPS are not model cost.
- **Single seed.** The large CIs in B and C come from low-return episodes in the last 20, so the last-20 mean is unstable there. The matched-step means are the better read.
- **Cells are not clean factors,** as described above. The 2x2 was chosen after seeing A and B.
- **Only HalfCheetah was run.**

## Cost

Model cost comes from 1M-step jobs 15997-16000, median per-rollout spans, and is not learning evidence. Other queue load may affect them.

| Regime | Arm | Update | Traces | Per-rollout total |
|---|---|---|---|---|
| B (T 1024) | off | .042 s | | .26 s |
| B (T 1024) | rtrl | .073 s | .013 s | .32 s (+23%) |
| C (T 256) | off | .012 s | | .069 s |
| C (T 256) | rtrl | .015 s | .007 s | .079 s (+15%) |

Telemetry overhead is separate from model cost. Diagnostics took about .05-.08 s per firing in the cost jobs and 0.15-0.20 s per interval on the RTU arms under load, which is more than an update. They fire every 262k steps plus one follow-up. Every 8M arm finished inside the 15-minute cap.

## Before a streaming RTU test

1. Separate batch size, step count and Adam travel, using a lower-lr arm at B's shape. Streaming's benefit cannot be predicted until the B effect is attributed.
2. Confirm the A-to-B gap by mechanism from saved artifacts, not by adding seeds, which is outside this work's constraints.
3. Diagnose B `critic` from saved artifacts. If its value contribution is real, a critic-only streaming variant becomes a candidate.
4. Use a task where memory can pay, such as masked velocities, under regime B. Unmasked HalfCheetah cannot show memory value, and the masked arms so far ran only at A.
5. Decide on `project`'s historical credit, either accepting it as the paper's approximation or testing a frozen projection.
6. Do not assume streaming denoises. Measure gradient agreement at its update size, because it fell here as batches shrank.

## Jobs and files

- Tests: 15969 passed 18/18. 15968 was cancelled before start and replaced by it.
- Cost: 15997-16000.
- First matrix: 16003-16008.
- Second stage: 16034-16038.
- `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py`
- `tests/test_sepclip_rtu_rtrl_v4.py`
- `scripts/audit_rtu_matrix.py`
