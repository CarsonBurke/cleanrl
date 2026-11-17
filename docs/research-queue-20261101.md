# Research queue, 2026-11-01

This is the ordered research plan. It is not the GPU queue: an item here has no GPU job
until its row names an `mlq` job ID. Check live jobs with `mlq status`.

Rules for every run: main repository, shared `runs/`, versioned variant files, seed 1, no
added seeds, `mlq` with `--time-limit 15m`.

The order comes from the user's messages of 2026-11-01 and applies to the RTU agenda. It does
not ban unrelated TD7 work. Similar gradients do not imply a GPU speedup, so cost is measured
separately from returns.

## Ordered steps

States: `waiting` needs an earlier step, `ready` can be submitted now, `queued` and `running`
have a job, `done` has a recorded result.

### A. Temporal Predictive Coding (first)

| # | Step | Depends on | State | Job |
|---|---|---|---|---|
| A1 | Copy-task contract tests | none | done | 16018 |
| A2 | tPC-RTRL PPO contract tests, small-nudge limit and strict Proposition 1 arm | none | cancelled before start, superseded by A2b; RTU-trunk file untested, known defects, not run | 15966 |
| A3 | Copy-task reproduction: exact RTRL reference, spatial BP, tPC, tPC-RTRL (no BPTT run) | A1 | done | 16019-16022, one per rule |
| A4 | RG-LRU inference operating point by gradient cosine, K 1, 2, 3 | A2b | done | 16010 |
| A5 | Independent paper and application review, `benchmarks/tpc_rtrl_v1/paper_review.md` | none | done (subagent `tpc-paper-review`) | none |
| A6 | Independent implementation reviews: `implementation_review.md` (RTU trunk), `rglru_review.md` (RG-LRU) | A2, A5 | done, fixes applied | none |
| A2b | RG-LRU contract tests, `tests/test_sepclip_rglru_tpc_v1.py` | none | done | 16009 |
| A7 | HalfCheetah 8M, arms below, B and C first | A2b, A4, A6 | done | 16047-16049, 16090-16093 |
| A8 | Cost and frontier from the same arms | A7 | done | none |
| A9 | Verdict in `benchmarks/tpc_rtrl_v1/results.md`, promotion to Hopper and Walker2d if justified | A3, A7, A8 | done: no promotion | none |

A7 arms, set by the independent paper review of 2026-11-01. All use
`cleanrl/ppo_continuous_action_sepclip_rglru_tpc_v1.py` except A. Seed 1 only, no BPTT in training.

| Arm | Run name | Flags | Question |
|---|---|---|---|
| A existing SepClip | control 8923, not rerun | none | Does the cell add anything |
| B spatial BP + exact RTRL | `rglru_v1_bp_rtrl` | `--credit bp --history rtrl` | Same-architecture control |
| C tPC-RTRL K2 beta .9 alpha 1 | `rglru_v1_pc_rtrl_k2` | `--credit pc --history rtrl` | The paper's rule |
| D tPC, no historic trace | `rglru_v1_pc_onestep_k2` | `--credit pc --history onestep` | Credit isolation against C |
| E spatial BP, one step | `rglru_v1_bp_onestep` | `--credit bp --history onestep` | Credit isolation against B |
| F C with K1 | `rglru_v1_pc_rtrl_k1` | `--pc-iterations 1` | Frontier; here the cell gets no credit |
| G C with K3 | `rglru_v1_pc_rtrl_k3` | `--pc-iterations 3` | Frontier |

B to G keep initialization, objective, optimizer, data order and model size matched. File defaults are now the control's objective (no advantage normalization, no value clipping, upper clip 0.2), so the
flags above are complete. The nudge selected by A4 is written into each command here before submission. Both BP and
PC arms replay one captured graph, so cost pairs compare credit rules and not compilers; audits run on the last epoch
of every 16th rollout, and median update time excludes them. Peak `memory/driver_mib` for PC includes the audit's
eager reverse pass, reported as a caveat. Returns use one readout across arms and comparator, last-20 mean. Order: B and C first, then D and E, then F and G. A winner or control goes to Hopper and Walker2d only if
HalfCheetah justifies it. The earlier RTU-trunk arms in `..._sepclip_tpc_rtrl_v1.py` are not run; its contract
tests (15966) were cancelled: review found the audit crash and wrong assertions there, and that file is not run.
Implementation review: `benchmarks/tpc_rtrl_v1/implementation_review.md`. Its C2 means finite-K inference is not the BP
limit on the skip trunk, see `benchmarks/tpc_rtrl_v1/ppo_derivation.md`; C keeps the paper's rule and is judged on results.

Open validity risk for C, from `benchmarks/tpc_rtrl_v1/rglru_review.md`: an unmeasured estimate of 3 to 6 for J's singular
values would put K=2 cosine to BP near 0.25-0.3 on `second` and about 0 on `first`. C against B would then mostly measure
trunk contamination, and C against F would confound it with cell starvation; D against C stays clean. A4's per-block rows
decide this before submission. If confirmed, a versioned arm with per-node inference weights or trunk-only fixed prediction
is added and C is still reported, as the paper's rule on this trunk.

A4 result (16010, one untrained batch, gate opened to 0.2, cosine / norm ratio to reverse pass, K=2, beta .9):

| Nudge | actor `first` | actor `second` | critic `first` | critic `second` | cell blocks |
|---|---|---|---|---|---|
| 0.01 | +0.09 / 3.83 | +0.26 / 3.09 | +0.14 / 1.50 | +0.67 / 2.64 | +1.00 / 1.00 |
| 1.0 | +0.46 / 0.77 | +0.81 / 1.10 | +0.72 / 0.70 | +0.87 / 1.01 | +1.00 / 1.00 |

This confirms the review's risk at small nudge: the trunk is far from BP there, and the cell stays exact. Selected by the
paper's protocol: nudge 1.0, chosen on one batch, so it is a weak selection. K=1 gives the cell zero and `first` 0.58, as derived.
K=3 is worse on the cell (actor `input` 0.99 to 1.00 / 0.9, decay scale near 0.1).

Added arm H, `rglru_v1_pc_fixed_k2`, flags `--pc-fixed-prediction --pc-iterations 2 --pc-momentum 0 --pc-nudge 1`:
gradient-equal to B, so it prices the PC machinery with no change in credit.

Submitted commands add `--env-id HalfCheetah-v4 --num-envs 16 --total-timesteps 8000000 --seed 1 --env-threads 2 --compile
--compile-mode reduce-overhead`. Jobs: B 16047, C 16048, H 16049, first; D to G follow. C and later use `--pc-nudge 1.0`.

Design decisions in the new file, for review:

- The cell reads the normalized observation, so traces cover every parameter that shapes z. A learned projection
  before the cell would need a units x input x width trace per transition (about 500 MB per trunk).
- Zero state at resets, as in the paper's non-nanodrone models; no learned initial state (C.3).
- 32 real units, not the paper's 128: W traces are about 107 MB per trunk already.
- The readout stays the unit SiTU-GLU branch with a zero gate, not the paper's ReLU layer, so A is comparable.
- K=2, beta=.9 moves directly nudged nodes 1.9 times their error and relayed nodes 1 times, so `second`, the
  readout and the head-side nodes get 1.9x BP scale and the cell 1x. `pc/norm_ratio_*` shows this in training.
- Exact RTRL reference without BPTT: the copy task's reference is RTRL with readout adjoints, checked against
  finite differences of the loss. No written no-BPTT rule was found in the repo; none is run either way.

Reviewer pitfalls, 2026-11-01, and where each is held:

- Appendix B: the E-step re-evaluates predictions and Jacobians at inferred latents, the M-step anchors to the
  predictive feedforward trajectory with a detached teaching signal, and nothing backpropagates through inference
  iterations. Held by a hand-written two-step test and by a test that the live rule differs from fixed prediction.
- The paper's K=1 copy model has a direct linear readout, so K=1 reaches the state. With an intermediate readout
  latent K=1 gives zero recurrent credit and K=2 can give it. A3 now runs the direct model at K=1; arm F has the
  intermediate latent and so is starved, which is reported as such.
- The paper froze embeddings, so a trainable shared encoder that drops history is an extra approximation. The RG-LRU
  file has no encoder before the cell. The RTU files do, see section B.
- A global cosine can hide a failed block. `pc/cos_bp_<net>_<block>` and `pc/norm_ratio_<net>_<block>` log first,
  second, head, readout, gate, decay scale, decay gate, input gate and input separately, in A4 and in training.

Contract tests (A2b): trace against finite differences through time for all parameters incl. W_in, b_in and across
a reset; start-state derivative; chunk carry and reset; re-anchoring; host mirror against the scan; fixed-prediction
PC against BP on all layers, sign and scale, at and off the anchor; finite K cosine, norm and real Adam steps.

Gradient assumptions tested (A2, A4, and logged during A7):

| Assumption | Test | Pass, or what it means |
|---|---|---|
| Fixed-prediction inference equals BP (Proposition 1) | Exact per-parameter equality at nudge 1, at and off the anchor | Equal to tolerance |
| Finite K on cell, readout, head | Small-nudge per-parameter cosine and norm ratio at K=2 | Cosine above 0.999, ratio within 1% |
| Finite K on `second` | Equals the derived force dE/db + J dE/dh, not BP | Cosine above 0.999 to the derived force |
| Iterations must reach each layer | One iteration gives the cell's recurrent parameters zero credit; `first` still gets credit | Exact zero on the cell |
| Forward update (appendix B) | Head gradient equals BP at any nudge | Equal to tolerance |
| Outside the limit the rule really differs | Nudge 1.0, first-stage cosine | Below 0.999 |
| Inference converged | Not assumed; the paper does not enforce it either | Reported through the cosine audit |
| Alignment survives training | `pc/cos_bp_*`, `pc/norm_ratio_*` every 16 rollouts | Falling cosine means returns no longer test BP-equivalent learning |
| CUDA graph replays are live | Replay equals an eager step after new inputs and parameters | Equal to tolerance |

Cost and learning comparison (A8), from the A7 arms only:

| Readout | Definition |
|---|---|
| Same data | Trailing-100k return at 1M, 2M, 4M, 6M, 8M steps |
| Same wall time | Return at the wall time the slower arm of a pair took to reach 2M, 4M, 8M |
| Update cost | Median `timing/update_s` per rollout, and per optimizer step |
| Whole-loop cost | Median seconds per rollout, peak whole-process VRAM from the driver |
| Storage honesty | This PPO stores traces per transition, so sequence-independent storage is not claimed |
| Compile amortization | Start-up and graph capture time counted in time to return |
| Pairs | C with B, D with E; F, C, G as the K frontier |
| Time to matched return | Wall time for each arm to first reach the slower arm's final trailing return |
| Cost split | `timing/update_s` with inference, credit and compile start-up reported separately where measurable |

Both arms use compiled GPU execution: Inductor for BP, a captured CUDA graph for PC. A speedup is
claimed only if a PC arm matches return at less wall time. Matching gradients are not evidence of it.

Acceptance details from the independent review of 2026-11-01:

- A3 and A2 are separate evidence. A3 reproduces the paper's task; A2 and A7 are the PPO application.
- Proposition 1 needs predictive propagation, converged inference and fixed predictions. A2's
  small-nudge test reaches that limit by linearization, and A2 gains a strict arm: fixed-prediction
  derivatives with inference run to convergence. Practical iteration counts are judged on their own
  results, not by the proof.
- A4 reports 1, 2 and 3 iterations separately. In this graph one iteration gives the first stage and
  recurrent unit no credit, so it is reported as starved and not run in A7.
- The PPO output energy is derived in `benchmarks/tpc_rtrl_v1/ppo_derivation.md`: it is the
  per-sample PPO objective as a function of the head output, not regression to an action target.
- The BP pair uses the same inputs, model, optimizer and objective at one fixed seed. Timing covers
  inference, credit and update, and memory is the driver's whole-process footprint. Storage
  arithmetic, including the paper's 52x (H 128, I 4, T 200, recurrent credit only), is not speed
  evidence.

### B. RTU mechanism (second)

Owner: subagent `rtu-audit`. Output: `docs/rtu-mechanism-audit-20261101.md`, with code limited to
`scripts/audit_rtu_*.py`, `tests/test_audit_rtu_*.py` and
`cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4*.py`.

Baseline verified in `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v2.py`: `num_envs` 16,
`num_steps` 1024, `num_minibatches` 1, `update_epochs` 10, so batch and minibatch are both 16384
and each rollout gets 10 Adam steps. Recurrent runs consume the rollout in order, and v2 rejects
`num_minibatches` above 1, so cells M2 onward need v4. Smaller updates are not assumed to reduce
variance; that is one of the things measured.

First matrix, set by the independent review of 2026-11-01 (`docs/rtu-tpc-independent-review-20261101.md`). Each row runs
`--history off` and `--history rtrl`, 16 environments, 10 epochs, lr 0.0024, seed 1: six arms, in a version with cached
state and trace slicing (`cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py`, owner `rtu-audit`).

| Regime | T | Minibatches | Size | Steps per rollout | Steps per 16384 samples | Sample reuse | Comparison |
|---|---|---|---|---|---|---|---|
| A | 1024 | 1 | 16384 | 10 | 10 | 10 | Existing reference; reuse runs only where v4 is verified equal in config |
| B | 1024 | 4 | 4096 | 40 | 40 | 10 | Smaller optimizer batches at the same behavior freshness |
| C | 256 | 1 | 4096 | 10 | 40 | 10 | Matches B's update count and reuse, fresher behavior |

What each comparison can say:

- A to B changes optimizer-step count and batch statistics together, so it does not isolate noise.
- B to C changes policy freshness and also GAE segment length. That confound is reported with any result.
- The four A and C arms alone are only a package screen. B needs the slicing version, and is submitted only after
  its state and trace indexing tests pass.
- 256 comes before 128 because the original RTU run took about 674 s against the 900 s cap. Update cost is measured
  before submission, and a run that cannot finish reports its reached step and compares at matched steps only.

Submitted by `rtu-audit` through v4 after tests 15969 passed, 18 of 18: A off 16003, A rtrl 16004, B off 16005, B rtrl 16006,
C off 16007, C rtrl 16008; all rerun for v4 diagnostics, with `--time-limit 15m`, `--max-parallel-runs 6`. Timing jobs 15997-16000
measured 44-58k median interval SPS. B and C also take 4x the Adam travel at fixed lr, reported with any result.

The larger matrix below is a second stage: its cells run only to separate an effect the first matrix finds, within
the no-notable-compute-growth limit. P128 is superseded as the first run by regime C.

Update matrix. S/R is optimizer steps per rollout and SPS is optimizer steps per 16384 samples.
Each cell runs the control and RTU with the same settings. Learning rate 0.0024, annealed as in
the baseline, stays fixed across cells, so raising SPS also raises total Adam travel. L1 exists to
separate that.

| Cell | T | Minibatches | Size | Epochs | S/R | SPS | Order | Isolates, against |
|---|---|---|---|---|---|---|---|---|
| B0 | 1024 | 1 | 16384 | 10 | 10 | 10 | whole | Baseline; existing runs |
| M2 | 1024 | 2 | 8192 | 5 | 10 | 10 | shuffled | Minibatch size at equal SPS, vs B0 |
| M10 | 1024 | 10 | 1638 | 1 | 10 | 10 | shuffled | Same, with no sample reuse, vs M2 |
| O80 | 1024 | 1 | 16384 | 80 | 80 | 80 | whole | Optimizer steps alone, vs B0 |
| O80M | 1024 | 8 | 2048 | 10 | 80 | 80 | shuffled | Minibatch noise at high SPS, vs O80 |
| F512 | 512 | 1 | 8192 | 5 | 5 | 10 | whole | Rollout freshness at equal size and SPS, vs M2 |
| C2 | 1024 | 2 | 8192 | 5 | 10 | 10 | contiguous | Temporal correlation, vs M2 |
| L1 | 1024 | 8 | 2048 | 10 | 80 | 80 | shuffled | O80M at lr 0.0003: Adam travel, vs O80M |
| P128 | 128 | 1 | 2048 | 10 | 10 | 80 | whole | Package only, vs B0 and O80M |

P128, if run, is a package: it changes
policy refresh, batch size and Adam steps per sample together, so it is labelled a
freshness and update-frequency package, not isolated noise. The other cells separate its parts.
Against O80M it shares size and SPS and differs in rollout length, the cleanest freshness read.

Audit items before judging capability. Verified by independent review from job 15828 and source; v3 is a gradient
approximation under investigation, not an exact whole-network proof:

- Coverage: the exact-RTRL tests cover only `nu_log`, `omega_log` and `inject`, with encoder and projection detached.
- Encoder: trainable `project` receives only the current-step term gamma * inject * (x - x_anchor) (v3 lines 381-392),
  not its historical derivative.
- Refreshed state: rescans forward under new parameters but reuses old q, nu and omega traces (v3 lines 394-407). The
  tests at lines 141-142 verify the forward value only.

Required: a whole-network derivative test against finite differences that reports the projection's and encoder's
error rather than excluding them, a refreshed-mode derivative test, and per-block recurrent gradient parity logs.
Owner: `rtu-audit`.

Recurrent state is a separate factor, RTU only, since the control has no recurrent state: in B0 and
M2, `linearized` (z and traces from rollout start, first-order correction) against `refreshed`
(z rescanned at each optimizer step). Each RTU arm logs state age and the stale-against-refreshed z
error. RTU arms use `--recurrent-heads both`, and any cell showing an effect repeats with `critic`.

Each cell is 8M steps where it fits the cap. A cell that cannot fit reports its reached step and
compares at matched steps only. Readouts are return at matched steps, per-group gradient SNR across
minibatches, between-batch gradient cosine for branch and trunk, policy KL per rollout and
explained variance. A difference only counts when the RTU-minus-control gap changes across cells
persistently along the curve, since each cell has its own control. No fixed threshold: a single same-config pair sets no noise bound.

| # | Step | Depends on | State | Job |
|---|---|---|---|---|
| B1 | Verify update semantics and audit v1-v3 against the paper | none | done | 15969 |
| B2 | Discriminate information, update noise, staleness, trunk interference and bugs | B1 | done | 16003-16008 |
| B3 | Smaller and fresher updates against matched big-batch controls, at most two regimes beyond baseline | B1 | done | 16034-16038 |
| B4 | Per-hypothesis verdict, `docs/rtu-mechanism-audit-20261101.md` | B2, B3 | done | none |

The saved configuration is 16 envs x 1024 steps with one minibatch of 16384 and 10 epochs,
so 10 full-batch Adam steps per rollout. RTU is not assumed to denoise because it can stream.

### C. Streaming RTU (third)

| # | Step | Depends on | State | Job |
|---|---|---|---|---|
| C1 | Streaming RTU design, with what the B4 verdict requires it to test | A9, B4 | done, `docs/rtu-streaming-design-20261101.md`; recommends holding C2 | none |
| C2 | Streaming RTU benchmark | C1 | waiting, do not submit early | |

Planned interface: `cleanrl/ppo_continuous_action_sepclip_rtu_streaming_v1.py`, name and flags
provisional until C1.

| Setting | Planned value | Why |
|---|---|---|
| `--update-mode` | `streaming` | Against `--update-mode rollout` as matched control |
| `--num-envs` | 1, then 16 only if per-step cost allows | The paper streams a single stream |
| `--history` | `rtrl`, against `off` | Same contrast as B |
| `--traces` | `eligibility` with lambda | The paper's actor-critic, absent from v1-v3 |
| `--optimizer` | `obgd`, against `adam` | The paper's step-size bound, absent from v1-v3 |
| `--rtu-units` | 32 and 192 | Our value and the paper's |
| Reset rule | Clear state and traces on end, truncation included | As v1-v3; v1-v3 differ from the paper on truncation |

Dependencies: A9 and B4 must exist. If B finds a bug in the shared recurrence, it is fixed first.
The 15-minute cap applies, and per-step GPU updates may not reach 8M; C1 must measure this and state
the step count, or move the update to the host, before any submission. Streaming is not assumed to
denoise.

### D. Unrelated

| # | Step | Depends on | State | Job |
|---|---|---|---|---|
| D1 | TD7 v27 and base on Hopper and Walker2d | submission of A7 | queued, resubmitted as `xenv_*` | 16050-16053 |

D1 result: 16050-16053 all hit the 15-minute limit at 343-503k of 1M under shared load, so they are partial. Matched last-20 at 300k: Hopper
base 2700, v27 1584; Walker2d base 4385, v27 3007. v27 trails base on both, on one seed. Jobs 15956-15959 were this step. They were cancelled before starting and must be resubmitted.

## CPU contract for every further job from this queue

Applies to P1, C2 and any test job, added after job 16117 from another project flooded the CPU. The machine has 24 threads and is shared with other owners and a gaming desktop.

- Always pass `--env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1`, including test and benchmark jobs. Measured at import: uncapped, NumPy's OpenBLAS starts 24 tasks and Torch takes 12 intra-op threads; with these two set, 1 task and 1 intra-op thread, so OpenBLAS needs no separate variable.
- Do not pass `CLEANRL_ENV_SPIN` unless the box is exclusively ours. The default parks idle physics workers; `docs/mujoco-throughput.md` and `mujoco_env.py` record similar throughput for much less CPU at a 3-run point.
- Keep `--env-threads 2`. `--time-limit 15m` on every job.
- The Torch inter-op setting stays at 24 and `configure_runtime` does not change it. The pool was not started at import, and in-run use has not been measured.

## Future stage: source-aware RTU context (user proposal, not queued)

Blocked until the reference audit is finished and the SepClip-matched base is sound. No runs before then. Suggestions for ambitious research, not fixed source-ID or architecture requirements. Not a larger scalar time constant or ordinary optimizer momentum.

Two ideas, each understood separately before any combination:

1. Context from the same environment at previous parameter updates.
2. Context from other environments in the same update, up to the original PPO batch size. That size is an information-budget reference, not a temporal-window requirement.

To settle before any experiment:

- Provenance by tokenization or equivalent metadata: stream ID, episode boundary, within-episode time, update age or parameter version, local history against another stream.
- What already carries across updates, and what would be new context.
- Whether earlier-update context is retained online state or replayed samples, since sampling and parameter staleness differ.
- How to represent independent environment evidence without conflating their physical hidden states, and how recurrence can aggregate it for update quality and coverage.
- What is available at deployment, and whether actor, critic or a learning-only summary receives cross-environment context. Avoid unnecessary auxiliary models or distillation.
- Constraints: no BPTT, no notable compute growth.
- Before running: explain the mechanism and a matched comparison at equal distinct interaction budget, accounting for sample reuse, update age, compute and memory.

The lead's interpretation and recommendation are due once the base is sound.

## Stream AC comparison is a package comparison

**Matched result, 2026-11-01:** `benchmarks/sepclip_stream_ac_v1/results.md`. The matched arms ran (16300, 16301) and trail the control across the curve. No further arm queued; the source-aware stage stays blocked, since the base is matched but not good.

**Paused by user correction, 2026-11-01.** No more runs in the `rtu_stream_ac_v1` stack; 16213 cancelled at 290k, not evidence. Any further Stream AC experiment needs an independently reviewed design that preserves SepClip observations, network, activation, normalization, action distribution and execution settings. Drift: this queue planned `ppo_continuous_action_sepclip_rtu_streaming_v1.py` with `--update-mode streaming` against `rollout`; C1 replaced it with a paper stack as a default under "open decisions", and the lead implemented that without restoring or surfacing it.

Current stream runs (`ppo_continuous_action_rtu_stream_ac_v1.py`) are not SepClip-based. Scores against SepClip PPO cannot isolate streaming, RTU or batching.

| Factor | Stream S1, S2 | Stream S3 | Batched RTU arms and SepClip |
|---|---|---|---|
| Network | tanh, LayerNorm, RTU 32 | same | SiTU-GLU unit residual; RTU branch in RTU arms |
| Policy | clipped Gaussian | same | Beta |
| Observations | velocities hidden | full | full (masked only in named arms) |
| Update | one step: TD, eligibility, ObGD | same | clipped PPO, Adam, 16 envs |

Proposed, not submitted, pending the reference audit: new versioned file carrying the audited Stream AC update into the SepClip network, Beta head and full observations. Arms: SepClip stream, no recurrence; same with the RTU branch on the critic; same on both heads. S3 reads the network and policy package effect only.

Unavoidable differences kept explicit: no old policy, so no ratio clipping; one-step TD and eligibility; ObGD for Adam; one env. To derive and test before running: ObGD's kappa bound with Beta scores and without LayerNorm or sparse init; traces under unit-L2 projection, which moves weights outside the update; per-step cost of autograd through the SiTU-GLU, against about 200 us per step and 3.4M steps in 15 minutes at v1. Comparison against batched arms is only at matched steps inside that budget.
