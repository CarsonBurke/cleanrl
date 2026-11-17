# Weight-space programming on the SepClip control (HalfCheetah-v4)

2026-11-02. Scope: interpret and directly edit the weights of the trained SepClip
control policy, without gradient training, and measure each edit against the exact
original checkpoint. Motivated by "Sparks of Weight-Space Programming" (Takehi et
al., 2026-11-02), whose Qwen loop removal succeeded because one direction caused one
discrete failure, and whose Gemma attempt failed because errors were diffuse.

## Result

Under the benchmark protocol (sampled Beta actions), editing 24 of the actor's 13,262
scalars, the 12 readout gains and 12 head biases, raises the 8M control's return from
**8315 to 9197 (+882, 95% CI +843..+919)**. This is on 2000 held-out episodes, with
architecture, inference cost and normalization statistics unchanged. The same recipe,
unchanged, adds +928 on the run's 4M checkpoint.

What this is: a weight-space reduction of exploration noise that keeps the Beta mode
where it was. The edited policy samples tightly around the original policy's
deterministic mode. It closes 882 of the 1027-point gap between sampled play and the
control's mode play (86%). Its own mode policy is the original one (mode-play delta
−1, CI −47..+45).

For deployment: the unedited control, played deterministically, already scores
9342 (mode) or 9268 (mean), higher than the edited policy sampled (9197). Because
zscale only rescales logits, a sampler temperature would have the same effect
without touching weights; mpc is close to that. The edit is worth something only
where the stochastic sampler is fixed. Note also that the recorded benchmark score is
the training-time return (last-20 8454 for this run). An offline edit cannot change
that number; it changes what the final checkpoint scores under the same sampled
protocol.

Cost: catastrophic episodes (return < 5000) rise from 10 to 16 per 2000 at 8M, and
from 18 to 29 per 1000 at 4M. Pooled, that is 45 vs 28, a rate ratio of about 1.6
(p ≈ 0.06, CI roughly 1.0..2.7). These failures look inherited rather than created:
the control's own mode play fails 21 times per 2000, more than mpc:5 sampled (16),
while its mean play fails once. Across rules, failures track how saturated and how
noise-free the actions are around the mode. Noise around a de-saturated mean acts as
a stabilizer. "Return < 5000" is not the same as a flip: it catches about half of
all flips.

Not achieved: an edit that prevents flips (blocker below), or a confirmed
improvement to deterministic play (one post-hoc lead is unconfirmed; see
"Deterministic play").

## Artifacts and provenance

| Item | Value |
|---|---|
| Checkpoint (read-only) | `runs/HalfCheetah-v4__sepclip_microscopy_v12_adam_control__1__1791260590/sepclip_microscopy_v12_adam_control.pt`, sha256 `f91420102cc6c83f…24429e4a`, step 7,995,008 |
| Generalization checkpoint | same dir, `diagnostic_snapshot_4013696.pt`, sha256 `8b17da17c1a4d6ed…`, step 4,013,696 |
| Trainer / agent | `cleanrl/ppo_continuous_action_sepclip_transition_microscopy_v12.py` (Adam control arm, lr 2.4e-3, 16 envs × 1024 steps, 10 epochs, one minibatch, clip 0.2, ent 0, Beta head) |
| Edited checkpoints | `benchmarks/weight_space_programming_v1/edited_checkpoints/{mpc:5,zscale:3}.pt`. Trainer format, original `obs_norm`/`rew_norm`, plus a `weight_edit` record (recipe, base hash, per-tensor change counts, fit parameters). File sha256 `ad0c70d0c7bfda9a…` (mpc:5), `920ea709739959a7…` (zscale:3) |
| Raw results | `benchmarks/weight_space_programming_v1/*.json`. Every eval JSON records the checkpoint hash, toolkit file hashes and git HEAD |
| Pre-registered predictions | `benchmarks/weight_space_programming_v1/predictions_dev1.md` (dev rounds 1-3), `predictions_heldout.md` |
| Tools | `analysis/weight_space/` (below) |

Reversibility: every recipe is a deterministic function of the base state. The
original file is never written. Inverting mpc:5's affine map recovers the original
gains and biases to fp32 rounding (≤ 8e-8).

## Mental model of the system

- **Observations.** 17-d HalfCheetah state: torso height and pitch, 6 joint angles,
  3 torso velocities, 6 joint velocities. The x position and episode time are absent.
  `VectorObsNorm` keeps one row of statistics per env slot (16 rows, about 500k
  samples each). Rows differ by up to 0.18 sd (pitch), so the same physical state
  reaches the network slightly differently per slot. The network has no input bias,
  so these offsets cannot be folded into weights. No normalized feature ever reaches
  the ±10 clip. Evaluation freezes each row at its checkpoint value (slot i uses row
  i mod 16). Continuing the trainer's live updates instead changes return by
  −15 ± 87.
- **Trunk** (actor and critic are separate, same shape). Two SiTU-GLU stages, 17→43→64
  and 64→43→64, with no biases in either stage. SiTU is `4tanh(g/4)·σ(g)·25tanh(u/25)`.
  Each stage output is L2-normalized; the second stage reads 8·h; the head reads
  8·normalize(h + branch). Every matrix row or column is held at unit norm (nGPT
  manifold: `normalize_matrices` after each step). So magnitude lives only in the
  head bias and the per-output `readout_gain`, and those are the natural edit
  handles.
- **Action head.** 12 logits z = g·(w·f + b) with |w| = 1 and |f| = 8. Then α, β =
  softplus(z) + 1, so α, β ≥ 1, and the action is −1 + 2·Beta(α, β). Per joint,
  d = z_α − z_β sets where the Beta sits and s = z_α + z_β sets how tight it is.
  `edits.fold_head` exposes this (d, s) affine map for exact linear edits, then
  writes it back onto the unit-norm manifold.
- **Deployment.** Training rollouts run the fused FP32 host mirror
  (`ResidualHostMirror`) with a NumPy Beta sampler. Evaluation here runs the same
  weights on CUDA. Every edit is checked against the host mirror: max logit gap
  5e-6..4e-5. The benchmark score is the training-time episodic return, i.e.
  sampled actions.

## Reading the weights (static, no forward pass)

These are statements about tensors only. Behavioral claims come later, from
interventions.

- **Head synergies.** Per-joint mean directions (d rows) cluster into a back-leg
  group (bthigh–bfoot cos 0.64) and a front-leg group (fthigh–fshin 0.59,
  fshin–ffoot 0.69). bthigh and fshin are opposed (−0.50). Each joint's
  concentration direction is nearly orthogonal to its mean direction (|cos| ≤ 0.18),
  so where to act and how noisy to be are read from separate features.
- **Distributed first stage.** Direct-path importance of first-stage units (head ∘
  down, ignoring normalization) ranges 1.2..10.2 with a smooth spread; no single
  unit dominates. The most important units read pitch, pitch rate and height
  (posture feedback) together with thigh angles.
- **Head spectrum.** Singular values 5.7, 4.7, 4.3, 3.4, 2.6, 1.6, then below 1.
  The 12 outputs use about 6 strong directions.

## Activation and causal evidence (open-loop states, closed-loop interventions)

- **No dead units.** Over visited states every SiTU unit is live (product RMS
  0.21..2.4, median about 0.6). The gate and up caps never engage (0% of samples),
  and at most 50% of a second-stage unit's samples sit below gate −2. Single-unit
  mean ablation gives policy KL 0.06..5.9 (first stage) and 0.01..1.25 (second
  stage). There is no inert unit to prune, and no anomalous one to remove.
- **Bang-bang means with a wide Beta.** Median |mean action| is 0.66..0.86 per joint,
  and 0-28% of states (by joint) have |mean| > 0.9. The concentration α + β is only about 15-21,
  so the action std is 0.12..0.19. Depending on the joint, 21-51% of states have one
  Beta parameter pinned near 1 by the softplus floor (min(α, β) < 1.2). There the mode sits at or near the
  action bound and softplus is in its exponential regime. Every edit result below
  follows from this fact.
- **The observed failure: noise, not knowledge.** Matched seeds, 128 episodes, the
  unedited checkpoint:

  | Action rule | Return | Forward reward | Control cost |
  |---|---|---|---|
  | sampled (benchmark) | 8287 ± 71 | 8613 | −326 |
  | Beta mean | 9284 ± 15 | 9591 | −307 |
  | Beta mode | 9409 ± 22 | 9780 | −371 |

  The noise costs about 1000 return, almost all of it in forward speed. Against mean
  play, sampling adds 19 of control cost; against mode play it saves 45, since the
  mode is more saturated. The gait (dominant joint-angle frequency 3.2 Hz) is the same with
  and without noise; the noise degrades its execution.
- **Which joints' noise hurts.** Halving one joint's noise via `zscale:2:<joint>`
  (dev) gives fshin +201, bshin +190, fthigh +177, bfoot +108, ffoot +81, bthigh
  +41 (the CIs for bthigh, bfoot and ffoot include 0). The per-joint gains sum to
  797, against 656 for all joints at once; given the CIs, additivity is not
  rejected.
- **The feedback gain sits at a sharp optimum.** Scaling only the mean logits
  (`dgain`, d → x·d) reduces noise too, but it also raises the state-dependent
  feedback gain. At x = 1.25, mode play falls by 1826 and sampled play by 503. At
  x = 1.5 they fall by 5114 and 2190. "Make the bang-bang policy more bang-bang" is
  rejected.

## Edits and their mechanisms

**zscale:c** multiplies `actor.readout_gain` by c, changing 12 scalars. This
multiplies every logit by c. Where softplus is linear, (α − 1, β − 1) scale by c, so
the mode stays fixed while the spread shrinks. As c → ∞, samples converge on the
original mode. In pinned states z < 0, so softplus(cz) shrinks exponentially and the
mode moves outward toward the bound. Prediction: sampled return rises monotonically
with c, but mode play gets worse. Dev results (128 episodes): c = 0.75, 1.5, 2, 3,
5, 8 give sampled return −754, +432, +656, +839, +804, +846, and mode play +58,
−136, −71, −133, −380, −332. Sampled return levels off at the edited policy's own
over-saturated mode. That mode was worse than the original's, and it failed more
often.

**mpc:c** (mode-preserving concentration) is a per-output affine logit map
z' = r·z + q, implemented as gain' = r·g and bias' = b + q/(r·g). That is 24
scalars. (r, q) are chosen so that (α' − 1, β' − 1) ≈ c·(α − 1, β − 1) on the
trainer's own final rollout batch: the 16,384 states stored in the 8M snapshot,
disjoint from every evaluation seed. The objective is squared mode error plus
0.01 × squared log-concentration error. The fit is LBFGS over these 24 numbers
against a hand-specified function of the policy's own output. No reward, return or
environment signal enters it. The fairest label is a calibrated fit selected on dev. The spec is
hand-written and the fit sees no reward, but reward entered through selection: c = 5
over 2 and 3, and mpc over zscale, were chosen on dev returns. For c = 5 the result is r ≈ 4.6..4.9 and
q ≈ 1.2..2.7. The positive q lifts pinned logits so that softplus(r·z + q) stays
near c·softplus(z) there. Open-loop: action std falls to 0.29× the original, against
0.39× for zscale:3, and mode shift RMS is 0.022, against 0.028. Dev (512 episodes):
sampled return +925, against zscale:5's +797; mode play −86, against −287.

**Held-out confirmation.** 8M: 2000 episodes on seeds 50000-51999, never used for
selection. 4M: 1000 episodes. Δ is the paired difference with its 95% bootstrap CI;
"fails" counts episodes with return < 5000.

| Arm (scalars changed) | Sampled | Mode | Mean | Fails, sampled |
|---|---|---|---|---|
| control, 8M | 8315 ± 11 | 9342 ± 19 | 9268 ± 5 | 10 |
| mpc:5 (24) | **+882** [+843, +919] | −1 [−47, +45] | +122 [+98, +144] | 16 |
| zscale:3 (12) | +704 [+661, +745] | −145 [−201, −90] | +86 [+58, +111] | 23 |
| neutral: gain_jitter:0.2:1 (12) | +25 [−6, +55] | −28 [−77, +21] | −54 | 10 |
| neutral: random_head:3:2 (792) | −165 [−199, −132] | −340 [−401, −278] | −80 | 18 |
| control, 4M | 6596 ± 18 | 7682 ± 32 | 7556 ± 4 | 18 |
| mpc:5, 4M (24) | **+928** [+860, +992] | −157 [−257, −60] | +241 | 29 |
| zscale:3, 4M (12) | +666 [+589, +741] | −412 [−521, −306] | +158 | 49 |

The neutral controls are sized to zscale:2. `gain_jitter` changes the same 12
gains with random signs, with its open-loop mean-action shift matched to zscale:2's
(about 0.05). `random_head` is a random head perturbation with the same shift.
mpc:5 moves the mean further (0.084) and also cuts the std, which neither control
does; they show that perturbing these parameters by this much does not, by itself,
raise return. Under sampling,
mpc:5's gain is all forward speed (+920 forward reward, −38 control cost). Against
the pre-registered held-out predictions, two calls failed. mpc:5's fail rate rose
above the control's, and zscale:3 gained less at 4M than at 8M (+666 vs +704) when
both edits were predicted to gain more there. Every return band held.

## Blocker: preventing flips

A flip is the torso pitch passing π/2. The cheetah never recovers. Flipped episodes
range from −381 to 6165 in return, depending on when the flip happens. The control flips in about 0.6% of
sampled episodes; zscale:2 in about 2.3%.

Experiment (`flip_counterfactual.py`, run on zscale:2 because it flips more often,
16 flips in 1024 episodes; not repeated on the control or mpc:5):
1. Replay each flipping episode bit-exactly (return error 0.0) and capture full
   MuJoCo states.
2. From the state k steps before the flip, branch 64 sampled-policy rollouts, the
   deterministic mode policy, and 13 five-step forced actions (each joint pinned to
   ±1, or all-zero), 16 rollouts each.

Findings:
- **The outcome is open about one second (20 steps) before the flip, and committed
  half a second (10 steps) before.** At k = 20, resampled branches flip 0% of the
  time in 9 of 16 cases and at most 3% in 12, but one case is already at 91%. At k = 10 they flip 34-100% of the time, and the
  deterministic mode policy flips in 11 of 16 cases. At k = 5 the flip is mostly
  unavoidable.
- **At k = 10 a forced action still saves most of them.** In 12 of 16 cases some
  forced action brings the flip rate to 0 (13 of 16 at most 6%), so the state holds
  the information. This is best-of-13 with 16 rollouts each, so it is biased toward
  0.
  The right action depends on the case. For nose-down flips, front thigh back or back
  thigh forward works on average (12% and 24% residual flip rate). For back flips, no
  single joint works on average (best 42%).
- **At k = 10, pitch is often still in its normal running range.** In 9 of 16 cases
  it is within ±0.35, where normal running oscillates. Danger is a function of
  phase and velocities, not of a simple feature.

A blog-style reflex would add a small path through a repurposed unit that triggers
on a threshold. Here it would either fire too late, at large pitch where the flip is
already unavoidable, or misfire during normal running. Writing the correct
phase-dependent detector would mean fitting it to examples, and 16 examples is
training a classifier, not programming. That is the blocker. It is argued from these
measurements; no hand-written detector was built and tested. The
information is present in the observation, but not in a form a hand-written circuit
can use within this architecture's width.

## Deterministic play

No edit improves the control's own mode policy. Held-out mode-play deltas: mpc:5
−1, zscale:3 −145, gain_jitter −28, random_head −340. On dev, dgain (tested
only upward, ×1.25 and ×1.5) and the zscale family were neutral or harmful. The one dev positive, zscale:0.75 at +58 [+15, +102], was one of about 77
dev comparisons, was not pre-selected, and is not claimed. The weights show no
localized defect: units are live and distributed, nothing saturates, and the
feedback gain sits at a sharp optimum. That is consistent with the blog's Gemma case,
where no single component carries the error. Note it is absence of evidence from a
handful of global edits, not a proof.

One lead, post-hoc. Played by its Beta mean, the edited mpc:5 beat the control's
best deterministic rule (mode): 9390 ± 12 vs 9342 ± 19 at 8M (unpaired +48, about
2 SE) and 7797 ± 19 vs 7682 ± 32 at 4M (+115, about 3 SE). Dev 3 points the same way
(9428 vs 9420). mpc:5's mean is (A + 0.2)/(A + B + 0.4) in softplus units, a slightly
de-saturated version of the original mode. Together with zscale:0.75, this suggests
the best deterministic action lies between the original mean and mode.

This was noticed on held-out data, so it needs fresh seeds. A paired test on a new
split (seeds 200000+, 2000 episodes, per-episode returns stored) was pre-registered
in `predictions_heldout.md` and submitted as jobs 16610/16611. Both were cancelled
before starting, in a queue-wide cancellation that also hit other projects' jobs,
and were not resubmitted. **Status: unconfirmed.** Even if confirmed, it is a
deterministic readout of an edited policy. Under the benchmark's sampled protocol,
mpc:5 scores 9197. Reaching that point at low noise would need a per-state logit
map that one affine map per output cannot express: pinned outputs need about
+ln(cλ), large ones need ×c. A full head rewrite fitted to targets would be
distillation, not programming.

## Limits and uncertainty

- Per-episode returns are stored only from the confirmation split on; earlier
  failure-count comparisons cannot be re-paired.
- One training run (seed 1) and two checkpoints from it. No Hopper or Walker2d
  SepClip checkpoints exist, so there is no cross-task test.
- The headline gain changes the evaluation-time noise level. A trained policy
  evaluated deterministically already has it. Treat it as "the benchmark samples
  from a policy whose training noise is too wide to exploit", not as a new
  controller.
- Tail risk rises modestly (rate ratio about 1.6, pooled from two weak results).
  The dev failure counts (≤ 6 of 512) were too small to see this before held-out.
- mpc's spec is fitted with LBFGS (24 parameters, no reward). Dev selection covered
  about 77 arm × mode comparisons across three rounds. Only pre-selected arms are claimed, on held-out
  seeds.
- Open-loop metrics are computed on the fit states, which the trainer's own rollout
  visited. They describe distribution change, not return.
- The edits push the head off the trainer's operating point. A zeroed `up` row (the
  `zero:` recipe) would produce NaN if training resumed through
  `normalize_matrices`. The claimed edits keep every row at unit norm.

## Tools (`analysis/weight_space/`)

- `core.py`: hashed checkpoint loading; the frozen per-row observation normalizer;
  `trace_trunk` (every intermediate activation); `rollout` (paired seeds, sampled /
  mean / mode actions, optional recording and a per-step state hook); bit-exact
  `capture_states`/`restore_states`; `branch_rollout` (from saved states, with
  forced actions); `paired` (bootstrap CI); edit manifests; `save_edit`;
  `host_parity`; `code_version`.
- `edits.py`: the head fold/unfold onto the unit-norm manifold, the (d, s)
  reparameterization, and the recipe registry: `zero`, `dgain`, `sshift`, `zscale`,
  `sgain`, `mpc`, `ablate_dir`, plus the neutral controls `random_head` and
  `gain_jitter`.
- `diagnose.py`: unedited baseline, unit statistics, ablation KL, gait.
- `evaluate.py`: paired dev / held-out evaluation with open-loop metrics, fail
  counts and provenance.
- `failures.py`: catastrophic-episode anatomy.
- `flip_counterfactual.py`: point of no return and forced-action rescue.

Reproduce the headline (about 3 minutes of GPU once the job starts):

```bash
mlq submit --name ws_eval_heldout_v1 --max-parallel-runs 2 --time-limit 15m --cwd "$PWD" \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- nice -n 5 .venv/bin/python -u \
  -m analysis.weight_space.evaluate benchmarks/weight_space_programming_v1/eval_heldout_8M.json \
  --arms mpc:5,zscale:3,gain_jitter:0.2:1,random_head:3:2 --modes sample,mode,mean \
  --split heldout --episodes 1000 --batches 2
```

Jobs: 16557 (failed: reward-key bug; superseded by 16561, diagnose), 16562 (dev1),
16563 (failures), 16581 (dev2), 16583 (dev3; its JSON was lost to a logging bug),
16607 (dev3 rerun; it reproduced every logged number exactly, which shows the
evaluation is deterministic, and wrote `eval_dev3.json`), 16587 (flip
counterfactual), 16595 (held-out 8M), 16596 (held-out 4M), 16610/16611 (confirmation;
cancelled externally before start, not rerun).

Pending confirmation commands (same as submitted):

```bash
B=benchmarks/weight_space_programming_v1; R=runs/HalfCheetah-v4__sepclip_microscopy_v12_adam_control__1__1791260590
mlq submit --name ws_confirm_8M --max-parallel-runs 2 --time-limit 15m --cwd "$PWD" --env OMP_NUM_THREADS=1 \
  --env MKL_NUM_THREADS=1 -- nice -n 5 .venv/bin/python -u -m analysis.weight_space.evaluate \
  $B/eval_confirm_8M.json --arms mpc:5 --modes mean,mode,sample --split confirm --episodes 1000 --batches 2
mlq submit --name ws_confirm_4M ... (same, plus --checkpoint $R/diagnostic_snapshot_4013696.pt \
  --fit-snapshot $R/diagnostic_snapshot_4013696.pt)
```
