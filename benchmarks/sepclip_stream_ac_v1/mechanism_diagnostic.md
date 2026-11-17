# SepClip Stream AC v1 mechanism diagnostic

Written before job submission. After the job, only a results section is added.

Question: at S0's final state (`runs/HalfCheetah-v4__sepclip_stream_ac_v1_off__1__1793590465/final_state.pt`, about 1450 return at 4.93M), which of these limits the rule: ObGD step magnitude, normalizer scale, single-stream correlation or noise, or ObGD's per-sample reweighting?

## Forecast

Net-to-path ratio is low and magnitude alone doesn't explain the gap, so coherence or signal-to-noise is the primary limit.

Normalizer scale is not the differential cause, since paper-stack |delta| was about .015, no larger than S0's .026. The source of that number is checked below.

## Decision rule

- M2 shows 16-stream cosine clearly above one-stream at equal samples: correlated stream matters, and a 16-env stepwise derivation becomes the next implementation.
- M2 cosine high even for one stream at 16384 and M3 return rises at larger scales along it: magnitude limits; the next step is a derived per-sample step budget (e.g. correct the dimensional L1 scaling), not retuning kappa.
- Direction is noisy for both, net/path near random walk, and M3 shows no gain at any scale: signal-to-noise or critic quality limits; the next step is an online aggregation of update statistics from already computed data, or a critic-target fix.
- Otherwise state the mixed outcome plainly. This is a single seed and one state. One final state on a plateau says nothing about the early curve, where the largest gap opens.

## Pre-run source check on the .015 figure

Read from logs before submitting. These are facts about existing runs, not part of the forecast.

- `.0149` is S2's last `stream/abs_delta` (`rtu_stream_ac_v1`, 3.44M). S1 ends at .0202. S3, the unmasked arm, ends at .0235 and reads .0305 at mid-run.
- `stream/abs_delta` is a **mean** of |delta|. S0's .026 is `stream/delta_abs_p50`, a **median**. The two are not comparable as written. This job measures S0's mean |delta|.
- S1 and S2 are velocity-masked, on a tanh/LayerNorm/Gaussian network with about 7800 entries and kappa 1.5/1. S3 is the closest arm, and differs in network and kappa. All three clip reward at 10 through the same kind of normalizer.
- The other .015 in the docs, median .014-.015 in `sepclip-stream-matched-design-20261101.md`, comes from **control** batches at 4M and 8M, not from the paper stack.

## Design choices fixed before the run

- **Frozen normalizers.** Saved statistics, no updates, in every measure.
- **M2 pairing.** Both arms read the same 262144 frozen-policy transitions from 16 phase-staggered envs. One stream is one column of length N. 16 streams are 16 columns of length N/16 at one time slice. Traces run along a column, so a window after the first block starts with a trace already filled, which is the stationary case.
- **M2 scoring.** Primary cosines are on the tangent space, because retraction removes radial components. Raw-space cosines are reported too. The reference is two independent pools, each at least 65536 samples. Correction divides by the square root of Spearman-Brown on the split-half cosine.
- **M1 random-walk expectation.** L2: sqrt(sum of squared step norms). L1: sqrt(2/pi) times the sum over coordinates of each coordinate's root sum of squares. KL is quadratic in displacement, so net KL over summed single-step KL reads about 1 for a random walk and about W for a straight line. Traces correlate neighbouring steps over about 5 steps, so what separates drift from diffusion is how the ratio to random walk grows with W, not its value at one window. The summed single-step KL and value changes are sampled every 16th update and scaled by 16.
- **M1 repeats.** Four independent streams from the saved state, for spread.
- **M3 additions beyond the requested grid.** Directions: one stream, 16 streams, and the pooled reference direction (separates noise from bias in the direction). Scale sqrt(net-equivalent) fills the gap between net-equivalent and 1. A random direction, per-block L1 matched to the one-stream direction, serves as a control at s = 1 and s = 4, since a fall in return along a real direction cannot be read without knowing what generic perturbation costs. Rounds are interleaved across policies so a wall-clock stop leaves all policies at equal episode counts.
- **Control comparison.** The control's `diag_adam` tags give realised displacement per rollout, not just Adam's bound.

## Addendum, 2026-11-01, before the job started

Added on request, because learned update aggregation is now in scope for design. The forecast and decision rule above are unchanged, and no forecast is made for these additions. All run inside the same job and 15-minute cap, in a non-fatal measure after M2. M3 scale points are cut first if time runs short (scale 2, then sqrt(net), then 4).

- **Temporal credit.** lambda 0 (one-step TD) against lambda .8, at equal samples and frozen parameters, scored against the lambda .8 plain reference and against lambda 0's own reference. Plain lambda 0 is the forward view. ObGD-weighted lambda 0 runs the trainer's step with its trace decay at zero, on the test pool only, so it has no ObGD-weighted lambda 0 reference.
- **Per-entry variance scaling.** Sum of delta z / sqrt(running second moment of delta z), per entry. The moment is a cumulative mean within each stream, so no decay constant is chosen. A windowed Adam-like moment is not measured. A preconditioned direction is not expected to align with an unconditioned gradient, so it is scored against its own reference and against the plain reference.
- **Per-stream mean, 16 streams.** For equal stream lengths the mean of plain sums is the sum up to a constant, so its cosine equals the 16-stream arm by construction. The measured variant normalizes each stream's direction to unit L2 before averaging.
- **Aggregator headroom: an oracle, not an achievable method.** A scalar weight per sample, linear in delta, |delta|, log ||z||_1, within-episode time, log pi, value and stream ID, multiplies each sample's contribution to the direction. Ridge fits it to a reference half on the first 8192 steps of each stream, chooses the ridge strength on the next 4096 against that same half, and is scored on the last 4096 against the other reference half. It uses the reference, which no learner has, and it bounds linear per-sample weighting at one state only. No model beyond it is trained. Stream ID can only generalize across time within one stream, and the fit is also reported without it.
- **Records.** Per-sample records of the test pool go to `mechanism_diagnostic_records.npz`, tens of MB.

## Results

Job 16332, succeeded in 284 s, one job, limit 15m. It ran with the addendum included, because it had not started when the additions arrived. Torch threads 1, OMP and MKL 1, 7 process threads at the end. Numbers: `mechanism_diagnostic.json`. Per-sample records: `mechanism_diagnostic_records.npz`, 30 MiB.

Validity checks: frozen s = 0 return is 1581, 1598, 1589 (SE about 32 each), against S0's logged last-100 mean of 1588. Frozen |delta| p50 is .0264, against the logged .026-.028. The frozen plain trace sum matches the forward view at lambda .8 with cosine .999 (entropy aside). Measured update L1 over |delta|/kappa is 1.000.

Spread below is the std across segments, unless stated.

### M2: gradient quality, equal samples, same transitions

Reference self-cosine at 131072 samples per half, tangent space: actor plain .461, actor applied .534, actor scaled .357, critic plain .9996, critic applied .9999.

Actor cosine to own reference, tangent (corrected in brackets):

| N | plain, one | plain, 16 | applied, one | applied, 16 |
|---|---|---|---|---|
| 1024 | .062 ± .246 (.078) | .060 ± .200 (.076) | .010 ± .216 (.012) | .019 ± .186 (.023) |
| 4096 | .095 ± .205 (.120) | .099 ± .224 (.125) | .117 ± .196 (.140) | .118 ± .184 (.142) |
| 16384 | .171 ± .162 (.215) | .187 ± .232 (.236) | .224 ± .178 (.268) | .230 ± .181 (.275) |

- **Correlated stream:** no actor difference at any N. The critic differs only at N = 1024 (applied .899 ± .295 against .983 ± .049), where one stream is about one episode. At 4096 and above it does not.
- **Critic:** repeatable at 16384 (.999). Repeatable is not correct: a biased critic would give a repeatable wrong direction, and these cosines cannot see that. Mean frozen delta is +.0036.
- **Reweighting:** applied and plain signals have cosine .855 at the reference level. Applied is somewhat more reliable than plain on its own reference. The weights' effective sample fraction is .87, and corr(|delta|, ||z||_1) is .09.
- **Lambda:** actor direction against first-epoch PPO lambda .95 on the same data is about .79 for plain and .77 for applied at 16384. Signal cosine: plain .8 to .95 is .92, applied .8 to .95 is .71. The lambda .95 direction at 16384 is noisier than lambda .8 at this state: corrected .104 to .107.

### Addendum measures

- **Lambda 0:** far more repeatable (actor self-cosine .842; plain to own reference .614 at 16384, applied .710) but a different direction. Signal cosine to plain lambda .8 is .278. Plain lambda 0 to the lambda .95 reference at 16384 is -.05 ± .12. It is reliable, not shown to be useful.
- **Per-entry variance scaling:** no gain. Actor at 16384 is .153 to its own reference and .110 to the plain reference, against .171 for plain.
- **Per-stream unit-L2 mean, 16 streams:** actor at 16384 is .238 ± .232 for plain (against .187) and .252 ± .191 for applied (against .230). With n = 16 the difference is within spread.
- **Oracle, not an achievable method:** linear per-sample weighting, tested at N = 16384 with 16 streams, on 4 slices, against the held-out half, corrected:

| Base, target | constant | no stream ID | with stream ID |
|---|---|---|---|
| plain, plain .8 | .486 ± .28 | .461 ± .11 | .129 |
| applied, plain .8 | .376 ± .13 | .436 ± .03 | .312 |
| applied, PPO .95 | .355 ± .26 | .398 ± .02 | .304 |
| plain, PPO .95 | .470 ± .28 | .316 ± .07 | .068 |

The ± here converts the uncorrected spread by the same correction. Training cosines of .42-.67 did not transfer. The best oracle gain is about .06 on applied, with none on plain and a loss with stream ID. These 4 test slices are also higher at constant weight than the pool average of .22-.27, so absolute levels here run high. This is one state and one linear feature class.

### M1: live drift over 16384 steps, 4 repeats

Actor total, means:

| W | raw path L1 | net L1 | net/path L1 | walk/path L1 | net/walk L1 | net/walk L2 | net KL / sum of single KL |
|---|---|---|---|---|---|---|---|
| 256 | 3.20 | .233 | .0722 | .0995 | .72 | .70 | .60 |
| 1024 | 12.8 | .506 | .0399 | .0543 | .73 | .72 | .53 |
| 4096 | 51.1 | 1.03 | .0206 | .0287 | .72 | .71 | .40 |
| 16384 | 204.6 | 2.08 | .0104 | .0146 | .71 | .70 | .36 |

- **Diffusive, no drift detected:** scaling exponent H is .51 for actor L2 net, and all three block groups read the same. Net/walk is flat near .7, below 1 already at W = 256, which points to anti-correlation inside 256 steps. The source was not isolated.
- **Noise explains the ratio:** frozen-weight net/path at 16384 is .0111, against .0104 live.
- **Displacement does not repeat:** actor 16384-step net cosine between independent repeats is .028 ± .110, and consecutive 4096 windows read -.016 ± .091. Live net to applied reference is .039 ± .132 (n = 4), lower than frozen .224 ± .178. With 4 repeats this is suggestive only.
- **Rounding and retraction are small:** 2.3% of actor path L1 is lost.
- **Function space:** net KL at 16384 is .0107 on held-out states.
- **Critic:** path L1 306.9, net/path .0091. Repeats agree at .87 and cosine to reference is .92, yet consecutive 4096 windows read -.41 ± .58 and net/walk L2 falls to .57-.60. Value on reference states moves by about .43 in 16384 steps, the same size as (mean delta)/(1 - gamma) = .36. This reads as a level oscillation, not resolved here.

Control scale, from `rtuaudit_A_off` logs:

| Control step | lr | Adam L1 bound per sample | realised L1 per sample | net L2 per rollout | approx_kl | diag_kl |
|---|---|---|---|---|---|---|
| 693k (reaches 1450) | .0022 | .0178 | .00365 | .378 | .029 | .027 |
| 1M | .0021 | .0171 | .00288 | .341 | .023 | .024 |
| 2M | .0018 | .0146 | .00194 | .270 | .013 | .019 |
| 4.93M | .00093 | .0075 | .00125 | .199 | .012 | .019 |

S0 at 16384 samples: L1 per sample .0125, net L2 .031, net KL .0107.

- **The lead's reasoning, corrected:** the .02 is Adam's bound at initial lr. lr is annealed, and realised step_ratio is about .15-.22. S0's mean update L1 is .0125, from mean |delta| .0376 over kappa 3 (the .0087 reading uses the median). Against realised values, S0's path is **3.4x longer** at the control's 693k and 10x longer at 4.93M. The control's net L2 is 6-12x larger. Path is not what S0 lacks, and the net contrast the lead predicted is there and larger than a small factor.
- **Comparable:** L1 and L2 displacement per 16384 samples, since both retract to the same blocks. Realised L1 is approximated from Adam's moments.
- **Not comparable:** different weights at any matched step; matched by return at 693k only. KL differs in state set: control on its own training batch, S0 on held-out states. S0's KL is then only 2.5x below the control's, despite the 12x net L2 gap, so S0 moves far more function per unit L2 at this state. Control `consecutive_update_cos` is about .3-.6 against S0's near 0. This could include Adam's carried first moment and batch reuse, and it is not separated here.
- **Control noise:** the control's half-batch cosine is itself low, .13-.41 at 693k-1M, and negative at 4.93M, on one reading each. So a noisy single-rollout gradient is not unique to S0. This limits how far low cosine alone explains the gap.

### M4: normalizer

Reward normalizer std 70.9 (return mean 104.7). |delta|: p50 .0264, mean .0376, p99 .19, max 1.86, with .023% of samples above 1. Unclipped fraction is 0 on both heads. Raw-unit |delta| p50 is 1.87.

Algebra, confirmed at ratio 1.000: L1 = |delta| / (kappa max(|delta|, 1)). So on the clipped branch, L1 is linear in |delta| and, with delta proportional to 1/std at a tracking critic, inverse in the normalizer std. S0's own logs show this happening: from 1M to 2M, std rises 3.3x (16.0 to 52.9) and p50 |delta| falls 2.0x. M2 cosines under a rescale of delta are invariant by construction, apart from the .023% of samples with |delta| above 1, so they were not measured.

Source of the forecast's .015: mean |delta| on the paper stack is .0149 (S2), .0202 (S1), .0235 (S3). The like-for-like S0 figure is its mean, .0376, not the median .026. S0's is still larger, so the forecast's conclusion stands on the corrected comparison. Network, kappa and masking all differ, so this only rules out a smaller delta than the stack that reached higher returns. Paper S3's actor L1 is .0156 against S0's .0125.

### M3: return along frozen directions

s = 0 pooled: 1589 ± 19 (SE). Net-equivalent s = .0104, path L1 204.6. 256 episodes per policy.

| Direction | s = .0104 | s = .102 | s = 1 | s = 2 | s = 4 |
|---|---|---|---|---|---|
| one stream | 1626 ± 28 | 1493 ± 28 | 121 | -130 | -172 |
| 16 streams | 1573 ± 34 | 1397 ± 34 | -81 | -296 | -371 |
| pooled reference | 1594 ± 33 | 1152 ± 49 | -5 | -58 | 36 |
| KL from saved, one / 16 / reference | .009 / .015 / .027 | .88 / 1.28 / 1.71 | 18-22 | 25-42 | 31-66 |
| random, L1-matched | | | 1579 ± 9, KL .46 | | 26, KL 4.1 |

- **No gain at any probed scale,** and larger scales are destructive.
- **Limits:** no point lies between s = .0104 and .102, where KL jumps 100x. By quadratic scaling the control's per-rollout KL of about .02-.03 would sit near s = .018-.02, unsampled. At the net scale the difference SE is about 33-38, whereas the control's rate at this return was about 60 per rollout (500k to 1M), so even a control-like gain would be under 2 SE.
- **Real directions are stiff:** at equal L1 they change the policy far more than random. Random at s = 1 costs almost no return.
- **No recommended scale follows from this probe.**

### Which decision each measure supports

| Measure | Supports |
|---|---|
| M2, 16 against one stream | Against branch 1: no actor gain at equal samples, with frozen weights |
| M2 cosine and M3 | Against branch 2: cosine is not high, and return does not rise |
| M2, M1, M3 | Branch 3 as written: noisy for both, net/path at walk level, no gain on the grid |
| M4 | None of the branches: normalizer not the differential cause |

**Decision: branch 3,** signal-to-noise or critic quality limits. The next step is online aggregation of update statistics from already computed data, or a critic-target fix.

Within that, these measures favour accumulation over many samples: the signal-to-noise implied by the references grows roughly with N (predicted corrected cosine .35 at 16384 from applied self-cosine, measured .27), and weights chosen per sample add little (oracle at most about .06). They do not separate aggregation from a critic-target fix, because no measure scored the direction against true return improvement.

### Forecast

Held at this state. Net-to-path is low, near walk level, and magnitude does not explain the gap: S0's path is longer than the control's and no probed scale gains return. Normalizer scale is not the differential cause, on the corrected mean comparison. "Coherence or signal-to-noise is the primary limit" is supported for S0, but the control's own rollout gradient is noisy too, so what differs may be how the control turns noisy gradients into persistent displacement. That is inferred from log tags at different weights, not measured.

### Not measured or not generalizable

- One seed and one state on a plateau. Nothing here reads the early curve, where the largest gap opens (control at 595 against S0 at -18 by 500k).
- Frozen-weight M2 excludes correlation between moving weights and recent data, so "no 16-stream gain" holds only with frozen weights. A training comparison of 16 envs was not run.
- Critic correctness, since the references measure repeatability. Actor directions are not scored against true return gradients.
- Return between s = .0104 and .102, and at higher evaluation power near s = .0104.
- The source of control's consecutive-update coherence, the sub-walk factor of .7, the critic's level oscillation, and windowed second moments.
- The same diagnostic at the control's weights. Comparing S0 and control SNR at matched states would need a control checkpoint, which `rtuaudit_A_off` did not save.
