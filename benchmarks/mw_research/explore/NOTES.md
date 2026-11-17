# Explore tree lab notebook (mw_explore)

Baseline: v13 power_spherical online, last-20 per agent 5142 / 4322 / 5053 / 3367 (mean 4471);
tangent_gaussian 3912 / 2733 / 2430 / 2016 (mean 2773). Tools here: `make_checkpoints.py <stem> <arm> k=v`,
`submit.sh <run> <stem> <arm> [args]`, `dump_tags.py <pattern> <tags> <steps>`.

## E0. Why did power_spherical beat tangent_gaussian? (analysis, no runs)

Claim to test: the PS/TG gap is a mechanism (distribution shape, control parameterization, antithetic
structure, KL-cap interaction).

Analysis of v13's code at the kappa used (wide 1.28e6, narrow 3.4e5):
- Angle law. PS angle = 2 atan(sqrt(G_0/G_kappa)), G_0 ~ Gamma((d-1)/2), G_kappa ~ kappa(1 + O(kappa^-1/2)), so
  angle^2 ~ 2 chi2_(d-1) / kappa. TG angle^2 = sigma^2 chi2_(d-1) / d. With the matched kappa = 2d/sigma^2 - (d-1)
  these are the same law. Measured (tests/test_mw_explore_v1.py, 2048 envs x 270 rows): the 0.1/5/50/95/99.9%
  angle quantiles agree within 1% in both groups. Tails do not differ.
- Direction: both are uniform tangent directions; the antithetic pair is (angle, dir) / (angle, -dir) in both.
- Writer noise features: TG feeds P eps (unit per element); PS feeds displacement / rms-angle-per-dim =
  dir * sqrt(2 G_0) ~ dir * chi_(d-1): same law as P eps.
- Controls: log sigma +-3 nats vs log kappa +-6 nats (the same angle range); the trust-region step moves sigma
  linearly in TG and kappa^-1/2 (= angle scale) linearly in PS: the same map. StoredGamma's first-order carry
  of a draw to a new kappa is exact to O(dkappa^2) at these kappas.
- Rule init: both checkpoints have bitwise identical rule parameters (seed 1, same construction order).
- What does differ: the weight-noise RNG stream. PS draws two Gamma tensors per rollout from the same generator,
  so from rollout 2 on the arms see entirely different noise; the runs are otherwise deterministic (the ps_20m
  run reproduces ps bitwise to >= 2.9M steps).
- Logged trajectories are qualitatively alike: exploration rose ~0.25 nats in angle in both arms (PS wide log
  kappa 14.06 -> 13.55, TG wide log sigma -4.61 -> -4.38). PS ran a sharper policy late (concentration 27 vs
  16) and far larger raw proposals (proposed KL 1e3-6e4 vs 40-180), i.e. its writer had learned bigger
  proposals; downstream of the trajectory, not of the noise law.
- The 4 agents share one rule, so "4/4 agents better" is one meta-learning trajectory, not 4 samples.

Prediction: the gap is trajectory variance. Test: E1.

## E1. Replicates under different weight-noise streams (v1)

Hypothesis: PS and TG are the same algorithm at these kappas; v13's 4471 vs 2773 is one draw each from a wide
trajectory distribution. v1 = v13 + `--noise-seed k` (only the weight-noise generator; k = 0 is v13 bitwise).
Prediction: noise-seed-1 replicates land anywhere in ~2.5-4.5k, with no consistent PS > TG ordering.
Runs: mw_explore_v1_ps_n1 (job 17486), mw_explore_v1_tg_n1 (job 17487).
Result ps_n1 (17486): last-20 3428 / 3169 / 3043 / 1607, mean 2812. @1M 536/1377/1188/757, @4M 2318/3209/2838/45.
That is the TG baseline's level (2773), with the identical PS algorithm and only another noise stream.
Verdict so far: the 4471 is a high draw from a wide trajectory distribution (~+-900 between streams on the
same config); PS has no mechanistic advantage at these kappas. (TG n1 pending.)
Implication: compare against several streams, not one; a single-run gain under ~1000 is not evidence.

## E2. Guided antithetic probes along the last write (v2)

Hypothesis: the ES route projects the update direction onto 8 random directions in 13k dims (~0.06% of it per
write). A probe along the agent's own last write, s_k ~ N(0,1) mirrored in each pair, makes every pair's
fitness difference a directional derivative along the update (continue or undo it), with full SNR. The probe
is rebuilt from the recomputed states in the meta-gradient (red-team finding: holding it fixed drops exactly
the ES term), so the rule is credited for where its writes send the next probes. guide_scale 1 = one write
(KL ~ write_kl) in rms. New diagnostics: explore/noise_kl, explore/pair_kl.
Run: mw_explore_v2_ps_g1 (job 17532), PS, guide_scale 1.

E1 result tg_n1 (17487): cancelled at 4.7M by autocull (a0-only plateau rule vs the lucky n0 reference; autocull is
now off for this tree, culling by hand on population means after 3M). Last-20 at 4.7M 3352/3273/2273/1623.
Population mean at matched 4.7M: ps_n0 3489, tg_n1 2585, ps_n1 2265, tg_n0 2053 (at 4M: 3271 / 2745 / 2102 / 2463).
VERDICT E0/E1: no PS > TG effect; the TG replicate beats the PS replicate. ps_n0 is a high draw. The
stream-to-stream spread at matched steps is ~+-700. Every claim below needs >= 2 noise seeds; the reference
is the mean over PS streams n0/n1 (at 4M ~2690, final ~3640).
v2_ps_g1 @3M (n0 stream): 4054/3316/1608/2162, mean 2785. Baseline distribution @3M (ps_n0, tg_n0, ps_n1, tg_n1):
2480 / 1882 / 2214 / 2205, mean 2195. @2M: v2 2185 vs baseline 1993/1516/1742/1843. Above the baseline range,
pending its n1 replicate. Diagnostics: explore/noise_kl (iso + probe spread around the mean) 0.011 -> 0.020
by 3M, pair_kl ~4x noise_kl (quadratic regime). Throughput: meta step ~40% slower (rebuilt probe graph).

## E3. Common-random-number pairs (v3)

Hypothesis: a pair's summary difference in v1/v2 mixes the weight effect (~0.01 nats of policy KL) with
independent action noise, different phases and different start states. v3 couples the pair in all of those:
mirrored phase offsets, a shared reset seed (lockstep autoresets, the same start states), and the same
generator state for both halves' rng.beta every step (exact marginals; numpy Beta = Gamma ratio by
Marsaglia-Tsang, so close shapes give nearly equal draws), then a fixed stride advance. Cost: 8 effectively
independent trajectories per agent instead of 16 for the non-ES credit. Inverse-CDF CRN was rejected:
scipy betaincinv costs 437 us/step against 22 us for rng.beta (bench_crn_sampler.py).
Tests pin exact marginals (KS), bitwise head draws, coupling at a 1% shape gap (median gap < 5% of the
independent gap), the shared reset seeds, and e2e exact recompute with pair_action_gap < 0.5 (> 0.7 uncoupled).
v2_ps_g1 FINAL (n0): last-20 4362 / 4342 / 3688 / 1615, mean 3502 (baseline finals: ps_n0 4471, tg_n0 2773,
ps_n1 2812). @4M 4108/1831/2816/3575 = 3082 (baseline @4M 3271/2463/2102/2745); @6M 3424/1233/1267/3223 = 2287,
a population-wide dip before recovering. In range; the 3M lead did not hold. Replicate n1 (17538) running.

v3 revisions after red-team review (before any run): (a) rng.beta with a shared generator state cascades: the
first differing accept/reject shifts every later element of the call (reviewer sim: at a 5% shape gap only
2.7% of steps fully coupled). Replaced by own Marsaglia-Tsang Gammas from per-element shared proposal pools
(K = 4, first accepted, exact redraw on all-fail): coupling per element, no cascade, exact marginals.
(b) phases: E/2 evenly spread offsets tiled twice (taking the first half of a shuffled E-set could clump).
(c) pair_action_gap masked to applied agents. (d) coordinator's StoredGamma NaN fix (shape >= 1e7: slope
(x + alpha) / (2 alpha)) included. Caveat: lockstep only holds on HalfCheetah (no terminations).
v2 carries the StoredGamma NaN bug (as v13); v2_g1 finished without hitting it.
v2_ps_g1_n1 FINAL (17538): 3773 / 3520 / 3196 / 2292, mean 3195 (ps_n1 2812). Over both streams v2 3349 vs PS
baseline 3642. VERDICT E2: guided probes are neutral within the spread. Mechanism reading: noise_kl showed
the probe roughly doubles each env's policy spread (0.01 -> 0.02), so the probe was large and present, but the
writer gained nothing measurable from it: either the ES route isn't the binding constraint, or the writer
can't learn to use a new feature within one lifetime's meta-steps. E4 (tiny noise) discriminates.

## E4. Does weight noise matter at all? noise_init 1e-4 (100x smaller), v3 uncoupled (= v2 + NaN fix)
Prediction if the ES route carries credit: clearly worse. If equal: weight-space exploration and the ES route
are idle in this system; exploration ideas must then target action noise / the Beta head instead.

KEY MEASUREMENT (v3_crn, isotropic PS noise only, @0.3/0.6/1M): explore/noise_kl = 0.0007 / 0.0009 / 0.0012
nats per state, pair_kl ~4x that. The v13-default weight noise moves each env's policy ~10x less than one
write (0.01). Action (Beta) noise is therefore the dominant exploration; the ES route reads differences
worth ~1e-3 nats. In v2 the probe raised noise_kl to 0.011-0.020, so v2 tested a 10-20x larger signal
and still was neutral.
v3 coupling: pair_action_gap 0.41 / 0.55 / 0.69 at 0.3 / 0.6 / 1M (1 = independent). Coupling holds at the
action level but decays over training: the sharper policy turns the same logit gap into a larger shape
change, and paired trajectories diverge in state (chaotic dynamics), after which shared noise no longer
correlates the actions.
v3_crn @3M: 2446 / 2160 / 1934 / 2565, mean 2276 (baseline @3M mean 2195, range 1882-2480): neutral.
pair_action_gap 0.83 @2M, 0.89 @3M: the coupling is almost gone. Paired trajectories decorrelate in state
within an episode, and shared noise can't hold actions together once the states differ. CRN on a chaotic
1000-step locomotion rollout can't keep a pair coupled. Verdict pending the final, but the mechanism has
already failed at the measured level.
v3_crn cancelled at 5.0M (17572): last-20 3311 / 2641 / 2353 / 81 (a3 collapsed 2309 -> 81 after 4M);
@4M 2699 / 1129 / 2764 / 2309 = 2225 vs baseline @4M mean 2645. VERDICT E3: CRN pairs neutral-to-negative;
coupling decays to pair_action_gap ~0.9 by 3M, so the ES-SNR gain disappears while the halved trajectory
diversity stays. Not worth a replicate.
E4 interim (v3_tiny, 17588): noise_kl 2e-7 / 6e-7 / 1.5e-6 at 1/2/3M (effectively no weight noise; log kappa
~23, so the NaN-safe slope path is exercised). @3M 2299 / 2077 / 1832 / 1998 = 2052, inside the baseline range.
head_span_gradient_fraction 0.20 / 0.30 / 0.31, the same as with noise. FINDING: the writer's gradient-like
directions don't come from the ES/noise route; they come from the credit summaries + meta-gradient.
Last-20 @4.1M is falling (2144 / 1516 / 1088 / 1066); final pending.
v3_wide (noise_init 0.03) cancelled before start: v2's probe already tested a per-env policy spread of
0.01-0.02 nats (the regime 0.03 rad would reach) and was neutral, and tiny shows noise is idle. Low value.

## E5. Mode/concentration Beta head (v4)
Hypothesis: exploration lives in the action noise, and in the 1 + softplus head its temperature is entangled
with the mean. v4 `--head mode_softplus` (alpha = 1 + m nu, beta = 1 + (1-m) nu, m = sigmoid, nu = 2 softplus;
equal at zero logits, same init policy) gives each dimension a temperature logit whose gain/bias scalars the
writer owns, inside the KL cap. New diagnostics for every arm: write/exploration_kl_share,
write/oos_gain(_gradient_write), write/in_sample_gain_ratio. Tests pin host/device head agreement, the mode staying put
under a concentration-logit move, share = 1 for a pure concentration move and < 0.01 for a pure mean move,
and e2e exact recompute under both heads.
Runs: mw_explore_v4_mode (17627, n0), then n1 and a v4 softplus control (for the diagnostics).
E4 FINAL (v3_tiny, 17588, n0): last-20 2889 / 2698 / 2162 / 2001, mean 2437. @4M 1552 (baseline range 2102-3271),
@6M 1834 (baseline 2680-3974). Below the baseline distribution after 3M, in range before.
VERDICT (one stream): weight noise isn't idle; removing it hurts late. The head-span result still stands
(the gradient-like directions don't come from the noise route). Hypothesis: as the policy sharpens (concentration
4 -> 10-27), action noise shrinks and the weight noise's policy spread grows (noise_kl 0.0007 -> 0.003 by 3M),
so late exploration / perturbation-robustness comes from weight noise through some route other than ES credit.
Needs: tiny replicate (n1); and the opposite test, late-life weight noise held at a fixed policy-space spread.
E5 RESULT (17627 n0, 17628 n1; 8M final, last-20 per agent):
  n0: 4381 / 3700 / 2345 / 2048 = 3118 (@3M 2792, @4M 3003, @6M 3555; a2 4202 -> 2345 after 6M, a0 3495 -> 2048)
  n1: 4216 / 3380 / 3302 / 3014 = 3478 (@3M 2363, @4M 2074, @6M 2757)
  two-stream mean 3298, vs the PS baseline 4471 / 2812 (3642) and all baselines 3352. VERDICT: neutral, inside the
  stream spread. The writer doesn't use the freed temperature:
                              1M      3M      5M      7.5M   (n0 | n1)
  exploration_kl_share       .060    .008    .007    .003  | .054 .011 .007 .006
  in_sample_gain_ratio       .20     .087    .067    .034  | .14  .11  .12  .079
  oos_gain                   .0069   .0037   .0010   .0000 | .0047 .0001 .0011 .0010
  oos_gain_gradient_write    .012    .0082   .0055   .0023 | .016  .0093 .0016 .0034
  policy/concentration       6.7     15.8    20.0    26.2  | 6.3  13.5  22.0  27.4
  explore/noise_kl           .0023   .0054   .0067   .017  | .0019 .0049 .017  .021
  MECHANISM: after 1M, under 1% of each write's KL comes from concentration changes, even with a head that makes
  them a single logit away; concentration still rises 4x, a little per write, because a temperature change costs
  KL only to second order in log nu. Writer-controlled action concentration is therefore not an exploration
  lever the writer actually pulls; any temperature schedule has to be imposed, not offered.
  Side findings for other trees: (1) a write captures only 3-20% of the first-order gain of a same-KL gradient
  write, in and out of sample, and late in life its oos_gain falls to about 0. (2) Weight-noise policy spread
  isn't small late: noise_kl rises 10x to 0.017-0.021 by 7.5M, TWICE the write KL, as the policy sharpens. The
  earlier "weight noise is 10x below a write" held only over 0.3-3M.

## E6. Weight noise at a fixed policy-space spread (v5)
v5 `--noise-kl-target T`: a per-agent multiplier lambda on the isotropic weight perturbation (sphere angles and scalar
draws), lambda <- lambda sqrt(T / measured KL) after each rollout, clamped to [1/30, 30], reset per lifetime,
stored with the noise (exact recompute), with features divided by lambda. T = 0.005: about 2x the baseline's
spread at 1M, 3-4x less after 5M. This is the direct test of whether the late growth (E5 side finding 2) is
what carries the late return (E4) or what causes the late collapses (coordinator's 20M run; n0 a2 here).
Tests (7) pin: lambda = 1 reproduces v4 bitwise; displacement linear in lambda with zero = mean actor; features
invariant; KL quadratic in lambda (4.00x +/- 5% at 2x) and one recalibration hits a 10x target within 10%; clamp;
the stored lambda doesn't alias the running one and splits per agent exactly; e2e exact recompute, lambda moves.
Runs: mw_explore_v5_kl005 (17645, n0), mw_explore_v5_kl005_n1 (17649).

## E7. Pink action noise (v6, queued after E6)
v6 `--action-noise-exponent 1`: Gaussian-copula Beta draws, native = I^-1_{alpha,beta}(Phi(z)), with z a unit-variance
f^-1 sequence per env and action dimension (Timmer-Koenig, 1000-step sequences). Every Beta marginal is exact, so
log-probs, the KL cap and the meta-gradient are unchanged; only the joint over time changes. Fixed the
`colorednoise` normalization: it leaves out the DC term, which gives marginal variance 1.07 at exponent 1 and 1.31 at
2 and would bend the marginals. Tests (5): unit marginal variance and lag correlations (white ~0, pink > 0.3 at
lag 1 and > 0.05 at lag 50, red > pink), KS-exact Beta marginals under both heads, lazy regeneration, validation,
e2e exact recompute.

## Trust-region solve bug audit (PROTOCOL "TRUST-REGION SOLVE BUG")
I checked every finished explore run (v1-v4, 8 streams) for the maximum over the run of the population-mean write/kl and
of meta/recompute_logp_error_max. write/kl max was 0.0116-0.0151 everywhere except v2_ps_g1 n0 (0.012) and n1 (0.0223).
recompute_logp_error_max stayed at or below 4.4e-5 everywhere (no spikes). Proposals ran up to 2.9e5x over budget (v2 g1), so
the solve ran in the dangerous regime, but no 1e5-scale overshoot appears. The tag is a mean over 4 agents, so one agent's
write could have been at most about 4x the logged mean (<= 0.09, v2 g1 n1 once); smaller excursions can't be ruled out.
v5/v6 now log write/kl_max (applied agents; diagnostic only, added before either ran). The robust solve
(cleanrl/shared/trust_region.py, lead-trust) goes into the next explore version once it lands.

## E8. Does the writer reproduce PG's entropy adaptation? (coordinator priority; v7 = v13 arm, v8 = mw_writer_v6 arm)
E6 (v5 17645/17649) was cancelled before it produced data, to give this measurement the slots. Requeue it afterwards.
v7 = explore v6 at defaults (v13 + diagnostics). v8 = mw_writer_v6 verbatim (lead-writer; GAE gradient input) as an
explore file. Both add the same entropy diagnostics; no algorithm change. At every diagnostic write
(diagnostic_interval) they log:
  entropy/{level, write_change, pg_write_change, sign_agreement, pg_up, write_up, pg_up_write_down}: the mean action
  entropy change from the actual write vs a same-KL PG write (in_sample_gain_ratio's gradient_step), on the
  consumed rollout under its stored noise. These are finite differences at the write's size, with the write's
  exploration rows included.
  entropy/oos_*: the same three states graded on the next rollout's states and noise.
Tests (5, job 17680 e2e + 17686): the entropy matches torch, an identical state moves 0, the PG write state moves only
the weight rows along the step, rate arithmetic, and both versions log every tag finite with exact recompute.
Runs: mw_explore_v7_ent (17690, n0), mw_explore_v8_ent (17691, n0, --gradient-credit outer_adv). n1 for both next.
CORRECTION (coordinator; benchmarks/mw_research/analysis_v6/REPORT.md, bitwise reproduction): writer v6 gradgae did
NOT die of sharpening. The trust-region solve read a noise landed KL (fp32, -2.3e-8), set the scale to 0.653 instead of
~0.003, and wrote 4.2e5 nats in one write. The 2.59M crash was that agent's proposed KL overflowing to NaN.
=> 17690/17691 were cancelled while still queued (never ran). v7 and v8 were patched BEFORE any run with the local robust
solve `solve_trust_scale`:
  - the policy KL is computed in float64;
  - the corrective factor is <= 4x;
  - a negative, nonfinite or below-floor (1e-6 budget) landed KL means no correction, never a jump to scale 1;
  - a written KL outside [0.5, 2] budget triggers bisection on log scale, then one differentiable refinement
    (factor in [1/2, 2]) that is kept only if it lands in the band;
  - a nonfinite proposal zeroes only that agent's write.
It logs write/safeguard_fired and write/isolated, and the entropy stats also exclude any write over 2x budget
(entropy/excluded_writes). Tests: 1e8x-over quadratic, a saturating KL (v13's overshoot case), a quartic KL whose first
rescale lands under the fp32 noise floor (safeguard fires, scale ~1e-3, not ~1), an under-budget agent untouched,
an isolated agent, the analytic d scale / d p, and e2e written KL max <= 2x budget.
Tests 10/10 (job 17699). Resubmitted with the robust solve: mw_explore_v7_ent (17703, n0) and mw_explore_v8_ent
(17704, n0), both --max-parallel-runs 3 (v8 is a ~6.4 GB gradient-input writer). n1 for both follows. Then requeue
E6 (v5). Since v7/v8 differ from v13 / writer v6 in the solve, their returns aren't a clean v13 baseline replicate. They're
v13 / writer-v6 under the fixed solve, which is also the first look at how much the solve bug cost.
lead-trust: cleanrl/shared/trust_region.py now holds solve_trust_scale and bisect_scale verbatim. They are pinned bitwise
to v8 by tests/test_trust_region.py, so 17703/17704 count as runs of the shared module. One known limit: the bisection
floor at scale 1e-12 breaks the 2x guarantee only for proposals over ~1e18x budget at p=1.5 (1e24x at p=2), and the
largest seen anywhere is 2.6e9x. Next explore version: import the shared module and extend the bisection downward.
lead-trust added trust_region.solve_trust_scale_v2. It uses bisect_scale_v2, whose lower end steps down a decade at a
time to 1e-30 until it is under budget, then bisects in 60 steps. It is bitwise equal to v1 on quadratics from 1e8x to
1e31x, and the 1e20x s^1.5 case lands in band. Every explore version from here imports solve_trust_scale_v2; no local
copy.
E8 interim at 2M (n0; ~12 agent-writes per window):
  v7 (v13 + fix): level -1.44 -> -3.93; write_change -0.028/-0.029/-0.020/-0.023 at 0.5/1/1.5/2M vs pg_write_change
  -0.013/-0.003/-0.008/-0.002. write_up 0-8%. pg_up 8%/25%/8%/50%, and pg_up_write_down equals pg_up throughout.
  v8 (writer v6 + fix): level -1.66 -> -6.37; write -0.047..-0.059 vs pg -0.022..-0.003; write_up 0%; pg_up 0-17%,
  all of it counted against the write. OOS matches in-sample within a few %.
  READING: the writer only ever sharpens, 2-17x faster than PG, and never follows PG's widening moments; the
  gradient input doesn't change that.
v9 draft (an entropy-component projection) was DROPPED unrun on the coordinator's call: it is a bolt-on, which the
user rejects. Any fix belongs in the meta-objective (longer credit horizon / outer loss further ahead).
mw_explore_v9_min = mw_min_v1 verbatim + the entropy diagnostics (entropy_interval 2; PG write = unit-rms gradient
solved onto the same trust region). Tests 4/4 (17741). Runs: 4 agents x 4M (COMPUTE BUDGET: <= 15 min), n0/n1,
auto-submitted when 17703/17704 finish. No v7/v8 stream-1 runs (budget). An analyst reads the tags; I sent the
coordinator the run names and tag list.
E8 returns at ~6.5M (n0, robust solve): v8 (writer v6 gradient input) last-20 5329/5595/5140/4688 = ~5190 at 6.3M,
far above the baseline distribution; consistent with lead-trust/analysis_v6 that v6's death was the solve bug.
v7 (v13) 2631/2443/3103/2385 = ~2640 at 6.8M: the solve fix alone doesn't lift v13. Yet v8 sharpens hardest (entropy
level -6.4 at 2M), so "the writer sharpens" isn't by itself the failure. The likelier yardstick is dH per nat of write KL
and whether it decays like PPO's (analyst-entropy: PPO -1.9 -> -0.17 by 4-8M; our writes -1.2..-2.8 throughout).
analyst-entropy reads the v9_min tags; I sent the run names and timing.
E8 FINAL (n0, 8M, robust solve). Returns (last-20): v8 6080/5391/5252/5209 = 5483 (mw_min_v1: 5275/5597);
v7 3624/2954/2727/1521 = 2706. Entropy diagnostics per 2M quarter, 12 logged population points (48 agent-writes) each:
                      v7 (v13)                               v8 (writer v6 + gradient input)
  level               -2.45  -5.00  -6.48  -7.35             -3.57  -8.40  -10.8  -12.4
  dH/KL write         -2.54  -1.54  -0.85  -0.56             -4.91  -3.02  -1.56  -1.08
  dH/KL PG write      -0.70  -0.30  -0.51  -0.20             -1.10  -0.44  -0.18  -0.06
  write_up             .04    .10    .23    .27               0      0      .02    .08
  pg_up                .21    .31    .23    .40               .10    .35    .42    .50
  pg_up_write_down     .21    .31    .19    .31               .10    .35    .40    .42   (oos within .04)
MECHANISM: the PG's entropy component decays toward neutral (PG raises entropy on 40-50% of writes late; dH/KL -> -0.06),
PPO-like. The write's dH/KL decays too, but stays 3.6-18x more negative. In v8 late, the write still loses 1.08 nats
of entropy per nat of KL while the PG loses 0.06. The writer rarely follows a PG widening (v8 write_up <= 8%); in v13
that rises to 27%. Strong return (v8) coexists with this excess sharpening at 8M, so its cost would show
later or in exploration-limited tasks, not as an 8M HalfCheetah deficit. Sent to analyst-entropy and the coordinator.
STANDARD RUN now P=1 x 8M (PROTOCOL). The v9_min 4x4M jobs 17761/17762 were cancelled while still queued and
resubmitted as --num-agents 1 x 8M: mw_explore_v9_min_n0 (17769), _n1 (17770), max-parallel-runs 3. Full lifetime,
~244 diagnostic writes each. Real target: sepclip PPO at 8400-8900 at 8M (mw_min is at ~60%).
E8 v9_min (mw_min_v1 + diagnostics) n0 FINAL (17769, P=1 x 8M): last-20 5745 (@2M 1796, @4M 3491, @6M 4795). Wall
1070 s = 17.8 min: the diagnostics add ~2-3 min over mw_min_v1's ~15 (over the 15-min budget; the next ports log on
every 2nd write and the faster v5 base absorbs it). Its n1 run (17770) was cancelled while still queued, in favor of
the new v5 base. Per 2M quarter (~61 writes each):
  level -3.6 -8.0 -10.1 -11.4; concentration 7 / 18 / 27 / 36
  dH/KL write -4.49 -2.45 -1.28 -0.83 | dH/KL PG write -1.00 -0.26 -0.06 +0.06
  write_up .02 .02 .08 .10 | pg_up .12 .34 .49 .54 | pg_up_write_down .12 .34 .41 .44 (oos within .02)
  excluded_writes 0 everywhere.
=> Same pattern in all three writers (v13, writer v6, mw_min_v1). The PG's entropy pull decays to neutral and, in min,
turns slightly POSITIVE after 6M (PG raises entropy on 54% of writes). The write keeps losing 0.8-1.1 nats of entropy
per nat of KL and follows a widening on <= 10% of writes.
NEW BASE mw_min_v5 --adam-features (6927/6499). mw_explore_v10_min = mw_min_v5 verbatim + the diagnostics (tests 4/4,
17816). Runs P=1 x 8M --adam-features: n0 17825, n1 17826.
analyst-entropy RESULTS:
(1) A fixed EMA_0.99(g) write rule with NO meta-learning (17789) reproduces mw_min's entropy trajectory (H 1.41/-1.4/-3.48/-4.3
vs mw_min 1.56/-1.57/-3.85/-4.57 at 0.5/1.5/2.5/3M) and lowers entropy on 100% of writes while the PG would raise it on
12-37%. So the excess sharpening is a property of any long-memory PG integrator, not something meta-learning learned.
Momentum 0.9 sharpens less. This confirms my drift hypothesis: integration keeps the persistent component of g
(sharpening) and averages away the rollout-specific widening.
(2) HARM TEST: each write shifted along h so that its dH equals the same-KL PG's gives a PPO-like entropy trajectory (-4.47
at 8M vs PPO -4.4), but NO return gain: 5207 vs 5321/5745 for mw_min P=1. The sharpening is real but doesn't limit
return at 8M on HalfCheetah.
(3) Routes: W m carries 57% of the entropy loss and the gate route 43%. Its carrier is log_gain rising: 41% of the change at
0.5M, 95% by 3M.
CONSEQUENCE for this tree: restoring PG-like entropy is not the lever. Learned exploration has to buy return some
other way, e.g. better-credited exploration (the policy-space noise the writer can learn from), not more entropy.
E8 v10_min (mw_min_v5 --adam-features + diagnostics, P=1 x 8M) FINAL: n0 6927 (17825), n1 6499 (17826). Identical to the
PROTOCOL's mw_min_v5 finals (6927/6499), so the diagnostics are side-effect-free (same RNG stream, no state changes).
Per 2M quarter (~61 writes):
                 n0                               n1
  dH/KL write    -4.99 -2.65 -1.75 -1.56          -5.81 -2.22 -1.21 -1.12
  dH/KL PG       -0.93 -0.19 +0.03 -0.18          -1.03 -0.23 -0.02 -0.19
  write_up        0     0     0     0              0    .03   .18   .16
  pg_up          .15   .43   .51   .43             .27  .44   .53   .48
  pg_up_wr_down  .15   .43   .51   .43             .27  .41   .36   .33   (oos within .03)
  concentration   8    24    39    50              9    25    33    41
=> The best writer behaves the same: late, it loses 1.1-1.6 nats of entropy per nat of KL while the PG is near neutral
(about -0.2 to +0.03) and raises entropy on ~half its writes. It sharpens the most and scores the most. The analyst's
EMA/harm results explain this: the sharpening comes from the integrator, and it doesn't limit return.
E8 CLOSED. Four writers (v13, writer v6, mw_min_v1, mw_min_v5), two streams on v5.

## E9. Time-correlated Beta action noise on mw_min_v5 (v11_min)
v11_min = mw_min_v5 + `--action-noise {white,ar1,pink}`. The Gaussian copula native = I^-1(Phi(z)) keeps every per-step
marginal exact, so log pi, the KL cap and the meta-gradient are unchanged; white = v5 bitwise (same sampler).
AR(1): rho=0.9, from a stationary start. Pink: Timmer-Koenig with unit marginal variance (DC term included), 1000-step
sequences. Tests 6/6 (17876): the colored marginal variance and memory, KS-exact marginals for ar1 and pink, ar1 lag-1 =
rho +- .02, rho=0 independent, validation, and e2e exact meta-gradient for both colors.
Arm 1: pink. n0 17877, n1 17878; n2 follows. Baselines: v5 6927 / 6499, plus lead-simplify's v5 n2 (17873) and the n0
rerun (17874) for the single-run spread. Three streams before any claim.
Action-noise rng = default_rng(seed=1) in every stream (as v5), so streams differ only in weight noise.

## E10. Writer-controlled exploration head (v12_min; built, not run until mw_horizon_v5's credit lands)
v12_min = mw_min_v5 + per-row log noise scale in the agent state, `state["log_noise"]` (A, 294 rows). sample() draws
row r at noise_init * exp(log_noise_r) with fixed eps, so the scale is reparameterized. The pathwise gradient reaches
it through anything that differentiates the executed weights, so there is no log q(w) node. A separate zero-init head,
`meta.explore = zero_linear(writer_dim, rows)` on the new memory, proposes d log_noise. It has its own size
normalization and its own trust region, `--explore-kl` (default 0.002). That region is the policy KL from the written
policy to the same weights at the new scales, under the same eps, and it is solved after the write, which is measured
at the old scales. Clamped inside the solve to [1/30, 30] x noise_init. `MetaWriter.rollout_logp(state, noise, data)`
returns (E,) and implements lead-horizon's interface.
explore_kl = 0 builds no head and is v5 bitwise. A zero head is also v5 bitwise; the head is built under a forked RNG,
so the critic and the rest initialize as in v5. One unit vote per agent across all rule params, head included.
Prediction for the K=1 objective alone: d/dsigma of -A log pi(a | mu + sigma eps) is the reparameterized gradient of
the noise-smoothed next-rollout return. Its expectation is about sigma * eps' H eps, which is negative near an optimum,
so this objective prices no information value and should shrink sigma (greedy). That is why the run waits for the
exploration credit.
