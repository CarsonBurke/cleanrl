# Trust tree lab notebook (per-write trust region, write geometry, actor parameterization)

Baseline (v13 ps, write_kl 0.01, online, 4 agents): last-20 a0..a3 5142/4322/5053/3367, mean 4471.
Baseline write stats (1M bins, medians): proposed_kl 2.4 -> 2.5e4 (writer ~1e3-1e4x over budget, growing),
trust_scale 0.035 -> 6.5e-4, landed KL 0.0100-0.0103 throughout (the 2-step rescale is already accurate, so an
exact line search buys nothing), wide angle per write 0.023 -> 0.0027 rad, narrow 0.012 -> 0.0014, scalars
0.004 -> 0.0014; policy concentration (alpha+beta) 4 -> 26.5. Per-row exploration angle ~0.0125 rad (wide).

Tools: tags.py (binned medians of tags), make_checkpoints.py (untrained rule per variant; same init as the
baseline's, verified bitwise by same_init.py).

## v1: v13 + policy-space write diagnostics; budget bracket
Change: algorithm = v13 (cap refactored into MetaWriter.cap, bitwise-equal to v13: test). Adds no-grad
diagnostics every 10 iterations: KL share per part (narrow/wide/scalars/exploration written alone), per-state
KL max/mean, surrogate gain sum(outer_adv dlogp) of the write vs a gradient-direction write at equal KL,
cosine(write, gradient); and every iteration the cosine between consecutive writes.
Hypothesis: the cap alone sets the step; 0.005 vs 0.02 brackets the baseline's learning-speed/stability slope.
Jobs: 17497 mw_trust_v1_kl005, 17498 mw_trust_v1_kl02.
17497 (kl005) cancelled before start to make room for v2 (priority: geometry > smaller budget, since the
baseline is still improving at 8M, a smaller budget is the less likely winner).

Evidence from the trained baseline rule (8M, 486 meta-steps), head weights: per-output-coordinate rms is
~0.002 for EVERY weight kind (first_gate 0.00205 ... head 0.00252; log_gain 0.0073, bias 0.0042), i.e. Adam
grows all output coordinates at the same rate: the writer's per-row magnitudes are ~flat and the Euclidean
tangent metric + global cap decide each layer's share of the budget. Also: the cap makes the write invariant to
the head's scale, so the head's angular (effective) meta-lr decays as its norm grows from 0 (rms 0.0021 after
486 steps at lr 5e-5 ~ 1.9x a random walk's sqrt(t) lr): an implicit meta-lr decay. Head is low rank
(top singular values 5.3, 3.0, 2.3; 91 above 1% of the top).

## v2: Fisher-whitened write (metric_power p)
Change: step_r = u_r * f_r^-p, f_r = per-row Gauss-Newton Fisher trace per tangent dim (Hutchinson with the
closed-form Beta Fisher of the logits, 4 draws, EMA 0.9 in agent state, kind-damped 0.1, geometric-mean 1,
clipped to [0.1, 10]); detached. p=0 is v13 bitwise (test). Diagnostics add in-sample gains of Euclidean,
f^-1/2 and f^-1 gradient writes at the writer's KL, and per-kind log10 Fisher / multiplier.
Rationale: gradient magnitudes ~ sqrt(f), an Adam-flat u ~ f^-1/2 g, so p=1/2 makes the write a diagonal
natural-gradient step and spreads KL evenly over rows. Red-team (subagent) found no recompute bugs; fixed:
signs from their own generator (weight noise stays v13's), arg validation, multiplier clip, closed-form
Fisher instead of executed-action scores (no action-sampling noise).
Job: 17531 mw_trust_v2_p05 (17498 mw_trust_v1_kl02 also queued).

## Protocol update: variance
A run is n=1 meta-trajectory. Baseline PS replicates: noise seed 0 = 4471 (5142/4322/5053/3367), noise seed 1
(mw_explore_v1_ps_n1) = 2812 (3428/3169/3043/1607); mean ~3640. Every candidate now runs >= 2 noise seeds
(--noise-seed added to v1/v2; 0 reproduces v13's stream). No conclusions had been drawn yet.
Job 17536 mw_trust_v2_p05_n1.

Protocol: baseline distribution (4 trajectories) ~2645 +-600 @4M, ~3350 final. Cull by hand on population means after 3M. (No autocull was ever run by this tree.)

### Interim findings (v1_kl02 to 5M, v2_p05 to 2M)
- Consecutive writes are almost the SAME direction: write/consecutive_cosine 0.992 -> 0.999 over the lifetime
  (both kl02 and v2). The writer emits a slowly rotating constant drift; rollout-specific information is a
  tiny part of each write. With the cap, the policy moves at constant KL speed along a near-straight line.
- Write efficiency: in-sample surrogate gain of the write is only 0.14-0.28x that of a Euclidean-gradient
  write of the same KL (gain_over_gradient); cosine(write, gradient) 0.02-0.05 (chance ~0.009 for W=13262).
- Geometry ceiling is small: at equal KL the in-sample gain of f^-1/2 and f^-1 (row-diag Fisher) gradient
  writes is only +7% / +13-27% over the Euclidean gradient (v2 diagnostics). Row Fisher traces per kind span
  ~1.5 decades (log10 -0.6 .. -2.4; second_down lowest). => the row metric is not the bottleneck; direction is.
- KL budget split (v1 kl02): wide 0.46-0.62, narrow 0.16-0.26, scalars 0.006-0.02, exploration ~1e-5 (the
  exploration change is free under the cap). v2 p05 shifts it to wide 0.80, narrow 0.06.
- Per-state KL tail: max/mean 28-195 (mean-KL cap allows ~1-4 nats on the worst state).
- kl02 returns: population mean @2M 2104 (baseline n0/n1 1993/1742), @4M 2179 (baseline dist 2645+-600),
  @4.5M 3338; deeper dips than the baseline (a1 1277 -> 202 -> 2084 between 3.25M and 4.25M). No clear gain,
  more volatile. v2_p05 @2M 1992 (on par).
- 17536 (v2_p05_n1) cancelled: the geometry's in-sample ceiling (+~20%) is below run-to-run noise, so a
  replicate would not resolve it; slot used for the write-frequency test instead.

## v1_t256: write frequency at matched drift speed
Hypothesis: since writes are a persistent drift, distance per env step ~ (writes) * sqrt(budget); 4x more
writes at budget/16 keeps the baseline's drift speed while giving 4x the meta-steps per env step (the rule
learns 4x more often) and 4x more responsive writes. num_steps 256, write_kl 0.000625 (>= 1e-4 floor).

### Results: budget and geometry (negatives)
- v1_kl02 (write_kl 0.02, noise seed 0), final last-20: 3677/2239/1543/3299, mean 2690 (baseline dist ~3350,
  low end 2773). @4M 2179 (dist 2645+-600). Faster early (@2M 2104 vs 1993/1742) but deeper dips and an
  end-of-run collapse (a2 4000 -> 1543). VERDICT: no gain, more volatile; consistent with v12's 0.03.
- v2_p05 (Fisher-whitened, p=0.5): @4M 2723, final last-20 1805/3050/3108/4405 = 3092: on par (dist ~3350). In-sample ceiling of
  the geometry is +13-27% gain/KL (natural vs Euclidean gradient), below run noise. VERDICT: geometry is not the
  bottleneck; not pursued (replicate cancelled). Final number: see below if it finishes.
- v1_t256 (write frequency) cancelled before start: priorities moved to the meta-step trust region.
- v3 (innovation trust region) implemented; its e2e tests show recompute rejections (recompute_rejected = 1) -
  an unresolved exactness bug, so v3 was never run. Parked.

### Diagnosis of the 20M baseline's late collapses (mwdiag_v13_online_ps_20m, 0.2M bins)
The RULE degrades; not cumulative drift, not policy sharpness. Event 1: all four agents collapse together
(mean reward 5.3 -> 0.4, 11.8-12.4M; returns @13M 44/409/245/-46). Preceded by 0.6M of coherent meta-
gradients: split cosine 0.38/0.47/0.64/0.51 (11.0-11.6M) vs 0.00-0.12 over the first 8M; meta/grad_norm
0.66-0.78 vs ~0.5 (unit-vote mean; clip at 1 never binds; Adam takes full consistent steps). In that phase the
writer's proposal shrinks ~400x (proposed_kl 4e4 -> 95: its drift direction turns over), the 2-step rescale
overshoots (written KL 1.3-1.8x budget), then the collapse. Event 2 the same: split cosine 0.40/0.57 at
14.6-15.0M, then from 15.2M a1 4.3 -> 0.7 and a2/a3 decline. Concentration, kappa, sigma flat through event
1; recompute_rejected 0; critic EV 0.93-0.98. The per-write cap cannot stop it: writes are persistent (cos
0.999), so a bad rule direction is followed by every agent at full KL speed.

## v4: meta-step trust region (+ iterated per-write cap, StoredGamma large-shape fix)
After each Adam step, recompute every agent's newest executed write under the old and new rule (same state,
noise, rollout); backtrack theta_old + eta (theta_new - theta_old) until max-agent KL(old write || new write)
<= meta_kl (sqrt rescale + 2 corrections). Alternative --meta-trust agreement: eta = min(1, 0.1 / split cos).
cap_corrections 3 lands each write within ~2% (test). meta_kl 1e-4 (a guess: steady-state consecutive writes
differ by ~0.01 * 0.045^2 ~ 2e-5 in KL; a direction reversal is ~1e-2). Logs meta/rule_step_kl_max before/after,
meta/rule_step_scale, meta/rule_step_write_cosine.
Runs: mw_trust_v4_kl_n0, mw_trust_v4_kl_n1, mw_trust_v4_agree_n0 (8M; 20M confirmation if 8M looks right).

### v4 first read (job 17582 mw_trust_v4_kl_n0, meta_kl 1e-4)
- The unscaled Adam meta-step moves the writes by KL 0.005-0.013 (rule_step_kl_max, 0.2M bins to 1M), i.e. 0.5-1.3x
  write_kl itself; old-vs-new write cosine 0.55-0.85. One meta-step re-aims the write about as much as a write moves
  the policy. Split cosine is 0.002-0.06 early (agreement mode would almost never bind before the coherent phase).
- At 1e-4 the region binds on every step: eta 0.01-0.035, landed KL 1.0-1.1e-4 (within 2-10%), cosine after 0.993-1.0.
  That is a ~50x meta-lr cut. Returns @500k/@1M: agents -84/1/-11/-27 and 239/352/399/144 (mean ~283) vs baseline
  per-agent @1M 536-1377 (v13 n0 690). Prediction confirmed: a frozen rule learns slowly early; early progress
  comes from fast rule learning. Left running as the tight arm (cull only after 3M per protocol).
- Replicate 17583 (same budget, n1) cancelled before start; replaced with 17601 mw_trust_v4_kl25e4_n0 (meta_kl 2.5e-3,
  eta ~0.45-0.7 at the median step: clips the outlier steps, not the typical one).
- 3M read, tight arm (meta_kl 1e-4): @2M 336/861/1394/486 (mean 769), @3M 1987/1972/2393/2101 (mean 2113). Baseline @3M:
  n0 2334/1747/3916/1923 (mean 2480), n1 2122/2825/2264/1645 (mean 2214). Inside the distribution at 3M despite a ~50x
  meta-step cut: slow start (1M-2M), then a steep 2M->3M climb (+1340 vs baseline +340-600). Surprising; the rule's
  own learning matters for speed in the first 2M but much less for where it is by 3M. Note the 20M baseline is
  bitwise the same trajectory as the 8M n0 baseline through 4M (same seeds), so it is the n0 trajectory.
- Requeued: 17601 kl25e4_n0, then 17602 agree_n0 (agree was resubmitted to run after 17601).
- FINAL tight arm (17582, meta_kl 1e-4, n0): last-20 2258/2467/2693/2334, mean 2438 (baseline n0 4471, n1 2812,
  dist ~3350). @5M mean 1925 (baseline n0 3047, n1 2185), @7M 2808. Agents unusually uniform (spread 435 vs ~1800).
  Written KL exactly 0.01 throughout (iterated cap works in the run, not just in tests).
- Mechanism, the important part: the region binds only early. rule_step_kl_max decays 1e-2 (0-2M) -> 5e-3 (2-3M) ->
  8e-4 (3-4M) -> 2e-5..1e-4 (4-8M), so scale goes 0.02 -> 0.05 -> 0.33 -> 1. The rule's write-space sensitivity to a
  fixed-size Adam step falls ~100-500x as the head grows (scale invariance under the cap = implicit meta-lr decay).
  One exception: 5.0-5.5M, kl_max 1.1e-3, scale 0.26, split cosine 0.75, which lines up with the 5M dip.
- Split cosine: baseline (n0) stays ~0 (-0.02..0.09) through 8M; the tight arm sits at 0.13-0.75 from 1M on. A
  nearly frozen rule leaves the agents' common meta-gradient unresolved, so they agree. Split cosine reads "unresolved
  shared signal", not "dangerous direction", which weakens agreement-damping as a safety signal.
- Reading: a per-step rule-KL budget is mismatched to the 20M failure. A fixed absolute budget binds when the rule is
  sensitive (early, where it costs learning speed) and goes slack when the head is large (late, where the failure
  is). It cannot bound cumulative coherent drift, because each step is small. Whether it bites at the 11.8M turnover
  (proposed_kl falls 400x, so sensitivity should come back) is what the 20M runs test.
- 20M runs (each also gives the 8M result, since the trajectory is deterministic): 17618 kl25e4_n0_20m,
  17619 kl25e4_n1_20m, 17620 agree_n0_20m (meta_kl 2.5e-3; iterated exact cap in all of them).

### v5: relative meta-step trust region (cleanrl/meta_writer/ppo_continuous_action_mw_trust_v5.py)
- --meta-trust relative (default): budget = max(meta_kl=1e-6, meta_kl_ratio=2 x exp(EMA_0.95 of log landed step
  KL)); first step unbounded and seeds it; one landed step can lower the memory by at most 10x (outlier guard);
  unseeded nonfinite step backtracks to the floor. Decreases in sensitivity are free, rises rate-limited to
  ~3.5%/meta-step (a 20x rise takes ~87 meta-steps, ~1.4M env steps; the 11.6-11.8M turnover was ~12 steps).
  Memory is run-local (not checkpointed). RULE_CONFIG unchanged, so rule_v4.pt is the deploy checkpoint.
- Tests: tests/test_mw_trust_v5.py, 67 passed (job 17624), including an exact recurrence check of the logged
  budget against the logged landed KLs. Reviewed by a subagent; its fixes (nonfinite first step, outlier guard,
  slower decay) applied before the test job ran.
- Queue: 17630 v5_rel_n0_20m, 17631 v5_rel_n1_20m, 17620 v4_agree_n0_20m (v4 kl25e4 20M arms cancelled before
  start in favour of v5: an absolute 2.5e-3 binds only in the first ~2.5M, the wrong end).

### 20M read 1 (agree_n0_20m at 11M; v5 n0/n1 at 3M)
- v5 early: in a free-running rule the step's write KL is only ~1-3e-4 from the start (the head grows at once:
  proposed_kl 0.9 -> 166 by 3M), so the relative budget never binds before 3M (scale 1). @2M v5 n0 845/1623/2025/657
  (mean 1288), n1 1712/934/2025/1675 (mean 1587); baseline @2M n0 1993, n1 1742. @3M v5 n0 1985, n1 2126 (baseline
  2480/2214). On par/slightly low; n=2.
- v4 agree_n0_20m: the scale is 1 almost always (split cosine 0.02-0.09). Means @4M/6M/8M/10M 2471/2434/3433/3827
  vs v13 n0 20m 3271/3974/4395/5010 (the exact cap changes the trajectory, so this is not paired).
- The turnover reproduced at 9.8-10.4M: split cosine 0.09 -> 0.21 (agree scale 0.49-0.8), the rule's write KL per
  step 2e-5 -> 1.4e-4 (7x), proposed_kl 6.4e3 -> 81 (80x), written KL exact at 0.01. Then 0.4M later only a1
  collapses (3.71k -> 1.56k -> 1.13k at 10.6-11.0M, recovering to 2.77k); a0/a2/a3 dip about 5-10%. Baseline v13:
  all four collapsed 11.8-12.4M. One trajectory, so this is suggestive: agreement-halved steps + exact cap -> a
  1-agent collapse instead of 4.
- v5's limiter would bind on this rise (7x over ~18 meta-steps vs the ~1.9x it allows): the test is live.

### 20M read 2 (late.py: 8-20M, 0.5M bins of median return; per-agent mean / worst bin / deepest drawdown)
- v13 20m (n0): mean 3829, worst-bin 48, drawdown 5249 (5238/4924/5388/5445): every agent collapses to ~0 at some point.
- v4 agree_n0_20m (18.2M): mean 3710, worst-bin 2560, drawdown 1324 (246/2201/556/2293). Late @10/12/14/16/18M
  means 3827/3790/3061/3986/2858 vs v13 5010/3499/2290/3022/4809. Same level, far shallower troughs.
- v5 rel n0/n1 (10.6M so far): @8M means 3161/3079 (v13 n0 4395, n1 ~2812); last-20 at 10.6M 3425/3705.
- Attribution problem: agree barely bound (scale 1 except ~0.5 during 9.8-10.4M), and it also has the exact cap and
  gamma fix that v13 lacks. Submitted 17658 mw_trust_v4_none_n0_20m (exact cap + gamma fix, no meta trust region)
  to separate the two.

### 20M FINAL (last-20 at 20M; late.py 8-20M)
| run | final mean (agents) | 8-20M mean | worst bin | drawdown |
| v13 20m n0 | 3365 (4312/4215/2884/2051) | 3829 | 48 | 5249 |
| v4 agree n0 | 4595 (5108/4895/4854/3523) | 3765 | 2560 | 1324 |
| v5 rel n0 | 3817 (4673/4140/3798/2658) | 3549 | 2174 | 1461 |
| v5 rel n1 | 4586 (4879/4647/4531/4285) | 3906 | 2938 | 695 |
No trust-tree run collapses to ~0 (v13: every agent does). Attribution to the meta trust region vs the exact
iterated cap + gamma fix waits for 17658 (v4 none, n0, 20M).
- Coordinator flagged a solve bug (single write at KL 1.06e5 x budget). Building cleanrl/shared/trust_region.py.

### ATTRIBUTION (17658 mw_trust_v4_none_n0_20m: exact iterated cap + gamma fix, NO meta trust region)
| run | final | 8-20M mean | worst bin | drawdown (per agent) |
| v13 20m | 3365 | 3829 | 48 | 5249 (5238/4924/5388/5445) |
| v4 none (cap fix only) | 4399 (4394/4772/4763/3667) | 4091 | 3257 | 605 (365/259/505/1293) |
| v4 agree | 4595 | 3765 | 2560 | 1324 |
| v5 rel n0 / n1 | 3817 / 4586 | 3549 / 3906 | 2174 / 2938 | 1461 / 695 |
The late collapses are removed by the exact per-write cap (v13 wrote 1.5-2.1x budget on 46% of writes during the
11.6-12.4M collapse window, 2.2-2.9x late; v4/v5 never exceed 1.02x), not by the meta-step trust region: the
cap-only run is the most stable and the meta-trust arms are no better (n=1-2 per arm). Coherent meta-steps
are real (split 0.2, step-KL 7x at the turnover) but not what kills the population once the cap is exact.
No 1e5-type single-write blowups in v13 20m (write/kl is a population mean logged every iteration; one would
read >=2.5e4).

### Shared module + mw_min port
- cleanrl/shared/trust_region.py: solve_trust_scale (explore v7/v8 verbatim), solve_trust_scale_v2 (no 1e-12
  bisection floor), solve_normalized_trust + normalize_proposal (mw_min v1 verbatim), beta_kl (fp64),
  nonfinite_rows / isolate_rows. tests/test_trust_region.py 12 pass (bitwise pins vs explore v8 and mw_min v1).
- v6 = mw_min v1 + relative meta trust region (backtracking eta via solve_trust_scale_v2: on a normalized proposal
  the step's write KL is nearly independent of eta when the proposal is small, so sqrt backtracking failed in
  tests). --meta-trust none is bitwise mw_min v1 (tested). tests/test_mw_trust_v6.py 18 pass.
- Compute rule (binding): runs <= 15 min, 4 agents x 4M on mw_min, compare @1M/2M/4M vs mw_min v1 n0/n1
  1790/3175/4453 and 2259/3983/4852.

### v7: the write KL as a true cap (coordinator/user redirect; v6 4M runs 17751/17752 cancelled before start)
- mw_min v1 (via explore v9_min for the entropy tags) with the size normalization removed: raw proposal
  c (W m + (G m) g), c = OUTPUT_SCALE 2e-3; applied as proposed if KL <= 0.01, else solve_trust_scale_v2 onto the
  cap, plus a detached bisection if it still lands above: never > 0.01 (tested over head scales 1e-6..1).
- Parameterization: Adam lr 5e-5 moves each head weight ~5e-5/step; a coherent head reaches the cap's ~1e-3
  per-element rms in ~30 writes, random-walk growth stays ~30x below it after 500 writes. Test: random heads at
  rms 0.1 (all writer weights) are still under the cap, so the cap is reached only by coherent learning.
- Gradient at the boundary: below the cap the magnitude gets gradient (tested); at the cap the write is scale
  invariant (tested), so once there the magnitude gets none and only grows by orthogonal Adam drift.
- PREDICTION (stated before running): the one-step -A log pi objective rewards larger steps along a useful
  direction, so the write climbs to the cap within ~50-100 writes and then sits there (at_cap_fraction -> ~1);
  if so, v7 ~= mw_min v1 after a slower start (@1M below 1790/2259). If fixed-KL spending drives sharpening,
  uncapped writes should appear in noisy phases and entropy/write_change should track entropy/pg_write_change
  more closely than in mw_min (explore v9_min is the in-sample control).
- Tests tests/test_mw_trust_v7.py 15 pass. Runs: mw_trust_v7_cap_n0/n1, 4 agents x 4M, --entropy-interval 4,
  --time-limit 15m.

## v8: true cap on the new base (mw_min_v5 --adam-features)
v7 never ran (all jobs cancelled before start); rebuilt on v5 per the coordinator. File
cleanrl/meta_writer/ppo_continuous_action_mw_trust_v8.py, tests/test_mw_trust_v8.py (28 pass with test_trust_region).
- Learned write: raw = output_scale x heads' output, no normalization; KL(raw) <= 0.01 -> applied as proposed
  (scale 1, meta-gradient reaches the magnitude); above -> solve_trust_scale_v2 + detached bisect_scale_v2 if still
  over. Hand controls = v5 bitwise (tested). Entropy tags from explore v9_min + write/pg change per nat of KL.
- Output scale calibration from v5 n0: 488 writes per 8M run (16384 steps/write). v5 heads' raw rms 0.02 after 2
  writes, 0.1 by ~8, 0.2 at 1M, 1.5 at 8M (scale-free drift); at-cap write rms = trust_scale x 1e-3 falls from
  ~2.5e-3 to ~3e-4. So c=2e-3 starts ~100x under cap in KL (early writes nearly wasted unless heads grow 12x
  coherently); c=1e-2 puts v5-sized early heads at ~0.2x cap KL and v5-sized late heads ~50x over in rms.
- Red-team (via coordinator) before any run; 17828-17830 cancelled before start. Fixed: (3) HIGH capped writes
  landing just over the cap took the detached bisection (lost scale invariance, noisy 0.5-1x KL) -> detached
  sqrt trim factor x(1-1e-3) on the differentiable scale (<=3 tries; bisection fallback logged write/cap_bisected,
  trims write/cap_trimmed, separate from safeguard); (1) HIGH isolated rows made log10 tags nonfinite -> masked
  (and shares/cosines nan_to_num, isolated rows keep their memory); (2) a finite proposal with KL(1)=inf is capped
  (raw_kl:=inf), not isolated; (4) per-nat entropy = ratio of means; (5) controls' at_cap = scale<MAX_SCALE;
  write/raw_rms_log10 = heads' output rms (v5-comparable), write/proposal_rms_log10 = actual. 31 tests pass.
- Runs (P=1 x 8M, --time-limit 15m, prio 10, max-par 3): 17840 cap_n0 (c=1e-2), 17841 cap_n1 (c=1e-2),
  17842 cap2e3_n0 (c=2e-3). Comparison: v5 finals 6927/6499 (~8-10 min); explore v10_min (= v5 + same entropy
  diagnostics) 17825/17826 for the per-nat entropy reference.
- PREDICTION: at_cap_fraction rises to ~1 within ~50 writes (~0.8M) at c=1e-2 and stays (late heads drift over
  the cap, where they get no magnitude gradient), so v8 ~ v5 in return; c=2e-3 lags early (under-cap writes in
  the first ~1M) and ends at or below v5. If fixed-KL spending drives the sharpening, under-cap writes appear late
  (noisy phases, where PG entropy pull ~0) and write_change_per_kl moves toward pg_change_per_kl vs explore v10_min.
- RESULTS (P=1 x 8M; final / @1M @2M @4M @6M):
  | run | final | @1M | @2M | @4M | @6M |
  | v5 n0 / n1 (ref) | 6927 / 6499 | 1946 / 2003 | 3552 / 4094 | 4955 / 5126 | 5696 / 5658 |
  | v8 c=1e-2 n0 (17840) | 6372 | 1231 | 2903 | 5182 | 5863 |
  | v8 c=1e-2 n1 (17841) | 5717 | 1438 | 1999 | 2992 | 4508 |
  | v8 c=2e-3 n0 (17842, one stream) | 6593 | 1031 | 1745 | 3680 | 5381 |
  The cap mean over two streams is 6045 against v5's 6713 (-10%), and every run is slower to 2M. Wall clock from
  tfevents was ~3.4 min against 2.7 min for explore v10_min (= v5) on the same box. cap_bisected was 0 throughout,
  and the trims are what land the at-cap writes at 0.998x cap.
- Cap onset: the writes reach the cap after 10 writes at c=1e-2 (163k steps) and after 30 at c=2e-3 (491k steps).
  After that, NO write fell under the cap in any run (0 of ~460). Raw KL keeps climbing past the cap: in log10, the
  quarter means are -1.2 / 0.3 / 1.0 / 1.25 (n0) and -2.0 / -0.85 / -0.47 / -0.06 (c=2e-3). So given a free
  magnitude, the writer always asks for more, and it ends at 10-20x the cap.
- Entropy per nat of written KL, quarter means, v8 vs v5 (explore v10_min, same tags):
  - write, n0: -4.5 / -4.2 / -2.5 / -1.5 vs -5.0 / -2.7 / -1.8 / -1.6
  - write, n1: -5.6 / -1.9 / -1.4 / -1.1 vs -5.9 / -2.2 / -1.2 / -1.1
  - PG write: -0.5 to -0.7 early, then ~0 (same as v5)
  - write_up is ~0 while pg_up is 0.4-0.6 late, in both v8 and v5.
- READ: the prediction that it climbs to the cap and stays there is confirmed, and faster than predicted (10-30
  writes, not 50-100). The hypothesis that fixed-KL spending drives the sharpening is REFUTED: uncapped writes never
  appear in noisy phases (late PG entropy pull ~0), and the write's per-nat entropy loss is unchanged from v5. The
  one-step -A log pi meta-objective gives the step magnitude a positive gradient everywhere it is visible. Under a
  true cap, the cap is therefore the step size, and the true-cap arm reduces to v5's normalized fixed KL plus a
  costly under-cap climb at the start. The sharpening lives in the write's DIRECTION, not its size. A size lever
  would need an objective that can prefer smaller steps (multi-step or held-out-rollout meta-loss), not a cap.
