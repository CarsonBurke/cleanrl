# Simplify tree lab notebook (mw_min)

Inventory and per-component verdicts: INVENTORY.md. Judge against the baseline distribution in PROTOCOL.md
(@4M ~2645 +-600, final ~3350) and v6 gradgae (pop @1M 1773, @2M ~2112 with a2 collapsing).

## mw_min_v1 (cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py, tests/test_mw_min_v1.py: 13 pass, job 17665)
Changes relative to v6 gradgae:
- Writer: delta = W m + (G m) * g, with m = GRU(trunk(gradient_in g)) and g = GAE policy gradient
  (tangent, unit rms).
- Removed: reader, rule_credit, and every other input.
- Weight noise: fixed TG at 0.01, iid.
- K=1 with the write graph kept, so there is no snapshot or recompute; the meta-step runs before the write.
- Per-agent unit votes; no grad clip.
- Critic V(s).
- Trust region rebuilt per the PROTOCOL bug note: size-normalized proposal (PROBE_RMS 1e-3), fp64 KL, two sqrt
  rescales, bisection safeguard into [0.5, 2] x budget (scale 0 if unreachable); logged as write/safeguard_fired.
- Warmup: the shared run_phase_warmup before the loop.
- File is ~640 lines vs 1588 (v6). Rule parameters: 13262x1024 x3 (gradient_in, delta, gate) + trunk + GRU, about
  48M (v6 ~76M).

Not touched: sharpening (lead-writer v7, logit bound y = 40 tanh(y/40), jobs 17654/17656/17657).
Runs: 17666 mw_min_v1_n0, 17667 mw_min_v1_n1. Throughput job 17668 (v13 vs v1 compiled vs eager, 40 iterations
each, back to back).

### v1 interim (2.2M)
Population means:

| | @1M | @2M |
|---|---|---|
| n0 (per agent @2M: 2592 / 3840 / 3641 / 2625) | 1790 | 3175 |
| n1 (per agent @2M: 4076 / 4176 / 4384 / 3295) | 2259 | 3983 |
| Baseline band | ~700-1000 | ~1500-2000 |

- At 2M both replicates are already above the baseline's 8M final mean (~3350). @1M they match or beat v6 gradgae (1773).
- Health: concentration 17-19 at 2.5M (the baseline reaches 26 by 8M), safeguard never fired, written KL exactly
  0.01, critic EV 0.96-0.98.
- Gradient cosine is 0.25 -> 0.10-0.14, out-of-sample cosine 0.09 -> 0.01-0.03, write cosine ~0.56: responsive
  writes, not a drift.
- Split cosine is ~0, as in the baseline.
- Timing: meta + write = 0.10-0.18 s per iteration (v13 0.34 s); VRAM 3.0 GB reserved (v13 4.8, v6 6.45).

(lead-horizon, coordination) mw_horizon_v3 = mw_min_v1 + exact K-write recompute under rule snapshots
(functional_call; snapshots deduplicated), --outer-window W, --meta-stride S, and meta/grad_env_split_cosine
(even/odd envs). Defaults K=W=S=1 take your kept-graph path unchanged (a test checks that logged scalars match
mw_min_v1 bitwise). The arms I'm queueing on n0/n1 at meta lr 5e-5: K8 W1 S1 (credit horizon only) and K4 W4 S1
(windowed). If you ablate K, please take other points (e.g. K2, or a truncated current-rule approximation) so we
don't duplicate. Details in benchmarks/mw_research/horizon/NOTES.md.

### v1 FINAL (8M, last-20 per agent)
| Run | a0 / a1 / a2 / a3 | Mean |
|---|---|---|
| n0 (17666) | 5227 / 5843 / 5383 / 4649 | 5276 |
| n1 (17667) | 5146 / 5345 / 6571 / 5325 | 5597 |
| Baseline distribution | | ~3350 (best 4471) |

- Every agent of both streams ends above the baseline's best trajectory mean.
- Population means @4M: 4453 / 4852 (baseline 2645 +- 600). @6M: 4881 / 5434.
- VERDICT: the minimal writer beats the baseline far outside the spread, and its learning keeps rising to 8M.
- Queued: 20M n0 (17713) and a third noise stream n2 (17714).

### Throughput (job 17668, benchmarks/mw_research/simplify/throughput.sh)
40 iterations each, back to back under the same load; medians of the last 20 iterations.

| Run | env_s | GPU-side (meta + write + update) | Steady SPS/agent | Reserved |
|---|---|---|---|---|
| v13 (PS) | 0.96 | 0.68 + 0.059 + 0.009 = 0.75 s/iter | 9.5k | 4.6 GB |
| mw_min_v1 compiled | 0.57 | 0.058 + 0.023 + 0.004 = 0.084 s/iter | 24.8k | 2.8 GB |
| mw_min_v1 eager | 0.60 | 0.065 + 0.022 + 0.041 (eager GAE) = 0.128 s/iter | 22.3k | 3.1 GB |

- env_s differs with machine load, so the comparable figure is the GPU-side cost: 9x less.
- At matched env time, wall per 8M is ~(0.57 + 0.75) x 487 = 10.7 min for v13 vs (0.57 + 0.084) x 487 = 5.3 min
  for mw_min.
- compile pays ~10%/iter (mostly the GAE scan): KEEP.

## mw_min_v3 (v2 plus --write-rule gradient, --gradient-spread, route decomposition; tests 7 pass, job 17736)
Targets: the v13-era baseline (above) and the sepclip PPO control, which reaches 8400-8900 at 8M
(@1M/2M/4M ~2450-2900 / 4630-4770 / 6620-6770).

### P=1 x 8M (the new standard; num_agents 1)
| Run | @1M | @2M | @4M | @6M | Final (last-20) |
|---|---|---|---|---|---|
| P=1 n0 (17748) | 2199 | 3825 | 4492 | 5028 | 5321 |
| P=1 n1 (17749) | 1948 | 3795 | 4663 | | |
| v1 n0 P=4 pop | 1790 | 3175 | 4453 | 4881 | 5276 |
| v1 n1 P=4 pop | 2259 | 3983 | 4852 | 5434 | 5597 |
| sepclip PPO control | ~2450-2900 | ~4630-4770 | ~6620-6770 | | 8400-8900 |

- At equal agent-steps one agent equals the four-agent population, so voting across agents buys nothing.
- Wall clock: 15.05 min with 3 jobs in flight.
- mw_min reaches ~60% of the sepclip PPO control.
- Decomposition (n0, whole lifetime):
  - The W m route carries ~50% of the norm, at cosine -0.09 to 0.06 to g.
  - The (G m) * g route carries the other ~50%, at cosine 0.26-0.40 to g.
  - Applied write: cosine 0.11-0.34 to g.
  - Reading: a per-weight preconditioning of g, plus a term orthogonal to g carried in memory.
- Safeguard: never fired.

### write = g control (17750 n0, P=4; cancelled at 2.2M because the result was decided)
- Population @1M 1163, @2M 1945, vs v1 n0 1790 / 3175.
- Plain trust-region PG sits in the baseline band. The learned rule adds ~55-65% at the same trust solve.

## mw_min_v4: the hand-designed optimizer controls (--write-rule momentum | adam)
These ask whether the rule beats a known optimizer or rediscovers one.
- Same write path as v3; only the proposal direction changes.
- momentum: Nesterov heavy ball (b <- 0.9 T(b) + g; write g + 0.9 b).
- adam: m_hat / (sqrt(v_hat) + 1e-8), with betas 0.9 / 0.999.
- T is vector transport by projection onto the tangent at the current rows.

### v4 results (P=1 x 8M, n0, at the same trust solve; 13.7-13.9 min each)
| Run | @1M | @2M | @4M | @6M | Final | Concentration @8M |
|---|---|---|---|---|---|---|
| adam (17790) | 1670 | 2931 | 4385 | 5594 | 6506 | 13.0 |
| momentum (17788) | 1320 | 2427 | 4023 | 5010 | 5544 | 17.4 |
| mw_min P=1 n0 | 2199 | 3825 | 4492 | 5028 | 5321 | 31.6 |

- The learned rule leads early (+500 at 1M, +900 at 2M), then flattens after ~4M, and Adam overtakes it.
- Sharpening order: write = g < adam < momentum < mw_min.
- Applied-write cosine to g: adam 0.32-0.44, momentum ~0.7, mw_min 0.08-0.31.
- Adam n1 replicate: 17801.

## mw_min_v5: the writer reads Adam's statistics (--adam-features)
The user ruled out a base optimizer: the write is the rule's output alone, and the heads are zero-init, so the
untrained write is still the identity.
- Inputs: unit-rms m_hat, v_hat and d = m_hat / (sqrt(v_hat) + eps) of the agent's g stream, all fed through the
  trunk.
- Routes: d also gets a zero-init route (G2 m) * d.

PREDICTION, written before running:
- If missing long-horizon per-weight second-moment information is the bottleneck, v5 keeps mw_min's early lead
  (>= ~2000 @1M, >= ~3600 @2M) and keeps rising after 4M, beating Adam's 6506 final.
- If it still flattens near ~5300 and sharpens like mw_min (concentration >= ~25 @8M), the inputs were not the
  bottleneck; the one-step -A log pi objective is.
- Intermediate case: it ends between 5300 and 6500 with less sharpening. Then the information helps, but the
  objective still caps the rule.

### v5 results (P=1 x 8M; wall 7.9 / 9.8 min) and the Adam n1 replicate
| Run | @1M | @2M | @4M | @6M | Final | Concentration @8M |
|---|---|---|---|---|---|---|
| v5 adamfeat n0 (17805) | 1946 | 3552 | 4955 | 5696 | 6927 | 55.7 |
| v5 adamfeat n1 (17806) | 2003 | 4094 | 5126 | 5658 | 6499 | 46.0 |
| mw_min P=1 n0 / n1 | 2199 / 1948 | 3825 / 3795 | 4492 / 4663 | 5028 / 5174 | 5321 / 5780 | 31.6 / 36.6 |
| adam control n0 / n1 (17790 / 17801) | 1670 / 1798 | 2931 / 3130 | 4385 / 4085 | 5594 / 4576 | 6506 / 4943 | 13.0 / 12.6 |
| sepclip PPO control | 2450-2900 | 4630-4770 | 6620-6770 | | 8400-8900 | |

Two-stream means:

| | Mean | Share of PPO |
|---|---|---|
| v5 | 6713 | ~78% |
| adam | 5725 | |
| mw_min | 5551 | ~65% |

- The Adam control did NOT replicate a win over mw_min: n1 ends at 4943. On two streams, adam and mw_min are
  tied within noise.
- v5 beats both on both streams.
- Prediction check:
  - Early lead: kept on n1; n0 is slightly under the bar (1946 / 3552 vs >= 2000 / 3600).
  - No flattening after 4M: yes on both (+1970 / +1370 from 4M to 8M, vs mw_min +830 / +1120).
  - Beats 6506: yes on n0; ties on n1.
  - So the inputs-bottleneck reading is supported.
- But v5 sharpens the MOST: concentration 46-56 at 8M while still rising. Sharpening is not the cap here, which
  weakens the entropy-cap reading.
- Decomposition:
  - Norm shares: memory ~0.30, g route ~0.30, d route ~0.38.
  - Cosine to g: the d route sits at only 0.07-0.10, though raw d has 0.32-0.44. The rule re-weights d per weight
    instead of copying it.
- The meta-gradient reaches every Adam input. The grad norms of gradient_in and adam_v_in are equal by
  construction: the outer product of the same upstream gradient with unit-rms inputs.
- Safeguard: never fired.

## mw_min_v6: --adam-inputs (attribution inside v5)
- Only the d-only arm runs, per the coordinator: 17813 n0, 17815 n1.
- The v-only arm (17814) was cancelled. It runs only if d-only fails to match v5.

## mw_min_v7: --inner-writes M (the writer's version of PPO sample reuse)
Each rollout gets M writes. Before each inner write:
- g and the Adam statistics are recomputed at the current weights, under the executed weight noise.
- The objective uses importance ratios pi / pi_exec.
- The write is trust-solved at write_kl / M against the current inner policy.

The meta-gradient runs through the last inner write only.

PREDICTION, written before running (M=4, adam features, P=1 x 8M):
- Total movement per rollout: write/rollout_kl at ~0.005-0.02. Aligned inner steps give up to ~0.04; orthogonal
  ones give ~0.01.
- Score: sample reuse lifts @2M-@4M by 10-20% over v5 (to ~4300 / ~5700) and ends at ~7200-7600.
- Failure mode 1: the meta signal now credits only the last quarter of the movement, so the rule could learn more
  slowly. That would show up as an @1M deficit against v5.
- Failure mode 2: if rollout_kl is >> 0.01, a gain is confounded with step size. The control would then be v5 at
  write_kl equal to the measured rollout_kl.

### v6 d-only results (17813 / 17815)
| | @1M | @2M | @4M | @6M | Final | Concentration @8M |
|---|---|---|---|---|---|---|
| d-only n0 | 1739 | 3230 | 5151 | 5477 | 6646 | 37 |
| d-only n1 | 1974 | 3588 | 5045 | 5736 | 6348 | 61 |

- Two-stream mean: d-only 6497 vs v5 6713, about -200 and within the spread across streams.
- The preconditioned direction alone carries most of v5's gain over mw_min (5551). The m and v inputs add at most
  ~200.

### v7 M=4 results (17819, n0; n1 17838 cancelled)
| | @1M | @2M | @4M | @6M | Final |
|---|---|---|---|---|---|
| v7 M=4 n0 | 2285 | 3958 | 4633 | 4998 | 5290 |
| v5 n0 | 1946 | 3552 | 4955 | 5696 | 6927 |

Fails against the prediction, but confounded:
- write/rollout_kl was 0.037-0.040, i.e. 4x v5's movement. The inner gradients are almost aligned (inner cosine
  0.76-0.89), so the four 0.0025 steps add in sqrt-KL: (4 x 0.05)^2 = 0.04.
- Pattern: faster early (+340 / +400 at 1M / 2M), then a late plateau and more sharpening (concentration 72).
  This is the signature of too large a step, not evidence about sample reuse.
- Wall clock was 20.2 min, over the 15-min cap. The cause is box load: env_s 1.88 s/iter vs v5's 0.77; v7's write
  span adds only +0.066 s/iter, ~32 s per run.
- Fair test, matched total movement (--write-kl 0.0025, so ~6e-4 per inner write, rollout_kl ~0.01): 17843 n0,
  17844 n1.

### v7 M=4 at matched movement (--write-kl 0.0025; rollout_kl 0.0098-0.0100; wall 7.2 / 6.2 min)
| | @1M | @2M | @4M | @6M | Final |
|---|---|---|---|---|---|
| n0 (17843) | 1468 | 2790 | 4950 | 5699 | 6170 |
| n1 (17844) | 1515 | 3491 | 5254 | 6007 | 5996 |
| v5 n0 / n1 | 1946 / 2003 | 3552 / 4094 | 4955 / 5126 | 5696 / 5658 | 6927 / 6499 |

- Two-stream mean: 6083 vs v5 6713. At matched movement, sample reuse is NOT a gain.
- Failure mode 1 from the prediction appeared: an @1M deficit of ~-480. The rule learns more slowly when the meta
  signal credits only the last quarter of the move.
- The inner gradients are ~0.95 cosine to the executed one, so a 0.01-KL rollout's gradient barely changes within
  its own trust region. M writes inside it add little information.
- VERDICT: drop inner writes; M = 1 stays.
- Next on the v5 base, per the coordinator's order: the SNR arm (17847 n0, 17848 n1) and K=4 (17849 n0).

### v5 at --write-kl 0.02 (M=1; PPO-matched movement with full meta credit)
- K=4 (17849) was cancelled: it duplicates lead-horizon's 17822.
- What the PPO control actually does: it is full-batch, with approx_kl per update 0.03 -> 0.017 (0.25M -> 6M) and
  entropy 2.85 -> -4.18 over 8M. That is 1.7-3x our 0.01 per rollout.

PREDICTION, written before running:
- Faster early than v5 (@1M ~2300, @2M ~4200), because each rollout moves 2x as far in KL (sqrt(2) in distance).
- Concentration rises faster (~80+ at 8M).
- Final: if the M=4/0.04 late plateau came from its 1/4 meta credit and not from the step size, 0.02 beats v5 (~7300+).
  If step size itself caps the late phase, it ends near v5 or below (~6500).
- The 0.04 confound (5290) says large steps hurt late, but 0.02 with full credit is untested. My prior: modest
  gain (+300).

### SNR arm on the v5 base (17847 n0): a NEGATIVE result
- n0 final 5922 vs v5 6927, and slower early (@1M 1286 vs 1946, @2M 2839 vs 3552).
- That gap is more than twice v5's seed-to-seed spread (~430).
- n1 died of an OOM caused by another process's 12 GB on the GPU. Its retry was cancelled on the coordinator's
  instruction to save compute, so this is a one-stream verdict.
- VERDICT: drop the per-weight SNR input.

### v5 at --write-kl 0.02 (17850 / 17851; wall ~11.5 min): a clear LOSS; the prediction failed
| | @1M | @2M | @4M | @6M | Final | Concentration @8M |
|---|---|---|---|---|---|---|
| kl 0.02 n0 | 1586 | 2221 | 3835 | 4790 | 5664 | 41 |
| kl 0.02 n1 | 1577 | 1975 | 2305 | 3172 | 3923 | 41 |
| v5 (kl 0.01) n0 / n1 | 1946 / 2003 | 3552 / 4094 | 4955 / 5126 | 5696 / 5658 | 6927 / 6499 | 56 / 46 |

- Two-stream mean: 4793 vs 6713. Slower from the start, not faster as predicted.
- n1 early: concentration 13 @1M vs v5 7.3 (premature sharpening), then a stall at 2000-2300 from 2M to 4M.
  Safeguard 0 and KL exact, so this is not a solver fault.
- Contrast: M=4 at 0.04 total was FASTER early. The difference is that each of its inner steps re-read g at the
  moved point. One doubled step along a direction only ~0.2 cosine to g overshoots.
- Hypothesis, not tested: the learned direction is mostly orthogonal to g, so its second-order cost grows faster
  with step size than its first-order gain. That would make the optimal budget smaller for a learned rule than for
  PPO's gradient-aligned steps.
- VERDICT: no 0.03. Bracket from below instead with --write-kl 0.005.

### v5 at --write-kl 0.005 (17857 / 17858)
| | @1M | @2M | @4M | @6M | Final | Concentration @8M |
|---|---|---|---|---|---|---|
| kl 0.005 n0 / n1 | 1249 / 1615 | 3133 / 3430 | 4796 / 4447 | 5540 / 5207 | 6106 / 5643 | 46 / 42 |

- Two-stream mean: 5875 vs v5 6713 (0.01) and 4793 (0.02). The budget optimum is at ~0.01; it is single-peaked over
  {0.005, 0.01, 0.02}.
- Final concentration barely depends on the budget (41-56 across all three), so sharpening is not mainly step-size
  driven.

## mw_min_v8: --no-memory-route (the drift test; the delta head W m is removed, only the gates on g and d remain)
- Job 17869, n0, gated on tests 17868.
- The v7 --gradient-routes arms (17866 trunk, 17867 elementwise; these change only g's routes) run at priority 10.

PREDICTION, written before running:
- If W m is harmful stale drift (the entropy analyst's reading): concentration at 8M at least 30% lower than v5 n0
  (<= ~39 vs 55.7), and a final >= v5 n0 (6927).
- If W m carries useful gradient-orthogonal adaptation (mw_min's early lead was memory-heavy): slower @1M-2M and a
  final below v5 by more than the ~430 spread.
- My prior: concentration drops clearly; the score lands within +-430 of v5 n0. If so, removing W m is a
  simplification that costs nothing: it removes 13.6M parameters and the drift.

## mw_min_v9: --pointwise (per-weight shared MLP route on top of v5's routes; tests 17870)
- The rule: one MLP over every weight's features (g, m_hat, v_hat, d, current value; all unit rms), 5 -> 32 -> 32 -> 1.
- Conditioning: FiLM-conditioned on the memory, plus a 9-kind tensor embedding.
- Initialization: zero-init output, so it starts as the identity.
- Cost: ~68k parameters (FiLM 1024 x 64 dominates); activations ~13k x 32 per write.

PREDICTION, written before running (n0, then n1):
- If per-index linear gains are the update-quality bottleneck, the shared nonlinear map learns a better per-weight
  update faster: it pools 13k weights' evidence.
- Expected: the early phase improves most (@1M >= 2200, @2M >= 4000 vs v5 1946 / 3552), and the final is ~7300
  (+400).
- Risk: the zero-init output and lr 5e-5 may be too slow for a small module, giving a negligible pointwise share
  (< 5%). That would mean "unused", not "useless".

### v8 no-memory-route (17869) and v9 pointwise (17871), n0; wall 5.6-5.7 min
| | @1M | @2M | @4M | @6M | Final | Concentration @8M |
|---|---|---|---|---|---|---|
| v8 nomem n0 | 1382 | 2926 | 4470 | 5057 | 5498 | 39.5 |
| v9 pointwise n0 | 1564 | 2839 | 4578 | 5153 | 5543 | 44.8 |
| v5 n0 | 1946 | 3552 | 4955 | 5696 | 6927 | 55.7 |

- nomem: concentration is 29% lower (close to the predicted >= 30%), but the score is -1430. On face value W m is
  useful, not just drift.
- pointwise: the route was UNUSED, with a norm share of 0.0001 -> 0.017 over the lifetime (cosine 0.5-0.7 to g).
  The predicted risk materialized: a small zero-init module at meta lr 5e-5 grows too slowly.
- RED FLAG: v9 pointwise is the v5 config plus a route carrying < 2% of the norm, yet it ends 1400 below v5 n0.
  So the n0 outcome of a near-identical config varies by more than 1000, far above the ~430 I took from v5's two
  streams. Every v7+ single-stream verdict at that margin is unreliable: SNR, kl 0.005, nomem, the route arms, and
  the M=4 matched run.
- Alternatively, the v7+ scripts regressed (the M=1 IS ratio, for example).
- Variance controls:
  - 17872: v9 at defaults (= the v5 config in the new script), n0.
  - 17873: the v5 script, n2.
  - 17874: the v5 script, n0 rerun (run-to-run nondeterminism).
- Route arms 17866 / 17867 cancelled until the variance is known.

### Variance controls: hypothesis (i) confirmed (details in INVENTORY "Noise floor")
| | Final |
|---|---|
| v5 rerun n0 (17874) | 6927.0, bitwise identical |
| v5 n2 (17873) | 6094 |
| v9 defaults n0 (17872) | 5882 |
| v5-config mean (5 runs) | ~6190, sd ~530 |

- Ratio check (17875, benchmarks/mw_research/simplify/ratio_check.py): max |ratio - 1| = 6.9e-6 and median 2.9e-6
  over 30 compiled iterations at the standard config. (ii) is ruled out: the v7+ scripts differ only at fp-rounding
  level.

## mw_min_v10: v9 pointwise with its own lr (--pointwise-learning-rate 1e-3); tests 17879; n0/n1/n2
PREDICTION, written before running; judged at 3 streams against the v5-config distribution (mean ~6190, sd ~530):
- The route grows to a real share (>= 15% of the norm by 2M).
- If a shared nonlinear per-weight map improves update quality per KL, the 3-stream mean is >= ~6900. That is
  about +700, which at sd 530 over n=3 vs n=5 is ~1.8 SE: suggestive, not conclusive.
- If the share grows but the mean stays inside 5700-6700, the per-index linear gains were not the bottleneck.

### Where v9-defaults and v5 n0 diverge (logged scalars, step by step)
- Both runs log the same tags.
- First difference: meta/memory_rms at the FIRST logged iteration (step 32384), 0.24439129 vs 0.24439128, a
  relative 6e-8.
- By the second iteration every write scalar differs at the ~1e-7 level.
- Episode returns differ in the 7th digit at step 49008.
- So the init and the noise/env RNG streams are identical; an RNG-consumption difference would make the first
  values differ at O(1).
- The cause is an fp-rounding-level code difference amplified by chaotic dynamics. The present candidate is v7's
  M=1 importance ratio, measured in the compiled run at |ratio - 1| <= 6.9e-6, since the grad-mode and no-grad
  compiled actor graphs round differently. It multiplies the advantages, so g shifts at ~1e-6.
- That attribution is not isolated bitwise.
- It is unbiased, so no fix and no reruns are needed. The 6927 vs 5882 gap is pure trajectory-chaos variance from a
  ~1e-7 perturbation.
- The seed-level spread is therefore real: v5 streams 6927 / 6499 / 6094 (range 830), plus 5882 as an independent
  draw.
