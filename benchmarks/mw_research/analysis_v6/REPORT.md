# Post-mortem: mw_writer_v6_gradgae_n0 agent a2 collapse (analyst-v6)

Verdict: a2 died in ONE write at 1.44M from a numerical failure of the per-write trust-region solve, not from
sharpening. The run's end at 2.59M is a NaN crash caused by that agent's broken state. Confirmed by bitwise
reproduction (job 17685; determinism check 17674).

## Timeline (job 17629; return/1000 steps a0/a1/a2/a3)
- 1.0M: 1769 / 2259 / 2590 / 1418. To 1.425M a2 best (3396); population concentration 3.7 -> 8.9, a2 own 10 (max 46).
- Write at 1.4418M: a2 proposed KL 2.35e8; s1 = sqrt(0.01/2.35e8) = 6.5e-6 lands at true KL ~1e-7; fp32 Beta KL
  returned -2.3e-8 (noise); correction sqrt(0.01/clamp(noise)) -> scale 0.653 (should be ~0.003); written KL 4.2e5,
  log-gain step +11.2, concentration 10 -> 7.9e4. a2 then -340 to -600 for the rest of the run.
- 1.6876M / 1.7039M: negative landed KL clamped the scale to 1 -> writes of 2.6e5 / 4.1e6 nats; 42 writes > 2x budget
  for a2, none for a0/a1.
- 2.59M: a2 proposed KL 6e31 -> NaN -> finiteness check killed the population (a0/a1/a3 at 3420 / 3603 / 3133).
- Victim's critic EV 0.5-0.98 before the event; after, its recompute error 60-1e14 nats -> rejected (no drag on rule).

## Mechanism
- fp64: KL/s^2 constant (2e3-2e4) for s in [1e-7, 1e-2]; KL(s=1) = 1e8-1e10 from log-gain proposal entries O(2-16).
- fp32 closed-form Beta KL averaged over 16k states has +-2e-7 absolute noise even at healthy concentration.
- The elementwise gradient route amplifies log-gain proposals (rms 5.8-6.6 vs 1.6-3.4 from the head route); proposal KL
  grows ~1 (iteration 10) -> 1e7-1e13 (iterations 80-200), so the risk grows over the lifetime.
- Dead agent: saturated (45-67% of actions within 0.005 of a bound, dims 1/3/4), forward velocity ~0, not flipped.
- Instrumented re-run (diverged at iteration 7) reproduced the same failure 4 times (concentration 14-27 beforehand,
  landed KL in noise); a 253-nat overshoot wrecked a1 (4700 -> 269) with concentration only 27 -> 39: the damage is the
  oversized write. Healthy agents there ~4500 at 4M (baseline ~2645).

## Fixes (ranked)
1. Robust solve: curvature probe at a scale in the quadratic range above the noise floor (e.g. previous write's scale /
   bisect in log s), clamp the correction factor <= ~4x, KL in fp64 (actor is tiny). Any one prevents all events seen.
2. Isolate a nonfinite agent (freeze/reset) instead of raising for the whole population.
3. v7 --logit-bound 40 helps indirectly (bounds full-step KL to ~1e2-1e3); pair with 1.
4. v7 --gradient-gains arm only mitigates (removes the largest log-gain component); targets a mechanism that was absent.
Run first: v6 + fixes 1 and 2.

Files: v6_probe.py, v6_probe_min.py, probe_out/, events.py, curve.py, analyze_probe.py, compare.py, fine.py, timeline.py,
dump.py; runs/*mwprobe_v6_gradgae_n0*, runs/*mwprobe_v6_min*.
