# Pre-registered predictions, dev round 1 (written before job ran)

Control (unedited, 128 matched episodes, diagnose job 16561): sample 8287 ± 71,
mean 9284 ± 15, mode 9409 ± 22. One sampled episode collapsed to -100.

Mechanism: logits z are mostly large positive, so softplus(cz) + 1 - 1 ≈ c (a - 1).
`zscale:c` (actor.readout_gain *= c, 12 scalars) therefore keeps the Beta mode
fixed and shrinks the spread; as c grows, samples converge on the original mode.

| Arm | sample | mean | mode |
|---|---|---|---|
| zscale:1.5 | up, ~+400..700 | up slightly (mean moves toward mode) | ~0 (mode invariant) |
| zscale:2 | up, ~+600..900 | up, approaching mode return | ~0 |
| zscale:3 | up, near mode return ~9.3-9.4k | ~mode return | ~0 |
| zscale:0.75 | down (more noise) | down | ~0 |
| zscale:2:<joint> | each positive; sum of six ≳ all-joint gain if noise harms additively | small | ~0 |
| dgain:1.25 / 1.5 | up (less noise + outward) | up (outward toward mode) | unknown sign: tests "more bang-bang helps" |
| sgain:2 | down (means pulled inward, std barely changes) | down | down |
| random_head:11.7:{1,2} | down or ~0, never a large gain | down / ~0 | down / ~0 |

Falsifiers: zscale changing mode return by more than ~2 SEM of paired diff;
random_head matching zscale's gain; sample return not monotone in c.

# Dev round 2 predictions (after dev1, before dev2 ran)

- zscale:5, zscale:8: sample keeps rising but saturates near its own mode return
  (dev1 zscale mode returns 9.27-9.34k); sample-minus-mode gap shrinks toward 0.
- random_head:3:{1,2} (mean-action shift matched to zscale:2, ~0.06 rms, std unchanged):
  sample within about ±300 of control, far below zscale:2's +656.
- gain_jitter:0.2:{1,2} (same 12 scalars, mean shift matched) and gain_jitter:0.693:1
  (same |log| as zscale:2): no large gain; 0.693 clearly harmful.

# Dev round 3 predictions (mode-preserving concentration, before running)

Hypothesis H-sat: zscale's extra catastrophic episodes and its mode-play loss come from
pushing pinned (softplus-floor) parameters further down, i.e. over-saturating the mode.
- mpc:c open loop: mode shift << zscale:c's at equal std reduction.
- mode play: mpc within noise of control (zscale:2/3 were -71/-133).
- sample play: mpc:c >= zscale:c at the same c, with fewer fails (<5000) than zscale.
Falsifier: mpc with matched std reduction showing as many fails as zscale -> the
failures come from low noise itself (noise as a stabilizer), not mode over-saturation.
