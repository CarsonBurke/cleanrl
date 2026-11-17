# Energy mirror v5 results

HalfCheetah-v4, seed 1. Jobs 20112-20114 (limit 6). Control: 2457 @1M, 4626 @2M,
6773 @4M, 8923 final.

| Arm | @1M | @2M | Outcome | adv R2 prefit / fitted | cond. entropy (end) |
|---|---|---|---|---|---|
| v5 (K=2, in-sample targets) | 1534 | 2512 | autoculled at 4M: 3811 (0.63x ref) | 0.005-0.05 / 0.02-0.08 | -7.9 |
| K=4 | 1997 | 627 | cancelled at ~2.6M (unstable) | ~0.01 / ~0.03 | -6.5 |
| prefit targets | 524 | 2174 | cancelled at ~2.8M | - | -3.8 |

Reading:
- Exact per-cell targets fix v4's failure modes: no collapse, no coupling blow-up, and
  steady learning. But learning is slow. The advantage critic explains only 2-8% of the
  GAE variance in-sample and transfers poorly to the next batch, so most of each fixed-KL
  step is noise.
- Noise-driven exponential tilts still lower entropy (as predicted in review): v5 ends at
  -7.9 against the control's -4.1. It narrows faster than it learns.
- Distillation reaches only ~30% of each target (residual KL 0.014 of 0.02).
- v6 cross-fits two advantage heads on disjoint env halves and shrinks each step by their
  field correlation, so a noisy fit takes a proportionally smaller step.
