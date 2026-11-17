# Why the meta-writer sharpens faster than PG (analyst-entropy)

HalfCheetah-v4, seed 1, noise stream 0. Entropy in PPO `losses/entropy` units (= explore tree `entropy/level` + 4.16).
Jobs: 17754 (probe tests), 17755 (PPO probe), 17756 (writer probe), 17789 (EMA rule), 17823 / 17846 (harm arms).
Code and data: this directory (`mw_min_entropy_probe.py`, `ppo_entropy_probe.py`, `test_probe.py`, `analyze.py`,
`tags_at.py`, `data/*.npz`). Both probes are bitwise-identical in return to their unprobed runs.

## Answer
- Premise correction: sepclip PPO does not hold entropy; it falls 3.4 -> -4.4 nats over 8M. What PPO does is follow its
  own gradient's entropy signal: per update it lowers entropy ~1.2x a same-KL gradient step (2.8x before 1M). The writer
  lowers it 11-14x more than its gradient step from 1M on, and raises it on 0-2.5% of writes vs the gradient's 25-45%.
  At matched steps the writer tracks PPO to ~2M, then is 1.3-1.8 nats lower at 4M and ~3.4 lower at 8M.
- Mechanism: a long-memory integrator of the policy gradient. A fixed EMA-0.99-of-g rule, no meta-learning (17789),
  reproduces the writer's entropy (1.41 / -1.4 / -3.48 / -4.3 vs 1.56 / -1.57 / -3.85 / -4.57 at 0.5/1.5/2.5/3M), 0% of
  writes raising entropy. Averaging N writes keeps the persistent sharpening (~N) and cancels noise (~sqrt N); at a
  fixed KL the write sharpens ~sqrt(N) ~ 10x the current gradient (measured 11-14x). Widening episodes last ~1 write.
  The gradient's sharpening drive fades as the policy sharpens (cos(g,h) -0.28 -> ~0 by 4M; after 6M it raises
  entropy), so the integrated direction goes stale. One-write meta-credit is the next gradient through the write's
  Jacobian (meta-credit along h -0.03 to -0.07): Adam accumulates it into W, adding nothing that removes the drift.
  PPO's memory is ~one update (update-to-update cosine ~0.44), plus annealed lr halving late KL.
- Harm: no evidence. Entropy-matched writes (shift along h to the same-KL gradient step's entropy change; diagnostic,
  not a fix) give PPO-like entropy (-4.47 @8M) but return 5207 vs 5321 / 5745 unmodified (17846, P=1 x 8M); through
  3.5M (17823, 4 agents) 3658 vs 3962. Sharper writers score better in lead-simplify's arms. The gap to PPO is mean-update
  quality per unit KL, not entropy.

## dH / sqrt(KL) (scale-free; for a fixed direction dH ~ sqrt(KL))
| Window | PPO update | PPO same-KL grad step | Writer | Writer same-KL grad step | EMA 0.99 | Sum of g |
|---|---|---|---|---|---|---|
| 0-1M | -0.29 | -0.11 | -0.43 | -0.14 | -0.59 | -0.61 |
| 1-2M | -0.23 | -0.19 | -0.48 | -0.04 | -0.45 | -0.52 |
| 2-3.5M | -0.15 | -0.12 | -0.29 | -0.02 | -0.24 | -0.34 |

Entropy at matched steps: PPO -0.1..-1.1 / -1.6..-2.7 / -3.3..-3.9 / -4.2..-4.4 at 1/2/4/8M; mw_min P=1 -0.5 / -2.3 /
-5.1 / -7.7.

## Hypotheses
- H4 asymmetric random walk: REFUTED (high). Curvature half-terms total -0.025 nats of an -8.16 lifetime loss.
- H2 fixed-KL normalization: amplifier, not cause (high). write=g at the same budget: concentration 4.1 -> 6.7 by 2.9M
  vs 20.7 for the writer. The budget matters once the direction is biased.
- H1 one-step credit selects persistent components: selection holds, mean-reversion refuted (medium). Entropy-component
  sign agreement between consecutive writes ~0.75 early, 0-0.2 late, never clearly negative. Log-gain lag-1 cosine
  0.2-0.64 vs 0.05-0.2 for all g (partly a dimension effect); log-gain gate grows to 0.58 (gate sd 0.09). Entropy loss
  through rising log-gain: 41% at 0.5M -> 95% by 3M (PPO 23% -> 79%).
- H3 open-loop drift: half (medium). W.m ~50% of squared norm, cosine 0.90-0.96 to its previous value, 57% of entropy
  loss (gate 43%). It is one integrator: the delta head's meta-gradient ~ next gradient x memory key.
- H5 PPO: follows its gradient with ~1 update of memory; annealed lr helps the plateau (medium).

## Implications for learned exploration
With one-write credit, exploration's value enters only through the next rollout's score-function term; payoff to later
writes is invisible, so a learned writer reproduces the gradient's entropy drive with lag and overshoot and never learns
exploration that pays later. Offering a temperature control (explore v4/v5) is not enough: the writer does not use it.

## Ranked fixes
1. Longer credit horizon: grade a write by improvement over several later rollouts (only route to learned exploration).
2. Learned, credited forgetting of the drift (decay gate on W / memory), trained under 1 (late OOS cosine ~0).
3. Separate exploration output with its own size and credit under 1, not sharing the jointly normalized direction.
4. Signal-scaled step size (true cap, mw_trust_v7) instead of always spending the full 0.01.
An entropy bonus or hand-set projection treats a symptom that does not limit return.

Caveats: noise stream 0 only; 4 agents share one rule in the 4-agent arms; return differences are within the
stream-to-stream spread. Pending: mw_explore_v10_min (17825/17826), whether the v5 Adam-feature writer follows the same
integrator trajectory.

## Addendum: best writer (mw_min_v5 --adam-features as mw_explore_v10_min, P=1 x 8M, jobs 17825/17826)
Returns 6927 (n0) / 6499 (n1), bitwise v5's finals. Per 2M quarter, entropy change per nat of write KL:
| | n0 | n1 |
|---|---|---|
| Write | -5.0 / -2.65 / -1.75 / -1.56 | -5.8 / -2.2 / -1.2 / -1.1 |
| Same-KL PG step | -0.93 / -0.19 / +0.03 / -0.18 | -1.03 / -0.23 / -0.02 / -0.19 |
| Writes raising entropy | 0 throughout | 0-18% |
| Writes where PG would raise it | 15-51% | 27-53% |
| Concentration at quarter ends | 8 / 24 / 39 / 50 | 9 / 25 / 33 / 41 |
The integrator mechanism holds for the best writer on both streams; the sharpest writer is also the best scorer.
Horizon note (lead-horizon): K-write recompute (K4, K8) leaves this trajectory unchanged and lowers return on one seed,
because it holds later rollouts' data fixed; credit for exploration needs the E-MAML/DiCE score-function term.
