# SepClip covariance-targeted entropy control v2

Status: no evidence of improvement over the SepClip control. Outcomes are dominated by
whether a run escapes a mid-training plateau, which single seeds cannot resolve.

Source `cleanrl/ppo_continuous_action_sepclip_covreg_v2.py`. HalfCheetah-v4, 8M steps.
Changes from v1:
- **Old statistics from the loss graph.** The rollout's old per-factor log-probs and values come
  from a pre-pass through the same compiled loss graph, so log r is bitwise 0 at the start of
  epoch 1. Verified with a contiguous pre-pass followed by a shuffled-gather training call. This
  removes v1's rounding-driven |log r| kink noise.
- **`cov_target=concentration`.** Each Beta factor is split into m = a/(a+b) and k = a+b, and
  only the k-path gradient is restricted. Values use the exact factor log-prob and the gradient
  goes straight through.
- **End-of-run evaluation.** Two episodes per env, with in-flight episodes discarded, using
  Beta-mean actions and then sampled actions.

## Results (last-20 training return; eval = mean over 32 episodes)

| Arm | Seed | Jobs | Last-20 | Eval, mean action | Eval, sampled | Entropy at end |
|---|---|---|---|---|---|---|
| old control code | 1 / 2 / 3 | ref | 8923 / 8481 / 8028 | — | — | -4.39 / -3.79 / -4.38 |
| v2 control (none) | 1 / 2 / 3 | 20252, 20267, 20270 | 5535* / 7282 / 5167 | — / 8515 / 5706 | — / 7668 / 5178 | -3.51 / -4.26 / -3.66 |
| v2 Clip-Cov batch r=0.02 | 1 / 2 / 3 | 20253, 20268, 20271 | 8459 / 8761 / 5174 | 9574 / 9827 / 5647 | 8516 / 8752 / 5187 | -2.74 / -2.52 / -2.72 |
| v2 KL-Cov state_dim k=0.02, concentration | 1 / 2 / 3 | 20256, 20269, 20272 | 8205 / 8665 / 7248 | 9325 / 9682 / 8338 | 8304 / 8405 / 7194 | -3.82 / -3.35 / -4.22 |
| v2 KL-Cov batch k=0.02 (rounding-fixed) | 1 | 20254 | 8095 | 9280 | 7967 | -2.73 |
| v2 KL-Cov state_dim k=0.02, full (rounding-fixed) | 1 | 20255 | 4431* | — | — | -0.62 at 6M |
| v2 KL-Cov state_dim k=0.1, concentration | 1 | 20257 | 7556 | 8384 | 7538 | -4.68 |

\* cancelled by autocull at about 6.2M.

## Reading

- **The plateau dominates the outcome.** Nearly every run reaches a ~4.5-5k plateau at
  2-4M. The final score depends on whether and when it escapes before the learning-rate anneal
  freezes it. The old control's seed 3 sat at 4929 at 4M and escaped to 7048 by 6M. Escapes by
  8M: old control 4/4, v2 control 1/3 (partially), Clip-Cov 2/3, KL-Cov concentration 2/3. The
  only differences in v2's `none` path are rounding-level, and the old-vs-v2 control split has
  p ~ 0.14 (Fisher exact). So chance is the likelier explanation; a v2 bug is not excluded.
- **Mean actions beat sampled actions** by about 1000 in every escaped run (Clip-Cov
  9574/9827 vs 8516/8752). Action noise costs about 10% of the score. Clip-Cov's extra entropy
  (1.6 nats) does not visibly lower its sampled return relative to its mean-action return,
  compared with the other arms.
- **Restricting only the concentration path barely preserves entropy,** yet restricting the
  full path keeps it near zero. In this Beta policy, entropy falls largely through the mean
  path. A plausible mechanism is that the variance m(1-m)/(k+1) shrinks as means move toward the
  action bounds. Unverified, because a and b are not logged.
- **Restricting the full state_dim path is harmful even after the rounding fix** (4431), while
  the concentration-only version is not (8205 / 8665 / 7248). This supports the view that the
  damage comes from starving the mean signal.
- Pooled over all seeds, the arms rank concentration-only 8039 > Clip-Cov 7703 > control
  7236 (old + v2). All of this is within plateau noise.

## Implication

The lever that matters on this control is escaping the mid-training plateau, not entropy
level. Comparing exploration methods here needs an escape-rate metric over several seeds, or
a method that removes the plateau, rather than single-seed final returns.
