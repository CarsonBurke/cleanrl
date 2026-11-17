# SepClip covariance-targeted entropy control v1 (Clip-Cov / KL-Cov)

Status: rejected for this control. The SepClip control stays the default.

**Correction (see `benchmarks/sepclip_covreg_v2/results.md`):** two flaws limit what these
runs show.
1. Every KL-Cov arm here, including the abs_adv ablation, was confounded. The old log-probs
   came from a different compiled graph than the loss. As a result, 34% of factors started each
   update with a rounding-sized log-ratio (up to 1.7e-6), and the |log r| subgradient turned that
   into a full-size, random-sign beta*|A| push throughout the first epoch.
2. On this control, single-seed final returns depend mainly on whether a run escapes a
   ~4.5-5k plateau between 2M and 6M. That swings outcomes by ~3k.
The "throttles advantage outliers" reading and every KL-Cov comparison below are therefore not
established. The Clip-Cov null result stands, and the v2 seeds reproduce it.

Paper: Cui et al. 2025, "The Entropy Mechanism of Reinforcement Learning for Reasoning
Language Models", arXiv 2505.22617. Source `cleanrl/ppo_continuous_action_sepclip_covreg_v1.py`,
derived from `cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py`. Defaults match the
reference control run (`--no-norm-adv --no-clip-vloss --clip-coef-upper 0.2`).
HalfCheetah-v4, 8M steps, seed 1.

## Port

The paper's argument: under natural PG, dH(s) ~= -eta * Cov_a(log pi(a|s), A(s,a)), so a few
high-covariance samples drive entropy collapse. It restricts only those samples.

- KL-Cov: the top-k samples by covariance get `beta * |A_i| * |log r|` added to the surrogate.
  The paper uses beta=1 on unit-scale GRPO advantages. Here the penalty is scaled by the same
  |A| that enters the surrogate. At beta=1, selected A<0 elements are pinned stably at r=1,
  while A>0 elements still drift outward with slope A(1 - r).
- Clip-Cov: a random r*N subset of a covariance band is detached. The band is the top 0.5% to 5%
  by rank. The paper's absolute thresholds do not transfer.
- `cov_mode=batch`: the paper's (lp - mean lp)(A - mean A) on the joint log-prob.
- `cov_mode=state_dim`: per Beta factor, centred within its own state by its analytic entropy:
  (log pi_d + H_d)(A - mean A). This is the Theorem-2 covariance itself, without a between-state
  term.
- `cov_mode=abs_adv`: ablation that selects samples by |A| alone.

Before the runs, a reviewer caught a mismatch: the penalty was scaled by |A - mean A| while the
surrogate used raw A. That was fixed, and every run used the fixed code. Codex was unavailable
because its usage limit had been hit, so the red team was done by an independent Claude agent.

## Results (last-20-episode return)

| Job | Arm | 1M | 2M | 4M | 6M | 8M final | Entropy @6M |
|---|---|---|---|---|---|---|---|
| ref 16257 | control (seed 1) | 2457 | 4626 | 6773 | 8309 | **8923** | -4.19 |
| — | control seeds 2 / 3 | | | | | 8481 / 8028 | |
| 20142 | Clip-Cov batch, r=0.02 | 2747 | 4747 | 6763 | 7605 | 8417 | -2.56 |
| 20149 | KL-Cov abs_adv k=0.02 (ablation) | 1725 | 3657 | 5000 | 5834 | 6122 | |
| 20138 | KL-Cov batch k=0.02 | 2207 | 3718 | 4920 | 5378 | 5739 | -2.79 |
| 20139 | KL-Cov state_dim k=0.02 | 1681 | 3277 | 4215 | 5080 | 5366 | -0.67 |
| 20137 | KL-Cov paper (batch, k=0.002, no PPO clip) | 1945 | 2159 | 4182 | 5167 | 5291 | -3.08 |
| 20150 | no cov, no PPO clip (ablation) | 1103 | 2535 | 3912 | 4403 | 4768 | |
| 20140 | KL-Cov state_dim k=0.1 | 155 | 446 | 789 | 1065 | 1188 | 3.68 |
| 20141 | KL-Cov state_dim k=0.1, no PPO clip | 95 | 213 | 498 | 773 | 872 | 3.77 |

## Reading

- **Entropy level does not limit this control at 8M.** Clip-Cov finished 1.6 nats above the
  control's entropy, with a return inside the control's seed spread (8028 to 8923). It neither
  helped nor hurt.
- **KL-Cov hurts because it throttles advantage outliers, not because it preserves entropy.** At
  6M, KL-Cov batch has entropy similar to Clip-Cov (-2.79 vs -2.56) but about 2.7k lower return.
  Its approx_kl and clipfrac are lower too (0.008 vs 0.013 and 0.06 vs 0.12). The top 2% of
  covariance holds 30-40% of the positive covariance mass. With unnormalised GAE advantages, the
  covariance ranking is dominated by |A|. Selecting the top 2% by |A| alone (6122) reproduces the
  damage (5739), so the log-prob term adds nothing to the selection here. Both are single seeds,
  and that gap is inside seed noise. The paper's selection works on log-prob extremity because
  GRPO |A| is roughly constant within a group, and that premise does not hold here.
- **More selection makes it an entropy pump.** At k=0.1, 70% of the positive covariance is
  blocked. Negative-covariance updates go unopposed, entropy climbs to near uniform (3.8 of a
  4.16 maximum), and learning stops.
- **The paper-faithful arm mostly tests removing the clip.** With one full batch reused for 10
  epochs, the unclipped surrogate overshoots: approx_kl is 0.1-0.3, against 0.03 for the
  control. Removing the clip alone gives 4768, and KL-Cov at k=0.002 recovers about 500 of that
  (5291), which is within seed noise. The paper drops the clip in a regime with about one
  optimiser pass per sample and a tiny learning rate.
- The Theorem-2 covariance tracks entropy change early (r = -0.3 to -0.6 over 0-1M after
  detrending), but not after about 4M. That is where the hypothesis said to intervene. The
  late-step signal is small and noisy, so this is weak evidence either way.

## Not pursued

A sign(A)-based selection would match the paper's regime more closely. It could remove KL-Cov's
damage. Its upside is still bounded by the Clip-Cov result, which kept entropy high without any
gain. Clip-Cov in state_dim mode at the paper's fraction (2e-4 to 2e-3) is cheap and likely
harmless, but nothing here shows it would help.
