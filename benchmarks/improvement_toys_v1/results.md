# Improvement objective: toy verification

Setting: the only score is the policy committed to after N practice rollouts. Practice is valued only by what it adds to that.
Improvement potential Phi_k = the learner's believed value of the policy it would commit to after k rollouts. One-step
improvements Phi_{k+1} - Phi_k telescope to Phi_N - Phi_0 (potential-based shaping of the final objective).

## Toy 1, final-game bandit (`bandit_final.py`, job 28161; K=10, noise 3, 20k bandits per budget)

Simple regret of the committed arm:

| policy | N=30 | 100 | 300 | 1000 |
|---|---|---|---|---|
| uniform | 0.770 | 0.420 | 0.192 | 0.065 |
| greedy (exploit in practice) | 0.711 | 0.528 | 0.478 | 0.453 |
| Thompson (cumulative objective) | 0.685 | 0.299 | 0.105 | 0.031 |
| top-two Thompson (final objective) | 0.685 | 0.297 | 0.100 | 0.025 |
| knowledge gradient = expected one-step improvement | **0.577** | **0.262** | 0.124 | 0.076 |
| REINFORCE on reward | 0.703 | 0.394 | 0.220 | 0.130 |
| REINFORCE on realized improvement, calibrated Phi | 0.776 | 0.424 | 0.189 | 0.064 |
| REINFORCE on realized improvement, point-estimate Phi | 0.760 | 0.429 | 0.203 | 0.072 |

- Calibration decides whether the telescoping is real. With Bayesian beliefs E[Phi_N] equals the true value of the committed arm
  within 0.01 for every policy. Point-estimate beliefs (sample means) report Phi_N = 3.08 against a true 0.77 at N=30: the
  winner's curse. An improvement objective on uncalibrated beliefs rewards self-deception.
- Realized improvements are too noisy to learn a practice policy from in one lifetime: both REINFORCE arms end up at uniform.
- Expected improvement has no outcome noise, but greedy one-step maximization is myopic. At N=1000 it is worse than uniform.

## Toy 2, learner-time value (`bandit_learner_value.py`, job 28165)

Q(b, i) predicts improvement-to-go E[Phi_N - Phi_k | belief, pull i], trained only on imagined lifetimes drawn from the
agent's own belief dynamics (DeepSets over arms, remaining budget as input). No evaluation bandit is seen in training.

| N | learner-time value | knowledge gradient | top-two Thompson | uniform |
|---|---|---|---|---|
| 30 | 0.597 | 0.582 | 0.679 | 0.778 |
| 100 | 0.265 | 0.257 | 0.298 | 0.427 |
| 300 | 0.097 | 0.123 | 0.099 | 0.190 |
| 1000 | 0.028 | 0.074 | 0.026 | 0.066 |

Bootstrapping in learner time removes the myopia: it is within noise of the best policy at every budget.

## Toy 3, DeepSea with noisy reward (`deepsea_final.py`, job 28176; noise 1, 512 MDPs)

Fraction of MDPs whose committed policy collects the treasure:

| agent | L=8 @200 | L=8 @1000 | L=16 @500 | L=16 @1000 | L=16 ever found by 1000 |
|---|---|---|---|---|---|
| Q-learning, epsilon 0.1 (sampled TD) | 0.02 | 0.15 | 0.00 | 0.00 | 0.004 |
| PSRL (calibrated beliefs, expected backups) | 0.39 | 0.98 | 0.07 | 0.31 | 0.99 |
| top-two PSRL | 0.37 | 0.96 | 0.10 | 0.27 | 0.99 |
| expected one-step improvement over episodes | 0.43 | 0.92 | 0.09 | 0.25 | 0.96 |

- The exponential gap is between sampled TD with dithering and calibrated beliefs with expected backups. That is the
  "astronomical" lever: the treasure is found in 99% of the L=16 MDPs against 0.4%.
- Switching practice to the final objective adds little on top. One-step improvement over episodes helps early (L=8 @200)
  and is myopic later, as in toy 1. A learner-time value was not tried here.
- Found but not committed (0.99 against 0.31 at L=16): confirming a noisy reward of 1 and ruling out the alternatives costs
  more episodes than finding it.

## Toy 4, neural beliefs (`deepsea_neural.py`, job 28186; 16-member MLP ensemble with randomized priors, 256 MDPs)

| agent | L=8 @50 | L=8 @200 | L=8 @1000 | L=16 @200 | L=16 @1000 |
|---|---|---|---|---|---|
| neural PSRL, solved | 0.54 | 0.83 | 0.99 | 0.55 | 0.81 |
| neural PSRL, believed / true value of commitment | 0.90 / 0.53 | 0.89 / 0.82 | 0.94 / 0.98 | 0.92 / 0.54 | 1.05 / 0.80 |
| greedy on ensemble mean, solved | 0.38 | 0.42 | 0.45 | 0.34 | 0.39 |

The coordinate features (row, col, moves_right) make the treasure partly predictable: the greedy arm reaches it in 37% of
L=16 MDPs, far beyond chance (2^-16), so this is not a like-for-like comparison with the tabular agents. Directed practice
still doubles the solve rate over greedy.

## Calibration diagnostic (`calibration_diag.py`, job 28193; L=8)

Believed / true value of the committed policy: conjugate 2.04 / 0.03 at episode 25, 0.95 / 0.34 at 200; neural 0.95 / 0.43
and 0.89 / 0.82. The conjugate error is positive on every row of the committed path and grows toward the less-visited rows:
the N(0,1) prior claims cell rewards vary with sd 1 while they are ~0, so planning strings lucky cells together. The neural
error sits next to the treasure (row 6 over by +0.24..+0.34, the treasure cell under by -0.28..-0.56): smoothing spillover.

## Toy 5, prior learned within the lifetime (`deepsea_learned_prior.py`, job 28213; L=12, 512 MDPs)

| prior | practice | solved @600 | ever found @600 | believed / true @600 | learned prior |
|---|---|---|---|---|---|
| fixed N(0,1) | PSRL | 0.42 | 0.99 | 0.98 / 0.42 | — |
| fixed N(0,1) | improvement | 0.41 | 0.98 | 0.86 / 0.40 | — |
| empirical-Bayes Gaussian | PSRL | 0.01 | 0.57 | 0.24 / 0.005 | sd 0.07 |
| empirical-Bayes Gaussian | improvement | 0.01 | 0.22 | 0.20 / 0.007 | sd 0.07 |
| empirical-Bayes spike-and-slab | PSRL | 0.04 | 0.75 | 0.33 / 0.035 | w 0.004, sd 0.08 / 0.27 |
| empirical-Bayes spike-and-slab | improvement | 0.04 | 0.42 | 0.24 / 0.036 | w 0.004, sd 0.08 / 0.29 |

- Learning the prior from one's own lifetime killed exploration and did not fix calibration. The agent learns "nothing here
  is ever big" before it has seen the one thing that is: the evidence about how large surprises can be is the rare surprise
  itself. The spike-and-slab fit its slab to noise (sd 0.27-0.29) rather than to the treasure (1.0), and its spike stays
  at 0.08 instead of ~0, so lucky cells still inflate the believed value.
- The improvement objective did not seek noisy cells under a miscalibrated prior, contrary to my prediction; it explored
  less than PSRL in every prior (fewer cells visited, fewer finds).
- Consequence: one belief cannot serve both roles. Practice needs a broad prior (it is what finds the treasure), while the
  commitment and its self-assessment need calibration. They have to be separated.

## Toy 6, separate commit prior, and the oracle prior (`deepsea_learned_prior.py`, jobs 28221, 28230; L=12)

Practice with the broad N(0,1) prior and a learned prior used only for the commitment: solved @600 0.27-0.43, no better than
toy 5's 0.37-0.43. The moment-based empirical Bayes was itself biased (spike sd 0.25 against a true ~0) because cells that
draw badly stop being visited; likelihood EM (`eb_slab_em`) fixes the estimator but still learns "big" = 0.05, so it kills
exploration the same way (solved 0.006-0.008).

Oracle prior (`oracle_slab`: weight 1/(2L^2) on N(0,1), else N(0, 0.01^2)):

| practice | solved @200 | solved @600 | ever found @600 | believed / true @600 |
|---|---|---|---|---|
| PSRL | 0.07 | 0.28 | 0.90 | 0.231 / 0.270 |
| expected one-step improvement | 0.18 | 0.44 | 0.92 | 0.443 / 0.434 |

- With the right prior the self-assessment is calibrated (0.443 / 0.434), and the final-performance objective beats
  posterior sampling by 1.6x (0.44 against 0.28). Under every misspecified prior it did not; calibration is what lets it work.
- 0.44 is still far from 1. Under the agent's prior any of the 288 cells could hold a treasure, so it has to search and then
  confirm a reward of 1 under noise sd 1 against prior odds of 1/288. How much of the gap is the one-step, 8-candidate
  approximation rather than information is being checked with 32 candidates and 32 imagined outcomes.

Approximation width with the oracle prior (jobs 28234, 28237; 256 MDPs): 32 candidates x 32 imagined outcomes reaches solved
0.355 / 0.605 at 200 / 600 (found 1.00 by 400); adding a 1/4/16-episode lookahead reaches 0.344 / 0.797. The remaining gap at
the oracle prior is confirmation myopia, not information.

Scope note: toys 1-6 test Bayes-optimal experiment design with explicit beliefs, planning and imagined outcomes. That is one
implementation of the improvement objective, not the objective itself; their machinery-specific conclusions (prior learning,
candidate width, lookahead) should not be read as requirements of the idea.

## Toy 7, shared-trunk self-predicted W on DeepSea (`deepsea_shared_W.py`, jobs 28569, 28570; 512 lifetimes, noise 1)

One MLP trunk on (row, col) one-hots, heads Q (expected SARSA for pi), pi (mirror descent on Q), mu (practice), R (W = Vhat(start) + R,
learner-time TD, own-time weights; credit c_k = W_{k+1} - W_k by REINFORCE per episode). Solved = exact J of commit > 0.5.

| arm | L=10 solved @1000 | L=10 found | L=10 Vhat bias @end | L=20 solved / found @2000 | L=20 Vhat bias |
|---|---|---|---|---|---|
| on_policy | 0.018 | 0.057 | +0.13 | 0 / 0 | +0.23 |
| dithering (eps 0.1) | 0.057 | 0.195 | +0.24 | 0 / 0.006 | +0.42 |
| null_credit (N(0,1) credit) | 0.004 | 0.082 | +2.35 | 0 / 0 | +3.69 |
| dJ_only | 0.008 | 0.070 | +2.53 | 0 / 0 | +6.79 |
| dW_shared | 0.002 | 0.094 | +2.37 | 0 / 0 | +3.71 |
| dW_detached | 0.006 | 0.088 | +2.14 | 0 / 0 | +3.28 |
| dW_private | 0.010 | 0.078 | +2.24 | 0 / 0 | +3.39 |
| psrl (reference) | 0.840 | 1.000 | +0.06 | 0.250 / 0.996 | +0.82 |

- Every credit arm is indistinguishable from the null-credit control on solve rate, finds, persistence and entropy. The "persistence"
  (run lengths 100-380 episodes) is entropy collapse of mu from REINFORCE drift (null shows it too), not hypothesis testing;
  regression-then-gain events are 0-4% everywhere, null included. With mu-lr 1e-4 (job 28570) the collapse slows and finds rise
  to 0.30-0.35 at L=10, but all arms still match null and solve <= 1.4%.
- The commit critic is ungrounded once practice leaves the commit path (95-100% of episodes off-commit): pi improves toward actions
  practice never takes, Q extrapolates there, expected backups propagate it, and Vhat(start) is over by +2 to +7 against a
  maximum true value of 0.99. dJhat then measures critic drift, not improvement.
- R adds bias rather than removing it: W bias vs final J is +3.0 to +6.5 (Vhat alone +1.8 to +2.9) with correlation ~0. Shared,
  detached and private R are indistinguishable. A self-predicted W can only telescope the critic's own drift; nothing in it
  touches a real outcome on the commit's path.

Single-policy dW (job 28592, `results/deepsea_shared_W_single.json`): no practice head; pi / temp acts and is the commit. dJ enters as
the on_policy critic-advantage update, dR_k = R_{k+1} - R_k as an episode-level REINFORCE term on pi (r-coef 1).

| arm | L=10 solved / found | L=10 Vhat bias | L=10 W bias / corr @250, @500 | L=20 solved / found | L=20 W bias / corr @500, @1000 | persist Q1 -> Q4 (L=10) | entropy Q1 -> Q4 | regress-then-gain L=10 |
|---|---|---|---|---|---|---|---|---|
| on_policy | 0.018 / 0.057 | +0.13 | +0.34 / 0.11, +0.21 / 0.20 | 0 / 0 | +0.49 / -0.03, +0.30 / -0.05 | 5.5 -> 80 | 0.10 -> 0.01 | 0.012 |
| dithering | 0.057 / 0.195 | +0.24 | +0.43 / 0.17, +0.30 / 0.32 | 0 / 0.006 | +0.70 / -0.02, +0.54 / -0.07 | 2.1 -> 2.2 | 0.20 | 0.051 |
| null_single | 0.002 / 0.100 | +0.01 | +0.01 / 0.06, +0.02 / 0.02 | 0 / 0 | +0.00 / -0.05, +0.02 / 0.05 | 3.9 -> 156 | 0.22 -> 0.02 | 0.004 |
| dW_single_shared | 0.004 / 0.119 | +0.04 | +0.11 / -0.00, +0.10 / -0.04 | 0 / 0 | +0.19 / 0.01, -0.18 / -0.04 | 3.7 -> 158 | 0.25 -> 0.03 | 0.010 |
| dW_single_detached | 0.006 / 0.115 | +0.03 | +0.63 / 0.05, +0.05 / 0.01 | 0 / 0 | +0.09 / -0.00, -0.06 / 0.02 | 3.7 -> 142 | 0.26 -> 0.03 | 0.010 |

- Removing the split fixes grounding: the critic bias falls from +2 to +7 (toy 7) to +0.01 to +0.04, below on_policy's +0.13, and the
  W bias stays at most +0.2 except detached @250 (+0.63). It does not produce search: both dW arms match null_single on finds
  (0.10-0.12), solve rate (<= 0.6%), persistence, entropy collapse and regression-then-gain (~1%), and W is uncorrelated with the
  final J (|corr| <= 0.05). L=20: nothing is found by any learning arm. Before the first find, R has nothing to forecast
  (dJhat is reward-noise drift, mean ~0), so dR is noise, the same as null. A self-predicted improvement-to-go cannot point
  at a treasure no one has seen.

## Toy 8, in-lifetime learned W on toy 1's bandit (`bandit_inlife_W.py`; jobs 28700-28702, 28708, 28710, 28711, 28729/28732)

Every lifetime is one learner with its own networks, batched across lifetimes with bmm. Critic: conjugate posterior; Jhat = max posterior mean.
Per-arm DeepSets features f_a = (m_a - Jhat, sd, sd after one more pull, remfrac, log1p(rem)). R = remfrac * sum_a g_psi(f_a), learned by
TD(lambda) with a trace. lambda_t is set greedily from signal and noise: bias^2 / (bias^2 + var), where bias = R - G and G and Var are TD(1)
heads. Credit dW = dJ + R_psi_t(x_{t+1}) - R_psi_t(x_t), using pre-update weights at both ends. dW_own uses own-time weights: it telescopes
exactly (residual 0.000) but re-injects the TD step. The _cv suffix subtracts k*(y - yhat) from the credit, where k = dW/dy at the predictive
mean. This control variate is unbiased under the posterior. Practice in v1/v2: REINFORCE with lr beta0/sqrt(N). v3: a q head (below).
Simple regret, 4096 lifetimes, SE about 0.008 / 0.004 / 0.002:

| practice credit | N=100 | 300 | 1000 | R@N/4 bias / corr (N=300) |
|---|---|---|---|---|
| uniform (round robin) / Thompson / TTTS | 0.416 / 0.304 / 0.294 | 0.187 / 0.105 / 0.095 | 0.066 / 0.029 / 0.022 | |
| random (phi = 0) | 0.436 | 0.196 | 0.062 | |
| null, REINFORCE b4 | 0.489 | 0.277 | 0.138 | |
| dJ_only b4 | 0.367 | 0.155 | 0.042 | |
| **dJ_cv b4** | 0.328 | **0.115** | **0.033** | |
| dW b4 (R lr 3e-3) | 0.388 | 0.172 | 0.061 | +0.25 / -0.15 |
| dW_own b4 | 0.403 | 0.181 | 0.081 | +0.22 / -0.13 |
| dW_cv b4 | 0.344 | 0.132 | 0.040 | +0.16 / -0.17 |
| dW b4, R lr 3e-4 | 0.385 | 0.140 | 0.046 | -0.04 / -0.25 |
| **dW_cv b4, R lr 3e-4** | 0.332 | 0.123 | **0.034** | -0.01 / -0.21 |
| dW_expected (noise-free credit, diagnostic), R lr 3e-4 | **0.305** | 0.127 | 0.040 | |
| A_oracle (MC true advantage, M=16, 512 lifetimes) b1 / b4 | 0.379 / 0.399 | 0.189 / 0.222 | | |
| dW_oracleR (MC R, realized) b1 / b4 | 0.414 / 0.476 | 0.218 / 0.308 | 0.088 / - | |

v3, practice = softmax(q/tau) with a learner-time action value. q_phi(f_a) is regressed online (Adam 1e-2) on the pulled arm's credit in
units of the running RMS. R lr is 3e-4 and there are 512 lifetimes (SE about 0.02 / 0.01 / 0.007). Best tau per row is in parentheses:

| q credit | N=100 | 300 | 1000 | R@N/4 bias / corr (N=1000) |
|---|---|---|---|---|
| uniform / Thompson / TTTS (same lifetimes) | 0.428 / 0.297 / 0.314 | 0.190 / 0.114 / 0.084 | 0.073 / 0.030 / 0.027 | |
| null_q (N(0,1) credit) | 0.403 (.03) | 0.165 (.1) | 0.038 (.1) | +0.23 / -0.11 |
| dJ_q | 0.333 (.03) | 0.140 (.03) | 0.055 (.03) | +0.19 / -0.24 |
| dW_q | 0.333 (.03) | 0.147 (.03) | 0.053 (.1) | +0.17 / -0.22 |
| dJ_cv_q | 0.290 (.1) | 0.140 (.03) | 0.043 (.1) | |
| dW_cv_q | 0.303 (.03) | 0.143 (.1) | 0.048 (.1) | +0.21 / -0.19 |
| argmax q (tau 0), any credit | 0.42-0.45 | 0.29-0.31 | 0.21-0.31 | |

Policy-gradient SNR diagnostic (`--mode diag`, 512 lifetimes, MC oracle with M=16/32, fixed behavior logits = kappa * gap). The table gives the
per-lifetime SNR of the REINFORCE gradient along the true gradient, and the mean gradient's gap component:

| behavior | dJ_only | dJ_cv | dW | dW_cv | A_oracle (true) | reward-to-go (exact) |
|---|---|---|---|---|---|---|
| kappa 0, N=300 | 0.80, +0.51 | 1.48, +0.54 | 0.61, +0.33 | 1.32, +0.35 | 1.09, +0.11 | 0.02, +0.07 |
| kappa 0, N=1000 | 0.72 | 1.29 | 0.60 | 1.20 | 1.12 | 0.12 |
| kappa 3, N=300 (regret 0.118, near Thompson) | -0.60, +0.14 | -0.96, +0.12 | -0.54, +0.11 | -1.02, +0.10 | +0.35, **-0.03** | +0.01, -0.02 |

- Outcome: no form of learned in-lifetime W beats the simpler credit. dW_cv at R lr 3e-4 ties dJ_cv: 0.123 / 0.034 against 0.115 / 0.033. The
  noise-free dW_expected wins only at N=100 (0.305 against 0.328), within about 3 SE. Even the oracle W credits are worse than dJ_cv.
- What worked is the observation-noise control variate. REINFORCE on myopic credit with it reaches 0.115 / 0.033, close to Thompson (0.105 /
  0.029). It is far better than greedy KG (0.124 / 0.076), because a slowly learned stochastic policy never reaches KG's greedy regime.
- Why W cannot help in one lifetime here:
  - At the uniform start, the true learner-time gradient points the same way as the myopic one (cos 0.999) but is 2.5-5x smaller. Its
    noise-free per-lifetime SNR (1.1) is below that of the noisy myopic credit with the control variate (1.3-1.5), so correct credit learns
    slower.
  - Where the long horizon matters, near a good policy (kappa 3), the true gradient reverses sign: concentrate less and pull uncertain arms.
    Every learned-R credit still says concentrate more. A perfect noise-free advantage resolves that reversal with SNR 0.35 per lifetime, so
    it would need about 30 lifetimes to see the sign.
  - The learned R is anti-calibrated against the realized improvement-to-go (corr -0.1 to -0.35 at every budget and R lr; MC oracle R* is
    +0.17 to +0.21). Its level is fixed only by extrapolation, since R(end) = 0 is seen only at the end. Across lifetimes R learns "more of
    the same", while the truth regresses to the mean. A single trajectory has no level variation to learn that from.
  - Its slope removes only about 20-35% of the myopic gradient, against about 80% for the true one, and it adds noise. At R lr 3e-3, dW is
    worse than dJ (0.172 against 0.155). Lowering R lr to 3e-4 removes that damage but adds nothing.
- Higher practice lr (b8, b16) is worse for every credit (noise-driven entropy collapse, as null shows). It does not open a regime where dW
  protects against myopic over-concentration.
- The q critic over actions lowers variance but does not help:
  - argmax q is greedy and myopic, and it fails (0.21-0.31 at N=1000).
  - softmax q is no better than REINFORCE with the control variate. At N=1000 it is not better than null_q: q regressed on pure noise gives
    random persistent feature preferences (entropy 0.8 against 0.9 for real credits), and that alone gets 0.038.
  - The action-dependent part of the credit is about 0.1 of its RMS per step, so q mostly learns a constant.

## v7 lesson credit on HalfCheetah (`cleanrl/stream_intentional/ppo_continuous_action_sepclip_stream_lesson_credit_v7.py`, job 29400; cancelled at ~3.5M)

- Mechanism: at age H=512, a delayed score step on the stored (x_t, a_t) at the current weights, of size beta * 0.1 * eta * tanh(c_hat),
  gated by a PPO-style ratio clip. The contrast credit is c_t = <uhat_t, sum g over [t+25, t+512] - sum g over [t-512, t-25]>, with uhat_t
  the realized main step, unit norm.
- Bandit check (coordinator, before submission): agreement credit (<u_t, sum of the next H g's>) hurts at every setting. Contrast helps
  modestly: easy-bandit regret 0.0967 -> 0.089 with exact gradients, 0.094 with estimated ones. So agreement was dropped.
- Arms, K=6 in one process, seeds 1 and 2 each. Return is the mean over +-250k of episodic_return, as mean (seed 1/seed 2):

  | arm | 1M | 2M | 3M |
  |-|-|-|-|
  | control (beta 0) | 2762 (2292/3232) | 4134 (3766/4503) | 4679 (4384/4975) |
  | contrast, beta 1 | 2691 (2524/2857) | 4195 (3931/4459) | 4699 (4244/5154) |
  | contrast, beta 3 | 2790 (2349/3231) | 4222 (3786/4658) | 4764 (4441/5088) |

  No arm separates from control; the seed spread is about 600.
- Diagnostics, last 1M logged steps before 3.5M:
  - Size: delayed/main update L2 is 0.048 at beta 1 and 0.15 at beta 3, so the delayed step is not dominant. No NaNs.
  - Direction: the summed delayed update is anti-aligned with the summed main update over each log window (cos -0.21 at beta 1, -0.23 at
    beta 3).
  - Correlations of contrast credit, all arms: corr(c, delta) about -0.003, with |score| and with the concentration score about 0.001.
  - Fraction of positive c among delta<0 samples: 0.50.
  - Signal-to-noise: c mean is about 0.2 against an RMS of about 1000.
  - Agreement-mode credit (logged in all arms) does track delta weakly, corr 0.01-0.10, and correlates 0.2 with contrast.
  - Policy: entropy is slightly lower than control (-6.0 against -5.6 at beta 1 and beta 3), within seed spread. The ratio gate fires on
    about 11% of delayed steps.
- Read: one sample's credit through the next ~490 noisy TD-gradient directions is almost pure noise. The delayed step is then a random-sign
  score perturbation, so the remaining 4M steps could not discriminate the arms, and the run was cancelled.
- Cost: the captured step is GPU-bound at 771 us for K=6 (v3: 142 us for one replica). It grows by about 72 us per replica, which suggests
  the lesson rings are copied in full each step; not profiled. `benchmarks/lesson_credit_v7/arm_report.py` prints the table above.

## Toy 9, projected-final marginal VOI as behavior credit (`linear_voi_credit.py`, `neural_voi_credit.py`; jobs 29429, 29431, 29445, 29446)

Credit c_a = V(P + T F + x_a x_a^T / s^2) - V(P + T F), V = E[max_b mean_b] under the preposterior. P is the current precision,
F = sum_b pi_b x_b x_b^T / s^2 under the current behavior, T = pulls left after this one, and T = 0 is the myopic KG. Computation:
- The rank-1 split Cov(Z_{A+a}) = Cov(Z_A) + v_a v_a^T.
- eta (the extra pull) integrated exactly given eps: each line's argmax interval gives a sum of Phi/phi terms.
- eps from 32 scrambled Sobol points.

The plain MC estimator asked for (128 draws) is unusable here. Repeatability of the centered credit across draw sets on a mid-run state
at T = N/2 is corr 0.36 / 0.13 / 0.04 at N = 30/100/300, against 0.86 / 0.62 / 0.40 for the exact-eta estimator. Bias against 4096-draw
MC is under 1.1%. MC noise also made KG look bad at N=300 (0.0097 against 0.0059 exact).

Stage 1: linear bandit, K=20, d=5, x ~ N(0, I/d), RLS posterior, 4096 problems. Simple regret, with paired differences vs KG (SE about
0.0025 / 0.0010 / 0.0004):

| behavior | N=30 | 100 | 300 |
|---|---|---|---|
| uniform | 0.152 | 0.046 | 0.0144 |
| greedy softmax, best tau (0.3) | 0.145 | 0.043 | 0.0133 |
| Thompson | 0.093 | 0.030 | 0.0110 |
| top-two Thompson | 0.091 | 0.027 | 0.0091 |
| myopic KG (exact) | 0.0675 | 0.0182 | 0.0061 |
| derived, argmax | 0.0663 (-0.0013 +- 0.0021) | 0.0175 (-0.0007 +- 0.0008) | 0.0058 (-0.0003 +- 0.0003) |
| derived, softmax(c / (0.3 mean c)) | 0.0712 (+0.0037 +- 0.0023) | 0.0188 (+0.0006 +- 0.0009) | 0.0066 (+0.0006 +- 0.0004) |
| derived, score delivery on softmax(phi), beta 10 | 0.0765 (+0.0090 +- 0.0026) | 0.0180 (-0.0002 +- 0.0010) | 0.0082 (+0.0021 +- 0.0006) |

- Stage 1 is a partial pass. Derived beats TTTS by 5-9 paired SE at every budget and is far better than greedy. It only ties exact
  myopic KG at every budget, so the "beats KG at larger N" clause fails. The horizon term changes which arm is chosen (argmax agreement
  with KG is 0.31-0.40 in the first quarter and 0.66-0.81 in the last) but not the outcome. In a 5-dim correlated problem many pulls are
  near-equally informative about the decision-relevant directions. Correlated KG lacks the independent-arm pathology of toy 1, because
  every pull moves every arm's mean.
- Delivery costs something. The score step on one softmax policy loses to argmax at N=30 and N=300. Its entropy falls monotonically
  (3.0 -> 0.29 at N=30, 3.0 -> 0.14 at N=300), but that comes from phi accumulating, not from T.
- The credit itself does not anneal; it does the opposite. Entropy of softmax(c / (0.3 mean c)) rises as T -> 0 (0.38 -> 2.41 at N=300).
  At the projected-final evidence level only a few directions are still unresolved, so the credit is sharp early and flattens late.
- "Concentrate less" (fraction of steps where the credit's exact score step raises behavior entropy, on the beta 10 trajectory):

  | | N=30 | 100 | 300 |
  |---|---|---|---|
  | derived, first quarter | 0.73 | 0.86 | 0.76 |
  | KG, first quarter | 0.18 | 0.35 | 0.42 |
  | derived, last quarter | 0.70 | 0.50 | 0.21 |
  | KG, last quarter | 0.53 | 0.37 | 0.15 |

  So the predicted direction holds, mostly early, but in this problem it does not turn into lower regret.

Stage 2 setup:
- Means: a random tanh MLP teacher (16 hidden, gain 2), unit variance per problem. A linear fit explains 0.83 of the arm-mean variance.
- Learner: tanh MLP, width 32, p = 225, Adam on replayed minibatches, anchored to its init. Every behavior shares the init, and every
  behavior commits with this learner.
- Uncertainty: the accumulated Fisher of the learner's own output-gradient stream (Jacobian at observation time, Sherman-Morrison), with
  C = J Sigma J^T.
- The credit is computed in arm space by Woodbury, which matches parameter space to 5e-16.
- 1024 problems.

Simple regret, with paired differences vs Fisher-KG:

| behavior | N=30 | 100 | 300 |
|---|---|---|---|
| uniform | 0.645 | 0.229 | 0.088 |
| greedy | 0.924 | 0.897 | 0.825 |
| bootstrapped anchored ensemble TS (8) | 0.637 | 0.204 | 0.127 |
| Fisher Thompson (full) | 0.497 | 0.153 | 0.048 |
| KG, full Fisher | 0.435 | 0.109 | 0.0302 |
| **derived, full Fisher** | **0.417** (-0.018 +- 0.011) | **0.092** (-0.017 +- 0.005) | **0.0282** (-0.002 +- 0.002) |
| derived, last layer | 0.474 (+0.039) | 0.150 (+0.041) | 0.045 (+0.015) |
| derived, diagonal | 0.488 (+0.053) | 0.125 (+0.017) | 0.041 (+0.011) |
| derived, empirical Fisher | 0.491 (+0.057) | 0.128 (+0.019) | 0.035 (+0.005) |
| derived, score delivery (full, beta 10) | 0.441 (+0.007) | 0.110 (+0.001) | 0.039 (+0.009) |

Calibration on the uniform run at the end of each budget. z2 = mean (err / sd)^2, where 1 is calibrated; corr = across-arm correlation of
sd with |err|:

| N | full | last layer | diag | empirical | ensemble (vs main learner, sd x sqrt(1 + 1/E)) |
|---|---|---|---|---|---|
| 30 | 2.23, +0.22 | 4.26, +0.21 | 0.74, +0.09 | 3.65, +0.06 | 2.65, +0.14 |
| 100 | 1.53, +0.16 | 3.34, +0.14 | 0.37, +0.05 | 1.93, +0.05 | 2.39, +0.10 |
| 300 | 1.20, +0.08 | 2.84, +0.06 | 0.26, +0.01 | 1.34, +0.02 | 1.90, +0.05 |

- Stage 2 passes. The learner's own full Fisher carries enough uncertainty for the derived credit:
  - It is about 10x better than greedy and far better than ensemble TS.
  - It beats Fisher-TS by 0.02-0.08.
  - It beats its own myopic version by 3 SE at N=100. That is the only budget, in either stage, where the horizon term is significant.
- Approximation matters more than credit form. Last-layer is overconfident (z2 about 3-4) and diagonal is underconfident with no
  per-arm ranking (corr about 0). Both lose 0.01-0.05 to full.
- The full Fisher is better calibrated than the 8-member ensemble at every budget. Its across-arm ranking of error is weak (corr <= 0.22).
- Caveat: the ensemble reference is weak (worse than uniform at N=300; overconfident, z2 about 2-2.6) and was not tuned. "Approach
  ensemble TS" is therefore trivially met. Fisher-TS is the meaningful Thompson reference.

## Toy 10 derivation (written before coding): is a Q-free, policy-space VOI well-posed?

Setup: the acting policy is the evaluated policy pi_theta. W = E[J(theta_N) | state]. A sample (x, a) moves the learner by u(a), and
W(theta + u) - W(theta) ~ grad W . u + (1/2) u^T H_W u.

1. Literal form: the belief is theta itself and H_W = Hessian of J in theta. This is ill-posed as a VOI. Near any local optimum,
   H_W <= 0, so c(a) = (1/2) E[u^T H_W u] <= 0 for every action. It is then a step-size (trust-region) penalty that favors actions with
   small |delta * score|, which is anti-exploration. Away from an optimum H_W is indefinite, so the credit's sign is arbitrary.
   Information value in stages 1-2 came from the convexity of max over decisions in the belief. When the belief and the decision are the
   same vector, there is no convexity to exploit.
2. Closest well-posed form: separate the belief from the decision through compatible function approximation (Sutton et al. 2000).
   - Model: the advantage is linear in the score features, A(x,a) = s(x,a)^T w + noise, with s = grad log pi(a|x) and w = F^-1 grad J the
     natural gradient (F = E_pi[s s^T]).
   - Belief: N(w_hat, Sigma) with Sigma^-1 = Lambda0 + sum_t s_t s_t^T / sigma_d^2, accumulated from the learner's own score stream.
     Each sample is a rank-1 observation along s(a).
   - Decision: a trust-region natural step d of size eps, giving the value max_d E[d^T F w] - d^T F d / (2 eps) = (eps/2) w_hat^T F w_hat.
     This is convex in the belief, with H_W = eps F (PSD).
   - Preposterior: one more sample a moves w_hat by u = Sigma_N s (delta - s^T w_hat) / (sigma_d^2 + s^T Sigma_N s), so
     E[u u^T] = Sigma_N s s^T Sigma_N / (sigma_d^2 + s^T Sigma_N s), where Sigma_N = (Sigma^-1 + T F / sigma_d^2)^-1 is the
     projected-final covariance.
   - Credit: c(a) = (1/2) E[u^T H_W u] = (eps/2) s^T Sigma_N F Sigma_N s / (sigma_d^2 + s^T Sigma_N s). It is >= 0, and it vanishes
     as T grows (Sigma_N -> 0) and as the policy's own information accumulates. The first-order term is 0 (preposterior martingale).
3. It is well-posed but degenerate. The credit does not depend on the reward except through sigma_d. If the past information is on-policy,
   Sigma^-1 ~ Lambda0 + n F / sigma_d^2, then Sigma_N F Sigma_N ~ (sigma_d^2 / n_final) Sigma_N, and c(a) is a monotone function of the
   score's Mahalanobis norm s^T F^-1 s. That is a generic score-norm (tail-action, entropy-like) bonus, scaled by the horizon. It is also
   local: the compatible model is first-order in theta, so it cannot represent a distant better optimum. Hence the prediction: Q-free VOI
   behaves like a tuned entropy or score-norm bonus and does not escape a deceptive optimum more often than (a) does.
4. Tested forms:
   - c1: compatible information s s^T / sigma_d^2 (delta normalized, sigma_d = 1).
   - c2: the variant the coordinator specified, the empirical Fisher of the PG stream (delta s)(delta s)^T. This mis-specifies the
     information (stage 2's "emp").
   - Both are delivered as A + kappa * c, with c scaled by its frozen early RMS so that the horizon decay survives.

## Toy 10, Beta-policy contextual bandit with a deceptive optimum (`beta_voi_bandit.py`; jobs 29537, 29544, 29545, 29547)

Setup:
- Contexts x ~ N(0, I_4); actions a in [-1,1]^2.
- Reward r = 1.0 exp(-|a - a_loc|^2 / (2 .35^2)) + 2.0 exp(-|a - a_glob|^2 / (2 .15^2)) + N(0,1). a_glob is 0.55-0.9 from a_loc.
- Learner: Beta policy with 420 params (alpha = 1 + softplus(4 o)), learned V baseline, vanilla PG with Adam at lr 1e-2, 16 samples per
  iteration.
- Score: J of the final policy (noiseless, 64 held-out contexts). escape = fraction of contexts with E_pi r > 1.5 (local <= ~1.0,
  global >= 2.0).
- 1024 problems, paired. Init, contexts, reward noise and action/eval draws are common across arms. Best PG entropy coefficient = 0.
- The lr / gain calibration is in `results/beta_voi_cal_*.json`. At lr 3e-3, gain 1, PG barely learns (J 0.36 at N=100).

Final J, with the paired difference vs PG in parentheses (paired SE 0.002-0.005). Escape rates are shown for the N=1000 budget only.
The Q-free row covers both information forms (c1 and c2 agree within 0.01 everywhere).

| arm | N=300 | N=1000 | escape @1000 |
|---|---|---|---|
| (a) PG, V baseline | 0.531 | 0.777 | 0.008 |
| (d) Fisher-Thompson, nu 0.01 / 0.1 | 0.526 / 0.511 (-0.005 / -0.021) | 0.777 / 0.778 (-0.002 / -0.001) | 0.007 / 0.005 |
| (b) Q-VOI, frozen-scale c, kappa 0.3 / 1 | 0.111 / 0.097 | 0.216 / 0.215 | 0.001 |
| (b) Q-VOI, per-batch-normalized c, kappa 0.3 | 0.421 (-0.111) | 0.725 (-0.052) | 0.005 |
| (b) Q-VOI, c x T/N anneal, kappa 0.3 | 0.508 (-0.023) | 0.774 (-0.003 +- 0.003) | 0.007 |
| (b) Q-VOI, persistence cost A * exp(-T/tau) + c, tau 100/300 | 0.10-0.11 | 0.20-0.22 | 0.001 |
| control: A * exp(-T/tau) only, tau 100 / 300 | 0.479 / 0.516 | 0.566 / 0.693 | 0.009 / 0.011 |
| (c) Q-free compatible VOI, frozen-scale or persist | 0.24 | 0.24 | 0.000 |
| (c) Q-free, per-batch, kappa 0.3 | 0.34 | 0.42-0.43 | 0.001 |
| (c) Q-free, anneal, kappa 0.3 | 0.43 | 0.63-0.64 | 0.003 |

Extra cost per iteration, in ms on 1024 parallel lifetimes on a shared GPU (the PG update is 3-6):

| arm | extra ms | multiple of the PG update |
|---|---|---|
| Q-VOI | 55-130 | about 15-30x |
| Q-free | 18-45 | about 5-8x |
| Fisher-Thompson | 7-10 | about 2x |

- Every VOI delivery is at or below PG at both budgets, and no arm escapes the deceptive optimum more often than PG. Every escape rate
  is at or below 0.011.
- Best case: annealed Q-VOI at kappa 0.3 ties PG at N=1000 (-0.003 +- 0.003). It is worse at N=300 (-0.023).
- The credit grows about 30x over the lifetime (Q: 1e-6 -> 3e-5 at N=1000). There is less future data to make the last lesson redundant,
  so VOI peaks where exploration costs the evaluated policy the most.
- The coordinator's cost term, A * p_t + c, does not fix this. p_t only rescales A by at most 1, while c on its frozen early scale still
  dominates late (Q-VOI 0.20-0.22 at N=1000). With no credit at all, down-weighting A early only hurts (control: 0.566 / 0.693).
- The real gap is the exchange rate. c is in final-J units per sample, while A enters through an Adam-normalized step whose final-J
  effect is lr * persistence * grad J . s. Getting kappa right needs that rate, and the rate is not a constant.
- Q-free VOI collapses to J about 0.24 at every kappa and tau under frozen or persist scaling, below the untrained policy (0.35).
  That fits the toy-10 derivation's degeneracy: the credit is a reward-blind Mahalanobis score-norm bonus, so it pushes the Beta into
  tail and boundary actions. It never finds the far optimum (escape 0.000).
- Q-VOI does see reward structure, and with the anneal it is harmless, but it does not find the far optimum either. The critic's Fisher
  uncertainty is broad over all unvisited actions. The narrow global bump (width 0.15) gets a tiny share of the candidate-max VOI.
- Fisher-Thompson in policy space ties PG at about 2x cost. Parameter noise from the PG Fisher is just another local perturbation.
- Read: on this problem, Q-free policy-space VOI is degenerate in practice as well as in theory. Q-based VOI is well-posed but needs a
  calibrated exchange rate against the evaluated policy's own cost, and a belief that actually puts mass on unexplored high-reward
  regions. Neither condition held here, so nothing here supports porting either credit to HalfCheetah as-is.

Scaling to about 25k params (one learner, not 1024):
- Full Fisher would need 625M floats (2.5 GB). A per-batch Woodbury downdate at 2048 samples costs about 1.3 TFLOP, and a Cholesky about
  5 TFLOP, so this is not affordable each iteration.
- K-FAC (per-layer A x G factors, about 256^2 each) costs about 5e7 flops to invert, and about 7e7 flops per Sigma-vector product.
  - The Q credit needs those products for the observation and candidate Jacobians. Subsampling 64 contexts x 8 candidates gives about
    512 vectors, about 3e10 flops, which is milliseconds.
  - The Q-free credit needs only the M batch scores.
- Diagonal plus rank-64: about 1.6e6 flops per vector, which is negligible. Stage 2 showed, though, that diagonal and last-layer
  approximations lose most of the full-Fisher benefit.

## Toy 10, integrator commitment: held parameter-space tests vs dithering (`integrator_commitment.py`; jobs 29564, 29574-29576, 29619-29621)

Setup:
- Plant: x' = a x + (1-a) u, run for 200-step episodes over 250 episodes (50k steps) per lifetime.
- Reward: f = near peak (height 1 at x=0) + far peak (height 3 at x=0.55), with a valley at x=0.18, plus N(0,1) reward noise.
- Policy: Beta-head MLP (954 params) on (x, t).
- Learner: streaming TD(0.95) actor-critic with Adam. Every arm learns from the score at theta of the action actually sampled.
- Score: final J of the mean action, noiseless. Best open-loop J is 206 near, and 600 / 591 / 496 far at a = 0 / 0.9 / 0.99.
- Shared across configs: the init and the reward noise for each lifetime j.

Stage 0 (dithering, 128 lifetimes per config): entropy in [0, 0.3] has no effect. Far rate is 1.00 / 0.18 / 0.00, which confirms the
premise. ent = 0.01 is used everywhere.

The first main sweep (jobs 29574-29576) is invalid for timing claims. beta was calibrated on reference states, and realized KL came out
far above kappa = 0.03 for fixed windows (2.3-5.9 nats/step at a=0.9), against about 0.1 for emergent. Its "emergent beats every fixed
window" result was a scale artifact. The controls below drive realized KL to kappa = 0.03 with a closed-loop gain; realized KL is
0.030-0.079 and |delta mean action| is 0.053-0.100 on every arm. They use 96 lifetimes.

Final J (far rate). Rows from emerg_s down are held parameter-space perturbations; the last two are temporally correlated action
noise with no parameter-space machinery:

| arm | a=0 | a=0.9 | a=0.99 |
|---|---|---|---|
| dithering AC | 596.8 (1.00) | 273 +- 15 (0.19) | 204.7 (0.00) |
| fixed k=1 / 10 / 30 / 100 / 300 | 595 / 590 / 565 / 554 / 567 | 273 / 509 / 536 / 497 / 527 | 203-204 (0.00) |
| emerg_s (spec rule, Fisher from per-step score, hf 200) | 594.0 | 540.7 (0.97) | 203.6 (0.00) |
| emerg_h (plant-filtered score, prior-only Sigma) | 587.4 | 555.2 (0.99) | 203.8 (0.00) |
| iso_s / iso_h (isotropic directions, same rule) | 589 / 592 | 325 / 483 | 204 |
| rand_s / rand_h (Fisher, lengths from the source's histogram) | 588 / 570 | 540 / 549 | 204 |
| OU action noise, tau 10 / 100 | 594.0 / 589.7 | **578.7** / 570.5 | 204.0 / 203.9 |
| pink action noise | 591.1 | 573.0 | 204.2 |

Paired differences at a=0.9:

| comparison | dJ |
|---|---|
| emerg_h - fixed30 | +19 +- 7 |
| rand_h - emerg_h | -7 +- 7 |
| rand_s - emerg_s | -1 +- 10 |
| OU10 - emerg_h | +24 +- 5 |
| iso_s - emerg_s | -216 +- 18 |

Emergent window length, median (10th-90th percentile), for a = 0 / 0.9 / 0.99:

| rule | a=0 | a=0.9 | a=0.99 |
|---|---|---|---|
| emerg_s | 215 (54-724) | 304 (54-1024) | 215 (54-512) |
| emerg_h | 4 (1-19) | 32 (8-152) | 181 (38-724) |

The prediction for (1+a)/(1-a) is 1 / 19 / 199.

Verdict:
- **Criterion 1, windows track 1/(1-a).** Fails for the spec rule: emerg_s windows are set by the Fisher memory hf, not by a. With s
  as the feature, q's per-step information does not depend on the plant. It holds roughly for the plant-filtered rule emerg_h (4 / 32
  / 181), once its prior is unit-information only.
- **Criterion 2, a=0.99.** Falsified as framed. Every arm reaches the near peak (J 203-205) and none keeps the far one. The far rate is
  0 for everything, so "better than dithering on far-peak rate" fails. Exploration does differ: held arms visit the far basin in
  72-99% of lifetimes, against 5% for dithering. The bottleneck at this budget is learning to keep the far peak, not finding it.
- **Criterion 3, a=0.** Marginally falsified: emerg_s is -2.8 +- 1.2 vs dithering and emerg_h is -9.3 +- 1.8. Every perturbation arm
  pays 0.3-7% for the extra KL.
- **Mechanism.** At a=0.9, commitment is worth +270 J. The controls say the gain comes from temporal correlation of the behavior. It
  does not need the Fisher, parameter space, or the stopping rule:
  - OU10 action noise is the best arm.
  - Random durations drawn from the emergent histogram match the rule.
  - The isotropic arms lose only because their windows collapse to 1-5 steps. That run confounds direction with duration.

## Toy 11, surviving-update rule: Kalman/natural gradient vs tuned Adam + schedules (`surviving_update_rule.py`, job 29650)

Streaming linear-Gaussian contextual bandit (learned log-std, bump reward, lagging linear critic), N=20k, tuned on 1024
lifetimes (seed 1), reported on 4096 held-out CRN lifetimes (seed 2); 9 preconditioners x {const, linear decay, inverse
time with absolute t0} x {final iterate, tail 50%/20%}. Dead lifetimes (non-finite) score 0; none occurred.
Final J (max 1), paired dJ vs best tuned Adam-family (Adam/RMSprop, any schedule/averaging):
- kappa=1: best Adam-family rms+inv+tail0.5 = 0.9824. NG const 0.9898 (+0.0074 +- 0.0001), identical to sig2-only (C ~ I),
  so the kappa=1 win is the action-space Fisher factor. Adam const iter 0.948 vs Adam lin tail0.2 0.970: horizon schedules
  matter for Adam/SGD; for NG const = lin = inv to 2e-4 and tail averaging slightly hurts.
- kappa=100 (rotated, whitened target): best Adam-family rms+lin = 0.855. NG const 0.9890 (+0.134 +- 0.0015), essentially
  equal to its kappa=1 score (affine invariance). C^-1-only reaches 0.977-0.978; Adam on top of NG (ngrms) 0.970 < raw NG;
  sig2-only plain SGD is grid-edge (under-tuned) at 0.69.
Verdict: the win is the known natural gradient (here exact K-FAC). Horizon-awareness and averaging add nothing once the
metric is right; Adam's sqrt normalization on top of a correct metric costs ~0.02.

### Toy 10 follow-up: retention after discovery at a=0.99 (`integrator_commitment.py --stage retention`, job 29676)

Setup:
- **Phase 1 (discovery).** The baseline learner runs with Fisher-shaped parameter perturbations, each held for 100 steps at KL 0.03,
  until its first far-basin visit. 91% of 192 lifetimes get there by episode 250 (median episode 42, 10th-90th percentile 8-102).
  Every forked mean policy is still at the near peak (J 203, retention 0).
- **Phase 2 (continuation).** Paired twins start from the identical learner state at that episode boundary. Each gets the same
  125-episode budget, with on-policy Beta sampling only (no perturbation) and common reward noise.
- **Not run.** The OU-continuation arm was dropped on request. The oracle future-sampling credit arm was skipped, because it would need
  differentiating through about 25k stochastic learner steps per continuation.

| arm | final J | retention (far in final mean policy) | update KL / step |
|---|---|---|---|
| base (Adam, lr 3e-4) | 205.6 +- 1.4 | 0.006 | 1.6e-7 |
| heavy-ball 0.9 on the Adam step | 335.5 +- 9.1 | 0.686 | 3.6e-5 |
| Nesterov 0.9 (sampled at look-ahead) | 323.0 +- 9.6 | 0.617 | 3.8e-5 |
| lr x10 (matches hb0.9's effective step) | **339.9 +- 8.6** | **0.714** | 6.9e-5 |
| heavy-ball 0.99 | 219.6 +- 6.8 | 0.229 | 9.0e-5 |
| lr x100 (matches hb0.99) | 215.3 +- 5.2 | 0.143 | 4.9e-4 |
| natural gradient, update KL 1x / 10x the base twin's | 199.6 / 202.1 | 0.000 / 0.000 | 2.1e-6 / 4.2e-6 |

Paired differences:

| comparison | dJ | d retention |
|---|---|---|
| hb0.9 - lr x10 | -4.5 +- 12.1 | -0.03 +- 0.05 |
| Nesterov - hb0.9 | -12.5 +- 13.1 | -0.07 +- 0.05 |
| hb0.99 - lr x100 | +4.3 +- 8.2 | +0.09 +- 0.04 |

- Retention failure here is a step-size failure, not a lack of momentum. Momentum's whole gain is reproduced by the plain lr that
  matches its effective step 1/(1-mu). At the 1/(1-mu) = 100 point both are worse; neither shows an "escape and stay out of holes"
  effect beyond step size.
- The base learner moves its policy about 1.6e-7 nats per step. Over 25k steps that is too little for the mean policy to cross the
  valley the behavior has already crossed. Retention climbs over episodes 25-75 and then plateaus at about 0.7 for lr x10.
- The Fisher direction does not substitute for magnitude. Natural-gradient steps at 1x and 10x the base update KL retain nothing.
- Implication for Toy 10: the a=0.99 "no arm keeps the far peak" verdict is conditional on lr 3e-4. Prediction, untested: held
  exploration plus lr x10 from scratch should reach the far peak in most lifetimes, while dithering plus lr x10 should not, because
  dithering never visits the far basin.

## Toy 12, optimizer escape: dynamics vs information (`optimizer_escape.py`, job 29673, ~11 min)

Protocol: each problem runs a full grid (lr x {beta in 0.9/0.97/0.99 | T in a grid}) on 1024 tuning lifetimes, selects on
tuning mean final J, and reports on 4096 held-out lifetimes (P3: 256/1024) with common random numbers. No gradient clipping.
Gradient sources: pg (on-policy score function, LOO baseline); exact (analytic gradient of the same smoothed J, the
supervised twin); exactN (exact plus fixed noise equal to the PG batch noise at init). Info arms: memory or a critic.
"any" is the best escape rate over the whole hyperparameter grid on tuning lifetimes.
Problems: P1, 1-D Gaussian, near bump h=1 (w 0.6) at the start, far bump h=2 (w 0.15) at +2.5. P2, 10-arm softmax,
best arm (r=1) at logit -4, decoy r=0.8. P3, contextual P1 with a 4-32-32-1 MLP. Escape means J > 1.5 / 0.9 / 1.5.

Escape fraction on held-out lifetimes (SE <= 0.01 everywhere; J SE <= 0.01):

| arm | P1 pg | P1 exact | P1 exactN | P2 pg | P2 exact | P2 exactN | P3 pg | P3 exact |
|---|---|---|---|---|---|---|---|---|
| SGD | 0 | 0 | 0 | 0 | 0 | .05 | 0 | 0 |
| SGD 10x lr (no clip) | 0 (J=0, thrown off both bumps) | 0 | 0 | 0 | 0 | .05 | 0 (J=.005) | 0 |
| Adam | 0 | 0 | 0 | .05 | **1.00** | .57 | 0 | 0 |
| heavy-ball (beta tuned) | 0 | 0 | 0 | 0 | 0 | .09 | 0 | 0 |
| Nesterov, behavior at lookahead | 0 | 0 | 0 | 0 | 0 | .11 | 0 | 0 |
| Nesterov at theta, IS lookahead grad | 0 | - | - | 0 | - | - | 0 | - |
| sign-SGD | 0 | 0 | 0 | .71 | 1.00 | .64 | 0 | 0 |
| Lion | 0 | 0 | 0 | **.99** | 1.00 | .59 | 0 | 0 |
| natural gradient | .001 (any .03) | 0 | 0 (any .18) | **.95** | 1.00 | .97 | n/a | n/a |
| Muon | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| Langevin (fixed T) | 0 (any .01) | 0 | 0 | .42 (J .87) | .44 | .43 | 0 | 0 |

Info arms (pg data): P1 ddpg-replay 0.002, ddpg-batch 0.002, **SIL top-64 memory 0.99 (J 1.92)**, SIL-batch 0.06-0.12.
P2 **all-action tabular-Q memory + Adam 0.96** (SGD 0), allq-batch 0, **SIL-memory 0.96-0.98**, SIL-batch 0.10-0.31.
P3 **SIL+Adam 0.88 (J 1.60)**, SIL-batch+Adam 0.89. Both SIL arms fail with SGD (lr capped by the 1/sigma^2 scale).

Paths (median over test lifetimes): P2 SGD-PG entropy 2.20 -> 0.06 by step 100. Batch-gradient noise trace drops
1.4e-2 -> 7.5e-7 and signal 1.6e-2 -> 7e-20, so the temperature anneals with entropy. Heavy-ball reaches noise 1e-14 by step 100.
Lion's update is a constant 1e-3 per step, and its entropy stays 1.9 at step 100. Pre-arrival far-basin samples per lifetime:
SGD 0.35, heavy-ball 0.50, Nesterov-lookahead 0.48, IS-Nesterov 0.50, **Lion 184**. P1: heavy-ball 2.6, Nesterov-lookahead
2.4, IS-Nesterov 4.7, Lion 5.2. The far basin is sampled in 47-99% of P1 lifetimes, and none retain it.

Verdict:
- **Two kinds of trap.** P1 and P3 are barrier traps: the far bump's pull at the start is ~exp(-16). There, no optimizer escapes, even on
  the exact supervised twin or with fixed SL noise. The premise "SL optimizers escape this" is false for barriers. P2 is a
  plateau (the gradient is right but O(pi_best)). Magnitude-invariant updates (Adam, sign, Lion, NG) escape it 100% in SL.
- **Transfer to PG is selective.** Lion .99, NG .95, sign .71, Adam .05, momentum 0. Adam fails because its first moment
  forgets in ~10 steps while best-arm samples arrive every ~60 and v remembers their size. Lion's beta2=0.99 sign memory
  integrates one rare positive sample into ~1e3 steps of full-speed drift, and its fixed step size caps how fast the decoy commits (184 vs 0.35
  far samples). NG's 1/pi scaling makes the logits a running sum of advantages per arm, which is a tabular Q memory. All three escape
  by storing and preserving information about the alternative in optimizer state or parameters, not by crossing barriers.
- **Lookahead behavior does nothing.** Extrapolated policies are more committed, so they sample the far basin no more
  often than heavy-ball (P1 2.4 vs 2.6, P2 0.48 vs 0.50). "nest" with stored lookahead params is the same arm under CRN.
- **Langevin** is the only purely dynamical escape (P2 .42-.44, the same on pg/exact/exactN). It pays in J and fails on barriers.
- **Information.** It helps only with a non-local operator: SIL memory escapes P1 at .99. A DDPG pathwise gradient through
  a Q that remembers the far bump does not (.002), because Q is flat in the gap.

### Toy 10 diagnostic: optimizer or credit? (a=0.99, job 29689, 10 forks)

- **Oracle.** Exact Adam ascent on the true expected J over all 954 actor parameters, starting from each fork, reaches the far basin in 0% of forks and ends at the near peak (J 206). At the fork, the local gradient points back toward the near peak.
- **Learner estimate.** The learner's gradient estimate tracks the true gradient: median cosine about 0.3 and |grad|-weighted sign agreement about 0.67 for all arms. Credit is adequate even though lambda=0.95 is short relative to the 100-step plant, because gamma=1 and V(x,t) bootstraps.
- **Why lr x10 and momentum 0.9 keep the far peak.** Their per-window steps are about 10x larger (|dtheta| about 2 vs 0.2), and in the first window they are uncorrelated with the gradient (cosine about 0). These noisy steps cross the valley in J(theta). After the crossing, the critic's far-value gap grows to about 0.45 and locks the policy in.
- **Verdict.** This is neither a credit problem nor a gradient-quality optimizer problem. It is non-local exploration through step size.
- **Figures.** figures/integrator_explainer.html.
- **Baseline robustness (job 29708, `--study p2base`).** P2 PG with a running-mean baseline instead of LOO. The LOO
  advantages sum to exactly zero, which makes an unsampled arm's gradient pure rounding:
  - Lion .667 +- .007 (was .986); NG .937 +- .004 (was .950); sign-SGD 0 (was .71); Adam .002; SGD/HB 0.
  - Sign-SGD's escape was an artifact: sign() of a rounding-level gradient is an lr-sized random walk. Lion's escape survives
    partly, because a noisy baseline injects random-sign mass into its EMA.
  - NG is baseline-robust, which fits the reading that its logits are an advantage memory.

### Toy 12 follow-up (superseded by request): reflected-momentum fork and SGHMC (`--study fork`, job 29691)

Setup: 2-D-action contextual MLP. F1 (h 1.5) is along coordinate 0, closer and wider; the global F2 (h 2) is along coordinate 1.
Offsets scale with s in {0.6, 0.8, 1.0}. 512 held-out lifetimes, CRN. Heavy-ball is tuned (lr, beta) on 256 tuning lifetimes.
At t=50 or t=200, twin 2 keeps the velocity component along the natural gradient (damped GN Fisher, CG) and reflects the rest.
The Fisher energy matches exactly and the first-order dJ to <=1.6% (CG residual).
- **Exact gradient.** Splits of 0 / 4% (s 0.6), **21% / 17%** (s 0.8), 10% / 0.4% (s 1.0). These are mostly F1 -> near, with dJ -0.1 to -0.2.
  Reflection at t=50, s=1.0, moves 51/512 near -> F1/F2. So geometric inertia exists. 90-93% of the exact-ascent
  velocity's Fisher energy is perpendicular to the natural gradient.
- **Sampled PG.** Splits of 0 (s 0.6, but dJ +0.04 / +0.08), **31% / 24%** (s 0.8, both directions), 0.6% (s 1.0). Here 85-94% of
  the energy is along the natural gradient, because momentum averages noise into the mean direction.
- **Drift-matched plain PG (lr/(1-beta)).** It reproduces heavy-ball's basin mix under PG (F1 .80 vs .78, .74 vs .72, near 1.0 vs 1.0),
  so momentum adds nothing beyond step size there. Under the exact gradient it does not match.
- **Path KL.** The mean is dominated by sigma collapsing to the clamp, so it is uninformative. The rerun with medians was cancelled when the plan changed.
- **SGHMC.** Friction derived from the measured noise is 1e-7 to 1e-6 per step. At stable steps the intrinsic PG noise is tiny relative to
  momentum's time scale, so matched-friction SGHMC is effectively frictionless. It never settles: J 0.02-0.23, basins spread
  near .29-.57 / F1 .36-.47 / F2 .07-.34. Its tuned eta sits on the grid edge.
  Fisher heavy-ball at the same per-coordinate step, with fixed beta 0.97-0.99, reaches F1 90-96% at s 0.6-0.8.
  The friction rule, not the metric, is what breaks it.

### Toy 10 follow-up 2: directed (SGHMC) vs undirected noise vs lr x10 at the a=0.99 retention fork (`--stage retention --ret-set sghmc`, job 29713)

The phase 1 setup is the same as job 29676: 87.5% of 192 lifetimes discovered the far basin, median fork episode 43, and 168 forks
were kept. The new arms are KL-matched online (the existing natural-slice controller) to the lr_x10 twin's update KL on the 16 reference states:
- sghmc: velocity u <- (1-gamma) u + eps2 Sigma g in the learner's Fisher sketch, with gamma = 0.5 eps2 tr(Sigma V)/p taken from its
  own noise EMA. Nothing is tuned.
- sghmc_f0: the same with gamma = 0.
- lang_fis / lang_iso: the base Adam step plus Fisher-shaped or isotropic noise.

J paid is the base twin's noiseless per-episode return during phase 2 minus the arm's; negative means the crossing paid for itself.
Credit SNR = r^2/(1-r^2), with r the per-lifetime correlation of the realized log-prob change of the taken action,
dtheta_t . s_t, with the noise-free TD advantage f(x') + V' - V under the learned critic. "Plain" is the same statistic for the noisy delta.

| arm | final J | retention | J paid | credit SNR (plain adv) | dead |
|---|---|---|---|---|---|
| base | 204.0 +- 0.2 | 0.000 | 0 | 1.1e-3 (1.3e-2) | 0 |
| hb0.9 | 336.2 +- 9.5 | 0.696 +- .035 | -98.6 +- 6.2 | 8.3e-4 (1.1e-1) | 0 |
| **lr x10** | **349.7 +- 9.3** | **0.714 +- .035** | **-110.7 +- 6.3** | 1.7e-3 (1.1e-1) | 0 |
| sghmc (noise-matched friction) | 153.8 +- 7.2 | 0.256 +- .035 | +31.5 +- 6.6 | 2.3e-5 (9.8e-2) | .048 |
| sghmc_f0 (no friction) | 183.2 +- 7.7 | 0.316 +- .037 | +24.6 +- 5.7 | 1.3e-5 (1.1e-1) | .060 |
| Langevin, Fisher-shaped | 202.3 +- 0.4 | 0.006 | +0.4 +- 0.3 | 1.7e-4 (1.4e-2) | 0 |
| Langevin, isotropic | 271.7 +- 8.7 | 0.363 +- .037 | -30.8 +- 5.1 | 6.5e-4 (2.1e-2) | 0 |

Stats are over finite lifetimes. SGHMC's NaN rows make its mean KL and friction unrecoverable, a reporting bug. The bandit study measured
friction at 1e-7 to 1e-6 per step, and sghmc and sghmc_f0 do not differ beyond noise (retention -0.06 +- 0.05).

Verdict:
- **The directed velocity does not beat lr x10, nor undirected isotropic noise at matched KL.** It is worse on all three metrics, including a crossing
  cost of +31 J/episode and 5% divergence. Noise-matched friction is about zero, so "posterior-following" reduces to undamped Fisher momentum.
- **Why.** The velocity integrates past credit. Each action's realized credit is then almost uncorrelated with that action's own
  advantage (SNR 2e-5, against 1e-3 for Adam's step and 0.1 for the plain advantage). Being directed in parameter space is not being directed per action.
- **lr x10 wins by magnitude.** It moves the mean 10x faster along the same delta.e signal, and the crossing earns +111 J/episode instead of costing.
- **Isotropic and Fisher-shaped noise differ** (.36 vs .01 at the same reference-state KL). This is likely a locality artifact: isotropic noise
  spends its parameter motion in directions that are flat on the 16 reference (near-basin) states but move the policy elsewhere. Untested.

## Toy 13, ground-truth learner-time value W on P1 and learner-time policy iteration (`learner_time_pi.py`, jobs 29739-29742, 29790)

Setup: Toy 12's P1 with its tuned PG (SGD lr 0.316, B=16, LOO, N=2000). W_L(theta, n) = E[J(theta_n)] is measured by brute force
on a 301 x 91 (mu, log sigma) grid. Each cell gets 256 lifetimes with common random numbers, split into 8 groups for SEs. The
start (0, 0) gets 16384 lifetimes. Learner_k = PG sample gradient + grad L_{k-1}(theta, n-1), where L = W - J is smoothed and
finite-differenced. Its mean step is grad W_{k-1}, with PG's own sampling noise and PG's lr. Two variants: "stat" always uses the
N-budget field, and "det1" is noiseless ascent on grad W_0. Each stage takes 8-20 s on the GPU. The figures were dropped by request.

Final J from (0, 0), n = N (SE <= 0.003). P(far) = 0.000 for every arm:

| arm | k=0 (PG) | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| time-dependent learner_k | 1.000 | 0.900 | 0.985 | 0.984 |
| stationary learner_k | 1.000 | 0.277 | 0.151 | 0.317 |
| noiseless ascent on W_0 (det1) | - | 0.951 | - | - |
| exact ascent on J | 1.000 | | | |

Findings:
- **At the tuned lr the far peak is not an attractor, even under exact ascent on J.** The far bump's mu-curvature at small sigma
  is h/s^2 = 89, so lr x curvature is about 28, far above the GD stability limit of 2. Starting ON the far peak (2.5, log sigma -6),
  exact ascent holds W = 2.00 for 2 steps and gives W = 0.00 by n = 8. PG keeps P(far) = 1.00 at n = 1, 0.32 at n = 2, and 0 by
  n = 8. The largest P(far) over the whole grid at n = N is 0.012. W_0 therefore has no far basin anywhere, and no learner that
  shares this step rule can escape, whatever direction it ascends.
- **Ascending the previous learner's W does not beat PG** (.90/.985/.984 vs 1.000). It is not a policy-improvement step here.
  With no far basin to point at, grad L is a small correction (median |grad W_0| is 0.006 against |grad J| 0.17 in the converging
  region at n = N, with MC SE of order 1e-6). Adding it, or ascending it noiselessly (det1 .951), only costs final J. Ascending the
  N-budget field at every step (stat) is much worse, because the long-horizon L keeps acting at the end of the lifetime.
- **Codex's flat-W prediction.** At n = N, W_0 is flat at about 1 wherever PG converges (gradient mass about 0 there; the SEs
  rule out MC noise). It is graded only at small n (|grad W_0| 0.10 at n = 8). grad W_0 does not point to larger sigma: in the
  near basin, d W_0 / d log sigma is significantly > 0 in only 35% of cells and significantly < 0 in 49%. The separatrix has
  about 0 mass because there is no second basin.
- **Caveat: the result is confounded with the learning rate.** The tuned lr was picked on final J from (0, 0), where no arm escapes,
  so it is too large to hold the narrow peak. These maps say nothing about W where a far basin exists (lr <= about 0.02). The
  lr 0.01 rerun (job 29799) was cancelled by request.
- Raw stats: `results/learner_time_pi_summary.txt`, with per-learner fields in `results/learner_time_pi_*.pt` and `results/learner_time_pi_analysis.npy`.

## Toy 13, policy-space heavy-ball: Fisher mass, natural-gradient force (`w_momentum.py`; jobs 29780, 29781, 29800)

Stage 2 (a learned R(U) over learner features) was cancelled by the user before it was built: hand-picked features are
explicitizing, and remaining budget is a banned N-t term. The gradient-agreement beta arm was dropped as well. Only Stage 1 ran.

Update: v <- beta v + eta F^-1 ghat, theta <- theta + v. ghat is Toy 12's PG (LOO baseline).
- **Fisher.** P1 exact; P2 exact plus 1e-3 damping; P3 exact batch empirical Fisher, J^T J/(B sigma^2) + lam I via a B x B
  Woodbury solve, which is exact for ghat because ghat lies in the batch-Jacobian row space.
- **Transport.** "param" keeps v as the same parameter vector. "energy" rescales v after each step so that v^T F v is unchanged
  from theta_t to theta_t+1, i.e. constant KL speed between kicks.
- **Grid.** beta in {0, .9, .99, .999} x effective step eta/(1-beta) over Toy 12's NG lr grid. So beta=0 at the same effective
  step is the matched-step NG control on the same lifetimes (CRN).
- **Protocol.** Toy 12's: tune on tuning-lifetime final J, report held-out (P1/P2 4096, P3 1024).
- **Sanity.** NG, SGD and Adam reproduce Toy 12 exactly (P1 NG lr 3.16 esc .001; P2 NG .950, Adam .052).
- **Definitions.** J paid is the path-mean exact J of tuned NG minus the arm's, sampled every 10 steps; positive = the arm is
  lower along the way. Retention is escaped / ever-arrived.
- **Wall time.** P1 15 s, P2 149 s, P3 784 s (9 sequential chunks), fork 4 s.

Held-out escape fraction / final J (SE: escape <= .006, J <= .001); "match" is NG at the arm's tuned effective step:

| arm | P1 esc | P1 J | P2 esc | P2 J | P3 esc | P3 J | P2 match esc (diff) | P2 paid |
|---|---|---|---|---|---|---|---|---|
| PG (SGD) | 0 | 1.000 | 0 | .800 | 0 | .996 | - | +.087 |
| Adam-PG | 0 | 1.000 | .052 | .810 | 0 | .997 | - | +.081 |
| plain NG (beta 0) | .001 | 1.001 | **.950** | .989 | 0 | .995 | - | 0 |
| HB-NG .9 param / energy | 0 / 0 | 1.000 | .948 / .939 | .989 / .987 | 0 / 0 | .994 / .997 | .950 (-.003+-.002 / -.011+-.002) | +.004 |
| HB-NG .99 param / energy | 0 / 0 | .998 | .935 / .916 | .985 / .983 | 0 / 0 | .985 / .991 | .950 (-.016 / -.034, +-.003) | +.03 |
| HB-NG .999 param / energy | 0 / 0 | .997 | .884 / .822 | .977 / .962 | 0 / 0 | .830 / .908 | .698 (**+.186+-.007**) / .950 (-.129) | +.06 / +.16 |
| SIL top-K (Toy 12 ref.) | .99 | 1.92 | .98 | .98 | .88 | 1.60 | - | - |

- **Retention.** It is 1.000 for every arm that ever arrives, so escape = discovery.
- **Best over the whole hyperparameter grid on tuning lifetimes** ("any"): P1 NG .026 vs HB <= .010; P2 NG .946 vs HB .905;
  P3 0 everywhere.
- **J paid.** It rises monotonically with beta on every problem: P1 +.004 / +.03 / +.14; P3 +.007 to +.32. The one negative entry
  is HB .9 energy on P3 (-.011): no escape, a slightly faster climb of the near bump.

**Momentum vs matched step size.**
- On P1 and P3 every HB arm equals its matched NG (escape diff 0, |dJ| <= .006 on P1). P3 at beta .999 is the exception: it
  loses J (.83 vs .95).
- On P2 policy-space momentum moves the escape window to larger effective steps: at lr_eff 10, HB .999 .38 vs NG .02. But it
  lowers the peak (.884 vs .950). That gives the single positive matched pair (+.186 at lr_eff .1).
- At the same drift its realized per-step KL is about 25x smaller (5.6e-6 vs 1.4e-4). The velocity low-pass filters PG noise. It
  also needs about 1/(1-beta) = 1000 of the 2000 steps to reach full speed.
- So eta/(1-beta) matches drift, not noise or early speed. The gain is noise filtering at a too-large step, not crossing.

**Fork test (codex peer; P1, CRN, K=8 continuations).**
- **Setup.** Fork at each held-out lifetime's last far-bump sample (|a-2.5|<.45) while mu<1. The first step is
  beta v + eta n, rescaled to the base step's Fisher length (matched KL); then the base learner continues.
- **Base HB .99 (lr_eff .1).** 4096 forks, last hit at median step 66, |v|_F/|eta n|_F median 30, cos_F(v, force) +.89.
  - Carrying the velocity (beta >= .25; all equal, because v dominates the direction) LOWERS immediate dJ in 19.7% of forks.
    The mean is HIGHER (+.0012).
  - Final J is +.00097+-.00002 higher; it is significantly better in 65% of forks and worse in 14%.
  - Reversal (lower now, significantly higher at the end): **11.7% +- 0.5%**.
- **Base HB .9.** Hits come at step ~3, before a velocity exists: reversal 1.0% +- 0.2%.
- **Escape is 0 in every fork at every beta.** The reversal region exists, but its endpoint effect is 1e-3 J of near-basin
  convergence quality. It is not retention of the far bump.

Verdict:
- Fisher-mass momentum with an NG force is not an escape mechanism here.
  - Barriers (P1, P3): it equals matched-step NG, i.e. 0.
  - Plateau (P2): it is a noise filter that widens the step-size window but never beats tuned NG. NG's escape is the stored
    advantage-memory mechanism of Toy 12, not inertia.
- This confirms the auditor's prediction and Toy 12's parameter-space result in policy space.
- It also matches results 5 and 8 in the MAP: momentum is step geometry.
- The momentum term in R that is not step size is real (fork reversal 12%) but carries ~1e-3 J and no escape signal on P1.
- Caveats:
  - One seed.
  - One transport rule, plus the trivial connection; no exact Levi-Civita transport.
  - P3's Fisher is a damped rank-32 batch estimate.
  - The fork's "matched KL" compares directions at one length, so beta >= .25 collapse to one arm whenever |v| >> |eta n|.
- **Far-peak stability check (wmap's curvature 89 is Euclidean in mu).**
  - In NG coordinates the relevant number is max eig(F^-1 H) at mu=2.5. It is 0.77 at sigma ~0.22 and falls to 0.03 by sigma .02.
    So plain NG is stable at the far peak for lr_eff < 2.6.
  - Heavy-ball's limit is eta lam < 2(1+beta), i.e. lr_eff < 2(1+beta)/((1-beta) .77): 49 / 520 / 5200 for beta .9 / .99 / .999.
  - **Inside the limit:** every HB arm, the whole HB grid (lr_eff <= 10), and both fork bases (lr_eff 1.0, 0.1). So the HB and fork
    results are not step-size instability.
  - **Confounded:** P1's tuned plain NG (lr_eff 3.16, as in Toy 12) and NG at lr_eff 10 exceed it while sigma is in about
    .08-.37. NG's P1 retention .857 (7 arrivals) and its grid-best .026 at lr 10 partly measure that instability.

## Toy 14, motion credit: the learner's own motion as the PG probe (`motion_credit.py`, job 29820, 652 s wall)

All arms use fixed σ and policy-space natural gradient (heavy-ball β=0.9 where marked). Credit is c = δ_old·(a−μ_lag)/(σ² + E|Δμ|²/A), with a one-update lag.
The belief arm samples nothing and uses c = δ·Δμ/σ_b², with σ_b learned through the lagged log-σ score. "orc" means the exact old-policy value replaces the learned critic.
Reported on test lifetimes at the best lr on tuning lifetimes, final deterministic J.
- **P1/P3:** every arm stays at J≈1 with 0 escape. At σ=0 with the learned critic the arm drifts (P1 J .31, P3 .80): misfit drives the motion.
- **P4, 2-D action:** standard, hb and motion at σ* all give .999/0 escape.
  - Motion with orc: σ*/10 gives J 1.023±.006 and escape .13; σ=0 gives .083.
  - Action-space effective rank late: orc σ=0 1.09 vs a_std 1.73 and orc σ*/10 1.78. The rank collapses with an exact critic.
  - Learned-critic σ=0: rank 1.58, credit cosine .03.
- **Integrator a=0.99 (167 forks):**
  - J / keep: a_std(σ*=.1) 254±13/.43, b_hb 243/.36, c_mot σ* 270±14/.52, σ*/10 255/.55, σ=0 232/.53, c_mot without momentum 270/.53, belief 202/0.
  - The motion fraction at σ* is .2-2%, so the σ* gain is not the motion term. Unpaired, about 1 SE.
- **Belief arm:** fails everywhere. The step scales as Δμ²/σ_b², so the motion decays to the initial kick and the rank goes to 1.
- **Meaning:** the motion probe only measures ∇J along v, i.e. the ⟨∇J,v⟩ object, and needs an old critic accurate to O(lr). Transverse information still needs sampling.
