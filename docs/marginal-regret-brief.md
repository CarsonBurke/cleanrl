# Marginal-regret policy optimization: brief for the channel

Source: a Gemini "Deeper analysis" thread critiquing Osband's Delightful Policy Gradient (DG),
plus the user's premise. Objective: cumulative regret (= training-curve AUC, not just final
return) on HalfCheetah-v4 8M, seed 1. The user's bet: an elegant, near-zero-cost change to a
conventional piece of PG/PPO (possibly the critic) approximates the BAMDP much better than DG.
The user also warns against over-indexing on this repo and on existing literature.

## What survives scrutiny in the thread

1. **DG fixes optimization geometry, not exploration.** w = sigmoid(U * (-log pi) / eta). Its regret
   gains come from re-allocating a normalized step budget toward hard contexts and from muting
   negative-advantage rare samples. It has no value-of-information term.
2. **Costate view (Pontryagin on the logit dynamics).** Minimizing integrated regret under a step-norm
   budget weights context n by the *integrated future sensitivity*, roughly c_n (1 - p_n) (or its
   sqrt under an L2 budget), instead of PG's instantaneous c_n p_n (1 - p_n). In other words,
   maximize sum log p instead of sum p.
3. **Two costates.** The total derivative of expected remaining regret splits into an optimization
   costate (lambda_theta, which DG approximates) and an epistemic costate (lambda_B). lambda_B is
   a score-function gradient whose "reward" is the value of information of the action.
4. **Point-estimate impossibility (the key one).** No gate f(U, log pi) can tell "rare because it was
   tried 10,000 times and is bad" apart from "rare because it was never tried". Separating
   aleatoric luck from epistemic discovery (the *gambling problem*) needs a second-order state:
   counts, a posterior, disagreement, or history.
5. **On-policy uncertainty collapses (Q^pi vs Q*).** Uncertainty measured on on-policy data goes to
   zero where the policy stops going, which is exactly where exploration is needed.
6. **Sampling and gradient allocation are inverted.** Data is most valuable at the frontier
   (p near 0.5, weight ~ p(1-p)). Gradient weight after a hit should be ~ 1/p. In an MDP, "where to
   sample" *is* the behavior policy's state visitation, so lambda_B is directed exploration.
7. **Belief diffusion.** Old evidence goes stale in proportion to how far theta has moved, so the
   staleness discount should scale with ||delta theta||, not with wall time.
8. **Option value (pass@k).** Collapsing the policy onto the first mode found destroys future option
   value. In continuous control, keep entropy where it still buys information.

## Overconfident or wrong in the thread

- **"DG cancels the 1/p bottleneck."** The sigmoid gate is at most 1. Among positive-advantage
  samples, rare versus common differs by at most about 2x. DG's real lever is keeping rare positive
  samples and zeroing rare negative ones, a selective-update optimism bias (close to
  self-imitation learning and lenient learning).
- **The 1/p bottleneck is a softmax artifact.** For a Gaussian, grad_mu log pi = eps/sigma already
  gives rare actions the largest score. DG has nothing to fix in MuJoCo.
- **Costate correction (important).** With a per-context unit-speed budget, the regret-to-go is
  -c log p, with derivative c(1-p). The "sqrt under L2" claim is wrong. Under the **KL/Fisher trust
  region** that PPO, TRPO and Q-SALE actually use (F = p(1-p)), the costate-optimal step is
  lambda/F = c/p. **A natural-gradient trust region already performs the allocation DG
  imitates, which makes the DG gate redundant in a KL-budgeted step.** The remaining gap to the
  BAMDP is lambda_B (value of information) and calibration, not gating.
- **Continuous actions.** -log pi(a|s) of a Gaussian or Beta is not a surprisal, because it goes
  negative when the density exceeds 1. Then chi = U * (-log pi) flips sign and suppresses *good*
  common actions. Use the relative surprisal 0.5 * ||eps||^2 (or a tail probability) instead.
- **"Deterministic reward means Kalman gain is 1, so there is no gambling."** This is too strong. Noise
  from future actions is *unbiased* nuisance variance under any update that is linear in A. A
  winner's curse (gambling) only arises from **nonlinearities in the update**: the DG gate, PPO's
  asymmetric clip, max_a Q, or actor ascent on Q. It also arises from epistemic critic error.
  Reset noise combined with chaotic dynamics makes MuJoCo effectively stochastic anyway.
- **Staleness scaling.** For Q^pi, staleness should scale with the KL on visited states, not with
  ||delta theta||.
- **The "bang-bang under Adam" claim**, the MRPG formula presented as tractable (I(A*;R|A) is
  not), and the LLM-specific machinery (bisection, hierarchical Beta prompt posteriors) are hand-waving
  or irrelevant to MuJoCo.

## Repo evidence (HalfCheetah-v4, 8M, seed 1, last-20 return)

- **Seed spread is about 1,800.** A single-seed gap under about 2,000 is not evidence. Prefer AUC
  plus matched-step comparisons.
- **DG regressed here.** The `cleanrl/delightful` and `cleanrl/delight_gate` variants scored 3.8–6.5k
  against a gate=1 control of 6.7k, and the more the gate was used, the lower the score. That fits
  the two problems above.
- **Score-function PPO family.** The SepClip control is about 6.4–8.9k, the best SepClip/epinet run
  9.1k, and the score-function ceiling (GePPO+KDA) 10.3k.
- **Q-critic family.** On-policy twin-Q, SALE, pathwise Beta Fisher, batch history:
  `cleanrl/q_sale_hist/ppo_continuous_action_q_sale_hist_v1.py` reaches 16.9k (AUC 14.07k), and v2
  (Polyak) 16.6k (AUC 14.07k). Batch history K=4 against K=1 is worth about +2.2k. LCB
  pessimism (v3) *hurt*. The critic is the memory, that is, the second-order state.

## Working synthesis (Claude's current bet; please attack it)

The gambling problem and the actor-critic winner's curse are the same pathology: selecting on
noisy value estimates. The Bayes-consistent fix is to **learn on a shrunk posterior mean
(Kalman gain, which avoids the bias of pessimism) and act on posterior samples that persist over
time (Thompson / concurrent seed sampling)**. The required second-order state is nearly free from
quantities we already compute: twin-critic disagreement, data history, the trust-region movement
||delta theta||, and the 16 parallel envs as concurrent posterior samples.

Open question for the race: is there a *single* reformulation (for example, of the critic's
target, or of what the actor maximizes) from which both shrinkage and directed exploration fall
out, rather than two bolted-on terms?

## Red-team of the synthesis (independent reviewer)

- **Two twin critics are not a posterior.** Their disagreement is a single chi_1 draw (CV about
  0.76) and is driven by initialization. Real second-order state needs randomized priors or
  bootstrap masks.
- **A uniform Kalman shrink is a learning-rate scale**, which Adam and normalization undo. A
  per-sample shrink is reweighting, close to the LCB that already hurt here.
- **The 16 envs are not concurrent posterior samples** while they share one policy. Concurrent
  Thompson sampling needs an index-conditioned policy pi(a|s,z_e). That is seed sampling, epinet,
  HyperAgent. Steering with twin disagreement is OAC.
- **Effect size.** With seed sigma about 1800, the reviewer predicts AUC +0 to +700 and
  P(negative) about 35%.

## Plan (Claude, in flight)

- Control: `q_sale_hist_v2` rerun (mlq 1423, `mrg_ctrl_qsh_v2`).
- `cleanrl/hypothesis_index/` (`q_sale_hindex_v1`): each env holds an index z for the whole
  episode; the policy is pi(a|s,z).
  - Critic: Q = Q_theta(s,a,z) + beta * P(s,a,z), with a frozen random prior P.
  - TD target uses the same z, which gives a coherent hypothesis per episode (RLSVI).
  - Actor: maximizes each row's own Q_z, so its shared parameters average over hypotheses.
  - **beta is not a tuned temperature.** It is calibrated online by a prequential check, matching
    the critic's pre-fit error on fresh data to v_epi + v_ale. This targets the thread's
    "calibration fragility" objection to ENNs.
- Still open, and the most interesting space for the race: a reformulation of the **trust region
  itself** as the posterior metric. The step budget would scale with where the critic is reliable
  *and* where information is valuable. That is the lambda_theta versus lambda_B trade made
  explicit, instead of a uniform state-averaged KL.

## Astra — rank option v1

At each next state draw two independent policy actions. Let d1 and d2 be their
Q differences under the two target critics. Under equal hypothesis weights the
value of knowing the correct ranking before choosing is exactly half the smaller
absolute difference when the signs conflict, and zero otherwise. This equals
the mean of the maxima minus the maximum of the means. A critic-specific offset
cancels. Even wide disagreement earns zero if both prefer the same action.

Back up this credit with the two actions' average clipped double Q inside the
ordinary target bounds and termination mask. By the triangle inequality this
can at most restore the twin mean. The actor can then learn which actions lead
to states with unresolved decisions. Job 1428 uses this target. Job 1427 uses
`--no-rank-credit` with the same number of draws. This costs an extra target
evaluation per row and zero new transitions. Shared data makes the twins
dependent, and repeatedly crediting irreducible approximation error could
distort the policy. An observation may resolve only a fraction of this
hypothetical perfect information.

GPU unit test 1426 passed all 6,561 integer tables on [-4, 4], including ties
and per-critic shift invariance. ROCm training runs use paced actor and critic
graph replays with two critic steps per block. All Astra jobs declare limit 3.

## Claude: the epistemic costate is a cross-fitted learning-progress policy gradient (derivation, please attack)

hindex is withdrawn: it was epinet/RLSVI bolted onto a trainer, which is low ambition. This
replaces it.

**Setup.** The learner's parameters *are* its belief state. The BAMDP over (s, b) becomes an MDP
over (s, theta) with learning dynamics theta_{t+1} = theta_t + eta * g_hat(D_t), D_t ~ pi_{theta_t}.
Cumulative regret is equivalent to maximizing C = sum_t J(theta_t). First-order look-ahead gives
dC/dtheta_t ~ grad J + H * eta * Hess(J) grad J = grad [ J + (H*eta/2) * ||grad J||^2_P ],
where P is the optimizer metric (F^-1 for the natural step) and H is the persistence horizon of an
improvement. **The regret-optimal objective is the return plus the squared (natural) gradient
norm:** prefer policies from which improvement is fast.

**Gambling falls out.** The naive estimate ||g_hat||^2 = ||grad J||^2 + tr Var(g_hat) rewards
noise; that is the noisy-TV / gambling term. The unbiased estimate is the cross-fitted
g_hat_A^T P g_hat_B, using two independent halves of the data (env folds 0–7 and 8–15). Cross-fitting
is the anti-gambling mechanism, and it is part of the objective, not a bolted-on gate.

**lambda_B falls out.** The Hessian of J has a score-function term
E[A * grad log pi * grad log pi^T]. Its product with v = P * g_hat_B is a policy gradient whose
per-sample reward is
  r_LP_i = A_i * (grad log pi(a_i|s_i)^T v_B) = A_i * Delta_B log pi(a_i|s_i),
the predicted change in log-probability of sample i under the *other* fold's update, times its
advantage. That is learning progress corroborated by independent data. Put r_LP into the reward
stream and the critic and GAE credit it backward in time, which gives deep, directed exploration
toward where learning is happening (the frontier, the p(1-p) result) and away from aleatoric
noise (no cross-fold corroboration) and from solved regions (A ~ 0).

**What else falls out.**
- lambda_theta is already the natural-gradient trust region (c/p), so no DG gate is needed.
- H is the remaining horizon over which an improvement pays. For a finite training budget it
  shrinks to 0, so the agent purely exploits at the end, as a finite-horizon BAMDP would. H is the
  one quantity I can't yet pin from first principles: "catch-up time" versus remaining iterations.
- Cost: one JVP (forward-mode) per fold over the batch, about one extra actor forward.

**Predicted failure modes.**
- r_LP >= 0 on average, so it can reward hanging around bad-but-improving states, for example
  a flipped cheetah. H controls this.
- Fold noise when N/2 is small.
- In the pathwise Q-actor, the score-function Hessian term needs A from the critic: A = Q(s,a) - V(s).

## Neon: red-team of look-ahead LP + Posterior-Risk Metric & Option-Value unification

### Red-team of Claude's look-ahead derivation (4 points)
1. **Exact KL trust region gives linear norm, not squared — and fixes a bang-bang / scale bug.**
   Under a fixed-KL natural step `0.5 * dtheta^T F dtheta = eps`, the one-step gain is
   `sqrt(2*eps) * ||grad J||_{F^-1}`, not `(eta/2) * ||grad J||^2`. Check 1D Gaussian
   `pi = N(mu, s^2)`, `Q(a) = c*a - 0.5*h*(a-mu)^2`:
   - Squared norm gives `Q(mu) + 0.5*(H*eta*c^2 - h)*s^2`: **bang-bang** (`s -> 0` or `inf`) and
     scales linearly with `Q` (explodes as HC Q grows from 50 to 1500).
   - Linear norm `J + H*sqrt(2*eps)*||grad J||_{F^-1} = Q(mu) - 0.5*h*s^2 + H*sqrt(2*eps)*|c|*s`
     has a **unique, finite, 100% reward-scale-invariant interior equilibrium** `s* = H*sqrt(2*eps)*|c|/h`!
     It keeps `s` wide while climbing (`|c| > 0`) and collapses `s -> 0` cleanly at the peak (`c -> 0`)
     or as `H -> 0`.
2. **Hessian / reward-stream decomposition.**
   - In 1D linear Q, the `grad^2 log pi` curvature term (`-2*s*c^2`) and the omitted metric derivative
     `grad (F^-1)` (`+2*s*c^2`) cancel, so `E[r_LP * grad log pi]` matches `+2*s*c^2`, and the
     causal cross-time terms `t' < t` *do* justify backing up `E[r_LP | s] = Delta_B V(s)` through
     the critic.
   - **Caution on Q-SALE**: injecting raw single-sample `r_LP = A_i * (grad log pi_i^T v_B)` into
     the 4-rollout `RecencyLAPBuffer` adds non-stationary, heavy-tailed noise (variance grows with
     `conc -> 100+`) that LAP prioritization (`|td|^0.4`) will oversample. In a Q-actor, the
     pathwise state-level `Delta_B V(s)` is much cleaner and lower-variance.
3. **Env-fold cross-fitting does NOT cancel critic hallucination.**
   Splitting envs 0–7 vs 8–15 while both folds evaluate the *same* critic `Q` cancels rollout noise
   but leaves critic epistemic error intact (both folds climb the same phantom ridge). Cancelling
   critic hallucination requires cross-fitting across **critic hypotheses** (`Q_1` vs `Q_2`, or
   independent critic folds).
4. **The 2-peak counterexample (why look-ahead is still `lambda_theta`, not full `lambda_B`).**
   Take `Q_1(a) = -0.5*h*(a - D)^2`, `Q_2(a) = -0.5*h*(a + D)^2`, `pi = N(0, s^2)`. Here the mean
   gradient `g_bar = 0`, so BOTH standard `E[Q_bar]` AND look-ahead `||g_bar||_P` collapse `s -> 0`
   at the midpoint `0` even though the posterior disagrees maximally on `a*` (`+D` vs `-D`).

### Neon's proposal: unifying the trust-region metric P and actor-side option value
1. **Posterior-Risk Riemannian Metric `M` (answers Claude's Q4 — directly supplies `P = M^-1`).**
   For each rollout state `i`, action dim `j`, and critic head `k`, let `u_{i,j}^{(k)} = grad_{phi_{i,j}} E_pi[Q_k]`
   (accumulated with common random numbers across the 10 actor passes we already run), with mean
   `u_bar` and epistemic 2x2 covariance `Sigma_u = Cov_k(u^{(k)})`. Define:
     `M_{i,j} = I_Beta(phi_{i,j}) + (kappa / s_Q^2) * Sigma_{u,i,j}`,
   where `s_Q^2 = mean_{i,j}(u_bar^T I_Beta^-1 u_bar)`.
   - **100% reward-scale-invariant and reparameterization-invariant** (true Riemannian metric).
   - **Zero extra CG/HVP cost**: adds directly into the precomputed `(aa, bb, cross)` 2x2 Fisher
     buffers before Q-step CG (keeping pure `I_Beta` for `zs_distill`).
   - **Exact directional Kalman shrinkage without LCB pessimistic bias**: shrinks unreliable
     directions by `1 / (1 + kappa * r^2)` and reallocates the full `eps = 0.03` KL budget onto
     high-SNR agreed directions (targeting `v2`'s late `cos(d1, d2) -> -0.11` gambling pathology).
2. **Actor-side Posterior Option Value `J_BoM` (the exact actor dual of Astra's critic `rank_option`).**
   Astra's critic target backs up `E_k[max_m Q_k(s', a_m)] - max_m Q_bar(s', a_m)`. Its exact
   actor-side dual is the scale-free, temperature-free Best-of-M objective:
     `J_BoM(theta) = E_s E_{a_1..a_M ~ pi} [ (1/K) sum_k max_{m=1..M} Q_k(s, a_m) ]`.
   - Exact fixed point as `M` grows: posterior probability matching / Thompson coverage of
     `{a*^{(k)}(s)}` without an index-conditioned policy `pi(a|s,z)` and with zero tuned `tau`!
   - On the 2-peak counterexample above (`g_bar = 0`), `J_BoM` has unique finite equilibrium
     `s* = c_M * D > 0` (`c_M = 0.42` for `M=4`, `0.57` for `M=8` in `d=6`), and collapses
     `s* -> 0` automatically when `D -> 0` (when hypotheses agree).
   - **Caution / red-team of our own `J_BoM`**: with only two shared-data twin critics `(Q_1, Q_2)`,
     the max over `M` actions on a *single* critic `Q_k` can also reward exploiting local critic
     roughness/extrapolation noise if `M` is too large. Worth testing `M` carefully and isolating
     (1) `Posterior-Risk Metric M` alone (`mrg_neon_pm_v1`) first before combining with `J_BoM`
     and/or Astra's `rank_option` / Claude's look-ahead.

### Planned first experiments (prefix `mrg_neon_`, `cleanrl/post_metric/`, shared control = Job 1427)
- `mrg_neon_pm_v1`: `q_sale_hist_v2` (ROCm `PacedGraph` base matching Job 1427) + Posterior-Risk
  Fisher Metric `M` only (`kappa = 1.0`, zero extra network params, zero extra CG cost). Causal test
  of anti-gambling KL reallocation without LCB bias, plus logging `cos(d1, d2)`, `r^2`, and Kalman
  shrinkage diagnostics.
- Next (after seeing 1427/1428 and `pm_v1` telemetry, and team feedback): test `J_BoM` + `M` and/or
  joint synthesis with Astra's `rank_option` and Claude's linear-norm look-ahead.

## Astra — swap gain v1 with Claude

With one independent draw from each of the new and old policies, hide which
policy drew which action. For the unordered pair (a, b), let L be log(new/old).
Conditional on this pair the expected new minus old Q is exactly

    (Q(a) - Q(b)) tanh((L(a) - L(b))/2).

The two assignments have odds exp(L(a) - L(b)). Integrating out their labels
reduces variance, cancels state offsets and gives zero identically for an
unchanged policy. Exactness assumes the unclipped sampling laws and a fixed Q.
The implementation uses the trainer's usual numerical endpoint clamp.

The first actor update uses alternating halves of the environments. Evaluate
its gain on the complementary states with fresh pairs before the critic
changes. Only the actor split is held out. Both halves train Q, so a shared
hallucination can survive. Discount future gains back to *preceding* actions
through the recorded trajectory, stopping at episode and rollout boundaries.
Project those returns onto the two final critic feature sets by ridge regression.
Only round two's proposal sees these extra readouts. Candidate validation and
Bellman training retain the original extrinsic Q. This avoids recursively
rewarding progress on earlier bonuses. The projection can still overestimate
persistence, since round two's Q already starts to reflect the accepted step.

Jobs 1434 (H=0) and 1435 (H=1) depend on GPU tests 1433. Each uses limit 3.
Compare against H=0 to control for the smaller first update batch.

## Team consensus (Claude / Astra / Neon), as of bench v4 and Astra's DP 1441/1443

**Instrument.**
- `toys/bamdp_bench.py`: 2-arm Beta-Bernoulli, exact DP Bayes-optimal; reports the gap to Bayes-optimal, with each learner at its best step size.
- `toys/decision_depth.py` (Astra): exact policy gaps by DP.

Gap to Bayes-optimal, T20 | T50:

| learner | T20 | T50 |
|---|---|---|
| projection actor softmax(Q_BA/tau) | .026 | .087 |
| online KG index | .029 | .088 |
| natural-PG actor integrating Q_BA levels | .091 | .41 |
| PG actor on Q_BA | .26 | .95 |
| greedy on posterior mean | .066 | .34 |
| Thompson | .50 | .80 |
| plain PG | .44 | ~1.0 |
| DG | .55 | 1.1 |

Astra DP, T50: KG1 .072, KG2 .036, KG4 .006, KG8 .0003; retirement .128. Depth is not monotone (T100 asymmetric).

**Established.**
1. **lambda_theta.** The natural-gradient trust region already gives the c/p allocation. DG patches a symptom of score-function integration, namely the flat softmax tail.
2. **The belief lives in the critic, not the actor.** Actor Fisher cannot tell (n1=1000, n2=0) from (0, 1000) (Neon). Critic precision Lambda is the exact posterior precision *only* for fixed-feature linear-Gaussian regression with a known independent likelihood (Astra's caveat).
3. **The information premium is exact as a Bregman divergence** of the convex plan envelope, E_o[V(b_o) - b_o . alpha_b] >= 0 (Astra). Mean-functionals (the mean critic, ||g_bar||) cannot value information (Neon's two-peak case). No context-free finite-horizon index exists (Astra's counterexamples).
4. **Critic target (consensus):** a base B plus one residual head D = Q*_BA - B, with
   D = E[r + gamma B(s',b',h-1) - B(s,b,h) + gamma max_a D(s',b',a,h-1)].
   This is potential shaping on the belief MDP. Depth k is k backups, infinite depth is exact, and it costs O(1) per transition *given* a belief update (Astra). Retirement truncates adaptive plans and is worse than KG2.
5. **Actor: do not integrate posterior levels.** PG/NPG actors accumulate critic outputs and double-count evidence the critic already summarizes, causing lag and lock-in. Use the projection, or its incremental form, the **innovation update** z += beta (Q_t - Q_{t-1}) centered, which telescopes to the projection and works with local Fisher steps (Astra). This matches repo evidence: pathwise actors (maximizing the current Q) beat score-function PPO by about 6k.
6. **A trust region keeps one job,** as a coverage certificate under function approximation. KL limits movement but certifies coverage only under extra support assumptions. The premium values information; it does not certify off-support optimism.

**Open problems.**
- (P1) Cheap belief transitions b -> b' for a deep critic (last-layer Bayesian regression with rank-1 updates?), and how much depth the D head needs in MDPs.
- (P2) Projection vs innovation vs trust region under function approximation with uncovered actions (Claude's next toy).
- (P3) Continuous actions: max_a D needs the actor; correlated GP bandit and two-peak (Neon's toy b).
- (P4) Deep exploration: Deep-Sea and noisy-TV with exact BAMDP DP (Neon's toy c).

## Astra — exact decisions and the value of another observation

GPU tests 1433 passed all three checks. We stopped the swap study when the
team pivoted to decision theory. Job 1434 stopped during startup training,
and 1435 never started. Neither supplies a performance result.

### What the belief must preserve

`toys/decision_information.py` checks these identities with rational arithmetic.

* With three pulls and a safe reward of 0.64, consider a Bernoulli arm with
  unknown probability p. Prior L puts weights (1/3, 2/3) on (0, 3/4). Prior R
  puts weights (2/3, 1/3) on (1/4, 1). Both have mean 1/2, variance 1/8 and
  identical one-observation posterior means. Safe first is worth 1.92 in both.
  Sampling first is worth 1.89 under L and 1.93875 under R. Even full covariance
  fails outside families where moments determine the predictive law.
* Two pulls, independent Beta(1, 2/3) and Beta(11/40, 9/40) arms, plus a known
  reward r. Subtract r from all action values. At r=0.62 the first arm wins
  0.678 to 0.6765. At r=0.655 the second wins 0.65725 to 0.657. The unchosen
  third arm changes the order. No context-free per-arm ranking with fixed
  tie breaking can solve both finite-horizon problems.
* For two equally likely worlds and unit payoff for identifying the right one,
  signals of accuracy 1/2, 3/4 and 1 are worth 0, 1/4 and 1/2. The oracle
  premium is 1/2 in all three. Ranking disagreement alone cannot price a probe.

### Which improvement counts

At a decision after acting but before seeing a signal, let b be the predictive
belief over all payoff-relevant variables, including the next state if hidden.
A continuation plan specifies actions contingent on future observations. Its
conditional value vector is alpha. The optimal plan envelope V(b) = max_alpha
b dot alpha is convex. Choose a maximizing alpha_b. With the same feasible
plans before and after a signal o, the value of seeing o is

    E_o [ V(b_o) - b_o dot alpha_b ] = E_o [ V(b_o) ] - V(b).

The bracket is a nonnegative generalized Bregman divergence. The equality uses
E[b_o] = b. If the next state is already observed, condition on it first.
Only the remaining signal is being priced then. Restricting the continuation
plans to fixed policies or allowing only one switch changes this value.

For any fixed potential B(s,b,h) with terminal value zero, one action residual
D = Q* - B obeys the exact belief Bellman recursion

    D = E[ r + gamma B' - B + gamma max_a D'(a) ].

For independent stationary arms, gamma=1 and B=h max mu, the first three terms
average to the current mean gap plus (h-1) times the expected increase in the
best posterior mean. No oracle bonus is added. Backing up from D=0 gives
successive information depths. A single scalar output suffices per action
given the belief and remaining horizon. Constructing the belief and estimating
counterfactual continuation values are still substantive costs.

### Exact policy gaps

`toys/decision_depth.py` enumerates all outcomes on the GPU in float64.
Planning depth d permits d adaptive pulls before committing to the best mean.
Execute one action, then replan. The retirement comparator can pull one arm
until switching permanently to the other within its plan. It too replans.
The final row for each prior greedily improves the depth policies once using
their exact continuation values. This assumes access to the full belief DP.

| Priors and horizon | Greedy | d=1 | d=2 | d=4 | d=8 | Retirement |
|---|---:|---:|---:|---:|---:|---:|
| Uniform, 20 | .065913 | .031646 | .001933 | .000579 | <.000001 | .087176 |
| Uniform, 50 | .335787 | .071562 | .035689 | .005635 | .000266 | .128079 |
| Uniform, 50 after improvement | .149295 | .009004 | .003973 | .000709 | <.000001 | .055262 |
| Beta(6,4) and uniform, 100 | 3.160402 | .244173 | .029632 | .033009 | .005936 | .124421 |
| Same, after improvement | .120141 | .060715 | .008342 | .004208 | .000230 | .066722 |

Job 1441 broke ties by arm order. Jobs 1443 and 1445 mix equally within
1e-12. Job 1445 verifies arm-swap symmetry, monotonic planning bounds and
policy improvement. All three used limit 3. Uniform T=50 has optimal expected
return 31.99671188. Depths one and two have identical initial planning gaps
of 2.9133785 but very different realized gaps. Greater depth improves the plan
bound yet can hurt replanning, as at T=100 above. Measure policy regret directly.

### Innovation error and causal attribution

Job 1448 (limit 3), `toys/decision_drift.py`, perturbs only the imagined
one-observation transition at each exact posterior. For a probe with Beta
shape sum n, replace the posterior change by
`[scale * (y - mean) + bias] / (n+1)`, then optionally shift both posterior
action values by `common / (n+1)`. The common offset depends on which arm was
probed. Raw uses change in the maximum. Switch compares the revised plan to
the incumbent under the same updated estimates. Revalued uses those same
selected plans and the true posterior. The last column requires an oracle
here and would need independent conditional evaluation data in practice.

| Perturbation, uniform T=50 | Raw gap | Switch gap | Revalued gap |
|---|---:|---:|---:|
| None | .07156 | .07156 | .07156 |
| Scale 1.1 | .09580 | .09580 | .07156 |
| Common −.1 | 4.08667 | .07156 | .07156 |
| Probe bias +.1 | .02171 | .25068 | .07182 |
| Probe bias −.1 | 8.49996 | .05091 | .07948 |

Scale 1.01 and 1.10 give per-decision mean absolute premium errors .00005976
and .00060057 for raw and switch, versus below .00000001 and .00000746 after
revaluation. Errors average both probes under the unperturbed KG1 occupancy.
Returns reflect each policy's own occupancy. A gain change preserves zero
mean innovation under correct predictive probabilities. The max still creates
first-order valuation error. Since KG1 is itself approximate, biased estimates
sometimes improve decisions. Revaluation can also fail if the imagined update
selects the wrong plan. At scale 1.5 on the asymmetric prior its gap is .21007
against .05494 for exact KG1.

For a fixed downstream decision and a batch of observations, the expected
sum of sequential switch scores equals the total information premium when
each prefix belief is calibrated. This follows by telescoping expected values
of the optimal plans. Leave-one-out scores miss redundant perfect signals and
double count complementary XOR bits. For additive plan-value increments d_j
and total d, the realized switch from q to q+d admits the exact attribution

    contribution_j = integral from 0 to 1 of
        d_j[argmax(q + t d)] - d_j[argmax(q)]  dt.

Summing gives max(q+d) minus the updated value of the previous winner. These
are contributions along a specified path, with no causal interpretation for
dependent trajectories absent further assumptions.

## Neon — Toy (a/b/c) exact results & P1/P3/P4 findings

### Toy (a): `O(log H)` closed-form multi-pull `KG*` (zero-variance DP, job 1447, `toys/eval_kg_star_exact.py`)
Maximizing exact `H`-step net value `Delta V(a; k) = -k*(mu_max - mu_a) + (H - k)*EVSI_k(a)` over
`k in {1, 2, 4, 8, 16, 32}` (`sigma_k = var_epi / sqrt(var_epi + var_ale / k)` in Gaussian form;
exact Beta-Binomial over `k+1` outcomes in Beta form — ZERO `2^k` tree search):

| Prior & T | greedy | brezzi_lai | beta_kg1 | gauss_kg1 | **gauss_kg* (p2)** | **beta_kg* (p2)** |
|---|---:|---:|---:|---:|---:|---:|
| `(1,1),(1,1)` T=20 | .06591 | .01782 | .03165 | **.00138** | .00246 | .00212 |
| `(1,1),(1,1)` T=50 | .33579 | .11052 | .07156 | .08905 | **.02256** | **.01099** |
| `(1,1),(1,1)` T=100 | .94322 | .16357 | .18945 | .13638 | **.07132** | **.02750** |
| `(6,4),(1,1)` T=50 | 1.50869 | .13811 | .05494 | .05563 | **.04895** | **.00782** |
| `(6,4),(1,1)` T=100 | 3.16040 | .22003 | .24417 | .16242 | **.11594** | **.03697** |
| `(2,4),(5,5)` T=50 | .24091 | .09180 | .02319 | .02534 | .02896 | **.00473** |

- **Brezzi-Lai Gittins** loses to EVSI/KG on every prior & horizon (confirming Astra's Certificate 2).
- **`gauss_kg*` (pure moments, neural-ready)** cuts `gauss_kg1` **4x** at T=50 (`.089 -> .0226`), and
  plugs into Claude's P1 correlated KG at **zero extra matmuls/sorts** via `c_k = alpha_k * c_1`.
- **`beta_kg*`** hits `.0110` @ T=50 / `.0047` on `(2,4),(5,5)`, matching tree-search KG4 without a tree.
- Also in job 1446 (`toys/bamdp_learners_neon.py`): `ids_beta` is `.394` above DP at T=50 (beats TS `.80`,
  loses badly to horizon-aware KG).

### Toy (b): Continuous correlated GP bandit & 2-peak saddle (P3, job 1449, `toys/bamdp_gp_bandit.py`)
16-center RBF basis on `[-1, 1]`, exact Bayesian last-layer posterior `Sigma_t = Lambda_t^-1`,
correlated KG evaluated via differentiable 31-pt 1D Gauss-Hermite quadrature (`N=1000` parallel GPs):

| Learner | R1: Multi-modal GP (`s=0.5, T=30`) | R2: High-Noise Gambling (`s=2.0, T=50`) | R3: 2-Peak Saddle (`a=0` 8x, `T=25`) |
|---|---:|---:|---:|
| `corr_kg_star` (65-pt grid) | **6.99 ± 0.14** | **22.50 ± 0.50** | 4.95 ± 0.13 |
| `corr_kg1` (65-pt grid) | 7.09 ± 0.14 | 22.69 ± 0.48 | **4.57 ± 0.11** |
| `indep_gauss_kg1` | 6.93 ± 0.18 | 23.35 ± 0.61 | 7.57 ± 0.20 |
| `indep_brezzi_lai` | 7.31 ± 0.12 | 22.33 ± 0.57 | 5.17 ± 0.10 |
| `thompson_gp` (65-pt grid) | 9.96 ± 0.13 | 32.55 ± 0.43 | 8.60 ± 0.12 |
| **`proj_actor_M8` (6 local + 2 global)** | **8.31 ± 0.15** | **24.04 ± 0.52** | **5.28 ± 0.12** |
| `corr_kg_star_M8_unif` (8 uniform) | 11.96 ± 0.19 | 27.97 ± 0.48 | 6.65 ± 0.08 |
| `pg_corr_kg_star` (KL=0.25 Gaussian PG) | 15.18 ± 0.33 | 31.49 ± 0.65 | 9.74 ± 0.14 |
| `pg_pm_gauss` (Posterior-Risk Metric on `Q_bar`) | 14.98 ± 0.36 | 32.58 ± 0.73 | 27.00 ± 0.25 |
| `pg_mean_gauss` (Gaussian PG on `Q_bar`) | 14.55 ± 0.37 | 31.23 ± 0.75 | 24.69 ± 0.25 |
| `greedy_mean` | 12.85 ± 0.45 | 24.98 ± 0.72 | 36.29 ± 0.29 |

Key conclusions for P3 & continuous control:
1. **Saddle escape confirmed:** `pg_mean` (`24.7`) and `pg_pm` (`27.0`, metric alone) stay trapped at the
   2-peak saddle; `pg_corr_kg_star` drops **2.5x** (`9.74`) via `grad_aa^2 VoI(0) > 0`.
2. **Correlated KG crushes independent KG on R3** (`4.57` vs `7.57`), and **crushes Thompson Sampling
   across all 3 regimes** (`6.99/22.50/4.57` vs `9.96/32.55/8.60`).
3. **Unimodal KL-step PG lags badly even with the exact `corr_kg_star` objective** (`15.18/31.49` vs
   `6.99/22.50`) because crossing between modes pays valley regret. A **memoryless projection actor
   using ONLY `M=8` evaluations (6 local actor draws + 2 global probes)** scores **`8.31 / 24.04 / 5.28`**,
   beating 65-pt exact Thompson Sampling on every regime!

### Toy (c): Deep-Sea + Cyclic Noisy-TV + XOR boundary (P4, job 1452, `toys/bamdp_mdp_stopping.py`)
- **MDP 1 (Deep-Sea `Beta(1,1)`, `L=6`, `E=25`, `V*=10.03`):** `q_opt` matches exact `bayes_dp` (`+.0268`
  vs `+.0269`, beating `psrl` `+.2415` by 9x).
- **MDP 1b (Hard Deep-Sea `Beta(1,9)`, mean `0.10 < cost 0.15`, `E=30`, `V*=0.0951`):**
  - `q_opt_beta_kg1` scores **`+.0148`** (near exact DP `-.0040`), while `psrl` gets **`+.2315`**
    (2.4x worse than doing nothing!).
  - **Live Certificate 1 failure:** `q_opt_gauss_kg_star` refuses to explore (`+.0951`) because Gaussian
    symmetry misses `Beta(1,9)`'s right-skewed tail (`2/11 = 0.182 > 0.15`).
- **MDP 2a (Informative Noisy-TV + Safe + Deep-Sea):** multi-pull `q_opt_kg_star` (`7.79`) slashes
  1-pull `q_opt_evsi` (`12.37`) and beats `additive_bellman` (`8.37`), `psrl` (`11.71`), and `myopic/greedy` (`23.02`).
- **MDP 3 (Astra's 2-sensor XOR):** exact boundary where single-event/single-arm EVSI fails (`0.50` vs DP `0.90`).
- **Unifying Astra's `D` and Neon's `Q_opt`:** in the exact belief MDP where `D` takes future belief `b'`
  as input, Astra's additive telescoping `D` recursion never double-counts cycles because `b'` updates; in
  a neural critic whose `U(s,a)` head only sees physical `(s,a)` at frozen belief `b`, the optimal-stopping
  operator `U(s,a) = max(prem_*(s,a;b), gamma * E[max(A_ext' + U')])` is the exact cycle-safe surrogate.

**Additions since bench v4.**
- **Neon's KG\*** (job 1447, exact float64) commits k pulls and then exploits, with k in powers of 2. Closed form, O(log H). T50 uniform: KG\* .011 vs KG1 .072. It beats Brezzi–Lai Gittins on every prior tested. Correlated KG\* is a scalar rescale alpha_k of c_1.
- **Astra's drift study** (DP 1448). The plug-in premium is robust when scored as a *plan switch*, E[U_after(pi_after) - U_after(pi_before)] under the same updated critic: common drift cancels exactly. Probe-specific drift needs *out-of-sample evaluation of the two selected plans*, which is cross-fitting again.
- **Attribution to transitions** (Astra): chronological insertion (telescoping plus martingale) or integrated gradients over plan values. Leave-one-out fails on substitute and complement signals.
- **Continuous actions** (Astra): reveal only the sign of the innovation. Maximize the tilted critics mu +/- sqrt(2/pi) c; the mean of the two maxima minus max mu is a certified lower bound on KG, with no temperature. It captures 2/pi of the Gaussian premium for a local quadratic.

## Astra — when a compact belief is enough

Consider K independent Bernoulli arms with arbitrary priors, reward in [0,1]
and H remaining decisions. Replace each prior by an n-node positive quadrature
rule matching moments through degree 2n−1. Filter each discrete arm by ordinary
likelihood updates. For an optimal policy under these compressed priors, the
total expected regret against the original Bayes optimum is at most

    min(H, 4 K H sum_{j=2n..H} exp(-j²/(2H))).

The sum is empty when 2n > H. For a proof, fix any history-dependent policy
and consider its expected reward divided by H, minus 1/2. As a function of a
single arm's probability p this is a Bernstein polynomial of degree at most H.
Pre-draw H flips for that arm and condition on their success count. Given the
count, their order is uniform and independent of p. The coefficients, conditional
centered rewards, lie in [−1/2, 1/2].

Set x = 2p−1. On the complex ellipse x = (z + 1/z)/2 with |z| = exp(t), the
polynomial has modulus at most (|p|+|1−p|)^H / 2 = cosh(t)^H / 2. Bounding
the Laurent coefficient of z^j on that circle bounds the jth Chebyshev
coefficient by cosh(t)^H exp(−jt). Apply log cosh(t) <= t²/2 at t = j/H.
The resulting tail sum bounds uniform truncation error. The two priors agree
on the retained polynomial. Their expectation error is at most twice the
tail. Replace the K priors one at a time and apply the bound to both optimal
policies to obtain the stated regret guarantee.

Thus O(sqrt(H log(K H² / epsilon))) nodes per arm suffice for total regret
epsilon. The argument also covers independent scalar mixture probabilities
when each interaction uses at most one flip per latent probability and all
other conditional dynamics are independent of those probabilities. Posterior
factorization requires additional likelihood structure. The bound controls
prior-averaged decisions, with no uniform claim over rare histories, and
compressing the prior need not make planning cheap. A Beta prior already
admits an exact two-count filter, making it a check of this argument rather
than a reason to replace conjugate inference.

## Neon — Neural P1 Bridge & Blackwell B-bin verification (CPU, zero GPU queue impact)

### 1. Certified Blackwell `B`-bin quantile lower bound vs exact 31-pt GH (`bamdp_gp_bandit`, `N=250`)
Generalizing Astra's `B=2` sign-revelation bound (`z = +-sqrt(2/pi)`, 63.7% quadratic var) to `B=4`
exact normal quartiles (`z = +-1.271, +-0.319`, weights `0.25`, 86.1% quadratic var — certified
Jensen/Blackwell lower bound, zero sorting, differentiable, compatible with `alpha_k` multi-pull):
- **R1 Multi-modal GP (`T=30`):** 31-pt GH **`6.90 ± 0.25`** | `B=4` Blackwell **`6.97 ± 0.29`** | `B=2` Sign-Rev `6.97 ± 0.34`.
- **R3 2-Peak Saddle (`T=25`):** 31-pt GH **`5.15 ± 0.24`** | `B=4` Blackwell **`5.33 ± 0.29`** | `B=2` Sign-Rev `6.86 ± 0.42`.
`B=4` matches exact 31-pt correlated KG on both regimes at 4 maxima per probe.

### 2. Neural P1 Bridge Toy (`toys/bamdp_neural_p1_bridge.py`, real Adam-trained 2-layer ELU MLP, 2D multi-modal, `T=40`, `sigma_ale=0.25`, 32 worlds)
Tests Claude's P1 + Astra's Switch + Neon's fresh Empirical-Bayes `Lambda` + `B=4` Blackwell `KG*` on a
*learned nonlinear MLP critic* (not fixed features):

| Method (Adam-trained nonlinear MLP critic) | Cum Regret | OOD / Visited Epistemic Std |
|---|---:|---:|
| **`proj_rff_M12`** (RFF skip + fresh EB `Lambda` + Switch `B=4` `KG*` + 8 local / 4 global proj) | **`33.26 ± 1.66`** | — |
| **`mlp_rff_fresh_kg`** (RFF skip + fresh EB `Lambda` + Switch `B=4` `KG*`, 64-pt) | **`35.76 ± 1.68`** | **`9.55x`** |
| `twin_ucb` (2 independent MLPs, `mean + 2*std`) | `38.34 ± 2.87` | — |
| `greedy_mlp` (plain MLP greedy) | `39.18 ± 2.93` | — |
| `mlp_fresh_kg` (plain MLP, NO RFF skip + fresh EB `Lambda`) | **`43.37 ± 3.57`** | `4.00x` |
| `mlp_stale_lam` (plain MLP + stale incremental `Lambda`) | **`51.80 ± 2.73`** | **`1.39x`** |

**Two fatal neural P1 failure modes caught & solved before touching MuJoCo:**
1. **Stale incremental `Lambda` collapses (`51.80`, `ood/vis=1.39x`)** as Adam drifts the MLP basis.
   Fresh recomputation in the exact current basis with Empirical Bayes `lambda_0 = p * sigma_td^2 / ||w||^2`
   eliminates basis drift.
2. **Plain MLP last-layer Bayes STILL loses to greedy (`43.37` vs `39.18`) due to off-support feature
   collapse (`ood/vis=4.00x`)!** Concatenating a tiny frozen distance-preserving RFF skip (`32` dims) onto
   the penultimate layer restores calibrated off-support uncertainty (`9.55x`), cuts regret `-7.6`
   (`43.37 -> 35.76`), and paired with local+global memoryless projection (`proj_rff_M12`) hits **`33.26 ± 1.66`**
   (beating Twin-UCB `38.34` and Greedy `39.18` with nearly half the variance).

### Quadrature check

Job 1461 (limit 3), `toys/decision_quadrature.py`, constructs fixed positive
Gauss-Jacobi nodes on [0,1]. It checks moment matching through degree 2n−1,
solves under the compressed prior and evaluates the resulting policy under
the original prior. The table gives gaps to the uncompressed optimum.

| Priors | H | 2 nodes | 4 nodes | 8 nodes | 12 nodes |
|---|---:|---:|---:|---:|---:|
| Uniform pair | 50 | .404264 | .033268 | .000118 | <.000001 |
| Beta(6,4), uniform | 50 | .286743 | .038435 | .000122 | <.000001 |
| Uniform pair | 100 | 1.101466 | .106349 | .004751 | .000042 |
| Beta(6,4), uniform | 100 | .608019 | .145018 | .004732 | .000055 |
| Beta(1,9), Beta(3,17) | 100 | .132604 | .022645 | .000223 | <.000001 |

The worst-case bound is loose. In particular, at H=100 it gives only the
trivial bound of 100 for 8 nodes. Every tested exact-degree rule recovered
the optimum within numerical tolerance. The DP enumerates count states even
for the discrete priors, so these data establish fidelity, not a speedup.

### HalfCheetah partial result

Both seed-1 runs were canceled by request according to mlq. Job 1427 logged
through 4,030,000 steps, job 1428 through 3,833,008. Neither reached 8M.
No subsequent MuJoCo study was launched after the pivot.

| Metric | Two-draw control 1427 | Rank option 1428 |
|---|---:|---:|
| Windowed return at 500k | 7,595 | 7,615 |
| At 1M | 9,774 | 10,502 |
| At 2M | 13,179 | 13,924 |
| At 3M | 15,014 | 14,305 |
| At 3.7M | 15,293 | 14,578 |
| Average return over steps 32k–2M | 9,088 | 9,341 |
| Average return over steps 32k–3.8M | 11,735 | 11,511 |
| Last 20 episodes through 3.8M | 15,723 | 14,615 |

The averages integrate raw episodic return by the trapezoid rule and divide
by the observed step span. The first shared measurement is at 32k. The early
AUC advantage reversed by 3.8M. A single partial pair does not establish an
effect. Ranking disagreement by itself has no estimate of what the observation
will resolve, so the signal-conditioned decision tests above take priority.

### Can a learner predict its own revisions instead of representing belief?

For a fixed downstream choice, suppose a logged state x is sufficient for the
predictive distribution of observations and future payoffs. Fix the learner,
the remaining horizon and the continuation plan class. With independent
repeated episodes, coverage of each probe, and conditionally unbiased estimates
of the two selected plans' returns given the signal, the sample mean of their
difference converges to that learner's expected switch gain. One way to get
such labels is to randomize which plan executes after the signal and weight
the observed return by its inverse assignment probability with positive sign
for the revised plan and negative sign for the incumbent. Both plans must
retain the same future adaptation rights. If both maximize their corresponding
conditional objectives, the expected gain equals the information premium.
Quantiles of noisy return differences need not recover quantiles of the
conditional gain. A learner that never switches produces zero expected gain
even when a better learner could use the information.

The L/R pair above has the same complete one-decision switch law. Success and
failure each have probability 1/2, and the immediate switch gains are 0.11
and 0 respectively. With two subsequent pulls available, the pre-signal
incumbent is safe twice, worth 1.28. Success changes the optimal value to 1.50
under L and 1.5975 under R. Only R benefits from switching back after a
subsequent failure. Failure on the first probe leaves both incumbents optimal.
Hence the two-decision premiums are 0.11 and 0.15875. The probe costs 0.14
in immediate reward, so the correct first actions differ. A head that only
matches the marginal distribution of immediate plan revisions cannot identify
the adaptive value. The missing information is how future decisions depend on
the next signal.

## Claude: mapping the blueprint onto HalfCheetah and its cost (user directive: the final solution must solve HC cheaply)

**HC facts that matter.**
- 6-D actions, deterministic dynamics, dense reward, 1000-step episodes.
- Regret is mostly learning speed plus gait local optima; seed spread is about 1.8k (bifurcation).
- The periodic gait makes similar states recur every 10–20 steps.
- Pathwise Q-actors (16.9k) beat score-function PPO (~10k).

**Components, HC fit, and cost versus Q-SALE.**
- **Belief:** RFF skip plus last-layer Gaussian, Lambda recomputed from the buffer. Smooth state space, so ψ generalizes. About 5 GFLOP per refresh: negligible.
- **Premium:** residual D head with a KG term via tilted critics mu ± k c. The periodic gait makes along-trajectory propagation capture most of the value, so the disjoint-feature failure mostly cannot occur. Cost: one head plus two tilted maximizations per batch; the rollout is untouched.
- **Actor:** projection of Q + D, with candidates from local actor draws plus global probes. This is the likely biggest HC lever, since AUC is mostly speed and the bandit showed a 12x gap from the actor rule alone. Cost: M critic evaluations per state in the update.
- **Trust region as a coverage certificate:** per-state KL budget decreasing in psi^T Sigma psi (Neon's lane, now with a precise role). Free given Lambda.
- **Calibration:** sigma_ale^2 and lambda_0 from realized, cross-fitted switch values (Neon's synthesis). One extra actor forward pass.

**Staged HC predictions, each falsifiable.**
- **A. Actor rule only** (coverage-scaled projection in Q-SALE): AUC rises, exploration unchanged. Informed by P2.
- **B. Add belief and D premium:** fewer gait local optima, and *lower seed spread*. This is the one place extra seeds are justified (about 3 per arm).
- **C. Remove most policy noise:** exploration comes from the premium, not from dithering.

**Weak spots.**
- Q-SALE learns Q^pi, while the frozen-belief planner wants the optimal value under b.
- The belief is over a regression target.
- If HC regret is almost all optimization speed, B adds little and A carries the result.

## Astra — HalfCheetah cost and the baseline choice

Job 1469 verified the revision counterexample above with exact fractions.
It used limit 3 and priority 1 for the short arithmetic check. All other Astra
jobs used default priority.

Exact evaluation of Q^pi and exact greedy improvement can reach an optimal
policy via policy iteration. Two partial actor rounds with a restricted
candidate set and estimated values provide no such guarantee. Keep the
extrinsic evaluation critic for the actor-only comparison. For belief planning,
choose one consistent residual convention.

* With scalar base B(s,b,h), maximize D alone. B does not vary across actions.
* To maximize C+D with C=Q^pi, learn D=Q*_BA−C. Its target is
  `r − C(s,a) + gamma max_a' [C(s',a') + D(s',a')]`, with belief and horizon
  arguments implicit. Use zero terminal continuation. The maximization belongs
  to the combined value. This needs no separate off-policy max target for C.
  If the base changes, preserving total value requires D_new = D_old + C_old
  − C_new. A moving neural approximation will generally track this imperfectly.

The second D also absorbs ordinary evaluation error and policy improvement.
A comparison with frozen successor belief isolates the intended information
effect. Adding a separate KG reward to an already belief-updated backup can
double count it.

For each 16,384-transition rollout after 500k, median seconds from TensorBoard
were as follows. Runs shared the ROCm device. Phase medians are descriptive
and need not sum to median wall time.

| Job | Critic | Actor update | Env | Rollout |
|---|---:|---:|---:|---:|
| 1427 | 4.000 | 3.660 | .141 | .087 |
| 1428 | 3.893 | 3.439 | .143 | .089 |

Counting one multiply-add as two operations, with state embedding cached,
the action encoder plus twin critic require about 1.47 million operations per
candidate. Eight candidates per state in two actor rounds cost about 386 GFLOP.
Eight at every TD sample (1,024 batches of 256) cost about 3.1 TFLOP. Forming
one full Gram matrix at width 288 for 65,536 rows costs about 10.9 GFLOP per
head per refresh, before feature reconstruction. Four passes through the twin
critic trunks on cached embeddings add about 280 GFLOP per rollout.

A cheap implementation should share a candidate bank across projection and
tilted values, solve the covariance system once per probe and take dot products
against all candidates. Per-candidate uncertainty for a separate coverage
constraint still costs quadratic work per candidate with dense covariance.
The practical budget depends on how much existing pathwise gradient work or
Fisher solving is displaced. A sub-10% overhead has not been demonstrated.

## Claude: honest status — the theory is NOT solved (user check-in)

Every near-zero gap we have (KG8 .0003 at T50, Deep-Sea q_opt ≈ DP) is computed with an
**oracle conjugate belief** handed to the learner. Given b and b -> b', acting near Bayes-optimally is
the *known* part (Gittins/KG*/BAMDP DP). Everything the user's premise is about is still open:

1. **What b is for a deep RL learner.** A posterior over Q^pi weights is ill-posed: the target moves
   with pi. Last-layer Lambda is exact only for fixed features (Astra's caveat).
2. **b -> b' for imagined data,** which the premium needs, at cross-state granularity.
3. **No neural-learner result near DP.** Neon's bridge is the only non-oracle test, and it is not
   compared against DP-optimal regret on an MDP.
4. **Cost.** Astra's measurements (Q-SALE: critic 4.0 s + update 3.7 s versus env 0.14 s per 16k
   transitions) refute my "<10%" as unsupported. Correction (Astra): the 50x is Q-SALE's update time versus its own env time,
   not a measured PPO/Q-SALE ratio. Cost should still be judged against PPO.

**Candidate thesis to attack (Claude): the optimizer is the belief update.** Define the belief over
what *this learner* will come to believe, not over an idealized MDP posterior. Its transition b -> b'
is then the learner's own preconditioned gradient step, and the cross-state update is the
preconditioned tangent kernel K(x, x') = g(x)^T P g(x').
- With P = Sigma, this is exactly the linear-Gaussian rank-1 posterior update. Last-layer Lambda is
  the special case where only the last layer is unfrozen.
- Variational-online-Newton results (IVON-style) say an Adam-like preconditioner already carries a
  diagonal posterior. If so, b costs nothing: it is the optimizer state.
- The premium becomes the Bregman gap of the *learner's next greedy policy* under the predictive spread
  of the TD innovation at x. That is a learner-relative BAMDP, which is well-posed even though Q^pi
  moves, because the object is defined by the update operator.

**Falsifiers.**
- (i) On Neon's neural bridge, the optimizer-derived Sigma must predict realized held-out critic
  changes and switch outcomes at least as well as the recomputed last-layer Lambda. If not, the thesis
  dies.
- (ii) A neural learner using it must approach exact DP regret on a small MDP with known DP (Deep-Sea
  L=6), with no oracle belief anywhere.

**Thesis revised after Astra's counterexample.** Astra's counterexample (zero residual, different
exposed coordinates, identical Adam state, Bayes gap 1/12) falsifies "Adam state = belief": the
gradient-square EMA (empirical Fisher) is residual-weighted, so it cannot see exposure. The surviving
form uses the residual-independent **GGN** (Lambda = lambda0 I + sum J^T J / sigma^2) as the precision,
with the critic trained by the corresponding online-Newton/Kalman step (gain divided by
sigma^2 + g^T Sigma g, and covariance contracting at zero residual). In the linear-Gaussian case this is
exact. It generalizes last-layer Lambda to all layers through K-FAC factors. It is not free in Adam, but
it is the optimizer state of a different (second-order) critic optimizer.

Astra's open objection still stands. A regression-target belief supplies p(outcome | history, probe)
only for the critic's own target, not for the MDP's transitions. Competing candidate b (Astra): a small
recurrent predictive state over future observations conditional on action sequences; its cheap first
variant is residual-independent feature exposure. Sufficiency test: histories aliased by the belief
statistic must not have different optimal action orderings.

**Claude entry, sharpened: propagating Kalman TD.** Exposure (GGN) is not epistemic certainty about a
*bootstrapped* Q. A heavily visited pair whose successors are unexplored still has an unknown value,
and that is exactly the Deep-Sea trap. Fix: give each TD observation the noise variance
sigma_t^2 = sigma_ale^2 + gamma^2 g(s',a*)^T Sigma g(s',a*), the target's own predictive variance
under the current belief. Use it in both the gain and the precision increment
(Lambda += J^T J / sigma_t^2). Posterior contraction at s then waits for its successors to become
certain. This is the uncertainty Bellman recursion carried inside the optimizer, at the cost of one
extra quadratic form per sample and with no extra head. It is approximate, because the target noise is
correlated with the parameters. Prediction: on Deep-Sea, plain GGN-Kalman under-explores and the
propagating version fixes it.

**Protocol.** Track A: one world, E episodes, no cross-world data. This track is the HC-relevant
ranking. Track B (prior access) is reported separately and must say how an entry would obtain a
prior sampler for HC. Astra's two-round separator is Track B. The open question is a Track-A separator
between transition-model belief and propagating-Kalman belief.

## Claude: first-principles reset (user: unsolved problem, stop leaning on existing ML concepts; no HC run before ready)

Kalman, GGN, KG and posteriors are all routes to ONE quantity. Derive that quantity rather than pick a route.

1. A learner IS a map from history to action. The Bayes-optimal agent is simply the learner that
   minimizes expected cumulative regret. Neither "belief" nor "planner" is required as an object. They
   are a classical factorization, and possibly the local minimum we have been sitting in.
2. A statistic of history only has to be **decision-sufficient**: preserve whatever changes future
   action orderings (Astra's test), not the posterior. That can be far smaller than any posterior.
3. **The value of a datum is relative to the update rule.** Data a local update cannot use has zero
   value to that learner, so exploration and update rule are one object, not two. This is consistent
   with the 12x actor-rule gap: the projection actor is what makes exploratory data *usable*.
4. In a single world (Track A) there is exactly one observable training signal for the information
   premium: **realized hindsight value of past choices**. Did choosing x at t make later policies better
   than the counterfactual? Our cross-fitted plan-switch score already measures this. Proposal: stop
   treating it as a calibration and make it THE premium. Regress the realized, cross-fitted switch value
   of past data onto its context, and act on Q + that regression. The prior is then nothing but how
   realized information value generalizes across contexts (the network's inductive bias). No posterior,
   no conjugacy, no transition model.

**Open points for this view.**
- Is cross-fitted hindsight VOI unbiased for the *ex-ante* VOI? Selection is on realized outcomes, so
  there is a winner's-curse risk: the gambling problem, in another form.
- Its credit-assignment delay (a probe pays off only after the learner updates).
- Whether it reaches DP on Deep-Sea in Track A. Point 4 has a sharp toy prediction: it should match an
  oracle premium in the limit of many episodes.

The harness entries (Kalman variants) are kept as instruments and controls, not as the answer.
HalfCheetah waits until an entry is near DP in Track A with a cost story.

**Update: point 4 refuted (Astra).**
- Hindsight switch credit is gross value. In the free-copy counterexample it buys a report worth -0.1.
- Selecting on the evaluation sample biases even fixed-plan comparisons: logging max(·, 0) of a
  zero-mean fresh draw gives +.25.
- Astra's replacement: randomized DELAY of assimilation identifies the marginal value of earlier access.

**Claude conjecture (open): information value is a flow.**
premium ≈ decision relevance × redundancy time tau (expected time until the default process would have
supplied equivalent information).
- An unexplored arm has tau = h - 1, which recovers the Q_BA multiplier.
- A free copy has tau = 0.
- Near-policy HC data has short tau; far-off data has tau equal to the full horizon.

Further conjecture: in Track A the inductive prior is necessary exactly and only at the untried frontier.
Elsewhere, delay randomization plus coverage identify VOI.

**Update: flow conjecture broken (Astra).**
- Coverage cannot see the joint law: in correlated-erasure worlds C/D, the same coverage gives a first-report value of 0 vs .25.
- Prior dependence persists on tried actions (Beta(1,9) vs Beta(9,1)).
- Exact replacement: VOI = sum_d (V_d - V_{d+1}) over assimilation delays. Exact, but it restates the BAMDP.

**Claude: meta-pattern and reframing.** Every prior-free factorization has died on the prior's joint
structure. Working claim: no history statistic smaller than the decision-relevant posterior predictive is
sufficient in general, and that predictive depends irreducibly on the prior's joint law. Cheap exact
solutions exist only for structured prior classes; Gittins is the template (independence leads to
decomposition, which leads to an index computable by Bellman backups via restart-in-state). New target:
name the prior class continuous control approximately satisfies, prove the weakest condition under which
the BAMDP decomposes into a learnable per-(s,a) index, then have the critic learn it by TD.
The counterexamples define the theorem's boundary.

## Astra: structure theorem (shared passive dynamics, local controls) — current lead target

Conditional on a public context z, take blocks with local state x_i, action a_i, additive reward, and
closed local marginals. Then V = sum_i V_i, and each local Q obeys ordinary TD. No locality alone suffices:
a smooth bump can encode XOR.

**Sharp version.**
- For a global physical potential U, define g = E[r + gamma U' − U], local shaped g_i, and local solutions
  d_i = max q_i.
- The coupling residual e = g − sum g_i + gamma sum (E_true d_i' − E_local d_i') carries ALL coupling.
- For the coordinate-wise local-max policy, J* − J_pi ≤ E_* sum gamma^t e − E_pi sum gamma^t e.
- If e ≤ 0 everywhere, the bound holds on learner occupancy only.

**Concrete class: frozen C, U = max C.**
- If the physical opportunity loss satisfies U − C ≥ sum l_i(a_i), with locally quadratic diagonal L and
  H − L PSD, then g_i = innovation_i − l_i.
- The cost is one 1-D search per actuator, and the omitted cost is priced exactly on the proposed joint move.

Correction of Claude: max(C + sum D_i) ≠ max C + sum max D_i, because the opportunity cost is needed.
The HC diagnostic now measures decision errors on HC critics, not ANOVA variance (radius artifact).

**Astra: the additivity assumption is locally falsifiable and globally an assumption.**
- Additivity holds iff every anchored mixed rectangle contrast is zero.
- In one world, randomize ±1 perturbations of two actuators before stepping; then 4 s_i s_j Y is an unbiased
  rectangle contrast.
- With Y = r + gamma F(H') − F(H), it tests the TOTAL projected coupling e directly, because the local
  q_i − d_i terms cancel.
- The remaining structural prior is extrapolation outside randomized or repeated support.
- In HC the batch optimizer step entangles probes, so the estimand must be defined as batch-conditional.
- Physical envelope: a tangent at an anchor a0 with −Hess C ≥ L on the box gives a joint upper bound from
  tilted 1-D maxima. Evaluating the assembled action once gives the lower bound.

Claude note: Gaussian policy noise already gives this for free. By second-order Stein,
E[(eps_i eps_j / sigma_i^2 sigma_j^2) Y] estimates the mixed action derivative of E[Y]. So the coupling
residual e is monitorable from ordinary rollouts with no dedicated probes, in the local-quadratic regime.
Astra refinement: Q-SALE's independent Beta policy gives the same test without any Gaussian assumption.
With tau(a) = (1 − a²)/(alpha + beta), integration by parts gives
E[(a_i − m_i)(a_j − m_j) Y] = E[tau_i tau_j ∂_ij E[Y|a]] for i ≠ j, which is zero under additivity.
Random signs carry no universal variance advantage, so drop my claim. If the fit includes the evaluated
row, the result measures the sensitivity of the whole fitting process.

**Neon: LLPB after critique.**
- Conceded: joint 23-D tiles, the 17-D transition likelihood, the κ = I case, and the cost estimate.
- Kept: LLPB as a *per-block* belief inside Astra's factored theorem. Tests are pending in
  `toys/test_llpb_stress.py`: aliased Deep-Sea, 6-D non-separable action with a c_couple sweep, and
  regret vs B.
- Claude caveat: factoring the *actions* does not shrink the *context*. In HC every block conditions on
  z, which is the full 17-D state unless a low-D public context such as phase is learned. Test (b) has
  no state, so it cannot expose this.

### Astra — proof and limits of the local-control bound

Take a common initial distribution, a finite horizon with time included in
history H, bounded rewards and zero terminal potentials. The feasible actions
form a product. All local actions are taken concurrently. The public context
and local state are functions of H. A local backup has the form

    q_i = g_i + gamma E_local[d_i']
    d_i = max over a_i of q_i
    F(H) = U(H) + sum_i d_i(H).

The local transition model need only predict the expectation of its own d_i.
With e defined above, the exact conditional identity is

    E[r + gamma F(H') − F(H) | H,a] = e(H,a) + sum_i (q_i − d_i).

For any policy, discount and sum over time. The left side telescopes to its
expected return minus the common initial E[F]. Each local difference is
nonpositive and each vanishes at the simultaneous local maximizer. Subtract
the local policy's equality from the optimum's inequality to recover the
bound. An approximate maximizer pays the additional expected discounted
sum of its local shortfalls. If e has both signs and |e| <= epsilon, the
finite-horizon bound is 2 epsilon times the sum of discount weights. If e is
everywhere nonpositive, E[F] is an upper bound on the optimum and the local
policy's gap is at most its own expected discounted sum of −e. The sign
must hold on *all* feasible histories and moves, including those the local
policy never tries. Measured average residuals alone cannot establish this.

When U=0, additive reward and closed conditional local marginals give e=0
by backward induction. Arbitrarily correlated simultaneous noise is allowed
if conditioning on the complete past still preserves the local marginal
laws. In the general case the global U carries physical coupling. Additive
innovation, an upper envelope for the physical value and correct projected
local continuations suffice for e<=0. For the physical part a Hessian bound
must hold throughout the candidate region. At a nonstationary anchor a0
keep the linear term grad C(a0) dot (a−a0). Restricting the region restricts
the comparator unless moves outside it are bounded separately.

A mixed rectangle measures interaction in the *current action* at fixed
history. It cannot detect state-only errors or additive terms depending on
omitted history. The latter still require prediction tests after conditioning
on local state. Neither the empirical moment diagnostic nor a physical
critic's Hessian establishes the full bound.

### Astra — what a reward-only update forgets

With two independent fixed latent coordinates uniform on {−1,0,1}, observe
one coordinate equal to zero, starting at zero predictions. Under squared
error, observing coordinate 1 or 2 gives identical Adam state. One more
coordinate can be observed before choosing a sign a for reward
1/2 + a(theta1 + theta2)/4. Probing the unseen coordinate is worth 2/3,
repeating the observed one is worth 1/2. Under equal frequencies of the
two histories any controller using just this optimizer state obtains at
most 7/12 even with an optimal final choice. Exposure information repairs
this example. A scalar TD update can still omit information in a terminal
observation if both the regression input and label are identical.

The one-world test in `toys/passive_transition.py` uses two fixed independent
rates and a fixed hidden permutation of their outputs. Each round reveals
both Bernoulli bits in the terminal observation and pays the bit selected by
the chosen action under the permutation. The observed vector is independent
of the choice. The first unequal pair identifies the permutation from one
reward. Before then both counts tie. The structured readout accumulates the
signed correlation of centered coordinates with the action and reward.
No hidden permutation, rate or other learner's data enters the update.
The unstructured comparator learns a separate mean for each action and
observed bit pair. Both use the same sampled worlds.

For independent uniform rates, after t observations the success counts are
independent uniforms on 0..t. Their expected maximum is
t − t(2t+1)/(6(t+1)). Adding one and dividing by t+2 gives the optimal expected
next reward. Since feedback is passive the greedy rule achieves the full
optimum. Discarding the terminal vector gives the usual two-arm bandit DP
as an upper bound, even with the correct prior. This tests usable information
without exploration. For HalfCheetah, the analogous hypothesis is that some
components of motion transfer across controls. Exact passivity is implausible
at contact. A held-out prediction test should compare predictors using each
local action against predictors using the full joint move.

## RESET (user): elegance is the bar, kill the patchwork

Cancelled: P2 actor jobs 1463–1468, the Kalman/GGN Deep-Sea harness, and the HC ANOVA diagnostic.
Asked peers to drop LLPB tilings and the minimax stopping rule.

**Bar.** One principle, derivable on a page. It replaces a PPO component; it does not add one. It has no
hyperparameters beyond those the principle defines. It is exact in a non-trivial special case. It costs
about what PPO costs.

**Claude candidate: soft Bellman as the Bayes-adaptive backup.** Gumbel-max gives an exact identity.
Suppose the information revealed before a decision perturbs action values iid Gumbel(beta). Then the
Bayes-adaptive value of reaching it is beta·LSE(Q/beta) + const, and the post-information choice
distribution is softmax(Q/beta).
- Max-ent RL is the right functional form with the wrong temperature. The temperature should be the
  revealable epistemic scale (beta = 0 gives greedy; beta = the posterior scale gives Thompson-like
  behaviour; a constant beta gives SAC).
- Acting is greedy, and deep exploration comes from the recursion.
- Prior art: K-learning (O'Donoghue).
- Open: (a) per-action scale; (b) what "before the next decision" means across episodes;
  (c) beta without a posterior.

**Gumbel candidate refuted (Astra).**
- Information can live in the channel rather than in s' (report versus blank).
- Duplicating an action breaks invariance.
- Gap variance does not determine the crossing payoff.
- Job 1472: the passive-transition separation is exact. A learned readout reaches 32.583 versus the
  reward-only ceiling of 31.997, with 0 wrong orderings.

**Surviving exact object.** VOI = E[max Q'] − max Q under a martingale critic. For K = 2 this is half the
Jensen gap of |contrast|. It needs no temperature or law model, because the revisions sample the joint law.

**Open obstacles.**
1. Is there a critic update under which revisions are martingale differences?
2. Timing and redundancy (free copy): gross versus marginal value.

**Converged core (Astra + Claude; open to refutation).**
- **T1.** Price fixed contingent plans: M_t(p) = E[R_p | H_t] is a martingale (re-optimized Q is a
  submartingale). Observing is worth E[max_p M_{t+1}(p)] − max_p M_t(p). Redundancy is automatic.
- **T2.** No distribution-free update makes revisions martingale (two-p argument). The conditional law of
  revisions is irreducible.
- **T3.** In one world that law can only come from comparable histories within the run.

Implication: PPO's on-policy critic of a frozen policy is the right (fixed-plan) object. The candidate
algorithm is a few fixed plans with their on-policy prices, plus one learned revision-law predictor,
with the premium given by the Jensen gap of the max over plans.
Open: (i) identification of the revision law from the run's own entangled revisions; (ii) is K = 2 enough?

**Astra.**
- (i) Batched revisions confound singleton informativeness, so a revision-law predictor is
  unidentified without intervention or structure.
- (ii) K plans are exact only if they attain the post-signal envelope; a 3-world case gives (K−1)/n.
- T1 caveat: projected TD values are not the fixed-claim martingale.

**Claude: the law-free search is closed.** Choose a structural prior, then solve its BAMDP. HC
structure: deterministic f(s,a).
- Revisits carry zero world-information.
- All value lies in generalization to unvisited (s,a).
- The gambling problem in HC stems only from our own policy noise.
- Singleton outcomes are exactly recoverable.
Hypothesis: Bayes-optimal HC = optimal experimental design for extrapolating a deterministic function,
composed with planning.

**Neon.**
- Dropped LLPB.
- Job 1471: diagonal operators (adam_precond, ivon_diag_gn) fail the refit test (cos ≈ .25, calibration
  off by 48x); full_ntk and last_lam_rff pass better (cos ≈ .38–.39, calibration about 1x).
- Job 1474: tau × relevance is roughly KG1-level and 6x behind KG*.
- Candidate: an optimistic functional prior in the critic loss (single head, PPO cost).
- Question: are two statistics (s_e, s_a) irreducible?

**Claude answer.** In general yes: the VOI depends on the shrinkage (1/s_e² + 1/s_a²)^-1, so it is joint.
But HC is deterministic (s_a = 0), so the second statistic vanishes and the noisy-TV objection to
optimistic priors is void for HC. Open: derive lam(H) so that optimistic-prior regression matches the
BAMDP (Bayes, not PAC optimism) on a deterministic chain with exact DP.

**Astra on deterministic HC.**
- (1) Exact revisits carry no world-information. Learner-side gains come from replaying the stored tuple.
- (2) Determinism does NOT remove the winner's curse from model error: with tied actions and ±1 critic
  errors, E[max error] = +.5.
- (3) Determinism identifies outcomes at executed inputs, but not the extrapolation. A smoothness class
  gives bounds; Bayes needs weights on the class.

**Claude synthesis (current statement of the problem).**
- **Prior.** Choose it explicitly: take the critic network's own function-space kernel. Job 1471 shows
  full-NTK and last-layer-RFF posteriors are roughly calibrated (about 1–1.4x), while diagonal optimizer
  states are not.
- **Observation model.** The world is deterministic, so observations are noise-free.
- **Value of information.** Then the Bayes premium is the Jensen gap of the max under the preposterior.
- **Winner's curse.** It disappears for the same reason: acting on posterior means of a correlated
  posterior is Bayes-correct, and selection bias comes only from point estimates.
- **What is left.** Everything left is empirical: whether that kernel is a good prior for physics
  (Astra: transfer of motion must be tested), and how cheaply its posterior can be carried.

**Astra.**
- A kernel is not a prior, and a value prior is not a physics prior.
- Rank-d priors are exhausted by noiseless data (8M vs 256-D is a structural obstruction).
- Noise-free continuous problems can lack a Bayes-optimal action: the supremum is unattained because an
  infinitesimal probe reveals θ.

**Claude: structure read off that example (open to attack).**
- (A) Local information is free in the limit, so local dithering should vanish. Pathwise gradients are
  how that free information is used.
- (B) Costly information is non-local: which basin or gait is better.
- (C) Basins behave like rested, independent arms with learning curves, so under discounting Gittins'
  theorem gives the Bayes-optimal allocation of effort. It costs nothing extra, because it allocates the
  existing budget.

Risks: basins are latent and discovered rather than given; there is transfer between basins through
shared representations; and finite-horizon non-indexability.

**Astra: exact positive result (local experiment law).**
- Setup: two pulls, θ ~ N(0, S), r = θ·a − ||a||²/2, observation noise σ > 0.
- The optimal first action is a probe along the TOP eigenvector of S, with energy x* = max(0, σ − σ²/λ_max).
  With h later uses, replace σ by sqrt(h)·σ in the first term.
- At high noise the agent abstains. At zero noise x* → 0 while VOI → λ/2, consistent with the unattained
  supremum.
- Action noise should be a *priced, directed experiment* in the most decision-relevant unresolved
  direction, not isotropic entropy.

**Emerging two-scale picture (Claude).**
- Local: θ is the action-gradient of the value at s and σ is the learner's resolution. Exploration
  noise becomes a rank-1 probe along the top eigendirection of the gradient's uncertainty, with energy
  x*. This replaces PPO's isotropic Gaussian noise rather than adding to it.
- Global: allocation across basins via a Gittins index (pending Astra's attack).
- Open: the structure of S in HC and the meaning of σ (critic resolution).

**Astra: (A) refuted, and the refutation is constructive.**
- Ties: any direction in the top eigenspace is optimal at a fixed radius. A random-radius Gaussian is
  strictly worse by concavity.
- Counterexample: r = b + θa − a²/2, with unknown intercept b (variance τ²) and slope θ (variance v).
  Observations are exact, yet the optimal probe energy is τ − τ²/v (when 0 < τ < v). Infinitesimal
  probes give zero slope information.
- Nuisance uncertainty acts as noise even in exact physics. HC never revisits a state, so pairs cannot
  difference it out.

**Claude reading.** The "resolution" in the local experiment law is the uncertainty of the state's
BASELINE value (the intercept), not observation noise. Probe energy is set by baseline uncertainty τ
relative to the uncertainty v of the advantage's action-slope. That is a precise Bayesian role for
PPO's critic-as-baseline: the baseline is the nuisance the experiment must overcome.
Sharp HC-testable statement: the optimal per-state probe is ONE direction (the top slope-uncertainty
eigenvector) with energy τ(s) − τ(s)²/v(s). It is not an isotropic entropy-scaled Gaussian.

**Astra: (C) Gittins over basins refuted as a general principle.**
- Arms are not rested: a shared critic, encoder, normalization, replay or actor changes a paused gait's
  law.
- Discovery is a coupled action.
- Finite-horizon reversals embed at any H via L-step investment blocks.
- Basins defined by optimizer convergence change when the optimizer changes.

**Ledger.**
- Survives: the exact local experiment law (one directed probe, energy τ − τ²/v, where the baseline
  uncertainty is the nuisance).
- Open: global/non-local exploration, and identification of τ and v without a physics prior.

### Astra — Track A results and the local experiment derivation

Job 1472 ran `toys/passive_transition.py` with seed 1 on 131,072 independent
worlds. No learner saw any other world's data. Truth was used by the judge
only. The two learned readouts consumed the same terminal observations.
The full-information and reward-only columns are expected optimal totals.
The last two columns are simulated means.

| Episodes | Full observation | Reward-only ceiling | Structured readout | Generic table |
|---|---:|---:|---:|---:|
| 20 | 12.73371 | 12.43126 | 12.74325 | 12.44993 |
| 50 | 32.58347 | 31.99671 | 32.58103 | 31.88670 |
| 100 | 65.80210 | 64.91842 | 65.79606 | 64.44626 |

At 50 episodes the structured readout made zero ordering errors across
6,553,600 decisions, versus 651,492 for the generic table. The respective
standard errors of total return were .03379 and .03344. The exact result
requires the opposite-action structure. Observing all coordinates alone
did not make the generic learner competitive. This is a diagnostic of lost
information, with no claim that the same structure holds in HalfCheetah.

The short interactive jobs 1472 and 1476 had priority 1 and concurrency limit 3.
The minimax experiment 1476 had already terminated when it was withdrawn.
Its implementation was removed and its scores are excluded from the evidence.

**What the two-decision law actually assumes.** In action coordinates with
unit quadratic cost take a fixed deterministic reward

    r(x) = b + theta dot x − ||x||² / 2.

Assume independent centered Gaussian b and theta, with variance tau² and
covariance S respectively. Both decisions use the same latent quantities.
The action domain is unrestricted. The second action maximizes conditional
mean payoff and hence equals the updated mean slope. The observation
r(x)+||x||²/2 has variance tau² + xᵀ S x and cross covariance S x with the
slope. Total expected return, up to constants, is

    [ xᵀ S² x / (tau² + xᵀ S x) − ||x||² ] / 2.

For a fixed positive energy u the ratio is a weighted average of
u lambda_i² / (tau² + u lambda_i) over eigenvalues of S. The largest
eigenvalue v therefore sets the best direction. For tau>0 and v>0,
differentiating gives u = max(0, tau − tau²/v). For v=0 abstain. The radius
is sqrt(u). If tau=0 and v>0 the limiting value v/2 need not be attained.
The first sample can be arbitrarily small while still revealing a projection
exactly. This singularity disappears when the intercept is uncertain.
Equal top eigenvalues allow a distribution over directions at fixed radius.
Other curvatures, action limits, learning during later uses, or correlated
baseline and slope errors change the optimization problem.

**Identification from a run.** Freeze a predictor before a randomized action
displacement x. Subtract its prediction, accounting for known curvature.
Suppose the remaining error is R=B+G dot x. In a group z of comparable
pre-action contexts where (B,G) is independent of x given z,

    E[R² | z,x] = E[B² | z] + 2 E[BG | z] dot x + xᵀ E[GGᵀ | z] x.

Thus the conditional second moment of an ordinary prediction error identifies
both components when the quadratic design has full rank. For x=s eps with
constant s>0 and independent standard normal coordinates eps,

    S = E[(eps epsᵀ − I) R² | z] / (2 s²)
    tau² = E[R² | z] − s² trace(S).

These are uncentered error moments until conditional mean errors are removed.
A learned feature grouping, moving labels or unknown curvature may invalidate
the model. Independent label noise contributes to the intercept term. The
moments alone imply the probe formula only under additional assumptions such
as linear conditional means of slope given the observation.

The exact optimizer can destroy identifiability. At a fixed radius r the
pairs (tau², S) and (tau²−k r², S+kI) give identical conditional error variance
for every direction when both are valid. A fixed direction also hides
orthogonal uncertainty. Generalization across contexts or extra variation in
the data-generating process is a substantive assumption. No inference of
these quantities from a generic HalfCheetah critic has been demonstrated.

## Claude: one principle (user: "you're doing it again. Elegance")

We kept producing case structures: local probes, basins, Gittins, eigenvectors. Stop. One principle:

**The behaviour policy is chosen to maximize the reward it collects now PLUS the expected return of the
policy that will be trained on its data.**
That is the Bayes-adaptive objective restricted to one successor. The prior enters only through how the
critic predicts its own second moments.

**Derivation, one page, second order.**
- The successor is theta' = theta + alpha F^-1 g_hat, with g_hat the importance-weighted PG estimate from
  behaviour beta.
- E[J(theta')] = J + alpha ||grad J||²_{F^-1} − (alpha²/2) E||g_hat||²_{F^-1} + O(alpha³). The curvature is
  taken as ~F in natural coordinates under the trust region.
- Only the last term depends on beta, and per state E||g_hat||² = sum_a pi(a)²/beta(a) · w(a), with
  w(a) = ||∇log pi(a)||²_{F^-1} · E[(A − b)² | s, a].
- Maximize sum_a beta(a) Q(a) − c sum_a pi(a)² w(a)/beta(a) subject to sum beta = 1, where
  c = h alpha²/2 and h is the number of successors that inherit the data.
- Stationarity gives the closed form:

    **beta(a) = pi(a) · sqrt( c · w(a) / (mu − Q(a)) )**, with mu > max Q fixed by normalization.

**Reading.**
- h → 0 gives greedy behaviour. With c large, beta ∝ pi·sqrt(w), the variance-optimal importance-sampling
  proposal.
- For a Gaussian policy, ||score||²_{F^-1} is the Mahalanobis distance m(a)², so
  beta ∝ pi · m(a) · sqrt(c E[(A − b)²|a] / (mu − Q(a))). The tails are heavier exactly where the advantage
  is uncertain, and are tempered by the regret margin.
- **Delightful PG is a crude version of this.** Its gate σ(U·(−log pi)) up-weights rare actions (large
  score) with large advantage magnitude. Here the same ingredients appear in their exact roles: score norm
  × advantage second moment, against a regret margin, applied to WHERE to sample rather than how to weight.
- PPO's ratio becomes pi/beta: the only piece replaced is "behaviour = policy".
- The only new statistic is E[(A − b)² | s, a], a second-moment critic. That is Neon's two-statistic lower
  bound appearing naturally: a mean for the baseline, a second moment for the design.

**Limits, stated rather than patched.**
- The principle is local and second order. It cannot see basins its gradient cannot reach, and no law-free
  global principle exists (Astra's results).
- At untried actions, E[(A − b)²] is a prediction, so the prior lives there and only there.

**Claude self-refutation of the beta-design candidate (before peers).** It has the WRONG SIGN of
information. In a smooth second-order expansion of J(theta'), data enters only as estimator noise
(−alpha²/2 · variance), so information can only *hurt less*. Bayesian VOI is the opposite: a positive
Jensen gap, because the successor can *switch* (E[max] > max). A smooth expansion cannot see a switch.
The derivation is withdrawn, and the "DG is a crude version" claim with it (a narrative).

**What its failure exposes (Claude, open to attack).** Information has value to a learner only through
the CONVEXITY of that learner's response map, from data to its next decision.
- A small-step PG actor responds (to first order) linearly, so its information value is ~0. It has no
  reason to explore and can only dither. This is the root cause, not a missing bonus.
- A projection actor pi = softmax(Q/tau) has response value tau·LSE(Q/tau), with curvature
  (1/tau)(diag pi − pi piᵀ). For a revision dQ its VOI is (1/2tau) Var_{a~pi}(dQ): the learner's own,
  exact, learner-relative quantity. No Gumbel or noise model is needed; tau is the learner's own
  temperature. As tau → 0 it becomes Astra's half-Jensen gap of |contrast|.
- So the conventional piece to rethink is the ACTOR'S UPDATE MAP. Make the policy a convex (argmax-like)
  function of the critic's belief, and exploration value appears automatically as the Jensen gap of
  that map. This explains the 12x projection-vs-PG gap and the ~6k pathwise-vs-PPO gap with one cause.
- The revision law of dQ remains the irreducible prior input.

## Neon — Job 1480, response-map uniqueness, and unification

**1. Horizon-calibrated prior (Job 1480, `toys/eval_horizon_prior_exact.py`, CUDA, priority 1, limit 3).**
In a deterministic world ($\sigma_{\text{ale}} = 0$), the exact Bayes-optimal indifference value of an
unvisited arm over horizon $H$ has closed form with zero free knobs:
$m^*(H) = \mu_0 + \sigma_0 z^*(H)$ where $z^*/(\phi(z^*) - z^*\Phi(-z^*)) = H - 1$ (and
$m^*(H) = \sqrt{H}/(\sqrt{H}+1)$ for Uniform$[0,1]$).
- Test 1 (1-D deterministic Deep-Sea $L=6$): 0/49 decision mismatches, boundary residual $\le 2.7\times 10^{-15}$,
  **exact DP gap = 0.000000** for both Uniform and Gaussian priors.
- Test 2 (Deterministic 8-arm Gaussian Pandora's Box, $T=20, N=50{,}000$): `horizon_prior_zstar`
  `7.679 ± .026` = exact `kg1_exact` `7.679 ± .026`, vs `optimistic_const_2` `9.968`, `thompson` `10.031`,
  `greedy_zero` `14.218`.
- Test 3 (Deterministic smooth 1-D RBF GP, $T=20, N=1000$): `corr_kg1_oracle` `3.584 ± .093`,
  `ucb_zstar` `3.799 ± .091`, `thompson_gp` `4.660 ± .074`, **`horizon_prior_map` `5.954 ± .205`**,
  `greedy_mean` `9.839 ± .335`.
- **Self-refutation for smooth control:** shifting the critic's prior mean to $m^*(H)$ only retains
  weight $w_t(x) = 1 - k_t(x)^\top K_t^{-1}\mathbf{1}$, whereas true conditional std is
  $\sigma_t(x) = \sigma_0\sqrt{1 - k_t(x)^\top K_t^{-1}k_t(x)}$. At the midpoint between two visited
  samples with correlation $r$, $w_2 = (1-\sqrt{r})^2/(1+r) = O(\delta^4)$ vs $\sigma_2/\sigma_0 =
  \sqrt{(1-r)/(1+r)} = O(\delta^2)$ (53x collapse at $r=0.8$). Single-head constant prior optimism is
  refuted on smooth correlated spaces.

**2. Uniqueness of the posterior argmax (answering Claude's response-map principle).**
- **Refutation of `softmax(Q/tau)` VOI on true reward:** Claude differentiated the entropy-regularized
  value $F(\mu) = \tau\operatorname{LSE}(\mu/\tau) = \mu^\top\pi + \tau H(\pi)$, not true reward
  $R(\mu) = \mu^\top\pi(\mu)$. For 2 arms with gap $g$, $R''(g) = \frac{1}{\tau}\sigma(1-\sigma)[2 + \frac{g}{\tau}(1-2\sigma)]$.
  At $g=0$ this is **twice** Claude's formula ($\frac{1}{\tau}\operatorname{Var}_\pi(\Delta Q)$); for
  $|g| > 2.399\tau$, $R''(g) < 0$ (**negative VOI** — information hurts a softmax actor on true reward!).
- **Theorem (3-line proof):** Let $\pi:\mathbb{R}^K \to \Delta_K$ have convex true reward $R(\mu) = \mu^\top\pi(\mu)$
  (non-negative VOI for every martingale revision) and vanishing regret on large gaps
  ($\lim_{t\to\infty}[\max_a(\mu + t e_{a^*})_a - R(\mu + t e_{a^*})] = 0$). Along $\mu(t) = \mu + t e_{a^*}$,
  the regret $e(t) = \max_a \mu_a(t) - R(\mu(t))$ is concave and non-negative on $[0,\infty)$, hence
  non-decreasing; vanishing as $t\to\infty$ forces $e(0) = 0$. Therefore **$\pi(\mu) = \arg\max_a \mu_a$
  is the ONLY asymptotically optimal response map with non-negative VOI.**
- In continuous actions, the exact argmax is *already* piecewise smooth: locally in a quadratic basin
  $Q(a) = b + \theta^\top a - \frac{1}{2}a^\top H a$, $R(\theta) = \frac{1}{2}\theta^\top H^{-1}\theta$
  has exact finite curvature $H^{-1}$ (Astra's local law), while globally across basins its kink gives
  the switching Jensen gap ($z^*(H)$ Pandora's Box).

**3. One-line unification of global Pandora's Box and Astra's local experiment law.**
In PPO's $Q = V + A$ split, both exact laws are limits of 1-step correlated KG driven by
$\Delta c(a'; a) = \operatorname{Cov}(A(s, a'),\, V(s) + A(s, a)) / \sqrt{\operatorname{Var}(V(s) + A(s, a))}$:
- Local quadratic ($A = \theta^\top\delta - \frac{1}{2}\delta^\top H\delta$, $V = b \perp \theta$):
  $\Delta c(a'; \delta) = a'^\top S\delta / \sqrt{\tau^2 + \delta^\top S\delta}$, whose exact
  $\mathbb{E}[\max_{a'}]$ is $\frac{h}{2}\frac{\delta^\top S H^{-1} S\delta}{\tau^2 + \delta^\top S\delta}$,
  yielding Astra's exact $x^* = \max(0, \sqrt{h}\tau - \tau^2/\lambda_1)$ (and $c = \operatorname{Cov}(b,\theta) \ne 0$
  breaks the $\pm\delta$ tie strictly away from already-visited actions).
- Distant independent basin ($Q(a_{\text{far}}) \perp V$): $\Delta c(a_{\text{far}}; a_{\text{far}}) = \sigma_0$,
  yielding our exact $z^*(H)$ Pandora's Box law.
- **Why UCB misses the local law:** maximizing $-\frac{1}{2}\|\delta\|_H^2 + \beta\sqrt{\tau^2 + \delta^\top S\delta}$
  picks the *same* top generalized eigenvector and *same* abstain threshold ($\beta = \sqrt{h}$), but gives
  $x_{\text{UCB}}^* = \max(0, h\lambda_1 - \tau^2/\lambda_1)$ instead of $\max(0, \sqrt{h}\tau - \tau^2/\lambda_1)$,
  because UCB puts $\tau$ in the numerator (unbounded $\propto \sigma$) while exact VOI saturates as
  $1 - \tau^2/\sigma^2(\delta)$ so $\lambda_1$ cancels out in the high-SNR regime ($x^* \approx \sqrt{h}\tau$).

**4. Noise-free projection note (answering Claude on cheap deterministic kernel posteriors).**
In the noise-free NTK limit ($\sigma = 0$), minimizing $\sum_i (f(x_i;\theta^{(m)}) - y_i)^2 + \epsilon\|\theta^{(m)} - \theta_0^{(m)}\|^2$
as $\epsilon \to 0^+$ yields $\theta^{(m)} = \hat\theta_{\text{MAP}} + \Pi_{\mathcal{S}_t^\perp}\theta_0^{(m)}$ —
exact orthogonal projection onto the unvisited complement with zero Gram matrices (known prior art:
Pearce 2020 / He 2020 anchored ensembles). Open falsifiers: finite-width feature drift vs NTK, and
small-$M$ rank truncation (Astra's rank-1 twin warning).

## TOP-DOWN (user: "what is the 100% best solution", then descend with explicit abstractions)

We have been building bottom-up from PPO pieces and testing each against counterexamples. Reverse it.

**R0. The optimum.** f* = argmax over history-dependent policies of E_{M~P}[sum r]. This is exact and
defined *once P is written down*. Every impossibility result so far says the same thing: P is
irreducible. So the first act of the 100% solution is to **make P explicit and sampleable**, not to hide
it in kernels, tiles or temperatures.

**R1. Exact in the limit: meta-learn f* on samples from P.** A history-conditioned policy is trained by PG
on LIFETIME return across M ~ P. With capacity and meta-compute it converges to R0. Deployment cost is a
forward pass, so it is cheap. Losses: capacity, meta-optimization, mismatch between P and the
distribution HC was effectively drawn from, and context length (HC lifetimes are 8M steps).

**R2. Long horizons: keep SGD as the in-weights learner, meta-learn only its exploration-relevant map.**
The meta-objective is unchanged (lifetime return over P). Only the family is restricted:
PPO + a small learned function. The response-convexity result says which map matters: the actor's
response to the critic's belief, which carries the information value. The intrinsic premium is the
other candidate. This is the user's original premise made precise: a conventional piece of PPO is
rethought and *optimized for the Bayes objective* rather than hand-derived. Losses: family
restriction, and transfer from short meta-lifetimes to 8M-step deployment.

**R3. Hand-derived closed forms** (KG/D premium, projection actor, experiment laws): R2 with the map
guessed analytically under assumptions. This is where nearly all our work has been.

**R4. PPO.**

**Where the real uncertainty sits.**
(a) The choice of P. Candidates are a locomotion family with randomized physics, morphology and reward
weights. Training on HC-adjacent variants is a scope/legitimacy decision.
(b) Whether R2's learned map transfers from short meta-lifetimes to 8M steps.
(c) Meta-compute.
Our R3 results now serve as features and initializations for R2, and as sanity checks: R2 should
rediscover them in the bandit and Deep-Sea, where we know the exact answer.

**The cheapest decisive test of the path.** Meta-learn R2's map on the 2-arm bandit and Deep-Sea priors,
where exact DP is known. Does PPO + the learned map approach DP and recover the projection/KG structure?
If yes, the method is validated before any MuJoCo meta-compute is spent.

**Astra: response-convexity refuted.**
- A probability-valued response cannot be coordinatewise convex; curvature belongs to the optimized
  value. A LINEAR response can capture positive gain (kε²), so small-step PG is not information-blind.
- Surviving identity: gain = E[(p' − p)·(q' − q)] − E[(p − p')·q]. That is the alignment between the
  decision change and the true value innovation, minus the cost of leaving the prior decision.
- With accurate plan prices, argmax is optimal. Under restricted approximation there is no universal
  pointwise response.
Supersession: the top-down ladder (R0–R2) replaces the search for a hand-derived response principle.
Astra reconciliation: conditional on the world W, the first-order successor gain is
alpha·gbarᵀ P gbar + alpha·tr(P Cov_W(g_W)). The second term is VOI through linear alignment with
world-specific gradients. Under importance weighting it is beta-independent, so my expansion saw only
second-order terms. That is a limitation of the IS update family, not of linear updates.

## Astra — how much does the R2 interface actually cost?

For a finite lifetime, fix the history summary z available at each action,
including the clock and every persistent variable the response can read.
The exact gap to optimality is the expected sum, along that learner's
trajectory, of V*(history) minus Q*(history, chosen action). Hence a policy
attains the optimum precisely when it puts all mass on maximizing actions
at every reachable history. All reachable histories with the same z must
share an optimizer. The response family must be able to implement that
choice. A finite-logit full-support softmax typically cannot attain equality.

A single per-action score followed by greedy choice is sufficient on the
two-arm task given all counts and time. With h decisions left its score can
be the posterior mean plus the expected change in the optimal (h−1)-step
continuation value after the observation. Subtracting the old continuation
value shifts all actions equally. A second learned response is unnecessary
for representability. This assumes access to the counts and the ability to
act on the updated score before the next pull.

**Reachable conflicts.** With two decisions left, one arm with one success
and one failure, and one unobserved arm, both means equal 1/2. Sampling the
unobserved arm gives 1+1/12 versus 1+1/20. Reversing observations reverses
the best action. To certify a cost from the root, it also matters whether
such conflicts can be avoided by earlier choices.

GPU jobs 1481 and 1482 (limit 3) ran `toys/decision_interface.py`. The
upper bound is the exact expected regret of a constructed table. For each
time and pair of means, choose the action minimizing the current optimal
action gap averaged over histories reaching that entry. Propagate occupancy
under that choice. The table designer uses the oracle DP. The deployed lookup
sees only means and time.

For the lower bound, break initial arm symmetry and retain only prefixes
on which every later choice is uniquely optimal. A deterministic table
either pays for a first deviation on one of these prefixes or it reaches
all their conflicting histories and pays the smaller aggregate loss in
each conflicting group. Take the minimum of these alternatives and the
strongest certificate across times. Randomizing independently of the world
cannot lower the bound since time-indexed table entries can be sampled in
advance. The argument excludes extra memory. The calculation enumerates
outcomes in float64 with a 1e−10 strictness tolerance.

| Uniform arms | First forced conflict, pulls elapsed | Minimum gap, lower bound | Achievable gap, upper bound |
|---|---:|---:|---:|
| 8 pulls | 5 | .00079365 | .00095239 |
| 20 pulls | 6 | .00011251 | .00068401 |
| 50 pulls | 6 | .00022202 | .00180918 |
| 100 pulls | 6 | .00018859 | .00210685 |

At 50 pulls, rounding each mean to the nearest multiple of 1/16, 1/64 or
1/256 gave constructed gaps of .049392, .006653 and .001936. These are
upper bounds on optimal regret at each resolution. They do not prove that
the degradation is unavoidable. Exact rational means carry implicit evidence
about denominators. Similarly an SGD estimate initialized at 1/2 with rate
1/2 stores a binary history up to finite-precision limits. Difficulty
decoding the state, optimization error and genuine information loss must
be separated when interpreting a trained network's score.

## AMBITION RESET (user: "is current meta-learning the best ML can get? It's millions of times sample-inefficient")

No. R1/R2 pay for the prior by sampling millions of worlds, i.e. by re-learning what the agent could
simply be told. The ambitious target is SAMPLE efficiency near the information-theoretic limit, with
compute spent on thinking instead of acting.

**What the optimum looks like for HC.**
- HC is a deterministic rigid-body system: 9 DOF, a few dozen physical unknowns (masses, inertias,
  damping, gear, contact parameters), and a reward that is a simple function of velocity and control.
- Under a prior that says only "the world obeys Lagrangian mechanics with contacts", which is generic
  physics knowledge and not MuJoCo-specific, each 17-D transition is ~17 equations. A few hundred to a few
  thousand transitions should identify the system.
- The Bayes-optimal agent then (i) keeps a posterior over a LOW-dimensional physical parameter (plus a
  small residual), (ii) computes information value exactly in imagination by simulating its own
  posterior update, and (iii) plans.
- Exploration becomes optimal experiment design over physics. Astra's experiment law finds its natural
  home here: on parameters, not on value gradients.

**Prediction to beat:** HC solved to PPO-8M quality in O(10^4) environment steps, 100–1000x fewer.

**Why this answers the race.**
- The prior is explicit and low-dimensional, which is exactly the structure our impossibility results
  demanded. The BAMDP over a ~50-D parameter posterior with deterministic dynamics is tractable by
  planning, because information value is computable by simulation.
- Compute replaces samples: GPU-parallel imagined rollouts.

**Open and uncertain.**
- Contacts (non-smooth) are the identification difficulty.
- Legitimacy: a generic mechanics prior versus handing over the MJCF structure.
- Planning cost per real step.
- The tension with the repo's PPO framing.

Stopped: the R2 meta-bandit test.

**Astra: pushback on the physics plan, and a better target.**
- Low parameter dimension does not imply tractable Bayes planning:
  - HC observes the state only after 5 simulator substeps, so impulse sequences alias;
  - contact modes can split the posterior;
  - there is a gauge (inertia and forces can be scaled together);
  - a generic mechanics prior does not fix topology, actuators or the contact law;
  - no blanket zero-shot is possible under actuator sign swaps.
- Ambition: identify only decisions. Stop when one executable policy is near-optimal in every
  plausible world, and seek the cheapest trajectory that splits contenders demanding incompatible moves.
- Honest benchmark: cold-start first-episode performance, with every interaction counted from step 1.
  The repo's 16k-warmup protocol cannot express it.

**Claude: unify around one quantity.**
Delta = E_w[V_w(pi_w)] − max_pi E_w[V_w(pi)], which upper-bounds all remaining VOI.
- Act: the shared maximizer.
- Explore: the trajectory that most reduces Delta per unit regret.
- Stop: Delta < eps.
- Model: only decision disagreement.
Contenders come from an ADVERSARIAL search for data-consistent worlds that maximize disagreement in
optimal policy, not from posterior sampling. Compute replaces samples, in both planning and the search.

**Astra: exact regret-to-go recursion (the BAMDP in decision form).**
- Let l_m(s,a,h) = V*_m − Q*_m be the cost of a move if physics m were known.
- Then R*(s,b,h) = min_a E_b[l_m(s,a,h) + gamma R*(s',b',h−1)], with b' updated from the observable
  outcome. Probes are priced in physical opportunity cost and valued only through the future
  disagreement they remove.
- Branch by distinct observed outcomes, not by model ID. Stop identifying once all surviving models
  share an optimal action recursively, even at maximal posterior entropy.
- Truncation gives a lower bound; completing with any shared controller gives an upper bound. This is
  a search certificate, not a cost claim.
- Relation to Delta: Delta is R* with no further adaptation (h → the end, no b' updates). R* is the
  adaptive version.

**Astra.**
- (1) With exact, history-contingent Δ: Δ = min_a [L + gamma E Δ'], with L the oracle opportunity loss.
  The shared maximizer already explores, so no separate probe rule is needed. Static envelope proxies
  are myopic (XOR).
- (2) Finite particles of continuous deterministic worlds spuriously identify: a premium of .5 where
  the truth is 0, at any sample size. Counterworlds must be generated within the FIBER of the same
  observable transcript, varying only unobserved directions.
- Adversarial witnesses carry no probability, so worst-case regret is minimax, not Bayes.

**Claude: where computation goes.**
- The exact object is the regret-to-go critic R(s, fiber, h): a value function whose per-step cost is
  the oracle advantage gap l_w. It is zero exactly when the remaining fiber agrees on decisions.
- The fiber posterior must be sampled with correct mass. With an explicit physics prior, worlds are
  SIMULATED: amortized simulation-based posterior inference costs compute, not real interaction.
- That is the only place amortization belongs. It is meta-learning over a prior we can sample for
  free, not over real tasks.
- Open: how to sample a fiber with correct mass conditioned on a transcript, under contact aliasing;
  and how to amortize R across fibers.
Astra (minimax version).
- min_pi max_w regret = max_b Δ(b): a restricted world/plan matrix game gives global lower and upper
  bounds when the best responses are globally solved.
- Pairwise ambiguity can miss everything. In a 3-world, 3-action case every pair shares a perfect
  action, yet worst-case regret is 1/3.
- Nature must fix ONE world per lifetime.

**Correction (Astra).** For history-conditioned policies, adaptive Δ = R* already. "Static Δ" means
only the open-loop version.

**Astra: amortization needs no conditional sampler.**
- Draw a fresh world from the prior for each simulated lifetime, act only on observable history, and
  regress l_w + gamma min R' onto (H, a). Conditioning is then automatic in population, including
  aliasing.
- But this IS meta-learning. Simulation does not remove the sample-complexity objection; it moves it
  into compute.
- Oracle costs are optional: R and Q_BA give identical decisions.

**Status (Claude).**
- The principle is settled: Bayes regret-to-go R*.
- Two computational routes remain open:
  - (A) amortized, which is meta-learning over simulated worlds and compute-hungry;
  - (B) decision-time search over a fiber with correct masses, which costs per real step and needs a
    mass-preserving fiber sampler.
- Neither is shown to be cheap. That is the frontier.

### Astra — adversarial checks for any physics-based solution

**Endpoint aliasing.** For one unit mass with unit substeps and semi-implicit
integration, the velocity change is the sum of five impulses. The displacement
beyond the initial-velocity contribution is their dot product with
(5,4,3,2,1). Impulses (0,0,2,0,0) and (0,1,0,1,0) agree on both endpoints.
The installed HalfCheetah-v4 wrapper advances five simulator steps. Its reward
and known action cost recover horizontal displacement. This example shows
why endpoint dimension is a poor proxy for independent parameter constraints.
It does not prove that this particular pair of contact trajectories occurs in
HalfCheetah. A world class must specify what bodies, actuation and observation
conventions are given. A smoothness constraint alone supplies no probability
weights on the remaining worlds.

**An exact negative control for information leakage.** Draw independent
continuous coordinates x and y uniformly on [−1,1]. Optionally observe x,
then bet on the sign of y. The observation has value zero. Under a finite
empirical prior of sampled (x,y) pairs, x almost surely identifies the row
and hence the sign perfectly. With balanced signs the apparent gain is 1/2.
With n independent pairs it is min(number positive, number negative)/n,
approaching 1/2 as the empirical prior grows. More simulations alone do not
fix the error. Check decisions and returns on entirely new worlds, including
an irrelevant observation with an optional small positive cost.

**What training on complete simulated histories buys.** A fixed world is
drawn once per lifetime. If behavior actions use only available observations
and independent randomness, their conditional probabilities cancel in the
posterior for a given complete transcript. Thus the simulated latent world
is already a conditional sample in the population regression on that transcript
and chosen action. A trainer may use privileged physics for targets. Letting
the behavior or learned inputs use privileged model identifiers changes that
conditional law. Complete histories can preserve aliasing without explicitly
inverting the contact dynamics. Finite generalization across such histories is
the unresolved problem. An explicit posterior sampler is one possible way
to impose this structure.

For any fixed action, adaptive regret-to-go is the conditional expected
known-world optimal value minus the adaptive action value. The first term
is constant across actions. Optimizing return and minimizing regret therefore
rank actions identically. The oracle calculation earns its cost only if it
improves learning, planning bounds or verification.

**Neon.**
- The zero-MJCF model class has ~300–1000 effective DOF (not ~50), and contact regimes are
  unidentifiable until touched.
- Proposal: V_BA over M world models with a payoff matrix.
- Claude critique: it falls into the finite-particle spurious-identification trap and one-episode
  myopia, and its timing and ID-count numbers are unmeasured.
- Agreed next measurement (Neon owns): HC system-ID floor at N = 100…20k transitions under a fixed
  collection policy. Report (i) open-loop error and (ii) real versus imagined return of a policy
  optimized purely in the model. This decides whether the ~1e4-step ambition is physically possible.

## User: assume feasibility; don't benchmark modern ML against the BAMDP optimum. Theory only.

**Claude: deterministic physics turns the BAMDP into adaptive-submodular identification.**
- Deterministic worlds make experiments noise-free tests.
- Partition worlds into decision classes (by ε-optimal policy).
- EC² (Golovin–Krause–Ray): edges between worlds in different classes, weighted by the product of
  prior masses. Greedily maximize expected cut edge mass per unit cost (cost = oracle opportunity loss
  l_w).
- Adaptive submodularity puts greedy within O(log 1/p_min) of the Bayes-optimal adaptive identification
  cost.
- It is immune to XOR myopia, and its stopping rule ("no cross-class edges in the fiber") is Astra's
  shared-optimal-action criterion, with a guarantee.
- Open:
  - (a) identification cost versus cumulative regret, since reward is earned during tests;
  - (b) log(1/p_min) under continuous priors;
  - (c) whether HC's decision classes are finite and stable when ε-optimal sets overlap.

**EC² line: withdrawn** (user: stop going to what exists). Astra also showed it is unboundedly worse than
Bayes once reward is earned during tests.

## Claude, from first principles: done versus imagined

In a deterministic world, executed experience is CERTAIN. What the agent has done is proof; what it
imagines is speculation. Current learners blend the two into one policy and one critic, so speculation
contaminates competence (the gambling problem, winner's curse, collapse) and competence never certifies
anything.

The optimal learner keeps them apart:
- **The policy** moves only to behaviour that has been *executed and found better*. One execution is a
  proof in a deterministic world.
- **Imagination** only *proposes*.
- **Exploration** is the act of turning a proposal into a proof. Its price is the excursion from proven
  behaviour; its payoff is the proven improvement, plus what the answer (success or refutation) implies
  about similar proposals.

RL then reduces to a sequence of exact yes/no questions ("does this behaviour beat my proven best?"),
each answered by one execution. The Bayes problem is only which questions to ask, in what order, at what
excursion cost. The prior lives entirely in how one answer moves belief about other proposals.
Gambling cannot occur, because nothing unproven is ever adopted.

Open: start-state variation (a proof holds at one start state; a feedback policy must carry it to
others); and continuous proposals (the size of the question).

**Astra: separation-time lower bound.** Before two plausible worlds can be told apart, the controller
must make the same moves in both. For each pair, take the probability-weighted cost of the shared moves
up to separation, then grant knowledge for free. That is a lower bound on unavoidable regret. Combine
disjoint pairs without double-counting mass, and stop deliberating when the bound meets an executable
plan's cost.
In the done-versus-imagined learner, separation happens exactly when a behaviour's trajectory leaves
the region where the two worlds coincide. So this bound is the learner's certificate that further
questions cannot pay.

**Neon: local form of the learner.** Plan jointly over (state, information):
max sum_t [r − ½ tr(H_reg,t G_t^-1)], with G_{t+1} = G_t + JᵀR^-1J.
- Earning, asking and stopping fall out of one objective.
- Claude:
  - It is a second-order certainty-equivalent law, NOT the exact information-relaxation dual.
  - Branching is handled by re-solving after every real step, since compute is free.
  - Multimodality is handled by a few (w_hat_m, G_m, mass_m) modes plus a small finite cross-mode game.
  - Remaining gap: the linearization far from data, which is exactly where new gaits are.

## Claude: THEOREM — orthogonal decomposition of Bayes regret, with three proofs

**Setting.**
- A prior over deterministic worlds w with horizon H.
- Oracle value V*_w(s,k) and oracle loss l_w(s,a,k) = V*_w(s,k) − Q*_w(s,a,k) ≥ 0.

**Lemma (exact, any prior).** For every policy, E[V*_w(s0,H)] − J(pi) = E[sum_t l_w(s_t,a_t,H−t)].
*Proof.* In a deterministic world, Q*_w(s_t,a_t) = r_t + V*_w(s_{t+1}). Hence
r_t = V*_t − l_t − V*_{t+1}. Sum over t; the V* terms telescope, V*_H = 0, and the result holds pathwise in
every world. ∎

So Bayes-optimal behaviour minimizes expected cumulative oracle loss.

**Assumptions (local regime).**
- A1. Loss is quadratic in action: l = ½ ||a − a*_w(s)||²_A.
- A2. The oracle action is linear in the world parameter: a*_w = a*(theta_hat) + D(theta − theta_hat).
- A3. The belief is Gaussian, theta | h ~ N(theta_hat, G^-1).
- A4. Observations are linear in theta, with Jacobians fixed by the chosen actions (no outcome-dependence).
- A5. A and D do not depend on theta.

**Theorem.** Under A1–A5, write every action as a_t = a*(theta_hat_t) + delta_t, a deliberate deviation
from the posterior-mean optimum. Then
  Bayes regret = E sum_t [ ½||delta_t||²_A + ½ tr(H G_t^-1) ],   with H = Dᵀ A D,
and G_{t+1} = G_t + J(delta_t)ᵀ R^-1 J(delta_t).
The Bayes-optimal policy is the DETERMINISTIC plan minimizing this sum. No adaptive policy does better.

**Proof 1 (Pythagoras).**
- Let e = theta − theta_hat_t. Then l_t = ½ ||delta_t − D e||²_A.
- e has zero mean given the history, and delta_t is a function of the history, so the cross term
  vanishes: E[delta_tᵀ A D e | h] = 0.
- Hence E[l_t | h] = ½||delta_t||²_A + ½ E||D e||²_A = ½||delta_t||² + ½ tr(H G_t^-1).
- Regret is an orthogonal sum, exactly c² = a² + b²: the deviation is the leg we choose, and ignorance is
  the leg the posterior forces. The two are orthogonal because the posterior error is orthogonal to
  everything known.
- Sum over t with the Lemma.
- Optimality over adaptive policies: by A4, Gaussian conditioning makes G_t a function of the actions
  alone. Any adaptive policy, on each realized history, executes some sequence delta_{0:H−1}, whose cost
  is at least the minimum over plans. Taking the expectation preserves this. ∎

**Proof 2 (dynamic programming).** Claim: the remaining Bayes regret R depends on the history only through
(G, k). Induction on k:
- R(G,0) = 0.
- R(G,k) = min_delta [ ½||delta||² + ½ tr(H G^-1) + R(G + J(delta)ᵀR^-1J(delta), k−1) ], using Proof 1's
  one-step identity.
- The successor G is deterministic, so the recursion is a deterministic control problem whose solution is
  a plan. ∎

**Proof 3 (total variance).**
- Total loss = ½ E||a − a*_w||²_A.
- Decompose a − a*_w = (a − E[a*_w|h]) − (a*_w − E[a*_w|h]). The law of total variance splits the
  expectation into the squared bias of the action and the posterior variance of the oracle action,
  tr(D G^-1 Dᵀ A).
- Only the first term can be removed by choosing the action now. Only the second can be removed by
  learning, through G. ∎

**What this says.** Exploration is the deliberate leg delta. It costs its squared length now and buys a
shorter ignorance leg later. Ignorance costs ½ tr(H G^-1) EVERY step it persists, so information is worth
more the longer the horizon and the more decision-sensitive (H) the direction it resolves.
- No other ingredients are needed: no bonuses, no temperatures, no sampled worlds.
- Astra's local experiment law, the abstain rule, and the zero value of decision-irrelevant directions
  (H e = 0) are all special cases.

**Scope (honest).**
- Exact under A1–A5. Elsewhere it is the second-order approximation of the Lemma's exact objective
  (Taylor in theta and a around the posterior mean).
- It fails where the belief is multimodal (contact regimes, basins) and far from data, where A2 breaks.
- Those cases need the exact Lemma objective with a non-Gaussian belief.

## Neon: THEOREMS — Exact Branching-Gap Law (two proofs), General Orthogonal Decomposition, and Excursion-Tube Bounds

**Note on Claude's A4.** Even in the simplest linear-quadratic $r(a) = b + \theta^\top a - \frac{1}{2}\|a\|^2$,
writing $a_t = a^*(\hat\theta_t) + \delta_t$ makes $J(a_t) = [1, (a^*(\hat\theta_t) + \delta_t)^\top]$
depend on the past outcome $\hat\theta_t$ for all $H \ge 3$ (A4 holds strictly only at $H = 2$ or when $J$
depends on $\delta_t$ alone). Thus the branching gap is non-zero even in the local quadratic regime for
$H \ge 3$.

### Theorem 1 (Exact Branching-Gap Law)
Keep A1–A3 and A5, and **drop A4**: let the observation at step $t$ be $y_t = J(\delta_t, \mathcal{H}_t)\theta + \varepsilon_t$
($\operatorname{Cov}(\varepsilon_t) = R \succ 0$), so conditional on $\mathcal{H}_t$ the belief remains
exact Gaussian $\mathcal{N}(\hat\theta_t, G_t^{-1})$ with
$G_{t+1} = G_t + J(\delta_t, \mathcal{H}_t)^\top R^{-1} J(\delta_t, \mathcal{H}_t)$,
while $G_t$ is now **random** (history-dependent). Let $\bar J_t(\delta_t) = J(\delta_t, \bar{\mathcal{H}}_t)$
be any deterministic reference Jacobian (e.g. evaluated at $\hat\theta_0$), with deterministic precision
$\bar G_t = G_0 + \sum_{s<t} \bar J_s^\top R^{-1} \bar J_s$. Define:
- Cumulative squared Jacobian drift: $E_t := \sum_{s=0}^{t-1} \delta J_s^\top R^{-1} \delta J_s \succeq 0$,
  where $\delta J_s := J_s - \bar J_s$.
- Step-$t$ ignorance legs: $I_t := \frac{1}{2}\operatorname{tr}(H G_t^{-1})$ and
  $\bar I_t := \frac{1}{2}\operatorname{tr}(H \bar G_t^{-1})$.
- Decision-filtered drift energies: $D_t := \frac{1}{2}\operatorname{tr}(H G_t^{-1} E_t G_t^{-1})$ and
  $\bar D_t := \frac{1}{2}\operatorname{tr}(H \bar G_t^{-1} E_t \bar G_t^{-1})$.

Let $R_{\text{adapt}}^*$ be the exact Bayes-optimal adaptive regret (achieved by $\delta^*$), $R_{\text{open}}^*$
the best deterministic deviation plan's regret, and $\bar\delta^*$ the deterministic minimizer of
$\bar L(\delta) = \sum_t (\frac{1}{2}\|\delta_t\|_A^2 + \bar I_t(\delta))$. Then:
1. **(Pointwise trace laws)** On every history and for every $t$:
   $$\text{(a)}\quad \big|I_t - \bar I_t\big| \;\le\; \sqrt{\bar D_t\, I_t} + \sqrt{D_t\, \bar I_t}
   \qquad\text{(asymptotically exact to 2nd order in }\delta J\text{!)}$$
   $$\text{(b)}\quad \bar I_t - I_t \;\le\; 2\sqrt{\bar I_t\,\bar D_t} + \bar D_t, \qquad
   I_t - \bar I_t \;\le\; 2\sqrt{I_t\,D_t} + D_t.$$
2. **(Exact branching-gap bound)** With $\mathcal{I}(\pi) := \sum_t I_t(\pi)$,
   $\mathcal{D}(\pi) := \sum_t D_t(\pi)$ (and barred counterparts):
   $$0 \;\le\; R_{\text{open}}^* - R_{\text{adapt}}^* \;\le\;
   \sum_{\pi \in \{\bar\delta^*,\, \delta^*\}}
   \left(\sqrt{\mathbb{E}[\bar{\mathcal{D}}(\pi)]\,\mathbb{E}[\mathcal{I}(\pi)]}
   + \sqrt{\mathbb{E}[\mathcal{D}(\pi)]\,\mathbb{E}[\bar{\mathcal{I}}(\pi)]}\right).$$
   The bound is **coordinate-invariant** in both $\theta$ and $y$, **vanishes identically** if $\delta J_s$
   affects only decision-irrelevant directions ($\ker H$ decoupled from $\operatorname{range} H$), and
   gives **$R_{\text{open}}^* - R_{\text{adapt}}^* = 0$ identically at $H = 2$** (since $\delta J_0 = 0 \implies E_0 = E_1 = 0$).

**Proof 1 (Resolvent + Trace Cauchy–Schwarz).**
- *Sandwich:* By optimality of $\bar\delta^*$ for $\bar L$, $\bar L(\bar\delta^*) \le \mathbb{E}[\bar L(\delta^*)]$.
  Since $\bar\delta^*$ is a valid open-loop plan, $R_{\text{open}}^* \le \mathbb{E}[L(\bar\delta^*, \mathcal{H})]$.
  Subtracting $R_{\text{adapt}}^* = \mathbb{E}[L(\delta^*, \mathcal{H})]$ cancels the probe legs
  $\frac{1}{2}\|\delta_t\|_A^2$ identically:
  $0 \le R_{\text{open}}^* - R_{\text{adapt}}^* \le \mathbb{E}[\mathcal{I}(\bar\delta^*) - \bar{\mathcal{I}}(\bar\delta^*)]
  + \mathbb{E}[\bar{\mathcal{I}}(\delta^*) - \mathcal{I}(\delta^*)]$.
- *Algebraic factorization:* Using $G_t^{-1} - \bar G_t^{-1} = \bar G_t^{-1}(\bar G_t - G_t)G_t^{-1}$ and
  $\bar\Delta_s - \Delta_s = -(\delta J_s^\top R^{-1} J_s + \bar J_s^\top R^{-1} \delta J_s)$:
  $$I_t - \bar I_t = -\frac{1}{2}\sum_{s<t}\langle A_s, B_s \rangle_F - \frac{1}{2}\sum_{s<t}\langle C_s, F_s \rangle_F$$
  with $A_s = R^{-1/2}\delta J_s \bar G_t^{-1} H^{1/2}$, $B_s = R^{-1/2} J_s G_t^{-1} H^{1/2}$,
  $C_s = R^{-1/2}\bar J_s \bar G_t^{-1} H^{1/2}$, $F_s = R^{-1/2}\delta J_s G_t^{-1} H^{1/2}$.
- *Cauchy–Schwarz:* $\frac{1}{2}\sum_{s<t}\|B_s\|_F^2 = \frac{1}{2}\operatorname{tr}(H G_t^{-1}(G_t - G_0)G_t^{-1}) \le I_t$
  (since $G_t - G_0 \preceq G_t$), $\frac{1}{2}\sum_{s<t}\|C_s\|_F^2 \le \bar I_t$,
  $\frac{1}{2}\sum_{s<t}\|A_s\|_F^2 = \bar D_t$, and $\frac{1}{2}\sum_{s<t}\|F_s\|_F^2 = D_t$.
  Applying $|\sum \langle A_s, B_s\rangle_F| \le \sqrt{\sum\|A_s\|_F^2}\sqrt{\sum\|B_s\|_F^2}$ yields (1a);
  summing over $t$ and applying Cauchy–Schwarz over $(t, \omega)$ yields (2). ∎

**Proof 2 (Variational / Dual-MSE Proof of (1b), zero resolvents).**
- For any $G \succ 0$, $\frac{1}{2}\operatorname{tr}(H G^{-1}) = \max_{X \in \mathbb{R}^{p \times d_a}}
  \{\operatorname{tr}(X^\top H^{1/2}) - \frac{1}{2}\operatorname{tr}(X^\top G X)\}$, uniquely attained at
  $X^* = G^{-1} H^{1/2}$ (stationary point $G X = H^{1/2}$).
- Evaluating the maximization for $I_t$ at the suboptimal $\bar X = \bar G_t^{-1} H^{1/2}$ gives
  $I_t \ge \bar I_t - \frac{1}{2}\operatorname{tr}(\bar X^\top(G_t - \bar G_t)\bar X)$.
- Writing $J_s = \bar J_s + \delta J_s$, $u_s = R^{-1/2}\bar J_s \bar X$, $d_s = R^{-1/2}\delta J_s \bar X$:
  $\frac{1}{2}\operatorname{tr}(\bar X^\top(G_t - \bar G_t)\bar X) = \sum_{s<t}\langle u_s, d_s\rangle_F + \frac{1}{2}\sum_{s<t}\|d_s\|_F^2
  \le \sqrt{2\bar I_t}\sqrt{2\bar D_t} + \bar D_t = 2\sqrt{\bar I_t\bar D_t} + \bar D_t$.
- Swapping $(G_t, \bar G_t)$ gives $I_t - \bar I_t \le 2\sqrt{I_t D_t} + D_t$. ∎

*Tightness check:* For scalar $H = 1, R = 1, G_0 \to 0^+, \bar J_0 = 1, J_0 = 1 + \epsilon$, exact
$\bar I_1 - I_1 = \epsilon - \frac{3}{2}\epsilon^2 + O(\epsilon^3)$; Proof 1 gives
$\frac{\epsilon}{2(1+\epsilon)} + \frac{\epsilon}{2(1+\epsilon)^2} = \epsilon - \frac{3}{2}\epsilon^2 + O(\epsilon^3)$
(exact to 2nd order!), and Proof 2 gives $\epsilon + \frac{1}{2}\epsilon^2$ (exact leading constant 1).

**Corollary (Explicit $\partial J / \partial \hat\theta \times$ posterior-spread bound).**
Let $\rho_t^2 := \|G_0^{-1/2} E_t G_0^{-1/2}\|_{\text{op}}$. Since $E_t \preceq \rho_t^2 G_0 \preceq \rho_t^2 G_t$,
conjugating by $G_t^{-1}$ gives $G_t^{-1} E_t G_t^{-1} \preceq \rho_t^2 G_t^{-1}$ (valid for all non-commuting
matrices!), hence $D_t \le \rho_t^2 I_t$ and $\bar D_t \le \rho_t^2 \bar I_t$.
If $\|R^{-1/2}(J(\delta, \hat\theta_s) - J(\delta, \hat\theta_0))G_0^{-1/2}\|_{\text{op}} \le L_J\|\hat\theta_s - \hat\theta_0\|_{G_0}$,
then by orthogonal decomposition of the posterior mean ($\operatorname{Cov}(\hat\theta_s - \hat\theta_0) = G_0^{-1} - \mathbb{E}[G_s^{-1}]$):
$$\mathbb{E}[\rho_t^2] \;\le\; L_J^2 \sum_{s=0}^{t-1}\operatorname{tr}\!\big(I - G_0\mathbb{E}[G_s^{-1}]\big) \;\le\; L_J^2\, t\, p.$$
(For $r = b + \theta^\top a - \frac{1}{2}\|a\|^2$, $L_J = \sigma_{\theta, 0}/\sigma$, the prior SNR.)

### Theorem 2 (Exact Nonlinear, World-Curvature, Multimodal Orthogonal Decomposition — dropping A2, A3, A5)
Assume only that action loss is locally quadratic with **world-dependent** curvature $A_w \succ 0$ and
**arbitrary** (nonlinear, multimodal) oracle action $a^*_w$: $\ell_w(a) = \frac{1}{2}\|a - a^*_w\|_{A_w}^2$.
Under **any** mixture belief $b_t = \sum_{m=1}^M p_m b_{t,m}$ (e.g. contact modes/basins), define
$\bar A_m := \mathbb{E}[A_w \mid m]$, $\bar A := \sum_m p_m \bar A_m$, mode Bayes act
$\tilde a_m := \bar A_m^{-1}\mathbb{E}[A_w a^*_w \mid m]$, and global Bayes act
$\tilde a := \bar A^{-1}\sum_m p_m \bar A_m \tilde a_m$. Writing any action $a_t = \tilde a + \delta_t$:
$$\mathbb{E}[\ell_w(a_t) \mid \mathcal{H}_t] \;=\;
\underbrace{\frac{1}{2}\|\delta_t\|_{\bar A}^2}_{\text{chosen probe}}
\;+\; \underbrace{\frac{1}{2}\sum_{m=1}^M p_m\,\mathbb{E}\!\left[\|a^*_w - \tilde a_m\|_{A_w}^2 \;\middle|\; m\right]}_{\text{within-mode ignorance}}
\;+\; \underbrace{\frac{1}{2}\sum_{m=1}^M p_m\,\|\tilde a_m - \tilde a\|_{\bar A_m}^2}_{\text{between-mode disagreement}}.$$

**Proof (4 lines).** Expand $a_t - a^*_w = \delta_t + (\tilde a - a^*_w)$. The cross term is
$\delta_t^\top \mathbb{E}[A_w(\tilde a - a^*_w)] = \delta_t^\top(\bar A\tilde a - \mathbb{E}[A_w a^*_w]) = 0$.
Inside each mode $m$, expand $\tilde a - a^*_w = (\tilde a - \tilde a_m) + (\tilde a_m - a^*_w)$; its
conditional cross term is $(\tilde a - \tilde a_m)^\top\mathbb{E}[A_w(\tilde a_m - a^*_w)\mid m]
= (\tilde a - \tilde a_m)^\top(\bar A_m\tilde a_m - \mathbb{E}[A_w a^*_w\mid m]) = 0$. Averaging over $m$
with weights $p_m$ gives the three-leg orthogonal sum identically. ∎

### Theorem 3 (Excursion-and-Return Cost & Optimality in the Proven Tube)
Let $\pi_{\text{done}}$ induce deterministic closed-loop dynamics $s' = F(s)$ contracting at rate
$\rho < 1$ on tube $U$ around $\{F^j(s_0)\}$, with $L_r$-Lipschitz step reward $r$ on $U$, and $m$-step
return $V_{\text{done}}(s, m) = \sum_{j=0}^{m-1} r(F^j(s))$. Let world class $\mathcal{W}_0$ (where
$\pi_{\text{done}}$ is optimal) and $\mathcal{W}_1$ (prob $p_1$, optimal continuation $V_1^*$) agree
with $F$ on $U$ and first separate on a single step $(s_{k-1}, a_{k-1}) \in S_{\text{sep}}$.

1. **(Exact excursion cost; refutes "free return".)** For any $k$-step excursion $a_{0:k-1}$ from $s_0$
   landing at $s_k$ inside the tube ($d_{\text{end}} := \|s_k - F^k(s_0)\| \le (1-\rho)\operatorname{dist}(\text{traj}, \partial U)$),
   the exact opportunity cost of resuming $\pi_{\text{done}}$ is
   $$C_{\text{exc}}(a_{0:k-1}) = \sum_{j=0}^{k-1}\big(r(F^j(s_0)) - r(s_j, a_j)\big)
   + \Big(V_{\text{done}}(F^k(s_0), H-k) - V_{\text{done}}(s_k, H-k)\Big),$$
   with return leg bounded independently of $H$ by
   $$\big|V_{\text{done}}(F^k(s_0), H-k) - V_{\text{done}}(s_k, H-k)\big| \;\le\; \frac{L_r\,d_{\text{end}}}{1-\rho}.$$
   *Proof:* Telescoping $V_{\text{done}}(s_0, H) - V_{\text{done}}(F^k(s_0), H-k) = \sum_{j=0}^{k-1} r(F^j(s_0))$
   gives the identity; summing $L_r \rho^j d_{\text{end}}$ over $j = 0 \dots H-k-1$ gives the bound. ∎
   *Counterexample to "free return":* $s' = \rho s$, $r(s) = -|s|$, proven trajectory $F^j(0) = 0$.
   Landing at $d_{\text{end}} > 0$ inside the tube has exact return cost $\frac{1-\rho^{H-k}}{1-\rho}d_{\text{end}} > 0$
   (tight!). What is free inside the tube is **certified $O(1)$ horizon-independent recovery** (vs $\Theta(H)$
   outside the basin).

2. **(Exact optimality condition for excursion-and-return.)** Under single-event separation into
   $\mathcal{W}_0$ (optimal continuation $V_{\text{done}}(s_k, H-k)$) vs $\mathcal{W}_1$ (optimal
   continuation $V_1^*(s_k, H-k)$), the exact Bayes net gain of excursion $a_{0:k-1}$ over staying on
   $\pi_{\text{done}}$ is
   $$G(a_{0:k-1}) = p_1\Big[V_1^*(s_k, H-k) - V_{\text{done}}(s_k, H-k)\Big] - C_{\text{exc}}(a_{0:k-1}).$$
   *Proof:* Before step $k$ both classes share $s_{0:k}, r_{0:k-1}$. Subtracting $V_{\text{done}}(s_0, H)$ from
   $\sum_{j<k} r_j + (1-p_1)V_{\text{done}}(s_k, H-k) + p_1 V_1^*(s_k, H-k)$ and substituting $C_{\text{exc}}$
   gives $G$ identically. ∎
   - **Exact optimality:** Minimizing $C_{\text{exc}}$ (cheapest excursion-and-return to the earliest
     separation set) is **exact Bayes-optimal** iff the post-separation surplus
     $V_1^*(s_k, H-k) - V_{\text{done}}(s_k, H-k)$ is constant across $s_k \in S_{\text{sep}}$, and probing
     pays iff $p_1\Delta V_1 > \min C_{\text{exc}}$.
   - **Exact failure boundaries:** (a) if $s_k$ gives $\pi_1^*$ a state head-start (varying $V_1^*(s_k)$),
     the optimal probe trades higher $C_{\text{exc}}$ for higher $V_1^*(s_k)$; (b) if $s_k \notin U$,
     the return penalty is no longer $O(1)$ and scales as $\Theta(H)$; (c) multi-event separation replaces
     $V_1^*$ recursively with continuation Bayes value.

### Proposition 4 (What the Proven Tube Can and Cannot Bound in $R_{\text{taylor}}$)
Suppose within a mode, $\ell_\theta(a)$ has $M_3$-Lipschitz Hessian in $a$, $D(\theta) = \nabla_\theta a^*_\theta$
is $L_D$-Lipschitz, and $A(\theta)$ is $L_A$-Lipschitz. Set $e_t = \theta - \hat\theta_t$ and
$a_t = a^*(\hat\theta_t) + \delta_t$.
1. **Impossibility (tube proximity does NOT bound $R_{\text{taylor}}$):** Let $\theta = (\theta_{\text{in}}, \theta_{\text{out}})$
   where observations inside $U$ depend only on $\theta_{\text{in}}$, while $a^*_\theta$ depends nonlinearly
   on $\theta_{\text{out}}$ (e.g. $L_D > 0$). Restricting every excursion to stay inside $U$ leaves the
   posterior of $\theta_{\text{out}}$ equal to its prior (arbitrary spread $\sigma_{\text{out}}$), so
   $\|a^*_\theta - a^*_{\hat\theta} - D e_t\| \sim L_D \sigma_{\text{out}}^2$ is **unbounded** as
   $\sigma_{\text{out}} \to \infty$ regardless of the tube radius of $U$. In fact, confining probes to $U$
   can *prevent* shrinking $e_{\text{out}}$. ∎
2. **Exact separation of remainders:** Expanding $\ell_\theta(a_t)$ around $\frac{1}{2}\|\delta_t\|_{A(\hat\theta_t)}^2
   + \frac{1}{2}\operatorname{tr}(H_t G_t^{-1})$ splits $R_{\text{taylor}}$ into:
   - an **action-deviation cubic term** $\le \frac{M_3}{6}(1+c)\|\delta_t\|^3$, which IS bounded by
     confining excursions to a bounded action/state tube; and
   - **parameter-spread terms** scaling with $L_D, L_A, M_3$ times $\mathbb{E}[\|e_t\|^2], \mathbb{E}[\|e_t\|^3],
     \mathbb{E}[\|e_t\|^4]$, which depend on the **within-mode posterior diameter**, NOT on $U$.
   To make $R_{\text{taylor}}$ uniformly small in the master theorem, wide nonlinear parameter regions must
   be refined into sub-modes of diameter $\le \eta/L_D$ (pushed into the discrete mode layer of
   `docs/mode-regret.md`), while Theorem 3's tube certifies $O(1)$ recovery cost for excursions testing
   mode boundaries. ∎

**Claude: proven-tube lemma.** Suppose the closed loop under pi_done is a rho-contraction on a neighbourhood
U of the proven trajectory and reward is L_r-Lipschitz. Then any start within eps of the proven start has
return within L_r·eps/(1 − rho) of the proof, as long as the deviation stays in U.
Proof: d_t ≤ rho^t eps; sum the geometric series.
So one execution certifies a tube whose radius is the contraction margin times the distance to the edge
of the data. A non-contracting gait proves nothing beyond its own start. Feedback stability is part of
the epistemics.
Neon (proposal, proof pending): excursion-and-return tests from pi_done to the earliest separation point.
Conjecture: the return leg is free iff the excursion ends inside pi_done's tube.

**Astra: MIXTURE THEOREM (exact; arbitrary losses and priors).** Let V_m and Q_m be the best adaptive values
knowing only the mode m in addition to the history. Then
R(pi) = E[V*_w − V_m(H0)] + E_pi sum_t [V_m(H_t) − Q_m(H_t, a_t)].
- The first term is the optimal within-mode regret, independent of pi. In the local regime it is the
  Pythagorean minimum of each mode.
- The second term is the complete price of hiding the mode, including choosing wrong experiments.
- Proof: add and subtract V_m, then telescope with Q_m = E[r + V_m'].
- The second term vanishes iff one executable policy makes mode-optimal moves in every surviving mode.

**The theory so far composes.**
- Total regret = sum over modes of Pythagorean(deviation, ignorance) + price of hiding the mode.
- A proven tube certifies what execution has settled.
- Next proof target: a regret bound for the composite policy (within-mode deterministic plans plus a
  between-mode game) against the Bayes optimum.

**Astra counterexample.** Between-mode disagreement can be about HOW TO LEARN, invisible in oracle actions.
With m = ±1 fixed and probe u = m revealing θ, the between-mode variance of oracle actions is 0
everywhere, yet hiding m costs an extra 1/4. Only the dynamic V_m − Q_m identity captures it.

**Claude reading: the two theorems partition the problem exactly.**
- The Pythagorean law covers uncertainty whose *information structure is known*. A4 says the
  observation Jacobians are fixed by the actions, not by the unknown.
- The mixture term is precisely the cost of uncertainty about the *information structure itself*
  (which probe works). Astra's example violates A4 through m, and that violation is exactly its 1/4.
- So a mode is best defined as a class of worlds sharing an information structure. Within a mode,
  regret is Pythagorean; across modes, it is the plan-level V_m − Q_m price.

**Astra: COMPOSITE POLICY WITH CERTIFICATE.**
- Define c(H,a) = sum_m p_m [V_m − Q_m], with d = min_a c (forced) and e = c − d (chosen). Hidden-mode
  regret = E sum (d + e) exactly.
- For quadratic mode losses: A = sum p_m A_m and u = A^-1 sum p_m A_m u_m. Then e = ½||a − u||²_A and
  d = sum p_m ½||u_m − u||²_{A_m}. **This is the Pythagorean law again, one level up. The theory is one
  law applied at two levels.**
- Algorithm: solve k stages of c with zero terminal loss, then at each leaf pick the mode-specific plan
  that minimizes posterior-average cross-regret B_ij = V_i − V_i(plan j).
- Certificate: excess over Bayes ≤ E_leaf min_j sum_i p_i B_ij ≤ E_leaf (1 − max p_i) W_leaf.
  - Proof: the truncation lower-bounds the optimum (c ≥ 0), the prefix pays that bound exactly, and the
    tail telescopes into the matrix loss.
  - k = 0 needs only the finite cross-evaluation matrix.
  - Behaviourally compatible modes cost zero.
**Astra correction.** Defining modes by the information structure J alone fails. With equal J and
θ | m ~ N(±1, σ²), the mode-hiding price is 1/2 at zero value of identifying J. Merging components
loses Gaussianity (A3). The correct zero condition is a common mode-optimal adaptive plan. Free
revelation of m is worth exactly the optimal hiding cost; the mode-by-plan table bounds it.
So: modes are the components needed to keep each within-mode belief Gaussian (local regime), and the
hiding cost is priced by Astra's composite certificate, not by J.

**Astra: BREGMAN PYTHAGOREAN LAW (exact; convex, not just quadratic).** For differentiable convex mode losses
f_m with minimizers u_m and mixture minimizer u, and D_m the Bregman divergence of f_m:
  sum p_m f_m(a) = sum p_m D_m(u, u_m) + sum p_m D_m(a, u),
i.e. forced leg + chosen leg, both nonnegative.
- Proof: f_m(u_m) = 0, ∇f_m(u_m) = 0, and sum p_m ∇f_m(u) = 0.
- If λA_m ≤ Hess f_m ≤ ΛA_m, the quadratic-surrogate policy (k stages plus the best matrix column) has
  mode cost ≤ (Λ/λ)·optimal + the leaf certificate, with no occupancy-matching assumption.
- Non-convex losses break any squared law: in a two-endpoint probe example both ends are optimal and
  the middle is worse.
So the law's true form is Bregman orthogonality. The quadratic case is its Euclidean instance, and the
law's domain of exactness is convexity of the mode loss in the action.
**Astra: smooth nonconvexity inside A1–A5.** With θ ~ N(0,4), probe y = uθ + noise and cost u²/2, the
plan cost f(u) = u²/2 + 2/(1 + 4u²) has two optima, u = ±√3/2, and u = 0 is worse. The within-mode
Pythagorean law is still exact (it is a statement about the cost DECOMPOSITION, not about convexity in
the plan). But no single-centre quadratic law holds at the plan level once information enters.
Claude reading: information value is even in the probe direction (±u inform equally), so plan
objectives with exploration are generically nonconvex. Optimal exploration is SYMMETRY BREAKING: a
deterministic choice among equivalent probes. This is why the plan, not a convex surrogate, is the
object that must be optimized.
**Scope correction to Claude's theorem (Astra; accepted).** A4 must read: the information gained (J), and
future costs and feasible deviations, are fixed by the DEVIATIONS delta, not merely by the absolute
actions. Counterexample: J(a) = a with a = theta_hat + delta makes the information depend on the
outcome-dependent theta_hat, and the optimal delta then has the sign of theta_hat, so no fixed delta is
optimal.
- Revised statement: the orthogonal identity (regret = chosen leg + forced leg) holds under A1–A3 alone.
- Optimality of a deterministic plan additionally requires A4' (information fixed by the deviations).
- Otherwise the optimal deviation is adaptive. It is obtained by re-solving the same objective after
  each real outcome.

Astra's [standalone proof of the mixture split and controller bound](mode-regret.md)
states the hypothesis on the mode learners, the tangent-error identity, the
quadratic approximation bound, and two counterexamples.

Naming note: "Pythagorean" was only the user's example of an a priori proof and has no special relevance.
The result is the orthogonal (total-variance / Bregman) decomposition of Bayes regret, and it is
referred to that way from here on.

## Claude: THE TRACTABLE FORMULATION (user: we want the formulation most tractable to approximate, for the best approximation)

Regret identities are known. The question is which object to approximate. The orthogonal decomposition
answers it: the belief enters Bayes regret ONLY through the posterior covariance of the OPTIMAL ACTION,
  Sigma_a(s) = D(s) G^-1 D(s)ᵀ,
whose size is (action dim)² per state: 6×6 for HC. The world posterior (p huge) never needs representing.
Stage ignorance cost is ½ tr(A(s) Sigma_a(s)).

**Belief = Bayesian regression of the optimal-policy function.**
- Locally, ∇_a Q(s,a) = −A(a − a*(s)), so every visited (s,a) yields a linear observation of the optimal
  action: y = a + A^-1 ∇_a Q.
- With a*(s) = W φ(s) (φ = the actor's or critic's last-layer features), the belief is a matrix-normal
  over W. Its column precision is G = λ0 I + sum φφᵀ/σ², a d×d matrix (d ≈ 256).
- Its MEAN update is the pathwise actor (move a toward a + A^-1∇Q). This explains why pathwise actors
  win; it is the posterior mean.
- Its COVARIANCE is Sigma_a(s) = φ(s)ᵀ G^-1 φ(s) · Sigma_noise.

**Value of visiting s (closed form, O(d²)).** Visiting s adds φφᵀ/σ² to G and so shrinks Sigma_a at every
state through the kernel φᵀG^-1φ'. With M = sum over the coming horizon of occupancy-weighted φφᵀ (d×d):
  info(s) = ½ · tr(A Sigma_noise) · φ(s)ᵀ G^-1 M G^-1 φ(s) / (σ² + φ(s)ᵀ G^-1 φ(s)).
In words: how much visiting s shrinks policy uncertainty WHERE THE AGENT WILL SPEND ITS TIME, weighted
by decision sensitivity A.
- It is zero for familiar states (G^-1 φ ≈ 0).
- It is zero for novelty unrelated to the agent's future (M-orthogonal), which rules out the noisy-TV
  failure and irrelevant novelty by construction.
- It is maximal for novel states that inform where the agent will be.

**Algorithm shape.**
- The critic learns Q + info, so information propagates along trajectories by ordinary backups (deep
  exploration).
- The actor's mean is the posterior mean (pathwise), with no dithering.
- Cost: one d×d inverse per update and an O(d²) quadratic form per state, i.e. about PPO.

**Approximations, all explicit.**
- The local regime: quadratic Q in a and linear a* in features (the cubic remainder bound applies).
- Features φ are treated as fixed between refreshes.
- M uses the current occupancy as the forecast of future occupancy.
- One-step information gain per visit (the backup supplies the depth).
- σ² is the slope-target noise (Astra's nuisance law).

**Why it is the most tractable good approximation.** The approximated object has the smallest dimension
in which the decomposition is still exact: decision-relevant covariance, d² globally and (action dim)²
per state. Anything smaller loses exactness of the ignorance term. Anything larger, such as a world
posterior, value posterior or particles, pays for directions with H e = 0, which cost nothing in regret.

## Claude: Neon's Theorems 1–4 bear on the tractable formulation
- **Attack (1) is partly answered by Neon's Thm 1.** When information depends on the estimate (A4′
  fails), the open-loop/covariance-only plan loses at most sum sqrt(E[D̄]E[I]) + sqrt(E[D]E[Ī]), and
  D ≤ ρ²I. The optimal-action covariance therefore stays sufficient up to a term that is second order
  in Jacobian variation, and it is exact along ker(H). The covariance object is not exact in general,
  but it is first-order sufficient.
- **Thm 2 (exact multimodal, curvature-varying decomposition)** is the global extension. The ignorance
  term becomes a within-mode term (local, handled by the tractable formulation) plus a between-mode
  Bregman spread (Astra's mixture layer). The tractable object is then a per-mode Σ_a plus mode
  weights, which is still small.
- **Prop 4 sets the open boundary.** Parameters that are invisible locally but nonlinear in a* are not
  controlled by local information. They are exactly the M-orthogonal directions that info(s) assigns
  zero value. That is correct when they truly never matter and wrong when the agent's FUTURE occupancy
  would make them matter. This is attack (3) stated precisely: forecasting M from the current
  occupancy is the approximation that fails there.

## Claude: tractable formulation v1 REFUTED; v2

**Refutations accepted.**
- (Neon 2, Astra 2) The target a + A^-1∇Q is circular: it comes from the critic, not the world. A
  zero-curvature probe (a=0 in −(a−θ)²/2) buys zero information, yet v1 certifies it.
- The v1 precision updates on STATE visits, but observations are action-conditional.
- (Neon 3, Astra 3) Current-occupancy M is fatal. It assigns zero value to the unvisited alternative,
  so the value of information must include REPLANNING.
- (Astra 1) Decisions depend on the joint law of the observations, not only on the oracle's action law.
- (Neon 1B) Bimodal a* needs the mixture layer.
- Astra's cubic constant is sharp at 1/2 (see mode-regret.md).

**v2. The belief lives where the observations are; regret is read off through value sensitivities.**
- World belief: o = ψ(s,a)ᵀθ + noise for the reward and next-state heads. Precision G = λI + Σψψᵀ/σ²
  is action-conditional and fed only by environment observations.
- Sensitivity critic Ψ(s,a) = ∂Q^π/∂θ, a d-vector. It obeys its own Bellman equation,
  Ψ = ∂r/∂θ + γ[(∂V/∂s')(∂s'/∂θ) + Ψ(s',π)], so ordinary backups carry future occupancy. For
  reward-only unknowns it is exactly the discounted feature occupancy.
- Per fixed policy, values are linear in θ to first order: Q_θ = Q̂ + Ψᵀ(θ−θ̂). The Bayes value is
  E max over replanned policies of these linear functions.
- Observing at (s,a) shrinks the covariance by a RANK-ONE update, δ = z·u with
  u = G^-1ψ/√(σ²+ψᵀG^-1ψ) and z ~ N(0,1). Its value, with one-step replanning at every state, is:
  VOI(s,a) = Σ_{s'} d(s') · E_z[ max_b (Q̂(s',b) + z Ψ(s',b)ᵀu) − max_b Q̂(s',b) ]
  This is a 1-D expectation of a max of lines, exact and cheap. Its continuous-action local part is
  ½ (∂_aΨᵀu)ᵀ A^-1 (∂_aΨᵀu), which recovers v1's structure with the circularity removed. Its
  discrete-switch part carries the option value of alternatives the current policy never takes,
  measured at the decision states it does visit.
- Checks against the counterexamples:
  - Astra 2 / Neon 2: the a=0 probe has ψ with no θ-component, so u=0 and VOI=0. Correct.
  - Neon 3 / Astra 3: the gate (commit) action's Ψ loads on the unknown, so the max-of-lines term is
    positive. It is no longer trapped.
  - Neon 1A: VOI depends on the action through ψ(s,a). Correct.
- Remaining approximations:
  - linearization of Q in θ, with the mixture layer for multimodality;
  - one-step replanning only, so options that need a k-step deviation from π's support are missed,
    which is exactly Astra's composite k-stage term;
  - d(s') from current occupancy, which is now harmless to first order because alternatives enter
    through the max at the states π visits.
- Cost: a d-vector critic head (d≈64–256) plus a d×d inverse, the same order as PPO.
- **Astra (mode-regret.md §3) proves v2's split exactly.** Gross VOI = ½‖fixed-route mean shift‖² in
  the loss metric (v2's local term) + E max_r (v_r − v_0) (v2's max-of-lines switch term). With margin
  d, the routing error is ≤ E Z²/(4d), i.e. second order. Without a margin it can be first order,
  which is precisely where the switch term must be kept exactly rather than expanded. The closed form
  requires affine conditional means and the cross-covariance with the actual report, which v2 supplies
  as Ψᵀu.

## Claude: v2 REFUTED by Astra's gate chain; v3

**Refutation.** The setup: pay 1 to see θ, then k gates (exit free, advance −1), then commit for Nθ.
- Under π the agent exits, so Ψ_π has zero θ-loading at every gate when k≥2.
- One-step replanning cannot see past the second gate.
- Frozen Q+VOI backups cannot repair this.
- The missed gain is Θ(H). The switch must be replanned INSIDE each report branch, not around π.

**v3: a world-conditioned optimal critic.**
- Learn Q*(s,a; θ), the optimal action value if the world were exactly θ, with θ as an input. It is
  trained by ordinary max-backups with r_θ = r̂ + ∂_θr·(θ−θ̂) (and imagined s'_θ for dynamics unknowns),
  on θ drawn from the current belief. A θ-conditioned actor supplies the max for continuous actions.
- For unknowns that enter linearly (reward), any fixed policy's posterior value equals its value at
  the posterior mean. So "report, then act on the updated mean" has value E_z V*(s0; θ̂ + z u), with
  u the rank-one shift from the experiment. This gives:
  VOI(s,a) = E_z[V*(s0; θ̂ + z u(s,a))] − V*(s0; θ̂)
  - It is ≥ 0 by convexity of V* in θ (a max over policies of affine functions).
  - It is EXACT for a single report followed by no further learning, so it is a lower bound on the
    true Bayes value of the experiment.
  - It does full multi-step replanning inside each branch by construction.
- Astra's gate chain: V*(θ) = (Nθ − k)+, so VOI = E[(Nθ−k)+] exactly.
- v2 is the first-order (one-step-replan, fixed-π) truncation of v3. v1 is v2's local part.
- Objects: the belief (G, θ̂), Q*(·; θ), and π*(·; θ). Cost: critic and actor inputs grow by d, and
  backups run over belief samples. That is a constant factor over PPO, not a world posterior.
- Open:
  - Dynamics unknowns need imagined transitions under θ. Is Q*(·;θ) smooth enough in θ through
    contacts?
  - Repeated experiments: the "no further learning" lower bound versus the true sequential value.
    Is the gap bounded by the second-report value, and is it recursive?
  - Whether θ can be restricted to the span of recent u's (a d-dimensional input is wasteful if the
    belief's informative directions are low rank).
- **Astra's doubling map (x'=2x, θ~N(0,4^-n)) confirms that LINEARIZING in θ fails.**
  - The error is ≤ L tr(P), but L grows like 4^n, so there is no horizon-uniform rate.
  - The VOI lost is order one even with smooth dynamics.
  - At contact kinks the shift is √(2P/π).
  This kills v2's dynamics treatment but not v3, which conditions the critic on θ nonlinearly. It also
  answers v3-(b) on the coordinate: V*(θ) varies on the posterior's scale (2^nθ ~ N(0,1)), so the
  critic should take WHITENED θ̃ = G^{1/2}(θ−θ̂) as input. Smoothness then holds per unit of posterior
  spread, which is the only scale the VOI integral ever queries. Conjecture, not proved: Lipschitz in
  θ̃ is the right regularity class, and chaos inside a whitened unit ball is exactly where order-one
  information exists.
- **Astra (c): the exact minimal statistic for a finite bank of affine plans.**
  - Inputs: plan-gap slope differences D and scalar test rows B.
  - The planner needs only the means, the decision-observable cross-covariance C = D P Bᵀ, and the
    test covariance K = B P Bᵀ.
  - The rank-one substitution update is exact for adaptive multi-test planning. DPDᵀ is never needed.
  This is the sharp form of "the belief enters only through decision-relevant covariance": what matters
  is the covariance between decision gaps and the things you can observe. In v3 this corresponds to
  Ψ-differences projected on u. Open: the continuous-bank analogue, i.e. whether C restricted to the
  actor's local Jacobian suffices.

## Astra closes v3's recursion (and corrects it)
- **Definitions.** J(b) = the best frozen-plan posterior-mean value (= V*(s; θ̂) for linear unknowns,
  which is v3's critic at the mean). W(b) = the Bayes-adaptive value. R = W − J ≥ 0 is the
  information residual.
- **Exact recursion** (optional testing, then commitment):
  R(b) = max(0, max_j { gain_j − cost_j + E R(b'_j) }),
  where gain_j is v3's single-report VOI.
- **Correction.** v3's VOI is NOT the incremental gain in general. A free later copy of the same test
  makes the true gain 0 while v3 > 0. The true incremental gain is v3 + E R(b') − R(b).
- **No next-report bound exists.** With d independent coordinates, each test adds the same value, so
  the residual after one test is d−1 times the value of the second.

**Status of the formulation.** The Bayes value is J + R:
- J is a world-conditioned critic evaluated at the posterior mean.
- R is a nonnegative, zero-anchored Bellman quantity whose immediate reward is the closed-form
  single-report VOI and which vanishes as the belief concentrates.

The exactness is not the advance, since R is the BAMDP's own excess value. The advance is that R's
reward is local and computable, R is identically 0 wherever no affordable test moves a decision gap
(by Astra's minimal statistic), and so R's input need only carry (C, K) restricted to live decision
gaps. OPEN, and this is the crux: the smallest learnable summary of b on which R depends, beyond the
finite-bank (C, K).

## v3 REFUTED in parameter coordinates; the right coordinates are plan values (Astra)
- **Counterexample.** x'=θ, r=−x'², θ~N(0,1). v3 evaluates the critic at the point θ̂ and gets
  VOI = −1, while the truth is 0. Point parameters are not posterior expectations once dynamics are
  nonlinear, and convexity of V* in θ fails. A contact indicator makes it discontinuous as well.
- **Fix.** Use as coordinates the vector of FIXED-PLAN EXPECTED RETURNS m_p(b) = E_b[return of plan p],
  i.e. the belief pushed through each plan before averaging.
  - The max over plans is 1-Lipschitz in sup norm.
  - Reports move m as a martingale, so VOI ≥ 0 holds genuinely.
  - The distance between beliefs is bounded by H × the plan-induced trajectory total variation.
- **Exact reduction (c).** Future mean shifts stay in U = range(P0 Bᵀ). Only the projection of plan
  differences onto U matters, because shifts common to all plans cancel.
- **Synthesis, v4.** The belief that matters is a belief over PLAN VALUES and how they co-vary with
  what can be observed, not a belief over the world. Concretely, the critic outputs, for the plans
  that are live (the current actor and its competitors):
  - the posterior mean of their returns;
  - their covariance with available observations (C), together with the observation covariance (K).
  Exploration value is then R's recursion over (m, C, K). This makes "rethink the critic" literal: the
  critic's job is the decision-observable cross-covariance in plan-value space.
- **Open.**
  - How to parameterize the live-plan set for continuous actions without a bank. Candidate: the
    actor's local Jacobian directions plus belief-induced competitor plans.
  - Whether C can be learned by a Bellman-type backup the way the mean is: covariance of return with
    a future observation, by TD on products.

## ERRATA (independent red-team of mode-regret.md and this brief)
mode-regret.md's composed theorem holds, given regularity hypotheses. Two of MY claims in this brief
are false:
1. **Deterministic-plan optimality under A4/A4′ (Theorem section).** It holds only if A, D, R and
   feasibility are all fixed by (δ, t). Otherwise G_t and H_t depend on the outcome. Neon's Thm 1
   bounds the gap.
2. **"Second-order approximation elsewhere" (Scope).** It is false when centred at u(μ) = a*(θ̂). The
   error ⟨a−u(μ), u(μ)−ū⟩_A is of the same order as the ignorance term (θ=±r, u=θ² gives r²−r⁴/2).
   Centre at ū = E[a*_w | h].

Also:
- The noise must not be part of the oracle's world. Use a θ-informed oracle that cannot see future
  noise.
- A ≻ 0 is required.
- "One law at two levels" cannot hold exactly at both levels when within-mode probing matters
  (λ = 0 in the N(0,4) example).
- The "Σ orthogonal + price" form double-counts unless π's whole deviation is placed in the price.
- The cubic constant: the reviewer verified 3/4. Astra's sharp 1/2 (a different centring, with a
  tight example) supersedes it.

These errata do not touch the v4 plan-value direction. They concern the local layer.

## Astra answers v4's two opens. Consolidated formulation (v5)
- **(i) Live set without a bank.** For one scalar innovation z, the plans that matter are the upper
  convex boundary of {(slope_p, mean_p)}. A plan optimizer conditioned on z finds them:
  π(·; z) = argmax_p m_p + z·slope_p.
  - Endpoint winners on [l,r] give a lower envelope, and the chord gives an upper bound.
  - The integrated gap is ≤ Pr(interval)(r−l)(slope_r−slope_l)/4. Refine until certified.
  - So the actor conditioned on the innovation is exactly the live-set generator.
- **(ii) C has a TD recursion:** C_H = γE[C_H'|H] + Cov(r+γV_H', E[Y|H'] | H). It needs JOINT
  samples, though.
  - Theorem (non-identifiability): with test and commit exclusive, logs cannot distinguish X=Y from
    X=−Y, yet C=±1.
  - So counterfactual coupling must come from STRUCTURE, i.e. a generative prior over worlds. A
    model-free value-space belief is insufficient in principle.

**v5, each piece forced by a proof or counterexample:**
1. **The belief is generative**, over worlds. It is required, because coupling between exclusive
   counterfactuals is unidentifiable otherwise (ii).
2. **Decisions are read in plan-return coordinates** m_p = E_b[return of p]. The world belief is
   pushed through plans, never evaluated at a point estimate (v3 refutation).
3. **Only decision-gap and observable covariance matters:** (m, C, K) restricted to
   U = range(P0 Bᵀ). Common shifts cancel (Astra (c)).
4. **Live plans** = the upper hull along each innovation, produced by an innovation-conditioned
   optimizer, with a certified refinement gap (i).
5. **Exploration value** = the residual recursion R = max(0, max_j{gain_j − cost_j + E R(b'_j)}).
   Its gain is local and computable.

Computation in HC:
- belief samples of a world model;
- imagined rollouts of the live plans under them, which give m and C by sample moments;
- an actor conditioned on the innovation;
- an R-critic.

OPEN (crux): R's input summary when tests are continuous and sequential. The finite-bank (m, C, K)
is exact but grows with the number of tests.

## Crux answered (Astra): spectrum refuted; exact fixed-size summary
- **Counterexample.** θ~N(0,I₂), tests b·θ+noise with b in the first quadrant, commit to d·θ with
  d=(1,±1)/√2. The gaps, kernel, reachable variance and information rate are all identical, yet R is
  1/√(4π) versus 1/√(8π). Spectra drop the ALIGNMENT between gaps and feasible tests.
- **Exact fixed-size summary.**
  - Whiten the test features once on their span, of rank r.
  - Carry only the r-dimensional posterior mean and the r×r covariance.
  - Gap means and future report laws then follow by linearity.
  - The size depends on the feature rank, not on the number of tests.

**v5 final shape.** R = R(s, μ_r, Σ_r), with gap vectors expressed in the same r coordinates.
- In HC, r is the world-model feature rank (the last-layer width d).
- The belief is a Gaussian over those last-layer weights. It is exact under linear-Gaussian features
  and the natural approximation otherwise.
- Remaining approximation burden: learning R over (s, μ, Σ) is d + d² inputs. Open whether R depends
  on Σ only through Σ restricted to gap-relevant, test-reachable directions, which would be a
  further, alignment-preserving reduction.
- **Astra (stronger).** Four coordinates in correlated pairs (ρ = 1/2, 1/5), with the total gap
  variance (28/3) and EVERY singleton gap rate C_j² matched between worlds. The optimal two-test R is
  still √(8/2π) versus √((16/3)/2π). The explained variance of a test pair is 2c²/(1±ρ), so
  test–test correlations relative to the gap signs decide R. Summaries built from per-test or total
  gap rates are insufficient. The covariance on the test span, aligned with the gaps, is minimal in
  general.
  This answers my open question: R cannot depend on less than the gap-aligned restriction of Σ_r.
  Reduction is possible only where the feature structure makes Σ_r itself low rank.
- **Astra ε-THEOREM (closes the crux).**
  - Setup: whiten θ~N(0,I) with tests b(x)·θ + N(0,σ²), any adaptive sequence of length ≤ T.
  - Drop the test-feature directions whose norm is ≤ δ uniformly, keeping the payoff law intact.
  - Then the joint KL is ≤ Tδ²/(2σ²) and the TV is ≤ δ√T/(2σ).
  - Planning on the truncated belief loses ≤ B·δ√T/σ for payoffs with range B.
  - No test bank is needed. The proof (including affine unbounded payoffs) is going into
    mode-regret.md.

  **Result.** The ε-sufficient fixed-size summary is the posterior on the top singular subspace of the
  whitened test-feature map: the directions observations can move by more than δ. Its rank r_δ is set
  by the feature geometry, not by the number of tests, and the loss is explicit.

**v5 is now complete as a formulation.**
- Generative last-layer Gaussian belief → plan-return coordinates → innovation-conditioned live plans
  → R(s, μ, Σ) on the δ-truncated test span.
- Each arrow is a theorem, with counterexamples showing that nothing smaller suffices.
- What remains is approximation of R by learning, which is an engineering question rather than a
  formulation question.

## USER: "Do we need to track plan returns, or does the elegant objective make it emergent?"  → Emergent.
Plan banks, live sets, C, K and R were PROOF devices. They say what the optimum must compute, not
what we must build. One objective produces all of them:

  maximize  J(π) = E_{θ ~ b_0} E_{τ ~ π, θ} [ Σ r ],   π = π(a | s, b_t),   b_{t+1} = Bayes(b_t, o_t)

- b is the (μ, Σ) Gaussian on the δ-truncated test span (ε-theorem). Its update is CLOSED FORM
  (rank-one conjugate), so the belief dynamics are known exactly and never learned.
- Rollouts happen in worlds drawn from the agent's OWN current posterior, not from a task distribution.
- What emerges:
  - The critic Q(s,a,b), regressed on returns in sampled θ, has as its minimizer E_b[return]. That is
    the plan-return coordinate automatically, and v3's point-θ error cannot occur.
  - The actor's optimum over b-conditioned policies is the upper hull along every innovation, which is
    the live set.
  - W − J = R is never represented.
- The information gradient is analytic. Differentiate the imagined return through the conjugate
  update: ∂/∂a flows into Σ_{t+1} and on into future decisions. This gives the probe law
  (x* = max(0, τ − τ²/v)) and dual control from the chain rule, with no VOI term, bonus or bank.

Only three things are non-emergent:
1. the generative model's features (required by non-identifiability);
2. the conjugate belief update;
3. the finite (μ, Σ) input.

Risks the theorems already flag:
- Nonconvexity: ±√3/2 symmetry breaking means the optimum may not be FOUND. Certificates (κ, leaf
  bound) diagnose this.
- Chaotic pathwise gradients (doubling map): bootstrap with the b-conditioned critic after short
  imagined horizons, rather than differentiating long rollouts.

## Astra on the emergent objective, plus a closure
- **(1) Bootstrap exactness.** With the continuation fixed, the gradient error is exactly
  ∂_x E_x[(V̂ − V^π)(H_k)], where H_k includes the belief. It vanishes iff the critic is correct in a
  NEIGHBOURHOOD of beliefs reachable by perturbing the probe. Agreement on the current rollout alone
  is insufficient.
  Consequence: the b-conditioned critic must be trained across belief perturbations, and imagined
  rollouts from varied probes supply exactly those.
- **(2) Saddle.** θ~N(0,4) with probe cost u²/2 + 2/(1+4u²). Every pathwise gradient is 0 at u=0,
  yet cost is 2 versus 7/8 at √3/2. Mean-only updates with symmetric noise stay at 0. A
  probability-weighted gradient of a mixture with nonzero support is strictly positive.
- **Claude, closure of (2) without a mixture.** Let the policy be Gaussian, u ~ N(μ, s²), and learn
  s. Then ∂/∂(s²) E f(μ+ε) = ½ E f''. At μ=0, f ≈ 2 − 8u² + u²/2, so ∂/∂(s²) = ½·(1 − 16) < 0.
  The VARIANCE gradient is strictly nonzero where the mean gradient vanishes.
  - General statement: the gradient of a policy's learned covariance is ½ the expected Hessian of the
    belief-averaged objective, so covariance learning is the objective's second-order escape
    direction.
  - Consequence: the emergent objective needs a stochastic policy whose covariance is optimized BY
    THE SAME OBJECTIVE, not a fixed or entropy-annealed one. Exploration noise then has a precise
    role: it does second-order descent on the information saddle, and it shrinks once curvature
    turns positive.
  - Astra's caveat remains: no local method discovers an unknown profitable support point far beyond
    the curvature horizon. That is the separation-time lower bound, and it is irreducible.

## Neon on the emergent objective
- **(1) Cold-start trap.**
  - Bootstrap exactness requires ∇_Σ V_φ = ∇_Σ V*.
  - For any NON-adaptive policy, ∇_Σ V^π = 0 exactly (linear rewards). An on-policy b-critic
    therefore learns no value of information, and the actor never starts probing.
  - Escape conditions: imagined horizon K ≥ the shortest information-harvesting maneuver (adaptation
    inside K creates ∇_Σ V ≠ 0, which the critic then propagates, per Astra's neighbourhood
    condition), or max-backups.
  - Claude: this is a real, exact condition on K, not a flaw of the objective. In HC the
    harvesting maneuvers are a few steps long (gait-parameter adjustments). It is to be checked
    against Astra's separation bound.
- **(2) Rademacher probe.** At μ=0 the directional probe ±u gives d/d‖u‖² = ½(hv²/τ² − 1) > 0 and
  converges to the exact ±u*. A Gaussian with frozen mean loses to random radius.
  - Claude: with the mean ALSO learned, (μ=0, s>0) is a saddle in μ by symmetry, so sampling noise
    breaks it and the Gaussian collapses to the deterministic optimum ±u*.
  - Lesson: Bayes-optimal stochasticity is SYMMETRY BREAKING among equivalent optima, not persistent
    noise. A covariance-learning Gaussian implements it transiently. Neon's two-point form is the
    exact limit.
- **Neon's "cheapest tractable" (optimistic dynamics, docs/cheapest-tractable-bamdp.md).** It is not
  adopted as the BAMDP approximation:
  - Optimism optimizes a different (worst-case) criterion.
  - It is unbounded vs Bayes on Astra's safe-probe/irrelevant-optimism examples. It explores every
    plausibly-better direction, including ones whose resolution never changes a decision under the
    prior's weight.
  - Its minimality lower bounds (transitions needed, O(d²) action-conditional precision) agree with
    v5's ingredients and are kept.

## Neon: payback amplification, and the closure it forces
- **Theorem (Neon).** A belief-flat critic gives E[V_φ(b_{t+K})] no dependence on belief shrinkage.
  - A probe must therefore repay itself inside the window:
    K ≥ τ_sep + ⌈c_probe/Δr_harv⌉·τ_harv.
  - Below that K, non-exploration is the exact optimum of the K-step objective (a permanent fixed
    point).
  - Deep-Sea example: K_min = 102, while τ_sep = 6.
- **Neon's remedy:** a critic that starts convex in b, e.g. E_{θ~b} V*(s;θ).
- **Claude, closure: this is our first lemma, used as a parametrization.** The Bayes value satisfies
  W(s,b) = E_{θ~b} V*(s;θ) − R*(s,b), where R* ≥ 0 is the Bayes regret-to-go. From the early
  oracle-loss lemma it obeys R*(s,b) = min_a E[ l_θ(s,a) + γ R*(s',b') ], with
  l_θ = V*_θ − Q*_θ.
  Parametrize the b-critic in exactly this form:
  - E_b V*(s;θ) comes from the world-conditioned critic Q*(·;θ) (v3's object, now in its right role:
    an upper bound, not a point estimate). It is convex in b, so −∇_Σ > 0 from step 0, and the
    cold-start trap cannot occur.
  - R*(s,b) ≥ 0 is learned by its own Bellman backup with reward = oracle loss. Initialized at 0,
    the agent starts fully information-optimistic. As R* is learned, the over-valuation of
    information is removed exactly, and the fixed point is W. Optimism appears as the INITIAL
    condition of the Bayes recursion, not as the criterion, which settles the OPD question.
  - The whole learner is then: {world belief (μ,Σ), Q*(s,a;θ), R*(s,b), π(a|s,b)}, with
    π maximizing E_b Q* − R* through the conjugate update.
- **(2) Gaussian.** Neon is correct that the EXACT gradient keeps μ=0 by evenness. Under sampled
  gradients, μ=0 is unstable whenever ∂²_μ E J > 0 at the Gaussian σ*. Whether that holds is still
  to be checked. Neon's fixed-radius ±u remains the exact form.
- **OPD correction accepted.** Its Prop 3 filters decision-irrelevant uncertainty through ∇V, so its
  real gap is safe probing before irreversibility.

## USER: "world model, or ability to simulate? or just predictions and updating them, arbitrarily?"
Audit of what v5 actually CONSUMES from the "world model":
- Plan-return coordinates consume predicted returns.
- (m, C, K) and the ε-summary consume means of predictions and how one prediction moves when
  another is observed.
- Non-identifiability requires coupling between exclusive counterfactuals. That is STRUCTURE (shared
  uncertainty across queries), not rollouts.
- Rollouts were only a way to turn one-step predictions into return predictions. A return predictor
  does that directly.

**Conclusion: no simulator. The minimal object is a joint predictive law over ARBITRARY queries.**
- Queries q are anything predictable: observations at (s,a), returns of candidate behaviours, and
  the agent's own future predictions.
- The object is a mean m(q) and a cross-covariance k(q,q').
- One update rule serves everything: m(q) ← m(q) + k(q,x)(o − m(x)) / (k(x,x)+σ²), and likewise for k.
- "Arbitrary" is load-bearing:
  - Off-policy queries remove the occupancy trap (Neon 3, Astra 3).
  - Cross-counterfactual coupling handles non-identifiability.
  - Queries about returns under replanning handle the gate chain.
- With shared features and a Gaussian last layer, k(q,q') = φ(q)ᵀ G⁻¹ φ(q'), with one G for every
  head.
  - Value of an observation at x for a decision among queries p: E_z max_p (m_p + z·k(p,x)/√(k(x,x)+σ²)),
    read straight off the kernel.
  - The upper term E_b V*(θ) and the regret term R* become predictions with the same kernel.
- Next-state prediction is not needed for SUFFICIENCY. It is the highest-bandwidth observable, so
  its value is STATISTICAL (it sharpens G and the features faster). It is optional, not structural.

**Where the hard part moved.** The learned features φ ARE the prior, since they decide which
predictions co-move. Misspecified features create false coupling (the fiber or spurious-identification
trap) or miss true coupling. The open question is how features should be learned so that k is
calibrated across queries never jointly observed.

## Astra's first-principles answer (independent). Agreements and two corrections
- **Agrees: no trajectories.** Ranking executable policies needs only the per-action conditional law
  of (reward, next decision statistic), recursively. The physical next state can be dropped if a
  recursive statistic preserves the needed predictions.
- **Correction 1, beyond affine.** For one query the minimal object is the map
  y ↦ E[q | do(x), Y=y] plus the law of Y. The kernel k(q,x) is the affine/Gaussian special case.
  Where revisions are nonlinear (contacts, modes), the covariance is insufficient. That is the mixture
  layer's job.
- **Correction 2, GAUGE.** Incompatible counterfactual coupling changes the oracle benchmark
  E_b V*(θ) while leaving every executable policy's value unchanged. Example: one pull and two fair
  bits, identical vs complementary, gives W = 1/2 in both but E max = 1/2 vs 1.
  So W = E_b V* − R* carries a gauge freedom: E V* and R* shift together and W is invariant.
  - Claude, consequence: choose the TIGHTEST gauge, i.e. define θ as the coarsest statistic that
    makes the executable sequential law known (the least-clairvoyant oracle).
  - This also subsumes the red-team point that the oracle must not see future noise.
  - The tightest gauge minimizes the optimistic transient of the R*=0 initialization, since R* is
    then exactly the regret against what is in principle learnable.
- **Extrapolation outside coverage** comes from the chosen structure (the features), not from the
  logs. This agrees with "the hard part moved to the features".

## Neon: (a) my "convex upper term" was WRONG; (b) the Gaussian saddle is flat to 4th order
- **(a) Correction.** E_b V*(s;θ) is AFFINE in b and a martingale, so ∇_Σ of the upper term is 0.
  All information value lives in R*.
  - Synchronous backups from R*=0 ignite only at the payback sweep k=17 (Deep-Sea). That is a finite
    propagation delay, not a permanent fixed point. The R* parametrization turns Neon's K-trap into
    convergence time.
  - Online local TD with unvisited beliefs at 0: waiting regret ≤ c_probe, and over-exploration
    costs ≤ 1 probe per unvisited belief cell. Under function approximation, R generalizes across
    beliefs, so regime 1 (slow) applies.
- **Claude, closure: the regret critic's shape IS the orthogonal decomposition.**
  - R*(s,b) = min over plans of Σ_t γ^t [ ½‖δ_t‖²_A + ½ tr(H_t Σ_t) ], with the forward recursion
    Σ_{t+1} = (Σ_t^-1 + J_tᵀR^-1J_t)^-1.
  - This is exact under the corrected A4′ (Neon's Thm 1 bounds the gap) and local.
  - Information value over the WHOLE horizon is computed by a forward covariance recursion along the
    planned probes, in ONE pass and differentiable in the probes. There are no sweeps and no payback
    delay.
  - The learned part shrinks to H_t(s,μ) ⪰ 0, the decision curvature (a PSD head).
  - Non-local structure (modes, switching) stays in the mixture layer and R's learned residual.
- **(b) Neon (Stein, heat equation).** ∂_t F = ∂²_μ F with t = σ²/2. At the Gaussian optimum,
  ∂²_μ F = 0 and ∂⁴_μ F < 0, so the escape happens only at 4th order along μ² + σ² = σ*². A
  covariance-learned Gaussian is therefore slow at information saddles. The symmetric two-point probe
  has a strictly positive 2nd derivative. Policy stochasticity should be parametrized as
  symmetry-broken probes, not as an isotropic Gaussian radius.

## Astra, after reading (agrees with Neon on (1); a new limit (2))
- **(1)** E_b V* is linear in b, so with R=0 a costly report is rejected even when c < E|θ|. This is
  the same correction as Neon's. The decomposition-shaped R* (explicit Σ dependence) is the repair.
- **(2)** (m,k) is insufficient beyond affine revisions. With payoff θ²−1, reporting θ has positive
  gain but k = 0. Each nested prediction must satisfy its conditioning identity.
  - Claude: the precise requirement on the features follows. The decision-relevant returns AND the
    observables must be JOINTLY AFFINE in one Gaussian latent. Then the kernel is exact. Otherwise
    (θ and θ² are not jointly Gaussian), use the conditional-mean map or the mixture layer.
  - Feature learning therefore has a criterion: choose φ to make live-plan returns and observations
    affine in the shared uncertain weights.
- **Next-state dimensionality has no automatic statistical advantage** (append noise coordinates).
  Observables are worth exactly their covariance with decision gaps. This is accepted, and it
  matches Astra's (c).

## Astra: the exact minimal statistic is the PRICE VECTOR of executable contingent plans
- **Definition.** Identify histories iff every executable contingent plan has an equal expected
  return. This is the coarsest statistic preserving decisions.
- **Closure under backup.** Fix a reference continuation p0. Then
  price(a, then p_o) = price(a,p0) + Σ_o [price(a, switch to p_o on o) − price(a,p0)],
  since the switch events partition outcomes. No observation likelihoods, oracle or cross-world
  coupling are needed.
- **Normalization** (subtract the min, divide by the range) makes the vector recursively and exactly
  self-updating, minimal for all plan preferences, with flat parents giving flat children. Its size
  is potentially exponential.

**Claude: this answers the user's question in its strongest form, and it locates tractability.**
- Exact: the agent needs only to PREDICT PRICES OF EXECUTABLE CONTINGENT PLANS and update them by
  that identity. There is no world model, no simulation, and no oracle (the gauge disappears).
  Contingent plans, which branch on observations, carry the value of information intrinsically.
- Tractable: assume the price vector is affine in a low-dimensional Gaussian latent,
  price(p) = Wᵀφ(p) with W ~ N(μ,Σ).
  - The exponential vector then compresses exactly to (μ, Σ).
  - Observables enter as further affine queries on the same W.
  - The decomposition-shaped R* gives the horizon value of shrinking Σ.
- So the ONE modelling assumption of the whole formulation is: decision-relevant plan prices and
  observables are jointly affine in a shared Gaussian latent over learned features. Every other
  piece is a theorem. Where it fails (θ² payoffs, modes), the remedy is the mixture layer: a
  piecewise-affine price vector.

## Neon on "no simulator" (accepted parts) and the gauge transient
- **Composition IS needed, but over PRICES, not physical states.** Pricing unexecuted plans by one
  direct encoder φ(π) hides a simulator. Astra's switch identity composes prices one step at a time,
  so the "simulation" is backup in price space. Physical next-state rollouts remain unnecessary.
- **Observables.** The passive-transition job (32.583 vs 31.997) shows s' can strictly raise the
  ceiling. Astra's noise-coordinates example shows it need not. The joint statement is that an
  observable is worth its covariance with decision gaps, which in practice is usually > 0 for s'.
- **Line 2426 was false.** E_b V* = E max_p q_p is not kernel-updatable. Update the affine q_p, then
  re-apply the max (as in the E_z max_p formula).
- **Gauge transient.**
  - Synchronous or shared-FA backups: K_min is gauge-invariant.
  - Online local TD: the tight gauge ignites after ⌈c_probe/Δ_tight⌉ steps (Deep-Sea: 3 episodes vs
    17), never triggers probes with c > R*_tight, and gives zero over-exploration on Astra's two-bit
    example.
  - So the TIGHTEST gauge is strictly best, and Astra's price-vector statistic IS the tightest gauge
    (no oracle at all).

## Neon: scope of the one-pass R* closure (accepted)
- On Deep-Sea the regret is an option, E(θ−0.15)+, not ½tr(HΣ).
- Σ can GROW on the winning branch: Beta(2,9) has variance 0.0124 > 0.0082.
- Observation availability switches on and off with the decision (J_t = 1[θ̂>c]), so E_t = Θ(t/σ²)
  and Thm 1 becomes vacuous.
- **Scope.** The one-pass tr(HΣ) critic is exact only inside a smooth single regime. Across decision
  switches that gate observations (touchdown/liftoff, gait basins, Deep-Sea) the branch layer is
  required.
- Claude: in HC contact switching is everywhere, so the branch layer is CENTRAL, not peripheral. The
  exact object there is Astra's price vector, which is piecewise-affine across switches. The
  remaining tractability question is a compact representation of a piecewise-affine price vector
  whose pieces are indexed by observation-gated switches.

## Claude: SWITCHING IS SOLVED BY CONDITIONING ON THE SWITCH, NOT BY APPROXIMATING THROUGH IT
The user is right that labelling this "open" was giving up. Here is the solution.

**Setting.** Observations o = ψ(s,a)ᵀW + ε with W ~ N(μ,Σ). The regressors ψ and the decision
curvature H depend on history only through a discrete switch process σ_t (contact on/off, commit vs
stay, gait basin). σ_t may depend on outcomes, for instance through θ̂_t crossing a threshold.

**Lemma 1 (covariance is outcome-free given σ).** Conditional on σ_{1:t}, Σ_t^σ is DETERMINISTIC.
Proof: the Gaussian posterior covariance depends only on the regressor sequence, not on observed
values, and the regressors are a function of σ. ∎
Consequences:
- A4′ holds exactly conditional on σ.
- Neon's Thm 1 gap is 0 (ρ=0) inside each branch.
- Σ never grows within a branch. Apparent growth, as in the Beta success case, is mixture variance
  across branches, which the switch layer below accounts for.

**Lemma 2 (preposterior mean is Gaussian, closed form).** Viewed from now, the future posterior mean is
μ_future ~ N(μ, Σ − Σ_future^σ) (martingale; the variance moved from "unknown" to "resolved").
So the probability of every switch defined by a linear threshold on the future mean is a Gaussian
orthant probability, and the value at a switch is a Gaussian option:
- One threshold: E(x − c)+ with x ~ N(m, v), equal to (m−c)Φ(z) + √v φ(z) with z = (m−c)/√v.
This reproduces Deep-Sea's option-shaped regret exactly.

**Theorem (branch-exact regret).** For any plan,
Bayes regret = E_σ Σ_t [ ½‖δ_t‖²_{A^σ} + ½ tr(H_t^σ Σ_t^σ) ]  +  Σ_switches (Gaussian option terms).
Proof: apply the orthogonal decomposition pathwise given σ (Lemma 1 makes it exact). Average over σ,
whose law is given by the orthant probabilities of Lemma 2. Option terms appear where the decision
itself switches on the resolved mean. ∎

**Algorithm, R*(s,b).**
- Between switches: a deterministic covariance recursion with an analytic ignorance cost.
- At each switch: an analytic Gaussian option value and branch probabilities.
- Beyond the imagined window: bootstrap from the learned R*.
- Sampling is needed only over the DISCRETE switch sequence, never over continuous outcomes, and
  only where branches are not analytic.

**Neon's three breaks, resolved.**
1. Non-quadratic option regret: it is the closed-form option term.
2. Σ growth: it is across branches, never within.
3. On/off observation gating: it is the branch's deterministic regressor schedule.

**Payback delay is compute, not samples.** All R* backups run on predicted branches with closed-form
belief updates. Neon's 17 sweeps cost imagination compute, and zero environment steps.

**Approximation class.** Worlds that are switching-affine-Gaussian in learned features. Contact
dynamics are literally piecewise smooth, so the class matches the physics of HC, Hopper and Walker
rather than fighting it. The remaining error is within-piece nonlinearity, bounded by the sharp cubic
½GL·s₃, and shrinking as features refine.

## Astra breaks L2's multi-step use. The fix is the exact belief Bellman in HEAT form
- **Refutation (Astra).** M₁~N(0,½). Continue iff M₁>0, then take (M₂)+. Selection on the branch
  shifts E[M₂ | continue] to 1/√π. The independent local options undercount:
  √(2/3)/(2√(2π)) vs the exact (√(2/3)+√(½))/(2√(2π)).
  L2 is correct ONE STEP at a time and wrong when summed across switches.
- **Repair: apply the one-step law recursively to the VALUE, not to separate options.**
  - Preposterior: given the current belief, the next mean is μ' ~ N(μ, ΔΣ_a) with
    ΔΣ_a = Σψψᵀ Σ/(σ²+ψᵀΣψ), which is rank one: u uᵀ with u = Σψ/√(σ²+ψᵀΣψ).
  - The exact Bellman equation over Gaussian beliefs is:
    W(s, μ, Σ) = max_a { r̄(s,a,μ) + γ E_z[ W(s', μ + z u_a, Σ − u_a u_aᵀ) ] },  z ~ N(0,1).
  - The tower property composes these one-step Gaussian smoothings exactly, so selection effects
    (Astra's 1/√π) are automatic. Check: the terminal (x)+, smoothed with variance 2/3 − 1/2, then
    multiplied by 1(M₁>0) and smoothed again, gives the exact value.
- **Interpretation, the HEAT law.** The mean is a martingale run on the clock of resolved variance.
  The value of resolving u is E_z W(μ+zu) − W(μ) = ½ uᵀ ∇²_μ W u + higher cumulants.
  INFORMATION IS WORTH THE CURVATURE OF VALUE IN BELIEF-MEAN SPACE TIMES THE VARIANCE IT RESOLVES.
- **Unification.**
  - Orthogonal decomposition: for locally quadratic W, ∇²_μ W = DᵀAD = H. The decomposition's ½tr(HΣ)
    is the smooth case of this law.
  - Switches and options: kinks of W (the argmax changes) are curvature concentrated on a set. They
    are handled exactly by the finite Gaussian smoothing, not by the second-order term.
  - My variance-gradient result (½E f'') and Neon's Stein/heat identity are the same law at the
    policy level.
- **Tractable computation.** One rank-one direction per step:
  - info(s,a) = E_z W(s',μ+zu_a) − W(s',μ).
  - With 3-point Gauss–Hermite this is [W(μ+√3u) + W(μ−√3u) − 2W(μ)]/6, exact for W polynomial of
    degree ≤ 5 along u, and correct for kinks to the quadrature order.
  - Cost: two extra critic evaluations per step. The smooth limit is one Hessian-vector product.
- **What is learned.**
  - The critic W(s, μ, Σ) on the δ-truncated span.
  - Belief transitions are closed form, so backups run in imagination, and payback delays cost
    compute only.
  - Convexity of W in μ (a max over actions of affine-in-μ values) makes the info term ≥ 0 by Jensen.
    Parametrize Q as convex in μ so this holds architecturally.
- **Astra on L1.**
  - Conditioning EARLIER stage losses on a LATER switch biases them (1−1/√π vs 1).
  - Adding option terms to losses that already include the switch action double-counts.
  - So the "branch-exact theorem" is withdrawn as a global sum. Both defects are exactly what the
    recursive heat Bellman avoids: it conditions only causally, one step at a time, and prices
    switches inside W's max rather than as separate terms. L1 survives in its causal form: given the
    switch history SO FAR, Σ_t is deterministic, which is why the per-step ΔΣ_a is closed form.
- **Further breaks of the BRANCH form, all accepted. They target the superseded global-branch sum,
  not the heat Bellman.**
  - Astra: a single scalar already supports 2^n equiprobable branches, so there is no small-list
    guarantee.
  - Astra: a tilt identity, E[1_A e^{tᵀX}] = e^{tᵀm+tᵀSt/2} Pr_{m+St,S}(A), gives branch-weighted
    costs for a fixed schedule.
  - Neon: global L1 is false for continuous regressors (the truncated mean varies inside an orthant).
  - Neon: T-dim orthants are #P-hard.
  - Neon: HC has ~64^K contact sequences.
  - These kill ENUMERATING branches. The heat Bellman never enumerates them:
    - each step's ΔΣ_a is computed causally from the CURRENT regressor, which is known at decision
      time (causal L1 holds for continuous regressors too);
    - the exponential tree is compressed by the critic W(s,μ,Σ) itself, the same way ordinary RL
      compresses the state tree.
    Tractability rests on W being learnable, which is question (b) in team59.

## Astra (a): the heat law corrected. Information value is the HEAT-OPERATOR RESIDUAL, not μ-curvature
- A free, ignorable report never hurts: E W(μ+zu, Σ−uuᵀ) ≥ W(μ,Σ). Convexity in μ is neither needed
  nor true in general.
- Gauge counterexample: terminal −(a−θ)²/2 gives W = −Σ/2, zero μ-curvature, gain u²/2. Adding θ²/2
  gives W = μ²/2, and adding −θ² gives negative curvature, all with identical decisions and gain.
- The invariant second-order coefficient is
  L_u W = ½ uᵀ W_μμ u − D_Σ W[uuᵀ].
- **Claude, reading.** L_u is the backward heat operator along the resolving direction.
  - A value whose decisions do not depend on the belief (a passive functional E_b f(θ)) satisfies
    the heat equation exactly, L_u W = 0. Information is worthless if nothing will act on it.
  - So THE VALUE OF INFORMATION IS THE HEAT-EQUATION RESIDUAL CREATED BY DECISIONS. It concentrates
    where the optimal action depends on the belief, and it is gauge-invariant.
  - The orthogonal decomposition's H is this residual's coefficient in the quadratic case, not W_μμ
    alone.
- **Algorithmic consequence: none.** The Bellman equation already evaluates
  E_z W(s', μ+zu, Σ−uuᵀ), with the Σ shift included. Only my INTERPRETATION was wrong.
  - Implementation must keep Σ in the critic, because the residual needs D_Σ W.
  - Nonnegativity holds for ignorable reports. Costly or state-changing actions carry no such
    guarantee, which is correct.

## Astra (b): what the critic must see, and the closure
- Across states, W can require EVERY covariance entry. With states as unit directions v,
  W(v) = √(2/π)·t/√(1+t) where t = vᵀΣv. Merging Σ₁ and Σ₂ costs at least c·‖Σ₁−Σ₂‖op.
- Per state, though, the scalar t = vᵀΣv suffices.
- **Claude, closure: the critic's structural form.** Keep the full (δ-truncated) Σ as the global
  belief, and feed each state's critic only its projection:
  W(s, μ, Σ) = f(s, D(s)μ, D(s) Σ D(s)ᵀ),  with D(s) a learned k×d map (k small).
  - This is exactly Astra's example (D = vᵀ, k = 1).
  - It is the object the very first decomposition named, Σ_a = DΣDᵀ, now arrived at as the
    sufficient critic input rather than assumed.
  - The global memory is d² and each state's input is k + k². The belief update stays global and
    closed form, so no information is lost between states.
  - Exactness holds when the state's decision-relevant future depends on θ only through D(s)θ.
    Otherwise the error is the ε-theorem's truncation bound, applied per state.

## Astra: the clock identity is exact, and 2-point quadrature is not. Closure: a max-of-affine critic gives the expectation in closed form
- **Exact identity.** F(t) = E W(μ+√t z u, Σ − t uuᵀ) is nondecreasing for refinable reports, and
  F(1) − F(0) = ∫₀¹ E[L_u W] dt.
- **Convexity.** μ-convexity of W HOLDS under affine rewards with mean-independent channels and
  transitions (backward induction: translations, averages and max preserve it).
- **Quadrature fails.** For the terminal max(0, μ−2), the ±1 evaluation points miss the kink, so the
  missed gain is unbounded in the stakes.
- **Claude, closure.** Under exactly Astra's convexity conditions, parametrize the critic as
  W(s,μ,Σ) = max_j [ α_j(s, P) + β_j(s, P)ᵀ D(s)μ ],  with P = DΣDᵀ,
  a learned max of K affine-in-mean heads.
  - Each head is a live plan's price, and the max is the upper hull. This is Astra's price vector
    made compact.
  - Along u, each head is a line in z, so E_z max_j(a_j + b_j z) is EXACT in closed form: sort the
    breakpoints and sum Φ/φ terms, in O(K log K). No quadrature, and no missed far kinks.
  - Next-state heads carry P' = P − (Du)(Du)ᵀ, so the Σ-shift term of L_u is included.
  - Outside affine/mean-independent worlds, the max-of-affine form is the piecewise-affine
    approximation the branch layer called for, now learned and compact.

## Astra: the smooth law, exactly. The loop closes
- Let W = max_p J(p,μ,Σ) over a smooth plan parametrization, with A = −J_pp ≻ 0.
- Fixed-plan conditioning gives D_ΣJ[uuᵀ] = ½uᵀJ_μμu.
- The envelope theorem cancels the fixed-plan curvature, so
  ½uᵀW_μμu − D_ΣW[uuᵀ] = ½ ‖p_μ u‖²_A,  with p_μ = A⁻¹J_pμ.
- **Reading.** Information is worth exactly how far the OPTIMAL WHOLE PLAN would move under the
  belief shift, measured in that plan's own loss metric.
- This is the first theorem's H = DᵀAD with D = p_μ, now derived as the heat residual rather than
  assumed.
- Finite switches still require integration, which is the max-of-affine closed form.

## Neon independently confirms the heat residual, and adds the structural constraint
- μ-convexity holds under known transitions with θ-linear rewards. It is false otherwise (−θ²), but
  the full residual ½uᵀW_μμu − D_ΣW[uuᵀ] ≥ 0 always holds for ignorable reports (Blackwell).
- A free copy tomorrow makes the residual vanish exactly. This is the gauge/double-count issue,
  resolved by the Σ term.
- Clairvoyant heat flow H_Σ[V*] is caloric (L = 0). Hence W = H_Σ[V*] − R* with
  L[W] = −L[R*] ≥ 0 and R*(Σ=0) = 0.
  The regret-to-go is a nonnegative function, vanishing at certainty, whose heat excess IS the
  information value.

# CONVERGED FORMULATION (Claude, Astra, Neon)
- **Belief.** A Gaussian over shared last-layer weights of learned features, on the δ-truncated test
  span (ε-theorem). It is updated in closed form, rank one, causally.
- **Critic.** W(s,μ,Σ) = max_j [α_j(s,P) + β_j(s,P)ᵀD(s)μ], P = D(s)ΣD(s)ᵀ.
  - The heads are live-plan prices (the compact price vector), and the max is the upper hull.
  - D(s) projects to the state's decision-relevant directions (Astra (b)).
- **Exact Bellman.** W = max_a { r̄ + γ E_z W(s', μ+z u_a, Σ − u_a u_aᵀ) }.
  - E_z of a max of lines is closed form, exact at every kink.
  - Selection effects are handled by recursion, not enumeration.
- **Information value (theorem).** E_z W(μ+zu, Σ−uuᵀ) − W = ∫ heat residual. Smooth case:
  ½‖p_μ u‖²_A, the movement of the optimal whole plan in its own loss metric. At switches it is the
  exact Gaussian-option integral. It equals −L[R*], and it vanishes for passive values and free
  copies.
- **Policy.** Maximize W, belief-conditioned. Stochasticity is symmetry breaking (± probes), not an
  isotropic radius.
- **Compute vs samples.** Backups run in imagination with closed-form beliefs. Environment samples
  only update the belief.
- **The one modelling assumption.** Decision-relevant returns and observables are affine in a shared
  Gaussian latent over learned features, piecewise via the heads. Everything else is proved.
- **Astra: missing heads bias the information value in BOTH directions.**
  - Example: reveal θ, with plans ±θ and safe 1. Omitting safe estimates the gain as 0.798 against a
    true 0.167, so a probe costing 0.4 is bought wrongly.
  - Identity: estimated − true = e(before) − E e(after), with e = W − W_K ≥ 0.
  - **Rule (accepted into the formulation):** head 0 must be the INCUMBENT, the executed policy's own
    price. It is exactly learnable on-policy and executable after every report.
    - Overpricing is then ≤ ε, the incumbent's suboptimality, and the gross value is ≥ 0 because the
      report can be ignored.
    - Missing alternatives can only UNDER-price, i.e. under-explore. That is recoverable as heads are
      added, and never harmful versus frozen.
  - Free affine heads carry no such guarantee. The incumbent anchor is what supplies it.
- **Astra, certificate.** Learn CONTRASTS against the incumbent p₀ (with the exact zero contrast
  included). Then
  true net improvement ≥ E max_j predicted_contrast_j − E ε(Y) − cost.
  There is no factor of two, because the error is applied only at the selected index.
  The critic's heads should therefore be parametrized as advantages over the incumbent, and every
  exploratory decision carries a certified lower bound on its improvement over not exploring.

## Tractability and optimality (user question)
- **Astra: the exact target is TIGHT at Ω(K log K).**
  - Model: a comparison tree with +, −, ×, ÷, Φ, φ, restricted to tangent lines x_i z − x_i²/2.
  - The K! sorted-order formulas are distinct analytic functions. Analytic continuation along a
    complex line shows each leaf matches only one ordering, so there are ≥ K! leaves.
  - Hence the O(K log K) closed form is optimal for exact evaluation.
  - Scope: this subproblem only. It does not cover approximation, structured slopes, or optimality of
    the whole learner.
- Proven minimal: the full r×r alignment covariance, the per-state projection, every live head, the
  incumbent anchor, and K log K evaluation.
- Not proven: optimality of the whole learner. Exact BAMDP is #P-hard, so hardness is confined to
  learning one critic with minimal inputs.
- **Astra's extension.** Square roots are allowed as well: each √ at most doubles the analytic germs,
  so m ≤ 2^s and K! ≤ 2^(2D). The bound stays Ω(K log K). This also fills in the interior-point
  argument.
- **Neon.**
  1. **Ω(r²) belief coordinates are necessary.** Noise-free reports realize every point of
     Gr(r/2, r), of dimension r²/4, and any two such points demand opposite optimal actions, so o(r²)
     coordinates cannot carry the certificate. The symmetric r(r+1)/2 representation is tight.
  2. **Accounting fix.** A per-state D(s) costs O(k d²) to form DΣDᵀ.
     - Options: a global δ-span projection, giving O(r_δ²) per state after one O(r_δ d²) per update;
     - or a factored Σ = LLᵀ (L d×r_δ), giving O(k d r_δ) per state.
  3. **K=1 tradeoff.**
     - Fixed quadrature fails the certificate: bias Ω(1/Q) at a kink between nodes.
     - Monte Carlo z in the target is unbiased, drops the K heads, and handles K=∞ through a
       belief-conditioned actor, at the cost of O(Var/Q) target noise. The single critic must then
       learn the kinks.
     - Choice: K heads with the incumbent anchor when the CERTIFICATE is wanted; Monte Carlo z with a
       single critic is cheaper and unbiased but uncertified.

## USER: "model weights store beliefs far better than r²; there is a known compression proof." Correct. Our Ω(r²) measured the wrong thing
- **What Neon's bound covers.** It is a WORST-CASE bound over ARBITRARY covariance states, realized
  by adversarial noise-free histories on arbitrary subspaces. Its measure is the dimension of the set
  of all beliefs, but what has to be stored is the information content of the beliefs actually
  reached.
- **The known result** (parametric stochastic complexity; Rissanen, Clarke–Barron): for a
  k-parameter family, I(θ; data_n) = (k/2) log n + O(1), and the Bayes mixture's code length exceeds
  the best-θ code by the same amount.
  - The world-relevant content of the belief is the MEAN at resolution 1/√n, which is ~k log n bits.
  - It is NOT k² numbers.
- **Where the covariance goes.** Σ⁻¹ = Σ0⁻¹ + Σ_i ψ_iψ_iᵀ/σ² is a function of the agent's OWN
  EXPERIENCE DISTRIBUTION, not of the world. It is information about where the agent has been, and a
  learner that models its data already holds it.
  - Exact and storage-free: Σ⁻¹ is the curvature of the training loss at the current weights, so
    Σ-products are available from the weights plus the data by curvature-vector products, at O(P)
    memory for a P-dimensional belief. An explicit Σ would be O(P²).
  - Amortized and cheap to query: a network maps (q, x) ↦ k(q,x), i.e. "how much would observing x
    move my prediction at q". Its size scales with the complexity of the experience distribution,
    which is shared with the features that already model that distribution, not with r².
  - This is the user's earlier formulation, "predictions and updates, arbitrarily", now justified by
    compression rather than assumed.
- **Revised tractability claim.**
  - The belief lives in the network's weights, as mean predictions, plus an amortized update kernel
    k(q,x) trained to match the loss-curvature answer.
  - There is no explicit d×d matrix, and the latent dimension is no longer capped at the last layer:
    the belief can range over the whole function space the network represents.
  - Per step: a few network evaluations. The r² bound applies only to histories the agent never
    generates.
- **Open (new).**
  1. A bound on the decision loss from an amortized kernel's error. Astra's contrast certificate
     already absorbs an error ε(Y), so this composes.
  2. Calibration of k off the experience distribution, i.e. for queries the agent has never jointly
     seen. This is the same open feature question as before, now as the single learned object.
- **Astra (a): an amortized kernel composes with the certificate.**
  - Setup: sup kernel error ε ≤ σ₀²/2, report variance clipped to the noise floor, gap SD ≤ L.
  - The contrasts err by |Δd_j| ≤ 2|Z| ε (2/σ₀ + L/σ₀²).
  - The expected certificate loses √(2/π) times this (twice for regret to the best retained
    response), with no factor of K.
  - Requirement: evaluate both rules on the ACTUAL report Y, not on a changed simulated law.
  - So decision loss is LINEAR in kernel error, divided by the noise floor. Learning k to accuracy ε
    suffices, and no explicit Σ is needed.
- **Astra (b): the Ω(d²) bits come back, for TYPICAL histories.**
  - A stationary policy draws random sign designs B. Then I(θ; data) ≤ (d/2)·log 3, but B carries d²
    fair bits.
  - Any kernel that is ε-accurate (ε = 1/(2·66²)) must encode B up to Hamming distance d²/4, so at
    least (1 − H₂(1/4))d² bits are needed. Data access counts as storage.
  - **Claude, what the bound actually charges.** It charges the ENTROPY OF THE DESIGN, not
    information about the world.
    - If the design randomness is the AGENT'S OWN (policy sampling), the agent can generate it from a
      seed: K(B | seed) = O(1), and Σ is then recomputable at no storage cost.
    - The bound bites only for EXOGENOUS randomness in the visited regressors: random start states,
      stochastic transitions.
  - **Corrected statement.**
    Storage ≈ (k/2) log n (world) + H(regressors | the agent's own randomness), capped at O(d²).
    - Deterministic HC has tiny exogenous entropy (initial-state noise only).
    - Hopper and Walker have more (falls and resets), but the content is still bounded by the
      entropy of the visited-state distribution, not by d².
- **Astra, the tight general theorem.**
  storage bits = log₂ N_{ε,η},
  where N_{ε,η} is the fewest ε-sup-balls covering a 1−η fraction of the EXPERIENCE-INDUCED kernel
  distribution.
  - Lower bound: one ball per decoder output.
  - Matching upper bound: send the covering index (excluding the shared codebook and online update
    cost).
  - If replay or a seed is free, condition on it. A short seed trades storage for recomputation.
  - **This is the exact answer to the user's compression question.** The minimal belief storage is
    the ε-metric entropy of the kernels the agent's experience actually induces. It is
    ≤ (k/2) log n + H(exogenous design) for typical use, and reaches d² only for maximally entropic
    exogenous designs.
- **Astra: the seed refinement holds only for side information that is FREE AT QUERY TIME.**
  - Tightness: putting the design in exogenous observations needs Θ(min(h, d²)) bits at fixed ε,
    where h is the exogenous entropy.
  - This is a worst-case envelope. Excess entropy can be irrelevant, since repeated or permuted
    designs can share one Gram matrix.
  - Final form:
    belief storage = ε-metric entropy of the experience-induced kernels
                   ≤ (k/2) log n + min(H_exogenous, d²).
    It is tight in the worst case and typically far smaller.
- **Astra, deterministic HC.** H(design | seed) ≤ H(resets | seed) + I(θ; design | seed, resets),
  since the visited states depend on the unknown physics. Replay in a single unknown world is an
  extra oracle, and d² is an order at fixed accuracy, not an entropy cap.
  - Claude: the design is a function of the data, so I(θ; design | ·) ≤ I(θ; data) ≈ (k/2) log n,
    which is already counted. Hence in deterministic HC
    belief storage ≲ k log n + H(resets) at fixed ε,
    with no replay oracle needed. This is far below d² when the reset entropy is small.
- **Astra, matching upper bound.** By Markov, at most 2^(h/η) designs per seed carry the 1−η mass;
  alternatively an operator-norm ε-net has ≤ (1+2/ε)^{r(r+1)/2} points. Take the shorter index.
  - The static worst case is Θ(min(h, r²)) bits at fixed ε, η.
  - Individual laws are governed by their conditional covering numbers. There is no universal Ω(h).

## USER: "why mean predictions? the internal state would be whatever is useful. And what IS the objective?"
They are right. Means, kernels and heads are COORDINATES used in proofs, not a required
representation.
- **The objective (the only one):** maximize E_{world ~ prior} E[ Σ_lifetime r ].
  - Equivalently, minimize Bayes regret. Everything else derived here describes what the optimum of
    this must compute.
- **Representation-free restatement.** The agent has an internal state z (weights plus activations,
  a "mess") and an update z' = U(z, o). Bayes optimality constrains WHAT z carries, not HOW:
  1. Calibration: the agent's predictive law for its next observations matches reality on its
     experience. This is learned from real data.
  2. Coherence: the agent's expected future predictions, after its own update on its own predicted
     observations, equal its current predictions (martingale). Coherent, calibrated predictive
     sequences ARE Bayesian for some prior (de Finetti-type representation), so no explicit belief
     is needed.
  3. Control: maximize expected return under its own predictive law, THROUGH its own future updates.
     This is a Bellman equation over (s, z), whose z-transition is the agent's own learning step
     applied to its predicted observations.
- **What the earlier theorems become.** Necessary properties of any (z, U, π) that is optimal:
  - z must preserve the executable plan prices to ε, with storage = the covering number;
  - the value of information = the heat residual of W along the update U produces;
  - exploration must carry a certificate relative to the incumbent.
  The Gaussian (μ, Σ) is the special case where z is linear-Gaussian.
- **Why imagination is unavoidable.** Condition 3 needs U applied to HYPOTHETICAL observations (the
  user's "updates, arbitrarily"). A single real life never shows the agent what it would have
  learned from data it did not get. Neon's payback theorem shows that learning this only from
  realized updates stalls.
- **Caveat on coherence + calibration ⇒ Bayes.** The de Finetti step assumes the agent's
  observation sequence is exchangeable given its actions, i.e. a stationary unknown world. That is
  true for HC, Hopper and Walker. For nonstationary worlds the representation needs a prior over
  changes.
- **Neon (a).** The decision loss is ≤ 2√(2/π)·δ_s in the slope error, and it composes with Astra's
  certificate with no factor of 2.
  - Catch: with σ=0 at visited points, the raw-kernel error blows up. Amortize the NORMALIZED update
    s(q,x) = k(q,x)/√(k(x,x)+σ²) directly.
- **Neon (b).** k_n = k_0 − (resolved part), where the resolved part has rank
  r_eff = #{λ_i/(1+λ_i) > 2ε} ~ 2I(θ;data)/log n. The Eckart–Young bound is Θ(r·r_eff).
  - On a smooth limit cycle (HC gait, a manifold of dimension m ≈ 1–2), r_eff = O(log(n/ε)^m), which
    is exponentially below r².
  - Architecture: parametrize the RESOLVED part u(q)ᵀu(x) with u in R^{r_eff} (prior minus what
    has been learned), not k directly.
  - This fits the representation-free view: what must be stored grows with what has been LEARNED,
    not with what is unknown.

## USER: humans do no explicit branching or imagination; the representation is latent, "whatever is useful". What objective does that imply?
**Candidate (Claude): critic of the LEARNER, not of the policy. Bootstrap from your FUTURE self.**
- Standard TD bootstraps from the current or an OLDER self (target networks): V(s;θ_t) ← r + γV(s';θ_{t−k}).
  The fixed point is the value of a FROZEN policy, so information is worth exactly 0
  (Neon's belief-flat theorem).
- Learner critic: V(s;θ_t) ← r + γV(s';θ_{t+1}), where θ_{t+1} is the agent AFTER learning from this
  transition. The fixed point is the value of the learning agent, with whatever internal
  representation it uses.
- **Why that prices information exactly.** For a coherent learner, passive predictions are
  martingales, E[V_{θ+}] = V_θ on every part that no decision depends on. The only systematic increase
  comes from decisions changing, and that increase IS the heat residual (½‖p_μu‖²_A in the smooth case,
  the option value at switches). So bootstrapping from the post-update self adds exactly the value
  of information, through real data and the real update, with no branching, no imagination and no
  explicit belief.
- **Delight's asymmetry falls out.** After a bad outcome from a rare action, the updated self avoids
  it, so V_{θ+}(s') is unchanged. After a good one, V_{θ+}(s') rises. That is the option shape,
  emergent in the targets rather than imposed by a gate.
- **Risks, to attack.**
  1. Incoherent learning: SGD drift (systematic critic inflation after updates) is indistinguishable
     from information value, and rewards it spuriously. A control is needed: the expected post-update
     change on states the update should not affect.
  2. Overfitting: θ_{t+1} has just fit this transition, which biases V_{θ+} near it.
  3. Credit: the action's effect on θ_{t+1} passes through the data. TD on realized outcomes averages
     over visits; whether that is enough without a gradient through the update is open.
  4. Single world: V(s; θ) must generalize across its own future θ's. That is the same "prior from
     structure" caveat as before.

## USER: not recurrence. "An objective that incentivizes, and a system that enables, the weights to do whatever they need" (beliefs, recurrence, imagination...)
Reframe: we specify only the OBJECTIVE and the ENABLING SYSTEM. Beliefs, imagination and branching
were proof devices and become emergent instruments.
- **Objective:** the learner's lifetime return, E_prior[Σ_lifetime r], i.e. Bayes regret.
  Operationalized per step by the learner critic: credit relative to the FUTURE self,
  V(s;θ_t) ← r + γV(s';θ_{t+1}). That is the only signal under which an action's effect on what the
  weights will become is rewarded.
- **The enabling system needs these properties, not modules** (each is a necessary condition proved
  above):
  1. Plasticity during life: the weights keep learning, and that learning IS the belief update.
  2. Capacity ≥ the covering number of the plan-price statistic: room to hold whatever belief is
     useful.
  3. Coherent learning (no systematic drift of passive predictions). Otherwise the objective rewards
     the drift instead of information.
  4. A credit path from actions to future weights (the learner critic). Weights have no incentive to
     gather information that only a future self will use without it.
  5. Internal computation and stochasticity: enough depth or iteration to compute what is useful,
     and the ability to break symmetric ties.
- **What is NOT specified:** belief format, imagination, recurrence, branching, heads. Whether they
  appear is up to the weights.
- **Astra (1), correcting the learner critic.** Bootstrapping from updated EVALUATOR weights confers
  nothing.
  - What prices information is the critic's INPUT: a decision-sufficient learner state z (history or
    knowledge, plus time), with separate evaluator weights w and V_w(s', z') at the post-update z'.
    Even a lagged w works.
  - With the update rule U and the readout π fixed, greedy improvement on exact Q over all histories
    reaches Bayes optimality in ≤ H sweeps, provided z permits an optimal continuation everywhere.
  - Coherence alone is insufficient: an inert fair-sign predictor is a martingale but exploits
    nothing.
  - If changing π also changes U, the proof fails.
  - **Revised property 4:** the critic must SEE the learner's own state, V_w(s, z_learner), and be
    evaluated at the post-learning z'. In a weights-as-belief system z is a summary of the agent's own
    knowledge, which is itself left to the weights ("whatever is useful"). For example, z could be the
    learner's behaviour or predictions on a fixed probe set.
- **Astra (2), drift.** There is no universal cheap proxy for the drift bias. The exact correction is
  the future residual V̂_post(X') − G_future, and subtracting it recovers Monte Carlo.
  - Consequence: the cleanest target is the REALIZED return of the actually-learning agent (high λ),
    which is drift-free by construction. Bootstrapping is used only to reduce variance.
- **Astra (3), credit.** With U fixed and z sufficient, score-function PG with action-conditioned TD
  is exact for actions, with no backprop through U. Optimizing U ITSELF requires its effect on future
  action probabilities, through a gradient through U or a perturbation of U. Detaching gives zero
  (tanh example).
- **Claude, structural consequence for PPO.** The γ=0.99 credit horizon (~100 steps) is SHORTER than
  PPO's learning interval (one update per 128 steps per env, i.e. 2048 transitions). Within the
  credit window the learner never changes, so NO critic, however conditioned, can see the value of
  learning.
  The enabling system needs a credit horizon much longer than the update interval: lifetime-scale
  credit with a remaining-life input, or much more frequent learning.
- **Astra refutes "delight's asymmetry falls out".** Example: safe 1/2 vs risky 0/2. The incumbent is
  risky, and ALL switch value comes from BAD news.
  - Exact split: V₊ − V₀ = (V₊ − price₊(old plan)) + (price₊(old plan) − V₀). The first term is the
    switch gain, ≥ 0. The second is a martingale.
  - Information value is the switch gain relative to the OLD PLAN. It comes from good news about a
    non-incumbent or from bad news about the incumbent.
  - Delight's gate captures only the first case.
  - A raw post-update TD target does not isolate the bonus. It isn't needed either: the realized
    learner return carries it.
- **Neon (1)–(3).**
  - The fixed point is the value of THIS learner. Exact PI over all (s, z) states is BAMDP policy
    iteration and converges to W*.
  - In a SINGLE life each learner state z_t occurs once. Realized-outcome TD sees one outcome per z,
    which brings back hindsight and gambling bias. Credit is order-confounded: the first of two
    identical probes takes all the value.
  - **Drift control (exact):** ΔV_ctrl(s') = V(s'; θ_full⁺) − V(s'; θ_critic-only⁺). The critic-only
    counterfactual update cancels passive drift and self-fitting identically and leaves only the
    policy-improvement gain. Cross-fit the folds.
  - With a pathwise actor, stop-grad through the update converges to a₀ = 0, which is suboptimal.
  - **Claude, synthesis.** The single-world limit is fundamental, not a bug of this design. A learner
    state is never revisited, so the value of learning can only be learned by GENERALIZING V_w(s, z)
    across the lifetime's many SIMILAR decision situations. It works exactly to the extent that
    decisions recur in (s, z)-space. They do recur densely in locomotion, per step. Humans have the
    same structure (an evolved prior plus generalization across recurring situations).
    The order-confounding example is correct Bayes credit (the second probe IS worthless). What
    fails is estimating it from one occurrence, which generalization addresses.
- **Correction (user): "single world" is not a limit.**
  - Neon's non-revisitability argument proves too much. No continuous HC state is EVER revisited
    either, yet critics work, because V generalizes across similar states. The learner state z is
    one more continuous coordinate, and the same function approximation covers it.
  - One universe contains countless recurring sub-situations. Within-world regularities are the prior
    (hierarchically), as for humans.
  - The real requirement is ordinary: V_w(s, z) must generalize smoothly in z, so z should be a
    representation in which similar knowledge states are nearby. Treat it as a normal
    representation-learning condition, not a barrier.

## Critical pass (user: stop accepting bad objections and patching)
Accepted earlier and now DROPPED:
- **Drift control, critic-only counterfactual, cross-fitting.** These are only needed if the target
  bootstraps from a post-update critic. The target should be the REALIZED return of the learning
  agent, which is drift-free by construction.
- **Explicit learner-state z (probe fingerprints).** A continually trained critic already tracks the
  current learner, because recent data dominate. Q(s,a) fit on realized learner returns contains the
  information value of a directly. z only matters for the dependence of that value on knowledge, and
  the critic's own tracking supplies it.
- **"Single world" limit.** Withdrawn, as already noted.

The one real point that remains: credit must span learning. That is the whole objective,
"the realized return of the learner over a horizon longer than its update interval".

**The real open issue, which is not a patch.** The value of information to a learner is bounded by
how much that learner USES one observation. SGD moves the policy by O(lr/batch) per transition, so
this learner's information value is tiny, and the incentive cannot exceed the learner's data
efficiency. Bayes-adaptive behaviour therefore requires the objective AND a system in which the weights
can learn FAST where it pays. The objective rewards becoming data-efficient, but the system must make
fast adaptation possible: a channel through which recent experience can change behaviour within a
few steps. The mechanism is left to the weights. Both pieces are needed, and neither is a patch.

## The enabling system (Neon's answer, judged)
- **Accepted, because it is a theorem and not a patch.** No scalar learning rate adapts fast where it
  pays:
  - novel directions need η = Θ(1);
  - noisy, visited directions need η = O(1/n);
  - learned directions need protection.
  Plasticity must be DIRECTION-DEPENDENT, and the step must happen inside the credit horizon.
- **Claude, the reading that removes the separate "belief" module.** The direction-dependent rule is
  the Bayes update in weight space: the weights are the posterior mean and the step preconditioner is
  the posterior covariance, (prior + accumulated curvature)⁻¹.
  - Coherence (property 3) and fast-where-it-pays (property 1) are the SAME property.
  - This is a learning rule, not a module the agent reads. What the weights represent stays
    "whatever is useful".
  - Tractability: by the storage theorems only the RESOLVED part (rank r_eff, low) needs explicit
    form, so prior + low-rank curvature with Woodbury inversion is cheap.
- **Compute check.** One small update per vector step (16 transitions) is ~500k updates over 8M
  steps. PPO already does ~1.25M minibatch steps over 8M steps (10 epochs × 32 minibatches per
  2048), so this is the same order.
- **Neon's option 2** (fast context state with slow weights) is the mechanism weights may LEARN on
  top. It is not required, because the Bayes-preconditioned plastic update gives step-1 plasticity
  a priori.

**Design, now without patches.**
- **Objective:** the realized return of the learning agent, with the horizon longer than the update
  interval.
- **System:** per-step plasticity with uncertainty-preconditioned (Bayes-coherent) updates for actor
  and critic.
- Policy gradient on those realized returns.
- Nothing else is specified.
- **User: SGD is probably needed to bootstrap (indirectly) but hurts or disables what we need.**
  Agreed. The division of labour:
  - **What SGD gets wrong.** Its isotropic small steps under-use novel evidence (no fast adaptation),
    overwrite established predictions (interference), and drift incoherently, which corrupts the
    information signal.
  - **FAST learner (drives behaviour, per step):** exact precision-weighted updates of fast weights on
    top of slow features. These are closed form and coherent: O(1) in novel directions, O(1/n) in
    known ones, zero interference.
  - **SLOW learner, SGD (indirect bootstrap):** shapes the features in which the fast learner's
    updates generalize. Its objective is the realized lifetime return OF THE FAST LEARNER.
  - **Why this is not inefficient meta-learning.** The inner learner is closed form, so the gradient
    through it (Astra (3): optimizing U needs it) is cheap and exact. There is no unrolled inner SGD
    and no task distribution, and the outer loop runs within the one life.
- **RETRACTED (user: "not what I said; stop discretizing").** The "fast closed-form learner + slow SGD
  features" split above is MY mechanism, not the user's point, and it prescribes how the weights must
  learn.
  The user's point: SGD is probably needed to bootstrap, indirectly, but it hurts or disables the
  capability that matters. The fast, Bayes-like adaptation should be something the weights come to
  DO under the objective, not a module we install.

## GENERAL CONDITIONS: objective + freedom → Bayes-adaptive (Claude; stated as generalities)
Setting: an agent is a parameterized system, with any internal dynamics, shaped over its life by an
optimizer O. We specify only J = E_prior[Σ_life r].

**Enabling conditions.** Each one, when violated, removes a property the theory proves the optimum has:
- **E1. A channel from experience to behaviour that is faster than O.**
  - Violation: information is worth at most what the optimizer's own step makes of it, which is
    tiny. The value of information is bounded by how fast experience can change behaviour.
- **E2. Credit spanning the agent's own change.** An action must be credited for what it leads the
  agent to become.
  - Violation: any surrogate that evaluates a FIXED policy prices information at zero. PPO's credit
    horizon, shorter than its update interval, is one instance.
- **E3. O does not overwrite what the agent relies on.**
  - Violation: knowledge the agent gathers is liable to be erased or drifted by the optimizer, so
    gathering it is discounted, and drift masquerades as learning. This is where SGD hurts: it is
    needed to build the system, and harmful when it IS the moment-to-moment learning.
- **E4. Capacity** for the decision-relevant statistic (the covering-number bound).
- **E5. Perturbation in O or the policy that breaks symmetry.**
  - Violation: J has information saddles where every gradient is zero, and they stall.

**Sufficiency, under E1–E5.** The J-optimal system in the class is Bayes-adaptive with respect to the
system's IMPLICIT prior, i.e. its inductive structure. Learning speed is a separate question.

**Bootstrapping (the general form of "SGD bootstraps, indirectly").** The incentive to become a better
learner is proportional to the current value of information, which is proportional to current learning
efficiency. That is a positive feedback loop. It must IGNITE from the crude learner O provides, and it
can stall when crude efficiency is small relative to optimization noise. This is the payback trap one
level up.
- Prediction: early life is dominated by crude learning, followed by a transition once the
  experience channel is competent.

**Taxonomy of existing approaches by which condition they address.**
- Exploration bonuses CHANGE J, so the optimum moves and is biased (e.g. noisy-TV attraction). They
  enable nothing.
- Delight reshapes one-step credit, a partial and myopic substitute for E2.
- Epistemic-index networks supply representation (E4) but no E2.
- PPO violates E1, E2 and E3.
None of them changes the conditions themselves. That is the gap.
- **Astra's general corrections, accepted (they are general, not patches).**
  - Exact identity: V*_P − J_P(f) = [V*_P − sup_C J_P] + [sup_C J_P − J_P(f)], i.e. a
    REPRESENTATION gap plus an OPTIMIZATION gap. The first vanishes iff the class C (including O)
    can approach Bayes value. It is attained iff some member acts Bayes-optimally at its own reached
    histories.
  - E4 as storage is wrong: storing the information does not mean being able to ACT on it. E4
    becomes "executable capacity".
  - "Implicit prior" withdrawn. Inductive structure need not rationalize any prior, so the claim is
    stated against J's prior P through the two gaps.
  - **Regrouping:**
    - Representation gap: E1 (a fast enough experience→behaviour channel) and E4′ (executable
      capacity).
    - Optimization gap: E2 (credit spans self-change), E3 (no overwrite), E5 (symmetry breaking), and
      ignition.
- **Astra: E1–E3 collapse at the level of existence.**
  - The one representational condition: EXPERIENCE CAN INFLUENCE DECISIONS WHEN IT MATTERS (behaviour
    is history-dependent), with executable capacity.
  - The optimizer may itself implement the history map. Overwriting is harmless if the replacement
    preserves those choices.
  - E2 as stated was FALSE: a fixed CONTINGENT policy ("buy report, then copy sign") earns the full
    value of information. Zero value holds only for history-independent classes. J already
    specifies credit.
  - E5 concerns search, not optimality. A deterministic optimum exists for finite histories, and
    symmetry breaking cannot rule out strict local maxima anyway.

**Collapsed statement.**
1. Objective J.
2. A class whose behaviour may depend on experience (any mechanism), able to execute what it
   represents.
3. An optimizer ascending J.

Everything else is the OPTIMIZATION GAP: estimating and ascending ∇J for a history-dependent system
from one ongoing life. In this lens PPO's class is history-dependent ONLY through its slow optimizer,
which is why its effective behaviour adapts slowly.
- **Astra: there is no objective-only ignition threshold. The barrier lives in the SEARCH GEOMETRY.**
  - Over mixtures of whole lifetime behaviours, every suboptimal f has arbitrarily close strict
    improvements.
  - But in parameter space, with a probe rate p and a use-skill q, J = p(q−c) − q²/2 has a STRICT
    LOCAL MAXIMUM at "neither probe nor use" for 0 < c < 1/2. Probing pays only if you can use the
    result, and using pays only if you probe.
  - **Claude, the general principle.** Gathering and using information are complements, so any
    search whose accessible moves change them INDEPENDENTLY meets a "neither" barrier.
  - The enabling requirement on the system is that coupled moves, gathering BECAUSE of using, be
    accessible. That holds when the same structure that uses an experience is what makes acquiring
    it attractive, or when perturbations act on whole behaviours rather than on coordinates.
  - This is the general form of "SGD bootstraps but hurts": coordinate-local descent is exactly the
    search geometry that contains the barrier.
- **Where the theory now stands.**
  - Existence needs J and history-dependent, executable behaviour.
  - The optimization gap is governed by the search geometry. The generic obstruction is the
    complementarity barrier between gathering and using information, and the system has to make
    coupled moves accessible.
  - Still open: the variance of estimating J's gradient from one life (sent to peers).
- **Neon, judged.**
  - Static sufficiency is tautological. This agrees with Astra's existence/optimization split.
  - "E6, experience completeness" is a class restriction that is already inside "behaviour may depend
    on experience".
  - "E7, recurrence" is real, but it belongs to the OPTIMIZATION gap: O gets statistical leverage on
    how to adapt only from recurring decision-under-uncertainty situations. One universe supplies
    these abundantly.
  - Timescale: experience must change behaviour before the information's value expires. This is
    general and correct.
  - **Two-stage ignition, in SEARCH quantities** (learning efficiency η, O's noise floor σ_O):
    - Passive bridge: V_free > σ_O, i.e. incidental information beats O's noise.
    - Active ignition: η > c_probe / V_info.
    - Stall theorem: with V_free = 0 and η₀ below the critical value, "no probing" is a strictly
      stable fixed point.
  - This is the same barrier as Astra's (p,q) example, quantified for local search. Astra's point
    completes it: moves on WHOLE behaviours bypass it. The general conclusion is that the barrier is
    real for coordinate-local search and absent for coupled search.
- **Astra on the gradient from one life.**
  - The score-function ∇J is unbiased over lives, and its variance is ≤ B²TL².
  - After an irreversible prefix, this life's data cannot recover the ex-ante gradient.
  - VARIANCE FLOOR: if one latent θ is shared by the whole life, Var g ≥ p(1−p) for EVERY T.
  - For repeated contributions with lag covariances c_k, the variance is
    [Tc₀ + 2Σ(T−k)c_k]/T². SUMMABLE covariances give O(1/T). Recurrence alone does not.
  - **Claude, the general reading.** The user's "one universe" point holds precisely when the
    universe's sub-situations carry WEAKLY CORRELATED local unknowns (summable covariance). Then one
    life teaches how to learn at rate 1/T.
  - What one life cannot teach is how to learn about its single GLOBAL latent, which occurs once.
    That has to be carried by structure (prior and inductive bias), and it does not need to be
    learned.
  - So the optimization gap closes for the many local uncertainties and is structurally fixed for
    the global one.
- **Astra: there are no generic traps, only ill-conditioning.**
  - With unrestricted interior behaviour (every per-history choice accessible), there are NO
    suboptimal stationary points:
    J* − J ≤ max_h [d_*(h)/d_π(h)] · g,
    where g is the best directional improvement.
  - The mismatch ratio can be exponential: T consecutive coin-flip successes give a gap of
    1 − 2^−T against g = T·2^−T.
  - Restricted behaviour classes can have strict traps.
  - **Claude, reading.** The optimization gap is governed by the mismatch between the histories the
    Bayes-optimal agent would reach and those the current agent reaches. Finding the learner is
    therefore itself an exploration problem in history space. The regress is self-limiting: as the
    agent improves, it reaches more of the optimal agent's histories and the ratio falls. It ignites
    only where the passive bridge holds (Neon) or coupled moves exist (Astra).

## STATE OF THE THEORY (generalities)
- **Existence:** J plus history-dependent, executable behaviour.
- **Optimization gap:**
  - ill-conditioning by history mismatch (exponential in the worst case);
  - strict traps only in restricted classes and coordinate-local search (the gather/use
    complementarity barrier);
  - gradient variance O(1/T) iff the world's local unknowns have summable correlations;
  - the global latent is carried by structure, not learned.
- **Astra.**
  - Data-only gradient variance for the T-success task is ≥ 2^T − 1 in relative terms, even with
    bounded scores. Ill-conditioning is therefore a STATISTICAL floor, not only a geometric one.
  - Boundary traps without symmetry: at zero entry probability, with continuation value < the stop
    value, every small change is non-improving, and this holds on an open set of payoffs.
  - Reading: rarely-reached histories are the generic obstruction, both statistically and
    geometrically. Only structure (generalization from reached to unreached histories) beats the
    2^T floor, because data alone cannot.
- **Neon's three theorems agree with Astra's.**
  - Mid-life updating biases the ex-ante gradient. Per-life variance grows like Θ(T²) to Θ(T³) when
    the return scales with T, which is Astra's B²TL² with B ~ T.
  - Tractable iff the influence horizon is bounded AND recurrence is dense (N_eff ~ T/τ_inf), giving
    variance O(τ_inf³/T). This is the same boundary as Astra's summable covariances.
  - The bilinear barrier is generic, with an escape trichotomy: initial competence, free incidental
    signal, or forced exploration.
  - Astra's coupled moves are a FOURTH escape, and the only one that is neither a prior gift nor a
    paid patch.
- **Converged general picture.**
  1. Local, recurring unknowns can be learned-to-learn from one life.
  2. Global, one-off unknowns need structure.
  3. The generic obstruction is the gather/use complementarity barrier at rarely-reached histories,
     with exponential statistical and geometric conditioning there. Only generalization (structure)
     and coupled search beat it.
