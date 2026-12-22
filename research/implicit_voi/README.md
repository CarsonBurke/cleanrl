# Implicit-endpoint value of information: formulation, prior art, falsifier

Status: falsifier run 2026-12-17 — **killed** (K1, K2 fail; see §6). Raw literature notes are in `prior_art_raw.md`.

## 1. The objective, stated precisely

Learner: parameters θ with training loss L(θ; D) = Σ_i ℓ(f_θ(x_i), y_i) + (λ/2)‖θ − θ₀‖². The endpoint is θ*(D) = argmin L. Belief: Laplace, N(θ*, Σ) with Σ = H⁻¹ and H = λI + Σ_i J_iᵀ Λ_i J_i (Gauss–Newton). Here J_i = ∂f/∂θ at x_i, and Λ_i is the likelihood precision (1/s² for Gaussian noise).

Decision value of a belief: U(θ) = E_{x'}[max_b f_θ(x', b)], the value of acting greedily on future contexts. In an MDP, U is the value of the greedy policy under the model.

Candidate datum: acting with a at x produces y. The value of information of a is

    VOI(x, a) = E_{y ~ p(y | x, a, belief)} [ U(θ*(D ∪ {(x, a, y)})) ] − U(θ*(D))

The proposal computes θ*(D ∪ z) − θ*(D) with implicit differentiation:

    dθ* = −H⁻¹ ∂²L/∂θ∂z = H⁻¹ J_aᵀ Λ r,   where r = y − f_θ(x, a)

H⁻¹ is also the Laplace covariance, so a single object gives both the belief and the sensitivity.

### Linearising kills the first-order term

The shift dθ* is linear in the residual r. Under the agent's own predictive, E[r] = 0, so E[dU] = ∇U · E[dθ*] = 0. **The first-order implicit gradient carries no expected value of information under the agent's own belief.** All of the VOI comes from the second-order effect: the variance of the shift times the convexity of max in U. Written out for a Gaussian likelihood, using the exact one-datum update (Sherman–Morrison), not the infinitesimal one:

    Δf(x', b) = c_b(x') · ξ,   c_b(x') = J(x',b) Σ J_aᵀ / sqrt(s² + v_a),   v_a = J_a Σ J_aᵀ,   ξ ~ N(0, 1)
    VOI(x, a) = E_{x'} E_ξ [max_b (μ_b(x') + c_b(x') ξ)] − E_{x'} max_b μ_b(x')

This is exactly the knowledge gradient (KG) of Frazier and Powell, with a linearised-Laplace (NTK/GGN) correlated belief. Over a horizon it becomes online KG (Ryzhov, Powell and Frazier 2012):

    a_t = argmax_a μ_a(x_t) + (T − t − 1) · VOI(x_t, a)

**So the idea, done correctly, is KG on a linearised neural posterior. It is not a new acquisition principle.** What it adds is the object it evaluates KG on: all network parameters, as opposed to the head only.

### The Neumann family on one scale

Write dθ = G J_aᵀ r / s², and vary G:

| G | name | std of Δf(x', b) |
|---|---|---|
| η I, with η = 1/λ_max(H) | Neumann term 0, one-step lookahead (MPL, E-MAML/ProMP-style) | η J'·J_a · sqrt(s² + v_a) / s² |
| η Σ_{k<K} (I − ηH)^k | K-step lookahead | between the two rows above and below |
| Σ = H⁻¹ (influence function) | implicit endpoint | J' Σ J_aᵀ · sd(r) / s² |
| Σ / (1 + v_a/s²) (Sherman–Morrison) | exact one-datum endpoint | J' Σ J_aᵀ · sd(r) / (s² + v_a) |
| H⁻¹ restricted to the head | ridge / KIP / NeuralLinear endpoint | same, with J restricted to the head |

### Obstacle 1 (point estimate vs belief) is sharper than "it under-explores"

With r drawn from the point-estimate predictive N(0, s²), the influence-function endpoint gives sd(Δf) = J'ΣJᵀ / s. The Bayes-correct value is J'ΣJᵀ / sqrt(s² + v). The exact endpoint with the point predictive gives J'ΣJᵀ · s / (s² + v). The Bayes value is the geometric mean of the two point-estimate versions:

- **Influence function plus point estimate over-values** uncertain data by a factor of sqrt(1 + v/s²). The factor diverges as s → 0, in near-deterministic environments.
- **Exact endpoint plus point estimate under-values** uncertain data by the same factor.

The user's "under-explores" statement holds only for the exact endpoint. The literal implicit-differentiation pipeline errs the other way. With Bernoulli observations the plug-in predictive equals the Bayes predictive, so the distinction vanishes.

## 2. Cost per decision (P = belief dimension, M = reference contexts, A = arms)

| step | cost | how often |
|---|---|---|
| Refit: MAP training, H = λI + JᵀJ/s² (O(N P²)), Cholesky inverse (O(P³)) | O(N P² + P³) | every k rounds |
| Kalman rank-1 update of Σ | O(P²) | every round |
| Σ J_aᵀ for the A candidate actions | O(A P²) | every round |
| c = J_ref Σ J_aᵀ | O(M A P) | every round |
| KG quadrature | O(M A² Q) | every round |

In the bandit (P = 1317, 64 replicates batched) a full run of 2000 rounds takes about 90 s on the 5090. For deep RL with P ≈ 10⁵–10⁶ the dense Σ is impossible. The scalable form needs K-FAC/EK-FAC or low-rank-plus-diagonal Σ, or CG solves of H v = J_aᵀ warm-started across steps. That is the user's original "CG warm-started" suggestion, and it still costs one solve per candidate action, which is O(A) solves per state.

## 3. What it does and does not solve

| obstacle | status |
|---|---|
| 1. Point estimate vs belief | Solved only by using the Laplace Σ as a belief **and** the Bayes predictive for r, with the exact (not infinitesimal) update. The influence function alone does not solve it. |
| 2. Non-differentiable environment | **Not solved.** The KG calculation needs J_a, the sensitivity of the model's prediction of the action's outcome. In bandits this is free. In MDPs you need a learned model of what data an action produces, or a value model whose own data is (s, a, return). In practice that means VOI over the critic's posterior (Ryzhov et al. 2019 already do this for ADP). |
| 3. Non-stationarity | Handled partially: refit and re-linearise every k rounds, Kalman updates in between. Nothing in the method addresses the fixed point moving because the policy changes. |
| 4. Myopia | **Not solved, and structural.** This is KG: one-datum, one-step. A K-step Neumann horizon is a horizon for the learner, not for information gathering. When no single datum can flip a decision (for example, reaching information that takes several steps of travel), VOI = 0 exactly. The known fixes (KG(*), multi-sample lookahead) are still myopic in the BAMDP sense. |

## 4. New vs prior art (verified sources in `prior_art_raw.md`)

- KG with correlated and Laplace-GLM beliefs, contextual KG, online KG, and KG for ADP/RL: Frazier, Powell and coauthors, Ryzhov et al. 2012 and 2019, Wang–Wang–Powell 2016–17. This is the whole acquisition principle.
- The GGN precision λI + Σ g gᵀ as a bandit posterior: NeuralUCB and NeuralTS. They use it for UCB or Thompson sampling, never for KG.
- Influence functions plus H⁻¹ for acquisition: GOIMDA (2026). It takes the expectation over y from an external ensemble, which sidesteps the first-order zero.
- Bae et al. 2022: damped-GGN influence is a proximal response, not the retrained endpoint. "True endpoint" overstates what H⁻¹ gives you.
- Crediting exploration by post-update return (ProMP, E-MAML) corresponds to Neumann term 0. Privileged-task exploration credit is DREAM; sampled-true-parameter design policies are DAD and iDAD.
- **Possibly new:**
  - Online KG with a full-network linearised-Laplace belief for neural contextual bandits.
  - The geometric-mean result for point vs belief.
  - A clean empirical test of whether the sensitivity half adds anything over Thompson sampling with the *same* Σ.

## 5. Falsifier, pre-registered before any wheel result was read

**Anchor (exact, no Monte Carlo):** a two-armed Bernoulli bandit, Beta(1,1) priors, T ∈ {25, 50, 100}. All policies are evaluated by backward induction (`bernoulli_exact.py`). It measures the gap from the endpoint-VOI family to the Bayes-optimal policy.

**Decisive test:** the wheel bandit (`wheel_voi.py`):
- δ = 0.95 first; δ = 0.99 with the selected configurations.
- T = 2000, 64 replicates with common random numbers.
- An MLP 2-32-32-5 (P = 1317), refit every 20 rounds, Kalman updates in between.
- Agents: greedy, TS-full, TS-head (NeuralLinear), KG-full, KG-head, KG-point (literal influence function plus point estimate), and KG0 (term 0, η scale ∈ {0.1, 1, 10}).
- Each agent gets best-of-grid over s ∈ {0.1, 1} × prior std ∈ {3, 10, 30}.

Kill criteria:
- **K1 (the sensitivity half earns its keep):** KG-full ≤ 0.8 × min(TS-full, TS-head) at δ = 0.95.
- **K2 (feature learning matters):** KG-full ≤ 0.9 × KG-head.
- **K3 (the Neumann horizon matters):** KG-full ≤ 0.9 × the best KG0.
- **Scale-up to deep RL only if K1 and K2 both pass.**

Predictions written down beforehand: P(K1) = 0.35, P(K2) = 0.4, P(K3) = 0.8.

## 6. Results

### Anchor: two-armed Bernoulli bandit, exact Bayes regret (lower is better)

Exact policy evaluation; nothing is sampled. Source: `results/bernoulli_exact.json`.

| T | Bayes-opt | OKG (exact endpoint) | OKG-Gauss (linearised Laplace) | OKG-influence | OKG-term0 | greedy | TS |
|---|---|---|---|---|---|---|---|
| 25 | 0.997 | 1.035 | 1.078 | 1.136 | 1.220 | 1.099 | 1.563 |
| 50 | 1.337 | 1.408 | 1.424 | 1.494 | 1.761 | 1.672 | 2.126 |
| 100 | 1.748 | 1.938 | 1.885 | 1.935 | 2.655 | 2.692 | 2.786 |

- The full-endpoint VOI (which is online KG) is within 4–11% of Bayes-optimal and beats TS by 30–50% at these horizons.
- Term 0 (η = 1/λ_max, one shared step) is **no better than greedy**. With η = 1/λ_max it under-values the less-pulled arm, which is exactly the arm worth learning about.
- The endpoint operator matters a great deal. The belief-vs-point distinction does not arise here, because the Bernoulli predictive is fully determined by the mean.

### Wheel bandit (64 replicates, CRN, MLP 2-32-32-5)

Cumulative expected regret; the normalised column is Uniform = 100. Best of grid over (s, prior std); the full grid is in `summarize.py` output.

| agent | δ=0.95, T=2000 | δ=0.99, T=2000 | δ=0.95, T=500 |
|---|---|---|---|
| KG-head (ridge endpoint) | **1898 ± 63** (24.1) | **1307 ± 31** (70.4) | 1195 ± 38 |
| TS-head (NeuralLinear) | 1899 ± 67 (24.1) | 1388 ± 39 (74.7) | **1152 ± 44** |
| KG-full (implicit endpoint, Laplace, Bayes predictive) | 2085 ± 78 (26.4) | 1352 ± 36 (72.7) | **1152 ± 43** |
| TS-full (same Σ) | 2194 ± 71 (27.8) | 1400 ± 39 (75.3) | 1217 ± 38 |
| KG-point (literal influence fn + point predictive) | 2452 ± 68 | 1423 ± 36 | – |
| KG0 (Neumann term 0), best of η×{0.1, 1, 10} | 4072 ± 212 | – | – |
| greedy | 4653 ± 255 (59.0) | 1590 ± 46 (85.6) | 1631 ± 60 |

Paired CRN differences, at s = 3 and prior std = 3:

| comparison | δ=0.95 | δ=0.99 | T=500 |
|---|---|---|---|
| KG − TS, full | −110 ± 101 | −48 ± 48 | −64 ± 52 |
| KG − TS, head | −1 ± 83 | −80 ± 39 | +44 ± 54 |
| KG-full − KG-head | +186 ± 109 | +44 ± 41 | −43 ± 52 |
| KG − KG-point | −367 ± 102 | −72 ± 49 | – |

### Kill criteria (pre-registered at δ = 0.95)

| criterion | result | verdict |
|---|---|---|
| K1: KG-full ≤ 0.8 × min(TS) | 2085 vs 1520 needed | **FAIL**. The sensitivity half adds 0–6% over TS with the same Σ at every δ and T. It is never significant beyond about 2 se. |
| K2: KG-full ≤ 0.9 × KG-head | 2085 vs 1708 needed | **FAIL**. The full-network ("feature-learning") belief is 0–10% *worse* than the head-only one, for both rules. |
| K3: KG-full ≤ 0.9 × best KG0 | 2085 vs 4072 | PASS. A term-0 lookahead is roughly a no-op or harmful, and the full inverse is what makes VOI work at all. |
| Obstacle-1 prediction | KG beats KG-point by 15% at δ = 0.95 and 5% at δ = 0.99 | Confirmed in direction. The literal implicit-gradient-plus-point-estimate pipeline over-values uncertain data. |

**Decision: no deep-RL scale-up.** That was the pre-registered rule.

### What the data say beyond the kill criteria

1. **Belief calibration dominates the acquisition rule by an order of magnitude.**
   - Across the grid, the likelihood temperature changes regret by 2–2.5×. Every agent is best at s = 3 against a true noise of 0.01: the Laplace posterior must be heavily tempered to explore at all.
   - Changing the rule (KG vs TS) on a fixed belief changes regret by 0–6%.
   - The implicit-endpoint idea operates on the rule, which is the axis that matters least here.
2. **The horizon-aware VOI advantage seen in the exact anchor (KG ≫ TS) does not transfer to the neural belief.** The best explanation is that KG's edge depends on a calibrated belief: it trades explore against exploit precisely, so a miscalibrated Σ wastes that precision. TS is robust to miscalibration in a way KG is not.
3. **"Feature learning in the belief" does not help.** The full-GGN Σ is worse than the head-only Σ, consistent with NeuralLinear's known strength. The extra parameters add correlations that are poorly calibrated under an isotropic prior. A per-layer prior might close the gap, but nothing in the data suggests the full Σ would *overtake* the head.
4. **Absolute level:** our normalised regret (24.1 at δ = 0.95, 70 at δ = 0.99) is worse than Riquelme's NeuralLinear (11.4 and 52.6). Their setup has a larger network, 3 round-robin pulls per arm, and different noise. The comparisons above are internal and paired, and the rule-level effect sizes are small enough that a stronger learner is unlikely to flip K1.

## 7. Where this leaves the BAMDP goal

- **The object the idea computes is KG on a linearised posterior.** In the exact anchor it is already within about 10% of Bayes-optimal for bandits, so bandit-style BAMDPs have little headroom for any VOI functional. With a neural belief its edge over posterior sampling is within noise.
- **The real BAMDP gap is elsewhere:**
  - Sequential information gathering (obstacle 4, structurally untouched by an endpoint/Neumann horizon).
  - Belief quality (finding 1).
- **Where the answer-knowing teacher has leverage:** supervising the *belief itself* with sampled true tasks, i.e. an amortised posterior trained on the task prior, as in prior-fitted networks, VariBAD/RL² and DREAM. That fixes calibration, which is the dominant term here, and lets the policy learn non-myopic information gathering. An implicit-endpoint VOI layered on top would be a 0–6% refinement at best, going by these numbers.
