# Adversary report: the d·Δ theorem

**Verdict.** The bandit theorem for optimism is correct, and its constant cannot be improved. It is not a solution to
local optima. It counts episodes and assumes a planner that is already a global optimiser, and that planner is where the
difficulty goes. For HalfCheetah no finite d was found, and the lower bounds below already make d·Δ large.

Files: `Core.lean`, `Needle.lean`, `SafeArm.lean`, `Planning.lean` (all compile; axioms only propext, Classical.choice,
Quot.sound; check with `./lean.sh File.lean`). Diagnostics: `hc_worlds.c`, `hc_dim_run.py`, `hc_dim_analyze.py`,
`hc_rank_run.py` (mlq jobs 46094, 46095, 46101; rerun `hc_dim_run.py` first, it builds the library and the deleted probe data).

## 1. Counterexamples and gaps in the statement

| Issue | Status |
|---|---|
| Thompson form with Δ = within-world range | False. Features {0, 1}, θ = +1 w.p. p else -1: d = Δ = 1, regret 2(1-p)(1-(1-p)^N). `ts_bayes_regret`, `ts_exceeds_d_delta` (independent of the coordinator's correction) |
| "Regret comes only from span-increasing episodes" (Thompson) | False per episode. In the good world above, all regret comes from replaying the known behavior: (1-p)/p, unbounded as p → 0. `ts_good_world_regret`. It cancels only in the average over worlds, with Δ taken across worlds |
| Optimism, ties | No problem, any tie-breaking works |
| Maximum not attained (infinite X or Θ) | The policy is undefined. With slack ε per episode the loss can be εN: X = [0,1), φ(x) = x, θ = 1. Summable slack repairs it: `regret_with_planner_gap` |
| Unbounded Θ (Gaussian prior) | Theorem survives, with Δ the range of the actual world. Optimistic values are infinite and carry no guidance: `unrestricted_optimism_is_blind` |
| Atoms, null sets | No problem on standard Borel spaces: the truth is a.s. in the support, and posterior draws are a.s. consistent (paper) |
| Truth not in the prior's support | The consistent set can become empty. It did in every trial of the HalfCheetah diagnostic at zero tolerance |
| N < d | The bound holds but says nothing: NΔ is trivial |

"Fixed start" is not needed: the argument works for any start that is observed before planning. HalfCheetah-v4 does
randomise its start, so its *returns as a function of the policy* are noisy and the bandit form does not apply to it as stated.

## 2. Tightness

* **Every policy, including the Bayes-adaptive optimum, can be forced to lose (1-o(1))·d·Δ against the clairvoyant.**
  One safe behavior with return 0 and d risky ones. With probability 1-ρ all risky ones return -1; with probability ρ/d
  each, one of them returns η. For N ≥ d/(ρη), expected regret ≥ (1-ρ)d, while Δ = 1+η. `SafeArm.bayes_regret_ge`
  (instance: d = 100, N = 10^6, loss ≥ 99, d·Δ = 101).
* **Uniform needles, N ≥ d:** d+1 needles fit in exactly d dimensions; every policy, randomised or not, loses ≥ dΔ/2 on
  average, and every deterministic policy loses the full dΔ in some world. `Needle.bayes_regret_ge`,
  `bayes_regret_ge_randomized`, `worst_case_regret_ge`.
* **Against the Bayes-adaptive optimum itself:** any deterministic rule that uses only the observations and the prior's
  support, such as optimism, loses ≥ dΔ - δ relative to V*_N for some full-support prior (which may depend on N).
  `Needle.prior_blind_loses` compares with "always play i", which V*_N dominates.
* **Thompson against V*_N (paper):** worlds θ_i = +1 w.p. p, else -1, independent; a safe behavior; and a "map" behavior with
  feature ε·Σ 3^-i e_i, whose tiny return reveals every sign. Thompson never plays the map because it is never best. Its
  regret F satisfies F(u) ≥ (1-q_u) + (1-p)(1+q_{u-1}) + (1-p)F(u-1), with q_u = 1-(1-p)^u, so F(d) → 2d as p → 0
  (N → ∞ first). V*_N loses O(ε + pd) by playing the map. Across-world Δ = 2 up to O(ε), so the ratio to dΔ tends to 1.
* **Entropy cannot replace d.** In the safe-behavior example the entropy of the best behavior tends to 0 as ρ → 0 (Shannon,
  and also Rényi of order 1/2 at fixed d), while the unavoidable loss tends to dΔ. So no bound uniform in N of the form Δ·f(entropy) with f(0+) < d exists.
  Bounds that grow with N, such as Russo-Van Roy's √(dHN), are not contradicted.
* **Optimism is not what earns the constant.** Playing any d behaviors whose features span, then committing, has the same
  dΔ bound with no prior and no adaptivity: `spanner_then_commit`. The bound does not separate optimism from
  blind exploration.

## 3. Computation: the difficulty moves into planning

**Provably hard**

* d = 1 already contains every optimisation problem: take φ = f, θ = 1 (`d_one_planner_is_global_optimizer`). For a known
  world the planner's objective *is* the return, so in the same parametrisation it has the same local optima and gradients.
* **No polynomial-time agent has the guarantee unless P = NP.** SAT with n variables and m clauses is a control problem
  s' = Wφ(s,a) with W *known*, fixed bilinear features, horizon n, linear reward and only 2nm+n+1 features.
  `planning_decides_sat`. Any agent with total regret B < N must have played a satisfying assignment
  (`bounded_regret_solves_sat`), so regret ≤ dΔ = poly(n,m) in polynomial time would solve SAT (RP = NP if randomised).
  Learning plays no part: nothing is unknown. The NP-hardness of SAT is the only part taken from outside.
* **Optimism can be harder than the original problem.** One behavior, no choices, H = 2, quadratic features, prior on sign
  vectors: its optimistic value decides MaxCut (`optimism_decides_maxcut`), yet playing it once reveals everything.
* **Planner errors are paid every episode:** regret ≤ dΔ + Σ gap_t (`regret_with_planner_gap`). A planner stuck at a local
  optimum with gap g in a known world loses exactly gN (`stuck_planner_linear_loss`).
* A planner that can only query a simulator needs, on the needle family with K = A^H plans, ≥ (K-1)/2 simulated
  rollouts on average (the `Needle` bound read as a query bound).

**Easy (paper)**

* X finite and Θ a ball around θ̂: value ⟨θ̂,φ(x)⟩ + r‖P⊥φ(x)‖, cost O(|X|d²).
* Θ finite: one known-world planning call per world.
* Tabular deterministic systems: send unknown (s,a) to the best state, then dynamic programming, O(HSA).
* Thompson sampling: one posterior sample and *one* known-world planning call. This removes the MaxCut-type hardness and leaves the SAT-type.

**What is really gained.** Failed attempts cost computation instead of episodes, the model can be reset anywhere, and
dynamic programming becomes possible. On a combination lock with H positions the MDP form has d = O(H), against A^H - 1 in
return-linear form (`needles_need_dim`), and planning is easy. That is the regime where the theorem is worth having:
few one-step unknowns *and* a tractable planner.

## 4. How large is d?

**Any problem is linear for some d** (d ≤ number of worlds or behaviors). The least d is the rank of the matrix
[R_θ(x)], and it is at least the length of any sequence of behaviors that each still separate two worlds agreeing on all
earlier ones (`eluder_le_finrank`).

* d can grow with the horizon even with one unknown *scalar*: s' = ws + a needs ≥ H return features, whatever the
  features (`scalar_lds_needs_H_features`). The one-step form has d = 1. The bandit form is the wrong one for control.
* Generic counts: open-loop linear 6,001; quadratic in 6,000 actions 1.8·10^7; quadratic in 5,702 policy weights 1.6·10^7.

**HalfCheetah, diagnostic only** (resettable simulator, fixed start, 1000 steps, worlds sampled with 20 physical
parameters scaled by 0.7-1.43, policies = perturbations of one good gait). An agent could not run these measurements.

| Worlds × policies | features needed for RMS error 5% / 2% / 1% / 0.1% of Δ |
|---|---|
| 64 × 64 | 30 / 43 / 50 / 61 |
| 128 × 128 | 49 / 77 / 92 / 120 |
| 256 × 256 | 90 / 148 / 181 / 238 |
| 512 × 512 | 161 / 283 / 352 / 473 |

By Eckart-Young these are lower bounds for *every* feature map on those samples. They have not saturated: each doubling
multiplies them by 1.8-2.0, so the true value is unknown and only bounded below.

* Playing 96 policies in a new world left 40% (20 unknowns) and 52% (1 unknown) of the across-world spread of other
  policies' returns unexplained at H = 1000. For random, mostly non-running policies: 29% and 0.7%.
* Reason: chaos. Near the good gait a 10^-8 state perturbation reaches size 0.1 after a median of 34 steps (about 0.4
  nats per step). Changing motor strength by 10^-12 moved the 1000-step return by a median of several hundred, against a
  spread of 1,828 across policies. Repeated runs of identical worlds agree exactly, so this is not nondeterminism.
* One-step form: with polynomial features of degree 1/2/3 (d = 24/300/2,600) and Fourier features up to d = 8,216,
  held-out one-step error near the good gait was 27/18/15% and 14.7%; it stopped improving near d = 4,000 (60,000
  training transitions, so data may limit it too). Open-loop predictions stayed within 0.3 sd for a median of at most 15
  steps out of 1,000. No finite d at which the assumption holds was found; "goes entirely as predicted" never came close.

**Against the budget.** 8M steps are N = 8,000 episodes. A guarantee of losing under 10% of NΔ needs d ≤ 800; at d ≥ 8,000
it is empty. The measured lower bound (352 at 1% error, still growing) already costs over 4% of NΔ. In the one-step form a degree-3
polynomial gives d = 2,600, a third of the budget, with a model that is wrong after about 12 steps.

**What must be true for d to be small:** (i) one-step rather than return features; (ii) features that contain the true
dynamics exactly, contacts included; (iii) few unknown coefficients, not multiplied by contact modes; (iv) contraction, or
replanning from observed states, so that errors do not grow like exp(0.4·t); (v) no narrow peaks: m disjoint needles force d ≥ m-1. With
noise-free returns, d is also the wrong measure in the other direction: a single exact return identified the world among 256
samples here, but only because the truth was in the set.

**Conjecture, not shown:** returns averaged over random starts are smoother and may have far smaller d. Observations are then
noisy, so the noiseless theorem no longer applies.

## Related work

Read only at abstract or search level, except the first, whose theorem statements I skimmed.
[Amin, Kearns, Syed 2011](https://proceedings.mlr.press/v19/amin11a.html): haystack dimension, query lower bounds for
maximising functions from a known class. [Wen, Van Roy 2013](https://arxiv.org/abs/1307.4847): optimal in all but at most
eluder-dimension many episodes in deterministic systems; the MDP form is close to this.
[Dong, Yang, Ma 2021](https://arxiv.org/abs/2102.04168): global convergence statistically intractable even for one-layer
neural bandits with deterministic reward; optimism may over-explore.
[Kane, Liu, Lovett, Mahajan 2022](https://arxiv.org/abs/2202.05444): computational-statistical gap for RL with
low-dimensional linear optimal values and deterministic transitions.
