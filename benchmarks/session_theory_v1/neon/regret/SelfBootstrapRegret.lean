import Mathlib.Tactic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Self-Bootstrapping Cumulative-Regret Theory (`G`, Horizon Convexity, Scale Norm `τ`, Activation Barrier)

Machine-checked foundations for turning short cumulative-regret experiences into long-horizon control
without a hand-picked scalar horizon `ℓ` or a fragile reward-variance normalizer:

1. **Theorem 1 (Self-Bootstrapping Regret-Savings Bellman Equation):**
   For any finite episodic Bayes-adaptive model `M`, define the *learning value* (cumulative regret
   saved over freezing the myopic greedy rule) `G L b := W L b - L * greedyPay b`.
   By the Bayes martingale identity, pure belief-level shifts cancel identically, yielding the exact
   self-bootstrapping recursion
     `G (L + 1) b = max_x [ adv b x + E_{o|b,x}[ L * learnYield b b'_o + G L b'_o ] ]`
   where `adv b x ≤ 0` is the immediate cost and `learnYield b b' ≥ 0` is pointwise non-negative.
   Iterating the induced operator `T_G` from `0` gives a monotone ladder `0 ≤ T_G^[k] 0 ≤ G`.

2. **Theorem 2 (Exact Short-to-Long Horizon Generalization Law):**
   For *every* finite (`[Fintype]`, `[Nonempty]`) episodic Bayes-adaptive model:
   - `W L b` and `G L b` are **convex in remaining horizon `L`** (`2*W(L+1) ≤ W(L+2) + W(L)`).
   - Bayes-optimal cumulative regret `R*(L, b) := L * E_b[J*] - W(L, b)` is **concave in `L`**.
   - Exact short-to-long bounds hold for all `1 ≤ L₁ ≤ L₂`:
     `G L₁ b + (L₂ - L₁) * (G L₁ b - G (L₁ - 1) b) ≤ G L₂ b`,
     `R* L₂ b ≤ R* L₁ b + (L₂ - L₁) * (R* L₁ b - R* (L₁ - 1) b)`,
     per-episode learning value `G L b / L` is monotone increasing, and per-episode regret
     `R* L b / L` is monotone decreasing.

3. **Theorem 3 (Leverage-Weighted Innovation Scale `τ` & Affine Invariance):**
   - Naive unweighted ridge scale updates (`Δα = 1/2`) on an explicit stream with `N` appended
     deterministic repeats (`e = 0`, so `Δβ = 0`) collapse `τ²_unw(N) ≤ 2 β / N → 0` regardless of
     true reward scale (aleatoric noisy repeats with `E[e²] = λ τ²` do not collapse).
   - Epistemic leverage-weighted updates (`w = v / (v + λ) ∈ [0, 1]` for `λ > 0, v ≥ 0`,
     `Δα = w/2`, `Δβ = w * e² / (2*(v + λ))`) are **strictly repeat-invariant** (`v = 0 ⇒ unchanged`),
     **strictly positive** (`0 < τ̂`) whenever `β₀ = 0` and at least one innovation has `v > 0, e ≠ 0`,
     and **degree-1 scale-equivariant** under `e ↦ c * e` (`c > 0`, scale-free prior `β₀ = 0`).
     Paired with affine equivariance of `G` (`pay ↦ c * pay + d`), any shift-invariant innovation
     stream (e.g. from an unpenalized / REML flat constant intercept or reward contrasts, so `e`
     depends only on `c` and not `d`) makes `G / τ̂` **non-vacuously invariant** (`τ̂ > 0`).
     *(Scope note: `β₀ > 0` breaks exact degree-1 equivariance; with fixed `λ > 0` on repeated
     noisy-model conditioning where `v_k = λ/(k-1+λ) > 0`, sequential `∑ w_k ~ log N`, whereas
     separated-`(τ², σ²)` REML / MacKay effective df stays bounded.)*

4. **Theorem 4 (Activation-Horizon Barrier):**
   Explicit 2-world, 2-action model where `G L b₀ = 0` for all `L ≤ 3` (so short-horizon `G(L₁)`
   extrapolation yields only `0`), yet `G L b₀ = (L - 3) / 2 > 0` for all `L ≥ 4` and the
   horizon-free `learnYield` is strictly positive (`1/2` in expectation) — proving why separating
   the horizon-free learning yield from the horizon factor `L` inside Theorem 1 is necessary.
-/

open scoped BigOperators
open Finset

set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret

/-! ## Beliefs and Episodic Bayes-Adaptive Model -/

@[ext]
structure Belief (Ω : Type*) [Fintype Ω] where
  p : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ p ω
  sum_one : ∑ ω, p ω = 1

structure EpisodicBayesModel (Ω X O : Type*) [Fintype Ω] [Fintype X] [Fintype O] where
  pay : Ω → X → ℝ
  lik : Ω → X → O → ℝ
  lik_nonneg : ∀ ω x o, 0 ≤ lik ω x o
  lik_sum : ∀ ω x, ∑ o, lik ω x o = 1

namespace EpisodicBayesModel

section Core

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- Expected episode pay of behavior `x` under belief `b`. -/
def meanPay (b : Belief Ω) (x : X) : ℝ :=
  ∑ ω, b.p ω * M.pay ω x

/-- Myopic greedy value under frozen belief `b`. -/
noncomputable def greedyPay (b : Belief Ω) : ℝ :=
  univ.sup' univ_nonempty (fun x => M.meanPay b x)

lemma meanPay_le_greedyPay (b : Belief Ω) (x : X) :
    M.meanPay b x ≤ M.greedyPay b :=
  le_sup' (f := fun y => M.meanPay b y) (mem_univ x)

lemma exists_greedyAct (b : Belief Ω) :
    ∃ x : X, M.meanPay b x = M.greedyPay b := by
  obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty (fun y => M.meanPay b y)
  exact ⟨x, hx.symm⟩

/-- A chosen myopic greedy behavior under frozen belief `b`. -/
noncomputable def greedyAct (b : Belief Ω) : X :=
  Classical.choose (M.exists_greedyAct b)

lemma meanPay_greedyAct (b : Belief Ω) :
    M.meanPay b (M.greedyAct b) = M.greedyPay b :=
  Classical.choose_spec (M.exists_greedyAct b)

/-- Marginal probability of observation `o` under belief `b` and behavior `x`. -/
def obsProb (b : Belief Ω) (x : X) (o : O) : ℝ :=
  ∑ ω, b.p ω * M.lik ω x o

lemma obsProb_nonneg (b : Belief Ω) (x : X) (o : O) :
    0 ≤ M.obsProb b x o :=
  sum_nonneg fun ω _ => mul_nonneg (b.nonneg ω) (M.lik_nonneg ω x o)

lemma obsProb_sum_one (b : Belief Ω) (x : X) :
    ∑ o, M.obsProb b x o = 1 := by
  simp only [obsProb]
  rw [sum_comm]
  calc
    ∑ ω, ∑ o, b.p ω * M.lik ω x o = ∑ ω, b.p ω * ∑ o, M.lik ω x o := by
      refine sum_congr rfl fun ω _ => ?_
      rw [← mul_sum]
    _ = ∑ ω, b.p ω * 1 := by simp [M.lik_sum]
    _ = 1 := by simp [b.sum_one]

/-- Posterior belief after taking `x` and observing `o` (leaves `b` unchanged on 0-prob obs). -/
noncomputable def post (b : Belief Ω) (x : X) (o : O) : Belief Ω :=
  if h : M.obsProb b x o = 0 then b
  else
    { p := fun ω => b.p ω * M.lik ω x o / M.obsProb b x o
      nonneg := fun ω => div_nonneg (mul_nonneg (b.nonneg ω) (M.lik_nonneg ω x o))
        (M.obsProb_nonneg b x o)
      sum_one := by
        rw [← sum_div]
        exact div_self h }

/-- Exact Bayes martingale property: expected posterior mean pay of any fixed behavior `x'`
    equals its prior mean pay. -/
theorem posterior_martingale_pay (b : Belief Ω) (x x' : X) :
    ∑ o, M.obsProb b x o * M.meanPay (M.post b x o) x' = M.meanPay b x' := by
  have hterm : ∀ o : O,
      M.obsProb b x o * M.meanPay (M.post b x o) x' =
      ∑ ω, b.p ω * M.lik ω x o * M.pay ω x' := by
    intro o
    by_cases h0 : M.obsProb b x o = 0
    · simp only [h0, zero_mul]
      have hall : ∀ ω ∈ (univ : Finset Ω), b.p ω * M.lik ω x o = 0 := by
        exact (sum_eq_zero_iff_of_nonneg fun ω _ =>
          mul_nonneg (b.nonneg ω) (M.lik_nonneg ω x o)).mp h0
      symm
      exact sum_eq_zero fun ω hω => by simp [hall ω hω]
    · simp only [post, h0, ↓reduceDIte, meanPay]
      rw [mul_sum]
      refine sum_congr rfl fun ω _ => ?_
      field_simp [h0]
  calc
    ∑ o, M.obsProb b x o * M.meanPay (M.post b x o) x'
        = ∑ o, ∑ ω, b.p ω * M.lik ω x o * M.pay ω x' := sum_congr rfl fun o _ => hterm o
    _ = ∑ ω, ∑ o, b.p ω * M.lik ω x o * M.pay ω x' := sum_comm
    _ = ∑ ω, b.p ω * M.pay ω x' * ∑ o, M.lik ω x o := by
        refine sum_congr rfl fun ω _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun o _ => by ring
    _ = ∑ ω, b.p ω * M.pay ω x' := by simp [M.lik_sum]
    _ = M.meanPay b x' := rfl

/-- Bayes-optimal whole-life value `W L b` with `L` episodes remaining. -/
noncomputable def W : ℕ → Belief Ω → ℝ
  | 0, _ => 0
  | L + 1, b =>
      univ.sup' univ_nonempty fun x =>
        M.meanPay b x + ∑ o, M.obsProb b x o * W L (M.post b x o)

lemma W_zero (b : Belief Ω) : M.W 0 b = 0 := rfl

lemma W_one (b : Belief Ω) : M.W 1 b = M.greedyPay b := by
  simp [W, greedyPay]

lemma W_succ_ge (L : ℕ) (b : Belief Ω) (x : X) :
    M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o) ≤ M.W (L + 1) b :=
  le_sup' (f := fun y => M.meanPay b y + ∑ o, M.obsProb b y o * M.W L (M.post b y o))
    (mem_univ x)

lemma exists_optAct (L : ℕ) (b : Belief Ω) :
    ∃ x : X, M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o) = M.W (L + 1) b := by
  obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty
    (fun y => M.meanPay b y + ∑ o, M.obsProb b y o * M.W L (M.post b y o))
  exact ⟨x, hx.symm⟩

/-! ## Theorem 1: Exact Self-Bootstrapping Regret-Savings Bellman Equation -/

/-- Learning value `G L b`: exact cumulative regret saved by continuing to learn vs freezing
    the current greedy rule for the remaining `L` episodes. -/
noncomputable def G (L : ℕ) (b : Belief Ω) : ℝ :=
  M.W L b - (L : ℝ) * M.greedyPay b

/-- Present action advantage relative to myopic greedy under belief `b` (always `≤ 0`). -/
noncomputable def adv (b : Belief Ω) (x : X) : ℝ :=
  M.meanPay b x - M.greedyPay b

lemma adv_nonpos (b : Belief Ω) (x : X) : M.adv b x ≤ 0 :=
  sub_nonpos.mpr (M.meanPay_le_greedyPay b x)

/-- Horizon-free per-episode learning yield of updating belief `b → b'` (always `≥ 0`). -/
noncomputable def learnYield (b b' : Belief Ω) : ℝ :=
  M.greedyPay b' - M.meanPay b' (M.greedyAct b)

lemma learnYield_nonneg (b b' : Belief Ω) : 0 ≤ M.learnYield b b' :=
  sub_nonneg.mpr (M.meanPay_le_greedyPay b' (M.greedyAct b))

/-- Exact 1-step honest learning reward with `L` episodes left after the update (always `≥ 0`). -/
noncomputable def learnReward (L : ℕ) (b b' : Belief Ω) : ℝ :=
  (L : ℝ) * M.learnYield b b'

lemma learnReward_nonneg (L : ℕ) (b b' : Belief Ω) : 0 ≤ M.learnReward L b b' :=
  mul_nonneg (Nat.cast_nonneg L) (M.learnYield_nonneg b b')

lemma G_zero (b : Belief Ω) : M.G 0 b = 0 := by
  simp [G, W]

lemma G_one (b : Belief Ω) : M.G 1 b = 0 := by
  simp [G, W_one]

/-- **Theorem 1 (Self-Bootstrapping Bellman Equation for Learning Value `G`):**
    Pure belief-level shifts cancel identically via `posterior_martingale_pay`, leaving an exact
    self-bootstrapping recursion balancing present cost `adv ≤ 0` against honest learning reward
    `L * learnYield ≥ 0` plus bootstrapped future learning value `G L b'`. -/
theorem learningValue_bellman (L : ℕ) (b : Belief Ω) :
    M.G (L + 1) b =
      univ.sup' univ_nonempty fun x =>
        M.adv b x +
          ∑ o, M.obsProb b x o * (M.learnReward L b (M.post b x o) + M.G L (M.post b x o)) := by
  have hpoint : ∀ x : X,
      M.adv b x +
        ∑ o, M.obsProb b x o * (M.learnReward L b (M.post b x o) + M.G L (M.post b x o)) =
      (M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o)) -
        ((L + 1 : ℕ) : ℝ) * M.greedyPay b := by
    intro x
    have hsum :
        ∑ o, M.obsProb b x o * (M.learnReward L b (M.post b x o) + M.G L (M.post b x o)) =
        (∑ o, M.obsProb b x o * M.W L (M.post b x o)) - (L : ℝ) * M.greedyPay b := by
      have h1 : ∀ o : O,
          M.obsProb b x o * (M.learnReward L b (M.post b x o) + M.G L (M.post b x o)) =
          M.obsProb b x o * M.W L (M.post b x o) -
            (L : ℝ) * (M.obsProb b x o * M.meanPay (M.post b x o) (M.greedyAct b)) := by
        intro o
        simp only [learnReward, learnYield, G]
        ring
      simp_rw [h1, sum_sub_distrib, ← mul_sum, M.posterior_martingale_pay, M.meanPay_greedyAct]
    rw [hsum, adv]
    push_cast
    ring
  simp_rw [hpoint]
  -- Pull `- ((L+1) * greedyPay b)` out of `sup'`
  have hsup :
      univ.sup' univ_nonempty (fun x =>
        (M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o)) -
          ((L + 1 : ℕ) : ℝ) * M.greedyPay b) =
      M.W (L + 1) b - ((L + 1 : ℕ) : ℝ) * M.greedyPay b := by
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => sub_le_sub_right (M.W_succ_ge L b x) _
    · obtain ⟨x, hx⟩ := M.exists_optAct L b
      rw [← hx]
      exact le_sup' (f := fun y =>
        (M.meanPay b y + ∑ o, M.obsProb b y o * M.W L (M.post b y o)) -
          ((L + 1 : ℕ) : ℝ) * M.greedyPay b) (mem_univ x)
  exact hsup.symm

/-- The self-bootstrapping Bellman operator `T_G` on learning-value functions. -/
noncomputable def T_G (f : ℕ → Belief Ω → ℝ) : ℕ → Belief Ω → ℝ
  | 0, _ => 0
  | L + 1, b =>
      univ.sup' univ_nonempty fun x =>
        M.adv b x +
          ∑ o, M.obsProb b x o * (M.learnReward L b (M.post b x o) + f L (M.post b x o))

lemma T_G_fixed_point : M.T_G M.G = M.G := by
  funext L b
  cases L with
  | zero => exact (M.G_zero b).symm
  | succ L => exact (M.learningValue_bellman L b).symm

lemma T_G_mono {f g : ℕ → Belief Ω → ℝ} (hfg : ∀ L b, f L b ≤ g L b) :
    ∀ L b, M.T_G f L b ≤ M.T_G g L b := by
  intro L b
  cases L with
  | zero => exact le_refl 0
  | succ L =>
      refine sup'_le univ_nonempty _ fun x _ => ?_
      refine le_trans ?_ (le_sup' (f := fun y => M.adv b y +
        ∑ o, M.obsProb b y o * (M.learnReward L b (M.post b y o) + g L (M.post b y o))) (mem_univ x))
      refine add_le_add (le_refl _) (sum_le_sum fun o _ => ?_)
      exact mul_le_mul_of_nonneg_left
        (add_le_add (le_refl _) (hfg L (M.post b x o)))
        (M.obsProb_nonneg b x o)

/-- Learning value `G L b` is always non-negative. -/
theorem learningValue_nonneg : ∀ (L : ℕ) (b : Belief Ω), 0 ≤ M.G L b
  | 0, b => by simp [G_zero]
  | L + 1, b => by
      rw [M.learningValue_bellman]
      have hact : M.adv b (M.greedyAct b) = 0 := by
        simp [adv, meanPay_greedyAct]
      calc
        (0 : ℝ) = M.adv b (M.greedyAct b) + ∑ o, M.obsProb b (M.greedyAct b) o * (0 + 0) := by
          simp [hact]
        _ ≤ M.adv b (M.greedyAct b) +
              ∑ o, M.obsProb b (M.greedyAct b) o *
                (M.learnReward L b (M.post b (M.greedyAct b) o) +
                  M.G L (M.post b (M.greedyAct b) o)) := by
            refine add_le_add (le_refl _) (sum_le_sum fun o _ => ?_)
            exact mul_le_mul_of_nonneg_left
              (add_le_add (M.learnReward_nonneg L b _) (learningValue_nonneg L _))
              (M.obsProb_nonneg b _ o)
        _ ≤ _ := le_sup' (f := fun y => M.adv b y +
            ∑ o, M.obsProb b y o * (M.learnReward L b (M.post b y o) + M.G L (M.post b y o)))
            (mem_univ (M.greedyAct b))

/-- Monotone bootstrap ladder: iterating `T_G` from `0` increases monotonically to `G`
    and matches `G` exactly on all horizons `L ≤ k`. -/
theorem bootstrap_ladder_nonneg_step (L : ℕ) (b : Belief Ω) :
    0 ≤ M.T_G (fun _ _ => 0) L b := by
  cases L with
  | zero => exact le_refl 0
  | succ L =>
      have hact : M.adv b (M.greedyAct b) = 0 := by simp [adv, meanPay_greedyAct]
      calc
        (0 : ℝ) = M.adv b (M.greedyAct b) + ∑ o, M.obsProb b (M.greedyAct b) o * (0 + 0) := by
          simp [hact]
        _ ≤ M.adv b (M.greedyAct b) +
              ∑ o, M.obsProb b (M.greedyAct b) o *
                (M.learnReward L b (M.post b (M.greedyAct b) o) + 0) := by
            refine add_le_add (le_refl _) (sum_le_sum fun o _ => ?_)
            exact mul_le_mul_of_nonneg_left
              (add_le_add (M.learnReward_nonneg L b _) (le_refl 0))
              (M.obsProb_nonneg b _ o)
        _ ≤ _ := le_sup' (f := fun y => M.adv b y +
            ∑ o, M.obsProb b y o * (M.learnReward L b (M.post b y o) + 0))
            (mem_univ (M.greedyAct b))

theorem bootstrap_monotone (k : ℕ) :
    ∀ L b, (M.T_G^[k] (fun _ _ => 0)) L b ≤ (M.T_G^[k + 1] (fun _ _ => 0)) L b := by
  induction k with
  | zero =>
      intro L b
      simpa using M.bootstrap_ladder_nonneg_step L b
  | succ k ih =>
      intro L b
      rw [Function.iterate_succ_apply' M.T_G k, Function.iterate_succ_apply' M.T_G (k + 1)]
      exact M.T_G_mono ih L b

theorem bootstrap_le_G (k : ℕ) :
    ∀ L b, (M.T_G^[k] (fun _ _ => 0)) L b ≤ M.G L b := by
  induction k with
  | zero => exact M.learningValue_nonneg
  | succ k ih =>
      intro L b
      rw [Function.iterate_succ_apply', ← M.T_G_fixed_point]
      exact M.T_G_mono ih L b

theorem bootstrap_exact_on_short (k : ℕ) :
    ∀ L ≤ k, ∀ b, (M.T_G^[k] (fun _ _ => 0)) L b = M.G L b := by
  induction k with
  | zero =>
      intro L hL b
      have h0 : L = 0 := Nat.eq_zero_of_le_zero hL
      subst h0
      simp [G_zero]
  | succ k ih =>
      intro L hL b
      cases L with
      | zero => simp [Function.iterate_succ_apply', T_G, G_zero]
      | succ L =>
          rw [Function.iterate_succ_apply', M.learningValue_bellman]
          simp only [T_G]
          refine congrArg (univ.sup' univ_nonempty) ?_
          funext x
          refine congrArg (M.adv b x + ·) (sum_congr rfl fun o _ => ?_)
          rw [ih L (Nat.le_of_succ_le_succ hL) (M.post b x o)]

/-! ## Theorem 2: Exact Horizon Convexity of `W` & `G`, Concavity of Bayes Cumulative Regret `R*` -/

/-- **Theorem 2A (Exact Horizon Convexity of Bayes-Optimal Value `W`):**
    For every belief `b` and every horizon `L`, `2 * W (L + 1) b ≤ W (L + 2) b + W L b`.
    Zero parametric assumptions — follows purely from optimality and Bayes martingale consistency. -/
theorem optimalValue_convex_in_horizon :
    ∀ (L : ℕ) (b : Belief Ω), 2 * M.W (L + 1) b ≤ M.W (L + 2) b + M.W L b
  | 0, b => by
      -- Base case: 2 * greedyPay b ≤ W 2 b + 0
      rw [W_zero, add_zero, W_one]
      have h2 := M.W_succ_ge 1 b (M.greedyAct b)
      have hge :
          M.greedyPay b ≤ ∑ o, M.obsProb b (M.greedyAct b) o * M.W 1 (M.post b (M.greedyAct b) o) := by
        calc
          M.greedyPay b = M.meanPay b (M.greedyAct b) := (M.meanPay_greedyAct b).symm
          _ = ∑ o, M.obsProb b (M.greedyAct b) o *
                M.meanPay (M.post b (M.greedyAct b) o) (M.greedyAct b) :=
              (M.posterior_martingale_pay b (M.greedyAct b) (M.greedyAct b)).symm
          _ ≤ ∑ o, M.obsProb b (M.greedyAct b) o * M.greedyPay (M.post b (M.greedyAct b) o) := by
              refine sum_le_sum fun o _ => mul_le_mul_of_nonneg_left
                (M.meanPay_le_greedyPay _ _) (M.obsProb_nonneg b _ o)
          _ = ∑ o, M.obsProb b (M.greedyAct b) o * M.W 1 (M.post b (M.greedyAct b) o) := by
              simp [W_one]
      rw [M.meanPay_greedyAct] at h2
      linarith
  | L + 1, b => by
      -- Induction step: evaluate W (L+3) and W (L+1) at the optimizer x* of W (L+2)!
      obtain ⟨x, hx⟩ := M.exists_optAct (L + 1) b
      have hup := M.W_succ_ge (L + 2) b x
      have hlo := M.W_succ_ge L b x
      have hih :
          2 * ∑ o, M.obsProb b x o * M.W (L + 1) (M.post b x o) ≤
          (∑ o, M.obsProb b x o * M.W (L + 2) (M.post b x o)) +
            ∑ o, M.obsProb b x o * M.W L (M.post b x o) := by
        rw [mul_sum, ← sum_add_distrib]
        refine sum_le_sum fun o _ => ?_
        have hc := optimalValue_convex_in_horizon L (M.post b x o)
        have hp := M.obsProb_nonneg b x o
        nlinarith
      linarith

/-- **Corollary 2A (Exact Horizon Convexity of Learning Value `G`):** -/
theorem learningValue_convex_in_horizon (L : ℕ) (b : Belief Ω) :
    2 * M.G (L + 1) b ≤ M.G (L + 2) b + M.G L b := by
  have hw := M.optimalValue_convex_in_horizon L b
  simp only [G]
  push_cast
  linarith

/-- Expected best-in-hindsight episode pay under belief `b`: `E_{ω~b}[max_x J_ω(x)]`. -/
noncomputable def bestWorldPay (b : Belief Ω) : ℝ :=
  ∑ ω, b.p ω * univ.sup' univ_nonempty (fun x => M.pay ω x)

/-- Exact Bayes-optimal cumulative regret over `L` episodes: `R*(L, b) = L * E_b[J*] - W(L, b)`. -/
noncomputable def bayesRegret (L : ℕ) (b : Belief Ω) : ℝ :=
  (L : ℝ) * M.bestWorldPay b - M.W L b

lemma bayesRegret_zero (b : Belief Ω) : M.bayesRegret 0 b = 0 := by
  simp [bayesRegret, W]

lemma bestWorldPay_martingale (b : Belief Ω) (x : X) :
    ∑ o, M.obsProb b x o * M.bestWorldPay (M.post b x o) = M.bestWorldPay b := by
  have hterm : ∀ o : O,
      M.obsProb b x o * M.bestWorldPay (M.post b x o) =
      ∑ ω, b.p ω * M.lik ω x o * univ.sup' univ_nonempty (fun y => M.pay ω y) := by
    intro o
    by_cases h0 : M.obsProb b x o = 0
    · simp only [h0, zero_mul]
      have hall : ∀ ω ∈ (univ : Finset Ω), b.p ω * M.lik ω x o = 0 :=
        (sum_eq_zero_iff_of_nonneg fun ω _ =>
          mul_nonneg (b.nonneg ω) (M.lik_nonneg ω x o)).mp h0
      symm
      exact sum_eq_zero fun ω hω => by simp [hall ω hω]
    · simp only [post, h0, ↓reduceDIte, bestWorldPay]
      rw [mul_sum]
      refine sum_congr rfl fun ω _ => ?_
      field_simp [h0]
  calc
    ∑ o, M.obsProb b x o * M.bestWorldPay (M.post b x o)
        = ∑ o, ∑ ω, b.p ω * M.lik ω x o * univ.sup' univ_nonempty (fun y => M.pay ω y) :=
          sum_congr rfl fun o _ => hterm o
    _ = ∑ ω, ∑ o, b.p ω * M.lik ω x o * univ.sup' univ_nonempty (fun y => M.pay ω y) := sum_comm
    _ = ∑ ω, b.p ω * univ.sup' univ_nonempty (fun y => M.pay ω y) * ∑ o, M.lik ω x o := by
        refine sum_congr rfl fun ω _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun o _ => by ring
    _ = M.bestWorldPay b := by simp [bestWorldPay, M.lik_sum]

lemma meanPay_le_bestWorldPay (b : Belief Ω) (x : X) :
    M.meanPay b x ≤ M.bestWorldPay b := by
  refine sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left
    (le_sup' (f := fun y => M.pay ω y) (mem_univ x)) (b.nonneg ω)

theorem bayesRegret_nonneg : ∀ (L : ℕ) (b : Belief Ω), 0 ≤ M.bayesRegret L b
  | 0, b => by simp [bayesRegret_zero]
  | L + 1, b => by
      simp only [bayesRegret]
      have hle : M.W (L + 1) b ≤ ((L + 1 : ℕ) : ℝ) * M.bestWorldPay b := by
        refine sup'_le univ_nonempty _ fun x _ => ?_
        have hm := M.meanPay_le_bestWorldPay b x
        have hfut : ∑ o, M.obsProb b x o * M.W L (M.post b x o) ≤
            (L : ℝ) * M.bestWorldPay b := by
          calc
            ∑ o, M.obsProb b x o * M.W L (M.post b x o)
                ≤ ∑ o, M.obsProb b x o * ((L : ℝ) * M.bestWorldPay (M.post b x o)) := by
                  refine sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (M.obsProb_nonneg b x o)
                  have hr := bayesRegret_nonneg L (M.post b x o)
                  simp only [bayesRegret] at hr
                  linarith
            _ = (L : ℝ) * ∑ o, M.obsProb b x o * M.bestWorldPay (M.post b x o) := by
                  rw [mul_sum]
                  refine sum_congr rfl fun o _ => by ring
            _ = (L : ℝ) * M.bestWorldPay b := by rw [M.bestWorldPay_martingale]
        push_cast
        linarith
      linarith

/-- **Theorem 2B (Exact Horizon Concavity of Bayes-Optimal Cumulative Regret `R*`):**
    `R*(L+2, b) + R*(L, b) ≤ 2 * R*(L+1, b)` for every horizon `L` and every belief `b`. -/
theorem bayesRegret_concave_in_horizon (L : ℕ) (b : Belief Ω) :
    M.bayesRegret (L + 2) b + M.bayesRegret L b ≤ 2 * M.bayesRegret (L + 1) b := by
  have hw := M.optimalValue_convex_in_horizon L b
  simp only [bayesRegret]
  push_cast
  linarith

/-! ### Exact Short-to-Long Extrapolation Inequalities (Discrete Convex/Concave Sequences) -/

/-- Marginal learning value `ΔG(L) = G(L+1) - G(L)` is monotone increasing in `L`. -/
lemma marginal_G_mono (b : Belief Ω) {L₁ L₂ : ℕ} (h : L₁ ≤ L₂) :
    M.G (L₁ + 1) b - M.G L₁ b ≤ M.G (L₂ + 1) b - M.G L₂ b := by
  induction h with
  | refl => exact le_refl _
  | @step m _ ih =>
      have hc := M.learningValue_convex_in_horizon m b
      linarith

/-- Marginal Bayes regret `ΔR*(L) = R*(L+1) - R*(L)` is monotone decreasing in `L`. -/
lemma marginal_bayesRegret_antitone (b : Belief Ω) {L₁ L₂ : ℕ} (h : L₁ ≤ L₂) :
    M.bayesRegret (L₂ + 1) b - M.bayesRegret L₂ b ≤
      M.bayesRegret (L₁ + 1) b - M.bayesRegret L₁ b := by
  induction h with
  | refl => exact le_refl _
  | @step m _ ih =>
      have hc := M.bayesRegret_concave_in_horizon m b
      linarith

/-- **Corollary 2C (Short-to-Long Learning-Value Lower Bound):**
    For any short horizon `L₁ ≥ 1` and long horizon `L₂ ≥ L₁`,
    `G(L₁) + (L₂ - L₁) * (G(L₁) - G(L₁ - 1)) ≤ G(L₂)`. -/
theorem short_to_long_learningValue_lb (b : Belief Ω) {L₁ L₂ : ℕ} (h1 : 1 ≤ L₁) (h12 : L₁ ≤ L₂) :
    M.G L₁ b + ((L₂ - L₁ : ℕ) : ℝ) * (M.G L₁ b - M.G (L₁ - 1) b) ≤ M.G L₂ b := by
  refine Nat.le_induction (by simp) (fun m hLm ih => ?_) L₂ h12
  have hm1 : L₁ - 1 ≤ m := by omega
  have hmarg := M.marginal_G_mono b hm1
  have hsub : L₁ - 1 + 1 = L₁ := by omega
  rw [hsub] at hmarg
  have hdiff : ((m + 1 - L₁ : ℕ) : ℝ) = ((m - L₁ : ℕ) : ℝ) + 1 := by
    have : m + 1 - L₁ = (m - L₁) + 1 := by omega
    rw [this]; push_cast; ring
  rw [hdiff]
  linarith

/-- **Corollary 2D (Short-to-Long Cumulative-Regret Upper Bound):**
    For any short horizon `L₁ ≥ 1` and long horizon `L₂ ≥ L₁`,
    `R*(L₂) ≤ R*(L₁) + (L₂ - L₁) * (R*(L₁) - R*(L₁ - 1))`. -/
theorem short_to_long_bayesRegret_ub (b : Belief Ω) {L₁ L₂ : ℕ} (h1 : 1 ≤ L₁) (h12 : L₁ ≤ L₂) :
    M.bayesRegret L₂ b ≤
      M.bayesRegret L₁ b + ((L₂ - L₁ : ℕ) : ℝ) * (M.bayesRegret L₁ b - M.bayesRegret (L₁ - 1) b) := by
  refine Nat.le_induction (by simp) (fun m hLm ih => ?_) L₂ h12
  have hm1 : L₁ - 1 ≤ m := by omega
  have hmarg := M.marginal_bayesRegret_antitone b hm1
  have hsub : L₁ - 1 + 1 = L₁ := by omega
  rw [hsub] at hmarg
  have hdiff : ((m + 1 - L₁ : ℕ) : ℝ) = ((m - L₁ : ℕ) : ℝ) + 1 := by
    have : m + 1 - L₁ = (m - L₁) + 1 := by omega
    rw [this]; push_cast; ring
  rw [hdiff]
  linarith

/-- Helper: discrete convexity from `f 0 = 0` implies `L * f(L+1) ≥ (L+1) * f(L)`. -/
private lemma convex_zero_slope_step (f : ℕ → ℝ) (h0 : f 0 = 0)
    (hconv : ∀ k, 2 * f (k + 1) ≤ f (k + 2) + f k) :
    ∀ L : ℕ, ((L + 1 : ℕ) : ℝ) * f L ≤ (L : ℝ) * f (L + 1) := by
  intro L
  induction L with
  | zero => simp [h0]
  | succ L ih =>
      have hc := hconv L
      push_cast at ih ⊢
      nlinarith

/-- **Corollary 2E (Per-Episode Learning Value `G(L)/L` is Monotone Increasing in `L`):** -/
theorem perStep_learningValue_mono (b : Belief Ω) {L₁ L₂ : ℕ} (h1 : 1 ≤ L₁) (h12 : L₁ ≤ L₂) :
    M.G L₁ b / (L₁ : ℝ) ≤ M.G L₂ b / (L₂ : ℝ) := by
  induction h12 with
  | refl => exact le_refl _
  | @step m hLm ih =>
      have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one (le_trans h1 hLm))
      have hm1_pos : (0 : ℝ) < ((m + 1 : ℕ) : ℝ) := by positivity
      have hstep := convex_zero_slope_step (fun L => M.G L b) (M.G_zero b)
        (fun k => M.learningValue_convex_in_horizon k b) m
      have hdiv : M.G m b / (m : ℝ) ≤ M.G (m + 1) b / ((m + 1 : ℕ) : ℝ) := by
        rw [div_le_div_iff₀ hm_pos hm1_pos]
        linarith
      exact le_trans ih hdiv

/-- **Corollary 2F (Per-Episode Bayes Regret `R*(L)/L` is Monotone Decreasing in `L`):** -/
theorem perStep_bayesRegret_antitone (b : Belief Ω) {L₁ L₂ : ℕ} (h1 : 1 ≤ L₁) (h12 : L₁ ≤ L₂) :
    M.bayesRegret L₂ b / (L₂ : ℝ) ≤ M.bayesRegret L₁ b / (L₁ : ℝ) := by
  induction h12 with
  | refl => exact le_refl _
  | @step m hLm ih =>
      have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one (le_trans h1 hLm))
      have hm1_pos : (0 : ℝ) < ((m + 1 : ℕ) : ℝ) := by positivity
      have hstep := convex_zero_slope_step (fun L => -M.bayesRegret L b)
        (by simp [M.bayesRegret_zero])
        (fun k => by have hc := M.bayesRegret_concave_in_horizon k b; linarith) m
      have hdiv : M.bayesRegret (m + 1) b / ((m + 1 : ℕ) : ℝ) ≤ M.bayesRegret m b / (m : ℝ) := by
        rw [div_le_div_iff₀ hm1_pos hm_pos]
        linarith
      exact le_trans hdiv ih

/-! ## Theorem 3: Affine Equivariance of `G` and Leverage-Weighted Innovation Scale `τ` -/

/-- Affine-transformed model with `pay' ω x = c * pay ω x + d` (`c > 0`, same likelihoods). -/
def affineModel (c d : ℝ) : EpisodicBayesModel Ω X O where
  pay := fun ω x => c * M.pay ω x + d
  lik := M.lik
  lik_nonneg := M.lik_nonneg
  lik_sum := M.lik_sum

lemma affineModel_meanPay (c d : ℝ) (b : Belief Ω) (x : X) :
    (M.affineModel c d).meanPay b x = c * M.meanPay b x + d := by
  simp only [meanPay, affineModel]
  calc
    ∑ ω, b.p ω * (c * M.pay ω x + d)
        = c * (∑ ω, b.p ω * M.pay ω x) + d * (∑ ω, b.p ω) := by
          rw [mul_sum, mul_sum, ← sum_add_distrib]
          refine sum_congr rfl fun ω _ => by ring
    _ = c * M.meanPay b x + d := by rw [b.sum_one]; simp [meanPay]

lemma affineModel_greedyPay {c : ℝ} (hc : 0 ≤ c) (d : ℝ) (b : Belief Ω) :
    (M.affineModel c d).greedyPay b = c * M.greedyPay b + d := by
  simp only [greedyPay]
  simp_rw [M.affineModel_meanPay]
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ =>
      add_le_add (mul_le_mul_of_nonneg_left (M.meanPay_le_greedyPay b x) hc) (le_refl d)
  · obtain ⟨x, hx⟩ := M.exists_greedyAct b
    calc
      c * M.greedyPay b + d = c * M.meanPay b x + d := by rw [hx]
      _ ≤ _ := le_sup' (f := fun y => c * M.meanPay b y + d) (mem_univ x)

lemma affineModel_obsProb (c d : ℝ) (b : Belief Ω) (x : X) (o : O) :
    (M.affineModel c d).obsProb b x o = M.obsProb b x o := rfl

lemma affineModel_post (c d : ℝ) (b : Belief Ω) (x : X) (o : O) :
    (M.affineModel c d).post b x o = M.post b x o := rfl

theorem affineModel_W {c : ℝ} (hc : 0 ≤ c) (d : ℝ) :
    ∀ (L : ℕ) (b : Belief Ω), (M.affineModel c d).W L b = c * M.W L b + (L : ℝ) * d
  | 0, b => by simp [W]
  | L + 1, b => by
      have hterm : ∀ x : X,
          (M.affineModel c d).meanPay b x +
            ∑ o, (M.affineModel c d).obsProb b x o *
              (M.affineModel c d).W L ((M.affineModel c d).post b x o) =
          c * (M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o)) +
            ((L + 1 : ℕ) : ℝ) * d := by
        intro x
        rw [M.affineModel_meanPay]
        simp only [affineModel_obsProb, affineModel_post]
        simp_rw [affineModel_W hc d L]
        have hsum :
            ∑ o, M.obsProb b x o * (c * M.W L (M.post b x o) + (L : ℝ) * d) =
            c * (∑ o, M.obsProb b x o * M.W L (M.post b x o)) + (L : ℝ) * d := by
          calc
            ∑ o, M.obsProb b x o * (c * M.W L (M.post b x o) + (L : ℝ) * d)
                = c * (∑ o, M.obsProb b x o * M.W L (M.post b x o)) +
                    (L : ℝ) * d * (∑ o, M.obsProb b x o) := by
                  rw [mul_sum, mul_sum, ← sum_add_distrib]
                  refine sum_congr rfl fun o _ => by ring
            _ = c * (∑ o, M.obsProb b x o * M.W L (M.post b x o)) + (L : ℝ) * d := by
                  rw [M.obsProb_sum_one]; ring
        rw [hsum]
        push_cast
        ring
      simp only [W]
      simp_rw [hterm]
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ =>
          add_le_add (mul_le_mul_of_nonneg_left (M.W_succ_ge L b x) hc) (le_refl _)
      · obtain ⟨x, hx⟩ := M.exists_optAct L b
        calc
          c * M.W (L + 1) b + ((L + 1 : ℕ) : ℝ) * d
              = c * (M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o)) +
                  ((L + 1 : ℕ) : ℝ) * d := by rw [hx]
          _ ≤ _ := le_sup' (f := fun y =>
            c * (M.meanPay b y + ∑ o, M.obsProb b y o * M.W L (M.post b y o)) +
              ((L + 1 : ℕ) : ℝ) * d) (mem_univ x)

/-- **Theorem 3A (Exact Shift-Invariance and Degree-1 Scale-Equivariance of Learning Value `G`):**
    Under `pay ↦ c * pay + d` (`c ≥ 0`), constant shifts `d` drop out identically and `G` scales
    strictly linearly by `c`. -/
theorem learningValue_affine_equivariant {c : ℝ} (hc : 0 ≤ c) (d : ℝ) (L : ℕ) (b : Belief Ω) :
    (M.affineModel c d).G L b = c * M.G L b := by
  simp only [G, M.affineModel_W hc d L b, M.affineModel_greedyPay hc d b]
  ring

end Core

end EpisodicBayesModel

/-! ## Theorem 3B–3D: Leverage-Weighted Innovation Scale `τ` vs Unweighted Ridge Collapse -/

noncomputable section InnovationScale

/-- Epistemic leverage weight `w(v, λ) = v / (v + λ) ∈ [0, 1)` for epistemic variance `v ≥ 0`
    and dimensionless noise-to-signal ridge `λ > 0`. -/
def levWeight (lam v : ℝ) : ℝ := v / (v + lam)

lemma levWeight_zero (lam : ℝ) : levWeight lam 0 = 0 := by
  simp [levWeight]

lemma levWeight_nonneg {lam v : ℝ} (hlam : 0 < lam) (hv : 0 ≤ v) :
    0 ≤ levWeight lam v := by
  exact div_nonneg hv (by linarith)

lemma levWeight_pos {lam v : ℝ} (hlam : 0 < lam) (hv : 0 < v) :
    0 < levWeight lam v := by
  exact div_pos hv (by linarith)

lemma levWeight_le_one {lam v : ℝ} (hlam : 0 < lam) (hv : 0 ≤ v) :
    levWeight lam v ≤ 1 := by
  rw [levWeight, div_le_one (by linarith)]
  linarith

/-- Leverage-weighted Inverse-Gamma `α` accumulation over a stream of `(v_i, e_i)`. -/
def alphaLev (lam α₀ : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => α₀
  | (v, _) :: xs => alphaLev lam α₀ xs + (1 / 2 : ℝ) * levWeight lam v

/-- Leverage-weighted Inverse-Gamma `β` accumulation over a stream of `(v_i, e_i)`. -/
def betaLev (lam β₀ : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => β₀
  | (v, e) :: xs => betaLev lam β₀ xs + (1 / 2 : ℝ) * levWeight lam v * (e ^ 2 / (v + lam))

/-- Posterior scale estimate `τ̂ = √(β / α)`. -/
def tauLev (lam α₀ β₀ : ℝ) (xs : List (ℝ × ℝ)) : ℝ :=
  Real.sqrt (betaLev lam β₀ xs / alphaLev lam α₀ xs)

lemma alphaLev_nonneg {lam α₀ : ℝ} (hlam : 0 < lam) (hα₀ : 0 ≤ α₀) :
    ∀ {xs : List (ℝ × ℝ)}, (∀ p ∈ xs, 0 ≤ p.1) → 0 ≤ alphaLev lam α₀ xs
  | [], _ => hα₀
  | (v, e) :: xs, hv => by
      have hv0 : 0 ≤ v := hv (v, e) (by simp)
      have hvxs : ∀ p ∈ xs, 0 ≤ p.1 := fun p hp => hv p (by simp [hp])
      have h1 := alphaLev_nonneg hlam hα₀ hvxs
      have h2 := levWeight_nonneg hlam hv0
      simp only [alphaLev]
      linarith

lemma alphaLev_pos_of_mem {lam α₀ : ℝ} (hlam : 0 < lam) (hα₀ : 0 ≤ α₀) :
    ∀ {xs : List (ℝ × ℝ)}, (∀ p ∈ xs, 0 ≤ p.1) → (∃ p ∈ xs, 0 < p.1) →
      0 < alphaLev lam α₀ xs
  | [], _, ⟨_, hp, _⟩ => by simp at hp
  | (v, e) :: xs, hv, ⟨p, hp, hpv⟩ => by
      have hv0 : 0 ≤ v := hv (v, e) (by simp)
      have hvxs : ∀ q ∈ xs, 0 ≤ q.1 := fun q hq => hv q (by simp [hq])
      simp only [List.mem_cons] at hp
      rcases hp with rfl | hpxs
      · have h1 := alphaLev_nonneg hlam hα₀ hvxs
        have h2 := levWeight_pos hlam hpv
        simp only [alphaLev]
        linarith
      · have h1 := alphaLev_pos_of_mem hlam hα₀ hvxs ⟨p, hpxs, hpv⟩
        have h2 := levWeight_nonneg hlam hv0
        simp only [alphaLev]
        linarith

lemma betaLev_nonneg {lam β₀ : ℝ} (hlam : 0 < lam) (hβ₀ : 0 ≤ β₀) :
    ∀ {xs : List (ℝ × ℝ)}, (∀ p ∈ xs, 0 ≤ p.1) → 0 ≤ betaLev lam β₀ xs
  | [], _ => hβ₀
  | (v, e) :: xs, hv => by
      have hv0 : 0 ≤ v := hv (v, e) (by simp)
      have hvxs : ∀ p ∈ xs, 0 ≤ p.1 := fun p hp => hv p (by simp [hp])
      have h1 := betaLev_nonneg hlam hβ₀ hvxs
      have h2 := levWeight_nonneg hlam hv0
      have h3 : 0 ≤ e ^ 2 / (v + lam) := div_nonneg (sq_nonneg e) (by linarith)
      simp only [betaLev]
      nlinarith

lemma betaLev_pos_of_mem {lam β₀ : ℝ} (hlam : 0 < lam) (hβ₀ : 0 ≤ β₀) :
    ∀ {xs : List (ℝ × ℝ)}, (∀ p ∈ xs, 0 ≤ p.1) → (∃ p ∈ xs, 0 < p.1 ∧ p.2 ≠ 0) →
      0 < betaLev lam β₀ xs
  | [], _, ⟨_, hp, _⟩ => by simp at hp
  | (v, e) :: xs, hv, ⟨p, hp, hpv, hpe⟩ => by
      have hv0 : 0 ≤ v := hv (v, e) (by simp)
      have hvxs : ∀ q ∈ xs, 0 ≤ q.1 := fun q hq => hv q (by simp [hq])
      simp only [List.mem_cons] at hp
      rcases hp with rfl | hpxs
      · have h1 := betaLev_nonneg hlam hβ₀ hvxs
        have h2 := levWeight_pos hlam hpv
        have h3 : 0 < e ^ 2 / (v + lam) := div_pos (sq_pos_of_ne_zero hpe) (by linarith)
        simp only [betaLev]
        nlinarith
      · have h1 := betaLev_pos_of_mem hlam hβ₀ hvxs ⟨p, hpxs, hpv, hpe⟩
        have h2 := levWeight_nonneg hlam hv0
        have h3 : 0 ≤ e ^ 2 / (v + lam) := div_nonneg (sq_nonneg e) (by linarith)
        simp only [betaLev]
        nlinarith

/-- Non-vacuity: `τ̂ > 0` whenever `λ > 0`, `α₀ ≥ 0`, `v_i ≥ 0`, and at least one innovation has
    positive epistemic variance `v > 0` and nonzero surprise `e ≠ 0`. -/
theorem tauLev_pos {lam α₀ : ℝ} (hlam : 0 < lam) (hα₀ : 0 ≤ α₀)
    {xs : List (ℝ × ℝ)} (hv : ∀ p ∈ xs, 0 ≤ p.1) (hpos : ∃ p ∈ xs, 0 < p.1 ∧ p.2 ≠ 0) :
    0 < tauLev lam α₀ 0 xs := by
  have hα : 0 < alphaLev lam α₀ xs :=
    alphaLev_pos_of_mem hlam hα₀ hv (let ⟨p, hp, hv1, _⟩ := hpos; ⟨p, hp, hv1⟩)
  have hβ : 0 < betaLev lam 0 xs := betaLev_pos_of_mem hlam le_rfl hv hpos
  exact Real.sqrt_pos.mpr (div_pos hβ hα)

/-- **Theorem 3B (Exact Repeat Immunity of Leverage-Weighted `τ`):**
    For `λ > 0`, any repeat with zero epistemic variance (`v = 0`, arbitrary innovation `e`) leaves
    `α`, `β`, and `τ̂` identically unchanged (without relying on `0 / 0`). -/
theorem leverageScale_repeat_invariant {lam : ℝ} (hlam : 0 < lam) (α₀ β₀ e : ℝ)
    (xs : List (ℝ × ℝ)) :
    alphaLev lam α₀ ((0, e) :: xs) = alphaLev lam α₀ xs ∧
    betaLev lam β₀ ((0, e) :: xs) = betaLev lam β₀ xs ∧
    tauLev lam α₀ β₀ ((0, e) :: xs) = tauLev lam α₀ β₀ xs := by
  have hne : (0 : ℝ) + lam ≠ 0 := by linarith
  have hw : levWeight lam 0 = 0 := by simp [levWeight]
  simp [alphaLev, betaLev, tauLev, hw]

/-- Unweighted ridge `α` accumulation (`Δα = 1/2` per row regardless of `v`). -/
def alphaUnw (α₀ : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => α₀
  | _ :: xs => alphaUnw α₀ xs + (1 / 2 : ℝ)

/-- Unweighted ridge `β` accumulation (`Δβ = e² / (2*(v + λ))`). -/
def betaUnw (lam β₀ : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => β₀
  | (v, e) :: xs => betaUnw lam β₀ xs + (1 / 2 : ℝ) * (e ^ 2 / (v + lam))

/-- Unweighted ridge squared scale estimate `τ²_unw = β_unw / α_unw`. -/
def tauSqUnw (lam α₀ β₀ : ℝ) (xs : List (ℝ × ℝ)) : ℝ :=
  betaUnw lam β₀ xs / alphaUnw α₀ xs

lemma alphaUnw_append_replicate (α₀ v : ℝ) (N : ℕ) (xs : List (ℝ × ℝ)) :
    alphaUnw α₀ (List.replicate N (v, 0) ++ xs) = alphaUnw α₀ xs + (N : ℝ) / 2 := by
  induction N with
  | zero => simp
  | succ N ih =>
      simp only [List.replicate_succ, List.cons_append, alphaUnw, ih, Nat.cast_add, Nat.cast_one]
      ring

lemma betaUnw_append_replicate (lam β₀ v : ℝ) (N : ℕ) (xs : List (ℝ × ℝ)) :
    betaUnw lam β₀ (List.replicate N (v, 0) ++ xs) = betaUnw lam β₀ xs := by
  induction N with
  | zero => simp
  | succ N ih =>
      simp only [List.replicate_succ, List.cons_append, betaUnw, ih]
      ring

/-- **Theorem 3C (Unweighted Ridge Collapse Under Deterministic Repeats):**
    Appending `N ≥ 1` deterministic repeats `(v, 0)` (`e = 0`) to any stream `xs` with
    `α_unw(xs) > 0` and `β_unw(xs) ≥ 0` forces `τ²_unw ≤ 2 * β_unw(xs) / N → 0`
    regardless of true reward scale. -/
theorem unweighted_ridge_collapse {lam α₀ β₀ v : ℝ} {xs : List (ℝ × ℝ)}
    (hα : 0 < alphaUnw α₀ xs) (hβ : 0 ≤ betaUnw lam β₀ xs) {N : ℕ} (hN : 1 ≤ N) :
    tauSqUnw lam α₀ β₀ (List.replicate N (v, 0) ++ xs) ≤ 2 * betaUnw lam β₀ xs / (N : ℝ) := by
  simp only [tauSqUnw, alphaUnw_append_replicate, betaUnw_append_replicate]
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hden : (0 : ℝ) < alphaUnw α₀ xs + (N : ℝ) / 2 := by linarith
  rw [div_le_div_iff₀ hden hNpos]
  nlinarith

/-- Scale all innovations in a stream by `c`: `(v, e) ↦ (v, c * e)`. -/
def scaleInnov (c : ℝ) (xs : List (ℝ × ℝ)) : List (ℝ × ℝ) :=
  xs.map fun p => (p.1, c * p.2)

lemma alphaLev_scaleInnov (lam α₀ c : ℝ) (xs : List (ℝ × ℝ)) :
    alphaLev lam α₀ (scaleInnov c xs) = alphaLev lam α₀ xs := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
      rcases p with ⟨v, e⟩
      simp only [scaleInnov, List.map_cons, alphaLev]
      exact congrArg (· + (1 / 2 : ℝ) * levWeight lam v) ih

lemma betaLev_scaleInnov (lam c : ℝ) (xs : List (ℝ × ℝ)) :
    betaLev lam 0 (scaleInnov c xs) = c ^ 2 * betaLev lam 0 xs := by
  induction xs with
  | nil => simp [scaleInnov, betaLev]
  | cons p xs ih =>
      rcases p with ⟨v, e⟩
      change betaLev lam 0 (scaleInnov c xs) +
          (1 / 2 : ℝ) * levWeight lam v * ((c * e) ^ 2 / (v + lam)) =
        c ^ 2 * (betaLev lam 0 xs + (1 / 2 : ℝ) * levWeight lam v * (e ^ 2 / (v + lam)))
      rw [ih]
      ring

/-- **Theorem 3D (Exact Degree-1 Scale Equivariance of `τ̂` and Non-Vacuous Invariance of `G / τ̂`):**
    Under `e ↦ c * e` (`c > 0`, scale-free prior `β₀ = 0`, `λ > 0`, `α₀ ≥ 0`, `v_i ≥ 0`), `τ̂`
    scales by exactly `c`. -/
theorem leverageScale_degree_one {lam α₀ c : ℝ} (hlam : 0 < lam) (hα₀ : 0 ≤ α₀)
    (hc : 0 ≤ c) {xs : List (ℝ × ℝ)} (hv : ∀ p ∈ xs, 0 ≤ p.1) :
    tauLev lam α₀ 0 (scaleInnov c xs) = c * tauLev lam α₀ 0 xs := by
  have _ := alphaLev_nonneg hlam hα₀ hv
  simp only [tauLev, alphaLev_scaleInnov, betaLev_scaleInnov]
  rw [mul_div_assoc, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

/-- Combined non-vacuous dimensionless invariance: under `pay ↦ c * pay + d` (`c > 0`) paired with
    a shift-invariant innovation stream scaling as `e ↦ c * e` (e.g. from an unpenalized/REML
    constant intercept) having at least one nonzero surprise at `v > 0`, both denominators are
    strictly positive (`0 < τ̂`) and `G / τ̂` is identically invariant. -/
theorem normalized_learningValue_invariant
    {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O] [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    (M : EpisodicBayesModel Ω X O) {c lam α₀ : ℝ}
    (hc : 0 < c) (hlam : 0 < lam) (hα₀ : 0 ≤ α₀) (d : ℝ)
    (L : ℕ) (b : Belief Ω) {xs : List (ℝ × ℝ)}
    (hv : ∀ p ∈ xs, 0 ≤ p.1) (hpos : ∃ p ∈ xs, 0 < p.1 ∧ p.2 ≠ 0) :
    0 < tauLev lam α₀ 0 xs ∧
    0 < tauLev lam α₀ 0 (scaleInnov c xs) ∧
    (M.affineModel c d).G L b / tauLev lam α₀ 0 (scaleInnov c xs) =
      M.G L b / tauLev lam α₀ 0 xs := by
  have hτ : 0 < tauLev lam α₀ 0 xs := tauLev_pos hlam hα₀ hv hpos
  have hsc : tauLev lam α₀ 0 (scaleInnov c xs) = c * tauLev lam α₀ 0 xs :=
    leverageScale_degree_one hlam hα₀ hc.le hv
  refine ⟨hτ, by rw [hsc]; exact mul_pos hc hτ, ?_⟩
  rw [M.learningValue_affine_equivariant hc.le d L b, hsc, mul_div_mul_left _ _ hc.ne']

end InnovationScale

/-! ## Theorem 4: Explicit Activation-Horizon Barrier (2-World, 2-Action Counterexample) -/

section ActivationBarrier

open EpisodicBayesModel

/-- 2-world, 2-action model:
    - Safe arm (`false`): pays `0` in both worlds, emits constant obs `false` (no info).
    - Risky arm (`true`): pays `+1` in world `true`, `-3` in world `false` (immediate mean `-1`),
      and reveals the world (`obs = ω`). -/
def barrierModel : EpisodicBayesModel Bool Bool Bool where
  pay ω x :=
    match x, ω with
    | false, _ => 0
    | true, true => 1
    | true, false => -3
  lik ω x o :=
    match x with
    | false => if o = false then 1 else 0
    | true => if o = ω then 1 else 0
  lik_nonneg ω x o := by
    cases x <;> split_ifs <;> norm_num
  lik_sum ω x := by
    cases x <;> cases ω <;> simp

noncomputable def fairPrior : Belief Bool where
  p _ := (1 / 2 : ℝ)
  nonneg _ := by norm_num
  sum_one := by simp

def pointBelief (ω₀ : Bool) : Belief Bool where
  p ω := if ω = ω₀ then 1 else 0
  nonneg ω := by split_ifs <;> norm_num
  sum_one := by cases ω₀ <;> simp

private lemma barrier_meanPay_fair_false :
    barrierModel.meanPay fairPrior false = 0 := by
  simp [meanPay, barrierModel, fairPrior]

private lemma barrier_meanPay_fair_true :
    barrierModel.meanPay fairPrior true = -1 := by
  simp [meanPay, barrierModel, fairPrior]
  norm_num

private lemma barrier_greedyPay_fair :
    barrierModel.greedyPay fairPrior = 0 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x
    · simp [barrier_meanPay_fair_false]
    · rw [barrier_meanPay_fair_true]; norm_num
  · calc
      (0 : ℝ) = barrierModel.meanPay fairPrior false := barrier_meanPay_fair_false.symm
      _ ≤ barrierModel.greedyPay fairPrior := barrierModel.meanPay_le_greedyPay _ false

private lemma barrier_greedyPay_point_true :
    barrierModel.greedyPay (pointBelief true) = 1 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x <;> simp [meanPay, barrierModel, pointBelief]
  · calc
      (1 : ℝ) = barrierModel.meanPay (pointBelief true) true := by
        simp [meanPay, barrierModel, pointBelief]
      _ ≤ barrierModel.greedyPay (pointBelief true) :=
        barrierModel.meanPay_le_greedyPay _ true

private lemma barrier_greedyPay_point_false :
    barrierModel.greedyPay (pointBelief false) = 0 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x <;> simp [meanPay, barrierModel, pointBelief]
  · calc
      (0 : ℝ) = barrierModel.meanPay (pointBelief false) false := by
        simp [meanPay, barrierModel, pointBelief]
      _ ≤ barrierModel.greedyPay (pointBelief false) :=
        barrierModel.meanPay_le_greedyPay _ false

private lemma barrier_obsProb_fair_false (o : Bool) :
    barrierModel.obsProb fairPrior false o = if o = false then 1 else 0 := by
  cases o <;> simp [obsProb, barrierModel, fairPrior]

private lemma barrier_obsProb_fair_true (o : Bool) :
    barrierModel.obsProb fairPrior true o = (1 / 2 : ℝ) := by
  cases o <;> simp [obsProb, barrierModel, fairPrior]

private lemma barrier_post_fair_false_false :
    barrierModel.post fairPrior false false = fairPrior := by
  have h1 : barrierModel.obsProb fairPrior false false = 1 := by
    simp [barrier_obsProb_fair_false]
  ext ω
  simp only [post, h1, one_ne_zero, ↓reduceDIte]
  simp [barrierModel]

private lemma barrier_post_fair_true (o : Bool) :
    barrierModel.post fairPrior true o = pointBelief o := by
  have h1 : barrierModel.obsProb fairPrior true o = (1 / 2 : ℝ) := barrier_obsProb_fair_true o
  have hne : barrierModel.obsProb fairPrior true o ≠ 0 := by rw [h1]; norm_num
  ext ω
  simp only [post, hne, ↓reduceDIte]
  rw [h1]
  cases o <;> cases ω <;> simp [barrierModel, fairPrior, pointBelief]

private lemma barrier_W_point_true :
    ∀ L : ℕ, barrierModel.W L (pointBelief true) = (L : ℝ)
  | 0 => by simp [W]
  | L + 1 => by
      have hpost : ∀ x o,
          barrierModel.obsProb (pointBelief true) x o *
            barrierModel.W L (barrierModel.post (pointBelief true) x o) =
          barrierModel.obsProb (pointBelief true) x o * (L : ℝ) := by
        intro x o
        by_cases h0 : barrierModel.obsProb (pointBelief true) x o = 0
        · simp [h0]
        · have hp : barrierModel.post (pointBelief true) x o = pointBelief true := by
            ext ω
            simp only [post, h0, ↓reduceDIte]
            cases ω
            · simp [pointBelief]
            · have hden : barrierModel.obsProb (pointBelief true) x o = barrierModel.lik true x o := by
                simp [obsProb, pointBelief]
              rw [hden] at h0 ⊢
              simp [pointBelief, div_self h0]
          rw [hp, barrier_W_point_true L]
      simp only [W]
      simp_rw [hpost, ← sum_mul, barrierModel.obsProb_sum_one, one_mul]
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        cases x
        · simp [meanPay, barrierModel, pointBelief]
        · simp [meanPay, barrierModel, pointBelief]; linarith
      · have htrue : barrierModel.meanPay (pointBelief true) true + (L : ℝ) = ((L + 1 : ℕ) : ℝ) := by
          simp [meanPay, barrierModel, pointBelief]; ring
        rw [← htrue]
        exact le_sup' (f := fun y => barrierModel.meanPay (pointBelief true) y + (L : ℝ)) (mem_univ true)

private lemma barrier_W_point_false :
    ∀ L : ℕ, barrierModel.W L (pointBelief false) = 0
  | 0 => by simp [W]
  | L + 1 => by
      have hpost : ∀ x o,
          barrierModel.obsProb (pointBelief false) x o *
            barrierModel.W L (barrierModel.post (pointBelief false) x o) = 0 := by
        intro x o
        by_cases h0 : barrierModel.obsProb (pointBelief false) x o = 0
        · simp [h0]
        · have hp : barrierModel.post (pointBelief false) x o = pointBelief false := by
            ext ω
            simp only [post, h0, ↓reduceDIte]
            cases ω
            · have hden : barrierModel.obsProb (pointBelief false) x o = barrierModel.lik false x o := by
                simp [obsProb, pointBelief]
              rw [hden] at h0 ⊢
              simp [pointBelief, div_self h0]
            · simp [pointBelief]
          rw [hp, barrier_W_point_false L, mul_zero]
      simp only [W]
      simp_rw [hpost, sum_const_zero, add_zero]
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        cases x <;> simp [meanPay, barrierModel, pointBelief]
      · have hf : barrierModel.meanPay (pointBelief false) false = 0 := by
          simp [meanPay, barrierModel, pointBelief]
        rw [← hf]
        exact le_sup' (f := fun y => barrierModel.meanPay (pointBelief false) y) (mem_univ false)

private lemma barrier_W_fair_rec (L : ℕ) :
    barrierModel.W (L + 1) fairPrior = max (barrierModel.W L fairPrior) (-1 + (L : ℝ) / 2) := by
  have hfalse :
      barrierModel.meanPay fairPrior false +
        ∑ o, barrierModel.obsProb fairPrior false o *
          barrierModel.W L (barrierModel.post fairPrior false o) =
      barrierModel.W L fairPrior := by
    rw [barrier_meanPay_fair_false, zero_add, Fintype.sum_bool]
    simp [barrier_obsProb_fair_false, barrier_post_fair_false_false]
  have htrue :
      barrierModel.meanPay fairPrior true +
        ∑ o, barrierModel.obsProb fairPrior true o *
          barrierModel.W L (barrierModel.post fairPrior true o) =
      -1 + (L : ℝ) / 2 := by
    rw [barrier_meanPay_fair_true, Fintype.sum_bool]
    simp [barrier_obsProb_fair_true, barrier_post_fair_true, barrier_W_point_true, barrier_W_point_false]
    ring
  simp only [W]
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x
    · rw [hfalse]; exact le_max_left _ _
    · rw [htrue]; exact le_max_right _ _
  · refine max_le ?_ ?_
    · rw [← hfalse]
      exact le_sup' (f := fun y => barrierModel.meanPay fairPrior y +
        ∑ o, barrierModel.obsProb fairPrior y o * barrierModel.W L (barrierModel.post fairPrior y o))
        (mem_univ false)
    · rw [← htrue]
      exact le_sup' (f := fun y => barrierModel.meanPay fairPrior y +
        ∑ o, barrierModel.obsProb fairPrior y o * barrierModel.W L (barrierModel.post fairPrior y o))
        (mem_univ true)

/-- **Theorem 4 (Activation-Horizon Barrier):**
    In `barrierModel` under `fairPrior`:
    (1) `G L fairPrior = 0` for all `L ≤ 3` (short-horizon `G` and its slope are identically `0`);
    (2) `G L fairPrior = ((L : ℝ) - 3) / 2 > 0` for all `L ≥ 4`;
    (3) Yet the horizon-free expected learning yield of trying `true` is strictly positive (`1/2`),
        which multiplied by `L - 1` inside Theorem 1 breaks through the activation barrier at `L = 4`. -/
theorem activation_horizon_barrier :
    (∀ L ≤ 3, barrierModel.G L fairPrior = 0) ∧
    (∀ L ≥ 4, barrierModel.G L fairPrior = ((L : ℝ) - 3) / 2 ∧ 0 < barrierModel.G L fairPrior) ∧
    (∑ o, barrierModel.obsProb fairPrior true o *
        barrierModel.learnYield fairPrior (barrierModel.post fairPrior true o) = 1 / 2) := by
  have hGeqW : ∀ L, barrierModel.G L fairPrior = barrierModel.W L fairPrior := by
    intro L; simp [G, barrier_greedyPay_fair]
  have hW0 : barrierModel.W 0 fairPrior = 0 := rfl
  have hW1 : barrierModel.W 1 fairPrior = 0 := by rw [barrier_W_fair_rec 0, hW0]; norm_num
  have hW2 : barrierModel.W 2 fairPrior = 0 := by rw [barrier_W_fair_rec 1, hW1]; norm_num
  have hW3 : barrierModel.W 3 fairPrior = 0 := by rw [barrier_W_fair_rec 2, hW2]; norm_num
  have hWge4 : ∀ k : ℕ, barrierModel.W (k + 4) fairPrior = (((k + 4 : ℕ) : ℝ) - 3) / 2 := by
    intro k
    induction k with
    | zero =>
        rw [barrier_W_fair_rec 3, hW3]
        norm_num
    | succ k ih =>
        rw [barrier_W_fair_rec (k + 4), ih]
        push_cast
        rw [max_eq_right] <;> linarith
  refine ⟨?_, ?_, ?_⟩
  · intro L hL
    rw [hGeqW]
    rcases L with _ | _ | _ | _ | L
    · exact hW0
    · exact hW1
    · exact hW2
    · exact hW3
    · omega
  · intro L hL
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hL
    rw [hGeqW, add_comm, hWge4 k]
    constructor
    · ring
    · have hk : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
      push_cast; linarith
  · have hact : barrierModel.greedyAct fairPrior = false := by
      have hm := barrierModel.meanPay_greedyAct fairPrior
      rw [barrier_greedyPay_fair] at hm
      cases hga : barrierModel.greedyAct fairPrior
      · rfl
      · rw [hga, barrier_meanPay_fair_true] at hm; norm_num at hm
    have hm1 : barrierModel.meanPay (pointBelief true) false = 0 := by
      simp [meanPay, barrierModel, pointBelief]
    have hm2 : barrierModel.meanPay (pointBelief false) false = 0 := by
      simp [meanPay, barrierModel, pointBelief]
    rw [Fintype.sum_bool]
    simp only [barrier_obsProb_fair_true, barrier_post_fair_true, learnYield, hact,
      barrier_greedyPay_point_true, barrier_greedyPay_point_false, hm1, hm2]
    norm_num

end ActivationBarrier

end SelfBootstrapRegret
