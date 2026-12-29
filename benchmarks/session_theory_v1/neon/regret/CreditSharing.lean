import ShortStretch

/-!
# The regret of the best learner, from what is unknown and the price of learning it

`U b` is any measure of what is still unknown under belief `b` that does not rise in the mean (entropy of the right way to
act is one).  `Γ` is a price: at every belief *some* mixture of acts has squared mean shortfall
at most `Γ` times the mean fall of `U`.

1. `regret_le_sqrt`: the best learner's regret over `L` is at most `sqrt (Γ * L * U b)`.  The number of unknown choices enters
   only through the product of `Γ` and `U`.  Neither means anything alone: scaling `U` scales `Γ` back.  `Γ` holds both how
   well pay is told apart by act and how much one try says of acts not tried (Astra's counterexamples, `REGRET_LINE.md`).
2. `short_stretch_le_sqrt`: with `ShortStretch`, learning for `k` and then holding suffers at most `L * sqrt (Γ * U b / k)`.
3. `two_part`: if `U` splits into what ties the choices and what is left once tied, both sit under the same root.

The shape is that of the information-ratio bound of Russo and Van Roy, here for the best learner and any `U`.
This bounds a value.  It is not a rule for choosing acts, does not say that a body has a small `Γ`, and is an upper bound only.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- Mean of `U` after doing `x`. -/
noncomputable def after (U : Belief Ω → ℝ) (b : Belief Ω) (x : X) : ℝ := ∑ o, M.obsProb b x o * U (M.post b x o)

/-- At every belief some mixture of acts has squared mean shortfall at most `Γ` times the mean fall of `U`. -/
def Priced (Γ : ℝ) (U : Belief Ω → ℝ) : Prop :=
  ∀ b, ∃ q : X → ℝ, (∀ x, 0 ≤ q x) ∧ ∑ x, q x = 1 ∧ ∑ x, q x * M.after U b x ≤ U b ∧
    ∑ x, q x * (M.bestWorldPay b - M.meanPay b x) ≤ Real.sqrt (Γ * (U b - ∑ x, q x * M.after U b x))

private lemma mean_sqrt {ι : Type*} [Fintype ι] (w u : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (h1 : ∑ i, w i = 1)
    (hu : ∀ i, 0 ≤ u i) {c : ℝ} (hc : 0 ≤ c) :
    ∑ i, w i * Real.sqrt (c * u i) ≤ Real.sqrt (c * ∑ i, w i * u i) := by
  apply Real.le_sqrt_of_sq_le
  have h := sum_mul_sq_le_sq_mul_sq univ (fun i => Real.sqrt (w i)) (fun i => Real.sqrt (w i) * Real.sqrt (c * u i))
  simp only [← mul_assoc, mul_pow, Real.mul_self_sqrt (hw _), Real.sq_sqrt (hw _),
    Real.sq_sqrt (mul_nonneg hc (hu _))] at h
  rw [h1, one_mul] at h
  refine h.trans (le_of_eq ?_)
  rw [mul_sum]
  exact sum_congr rfl fun i _ => by ring

lemma regret_step (L : ℕ) (b : Belief Ω) (x : X) :
    M.bayesRegret (L + 1) b ≤
      M.bestWorldPay b - M.meanPay b x + ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o) := by
  have h : ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o) =
      L * M.bestWorldPay b - ∑ o, M.obsProb b x o * M.W L (M.post b x o) := by
    rw [← M.bestWorldPay_martingale b x, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun o _ => by simp only [bayesRegret]; ring
  rw [h]
  simp only [bayesRegret]
  push_cast
  linarith [M.W_succ_ge L b x]

private lemma two_roots {Γ L g m : ℝ} (hΓ : 0 ≤ Γ) (hL : 0 ≤ L) (hg : 0 ≤ g) (hm : 0 ≤ m) :
    Real.sqrt (Γ * g) + Real.sqrt (Γ * L * m) ≤ Real.sqrt (Γ * (L + 1) * (g + m)) := by
  apply Real.le_sqrt_of_sq_le
  rw [Real.sqrt_mul hΓ, Real.sqrt_mul (mul_nonneg hΓ hL), Real.sqrt_mul hΓ]
  have e : Γ * (L + 1) * (g + m) - (√Γ * √g + √Γ * √L * √m) ^ 2 = (√Γ * (√L * √g - √m)) ^ 2 := by
    have h1 := Real.sq_sqrt hΓ
    have h2 := Real.sq_sqrt hL
    have h3 := Real.sq_sqrt hg
    have h4 := Real.sq_sqrt hm
    calc _ = √Γ ^ 2 * (√L ^ 2 + 1) * (√g ^ 2 + √m ^ 2) - (√Γ * √g + √Γ * √L * √m) ^ 2 := by rw [h1, h2, h3, h4]
      _ = _ := by ring
  linarith [sq_nonneg (√Γ * (√L * √g - √m))]

/-- **What is unknown and the price of learning it bound the regret of the best learner**, at every length of life. -/
theorem regret_le_sqrt {Γ : ℝ} {U : Belief Ω → ℝ} (hΓ : 0 ≤ Γ) (hU : ∀ b, 0 ≤ U b) (h : M.Priced Γ U) :
    ∀ (L : ℕ) (b : Belief Ω), M.bayesRegret L b ≤ Real.sqrt (Γ * L * U b)
  | 0, b => by simp [bayesRegret_zero]
  | L + 1, b => by
      obtain ⟨q, hq, hq1, hfall, hx⟩ := h b
      set m := ∑ x, q x * M.after U b x with hm
      have ha : ∀ x, 0 ≤ M.after U b x := fun x => sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (hU _)
      have hm0 : 0 ≤ m := sum_nonneg fun x _ => mul_nonneg (hq x) (ha x)
      have hc : 0 ≤ Γ * L := mul_nonneg hΓ (Nat.cast_nonneg L)
      have hact : ∀ x, M.bayesRegret (L + 1) b ≤
          M.bestWorldPay b - M.meanPay b x + Real.sqrt (Γ * L * M.after U b x) := fun x => by
        refine (M.regret_step L b x).trans (add_le_add le_rfl ?_)
        exact (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (regret_le_sqrt hΓ hU h L _)
          (M.obsProb_nonneg b x o)).trans
          (mean_sqrt _ _ (M.obsProb_nonneg b x) (M.obsProb_sum_one b x) (fun _ => hU _) hc)
      have hmix : M.bayesRegret (L + 1) b ≤
          ∑ x, q x * (M.bestWorldPay b - M.meanPay b x) + ∑ x, q x * Real.sqrt (Γ * L * M.after U b x) := by
        rw [← one_mul (M.bayesRegret (L + 1) b), ← hq1, sum_mul, ← sum_add_distrib]
        exact sum_le_sum fun x _ => by rw [← mul_add]; exact mul_le_mul_of_nonneg_left (hact x) (hq x)
      have hj := mean_sqrt q (M.after U b) hq hq1 ha hc
      have h2 := two_roots hΓ (Nat.cast_nonneg L) (sub_nonneg.mpr hfall) hm0
      rw [sub_add_cancel] at h2
      push_cast
      linarith

/-- The same for learning only `k` episodes and then holding, over any longer life. -/
theorem short_stretch_le_sqrt {Γ : ℝ} {U : Belief Ω → ℝ} (hΓ : 0 ≤ Γ) (hU : ∀ b, 0 ≤ U b) (h : M.Priced Γ U)
    (k L : ℕ) (hk : 1 ≤ k) (hL : k ≤ L) (b : Belief Ω) :
    ∃ c : Course X O, c.Within k ∧ M.courseRegret c L b ≤ L * Real.sqrt (Γ * U b / k) := by
  obtain ⟨c, hin, hc, _⟩ := M.short_stretch_regret k L hk hL b
  refine ⟨c, hin, hc.trans ?_⟩
  have hk0 : (0 : ℝ) < k := by exact_mod_cast hk
  have e : Real.sqrt (Γ * k * U b) = k * Real.sqrt (Γ * U b / k) := by
    rw [show Γ * k * U b = (k : ℝ) ^ 2 * (Γ * U b / k) by field_simp, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hk0.le]
  calc (L / k : ℝ) * M.bayesRegret k b ≤ (L / k : ℝ) * Real.sqrt (Γ * k * U b) :=
        mul_le_mul_of_nonneg_left (M.regret_le_sqrt hΓ hU h k b) (by positivity)
    _ = _ := by rw [e]; field_simp

/-- Learning what ties the choices, and what is left once tied, add under one root. -/
theorem two_part {Γ : ℝ} {tie rest : Belief Ω → ℝ} (hΓ : 0 ≤ Γ) (ht : ∀ b, 0 ≤ tie b) (hr : ∀ b, 0 ≤ rest b)
    (h : M.Priced Γ fun b => tie b + rest b) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ Real.sqrt (Γ * L * (tie b + rest b)) :=
  M.regret_le_sqrt hΓ (fun b => add_nonneg (ht b) (hr b)) h L b

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.short_stretch_le_sqrt
