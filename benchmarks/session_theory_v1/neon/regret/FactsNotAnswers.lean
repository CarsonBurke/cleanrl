import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
What the belief should store when no one shows the answer (item 340).
`self_answer_slow`: a value that writes its own next read, at the honest certainty step 1/(t+2), keeps after T rows
at least (1/(T+1)) ^ (2(1-k)) of its first error along a direction that persists at rate k (k ≥ 0, no noise at all).
`facts_read_exact`: the value read from true facts (landing, pay) solves the equation in one go.
`facts_error`: the error of the read is the error of the facts carried through the consequences.
-/
namespace FactsNotAnswers

/-- error along one persistent direction; row t multiplies it by 1 - (1-k)/(t+2) -/
noncomputable def err (k : ℝ) : ℕ → ℝ
  | 0 => 1
  | t + 1 => (1 - (1 - k) / (t + 2)) * err k t

/-- the self-made answer, written at step 1/(t+2), gives exactly that factor -/
theorem self_answer_step (k h v q : ℝ) (t : ℕ) (hq : h = q + k * h) :
    (v + (1 / ((t : ℝ) + 2)) * (q + k * v - v)) - h = (1 - (1 - k) / ((t : ℝ) + 2)) * (v - h) := by
  have : q = h - k * h := by linarith
  subst this; ring

theorem err_pos (k : ℝ) (h0 : 0 ≤ k) (t : ℕ) : 0 < err k t := by
  induction t with
  | zero => simp [err]
  | succ t ih =>
    have ht : (0:ℝ) < (t:ℝ) + 2 := by positivity
    have : (1 - k) / ((t:ℝ) + 2) < 1 := by
      rw [div_lt_one ht]; have : (0:ℝ) ≤ t := Nat.cast_nonneg t; linarith
    exact mul_pos (by linarith) ih

/-- with k in [0,1] the error left is at least 1/(T+1)^(2(1-k)): no better than that power, luck or no luck -/
theorem self_answer_slow (k : ℝ) (h0 : 0 ≤ k) (h1 : k ≤ 1) (T : ℕ) :
    ((T : ℝ) + 1) ^ (-(2 * (1 - k))) ≤ err k T := by
  induction T with
  | zero => simp [err]
  | succ t ih =>
    have ht : (0:ℝ) ≤ t := Nat.cast_nonneg t
    have a1 : (0:ℝ) < (t:ℝ) + 1 := by positivity
    have a2 : (0:ℝ) < (t:ℝ) + 2 := by positivity
    set u := (1 - k) / ((t:ℝ) + 2) with hu
    have u0 : 0 ≤ u := div_nonneg (by linarith) a2.le
    have u1 : u ≤ 1 / 2 := by
      rw [hu, div_le_div_iff₀ a2 (by norm_num)]; nlinarith
    have hb : (((t:ℝ) + 2) / (t + 1)) ^ (-(2 * (1 - k))) ≤ 1 - u := by
      have hpos : 0 < ((t:ℝ) + 2) / (t + 1) := div_pos a2 a1
      have hl : 1 / ((t:ℝ) + 2) ≤ Real.log (((t:ℝ) + 2) / (t + 1)) := by
        have := Real.one_sub_inv_le_log_of_pos hpos
        have e : 1 - (((t:ℝ) + 2) / (t + 1))⁻¹ = 1 / ((t:ℝ) + 2) := by field_simp; ring
        linarith [e ▸ this]
      have hm : 0 ≤ 2 * (1 - k) := by linarith
      rw [Real.rpow_def_of_pos hpos]
      have h2 : Real.log (((t:ℝ) + 2) / (t + 1)) * (-(2 * (1 - k))) ≤ -(2 * u) := by
        have : u = (1 - k) * (1 / ((t:ℝ) + 2)) := by rw [hu]; ring
        rw [this]; nlinarith
      refine (Real.exp_le_exp.mpr h2).trans ?_
      have h3 : 1 + 2 * u ≤ Real.exp (2 * u) := by linarith [Real.add_one_le_exp (2 * u)]
      rw [Real.exp_neg]
      have h4 : (Real.exp (2 * u))⁻¹ ≤ (1 + 2 * u)⁻¹ := inv_anti₀ (by linarith) h3
      refine h4.trans ?_
      rw [inv_le_iff_one_le_mul₀ (by linarith)]; nlinarith
    have hs : (((t + 1 : ℕ) : ℝ) + 1) = (((t:ℝ) + 2) / (t + 1)) * ((t:ℝ) + 1) := by
      push_cast; field_simp; ring
    rw [hs, Real.mul_rpow (div_pos a2 a1).le a1.le]
    exact mul_le_mul hb ih (Real.rpow_nonneg a1.le _) (by linarith)

open Matrix
variable {n : Type*} [Fintype n] [DecidableEq n]

theorem facts_read_exact (P : Matrix n n ℝ) (q h : n → ℝ) (hu : IsUnit (1 - P).det)
    (hh : h = q + P *ᵥ h) : (1 - P)⁻¹ *ᵥ q = h := by
  have : q = (1 - P) *ᵥ h := by rw [sub_mulVec, one_mulVec]; exact eq_sub_of_add_eq hh.symm
  rw [this, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]

/-- error of the read = facts' errors, on pay and on landing worth, carried through the consequences -/
theorem facts_error (P P' : Matrix n n ℝ) (q q' h h' : n → ℝ) (hu : IsUnit (1 - P').det)
    (hh : h = q + P *ᵥ h) (hh' : h' = q' + P' *ᵥ h') :
    h' - h = (1 - P')⁻¹ *ᵥ ((q' - q) + (P' - P) *ᵥ h) := by
  symm; apply facts_read_exact _ _ _ hu
  rw [mulVec_sub, sub_mulVec]
  have a : h' - h = (q' + P' *ᵥ h') - (q + P *ᵥ h) := by rw [← hh', ← hh]
  rw [a]; abel

end FactsNotAnswers
#print axioms FactsNotAnswers.self_answer_step
#print axioms FactsNotAnswers.self_answer_slow
#print axioms FactsNotAnswers.facts_read_exact
#print axioms FactsNotAnswers.facts_error
