import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# The price of fitting the values at the ends of short stretches

Index windows in reverse. Window i has i+1 windows still to go including
itself. Its start and end value errors are f (i+1) and f i, with f 0 = 0.
In real L² the innovation B i is the sum of the true advantage less the
centered forecast and the landing news in this window. Its conditional
mean at the start of the window is zero. Consequently it is orthogonal to
any predictable start error, and innovations of disjoint windows are
orthogonal. The first identity retains the correction when predictability
fails, so it applies even pathwise in the real line.

Joint least squares can spread a surprise over later windows. If values
can depend on the entire history then the cheapest cost is exactly the
sum of squared innovation sizes divided by the number of windows left.
This is a population statement about unrestricted fitted values for a
given advantage forecast. It assumes no independence among windows.
-/

namespace WindowPrice
noncomputable section
open Finset
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Remaining charge after fitting the next value. At the terminal joint
this expression is zero by real division by zero, and we require f 0 = 0. -/
def extra (i : ℕ) (x y : E) : ℝ :=
  ((i : ℝ)+1) / i * ‖y - ((i : ℝ)/((i : ℝ)+1)) • x‖^2

private theorem square (i : ℕ) (x y : E) (anchor : i = 0 → y = 0) :
    ‖y - x‖^2 + ‖y‖^2 / i = ‖x‖^2 / ((i : ℝ)+1) + extra i x y := by
  by_cases h : i = 0
  · simp [h, anchor h, extra]
  have pos : (0 : ℝ) < i := by exact_mod_cast Nat.pos_of_ne_zero h
  rw [extra, norm_sub_sq_real, norm_sub_sq_real, real_inner_smul_right, norm_smul,
    Real.norm_eq_abs, mul_pow, sq_abs]
  field_simp
  ring

def loss (B f : ℕ → E) (n : ℕ) : ℝ :=
  ∑ i ∈ range n, ‖B i + f i - f (i+1)‖^2

def floorCost (B : ℕ → E) (n : ℕ) : ℝ :=
  ∑ i ∈ range n, ‖B i‖^2 / ((i : ℝ)+1)

def penalty (B f : ℕ → E) (n : ℕ) : ℝ :=
  ∑ i ∈ range n, extra i (f (i+1) - B i) (f i)

/-- This term has no fixed sign when the learner reads the start value
backwards using the same window that it is supposed to forecast. -/
def cross (B f : ℕ → E) (n : ℕ) : ℝ :=
  ∑ i ∈ range n, 2 * ⟪f (i+1), B i⟫ / ((i : ℝ)+1)

variable (B f : ℕ → E) (n : ℕ)

theorem identity (anchor : f 0 = 0) :
    loss B f n = ‖f n‖^2 / n + floorCost B n + penalty B f n - cross B f n := by
  induction n with
  | zero => simp [loss, floorCost, penalty, cross]
  | succ i ih =>
    have sq := square i (f (i+1) - B i) (f i) (by intro h; rw [h, anchor])
    have sub : f i - (f (i+1) - B i) = B i + f i - f (i+1) := by abel
    rw [sub, norm_sub_sq_real (f (i+1)) (B i)] at sq
    simp only [loss, floorCost, penalty, cross, sum_range_succ, Nat.cast_succ] at ih ⊢
    rw [ih]
    rw [add_div, sub_div] at sq
    linarith

theorem predictable (anchor : f 0 = 0)
    (orth : ∀ i < n, ⟪f (i+1), B i⟫ = 0) :
    loss B f n = ‖f n‖^2 / n + floorCost B n + penalty B f n := by
  have h : cross B f n = 0 := sum_eq_zero fun i hi => by simp [orth i (mem_range.mp hi)]
  rw [identity B f n anchor, h, sub_zero]

theorem lower (anchor : f 0 = 0)
    (orth : ∀ i < n, ⟪f (i+1), B i⟫ = 0) :
    floorCost B n ≤ loss B f n := by
  rw [predictable B f n anchor orth]
  have p : 0 ≤ penalty B f n := sum_nonneg fun i _ => by unfold extra; positivity
  have q : 0 ≤ ‖f n‖^2 / n := by positivity
  linarith

/-- A fitted value error that uses only strictly earlier windows. -/
def fit (n i : ℕ) : E :=
  -(i : ℝ) • ∑ j ∈ Ico i n, ((j : ℝ)+1)⁻¹ • B j

theorem fit_next {i : ℕ} (hi : i < n) :
    fit B n i = ((i : ℝ) / ((i : ℝ)+1)) • (fit B n (i+1) - B i) := by
  simp only [fit, sum_eq_sum_Ico_succ_bot hi, Nat.cast_add, Nat.cast_one]
  simp only [smul_add, smul_sub, smul_smul]
  have h : (↑i + 1 : ℝ) ≠ 0 := by positivity
  rw [show (i : ℝ) / ((i : ℝ)+1) * -((i : ℝ)+1) = -(i : ℝ) by field_simp]
  rw [neg_mul, ← div_eq_mul_inv, neg_smul ((i : ℝ) / ((i : ℝ)+1))]
  abel

theorem fit_orthogonal (orth : ∀ i j, i < j → j < n → ⟪B j, B i⟫ = 0)
    (i : ℕ) : ⟪fit B n (i+1), B i⟫ = 0 := by
  rw [fit, real_inner_smul_left, sum_inner]
  have h : ∀ j ∈ Ico (i+1) n, ⟪((j : ℝ)+1)⁻¹ • B j, B i⟫ = 0 := by
    intro j hj
    obtain ⟨lo, hi⟩ := mem_Ico.mp hj
    rw [real_inner_smul_left, orth i j lo hi, mul_zero]
  rw [sum_eq_zero h, mul_zero]

/-- With unrestricted predictable start values the bound is attained. -/
theorem attained (orth : ∀ i j, i < j → j < n → ⟪B j, B i⟫ = 0) :
    loss B (fit B n) n = floorCost B n := by
  have anchor : fit B n 0 = 0 := by simp [fit]
  have p : penalty B (fit B n) n = 0 := by
    refine sum_eq_zero fun i hi => ?_
    rw [extra, fit_next B n (mem_range.mp hi), sub_self]
    simp
  rw [predictable B (fit B n) n anchor (fun i _ => fit_orthogonal B n orth i), p]
  simp [fit]

/-- A compressed example. Conditional first act a and independent
landing noise are fair signs, x = a + noise, terminal pay x. The joint
fits are αa and βx. Both true coefficients are one. -/
theorem compressed (α β : ℝ) :
    (β-α)^2 + β^2 + 2*(1-β)^2 = 2/3 + (α-β)^2 + 3 * (β-2/3)^2 := by
  ring

end
end WindowPrice

#print axioms WindowPrice.identity
#print axioms WindowPrice.predictable
#print axioms WindowPrice.lower
#print axioms WindowPrice.fit_next
#print axioms WindowPrice.attained
#print axioms WindowPrice.compressed
