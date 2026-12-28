import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# A remaining read at a scalar price

The objective is defined on nonnegative expenditures. A can have either
sign. The optimum follows from an exact square loss on the active branch.
The last section compares the finite savings from the same added row
with and without ordinary precision f. No probabilistic premises are used.
-/

namespace AstraLessonOfAct
noncomputable section

def J (A k s v e : ℝ) : ℝ := e / 2 * (A / (s ^ 2 + v * e) - k)

def root (A k s v : ℝ) : ℝ := (s * Real.sqrt (A / k) - s ^ 2) / v

def best (A k s v : ℝ) : ℝ := if k * s ^ 2 < A then root A k s v else 0

variable {A k s v e e₀ : ℝ}

@[simp] theorem J_zero (A k s v : ℝ) : J A k s v 0 = 0 := by simp [J]

theorem inactive_strict (hk : 0 < k) (hs : 0 < s) (hv : 0 < v)
    (small : A ≤ k * s ^ 2) (he : 0 < e) : J A k s v e < 0 := by
  have den : 0 < s ^ 2 + v * e := by positivity
  have step := mul_lt_mul_of_pos_left (lt_add_of_pos_right (s ^ 2) (mul_pos hv he)) hk
  exact mul_neg_of_pos_of_neg (by positivity) (sub_neg.mpr
    ((div_lt_iff₀ den).mpr (small.trans_lt step)))

theorem inactive (hk : 0 < k) (hs : 0 < s) (hv : 0 < v)
    (small : A ≤ k * s ^ 2) (he : 0 ≤ e) : J A k s v e ≤ 0 := by
  rcases he.eq_or_lt with hz | hp
  · rw [← hz, J_zero]
  · exact (inactive_strict hk hs hv small hp).le

/-- The identity also includes a stationary point at zero. -/
theorem square_loss (hs : 0 < s) (hv : 0 < v) (he₀ : 0 ≤ e₀) (he : 0 ≤ e)
    (stationary : A * s ^ 2 = k * (s ^ 2 + v * e₀) ^ 2) :
    J A k s v e₀ - J A k s v e =
      k * v * (e - e₀) ^ 2 / (2 * (s ^ 2 + v * e)) := by
  have den : 0 < s ^ 2 + v * e := by positivity
  have den₀ : 0 < s ^ 2 + v * e₀ := by positivity
  have hA : A = k * (s ^ 2 + v * e₀) ^ 2 / s ^ 2 :=
    (eq_div_iff (by positivity : s ^ 2 ≠ 0)).mpr stationary
  unfold J
  rw [hA]
  field_simp
  ring

theorem active_root (hk : 0 < k) (hs : 0 < s) (hv : 0 < v)
    (large : k * s ^ 2 < A) :
    0 < root A k s v ∧ A * s ^ 2 = k * (s ^ 2 + v * root A k s v) ^ 2 := by
  have hA : 0 < A := (by positivity : 0 < k * s ^ 2).trans large
  have ht : s < Real.sqrt (A / k) := by
    rw [← sq_lt_sq₀ hs.le (Real.sqrt_nonneg _), Real.sq_sqrt (by positivity),
      lt_div_iff₀ hk, mul_comm]
    exact large
  constructor
  · apply div_pos _ hv
    rw [sub_pos, sq]
    exact mul_lt_mul_of_pos_left ht hs
  · rw [root, mul_div_cancel₀ _ hv.ne', add_sub_cancel, mul_pow, Real.sq_sqrt (by positivity)]
    field_simp

theorem best_nonneg (hk : 0 < k) (hs : 0 < s) (hv : 0 < v) (A : ℝ) :
    0 ≤ best A k s v := by
  unfold best
  split
  · exact (active_root hk hs hv (by assumption)).1.le
  · exact le_rfl

/-- Every other nonnegative expenditure has strictly smaller value. -/
theorem strict_optimum (hk : 0 < k) (hs : 0 < s) (hv : 0 < v)
    (he : 0 ≤ e) (hne : e ≠ best A k s v) : J A k s v e < J A k s v (best A k s v) := by
  by_cases h : k * s ^ 2 < A
  · rw [best, ite_eq_left h] at hne ⊢
    obtain ⟨hp, stationary⟩ := active_root hk hs hv h
    apply sub_pos.mp
    rw [square_loss hs hv hp.le he stationary]
    exact div_pos (mul_pos (mul_pos hk hv) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne)))
      (by positivity)
  · rw [best, ite_eq_right h] at hne ⊢
    rw [J_zero]
    exact inactive_strict hk hs hv (le_of_not_gt h) (lt_of_le_of_ne he hne.symm)

theorem optimizer_iff (hk : 0 < k) (hs : 0 < s) (hv : 0 < v) (he : 0 ≤ e) :
    (∀ t : ℝ, 0 ≤ t → J A k s v t ≤ J A k s v e) ↔ e = best A k s v := by
  constructor
  · intro h
    by_contra hne
    exact (strict_optimum hk hs hv he hne).not_ge (h _ (best_nonneg hk hs hv A))
  · rintro rfl t ht
    rcases eq_or_ne t (best A k s v) with heq | hne
    · rw [heq]
    · exact (strict_optimum hk hs hv ht hne).le

section Precision

variable {p d f : ℝ}

def price (p d : ℝ) : ℝ := 1 / p - 1 / (p + d)

theorem price_exact (hp : 0 < p) (hd : 0 < d) :
    price p d = d / (p * (p + d)) := by
  unfold price
  field_simp
  ring

theorem finite_ratio (hp : 0 < p) (hd : 0 < d) (hf : 0 ≤ f) :
    price (p + f) d / price p d = p * (p + d) / ((p + f) * (p + f + d)) := by
  rw [price_exact (add_pos_of_pos_of_nonneg hp hf) hd, price_exact hp hd]
  field_simp

theorem ratio_gap (hp : 0 < p) (hd : 0 < d) (hf : 0 ≤ f) :
    1 - price (p + f) d / price p d = f * (2 * p + f + d) / ((p + f) * (p + f + d)) := by
  rw [finite_ratio hp hd hf]
  field_simp
  ring

theorem ratio_strict (hp : 0 < p) (hd : 0 < d) (hf : 0 < f) :
    0 < price (p + f) d / price p d ∧ price (p + f) d / price p d < 1 := by
  constructor
  · rw [finite_ratio hp hd hf.le]
    positivity
  · rw [← sub_pos, ratio_gap hp hd hf.le]
    positivity

end Precision

#print axioms inactive
#print axioms square_loss
#print axioms active_root
#print axioms best_nonneg
#print axioms strict_optimum
#print axioms optimizer_iff
#print axioms price_exact
#print axioms finite_ratio
#print axioms ratio_gap
#print axioms ratio_strict

end
end AstraLessonOfAct
