import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Whole-life accounting on the actual states. In the moving identity the
last write can be included, since its contribution cancels from the
endpoint. No Markov assumption is needed for these algebraic identities.
-/

namespace OwnCoursePay
open Finset
noncomputable section

theorem fixed (rate : ℝ) (h pay score : ℕ → ℝ) (n : ℕ) :
    n * rate - ∑ i ∈ range n, pay i =
      h n - h 0 + (∑ i ∈ range n, (rate + h i - score i)) -
        ∑ i ∈ range n, (pay i + h (i+1) - score i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.cast_succ, sum_range_succ, sum_range_succ, sum_range_succ]
    linarith only [ih]

/-- H i j denotes the value before act i at the state seen at time j. -/
theorem moving (rate : ℝ) (H : ℕ → ℕ → ℝ) (pay score fitted : ℕ → ℝ) (n : ℕ) :
    n * rate - ∑ i ∈ range n, pay i =
      H n n - H 0 0 +
        (∑ i ∈ range n, (H i (i+1) - H (i+1) (i+1))) +
        ∑ i ∈ range n, (rate - fitted i +
          (fitted i + H i i - score i) - (pay i + H i (i+1) - score i)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.cast_succ, sum_range_succ, sum_range_succ, sum_range_succ]
    linarith only [ih]

theorem contrast (chosen best readChosen readBest : ℝ) :
    best - chosen = (readChosen - chosen) - (readBest - best) -
      (readChosen - readBest) := by ring

/-- Contract the two slopes against the displacement to the true optimum.
The last premise is squared Cauchy for their difference. -/
theorem slope_price (gap slope fitted dist err mu : ℝ) (hm : 0 < mu)
    (strong : gap ≤ slope - mu * dist^2 / 2) (greedy : fitted ≤ 0)
    (cauchy : (slope - fitted)^2 ≤ err^2 * dist^2) :
    gap ≤ err^2 / (2 * mu) := by
  have h : slope - fitted ≤ |err * dist| := by
    by_contra! hh
    have hl := abs_nonneg (err * dist)
    have he := sq_lt_sq' (by linarith : -(slope - fitted) < |err * dist|) hh
    rw [sq_abs, mul_pow] at he
    exact (not_lt_of_ge cauchy) he
  apply (le_div_iff₀ (by linarith : 0 < 2 * mu)).mpr
  rw [abs_mul] at h
  have hsq := sq_nonneg (|err| - mu * |dist|)
  rw [sub_sq, sq_abs, mul_pow, sq_abs] at hsq
  linarith only [hsq, mul_le_mul_of_nonneg_left strong hm.le,
    mul_le_mul_of_nonneg_left h hm.le, mul_le_mul_of_nonneg_left greedy hm.le]

/-- The stationary numerator increment is a centered term and an endpoint.
The three arguments are successive noise values, most recent first. -/
theorem noise_balance (x y z : ℝ) :
    (x-y)^2 + 2*(x-y)*(y-z) =
      2*x*(y-z) + (x^2 - 2*x*y) - (y^2 - 2*y*z) := by ring

/-- Any mass assigned to a short independent suffix incurs variance. -/
theorem suffix_mass (w : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ range n, w i)^2 ≤ n * ∑ i ∈ range n, (w i)^2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := sum_nonneg (s := range n) (fun i _ => sq_nonneg (w i - w n))
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum,
      sum_const, card_range, nsmul_eq_mul] at h
    rw [Nat.cast_succ, sum_range_succ, sum_range_succ]
    linarith only [ih, h]

/-- Even with nonzero inputs, a gain with no component in the second
coordinate cannot move that coefficient. Actions 1 and 2 are distinct
and the score of 2 minus that of 1 is slope minus one half. -/
theorem asymmetric (m k miss : ℕ → ℝ) (init : m 0 = 1/4)
    (chosen : ∀ i, m i < 1/2 → k i = 0)
    (update : ∀ i, m (i+1) = m i + k i * miss i) (n : ℕ) :
    m n = 1/4 ∧ m n < 1/2 := by
  induction n with
  | zero => rw [init]; norm_num
  | succ n ih =>
    rw [update, chosen n ih.2, ih.1]
    norm_num

/-- The only negative variation of p comes from measurement. For any
increasing nonnegative weights, charge the signed part to the endpoint. -/
theorem weighted_variation (p w : ℕ → ℝ) (B : ℝ) (hB : 0 ≤ B)
    (nonneg : ∀ i, 0 ≤ p i) (pos : ∀ i, 0 ≤ w i) (inc : Monotone w)
    (drop : ∀ i, p i - p (i+1) ≤ B * p i) (n : ℕ) :
    ∑ i ∈ range n, w i * |p (i+1) - p i| ≤
      w n * p n + 2 * B * ∑ i ∈ range n, w i * p i := by
  induction n with
  | zero => simpa using mul_nonneg (pos 0) (nonneg 0)
  | succ n ih =>
    have bound : |p (n+1) - p n| ≤ p (n+1) - p n + 2 * B * p n := by
      have hp := mul_nonneg hB (nonneg n)
      exact abs_le.mpr ⟨by linarith only [drop n], by linarith only [hp]⟩
    have advance := mul_le_mul_of_nonneg_right (inc (Nat.le_succ n)) (nonneg (n+1))
    rw [sum_range_succ, sum_range_succ]
    linarith only [ih, advance, mul_le_mul_of_nonneg_left bound (pos n)]

/-- Absorb the block variation term once twice the block length times
the variation coefficient is at most half. -/
theorem absorb (S V P B m C : ℝ) (hS : 0 ≤ S) (hm : 0 ≤ m)
    (first : V ≤ P + 2*B*S) (second : S ≤ C + 2*m*V)
    (small : 8*m*B ≤ 1) :
    S ≤ 2*C + 4*m*P := by
  linarith only [second, mul_le_mul_of_nonneg_left first hm,
    mul_le_mul_of_nonneg_right small hS]

end
end OwnCoursePay
