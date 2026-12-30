import SmallMemoryPay

/-! 491 and 492 at the level of expectations on the lived course.
F is the comparator's envelope there, B a one-step continuation
back into that comparator, R the realized rule's mean pay. -/
namespace LifeCodes
open Finset

theorem bill (m : ℕ) (F B R : ℕ → ℝ) (J : ℝ)
    (last : F m = 0) (first : J ≤ F 0)
    (link : ∀ i < m, B i = R i + F (i+1)) :
    (∑ i ∈ range m, (F i - B i)) =
      J - ∑ i ∈ range m, R i + (F 0 - J) ∧
    J - ∑ i ∈ range m, R i ≤ ∑ i ∈ range m, (F i - B i) := by
  have pref (n : ℕ) (hn : n ≤ m) :
      (∑ i ∈ range n, (F i - B i)) = F 0 - F n - ∑ i ∈ range n, R i := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, sum_range_succ, ih (by omega), link n hn]
      ring
  constructor <;> linarith [pref m le_rfl]

theorem product (m : ℕ) (F R a u : ℕ → ℝ) (J : ℝ)
    (last : F m = 0) (first : J ≤ F 0)
    (pay : ∀ i < m, 0 ≤ R i) (err : ∀ i < m, 0 ≤ u i)
    (prob : ∀ i < m, 0 ≤ a i ∧ a i ≤ 1)
    (step : ∀ i < m, a i * F i - u i ≤ R i + F (i+1)) :
    (∏ i ∈ range m, a i) * J - ∑ i ∈ range m, u i ≤ ∑ i ∈ range m, R i := by
  have pref (n : ℕ) (hn : n ≤ m) :
      (∏ i ∈ range n, a i) * J ≤ F n + ∑ i ∈ range n, (R i + u i) := by
    induction n with
    | zero => simpa using first
    | succ n ih =>
      have hsum : 0 ≤ ∑ i ∈ range n, (R i + u i) :=
        sum_nonneg fun i hi => add_nonneg (pay i (by simp at hi; omega))
          (err i (by simp at hi; omega))
      rw [prod_range_succ, sum_range_succ]
      linarith only [mul_le_mul_of_nonneg_left (ih (by omega)) (prob n hn).1,
        mul_le_mul_of_nonneg_right (prob n hn).2 hsum, step n hn]
  have h := pref m le_rfl
  rw [last, sum_add_distrib] at h
  linarith

/-- A single aggregate comparison works with suffix weights
w(i) = a(i) w(i+1), such as w(i) = a^(m-i) for constant retention. -/
theorem shared (m : ℕ) (F R a w : ℕ → ℝ) (J u : ℝ)
    (last : F m = 0) (first : J ≤ F 0) (w0 : 0 ≤ w 0)
    (pay : ∀ i < m, 0 ≤ R i) (bound : ∀ i < m, w (i+1) ≤ 1)
    (suffix : ∀ i < m, w i = a i * w (i+1))
    (all : -u ≤ ∑ i ∈ range m, w (i+1) * (R i + F (i+1) - a i * F i)) :
    w 0 * J - u ≤ ∑ i ∈ range m, R i := by
  have pref (n : ℕ) (hn : n ≤ m) :
      (∑ i ∈ range n, w (i+1) * (R i + F (i+1) - a i * F i)) ≤
      (∑ i ∈ range n, R i) + w n * F n - w 0 * F 0 := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, sum_range_succ]
      have eq := congrArg (fun z => z * F n) (suffix n hn)
      linarith only [eq, ih (by omega), mul_le_mul_of_nonneg_right (bound n hn) (pay n hn)]
  have h := pref m le_rfl
  rw [last] at h
  linarith only [all, h, mul_le_mul_of_nonneg_left first w0]

end LifeCodes
#print axioms LifeCodes.bill
#print axioms LifeCodes.product
#print axioms LifeCodes.shared
