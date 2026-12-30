import SmallMemoryPay

/-! Triangular Taylor coefficients. Row i is the function after i+1
    uses. Column j is the coefficient of degree j+1, ignoring constants. -/
namespace ResponseOrders
open Finset

theorem independent {n : ℕ} (a : Fin n → Fin n → ℝ) (c : ℝ)
    (diag : ∀ i, a i i = c) (hc : c ≠ 0)
    (zero : ∀ i j, j < i → a i j = 0)
    (u : Fin n → ℝ) (eq : ∀ j, ∑ i, u i * a i j = 0) :
    ∀ i, u i = 0 := by
  intro j
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    have h : ∑ i, u i * a i j = u j * c := by
      rw [sum_eq_single j]
      · rw [diag]
      · intro i _ hij
        rcases lt_or_gt_of_ne hij with h|h
        · rw [ih i h, zero_mul]
        · rw [zero i j h, mul_zero]
      · simp
    exact (mul_eq_zero.mp (h.symm.trans (eq j))).resolve_right hc

theorem records {n : ℕ} (a : Fin n → Fin n → ℝ) (c : ℝ)
    (diag : ∀ i, a i i = c) (hc : c ≠ 0)
    (zero : ∀ i j, j < i → a i j = 0)
    (x y : Fin n → ℝ)
    (eq : ∀ j, ∑ i, x i * a i j = ∑ i, y i * a i j) : x = y := by
  have h (j : Fin n) : ∑ i, (x i - y i) * a i j = 0 := by
    simp_rw [sub_mul, sum_sub_distrib, eq j, sub_self]
  funext i
  exact sub_eq_zero.mp (independent a c diag hc zero (fun k => x k - y k) h i)

end ResponseOrders
#print axioms ResponseOrders.records
