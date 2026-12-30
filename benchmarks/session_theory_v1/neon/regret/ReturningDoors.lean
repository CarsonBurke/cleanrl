import SmallMemoryPay

/-! Expected visits on a common zero-pay course bound the pay in every
placement of the rich door. The coupling and the diameter are by hand. -/
namespace ReturningDoors
open Finset
noncomputable section

lemma area (u : ℕ) (L : ℝ) (h : 0 ≤ L) :
    L * min (u : ℝ) L ≤ 2 * ∑ t ∈ range u, max (L - t) 0 := by
  have step (x : ℝ) :
      (max x 0)^2 - (max (x - 1) 0)^2 ≤ 2 * max x 0 := by
    rcases le_total x 0 with hx | hx
    · rw [max_eq_right hx, max_eq_right (show x - 1 ≤ 0 by linarith)]
      norm_num
    rw [max_eq_left hx]
    rcases le_total (x - 1) 0 with hy | hy
    · rw [max_eq_right hy]
      nlinarith
    rw [max_eq_left hy]
    linarith
  have aux (n : ℕ) : L^2 - (max (L - n) 0)^2 ≤
      2 * ∑ t ∈ range n, max (L - t) 0 := by
    induction n with
    | zero => simp [max_eq_left h]
    | succ n ih =>
      rw [sum_range_succ, Nat.cast_succ, ← sub_sub]
      linarith [step (L - n)]
  refine le_trans ?_ (aux u)
  rcases le_total (u : ℝ) L with hu | hu
  · rw [min_eq_left hu, max_eq_left (sub_nonneg.mpr hu)]
    nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) u) (sub_nonneg.mpr hu)]
  rw [min_eq_right hu, max_eq_right (sub_nonpos.mpr hu)]
  linarith

/-- t=0 is the first row after leaving the hub. hit j t is the chance
of having reached leaf j by that row on the common transcript. -/
theorem loss_sum (n u : ℕ) (D : ℝ) (hn : 1 ≤ (n : ℝ)) (hd : 0 < D)
    (hit pay : ℕ → ℕ → ℝ)
    (paid : ∀ t ∈ range u, ∀ j ∈ range n, pay j t ≤ hit j t)
    (prob : ∀ t ∈ range u, ∀ j ∈ range n, hit j t ≤ 1)
    (visits : ∀ t ∈ range u, D * (∑ j ∈ range n, hit j t) ≤ D + t) :
    ((n : ℝ) - 1) * min (u : ℝ) (D * (n - 1)) ≤
      2 * ∑ j ∈ range n, ((u : ℝ) - ∑ t ∈ range u, pay j t) := by
  have row (t : ℕ) (ht : t ∈ range u) :
      max (D * ((n : ℝ) - 1) - t) 0 ≤ D * ∑ j ∈ range n, (1 - pay j t) := by
    apply max_le
    · rw [sum_sub_distrib]
      simp only [sum_const, card_range, nsmul_eq_mul, mul_one]
      have le := mul_le_mul_of_nonneg_left (sum_le_sum (paid t ht)) hd.le
      linarith [visits t ht]
    · exact mul_nonneg hd.le (sum_nonneg fun j hj =>
        sub_nonneg.mpr ((paid t ht j hj).trans (prob t ht j hj)))
  have agg := sum_le_sum row
  rw [← mul_sum, sum_comm] at agg
  simp only [sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, mul_one] at agg
  have ha := area u (D * ((n : ℝ) - 1)) (mul_nonneg hd.le (sub_nonneg.mpr hn))
  apply le_of_mul_le_mul_left _ hd
  simp only [sum_sub_distrib, sum_const, card_range, nsmul_eq_mul]
  linarith

end
end ReturningDoors

#print axioms ReturningDoors.loss_sum
