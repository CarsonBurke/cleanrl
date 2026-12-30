import SmallMemoryPay

/-! Positive present response on an empirical row table. -/
namespace PositiveRead
open Finset
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J]

theorem latent_square (w u : J → ℝ) (t v : ℝ)
    (mass : ∑ j, w j = 1) (mean : ∑ j, w j*u j = v) :
    (∑ j, w j*(t-u j)^2) = (t-v)^2 + (∑ j, w j*(u j)^2)-v^2 := by
  have each (j : J) : w j*(t-u j)^2 =
      w j*t^2 - 2*t*(w j*u j) + w j*(u j)^2 := by ring
  simp only [each, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum, mean, mass]
  ring

theorem reverse (D : J → I → ℝ) (Y : I → J → ℝ)
    (r v : I → ℝ) (u : J → ℝ) (rho : ℝ)
    (mass : ∀ i, ∑ j, Y i j = 1)
    (eval : ∀ j, rho+u j = ∑ i, D j i*(r i+v i))
    (land : ∀ i, v i = ∑ j, Y i j*u j) (i : I) :
    rho+v i = ∑ j, Y i j*(∑ l, D j l*(r l+v l)) := by
  simp_rw [← eval, mul_add, sum_add_distrib, ← sum_mul, mass, ← land, one_mul]

omit [Fintype I] in
theorem common (D : J → I → ℝ) (y : J → ℝ) (lo : I → ℝ)
    (mass : ∑ j, y j = 1) (nn : ∀ j, 0 ≤ y j)
    (lower : ∀ j i, lo i ≤ D j i) (i : I) :
    lo i ≤ ∑ j, y j * D j i := by
  calc
    lo i = ∑ j, y j*lo i := by rw [← sum_mul, mass, one_mul]
    _ ≤ _ := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (lower j i) (nn j)

theorem contraction (k lo x y : I → ℝ) (l e : ℝ)
    (mass : ∑ i, k i = 1) (low : ∑ i, lo i = l)
    (below : ∀ i, lo i ≤ k i) (err : ∀ i, x i-y i ≤ e) :
    (∑ i, (k i-lo i)*x i) - (∑ i, (k i-lo i)*y i) ≤ (1-l)*e := by
  rw [← sum_sub_distrib]
  calc
    _ ≤ ∑ i, (k i-lo i)*e := by
      refine sum_le_sum fun i _ => ?_
      rw [← mul_sub]
      exact mul_le_mul_of_nonneg_left (err i) (sub_nonneg.mpr (below i))
    _ = _ := by rw [← sum_mul, sum_sub_distrib, mass, low]

theorem greedy (high low own other cost : ℝ) (chosen : high = own)
    (maximizes : other ≤ low) (same : own-other ≤ cost) :
    high-low ≤ cost := by linarith

theorem moment_identity (w x y : I → ℝ) :
    2*((∑ i, w i*(x i)^2) - ∑ i, w i*x i*y i) =
      (∑ i, w i*(x i)^2) - (∑ i, w i*(y i)^2) +
      ∑ i, w i*(x i-y i)^2 := by
  rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib, mul_sum]
  exact sum_congr rfl fun i _ => by ring

theorem singular :
    (0.9:ℝ)+0.1*9+0.09*9 = 2.61 ∧
    (0.725:ℝ)*1.2*3 = 2.61 ∧
    (0.725:ℝ)*1.2^2 = 2.61*0.4 ∧
    (0.725:ℝ)*9 < 9 := by norm_num

/-- For a fixed answer vector the fitted residual has mean zero,
yet its covariance with the source read is the assignment variance. -/
theorem residual_covariance (w : I → ℝ) (x : I → J → ℝ)
    (q t : I → ℝ) (u : J → ℝ) (mean : ℝ)
    (zero : ∑ i, w i*(t i-q i) = 0)
    (read : ∀ i, q i = ∑ j, x i j*u j)
    (fit : ∀ j, (∑ i, w i*x i j*t i) = (∑ i, w i*x i j)*u j) :
    (∑ i, w i*(q i-mean)*(t i-q i)) =
      ∑ i, w i*((∑ j, x i j*(u j)^2) - (q i)^2) := by
  have cross : (∑ i, w i*q i*t i) = ∑ i, w i*(∑ j, x i j*(u j)^2) := by
    have row (i : I) : w i*q i*t i = ∑ j, w i*x i j*t i*u j := by
      rw [read i, mul_sum, sum_mul]
      exact sum_congr rfl fun j _ => by ring
    have rhs (i : I) : w i*(∑ j, x i j*(u j)^2) = ∑ j, w i*x i j*(u j)^2 := by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring
    simp_rw [row, rhs]
    rw [sum_comm]
    conv_rhs => rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    rw [← sum_mul, fit, ← sum_mul]
    ring
  have each (i : I) : w i*(q i-mean)*(t i-q i) =
      w i*q i*t i - w i*(q i)^2 - mean*(w i*(t i-q i)) := by ring
  simp_rw [each]
  rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, zero, cross, mul_zero, sub_zero]
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

end
end PositiveRead
