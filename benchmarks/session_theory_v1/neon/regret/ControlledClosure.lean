import SmallMemoryPay

/-!
Empirical accounting for controlled coarsening. The orthogonality
premises are supplied by conditional averaging on the fixed table.
-/
namespace ControlledClosure
open Finset
noncomputable section

variable {I : Type*} [Fintype I]

theorem redraw (α h step : ℝ) (hs : 1-α*h ≠ 0) :
    (1-step)*h + step*((1-α)*h/(1-α*h)) =
      h*(1-step*(α*(1-h)/(1-α*h))) := by
  simp only [div_eq_mul_inv]
  have hrec := congrArg (fun a : ℝ => h*step*a) (mul_inv_cancel₀ hs)
  linarith only [hrec]

/-- Orthogonal increments of conditional forecasts of the *same*
pay-plus-landing answer. -/
theorem nested (w : I → ℝ) (b : ℕ → I → ℝ) (n : ℕ)
    (center : ∀ j < n, ∑ i, w i * (b 0 i - b j i) * (b j i - b (j+1) i) = 0) :
    ∑ i, w i * (b 0 i - b n i)^2 =
    ∑ j ∈ range n, ∑ i, w i * (b j i - b (j+1) i)^2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have step (i : I) :
        w i * (b 0 i - b (n+1) i)^2 =
          w i * (b 0 i - b n i)^2 + w i * (b n i - b (n+1) i)^2 +
          2 * (w i * (b 0 i - b n i) * (b n i - b (n+1) i)) := by ring
    simp only [step, sum_add_distrib, ← mul_sum, center n (Nat.lt_succ_self n),
      mul_zero, add_zero, sum_range_succ]
    rw [ih (fun j hj => center j (Nat.lt_succ_of_lt hj))]

/-- The empirical endpoint is terminal minus initial bias divided by
length. Missing is already the unmatched signed comparison flow. -/
theorem transfer (μ w avg g d err : I → ℝ) (rho other paid endpoint missing : ℝ)
    (old : paid = rho - (∑ i, μ i * g i) - endpoint)
    (balance : other - rho = (∑ i, μ i*w i*(d i - g i + err i)) + missing)
    (center : ∑ i, μ i*avg i*d i = 0) :
    other-paid = (∑ i, μ i*g i) - (∑ i, μ i*w i*g i) +
      (∑ i, μ i*(w i-avg i)*d i) + (∑ i, μ i*w i*err i) + missing + endpoint := by
  simp only [mul_add, mul_sub, sub_mul, sum_add_distrib, sum_sub_distrib] at balance ⊢
  linarith only [old, balance, center]

/-- Weighted Cauchy via the sum of squared two-row determinants. -/
theorem price (μ x y : I → ℝ) (hw : ∀ i, 0 ≤ μ i) :
    (∑ i, μ i*x i*y i)^2 ≤
      (∑ i, μ i*(x i)^2) * (∑ i, μ i*(y i)^2) := by
  have det (i j : I) : μ i*μ j*(x i*y j-y i*x j)^2 =
      (μ i*(x i)^2)*(μ j*(y j)^2) + (μ i*(y i)^2)*(μ j*(x j)^2)
        - 2*((μ i*x i*y i)*(μ j*x j*y j)) := by ring
  have pos : 0 ≤ ∑ i, ∑ j, μ i*μ j*(x i*y j-y i*x j)^2 :=
    sum_nonneg fun i _ => sum_nonneg fun j _ =>
      mul_nonneg (mul_nonneg (hw i) (hw j)) (sq_nonneg _)
  simp only [det, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul] at pos
  linarith only [pos]

theorem join (u v x y : ℝ) (hu : 0 < u) (hv : 0 < v) :
    let m := (u*x+v*y)/(u+v)
    u*(x-m)^2 + v*(y-m)^2 = u*v/(u+v)*(x-y)^2 := by
  dsimp
  have hp := add_pos hu hv
  field_simp
  ring

theorem rare (e : ℝ) (he : 0 < e) :
    (1:ℝ)/2*e = (1-1/2)*e ∧
    (1:ℝ)/3*e = (1-1/3)*(e/2) ∧
    1 - 1/3 = e*(2/(3*e)) ∧ (1:ℝ)/2-1/3 = 1/6 := by
  refine ⟨by ring, by ring, ?_, by ring⟩
  field_simp
  ring

theorem wrong_pair :
    ((5:ℝ)/8-1/2)^2 / ((1/2)*(1-1/2)) = 1/16 ∧
    (1:ℝ)/16 < 2*((3/8)/2)^2 ∧
    (1:ℝ)/16 < 2*((5/8)/2)^2 ∧
    ((3:ℝ)/8+5/8)/2 = 1/2 ∧
    ((5:ℝ)/8-1/2)/3 = 1/24 := by norm_num

/-- Signed contribution of one join to the change of occupied pay. -/
theorem pair_transfer (u v x y a b : ℝ) (hu : 0 < u) (hv : 0 < v) :
    let m := (u*x+v*y)/(u+v)
    let w := (u*a+v*b)/(u+v)
    u*(a-w)*(x-m)+v*(b-w)*(y-m) = u*v/(u+v)*(a-b)*(x-y) := by
  dsimp
  have hp := add_pos hu hv
  field_simp
  ring

end
end ControlledClosure
