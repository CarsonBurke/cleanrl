import SmallMemoryPay

/-! Finite residual bounds and delayed observation algebra. -/
namespace AveragingPrice
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

theorem inverse_bound (d e r : ℝ) (gap : r < 1) (err : d ≤ e + r*d) :
    d ≤ e/(1-r) := by
  apply (le_div_iff₀ (by linarith : 0 < 1-r)).mpr
  linarith

theorem bias_cost (fit smooth varianceFit varianceSmooth shift : ℝ)
    (optimal : smooth + varianceSmooth ≤ fit + varianceFit)
    (orthogonal : smooth = fit + shift) :
    shift ≤ varianceFit - varianceSmooth := by linarith

/-- A coordinate of the smoothed fit relative to an ordinary
projection whose weighted mean is mean. -/
theorem shift (n mean fitted varianceCross : ℝ)
    (pn : 0 < n) (normal : n*mean = n*fitted-varianceCross) :
    mean-fitted = -varianceCross/n := by
  rw [eq_div_iff pn.ne']
  linarith

theorem smoothing_price (fineA fineB readA readB c : ℝ)
    (useB : readA ≤ readB)
    (contrast : (fineA-readA)-(fineB-readB) ≤ c) :
    fineA-fineB ≤ c := by linarith

/-- An observed response with invariant conditional mean can
be selected at different rates without inverse weighting. -/
theorem selected (w p value : I → ℝ) (m : ℝ)
    (pure : ∀ i, w i*p i ≠ 0 → value i = m)
    (pos : 0 < ∑ i, w i*p i) :
    (∑ i, w i*p i*value i) / (∑ i, w i*p i) = m := by
  rw [div_eq_iff pos.ne', mul_comm m, sum_mul]
  refine sum_congr rfl fun i _ => ?_
  by_cases h : w i*p i = 0
  · simp [h]
  rw [pure i h]

/-- Even delays alone cannot identify a single pass. -/
theorem even_passes (n : ℕ) (x : ℝ) :
    (fun t : ℝ => 1-t)^[2*n] x = x := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, add_comm, Function.iterate_add_apply, ih]
    simp

theorem skipped (p x : ℝ) (hp : 0 < p) :
    p*((1-p)/p*x) = (1-p)*x := by
  field_simp

theorem survival (a f : ℝ) (hf : 0 ≤ f)
    (recurrence : a = (1-f)*0.98*a+0.679*f) :
    a = 0.679*f/(0.02+0.98*f) := by
  rw [eq_div_iff (by linarith : (0.02+0.98*f:ℝ) ≠ 0)]
  linarith

theorem quiet_square (f : ℝ) (hf : 0.142 ≤ f) :
    1 < (0.679*f/(0.02+0.98*f))*(9/7)^2 := by
  have pos : 0 < 0.02+0.98*f := by linarith
  field_simp
  linarith

theorem before_saturation (o : ℝ) (lo : 0 ≤ o) (hi : o ≤ 1) :
    o/2 ≤ o/(1+o) ∧ o/(1+o) ≤ o := by
  have pos : 0 < 1+o := by linarith
  constructor
  · apply (le_div_iff₀ pos).mpr
    nlinarith
  · apply (div_le_iff₀ pos).mpr
    nlinarith

end
end AveragingPrice
