import SmallMemoryPay

/-! A balanced affine Gaussian example. h=1/(t+1), k the slope
of the forecast, d the mean gap, beta the forecast bias of the
reference update relative to re-pooling at the current step.
All prices in nats. -/
namespace BalancedPropagation
open Finset
noncomputable section

/-- The extra age unit in the storage function removes a small
positive discretization term for all t. -/
theorem shrink (h k : ℝ) (hh : 0 ≤ h) (hu : h ≤ 1)
    (hk : 0 ≤ k) (ku : k ≤ 1) :
    (1+h)*(1-h*k)^2 ≤ 1-h*(2*k-1) := by
  have hn : 0 ≤ 2-k-h*k := by nlinarith
  linarith only [mul_nonneg (mul_nonneg (sq_nonneg h) hk) hn]

/-- beta is measured under the actual reference forecast. The
mean of the posterior perturbation is -h beta by balance, even
when it is correlated with both the report and the old error. -/
theorem drift (h k d beta f : ℝ) (hh : 0 < h) (hu : h ≤ 1)
    (hk : 0 ≤ k) (ku : k ≤ 1) (hf : 0 ≤ f) :
    (1+h)/(2*h)*((1-h*k)^2*d^2 - 2*(1-h*k)*d*h*beta + 2*h*f) -
        d^2/(2*h) ≤
      -(2*k-1)*d^2/2 + 2*|d*beta| + 2*f := by
  have a := mul_le_mul_of_nonneg_right (shrink h k hh.le hu hk ku) (sq_nonneg d)
  have b : 0 ≤ (1+h)*(1-h*k) :=
    mul_nonneg (by positivity) (by nlinarith)
  have c : (1+h)*(1-h*k) ≤ 2 := by
    linarith only [hu, mul_nonneg (show 0 ≤ 1+h by positivity) (mul_nonneg hh.le hk)]
  have e := mul_le_mul_of_nonneg_right c (abs_nonneg (d*beta))
  have l := mul_le_mul_of_nonneg_left (neg_le_abs (d*beta)) b
  have g := mul_le_mul_of_nonneg_right hu hf
  field_simp
  linarith only [a, mul_le_mul_of_nonneg_left (l.trans e) hh.le, mul_le_mul_of_nonneg_left g hh.le]

/-- A negative drift in squared mean gap pays the whole forecast
bill with a constant independent of age. gamma=2k-1. -/
theorem absorb (g d beta old new price defect f : ℝ) (hg : 0 < g)
    (dr : new-old ≤ -g*d^2/2 + 2*|d*beta| + 2*f)
    (bf : beta^2 ≤ 4*defect) (ff : f ≤ defect)
    (cost : price ≤ 2*defect + d^2) :
    g^2*price + 4*g*new ≤ (2*g^2+8*g+64)*defect + 4*g*old := by
  have sq := sq_nonneg (g*|d|-4*|beta|)
  rw [sub_sq, mul_pow, mul_pow, sq_abs, sq_abs] at sq
  rw [abs_mul] at dr
  linarith only [sq, bf, mul_le_mul_of_nonneg_left dr hg.le,
    mul_le_mul_of_nonneg_left ff hg.le, mul_le_mul_of_nonneg_left cost (sq_nonneg g)]

/-- With no further local defects and k=1/2, the posterior
discrepancy t d²/2 cannot decrease. -/
theorem boundary (t d : ℝ) (ht : 0 < t) :
    t*d^2/2 ≤ (t+1)*((1-(1/2)/(t+1))*d)^2/2 := by
  have e : (t+1)*((1-(1/2)/(t+1))*d)^2/2 =
      t*d^2/2 + d^2/(8*(t+1)) := by
    field_simp
    ring
  rw [e]
  exact le_add_of_nonneg_right (by positivity)

end
end BalancedPropagation
#print axioms BalancedPropagation.shrink
#print axioms BalancedPropagation.drift
#print axioms BalancedPropagation.absorb
#print axioms BalancedPropagation.boundary
