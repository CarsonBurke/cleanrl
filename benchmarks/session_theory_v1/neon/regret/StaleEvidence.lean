import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow

/-! Recentring old quadratic log factors. Logarithms in nats.
The sums and the line derivative are exact. The Gaussian estimates
and the realization of the delayed binary example are by hand. -/
namespace StaleEvidence
open Real Finset
noncomputable section

/-- Derivative of the second Taylor polynomial with respect to
the location of the center along a line, in one dimension. -/
theorem center (f g h : ℝ → ℝ) (a x k : ℝ)
    (df : HasDerivAt f (g a) a) (dg : HasDerivAt g (h a) a)
    (dh : HasDerivAt h k a) :
    HasDerivAt (fun t => f t + g t * (x-t) + h t * (x-t)^2 / 2)
      (k * (x-a)^2 / 2) a := by
  have d := (hasDerivAt_id' a).const_sub x
  convert (df.add (dg.mul d)).add ((dh.mul (d.pow 2)).div_const 2) using 1
  simp only [Pi.pow_apply]
  ring

/-- Log posterior discrepancy for one fixed weight vector.
G includes the prior and all normalization constants of the written
Gaussian. The exact log normalizer contributes an extra constant. -/
theorem split (n : ℕ) (G localQ nowQ ell : ℕ → ℝ) :
    G 0 + (∑ i ∈ range n, ell i) - G n =
      ∑ i ∈ range n, ((localQ i - (G (i+1) - G i)) +
        (nowQ i - localQ i) + (ell i - nowQ i)) := by
  simp_rw [sum_add_distrib, sum_sub_distrib]
  have h := sum_range_sub G n
  rw [sum_sub_distrib] at h
  linarith only [h]

/-- O is the written law, r the unnormalized likelihood ratio
of the re-entered law, f the outcome likelihood. -/
theorem forecast {I : Type*} [Fintype I] (O r f : I → ℝ)
    (p z a : ℝ) (hp : 0 < p) (hz : 0 < z) (ha : 0 < a)
    (prob : ∑ i, O i * f i = p) (norm : ∑ i, O i * r i = z)
    (num : ∑ i, O i * f i * r i = a) :
    log ((∑ i, O i * f i * r i)/(∑ i, O i * r i)) - log (∑ i, O i * f i) =
      log (∑ i, O i * f i / p * r i) - log z := by
  have eq : (∑ i, O i * f i / p * r i) = a/p := by
    simp_rw [div_mul_eq_mul_div, div_eq_mul_inv, ← sum_mul, num]
  rw [eq, prob, num, norm, log_div ha.ne' hz.ne', log_div ha.ne' hp.ne']
  ring

/-- Bound used in the delayed binary example. The realized effects of
a re-entry can be signed, but the true expected improvement here is
strictly positive. d is the re-entered forecast's departure from a
half, delta the true marginal's departure from a half. -/
theorem saving (d delta : ℝ) (pos : 0 < d) (small : d < 1/12)
    (gap : 3*d/5 < delta) :
    0 < log (1-4*d^2)/2 + delta*log ((1+2*d)/(1-2*d)) := by
  have a : 0 < 1-2*d := by linarith
  have b : 0 < 1+2*d := by linarith
  have c : 0 < 1-4*d^2 := by nlinarith [mul_pos a b]
  have s := log_le_sub_one_of_pos (inv_pos.mpr c)
  rw [log_inv] at s
  have t := log_le_sub_one_of_pos (div_pos a b)
  rw [log_div a.ne' b.ne'] at t
  rw [log_div b.ne' a.ne']
  have x : 0 < delta := by linarith
  have base : 0 < (1-(1-4*d^2)⁻¹)/2 + delta*(1-(1-2*d)/(1+2*d)) := by
    have e : 1-4*d^2 = (1-2*d)*(1+2*d) := by ring
    have l : d < 2 * delta * (1-2*d) := by
      nlinarith [mul_lt_mul_of_pos_right gap a, mul_lt_mul_of_pos_left small pos]
    rw [e]
    field_simp
    nlinarith [mul_lt_mul_of_pos_left l pos]
  linarith only [s, mul_le_mul_of_nonneg_left t x.le, base]

/-- Gain for one linear scalar with whitened input coordinates at
a fixed unit-norm forecast contrast. The best weights are the
cross moments u, with an exact squared price for any other choice. -/
theorem coefficient {I : Type*} [Fintype I] (u w : I → ℝ) :
    (∑ i, (w i * u i - (w i)^2/2)) =
      (∑ i, (u i)^2/2) - ∑ i, (w i - u i)^2/2 := by
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

end
end StaleEvidence
#print axioms StaleEvidence.center
#print axioms StaleEvidence.split
#print axioms StaleEvidence.forecast
#print axioms StaleEvidence.saving
#print axioms StaleEvidence.coefficient
