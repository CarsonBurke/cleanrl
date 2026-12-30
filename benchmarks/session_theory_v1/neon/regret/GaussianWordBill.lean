import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! One fixed binary logit. Logarithms are natural.
   The analytic estimates used around these identities are in NOTES_RULE. -/
namespace GaussianWordBill
noncomputable section
open Real Finset

/-- For v=4 log 3, observing a one makes log 3 the logistic mode.
    The zero case follows by changing signs. -/
theorem mode :
    exp (log 3) / (1 + exp (log 3)) = (3:ℝ)/4 ∧
    log 3 = 4 * log 3 * (1 - 3 / 4) := by
  rw [exp_log (by norm_num : (0:ℝ)<3)]
  constructor
  · norm_num
  · ring

/-- A fair bit gives opposite modes and equal variances. Even counting
    the variance of the modes does not account for the prior variance. -/
theorem missing_variance :
    4 * log 3 / (1 + 3 * log 3 / 4) + (log 3)^2 < 4 * log 3 := by
  have hp : 0 < log 3 := log_pos (by norm_num)
  have hu := log_le_sub_one_of_pos (by norm_num : (0:ℝ)<3)
  have hd : 0 < 1 + 3 * log 3 / 4 := by positivity
  rw [← lt_sub_iff_add_lt, div_lt_iff₀ hd]
  have b : 0 < 2 - 3 * log 3 / 4 := by linarith
  linarith only [mul_pos (pow_pos hp 2) b]

/-- The posterior variance itself is too small for a more diffuse
    prior. The exact relative variance is >= 1-2/pi by hand. -/
theorem narrow (L : ℝ) (h : 2 < L) :
    1 / (1 + 15 * L / 16) < (7:ℝ)/20 := by
  rw [div_lt_iff₀ (by linarith : 0 < 1+15*L/16)]
  linarith

/-- One normalized Laplace forecast. m,n are previous mean and next
    mode, A,B are precisions. The Taylor remainder kl is the divergence
    from the mode's categorical distribution to the comparator's. -/
theorem step (m n A B θ H d loss ref kl norm bill : ℝ)
    (stationary : d = A*(m-n))
    (write : B = A+H)
    (remainder : ref = loss + d*(θ-n) + kl)
    (forecast : bill = loss + A*(n-m)^2/2 + (log B-log A)/2 + norm) :
    bill-ref = (A*(m-θ)^2-B*(n-θ)^2)/2 + (log B-log A)/2 + norm +
      (H*(n-θ)^2/2-kl) := by
  rw [forecast, remainder, stationary, write]
  ring

theorem course (T : ℕ) (m A cost extra : ℕ → ℝ) (θ : ℝ)
    (each : ∀ i < T, cost i =
      (A i*(m i-θ)^2-A (i+1)*(m (i+1)-θ)^2)/2 +
      (log (A (i+1))-log (A i))/2 + extra i) :
    (∑ i ∈ range T, cost i) =
      (A 0*(m 0-θ)^2-A T*(m T-θ)^2)/2 + (log (A T)-log (A 0))/2 +
      ∑ i ∈ range T, extra i := by
  let V (i : ℕ) := (log (A i) - A i*(m i-θ)^2)/2
  have h : (∑ i ∈ range T, cost i) =
      ∑ i ∈ range T, ((V (i+1)-V i)+extra i) := by
    apply sum_congr rfl
    intro i hi
    rw [each i (mem_range.mp hi)]
    dsimp [V]
    ring
  rw [h, sum_add_distrib, sum_range_sub]
  dsimp [V]
  ring

/-- cosh(m-theta)-1 and sinh(m-theta) expressed in the two probabilities. -/
def V (p t : ℝ) := (p-t)^2/(2*p*(1-p)*t*(1-t))
def S (p t : ℝ) := (p-t)*(p*(1-t)+t*(1-p))/(2*p*(1-p)*t*(1-t))

theorem drift (p t : ℝ) :
    p*(1-p)*V p t - S p t*(p-t) = -V p t*((p-t)^2+t*(1-t)) := by
  unfold V S
  ring

/-- Scalar drift after passing to V^(3/2), with r=sqrt(V). -/
theorem cubic (p t r : ℝ) (hr : r^2=V p t) :
    p*(1-p)*r^3 - 3/2*r*S p t*(p-t) =
      -r^3*(p*(1-p)/2 + 3/2*((p-t)^2+t*(1-t))) := by
  have h := drift p t
  rw [← hr] at h
  linarith only [congrArg (fun z => r*z) h]

end
end GaussianWordBill
#print axioms GaussianWordBill.missing_variance
#print axioms GaussianWordBill.course
#print axioms GaussianWordBill.cubic
