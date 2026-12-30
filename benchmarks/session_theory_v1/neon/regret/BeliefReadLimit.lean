import Mathlib.Tactic.LinearCombination
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Algebra for 352. The transfer test has four equiprobable types.
The occupation and convergence proofs are separate in NOTES_RULE.
-/

namespace BeliefReadLimit
noncomputable section

def u (m : ℝ) := m*(1-m)

/-- Write 2b, -2g for the fitted coefficients of m,u. Subtract
a common rate and half the worth of a fresh belief. -/
theorem residual (m cost stake act b g fresh rate : ℝ) :
    act*stake*(m-cost) + fresh/2 +
      (2*b*m-2*g*(1-act)*u m)/2 - (2*b*m-2*g*u m) - rate =
      act*stake*(m-cost) - (rate-fresh/2) - b*m + g*(1+act)*u m := by ring

theorem occupation (f q active : ℝ) :
    (1-active/2)*f*u q + active/2*f*u q = f*u q := by ring

def surplus (q k c : ℝ) := k*((1-c/2)*q-c/2)

theorem reference (q k c : ℝ) :
    k*(q-c) + q*(2*k*(1-c))/2 = 2*surplus q k c := by
  unfold surplus
  ring

theorem wrong_order (bonus : ℝ) :
    0 < (3/10-2/5 : ℝ)+bonus → 0 < (1/10 : ℝ)*(3/10-3/5)+bonus := by
  intro h
  linarith

theorem opposite_values :
    surplus (3/10) (1/10) (3/5) = -9/1000 ∧ surplus (3/10) 1 (2/5) = 1/25 := by
  norm_num [surplus]

def g : ℝ := 316603/1033530
def b : ℝ := 401252/861275
def z : ℝ := -225863/8612750

def gain (q k c : ℝ) := k*(q-c)+g*u q

theorem strict_margins :
    gain (1/10) 1 (2/5) < 0 ∧ 0 < gain (3/10) (1/10) (3/5) ∧
    gain (3/10) 1 (2/5) < 0 ∧ 0 < gain (3/5) 1 (2/5) := by
  norm_num [gain, g, u]

def moment (f : ℝ → ℝ) (q k c a : ℝ) :=
  (1-a/2)*f q*(a*k*(q-c)-z-b*q) + f q*g*u q +
  a/2*((1-q)*f 0*(-z) + q*f 1*(k*(1-c)-z-b))

def total (f : ℝ → ℝ) :=
  moment f (1/10) 1 (2/5) 0 + moment f (3/10) (1/10) (3/5) 1 +
  moment f (3/10) 1 (2/5) 0 + moment f (3/5) 1 (2/5) 1

theorem population_fit :
    total (fun _ => 1) = 0 ∧ total (fun x => x) = 0 ∧ total u = 0 := by
  norm_num [total, moment, u, g, z, b]

theorem wrong_fixed_loss :
    (-surplus (3/10) (1/10) (3/5) + surplus (3/10) 1 (2/5))/4 = 49/4000 := by
  norm_num [surplus]

theorem lifetime_share (t : ℝ) :
    (3/20)^2 - (t-1/4)^2 = (2/5-t)*(t+2/5-1/2) := by ring

/-- Cross-covariance is needed to transport uncertainty. -/
theorem next_variance (v w c R : ℝ) (hv : 0 < v+R) :
    w-2*(c/(v+R))*c+(c/(v+R))^2*(v+R) = w-c^2/(v+R) := by
  field_simp
  ring

theorem two_directions :
    ((1/2:ℝ)^2/(2*(1+1))) - 0^2/(2*(1+1)) = 1/16 := by norm_num

theorem outside_slot :
    (1/(1+1):ℝ) = 1/2 ∧ ((1/(1+1)+1)/2:ℝ) = 3/4 := by norm_num


/-- The unconditional lower price from a shared bonus, even if the
fit keeps changing. pB,pC are conditional activation probabilities. -/
theorem fresh_floor (pB pC : ℝ) (order : pC ≤ pB) (hc : pC ≤ 1) :
    9/4000 ≤ (-2*surplus (3/10) (1/10) (3/5)*pB +
      surplus (3/10) 1 (2/5)*(1-pC))/8 := by
  rw [opposite_values.1, opposite_values.2]
  linarith

/-- Sensitivity of the implicit score crossing, used after the
rational polynomial enclosure. -/
theorem crossing (s t v w : ℝ) (ht : 0 ≤ t) (hst : s+t ≤ 1) (hv : 0 ≤ v)
    (ht' : t ≤ 1) (hs : s-2/5+v*u s = 0) (hw : t-2/5+w*u t = 0) :
    |s-t| ≤ |w-v|/4 := by
  have e : (s-t)*(1+v*(1-(s+t))) = (w-v)*u t := by
    unfold u at *
    linear_combination hs - hw
  have hp : 0 ≤ u t := mul_nonneg ht (sub_nonneg.mpr ht')
  have hu : u t ≤ 1/4 := by
    unfold u
    nlinarith [sq_nonneg (t-1/2)]
  have h1 : 1 ≤ 1+v*(1-(s+t)) := le_add_of_nonneg_right (mul_nonneg hv (sub_nonneg.mpr hst))
  have a := congrArg abs e
  simp only [abs_mul, abs_of_nonneg hp, abs_of_nonneg (le_trans zero_le_one h1)] at a
  linarith only [a, mul_le_mul_of_nonneg_left h1 (abs_nonneg (s-t)),
    mul_le_mul_of_nonneg_left hu (abs_nonneg (w-v))]

end
end BeliefReadLimit
