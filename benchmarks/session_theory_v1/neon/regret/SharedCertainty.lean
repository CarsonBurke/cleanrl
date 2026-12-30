import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
One gain for several linear uses. In a fixed direction let v be
the prior variance, c its covariance with a scalar innovation of
variance s, and g the component of the shared gain. The contractions
do not assume independence among the uses.
-/

namespace SharedCertainty
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

def risk (v c s g : ℝ) := v - 2*g*c + g^2*s

theorem contracted (v c s w : I → ℝ) (g : ℝ) :
    ∑ i, w i*risk (v i) (c i) (s i) g =
      risk (∑ i, w i*v i) (∑ i, w i*c i) (∑ i, w i*s i) g := by
  unfold risk
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem price (v c s g : ℝ) (hs : 0 < s) :
    risk v c s g = v-c^2/s + s*(g-c/s)^2 := by
  unfold risk
  field_simp
  ring

theorem sharing_cost (v c s w : I → ℝ) (g : ℝ) (hs : ∀ i, 0 < s i) :
    ∑ i, w i*risk (v i) (c i) (s i) g =
      (∑ i, w i*(v i-(c i)^2/s i)) + ∑ i, w i*s i*(g-c i/s i)^2 := by
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [price _ _ _ _ (hs i)]
  ring

/-- f is the fraction of reference risk due to drift. -/
theorem ratio (s f : ℝ) (hs : 0 < s) :
    (1-f+s*f)*(1-f+f/s) ≤ 1+(s-1)^2/(4*s) := by
  have h : 1+(s-1)^2/(4*s) - (1-f+s*f)*(1-f+f/s) =
      ((s-1)*(2*f-1))^2/(4*s) := by
    field_simp
    ring
  rw [← sub_nonneg, h]
  positivity

/-- a is reference optimum cost, b the same read's target cost,
c the target optimum cost. Orthogonality gives the Cauchy premise. -/
theorem relative_loss (s f a b c : ℝ) (hs : 0 < s) (ha : 0 < a) (hc : 0 ≤ c)
    (change : b = a*(1-f+s*f))
    (cauchy : a^2 ≤ a*(1-f+f/s)*c) (hf : 0 ≤ f) (hf' : f ≤ 1) :
    b ≤ (1+(s-1)^2/(4*s))*c := by
  have hp : 0 ≤ 1-f+s*f := add_nonneg (sub_nonneg.mpr hf') (mul_nonneg hs.le hf)
  have h : a ≤ (1-f+f/s)*c := le_of_mul_le_mul_left (by
    rw [← mul_assoc, ← sq]
    exact cauchy) ha
  rw [change]
  linarith only [mul_le_mul_of_nonneg_right h hp,
    mul_le_mul_of_nonneg_right (ratio s f hs) hc]

def gap (d : ℝ) := 1/(1/2+d) - 1/(1+d)

theorem distinct (d e : ℝ) (hd : 0 ≤ d) (h : d < e) : gap e < gap d := by
  have he : 0 < e := by linarith
  have form (x : ℝ) (hx : 0 ≤ x) : gap x = (1/2)/((1/2+x)*(1+x)) := by
    unfold gap
    field_simp
    ring
  rw [form d hd, form e he.le]
  apply div_lt_div_of_pos_left (by norm_num) (by positivity)
  nlinarith

/-- The factors for covariance perturbations across complete
cycles are strictly ordered by the drift ratios. -/
theorem cyclic (a b d e : ℝ) (ha : 0 < a) (hb : 0 < b)
    (h : d < e) (hu : a=a/(1+a)+d) (hv : b=b/(1+b)+e) :
    (1/(1+b))^2 < (1/(1+a))^2 := by
  have eq : (b-a)*(1+a)*(1+b) = b-a+(e-d)*(1+a)*(1+b) := by
    have h₁ := (eq_div_iff (by positivity : 1+a ≠ 0)).mp (sub_eq_of_eq_add hu)
    have h₂ := (eq_div_iff (by positivity : 1+b ≠ 0)).mp (sub_eq_of_eq_add hv)
    have h₃ := congrArg (fun x : ℝ => x*(1+b)) h₁
    have h₄ := congrArg (fun x : ℝ => x*(1+a)) h₂
    linarith only [h₃,h₄]
  have lt : a < b := by
    by_contra! hn
    have hp : 0 < (e-d)*(1+a)*(1+b) := by
      have : 0 < e-d := by linarith
      positivity
    linarith only [eq, hp, mul_nonpos_of_nonpos_of_nonneg
      (sub_nonpos.mpr hn) (show 0 ≤ a+b+a*b by positivity)]
  rw [div_pow, div_pow, one_pow]
  apply div_lt_div_of_pos_left (by norm_num) (by positivity)
  nlinarith

#print axioms contracted
#print axioms price
#print axioms sharing_cost
#print axioms ratio
#print axioms relative_loss
#print axioms distinct
#print axioms cyclic

/-- A stationary mistaken state with persistence 1/5. The measured
difference moments imply the steady gain k. c and v are the stationary
covariance with the current sign and variance of the centered read. -/
theorem stationary (k c v : ℝ) (hk : 0 ≤ k)
    (gain : (16/25)*k^2 = (8/25)*(1-k))
    (cross : c = (1-k)*(1/5)*c+k)
    (spread : v = (1-k)^2*v + 2*(1-k)*k*(1/5)*c + k^2) :
    k = 1/2 ∧ 1+v-2*c/5 = 32/27 := by
  have root : (2*k-1)*(k+1) = 0 := by linarith only [gain]
  have e : k = 1/2 := by
    rcases mul_eq_zero.mp root with l | r <;> linarith
  rw [e] at cross spread
  exact ⟨e, by linarith only [cross, spread]⟩

#print axioms stationary
end
end SharedCertainty
