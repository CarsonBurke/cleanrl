import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Learning which landing matters

Finite estimates for the three-step construction in NOTES_RULE.
The moment bound for fixed decoding directions and the construction
of the record are derived there. Here the exponential argument allows
a code selected using the record, followed by the change of measure.
-/

namespace LandingFacts
open Finset Real
noncomputable section

variable {Ω C : Type*} [Fintype Ω] [Fintype C]

/-- The score for a code selected on the record costs one log cardinality. -/
theorem selected (p : Ω → ℝ) (hp : ∀ w, 0 ≤ p w) (mass : ∑ w, p w = 1)
    (score : C → Ω → ℝ) (code : Ω → C) (L B : ℝ)
    (mgf : ∀ c, ∑ w, p w * exp (score c w) ≤ exp L)
    (size : (Fintype.card C : ℝ) ≤ exp B) :
    ∑ w, p w * score (code w) w ≤ L+B := by
  have row (w : Ω) :
      p w * (score (code w) w - (L+B) + 1) ≤
      (∑ c, p w * exp (score c w)) / exp (L+B) := by
    refine le_trans (mul_le_mul_of_nonneg_left (add_one_le_exp _) (hp w)) ?_
    rw [exp_sub, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right
      (single_le_sum (f := fun c => p w * exp (score c w))
        (fun c _ => mul_nonneg (hp w) (exp_pos _).le) (mem_univ (code w))) (exp_pos _).le
  have all := sum_le_sum (s := univ) (fun w _ => row w)
  simp only [mul_add, mul_sub, mul_one, div_eq_mul_inv] at all
  rw [sum_add_distrib, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, mass, one_mul, one_mul, ← sum_mul, ← div_eq_mul_inv, sum_comm
      (s := (univ : Finset Ω)) (t := (univ : Finset C))] at all
  have hs := sum_le_sum (s := (univ : Finset C)) (fun c _ => mgf c)
  rw [sum_const, card_univ, nsmul_eq_mul] at hs
  have hb : (∑ c, ∑ w, p w * exp (score c w)) / exp (L+B) ≤ 1 := by
    rw [div_le_iff₀ (exp_pos _), one_mul, add_comm L, exp_add]
    exact hs.trans (mul_le_mul_of_nonneg_right size (exp_pos _).le)
  linarith only [all, hb]

/-- Transfer squared alignment from the reference law to the actual
prefix law. z is the squared directional alignment in [0,1]. -/
theorem transfer (p D z : Ω → ℝ) (hp : ∀ w, 0 ≤ p w)
    (hz : ∀ w, 0 ≤ z w ∧ z w ≤ 1) (L B : ℝ)
    (hd : ∑ w, p w * (D w)^2 ≤ L) (hb : ∑ w, p w * z w ≤ B) :
    (∑ w, p w * D w * z w)^2 ≤ L*B := by
  have h := sum_mul_sq_le_sq_mul_sq univ (fun w => √(p w) * D w)
    (fun w => √(p w) * z w)
  have row (w : Ω) : √(p w)*D w*(√(p w)*z w) = p w*D w*z w := by
    rw [show √(p w)*D w*(√(p w)*z w) = (√(p w))^2*D w*z w by ring, sq_sqrt (hp w)]
  simp only [row, mul_pow, sq_sqrt (hp _)] at h
  have hsq := sum_le_sum (s := univ) (fun w _ =>
    mul_le_mul_of_nonneg_left (show z w ^ 2 ≤ z w by nlinarith [(hz w).1, (hz w).2]) (hp w))
  refine h.trans (mul_le_mul hd (hsq.trans hb) ?_ ?_)
  · exact sum_nonneg fun w _ => mul_nonneg (hp w) (sq_nonneg _)
  · exact le_trans (sum_nonneg fun w _ => mul_nonneg (hp w) (sq_nonneg _)) hd

/-- Second moment of one likelihood multiplier on the reference signs. -/
theorem link (x d : ℝ) (hx : x^2 = 1) :
    ((1+d*x)^2 + (1-d*x)^2)/2 = 1+d^2 := by
  have h : d^2*x^2=d^2 := by rw [hx,mul_one]
  linarith only [h]

/-- Error left by fitting the state dependence of an action. -/
theorem residual (a : Ω → ℝ) (m k : ℝ) (hm : ∑ i, (a i-m) = 0) :
    ∑ i, (a i-k)^2 = (∑ i, (a i-m)^2) + Fintype.card Ω * (m-k)^2 := by
  have row (i : Ω) : (a i-k)^2 =
      (a i-m)^2 + (a i-m)*(2*(m-k)) + (m-k)^2 := by ring
  simp_rw [row]
  rw [sum_add_distrib, sum_add_distrib, ← sum_mul, hm, zero_mul, add_zero,
    sum_const, card_univ, nsmul_eq_mul]

/-- Isotropic drift in precision coordinates. -/
theorem drift (a w d : ℝ) (ha : 0 < a) (hw : 0 ≤ w) (hd : 0 ≤ d) :
    a/(1+d*a) + w/((1+d*a)*(1+d*(a+w))) = 1/(1/(a+w)+d) := by
  have hw' : 0 < a+w := by positivity
  have h : 0 < 1/(a+w)+d := by positivity
  field_simp
  ring

theorem drift_tail (v : Ω → ℝ) (m d : ℝ) (h : ∑ i, v i = Fintype.card Ω * m) :
    (∑ i, (v i+d)) = Fintype.card Ω * (m+d) := by
  rw [sum_add_distrib, h, sum_const, card_univ, nsmul_eq_mul, mul_add]

theorem drift_price (d r g : ℝ) (h : 0 < d+r) :
    (1-g)^2*d + g^2*r = d*r/(d+r) + (d+r)*(g-d/(d+r))^2 := by
  field_simp
  ring

#print axioms selected
#print axioms transfer
#print axioms link
#print axioms residual
#print axioms drift
#print axioms drift_tail
#print axioms drift_price
end
end LandingFacts
