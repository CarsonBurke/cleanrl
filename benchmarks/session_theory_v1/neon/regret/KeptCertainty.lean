import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Keeping all means, compressing certainty

Balanced further evidence. In one eigen-direction let v be the real
variance and n be further precision. The compressed inverse used after
the further evidence is c. See NOTES_RULE for the reduction to the tail
and the controlled example with an endogenous successor.
-/

namespace KeptCertainty
open Finset
noncomputable section

variable {I : Type*} [Fintype I]

def price (n c v : ℝ) := n*(1+n*v)*(c-v/(1+n*v))^2

/-- The tail quadratic is minimized at the arithmetic mean of the
variances, equivalently the harmonic mean of precisions. -/
theorem balanced (n c m : ℝ) (v w : I → ℝ) (hn : 0 ≤ n)
    (hm : 0 ≤ m) (hv : ∀ i, 0 ≤ v i)
    (mean : ∑ i, w i*(m-v i) = 0) :
    let b := m/(1+n*m)
    (∑ i, w i*price n c (v i)) =
      (∑ i, w i*price n b (v i)) +
      (∑ i, w i*(n*(1+n*v i)))*(c-b)^2 := by
  let b := m/(1+n*m)
  let d := 2*n*(c-b)/(1+n*m)
  have h (i : I) : w i*price n c (v i) =
      w i*price n b (v i) + w i*(n*(1+n*v i))*(c-b)^2 +
      w i*(m-v i)*d := by
    have hi := hv i
    have hp : 0 < 1+n*v i := by positivity
    have hp' : 0 < 1+n*m := by positivity
    unfold price d b
    field_simp
    ring
  dsimp only
  simp_rw [h]
  rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, mean, zero_mul, add_zero]

theorem harmonic_step (a δ k : ℝ) (ha : 0 < a) (hd : 0 ≤ δ) (hk : 1 ≤ k) :
    let D := a*δ/(k*a+(k-1)*δ)
    0 ≤ D ∧ D ≤ δ ∧ k/(a+D) = (k-1)/a + 1/(a+δ) ∧
      (k = 1 → D = δ) := by
  have hk' : 0 < k := by linarith
  have ht : 0 < k*a+(k-1)*δ := by
    nlinarith only [mul_pos hk' ha, mul_nonneg (sub_nonneg.mpr hk) hd]
  dsimp only
  refine ⟨by positivity, ?_, ?_, ?_⟩
  · rw [div_le_iff₀ ht]
    have h : a ≤ k*a+(k-1)*δ := by nlinarith [mul_nonneg (sub_nonneg.mpr hk) hd]
    nlinarith only [mul_le_mul_of_nonneg_left h hd]
  · have hu : 0 < a+a*δ/(k*a+(k-1)*δ) := by positivity
    field_simp
    ring
  intro e
  subst k
  field_simp
  ring

/-- One scalar component of the information-form comparison.
p and f are the two precisions times the row multiplier, before
the row. f-p is the precision mismatch applied to that multiplier. -/
theorem compare_step (p f x k ν d D : ℝ) (gain : p+x^2*k=x) :
    D + x*(x*d) + (f+x^2*k)*(ν-x*d) - x*ν =
    D + (f-p)*(ν-x*d) := by
  have h := congrArg (fun a : ℝ => a*(ν-x*d)) gain
  linarith only [h]

/-- Exact enumeration of two consecutive independent signs of mean 1/5. -/
def pair (f : ℝ → ℝ → ℝ) :=
  (9*f 1 1+6*f 1 (-1)+6*f (-1) 1+4*f (-1) (-1))/25

def residual (b h s t : ℝ) := 8*(s-1/5) - b*(s+1) - h*(s-t)

theorem endogenous (b h : ℝ) :
    pair (fun s t => (s+1)*residual b h s t) = (192-60*b-24*h)/25 ∧
    pair (fun s t => (s-t)*residual b h s t) = (192-24*b-48*h)/25 ∧
    pair (fun s t => residual b h s t) = -6*b/5 ∧
    pair (fun s t => s*residual b h s t) = (192-30*b-24*h)/25 := by
  unfold pair residual
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ring

theorem wrong_or_right (b h : ℝ) :
    ((pair (fun s t => (s+1)*residual b h s t) = 0 ∧
      pair (fun s t => (s-t)*residual b h s t) = 0) ↔ b=2 ∧ h=3) ∧
    ((pair (fun s t => residual b h s t) = 0 ∧
      pair (fun s t => s*residual b h s t) = 0) ↔ b=0 ∧ h=8) := by
  obtain ⟨h₁,h₂,h₃,h₄⟩ := endogenous b h
  rw [h₁,h₂,h₃,h₄]
  constructor <;> constructor <;> rintro ⟨l,r⟩ <;> constructor <;> linarith

#print axioms balanced
#print axioms harmonic_step
#print axioms compare_step
#print axioms endogenous
#print axioms wrong_or_right
end
end KeptCertainty
