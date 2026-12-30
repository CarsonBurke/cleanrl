import SmallMemoryPay

/-!
The score projection and arrival-credit errors of a merged reader.
Premises express stationarity and centering on the same occupied rows.
-/
namespace ActorTrace
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

/-- u is the full score, v the retained score, A the true advantage
and a its cell projection. The trace z is for v. -/
theorem split (w u v A a z zbar x : I → ℝ) (reported : ℝ)
    (project : ∑ i, w i*(u i-v i)*a i = 0)
    (balance : (∑ i, w i*v i*A i) - reported = ∑ i, w i*z i*x i)
    (fit : ∑ i, w i*zbar i*x i = 0) :
    (∑ i, w i*u i*A i) - reported =
      (∑ i, w i*(u i-v i)*(A i-a i)) +
      ∑ i, w i*(z i-zbar i)*x i := by
  simp only [mul_sub, sub_mul, sum_sub_distrib] at project ⊢
  linarith only [project, balance, fit]

/-- Squared price as a functional of all centered scores. -/
theorem orthogonal (w A a b : I → ℝ)
    (proj : ∑ i, w i*(A i-a i)*(a i-b i) = 0) :
    (∑ i, w i*(A i-b i)^2) =
    (∑ i, w i*(A i-a i)^2) + ∑ i, w i*(a i-b i)^2 := by
  have eq (i : I) : w i*(A i-b i)^2 =
      w i*(A i-a i)^2 + w i*(a i-b i)^2 +
      2*(w i*(A i-a i)*(a i-b i)) := by ring
  simp only [eq, sum_add_distrib, ← mul_sum, proj, mul_zero, add_zero]

/-- True row residual d, error e in the potential change, and
possibly record-dependent baseline c. The last charge survives
even when the trace error b is zero. -/
theorem running (w z u d e b c : I → ℝ)
    (potential : ∑ i, w i*(z i+u i)*e i = 0)
    (adv : ∑ i, w i*b i*d i = 0)
    (predictable : ∑ i, w i*u i*c i = 0) :
    (∑ i, w i*(z i+u i+b i)*(d i+e i-c i)) -
      (∑ i, w i*(z i+u i)*d i) =
    (∑ i, w i*b i*(e i-c i)) - ∑ i, w i*z i*c i := by
  simp only [mul_add, add_mul, mul_sub, sum_add_distrib, sum_sub_distrib] at potential ⊢
  linarith only [potential, adv, predictable]

theorem opportunity (w best shared : I → ℝ)
    (pos : ∀ i, 0 ≤ w i) (wins : ∀ i, shared i ≤ best i) :
    (∑ i, w i*shared i) ≤ ∑ i, w i*best i := by
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (wins i) (pos i)

theorem cycle :
    ((1:ℝ)/4)*(3/20)/(1/4+3/20) * (6/5) * (-3/4-5/4) = -9/40 ∧
    (3:ℝ)/5 * (1-7/4)/2 = -9/40 := by norm_num

theorem two_places (k d : ℝ) :
    ((1:ℝ)+1)*(k+d)/2 + (1-1)*(k-d)/2 = d+k ∧
    ((k+d)^2+(k-d)^2)/2 = d^2+k^2 := by
  constructor <;> ring

theorem endpoint_bias (k t : ℝ) :
    (k*(1-1)+k*(1-(-1))+(-k)*((-1)-1)+(-k)*((-1)-(-1)))/4*(-1/t) =
    -k/t := by ring

theorem delayed :
    ((1:ℝ)/2)/(1+1/2) = 1/3 ∧
    (1:ℝ)/(1+1) - (1/2)/(1+1/2) = 1/6 ∧
    (2:ℝ)/3 * (2/3) * (1/2) = 2/9 := by norm_num

end
end ActorTrace
