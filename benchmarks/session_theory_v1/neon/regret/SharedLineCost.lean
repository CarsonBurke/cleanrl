import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SharedLineCost
open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Reflect unseen components for all tasks at once. Every seen row stays fixed. -/
theorem rows {I G : Type*} (x : I → E) (p r : G → E)
    (h : ∀ i g, ⟪x i,r g⟫ = 0) (i : I) (g : G) :
    ⟪x i,p g+r g⟫ = ⟪x i,p g-r g⟫ := by
  rw [inner_add_right, inner_sub_right, h, add_zero, sub_zero]

/-- At the same reading, the unseen energy is irreducible on a reflection pair. -/
theorem pair (p r m : E) :
    (‖p+r-m‖^2 + ‖p-r-m‖^2)/2 = ‖p-m‖^2 + ‖r‖^2 := by
  rw [add_sub_right_comm, sub_right_comm p r m, norm_add_sq_real, norm_sub_sq_real (p-m)]
  ring

/-- Summed excess for q outputs at equal spectrum, assuming the two
linear risk curves summed separately. -/
theorem share (q p k d : ℝ) :
    q*(p*(k+1)/2) - q*(p*(d+1)/2) = q*p*(k-d)/2 := by ring

/-- Two observations with one group multiplier give a known normal to
the line without estimating the multiplier. -/
theorem normal (u x z : E) (g : ℝ) :
    ⟪(g*⟪x,u⟫) • z - (g*⟪z,u⟫) • x,u⟫ = 0 := by
  rw [inner_sub_left, real_inner_smul_left, real_inner_smul_left]
  ring

/-- t is squared alignment, a is the step times the squared shared norm. -/
theorem product (a t : ℝ) (ht : 0 ≤ t) (ht' : t ≤ 1) :
    2/3 ≤ 1 - 2*a*t + a^2*(1+2*t) := by
  have h : 0 ≤ 1-t := by linarith
  linarith [mul_nonneg ht (sq_nonneg (3*a-1)), mul_nonneg h (sq_nonneg a)]

end SharedLineCost
#print axioms SharedLineCost.rows
#print axioms SharedLineCost.pair
#print axioms SharedLineCost.normal
#print axioms SharedLineCost.product
