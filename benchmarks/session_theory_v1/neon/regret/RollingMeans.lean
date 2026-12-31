import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The projection after one clean row. -/
namespace RollingMeans
open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- u is the normalized part of the new input perpendicular to the stored
span. d is obtained from the prediction error on that row. -/
theorem project (e m u : E) (hm : ⟪e,m⟫ = 0) (hu : ⟪u,m⟫ = 0)
    (h : ‖u‖ = 1) :
    let d := ⟪e,u⟫
    let r := e - d • u
    ⟪r,m + d • u⟫ = 0 ∧
    (∀ v : E, ⟪e,v⟫ = 0 → ⟪u,v⟫ = 0 → ⟪r,v⟫ = 0) ∧
    ‖r‖^2 = ‖e‖^2 - d^2 := by
  dsimp only
  have hz : ⟪e - ⟪e,u⟫ • u,u⟫ = 0 := by
    rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, h]
    ring
  refine ⟨?_, ?_, ?_⟩
  · rw [inner_add_right, real_inner_smul_right, hz, inner_sub_left,
        real_inner_smul_left, hu, hm]
    ring
  · intro v he hv
    rw [inner_sub_left, real_inner_smul_left, he, hv]
    ring
  · rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, h, mul_one, sq_abs,
        real_inner_smul_right]
    ring

/-- Given spherical averaging on the free space, any write which cannot
leave the enlarged span loses at least the indicated energy. -/
theorem floor (energy captured left d : ℝ) (hd : 0 < d)
    (iso : d * captured = energy) (h : energy - captured ≤ left) :
    (1 - 1/d)*energy ≤ left := by
  apply le_of_mul_le_mul_left _ hd
  rw [← mul_assoc, mul_sub, mul_one, mul_one_div_cancel (ne_of_gt hd)]
  linarith [mul_le_mul_of_nonneg_left h hd.le]

end RollingMeans
#print axioms RollingMeans.project
#print axioms RollingMeans.floor
