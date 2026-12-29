import Mathlib.Tactic
import Mathlib.LinearAlgebra.Matrix.PosDef

open Matrix

namespace RobustVolume

variable {D J : Type} [Fintype D] [DecidableEq D] [Fintype J]

/-- Sum the positive-definite Cauchy–Schwarz bound over the rows of `K`. -/
theorem row_width {A : Matrix D D ℝ} (h : A.PosDef) (K : Matrix J D ℝ) (x : D → ℝ) :
    (K *ᵥ x) ⬝ᵥ (K *ᵥ x) ≤ (K * A⁻¹ * Kᵀ).trace * (x ⬝ᵥ (A *ᵥ x)) := by
  rw [trace, Finset.sum_mul, dotProduct]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [diag_apply, Matrix.mul_assoc]
  change (K i ⬝ᵥ x) * (K i ⬝ᵥ x) ≤
    (K i ⬝ᵥ (A⁻¹ *ᵥ K i)) * (x ⬝ᵥ (A *ᵥ x))
  have hrow : A *ᵥ (A⁻¹ *ᵥ K i) = K i := by
    rw [mulVec_mulVec, A.mul_nonsing_inv (A.isUnit_iff_isUnit_det.mp h.isUnit), one_mulVec]
  rw [dotProduct_comm (K i) x, dotProduct_comm (K i) (A⁻¹ *ᵥ K i),
    mul_comm ((A⁻¹ *ᵥ K i) ⬝ᵥ K i)]
  simpa only [star_trivial, hrow] using h.star_dotProduct_mulVec_mul_le x (A⁻¹ *ᵥ K i)

#print axioms row_width

end RobustVolume
