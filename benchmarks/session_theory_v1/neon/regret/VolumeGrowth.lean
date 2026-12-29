import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.MeanInequalities
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Tactic

/-!
# Determinant bounds for a positive definite matrix and a block of rows

The matrix determinant lemma reduces a block update to the product of
one plus each eigenvalue of a positive semidefinite matrix. Retaining
the constant and linear terms bounds the growth from below. AM–GM bounds
the final determinant from above using only its trace and dimension.
-/

namespace RobustVolume

open Finset Matrix

private lemma linear_terms {J : Type} [DecidableEq J] (z : J → ℝ) (hz : ∀ j, 0 ≤ z j)
    (s : Finset J) : 1 + ∑ j ∈ s, z j ≤ ∏ j ∈ s, (1 + z j) := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert j s hj ih =>
    rw [sum_insert hj, prod_insert hj]
    calc
      _ ≤ (1 + z j) * (1 + ∑ i ∈ s, z i) := by
        have hs : 0 ≤ ∑ i ∈ s, z i := sum_nonneg fun i _ => hz i
        linarith only [mul_nonneg (hz j) hs]
      _ ≤ _ := mul_le_mul_of_nonneg_left ih (add_nonneg zero_le_one (hz j))

private lemma shifted_det {J : Type} [Fintype J] [DecidableEq J]
    {B : Matrix J J ℝ} (h : B.IsHermitian) :
    (1 + B).det = ∏ j, (1 + h.eigenvalues j) := by
  let U := Unitary.conjStarAlgAut ℝ _ h.eigenvectorUnitary
  have he : 1 + B = U (1 + diagonal (RCLike.ofReal ∘ h.eigenvalues)) := by
    rw [map_add, map_one, ← h.spectral_theorem]
  rw [he]
  unfold U
  rw [Unitary.conjStarAlgAut_apply, det_mul, det_mul, mul_right_comm, ← det_mul,
    Unitary.mul_star_self_of_mem h.eigenvectorUnitary.property, det_one, one_mul,
    ← diagonal_one, diagonal_add, det_diagonal]
  simp

/-- A block of any number of rows, including the empty block. -/
theorem det_growth {D J : Type} [Fintype D] [DecidableEq D] [Nonempty D]
    [Fintype J] [DecidableEq J] {A : Matrix D D ℝ} (h : A.PosDef) (K : Matrix J D ℝ) :
    A.det * (1 + (K * A⁻¹ * Kᵀ).trace) ≤ (A + Kᵀ * K).det := by
  have hp : (K * A⁻¹ * Kᵀ).PosSemidef := by
    simpa only [conjTranspose_eq_transpose_of_trivial] using
      h.inv.posSemidef.mul_mul_conjTranspose_same K
  rw [det_add_mul _ _ (isUnit_iff_ne_zero.mpr h.det_pos.ne')]
  apply mul_le_mul_of_nonneg_left _ h.det_pos.le
  rw [hp.1.trace_eq_sum_eigenvalues, shifted_det hp.1]
  simpa using linear_terms _ hp.eigenvalues_nonneg univ

/-- AM–GM for the positive eigenvalues of A. -/
theorem det_upper {D : Type} [Fintype D] [DecidableEq D] [Nonempty D]
    {A : Matrix D D ℝ} (h : A.PosDef) :
    A.det ≤ (A.trace / (Fintype.card D : ℝ)) ^ Fintype.card D := by
  have hd : 0 < (Fintype.card D : ℝ) := by positivity
  have hm := Real.geom_mean_le_arith_mean univ (fun _ : D => 1) h.1.eigenvalues
    (fun _ _ => zero_le_one) (by simpa using hd) (fun i _ => (h.eigenvalues_pos i).le)
  have hg : A.det ^ ((Fintype.card D : ℝ)⁻¹) ≤ A.trace / (Fintype.card D : ℝ) := by
    rw [h.1.det_eq_prod_eigenvalues, h.1.trace_eq_sum_eigenvalues]
    simpa using hm
  have hp := pow_le_pow_left₀ (Real.rpow_nonneg h.det_pos.le _) hg (Fintype.card D)
  rwa [Real.rpow_inv_natCast_pow h.det_pos.le Fintype.card_ne_zero] at hp

#print axioms det_growth
#print axioms det_upper

end RobustVolume
