import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# When a one-sided write cannot be a conditional mean

Use the real inner product of centered square-integrable random variables.
Two consecutive places have true held values U and V. The observed pays
X and Y have conditional means U − V and V given these values. Only three
implied cross moments enter the proof. The learner reports A and B after
solving the ridge-penalized one-sided equations on the two rows.

Any posterior means given the rows must give orthogonal forecast errors
against all row-measurable tests, including the other reported coordinate.
The proof uses only those two tests. It also gives a quantitative lower
bound on distance to any pair that passes them.

## General existence test (paper proof)

Fix a real matrix D of full column rank. Center all quantities and require
finite second moments, nonsingular prior covariance Σ, and E[y | v] = Dv.
Allow arbitrary noise covariance. A linear report Wy is E[v | y] for some
such law iff B = WD is real diagonalizable with spectrum in (0,1].

Indeed, BΣ = Cov(Wy,v) = Cov(Wy) lies between zero and Σ. It is
positive definite since Cov(Wy,y) = Σ Dᵀ has full row rank. Thus
Σ^(-1/2) B Σ^(1/2) is symmetric positive definite and bounded by I.

Conversely take B = S Λ S⁻¹. Use independent centered Gaussian b, ξ, n
with covariances I, Λ⁻¹ − I, and the orthogonal projector onto ker W.
Let v = Sb and y = DS(b + ξ) + n. The observation determines b + ξ
and n separately because range D and ker W are complementary. Gaussian
conditioning gives E[v | y] = S Λ(b + ξ) = Wy. Unit eigenvalues allow
exact readings. For a prescribed Σ the criterion is 0 < BΣ = ΣBᵀ ≤ Σ.
Choose the columns of S to be Σ^(1/2) times orthonormal eigenvectors of
Σ^(-1/2) B Σ^(1/2), so S Sᵀ = Σ. The construction gives one law, with
no uniqueness or physical interpretation implied.

A design chosen using the row outcomes
must separately justify the conditional-mean premise.
-/

namespace LessonPrior
open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {α : ℝ} {U V X Y A B : E}

structure Rows (U V X Y : E) : Prop where
  first : ⟪X,V⟫ = ⟪U - V,V⟫
  second : ⟪Y,U⟫ = ⟪V,U⟫
  last : ⟪Y,V⟫ = ⟪V,V⟫

structure OneSided (α : ℝ) (X Y A B : E) : Prop where
  first : (1 + α) • A = X + B
  last : (1 + α) • B = Y

/-- The defect is an antisymmetric cross moment. -/
theorem defect (rows : Rows U V X Y) (fit : OneSided α X Y A B) :
    (1+α)^2 * (⟪B,U⟫ - ⟪A,V⟫) = α * ‖V‖^2 := by
  have h₁ : (1+α) * ⟪A,V⟫ = ⟪U,V⟫ - ‖V‖^2 + ⟪B,V⟫ := by
    rw [← real_inner_smul_left, fit.first, inner_add_left, rows.first,
        inner_sub_left, real_inner_self_eq_norm_sq]
  have h₂ : (1+α) * ⟪B,U⟫ = ⟪U,V⟫ := by
    rw [← real_inner_smul_left, fit.last, rows.second, real_inner_comm]
  have h₃ : (1+α) * ⟪B,V⟫ = ‖V‖^2 := by
    rw [← real_inner_smul_left, fit.last, rows.last, real_inner_self_eq_norm_sq]
  linear_combination (1+α) * h₂ - (1+α) * h₁ - h₃

/-- Even if the row noise is non-Gaussian or correlated, no nontrivial
uncertainty about the second value survives these necessary conditions. -/
theorem no_prior (rows : Rows U V X Y) (fit : OneSided α X Y A B)
    (pos : 0 < α) (uncertain : V ≠ 0)
    (first : ⟪B,U-A⟫ = 0) (last : ⟪A,V-B⟫ = 0) : False := by
  rw [inner_sub_right, sub_eq_zero] at first last
  have h := defect rows fit
  rw [first, last, real_inner_comm B A, sub_self, mul_zero] at h
  exact (mul_pos pos (sq_pos_of_ne_zero (norm_ne_zero_iff.mpr uncertain))).ne h

/-- U₀, V₀ may be the true posterior means. The sum of squared distances
is multiplied by the second moment of the two reports to avoid division. -/
theorem unavoidable_error (rows : Rows U V X Y) (fit : OneSided α X Y A B)
    (U₀ V₀ : E) (first : ⟪B,U-U₀⟫ = 0) (last : ⟪A,V-V₀⟫ = 0) :
    (α * ‖V‖^2)^2 ≤ (1+α)^4 * (‖A‖^2 + ‖B‖^2) *
      (‖A-U₀‖^2 + ‖B-V₀‖^2) := by
  rw [inner_sub_right, sub_eq_zero] at first last
  have diff : ⟪B,U⟫ - ⟪A,V⟫ = ⟪A,B-V₀⟫ - ⟪B,A-U₀⟫ := by
    rw [first, last, inner_sub_right, inner_sub_right, real_inner_comm B A]
    ring
  have h := defect rows fit
  rw [diff] at h
  have c : |⟪A,B-V₀⟫ - ⟪B,A-U₀⟫| ≤ ‖A‖ * ‖B-V₀‖ + ‖B‖ * ‖A-U₀‖ :=
    le_trans (abs_sub _ _) (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))
  have sq := pow_le_pow_left₀ (abs_nonneg _) c 2
  rw [sq_abs] at sq
  have bound : (⟪A,B-V₀⟫ - ⟪B,A-U₀⟫)^2 ≤
      (‖A‖^2 + ‖B‖^2) * (‖A-U₀‖^2 + ‖B-V₀‖^2) := by
    linarith only [sq, sq_nonneg (‖A‖ * ‖A-U₀‖ - ‖B‖ * ‖B-V₀‖)]
  rw [← h, mul_pow, ← pow_mul, show 2*2 = 4 from rfl, mul_assoc ((1+α)^4)]
  exact mul_le_mul_of_nonneg_left bound (by positivity)

end LessonPrior

#print axioms LessonPrior.defect
#print axioms LessonPrior.no_prior
#print axioms LessonPrior.unavoidable_error
