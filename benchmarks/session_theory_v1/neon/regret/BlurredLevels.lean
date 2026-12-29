import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Orthonormal

/-!
# The part of a level error that can affect a noisy command

Take E to be real L² given the history before an act. Let e be the
centered error of a level forecast. Let z be the independent standard
normal command noises, and r the likelihood ratio of a supplied change
of command mean, minus one. Clipping occurs after adding the noise.

For a shift d with fixed noise scale σ, the Gaussian likelihood identity
gives ‖r‖² = exp(‖d‖²/σ²) − 1 and ⟪zᵢ,r⟫ = dᵢ/σ. If the error depends
on the mean only through the issued act, differentiating the density
gives ⟪zᵢ,e⟫ = σ gᵢ where g is the derivative of the averaged error.
Those identities are hypotheses here. The proof uses orthogonal
projections, without differentiating a physical transition.

This controls a supplied change at the given place. A single outcome
at that place does not reveal the conditional level variance.
-/

open Finset
open scoped RealInnerProductSpace

namespace BlurredLevels
noncomputable section

variable {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype ι]
  {z : ι → E}

def rest (z : ι → E) (x : E) := x - ∑ i, ⟪z i, x⟫ • z i

theorem orth (h : Orthonormal ℝ z) (x : E) (i : ι) :
    ⟪z i, rest z x⟫ = 0 := by
  rw [rest, inner_sub_right, h.inner_right_fintype, sub_self]

theorem leftover (h : Orthonormal ℝ z) (x y : E) :
    ⟪rest z x, rest z y⟫ = ⟪x, y⟫ - ∑ i, ⟪z i, x⟫ * ⟪z i, y⟫ := by
  have first : ⟪rest z x, rest z y⟫ = ⟪x, rest z y⟫ := by
    change ⟪x - ∑ i, ⟪z i, x⟫ • z i, rest z y⟫ = _
    rw [inner_sub_left, sum_inner]
    simp only [real_inner_smul_left, orth h, mul_zero, sum_const_zero, sub_zero]
  rw [first, rest, inner_sub_right, inner_sum]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [real_inner_smul_right, real_inner_comm x (z i), mul_comm]

theorem remaining_power (h : Orthonormal ℝ z) (x : E) :
    ‖rest z x‖^2 = ‖x‖^2 - ∑ i, ⟪z i, x⟫^2 := by
  simpa only [real_inner_self_eq_norm_sq, pow_two] using leftover h x x

theorem slope_budget (h : Orthonormal ℝ z) (e : E) (g : ι → ℝ) (σ : ℝ)
    (score : ∀ i, ⟪z i, e⟫ = σ * g i) :
    σ^2 * (∑ i, (g i)^2) ≤ ‖e‖^2 := by
  have eq := remaining_power h e
  simp only [score, mul_pow, ← mul_sum] at eq
  linarith [sq_nonneg ‖rest z e‖]

/-- Subtract the scores from both the level error and the centered
likelihood ratio. The two remaining energies pay for the finite change
beyond the linear term. -/
theorem residual_bound (h : Orthonormal ℝ z) (e r : E) :
    (⟪e, r⟫ - ∑ i, ⟪z i, e⟫ * ⟪z i, r⟫)^2 ≤
      (‖e‖^2 - ∑ i, ⟪z i, e⟫^2) * (‖r‖^2 - ∑ i, ⟪z i, r⟫^2) := by
  rw [← leftover h, ← remaining_power h, ← remaining_power h, pow_two]
  simpa only [real_inner_self_eq_norm_sq] using
    real_inner_mul_inner_self_le (rest z e) (rest z r)

theorem finite_move (h : Orthonormal ℝ z) (e r : E) (g d : ι → ℝ)
    {σ a : ℝ} (pos : 0 < σ)
    (score : ∀ i, ⟪z i, e⟫ = σ * g i)
    (shift : ∀ i, ⟪z i, r⟫ = d i / σ)
    (size : ∑ i, (d i / σ)^2 = a)
    (ratio : ‖r‖^2 = Real.exp a - 1) :
    (⟪e, r⟫ - ∑ i, g i * d i)^2 ≤
      (‖e‖^2 - σ^2 * ∑ i, (g i)^2) * (Real.exp a - 1 - a) := by
  have linear (i : ι) : ⟪z i, e⟫ * ⟪z i, r⟫ = g i * d i := by
    rw [score, shift]
    field_simp
  have ratio_part : ∑ i, ⟪z i, r⟫^2 = a := by simpa only [shift] using size
  have level_part : ∑ i, ⟪z i, e⟫^2 = σ^2 * ∑ i, (g i)^2 := by
    simp only [score, mul_pow, mul_sum]
  simpa only [linear, level_part, ratio_part, ratio] using residual_bound h e r

/-- The projection bound is sharp even after subtracting the linear
term. With no clipping the level error can equal the centered ratio. -/
theorem sharp (r : E) :
    (⟪r, r⟫ - ∑ i, ⟪z i, r⟫ * ⟪z i, r⟫)^2 =
      (‖r‖^2 - ∑ i, ⟪z i, r⟫^2) * (‖r‖^2 - ∑ i, ⟪z i, r⟫^2) := by
  simp only [real_inner_self_eq_norm_sq, pow_two]

end
end BlurredLevels

#print axioms BlurredLevels.leftover
#print axioms BlurredLevels.slope_budget
#print axioms BlurredLevels.residual_bound
#print axioms BlurredLevels.finite_move
#print axioms BlurredLevels.sharp
