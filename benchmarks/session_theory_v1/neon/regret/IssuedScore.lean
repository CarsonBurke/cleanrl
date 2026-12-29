import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Projection.Basic

/-!
# The least error coefficient for a shared write

Let E be the space of square-integrable act contrasts along a given course,
with squared norm the sum of their expected squares. The map R takes a
parameter change to the scores of the commands it changes, including
effects through later writes. It may have a kernel. The same parameter
change is applied throughout the course.

The normal equations for the critic error e ask for a representative u of
its projection. In coordinates they read I u = b, with I = R* R, b = R* e.
The charge below is bᵀ I† b. It is defined without choosing an inverse.

For a finite change, d may be the increments of its trajectory likelihood
ratio. The final bound needs only the two normal equations. It is useful
for finite gain comparisons when the likelihood ratio is square integrable.
-/

namespace IssuedScore
noncomputable section
open scoped RealInnerProductSpace

variable {U E : Type*} [AddCommGroup U] [Module ℝ U]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def fits (R : U →ₗ[ℝ] E) (e : E) (u : U) : Prop :=
  ∀ v, ⟪R v, e⟫ = ⟪R v, R u⟫

/-- This includes every score map with finite-dimensional range. -/
theorem exists_fit (R : U →ₗ[ℝ] E) [R.range.HasOrthogonalProjection] (e : E) :
    ∃ u, fits R e u := by
  obtain ⟨p, ⟨u, rfl⟩, hp⟩ :=
    Submodule.HasOrthogonalProjection.exists_orthogonal (K := R.range) e
  refine ⟨u, fun v => ?_⟩
  have h := hp (R v) (LinearMap.mem_range_self R v)
  rwa [inner_sub_right, sub_eq_zero] at h

variable {R : U →ₗ[ℝ] E} {e d : E} {u v : U}

theorem residual_energy (hu : fits R e u) :
    ‖e - R u‖^2 = ‖e‖^2 - ‖R u‖^2 := by
  rw [norm_sub_sq_real, real_inner_comm, hu u, real_inner_self_eq_norm_sq]
  ring

theorem le_full (hu : fits R e u) : ‖R u‖^2 ≤ ‖e‖^2 :=
  sub_nonneg.mp ((residual_energy hu) ▸ sq_nonneg ‖e - R u‖)

theorem controls (hu : fits R e u) (a : U) :
    ⟪R a, e⟫^2 ≤ ‖R a‖^2 * ‖R u‖^2 := by
  rw [hu a, pow_two]
  simpa only [real_inner_self_eq_norm_sq] using real_inner_mul_inner_self_le (R a) (R u)

/-- Sharp even for a singular score map, including a map identically zero. -/
theorem least (hu : fits R e u) :
    IsLeast {c : ℝ | 0 ≤ c ∧ ∀ a, ⟪R a, e⟫^2 ≤ ‖R a‖^2 * c} (‖R u‖^2) := by
  refine ⟨⟨sq_nonneg _, controls hu⟩, ?_⟩
  intro c hc
  rcases (sq_nonneg ‖R u‖).eq_or_lt with h | h
  · exact le_trans h.ge hc.1
  · have a := hc.2 u
    rw [hu u, real_inner_self_eq_norm_sq, pow_two (‖R u‖^2)] at a
    exact le_of_mul_le_mul_left a h

/-- Exact gain in the squared-error projection problem. Every other
available correction loses its squared distance from the projected one. -/
theorem attainable (hu : fits R e u) (a : U) :
    ‖e‖^2 - ‖e - R a‖^2 = ‖R u‖^2 - ‖R u - R a‖^2 := by
  rw [norm_sub_sq_real, norm_sub_sq_real, real_inner_comm (R a) e, hu a, real_inner_comm (R u) (R a)]
  ring

/-- A finite change can see the part of the critic error that all small
writes miss. Only the orthogonal part of the finite change can do this. -/
theorem finite_change (hu : fits R e u) (hv : fits R d v) :
    (⟪e, d⟫ - ⟪R u, R v⟫)^2 ≤
      (‖e‖^2 - ‖R u‖^2) * (‖d‖^2 - ‖R v‖^2) := by
  have pair : ⟪e - R u, d - R v⟫ = ⟪e, d⟫ - ⟪R u, R v⟫ := by
    rw [inner_sub_left, inner_sub_right, inner_sub_right, hv u, real_inner_comm (R v) e,
      hu v, real_inner_comm (R u) (R v)]
    ring
  rw [← pair, ← residual_energy hu, ← residual_energy hv, pow_two]
  simpa only [real_inner_self_eq_norm_sq] using real_inner_mul_inner_self_le (e - R u) (d - R v)

end
end IssuedScore

#print axioms IssuedScore.exists_fit
#print axioms IssuedScore.le_full
#print axioms IssuedScore.least
#print axioms IssuedScore.attainable
#print axioms IssuedScore.finite_change
