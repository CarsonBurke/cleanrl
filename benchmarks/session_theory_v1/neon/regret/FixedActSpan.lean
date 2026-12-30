import SmallMemoryPay

/-! A common linear row space makes any witnessed identity of tight acts
transfer to all reached rows in the span. The witness is evaluated on
features, so no laws at new places are needed. -/
namespace FixedActSpan
open Finset

variable {I X A : Type*} [Fintype I]

/-- u is the same combination of earlier features for all acts.
For a fixed candidate, old and current are its actual one-step slacks. -/
theorem tight (u : I → ℝ) (x : X) (old : I → A → ℝ)
    (current : A → ℝ) (witness : X → A → ℝ)
    (identity : ∀ y, ∃ a, witness y a = 0)
    (actual : ∀ a, current a = ∑ i, u i * old i a)
    (matched : ∀ a, witness x a = ∑ i, u i * old i a) :
    ∃ a, current a = 0 := by
  obtain ⟨a, ha⟩ := identity x
  exact ⟨a, (actual a).trans ((matched a).symm.trans ha)⟩

/-- For a Gaussian conditional increment z with the specified moments,
the raw second moment of the weights is a martingale. -/
theorem quadratic (w z v : I → ℝ) (x y C C' : ℝ)
    (mass : ∑ i, w i = 1) (hz : ∑ i, w i * z i = 0)
    (hv : ∑ i, w i * v i = 0)
    (cross : ∑ i, w i * z i * v i = C-C') :
    ∑ i, w i * ((x+z i)*(y+v i)+C') = x*y+C := by
  calc
    _ = ∑ i, (w i * (x*y+C') + w i * z i * y + w i * v i * x +
          w i * z i * v i) := by
            apply sum_congr rfl
            intro i _
            ring
    _ = x*y+C := by
      simp only [sum_add_distrib, ← sum_mul, mass, hz, hv, cross]
      ring

/-- The maximum of the two affine sign rewards disagrees at zero
with the unique affine fit at the two endpoints. -/
theorem kink (b m : ℝ) (left : b-m = 1) (right : b+m = 1) :
    b ≠ 1/2 := by linarith

end FixedActSpan
#print axioms FixedActSpan.tight
#print axioms FixedActSpan.quadratic
#print axioms FixedActSpan.kink
