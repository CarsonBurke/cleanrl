import BamdpTurnByTurn

/-!
# Slopes from a critic of values, and no pay for what was foreseen

`BamdpTurnByTurn` asks a critic for slopes. Learning slopes from the next turn's slopes can run away in one body, even one that contracts over a life, on data where learning
values from the next turn's values does not (reviewer). So learn the worth, and take its slope.

* `near_in_slope`: where the worth and the critic are within `δ`, and their difference bends by at most `H`, their slopes are within `2 √(δ H)`. The way may lie in the place, the
  readout or the doubt.
* `foreseen`: any slope by the readout that was fixed before the landing may be taken off from the pull, whose mean stays, as surprises have mean nought. With `G₀` the slope before the
  landing, what is left, `G - G₀`, is what the landing changed. Without this one turn's pull at a small act is mostly noise, of size `P Gᵀ z / √v` (reviewer; it cut the noise of whole
  lives by up to 2.4 times, elsewhere by a tenth).

Limits. `near` must hold along a whole stretch of the way, about `√(δ/H)` long, and not only where the agent has been: values met at single points say nothing across them. At a corner `H` has no
bound. The mean is over the belief.
-/

namespace BamdpFromValues

open Finset Matrix BamdpWayBack BamdpTurnByTurn

/-- **Near in value and smooth is near in slope.** `e` is what a critic has wrong along some way, `g` its slope at `0`, `H` the most that it bends. -/
theorem near_in_slope {e : ℝ → ℝ} {g δ H : ℝ} (hH : 0 < H) (near : ∀ s, |e s| ≤ δ)
    (bend : ∀ s, e 0 + g * s - H / 2 * s ^ 2 ≤ e s) : |g| ≤ 2 * √(δ * H) := by
  have q : ∀ s : ℝ, 0 ≤ H / 2 * (s * s) + -g * s + 2 * δ := fun s => by
    have a := abs_le.1 (near s)
    have b := abs_le.1 (near 0)
    nlinarith [bend s]
  have d := discrim_le_zero q
  have δ0 : 0 ≤ δ := (abs_nonneg _).trans (near 0)
  rw [discrim] at d
  have : g ^ 2 ≤ (2 * √(δ * H)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (mul_nonneg δ0 hH.le)]; nlinarith
  exact abs_le_of_sq_le_sq this (by positivity)

variable {o k ι O : Type*} [Fintype o] [Fintype k] [Fintype ι] [Fintype O]
variable (A : Agent o k ι) (v : ℝ) (p : O → ℝ) (z : O → o → ℝ)

omit [Fintype O] in
/-- The weights' pull moves with the pull on the key by the key's own slope, whatever the landing. -/
theorem pull_moves (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) {P : Matrix k k ℝ} (psd : P.PosSemidef) (u : ι → ℝ) (y : o → ℝ)
    (φ ψ : k → ℝ) (u' : ι → ℝ) :
    ((A.pull n x M P u y φ).2.2.2 - (A.pull n x M P u y ψ).2.2.2) ⬝ᵥ u' = (φ - ψ) ⬝ᵥ A.dkey n x M P u 0 0 0 u' := by
  have a := A.pulls n x M P u y φ 0 0 0 u' 0 psd
  have b := A.pulls n x M P u y ψ 0 0 0 u' 0 psd
  simp only [on_zero, dotProduct_zero, zero_add, add_zero] at a b
  rw [sub_dotProduct, sub_dotProduct]
  linear_combination b - a

/-- **What was foreseen teaches nothing**: a slope by the readout that was fixed before the landing may be taken off, as surprises have mean nought. -/
theorem foreseen (mean : ∑ w, p w • z w = 0) (n : ℕ) (x : o → ℝ) (M : Matrix o k ℝ) {P : Matrix k k ℝ} (psd : P.PosSemidef)
    (u : ι → ℝ) (r : O → Slopes o k) (G₀ : Matrix o k ℝ) :
    ∑ w, p w • (turn A v n x M P u (z w) ((r w).1, (r w).2.1 - G₀, (r w).2.2)).2
      = ∑ w, p w • (turn A v n x M P u (z w) (r w)).2 := by
  classical
  rw [← sub_eq_zero, ← sum_sub_distrib]
  have key : ∀ w u', ((turn A v n x M P u (z w) ((r w).1, (r w).2.1 - G₀, (r w).2.2)).2 - (turn A v n x M P u (z w) (r w)).2) ⬝ᵥ u'
      = -(z w ⬝ᵥ G₀ *ᵥ ((wide v P (A.key n x M P u))⁻¹ • left v P (A.key n x M P u) *ᵥ A.dkey n x M P u 0 0 0 u')) := fun w u' => by
    rw [turn, turn, pull_moves A n x M psd]
    simp only [onKey, back, vecMul_sub, sub_vecMul, add_sub_add_left_eq_sub, ← smul_sub, smul_dotProduct, sub_dotProduct,
      dotProduct_mulVec, mulVec_smul, dotProduct_smul, smul_eq_mul]
    ring
  refine dotProduct_eq_zero_iff.1 fun u' => ?_
  rw [sum_dotProduct]
  simp only [← smul_sub, smul_dotProduct, key]
  rw [← neg_eq_zero, ← sum_neg_distrib]
  have : ∀ a : o → ℝ, ∑ w, p w • (z w ⬝ᵥ a) = 0 := fun a => by
    simp only [← smul_dotProduct, ← sum_dotProduct, mean, zero_dotProduct]
  simpa [smul_neg] using this _

#print axioms near_in_slope
#print axioms foreseen

end BamdpFromValues
