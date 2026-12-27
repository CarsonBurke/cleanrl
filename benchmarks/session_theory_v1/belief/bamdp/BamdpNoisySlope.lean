import BamdpInRatio
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series

/-!
# Noise in the slope: harmless to looking if it shrinks with the spread

`BamdpInRatio` has exact slopes. A slope read from draws is noisy, and the pull back from the edge is only of the order of `u`, what is shown. Noise that doesn't shrink with `u` drowns it there.

* `rare`: let `h` be anything whose `e^{-θ h}` doesn't grow in the mean at a step, between `L` and `M`. Then the chance of falling from `h x` to `L` before being back at `M` is at most `e^{-θ (h x - L)}`, for however many steps.
* `shrinking`: let a step move `h` up by at least `k u` and then by a fair toss `z` either way, with `z² ≤ s² u`. Then this holds with `θ = 2 k / s²`. `h` is to be the log spread, or that less what use still lacks, as in `BamdpInRatio`.

**Reading.** So noise of the order of the spread itself, `√u`, makes deep falls exponentially rare, and a smaller step makes them rarer: with step `η` both `k` and `s` go as `η`, and `θ` as `1 / η`. With a noise `s₀` that stays as spread shrinks the bound holds only while `u` is well above `η s₀² / (2 k₀)` (by hand); below, the log spread is nearly a free walk and may stay down for as long as one likes.

What noise is it, for a Gaussian head? Whatever in the signal doesn't shrink with THIS act's spread: the rest of the return, the draws of other acts, a baseline off for the state. In small cases (batches of 256) the noise in the slope went as `u` to the .03 read from returns. With one act, one state and the TRUE worth it went as `u` to the .51 by the same formula. With a second act of a set spread, .14 by the formula and .51 through the act. So the slope through the act of the true worth has none of it. A worth LEARNED need not help: fitted by least squares to the same returns, with the draw's square among what it is fitted on, it gives the very same slope as the returns.

## Limits

* `pull` is asked for. For a flow `BamdpInRatio` has it; for steps of a size, with use moving and itself noisy, it isn't shown here. Fair two-way tosses only.
* From a place well below `M` it bounds how much deeper it goes, not how long the way back is.
* A learned worth of acts can be wrong, and wrong the same way in every draw. That is no noise, and isn't here: `BamdpCriticDriesUp`.
* Ways that share a use can still be lost with exact slopes: see THEORY.md.
-/

namespace Bamdp
namespace NoisySlope

open Finset

variable {X Ω : Type*} [Fintype Ω]

/-- The chance to be at or below `L` within `n` steps, before being back at `M`. -/
noncomputable def falls (p : Ω → ℝ) (next : X → Ω → X) (h : X → ℝ) (L M : ℝ) : ℕ → X → ℝ
  | 0, x => if h x ≤ L then 1 else 0
  | n + 1, x => if h x ≤ L then 1 else if M ≤ h x then 0 else ∑ o, p o * falls p next h L M n (next x o)

/-- **Deep falls are rare**, by whatever is worn down in the mean. -/
theorem rare {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) {next : X → Ω → X} {h : X → ℝ} {L M θ : ℝ} (θ0 : 0 ≤ θ)
    (worn : ∀ x, L < h x → h x < M → ∑ o, p o * Real.exp (-(θ * (h (next x o) - h x))) ≤ 1) (n : ℕ) (x : X) :
    falls p next h L M n x ≤ Real.exp (-(θ * (h x - L))) := by
  have deep : ∀ y, h y ≤ L → 1 ≤ Real.exp (-(θ * (h y - L))) := fun y hy => Real.one_le_exp (by nlinarith)
  induction n generalizing x with
  | zero =>
    unfold falls
    split_ifs with a
    · exact deep x a
    · positivity
  | succ n ih =>
    unfold falls
    split_ifs with a c
    · exact deep x a
    · positivity
    · calc ∑ o, p o * falls p next h L M n (next x o) ≤ ∑ o, p o * Real.exp (-(θ * (h (next x o) - L))) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _) (p0 o)
        _ = Real.exp (-(θ * (h x - L))) * ∑ o, p o * Real.exp (-(θ * (h (next x o) - h x))) := by
          rw [mul_sum]
          refine sum_congr rfl fun o _ => ?_
          rw [mul_left_comm, ← Real.exp_add]; congr 2; ring
        _ ≤ Real.exp (-(θ * (h x - L))) * 1 := mul_le_mul_of_nonneg_left (worn x (not_le.1 a) (not_le.1 c)) (Real.exp_pos _).le
        _ = _ := mul_one _

/-- One step: a pull up of at least `k u`, and a fair toss of size `z`, with `z² ≤ s² u`. -/
theorem worn {θ k s u z d : ℝ} (θ0 : 0 ≤ θ) (u0 : 0 ≤ u) (hd : k * u ≤ d) (hz : z ^ 2 ≤ s ^ 2 * u) (hθ : θ * s ^ 2 ≤ 2 * k) :
    1 / 2 * Real.exp (-(θ * (d + z))) + 1 / 2 * Real.exp (-(θ * (d - z))) ≤ 1 := by
  have e : 1 / 2 * Real.exp (-(θ * (d + z))) + 1 / 2 * Real.exp (-(θ * (d - z))) = Real.exp (-(θ * d)) * Real.cosh (θ * z) := by
    rw [Real.cosh_eq, show -(θ * (d + z)) = -(θ * d) + -(θ * z) by ring, show -(θ * (d - z)) = -(θ * d) + θ * z by ring, Real.exp_add, Real.exp_add]; ring
  rw [e]
  refine (mul_le_mul_of_nonneg_left (Real.cosh_le_exp_half_sq _) (Real.exp_pos _).le).trans ?_
  rw [← Real.exp_add]
  refine Real.exp_le_one_iff.2 ?_
  have h1 := mul_le_mul_of_nonneg_left hd θ0
  have h2 := mul_le_mul_of_nonneg_left hz (sq_nonneg θ)
  have h3 := mul_le_mul_of_nonneg_right hθ (mul_nonneg θ0 u0)
  nlinarith

/-- **Noise that shrinks with the spread.** -/
theorem shrinking {next : X → Bool → X} {h u d z : X → ℝ} {L M k s : ℝ} (k0 : 0 ≤ k) (s0 : 0 < s)
    (up : ∀ x, h (next x true) = h x + (d x + z x)) (down : ∀ x, h (next x false) = h x + (d x - z x))
    (u0 : ∀ x, 0 ≤ u x) (pull : ∀ x, L < h x → h x < M → k * u x ≤ d x) (toss : ∀ x, L < h x → h x < M → z x ^ 2 ≤ s ^ 2 * u x) (n : ℕ) (x : X) :
    falls (fun _ : Bool => (1 / 2 : ℝ)) next h L M n x ≤ Real.exp (-(2 * k / s ^ 2 * (h x - L))) := by
  refine rare (fun _ => by norm_num) (by positivity) (fun y hl hm => ?_) n x
  have := worn (θ := 2 * k / s ^ 2) (by positivity) (u0 y) (pull y hl hm) (toss y hl hm) (by field_simp; rfl)
  simpa [up, down] using this

end NoisySlope
end Bamdp
#print axioms Bamdp.NoisySlope.rare
#print axioms Bamdp.NoisySlope.worn
#print axioms Bamdp.NoisySlope.shrinking
