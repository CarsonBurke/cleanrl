import BamdpBentBody
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.Calculus.FDeriv.Comp

/-!
# How long a departure's credit lasts is the body's to say

**A side result, not the Bayes-adaptive problem:** no prior, no belief, no worth of finding out.

`BamdpBentBody`: what a departure brings comes later, through the weights. To credit it there the agent carries `z`, how far earlier spread moved the weights, and pays each later slope along it. In the reader's runs `z` was let fade by .99 a stretch, a number set by hand. Here is what the life itself asks for.

The weights follow the mean of their steps, `x' = x + η e^l d x`, `d` the slope of the return `R`, `l` the log of the spread, held through the life. Noise in the steps is left out.

* `slope`: the slope in `l` of what `n` stretches bring is the sum of `d x · z`, less the price, where `z` starts at nought and goes to `z + η e^l (d x + d' x z)`. So `z` grows by the step and is drawn back by the bend `d'` at the weights, each way at its own pace. No fading is chosen.
* `one_way`: with bend `h` that way, `z' = (1 - η e^l h) z + step`: credit lasts `1 / (η u h)` stretches, as long as the weights take to arrive.
* `set_well`: `D` ways, each off by `m`, bend `h`, `T` stretches: at `u = m / √(η h T)` learning and price together lose at most `D m √(h T / η)`.

**Reading.** In 64 weights and 3,000 stretches of 32 acts (16 lives, spread moved as it goes, begun at .001 / .01 / .1) the loss for each weight was, with the body's own drawing back, 51.0 / 35.7 / 30.1 with one bend, 51.3 / 40.6 / 37.5 with bends from .05 to 2. The best fixed fading of three (.9, .99, 1) did as well in the first and was up to 2 better in the second, not told apart from noise. So what is gained is a number less to choose, not return.

## Limits

* The runs were told the true bend. An agent has to get `d' x z` from its own draws or a critic, and the noise of that isn't counted.
* Noise in the steps is left out of `slope`. It costs too, and more with a larger spread.
* `slope` is for a spread held through the life. Moving it as one goes is another thing, and only the runs did it.
* What the slope of a life asks is still only what small steps reach.
-/

namespace BamdpOwnFade

open Finset
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The weights, by the mean of their steps. -/
noncomputable def path (η : ℝ) (d : E → E) (x₀ : E) (l : ℝ) : ℕ → E
  | 0 => x₀
  | t + 1 => path η d x₀ l t + (η * Real.exp l) • d (path η d x₀ l t)

/-- What is carried: how the spread moved the weights. -/
noncomputable def carried (η : ℝ) (d : E → E) (d' : E → E →L[ℝ] E) (x₀ : E) (l : ℝ) : ℕ → E
  | 0 => 0
  | t + 1 => carried η d d' x₀ l t + (η * Real.exp l) •
      (d (path η d x₀ l t) + d' (path η d x₀ l t) (carried η d d' x₀ l t))

variable {η : ℝ} {d : E → E} {d' : E → E →L[ℝ] E} {x₀ : E}

/-- What is carried is how the weights lean on the spread. -/
theorem path_deriv (hd : ∀ x, HasFDerivAt d (d' x) x) (l : ℝ) (t : ℕ) :
    HasDerivAt (fun l => path η d x₀ l t) (carried η d d' x₀ l t) l := by
  induction t with
  | zero => exact hasDerivAt_const l x₀
  | succ t ih =>
    have h1 : HasDerivAt (fun l => d (path η d x₀ l t))
        (d' (path η d x₀ l t) (carried η d d' x₀ l t)) l :=
      (hd (path η d x₀ l t)).comp_hasDerivAt l ih
    have h2 : HasDerivAt (fun l => η * Real.exp l) (η * Real.exp l) l :=
      (Real.hasDerivAt_exp l).const_mul η
    have h3 := ih.add (h2.smul h1)
    have e : carried η d d' x₀ l (t + 1) = carried η d d' x₀ l t
        + ((η * Real.exp l) • d' (path η d x₀ l t) (carried η d d' x₀ l t)
          + (η * Real.exp l) • d (path η d x₀ l t)) := by
      rw [carried, smul_add, add_comm ((η * Real.exp l) • d _)]
    rw [e]
    exact h3

/-- **The slope of a life in its spread**: later slopes along what is carried, less the price `k e^l` a stretch. -/
theorem slope {R : E → ℝ} (hR : ∀ x, HasFDerivAt R (innerSL ℝ (d x)) x)
    (hd : ∀ x, HasFDerivAt d (d' x) x) (k l : ℝ) (n : ℕ) :
    HasDerivAt (fun l => ∑ t ∈ range n, (R (path η d x₀ l t) - k * Real.exp l))
      (∑ t ∈ range n, (⟪d (path η d x₀ l t), carried η d d' x₀ l t⟫ - k * Real.exp l)) l := by
  refine HasDerivAt.fun_sum fun t _ => ?_
  have h1 := hR (path η d x₀ l t)
  have h := h1.comp_hasDerivAt l (path_deriv (η := η) (x₀ := x₀) hd l t)
  rw [innerSL_apply_apply] at h
  exact h.sub ((Real.hasDerivAt_exp l).const_mul k)

/-- **Along a way with bend `h` the credit fades by `1 - η e^l h`.** -/
theorem one_way {v : E} {h : ℝ} (hv : ∀ x y, ⟪v, d' x y⟫ = -(h * ⟪v, y⟫)) (l : ℝ) (t : ℕ) :
    ⟪v, carried η d d' x₀ l (t + 1)⟫ = (1 - η * Real.exp l * h) * ⟪v, carried η d d' x₀ l t⟫
      + ⟪v, (η * Real.exp l) • d (path η d x₀ l t)⟫ := by
  rw [carried, inner_add_right, inner_smul_right, inner_add_right, hv, inner_smul_right]
  ring

/-- **What a spread set to the life loses at most.** -/
theorem set_well {h m T D : ℝ} (hη : 0 < η) (hh : 0 < h) (hm : 0 < m) (hD : 0 ≤ D) {n : ℕ}
    (hn : 0 < n) (hT : T = n) (small : η * (m / √(η * h * T)) * h ≤ 1) :
    ∑ t ∈ range n, D * (h * ((1 - η * (m / √(η * h * T)) * h) ^ t * m) ^ 2 / 2
      + h * (m / √(η * h * T)) / 2) ≤ D * (m * √(h * T / η)) := by
  have T0 : 0 < T := by rw [hT]; exact_mod_cast hn
  set s := √(η * h * T) with hs
  have s0 : 0 < s := Real.sqrt_pos.2 (by positivity)
  have ss : s ^ 2 = η * h * T := Real.sq_sqrt (by positivity)
  have hr : √(h * T / η) = s / η := by
    rw [show h * T / η = (s / η) ^ 2 by rw [div_pow, ss]; field_simp]
    exact Real.sqrt_sq (by positivity)
  set y := η * (m / s) * h with hy
  have y0 : 0 < y := by positivity
  have geo : ∑ t ∈ range n, (1 - y) ^ t ≤ 1 / y := by
    have g := geom_sum_mul (1 - y) n
    have p : 0 ≤ (1 - y) ^ n := pow_nonneg (by linarith) n
    rw [le_div_iff₀ y0]
    linarith
  have each : ∀ t ∈ range n, D * (h * ((1 - y) ^ t * m) ^ 2 / 2 + h * (m / s) / 2)
      ≤ D * h * m ^ 2 / 2 * (1 - y) ^ t + D * (h * (m / s) / 2) := by
    intro t _
    have p0 : 0 ≤ (1 - y) ^ t := pow_nonneg (by linarith) t
    have p1 : (1 - y) ^ t ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have p2 : ((1 - y) ^ t) ^ 2 ≤ (1 - y) ^ t := by nlinarith
    have := mul_le_mul_of_nonneg_left p2 (show 0 ≤ D * h * m ^ 2 / 2 by positivity)
    rw [mul_pow]
    linarith
  refine (sum_le_sum each).trans ?_
  rw [sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul, ← hT, hr]
  have a1 := mul_le_mul_of_nonneg_left geo (show 0 ≤ D * h * m ^ 2 / 2 by positivity)
  have a2 : D * h * m ^ 2 / 2 * (1 / y) = D * (m * (s / η)) / 2 := by rw [hy]; field_simp
  have a3 : T * (D * (h * (m / s) / 2)) = D * (m * (s / η)) / 2 := by
    field_simp
    rw [ss]; ring
  linarith

end BamdpOwnFade

#print axioms BamdpOwnFade.path_deriv
#print axioms BamdpOwnFade.slope
#print axioms BamdpOwnFade.one_way
#print axioms BamdpOwnFade.set_well
