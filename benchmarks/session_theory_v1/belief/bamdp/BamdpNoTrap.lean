import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# When looking comes out of the return by itself

`BamdpHeldVariation` has a trap: news costs a fixed `c`, pays only if used, and near the old way neither step pays alone. Here the old way is locally best at ACTING, so a small departure `w` costs only `a w² / 2`. What a small departure shows is of the same order, `w²`. So which is larger is settled at once, near nothing, and not over a hill.

A hidden `θ` (mean nought, mean square `τ`) is shown as `w θ + ξ`, `ξ` of mean square `v` and not going with `θ`. For `m` turns after, the agent acts by `r = s (w θ + ξ)`: `s` is how strongly it writes and uses what it saw. Each such turn pays `k θ r - b r² / 2`. Nothing else is assumed of the laws. `J w s` is the return of the life beside the old way `(0, 0)`.

* `life`: `J w s = m (k τ s w - b s² (w² τ + v) / 2) - a w² / 2`.
* `never`: if `m k² τ² ≤ a b v`, no `w`, `s` beat the old way. (For laws that are not normal, a use that is not linear might.)
* `at_once`: if `m k² τ² > a b v`, there are better ways as near to the old way as one likes, along a line.
* `no_false_top`: any place where both slopes are nought is the old way, or is a best of all THESE ways.
* `how_far`: a best way looks as far as `(w² τ + v)² = m k² τ² v / (a b)`.

So in this family there is no trap: if looking pays at all, the return itself leads away from beside the old way (at it, both slopes are nought), with no price on doubt, no bonus and no noise added for its sake, and it leads to nothing but a best way.

**Reading.**
* Whether to look is `m k² τ² / (a b v) > 1`: how long the news will serve, how much hangs on it, how little is known, how dear a departure is, and the noise. Each is in the one objective: none is set. The life must be long enough, and the return must be of the WHOLE life: over one turn, `m = 0`, looking never pays.
* A return over the life that an agent is graded on is what makes it look. An agent whose memory is wiped, or whose credit is cut before the news has served, has a smaller `m`, and may rightly find that looking doesn't pay.
* As the noise goes to nought so do the best departure and its cost (not steadily: from much noise to less, the departure first grows). Where little but the agent's own draws is random, and these it knows, small departures tell nearly all.

## Limits

* `life` holds for any mean of `θ`, but if the mean isn't nought a steady act without a look does better than these ways.
* Linear use. If `θ` is far from normal there can be a hill even so: `θ = ±10` with chance `.01` in all, else 0, `a = 1.3`, the rest 1. `never` holds, the best use of a look loses at `w = .1` and gains at `w = .5`.
* The slope out is the product of the two, `m k τ s w`: at the old way itself, both slopes are nought, and an agent has to vary in `w` and `s` TOGETHER to leave (`BamdpShapeOfVariation`), or judge the use in hindsight (`BamdpWithin`).
* One hidden number, one look, linear use, a pay that is quadratic near the old way. With several that don't touch one another the sums are apart (by hand).
* It does NOT hold where a departure costs at first order (`c |w|`, a bound, a fall), nor where use is a choice between few acts with one strictly best: there a little news is worth nothing at the order of its cost (known for long in economics, from memory: Radner and Stiglitz). Then the trap is real.
* Returns in the mean; how many lives it takes to see the slope is `BamdpHowManyLives`.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace NoTrap

variable {Ω : Type*} [Fintype Ω]

/-- The return of the life beside the old way. -/
noncomputable def J (a b k τ v m w s : ℝ) : ℝ := m * (k * τ * s * w - b * s ^ 2 * (w ^ 2 * τ + v) / 2) - a * w ^ 2 / 2

/-- **It is what the life earns.** -/
theorem life {p θ ξ : Ω → ℝ} (p1 : ∑ x, p x = 1) {τ v : ℝ} (hτ : ∑ x, p x * θ x ^ 2 = τ) (hv : ∑ x, p x * ξ x ^ 2 = v) (hc : ∑ x, p x * (θ x * ξ x) = 0) (a b k m w s : ℝ) :
    ∑ x, p x * (-(a * w ^ 2 / 2) + m * (k * θ x * (s * (w * θ x + ξ x)) - b * (s * (w * θ x + ξ x)) ^ 2 / 2)) = J a b k τ v m w s := by
  have e : ∀ x, p x * (-(a * w ^ 2 / 2) + m * (k * θ x * (s * (w * θ x + ξ x)) - b * (s * (w * θ x + ξ x)) ^ 2 / 2))
      = -(a * w ^ 2 / 2) * p x + (m * (k * s * w - b * s ^ 2 * w ^ 2 / 2)) * (p x * θ x ^ 2) + (-(m * b * s ^ 2 / 2)) * (p x * ξ x ^ 2) + (m * (k * s - b * s ^ 2 * w)) * (p x * (θ x * ξ x)) := fun x => by ring
  simp only [e, sum_add_distrib, ← mul_sum, p1, hτ, hv, hc, J]
  ring

variable {a b k τ v m : ℝ} (a0 : 0 < a) (b0 : 0 < b) (t0 : 0 < τ) (v0 : 0 < v) (m0 : 0 < m)
include a0 b0 t0 v0 m0

/-- With the best use of a look. -/
lemma best_use (w s : ℝ) : J a b k τ v m w s ≤ m * (k * τ * w) ^ 2 / (2 * b * (w ^ 2 * τ + v)) - a * w ^ 2 / 2 := by
  have D0 : 0 < w ^ 2 * τ + v := by positivity
  have e : m * (k * τ * w) ^ 2 / (2 * b * (w ^ 2 * τ + v)) - a * w ^ 2 / 2 - J a b k τ v m w s = m * (b * (w ^ 2 * τ + v) * s - k * τ * w) ^ 2 / (2 * b * (w ^ 2 * τ + v)) := by
    unfold J; field_simp; ring
  have : 0 ≤ m * (b * (w ^ 2 * τ + v) * s - k * τ * w) ^ 2 / (2 * b * (w ^ 2 * τ + v)) := by positivity
  linarith

/-- **If looking doesn't pay near by, it never does.** -/
theorem never (h : m * k ^ 2 * τ ^ 2 ≤ a * b * v) (w s : ℝ) : J a b k τ v m w s ≤ 0 := by
  refine (best_use a0 b0 t0 v0 m0 w s).trans ?_
  have D0 : 0 < w ^ 2 * τ + v := by positivity
  rw [sub_nonpos, div_le_div_iff₀ (by positivity) two_pos]
  have h1 : 0 ≤ w ^ 2 * (a * b * v - m * k ^ 2 * τ ^ 2) := mul_nonneg (sq_nonneg w) (by linarith)
  have h2 : 0 ≤ a * b * w ^ 2 * (w ^ 2 * τ) := by positivity
  nlinarith

/-- **If it pays at all, it pays at once.** -/
theorem at_once (h : a * b * v < m * k ^ 2 * τ ^ 2) : ∃ e₀ > 0, ∀ e, 0 < e → e < e₀ → 0 < J a b k τ v m e (e * (k * τ / (b * v))) := by
  have key : ∀ e, J a b k τ v m e (e * (k * τ / (b * v))) = e ^ 2 / (2 * b * v) * ((m * k ^ 2 * τ ^ 2 - a * b * v) - m * k ^ 2 * τ ^ 3 / v * e ^ 2) := fun e => by
    unfold J; field_simp; ring
  set g := m * k ^ 2 * τ ^ 2 - a * b * v with hg
  have g0 : 0 < g := by rw [hg]; linarith
  set q := m * k ^ 2 * τ ^ 3 / v with hq
  have q0 : 0 ≤ q := by rw [hq]; positivity
  refine ⟨min 1 (g / (q + 1)), lt_min one_pos (by positivity), fun e e0 he => ?_⟩
  rw [key]
  refine mul_pos (by positivity) ?_
  have e1 : e < 1 := he.trans_le (min_le_left _ _)
  have e2 : e * (q + 1) < g := (lt_div_iff₀ (by positivity)).1 (he.trans_le (min_le_right _ _))
  have : q * e ^ 2 ≤ q * e := mul_le_mul_of_nonneg_left (by nlinarith) q0
  nlinarith

/-- How far a best way looks. -/
lemma how_far {w s : ℝ} (w0 : w ≠ 0) (hw : m * (k * τ * s - b * s ^ 2 * w * τ) = a * w) (hs : k * τ * w = b * s * (w ^ 2 * τ + v)) :
    (w ^ 2 * τ + v) ^ 2 * (a * b) = m * k ^ 2 * τ ^ 2 * v := by
  have D0 : 0 < w ^ 2 * τ + v := by positivity
  have es : s = k * τ * w / (b * (w ^ 2 * τ + v)) := by field_simp; linarith
  rw [es] at hw
  have : w * ((w ^ 2 * τ + v) ^ 2 * (a * b)) = w * (m * k ^ 2 * τ ^ 2 * v) := by
    field_simp at hw
    linear_combination (-w) * hw
  exact mul_left_cancel₀ w0 this

/-- **No false top.** Where both slopes are nought is the old way or a best way of all. -/
theorem no_false_top {w s : ℝ} (hw : m * (k * τ * s - b * s ^ 2 * w * τ) - a * w = 0) (hs : m * (k * τ * w - b * s * (w ^ 2 * τ + v)) = 0) :
    (w = 0 ∧ s = 0) ∨ ∀ w' s', J a b k τ v m w' s' ≤ J a b k τ v m w s := by
  have hs' : k * τ * w = b * s * (w ^ 2 * τ + v) := by
    rcases mul_eq_zero.1 hs with h | h
    · exact absurd h m0.ne'
    · linarith
  by_cases w0 : w = 0
  · left
    refine ⟨w0, ?_⟩
    subst w0
    have : b * v * s = 0 := by linear_combination -hs'
    exact (mul_eq_zero.1 this).resolve_left (by positivity)
  right
  intro w' s'
  have far := how_far (k := k) a0 b0 t0 v0 m0 w0 (by linarith) hs'
  refine (best_use a0 b0 t0 v0 m0 w' s').trans ?_
  have D0 : 0 < w ^ 2 * τ + v := by positivity
  have D1 : 0 < w' ^ 2 * τ + v := by positivity
  have es : s = k * τ * w / (b * (w ^ 2 * τ + v)) := by field_simp; linarith
  have top : J a b k τ v m w s = m * (k * τ * w) ^ 2 / (2 * b * (w ^ 2 * τ + v)) - a * w ^ 2 / 2 := by
    rw [es]; unfold J; field_simp; ring
  rw [top]
  -- both sides by D = w² τ + v
  have form : ∀ x : ℝ, 0 < x ^ 2 * τ + v → m * (k * τ * x) ^ 2 / (2 * b * (x ^ 2 * τ + v)) - a * x ^ 2 / 2 = (m * k ^ 2 * τ ^ 2 + a * b * v) / (2 * b * τ) - (m * k ^ 2 * τ ^ 2 * v / (x ^ 2 * τ + v) + a * b * (x ^ 2 * τ + v)) / (2 * b * τ) := fun x hx => by
    field_simp; ring
  rw [form w D0, form w' D1]
  refine sub_le_sub_left (div_le_div_of_nonneg_right ?_ (by positivity)) _
  rw [← far]
  have : (w ^ 2 * τ + v) ^ 2 * (a * b) / (w' ^ 2 * τ + v) + a * b * (w' ^ 2 * τ + v) - ((w ^ 2 * τ + v) ^ 2 * (a * b) / (w ^ 2 * τ + v) + a * b * (w ^ 2 * τ + v)) = a * b * ((w ^ 2 * τ + v) - (w' ^ 2 * τ + v)) ^ 2 / (w' ^ 2 * τ + v) := by
    field_simp; ring
  have : 0 ≤ a * b * ((w ^ 2 * τ + v) - (w' ^ 2 * τ + v)) ^ 2 / (w' ^ 2 * τ + v) := by positivity
  linarith

omit a0 b0 t0 v0 m0 in
/-- The two slopes named in `no_false_top` are those of `J`. -/
theorem slopes (w s : ℝ) : HasDerivAt (fun x => J a b k τ v m x s) (m * (k * τ * s - b * s ^ 2 * w * τ) - a * w) w ∧ HasDerivAt (fun x => J a b k τ v m w x) (m * (k * τ * w - b * s * (w ^ 2 * τ + v))) s := by
  have quad : ∀ A B C x : ℝ, HasDerivAt (fun x => A * x ^ 2 + B * x + C) (2 * A * x + B) x := fun A B C x => by
    have h1 : HasDerivAt (fun x : ℝ => A * x ^ 2) (2 * A * x) x := ((hasDerivAt_pow 2 x).const_mul A).congr_deriv (by simp; ring)
    have h2 : HasDerivAt (fun x : ℝ => B * x) B x := ((hasDerivAt_id' x).const_mul B).congr_deriv (mul_one B)
    exact (h1.add h2).add_const C
  constructor
  · have h := quad (-(m * b * s ^ 2 * τ / 2) - a / 2) (m * k * τ * s) (-(m * b * s ^ 2 * v / 2)) w
    have e : (fun x => J a b k τ v m x s) = fun x => (-(m * b * s ^ 2 * τ / 2) - a / 2) * x ^ 2 + m * k * τ * s * x + -(m * b * s ^ 2 * v / 2) := by funext x; unfold J; ring
    rw [e]; exact h.congr_deriv (by ring)
  · have h := quad (-(m * b * (w ^ 2 * τ + v) / 2)) (m * k * τ * w) (-(a * w ^ 2 / 2)) s
    have e : (fun x => J a b k τ v m w x) = fun x => -(m * b * (w ^ 2 * τ + v) / 2) * x ^ 2 + m * k * τ * w * x + -(a * w ^ 2 / 2) := by funext x; unfold J; ring
    rw [e]; exact h.congr_deriv (by ring)

end NoTrap
end Bamdp
#print axioms Bamdp.NoTrap.life
#print axioms Bamdp.NoTrap.never
#print axioms Bamdp.NoTrap.at_once
#print axioms Bamdp.NoTrap.no_false_top
#print axioms Bamdp.NoTrap.slopes
