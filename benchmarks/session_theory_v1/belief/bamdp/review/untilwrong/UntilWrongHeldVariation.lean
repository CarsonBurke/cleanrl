import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import BamdpHeldVariation

/-!
# A reading of `BamdpHeldVariation`

The theorems hold. Two words of the header are stronger than they are.

* **"A trap for every small variation"** (`leaves`). `apart_trap` says that the mean gain is below zero, not that following the gain leads back to the old way. With two decisions and `c = g = 1` the point `(.49, .49)` is in the trap; one step of a twentieth along the slope of the mean gain leaves it, and the gain there is above zero. The chance of the news falls, but that of the other decision rises faster.
* **"Pays `g` only if all the rest is new too"** isn't all that is asked. `rest` also asks that the other decisions gain nothing without the news. If one of them pays by itself more than the news costs, all else as in the key, there is no trap at any chance (`not_alone`).
-/

open Finset
namespace Bamdp
namespace HeldVariation
namespace Checks

/-- The mean gain of the key for two decisions, `c = g = 1`: the news at chance `x`, the other at `y`. -/
def two (x y : ℝ) : ℝ := x * (2 * y - 1)

lemma two_is (x y : ℝ) : apart (fun i : Bool => if i then x else y) (key true 1 1) = two x y := by
  rw [key_exact]
  have : univ.erase true = ({false} : Finset Bool) := by decide
  rw [this]; norm_num [two]

lemma slope_x (x y : ℝ) : HasDerivAt (fun x => two x y) (2 * y - 1) x := by
  simpa [two] using (hasDerivAt_id x).mul_const (2 * y - 1)
lemma slope_y (x y : ℝ) : HasDerivAt (fun y => two x y) (2 * x) y := by
  simpa [two, mul_comm] using (((hasDerivAt_id y).const_mul 2).sub_const 1).const_mul x

/-- **In the trap, and out of it by one step along the slope.** -/
theorem leaves : (0.49 : ℝ) ^ 1 < 1 / (1 + 1) ∧ two 0.49 0.49 < 0 ∧ 0 < two (0.49 + 1 / 20 * (2 * 0.49 - 1)) (0.49 + 1 / 20 * (2 * 0.49)) := by
  unfold two; norm_num

/-- **No trap if another decision pays by itself.** -/
theorem not_alone {t c g h : ℝ} (t0 : 0 < t) (gc : 0 ≤ g + c) (hc : c < h) : 0 < apart (fun _ : Bool => t) (fun S => key true c g S + h * (if false ∈ S then 1 else 0)) := by
  have e : apart (fun _ : Bool => t) (fun S => key true c g S + h * (if false ∈ S then 1 else 0)) = apart (fun _ : Bool => t) (key true c g) + h * t := by
    have h1 := chance_at (fun _ : Bool => t) false
    unfold apart
    calc _ = ∑ S ∈ univ.powerset, chance (fun _ : Bool => t) S * key true c g S + h * ∑ S ∈ univ.powerset, chance (fun _ : Bool => t) S * (if false ∈ S then 1 else 0) := by
          rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun S _ => by ring
      _ = _ := by rw [h1]
  have : univ.erase true = ({false} : Finset Bool) := by decide
  rw [e, key_exact, this, prod_singleton]
  nlinarith [mul_nonneg gc t0.le, mul_pos t0 (sub_pos.2 hc), mul_nonneg t0.le (mul_nonneg gc t0.le)]

end Checks
end HeldVariation
end Bamdp

#print axioms Bamdp.HeldVariation.Checks.two_is
#print axioms Bamdp.HeldVariation.Checks.leaves
#print axioms Bamdp.HeldVariation.Checks.not_alone
