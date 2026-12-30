import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Fintype.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! 367. The pay slope read through a credit trace does not depend on the critic, so a merge costs a product of two differences. -/
open Finset

namespace TracePrice

/-- Rows `e` leave `src e` with mass `m e`, land by `K e`, and carry credit `c e` (trace on arrival plus the act's score).
If credit in and credit out of every place both equal `f`, any critic `h` drops out. -/
theorem critic_free {E S : Type*} [Fintype E] [Fintype S] [DecidableEq S]
    (m c : E → ℝ) (src : E → S) (K : E → S → ℝ) (f h : S → ℝ)
    (into : ∀ s, ∑ e, m e * c e * K e s = f s)
    (out : ∀ s, ∑ e, (if src e = s then m e * c e else 0) = f s) :
    ∑ e, m e * c e * ((∑ s, K e s * h s) - h (src e)) = 0 := by
  have a : ∑ e, m e * c e * (∑ s, K e s * h s) = ∑ s, f s * h s := by
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun s _ => ?_
    rw [← into s, sum_mul]
    exact sum_congr rfl fun e _ => by ring
  have b : ∑ e, m e * c e * h (src e) = ∑ s, f s * h s := by
    simp_rw [← out, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun e _ => ?_
    simp [ite_mul]
  simp_rw [mul_sub, sum_sub_distrib]
  rw [a, b, sub_self]

/-- Replacing the trace by any other number per cell changes the slope only through both differences together:
`z'` may be the merged memory's own trace, as long as the misses `x` average to zero in the cell. -/
theorem cell {S : Type*} (C : Finset S) (d z x : S → ℝ) (z' zbar : ℝ)
    (fit : ∑ s ∈ C, d s * x s = 0) :
    ∑ s ∈ C, d s * (z s - z') * x s = ∑ s ∈ C, d s * (z s - zbar) * x s := by
  have : ∀ t : ℝ, ∑ s ∈ C, d s * (z s - t) * x s = (∑ s ∈ C, d s * z s * x s) - t * ∑ s ∈ C, d s * x s := by
    intro t
    rw [mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun s _ => by ring
  rw [this, this, fit]; ring

/-- For two places the price is a product. -/
theorem pair (u v z1 z2 x1 x2 z' : ℝ) (h : u + v ≠ 0) (fit : u * x1 + v * x2 = 0) :
    u * (z1 - z') * x1 + v * (z2 - z') * x2 = u * v / (u + v) * ((z1 - z2) * (x1 - x2)) := by
  field_simp
  linear_combination (u * z1 + v * z2 - z' * (u + v)) * fit

/-- Free if either side agrees: the same credit, or the same pay to come. -/
theorem free (u v z1 z2 x1 x2 : ℝ) (h : z1 = z2 ∨ x1 = x2) :
    u * v / (u + v) * ((z1 - z2) * (x1 - x2)) = 0 := by
  rcases h with h | h <;> simp [h]

end TracePrice
#print axioms TracePrice.critic_free
#print axioms TracePrice.pair
