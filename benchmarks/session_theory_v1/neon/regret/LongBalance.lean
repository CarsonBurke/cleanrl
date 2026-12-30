import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A fixed number of totals for the drift balance, and gain identities.
The stochastic estimates and their assumptions are in NOTES_RULE.
-/

namespace LongBalance
noncomputable section
open Finset

theorem recenter (n : ℕ) (B : ℕ → ℝ) (a : ℝ) :
    (∑ i ∈ range n, (B i - i*a)^2) =
       (∑ i ∈ range n, (B i)^2) - 2*a*(∑ i ∈ range n, i*B i) +
          a^2 * ∑ i ∈ range n, (i:ℝ)^2 := by
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem recenter_cross (n : ℕ) (B : ℕ → ℝ) (a : ℝ) :
    (∑ i ∈ range n, i*(B i - i*a)) =
      (∑ i ∈ range n, i*B i) - a * ∑ i ∈ range n, (i:ℝ)^2 := by
  rw [mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

def triangle (n : ℕ) : ℝ :=
  ∑ i ∈ range n, (i:ℝ)^2 * ((n:ℝ)-i)^2 +
  2 * ∑ i ∈ range n, ((n:ℝ)-i)^2 * ∑ j ∈ range i, (j:ℝ)^2

theorem squares (n : ℕ) :
    ∑ i ∈ range n, (i:ℝ)^2 = n*((n:ℝ)-1)*(2*n-1)/6 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih, Nat.cast_succ]
    ring

def poly (n i : ℝ) := (n-i)^2 * (i^2 + 2*(i*(i-1)*(2*i-1)/6))

def primitive (n k : ℝ) :=
  let u := k*(k-1)
  let s1 := u/2
  let s2 := u*(2*k-1)/6
  let s3 := u^2/4
  let s4 := u*(2*k-1)*(3*u-1)/30
  let s5 := u^2*(2*u-1)/12
  (2*s5 - 4*n*s4 + (2*n^2+1)*s3 - 2*n*s2 + n^2*s1)/3

theorem poly_sum (n : ℝ) (k : ℕ) :
    (∑ i ∈ range k, poly n i) = primitive n k := by
  induction k with
  | zero => simp [primitive]
  | succ k ih =>
    rw [sum_range_succ, ih, Nat.cast_succ]
    unfold primitive poly
    ring

theorem trace (n : ℕ) :
    triangle n = (n:ℝ)^2 * ((n:ℝ)^2-1) * (2*(n:ℝ)^2+7)/180 := by
  unfold triangle
  rw [mul_sum, ← sum_add_distrib]
  trans ∑ i ∈ range n, poly n i
  · refine sum_congr rfl fun i _ => ?_
    rw [squares]
    unfold poly
    ring
  · rw [poly_sum]
    unfold primitive
    ring

def gain (p d r : ℝ) := (p+d)/(p+d+r)

theorem normalized (p d r : ℝ) (hp : 0 ≤ p) (hd : 0 ≤ d) (hr : 0 < r) :
    p*(1-gain p d r) ≤ r*gain p d r := by
  unfold gain
  field_simp
  nlinarith [mul_nonneg hd hr.le]

theorem reciprocal (r p : ℝ) (hr : 0 < r) (hp : 0 < p) :
    1/(r*gain p 0 r) = 1/p + 1/r := by
  unfold gain
  field_simp
  ring

theorem shift (d b D s : ℝ) (n : ℕ) (hn : (0:ℝ) < n) (hs : 0 < s) (hD : 0 < D) :
    -d/D - n*(d-b)^2/(4*s^2) =
      -(n:ℝ)*(d-(b-2*s^2/(n*D)))^2/(4*s^2) - b/D + s^2/(n*D^2) := by
  field_simp
  ring

end
end LongBalance
