import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# One payment record, two different marginal gains

Body F has a common gain and fresh luck from the new sign.
Body D has two gains and a bounded potential of that same sign.
The supplied reader acts at the common gain. The record equality
holds for every sign sequence. The price compares estimates made
on these shared records, not arbitrary policies changing the record.
-/

namespace StoreOrLuck
open Finset
noncomputable section

def store (m d x : ℝ) := -m*d*x

def fresh (m d y a : ℝ) := m*a - a^2/2 + m*d*y

def delayed (m d x y a : ℝ) :=
  (m+d*x)*a - a^2/2 + store m d x - store m d y

theorem contrast (m d x y a : ℝ) :
    delayed m d x y a - fresh m d y a = d*x*(a-m) := by
  unfold delayed fresh store
  ring

theorem same (m d x y : ℝ) : delayed m d x y m = fresh m d y m := by
  apply sub_eq_zero.mp
  rw [contrast]
  ring

theorem neutral_increment (m d a : ℝ) :
    (fresh m d 1 a + fresh m d (-1) a)/2 = m*a-a^2/2 := by
  unfold fresh
  ring

theorem totals (m d : ℝ) (x : ℕ → ℝ) (N : ℕ) :
    (∑ i ∈ range N, (fresh m d (x (i+1)) m + m^2/2 - m^2)) =
    m*d*(∑ i ∈ range N, x i) + store m d (x 0) - store m d (x N) := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, ih]
    unfold fresh store
    ring

def miss (a g : ℝ) := (a-g)^2/2

/-- On the common record no estimate beats the midpoint on average
    between the two laws. The residual is the exact excess above it. -/
theorem price (m d : ℝ) (x a : ℕ → ℝ) (hx : ∀ i, x i ^ 2 = 1) (N : ℕ) :
    ((∑ i ∈ range N, miss (a i) m) +
      (∑ i ∈ range N, miss (a i) (m+d*x i)))/2 =
    N*d^2/8 + ∑ i ∈ range N, miss (a i) (m+d*x i/2) := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, sum_range_succ, Nat.cast_succ]
    have h : d^2 * x n ^ 2 = d^2 := by rw [hx, mul_one]
    unfold miss at *
    linarith only [ih,h]

theorem one_turn (m d : ℝ) (x : ℝ) (hx : x^2=1) :
    (miss m (m+d*x)) = d^2/2 := by
  unfold miss
  rw [show m - (m+d*x) = -(d*x) by ring, neg_sq, mul_pow, hx, mul_one]

#print axioms contrast
#print axioms same
#print axioms neutral_increment
#print axioms totals
#print axioms price
#print axioms one_turn
end
end StoreOrLuck
