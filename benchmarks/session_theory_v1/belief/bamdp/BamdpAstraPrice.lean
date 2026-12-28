import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Prices when the comparator changes at the next history

B t is the comparator value chosen before row t. The revision at t+1
is the new value minus the continuation of the preceding comparator at
that same history. All identities hold on a realized finite sequence.
-/

namespace AstraPriceAtHistory
open Finset
noncomputable section

variable {n : ℕ} {r B old g s d : ℕ → ℝ}

/-- Keep the endpoint term for any finite prefix. -/
theorem telescope
    (row : ∀ t < n, r t + B (t+1) - B t = g t + s t + d (t+1)) :
    (∑ t ∈ range n, r t) + (B n - B 0) =
      (∑ t ∈ range n, g t) + (∑ t ∈ range n, s t) + ∑ t ∈ range n, d (t+1) := by
  rw [← sum_range_sub B n, ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro t ht
  rw [← add_sub_assoc]
  exact row t (mem_range.mp ht)

/-- The price and surprise may first be computed against the old continuation. -/
theorem revision
    (row : ∀ t < n, r t + old (t+1) - B t = g t + s t) :
    (∑ t ∈ range n, r t) + (B n - B 0) =
      (∑ t ∈ range n, g t) + (∑ t ∈ range n, s t) +
        ∑ t ∈ range n, (B (t+1) - old (t+1)) := by
  apply telescope (d := fun i => B i - old i)
  intro t ht
  rw [← row t ht]
  ring

theorem terminal
    (row : ∀ t < n, r t + B (t+1) - B t = g t + s t + d (t+1)) (done : B n = 0) :
    (∑ t ∈ range n, r t) - B 0 =
      (∑ t ∈ range n, g t) + (∑ t ∈ range n, s t) + ∑ t ∈ range n, d (t+1) := by
  rw [← telescope row, done, zero_sub, sub_eq_add_neg]

namespace ThreeTurn

def tail (b c : ℝ) : ℝ := (1 - b) * (1 - 2 * c)
def G (ε a b c : ℝ) : ℝ := ε * a + tail b c

theorem baseline (ε : ℝ) : G ε 0 0 0 = 1 := by simp [G, tail]

theorem first_gain (ε : ℝ) : G ε 1 0 0 - G ε 0 0 0 = ε := by
  unfold G tail
  ring

/-- Against the zero continuation, the unique best first command is one. -/
theorem first_best {ε a : ℝ} (hε : 0 < ε) (ha : a ∈ Set.Icc (0 : ℝ) 1) :
    G ε a 0 0 ≤ G ε 1 0 0 ∧ (G ε a 0 0 = G ε 1 0 0 ↔ a = 1) := by
  have gap : G ε 1 0 0 - G ε a 0 0 = ε * (1 - a) := by unfold G; ring
  constructor
  · exact sub_nonneg.mp (gap.ge.trans' (mul_nonneg hε.le (sub_nonneg.mpr ha.2)))
  · rw [eq_comm, ← sub_eq_zero, gap, mul_eq_zero, or_iff_right hε.ne', sub_eq_zero, eq_comm]

/-- Switching the remaining comparator from constant zero to constant one. -/
theorem first_revision : tail 1 1 - tail 0 0 = -1 := by norm_num [tail]

/-- Against final command one, the unique best second command is one. -/
theorem second_best {b : ℝ} (ε : ℝ) (hb : b ∈ Set.Icc (0 : ℝ) 1) :
    G ε 1 b 1 ≤ G ε 1 1 1 ∧ (G ε 1 b 1 = G ε 1 1 1 ↔ b = 1) := by
  have gap : G ε 1 1 1 - G ε 1 b 1 = 1 - b := by unfold G tail; ring
  constructor
  · linarith only [gap, hb.2]
  · rw [eq_comm, ← sub_eq_zero, gap, sub_eq_zero, eq_comm]

theorem last_any (ε c : ℝ) : G ε 1 1 c = ε := by simp [G, tail]

/-- Every final command gives the same loss against the initial baseline. -/
theorem reversal {ε : ℝ} (lo : 0 < ε) (hi : ε < 1) (c : ℝ) :
    G ε 0 0 0 < G ε 1 0 0 ∧ G ε 1 1 c < G ε 0 0 0 ∧
      G ε 1 1 c - G ε 0 0 0 = ε + (tail 1 1 - tail 0 0) := by
  have gain : 0 < G ε 1 0 0 - G ε 0 0 0 := by rw [first_gain]; exact lo
  refine ⟨sub_pos.mp gain, ?_, ?_⟩
  · rw [last_any, baseline]
    exact hi
  · rw [last_any, baseline, first_revision]
    ring

def three (x y z : ℝ) : ℕ → ℝ
  | 0 => x
  | 1 => y
  | 2 => z
  | _ => 0

/-- Instantiate the telescope with actual rewards, pre-row values, the
old continuations and the three one-step comparisons. All surprises vanish. -/
theorem example_account (ε c : ℝ) :
    (∑ t ∈ range 3, three ε 0 (tail 1 c) t) - G ε 0 0 0 =
      ε + (tail 1 1 - tail 0 0) := by
  let pay := three ε 0 (tail 1 c)
  let before := three (G ε 0 0 0) (tail 1 1) (tail 1 1)
  let carry := three 0 (tail 0 0) (tail 1 1)
  let gain := three (G ε 1 0 0 - G ε 0 0 0) (G ε 1 1 1 - G ε 1 1 1)
    (G ε 1 1 c - G ε 1 1 1)
  have row : ∀ t < 3, pay t + carry (t+1) - before t = gain t + 0 := by
    intro t ht
    have cases : t = 0 ∨ t = 1 ∨ t = 2 := by omega
    rcases cases with rfl | rfl | rfl <;> simp [pay, before, carry, gain, three, G, tail]
  have account := revision (s := fun _ => 0) row
  simpa only [pay, before, carry, gain, sum_range_succ, sum_range_zero, three, first_gain,
    last_any, sub_self, add_zero, zero_add, zero_sub, neg_zero, ← sub_eq_add_neg] using account

end ThreeTurn

#print axioms telescope
#print axioms revision
#print axioms terminal
#print axioms ThreeTurn.baseline
#print axioms ThreeTurn.first_gain
#print axioms ThreeTurn.first_best
#print axioms ThreeTurn.first_revision
#print axioms ThreeTurn.second_best
#print axioms ThreeTurn.last_any
#print axioms ThreeTurn.reversal
#print axioms ThreeTurn.example_account

end
end AstraPriceAtHistory
