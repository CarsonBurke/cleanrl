import SmallMemoryPay

/-! a and b are unnormalized masses of a common bit and independent
bits on a unanimous prefix. Dissent cancels against the oracle. -/
namespace LabelKind
open Finset

theorem price (a b : ℝ) :
    a + 3*b/4 - max (a + b/2) (3*(a+b)/4) = min a b / 4 := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, max_eq_right (by linarith)]
    ring
  · rw [min_eq_right h, max_eq_left (by linarith)]
    ring

theorem life (a b : ℝ) (hb : 0 ≤ b) (n : ℕ) :
    (∑ i ∈ range n, min a (b * (1/2:ℝ)^i) / 4)
      ≤ b/2 * (1 - (1/2:ℝ)^n) ∧ b/2 * (1 - (1/2:ℝ)^n) ≤ b/2 := by
  constructor
  · induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, pow_succ]
      linarith only [ih, min_le_right a (b * (1/2:ℝ)^n)]
  · linarith [mul_nonneg hb (show 0 ≤ (1/2:ℝ)^n by positivity)]

/-- With probability 3/8 each of 00 and 11 and 1/8 each of 01 and 10,
a remembered member beats the exact posterior over the two laws alone. -/
theorem member :
    ((1 + max ((3+3:ℝ)/8) (3/4))/2 = 7/8) ∧
    (max (1/2:ℝ) (3/4) < 7/8) := by norm_num

end LabelKind
#print axioms LabelKind.price
#print axioms LabelKind.life
#print axioms LabelKind.member

namespace LabelKind

/-- One member wins against every singleton partition as well
as the parity partition on a uniform return to two endings. -/
theorem optimum (q a : ℝ) (hq : q ≤ 1) (ha : a ≤ (1+q)/4) :
    let M := (1 + max (3/4:ℝ) ((1+q)/2)) / 2
    a + max (1/2:ℝ) (3*(1-a)/4) ≤ M ∧
    3/4 < M ∧ 1 - M = min (1/8:ℝ) ((1-q)/4) := by
  dsimp
  have h := le_max_left (3/4:ℝ) ((1+q)/2)
  have k := le_max_right (3/4:ℝ) ((1+q)/2)
  refine ⟨?_, by linarith, ?_⟩
  · rcases le_total (1/2:ℝ) (3*(1-a)/4) with hl | hl
    · rw [max_eq_right hl]
      linarith only [h, ha, hq]
    · rw [max_eq_left hl]
      linarith
  · rcases le_total (3/4:ℝ) ((1+q)/2) with hl | hl
    · rw [max_eq_right hl, min_eq_right (by linarith)]
      ring
    · rw [max_eq_left hl, min_eq_left (by linarith)]
      ring

end LabelKind
#print axioms LabelKind.optimum
