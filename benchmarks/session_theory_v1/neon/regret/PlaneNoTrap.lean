import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
Learning the shared plane itself, fast part redrawn every row: y_i ~ N(0, qs_i + r), qs_i = x_i' W* x_i,
W* = sum_j l_j l_j'. Candidate W positive semidefinite, q_i = x_i' W x_i, v_i = q_i + r.
Gradient in W of the mean log-likelihood: G = 1/2 sum_i p_i (qs_i - q_i) / v_i^2 x_i x_i'.
W is first-order stationary on the cone when u'Gu <= 0 for all u and tr(G W) = 0.
Then W already gives every row its true law. No trap, any design, any true rank.
-/
open Finset

variable {n k d : ℕ}

theorem no_trap (p q v : Fin n → ℝ) (x : Fin n → Fin k → ℝ) (l : Fin d → Fin k → ℝ)
    (hp : ∀ i, 0 < p i) (hv : ∀ i, 0 < v i)
    (down : ∀ u : Fin k → ℝ,
      ∑ i, p i * ((∑ j, (∑ a, x i a * l j a) ^ 2) - q i) / v i ^ 2 * (∑ a, x i a * u a) ^ 2 ≤ 0)
    (slack : ∑ i, p i * ((∑ j, (∑ a, x i a * l j a) ^ 2) - q i) / v i ^ 2 * q i = 0) :
    ∀ i, q i = ∑ j, (∑ a, x i a * l j a) ^ 2 := by
  set qs : Fin n → ℝ := fun i => ∑ j, (∑ a, x i a * l j a) ^ 2 with hqs
  have h1 : ∑ i, p i * (qs i - q i) / v i ^ 2 * qs i ≤ 0 := by
    have : ∑ i, p i * (qs i - q i) / v i ^ 2 * qs i
        = ∑ j, ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ a, x i a * l j a) ^ 2 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.mul_sum]
    rw [this]
    exact Finset.sum_nonpos fun j _ => down (l j)
  have h2 : ∑ i, p i / v i ^ 2 * (qs i - q i) ^ 2 ≤ 0 := by
    have : ∑ i, p i / v i ^ 2 * (qs i - q i) ^ 2
        = ∑ i, p i * (qs i - q i) / v i ^ 2 * qs i - ∑ i, p i * (qs i - q i) / v i ^ 2 * q i := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [this]
    have h3 : ∑ i, p i * (qs i - q i) / v i ^ 2 * q i = 0 := slack
    linarith
  have pos : ∀ i ∈ (univ : Finset (Fin n)), 0 ≤ p i / v i ^ 2 * (qs i - q i) ^ 2 := fun i _ =>
    mul_nonneg (div_pos (hp i) (pow_pos (hv i) 2)).le (sq_nonneg _)
  have h0 := (Finset.sum_eq_zero_iff_of_nonneg pos).1 (le_antisymm h2 (Finset.sum_nonneg pos))
  intro i
  have hi := h0 i (mem_univ i)
  have hc : p i / v i ^ 2 ≠ 0 := (div_pos (hp i) (pow_pos (hv i) 2)).ne'
  have : (qs i - q i) ^ 2 = 0 := (mul_eq_zero.1 hi).resolve_left hc
  have := pow_eq_zero_iff (two_ne_zero) |>.1 this
  show q i = qs i
  linarith

#print axioms no_trap
