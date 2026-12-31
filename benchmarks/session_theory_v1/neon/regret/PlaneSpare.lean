import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
W = V V' held in K columns, one of them (s) unused (zero). Weights g_i = p_i (qs_i - q_i) / v_i^2.
slope = 0 in every used column gives sum_i g_i q_i = 0; no rise from growing the spare column along any u gives
sum_i g_i (x_i.u)^2 <= 0. Then every row already has its true law, as in PlaneNoTrap.
The curvature along the spare column is exactly that sum, because the column enters only through its square.
-/
open Finset

variable {n k d K : ℕ}

theorem spare_no_trap (p v : Fin n → ℝ) (x : Fin n → Fin k → ℝ)
    (l : Fin d → Fin k → ℝ) (V : Fin K → Fin k → ℝ)
    (hp : ∀ i, 0 < p i) (hv : ∀ i, 0 < v i)
    (flat : ∀ (c : Fin K) (a : Fin k),
      ∑ i, p i * ((∑ j, (∑ b, x i b * l j b) ^ 2) - ∑ j, (∑ b, x i b * V j b) ^ 2) / v i ^ 2
        * (∑ b, x i b * V c b) * x i a = 0)
    (spare : ∀ u : Fin k → ℝ,
      ∑ i, p i * ((∑ j, (∑ b, x i b * l j b) ^ 2) - ∑ j, (∑ b, x i b * V j b) ^ 2) / v i ^ 2
        * (∑ b, x i b * u b) ^ 2 ≤ 0) :
    ∀ i, ∑ j, (∑ b, x i b * V j b) ^ 2 = ∑ j, (∑ b, x i b * l j b) ^ 2 := by
  set qs : Fin n → ℝ := fun i => ∑ j, (∑ b, x i b * l j b) ^ 2 with hqs
  set q : Fin n → ℝ := fun i => ∑ j, (∑ b, x i b * V j b) ^ 2 with hq
  have flat' : ∀ (c : Fin K) (a : Fin k),
      ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ b, x i b * V c b) * x i a = 0 := flat
  have spare' : ∀ u : Fin k → ℝ,
      ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ b, x i b * u b) ^ 2 ≤ 0 := spare
  have col : ∀ c, ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ b, x i b * V c b) ^ 2 = 0 := by
    intro c
    have : ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ b, x i b * V c b) ^ 2
        = ∑ a, V c a * ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ b, x i b * V c b) * x i a := by
      rw [Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ (V c a), Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      have sq : (∑ b, x i b * V c b) ^ 2 = (∑ b, x i b * V c b) * ∑ a, x i a * V c a := pow_two _
      rw [sq, ← mul_assoc, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      generalize (∑ b, x i b * V c b) = S
      ring
    rw [this]
    exact Finset.sum_eq_zero fun a _ => by rw [flat' c a, mul_zero]
  have swap : ∀ {m : ℕ} (w : Fin m → Fin k → ℝ),
      ∑ i, p i * (qs i - q i) / v i ^ 2 * ∑ j, (∑ b, x i b * w j b) ^ 2
        = ∑ j, ∑ i, p i * (qs i - q i) / v i ^ 2 * (∑ b, x i b * w j b) ^ 2 := by
    intro m w
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
  have h1 : ∑ i, p i * (qs i - q i) / v i ^ 2 * qs i ≤ 0 := by
    have := swap l
    rw [show ∑ i, p i * (qs i - q i) / v i ^ 2 * qs i = _ from this]
    exact Finset.sum_nonpos fun j _ => spare' (l j)
  have h3 : ∑ i, p i * (qs i - q i) / v i ^ 2 * q i = 0 := by
    have := swap V
    rw [show ∑ i, p i * (qs i - q i) / v i ^ 2 * q i = _ from this]
    exact Finset.sum_eq_zero fun j _ => col j
  have h2 : ∑ i, p i / v i ^ 2 * (qs i - q i) ^ 2 ≤ 0 := by
    have : ∑ i, p i / v i ^ 2 * (qs i - q i) ^ 2
        = ∑ i, p i * (qs i - q i) / v i ^ 2 * qs i - ∑ i, p i * (qs i - q i) / v i ^ 2 * q i := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]; linarith
  have pos : ∀ i ∈ (univ : Finset (Fin n)), 0 ≤ p i / v i ^ 2 * (qs i - q i) ^ 2 := fun i _ =>
    mul_nonneg (div_pos (hp i) (pow_pos (hv i) 2)).le (sq_nonneg _)
  have h0 := (Finset.sum_eq_zero_iff_of_nonneg pos).1 (le_antisymm h2 (Finset.sum_nonneg pos))
  intro i
  have hc : p i / v i ^ 2 ≠ 0 := (div_pos (hp i) (pow_pos (hv i) 2)).ne'
  have h4 : (qs i - q i) ^ 2 = 0 := (mul_eq_zero.1 (h0 i (mem_univ i))).resolve_left hc
  have := pow_eq_zero_iff (two_ne_zero) |>.1 h4
  show q i = qs i
  linarith

#print axioms spare_no_trap
