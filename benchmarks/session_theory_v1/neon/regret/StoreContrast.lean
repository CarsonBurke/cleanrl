import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# What it costs to hide successive contrasts

Finite part of the alternating two-gain lower bound in NOTES_RULE.
D(k+1) is the scaled sum of absolute errors through block k.
E(k) is the sum of squared errors in that block. For each leaf and
block either the certificate failed, or the acts are shared with a
sibling. The permutations may change with the block.

The causal construction and the identical-prefix argument are on paper.
-/

namespace StoreContrast
open Finset
noncomputable section

theorem equal_norm (x y u v n s t : ℝ) (h : x^2+y^2=u^2+v^2) :
    (x-u)*s + (y-v)*t =
      (x-u)*(s-n*u) + (y-v)*(t-n*v) - n*((x-u)^2+(y-v)^2)/2 := by
  have ha := congrArg (fun z : ℝ => n*z) h
  linarith only [ha]

theorem sibling_cost (a b x y u v : ℝ) :
    ((x-u)^2+(y-v)^2)/2 ≤
      ((a-x)^2+(b-y)^2) + ((a-u)^2+(b-v)^2) := by
  nlinarith only [sq_nonneg (2*a-x-u), sq_nonneg (2*b-y-v)]

theorem convolution (E D : ℕ → ℝ) (B : ℝ) (start : D 0 = 0)
    (step : ∀ k, (D (k+1)-D k/2)^2 ≤ B*E k/8) (K : ℕ) :
    (∑ k ∈ range K, D (k+1)^2) + D K ^ 2 ≤ B * (∑ k ∈ range K, E k)/2 := by
  induction K with
  | zero => simp [start]
  | succ k ih =>
    rw [sum_range_succ, sum_range_succ]
    nlinarith only [ih, step k, sq_nonneg (D (k+1)-D k)]

variable {Ω : Type*} [Fintype Ω]

theorem leaf {B d e f : ℝ} (hb : 0 < B) (he : 0 ≤ e) (hf : 0 ≤ f)
    (test : B/8 ≤ d ∨ B/160 ≤ e+f) :
    B^2 ≤ 64*d^2 + 160*B*(e+f) := by
  rcases test with h | h
  · nlinarith only [mul_nonneg hb.le (add_nonneg he hf),
      mul_nonneg (sub_nonneg.mpr h) (show 0 ≤ d+B/8 by linarith)]
  · nlinarith only [mul_le_mul_of_nonneg_left h hb.le, sq_nonneg d]

theorem cost (B : ℝ) (hb : 0 < B) (E D : ℕ → Ω → ℝ)
    (pair : ℕ → Equiv.Perm Ω)
    (hn : ∀ k w, 0 ≤ E k w) (start : ∀ w, D 0 w = 0)
    (step : ∀ k w, (D (k+1) w-D k w/2)^2 ≤ B*E k w/8)
    (test : ∀ k w, B/8 ≤ D (k+1) w ∨ B/160 ≤ E k w + E k (pair k w))
    (K : ℕ) :
    K * (Fintype.card Ω : ℝ) * B ≤ 352 * ∑ k ∈ range K, ∑ w, E k w := by
  have bound (k : ℕ) : (Fintype.card Ω : ℝ)*B^2 ≤
      64 * (∑ w, D (k+1) w ^ 2) + 320*B * (∑ w, E k w) := by
    have h := sum_le_sum (s := (univ : Finset Ω)) (fun w _ =>
      leaf hb (hn k w) (hn k (pair k w)) (test k w))
    rw [sum_const, card_univ, nsmul_eq_mul, sum_add_distrib, ← mul_sum, ← mul_sum,
        sum_add_distrib, Equiv.sum_comp (pair k) (E k)] at h
    linarith only [h]
  have total := sum_le_sum (s := range K) (fun k _ => bound k)
  rw [sum_const, card_range, nsmul_eq_mul, sum_add_distrib, ← mul_sum, ← mul_sum] at total
  have conv := sum_le_sum (s := (univ : Finset Ω)) (fun w _ =>
    le_trans (le_add_of_nonneg_right (sq_nonneg (D K w)))
      (convolution (fun k => E k w) (fun k => D k w) B (start w) (fun k => step k w) K))
  simp only [div_eq_mul_inv, ← sum_mul, ← mul_sum] at conv
  rw [sum_comm, sum_comm (s := univ) (t := range K) (f := fun w k => E k w)] at conv
  apply le_of_mul_le_mul_left _ hb
  linarith only [total, conv]

#print axioms equal_norm
#print axioms sibling_cost
#print axioms cost
end
end StoreContrast
