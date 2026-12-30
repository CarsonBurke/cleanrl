import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
An agent that does not consult what its belief says of places it has not reached.

Two fully known bodies, no hidden weight, so every forecast is exact. At A, staying pays 1/2 and
leaving pays 0 and moves to B for good. B pays `c` a step: 1 in the rich body, 0 in the poor one.
Rows and one-step laws at A are the same in both, for both acts. An agent whose acts at A depend
only on those (and its own noise) therefore has one law `w` of its leaving time, shared by the two
bodies. `n < T` means leaving at step n, `n = T` means never.
-/
namespace LookAheadNeeded
open Finset
noncomputable section

/-- Pay at step t when leaving at step n. -/
def stepPay (c : ℝ) (n t : ℕ) : ℝ := if t < n then 1 / 2 else if t = n then 0 else c

/-- Pay of the whole life. -/
def lifePay (c : ℝ) (T n : ℕ) : ℝ := ∑ t ∈ range T, stepPay c n t

lemma lifePay_never (c : ℝ) (T : ℕ) : lifePay c T T = T / 2 := by
  unfold lifePay
  rw [sum_congr rfl (g := fun _ => (1 / 2 : ℝ))
    (fun t ht => by simp [stepPay, mem_range.mp ht])]
  simp; ring

lemma lifePay_leave (c : ℝ) (n k : ℕ) : lifePay c (n + 1 + k) n = n / 2 + c * k := by
  unfold lifePay
  rw [sum_range_add, sum_range_succ,
    sum_congr rfl (g := fun _ => (1 / 2 : ℝ))
      (fun t ht => by simp [stepPay, mem_range.mp ht]),
    sum_congr (s₁ := range k) rfl (g := fun _ => c)
      (fun t _ => by
        have h1 : ¬ n + 1 + t < n := by omega
        have h2 : ¬ n + 1 + t = n := by omega
        simp [stepPay, h1, h2])]
  simp [stepPay]; ring

/-- Best pay in the rich body (T ≥ 2) and in the poor one, attained and never exceeded. -/
theorem best_rich (T : ℕ) (hT : 2 ≤ T) :
    lifePay 1 T 0 = T - 1 ∧ ∀ n ≤ T, lifePay 1 T n ≤ T - 1 := by
  have hr : (2 : ℝ) ≤ T := by exact_mod_cast hT
  constructor
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (show 0 + 1 ≤ T by omega)
    rw [lifePay_leave]; push_cast; ring
  · intro n hn
    rcases Nat.lt_or_eq_of_le hn with h | rfl
    · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (show n + 1 ≤ T by omega)
      rw [lifePay_leave]; push_cast
      have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      linarith
    · rw [lifePay_never]; linarith

theorem best_poor (T : ℕ) :
    lifePay 0 T T = T / 2 ∧ ∀ n ≤ T, lifePay 0 T n ≤ T / 2 := by
  refine ⟨lifePay_never 0 T, fun n hn => ?_⟩
  rcases Nat.lt_or_eq_of_le hn with h | rfl
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (show n + 1 ≤ T by omega)
    rw [lifePay_leave]; push_cast
    have : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    linarith
  · exact (lifePay_never 0 n).le

/-- The two losses of one leaving time add to at least T/2 - 1. -/
lemma loss_sum (T n : ℕ) (hn : n ≤ T) :
    (T : ℝ) / 2 - 1 ≤ ((T : ℝ) - 1 - lifePay 1 T n) + ((T : ℝ) / 2 - lifePay 0 T n) := by
  rcases Nat.lt_or_eq_of_le hn with h | rfl
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (show n + 1 ≤ T by omega)
    rw [lifePay_leave, lifePay_leave]; push_cast; linarith
  · rw [lifePay_never, lifePay_never]; linarith

/-- Any law of the leaving time shared by the bodies loses at least (T-2)/4 in one of them. -/
theorem shared_law_loses (T : ℕ) (w : ℕ → ℝ) (h0 : ∀ n, 0 ≤ w n)
    (h1 : ∑ n ∈ range (T + 1), w n = 1) :
    ((T : ℝ) - 2) / 4 ≤ max
      ((T : ℝ) - 1 - ∑ n ∈ range (T + 1), w n * lifePay 1 T n)
      ((T : ℝ) / 2 - ∑ n ∈ range (T + 1), w n * lifePay 0 T n) := by
  have key : ∑ n ∈ range (T + 1), w n * ((T : ℝ) / 2 - 1) ≤
      ∑ n ∈ range (T + 1), w n *
        (((T : ℝ) - 1 - lifePay 1 T n) + ((T : ℝ) / 2 - lifePay 0 T n)) :=
    sum_le_sum fun n hn =>
      mul_le_mul_of_nonneg_left (loss_sum T n (by have := mem_range.mp hn; omega)) (h0 n)
  have e : ∑ n ∈ range (T + 1), w n *
        (((T : ℝ) - 1 - lifePay 1 T n) + ((T : ℝ) / 2 - lifePay 0 T n)) =
      (∑ n ∈ range (T + 1), w n) * ((T : ℝ) - 1 + (T : ℝ) / 2)
        - ∑ n ∈ range (T + 1), w n * lifePay 1 T n
        - ∑ n ∈ range (T + 1), w n * lifePay 0 T n := by
    rw [sum_mul, ← sum_sub_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun n _ => by ring
  rw [← sum_mul, h1, e, h1] at key
  have a := le_max_left ((T : ℝ) - 1 - ∑ n ∈ range (T + 1), w n * lifePay 1 T n)
    ((T : ℝ) / 2 - ∑ n ∈ range (T + 1), w n * lifePay 0 T n)
  have b := le_max_right ((T : ℝ) - 1 - ∑ n ∈ range (T + 1), w n * lifePay 1 T n)
    ((T : ℝ) / 2 - ∑ n ∈ range (T + 1), w n * lifePay 0 T n)
  linarith

end
end LookAheadNeeded

#print axioms LookAheadNeeded.best_rich
#print axioms LookAheadNeeded.best_poor
#print axioms LookAheadNeeded.shared_law_loses
