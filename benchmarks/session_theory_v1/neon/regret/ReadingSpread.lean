import SmallMemoryPay
import Mathlib.Data.Finset.Powerset

/-! Persistent readings. Pathwise cost of replacing a joint update,
and sufficient statistics when a token either keeps or overwrites. -/
namespace ReadingSpread
open Finset
noncomputable section

variable {I J : Type*}

/-- Unnormalized exact masses versus the carried distribution. -/
theorem project (p q q' likelihood : I → ℝ) (budget factor score : ℝ)
    (hb : 0 ≤ budget) (hl : ∀ i, 0 ≤ likelihood i)
    (prev : ∀ i, p i ≤ budget * q i)
    (cover : ∀ i, q i * likelihood i ≤ score * factor * q' i) :
    ∀ i, p i * likelihood i ≤ budget * (score * factor) * q' i := by
  intro i
  calc
    _ ≤ budget * q i * likelihood i := mul_le_mul_of_nonneg_right (prev i) (hl i)
    _ = budget * (q i * likelihood i) := mul_assoc _ _ _
    _ ≤ budget * (score * factor * q' i) := mul_le_mul_of_nonneg_left (cover i) hb
    _ = _ := (mul_assoc _ _ _).symm

/-- Bound on code probabilities on a lived string, without independence. -/
theorem course [Fintype I] (p q L : ℕ → I → ℝ) (z c : ℕ → ℝ) (n : ℕ)
    (init : ∀ i, p 0 i ≤ q 0 i)
    (mass : ∑ i, q n i = 1)
    (nonneg : ∀ t < n, 0 ≤ z t * c t)
    (like : ∀ t < n, ∀ i, 0 ≤ L t i)
    (exactStep : ∀ t < n, ∀ i, p (t+1) i = p t i * L t i)
    (cover : ∀ t < n, ∀ i, q t i * L t i ≤ z t * c t * q (t+1) i) :
    (∑ i, p n i) ≤ (∏ t ∈ range n, z t) * ∏ t ∈ range n, c t := by
  have nn (k : ℕ) (hk : k ≤ n) : 0 ≤ ∏ t ∈ range k, z t * c t := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [prod_range_succ]
      exact mul_nonneg (ih (Nat.le_of_lt hk)) (nonneg k hk)
  have path (k : ℕ) (hk : k ≤ n) :
      ∀ i, p k i ≤ (∏ t ∈ range k, z t * c t) * q k i := by
    induction k with
    | zero => simpa using init
    | succ k ih =>
      have lt : k < n := hk
      have pos := nn k (Nat.le_of_lt lt)
      intro i
      rw [exactStep k lt, prod_range_succ]
      exact project _ _ _ _ _ _ _ pos (like k lt) (ih (Nat.le_of_lt lt)) (cover k lt) i
  have total := sum_le_sum (s := univ) (fun i _ => path n (le_refl _) i)
  rwa [← mul_sum, mass, mul_one, prod_mul_distrib] at total

def owns (rank : I → ℕ) (hold : I → Prop) (i : I) : Prop :=
  ¬ hold i ∧ ∀ j, rank j < rank i → hold j

theorem unique (rank : I → ℕ) (inj : Function.Injective rank)
    (hold : I → Prop) {i j : I} (hi : owns rank hold i) (hj : owns rank hold j) :
    i = j := by
  rcases lt_trichotomy (rank i) (rank j) with lt | eq | gt
  · exact (hi.1 (hj.2 i lt)).elim
  · exact inj eq
  · exact (hj.1 (hi.2 j gt)).elim

variable [DecidableEq I]

/-- Use weight zero on rows without this token or the queried outcome. -/
theorem recover [Fintype J] (prefixSet : J → Finset I) (weight : J → ℝ)
    (H : Finset I) :
    (∑ S ∈ H.powerset, ∑ j, if prefixSet j = S then weight j else 0) =
      ∑ j, if prefixSet j ⊆ H then weight j else 0 := by
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  simp [mem_powerset]

/-- Conversely, all holding-set queries determine every edge count. -/
theorem invert (count : Finset I → ℝ) (S : Finset I) :
    (∑ T ∈ S.powerset, count T) - (∑ T ∈ S.powerset.erase S, count T) = count S := by
  have h := sum_erase_add S.powerset count (mem_powerset.mpr (Subset.refl S))
  linarith only [h]

end
end ReadingSpread
