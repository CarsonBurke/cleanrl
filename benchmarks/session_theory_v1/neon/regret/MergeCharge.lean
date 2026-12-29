import Mathlib.Tactic

/-!
# The cost of taking one action per class

At fixed state weights the loss splits into the unavoidable cost of a
shared choice and the shortfall from the best shared choice in each class.
No normalization or division by a class mass is needed.
-/

namespace MergeCharge
open Finset
noncomputable section

variable {S K A : Type*} [Fintype S] [Fintype K] [DecidableEq K] [Fintype A] [Nonempty A]

def best (Q : S → A → ℝ) (s : S) := univ.sup' univ_nonempty (Q s)

variable (μ : S → ℝ) (κ : S → K) (Q : S → A → ℝ)

def score (k : K) (x : A) := ∑ s, if κ s = k then μ s * Q s x else 0

def cost : ℝ := (∑ s, μ s * best Q s) - ∑ k, best (score μ κ Q) k

theorem split (a : K → A) :
    ∑ s, μ s * (best Q s - Q s (a (κ s))) =
      cost μ κ Q + ∑ k, (best (score μ κ Q) k - score μ κ Q k (a k)) := by
  have hs : ∑ k, score μ κ Q k (a k) = ∑ s, μ s * Q s (a (κ s)) := by
    unfold score
    rw [sum_comm]
    simp
  simp only [cost, mul_sub, sum_sub_distrib, hs]
  ring

theorem lower (a : K → A) :
    cost μ κ Q ≤ ∑ s, μ s * (best Q s - Q s (a (κ s))) := by
  rw [split]
  exact le_add_of_nonneg_right (sum_nonneg fun k _ =>
    sub_nonneg.mpr (le_sup' (score μ κ Q k) (mem_univ _)))

theorem attained :
    ∃ a : K → A, ∑ s, μ s * (best Q s - Q s (a (κ s))) = cost μ κ Q := by
  have ex (k : K) : ∃ x, best (score μ κ Q) k = score μ κ Q k x := by
    obtain ⟨x, -, hx⟩ := exists_mem_eq_sup' univ_nonempty (score μ κ Q k)
    exact ⟨x, hx⟩
  choose a ha using ex
  exact ⟨a, by rw [split]; simp [ha]⟩

theorem cost_nonneg (hμ : ∀ s, 0 ≤ μ s) : 0 ≤ cost μ κ Q := by
  obtain ⟨a, ha⟩ := attained μ κ Q
  rw [← ha]
  exact sum_nonneg fun s _ => mul_nonneg (hμ s)
    (sub_nonneg.mpr (le_sup' (Q s) (mem_univ _)))

private lemma bool_best (f : Bool → ℝ) :
    univ.sup' univ_nonempty f = (f true + f false + |f true - f false|) / 2 := by
  have he : univ.sup' univ_nonempty f = max (f true) (f false) := by
    refine le_antisymm (sup'_le _ _ fun x _ => ?_)
      (max_le (le_sup' f (mem_univ _)) (le_sup' f (mem_univ _)))
    cases x
    · exact le_max_right _ _
    · exact le_max_left _ _
  rw [he]
  rcases le_total (f true) (f false) with h | h
  · rw [max_eq_right h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [max_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

/-- With two actions in a single class only cancellation of their margins matters. -/
theorem binary (Q : S → Bool → ℝ) :
    cost μ (fun _ => ()) Q =
      ((∑ s, μ s * |Q s true - Q s false|) - |∑ s, μ s * (Q s true - Q s false)|) / 2 := by
  simp only [cost, best, Fintype.sum_unique, bool_best]
  simp [score, ← mul_div_assoc, mul_add, mul_sub, ← sum_div, sum_add_distrib, sum_sub_distrib]
  ring

/-- Equal visits to opposite margins u and −u cost u per pair, hence u/2 per visit. -/
theorem fair_pair (Q : Bool → Bool → ℝ) {u : ℝ} (hu : 0 ≤ u)
    (h₁ : Q true true - Q true false = u)
    (h₂ : Q false true - Q false false = -u) :
    cost (fun _ => (1 / 2 : ℝ)) (fun _ => ()) Q = u / 2 := by
  rw [binary]
  simp only [Fintype.sum_bool, h₁, h₂, abs_neg, abs_of_nonneg hu]
  rw [show (1 / 2 : ℝ) * u + 1 / 2 * -u = 0 by ring, abs_zero]
  ring

/-- Seeing a fair sign X costs the alternative payment 1/4. The final choice
is between zero and X minus a known cost. Without the reading the best
continuation is zero at both costs. -/
def exercise (cheap read : Bool) : ℝ :=
  let k : ℝ := if cheap then 1 / 4 else 3 / 4
  if read then (max 0 (1 - k) + max 0 (-1 - k)) / 2 else 1 / 4 + max 0 (0 - k)

theorem exercise_cost :
    cost (fun _ => (1 / 2 : ℝ)) (fun _ => ()) exercise = 1 / 16 := by
  rw [fair_pair exercise (u := 1 / 8) (by norm_num) (by norm_num [exercise])
    (by norm_num [exercise])]
  norm_num

#print axioms split
#print axioms lower
#print axioms attained
#print axioms cost_nonneg
#print axioms binary
#print axioms fair_pair
#print axioms exercise_cost

end
end MergeCharge
