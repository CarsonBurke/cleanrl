import BamdpOnePrice

/-!
# Reading `BamdpOnePrice`

* `blind`: the coverage after an act hangs on the act alone, not on the pay, the kick or the lot that fell. `same_asking`: so two records of `near` with one coverage have one coverage after, and stray alike, whatever was seen. How long it asks is a list written before the life.
* `one_side`: `one_objective` needs its set. Wherever `near` strays on a circle, the act that strays in only the first direction of it, a proper act of this body, is worth more by the same objective, by `toil · pick`: the objective reads coverage off the first direction and is charged for both.
-/

open Finset
namespace Bamdp
namespace UntilWrongPrice
open HeldPlan NearBestMoves OnePrice

variable {m : ℕ} {C c L Y : ℝ} {δ : Fin m → ℝ}

theorem blind (hδ : ∀ i, 0 ≤ δ i) (h : Rec m L) (a : (Fin m × Bool → Bool) → Act m L δ) (o o') : (jot hδ C c Y h a o).2.1 = (jot hδ C c Y h a o').2.1 := rfl

theorem same_asking (hc : 0 ≤ c) (hR : Room m c L δ) (n) (h h' : Rec m L) (e : h.2.1 = h'.2.1) (o o' w) (j) :
    (jot (fun i => (hR i).1) C c Y h (near Y hc hR n h) o).2.1 = (jot (fun i => (hR i).1) C c Y h' (near Y hc hR n h') o').2.1 ∧ stray (near Y hc hR n h) w j = stray (near Y hc hR n h') w j := by
  refine ⟨funext fun i => ?_, ?_⟩
  · rw [near_cover, near_cover, e]
  · rw [near_stray, near_stray, e]

/-- `near`, but with no stray in the second direction of circle `i`. -/
noncomputable def half (Y : ℝ) (hc : 0 ≤ c) (hR : Room m c L δ) (n : ℕ) (h : Rec m L) (i : Fin m) (w : Fin m × Bool → Bool) : Act m L δ :=
  ⟨fun j => if j = (i, false) then NearBestMoves.best c n h.1.1 (believes h) j else (near Y hc hR n h w).1 j, fun j => by
    beta_reduce
    split_ifs with hj
    · have h1 := best_in (δ := δ j.1 + 1 / √m) (β := 1 / √m) (add_nonneg (hR j.1).1 (by positivity)) hc (hR j.1).2 n h.1 (u := believes h) (fun _ => clip_abs (by positivity) _) j
      have : 0 ≤ 1 / √(m : ℝ) := by positivity
      linarith
    · exact (near Y hc hR n h w).2 j⟩

theorem one_side (hc : 0 ≤ c) (hR : Room m c L δ) (n) (h : Rec m L) (i : Fin m) :
    worth C c Y δ n h (half Y hc hR n h i) = worth C c Y δ n h (near Y hc hR n h) + toil c n * pick m c Y (δ i) n (h.2.1 i) := by
  set u := NearBestMoves.best c n h.1.1 (believes h) with hu
  have val : ∀ a : (Fin m × Bool → Bool) → Act m L δ, worth C c Y δ n h a = tells C c δ (believes h) (n + 1) h.1.1 - toil c n * ∑ j, (lot fun w => ((a w).1 j - u j) ^ 2) - 2 * ∑ i, U m c Y (δ i) n (h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2) := fun a => by
    rw [worth]; congr 1
    simp only [lack hc]
    have : ∀ w, tells C c δ (believes h) (n + 1) h.1.1 - toil c n * ∑ j, ((a w).1 j - NearBestMoves.best c n h.1.1 (believes h) j) ^ 2 = tells C c δ (believes h) (n + 1) h.1.1 + -toil c n * ∑ j, ((a w).1 j - NearBestMoves.best c n h.1.1 (believes h) j) ^ 2 := fun w => by ring
    simp only [this]
    rw [lot_add, lot_const, lot_mul, lot_sum]; ring
  have e1 : ∀ w i', stray (half Y hc hR n h i) w (i', true) = stray (near Y hc hR n h) w (i', true) := fun w i' => by simp [stray, half]
  have e2 : (lot fun w => ((near Y hc hR n h w).1 (i, false) - u (i, false)) ^ 2) = pick m c Y (δ i) n (h.2.1 i) := by
    have : ∀ w : Fin m × Bool → Bool, ((near Y hc hR n h w).1 (i, false) - u (i, false)) ^ 2 = pick m c Y (δ i) n (h.2.1 i) := fun w => by
      have h3 := sgn_sq (w (i, false)); have h4 := Real.sq_sqrt (pick_in (m := m) c Y (δ i) n (h.2.1 i)).1
      simp only [near, ← hu]; linear_combination √(pick m c Y (δ i) n (h.2.1 i)) ^ 2 * h3 + h4
    simp only [this, lot_const]
  have e3 : ∑ j, (lot fun w => ((half Y hc hR n h i w).1 j - u j) ^ 2) = ∑ j, (lot fun w => ((near Y hc hR n h w).1 j - u j) ^ 2) - pick m c Y (δ i) n (h.2.1 i) := by
    rw [← add_sum_erase univ _ (mem_univ (i, false)), ← add_sum_erase univ (fun j => lot fun w => ((near Y hc hR n h w).1 j - u j) ^ 2) (mem_univ (i, false)), e2]
    have a1 : (lot fun w => ((half Y hc hR n h i w).1 (i, false) - u (i, false)) ^ 2) = 0 := by simp [half, hu, lot]
    have a2 : ∑ j ∈ univ.erase (i, false), (lot fun w => ((half Y hc hR n h i w).1 j - u j) ^ 2) = ∑ j ∈ univ.erase (i, false), (lot fun w => ((near Y hc hR n h w).1 j - u j) ^ 2) := sum_congr rfl fun j hj => by simp only [half, ite_eq_right (ne_of_mem_erase hj)]
    rw [a1, a2]; ring
  rw [val, val, e3]; simp only [e1]; ring

/-- So off that set `near` isn't what does best, wherever it asks. -/
theorem not_best (hc : 0 ≤ c) (hR : Room m c L δ) (n) (h : Rec m L) (i : Fin m) (asks : 0 < pick m c Y (δ i) n (h.2.1 i)) : ∃ a, worth C c Y δ n h (near Y hc hR n h) < worth C c Y δ n h a := by
  have h1 : 0 < toil c n := by unfold toil; linarith [(pull_ok hc n).1]
  exact ⟨half Y hc hR n h i, by rw [one_side]; linarith [mul_pos h1 asks]⟩

end UntilWrongPrice
end Bamdp

#print axioms Bamdp.UntilWrongPrice.blind
#print axioms Bamdp.UntilWrongPrice.same_asking
#print axioms Bamdp.UntilWrongPrice.one_side
#print axioms Bamdp.UntilWrongPrice.not_best
