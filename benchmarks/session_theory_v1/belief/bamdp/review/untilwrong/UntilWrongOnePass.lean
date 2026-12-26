import BamdpOnePass

/-!
# A reading of `BamdpOnePass`

* `let_go`: what becomes of the act that loses its slot. Its key has the parts `1 / p i` and `- p k / p i` in the new slots, `p` the parts of the act that took the slot. So if the slot with the LARGEST part is taken, the old act stays spanned (`kept_spanned`, all parts within 1). `takes` takes any slot with a part above `C`; then the old act may be unspanned at once (`cast_out`), is told the most there is again, and may come back to another slot. There is an end to it all the same (`size_le`).
* `only_slots`: the agent reads the law of moves at the slots' acts and nowhere else.
* `same_only_by_number`, `next_tells`: the twins of `must_meet_again` are the same only for a memory that keeps a target as a NUMBER. One that keeps the mean of what comes next (the key less the next one, as KTD and LSTD write) has them apart from the first time the act was done, and reads the second act right as soon as the news of the first room is there, without doing it again.
* `knows`: nor are they the same to one who knows the moves, as all agents here do.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OnePass
namespace Checks
open LossyMemory hiding worth told
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)
open KeyedLead (Linear)

section Slots
variable {P A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {j : Type*} [Fintype j] [DecidableEq j]
variable {Q₀ Q₁ : Map P A X} {H : ℕ} {χ : P → A → j → ℝ} {C η ε lo R : ℝ} {Z : j → Option (P × A)}

/-- **The act that is let go**, by the new slots: all its parts. -/
theorem let_go (hZ : (slots η χ Z).det ≠ 0) (x : P) (a : A) {i : j} (hi : parts η χ Z (χ x a) i ≠ 0) (k : j) :
    parts η χ (Function.update Z i (some (x, a))) (slots η χ Z i) k = if k = i then (parts η χ Z (χ x a) i)⁻¹ else -(parts η χ Z (χ x a) k / parts η χ Z (χ x a) i) := by
  set p := parts η χ Z (χ x a) with hp
  set Z' := Function.update Z i (some (x, a)) with hZ'
  have e1 : slots η χ Z' = (slots η χ Z).updateRow i (∑ k, p k • slots η χ Z k) := by
    have e3 : ∑ k, p k • slots η χ Z k = χ x a := by rw [← Matrix.vecMul_eq_sum]; exact parts_eq hZ _
    rw [e3]; ext i' k'
    by_cases hk : i' = i
    · subst hk; simp [hZ', slots, Matrix.updateRow_self]
    · simp [hZ', slots, Matrix.updateRow_ne hk, Function.update_of_ne hk]
  have d1 : (slots η χ Z').det ≠ 0 := by rw [e1, Matrix.det_updateRow_sum, smul_eq_mul]; exact mul_ne_zero hi hZ
  set q : j → ℝ := fun k => if k = i then (p i)⁻¹ else -(p k / p i) with hq
  have e2 : q ᵥ* slots η χ Z' = slots η χ Z i := by
    have r1 : slots η χ Z' i = ∑ k, p k • slots η χ Z k := by rw [e1, Matrix.updateRow_self]
    have r2 : ∀ k ≠ i, slots η χ Z' k = slots η χ Z k := fun k hk => by rw [e1, Matrix.updateRow_ne hk]
    rw [Matrix.vecMul_eq_sum, ← add_sum_erase _ _ (mem_univ i), r1, ← add_sum_erase _ _ (mem_univ i), smul_add, smul_sum, add_assoc, ← sum_add_distrib]
    have z : ∑ k ∈ univ.erase i, (q i • p k • slots η χ Z k + q k • slots η χ Z' k) = 0 := sum_eq_zero fun k hk => by
      have hk := ne_of_mem_erase hk
      rw [r2 k hk, smul_smul, ← add_smul]
      simp only [hq, ite_true, ite_eq_right hk]
      rw [show (p i)⁻¹ * p k + -(p k / p i) = 0 by rw [div_eq_inv_mul]; ring, zero_smul]
    rw [z, add_zero, smul_smul]
    simp only [hq, ite_true, inv_mul_cancel₀ hi, one_smul]
  have e3 : parts η χ Z' (slots η χ Z i) = q := by
    rw [parts, ← e2, Matrix.vecMul_vecMul, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.2 d1), Matrix.vecMul_one]
  rw [e3]

/-- **Let the largest part's slot be taken, and nothing is forgotten by it.** -/
theorem kept_spanned (hC : 1 ≤ C) (hZ : (slots η χ Z).det ≠ 0) (x : P) (a : A) {i : j} (hi : C < |parts η χ Z (χ x a) i|) (most : ∀ k, |parts η χ Z (χ x a) k| ≤ |parts η χ Z (χ x a) i|) :
    Spanned C η χ (Function.update Z i (some (x, a))) (slots η χ Z i) := fun k => by
  have p0 : 0 < |parts η χ Z (χ x a) i| := by linarith
  rw [let_go hZ x a (abs_pos.1 p0)]
  split_ifs
  · rw [abs_inv]; exact (inv_le_one_of_one_le₀ (by linarith)).trans hC
  · rw [abs_neg, abs_div]; exact ((div_le_one p0).2 (most k)).trans hC

/-- **Take another, and the old act may be unspanned at once.** -/
theorem cast_out (hZ : (slots η χ Z).det ≠ 0) (x : P) (a : A) {i k : j} (hk : k ≠ i) (hi : parts η χ Z (χ x a) i ≠ 0) (h : C * |parts η χ Z (χ x a) i| < |parts η χ Z (χ x a) k|) :
    ¬Spanned C η χ (Function.update Z i (some (x, a))) (slots η χ Z i) := fun hs => by
  have h1 := hs k
  rw [let_go hZ x a hi, ite_eq_right hk, abs_neg, abs_div, div_le_iff₀ (abs_pos.2 hi)] at h1
  linarith

/-- **The law of moves is read at the slots' acts and nowhere else.** Where moves are sure, that is the one place each of them was seen to lead to. -/
theorem only_slots (h : ∀ i e, Z i = some e → ∀ f, ahead Q₀ f e.1 e.2 = ahead Q₁ f e.1 e.2) (u : P × Fin (H + 1) → A → ℝ) (l : ℕ) :
    after Q₀ H χ C η ε lo R Z u l = after Q₁ H χ C η ε lo R Z u l := by
  induction l with
  | zero => funext x a; simp only [after]
  | succ l ih =>
    have e : ∀ f, held (ahead Q₀ f) Z = held (ahead Q₁ f) Z := fun f => by
      funext i
      rcases hi : Z i with _ | e
      · simp only [held, hi]
      · simp only [held, hi]; exact h i e hi f
    funext x a
    simp only [after, ih, e]
end Slots

section Twins

/-- Where an act at the door leads to in the mean: a chance for each room. -/
noncomputable def leads (t : Bool) (a : Fin 3) (i : Fin 3) : ℝ := ahead (twin t) (fun g => if g = some i then 1 else 0) none a

/-- **As numbers the targets are the same; what they were made of isn't.** -/
theorem same_only_by_number : (∀ a, ahead (twin true) (rooms 1) none a = ahead (twin false) (rooms 1) none a) ∧ leads true 1 ≠ leads false 1 := by
  refine ⟨fun a => by fin_cases a <;> simp [ahead, twin, rooms], fun h => ?_⟩
  have := congrFun h 1
  simp [leads, ahead, twin] at this

/-- **Not so for a memory that keeps what comes next.** Each act done once, written as KTD or LSTD does: the key, less the mean of what came after it, reads the pay, which is nothing here. `m` the critic's weights, `r` the rooms'. Whatever weights agree with the three writes read every act right for ANY worth of the rooms: the news of a room is news of the second act, in the one body and not in the other, and it isn't done again. -/
theorem next_tells (t : Bool) {m : Fin 4 → ℝ} {r : Fin 3 → ℝ} (written : ∀ a, keys none a ⬝ᵥ m - leads t a ⬝ᵥ r = 0) (news : r = fun i => rooms 0 (some i)) (a : Fin 3) :
    (if a = 2 then 1 / 4 else 0) + keys none a ⬝ᵥ m = worth' t a := by
  have h := sub_eq_zero.1 (written a)
  rw [h, news, worths]
  cases t <;> fin_cases a <;> simp [leads, ahead, twin, rooms, dotProduct, Fin.sum_univ_three]

/-- One who knows the moves lacks nothing in either, whatever the record. -/
theorem knows (t : Bool) (n : ℕ) : ∀ h, lacks t (fun _ => if t then 2 else 1) n h = 0 := by
  induction n with
  | zero => intro h; rfl
  | succ n ih => intro h; rw [lacks, ih, tops, worths]; cases t <;> simp
end Twins
end Checks
end OnePass
end Bamdp

#print axioms Bamdp.OnePass.Checks.let_go
#print axioms Bamdp.OnePass.Checks.kept_spanned
#print axioms Bamdp.OnePass.Checks.cast_out
#print axioms Bamdp.OnePass.Checks.only_slots
#print axioms Bamdp.OnePass.Checks.same_only_by_number
#print axioms Bamdp.OnePass.Checks.next_tells
#print axioms Bamdp.OnePass.Checks.knows
