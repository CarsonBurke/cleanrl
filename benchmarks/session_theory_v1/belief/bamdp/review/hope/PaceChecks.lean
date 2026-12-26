import BamdpPace

/-!
# The life of `key_must_know` needs no key that knows

`told` is one number, and it says all that is known. Two plans, each claimed by its whole worth: the sure act for ever, or to try and then go by what it showed. With `n` acts left both claims are linear in `told`, with weights that go by `n` alone. No write to them is foreseeable, and acts that are best by them are Bayes-optimal. What `key_must_know` lacks is a claim of all the pay to come: `told` claims the pay of one act.
-/
open Finset
namespace Bamdp
namespace Pace
open Latent

/-- Try now, then go by what it showed. -/
noncomputable def tryPlan (n : ℕ) (h : List (Bool × Bool)) : ℝ := (n * (3 / 5) - 3 / 5) + (n * (2 / 5) + 3 / 5) * told h
noncomputable def surePlan (n : ℕ) (_ : List (Bool × Bool)) : ℝ := n * (3 / 5)

open Classical in
theorem fixed_key_enough :
    (∀ n h, tilted.pay (fun n h => decide (surePlan (n + 1) h ≤ tryPlan (n + 1) h)) n h = tilted.best n h) ∧
    (∀ n h, tryPlan (n + 1) h = tilted.next h true (tilted.best n)) ∧
    ∀ n h a, mean tilted h a (tryPlan n) = tryPlan n h ∧ mean tilted h a (surePlan n) = surePlan n h := by
  have b1 : ∀ h, tilted.best 1 h = match saw h with | none => 3 / 5 | some true => 1 | some false => 3 / 5 := fun h => by
    rw [Life.best, sup_bool]
    rcases hs : saw h with _ | _ | _ <;> simp [Life.next, tilted, tryout, Life.best, hs] <;> norm_num
  have b2 := key_must_know.2.2
  have ht : ∀ n h, tryPlan (n + 1) h = tilted.next h true (tilted.best n) := fun n h => by
    rcases n with _ | _ | n <;> rcases hs : saw h with _ | _ | _ <;>
      simp only [Life.next, Fintype.sum_bool, zero_add, b1, b2] <;> simp [Life.best, tilted, tryout, rate', rest', tryPlan, told, hs, saw] <;> ring
  -- the better of the two plans is worth the optimum
  have hm : ∀ n h, tilted.best (n + 1) h = max (tryPlan (n + 1) h) (surePlan (n + 1) h) := fun n h => by
    have n0 : (0:ℝ) ≤ n := Nat.cast_nonneg n
    rcases n with _ | n
    · rw [zero_add, b1]
      rcases hs : saw h with _ | _ | _ <;> simp [tryPlan, surePlan, told, hs] <;> norm_num
    · have n1 : (0:ℝ) ≤ n := Nat.cast_nonneg n
      rw [b2]
      rcases hs : saw h with _ | _ | _ <;> simp only [tryPlan, surePlan, told, rate', rest', hs] <;> push_cast
      · rw [max_eq_left (by linarith)]; ring
      · rw [max_eq_right (by linarith)]; ring
      · rw [max_eq_left (by linarith)]; ring
  refine ⟨fun n => ?_, ht, fun n h a => ⟨?_, ?_⟩⟩
  · induction n with
    | zero => intro h; rfl
    | succ n ih =>
      intro h
      rw [Life.pay, show tilted.pay _ n = tilted.best n from funext ih]
      by_cases c : surePlan (n + 1) h ≤ tryPlan (n + 1) h
      · rw [decide_eq_true c, ← ht, hm, max_eq_left c]
      · rw [decide_eq_false c, hm, max_eq_right (not_le.1 c).le]
        have c' := not_le.1 c
        have same : saw ((false, true) :: h) = saw h := rfl
        have e : tilted.next h false (tilted.best n) = 3 / 5 + tilted.best n ((false, true) :: h) := by simp [Life.next, tilted, tryout]
        rw [e]
        rcases n with _ | n
        · simp [Life.best, surePlan]
        · rw [hm]
          have t : told ((false, true) :: h) = told h := by simp only [told, same]
          have n1 : (0:ℝ) ≤ n := Nat.cast_nonneg n
          have le : tryPlan (n + 1) ((false, true) :: h) ≤ surePlan (n + 1) ((false, true) :: h) := by
            simp only [tryPlan, surePlan, t] at c' ⊢; push_cast at c' ⊢
            rcases hs : saw h with _ | _ | _ <;> (simp only [told, hs] at c' ⊢; nlinarith)
          rw [max_eq_right le]; simp only [surePlan]; push_cast; ring
  · cases a <;> rcases hs : saw h with _ | _ | _ <;> simp [mean, tilted, tryout, tryPlan, told, hs, saw]; ring
  · cases a <;> rcases hs : saw h with _ | _ | _ <;> simp [mean, tilted, tryout, surePlan, hs]

end Pace
end Bamdp

#print axioms Bamdp.Pace.fixed_key_enough
