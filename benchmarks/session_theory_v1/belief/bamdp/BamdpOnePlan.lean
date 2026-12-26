import BamdpRollout

/-!
# One learner for all skills: the order of plans in place of a sum over skills

`BamdpMainRough` shows what is left of `main` if practice of anything may change everything: a rule that carries out any plan that passes the test pays for the whole list of plans, or without bound if it drops plans on the way. Here the rule follows, of the plans on its list, the one that loses least by the belief over the rest of the life. That is the plain test with the episodes that are left in place of `N`, and with "the most" in place of "any": the loss to the end of the life is what holding would lose, less the net saving.

`one_plan`: the rule then loses, in excess of the best of the world, at most what any single plan of the list loses in excess **by the belief**, and what its forecasts were off at the start and where it changes plan. By the truth, of share `w` in the belief, at most that over `w`; it is never compared with what the plan loses in truth, and can lose more. No sum over skills, no count of practices, no way back needed.

* The first part is `Process.rough_rollout`; what is added is the change from belief to truth. It is this short because the loss is counted from the best of the world and so is never negative.
* Going on with the plan in hand is always one of the choices. That is what stops the many beginnings of `Dropped.dropped`: with exact forecasts a plan is left only for one that is no worse from here. With errors `e` the changes can cost `2 e` in every episode (`Fooled.every_episode`). **So change only for a gain of `2 e`: then errors cost `2 e` once in the whole life (`one_plan_margin`, by the independent reader).**
* Plans are for the whole rest of the life. A list of short plans, each followed by the best state held, is not enough: `Fallback.fallback_fails`. A plan that is good for all: the plain rule itself, carried out without dropping. With it on the list the rule here is, by the belief, never worse than the plain rule (by hand: it is `one_plan` with that `σ` and no errors).
* A common amount added to all forecasts changes neither the choices nor the differences, so the learner need not know the best of the world. It has to be left out of `lo` and `hi`, though.
* The errors at changes: the new plan's forecast was too low, or the old plan's too high. The first is seen if the new plan is then carried through. The second is not.

What it does not say: how to compute the forecasts, or which plans to list. No claim that anything here is new.
-/

open MeasureTheory
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice

variable {Θ I O : Type*} [MeasurableSpace Θ] {X : Process Θ I O} {μ ν : Measure Θ} {w : ENNReal}

lemma share_mono (hg : w • ν ≤ μ) (ρ : List (I × O) → I) : ∀ n H, w * X.play ν ρ n H ≤ X.play μ ρ n H := fun n => by
  induction n with
  | zero => intro H; simp [Process.play]
  | succ n ih =>
    intro H
    rw [Process.play, Process.play, mul_add, ← ENNReal.tsum_mul_left]
    refine add_le_add ?_ (tsum_le_tsum fun o => ih _)
    rw [Process.toll, Process.toll, ← smul_eq_mul, ← lintegral_smul_measure]
    exact lintegral_mono' hg le_rfl

/-- **What can take the place of the sum.** `X` is any process: what a practice shows and loses may depend on all that was done, on any skill. Let its losses count from the best of the world. `P H` is the plan for the rest of the life that the rule follows after `H`, living by a saved state included. It leaves a plan only for one with a lower forecast `F`.
In the mean by the belief `μ` the rule loses at most what any one plan `σ` loses, and errors: at the start, and where it changes plan (`rough_rollout`). By the truth `ν`, of share `w` in `μ`, at most that over `w`. No sum over skills, and no count of practices. -/
theorem one_plan (hg : w • ν ≤ μ) {N : ℕ} {P : List (I × O) → List (I × O) → I} {F lo hi : List (I × O) → (List (I × O) → I) → ENNReal}
    (hK : Process.Keeps N P F fun _ => 0) (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.Within μ N F lo hi (s :: G) (P (s :: G)) (P G)) {σ : List (I × O) → I} (hσ : X.Within μ N F lo hi [] (P []) σ) (hF : F [] (P []) ≤ F [] σ) :
    w * X.play ν (fun G => P G G) N [] ≤ X.play μ σ N [] + (lo [] (P []) + hi [] σ) * X.mass μ [] + X.switches μ P (fun G => lo G (P G) + hi G (P G.tail)) N [] := by
  have h := Process.rough_rollout hK hE (H := []) (n := N) (by simp) hσ (m := 0) (by simpa using hF)
  rw [zero_add] at h
  exact (share_mono hg _ N []).trans (le_self_add.trans h)

/-- `one_plan` for a rule that changes plan only for one that is lower by twice the error: `2 e` in all, not `2 e` for each change. -/
theorem one_plan_margin [Countable O] [IsFiniteMeasure μ] (hg : w • ν ≤ μ) {N : ℕ} {P : List (I × O) → List (I × O) → I} {F : List (I × O) → (List (I × O) → I) → ENNReal} {e : ENNReal} (he : e ≠ ⊤) (hK : Process.Keeps N P F fun _ => 2 * e) {Lib : Set (List (I × O) → I)}
    (hE : ∀ s G, (s :: G).length < N → P (s :: G) ≠ P G → X.Within μ N F (fun _ _ => e) (fun _ _ => e) (s :: G) (P (s :: G)) (P G))
    (h0 : ∀ σ ∈ Lib, X.Within μ N F (fun _ _ => e) (fun _ _ => e) [] (P []) σ) (hF : ∀ σ ∈ Lib, F [] (P []) ≤ F [] σ) {σ : List (I × O) → I} (hσ : σ ∈ Lib) :
    w * X.play ν (fun G => P G G) N [] ≤ X.play μ σ N [] + 2 * e * μ Set.univ :=
  (share_mono hg _ N []).trans (Process.margin_rollout he hK hE h0 hF hσ)

/-- The hypotheses of `one_plan` can be met, with no errors, for every belief, every bounded process and every finite list of plans: forecast exactly and take the least. -/
theorem one_plan_exact [Countable O] [IsFiniteMeasure μ] {B : ENNReal} (hB : ∀ i H θ, X.g i H θ ≤ B) (N : ℕ) {Lib : Set (List (I × O) → I)} (hf : Lib.Finite) (hne : Lib.Nonempty) : ∃ (P : List (I × O) → List (I × O) → I) (F : List (I × O) → (List (I × O) → I) → ENNReal),
    (∀ H, P H ∈ Lib) ∧ (∀ H, ∀ σ ∈ Lib, F H (P H) ≤ F H σ) ∧ Process.Keeps N P F (fun _ => 0) ∧ ∀ H σ σ', X.Within μ N F (fun _ _ => 0) (fun _ _ => 0) H σ σ' := by
  set F : List (I × O) → (List (I × O) → I) → ENNReal := fun H σ => X.play μ σ (N - H.length) H / X.mass μ H
  choose P hP using fun H => Set.exists_min_image Lib (F H) hf hne
  have hx : ∀ H σ, F H σ * X.mass μ H = X.play μ σ (N - H.length) H := fun H σ => by
    by_cases h : X.mass μ H = 0
    · rw [h, mul_zero, Process.play_null hB _ _ _ h]
    · exact ENNReal.div_mul_cancel h (Process.mass_ne_top (X := X) (μ := μ) H)
  refine ⟨P, F, fun H => (hP H).1, fun H => (hP H).2, fun s G _ => Or.inr ?_, fun H σ σ' => ⟨?_, ?_⟩⟩
  · rw [add_zero]; exact (hP _).2 _ (hP G).1
  · rw [add_zero, hx]
  · rw [zero_mul, add_zero, hx]

end Practice
end Bamdp

#print axioms Bamdp.Practice.one_plan
#print axioms Bamdp.Practice.one_plan_margin
#print axioms Bamdp.Practice.one_plan_exact
