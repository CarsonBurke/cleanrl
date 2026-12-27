import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

/-!
# What a critic must be shown for its credit to be right

`BamdpWriteCredit` has a critic that is exactly right for all the agent holds, and gives a good write no credit. Here is what goes wrong in general, and how much.

`G` is the return that comes after a decision (an act, or a write). `past` is what the credit is for: the decision and what was known when it was made. `shown` is what the critic is shown afterwards. The credit by the return is `E[G | past]`. The credit by an exact critic is `E[E[G | shown] | past]`: that is all a step of TD can give, once its critic is learned. `both` is `shown` and `past` together.

* `gap`: the first less the second is the mean, given the past, of how the critic's forecast of the return would change if it were ALSO shown the past.
* `gap_size`: so the credit is wrong in the mean by no more than that change.
* `right`: if being shown the past would change nothing, the credit is right. For this the critic needn't know the world, nor all that the past tells of it: only what of the past still bears on the return.
* `right_if_shown`: it is so if the critic is shown the past.
* `steps`: along a chain of critics, each graded by the next, the errors add up to at most their sum, one for each hand-over (they can cancel). The return itself makes none.

Nothing is asked of the world, the memory, the agent or the features, but that the return has a mean.

## Limits

* `right` is enough and not needed: changes can cancel in the mean.
* Critics are exact in the mean for what they are shown. Nothing on how to learn one, or on the noise that the return brings and a critic saves.
* `G` is all the pay after the decision. In a TD step the pay between two critics is added by hand; here that pay counts as shown to the later one.
* The credit is for the agent as it goes on now. Whether another way of going on would use the write better is not asked (`BamdpHeldVariation`).
* Not new in kind: the tower rule. State abstraction for values has the like, from memory and not looked up.
-/

open MeasureTheory Finset
namespace Bamdp
namespace CriticSees

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ] {past shown : MeasurableSpace Ω} {G : Ω → ℝ}

/-- **What the credit is wrong by.** -/
theorem gap (hp : past ≤ m0) (hs : shown ≤ m0) : μ[G | past] - μ[μ[G | shown] | past] =ᵐ[μ] μ[μ[G | shown ⊔ past] - μ[G | shown] | past] := by
  have h1 : μ[μ[G | shown ⊔ past] | past] =ᵐ[μ] μ[G | past] := condExp_condExp_of_le le_sup_right (sup_le hs hp)
  have h2 := condExp_sub (μ := μ) (integrable_condExp (m := shown ⊔ past) (f := G)) (integrable_condExp (m := shown) (f := G)) past
  filter_upwards [h1, h2] with ω a b
  rw [b, Pi.sub_apply, Pi.sub_apply, a]

/-- **How much.** -/
theorem gap_size (hp : past ≤ m0) (hs : shown ≤ m0) : ∫ ω, |(μ[G | past] - μ[μ[G | shown] | past]) ω| ∂μ ≤ ∫ ω, |(μ[G | shown ⊔ past] - μ[G | shown]) ω| ∂μ := by
  have h : ∫ ω, |(μ[G | past] - μ[μ[G | shown] | past]) ω| ∂μ = ∫ ω, |(μ[μ[G | shown ⊔ past] - μ[G | shown] | past]) ω| ∂μ := integral_congr_ae ((gap hp hs).mono fun ω h => congrArg abs h)
  exact h.trans_le (integral_abs_condExp_le _)

/-- **Enough**: the past has nothing to add on the return. -/
theorem right (hp : past ≤ m0) (hs : shown ≤ m0) (h : μ[G | shown ⊔ past] =ᵐ[μ] μ[G | shown]) : μ[μ[G | shown] | past] =ᵐ[μ] μ[G | past] :=
  (condExp_congr_ae h.symm).trans (condExp_condExp_of_le le_sup_right (sup_le hs hp))

omit [IsProbabilityMeasure μ] in
/-- As when the critic is shown the past. -/
theorem right_if_shown [IsFiniteMeasure μ] (hs : shown ≤ m0) (h : past ≤ shown) : μ[μ[G | shown] | past] =ᵐ[μ] μ[G | past] := condExp_condExp_of_le h hs

/-- What critic `i` says when it is graded by critic `i + 1` and so on, `n` in a row, the last by the return. -/
noncomputable def graded (μ : Measure[m0] Ω) (G : Ω → ℝ) (see : ℕ → MeasurableSpace Ω) : ℕ → ℕ → Ω → ℝ
  | 0, i => μ[G | see i]
  | n + 1, i => μ[graded μ G see n (i + 1) | see i]

omit [IsProbabilityMeasure μ] in
lemma graded_int (see : ℕ → MeasurableSpace Ω) (n i : ℕ) : Integrable (graded μ G see n i) μ := by
  cases n <;> exact integrable_condExp

/-- **The errors add up**, one for each hand-over from a critic to the one before it. -/
theorem steps {see : ℕ → MeasurableSpace Ω} (hs : ∀ i, see i ≤ m0) (n : ℕ) : ∀ i, ∫ ω, |(μ[G | see i] - graded μ G see n i) ω| ∂μ ≤ ∑ j ∈ range n, ∫ ω, |(μ[G | see (i + j + 1) ⊔ see (i + j)] - μ[G | see (i + j + 1)]) ω| ∂μ := by
  induction n with
  | zero => intro i; simp [graded]
  | succ n ih =>
    intro i
    have i1 : Integrable (μ[G | see i] - μ[μ[G | see (i + 1)] | see i]) μ := integrable_condExp.sub integrable_condExp
    have e := condExp_sub (μ := μ) (integrable_condExp (m := see (i + 1)) (f := G)) (graded_int (μ := μ) (G := G) see n (i + 1)) (see i)
    have h : ∫ ω, |(μ[G | see i] - graded μ G see (n + 1) i) ω| ∂μ ≤ ∫ ω, |(μ[G | see i] - μ[μ[G | see (i + 1)] | see i]) ω| ∂μ + ∫ ω, |(μ[μ[G | see (i + 1)] - graded μ G see n (i + 1) | see i]) ω| ∂μ := by
      rw [← integral_add i1.abs integrable_condExp.abs]
      refine integral_mono_ae (integrable_condExp.sub (graded_int see (n + 1) i)).abs (i1.abs.add integrable_condExp.abs) ?_
      filter_upwards [e] with ω he
      simp only [Pi.sub_apply, graded] at he ⊢
      rw [he]
      exact abs_sub_le _ _ _
    refine h.trans ?_
    rw [sum_range_succ', add_comm]
    refine add_le_add ((integral_abs_condExp_le _).trans ((ih (i + 1)).trans (le_of_eq ?_))) (gap_size (hs i) (hs (i + 1)))
    refine sum_congr rfl fun j _ => ?_
    rw [show i + 1 + j = i + (j + 1) by ring]

end CriticSees
end Bamdp
#print axioms Bamdp.CriticSees.gap
#print axioms Bamdp.CriticSees.gap_size
#print axioms Bamdp.CriticSees.right
#print axioms Bamdp.CriticSees.right_if_shown
#print axioms Bamdp.CriticSees.steps
