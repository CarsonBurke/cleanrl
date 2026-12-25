import BamdpTarget
open MeasureTheory ProbabilityTheory
open scoped ENNReal
namespace Bamdp.Target.GapFixed
abbrev J := Option (Fin 1 × Unit × Bool)
def f : J → Bool → Bool
  | none, θ => θ
  | some (_, _, a), θ => a == θ
noncomputable def lik (j : J) : Kernel Bool Bool := Kernel.deterministic (f j) (measurable_of_countable _)
instance (j : J) : IsMarkovKernel (lik j) := by unfold lik; infer_instance
noncomputable def pay (y : Bool) : ℝ≥0∞ := if y then 1 else 0
noncomputable abbrev G : World Bool J Bool (Fin 1 → Bool → Unit → Bool) := mdp lik (fun _ => ()) (fun m _ _ _ => m) id pay
lemma draw_eq (θ : Bool) : (Measure.pi fun j => lik j θ) = Measure.dirac fun j => f j θ := by
  have : ∀ j, lik j θ = Measure.dirac (f j θ) := fun j => Kernel.deterministic_apply _ _
  simp only [this]
  refine Measure.pi_eq fun s _ => ?_
  rw [Measure.dirac_apply' _ (Set.to_countable _).measurableSet]
  simp only [Measure.dirac_apply]
  by_cases h : ∀ j, f j θ ∈ s j
  · simp [Set.indicator, Set.mem_pi, h]
  · have h' := h; push Not at h; obtain ⟨j, hj⟩ := h
    rw [Finset.prod_eq_zero (Finset.mem_univ j) (by simp [hj])]
    simp [Set.indicator, Set.mem_pi, h']
lemma ret_eq (σ) (θ : Bool) : ret lik (fun _ => ()) (fun m _ _ _ => m) id pay σ θ = pay θ + if σ 0 θ () = θ then 1 else 0 := by
  rw [ret, draw_eq, lintegral_dirac]
  have : (mdpTree (fun _ => ()) (fun m _ _ _ => m) id σ).visit (fun j => f j θ) = {none, some (0, (), σ 0 θ ())} := by
    simp [mdpTree, steps, List.finRange_succ, Tree.visit, f]
  rw [this, Finset.sum_insert (by simp), Finset.sum_singleton]
  change pay θ + pay (σ 0 θ () == θ) = _
  by_cases h : σ 0 θ () = θ <;> simp [pay, h]
/-- An agent that reads the first outcome loses nothing. -/
theorem reader (θ : Bool) : G.cost (fun _ m _ => m) θ = 0 := by
  change (⨆ σ', ret lik _ _ _ pay σ' θ) - ret lik _ _ _ pay _ θ = _
  refine tsub_eq_zero_iff_le.2 (iSup_le fun σ' => ?_)
  rw [ret_eq, ret_eq]; split_ifs <;> simp_all
end Bamdp.Target.GapFixed
#print axioms Bamdp.Target.GapFixed.reader
