import BamdpFinal

/-!
# Replanning over a small family of plans

A plan may read the state (for a learning agent, its memory). Following one plan needs no search. The agent here
re-chooses the best-looking plan at every step and plays its first action. It earns at least what any single plan is worth,
with an exact formula for the excess, and never more than the optimum. The family can be as small as "do `a` for `m` steps,
then settle on what looks best".
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp

variable {X A O P : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O] [MeasurableSpace P]

/-- A family of plans, indexed by `P`. With `n` steps left plan `p` acts by `act n p`, then the plan becomes `next n p x'`, where
`x'` is the state reached. That the rest of a plan is again in the family is what makes replanning safe. -/
structure Plans (P X A : Type*) [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace P] where
  act : ℕ → P → X → A
  next : ℕ → P → X → P
  act_meas : ∀ n, Measurable fun q : P × X => act n q.1 q.2
  next_meas : ∀ n p, Measurable (next n p)

namespace Env

variable (E : Env X A O) (r : O → ℝ) (γ : ℝ≥0) (F : Plans P X A)

/-- Expected return of following plan `p` for `n` steps from `x`, never replanning. -/
noncomputable def planV : ℕ → X → P → ℝ
  | 0, _, _ => 0
  | n + 1, x, p => E.backup r γ (fun x' => planV n x' (F.next n p x')) x (F.act (n + 1) p x)

/-- What re-choosing a plan after this step adds to continuing with the current one. -/
noncomputable def switchGain (V : ℕ → X → ℝ) (n : ℕ) (x : X) (p : P) : ℝ :=
  E.backup r γ (V n) x (F.act (n + 1) p x) - E.planV r γ F (n + 1) x p

variable {E r γ F} {x0 : X} {W : ℕ → X → ℝ≥0∞} {N : ℕ}

lemma planV_le_envelope (hW : E.Envelope r γ W) : ∀ n x p, ‖E.planV r γ F n x p‖ₑ ≤ W n x
  | 0, x, p => by simp [planV]
  | n + 1, x, p => hW.backup_le (fun x' => planV_le_envelope hW n x' _) x _

lemma Envelope.integrable_backup (hW : E.Envelope r γ W) (hr : Measurable r) {n : ℕ} {V : X → ℝ} (hV : Measurable V)
    (hVW : ∀ x, ‖V x‖ₑ ≤ W n x) {x : X} (hx : W (n + 1) x ≠ ∞) (a : A) :
    Integrable (fun o => r o + γ * V (E.step x a o)) (E.obs (x, a)) := by
  refine ⟨(hr.add ((hV.comp (step_meas' x a)).const_mul _)).aestronglyMeasurable, ?_⟩
  refine lt_of_le_of_lt (le_trans (lintegral_mono fun o => ?_) (hW.step n x a)) hx.lt_top
  refine le_trans (eNorm_add_le _ _) ?_
  gcongr
  rw [eNorm_mul]
  gcongr
  · simp
  · exact hVW _

variable [Countable P] [MeasurableSingletonClass P]

lemma measurable_planV (hr : Measurable r) : ∀ n, Measurable fun q : X × P => E.planV r γ F n q.1 q.2
  | 0 => measurable_const
  | n + 1 => by
    refine measurable_from_prod_countable_left fun p => ?_
    have h1 : Measurable fun x' => E.planV r γ F n x' (F.next n p x') :=
      (measurable_planV hr n).comp (measurable_id.prodMk (F.next_meas n p))
    have h2 : Measurable fun x => F.act (n + 1) p x := (F.act_meas (n + 1)).comp (measurable_const.prodMk measurable_id)
    have h3 := (measurable_backup (E := E) (γ := γ) hr h1).comp (measurable_id.prodMk h2)
    simpa only [planV, Function.comp_def, id] using h3

variable {b : ℕ → X → P}

lemma measurable_replan (hb : IsGreedy (E.planV r γ F) b) (n : ℕ) : Measurable fun x => F.act n (b n x) x :=
  (F.act_meas n).comp ((hb.meas n).prodMk measurable_id)

/-- **Switching never hurts, at any state.** -/
theorem switchGain_nonneg (hW : E.Envelope r γ W) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞)
    (hb : IsGreedy (E.planV r γ F) b) (n : ℕ) (x : X) (p : P) :
    0 ≤ E.switchGain r γ F (claimed (E.planV r γ F)) n x p := by
  have hc := claimed_le_envelope hb (planV_le_envelope (F := F) hW)
  have h1 : Measurable fun x' => E.planV r γ F n x' (F.next n p x') :=
    (measurable_planV hr n).comp (measurable_id.prodMk (F.next_meas n p))
  refine sub_nonneg.2 (integral_mono (hW.integrable_backup hr h1 (fun x' => planV_le_envelope hW n x' _) (hfin _ _) _)
    (hW.integrable_backup hr (measurable_claimed hb (measurable_planV hr) n) (hc n) (hfin _ _) _) fun o => ?_)
  refine add_le_add_right (mul_le_mul_of_nonneg_left ?_ γ.2) _
  cases n with
  | zero => simp [planV, claimed]
  | succ n => rw [hb.claimed_eq]; exact hb.le _ _ _

/-- **What replanning earns, exactly**: the best plan's value at the start plus the gains from switching met on the way. -/
theorem ret_replan_eq (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : W N x0 ≠ ∞)
    (hb : IsGreedy (E.planV r γ F) b) :
    E.ret x0 (E.play x0 N (fun n x => F.act n (b n x) x) (measurable_replan hb)) r γ N = claimed (E.planV r γ F) N x0
      + ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
          ∫ h, E.switchGain r γ F (claimed (E.planV r γ F)) (N - 1 - j) (E.state x0 j h) (b (N - j) (E.state x0 j h))
            ∂(E.law x0 (E.play x0 N (fun n x => F.act n (b n x) x) (measurable_replan hb)) j) := by
  have mc := measurable_claimed hb (measurable_planV (E := E) (γ := γ) (F := F) hr)
  have h := value_sub_ret hW hγ hr hfin mc (claimed_le_envelope hb (planV_le_envelope hW)) (fun _ => rfl)
    (E.play x0 N (fun n x => F.act n (b n x) x) (measurable_replan hb))
  rw [h, add_assoc, ← Finset.sum_add_distrib, Finset.sum_eq_zero, add_zero]
  intro j hj
  have hj' := Finset.mem_range.1 hj
  have e : N - 1 - j + 1 = N - j := by omega
  rw [integral_visit_det (measurable_replan hb (N - j)) rfl
      (F := fun x a => claimed (E.planV r γ F) (N - 1 - j + 1) x - E.backup r γ (claimed (E.planV r γ F) (N - 1 - j)) x a)
      (((mc _).comp measurable_fst).sub (measurable_backup hr (mc _))), ← mul_add]
  refine mul_eq_zero_of_right _ ?_
  rw [← eq_neg_iff_add_eq_zero, ← integral_neg]
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  have hx := hb.claimed_eq (N - 1 - j) (E.state x0 j h)
  simp only [switchGain, e] at hx ⊢
  rw [hx]
  ring

/-- **Replanning is at least as good as every plan in the family.** -/
theorem planV_le_ret_replan (hW : E.Envelope r γ W) (hγ : 0 < γ) (hr : Measurable r) (hfin : ∀ n x, W n x ≠ ∞)
    (hb : IsGreedy (E.planV r γ F) b) (p : P) :
    E.planV r γ F N x0 p ≤ E.ret x0 (E.play x0 N (fun n x => F.act n (b n x) x) (measurable_replan hb)) r γ N := by
  rw [ret_replan_eq hW hγ hr (hfin _ _) hb]
  refine le_add_of_le_of_nonneg ?_ (Finset.sum_nonneg fun j _ => mul_nonneg (by positivity)
    (integral_nonneg fun h => switchGain_nonneg hW hr hfin hb _ _ _))
  cases N with
  | zero => simp [planV, claimed]
  | succ n => rw [hb.claimed_eq]; exact hb.le _ _ _

end Env

namespace DensityModel

variable {Θ S Z : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] {ν : Measure Θ} {μ : Measure O}
  [Finite P] [Nonempty P] [MeasurableSingletonClass P]

/-- **For a learning agent.** The memory is an exact posterior, returns are averaged over the unknown world, and the plan
values are computed inside the memory. A measurable way to pick the best plan exists, and replanning with it earns at least
every plan's value and at most the Bayes optimum. -/
theorem replan_sound [SigmaFinite ν] [SigmaFinite μ] (D : DensityModel ν μ S Z A) [Finite A] [Nonempty A] [MeasurableSingletonClass A]
    {r : O → ℝ} {γ : ℝ≥0} {w : ℕ → Z → ℝ} (hγ : 0 < γ) (hr : Measurable r) (hw : D.Growth r γ w) (F : Plans P Z A) (z0 : Z)
    (N : ℕ) : ∃ b : ℕ → Z → P, ∃ hb : IsGreedy (D.memory.planV r γ F) b,
      (∀ p, D.memory.planV r γ F N z0 p ≤
        D.bayesReturn r γ z0 N (D.play z0 N (fun n z => F.act n (b n z) z) (Env.measurable_replan hb))) ∧
      D.bayesReturn r γ z0 N (D.play z0 N (fun n z => F.act n (b n z) z) (Env.measurable_replan hb)) ≤ D.V r γ N z0 := by
  obtain ⟨b, hb⟩ := exists_greedy (Q := D.memory.planV r γ F) fun n p =>
    (Env.measurable_planV (E := D.memory) (γ := γ) (F := F) hr n).comp (measurable_id.prodMk measurable_const)
  refine ⟨b, hb, fun p => ?_, (bayes_optimal hγ hr hw z0 N).1.2 ⟨_, rfl⟩⟩
  rw [bayesReturn_eq hγ hr hw]
  exact Env.planV_le_ret_replan (hw.envelope hr) hγ hr (fun _ _ => ENNReal.ofReal_ne_top) hb p

end DensityModel

end Bamdp

#print axioms Bamdp.Env.ret_replan_eq
#print axioms Bamdp.DensityModel.replan_sound
