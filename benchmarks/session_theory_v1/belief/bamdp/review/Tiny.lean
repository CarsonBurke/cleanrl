import BamdpTarget
open MeasureTheory ProbabilityTheory
open scoped ENNReal
namespace Bamdp.Target.Tiny

/-- Belief is Bayes' formula on a countable set of worlds. -/
theorem belief_point {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSingletonClass Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y]
    [Fintype J] [DecidableEq J] (G : World Θ J Y Pl) (μ : Measure Θ) (H : Hist J Y) (θ : Θ) :
    G.belief μ H {θ} = (∫⁻ t, G.like H t ∂μ)⁻¹ * (G.like H θ * μ {θ}) := by
  rw [World.belief, Measure.smul_apply, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, withDensity_apply _ (measurableSet_singleton θ),
    Measure.restrict_singleton, lintegral_smul_measure, lintegral_dirac, smul_eq_mul, smul_eq_mul, mul_comm (μ {θ})]

/-- On a history of chance 0 the "belief" is the zero measure. -/
theorem belief_null {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y]
    [Fintype J] [DecidableEq J] (G : World Θ J Y Pl) (μ : Measure Θ) (H : Hist J Y) (h : ∫⁻ t, G.like H t ∂μ = 0) : G.belief μ H = 0 := by
  have : μ.withDensity (G.like H) = 0 := by
    rw [withDensity_eq_zero_iff (meas_like H).aemeasurable]
    exact (lintegral_eq_zero_iff (meas_like H)).1 h
  rw [World.belief, this, smul_zero]

/-! Two worlds, states `Bool`, actions `Bool`, two steps. Start in `false`. Step 0: action `θ` leads to `true`, the other to `false`.
Step 1 pays 1 in state `true`, 0 in `false`. An outcome is (next state, paid). -/
abbrev J := Option (Fin 2 × Bool × Bool)
abbrev Y := Bool × Bool
def f : J → Bool → Y
  | none, _ => (false, false)
  | some (0, _, a), θ => (a == θ, false)
  | some (1, x, _), _ => (false, x)
noncomputable def lik (j : J) : Kernel Bool Y := Kernel.deterministic (f j) (measurable_of_countable _)
instance (j : J) : IsMarkovKernel (lik j) := by unfold lik; infer_instance
noncomputable def pay (y : Y) : ℝ≥0∞ := if y.2 then 1 else 0
abbrev Pl := Fin 2 → Unit → Bool → Bool
noncomputable abbrev G : World Bool J Y Pl := mdp lik Prod.fst (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay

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

lemma visit_eq (σ : Pl) (θ : Bool) : (G.tree σ).visit (fun j => f j θ) =
    {none, some (0, false, σ 0 () false), some (1, σ 0 () false == θ, σ 1 () (σ 0 () false == θ))} := by
  change (mdpTree _ _ _ σ).visit _ = _
  simp [mdpTree, steps, List.finRange_succ, Tree.visit, f]

lemma ret_eq (σ : Pl) (θ : Bool) : ret lik Prod.fst (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ θ = if σ 0 () false = θ then 1 else 0 := by
  rw [ret, draw_eq, lintegral_dirac]
  have := visit_eq σ θ
  change (mdpTree _ _ _ σ).visit _ = _ at this
  rw [this, Finset.sum_insert (by simp), Finset.sum_insert (by simp), Finset.sum_singleton]
  by_cases h : σ 0 () false = θ <;> simp [f, pay, h]

/-- By hand: 0 if the first action is right, else 1. -/
theorem cost_eq (σ : Pl) (θ : Bool) : G.cost σ θ = if σ 0 () false = θ then 0 else 1 := by
  change (⨆ σ', ret lik _ _ _ pay σ' θ) - ret lik _ _ _ pay σ θ = _
  have h : (⨆ σ', ret lik Prod.fst (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ' θ) = 1 := by
    refine le_antisymm (iSup_le fun σ' => ?_) ?_
    · rw [ret_eq]; split_ifs <;> simp
    · refine le_trans ?_ (le_iSup _ fun _ _ _ => θ); rw [ret_eq]; simp
  rw [h, ret_eq]; split_ifs <;> simp

/-- The chance of reaching state `true` at step 1 is 1 or 0, by world. Every plan has infinite price there in one world: `best` says nothing about this target. -/
theorem reach_eq (σ : Pl) (θ a : Bool) : G.reach σ (some (1, true, a)) θ = if σ 0 () false = θ ∧ σ 1 () true = a then 1 else 0 := by
  change (Measure.pi fun j => lik j θ) _ = _
  rw [draw_eq, Measure.dirac_apply' _ (Set.to_countable _).measurableSet]
  have hv : ((fun j => f j θ) ∈ {u | some (1, true, a) ∈ (G.tree σ).visit u}) ↔ (σ 0 () false = θ ∧ σ 1 () true = a) := by
    change some (1, true, a) ∈ (G.tree σ).visit (fun j => f j θ) ↔ _
    rw [visit_eq]
    simp only [Finset.mem_insert, Finset.mem_singleton, reduceCtorEq, Option.some.injEq, Prod.mk.injEq, false_or, true_and, Fin.one_eq_zero_iff]
    generalize σ 0 () false = p
    cases p <;> cases θ <;> simp [eq_comm]
  simp only [Set.indicator]
  by_cases h : σ 0 () false = θ ∧ σ 1 () true = a
  · rw [if_pos (hv.2 h), if_pos h]; rfl
  · rw [if_neg fun h1 => h (hv.1 h1), if_neg h]

noncomputable def even : Measure Bool := (2⁻¹ : ℝ≥0∞) • Measure.dirac false + (2⁻¹ : ℝ≥0∞) • Measure.dirac true
instance : IsProbabilityMeasure even := ⟨by simp [even, ENNReal.inv_two_add_inv_two]⟩
lemma even_int (g : Bool → ℝ≥0∞) : ∫⁻ θ, g θ ∂even = 2⁻¹ * g false + 2⁻¹ * g true := by simp [even]

theorem price_top (σ : Pl) (a : Bool) : ∫⁻ θ, price G σ (some (1, true, a)) θ ∂even = ∞ := by
  rw [even_int]; simp only [price, cost_eq, reach_eq]
  cases h : σ 0 () false <;> simp [ENNReal.div_zero]

/-- One episode: the rule, whichever `Draw` it is, loses 1/2, and so does everyone. -/
theorem one_episode {ρ} (D : Draw G ρ) : ∫⁻ θ, D.loss even 1 [] θ ∂even = 2⁻¹ := by
  have e : ∀ θ, D.loss even 1 [] θ = ∑ i, D.p (G.belief even []) i * G.cost (D.s (G.belief even []) i) θ := fun θ => by
    simp [Draw.loss, World.loss, World.total]
  have h : ∀ σ : Pl, ∫⁻ θ, G.cost σ θ ∂even = 2⁻¹ := fun σ => by
    rw [even_int]; simp only [cost_eq]; cases h : σ 0 () false <;> simp
  simp only [e]
  rw [lintegral_finsetSum _ fun _ _ => measurable_of_countable _]
  simp only [lintegral_const_mul _ (measurable_of_countable _), h]
  rw [← Finset.sum_mul, D.sum, one_mul]

/-- Learn from the first episode: the next state after the action `false`. -/
def learn : Hist J Y → Pl
  | [], _, _, _ => false
  | o :: _, _, _, _ => !((o (some (0, false, false))).getD (false, false)).1

lemma learn_known (θ : Bool) (o : J → Option Y) (ho : o (some (0, false, false)) = some (f (some (0, false, false)) θ)) :
    ∀ n H, plain G learn n (o :: H) θ = 0
  | 0, _ => rfl
  | n + 1, H => by
    have h1 := fun u => learn_known θ o ho n (H ++ [(G.tree (learn (o :: H))).seen u])
    have h2 : G.cost (learn (o :: H)) θ = 0 := by rw [cost_eq]; cases θ <;> simp [learn, ho, f]
    simp only [plain, World.loss] at h1 ⊢
    simp [World.total, h1, h2]

/-- `n + 1` episodes: the learner loses 1/2 in all, finite and not 0. -/
theorem learner (n : ℕ) : ∫⁻ θ, plain G learn (n + 1) [] θ ∂even = 2⁻¹ := by
  have h : ∀ θ, plain G learn (n + 1) [] θ = G.cost (learn []) θ := fun θ => by
    have h1 := learn_known θ ((G.tree (learn [])).seen fun j => f j θ) (by
      rw [Tree.seen_mem]; rw [visit_eq]; simp [learn]) n []
    have hd : G.draw θ = Measure.dirac fun j => f j θ := draw_eq θ
    simp only [plain, World.loss] at h1 ⊢
    simp only [World.total, Finset.univ_unique, Finset.sum_singleton, one_mul, hd, lintegral_dirac, List.nil_append]
    rw [h1, add_zero]
  simp only [h]; rw [even_int, cost_eq, cost_eq]; simp [learn]

/-- So the theorem gives a finite bound, `81 / 2`, for all numbers of episodes. -/
theorem bound : ∃ D : Draw G (1 + 2 * Fintype.card Bool * Fintype.card Bool : ℕ), ∀ n, ∫⁻ θ, D.loss even (n + 1) [] θ ∂even ≤ 81 * 2⁻¹ := by
  obtain ⟨D, h⟩ := mdp_ratio (T := 2) lik Prod.fst (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay (B := 1) (by simp) (fun y => by unfold pay; split_ifs <;> simp)
  refine ⟨D, fun n => ?_⟩
  have := h.2 even Unit (fun _ _ => 1) (fun _ => by simp) (fun H _ => learn H) (n + 1)
  have e := learner n
  simp only [plain] at e
  rw [e] at this
  refine this.trans (le_of_eq ?_)
  simp only [Fintype.card_bool]; norm_num
end Bamdp.Target.Tiny
#print axioms Bamdp.Target.Tiny.bound
