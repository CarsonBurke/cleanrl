import BamdpNear

/-!
# A target rule that needs only ordinary planning, for known moves

The rule of `BamdpTarget` wants, for each target `j`, the plan with the least average over worlds of loss / chance of a visit to `j`. That is no planning problem in general. It is one when the moves are
known: the first state and the next state after each step, state and action have the same law in every world, and only pay is unknown (`known_moves`). Beliefs about pay may be any, also linked between states.

`search_ratio`. Work in the average world: the known moves, and the mean pay under the belief. The *hope* is the expected pay once the world is known, an average of best returns in single worlds.
* If some plan earns the hope in the average world, play it.
* Else pay a bonus `b` for a visit to `j` and look for a `b` where the best plan earns at least the hope, and with `b / c` no plan earns more than the hope. The price of that plan is at most `c` times the least
  (`found_near`). Such a `b` exists for every `c ≥ 1`: the least price itself (`exists_found`).
* Leave out targets that no plan reaches (`search_draw`).
Draw `j` with chance proportional to 1 / expected loss of its plan. The loss over `N` episodes is at most `c (1 + T S A)(1 + T S)` times that of any other agent that picks a step-and-state plan each episode.

Cost of the rule. Each trial of a `b` is one planning problem with `T` steps (`one_problem`). The hope is not: it averages the best return over the worlds of the belief. With doubling, `c = 2` needs a start at which `b / 2`
fails, so halve first if the first `b` works. How many trials that takes is not bounded here.

`rough_ratio`: the same search with an estimated hope and estimated returns, which together give the loss of each plan to within `e` per episode. Raise the hope by `2 e`, search, and draw `j` with chance proportional to
1 / (raised hope - estimated return of its plan). Factor `9 c |J| r`, and an added cost of `N e`, some of which cannot be avoided (`error_costs`). Such a bonus exists for every `c ≥ 1` (`rough_exists`). The rule needs `e`.

`nominal_ratio`: moves known to a factor. If every chance of a visit is within a factor `k` of a nominal one in all worlds, judge plans by expected loss / nominal chance, keep plans as in `BamdpNear`, and pay `k⁶`. Two limits. A visit
that is impossible in one world must be impossible in all. And when moves differ between worlds I have not shown that finding the plan is ordinary planning, as the expected loss is then no longer a return in one known problem.

Unknown moves. The bonus search would then find the least (average loss) / (average chance of a visit) instead of the average of the quotients. That breaks the factor `|J| r` of `target_ratio`, by computation and not in Lean
(`ratio_average.py`). In world 0, of prior `q = 2^-L`, test `a` always says yes and all doors are shut. In the others it says yes with chance 1/2 and one door is open. Plan S goes to `j` after a yes, plan D_i through door `i`.
World 0 never lets D_i reach `j`, but the average chance hides that, so D_i looks cheap until world 0 is likely, and the rule goes on testing `a`. With `L = 40` it loses about 490 times what S loses, where `|J| r = 204`, and with
`L = 160` about 3,000 times, where `|J| r = 444`. The average of the quotients gives 103 and 232. The example has `L + 62` targets, so it does not exclude a larger polynomial in `|J|` for the average rule.
So with unknown moves a plan must do well in each believed world that matters, and I have no planning problem that finds it. Whether averages are enough when outcomes of different targets are independent a priori is open.

Assumed: finite states and actions, plans by step and state, bounded pay, countably many outcomes.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
set_option linter.deprecated false
namespace Bamdp
namespace Target

variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
  {G : World Θ J Y Pl} {μ : Measure Θ}

/-! ### What a visit shows does not depend on getting there -/

lemma Tree.mem_update (j : J) (y : Y) : ∀ (t : Tree J Y) (u : J → Y), j ∈ t.visit u → j ∈ t.visit (Function.update u j y)
  | .stop, u, h => by simp [Tree.visit] at h
  | .ask i k, u, h => by
    by_cases hi : i = j
    · subst hi; exact Finset.mem_insert_self _ _
    · rcases Finset.mem_insert.1 h with h | h
      · exact absurd h.symm hi
      · refine Finset.mem_insert_of_mem ?_
        rw [Function.update_of_ne hi]; exact Tree.mem_update j y _ _ h

lemma Tree.mem_update_iff (j : J) (y : Y) (t : Tree J Y) (u : J → Y) : j ∈ t.visit (Function.update u j y) ↔ j ∈ t.visit u :=
  ⟨fun h => by have := Tree.mem_update j (u j) t _ h; rwa [Function.update_idem, Function.update_eq_self] at this, Tree.mem_update j y t u⟩

/-- Drawing the outcome of one target anew does not change the law of an episode. -/
lemma redraw (j : J) (θ : Θ) {f : (J → Y) → ℝ≥0∞} : ∫⁻ u, f u ∂G.draw θ = ∫⁻ u, ∫⁻ y, f (Function.update u j y) ∂G.lik j θ ∂G.draw θ := by
  have m : Measurable fun q : (J → Y) × Y => Function.update q.1 j q.2 := Measurable.of_discrete
  have e : ((G.draw θ).prod (G.lik j θ)).map (fun q => Function.update q.1 j q.2) = G.draw θ := by
    refine (Measure.pi_eq fun s hs => ?_).symm
    rw [Measure.map_apply m (MeasurableSet.univ_pi hs)]
    have h1 : (fun q : (J → Y) × Y => Function.update q.1 j q.2) ⁻¹' Set.univ.pi s = (Set.univ.pi (Function.update s j Set.univ)) ×ˢ s j := by
      ext ⟨u, y⟩
      simp only [Set.mem_preimage, Set.mem_univ_pi, Set.mem_prod]
      constructor
      · refine fun h => ⟨fun i => ?_, by simpa using h j⟩
        by_cases hi : i = j
        · subst hi; simp
        · simpa [Function.update_of_ne hi] using h i
      · rintro ⟨h, h'⟩ i
        by_cases hi : i = j
        · subst hi; simpa using h'
        · simpa [Function.update_of_ne hi] using h i
    rw [h1, Measure.prod_prod, World.draw, Measure.pi_pi, ← Finset.mul_prod_erase _ (fun i => G.lik i θ (s i)) (Finset.mem_univ j),
      ← Finset.mul_prod_erase _ (fun i => G.lik i θ (Function.update s j Set.univ i)) (Finset.mem_univ j), Function.update_self, measure_univ, one_mul, mul_comm]
    congr 1
    exact Finset.prod_congr rfl fun i hi => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
  nth_rw 1 [← e]
  rw [lintegral_map Measurable.of_discrete m, lintegral_prod _ Measurable.of_discrete.aemeasurable]

/-- Expected value of what a visit to `j` gives: chance of the visit times what `j` gives on average. -/
lemma visit_value (σ : Pl) (j : J) (θ : Θ) (f : Y → ℝ≥0∞) :
    ∫⁻ u, (if j ∈ (G.tree σ).visit u then f (u j) else 0) ∂G.draw θ = G.reach σ j θ * ∫⁻ y, f y ∂G.lik j θ := by
  rw [redraw j θ]
  have e : ∀ u, ∫⁻ y, (if j ∈ (G.tree σ).visit (Function.update u j y) then f (Function.update u j y j) else 0) ∂G.lik j θ =
      {u | j ∈ (G.tree σ).visit u}.indicator (fun _ => ∫⁻ y, f y ∂G.lik j θ) u := fun u => by
    simp only [Tree.mem_update_iff, Function.update_self]
    by_cases h : j ∈ (G.tree σ).visit u <;> simp [Set.indicator, h]
  rw [lintegral_congr e, lintegral_indicator_const (Set.to_countable _).measurableSet, mul_comm]; rfl

lemma belief_fin [IsProbabilityMeasure μ] (H : Hist J Y) : G.belief μ H Set.univ ≠ ∞ := by
  have ht : ∫⁻ θ, G.like H θ ∂μ ≠ ∞ := ((lintegral_mono fun θ => like_le (G := G) H θ).trans_lt (by simp)).ne
  have := belief_lintegral (G := G) (μ := μ) H (f := fun _ => 1) measurable_const
  simp only [lintegral_const, one_mul, mul_one] at this
  rw [this]
  by_cases h0 : ∫⁻ θ, G.like H θ ∂μ = 0
  · simp [h0]
  · rw [ENNReal.inv_mul_cancel h0 ht]; exact ENNReal.one_ne_top

/-- **The search with estimates.** The chance `R σ j` of a visit does not depend on the world. `h H`: estimated hope. `v H σ`: estimated return of plan `σ`. Together they give its loss to within `e > 0`.
For each target that some plan reaches, search with the hope raised by `2 e`: find a bonus `b` with which plan `s H j` earns that much, while with `b / c` no plan earns more. Draw so that each such target gets at least its
share of `h H + 2 e - v H (s H j)`. Then the loss is at most `9 c |J| r` times (loss of any other agent + `N e`). -/
theorem rough_ratio [IsProbabilityMeasure μ] [Finite Pl] [Nonempty Pl] {clock : Finset J} {r : ℕ} {c e : ℝ≥0∞} (he : e ≠ 0) (hc0 : c ≠ 0) (hct : c ≠ ∞) {R : Pl → J → ℝ≥0∞} (hR : ∀ σ j θ, G.reach σ j θ = R σ j)
    {h : Hist J Y → ℝ≥0∞} {v : Hist J Y → Pl → ℝ≥0∞} (hv : ∀ H σ, v H σ ≠ ∞)
    (h1 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost σ) + v H σ ≤ h H + e)
    (h2 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → h H ≤ expect G μ H (G.cost σ) + v H σ + e) {s : Hist J Y → J → Pl}
    (hs : ∀ H j, IsProbabilityMeasure (G.belief μ H) → (∃ σ, R σ j ≠ 0) → ∃ b, h H + 2 * e ≤ v H (s H j) + R (s H j) j * b ∧ ∀ σ, v H σ + R σ j * (b / c) ≤ h H + 2 * e)
    (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) {p : Hist J Y → J → ℝ≥0∞} (hp : ∀ H, ∑ i, p H i = 1)
    (hsh : ∀ H j, IsProbabilityMeasure (G.belief μ H) → (∃ σ, R σ j ≠ 0) →
      ∑ i, p H i * (h H + 2 * e - v H (s H i)) ≤ Fintype.card J * (p H j * (h H + 2 * e - v H (s H j))))
    {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl} (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, G.loss p s N [] θ ∂μ ≤ 9 * c * Fintype.card J * r * (∫⁻ θ, G.loss w t N [] θ ∂μ + N * e) := by
  have l1 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost σ) + e ≤ h H + 2 * e - v H σ := fun H σ hP =>
    ENNReal.le_sub_of_add_le_right (hv H σ) (by
      calc _ = expect G μ H (G.cost σ) + v H σ + e := by ring
        _ ≤ h H + e + e := add_le_add (h1 H σ hP) le_rfl
        _ = _ := by ring)
  refine predicted_ratio (m := fun H σ => h H + 2 * e - v H σ) hR l1 (fun H σ hP => tsub_le_iff_right.2 ?_) (fun H σ j hP => ?_) hk hr hp hsh hw N
  · calc _ ≤ expect G μ H (G.cost σ) + v H σ + e + 2 * e := add_le_add (h2 H σ hP) le_rfl
      _ = _ := by ring
  have m0 : h H + 2 * e - v H σ ≠ 0 := fun h0 => he (nonpos_iff_eq_zero.1 (le_add_self.trans ((l1 H σ hP).trans h0.le)))
  by_cases hσ : R σ j = 0
  · simp only [hσ]; rw [ENNReal.div_zero m0, ENNReal.mul_top hc0]; exact le_top
  obtain ⟨θ₀⟩ : Nonempty Θ := by
    by_contra hne; rw [not_nonempty_iff] at hne; exact IsProbabilityMeasure.ne_zero μ (Measure.eq_zero_of_isEmpty μ)
  have hRt : R σ j ≠ ∞ := by rw [← hR σ j θ₀]; exact (prob_le_one.trans_lt ENNReal.one_lt_top).ne
  obtain ⟨b, b1, b2⟩ := hs H j hP ⟨σ, hσ⟩
  calc _ ≤ b := ENNReal.div_le_of_le_mul (by rw [tsub_le_iff_left, mul_comm b]; exact b1)
    _ = c * (b / c) := (ENNReal.mul_div_cancel hc0 hct).symm
    _ ≤ _ := mul_le_mul_right ((ENNReal.le_div_iff_mul_le (Or.inl hσ) (Or.inl hRt)).2 (by rw [mul_comm]; exact ENNReal.le_sub_of_add_le_left (hv H σ) (b2 σ))) _

/-- The search with estimates can succeed for every `c ≥ 1`, `k` being the raised hope: some plan and bonus do what `rough_ratio` asks. -/
theorem rough_exists [Finite Pl] {R : Pl → J → ℝ≥0∞} (hRt : ∀ σ j, R σ j ≠ ∞) {k c : ℝ≥0∞} (hc : 1 ≤ c) {v : Pl → ℝ≥0∞} (hv : ∀ σ, v σ ≤ k) (j : J)
    (h : ∃ σ, R σ j ≠ 0) : ∃ s b, k ≤ v s + R s j * b ∧ ∀ σ, v σ + R σ j * (b / c) ≤ k := by
  haveI : Nonempty {σ // R σ j ≠ 0} := ⟨⟨h.choose, h.choose_spec⟩⟩
  obtain ⟨⟨s, hs⟩, hm⟩ := Finite.exists_min fun σ : {σ // R σ j ≠ 0} => (k - v σ) / R σ j
  refine ⟨s, (k - v s) / R s j, ?_, fun σ => ?_⟩
  · rw [ENNReal.mul_div_cancel hs (hRt _ _)]; exact le_add_tsub
  · by_cases h0 : R σ j = 0
    · rw [h0, zero_mul, add_zero]; exact hv σ
    calc _ ≤ v σ + R σ j * ((k - v σ) / R σ j) := add_le_add le_rfl (mul_le_mul_right ((ENNReal.div_le_of_le_mul (le_mul_of_one_le_right zero_le hc)).trans (hm ⟨σ, h0⟩)) _)
      _ = k := by rw [ENNReal.mul_div_cancel h0 (hRt _ _), add_tsub_cancel_of_le (hv σ)]

/-- **Moves known to a factor.** `R σ j` is within a factor `k` of the chance of a visit in every world. Judge a plan by expected loss / `R σ j`, propose plans within a
factor `c` of the least on that scale, and keep the old plan unless the new one is lower by a factor `k ^ 2`. Then the loss is at most `k ^ 6 c ρ r` times that of any other agent. -/
theorem nominal_ratio [IsProbabilityMeasure μ] {clock : Finset J} {r : ℕ} {c ρ k : ℝ≥0∞} (hk1 : 1 ≤ k) (hkt : k ≠ ∞) {R : Pl → J → ℝ≥0∞}
    (h1 : ∀ σ j θ, R σ j ≤ k * G.reach σ j θ) (h2 : ∀ σ j θ, G.reach σ j θ ≤ k * R σ j) {q : Hist J Y → J → Pl}
    (hq : ∀ H σ j, expect G μ H (G.cost (q H j)) / R (q H j) j ≤ c * (expect G μ H (G.cost σ) / R σ j))
    (D : Sharer G μ ρ) (hD : D.s = keepRule k (fun H σ j => expect G μ H (G.cost σ) / R σ j) q)
    (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl} (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, D.loss N [] θ ∂μ ≤ k ^ 6 * c * ρ * r * ∫⁻ θ, G.loss w t N [] θ ∂μ := by
  have k0 : k ≠ 0 := (zero_lt_one.trans_le hk1).ne'
  have e : ∀ H σ j, expect G μ H (fun θ => G.cost σ θ / R σ j) = expect G μ H (G.cost σ) / R σ j := fun H σ j => by
    simp only [expect, div_eq_mul_inv]; exact lintegral_mul_const _ (G.cost_meas σ)
  have up : ∀ H σ j, expect G μ H (price G σ j) ≤ k * (expect G μ H (G.cost σ) / R σ j) := fun H σ j => by
    rw [← e, expect, expect, ← lintegral_const_mul _ ((G.cost_meas σ).div_const _)]
    refine lintegral_mono fun θ => ?_
    change G.cost σ θ / _ ≤ _
    rw [← mul_div_assoc, ← ENNReal.mul_div_mul_left _ (G.reach σ j θ) k0 hkt]
    exact ENNReal.div_le_div_left (h1 σ j θ) _
  have dn : ∀ H σ j, expect G μ H (G.cost σ) / R σ j ≤ k * expect G μ H (price G σ j) := fun H σ j => by
    rw [← e, expect, expect, ← lintegral_const_mul _ (meas_price G σ j)]
    refine lintegral_mono fun θ => ?_
    change _ ≤ k * (G.cost σ θ / _)
    rw [← mul_div_assoc, ← ENNReal.mul_div_mul_left _ (R σ j) k0 hkt]
    exact ENNReal.div_le_div_left (h2 σ j θ) _
  have hq' : ∀ H σ j, expect G μ H (price G (q H j) j) ≤ k ^ 2 * c * expect G μ H (price G σ j) := fun H σ j =>
    calc _ ≤ k * (c * (k * expect G μ H (price G σ j))) := (up _ _ _).trans (mul_le_mul_right ((hq H σ j).trans (mul_le_mul_right (dn _ _ _) _)) _)
      _ = _ := by ring
  have hk' := keepRule_ok (P := fun H σ j => expect G μ H (G.cost σ) / R σ j) hk1 hkt (fun H σ j _ => up H σ j) (fun H σ j _ => dn H σ j) hq'
  have := near_ratio D (t := t) (c := k ^ 4 * (k ^ 2 * c)) (fun H σ j => by rw [hD]; exact hk'.2 H σ j) (fun H o j => by rw [hD]; exact hk'.1 H o j) hk hr hw N
  calc _ ≤ _ := this
    _ = _ := by ring

/-! ### Known moves -/

section Mdp
variable {S A : Type*} [Fintype S] [Fintype A] {T : ℕ} [DecidableEq S] [DecidableEq A] (lik : Option (Fin T × S × A) → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)]
  (nxt : Y → S) (pay : Y → ℝ≥0∞)

/-- An episodic problem with plans that act by step and state. -/
noncomputable abbrev game : World Θ (Option (Fin T × S × A)) Y (Fin T → Unit → S → A) := mdp lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay

lemma steps_state (σ : Fin T → Unit → S → A) (u : Option (Fin T × S × A) → Y) : ∀ l m x,
    (steps nxt (fun (_ : Unit) _ _ _ => ()) σ l m x).visit u = (steps (id : S → S) (fun (_ : Unit) _ _ _ => ()) σ l m x).visit fun j => nxt (u j)
  | [], _, _ => rfl
  | t :: l, m, x => by simp only [steps, Tree.visit, id]; rw [steps_state σ u l]

lemma tree_state (σ : Fin T → Unit → S → A) (u : Option (Fin T × S × A) → Y) :
    ((game lik nxt pay).tree σ).visit u = (mdpTree (id : S → S) (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) σ).visit fun j => nxt (u j) := by
  change (mdpTree nxt _ (fun _ => ()) σ).visit u = _
  simp only [mdpTree, Tree.visit, id]; rw [steps_state nxt]

lemma reach_law [MeasurableSpace S] [MeasurableSingletonClass S] (σ j) (θ : Θ) : (game lik nxt pay).reach σ j θ =
    (Measure.pi fun i => (lik i θ).map nxt) {v | j ∈ (mdpTree (id : S → S) (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) σ).visit v} := by
  have m : Measurable nxt := measurable_of_countable _
  have m2 : Measurable fun (u : Option (Fin T × S × A) → Y) i => nxt (u i) := Measurable.of_discrete
  have hP : ∀ j, IsProbabilityMeasure ((lik j θ).map nxt) := fun j => inferInstance
  rw [← Measure.pi_map_pi fun j => m.aemeasurable, Measure.map_apply m2 (Set.to_countable _).measurableSet]
  refine congrArg (Measure.pi fun j => lik j θ) (Set.ext fun u => ?_)
  change j ∈ ((game lik nxt pay).tree σ).visit u ↔ _
  rw [tree_state]; rfl

/-- Chances of visits depend on the law of the next state only. -/
lemma reach_congr {Θ' Y' : Type*} [MeasurableSpace Θ'] [MeasurableSpace Y'] [MeasurableSingletonClass Y'] [Countable Y'] [Inhabited Y'] [MeasurableSpace S] [MeasurableSingletonClass S]
    (lik' : Option (Fin T × S × A) → Kernel Θ' Y') [∀ j, IsMarkovKernel (lik' j)] (nxt' : Y' → S) (pay' : Y' → ℝ≥0∞) {θ : Θ} {θ' : Θ'}
    (h : ∀ j, (lik j θ).map nxt = (lik' j θ').map nxt') (σ j) : (game lik nxt pay).reach σ j θ = (game lik' nxt' pay').reach σ j θ' := by
  rw [reach_law, reach_law]; simp only [h]

variable [MeasurableSpace S] [MeasurableSingletonClass S]

/-- The return is the sum over targets of chance of a visit times mean pay there. -/
lemma ret_eq (σ : Fin T → Unit → S → A) (θ : Θ) :
    ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ θ = ∑ j, (game lik nxt pay).reach σ j θ * ∫⁻ y, pay y ∂lik j θ := by
  have e : ∀ u : Option (Fin T × S × A) → Y, ∑ j ∈ (mdpTree nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) σ).visit u, pay (u j) =
      ∑ j, if j ∈ ((game lik nxt pay).tree σ).visit u then pay (u j) else 0 := fun u => by
    rw [← Finset.sum_filter]; exact Finset.sum_congr (by ext j; simp; rfl) fun _ _ => rfl
  rw [ret, lintegral_congr e, lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
  exact Finset.sum_congr rfl fun j _ => visit_value (G := game lik nxt pay) σ j θ pay

/-- What the agent expects to earn once it knows the world. -/
noncomputable def hope (μ : Measure Θ) (H : Hist (Option (Fin T × S × A)) Y) : ℝ≥0∞ :=
  expect (game lik nxt pay) μ H fun θ => ⨆ σ, ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ θ

/-- Mean pay of target `j`, by what is believed. -/
noncomputable def meanPay (μ : Measure Θ) (H : Hist (Option (Fin T × S × A)) Y) (j : Option (Fin T × S × A)) : ℝ≥0∞ :=
  expect (game lik nxt pay) μ H fun θ => ∫⁻ y, pay y ∂lik j θ

/-- Return of plan `σ` in the average world: moves with chances of visits `R`, mean pay, and a bonus `b` on target `j`. -/
noncomputable def bonusReturn (R : (Fin T → Unit → S → A) → Option (Fin T × S × A) → ℝ≥0∞) (μ : Measure Θ) (H : Hist (Option (Fin T × S × A)) Y)
    (j : Option (Fin T × S × A)) (b : ℝ≥0∞) (σ : Fin T → Unit → S → A) : ℝ≥0∞ :=
  ∑ i, R σ i * (meanPay lik nxt pay μ H i + if i = j then b else 0)

variable [IsProbabilityMeasure μ] {R : (Fin T → Unit → S → A) → Option (Fin T × S × A) → ℝ≥0∞} {B : ℝ≥0∞}

section
variable {lik nxt pay}

lemma bonus_split (H j b σ) : bonusReturn lik nxt pay R μ H j b σ = ∑ i, R σ i * meanPay lik nxt pay μ H i + R σ j * b := by
  simp only [bonusReturn, mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]

variable (hR : ∀ σ j θ, (game lik nxt pay).reach σ j θ = R σ j)
include hR

lemma meas_mean (j) : Measurable fun θ => ∫⁻ y, pay y ∂lik j θ := Measurable.lintegral_kernel Measurable.of_discrete

lemma mean_ret (H σ) : ∑ i, R σ i * meanPay lik nxt pay μ H i = expect (game lik nxt pay) μ H (ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ) := by
  unfold expect meanPay
  rw [lintegral_congr fun θ => ret_eq lik nxt pay σ θ]
  simp only [hR]
  rw [lintegral_finsetSum _ fun j _ => (meas_mean hR j).const_mul _]
  exact Finset.sum_congr rfl fun j _ => (lintegral_const_mul _ (meas_mean hR j)).symm

lemma mean_fin (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) (H σ) : ∑ i, R σ i * meanPay lik nxt pay μ H i ≠ ∞ := by
  rw [mean_ret hR]
  refine ((lintegral_mono fun θ => ret_le lik nxt _ (fun _ => ()) pay hpay σ θ).trans_lt ?_).ne
  rw [lintegral_const]
  exact ENNReal.mul_lt_top (ENNReal.mul_lt_top (ENNReal.natCast_lt_top _) (lt_top_iff_ne_top.2 hB)) (lt_top_iff_ne_top.2 (belief_fin H))

lemma hope_fin (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) (H) : hope lik nxt pay μ H ≠ ∞ := by
  refine ((lintegral_mono fun θ => iSup_le fun σ => ret_le lik nxt _ (fun _ => ()) pay hpay σ θ).trans_lt ?_).ne
  rw [lintegral_const]
  exact ENNReal.mul_lt_top (ENNReal.mul_lt_top (ENNReal.natCast_lt_top _) (lt_top_iff_ne_top.2 hB)) (lt_top_iff_ne_top.2 (belief_fin H))

/-- With known moves the expected loss of a plan is what the agent hopes to earn minus the return of the plan in the average world. -/
lemma expect_cost (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) (H σ) :
    expect (game lik nxt pay) μ H ((game lik nxt pay).cost σ) = hope lik nxt pay μ H - ∑ i, R σ i * meanPay lik nxt pay μ H i := by
  have hfin := mean_fin (μ := μ) hR hB hpay H σ
  rw [mean_ret hR] at hfin ⊢
  exact lintegral_sub (meas_ret lik nxt _ (fun _ => ()) pay σ) hfin (Filter.Eventually.of_forall fun θ => le_iSup (fun σ' => ret lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay σ' θ) σ)

lemma expect_price (H σ j) : expect (game lik nxt pay) μ H (price (game lik nxt pay) σ j) = expect (game lik nxt pay) μ H ((game lik nxt pay).cost σ) / R σ j := by
  unfold expect price
  simp only [hR, div_eq_mul_inv]
  exact lintegral_mul_const _ ((game lik nxt pay).cost_meas σ)

lemma reach_fin (ν : Measure Θ) [IsProbabilityMeasure ν] (σ j) : R σ j ≠ ∞ := by
  obtain ⟨θ⟩ : Nonempty Θ := by
    by_contra hne; rw [not_nonempty_iff] at hne; exact IsProbabilityMeasure.ne_zero ν (Measure.eq_zero_of_isEmpty ν)
  rw [← hR σ j θ]; exact (prob_le_one.trans_lt ENNReal.one_lt_top).ne

omit hR in
/-- What the search for the plan of target `j` returns. If some plan earns the hope in the average world, a plan that does. Otherwise, if some plan can reach `j`,
a plan that earns the hope with a bonus `b` on `j`, where no plan earns more than the hope with the bonus `b / c`. Otherwise any plan. -/
def Found (lik : Option (Fin T × S × A) → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)] (nxt : Y → S) (pay : Y → ℝ≥0∞) (R : (Fin T → Unit → S → A) → Option (Fin T × S × A) → ℝ≥0∞)
    (μ : Measure Θ) (c : ℝ≥0∞) (H : Hist (Option (Fin T × S × A)) Y) (j : Option (Fin T × S × A)) (s : Fin T → Unit → S → A) : Prop :=
  ((∃ σ, hope lik nxt pay μ H ≤ bonusReturn lik nxt pay R μ H j 0 σ) → hope lik nxt pay μ H ≤ bonusReturn lik nxt pay R μ H j 0 s) ∧
  ((∀ σ, bonusReturn lik nxt pay R μ H j 0 σ < hope lik nxt pay μ H) → (∃ σ, R σ j ≠ 0) →
    ∃ b, hope lik nxt pay μ H ≤ bonusReturn lik nxt pay R μ H j b s ∧ ∀ σ, bonusReturn lik nxt pay R μ H j (b / c) σ ≤ hope lik nxt pay μ H)

/-- **A bonus on one target finds the plan.** The plan the search returns costs at most `c` times the least per chance of a visit to `j`. -/
theorem found_near (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) {c : ℝ≥0∞} (hc0 : c ≠ 0) (hct : c ≠ ∞) {H j} {s : Fin T → Unit → S → A}
    (hs : Found lik nxt pay R μ c H j s) (σ) :
    expect (game lik nxt pay) μ H (price (game lik nxt pay) s j) ≤ c * expect (game lik nxt pay) μ H (price (game lik nxt pay) σ j) := by
  have hz : ∀ σ, bonusReturn lik nxt pay R μ H j 0 σ = ∑ i, R σ i * meanPay lik nxt pay μ H i := fun σ => by rw [bonus_split, mul_zero, add_zero]
  rw [expect_price hR, expect_price hR, expect_cost hR hB hpay H s, expect_cost hR hB hpay H σ]
  by_cases h : ∃ σ, hope lik nxt pay μ H ≤ bonusReturn lik nxt pay R μ H j 0 σ
  · have := hs.1 h
    rw [hz] at this
    rw [tsub_eq_zero_of_le this, ENNReal.zero_div]; exact zero_le
  push_neg at h
  by_cases h0 : R σ j = 0
  · have h1 := h σ
    rw [hz] at h1
    rw [h0, ENNReal.div_zero (tsub_pos_of_lt h1).ne', ENNReal.mul_top hc0]; exact le_top
  obtain ⟨b, h1, h2⟩ := hs.2 h ⟨σ, h0⟩
  rw [bonus_split] at h1
  have h3 := h2 σ
  rw [bonus_split] at h3
  have h4 : hope lik nxt pay μ H - ∑ i, R s i * meanPay lik nxt pay μ H i ≤ b * R s j := by rw [tsub_le_iff_left, mul_comm b]; exact h1
  have h5 : R σ j * (b / c) ≤ hope lik nxt pay μ H - ∑ i, R σ i * meanPay lik nxt pay μ H i := ENNReal.le_sub_of_add_le_left (mean_fin hR hB hpay H σ) h3
  calc _ ≤ b := ENNReal.div_le_of_le_mul h4
    _ = c * (b / c) := (ENNReal.mul_div_cancel hc0 hct).symm
    _ ≤ _ := mul_le_mul_right ((ENNReal.le_div_iff_mul_le (Or.inl h0) (Or.inl (reach_fin hR μ σ j))).2 (by rw [mul_comm]; exact h5)) _

/-- The search can succeed for every `c ≥ 1`: a bonus equal to the least price will do. -/
theorem exists_found [Nonempty A] (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) {c : ℝ≥0∞} (hc : 1 ≤ c) (H j) : ∃ s, Found lik nxt pay R μ c H j s := by
  have hz : ∀ σ, bonusReturn lik nxt pay R μ H j 0 σ = ∑ i, R σ i * meanPay lik nxt pay μ H i := fun σ => by rw [bonus_split, mul_zero, add_zero]
  by_cases h : ∃ σ, hope lik nxt pay μ H ≤ bonusReturn lik nxt pay R μ H j 0 σ
  · obtain ⟨s, hs⟩ := h
    exact ⟨s, fun _ => hs, fun h' => absurd hs (h' s).not_ge⟩
  by_cases hr : ∃ σ, R σ j ≠ 0
  swap
  · exact ⟨fun _ _ _ => Classical.arbitrary A, fun h' => absurd h' h, fun _ h' => absurd h' hr⟩
  let P : (Fin T → Unit → S → A) → ℝ≥0∞ := fun σ => (hope lik nxt pay μ H - ∑ i, R σ i * meanPay lik nxt pay μ H i) / R σ j
  obtain ⟨s, hs, hm⟩ := Finset.exists_min_image (Finset.univ.filter fun σ => R σ j ≠ 0) P ⟨hr.choose, by simpa using hr.choose_spec⟩
  have hs0 : R s j ≠ 0 := (Finset.mem_filter.1 hs).2
  refine ⟨s, fun h' => absurd h' h, fun _ _ => ⟨P s, ?_, fun σ => ?_⟩⟩
  · rw [bonus_split, ENNReal.mul_div_cancel hs0 (reach_fin hR μ s j)]; exact le_add_tsub
  · refine le_trans (b := bonusReturn lik nxt pay R μ H j (P s) σ) ?_ ?_
    · rw [bonus_split, bonus_split]
      exact add_le_add le_rfl (mul_le_mul_right (ENNReal.div_le_of_le_mul (le_mul_of_one_le_right zero_le hc)) _)
    push_neg at h
    have h1 := (h σ).le
    rw [bonus_split]
    rw [hz] at h1
    by_cases h0 : R σ j = 0
    · rwa [h0, zero_mul, add_zero]
    calc _ ≤ _ + R σ j * P σ := add_le_add le_rfl (mul_le_mul_right (hm σ (by simpa using h0)) _)
      _ = _ := by rw [ENNReal.mul_div_cancel h0 (reach_fin hR μ σ j), add_tsub_cancel_of_le h1]

/-- A draw as `search_ratio` asks for, whatever the plans: chances inversely proportional to expected loss, over the targets some plan reaches. -/
theorem search_draw [Nonempty A] (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) (s : Hist (Option (Fin T × S × A)) Y → Option (Fin T × S × A) → Fin T → Unit → S → A) :
    ∃ p : Hist (Option (Fin T × S × A)) Y → Option (Fin T × S × A) → ℝ≥0∞, (∀ H, ∑ i, p H i = 1) ∧ (∀ H j, (∀ σ, R σ j = 0) → p H j = 0) ∧
      ∀ H j, (∃ σ, R σ j ≠ 0) → ∑ i, p H i * expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H i)) ≤
        (1 + T * Fintype.card S * Fintype.card A : ℕ) * (p H j * expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H j))) := by
  have hl : ∀ H j, expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H j)) ≠ ∞ := fun H j => by
    rw [expect_cost hR hB hpay]; exact (tsub_le_self.trans_lt (lt_top_iff_ne_top.2 (hope_fin hR hB hpay H))).ne
  obtain ⟨σ₀⟩ : Nonempty (Fin T → Unit → S → A) := inferInstance
  obtain ⟨θ₀⟩ : Nonempty Θ := by
    by_contra hne; rw [not_nonempty_iff] at hne; exact IsProbabilityMeasure.ne_zero μ (Measure.eq_zero_of_isEmpty μ)
  have hstart : R σ₀ none ≠ 0 := by
    have : {u | none ∈ ((game lik nxt pay).tree σ₀).visit u} = Set.univ := Set.eq_univ_of_forall fun u => Finset.mem_insert_self _ _
    rw [← hR σ₀ none θ₀, World.reach, this, measure_univ]; exact one_ne_zero
  choose p hp0 hp2 hp1 using fun H => exists_chances_on (fun j => ∃ σ, R σ j ≠ 0) (fun j => expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H j))) (hl H)
  have hcard : Fintype.card (Option (Fin T × S × A)) = 1 + T * Fintype.card S * Fintype.card A := by simp; ring
  rw [hcard] at hp1
  exact ⟨p, hp0, fun H j h => hp2 H ⟨none, σ₀, hstart⟩ j (by push Not; exact h), hp1⟩

/-- **A rule one can compute, for known moves.** The chance `R σ j` that a plan visits a target does not depend on the world. Only pay may.
For every target `j` take a plan that the search with a bonus on `j` returns. Take any draw that gives each target some plan reaches at least its share of expected loss, as chances
inversely proportional to the expected loss of the plan do (`search_draw`: there is one). The loss over `N` episodes is at most `c (1 + T S A) (1 + T S)` times that of any other agent. -/
theorem search_ratio (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) {c : ℝ≥0∞} (hc0 : c ≠ 0) (hct : c ≠ ∞)
    {s : Hist (Option (Fin T × S × A)) Y → Option (Fin T × S × A) → Fin T → Unit → S → A} (hs : ∀ H j, Found lik nxt pay R μ c H j (s H j))
    {p : Hist (Option (Fin T × S × A)) Y → Option (Fin T × S × A) → ℝ≥0∞} (hp0 : ∀ H, ∑ i, p H i = 1)
    (hp1 : ∀ H j, (∃ σ, R σ j ≠ 0) → ∑ i, p H i * expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H i)) ≤
      (1 + T * Fintype.card S * Fintype.card A : ℕ) * (p H j * expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H j))))
    {w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞} {t : Hist (Option (Fin T × S × A)) Y → I → Fin T → Unit → S → A} (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, (game lik nxt pay).loss p s N [] θ ∂μ ≤
      c * ((1 + T * Fintype.card S * Fintype.card A) * (1 + T * Fintype.card S) : ℕ) * ∫⁻ θ, (game lik nxt pay).loss w t N [] θ ∂μ := by
  have hsh : ∀ H j, expect (game lik nxt pay) μ H (price (game lik nxt pay) (s H j) j) ≠ ∞ → ∑ i, p H i * expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H i)) ≤
      (1 + T * Fintype.card S * Fintype.card A : ℕ) * (p H j * expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H j))) := fun H j hj => by
    by_cases h : ∃ σ, R σ j ≠ 0
    · exact hp1 H j h
    · -- no plan reaches `j`, so a finite price means that the plan loses nothing, and then so does every plan the search returned
      push Not at h
      rw [expect_price hR, h] at hj
      have h0 : expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H j)) = 0 := by
        by_contra h0; exact hj (ENNReal.div_zero h0)
      have h3 : ∀ i, expect (game lik nxt pay) μ H ((game lik nxt pay).cost (s H i)) = 0 := fun i => by
        rw [expect_cost hR hB hpay, tsub_eq_zero_iff_le] at h0 ⊢
        have hz : ∀ i σ, bonusReturn lik nxt pay R μ H i 0 σ = ∑ i, R σ i * meanPay lik nxt pay μ H i := fun i σ => by rw [bonus_split, mul_zero, add_zero]
        have := (hs H i).1 ⟨s H j, by rw [hz]; exact h0⟩
        rwa [hz] at this
      simp [h3]
  have : Nonempty (Fin T → Unit → S → A) := ⟨s [] none⟩
  have h := known_ratio (r := 1 + T * Fintype.card S) (⟨p, s, by simp, hp0, hsh⟩ : Sharer (game lik nxt pay) μ (1 + T * Fintype.card S * Fintype.card A : ℕ)) (c := c) (t := t)
    (fun H σ j => found_near hR hB hpay hc0 hct (hs H j) σ) hR (mdp_clock lik nxt _ (fun _ => ()) pay) (fun σ => ?_) hw N
  · refine h.trans_eq (congrArg (· * _) ?_)
    rw [mul_assoc c, ← Nat.cast_mul]
  · have hsub : span (game lik nxt pay) σ ⊆ insert none (Finset.univ.image fun q : Fin T × S => some (q.1, q.2, σ q.1 () q.2)) := fun j hj => by
      obtain ⟨u, hu⟩ := (Finset.mem_filter.1 hj).2
      rcases mdp_visit nxt _ (fun _ => ()) σ u j hu with rfl | ⟨t, m, x, rfl⟩
      · exact Finset.mem_insert_self _ _
      · exact Finset.mem_insert_of_mem (Finset.mem_image.2 ⟨(t, x), Finset.mem_univ _, rfl⟩)
    refine (Finset.card_le_card hsub).trans ((Finset.card_insert_le _ _).trans ?_)
    have := (Finset.card_image_le (s := (Finset.univ : Finset (Fin T × S))) (f := fun q => (some (q.1, q.2, σ q.1 () q.2) : Option (Fin T × S × A))))
    simp only [Finset.card_univ, Fintype.card_prod, Fintype.card_fin] at this
    omega
end

/-! ### The average world is one known problem -/

local instance : MeasurableSpace (Option (Fin T × S × A)) := ⊤
local instance : MeasurableSingletonClass (Option (Fin T × S × A)) := ⟨fun _ => trivial⟩

/-- The moves of world `θ₀` as one known problem: an outcome is the next state together with the target it came from. -/
noncomputable def moves [MeasurableSpace S] (θ₀ : Θ) (i : Option (Fin T × S × A)) : Kernel Unit (S × Option (Fin T × S × A)) :=
  Kernel.const _ ((lik i θ₀).map fun y => (nxt y, i))

instance [MeasurableSpace S] (θ₀ : Θ) (i) : IsMarkovKernel (moves lik nxt θ₀ i) := by
  have : IsProbabilityMeasure ((lik i θ₀).map fun y => (nxt y, i)) := inferInstance
  unfold moves; infer_instance

/-- For any list `g` of rewards by step, state and action, `∑ R σ i * g i` is the expected pay of plan `σ` in one known problem with the same moves, where a visit to `i`
pays `g i`. So the search above solves ordinary planning problems with `T` steps. -/
theorem one_problem [MeasurableSpace S] [MeasurableSingletonClass S] [Inhabited S] (θ₀ : Θ) (g : Option (Fin T × S × A) → ℝ≥0∞) (σ : Fin T → Unit → S → A) :
    ∑ i, (game lik nxt pay).reach σ i θ₀ * g i = ret (moves lik nxt θ₀) Prod.fst (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) (fun y => g y.2) σ () := by
  rw [ret_eq]
  have m : ∀ i : Option (Fin T × S × A), Measurable fun y => (nxt y, i) := fun i => Measurable.of_discrete
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [reach_congr lik nxt pay (moves lik nxt θ₀) Prod.fst (fun y : S × Option (Fin T × S × A) => g y.2) (θ' := ()) fun j => ?_]
  · refine congrArg _ ?_
    rw [moves, Kernel.const_apply, lintegral_map (f := fun y : S × Option (Fin T × S × A) => g y.2) Measurable.of_discrete (m i)]
    change g i = ∫⁻ _, g i ∂lik i θ₀
    rw [lintegral_const, measure_univ, mul_one]
  · rw [moves, Kernel.const_apply, Measure.map_map measurable_fst (m j)]; rfl

/-- Known moves: the law of the first state, and of the next state after each step, state and action, is the same in every world. Then so are the chances of visits. -/
lemma known_moves [MeasurableSpace S] [MeasurableSingletonClass S] (h : ∀ j θ θ', (lik j θ).map nxt = (lik j θ').map nxt) (θ₀ : Θ) (σ j) (θ : Θ) :
    (game lik nxt pay).reach σ j θ = (game lik nxt pay).reach σ j θ₀ := reach_congr lik nxt pay lik nxt pay (fun j => h j θ θ₀) σ j

end Mdp
end Target
end Bamdp

#print axioms Bamdp.Target.nominal_ratio
#print axioms Bamdp.Target.found_near
#print axioms Bamdp.Target.exists_found
#print axioms Bamdp.Target.search_ratio
#print axioms Bamdp.Target.search_draw
#print axioms Bamdp.Target.rough_ratio
#print axioms Bamdp.Target.rough_exists
#print axioms Bamdp.Target.one_problem
#print axioms Bamdp.Target.known_moves
