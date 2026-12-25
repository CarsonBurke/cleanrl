import BamdpTargetSharp

/-!
# Rules that read only the current belief

Such a rule gives each plan a chance that depends on the belief alone. It is not told the history, the number of past episodes or `N`. It may plan as much as it likes. How close does it
come to the Bayes optimum for each `N`?

`belief_only_ratio`, `mdp_belief_only`: one rule loses at most `6 (log₂ N + 1)(log₂ N + 2)` times what the best agent for `N` loses, for every prior and every `N`. The sizes do not enter.
`belief_only_range`: `6 K` if it is known that `N < 2 ^ K`. `belief_only_weights`: any shares for the scales of the horizon.
`campaign_ratio`: the rule with campaigns from a chosen set `𝒢` in place of Bayes optimal plans, against the discounted loss of the best campaign in `𝒢`. A campaign is a plan for many episodes that may react to
what is seen. `𝒢` has to hold the rest of each campaign it holds.
`belief_only_unbounded`: no constant is enough. For each `C` there is one bandit on which every rule of this kind loses more than `C` times what some agent loses, for some prior and some `N`. It needs at most `K = 2 ^ (20 C + 10)`
arms and `2 ^ K` episodes, so the factor has to grow at least like `log log N / 20`, and at least like `(log₂ arms) / 20`.

The rule. For each `k` find the plan with which the best campaign for discount `1 - 2 ^ -k` starts. Draw among these plans with chance `v k` / (expected loss of the plan in this episode), scaled to sum to 1, so that
campaign `k` gets the share `v k` of what is lost.

Proof of the upper bounds. `least γ` is the least expected loss at discount `γ` as a function of the belief. It does not rise on average, whatever is played, since what is learned can be ignored (`least_info`). The first plan of campaign `k` lowers it by what
that plan costs, up to the discount (`least_step`). So all that the rule spends on campaign `k` is at most the least loss at the start (`drift`), and that is the share `v k` of the total.

The ladder. A treasure lies at one of the places `0, 1, ..., M - 1`, or nowhere, and later places are much less likely. Digging a block of `4 ^ h` places costs `2 ^ h`, and skipping a place is very dear.
If digs find nothing, the belief is a number: the places ruled out. Idling loses the treasure and shows nothing, so the belief stands still. For a horizon that makes it worth while to dig up to `e` the
right block is one that ends near `e`, and longer blocks are cheaper per place. A rule that reads the belief cannot know which length is due. If it is within `C` for every horizon, each of the `L` lengths has to be served from every place, and a
dig of one length is worth something to few other lengths. `toll_levels` adds this up with one potential for all lengths, and `no_ladder` gets a contradiction from the place where the total is least. A rule that sees the history does
within 4 (`anytime`), as it can dig ever longer blocks.

Prior work. The price list is that of the parking permit problem (Meyerson 2005), where permits of `K` lengths have ratio of order `K` without lots and `log K` with lots. There the player sees the past and does not know which days need a
permit. The upper bound uses the usual potential argument for discounted values, and drawing by share / cost is the Harmonic rule of
memoryless online algorithms. For weighted k-server Chiplunkar and Vishwanathan (2013) also get their lower bound for memoryless rules from widely separated weights. We found no statement of either bound for beliefs, after a short search.

What it does not say.
* The right growth is open. `better` in `BamdpBeliefOnlyRate.lean` has about `log N (log log N)²`, from `belief_only_weights` with other shares, against `log log N` here.
* In `belief_only_unbounded` the prior is chosen after the rule, as in `mdp_ratio`, where one rule also serves all priors. A rule made for one starting prior is not covered: whether it can stay within a constant for all `N` is open.
* For fixed sizes there is a factor that does not depend on `N`: `(1 + T S A)²` from `mdp_ratio`, whose rule reads only the belief too. The bandits of `belief_only_unbounded` have ever more arms.
* The rule needs the best campaign for each discount. With all campaigns that is as hard as Bayes optimal planning, and `campaign_ratio` says nothing about how to search a smaller set or how good its best campaign is.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.Target

section Belief
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
variable {G : World Θ J Y Pl}

/-- Learning in two parts is learning at once. -/
lemma belief_append (μ : Measure Θ) [IsProbabilityMeasure μ] {H₀ : Hist J Y} (h : mass G μ H₀ ≠ 0) (H : Hist J Y) : G.belief (G.belief μ H₀) H = G.belief μ (H₀ ++ H) := by
  have e : G.like (H₀ ++ H) = G.like H₀ * G.like H := funext fun θ => by simp [World.like]
  have h1 : μ.withDensity (G.like H₀) Set.univ = mass G μ H₀ := by rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]; rfl
  have h2 := mass_ne_top (G := G) (μ := μ) H₀
  have h3 : (μ.withDensity (G.like H₀)).withDensity (G.like H) = μ.withDensity (G.like (H₀ ++ H)) := by
    rw [e, withDensity_mul _ (meas_like _) (meas_like _)]
  have hc : (mass G μ H₀)⁻¹ ≠ 0 := ENNReal.inv_ne_zero.2 h2
  have hc' : (mass G μ H₀)⁻¹ ≠ ∞ := ENNReal.inv_ne_top.2 h
  unfold World.belief
  rw [h1, withDensity_smul_measure, h3, smul_smul, Measure.smul_apply, smul_eq_mul, ENNReal.mul_inv (Or.inl hc) (Or.inl hc'), mul_right_comm, ENNReal.inv_mul_cancel hc hc', one_mul]

lemma belief_nil (μ : Measure Θ) [IsProbabilityMeasure μ] : G.belief μ [] = μ := by
  have e : G.like ([] : Hist J Y) = fun _ => 1 := funext fun θ => by simp [World.like]
  rw [World.belief, e, withDensity_const, one_smul, measure_univ, inv_one, one_smul]

/-- A rule that reads only the belief: plan `σ` with chance `q ν σ` under belief `ν`. Its expected loss from prior `μ`. -/
noncomputable def drawn (G : World Θ J Y Pl) [Fintype Pl] (q : Measure Θ → Pl → ℝ≥0∞) (μ : Measure Θ) : ℕ → Hist J Y → Θ → ℝ≥0∞ :=
  G.loss (fun H => q (G.belief μ H)) fun _ σ => σ

variable [Fintype Pl] {q : Measure Θ → Pl → ℝ≥0∞}

/-- After some episodes such a rule goes on as if it had started with the belief it has. -/
lemma drawn_restart (μ : Measure Θ) [IsProbabilityMeasure μ] {H₀ : Hist J Y} (h : mass G μ H₀ ≠ 0) (θ : Θ) : ∀ n H, drawn G q μ n (H₀ ++ H) θ = drawn G q (G.belief μ H₀) n H θ
  | 0, _ => rfl
  | n + 1, H => by
    simp only [drawn, World.loss, World.total] at *
    refine Finset.sum_congr rfl fun σ _ => ?_
    rw [belief_append μ h]
    congr 1
    refine lintegral_congr fun u => ?_
    rw [List.append_assoc]
    exact congrArg _ (drawn_restart μ h θ n _)

variable (G) in
/-- Expected value of `F` of the belief after an episode under `σ`. -/
noncomputable def after (F : Measure Θ → ℝ≥0∞) (ν : Measure Θ) (σ : Pl) : ℝ≥0∞ := ∫⁻ θ, ∫⁻ u, F (G.belief ν [(G.tree σ).seen u]) ∂G.draw θ ∂ν

variable (G) in
/-- Expected loss of the next episode. -/
noncomputable def spend (ν : Measure Θ) (σ : Pl) : ℝ≥0∞ := ∫⁻ θ, G.cost σ θ ∂ν

/-- Averages over what an episode shows, taken with the belief after it. -/
lemma tower (ν : Measure Θ) [IsProbabilityMeasure ν] (σ : Pl) {f g : (J → Option Y) → Θ → ℝ≥0∞} (mf : ∀ o, Measurable (f o)) (mg : ∀ o, Measurable (g o))
    (h : ∀ o, mass G ν [o] ≠ 0 → ∫⁻ θ, f o θ ∂G.belief ν [o] ≤ ∫⁻ θ, g o θ ∂G.belief ν [o]) :
    ∫⁻ θ, ∫⁻ u, f ((G.tree σ).seen u) θ ∂G.draw θ ∂ν ≤ ∫⁻ θ, ∫⁻ u, g ((G.tree σ).seen u) θ ∂G.draw θ ∂ν := by
  have := split_le (G := G) (μ := ν) [] (G.tree σ) (g := fun u => f ((G.tree σ).seen u)) (g' := fun u => g ((G.tree σ).seen u)) (fun u u' h => by rw [h]) (fun u u' h => by rw [h])
    (fun u => mf _) (fun u => mg _) fun u => ?_
  · simpa [World.like] using this
  · rw [List.nil_append]
    by_cases h0 : mass G ν [(G.tree σ).seen u] = 0
    · rw [like_zero h0]; exact zero_le
    · rw [like_lintegral h0 (mf _), like_lintegral h0 (mg _)]; exact mul_le_mul_right (h _ h0) _

/-- A bound that reads the belief. `F` never grows on average, and what the rule loses in an episode is at most `K` times the fall of `F`, up to `K r F`. -/
theorem drift (hq : ∀ ν, ∑ σ, q ν σ = 1) {F : Measure Θ → ℝ≥0∞} {K r : ℝ≥0∞} (info : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] σ, after G F ν σ ≤ F ν)
    (step : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν], ∑ σ, q ν σ * spend G ν σ + K * ∑ σ, q ν σ * after G F ν σ ≤ K * ((1 + r) * F ν)) :
    ∀ (N : ℕ) (μ : Measure Θ) [IsProbabilityMeasure μ], ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ K * ((1 + N * r) * F μ) := by
  intro N
  induction N with
  | zero => intro μ _; simp [drawn, World.loss, World.total]
  | succ N ih =>
    intro μ _
    have h1 := loss_look (G := G) (μ := μ) (w := fun H => q (G.belief μ H)) (s := fun _ σ => σ) N []
    simp only [look, World.like, List.map_nil, List.prod_nil, one_mul, belief_nil, List.nil_append] at h1
    rw [drawn, h1]
    have h2 : ∀ σ, ∫⁻ θ, (G.cost σ θ + ∫⁻ u, G.loss (fun H => q (G.belief μ H)) (fun _ σ => σ) N [(G.tree σ).seen u] θ ∂G.draw θ) ∂μ ≤ spend G μ σ + K * (1 + N * r) * after G F μ σ := fun σ => by
      rw [lintegral_add_left (G.cost_meas σ)]
      refine add_le_add le_rfl ?_
      have := tower (G := G) μ σ (f := fun o θ => drawn G q μ N [o] θ) (g := fun o _ => K * (1 + N * r) * F (G.belief μ [o])) (fun o => meas_loss N _) (fun o => measurable_const) fun o h0 => ?_
      · refine this.trans (le_of_eq ?_)
        rw [after, ← lintegral_const_mul]
        · exact lintegral_congr fun θ => lintegral_const_mul _ Measurable.of_discrete
        · exact meas_draw (G := G) (f := fun u _ => F (G.belief μ [(G.tree σ).seen u])) fun u => measurable_const
      · have := belief_prob h0
        rw [lintegral_const, measure_univ, mul_one]
        calc _ = ∫⁻ θ, drawn G q (G.belief μ [o]) N [] θ ∂G.belief μ [o] := lintegral_congr fun θ => by rw [← drawn_restart μ h0 θ N [], List.append_nil]
          _ ≤ _ := (ih _).trans (le_of_eq (by ring))
    calc _ ≤ ∑ σ, q μ σ * (spend G μ σ + K * (1 + N * r) * after G F μ σ) := Finset.sum_le_sum fun σ _ => mul_le_mul_right (h2 σ) _
      _ = (∑ σ, q μ σ * spend G μ σ + K * ∑ σ, q μ σ * after G F μ σ) + K * (N * r) * ∑ σ, q μ σ * after G F μ σ := by
          simp only [Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun σ _ => by ring
      _ ≤ K * ((1 + r) * F μ) + K * (N * r) * ∑ σ, q μ σ * F μ := add_le_add (step μ) (mul_le_mul_right (Finset.sum_le_sum fun σ _ => mul_le_mul_right (info μ σ) _) _)
      _ = _ := by rw [← Finset.sum_mul, hq, one_mul]; push_cast; ring

/-! ### Campaigns -/

variable (G) in
/-- Loss of agent `h` over `n` more episodes with discount `γ`. -/
noncomputable def faded (γ : ℝ≥0∞) (h : Hist J Y → Pl) : ℕ → Hist J Y → Θ → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, H, θ => G.cost (h H) θ + γ * ∫⁻ u, faded γ h n (H ++ [(G.tree (h H)).seen u]) θ ∂G.draw θ

variable {γ : ℝ≥0∞}

lemma meas_faded (h : Hist J Y → Pl) : ∀ n H, Measurable (faded G γ h n H)
  | 0, _ => measurable_const
  | n + 1, _ => (G.cost_meas _).add ((meas_draw fun _ => meas_faded h n _).const_mul _)

lemma faded_mono (h : Hist J Y → Pl) (θ : Θ) : ∀ n H, faded G γ h n H θ ≤ faded G γ h (n + 1) H θ
  | 0, _ => zero_le
  | n + 1, H => by
    rw [faded, faded]
    exact add_le_add le_rfl (mul_le_mul_right (lintegral_mono fun u => faded_mono h θ n _) _)

lemma faded_shift (h : Hist J Y → Pl) (o : J → Option Y) (θ : Θ) : ∀ n H, faded G γ h n (o :: H) θ = faded G γ (fun H => h (o :: H)) n H θ
  | 0, _ => rfl
  | n + 1, H => by
    rw [faded, faded]; congr 2
    exact lintegral_congr fun u => faded_shift h o θ n _

variable (G) in
/-- Loss of agent `h` for ever, with discount `γ`. -/
noncomputable def ever (γ : ℝ≥0∞) (h : Hist J Y → Pl) (θ : Θ) : ℝ≥0∞ := ⨆ n, faded G γ h n [] θ

lemma meas_ever (h : Hist J Y → Pl) : Measurable (ever G γ h) := Measurable.iSup fun n => meas_faded h n _

lemma ever_step (h : Hist J Y → Pl) (θ : Θ) : ever G γ h θ = G.cost (h []) θ + γ * ∫⁻ u, ever G γ (fun H => h ((G.tree (h [])).seen u :: H)) θ ∂G.draw θ := by
  have m : Monotone fun n => faded G γ h n [] θ := monotone_nat_of_le_succ fun n => faded_mono h θ n []
  rw [ever, ← m.iSup_nat_add 1]
  simp only [faded, List.nil_append, faded_shift]
  rw [← ENNReal.add_iSup, ← ENNReal.mul_iSup]
  congr 2
  exact (lintegral_iSup (f := fun n u => faded G γ (fun H => h ((G.tree (h [])).seen u :: H)) n [] θ) (fun n => Measurable.of_discrete) (monotone_nat_of_le_succ fun n u => faded_mono _ θ n [])).symm

variable (G) in
/-- Least discounted loss, under a belief, among the agents `𝒢`. -/
noncomputable def least (𝒢 : Set (Hist J Y → Pl)) (γ : ℝ≥0∞) (ν : Measure Θ) : ℝ≥0∞ := ⨅ g ∈ 𝒢, ∫⁻ θ, ever G γ g θ ∂ν

variable {𝒢 : Set (Hist J Y → Pl)}

/-- What is learned for nothing does no harm. -/
lemma least_info (ν : Measure Θ) [IsProbabilityMeasure ν] (σ : Pl) : after G (least G 𝒢 γ) ν σ ≤ least G 𝒢 γ ν := by
  refine le_iInf₂ fun g hg => ?_
  refine (tower (G := G) ν σ (f := fun o _ => least G 𝒢 γ (G.belief ν [o])) (g := fun _ => ever G γ g) (fun _ => measurable_const) (fun _ => meas_ever g) fun o h0 => ?_).trans (le_of_eq ?_)
  · have := belief_prob h0
    rw [lintegral_const, measure_univ, mul_one]; exact iInf₂_le g hg
  · exact lintegral_congr fun θ => by rw [lintegral_const, measure_univ, mul_one]

/-- Some plan starts a campaign that is as good as any in `𝒢`, if what is left of a campaign is in `𝒢` too. -/
lemma least_step [Nonempty Pl] (hG : ∀ g ∈ 𝒢, ∀ o, (fun H => g (o :: H)) ∈ 𝒢) (γ : ℝ≥0∞) (ν : Measure Θ) [IsProbabilityMeasure ν] :
    ∃ σ, spend G ν σ + γ * after G (least G 𝒢 γ) ν σ ≤ least G 𝒢 γ ν := by
  obtain ⟨σ, hσ⟩ := Finite.exists_min fun σ => spend G ν σ + γ * after G (least G 𝒢 γ) ν σ
  refine ⟨σ, le_iInf₂ fun g hg => (hσ (g [])).trans ?_⟩
  simp only [ever_step g]
  rw [lintegral_add_left (G.cost_meas _), lintegral_const_mul _ (meas_draw fun u => meas_ever _)]
  refine add_le_add le_rfl (mul_le_mul_right ?_ _)
  refine tower (G := G) ν (g []) (f := fun o _ => least G 𝒢 γ (G.belief ν [o])) (g := fun o => ever G γ fun H => g (o :: H)) (fun _ => measurable_const) (fun _ => meas_ever _) fun o h0 => ?_
  have := belief_prob h0
  rw [lintegral_const, measure_univ, mul_one]; exact iInf₂_le _ (hG g hg o)

/-! ### Sharing by weight -/

/-- Chances with which each `i` gets at least the share `W i` of the loss. -/
lemma exists_shares (W l : Pl → ℝ≥0∞) (hW : ∑ i, W i = 1) (hl : ∀ i, l i ≠ ∞) : ∃ p : Pl → ℝ≥0∞, ∑ i, p i = 1 ∧ ∀ j, W j * ∑ i, p i * l i ≤ p j * l j := by
  by_cases h0 : ∃ i, l i = 0
  · obtain ⟨i, hi⟩ := h0
    refine ⟨fun k => if k = i then 1 else 0, by simp, fun j => ?_⟩
    simp [hi]
  push Not at h0
  have hWt : ∀ i, W i ≠ ∞ := fun i => ((Finset.single_le_sum (f := W) (fun _ _ => zero_le) (Finset.mem_univ i)).trans_lt (by rw [hW]; exact ENNReal.one_lt_top)).ne
  set Z := ∑ i, W i / l i with hZ
  have hZt : Z ≠ ∞ := ENNReal.sum_ne_top.2 fun i _ => ENNReal.div_ne_top (hWt i) (h0 i)
  have hZ0 : Z ≠ 0 := fun h => by
    have h1 : ∀ i, W i = 0 := fun i => by
      have := (Finset.sum_eq_zero_iff.1 h) i (Finset.mem_univ i)
      exact (ENNReal.div_eq_zero_iff.1 this).resolve_right (hl i)
    simp [h1] at hW
  have e : ∀ i, W i / l i / Z * l i = W i / Z := fun i => by
    rw [div_eq_mul_inv, div_eq_mul_inv, div_eq_mul_inv]
    calc _ = W i * Z⁻¹ * ((l i)⁻¹ * l i) := by ring
      _ = _ := by rw [ENNReal.inv_mul_cancel (h0 i) (hl i), mul_one]
  refine ⟨fun i => W i / l i / Z, ?_, fun j => ?_⟩
  · simp only [div_eq_mul_inv _ Z]; rw [← Finset.sum_mul]; exact ENNReal.mul_inv_cancel hZ0 hZt
  · simp only [e]
    simp only [div_eq_mul_inv _ Z]
    rw [← Finset.sum_mul, hW, one_mul]

/-- The rule: a campaign for each entry `k` of a list of discounts, all with the share `w k` of what is lost. It loses at most `(1 + N r k) / w k` times what any campaign in `𝒢` loses with discount `1 - r k`. -/
theorem campaign_ratio [Nonempty Pl] {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) (hG : ∀ g ∈ 𝒢, ∀ o, (fun H => g (o :: H)) ∈ 𝒢) (w γ r : ℕ → ℝ≥0∞) (hw : ∑' k, w k = 1) (hr : ∀ k, γ k + r k = 1) :
    ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (k : ℕ) (_ : w k ≠ 0) (g : Hist J Y → Pl) (_ : g ∈ 𝒢) (N : ℕ),
      ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ (w k)⁻¹ * ((1 + N * r k) * ∫⁻ θ, ever G (γ k) g θ ∂μ) := by
  have H : ∀ ν : Measure Θ, ∃ p : Pl → ℝ≥0∞, ∑ σ, p σ = 1 ∧ (IsProbabilityMeasure ν → ∀ k, ∃ σ, w k * ∑ i, p i * spend G ν i ≤ p σ * spend G ν σ ∧
      spend G ν σ + γ k * after G (least G 𝒢 (γ k)) ν σ ≤ least G 𝒢 (γ k) ν) := fun ν => by
    by_cases hν : IsProbabilityMeasure ν
    · choose S hS using fun k => least_step hG (γ k) ν
      obtain ⟨p, h1, h2⟩ := exists_shares (fun σ => ∑' k, if S k = σ then w k else 0) (spend G ν) (by
          rw [← Summable.tsum_finsetSum fun _ _ => ENNReal.summable]; simpa using hw) fun σ => ((lintegral_mono fun θ => hc σ θ).trans_lt (by simpa using hB.lt_top)).ne
      refine ⟨p, h1, fun _ k => ⟨S k, (mul_le_mul_left ?_ _).trans (h2 (S k)), hS k⟩⟩
      exact le_trans (by simp) (ENNReal.le_tsum k)
    · obtain ⟨σ⟩ := ‹Nonempty Pl›
      exact ⟨fun i => if i = σ then 1 else 0, by simp, fun h => absurd h hν⟩
  choose q hq h using H
  refine ⟨q, hq, fun μ _ k hk g hg N => ?_⟩
  have hkt : w k ≠ ∞ := ((ENNReal.le_tsum k).trans_lt (by rw [hw]; exact ENNReal.one_lt_top)).ne
  refine (drift (F := least G 𝒢 (γ k)) (K := (w k)⁻¹) (r := r k) hq (fun ν _ σ => least_info ν σ) (fun ν _ => ?_) N μ).trans (mul_le_mul_right (mul_le_mul_right (iInf₂_le g hg) _) _)
  obtain ⟨σ, h1, h2⟩ := h ν inferInstance k
  set F := least G 𝒢 (γ k) with hF
  have h3 : ∑ i, q ν i * spend G ν i ≤ (w k)⁻¹ * (q ν σ * spend G ν σ) := by
    calc _ = (w k)⁻¹ * (w k * ∑ i, q ν i * spend G ν i) := by rw [← mul_assoc, ENNReal.inv_mul_cancel hk hkt, one_mul]
      _ ≤ _ := mul_le_mul_right h1 _
  have h4 : spend G ν σ + after G F ν σ ≤ (1 + r k) * F ν := by
    calc _ = (spend G ν σ + γ k * after G F ν σ) + r k * after G F ν σ := by rw [add_assoc, ← add_mul, hr, one_mul]
      _ ≤ F ν + r k * F ν := add_le_add h2 (mul_le_mul_right (least_info ν σ) _)
      _ = _ := by ring
  calc _ ≤ (w k)⁻¹ * (q ν σ * spend G ν σ) + (w k)⁻¹ * ∑ i, q ν i * after G F ν i := add_le_add h3 le_rfl
    _ = (w k)⁻¹ * (q ν σ * (spend G ν σ + after G F ν σ) + ∑ i ∈ Finset.univ.erase σ, q ν i * after G F ν i) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ σ)]; ring
    _ ≤ (w k)⁻¹ * (q ν σ * ((1 + r k) * F ν) + ∑ i ∈ Finset.univ.erase σ, q ν i * ((1 + r k) * F ν)) := by
        refine mul_le_mul_right (add_le_add (mul_le_mul_right h4 _) (Finset.sum_le_sum fun i _ => mul_le_mul_right ((least_info ν i).trans ?_) _)) _
        exact le_mul_of_one_le_left zero_le le_self_add
    _ = _ := by rw [Finset.add_sum_erase _ (fun i => q ν i * ((1 + r k) * F ν)) (Finset.mem_univ σ), ← Finset.sum_mul, hq, one_mul]

/-! ### Discount and a last episode -/

lemma faded_switch (m : ℕ) (h g : Hist J Y → Pl) (θ : Θ) (k : ℕ) : ∀ j H, H.length + j = m → faded G γ (switch m h g) (j + k) H θ = faded G γ h j H θ + γ ^ j * faded G γ g k [] θ
  | 0, H, hH => by
    have : ∀ n K, m ≤ K.length → faded G γ (switch m h g) n K θ = faded G γ g n (K.drop m) θ := fun n => by
      induction n with
      | zero => intro _ _; rfl
      | succ n ih =>
        intro K hK
        have e : switch m h g K = g (K.drop m) := if_neg (by omega)
        rw [faded, faded, e]; congr 2
        refine lintegral_congr fun u => ?_
        rw [ih _ (by simp; omega), List.drop_append_of_le_length hK]
    rw [zero_add, this k H (by omega), List.drop_eq_nil_of_le (by omega)]
    simp [faded]
  | j + 1, H, hH => by
    have e : switch m h g H = h H := if_pos (by omega)
    rw [show j + 1 + k = j + k + 1 by omega, faded, faded, e, add_assoc]
    congr 1
    rw [lintegral_congr fun u => faded_switch m h g θ k j _ (by simp; omega), lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, mul_add, pow_succ']
    ring

lemma faded_le (hγ : γ ≤ 1) (h : Hist J Y → Pl) (θ : Θ) : ∀ n H, faded G γ h n H θ ≤ plain G h n H θ
  | 0, _ => zero_le
  | n + 1, H => by
    rw [faded, plain_succ]
    exact add_le_add le_rfl ((mul_le_mul_left hγ _).trans (by rw [one_mul]; exact lintegral_mono fun u => faded_le hγ h θ n _))

lemma ever_le {B r : ℝ≥0∞} (hc : ∀ σ θ, G.cost σ θ ≤ B) (hr : γ + r = 1) (h0 : r ≠ 0) (h : Hist J Y → Pl) (θ : Θ) : ever G γ h θ ≤ B * r⁻¹ := by
  have ht : r ≠ ∞ := (le_add_self.trans_lt (hr.trans_lt ENNReal.one_lt_top)).ne
  refine iSup_le fun n => ?_
  generalize ([] : Hist J Y) = H
  induction n generalizing H with
  | zero => exact zero_le
  | succ n ih =>
    rw [faded]
    calc _ ≤ B + γ * ∫⁻ _u, B * r⁻¹ ∂G.draw θ := add_le_add (hc _ _) (mul_le_mul_right (lintegral_mono fun u => ih _) _)
      _ = B * r⁻¹ * (γ + r) := by
          rw [lintegral_const, measure_univ, mul_one, mul_add, mul_assoc B r⁻¹ r, ENNReal.inv_mul_cancel h0 ht]; ring
      _ = _ := by rw [hr, mul_one]

/-- With discount `γ`, `γ ^ N ≤ 1 / 2`, the least loss for ever is at most twice what any agent loses in `N` episodes: start again every `N` episodes. -/
lemma least_le {B r : ℝ≥0∞} [Nonempty Pl] (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) (hr : γ + r = 1) (h0 : r ≠ 0) (μ : Measure Θ) [IsProbabilityMeasure μ] {N : ℕ} (hN : γ ^ N ≤ 2⁻¹) (h : Hist J Y → Pl) :
    least G Set.univ γ μ ≤ 2 * ∫⁻ θ, plain G h N [] θ ∂μ := by
  have hγ : γ ≤ 1 := le_self_add.trans hr.le
  have ht : least G Set.univ γ μ ≠ ∞ := by
    refine ((iInf₂_le h (Set.mem_univ h)).trans_lt ((lintegral_mono fun θ => ever_le hc hr h0 h θ).trans_lt ?_)).ne
    rw [lintegral_const, measure_univ, mul_one]; exact ENNReal.mul_lt_top hB.lt_top (ENNReal.inv_lt_top.2 (pos_iff_ne_zero.2 h0))
  have h1 : ∀ g : Hist J Y → Pl, least G Set.univ γ μ ≤ ∫⁻ θ, plain G h N [] θ ∂μ + γ ^ N * ∫⁻ θ, ever G γ g θ ∂μ := fun g => by
    refine (iInf₂_le (switch N h g) (Set.mem_univ _)).trans ?_
    rw [← lintegral_const_mul _ (meas_ever g), ← lintegral_add_left (meas_plain _ _ _)]
    refine lintegral_mono fun θ => iSup_le fun n => ?_
    have m : Monotone fun n => faded G γ (switch N h g) n [] θ := monotone_nat_of_le_succ fun n => faded_mono _ θ n []
    refine (m (Nat.le_add_left n N)).trans ?_
    simp only [faded_switch N h g θ n N [] (by simp)]
    exact add_le_add (faded_le hγ h θ N []) (mul_le_mul_right (le_iSup (fun n => faded G γ g n [] θ) n) _)
  have h2 : least G Set.univ γ μ ≤ ∫⁻ θ, plain G h N [] θ ∂μ + 2⁻¹ * least G Set.univ γ μ := by
    have e : least G Set.univ γ μ = ⨅ g : Hist J Y → Pl, ∫⁻ θ, ever G γ g θ ∂μ := by simp [least]
    nth_rewrite 2 [e]
    rw [ENNReal.mul_iInf_of_ne (by simp) (by simp), ENNReal.add_iInf]
    exact le_iInf fun g => (h1 g).trans (add_le_add le_rfl (mul_le_mul_left hN _))
  have h3 : 2 * least G Set.univ γ μ ≤ 2 * ∫⁻ θ, plain G h N [] θ ∂μ + least G Set.univ γ μ := by
    refine (mul_le_mul_right h2 2).trans (le_of_eq ?_)
    rw [mul_add, ← mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
  rw [two_mul (least G Set.univ γ μ)] at h3
  exact (ENNReal.add_le_add_iff_right ht).1 h3

lemma half_pow {n N : ℕ} (hn : 0 < n) (hN : n ≤ N) : (1 - (n : ℝ≥0∞)⁻¹) ^ N ≤ 2⁻¹ := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have h2 : (1 - (n : ℝ≥0∞)⁻¹) = ENNReal.ofReal (1 - (n : ℝ)⁻¹) := by
    rw [ENNReal.ofReal_sub _ (by positivity), ENNReal.ofReal_one, ENNReal.ofReal_inv_of_pos hn', ENNReal.ofReal_natCast]
  have h3 : (0 : ℝ) ≤ 1 - (n : ℝ)⁻¹ := sub_nonneg.2 (inv_le_one_of_one_le₀ h1)
  refine (pow_le_pow_of_le_one zero_le tsub_le_self hN).trans ?_
  rw [h2, ← ENNReal.ofReal_pow h3, show (2⁻¹ : ℝ≥0∞) = ENNReal.ofReal 2⁻¹ by rw [ENNReal.ofReal_inv_of_pos (by norm_num)]; norm_num]
  refine ENNReal.ofReal_le_ofReal ?_
  calc (1 - (n : ℝ)⁻¹) ^ n ≤ (Real.exp (-(n : ℝ)⁻¹)) ^ n := pow_le_pow_left₀ h3 (by linarith [Real.add_one_le_exp (-(n : ℝ)⁻¹)]) n
    _ = Real.exp (-1) := by rw [← Real.exp_natCast_mul]; congr 1; field_simp
    _ ≤ 2⁻¹ := by
        rw [Real.exp_neg]; exact inv_anti₀ (by norm_num) (by linarith [Real.add_one_le_exp 1])

/-- Weights `1 / ((k + 1) (k + 2))`. -/
lemma weights : ∑' k : ℕ, (((k + 1) * (k + 2) : ℕ) : ℝ≥0∞)⁻¹ = 1 := by
  have h : HasSum (fun k : ℕ => ((((k + 1) * (k + 2) : ℕ) : ℝ))⁻¹) 1 := by
    rw [hasSum_iff_tendsto_nat_of_nonneg fun k => by positivity]
    have e : ∀ n : ℕ, ∑ k ∈ Finset.range n, ((((k + 1) * (k + 2) : ℕ) : ℝ))⁻¹ = 1 - 1 / ((n : ℝ) + 1) := fun n => by
      induction n with
      | zero => simp
      | succ n ih => rw [Finset.sum_range_succ, ih]; push_cast; field_simp; ring
    simp only [e]
    simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
  have e : ∀ k : ℕ, (((k + 1) * (k + 2) : ℕ) : ℝ≥0∞)⁻¹ = ENNReal.ofReal ((((k + 1) * (k + 2) : ℕ) : ℝ))⁻¹ := fun k => by
    rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]
  simp only [e]
  rw [← ENNReal.ofReal_tsum_of_nonneg (fun k => by positivity) h.summable, h.tsum_eq, ENNReal.ofReal_one]

/-- **A rule that reads only the belief.** Give the horizons from `2 ^ k` to `2 ^ (k + 1)` the share `v k` of what is lost. The rule knows neither `N` nor how many episodes have passed. -/
theorem belief_only_weights [Nonempty Pl] (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) (v : ℕ → ℝ≥0∞) (hv : ∑' k, v k = 1) :
    ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (N : ℕ)
      (_ : v (Nat.log 2 N) ≠ 0), ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ 6 * (v (Nat.log 2 N))⁻¹ * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  have hr : ∀ k : ℕ, (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) + ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ = 1 := fun k => tsub_add_cancel_of_le (ENNReal.inv_le_one.2 (by exact_mod_cast Nat.one_le_two_pow))
  obtain ⟨q, hq, h⟩ := campaign_ratio (G := G) (𝒢 := Set.univ) hB hc (fun _ _ _ => Set.mem_univ _) v (fun k => 1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) (fun k => ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) hv hr
  refine ⟨q, hq, fun μ _ I _ w hw s N h0 => ?_⟩
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [drawn, World.loss, World.total]
  obtain ⟨g, hg⟩ := exists_plain (G := G) (μ := μ) (s := s) hw N
  set k := Nat.log 2 N with hk
  have hvt : v k ≠ ∞ := ((ENNReal.le_tsum k).trans_lt (by rw [hv]; exact ENNReal.one_lt_top)).ne
  have h1 : 2 ^ k ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have h2 : N ≤ 2 * 2 ^ k := by have := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) N; rw [← hk, pow_succ] at this; omega
  have h3 := least_le hB hc (hr k) (by simp) μ (half_pow (by positivity) h1) g
  have h4 : ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ (v k)⁻¹ * ((1 + N * ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) * least G Set.univ (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) μ) := by
    rw [show least G Set.univ (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) μ = ⨅ g : Hist J Y → Pl, ∫⁻ θ, ever G (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) g θ ∂μ by simp [least], ENNReal.mul_iInf_of_ne (by simp) (ENNReal.add_ne_top.2 ⟨by simp, ENNReal.mul_ne_top (by simp) (by simp)⟩), ENNReal.mul_iInf_of_ne (ENNReal.inv_ne_zero.2 hvt) (ENNReal.inv_ne_top.2 h0)]
    refine le_iInf fun g => ?_
    have := h μ k h0 g (Set.mem_univ g) N
    simpa using this
  have h5 : 1 + (N : ℝ≥0∞) * ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ ≤ 3 := by
    calc _ ≤ (1 + 2 : ℝ≥0∞) := by
          refine add_le_add le_rfl ?_
          rw [← div_eq_mul_inv]
          exact ENNReal.div_le_of_le_mul (by exact_mod_cast h2)
      _ = 3 := by norm_num
  calc _ ≤ (v k)⁻¹ * (3 * (2 * ∫⁻ θ, G.loss w s N [] θ ∂μ)) := h4.trans (mul_le_mul_right (mul_le_mul' h5 (h3.trans (mul_le_mul_right hg 2))) _)
    _ = _ := by ring

/-- **Within a power of `log N`**, for every `N` at once. -/
theorem belief_only_ratio [Nonempty Pl] (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) :
    ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (N : ℕ),
      ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ (6 * ((Nat.log 2 N + 1) * (Nat.log 2 N + 2)) : ℕ) * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨q, hq, h⟩ := belief_only_weights G hB hc _ weights
  refine ⟨q, hq, fun μ _ I _ w hw s N => ?_⟩
  have := h μ I w hw s N (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
  rw [inv_inv] at this
  exact this.trans (le_of_eq (by push_cast; ring))

/-- If the number of episodes is known to be less than `2 ^ K`, the factor is `6 K`. -/
theorem belief_only_range [Nonempty Pl] (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {K : ℕ} (hK : 0 < K) :
    ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (N : ℕ)
      (_ : N < 2 ^ K), ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ (6 * K : ℕ) * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  have hK' : (K : ℝ≥0∞) ≠ 0 := Nat.cast_ne_zero.2 hK.ne'
  obtain ⟨q, hq, h⟩ := belief_only_weights G hB hc (fun k => if k < K then (K : ℝ≥0∞)⁻¹ else 0) (by
    rw [tsum_eq_sum (s := Finset.range K) fun k hk => if_neg (by simpa using hk), Finset.sum_congr rfl fun k hk => if_pos (Finset.mem_range.1 hk)]
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, ENNReal.mul_inv_cancel hK' (ENNReal.natCast_ne_top _)])
  refine ⟨q, hq, fun μ _ I _ w hw s N hN => ?_⟩
  have h1 : Nat.log 2 N < K := by
    rcases Nat.eq_zero_or_pos N with rfl | h0
    · simpa using hK
    · exact (Nat.log_lt_iff_lt_pow (by norm_num) h0.ne').2 hN
  have := h μ I w hw s N (by simp only [if_pos h1]; exact ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
  simp only [if_pos h1, inv_inv] at this
  exact this.trans (le_of_eq (by push_cast; ring))

end Belief

/-- The same for episodic decision problems with unknown first state, transitions and pay. Sizes do not enter. -/
theorem mdp_belief_only {Θ Y S A M : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype S] [Fintype A] [Fintype M] [DecidableEq S] [DecidableEq A] [DecidableEq M]
    [Nonempty A] {T : ℕ} (lik : Option (Fin T × S × A) → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)] (nxt : Y → S) (upd : M → S → A → Y → M) (m0 : Y → M) (pay : Y → ℝ≥0∞) {B : ℝ≥0∞} (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) :
    ∃ q : Measure Θ → (Fin T → M → S → A) → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1)
      (s : Hist (Option (Fin T × S × A)) Y → I → Fin T → M → S → A) (N : ℕ),
      ∫⁻ θ, drawn (mdp lik nxt upd m0 pay) q μ N [] θ ∂μ ≤ (6 * ((Nat.log 2 N + 1) * (Nat.log 2 N + 2)) : ℕ) * ∫⁻ θ, (mdp lik nxt upd m0 pay).loss w s N [] θ ∂μ :=
  belief_only_ratio _ (B := Fintype.card (Option (Fin T × S × A)) * B) (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) hB) fun _ θ => tsub_le_self.trans (iSup_le fun σ' => ret_le lik nxt upd m0 pay hpay σ' θ)

end Bamdp.Target

namespace Bamdp.Target.Ladder
open Finset
open scoped NNReal

/-! ### Arithmetic of the ladder -/

/-- End of the block of size `4 ^ k` that holds `t`. -/
def fin (k t : ℕ) : ℕ := (t / 4 ^ k + 1) * 4 ^ k

/-- How far `t` is into its blocks, with weight `2 ^ (k + 1)` for size `4 ^ k`. -/
noncomputable def pot (L t : ℕ) : ℝ := ∑ k ∈ range L, 2 * 2 ^ k * ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ)

lemma lt_fin (k t : ℕ) : t < fin k t := by
  have := Nat.div_add_mod t (4 ^ k); have h := Nat.mod_lt t (show 0 < 4 ^ k by positivity)
  unfold fin; nlinarith

lemma pot_nonneg (L t : ℕ) : 0 ≤ pot L t := sum_nonneg fun _ _ => by positivity

lemma frac_le (k t : ℕ) : ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ) ≤ 1 := by
  rw [div_le_one (by positivity)]; exact_mod_cast (Nat.mod_lt t (show 0 < 4 ^ k by positivity)).le

lemma sum_two (L : ℕ) : ∑ k ∈ range L, (2 : ℝ) ^ k = 2 ^ L - 1 := by
  rw [geom_sum_eq (by norm_num)]; norm_num

/-- What the levels are charged for a step to the end of a block of level `h`. -/
noncomputable def dues (h k : ℕ) : ℝ := if k ≤ h then 2 ^ k else 2 * 4 ^ h / 2 ^ k

lemma sum_dues (h : ℕ) : ∀ L, ∑ k ∈ range L, dues h k ≤ if L ≤ h + 1 then 2 ^ L else 4 * 2 ^ h - 2 * 4 ^ h / 2 ^ (L - 1)
  | 0 => by simp
  | L + 1 => by
    have ih := sum_dues h L
    rw [sum_range_succ, dues]
    rcases lt_trichotomy L (h + 1) with h1 | h1 | h1
    · rw [if_pos (by omega)] at ih; rw [if_pos (by omega), if_pos (by omega), pow_succ]; linarith
    · subst h1
      rw [if_pos le_rfl] at ih; rw [if_neg (by omega), if_neg (by omega), Nat.add_sub_cancel]
      have : (4 : ℝ) * 2 ^ h - 2 * 4 ^ h / 2 ^ (h + 1) = 4 * 2 ^ h - 2 ^ h := by
        rw [show (4 : ℝ) ^ h = 2 ^ h * 2 ^ h by rw [← mul_pow]; norm_num, pow_succ]; field_simp
      have h2 : (2 : ℝ) * 4 ^ h / 2 ^ (h + 1) = 2 ^ h := by linarith
      rw [this, h2]; rw [pow_succ] at ih; linarith
    · rw [if_neg (by omega)] at ih; rw [if_neg (by omega), if_neg (by omega), Nat.add_sub_cancel]
      obtain ⟨m, rfl⟩ : ∃ m, L = m + 1 := ⟨L - 1, by omega⟩
      rw [Nat.add_sub_cancel] at ih
      have : (2 : ℝ) * 4 ^ h / 2 ^ m = 2 * (2 * 4 ^ h / 2 ^ (m + 1)) := by rw [pow_succ]; field_simp
      linarith

lemma sum_dues_le (h L : ℕ) (hL : h < L) : ∑ k ∈ range L, dues h k ≤ 4 * 2 ^ h := by
  refine (sum_dues h L).trans ?_
  split_ifs with h1
  · have : L = h + 1 := by omega
    subst this; rw [pow_succ]; linarith [show (0 : ℝ) < 2 ^ h by positivity]
  · linarith [show (0 : ℝ) ≤ 2 * 4 ^ h / 2 ^ (L - 1) by positivity]

/-- One level, for a step from `t` to the end `e` of its block of level `h`. -/
lemma near_level {h j t : ℕ} (h1 : j * 4 ^ h ≤ t) (h2 : t < (j + 1) * 4 ^ h) (k : ℕ) :
    2 ^ k * (if fin k ((j + 1) * 4 ^ h) = fin k t then (0 : ℝ) else 1) + 2 * 2 ^ k * ((((j + 1) * 4 ^ h) % 4 ^ k : ℕ) / 4 ^ k : ℝ) ≤ 2 * 2 ^ k * ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ) + dues h k := by
  set e := (j + 1) * 4 ^ h with he
  have hf : (0 : ℝ) ≤ ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ) := by positivity
  unfold dues
  by_cases hk : k ≤ h
  · have : e % 4 ^ k = 0 := Nat.mod_eq_zero_of_dvd ((pow_dvd_pow 4 hk).mul_left _)
    rw [this, if_pos hk]
    have h3 : (0 : ℝ) < 2 ^ k := by positivity
    split_ifs <;> simp <;> nlinarith
  rw [if_neg hk]
  push Not at hk
  have hp : (4 : ℝ) ^ k = 2 ^ k * 2 ^ k := by rw [← mul_pow]; norm_num
  have h2k : (0 : ℝ) < 2 ^ k := by positivity
  have hstep : e ≤ t + 4 ^ h := by rw [he]; nlinarith
  -- block of level `k`
  obtain ⟨q, hq⟩ : ∃ q, 4 ^ k = q * 4 ^ h := ⟨4 ^ (k - h), by rw [← pow_add]; congr 1; omega⟩
  set b := t / 4 ^ k with hb
  have ht := Nat.div_add_mod t (4 ^ k)
  have htm := Nat.mod_lt t (show 0 < 4 ^ k by positivity)
  rw [← hb] at ht
  have hle : e ≤ (b + 1) * 4 ^ k := by
    rw [he, hq, ← mul_assoc]
    refine Nat.mul_le_mul_right _ ?_
    by_contra hc; push Not at hc
    have : (b + 1) * q * 4 ^ h ≤ j * 4 ^ h := Nat.mul_le_mul_right _ (by omega)
    rw [mul_assoc, ← hq] at this
    nlinarith
  rcases hle.lt_or_eq with hlt | heq
  · have h3 : e / 4 ^ k = b := by
      exact Nat.div_eq_of_lt_le ((Nat.div_mul_le_self t _).trans h2.le) hlt
    have h4 : fin k e = fin k t := by unfold fin; rw [h3]
    have h5 := Nat.div_add_mod e (4 ^ k)
    rw [h3] at h5
    have h6 : ((e % 4 ^ k : ℕ) : ℝ) ≤ (t % 4 ^ k : ℕ) + 4 ^ h := by exact_mod_cast (by omega : e % 4 ^ k ≤ t % 4 ^ k + 4 ^ h)
    rw [if_pos h4, mul_zero, zero_add, hp]
    have : 2 * 2 ^ k * (((t % 4 ^ k : ℕ) + 4 ^ h : ℝ) / (2 ^ k * 2 ^ k)) = 2 * 2 ^ k * ((t % 4 ^ k : ℕ) / (2 ^ k * 2 ^ k)) + 2 * 4 ^ h / 2 ^ k := by field_simp
    rw [← this]; gcongr
  · have h3 : e % 4 ^ k = 0 := by rw [heq]; exact Nat.mul_mod_left _ _
    have h4 : (4 : ℝ) ^ k ≤ (t % 4 ^ k : ℕ) + 4 ^ h := by
      have : 4 ^ k ≤ t % 4 ^ k + 4 ^ h := by nlinarith
      exact_mod_cast this
    have h5 : (2 : ℝ) ^ k ≤ 2 * 2 ^ k * ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ) + 2 * 4 ^ h / 2 ^ k := by
      have : 2 * 2 ^ k * ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ) + 2 * 4 ^ h / 2 ^ k = 2 * (((t % 4 ^ k : ℕ) + 4 ^ h : ℝ) / 2 ^ k) := by rw [hp]; field_simp
      rw [this, ← mul_div_assoc, le_div_iff₀ h2k, ← hp]; nlinarith [show (0 : ℝ) < 4 ^ k by positivity]
    rw [h3]
    split_ifs <;> simp <;> nlinarith

/-- All levels, for any step from `t < M` to `max t e`. `c` is the price of the step. -/
lemma toll_levels {L M h j t : ℕ} (hL : h < L) (htM : t < M) {c : ℝ} (hc : 2 ^ h ≤ c) (hf : t < j * 4 ^ h → 2 ^ (L + 1) * ((min (j * 4 ^ h) M : ℕ) - t : ℝ) + 2 ^ h ≤ c) :
    ∑ k ∈ range L, 2 ^ k * (if fin k (max t ((j + 1) * 4 ^ h)) = fin k t then (0 : ℝ) else 1) + pot L (max t ((j + 1) * 4 ^ h)) ≤ 4 * c + pot L t ∧
    ((min (max t ((j + 1) * 4 ^ h)) M : ℕ) : ℝ) ≤ t + 2 ^ (L + 1) * c := by
  have hc0 : 0 ≤ c := (by positivity : (0 : ℝ) ≤ 2 ^ h).trans hc
  have hhL : (4 : ℝ) ^ h ≤ 2 ^ L * 2 ^ h := by
    rw [show (4 : ℝ) ^ h = 2 ^ h * 2 ^ h by rw [← mul_pow]; norm_num]; gcongr; norm_num
  rcases le_or_gt ((j + 1) * 4 ^ h) t with h1 | h1
  · rw [max_eq_left h1]
    refine ⟨by simp; exact hc0, ?_⟩
    have : ((min t M : ℕ) : ℝ) ≤ t := by exact_mod_cast min_le_left _ _
    linarith [show (0 : ℝ) ≤ 2 ^ (L + 1) * c by positivity]
  rw [max_eq_right h1.le]
  rcases le_or_gt (j * 4 ^ h) t with h2 | h2
  · constructor
    · unfold pot
      rw [← sum_add_distrib]
      calc _ ≤ ∑ k ∈ range L, (2 * 2 ^ k * ((t % 4 ^ k : ℕ) / 4 ^ k : ℝ) + dues h k) := sum_le_sum fun k _ => near_level h2 h1 k
        _ ≤ _ := by rw [sum_add_distrib]; linarith [sum_dues_le h L hL]
    · have : ((min ((j + 1) * 4 ^ h) M : ℕ) : ℝ) ≤ t + 4 ^ h := by
        have : min ((j + 1) * 4 ^ h) M ≤ t + 4 ^ h := (min_le_left _ _).trans (by nlinarith)
        exact_mod_cast this
      refine this.trans (add_le_add le_rfl (hhL.trans ?_))
      rw [pow_succ]; nlinarith [show (0 : ℝ) < 2 ^ L by positivity, mul_le_mul_of_nonneg_left hc (show (0 : ℝ) ≤ 2 ^ L by positivity)]
  · have h3 := hf h2
    have h4 : (1 : ℝ) ≤ (min (j * 4 ^ h) M : ℕ) - t := by
      have : t + 1 ≤ min (j * 4 ^ h) M := le_min h2 htM
      have : ((t + 1 : ℕ) : ℝ) ≤ (min (j * 4 ^ h) M : ℕ) := by exact_mod_cast this
      push_cast at this ⊢; linarith
    have h2L : (0 : ℝ) < 2 ^ (L + 1) := by positivity
    have h5 : (2 : ℝ) ^ (L + 1) ≤ c := by nlinarith [show (0 : ℝ) < 2 ^ h by positivity]
    constructor
    · have h6 : ∑ k ∈ range L, 2 ^ k * (if fin k ((j + 1) * 4 ^ h) = fin k t then (0 : ℝ) else 1) ≤ 2 ^ L := by
        calc _ ≤ ∑ k ∈ range L, (2 : ℝ) ^ k := sum_le_sum fun k _ => by split_ifs <;> simp
          _ ≤ _ := by rw [sum_two]; linarith
      have h7 : pot L ((j + 1) * 4 ^ h) ≤ 2 * 2 ^ L := by
        calc _ ≤ ∑ k ∈ range L, 2 * (2 : ℝ) ^ k := sum_le_sum fun k _ => by
              have := frac_le k ((j + 1) * 4 ^ h); nlinarith [show (0 : ℝ) < 2 ^ k by positivity]
          _ ≤ _ := by rw [← mul_sum, sum_two]; linarith
      have h8 := pot_nonneg L t
      rw [pow_succ] at h5; linarith [show (0 : ℝ) < 2 ^ L by positivity]
    · have h6 : ((min ((j + 1) * 4 ^ h) M : ℕ) : ℝ) ≤ (min (j * 4 ^ h) M : ℕ) + 4 ^ h := by
        have : min ((j + 1) * 4 ^ h) M ≤ min (j * 4 ^ h) M + 4 ^ h := by rw [add_mul, one_mul]; generalize j * 4 ^ h = x; generalize 4 ^ h = y; omega
        exact_mod_cast this
      have h9 : ((min (j * 4 ^ h) M : ℕ) : ℝ) - t ≤ c := by
        have : (1 : ℝ) ≤ 2 ^ (L + 1) := one_le_pow₀ (by norm_num)
        nlinarith [show (0 : ℝ) < 2 ^ h by positivity]
      have h10 : (2 : ℝ) ^ L * 2 ^ h ≤ 2 ^ L * c := by gcongr
      have h11 : (1 : ℝ) ≤ 2 ^ L := one_le_pow₀ (by norm_num)
      rw [pow_succ]; nlinarith

/-- No numbers `V N t` (loss of a rule in `N` episodes from state `t`) are within `C` of the ladder's best and also add up one episode at a time. -/
theorem no_ladder {A : Type*} [Fintype A] {C L M : ℕ} (hC : 0 < C) (hL : L = 8 * C + 3) (hM : M = 4 * C * 4 ^ L) {Q lam : ℕ} (hQ : Q = 2 * C * 2 ^ L) (hl0 : 0 < lam)
    (p : ℕ → A → ℝ) (hp0 : ∀ t a, 0 ≤ p t a) (hp1 : ∀ t, ∑ a, p t a = 1) (c : ℕ → A → ℝ) (nxt : ℕ → A → ℕ)
    (hc : ∀ t < M, ∀ a, (∀ e, t < e → e ≤ M → ((lam : ℝ) ^ e)⁻¹ ≤ c t a) ∧ ∑ k ∈ range L, 2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1) + pot L (nxt t a) ≤ 4 * c t a + pot L t ∧
      ((min (nxt t a) M : ℕ) : ℝ) ≤ t + 2 ^ (L + 1) * c t a)
    (V : ℕ → ℕ → ℝ) (hV0 : ∀ N t, 0 ≤ V N t) (hrec : ∀ N, ∀ t < M, ∑ a, p t a * (c t a + V N (nxt t a)) ≤ V (N + 1) t)
    (hub : ∀ k < L, ∀ t, ∀ N ≤ Q * lam ^ fin k t, V N t ≤ 2 * C * 2 ^ k) : False := by
  have hCr : (1 : ℝ) ≤ C := by exact_mod_cast hC
  have hQ0 : 0 < Q := by rw [hQ]; positivity
  have hQr : (Q : ℝ) = 2 * C * 2 ^ L := by rw [hQ]; push_cast; ring
  -- the horizon of a block
  set n : ℕ → ℕ → ℕ := fun k t => Q * lam ^ fin k t with hn
  have hn0 : ∀ k t, (0 : ℝ) < n k t := fun k t => by simp only [hn]; positivity
  set D : ℕ → ℕ → ℝ := fun k t => (∑ N ∈ range (n k t), V (N + 1) t) / n k t with hD
  have D0 : ∀ k t, 0 ≤ D k t := fun k t => div_nonneg (sum_nonneg fun N _ => hV0 _ _) (hn0 k t).le
  have D1 : ∀ k < L, ∀ t, D k t ≤ 2 * C * 2 ^ k := fun k hk t => by
    rw [hD]; simp only; rw [div_le_iff₀ (hn0 k t)]
    calc _ ≤ ∑ _N ∈ range (n k t), 2 * (C : ℝ) * 2 ^ k := sum_le_sum fun N hN => hub k hk t _ (by have := mem_range.1 hN; simp only [hn] at this; omega)
      _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]; ring
  set ct : ℕ → ℝ := fun t => ∑ a, p t a * c t a with hct
  -- one episode, one level
  have D2 : ∀ k < L, ∀ t < M, ct t + ∑ a, p t a * D k (nxt t a) ≤ D k t + 2 ^ k * (ct t / 2 ^ L) + 2 * C * ∑ a, p t a * (2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1)) := by
    intro k hk t ht
    have h1 : ∀ a, n k t * D k (nxt t a) ≤ ∑ N ∈ range (n k t), V N (nxt t a) + 2 * C * 2 ^ k + n k t * (2 * C * (2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1))) := fun a => by
      by_cases hf : fin k (nxt t a) = fin k t
      · have e : n k (nxt t a) = n k t := by simp only [hn, hf]
        have h2 : n k t * D k (nxt t a) = ∑ N ∈ range (n k t), V (N + 1) (nxt t a) := by
          simp only [hD, e]; rw [mul_div_cancel₀ _ (hn0 k t).ne']
        rw [h2, if_pos hf]
        have h3 := sum_range_succ (fun N => V N (nxt t a)) (n k t)
        rw [sum_range_succ'] at h3
        have h4 := hub k hk (nxt t a) (n k t) (by simp only [hn, hf]; exact le_rfl)
        have h5 := hV0 0 (nxt t a)
        simp only [mul_zero, add_zero]; linarith
      · rw [if_neg hf, mul_one]
        have h2 := D1 k hk (nxt t a)
        have h3 : 0 ≤ ∑ N ∈ range (n k t), V N (nxt t a) := sum_nonneg fun _ _ => hV0 _ _
        have h4 : n k t * D k (nxt t a) ≤ n k t * (2 * C * 2 ^ k) := mul_le_mul_of_nonneg_left h2 (hn0 k t).le
        have h5 : (0 : ℝ) ≤ 2 * C * 2 ^ k := by positivity
        linarith
    have h2 : n k t * D k t = ∑ N ∈ range (n k t), V (N + 1) t := by simp only [hD]; rw [mul_div_cancel₀ _ (hn0 k t).ne']
    have h3 : n k t * ct t + ∑ a, p t a * ∑ N ∈ range (n k t), V N (nxt t a) ≤ n k t * D k t := by
      rw [h2]
      calc _ = ∑ N ∈ range (n k t), ∑ a, p t a * (c t a + V N (nxt t a)) := by
            simp only [mul_add, sum_add_distrib, mul_sum]
            rw [sum_const, card_range, nsmul_eq_mul, sum_comm (s := range (n k t))]
        _ ≤ _ := sum_le_sum fun N _ => hrec N t ht
    have h4 : n k t * ∑ a, p t a * D k (nxt t a) ≤ ∑ a, p t a * ∑ N ∈ range (n k t), V N (nxt t a) + 2 * C * 2 ^ k + n k t * (2 * C * ∑ a, p t a * (2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1))) := by
      calc _ = ∑ a, p t a * (n k t * D k (nxt t a)) := by rw [mul_sum]; exact sum_congr rfl fun a _ => by ring
        _ ≤ ∑ a, p t a * (∑ N ∈ range (n k t), V N (nxt t a) + 2 * C * 2 ^ k + n k t * (2 * C * (2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1)))) :=
            sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h1 a) (hp0 t a)
        _ = _ := by
            simp only [mul_add, sum_add_distrib]
            rw [← sum_mul, hp1, one_mul]
            congr 1
            simp only [mul_sum]; exact sum_congr rfl fun a _ => by ring
    -- the last episode is cheap
    have h5 : 2 * C * 2 ^ k ≤ n k t * (2 ^ k * (ct t / 2 ^ L)) := by
      have hfin : fin k t ≤ M := by
        have hd : 4 ^ k ∣ M := by rw [hM]; exact (pow_dvd_pow 4 hk.le).mul_left _
        obtain ⟨q, rfl⟩ := hd
        unfold fin
        rw [mul_comm (4 ^ k) q]
        exact Nat.mul_le_mul_right _ (Nat.div_lt_of_lt_mul ht)
      have h6 : ((lam : ℝ) ^ fin k t)⁻¹ ≤ ct t := by
        calc _ = ∑ a, p t a * ((lam : ℝ) ^ fin k t)⁻¹ := by rw [← sum_mul, hp1, one_mul]
          _ ≤ _ := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left ((hc t ht a).1 _ (lt_fin k t) hfin) (hp0 t a)
      have h7 : (Q : ℝ) ≤ n k t * ct t := by
        calc (Q : ℝ) = n k t * ((lam : ℝ) ^ fin k t)⁻¹ := by
              simp only [hn]; push_cast; rw [mul_assoc, mul_inv_cancel₀ (by positivity), mul_one]
          _ ≤ _ := mul_le_mul_of_nonneg_left h6 (hn0 k t).le
      rw [hQr] at h7
      have h9 : 2 * (C : ℝ) ≤ n k t * ct t / 2 ^ L := (le_div_iff₀ (by positivity)).2 h7
      calc 2 * (C : ℝ) * 2 ^ k ≤ n k t * ct t / 2 ^ L * 2 ^ k := mul_le_mul_of_nonneg_right h9 (by positivity)
        _ = _ := by ring
    have h8 := hn0 k t
    refine le_of_mul_le_mul_left ?_ h8
    nlinarith
  -- all levels together
  set F : ℕ → ℝ := fun t => ∑ k ∈ range L, D k t + 2 * C * pot L t + (2 ^ (L + 1))⁻¹ * ((min t M : ℕ) : ℝ) with hF
  have hstep : ∀ t < M, 0 < ct t ∧ ct t + ∑ a, p t a * F (nxt t a) ≤ F t := by
    intro t ht
    have hct0 : 0 < ct t := by
      have hM' : ((lam : ℝ) ^ M)⁻¹ ≤ ct t := by
        calc _ = ∑ a, p t a * ((lam : ℝ) ^ M)⁻¹ := by rw [← sum_mul, hp1, one_mul]
          _ ≤ _ := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left ((hc t ht a).1 M ht le_rfl) (hp0 t a)
      exact lt_of_lt_of_le (by positivity) hM'
    refine ⟨hct0, ?_⟩
    have a1 := sum_le_sum fun k (hk : k ∈ range L) => D2 k (mem_range.1 hk) t ht
    simp only [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← sum_mul, ← mul_sum] at a1
    have a2 : ∑ k ∈ range L, (2 : ℝ) ^ k ≤ 2 ^ L := by
      have := geom_sum_eq (show (2 : ℝ) ≠ 1 by norm_num) L
      rw [this]; norm_num
    have a3 : (∑ k ∈ range L, (2 : ℝ) ^ k) * (ct t / 2 ^ L) ≤ ct t := by
      calc _ ≤ 2 ^ L * (ct t / 2 ^ L) := mul_le_mul_of_nonneg_right a2 (by positivity)
        _ = _ := by field_simp
    have a4 : ∑ k ∈ range L, ∑ a, p t a * (2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1)) + ∑ a, p t a * pot L (nxt t a) ≤ 4 * ct t + pot L t := by
      rw [sum_comm]
      calc _ = ∑ a, p t a * (∑ k ∈ range L, 2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1) + pot L (nxt t a)) := by
            rw [← sum_add_distrib]; exact sum_congr rfl fun a _ => by rw [mul_add, mul_sum]
        _ ≤ ∑ a, p t a * (4 * c t a + pot L t) := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (hc t ht a).2.1 (hp0 t a)
        _ = _ := by
            simp only [mul_add, sum_add_distrib]; rw [← sum_mul, hp1, one_mul]
            simp only [hct, mul_sum]; congr 1; exact sum_congr rfl fun a _ => by ring
    have a5 : ∑ a, p t a * ((min (nxt t a) M : ℕ) : ℝ) ≤ t + 2 ^ (L + 1) * ct t := by
      calc _ ≤ ∑ a, p t a * (t + 2 ^ (L + 1) * c t a) := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (hc t ht a).2.2 (hp0 t a)
        _ = _ := by
            simp only [mul_add, sum_add_distrib]; rw [← sum_mul, hp1, one_mul]
            simp only [hct, mul_sum]; congr 1; exact sum_congr rfl fun a _ => by ring
    have a6 : ∑ a, p t a * F (nxt t a) = ∑ k ∈ range L, ∑ a, p t a * D k (nxt t a) + 2 * C * ∑ a, p t a * pot L (nxt t a) + (2 ^ (L + 1))⁻¹ * ∑ a, p t a * ((min (nxt t a) M : ℕ) : ℝ) := by
      rw [sum_comm]
      simp only [hF, mul_add, sum_add_distrib, mul_sum]
      congr 1
      · congr 1; exact sum_congr rfl fun a _ => by ring
      · exact sum_congr rfl fun a _ => by ring
    have a7 : (2 ^ (L + 1) : ℝ)⁻¹ * ∑ a, p t a * ((min (nxt t a) M : ℕ) : ℝ) ≤ (2 ^ (L + 1))⁻¹ * t + ct t := by
      calc _ ≤ (2 ^ (L + 1) : ℝ)⁻¹ * (t + 2 ^ (L + 1) * ct t) := mul_le_mul_of_nonneg_left a5 (by positivity)
        _ = _ := by field_simp
    have a8 : 2 * (C : ℝ) * (∑ k ∈ range L, ∑ a, p t a * (2 ^ k * (if fin k (nxt t a) = fin k t then (0 : ℝ) else 1)) + ∑ a, p t a * pot L (nxt t a)) ≤ 2 * C * (4 * ct t + pot L t) :=
      mul_le_mul_of_nonneg_left a4 (by positivity)
    have a9 : F t = ∑ k ∈ range L, D k t + 2 * C * pot L t + (2 ^ (L + 1))⁻¹ * (t : ℝ) := by simp only [hF]; rw [min_eq_left ht.le]
    have a10 : (L : ℝ) = 8 * C + 3 := by rw [hL]; push_cast; ring
    rw [a6, a9]
    rw [a10] at a1
    nlinarith
  -- the least value below the top is not least
  have hM0 : 0 < M := by rw [hM]; positivity
  obtain ⟨t, ht, hmin⟩ := exists_min_image (range M) F ⟨0, mem_range.2 hM0⟩
  obtain ⟨h1, h2⟩ := hstep t (mem_range.1 ht)
  have h3 : ∃ a, F (nxt t a) < F t := by
    by_contra h
    push Not at h
    have : ∑ a, p t a * F t ≤ ∑ a, p t a * F (nxt t a) := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (hp0 t a)
    rw [← sum_mul, hp1, one_mul] at this
    linarith
  obtain ⟨a, ha⟩ := h3
  have h4 : M ≤ nxt t a := by
    by_contra h
    exact absurd (hmin _ (mem_range.2 (not_le.1 h))) (not_le.2 ha)
  have h5 := hmin 0 (mem_range.2 hM0)
  have h6 : F 0 ≤ 2 * C * 2 ^ L := by
    have p0 : pot L 0 = 0 := by simp [pot]
    simp only [hF, p0, Nat.zero_min, Nat.cast_zero, mul_zero, add_zero]
    calc _ ≤ ∑ k ∈ range L, 2 * (C : ℝ) * 2 ^ k := sum_le_sum fun k hk => D1 k (mem_range.1 hk) 0
      _ ≤ _ := by
        rw [← mul_sum]
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        rw [geom_sum_eq (show (2 : ℝ) ≠ 1 by norm_num) L]; norm_num
  have h7 : 2 * (C : ℝ) * 2 ^ L ≤ F (nxt t a) := by
    have e1 : (2 ^ (L + 1) : ℝ)⁻¹ * ((min (nxt t a) M : ℕ) : ℝ) = 2 * C * 2 ^ L := by
      rw [min_eq_right h4, hM]; push_cast
      rw [show (4 : ℝ) = 2 * 2 by norm_num, mul_pow, pow_succ]; field_simp
    have e2 := pot_nonneg L (nxt t a)
    have e3 : 0 ≤ ∑ k ∈ range L, D k (nxt t a) := sum_nonneg fun k _ => D0 k _
    simp only [hF]; rw [e1]
    have : 0 ≤ 2 * (C : ℝ) * pot L (nxt t a) := by positivity
    linarith
  linarith

/-! ### The ladder as a bandit whose pay is seen -/

section World
variable {L M : ℕ}

/-- Stay idle, or dig block `j` of size `4 ^ h`. -/
abbrev Act (L M : ℕ) := Option (Fin L × Fin M)

def upto : Act L M → ℕ
  | none => 0
  | some (h, j) => (j + 1) * 4 ^ h.1

/-- Loss of an act. In world `i < M` a treasure of 1 lies at `i`, and world `M` has none. Idling misses the treasure. Digging a block costs `2 ^ h` if the treasure is not found,
nothing if it is in the block, and much if it lies before the block. -/
def price (lam : ℕ) : Act L M → ℕ → ℕ
  | none, i => if i < M then 1 else 0
  | some (h, j), i => if i < M then (if i < j * 4 ^ h.1 then 2 ^ (L + 1) * lam ^ (i + 1) else if i < (j + 1) * 4 ^ h.1 then 0 else 2 ^ h.1 + 1) else 2 ^ h.1

/-- The best pay in a world, moved up so that no pay is negative. -/
def top (L M lam : ℕ) (i : ℕ) : ℕ := 2 ^ (L + 1) * lam ^ M + 2 ^ L + if i < M then 1 else 0

/-- Pay of an act. It is a fixed number in each world, and the player sees it. -/
def earn (lam : ℕ) (a : Act L M) (i : ℕ) : ℕ := top L M lam i - price lam a i

variable {lam : ℕ}

lemma price_le (hlam : 1 ≤ lam) (a : Act L M) (i : ℕ) : price lam a i ≤ top L M lam i := by
  have h0 : 1 ≤ 2 ^ L := Nat.one_le_two_pow
  rcases a with _ | ⟨h, j⟩ <;> simp only [price, top]
  · split_ifs <;> omega
  · have h' : 1 ≤ 2 ^ h.1 := Nat.one_le_two_pow
    have h1 : 2 ^ h.1 ≤ 2 ^ L := Nat.pow_le_pow_right (by norm_num) h.2.le
    split_ifs with h2 h3 h4
    · have h5 : 2 ^ (L + 1) * lam ^ (i + 1) ≤ 2 ^ (L + 1) * lam ^ M := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hlam h2)
      omega
    all_goals omega

lemma top_sub (hlam : 1 ≤ lam) (a : Act L M) (i : ℕ) : top L M lam i - earn lam a i = price lam a i := by
  have := price_le hlam a i; unfold earn; omega

/-- The pay is that of the world without treasure if and only if the treasure lies beyond the block. -/
lemma quiet (hlam : 1 ≤ lam) (a : Act L M) (i : ℕ) : earn lam a i = earn lam a M ↔ min (upto a) M ≤ i := by
  have h1 := price_le hlam a i
  have h2 := price_le hlam a M
  unfold earn
  rcases a with _ | ⟨h, j⟩ <;> simp only [price, top, upto, lt_irrefl, ite_false] at *
  · split_ifs at * <;> omega
  · have h3 : 2 ^ (L + 1) = 2 * 2 ^ L := by ring
    have h4 : 2 * 2 ^ h.1 ≤ 2 ^ L := by rw [← pow_succ']; exact Nat.pow_le_pow_right (by norm_num) h.2
    have h5 : 1 ≤ 2 ^ h.1 := Nat.one_le_two_pow
    have h6 : 2 ^ (L + 1) ≤ 2 ^ (L + 1) * lam ^ (i + 1) := Nat.le_mul_of_pos_right _ (by positivity)
    have h7 : j.1 * 4 ^ h.1 ≤ (j.1 + 1) * 4 ^ h.1 := Nat.mul_le_mul_right _ (Nat.le_succ _)
    split_ifs at * <;> omega

/-- The two sources of outcomes: a first state, which says nothing, and the pay of each act. -/
def shown (lam : ℕ) : Option (Fin 1 × Unit × Act L M) → Fin (M + 1) → ℕ
  | none, _ => 0
  | some (_, _, a), θ => earn lam a θ.1

noncomputable def pays (lam : ℕ) (j : Option (Fin 1 × Unit × Act L M)) : Kernel (Fin (M + 1)) ℕ := Kernel.deterministic (shown lam j) (measurable_of_countable _)

instance (j : Option (Fin 1 × Unit × Act L M)) : IsMarkovKernel (pays lam j) := by unfold pays; infer_instance

/-- One step, one state, and an act for each block. -/
noncomputable def ladder (L M lam : ℕ) : World (Fin (M + 1)) (Option (Fin 1 × Unit × Act L M)) ℕ (Fin 1 → Unit → Unit → Act L M) :=
  mdp (T := 1) (pays lam) (fun _ => ()) (fun _ _ _ _ => ()) (fun _ => ()) fun y => (y : ℝ≥0∞)

/-- What an episode leaves in the history. -/
noncomputable def note (lam : ℕ) (σ : Fin 1 → Unit → Unit → Act L M) (θ : Fin (M + 1)) : Option (Fin 1 × Unit × Act L M) → Option ℕ :=
  ((ladder L M lam).tree σ).seen fun j => shown lam j θ

lemma visits (σ : Fin 1 → Unit → Unit → Act L M) (u : Option (Fin 1 × Unit × Act L M) → ℕ) : ((ladder L M lam).tree σ).visit u = {none, some (0, (), σ 0 () ())} := by
  simp [ladder, mdp, mdpTree, List.finRange_succ, steps, Tree.visit]

lemma note_act (σ : Fin 1 → Unit → Unit → Act L M) (θ : Fin (M + 1)) : note lam σ θ (some (0, (), σ 0 () ())) = some (earn lam (σ 0 () ()) θ.1) :=
  Tree.seen_mem (by rw [visits]; simp)

lemma draw_dirac (θ : Fin (M + 1)) : (ladder L M lam).draw θ = Measure.dirac fun j => shown lam j θ := by
  have h : ∀ j, (ladder L M lam).lik j θ = Measure.dirac (shown lam j θ) := fun j => Kernel.deterministic_apply (measurable_of_countable (shown lam j)) θ
  unfold World.draw
  simp only [h]
  refine Measure.pi_eq fun s _ => ?_
  simp only [Measure.dirac_apply, Set.indicator, Set.mem_univ_pi, Pi.one_apply]
  rw [prod_ite_zero]; simp

lemma draw_note (σ : Fin 1 → Unit → Unit → Act L M) (θ : Fin (M + 1)) (f : (Option (Fin 1 × Unit × Act L M) → Option ℕ) → ℝ≥0∞) :
    ∫⁻ u, f (((ladder L M lam).tree σ).seen u) ∂(ladder L M lam).draw θ = f (note lam σ θ) := by rw [draw_dirac, lintegral_dirac]; rfl

lemma like_note (σ : Fin 1 → Unit → Unit → Act L M) (θ₀ θ : Fin (M + 1)) :
    (ladder L M lam).like [note lam σ θ₀] θ = if earn lam (σ 0 () ()) θ.1 = earn lam (σ 0 () ()) θ₀.1 then 1 else 0 := by
  have h : ∀ j, (ladder L M lam).lik j θ = Measure.dirac (shown lam j θ) := fun j => Kernel.deterministic_apply (measurable_of_countable (shown lam j)) θ
  simp only [World.like, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one, h]
  split_ifs with h1
  · refine prod_eq_one fun j _ => ?_
    by_cases hj : j ∈ ((ladder L M lam).tree σ).visit fun j => shown lam j θ₀
    · rw [note, Tree.seen_mem hj]
      rw [visits, mem_insert, mem_singleton] at hj
      rcases hj with rfl | rfl <;> simp [shown, h1]
    · rw [note, Tree.seen_not hj]; rfl
  · refine prod_eq_zero (mem_univ (some (0, (), σ 0 () ()))) ?_
    rw [note_act]; simp [shown, h1]

/-- The loss is the pay of the best act for the world minus the pay of the act. -/
lemma cost_eq (hL : 0 < L) (hlam : 1 ≤ lam) (σ : Fin 1 → Unit → Unit → Act L M) (θ : Fin (M + 1)) : (ladder L M lam).cost σ θ = (price lam (σ 0 () ()) θ.1 : ℝ≥0∞) := by
  have h1 : ∀ σ : Fin 1 → Unit → Unit → Act L M, ret (T := 1) (pays lam) (fun _ => ()) (fun _ _ _ _ => ()) (fun _ => ()) (fun y => (y : ℝ≥0∞)) σ θ = (earn lam (σ 0 () ()) θ.1 : ℝ≥0∞) := fun σ => by
    have h := draw_dirac (L := L) (lam := lam) θ
    have hv := visits (lam := lam) σ
    rw [ret]
    change ∫⁻ u, ∑ j ∈ ((ladder L M lam).tree σ).visit u, ((u j : ℕ) : ℝ≥0∞) ∂(ladder L M lam).draw θ = _
    rw [h, lintegral_dirac, hv, sum_pair (by simp)]
    simp [shown]
  have h2 : (⨆ σ : Fin 1 → Unit → Unit → Act L M, (earn lam (σ 0 () ()) θ.1 : ℝ≥0∞)) = (top L M lam θ.1 : ℝ≥0∞) := by
    refine le_antisymm (iSup_le fun σ => by exact_mod_cast Nat.sub_le _ _) ?_
    by_cases hθ : θ.1 < M
    · refine le_iSup_of_le (fun _ _ _ => some (⟨0, hL⟩, ⟨θ.1, hθ⟩)) ?_
      simp [earn, price, hθ]
    · refine le_iSup_of_le (fun _ _ _ => none) ?_
      simp [earn, price, hθ]
  change (⨆ σ', ret (T := 1) (pays lam) _ _ _ _ σ' θ) - ret (T := 1) (pays lam) _ _ _ _ σ θ = _
  simp only [h1]
  rw [h2, ← ENNReal.natCast_sub, top_sub hlam]

/-- Worlds that are left once there is no treasure before `t`. -/
def left (M t : ℕ) : Finset (Fin (M + 1)) := univ.filter fun θ => min t M ≤ θ.1

/-- A treasure at `i` is `lam ^ (i + 1)` times less likely than none. -/
noncomputable def odds (M lam i : ℕ) : ℝ≥0 := if i < M then ((lam : ℝ≥0) ^ (i + 1))⁻¹ else 1

noncomputable def whole (M lam t : ℕ) : ℝ≥0 := ∑ θ ∈ left M t, odds M lam θ.1

lemma whole_pos (t : ℕ) : 0 < whole M lam t := by
  have : odds M lam (Fin.last M).1 ≤ whole M lam t := single_le_sum (f := fun θ : Fin (M + 1) => odds M lam θ.1) (fun _ _ => zero_le) (by simp [left])
  exact lt_of_lt_of_le (by simp [odds]) this

noncomputable def prior (M lam t : ℕ) : Measure (Fin (M + 1)) := (whole M lam t : ℝ≥0∞)⁻¹ • ∑ θ ∈ left M t, (odds M lam θ.1 : ℝ≥0∞) • Measure.dirac θ

lemma mean_prior (t : ℕ) (f : Fin (M + 1) → ℝ≥0∞) : ∫⁻ θ, f θ ∂prior M lam t = (whole M lam t : ℝ≥0∞)⁻¹ * ∑ θ ∈ left M t, odds M lam θ.1 * f θ := by
  rw [prior, lintegral_smul_measure, lintegral_finsetSum_measure]
  simp only [lintegral_smul_measure, lintegral_dirac, smul_eq_mul]

lemma whole_ne (t : ℕ) : (whole M lam t : ℝ≥0∞) ≠ 0 := ENNReal.coe_ne_zero.2 (whole_pos t).ne'

instance (t : ℕ) : IsProbabilityMeasure (prior M lam t) := ⟨by
  have := mean_prior (M := M) (lam := lam) t fun _ => 1
  rw [lintegral_one] at this
  rw [this]; simp only [mul_one]
  have h : ∑ θ ∈ left M t, (odds M lam θ.1 : ℝ≥0∞) = whole M lam t := by unfold whole; push_cast; rfl
  rw [h, ENNReal.inv_mul_cancel (whole_ne t) ENNReal.coe_ne_top]⟩

lemma left_max (hlam : 1 ≤ lam) (a : Act L M) (t : ℕ) : left M (max t (upto a)) = (left M t).filter fun θ => earn lam a θ.1 = earn lam a (Fin.last M).1 := by
  ext θ; simp only [left, mem_filter, mem_univ, true_and, Fin.val_last, quiet hlam]; omega

/-- A dig that finds nothing rules out its block and leaves the odds of the rest as they were. -/
lemma belief_note (hlam : 1 ≤ lam) (σ : Fin 1 → Unit → Unit → Act L M) (t : ℕ) :
    (ladder L M lam).belief (prior M lam t) [note lam σ (Fin.last M)] = prior M lam (max t (upto (σ 0 () ()))) := by
  set t' := max t (upto (σ 0 () ())) with ht'
  have h1 : (prior M lam t).withDensity ((ladder L M lam).like [note lam σ (Fin.last M)]) = (whole M lam t : ℝ≥0∞)⁻¹ • ∑ θ ∈ left M t', (odds M lam θ.1 : ℝ≥0∞) • Measure.dirac θ := by
    ext s hs
    rw [withDensity_apply _ hs, ← lintegral_indicator hs, mean_prior, smul_apply, smul_eq_mul, sum_apply, ht', left_max hlam, sum_filter]
    congr 1
    refine sum_congr rfl fun θ _ => ?_
    simp only [Set.indicator, like_note, Measure.dirac_apply, smul_apply]
    by_cases h : θ ∈ s <;> simp [h]
  have h2 : ((whole M lam t : ℝ≥0∞)⁻¹ • ∑ θ ∈ left M t', (odds M lam θ.1 : ℝ≥0∞) • Measure.dirac θ : Measure (Fin (M + 1))) Set.univ = (whole M lam t : ℝ≥0∞)⁻¹ * whole M lam t' := by
    rw [smul_apply, sum_apply]; simp [whole]
  rw [World.belief, h1, h2, smul_smul, prior]
  congr 1
  rw [ENNReal.mul_inv (Or.inr ENNReal.coe_ne_top) (Or.inl (ENNReal.inv_ne_top.2 (whole_ne t))), inv_inv, mul_right_comm, ENNReal.mul_inv_cancel (whole_ne t) ENNReal.coe_ne_top, one_mul]

lemma mass_note (hlam : 1 ≤ lam) (σ : Fin 1 → Unit → Unit → Act L M) (t : ℕ) : mass (ladder L M lam) (prior M lam t) [note lam σ (Fin.last M)] ≠ 0 := by
  have h : mass (ladder L M lam) (prior M lam t) [note lam σ (Fin.last M)] = (whole M lam t : ℝ≥0∞)⁻¹ * whole M lam (max t (upto (σ 0 () ()))) := by
    unfold mass
    rw [mean_prior, whole.eq_1 M lam (max _ _), left_max hlam, sum_filter]
    simp only [like_note]; push_cast
    congr 1
    refine sum_congr rfl fun θ _ => ?_
    split_ifs <;> simp
  rw [h]
  exact mul_ne_zero (ENNReal.inv_ne_zero.2 ENNReal.coe_ne_top) (whole_ne _)

variable {q : Measure (Fin (M + 1)) → (Fin 1 → Unit → Unit → Act L M) → ℝ≥0∞}

/-- Loss of the rule, summed over the worlds that are left with their odds. -/
noncomputable def owes (q : Measure (Fin (M + 1)) → (Fin 1 → Unit → Unit → Act L M) → ℝ≥0∞) (lam N t : ℕ) : ℝ≥0∞ :=
  ∑ θ ∈ left M t, odds M lam θ.1 * drawn (ladder L M lam) q (prior M lam t) N [] θ

/-- What an act loses in one episode, summed in the same way. -/
noncomputable def toll (M lam t : ℕ) (a : Act L M) : ℝ≥0 := ∑ θ ∈ left M t, odds M lam θ.1 * price lam a θ.1

lemma owes_succ (hL : 0 < L) (hlam : 1 ≤ lam) (N t : ℕ) :
    ∑ σ, q (prior M lam t) σ * ((toll M lam t (σ 0 () ()) : ℝ≥0∞) + owes q lam N (max t (upto (σ 0 () ())))) ≤ owes q lam (N + 1) t := by
  have h1 : owes q lam (N + 1) t = ∑ σ, q (prior M lam t) σ * ∑ θ ∈ left M t, odds M lam θ.1 * ((price lam (σ 0 () ()) θ.1 : ℝ≥0∞) + drawn (ladder L M lam) q (prior M lam t) N [note lam σ θ] θ) := by
    simp only [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun θ _ => ?_
    unfold drawn World.loss
    rw [World.total, mul_sum]
    refine sum_congr rfl fun σ _ => ?_
    rw [belief_nil, mul_left_comm]
    congr 2
    rw [← cost_eq hL hlam]
    exact draw_note (lam := lam) σ θ fun o => (ladder L M lam).cost σ θ + (ladder L M lam).total (fun σ θ _ => (ladder L M lam).cost σ θ) (fun H => q ((ladder L M lam).belief (prior M lam t) H)) (fun _ σ => σ) N ([] ++ [o]) θ
  rw [h1]
  refine sum_le_sum fun σ _ => mul_le_mul_right ?_ _
  simp only [mul_add, sum_add_distrib]
  refine add_le_add (le_of_eq (by unfold toll; push_cast; rfl)) ?_
  unfold owes
  rw [left_max hlam, sum_filter]
  refine sum_le_sum fun θ _ => ?_
  split_ifs with h
  · have e : note lam σ θ = note lam σ (Fin.last M) := by
      funext j
      by_cases hj : j ∈ ({none, some (0, (), σ 0 () ())} : Finset (Option (Fin 1 × Unit × Act L M)))
      · rw [note, note, Tree.seen_mem (by rwa [visits]), Tree.seen_mem (by rwa [visits])]
        rw [mem_insert, mem_singleton] at hj
        rcases hj with rfl | rfl
        · rfl
        · exact congrArg some h
      · rw [note, note, Tree.seen_not (by rwa [visits]), Tree.seen_not (by rwa [visits])]
    rw [e]
    have := drawn_restart (q := q) (prior M lam t) (mass_note (lam := lam) hlam σ t) θ N []
    rw [List.append_nil, belief_note hlam] at this
    rw [this]
  · exact zero_le

lemma sum_left {R : Type*} [AddCommMonoid R] {t : ℕ} (ht : t ≤ M) (f : ℕ → R) : ∑ θ ∈ left M t, f θ.1 = ∑ i ∈ Ico t M, f i + f M := by
  rw [left, sum_filter, Fin.sum_univ_eq_sum_range (fun i => if min t M ≤ i then f i else 0) (M + 1), sum_range_succ, if_pos (min_le_right _ _), ← sum_filter]
  congr 2
  ext i; simp only [mem_filter, mem_range, mem_Ico]; omega

lemma left_top {t : ℕ} (ht : M ≤ t) : left M t = left M M := by unfold left; rw [min_eq_right ht, min_self]

lemma geom_le {x : ℝ} (h0 : 0 ≤ x) (h2 : x ≤ 2⁻¹) {e n : ℕ} (h : e ≤ n) : ∑ i ∈ Ico e n, x ^ i ≤ 2 * x ^ e - 2 * x ^ n := by
  induction n, h using Nat.le_induction with
  | base => simp
  | succ n hn ih =>
    rw [sum_Ico_succ_top hn]
    have : x ^ (n + 1) ≤ x ^ n * 2⁻¹ := by rw [pow_succ]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
    linarith

/-- What idling costs once there is no treasure before `e`. -/
lemma idle_le (hlam : 2 ≤ lam) (e : ℕ) : (toll M lam e (none : Act L M) : ℝ) ≤ 2 * ((lam : ℝ) ^ (e + 1))⁻¹ := by
  unfold toll; push_cast
  rcases le_total M e with h | h
  · rw [left_top h, sum_left le_rfl fun i => (odds M lam i : ℝ) * (price lam (none : Act L M) i : ℝ)]
    simp only [Ico_self, sum_empty, price, lt_irrefl, ite_false, Nat.cast_zero, mul_zero, add_zero]; positivity
  · rw [sum_left h fun i => (odds M lam i : ℝ) * (price lam (none : Act L M) i : ℝ)]
    have hl : (2 : ℝ) ≤ lam := by exact_mod_cast hlam
    have h2 : (lam : ℝ)⁻¹ ≤ 2⁻¹ := inv_anti₀ (by norm_num) hl
    have h0 : 0 ≤ (lam : ℝ)⁻¹ := by positivity
    have h3 : ∑ i ∈ Ico e M, (odds M lam i : ℝ) * (price lam (none : Act L M) i : ℝ) = (lam : ℝ)⁻¹ * ∑ i ∈ Ico e M, (lam : ℝ)⁻¹ ^ i := by
      rw [mul_sum]
      refine sum_congr rfl fun i hi => ?_
      simp only [price, odds, if_pos (mem_Ico.1 hi).2]; push_cast; rw [← pow_succ', inv_pow, mul_one]
    have h5 := geom_le h0 h2 h
    have h6 : 0 ≤ (lam : ℝ)⁻¹ ^ M := by positivity
    rw [h3]
    simp only [price, lt_irrefl, ite_false, Nat.cast_zero, mul_zero, add_zero]
    calc _ ≤ (lam : ℝ)⁻¹ * (2 * (lam : ℝ)⁻¹ ^ e) := mul_le_mul_of_nonneg_left (by linarith) h0
      _ = _ := by rw [← inv_pow, pow_succ]; ring

/-- Dig once, then idle if nothing was found, and dig there for ever if something was. -/
noncomputable def once (lam : ℕ) (a : Act L M) : Hist (Option (Fin 1 × Unit × Act L M)) ℕ → Fin 1 → Unit → Unit → Act L M
  | [] => fun _ _ _ => a
  | o :: _ => fun _ _ _ => if o (some (0, (), a)) = some (earn lam a M) then none else a

lemma once_later (hL : 0 < L) (hlam : 1 ≤ lam) (a : Act L M) (o) (θ : Fin (M + 1)) : ∀ n H,
    plain (ladder L M lam) (once lam a) n (o :: H) θ = n * (price lam (if o (some (0, (), a)) = some (earn lam a M) then none else a) θ.1 : ℝ≥0∞)
  | 0, H => by simp [plain, World.loss, World.total]
  | n + 1, H => by
    rw [plain_succ]
    simp only [List.cons_append, once_later hL hlam a o θ n]
    rw [lintegral_const, measure_univ, mul_one, cost_eq hL hlam, once]
    push_cast; ring

lemma once_loss (hL : 0 < L) (hlam : 1 ≤ lam) (a : Act L M) (n : ℕ) (θ : Fin (M + 1)) :
    plain (ladder L M lam) (once lam a) (n + 1) [] θ = price lam a θ.1 + n * (price lam (if earn lam a θ.1 = earn lam a M then none else a) θ.1 : ℝ≥0∞) := by
  rw [plain_succ]
  have h := draw_note (lam := lam) (once lam a []) θ fun o => plain (ladder L M lam) (once lam a) n ([] ++ [o]) θ
  have h1 : note lam (once lam a []) θ (some (0, (), a)) = some (earn lam a θ.1) := note_act (once lam a []) θ
  rw [h, List.nil_append, once_later hL hlam, h1, cost_eq hL hlam]
  simp only [Option.some.injEq]; rfl

lemma toll_dig {t : ℕ} (ht : t ≤ M) (h : Fin L) (j : Fin M) : (toll M lam t (some (h, j) : Act L M) : ℝ) = ∑ i ∈ Ico t M, (odds M lam i : ℝ) * (price lam (some (h, j) : Act L M) i : ℝ) + 2 ^ h.1 := by
  unfold toll; push_cast
  rw [sum_left ht fun i => (odds M lam i : ℝ) * (price lam (some (h, j) : Act L M) i : ℝ)]
  simp [odds, price]

/-- What the ladder can be played for if the horizon is known. -/
lemma once_le {Q : ℕ} (hQ : 0 < Q) (hlam : lam = 4 * Q) (k : Fin L) (t N : ℕ) (hN : N ≤ Q * lam ^ fin k t) :
    ∃ g, (∑ θ ∈ left M t, odds M lam θ.1 * plain (ladder L M lam) g N [] θ) ≠ ∞ ∧ (∑ θ ∈ left M t, odds M lam θ.1 * plain (ladder L M lam) g N [] θ).toReal ≤ 2 * 2 ^ k.1 := by
  have h1k : (1 : ℝ) ≤ 2 ^ k.1 := one_le_pow₀ (by norm_num)
  obtain _ | n := N
  · exact ⟨fun _ _ _ _ => none, by simp [plain, World.loss, World.total], by simp [plain, World.loss, World.total]⟩
  have key : ∀ a : Act L M, (∑ θ ∈ left M t, odds M lam θ.1 * plain (ladder L M lam) (once lam a) (n + 1) [] θ) =
      ((toll M lam t a + n * ∑ θ ∈ left M t, odds M lam θ.1 * price lam (if earn lam a θ.1 = earn lam a M then none else a) θ.1 : ℝ≥0) : ℝ≥0∞) := fun a => by
    unfold toll
    push_cast
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun θ _ => by rw [once_loss k.pos (by omega)]; ring
  rcases le_or_gt M t with ht | ht
  · refine ⟨once lam none, by rw [key]; exact ENNReal.coe_ne_top, ?_⟩
    rw [key, ENNReal.coe_toReal]
    have h0 : ∀ θ ∈ left M t, (odds M lam θ.1 * price lam (none : Act L M) θ.1 : ℝ≥0) = 0 := fun θ hθ => by
      have : ¬ θ.1 < M := by simp only [left, mem_filter] at hθ; omega
      simp [price, this]
    unfold toll
    simp only [ite_self]
    rw [sum_eq_zero h0]; simp
  · have hj : t / 4 ^ k.1 < M := (Nat.div_le_self _ _).trans_lt ht
    set a : Act L M := some (k, ⟨t / 4 ^ k.1, hj⟩) with ha
    refine ⟨once lam a, by rw [key]; exact ENNReal.coe_ne_top, ?_⟩
    rw [key, ENNReal.coe_toReal]
    have hj1 := Nat.div_mul_le_self t (4 ^ k.1)
    have e : left M (fin k t) = (left M t).filter fun θ => earn lam a θ.1 = earn lam a M := by
      have := left_max (M := M) (lam := lam) (by omega) a t
      rw [max_eq_right (show t ≤ upto a from (lt_fin k t).le)] at this
      exact this
    -- the dig and what follows are both paid for by the treasures beyond the block
    have h1 : (toll M lam t a : ℝ) ≤ 2 ^ k.1 + (2 ^ k.1 + 1) * toll M lam (fin k t) (none : Act L M) := by
      rw [ha, toll_dig ht.le, add_comm]
      refine add_le_add le_rfl ?_
      unfold toll; push_cast
      rw [e, sum_filter]
      have e2 : ∀ θ : Fin (M + 1), (if earn lam a θ.1 = earn lam a M then (odds M lam θ.1 : ℝ) * (price lam (none : Act L M) θ.1 : ℝ) else 0) =
        (fun i : ℕ => if fin k t ≤ i ∧ i < M then (odds M lam i : ℝ) else 0) θ.1 := fun θ => by
        have q1 := quiet (lam := lam) (by omega) a θ.1
        have q2 : upto a = fin k t := rfl
        rw [q2] at q1
        have := θ.2
        by_cases c1 : earn lam a θ.1 = earn lam a M
        · have c2 := q1.1 c1
          by_cases c3 : θ.1 < M
          · rw [if_pos c1]; simp only; rw [if_pos ⟨by omega, c3⟩]; simp [price, c3]
          · rw [if_pos c1]; simp only; rw [if_neg (by omega)]; simp [price, c3]
        · have c2 := mt q1.2 c1
          rw [if_neg c1]; simp only; rw [if_neg (by omega)]
      simp only [e2]
      rw [sum_left ht.le fun i : ℕ => if fin k t ≤ i ∧ i < M then (odds M lam i : ℝ) else 0, if_neg (by simp), add_zero, mul_sum]
      refine sum_le_sum fun i hi => ?_
      have hi := mem_Ico.1 hi
      have e3 : (t / 4 ^ k.1 + 1) * 4 ^ k.1 = fin k t := rfl
      simp only [price, if_pos hi.2, e3]
      rw [if_neg (by omega)]
      by_cases c : i < fin k t
      · rw [if_pos c, if_neg (by omega)]; simp
      · rw [if_neg c, if_pos ⟨by omega, hi.2⟩]; push_cast; exact le_of_eq (by ring)
    have h2 : ((∑ θ ∈ left M t, odds M lam θ.1 * price lam (if earn lam a θ.1 = earn lam a M then none else a) θ.1 : ℝ≥0) : ℝ) ≤ toll M lam (fin k t) (none : Act L M) := by
      refine NNReal.coe_le_coe.2 ?_
      unfold toll
      rw [e, sum_filter]
      refine sum_le_sum fun θ hθ => ?_
      split_ifs with h
      · exact le_rfl
      · have q1 := mt (quiet (lam := lam) (by omega) a θ.1).2 h
        have q2 : upto a = fin k t := rfl
        have q3 : min t M ≤ θ.1 := (mem_filter.1 hθ).2
        have e3 : (t / 4 ^ k.1 + 1) * 4 ^ k.1 = fin k t := rfl
        rw [q2] at q1
        have : price lam a θ.1 = 0 := by
          simp only [ha, price, e3]
          rw [if_pos (by omega), if_neg (by omega), if_pos (by omega)]
        rw [this]; simp
    have h3 := idle_le (L := L) (M := M) (lam := lam) (by omega) (fin k t)
    have hl : (0 : ℝ) < lam := by exact_mod_cast (by omega : 0 < lam)
    have hQr : (1 : ℝ) ≤ Q := by exact_mod_cast hQ
    set z := (toll M lam (fin k t) (none : Act L M) : ℝ) with hz
    have hz0 : 0 ≤ z := NNReal.coe_nonneg _
    have h4 : (n + 1 : ℝ) * z ≤ 1 / 2 := by
      have h5 : (n + 1 : ℝ) ≤ Q * (lam : ℝ) ^ fin k t := by exact_mod_cast hN
      calc _ ≤ Q * (lam : ℝ) ^ fin k t * (2 * ((lam : ℝ) ^ (fin k t + 1))⁻¹) := mul_le_mul h5 h3 hz0 (by positivity)
        _ = (4 * Q : ℕ) / (lam : ℝ) / 2 := by push_cast; rw [pow_succ]; field_simp; norm_num
        _ = 1 / 2 := by rw [← hlam, div_self hl.ne']
    have h5 : z ≤ 1 / 2 := by nlinarith [Nat.cast_nonneg (α := ℝ) n]
    have h6 := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) n)
    have h7 : (2 : ℝ) ^ k.1 * z ≤ 2 ^ k.1 * (1 / 2) := mul_le_mul_of_nonneg_left h5 (by positivity)
    rw [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_natCast]
    nlinarith

lemma drawn_top (hL : 0 < L) (hlam : 1 ≤ lam) (hq : ∀ ν, ∑ σ, q ν σ = 1) (μ : Measure (Fin (M + 1))) (θ : Fin (M + 1)) : ∀ N H, drawn (ladder L M lam) q μ N H θ ≤ (N * top L M lam θ.1 : ℕ)
  | 0, H => by simp [drawn, World.loss, World.total]
  | N + 1, H => by
    simp only [drawn, World.loss, World.total]
    calc _ ≤ ∑ σ, q ((ladder L M lam).belief μ H) σ * (((N + 1) * top L M lam θ.1 : ℕ) : ℝ≥0∞) := by
          refine sum_le_sum fun σ _ => mul_le_mul_right ?_ _
          refine (lintegral_mono (g := fun _ => (((N + 1) * top L M lam θ.1 : ℕ) : ℝ≥0∞)) fun u => ?_).trans (by rw [lintegral_const, measure_univ, mul_one])
          have h1 : (ladder L M lam).cost σ θ ≤ (top L M lam θ.1 : ℝ≥0∞) := by rw [cost_eq hL hlam]; exact_mod_cast price_le hlam _ _
          calc _ ≤ (top L M lam θ.1 : ℝ≥0∞) + (N * top L M lam θ.1 : ℕ) := add_le_add h1 (drawn_top hL hlam hq μ θ N _)
            _ = _ := by push_cast; ring
      _ = _ := by rw [← sum_mul, hq, one_mul]

lemma owes_top (hL : 0 < L) (hlam : 1 ≤ lam) (hq : ∀ ν, ∑ σ, q ν σ = 1) (N t : ℕ) : owes q lam N t ≠ ∞ :=
  ENNReal.sum_ne_top.2 fun θ _ => ENNReal.mul_ne_top ENNReal.coe_ne_top (ne_top_of_le_ne_top (ENNReal.natCast_ne_top _) (drawn_top hL hlam hq _ θ N []))

lemma fin_le {k t : ℕ} (hk : k < L) (hd : 4 ^ L ∣ M) (ht : t < M) : fin k t ≤ M := by
  obtain ⟨q, rfl⟩ := (pow_dvd_pow 4 hk.le).trans hd
  unfold fin
  rw [mul_comm (4 ^ k) q]
  exact Nat.mul_le_mul_right _ (Nat.div_lt_of_lt_mul ht)

/-- A rule that reads only the belief does not stay within `C` of the best on this ladder. -/
theorem ladder_ratio {C : ℕ} (hC : 0 < C) (hL : L = 8 * C + 3) (hM : M = 4 * C * 4 ^ L) {Q : ℕ} (hQ : Q = 2 * C * 2 ^ L) (hlam : lam = 4 * Q) (hq : ∀ ν, ∑ σ, q ν σ = 1) :
    ∃ t N g, N ≤ Q * lam ^ M ∧ C * ∫⁻ θ, plain (ladder L M lam) g N [] θ ∂prior M lam t < ∫⁻ θ, drawn (ladder L M lam) q (prior M lam t) N [] θ ∂prior M lam t := by
  by_contra hcon
  push Not at hcon
  have hQ0 : 0 < Q := by rw [hQ]; positivity
  have hM0 : 0 < M := by rw [hM]; positivity
  have hL0 : 0 < L := by omega
  have hl1 : 1 ≤ lam := by omega
  have hlr : (0 : ℝ) < lam := by exact_mod_cast hl1
  have qf : ∀ ν σ, q ν σ ≠ ∞ := fun ν σ => ne_top_of_le_ne_top ENNReal.one_ne_top ((hq ν).symm ▸ single_le_sum (fun _ _ => zero_le) (mem_univ σ))
  have hbound : ∀ t N g, N ≤ Q * lam ^ M → owes q lam N t ≤ C * ∑ θ ∈ left M t, odds M lam θ.1 * plain (ladder L M lam) g N [] θ := fun t N g hN => by
    have h := hcon t N g hN
    rw [mean_prior, mean_prior, mul_left_comm] at h
    exact (ENNReal.mul_le_mul_iff_right (ENNReal.inv_ne_zero.2 ENNReal.coe_ne_top) (ENNReal.inv_ne_top.2 (whole_ne t))).1 h
  refine no_ladder (A := Fin 1 → Unit → Unit → Act L M) hC hL hM hQ hl1 (fun t σ => (q (prior M lam t) σ).toReal) (fun _ _ => ENNReal.toReal_nonneg) (fun t => ?_)
    (fun t σ => (toll M lam t (σ 0 () ()) : ℝ)) (fun t σ => max t (upto (σ 0 () ()))) (fun t ht σ => ?_)
    (fun N t => if t < M then (owes q lam N t).toReal else 0) (fun N t => ?_) (fun N t ht => ?_) fun k hk t N hN => ?_
  · rw [← ENNReal.toReal_sum fun σ _ => qf _ σ, hq, ENNReal.toReal_one]
  · generalize σ 0 () () = a
    rcases a with _ | ⟨h, j⟩
    · have hc0 : (0 : ℝ) ≤ toll M lam t (none : Act L M) := NNReal.coe_nonneg _
      refine ⟨fun e h1 h2 => ?_, ?_, ?_⟩
      · unfold toll; push_cast
        rw [sum_left ht.le fun i => (odds M lam i : ℝ) * (price lam (none : Act L M) i : ℝ)]
        have h3 := single_le_sum (f := fun i => (odds M lam i : ℝ) * (price lam (none : Act L M) i : ℝ)) (fun _ _ => by positivity) (mem_Ico.2 ⟨(by omega : t ≤ e - 1), (by omega : e - 1 < M)⟩)
        have h4 : (odds M lam (e - 1) : ℝ) * (price lam (none : Act L M) (e - 1) : ℝ) = ((lam : ℝ) ^ e)⁻¹ := by
          simp only [price, odds]; rw [if_pos (by omega), if_pos (by omega), Nat.sub_add_cancel (by omega)]; push_cast; exact mul_one _
        have h5 : (0 : ℝ) ≤ (odds M lam M : ℝ) * (price lam (none : Act L M) M : ℝ) := by positivity
        rw [← h4]; linarith
      · simp only [upto, Nat.max_zero, ite_true, mul_zero, sum_const_zero, zero_add]; linarith
      · simp only [upto, Nat.max_zero]; rw [min_eq_left ht.le]
        have : 0 ≤ (2 : ℝ) ^ (L + 1) * toll M lam t (none : Act L M) := by positivity
        linarith
    · have e : 2 ^ (L + 1) * ((min (j.1 * 4 ^ h.1) M - t : ℕ) : ℝ) + 2 ^ h.1 ≤ toll M lam t (some (h, j) : Act L M) := by
        rw [toll_dig ht.le]
        refine add_le_add ?_ le_rfl
        have h2 : (Ico t M).filter (fun i => i < j.1 * 4 ^ h.1) = Ico t (min (j.1 * 4 ^ h.1) M) := by ext i; simp only [mem_filter, mem_Ico]; omega
        calc _ = ∑ i ∈ Ico t M, if i < j.1 * 4 ^ h.1 then (2 : ℝ) ^ (L + 1) else 0 := by rw [← sum_filter, h2, sum_const, Nat.card_Ico, nsmul_eq_mul, mul_comm]
          _ ≤ _ := sum_le_sum fun i hi => by
              split_ifs with c
              · simp only [price, odds, if_pos (mem_Ico.1 hi).2, if_pos c]; push_cast
                exact le_of_eq (by field_simp)
              · positivity
      have h1 : (0 : ℝ) ≤ 2 ^ (L + 1) * ((min (j.1 * 4 ^ h.1) M - t : ℕ) : ℝ) := by positivity
      have h2 : (1 : ℝ) ≤ 2 ^ h.1 := one_le_pow₀ (by norm_num)
      refine ⟨fun e' _ _ => ?_, toll_levels h.2 ht (by linarith) fun h3 => ?_⟩
      · have : ((lam : ℝ) ^ e')⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (one_le_pow₀ (by exact_mod_cast hl1))
        linarith
      · rwa [Nat.cast_sub (by omega)] at e
  · split_ifs; exacts [ENNReal.toReal_nonneg, le_rfl]
  · rw [if_pos ht]
    refine le_trans ?_ (ENNReal.toReal_mono (owes_top hL0 hl1 hq (N + 1) t) (owes_succ hL0 hl1 N t))
    rw [ENNReal.toReal_sum fun σ _ => ENNReal.mul_ne_top (qf _ σ) (ENNReal.add_ne_top.2 ⟨ENNReal.coe_ne_top, owes_top hL0 hl1 hq N _⟩)]
    refine sum_le_sum fun σ _ => ?_
    rw [ENNReal.toReal_mul, ENNReal.toReal_add ENNReal.coe_ne_top (owes_top hL0 hl1 hq N _), ENNReal.coe_toReal]
    refine mul_le_mul_of_nonneg_left (add_le_add le_rfl ?_) ENNReal.toReal_nonneg
    split_ifs; exacts [le_rfl, ENNReal.toReal_nonneg]
  · split_ifs with ht
    · obtain ⟨g, h1, h2⟩ := once_le (M := M) hQ0 hlam ⟨k, hk⟩ t N hN
      have h3 : N ≤ Q * lam ^ M := hN.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right hl1 (fin_le hk ⟨4 * C, by rw [hM, mul_comm]⟩ ht)))
      refine (ENNReal.toReal_mono (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) h1) (hbound t N g h3)).trans ?_
      rw [ENNReal.toReal_mul, ENNReal.toReal_natCast]
      have := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) C)
      linarith
    · positivity

lemma size_le {C : ℕ} (hC : 0 < C) : 4 * C * 4 ^ (8 * C + 3) ≤ 2 ^ (17 * C + 8) ∧ 9 * C + 6 ≤ 2 ^ (3 * C + 1) := by
  have h1 : C ≤ 2 ^ C := Nat.lt_two_pow_self.le
  have h3 : 4 * C * 4 ^ (8 * C + 3) ≤ 2 ^ (17 * C + 8) := by
    calc _ ≤ 4 * 2 ^ C * 4 ^ (8 * C + 3) := by gcongr
      _ = _ := by rw [show (4 : ℕ) = 2 ^ 2 by norm_num, ← pow_mul, ← pow_add, ← pow_add]; congr 1; ring
  have h4 : 9 * C + 6 ≤ 2 ^ (3 * C + 1) := by
    clear h1 h3
    induction C, hC using Nat.le_induction with
    | base => norm_num
    | succ n hn ih => rw [show 3 * (n + 1) + 1 = 3 * n + 1 + 3 by ring, pow_add]; omega
  exact ⟨h3, h4⟩

lemma arms_le {C : ℕ} (hC : 0 < C) : (8 * C + 3) * (4 * C * 4 ^ (8 * C + 3)) + 1 ≤ 2 ^ (20 * C + 10) := by
  obtain ⟨h3, h4⟩ := size_le hC
  have h5 : (8 * C + 3) * (4 * C * 4 ^ (8 * C + 3)) ≤ 2 ^ (20 * C + 9) := by
    calc _ ≤ 2 ^ (3 * C + 1) * 2 ^ (17 * C + 8) := Nat.mul_le_mul (by omega) h3
      _ = _ := by rw [← pow_add]; congr 1; ring
  have h6 : 1 ≤ 2 ^ (20 * C + 9) := Nat.one_le_two_pow
  have h7 : 2 ^ (20 * C + 10) = 2 * 2 ^ (20 * C + 9) := by ring
  omega

lemma horizon_le {C : ℕ} (hC : 0 < C) : 2 * C * 2 ^ (8 * C + 3) * (4 * (2 * C * 2 ^ (8 * C + 3))) ^ (4 * C * 4 ^ (8 * C + 3)) ≤ 2 ^ 2 ^ (20 * C + 10) := by
  have h1 : C ≤ 2 ^ C := Nat.lt_two_pow_self.le
  have h2 : 4 * (2 * C * 2 ^ (8 * C + 3)) ≤ 2 ^ (9 * C + 6) := by
    calc _ = 8 * C * 2 ^ (8 * C + 3) := by ring
      _ ≤ 8 * 2 ^ C * 2 ^ (8 * C + 3) := by gcongr
      _ = _ := by rw [show 9 * C + 6 = 3 + C + (8 * C + 3) by ring, pow_add 2 (3 + C), pow_add 2 3 C]; norm_num
  obtain ⟨h3, h4⟩ := size_le hC
  calc _ ≤ 4 * (2 * C * 2 ^ (8 * C + 3)) * (4 * (2 * C * 2 ^ (8 * C + 3))) ^ (4 * C * 4 ^ (8 * C + 3)) := Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ (by norm_num))
    _ = (4 * (2 * C * 2 ^ (8 * C + 3))) ^ (4 * C * 4 ^ (8 * C + 3) + 1) := by rw [pow_succ]; ring
    _ ≤ (2 ^ (9 * C + 6)) ^ (2 ^ (17 * C + 8) + 1) := (Nat.pow_le_pow_left h2 _).trans (Nat.pow_le_pow_right (by positivity) (by omega))
    _ = 2 ^ ((9 * C + 6) * (2 ^ (17 * C + 8) + 1)) := (pow_mul _ _ _).symm
    _ ≤ _ := Nat.pow_le_pow_right (by norm_num) (by
      calc _ ≤ 2 ^ (3 * C + 1) * 2 ^ (17 * C + 9) := Nat.mul_le_mul h4 (by rw [pow_succ 2 (17 * C + 8)]; have := Nat.one_le_two_pow (n := 17 * C + 8); omega)
        _ = _ := by rw [← pow_add]; congr 1; ring)

/-- No constant is enough. For each `C` there is one bandit, with a fixed pay for each arm in each world that the player sees, on which every rule that reads only the belief
loses more than `C` times what some agent loses, for some prior and some number of episodes. It needs at most `K = 2 ^ (20 C + 10)` arms and `2 ^ K` episodes. -/
theorem belief_only_unbounded {C : ℕ} (hC : 0 < C) : ∃ L M lam : ℕ, L * M + 1 ≤ 2 ^ (20 * C + 10) ∧ ∀ q : Measure (Fin (M + 1)) → (Fin 1 → Unit → Unit → Act L M) → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) →
    ∃ (μ : Measure (Fin (M + 1))) (_ : IsProbabilityMeasure μ) (N : ℕ) (g : Hist (Option (Fin 1 × Unit × Act L M)) ℕ → Fin 1 → Unit → Unit → Act L M), N ≤ 2 ^ 2 ^ (20 * C + 10) ∧
      C * ∫⁻ θ, plain (ladder L M lam) g N [] θ ∂μ < ∫⁻ θ, drawn (ladder L M lam) q μ N [] θ ∂μ := by
  refine ⟨8 * C + 3, 4 * C * 4 ^ (8 * C + 3), 4 * (2 * C * 2 ^ (8 * C + 3)), arms_le hC, fun q hq => ?_⟩
  obtain ⟨t, N, g, hN, h⟩ := ladder_ratio (q := q) hC rfl rfl rfl rfl hq
  exact ⟨prior _ _ t, inferInstance, N, g, hN.trans (horizon_le hC), h⟩

end World
end Bamdp.Target.Ladder
#print axioms Bamdp.Target.campaign_ratio
#print axioms Bamdp.Target.belief_only_weights
#print axioms Bamdp.Target.belief_only_ratio
#print axioms Bamdp.Target.belief_only_range
#print axioms Bamdp.Target.mdp_belief_only
#print axioms Bamdp.Target.Ladder.belief_only_unbounded
