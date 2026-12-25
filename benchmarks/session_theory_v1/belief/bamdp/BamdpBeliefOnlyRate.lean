import BamdpBeliefOnly

/-!
# Rules that read only the belief: better shares, chosen campaigns, greedy

`better`: the factor `6 (l + 1)(m + 1)(m + 2)` with `l = ⌊log₂ N⌋` and `m = ⌊log₂ (l + 1)⌋`, about `log N (log log N)²`, in place of `6 (l + 1)(l + 2)`. Only the shares of the scales change.
  It is the smaller of the two for every `N` from `2 ^ 41`.
`campaign_N`: with campaigns from a set `𝒢` the factor holds against the loss over `N` episodes of each member, if `𝒢` holds the rest of each member and every switch from one member to another after some episodes.
  Without switches `campaign_ratio` compares with discounted loss only, and against the loss over `N` episodes it can fail.
`greedy`: always playing the plan of least expected loss, which also reads only the belief, has factor `N`. So the bounds above say something new only once `N` is larger than they are, near a thousand episodes.
`both`: the lower and the upper bound hold on one bandit for one rule, with positive loss of the other agent, so neither is empty.

If a plan has expected loss 0 under the belief, the rule plays such a plan. The loss of an episode has to be bounded, the plans finite and the outcomes countable.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.Target
/-- Shares: the block `2^j ≤ k+1 < 2^(j+1)` gets `1/((j+1)(j+2))`, split evenly. -/
noncomputable def vb (k : ℕ) : ℝ≥0∞ := ((2 ^ Nat.log 2 (k + 1) * ((Nat.log 2 (k + 1) + 1) * (Nat.log 2 (k + 1) + 2)) : ℕ) : ℝ≥0∞)⁻¹

lemma vb_block (n : ℕ) : ∑ k ∈ Finset.range (2 ^ n - 1), vb k = ∑ j ∈ Finset.range n, (((j + 1) * (j + 2) : ℕ) : ℝ≥0∞)⁻¹ := by
  induction n with
  | zero => simp
  | succ n ih =>
    have e : 2 ^ (n + 1) - 1 = (2 ^ n - 1) + 2 ^ n := by have := Nat.one_le_two_pow (n := n); rw [pow_succ]; omega
    rw [e, Finset.sum_range_add, ih, Finset.sum_range_succ]
    congr 1
    have h : ∀ i ∈ Finset.range (2 ^ n), vb (2 ^ n - 1 + i) = ((2 ^ n * ((n + 1) * (n + 2)) : ℕ) : ℝ≥0∞)⁻¹ := fun i hi => by
      have hi := Finset.mem_range.1 hi
      have h1 := Nat.one_le_two_pow (n := n)
      have : Nat.log 2 (2 ^ n - 1 + i + 1) = n := (Nat.log_eq_iff (Or.inr ⟨by norm_num, by omega⟩)).2 ⟨by omega, by rw [pow_succ]; omega⟩
      unfold vb; rw [this]
    rw [Finset.sum_congr rfl h, Finset.sum_const, Finset.card_range, nsmul_eq_mul, Nat.cast_mul (2 ^ n),
      ENNReal.mul_inv (Or.inr (ENNReal.natCast_ne_top _)) (Or.inl (ENNReal.natCast_ne_top _)), ← mul_assoc, ENNReal.mul_inv_cancel (by simp) (ENNReal.natCast_ne_top _), one_mul]

lemma vb_sum : ∑' k, vb k = 1 := by
  have h : Tendsto (fun n : ℕ => 2 ^ n - 1) atTop atTop := tendsto_atTop_mono (f := fun n : ℕ => n) (fun n => by have := Nat.lt_two_pow_self (n := n); show n ≤ 2 ^ n - 1; omega) tendsto_id
  rw [ENNReal.tsum_eq_iSup_nat' h, ← weights, ENNReal.tsum_eq_iSup_nat]
  exact iSup_congr vb_block

/-- `log N (log log N)²` in place of `(log N)²`. -/
theorem better {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype Pl] [Nonempty Pl]
    (G : World Θ J Y Pl) {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) :
    ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl) (N : ℕ),
      ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ (6 * ((Nat.log 2 N + 1) * ((Nat.log 2 (Nat.log 2 N + 1) + 1) * (Nat.log 2 (Nat.log 2 N + 1) + 2))) : ℕ) * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨q, hq, h⟩ := belief_only_weights G hB hc _ vb_sum
  refine ⟨q, hq, fun μ _ I _ w hw s N => ?_⟩
  have := h μ I w hw s N (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
  rw [vb, inv_inv] at this
  refine this.trans (mul_le_mul_left ?_ _)
  have h2 := Nat.pow_log_le_self 2 (show Nat.log 2 N + 1 ≠ 0 by omega)
  exact_mod_cast Nat.mul_le_mul_left 6 (Nat.mul_le_mul_right _ h2)

section
variable {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J]
variable {G : World Θ J Y Pl} [Fintype Pl]

/-- Greedy, a rule that reads only the belief, has factor N. -/
theorem greedy [Nonempty Pl] : ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧
    ∀ (N : ℕ) (μ : Measure Θ) [IsProbabilityMeasure μ] (g : Hist J Y → Pl), ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ N * ∫⁻ θ, plain G g N [] θ ∂μ := by
  choose b hb using fun ν : Measure Θ => Finite.exists_min fun σ => spend G ν σ
  have hq : ∀ ν : Measure Θ, ∑ σ, (if σ = b ν then (1 : ℝ≥0∞) else 0) = 1 := fun ν => by simp
  refine ⟨fun ν σ => if σ = b ν then 1 else 0, hq, fun N μ _ g => ?_⟩
  set F : Measure Θ → ℝ≥0∞ := least G Set.univ 0 with hF
  have e0 : ∀ (h : Hist J Y → Pl) θ, ever G 0 h θ = G.cost (h []) θ := fun h θ => by rw [ever_step]; simp
  have eF : ∀ ν : Measure Θ, F ν = spend G ν (b ν) := fun ν => by
    refine le_antisymm ((iInf₂_le (fun _ => b ν) (Set.mem_univ _)).trans (le_of_eq (lintegral_congr fun θ => e0 _ θ))) (le_iInf₂ fun h _ => ?_)
    simp only [e0]; exact hb ν (h [])
  obtain _ | N := N
  · simp [drawn, World.loss, World.total]
  -- N copies of the least loss of one episode
  have key : ∀ (N : ℕ) (μ : Measure Θ) [IsProbabilityMeasure μ], ∫⁻ θ, drawn G (fun ν σ => if σ = b ν then 1 else 0) μ N [] θ ∂μ ≤ N * F μ := by
    intro N; induction N with
    | zero => intro μ _; simp [drawn, World.loss, World.total]
    | succ N ih =>
      intro μ _
      have h1 := loss_look (G := G) (μ := μ) (w := fun H σ => if σ = b (G.belief μ H) then (1 : ℝ≥0∞) else 0) (s := fun _ σ => σ) N []
      simp only [look, World.like, List.map_nil, List.prod_nil, one_mul, belief_nil, List.nil_append, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h1
      rw [drawn, h1, lintegral_add_left (G.cost_meas _)]
      have := tower (G := G) μ (b μ) (f := fun o θ => drawn G (fun ν σ => if σ = b ν then 1 else 0) μ N [o] θ) (g := fun o _ => N * F (G.belief μ [o])) (fun o => meas_loss N _) (fun o => measurable_const) fun o h0 => ?_
      · calc _ ≤ spend G μ (b μ) + N * after G F μ (b μ) := by
              refine add_le_add le_rfl (this.trans (le_of_eq ?_))
              rw [after, ← lintegral_const_mul]
              · exact lintegral_congr fun θ => lintegral_const_mul _ Measurable.of_discrete
              · exact meas_draw (G := G) (f := fun u _ => F (G.belief μ [(G.tree (b μ)).seen u])) fun u => measurable_const
          _ ≤ F μ + N * F μ := add_le_add (eF μ).ge (mul_le_mul_right (least_info μ _) _)
          _ = _ := by push_cast; ring
      · have := belief_prob h0
        rw [lintegral_const, measure_univ, mul_one]
        calc _ = ∫⁻ θ, drawn G (fun ν σ => if σ = b ν then 1 else 0) (G.belief μ [o]) N [] θ ∂G.belief μ [o] := lintegral_congr fun θ => by rw [← drawn_restart μ h0 θ N [], List.append_nil]
          _ ≤ _ := ih _
  refine (key (N + 1) μ).trans (mul_le_mul_right ?_ _)
  refine (iInf₂_le g (Set.mem_univ _)).trans (lintegral_mono fun θ => ?_)
  rw [e0, plain_succ]; exact le_self_add

/-- Campaigns from a set that also holds switches: then the bound is against the N-episode loss. -/
theorem campaign_N [Nonempty Pl] {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) {𝒢 : Set (Hist J Y → Pl)}
    (hG : ∀ g ∈ 𝒢, ∀ o, (fun H => g (o :: H)) ∈ 𝒢) (hS : ∀ h ∈ 𝒢, ∀ g ∈ 𝒢, ∀ N, switch N h g ∈ 𝒢) :
    ∃ q : Measure Θ → Pl → ℝ≥0∞, (∀ ν, ∑ σ, q ν σ = 1) ∧ ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (g : Hist J Y → Pl) (_ : g ∈ 𝒢) (N : ℕ),
      ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ (6 * ((Nat.log 2 N + 1) * (Nat.log 2 N + 2)) : ℕ) * ∫⁻ θ, plain G g N [] θ ∂μ := by
  have hr : ∀ k : ℕ, (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) + ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ = 1 := fun k => tsub_add_cancel_of_le (ENNReal.inv_le_one.2 (by exact_mod_cast Nat.one_le_two_pow))
  obtain ⟨q, hq, h⟩ := campaign_ratio (G := G) (𝒢 := 𝒢) hB hc hG _ (fun k => 1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) (fun k => ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) weights hr
  refine ⟨q, hq, fun μ _ g hg N => ?_⟩
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [drawn, World.loss, World.total]
  set k := Nat.log 2 N with hk
  have h1 : 2 ^ k ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have h2 : N ≤ 2 * 2 ^ k := by have := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) N; rw [← hk, pow_succ] at this; omega
  set γ : ℝ≥0∞ := 1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ with hγ
  have hhalf : γ ^ N ≤ 2⁻¹ := half_pow (by positivity) h1
  set P := ∫⁻ θ, plain G g N [] θ ∂μ
  -- repeat the first N episodes of g, n times
  have it : ∀ n : ℕ, ∃ f ∈ 𝒢, ∫⁻ θ, ever G γ f θ ∂μ ≤ 2 * P + (2⁻¹ : ℝ≥0∞) ^ n * (B * ((2 ^ k : ℕ) : ℝ≥0∞)) := fun n => by
    induction n with
    | zero =>
      refine ⟨g, hg, ?_⟩
      have := lintegral_mono (μ := μ) fun θ => ever_le (G := G) hc (hr k) (by simp) g θ
      rw [lintegral_const, measure_univ, mul_one, inv_inv] at this
      rw [pow_zero, one_mul]
      exact this.trans le_add_self
    | succ n ih =>
      obtain ⟨f, hf, h⟩ := ih
      refine ⟨switch N g f, hS g hg f hf N, ?_⟩
      have h1 : ∫⁻ θ, ever G γ (switch N g f) θ ∂μ ≤ P + γ ^ N * ∫⁻ θ, ever G γ f θ ∂μ := by
        rw [← lintegral_const_mul _ (meas_ever f), ← lintegral_add_left (meas_plain _ _ _)]
        refine lintegral_mono fun θ => iSup_le fun n => ?_
        have m : Monotone fun n => faded G γ (switch N g f) n [] θ := monotone_nat_of_le_succ fun n => faded_mono _ θ n []
        refine (m (Nat.le_add_left n N)).trans ?_
        simp only [faded_switch N g f θ n N [] (by simp)]
        exact add_le_add (faded_le ((le_self_add).trans (hr k).le) g θ N []) (mul_le_mul_right (le_iSup (fun n => faded G γ f n [] θ) n) _)
      refine h1.trans ((add_le_add le_rfl (mul_le_mul' hhalf h)).trans (le_of_eq ?_))
      rw [mul_add, ← mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul, ← add_assoc, two_mul, pow_succ']; ring
  have h5 : 1 + (N : ℝ≥0∞) * ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ ≤ 3 := by
    calc _ ≤ (1 + 2 : ℝ≥0∞) := by
          refine add_le_add le_rfl ?_
          rw [← div_eq_mul_inv]; exact ENNReal.div_le_of_le_mul (by exact_mod_cast h2)
      _ = 3 := by norm_num
  set c : ℝ≥0∞ := (((k + 1) * (k + 2) : ℕ) : ℝ≥0∞) with hcdef
  have hct : c ≠ ∞ := ENNReal.natCast_ne_top _
  have all : ∀ n : ℕ, ∫⁻ θ, drawn G q μ N [] θ ∂μ ≤ c * (3 * (2 * P + (2⁻¹ : ℝ≥0∞) ^ n * (B * ((2 ^ k : ℕ) : ℝ≥0∞)))) := fun n => by
    obtain ⟨f, hf, hfl⟩ := it n
    have := h μ k (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _)) f hf N
    rw [inv_inv] at this
    exact this.trans (mul_le_mul_right (mul_le_mul' h5 hfl) _)
  have lim : Tendsto (fun n : ℕ => c * (3 * (2 * P + (2⁻¹ : ℝ≥0∞) ^ n * (B * ((2 ^ k : ℕ) : ℝ≥0∞))))) atTop (𝓝 (c * (3 * (2 * P + 0 * (B * ((2 ^ k : ℕ) : ℝ≥0∞)))))) := by
    refine ENNReal.Tendsto.const_mul (ENNReal.Tendsto.const_mul (tendsto_const_nhds.add (ENNReal.Tendsto.mul_const (ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one (by simp)) (Or.inr ?_))) (Or.inr (by norm_num))) (Or.inr hct)
    exact ENNReal.mul_ne_top hB (ENNReal.natCast_ne_top _)
  refine (ge_of_tendsto' lim all).trans (le_of_eq ?_)
  rw [hcdef]; push_cast; ring
end
/-- Both theorems on one bandit: the rule of the upper bound, on the ladder, with positive finite competitor loss, and `C < 6 (..)(..)`. -/
theorem both {C : ℕ} (hC : 0 < C) : ∃ (L M lam : ℕ) (q : Measure (Fin (M + 1)) → (Fin 1 → Unit → Unit → Ladder.Act L M) → ℝ≥0∞) (μ : Measure (Fin (M + 1))) (_ : IsProbabilityMeasure μ) (N : ℕ)
    (g : Hist (Option (Fin 1 × Unit × Ladder.Act L M)) ℕ → Fin 1 → Unit → Unit → Ladder.Act L M),
    (∀ ν, ∑ σ, q ν σ = 1) ∧ 0 < ∫⁻ θ, plain (Ladder.ladder L M lam) g N [] θ ∂μ ∧
    C * ∫⁻ θ, plain (Ladder.ladder L M lam) g N [] θ ∂μ < ∫⁻ θ, drawn (Ladder.ladder L M lam) q μ N [] θ ∂μ ∧
    ∫⁻ θ, drawn (Ladder.ladder L M lam) q μ N [] θ ∂μ ≤ (6 * ((Nat.log 2 N + 1) * (Nat.log 2 N + 2)) : ℕ) * ∫⁻ θ, plain (Ladder.ladder L M lam) g N [] θ ∂μ := by
  have hL : 0 < 8 * C + 3 := by omega
  obtain ⟨L, M, lam, -, h⟩ := Ladder.belief_only_unbounded hC
  -- the pay of the ladder is a fixed finite table, so its loss is bounded by the sum of all losses
  have hfin : ∀ σ θ, (Ladder.ladder L M lam).cost σ θ ≠ ∞ := fun σ θ => by
    refine ne_top_of_le_ne_top ?_ (tsub_le_self : _ ≤ (⨆ σ', ret (T := 1) (Ladder.pays lam) (fun _ => ()) (fun _ _ _ _ => ()) (fun _ => ()) (fun y => (y : ℝ≥0∞)) σ' θ))
    refine ne_top_of_le_ne_top (b := ∑ σ', ret (T := 1) (Ladder.pays lam) (fun _ => ()) (fun _ _ _ _ => ()) (fun _ => ()) (fun y => (y : ℝ≥0∞)) σ' θ) (ENNReal.sum_ne_top.2 fun σ' _ => ?_) (iSup_le fun σ' => Finset.single_le_sum (f := fun σ' => ret (T := 1) (Ladder.pays lam) (fun _ => ()) (fun _ _ _ _ => ()) (fun _ => ()) (fun y => (y : ℝ≥0∞)) σ' θ) (fun _ _ => zero_le) (Finset.mem_univ σ'))
    have hv := Ladder.visits (lam := lam) σ'
    rw [ret]
    change ∫⁻ u, ∑ j ∈ ((Ladder.ladder L M lam).tree σ').visit u, ((u j : ℕ) : ℝ≥0∞) ∂(Ladder.ladder L M lam).draw θ ≠ ∞
    rw [Ladder.draw_dirac, lintegral_dirac]
    exact ENNReal.sum_ne_top.2 fun _ _ => ENNReal.natCast_ne_top _
  obtain ⟨q, hq, hu⟩ := belief_only_ratio (Ladder.ladder L M lam) (B := ∑ σ, ∑ θ, (Ladder.ladder L M lam).cost σ θ) (ENNReal.sum_ne_top.2 fun σ _ => ENNReal.sum_ne_top.2 fun θ _ => hfin σ θ)
    fun σ θ => (Finset.single_le_sum (f := fun θ => (Ladder.ladder L M lam).cost σ θ) (fun _ _ => zero_le) (Finset.mem_univ θ)).trans (Finset.single_le_sum (f := fun σ => ∑ θ, (Ladder.ladder L M lam).cost σ θ) (fun _ _ => zero_le) (Finset.mem_univ σ))
  obtain ⟨μ, hμ, N, g, -, h1⟩ := h q hq
  have h2 := hu μ Unit (fun _ _ => 1) (fun _ => by simp) (fun H _ => g H) N
  refine ⟨L, M, lam, q, μ, hμ, N, g, hq, pos_iff_ne_zero.2 fun h0 => ?_, h1, h2⟩
  change _ ≤ _ * ∫⁻ θ, plain (Ladder.ladder L M lam) g N [] θ ∂μ at h2
  rw [h0, mul_zero] at h1 h2
  exact absurd h1 (not_lt.2 h2)
end Bamdp.Target

#print axioms Bamdp.Target.better
#print axioms Bamdp.Target.campaign_N
#print axioms Bamdp.Target.greedy
#print axioms Bamdp.Target.both
