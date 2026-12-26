import BamdpSmallSteps

/-!
# A draw kept for life, lived without the draw

`small_steps` pays `κ² N³ K` for a step, and that is not needed.

* `blend`: `σ` any policy that does nothing new, `c < 1` any share. Some policy earns exactly `(1 - c)` times what `π` earns and `c` times what `σ` earns, in every world and for every law at the start. It is `π` with new chances of the acts; there is no draw in it.
* `small_steps_exact`: if the lives of `σ` are at most `M` times as often as among the own lives, some policy that changes no act by more than the share `κ` gains **exactly `κ / (M + κ)` of all that `σ` is better**. No term in `κ²`, no length of the life, any `κ ≥ 0`.
* `forget`: the same for a draw from any continuum. A learner that draws `z` once, keeps it and lives by `σ z` has the same lives as some policy that keeps no draw, but remembers its own acts. So a kept draw earns nothing that a policy without one could not earn. What it buys is that small changes of one law are enough.

Not new: with finitely many plans this is Kuhn's theorem (mixed and behaviour strategies, perfect recall).
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Review

universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]

section Blend
variable {π σ : Policy S A O} [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (σ t)] {τ : ∀ t, Past S A O t × A → ℝ} {c κ M K : ℝ} {N : ℕ}

/-- How often the blend lives a past, for once that `π` does. -/
def wt (c : ℝ) (τ : ∀ t, Past S A O t × A → ℝ) (t : ℕ) (p : Past S A O t) : ℝ := (1 - c) + c * rat τ t p

/-- The ratio of the blend at one act. -/
noncomputable def lean (c : ℝ) (τ : ∀ t, Past S A O t × A → ℝ) (t : ℕ) (y : Past S A O t × A) : ℝ := ((1 - c) + c * (rat τ t y.1 * τ t y)) / wt c τ t y.1

lemma wt_pos (T : Tilt π σ τ) (hc0 : 0 ≤ c) (hc1 : c < 1) (t : ℕ) (p : Past S A O t) : 0 < wt c τ t p := by
  have := mul_nonneg hc0 (rat_nonneg T.nonneg t p); unfold wt; linarith

lemma rat_lean (T : Tilt π σ τ) (hc0 : 0 ≤ c) (hc1 : c < 1) : ∀ t p, rat (lean c τ) t p = wt c τ t p
  | 0, _ => by simp [rat, wt]
  | t + 1, p => by
    rw [rat, rat_lean T hc0 hc1 t, lean, mul_div_cancel₀ _ (wt_pos T hc0 hc1 t p.1).ne', wt, rat]

/-- The ratio of a policy to another has mean 1 over the acts of the other. -/
lemma tau_one (T : Tilt π σ τ) (t : ℕ) (p : Past S A O t) : Integrable (fun a => τ t (p, a)) (π t p) ∧ ∫ a, τ t (p, a) ∂π t p = 1 := by
  have hm : Measurable fun a => τ t (p, a) := (T.meas t).comp measurable_prodMk_left
  have h1 : ∫⁻ a, ENNReal.ofReal (τ t (p, a)) ∂π t p = 1 := by
    have h : σ t p Set.univ = 1 := measure_univ
    rwa [T.eq, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at h
  have hi : Integrable (fun a => τ t (p, a)) (π t p) := (lintegral_ofReal_ne_top_iff_integrable hm.aestronglyMeasurable (Filter.Eventually.of_forall fun a => T.nonneg _ _)).1 (by rw [h1]; exact ENNReal.one_ne_top)
  exact ⟨hi, by rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun a => T.nonneg _ _) hm.aestronglyMeasurable, h1, ENNReal.toReal_one]⟩

/-- **A blend of two policies is a policy.** -/
theorem blend (T : Tilt π σ τ) (hc0 : 0 ≤ c) (hc1 : c < 1) : ∃ π' : Policy S A O, (∀ t, IsMarkovKernel (π' t)) ∧ Tilt π π' (lean c τ) ∧
    ∀ (μ : Measure (Θ × S)) (q : World Θ S A O), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) → ∀ (g : ∀ t, Past S A O (t + 1) → ℝ) (K : ℝ), (∀ t, Measurable (g t)) → (∀ t h, |g t h| ≤ K) → ∀ N,
      worth μ q π' g N = (1 - c) * worth μ q π g N + c * worth μ q σ g N := by
  have m1 : ∀ t, Measurable (lean c τ t) := fun t =>
    (((((rat_meas T.meas t).comp measurable_fst).mul (T.meas t)).const_mul c).const_add _).div ((((rat_meas T.meas t).comp measurable_fst).const_mul c).const_add _)
  have n1 : ∀ t y, 0 ≤ lean c τ t y := fun t y => div_nonneg (by have := mul_nonneg hc0 (mul_nonneg (rat_nonneg T.nonneg t y.1) (T.nonneg t y)); linarith) (wt_pos T hc0 hc1 t y.1).le
  have hu : ∀ t, Measurable (Function.uncurry fun p a => ENNReal.ofReal (lean c τ t (p, a))) := fun t => (m1 t).ennreal_ofReal
  set π' : Policy S A O := fun t => (π t).withDensity fun p a => ENNReal.ofReal (lean c τ t (p, a)) with hπ'
  have T' : Tilt π π' (lean c τ) := ⟨m1, n1, fun t p => Kernel.withDensity_apply _ (hu t) p⟩
  have hM : ∀ t, IsMarkovKernel (π' t) := fun t => ⟨fun p => ⟨by
    obtain ⟨i1, h1⟩ := tau_one T t p
    have h2 : (fun a => lean c τ t (p, a)) = fun a => ((1 - c) + c * rat τ t p * τ t (p, a)) / wt c τ t p := by funext a; rw [lean, mul_assoc]
    have i2 : Integrable (fun a => lean c τ t (p, a)) (π t p) := by rw [h2]; exact ((integrable_const _).add (i1.const_mul _)).div_const _
    rw [T'.eq, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal i2 (Filter.Eventually.of_forall fun a => n1 _ _), h2, integral_div, integral_add (integrable_const _) (i1.const_mul _), integral_const_mul, h1]
    simp only [integral_const, probReal_univ, one_smul, mul_one]
    rw [← wt, div_self (wt_pos T hc0 hc1 t p).ne', ENNReal.ofReal_one]⟩⟩
  refine ⟨π', hM, T', fun μ q _ _ g K hg hgK N => ?_⟩
  rw [worth, worth, worth, mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun t _ => ?_
  rw [mean_tilt T', mean_tilt T]
  have i1 := int_bd (μ := μ) (q := q) (π := π) (hg t) (hgK t)
  have i2 := int_rat (μ := μ) (q := q) T (hg t) (hgK t)
  rw [mean, mean, mean, ← integral_const_mul, ← integral_const_mul, ← integral_add (i1.const_mul _) (i2.const_mul _)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  beta_reduce; rw [rat_lean T hc0 hc1, wt]; ring

/-- **What a small step can gain, without a second order term.** The policy changes no act by more than the share `κ`, at any length of life, and gains `κ / (M + κ)` of all that `σ` is better. It is one policy for all worlds and all laws at the start.
`M` bounds how much more often `σ` lives any past, as in `small_steps`. -/
theorem small_steps_exact [Nonempty O] (T : Tilt π σ τ) (hM : 0 < M) (hτ : ∀ t p, rat τ t p ≤ M) (hκ : 0 ≤ κ) : ∃ (π' : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ), (∀ t, IsMarkovKernel (π' t)) ∧ Tilt π π' ρ ∧ (∀ t y, |ρ t y - 1| ≤ κ) ∧
    ∀ (μ : Measure (Θ × S)) (q : World Θ S A O), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) → ∀ (g : ∀ t, Past S A O (t + 1) → ℝ) (K : ℝ), (∀ t, Measurable (g t)) → (∀ t h, |g t h| ≤ K) → ∀ N,
      worth μ q π' g N - worth μ q π g N = κ / (M + κ) * (worth μ q σ g N - worth μ q π g N) := by
  have hs : 0 < M + κ := by linarith
  set c := κ / (M + κ) with hc
  have hc0 : 0 ≤ c := by positivity
  have hc1 : c < 1 := (div_lt_one hs).2 (by linarith)
  have hcM : c * M = κ * (1 - c) := by rw [hc]; field_simp; ring
  obtain ⟨π', h1, h2, h3⟩ := blend (Θ := Θ) T hc0 hc1
  refine ⟨π', _, h1, h2, fun t y => ?_, fun μ q hμ hq g K hg hgK N => by rw [h3 μ q hμ hq g K hg hgK N]; ring⟩
  have w := wt_pos T hc0 hc1 t y.1
  have r0 := rat_nonneg T.nonneg t y.1
  have r1 := hτ t y.1
  have s0 := mul_nonneg r0 (T.nonneg t y)
  have s1 : rat τ t y.1 * τ t y ≤ M := hτ (t + 1) (y.1, (y.2, Classical.arbitrary O))
  have e : lean c τ t y - 1 = c * (rat τ t y.1 * τ t y - rat τ t y.1) / wt c τ t y.1 := by
    rw [lean, eq_div_iff w.ne', sub_mul, div_mul_cancel₀ _ w.ne', wt]; ring
  rw [e, abs_div, abs_of_pos w, div_le_iff₀ w, abs_mul, abs_of_nonneg hc0]
  have h4 : |rat τ t y.1 * τ t y - rat τ t y.1| ≤ M := abs_le.2 ⟨by linarith, by linarith⟩
  calc c * _ ≤ c * M := mul_le_mul_of_nonneg_left h4 hc0
    _ = κ * (1 - c) := hcM
    _ ≤ κ * wt c τ t y.1 := mul_le_mul_of_nonneg_left (by have := mul_nonneg hc0 r0; unfold wt; linarith) hκ

end Blend

/-! ### A draw from any continuum -/

section Forget
variable {Z : Type u} [mZ : MeasurableSpace Z] (ν : Measure Z) [IsProbabilityMeasure ν] {π : Policy S A O} [∀ t, IsMarkovKernel (π t)] {τ : ∀ t, Z × (Past S A O t × A) → ℝ≥0∞}

lemma ratio_joint (hτ : ∀ t, Measurable (τ t)) : ∀ t, Measurable fun x : Z × Past S A O t => ratio (fun t y => τ t (x.1, y)) t x.2
  | 0 => measurable_const
  | t + 1 => by
    have h1 : Measurable fun x : Z × Past S A O (t + 1) => (x.1, x.2.1) := Measurable.prodMk measurable_fst ((past_meas t).comp measurable_snd)
    exact ((ratio_joint hτ t).comp h1).mul ((hτ t).comp (Measurable.prodMk measurable_fst ((act_meas t).comp measurable_snd)))

/-- How often the learner with the draw lives a past, for once that `π` does. -/
noncomputable def often (τ : ∀ t, Z × (Past S A O t × A) → ℝ≥0∞) (t : ℕ) (p : Past S A O t) : ℝ≥0∞ := ∫⁻ z, ratio (fun t y => τ t (z, y)) t p ∂ν

/-- The same with one act more. -/
noncomputable def often' (τ : ∀ t, Z × (Past S A O t × A) → ℝ≥0∞) (t : ℕ) (y : Past S A O t × A) : ℝ≥0∞ := ∫⁻ z, ratio (fun t y => τ t (z, y)) t y.1 * τ t (z, y) ∂ν

open Classical in
/-- What the past says of the draw, put into the chance of the next act. -/
noncomputable def told (τ : ∀ t, Z × (Past S A O t × A) → ℝ≥0∞) (t : ℕ) (y : Past S A O t × A) : ℝ≥0∞ := if often ν τ t y.1 = 0 ∨ often ν τ t y.1 = ⊤ then 1 else often' ν τ t y / often ν τ t y.1

/-- **A draw that is kept can be left out.** `z` is drawn once by any law `ν` and kept; then `σ z` lives, whose acts have densities `τ` against those of some `π`. There is a policy that never draws `z` and lives by the same law in every world, whatever the law at the start. It remembers its own acts, and they tell as much of `z` as matters. -/
theorem forget (hτ : ∀ t, Measurable (τ t)) (σ : Z → Policy S A O) [∀ z t, IsMarkovKernel (σ z t)] (hσ : ∀ z t p, σ z t p = (π t p).withDensity fun a => τ t (z, (p, a))) :
    ∃ π' : Policy S A O, (∀ t, IsMarkovKernel (π' t)) ∧ ∀ (μ : Measure (Θ × S)) (q : World Θ S A O), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) → ∀ t (f : Θ × Past S A O t → ℝ≥0∞), Measurable f →
      ∫⁻ x, f x ∂life μ q π' t = ∫⁻ z, ∫⁻ x, f x ∂life μ q (σ z) t ∂ν := by
  classical
  have mo : ∀ t, Measurable (often ν τ t) := fun t => (ratio_joint hτ t).lintegral_prod_left'
  have mj : ∀ t, Measurable fun x : Z × (Past S A O t × A) => ratio (fun t y => τ t (x.1, y)) t x.2.1 * τ t x := fun t =>
    ((ratio_joint hτ t).comp (Measurable.prodMk measurable_fst (measurable_fst.comp measurable_snd))).mul (hτ t)
  have mo' : ∀ t, Measurable (often' ν τ t) := fun t => (mj t).lintegral_prod_left'
  have mt : ∀ t, Measurable (told ν τ t) := fun t => by
    have h1 : Measurable fun y : Past S A O t × A => often ν τ t y.1 := (mo t).comp measurable_fst
    exact Measurable.ite ((h1 (measurableSet_singleton 0)).union (h1 (measurableSet_singleton ⊤))) measurable_const ((mo' t).div h1)
  have hu : ∀ t, Measurable (Function.uncurry fun p a => told ν τ t (p, a)) := mt
  set π' : Policy S A O := fun t => (π t).withDensity fun p a => told ν τ t (p, a) with hπ'
  have e : ∀ t p, π' t p = (π t p).withDensity fun a => told ν τ t (p, a) := fun t p => Kernel.withDensity_apply _ (hu t) p
  have t1 : ∀ z t p, ∫⁻ a, τ t (z, (p, a)) ∂π t p = 1 := fun z t p => by
    have h : σ z t p Set.univ = 1 := measure_univ
    rwa [hσ, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at h
  have hM : ∀ t, IsMarkovKernel (π' t) := fun t => ⟨fun p => ⟨by
    rw [e, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
    by_cases h : often ν τ t p = 0 ∨ often ν τ t p = ⊤
    · simp [told, h]
    · have m2 : Measurable fun a => often' ν τ t (p, a) := (mo' t).comp measurable_prodMk_left
      simp only [told, ite_eq_right h, div_eq_mul_inv]
      rw [lintegral_mul_const _ m2]
      have h2 : ∫⁻ a, often' ν τ t (p, a) ∂π t p = often ν τ t p := by
        unfold often' often
        have m3 : Measurable (Function.uncurry fun a z => ratio (fun t y => τ t (z, y)) t p * τ t (z, (p, a))) := (mj t).comp (Measurable.prodMk measurable_snd (Measurable.prodMk measurable_const measurable_fst))
        rw [lintegral_lintegral_swap m3.aemeasurable]
        refine lintegral_congr fun z => ?_
        have m4 : Measurable fun a => τ t (z, (p, a)) := (hτ t).comp (Measurable.prodMk measurable_const measurable_prodMk_left)
        rw [lintegral_const_mul _ m4, t1, mul_one]
      rw [h2, ENNReal.mul_inv_cancel (fun h3 => h (.inl h3)) fun h3 => h (.inr h3)]⟩⟩
  refine ⟨π', hM, fun μ q _ _ t f hf => ?_⟩
  have hz : ∀ z t, Measurable fun y => τ t (z, y) := fun z t => (hτ t).comp measurable_prodMk_left
  -- the sum over the draws of the lives, against those of `π`
  have key : ∀ t {f : Θ × Past S A O t → ℝ≥0∞}, Measurable f → ∫⁻ z, ∫⁻ x, f x ∂life μ q (σ z) t ∂ν = ∫⁻ x, often ν τ t x.2 * f x ∂life μ q π t := fun t f hf => by
    simp only [fun z => tilt (μ := μ) (q := q) (hz z) (hσ z) t hf]
    have := life_prob (μ := μ) (q := q) (π := π) t
    have m3 : Measurable (Function.uncurry fun z (x : Θ × Past S A O t) => ratio (fun t y => τ t (z, y)) t x.2 * f x) := ((ratio_joint hτ t).comp (Measurable.prodMk measurable_fst (measurable_snd.comp measurable_snd))).mul (hf.comp measurable_snd)
    rw [lintegral_lintegral_swap m3.aemeasurable]
    refine lintegral_congr fun x => ?_
    have m4 : Measurable fun z => ratio (fun t y => τ t (z, y)) t x.2 := (ratio_joint hτ t).comp (Measurable.prodMk measurable_id measurable_const)
    rw [lintegral_mul_const _ m4, often]
  have fin : ∀ t, ∀ᵐ x ∂life μ q π t, often ν τ t x.2 < ⊤ := fun t => by
    refine ae_lt_top ((mo t).comp measurable_snd) ?_
    have h := key t (f := fun _ => 1) measurable_const
    simp only [mul_one, lintegral_one] at h
    rw [← h]
    have : ∀ z, IsProbabilityMeasure (life μ q (σ z) t) := fun z => life_prob t
    simp
  have rt : ∀ t, ∀ᵐ x ∂life μ q π t, ratio (told ν τ) t x.2 = often ν τ t x.2 := fun t => by
    induction t with
    | zero => exact Filter.Eventually.of_forall fun x => by simp [ratio, often]
    | succ t ih =>
      have hp : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := Measurable.prodMk measurable_fst ((past_meas t).comp measurable_snd)
      have h1 : (life μ q π (t + 1)).map (fun x => (x.1, x.2.1)) = life μ q π t := by
        refine Measure.ext_of_lintegral _ fun f hf => ?_
        have hfp : Measurable fun x : Θ × Past S A O (t + 1) => f (x.1, x.2.1) := hf.comp hp
        rw [lintegral_map hf hp, lint_succ t hfp]; simp
      have h2 := ae_of_ae_map (μ := life μ q π (t + 1)) hp.aemeasurable (h1.symm ▸ (ih.and (fin t)))
      filter_upwards [h2] with x hx
      obtain ⟨h3, h4⟩ := hx
      change ratio (told ν τ) t x.2.1 * told ν τ t (x.2.1, x.2.2.1) = often' ν τ t (x.2.1, x.2.2.1)
      rw [h3]
      by_cases h5 : often ν τ t x.2.1 = 0
      · rw [h5, zero_mul]
        have h6 := (lintegral_eq_zero_iff ((ratio_joint hτ t).comp (Measurable.prodMk measurable_id measurable_const))).1 h5
        refine (((lintegral_eq_zero_iff ((mj t).comp (Measurable.prodMk measurable_id measurable_const))).2 ?_)).symm
        filter_upwards [h6] with z hz
        simp only [Pi.zero_apply, id_eq, Function.comp_apply] at hz ⊢
        rw [hz, zero_mul]
      · rw [told, ite_eq_right (by simp [h5, h4.ne]), ENNReal.mul_div_cancel h5 h4.ne]
  rw [key t hf, tilt (μ := μ) (q := q) mt e t hf]
  exact lintegral_congr_ae (by filter_upwards [rt t] with x hx; rw [hx])

end Forget
end Review
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Review.blend
#print axioms Bamdp.WholeLife.Review.small_steps_exact
#print axioms Bamdp.WholeLife.Review.forget
