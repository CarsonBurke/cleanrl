import BamdpSharp

/-!
# A bonus of `√(2 log N)` standard deviations is polylogarithmic for a fixed prior

`BamdpRate` and `BamdpSharp` bound the loss by the square root of `N` whatever the prior. Here the bonus is a multiple of the posterior
standard deviation, and the accounting is per behaviour: one that is `d` worse than the best stops being tried once its variance is below
`d² / (32 log N)`, which its own tries bring about after `32 v log N / d²` of them. Averaging `v log N / d` over a fixed Gaussian prior
gives `log² N` (`log_bonus_polylog`). With priors chosen after `N` the same rule loses the square root of `N` up to a
logarithm, as long as the prior's widest pay variance and predicted gaps stay bounded (`log_bonus_worst_case`).
`capped_loss` prices any cap level in the rule of `BamdpSharp`, and `capped_polylog` says which level repairs it.

All bounds are against what full knowledge of the weights would earn, hence against every policy.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian
variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]

section Law
variable {P : Matrix k k ℝ}

/-- A linear pay `c ⬝ᵥ w` of Gaussian weights is Gaussian. -/
lemma lin_law (hP : P.PosDef) (μ c : k → ℝ) :
    (volume.withDensity fun w => ENNReal.ofReal (Belief.normalVec P μ w)).map (fun w => c ⬝ᵥ w) =
      gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal := by
  set ν : Measure (k → ℝ) := volume.withDensity fun w => ENNReal.ofReal (Belief.normalVec P μ w) with hν
  have hn := Belief.normalVec_integral hP μ
  have hm : Measurable (Belief.normalVec P μ) := (normalVec_cont P μ).measurable
  have : IsProbabilityMeasure ν := ⟨by
    rw [hν, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      ← ofReal_integral_eq_lintegral_ofReal hn.1 (Filter.Eventually.of_forall (normalVec_nonneg P μ)), hn.2, ENNReal.ofReal_one]⟩
  have hs := form_nonneg hP c
  have hX : Measurable fun w : k → ℝ => c ⬝ᵥ w := (by fun_prop : Continuous fun w : k → ℝ => c ⬝ᵥ w).measurable
  have conv : ∀ f : (k → ℝ) → ℝ, ∫ w, f w ∂ν = ∫ w, Belief.normalVec P μ w * f w := fun f => by
    rw [hν, integral_withDensity_eq_integral_toReal_smul hm.ennreal_ofReal (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    simp only [ENNReal.toReal_ofReal (normalVec_nonneg P μ _), smul_eq_mul]
  have hmgf : mgf (fun w => c ⬝ᵥ w) ν = mgf id (gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal) := by
    funext t
    rw [mgf_id_gaussianReal, mgf, conv, (tilt_integral hP μ c t).2, Real.coe_toNNReal _ hs]
    congr 1; ring
  have huniv : integrableExpSet (fun w => c ⬝ᵥ w) ν = Set.univ := by
    refine Set.eq_univ_of_forall fun t => ?_
    change Integrable _ ν
    rw [hν, integrable_withDensity_iff_integrable_smul' hm.ennreal_ofReal (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    simpa only [ENNReal.toReal_ofReal (normalVec_nonneg P μ _), smul_eq_mul] using (tilt_integral hP μ c t).1
  have h := Measure.ext_of_complexMGF_eq (μ := ν) (μ' := gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal) hX.aemeasurable
    aemeasurable_id (funext fun z => eqOn_complexMGF_of_mgf hmgf (by simp [huniv]))
  simpa using h

lemma lin_integral (hP : P.PosDef) (μ c : k → ℝ) {g : ℝ → ℝ} (hg : Measurable g) :
    ∫ w, Belief.normalVec P μ w * g (c ⬝ᵥ w) = ∫ u, g u ∂gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal := by
  have hX : Measurable fun w : k → ℝ => c ⬝ᵥ w := (by fun_prop : Continuous fun w : k → ℝ => c ⬝ᵥ w).measurable
  rw [← lin_law hP μ c, integral_map hX.aemeasurable hg.aestronglyMeasurable,
    integral_withDensity_eq_integral_toReal_smul (normalVec_cont P μ).measurable.ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  simp only [ENNReal.toReal_ofReal (normalVec_nonneg P μ _), smul_eq_mul]

/-- A bump on `(0, L]` of area `D` under a Gaussian, plus a tail of height `e`. -/
lemma bump_integral (μ : ℝ) {s : ℝ} (hs : 0 < s) {g F : ℝ → ℝ} {L e D : ℝ} (hL : 0 ≤ L) (he : 0 ≤ e)
    (h0 : ∀ u, 0 ≤ g u) (hneg : ∀ u ≤ 0, g u = 0) (hF : ContinuousOn F (Set.Icc 0 L))
    (hgF : ∀ u ∈ Set.Ioc 0 L, g u ≤ F u)
    (hD : ∫ u in (0 : ℝ)..L, F u ≤ D) (htail : ∀ u, L < u → g u ≤ e) :
    ∫ u, g u ∂gaussianReal μ s.toNNReal ≤ D / (2 * √s) + e := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have hr := Real.sqrt_pos.2 hs
  set p := gaussianPDFReal μ s.toNNReal with hp
  have hp0 : ∀ u, 0 ≤ p u := gaussianPDFReal_nonneg _ _
  have hple : ∀ u, p u ≤ 1 / (2 * √s) := fun u => by
    rw [hp, gaussianPDFReal_def]; simp only [Real.coe_toNNReal s hs.le]
    have h1 : Real.exp (-(u - μ) ^ 2 / (2 * s)) ≤ 1 := Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (u - μ)]) (by positivity))
    have h2 : 2 * √s ≤ √(2 * Real.pi * s) := by
      refine Real.le_sqrt_of_sq_le ?_
      rw [mul_pow, Real.sq_sqrt hs.le]; nlinarith [Real.two_le_pi]
    calc _ ≤ (√(2 * Real.pi * s))⁻¹ * 1 := by gcongr
      _ ≤ _ := by rw [mul_one, one_div]; exact inv_anti₀ (by positivity) h2
  have hpi : Integrable p := integrable_gaussianPDFReal _ _
  have hFi : IntegrableOn F (Set.Ioc 0 L) := (hF.integrableOn_Icc).mono_set Set.Ioc_subset_Icc_self
  have i1 : Integrable fun u => (Set.Ioc (0 : ℝ) L).indicator F u * (1 / (2 * √s)) :=
    ((integrable_indicator_iff measurableSet_Ioc).2 hFi).mul_const _
  have pt : ∀ u, p u * g u ≤ (Set.Ioc (0 : ℝ) L).indicator F u * (1 / (2 * √s)) + p u * e := fun u => by
    by_cases h : u ∈ Set.Ioc (0 : ℝ) L
    · rw [Set.indicator_of_mem h]
      have h1 := hgF u h
      calc p u * g u ≤ 1 / (2 * √s) * F u := mul_le_mul (hple u) h1 (h0 u) (by positivity)
        _ ≤ _ := by linarith [mul_nonneg (hp0 u) he]
    · rw [Set.indicator_of_notMem h, zero_mul, zero_add]
      refine mul_le_mul_of_nonneg_left ?_ (hp0 u)
      rcases le_or_gt u 0 with h1 | h1
      · rw [hneg u h1]; exact he
      · exact htail u (lt_of_not_ge fun h2 => h ⟨h1, h2⟩)
  rw [integral_gaussianReal_eq_integral_smul hV0]
  have i2 : Integrable fun u => (Set.Ioc (0 : ℝ) L).indicator F u * (1 / (2 * √s)) + p u * e := i1.add (hpi.mul_const e)
  refine (integral_mono_of_nonneg (Filter.Eventually.of_forall fun u => mul_nonneg (hp0 u) (h0 u)) i2
    (Filter.Eventually.of_forall pt)).trans ?_
  rw [integral_add i1 (hpi.mul_const e), integral_mul_const, integral_mul_const, integral_gaussianPDFReal_eq_one _ hV0,
    integral_indicator measurableSet_Ioc, ← intervalIntegral.integral_of_le hL, one_mul, mul_one_div]
  gcongr

end Law
section Scalar

/-- Pay still at risk in `n` episodes from a behaviour that is `d` worse than the best and measured to variance `s`: `d` per try, for as many
tries as it takes to bring its variance to `d ^ 2 * v / C`. The second term is for shortfalls too small to matter. -/
noncomputable def owed (C δ v : ℝ) (n : ℕ) (d s : ℝ) : ℝ := d * min (n : ℝ) (max 0 (C / d ^ 2 + 1 - v / s)) + if d ≤ 4 * δ then n * d else 0

variable {C δ v d s s' : ℝ} {n : ℕ}

lemma owed_nonneg (hd : 0 ≤ d) : 0 ≤ owed C δ v n d s := by
  unfold owed
  have : (0 : ℝ) ≤ if d ≤ 4 * δ then (n : ℝ) * d else 0 := by split_ifs <;> positivity
  have h2 : 0 ≤ d * min (n : ℝ) (max 0 (C / d ^ 2 + 1 - v / s)) := mul_nonneg hd (le_min (Nat.cast_nonneg _) (le_max_left _ _))
  linarith

lemma owed_le (hd : 0 ≤ d) : owed C δ v n d s ≤ 2 * n * d := by
  unfold owed
  have h1 : (if d ≤ 4 * δ then (n : ℝ) * d else 0) ≤ n * d := by split_ifs; exacts [le_rfl, by positivity]
  have h2 := mul_le_mul_of_nonneg_left (min_le_left (n : ℝ) (max 0 (C / d ^ 2 + 1 - v / s))) hd
  linarith

lemma owed_mono (hd : 0 ≤ d) (h : v / s ≤ v / s') : owed C δ v n d s' ≤ owed C δ v (n + 1) d s := by
  unfold owed
  refine add_le_add (mul_le_mul_of_nonneg_left (min_le_min (by push_cast; linarith) (max_le_max le_rfl (by linarith))) hd) ?_
  split_ifs
  · push_cast; linarith
  · exact le_rfl

lemma owed_pull (hd : 0 ≤ d) (hs : 0 < s) (hs' : v / s' = v / s + 1) (h : d ≤ 4 * δ ∨ d ^ 2 * v ≤ C * s) :
    d + owed C δ v n d s' ≤ owed C δ v (n + 1) d s := by
  rcases hd.eq_or_lt with rfl | hd'
  · simp [owed]
  have hm : min (n : ℝ) (max 0 (C / d ^ 2 + 1 - v / s')) ≤ min ((n + 1 : ℕ) : ℝ) (max 0 (C / d ^ 2 + 1 - v / s)) :=
    min_le_min (by push_cast; linarith) (max_le_max le_rfl (by linarith))
  unfold owed
  rcases h with h | h
  · simp only [h, ite_true]
    have := mul_le_mul_of_nonneg_left hm hd
    push_cast at this ⊢; linarith
  · have h1 : v / s ≤ C / d ^ 2 := by rw [div_le_div_iff₀ hs (by positivity)]; linarith
    have h2 : min (n : ℝ) (max 0 (C / d ^ 2 + 1 - v / s')) + 1 ≤ min ((n + 1 : ℕ) : ℝ) (max 0 (C / d ^ 2 + 1 - v / s)) := by
      rw [hs', max_eq_right (by linarith), max_eq_right (by linarith)]
      refine le_min ?_ ?_
      · push_cast; linarith [min_le_left (n : ℝ) (C / d ^ 2 + 1 - (v / s + 1))]
      · linarith [min_le_right (n : ℝ) (C / d ^ 2 + 1 - (v / s + 1))]
    have h3 := mul_le_mul_of_nonneg_left h2 hd
    have h4 : (if d ≤ 4 * δ then (n : ℝ) * d else 0) ≤ if d ≤ 4 * δ then ((n + 1 : ℕ) : ℝ) * d else 0 := by
      split_ifs; exacts [by push_cast; linarith, le_rfl]
    linarith

/-- A shortfall is explained by the variance of what was tried, by the slack of the rule, or by an estimate being far off. -/
lemma owed_step {β βb E : ℝ} (hd : 0 ≤ d) (hs0 : 0 ≤ s) (hv : 0 < v) (_hβ : 0 ≤ β) (hβb : β ≤ βb) (hE : 0 ≤ E) (_hδ : 0 ≤ δ)
    (hs' : 0 < s → v / s' = v / s + 1) (hs'' : s = 0 → s' = 0) (h : d ≤ 2 * (β * √s) + 2 * E + δ) :
    d + owed (16 * βb ^ 2 * v) δ v n d s' ≤ owed (16 * βb ^ 2 * v) δ v (n + 1) d s + 8 * E := by
  have mono : v / s ≤ v / s' := by
    rcases hs0.eq_or_lt with h0 | h0
    · rw [hs'' h0.symm, ← h0]
    · rw [hs' h0]; linarith
  by_cases h1 : d ≤ 8 * E
  · linarith [owed_mono (C := 16 * βb ^ 2 * v) (δ := δ) (n := n) hd mono]
  rcases hs0.eq_or_lt with h0 | h0
  · rw [← h0, Real.sqrt_zero] at h
    have h2 : d ≤ 4 * δ := by linarith
    rw [hs'' h0.symm, ← h0]
    unfold owed; simp only [h2, ite_true]
    have := mul_le_mul_of_nonneg_left (min_le_min_right (max 0 (16 * βb ^ 2 * v / d ^ 2 + 1 - v / 0))
      (show (n : ℝ) ≤ ((n + 1 : ℕ) : ℝ) by push_cast; linarith)) hd
    push_cast at this ⊢; linarith
  refine (owed_pull hd h0 (hs' h0) ?_).trans (by linarith)
  by_cases h2 : d ≤ 4 * δ
  · exact Or.inl h2
  refine Or.inr ?_
  have h3 : d ≤ 4 * (β * √s) := by linarith
  have h4 : d ^ 2 ≤ (4 * (βb * √s)) ^ 2 := pow_le_pow_left₀ hd (h3.trans (by gcongr)) 2
  have e : (4 * (βb * √s)) ^ 2 = 16 * βb ^ 2 * s := by rw [mul_pow, mul_pow, Real.sq_sqrt hs0]; ring
  rw [e] at h4
  calc d ^ 2 * v ≤ 16 * βb ^ 2 * s * v := by gcongr
    _ = _ := by ring

/-- What `owed` amounts to at the start, whatever the variance. -/
lemma owed_start (hd : 0 ≤ d) (hC : 0 ≤ C) (hv : 0 ≤ v) (hs : 0 ≤ s) :
    owed C δ v n d s ≤ d * min (n : ℝ) (C / d ^ 2) + d + if d ≤ 4 * δ then n * d else 0 := by
  unfold owed
  have h1 : 0 ≤ v / s := div_nonneg hv hs
  have h2 : 0 ≤ C / d ^ 2 := by positivity
  have h3 : min (n : ℝ) (max 0 (C / d ^ 2 + 1 - v / s)) ≤ min (n : ℝ) (C / d ^ 2) + 1 := by
    rw [← min_add_add_right]
    exact min_le_min (by linarith) (max_le (by linarith) (by linarith))
  have := mul_le_mul_of_nonneg_left h3 hd
  linarith

/-- Total cost of a shortfall drawn from a Gaussian with standard deviation `√s`. -/
lemma risk_integral (μ : ℝ) (hs : 0 < s) (hC : 0 < C) (N : ℕ) :
    ∫ u, max 0 (u * min (N : ℝ) (C / u ^ 2)) ∂gaussianReal μ s.toNNReal ≤ C / √s * (1 + Real.log (1 + N * s / C) / 2) := by
  have hr := Real.sqrt_pos.2 hs
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  let F : ℝ → ℝ := fun u => C * (2 * N * u / C / (1 + N * u ^ 2 / C))
  have hp : ∀ u : ℝ, 0 < 1 + N * u ^ 2 / C := fun u => by positivity
  have hd : ∀ u : ℝ, HasDerivAt (fun u => C * Real.log (1 + N * u ^ 2 / C)) (F u) u := fun u => by
    have h1 : HasDerivAt (fun u : ℝ => 1 + N * u ^ 2 / C) (2 * N * u / C) u := by
      have := (((hasDerivAt_pow 2 u).const_mul (N : ℝ)).div_const C).const_add 1
      convert this using 1; push_cast; ring
    exact (h1.log (hp u).ne').const_mul C
  have hFc : Continuous F := by
    refine continuous_const.mul (Continuous.div ((continuous_const.mul continuous_id).div_const C)
      (continuous_const.add ((continuous_const.mul (continuous_pow 2)).div_const C)) fun u => (hp u).ne')
  have hI : ∫ u in (0 : ℝ)..√s, F u = C * Real.log (1 + N * s / C) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hd u) (hFc.intervalIntegrable _ _), Real.sq_sqrt hs.le]
    simp
  have key : ∀ u : ℝ, 0 < u → max 0 (u * min (N : ℝ) (C / u ^ 2)) ≤ C / u := fun u hu => by
    refine max_le (by positivity) ((mul_le_mul_of_nonneg_left (min_le_right _ _) hu.le).trans_eq ?_)
    field_simp
  refine (bump_integral μ hs (F := F) (L := √s) (e := C / √s) (D := C * Real.log (1 + N * s / C)) hr.le (by positivity)
    (fun u => le_max_left _ _) (fun u hu => ?_) hFc.continuousOn (fun u hu => ?_) hI.le (fun u hu => ?_)).trans_eq (by ring)
  · exact max_eq_left (mul_nonpos_of_nonpos_of_nonneg hu (le_min hN (by positivity)))
  · have hu0 := hu.1
    have hNu : 0 ≤ N * u ^ 2 := by positivity
    refine max_le (by have := hp u; simp only [F]; positivity) ?_
    have e : F u = u * (2 * N * C / (C + N * u ^ 2)) := by
      have : C + N * u ^ 2 ≠ 0 := by positivity
      simp only [F]; field_simp
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ hu0.le
    rw [le_div_iff₀ (by positivity)]
    rcases le_total (N * u ^ 2) C with h | h
    · nlinarith [min_le_left (N : ℝ) (C / u ^ 2)]
    · have h1 := min_le_right (N : ℝ) (C / u ^ 2)
      have h2 : C / u ^ 2 * (C + N * u ^ 2) ≤ 2 * N * C := by
        rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
      exact (mul_le_mul_of_nonneg_right h1 (by positivity)).trans h2
  · exact (key u (hr.trans hu)).trans (div_le_div_of_nonneg_left hC.le hr hu.le)

/-- Cost of shortfalls below `4 δ`. -/
lemma small_integral (μ : ℝ) (hs : 0 < s) (hδ : 0 ≤ δ) (N : ℕ) :
    ∫ u, (if 0 < u ∧ u ≤ 4 * δ then N * u else 0) ∂gaussianReal μ s.toNNReal ≤ 4 * N * δ ^ 2 / √s := by
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have hI : ∫ u in (0 : ℝ)..4 * δ, N * u = 8 * N * δ ^ 2 := by
    rw [intervalIntegral.integral_const_mul, integral_id]; ring
  refine (bump_integral μ hs (F := fun u => N * u) (L := 4 * δ) (e := 0) (D := 8 * N * δ ^ 2) (by positivity) le_rfl (fun u => ?_)
    (fun u hu => ?_) (by fun_prop) (fun u hu => ?_) hI.le (fun u hu => ?_)).trans_eq (by ring)
  · split_ifs with h; exacts [mul_nonneg hN h.1.le, le_rfl]
  · exact ite_eq_right fun h => absurd h.1 (not_lt.2 hu)
  · simp [hu.1, hu.2]
  · exact (ite_eq_right fun h => absurd h.2 (not_le.2 hu)).le

end Scalar
/-! ### One behaviour's variance after a write -/

section Step
variable {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

lemma step_form (hP : P.PosDef) (x : k → ℝ) :
    x ⬝ᵥ Belief.stepP v φ P *ᵥ x = x ⬝ᵥ P *ᵥ x - (φ ⬝ᵥ P *ᵥ x) ^ 2 / Belief.spread v P φ := by
  have e : Belief.stepP v φ P *ᵥ x = P *ᵥ x - (φ ⬝ᵥ P *ᵥ x) • Belief.gain v P φ := by
    ext i
    have h : Belief.stepP v φ P = P - vecMulVec (Belief.gain v P φ) (φ ᵥ* P) := by
      rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
    rw [h, Matrix.sub_mulVec, dotProduct_mulVec]
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct, vecMulVec_apply, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [e, dotProduct_sub, dotProduct_smul, Belief.gain, dotProduct_smul, symm_form hP φ x]
  simp only [smul_eq_mul]; ring

/-- One pull adds one unit of noise precision to the behaviour pulled. -/
lemma step_own (hv : 0 < v) (hP : P.PosDef) (hs : 0 < φ ⬝ᵥ P *ᵥ φ) :
    v / (φ ⬝ᵥ Belief.stepP v φ P *ᵥ φ) = v / (φ ⬝ᵥ P *ᵥ φ) + 1 := by
  rw [step_form hP, Belief.spread]
  set s := φ ⬝ᵥ P *ᵥ φ
  have h : s - s ^ 2 / (v + s) = s * v / (v + s) := by field_simp; ring
  rw [h]; field_simp

lemma form_pos (hP : P.PosDef) {x : k → ℝ} (h : x ≠ 0) : 0 < x ⬝ᵥ P *ᵥ x := by simpa using hP.dotProduct_mulVec_pos h

lemma step_ratio_le (hv : 0 < v) (hP : P.PosDef) (x : k → ℝ) :
    v / (x ⬝ᵥ P *ᵥ x) ≤ v / (x ⬝ᵥ Belief.stepP v φ P *ᵥ x) := by
  by_cases h : x = 0
  · simp [h]
  · exact div_le_div_of_nonneg_left hv.le (form_pos (Belief.stepP_posDef hv hP) h) (step_form_le hv hP x)

end Step

/-! ### Shortfalls and estimation errors in a given world -/

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] [DecidableEq m] [Nonempty k] [Fintype A] [Nonempty A]
  [MeasurableSingletonClass A]
variable (x : A → k → ℝ) (j0 : m)

/-- How much worse than the best behaviour `a` is, in the world whose pay weights are `w`. -/
noncomputable def lag (w : k → ℝ) (a : A) : ℝ := top x w - x a ⬝ᵥ w

lemma lag_nonneg (w : k → ℝ) (a : A) : 0 ≤ lag x w a := sub_nonneg.2 (le_top x w a)

lemma lag_meas (a : A) : Measurable fun w => lag x w a :=
  (top_meas x).sub (by fun_prop : Continuous fun w : k → ℝ => x a ⬝ᵥ w).measurable

/-- By how much pays lie outside `β` standard deviations of their predictions, added over behaviours. -/
noncomputable def off (β : ℝ) (z : Mem S k m) (w : k → ℝ) : ℝ := ∑ a, max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a))

lemma off_nonneg (β : ℝ) (z : Mem S k m) (w : k → ℝ) : 0 ≤ off x j0 β z w := Finset.sum_nonneg fun _ _ => le_max_left _ _

lemma lag_le {β δ : ℝ} (z : Mem S k m) {bon : ℝ → ℝ} (h1 : ∀ s, 0 ≤ s → bon s ≤ β * √s) (h2 : ∀ s, 0 ≤ s → β * √s - δ ≤ bon s) {a : A}
    (ha : ∀ a', paid x j0 z a' + bon (var x z a') ≤ paid x j0 z a + bon (var x z a)) (w : k → ℝ) :
    lag x w a ≤ 2 * (β * √(var x z a)) + 2 * off x j0 β z w + δ := by
  have he : ∀ a', |x a' ⬝ᵥ w - paid x j0 z a'| ≤ β * √(var x z a') + off x j0 β z w := fun a' => by
    have := Finset.single_le_sum (f := fun a => max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a)))
      (fun _ _ => le_max_left _ _) (Finset.mem_univ a')
    have h3 := le_max_right 0 (|x a' ⬝ᵥ w - paid x j0 z a'| - β * √(var x z a'))
    unfold off; linarith
  have h3 : top x w ≤ paid x j0 z a + β * √(var x z a) + δ + off x j0 β z w := by
    refine ciSup_le fun a' => ?_
    have := (abs_le.1 (he a')).2
    linarith [ha a', h1 _ (var_nonneg x z a), h2 _ (var_nonneg x z a')]
  have := (abs_le.1 (he a)).1
  unfold lag; linarith

lemma excess_integral (z : Mem S k m) {β : ℝ} (hβ : 0 < β) (a : A) :
    Integrable (fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a))) ∧
      ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a)) ≤
        2 * √(var x z a) / β * Real.exp (-(β ^ 2 / 2)) := by
  set μ : k → ℝ := fun i => z.2.2 i j0
  have hP := z.2.1.2
  by_cases hx : x a = 0
  · simp [hx, paid, var]
  have hs : 0 < var x z a := form_pos hP hx
  have hr := Real.sqrt_pos.2 hs
  set t : ℝ := β / √(var x z a) with ht
  have ht0 : 0 < t := div_pos hβ hr
  set c : ℝ := Real.exp (-β ^ 2) / t with hc
  let F : (k → ℝ) → ℝ := fun w => c * Real.exp (-(t * paid x j0 z a)) * (Belief.normalVec z.2.1.1 μ w * Real.exp (t * x a ⬝ᵥ w)) +
    c * Real.exp (t * paid x j0 z a) * (Belief.normalVec z.2.1.1 μ w * Real.exp (-t * x a ⬝ᵥ w))
  have i1 := tilt_integral hP μ (x a) t
  have i2 := tilt_integral hP μ (x a) (-t)
  have tb : t * (β * √(var x z a)) = β ^ 2 := by rw [ht]; field_simp
  have tv : t ^ 2 * var x z a = β ^ 2 := by rw [ht, div_pow, Real.sq_sqrt hs.le]; field_simp
  have pt : ∀ w, Belief.normalVec z.2.1.1 μ w * max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a)) ≤ F w := fun w => by
    have hn := normalVec_nonneg z.2.1.1 μ w
    set u := x a ⬝ᵥ w - paid x j0 z a with hu
    have h1 : max 0 (|u| - β * √(var x z a)) ≤ Real.exp (t * |u| - β ^ 2) / t := by
      refine max_le (by positivity) ?_
      rw [le_div_iff₀ ht0]
      have := Real.add_one_le_exp (t * |u| - β ^ 2)
      nlinarith
    have h2 : Real.exp (t * |u| - β ^ 2) ≤ Real.exp (-β ^ 2) * (Real.exp (t * u) + Real.exp (-t * u)) := by
      rw [sub_eq_neg_add, Real.exp_add]
      refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
      have p1 := Real.exp_pos (t * u); have p2 := Real.exp_pos (-t * u)
      rcases abs_cases u with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
      · linarith
      · rw [mul_neg, ← neg_mul]; linarith
    have e1 : Real.exp (t * u) = Real.exp (-(t * paid x j0 z a)) * Real.exp (t * x a ⬝ᵥ w) := by rw [← Real.exp_add, hu]; congr 1; ring
    have e2 : Real.exp (-t * u) = Real.exp (t * paid x j0 z a) * Real.exp (-t * x a ⬝ᵥ w) := by rw [← Real.exp_add, hu]; congr 1; ring
    calc _ ≤ Belief.normalVec z.2.1.1 μ w * (Real.exp (-β ^ 2) * (Real.exp (t * u) + Real.exp (-t * u)) / t) :=
          mul_le_mul_of_nonneg_left (h1.trans (div_le_div_of_nonneg_right h2 ht0.le)) hn
      _ = F w := by simp only [F, hc, e1, e2]; ring
  have iF : Integrable F := (i1.1.const_mul _).add (i2.1.const_mul _)
  have hm : Continuous fun w => Belief.normalVec z.2.1.1 μ w * max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a)) :=
    (normalVec_cont _ _).mul (by fun_prop)
  have h0 : ∀ w, 0 ≤ Belief.normalVec z.2.1.1 μ w * max 0 (|x a ⬝ᵥ w - paid x j0 z a| - β * √(var x z a)) :=
    fun w => mul_nonneg (normalVec_nonneg _ _ _) (le_max_left _ _)
  have i0 := iF.mono' hm.aestronglyMeasurable (Filter.Eventually.of_forall fun w => by rw [Real.norm_of_nonneg (h0 w)]; exact pt w)
  refine ⟨i0, (integral_mono i0 iF pt).trans_eq ?_⟩
  simp only [F]
  rw [integral_add (i1.1.const_mul _) (i2.1.const_mul _), integral_const_mul, integral_const_mul, i1.2, i2.2]
  have e1 : x a ⬝ᵥ μ = paid x j0 z a := rfl
  have e2 : x a ⬝ᵥ z.2.1.1 *ᵥ x a = var x z a := rfl
  rw [e1, e2, neg_sq]
  have k1 : Real.exp (-(t * paid x j0 z a)) * Real.exp (t * paid x j0 z a + t ^ 2 / 2 * var x z a) = Real.exp (β ^ 2 / 2) := by
    rw [← Real.exp_add]; congr 1; linear_combination tv / 2
  have k2 : Real.exp (t * paid x j0 z a) * Real.exp (-t * paid x j0 z a + t ^ 2 / 2 * var x z a) = Real.exp (β ^ 2 / 2) := by
    rw [← Real.exp_add]; congr 1; linear_combination tv / 2
  have k3 : Real.exp (-β ^ 2) * Real.exp (β ^ 2 / 2) = Real.exp (-(β ^ 2 / 2)) := by rw [← Real.exp_add]; congr 1; ring
  rw [mul_assoc, k1, mul_assoc, k2, ← k3, hc, ht]
  field_simp; ring

lemma off_integral (z : Mem S k m) {β b : ℝ} (hβ : 0 < β) (hb : ∀ a, var x z a ≤ b) :
    Integrable (fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * off x j0 β z w) ∧
      ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * off x j0 β z w ≤
        Fintype.card A * (2 * √b / β * Real.exp (-(β ^ 2 / 2))) := by
  have h := excess_integral x j0 z hβ
  simp only [off, Finset.mul_sum]
  refine ⟨integrable_finsetSum _ fun a _ => (h a).1, ?_⟩
  rw [integral_finsetSum _ fun a _ => (h a).1]
  calc _ ≤ ∑ _a : A, 2 * √b / β * Real.exp (-(β ^ 2 / 2)) := Finset.sum_le_sum fun a _ => (h a).2.trans (by
        have := Real.sqrt_le_sqrt (hb a); gcongr)
    _ = _ := by simp

/-! ### The accounting -/

/-- Everything still at risk, in the world whose pay weights are `w`, when behaviour `a` is known to variance `σ a`. -/
noncomputable def debt (C δ v : ℝ) (n : ℕ) (σ : A → ℝ) (w : k → ℝ) : ℝ := ∑ a, owed C δ v n (lag x w a) (σ a)

variable {x} in
lemma owed_meas (C δ v : ℝ) (n : ℕ) (s : ℝ) : Measurable fun d => owed C δ v n d s := by
  unfold owed
  exact (measurable_id.mul (measurable_const.min (measurable_const.max (((measurable_const.div (measurable_id.pow_const 2)).add_const _).sub_const _)))).add
    (Measurable.ite (measurableSet_Iic (a := 4 * δ)) (measurable_id.const_mul _) measurable_const)

lemma debt_meas (C δ v : ℝ) (n : ℕ) (σ : A → ℝ) : Measurable (debt x C δ v n σ) :=
  Finset.measurable_sum _ fun a _ => (owed_meas C δ v n (σ a)).comp (lag_meas x a)

lemma debt_nonneg (C δ v : ℝ) (n : ℕ) (σ : A → ℝ) (w : k → ℝ) : 0 ≤ debt x C δ v n σ w :=
  Finset.sum_nonneg fun a _ => owed_nonneg (lag_nonneg x w a)

lemma lag_integrable {P : Matrix k k ℝ} (hP : P.PosDef) (μ : k → ℝ) (a : A) : Integrable fun w => Belief.normalVec P μ w * lag x w a :=
  ((top_integrable x hP μ).sub (lin_integrable' hP μ (x a))).congr (Filter.Eventually.of_forall fun _ => (mul_sub _ _ _).symm)

lemma debt_integrable {P : Matrix k k ℝ} (hP : P.PosDef) (μ : k → ℝ) (C δ v : ℝ) (n : ℕ) (σ : A → ℝ) :
    Integrable fun w => Belief.normalVec P μ w * debt x C δ v n σ w := by
  refine ((integrable_finsetSum Finset.univ fun a _ => (lag_integrable x hP μ a).const_mul (2 * (n : ℝ)))).mono'
    ((normalVec_cont P μ).measurable.mul (debt_meas x C δ v n σ)).aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
  have hn := normalVec_nonneg P μ w
  rw [Real.norm_of_nonneg (mul_nonneg hn (debt_nonneg x C δ v n σ w))]
  simp only [debt, Finset.mul_sum]
  exact Finset.sum_le_sum fun a _ => (mul_le_mul_of_nonneg_left (owed_le (lag_nonneg x w a)) hn).trans_eq (by ring)

/-- Debt averaged over the belief. -/
noncomputable def owes (C δ v : ℝ) (n : ℕ) (z : Mem S k m) : ℝ :=
  ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * debt x C δ v n (var x z) w

section Life

variable {x j0} {G : Setup S A k m} {B : ℝ} {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P]

/-- **The accounting for a bonus of about `β` standard deviations**, `β` allowed to depend on the steps left. -/
theorem sd_plan (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p) {N : ℕ} {β : ℕ → ℝ} {bon : ℕ → ℝ → ℝ} {βb δ b : ℝ} (hδ : 0 ≤ δ)
    (hβ0 : ∀ n < N, 0 < β (n + 1)) (hβb : ∀ n < N, β (n + 1) ≤ βb) (h1 : ∀ n < N, ∀ s, 0 ≤ s → bon (n + 1) s ≤ β (n + 1) * √s)
    (h2 : ∀ n < N, ∀ s, 0 ≤ s → β (n + 1) * √s - δ ≤ bon (n + 1) s)
    (hi : ∀ n z a, paid x j0 z a + bon (n + 1) (var x z a) ≤
      paid x j0 z (F.act (n + 1) p z) + bon (n + 1) (var x z (F.act (n + 1) p z))) :
    ∀ n ≤ N, ∀ z : Mem S k m, (∀ a, var x z a ≤ b) → n * best x j0 z - (owes x j0 (16 * βb ^ 2 * G.v) δ G.v n z
      + ∑ i ∈ Finset.range n, 8 * (Fintype.card A * (2 * √b / β (i + 1) * Real.exp (-(β (i + 1) ^ 2 / 2))))) ≤
        (model G).memory.planV (fun y => y j0) 1 F n z p := by
  have hv := G.v_pos
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  set C := 16 * βb ^ 2 * G.v with hC
  intro n
  induction n with
  | zero =>
    intro _ z _
    have : 0 ≤ owes x j0 C δ G.v 0 z := integral_nonneg fun w => mul_nonneg (normalVec_nonneg _ _ _)
      (Finset.sum_nonneg fun a _ => owed_nonneg (lag_nonneg x w a))
    simp only [Env.planV, Nat.cast_zero, zero_mul, Finset.range_zero, Finset.sum_empty]; linarith
  | succ n ih =>
    intro hn z hz
    set a := F.act (n + 1) p z with ha
    have hP := z.2.1.2
    set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
    set K : ℝ := ∑ i ∈ Finset.range n, 8 * (Fintype.card A * (2 * √b / β (i + 1) * Real.exp (-(β (i + 1) ^ 2 / 2)))) with hK
    set σ : A → ℝ := fun a' => x a' ⬝ᵥ Belief.stepP G.v (x a) z.2.1.1 *ᵥ x a' with hσ
    have eσ : ∀ y, var x ((model G).upd z a y) = σ := fun y => by
      funext a'; change x a' ⬝ᵥ Belief.stepP G.v (G.φ z.1 a) z.2.1.1 *ᵥ x a' = _; rw [hx]
    have mV : Measurable fun z => (model G).memory.planV (fun y => y j0) 1 F n z p :=
      (Env.measurable_planV hr n).comp (measurable_id.prodMk measurable_const)
    have bV : ∀ z, |(model G).memory.planV (fun y => y j0) 1 F n z p| ≤ _ := fun z =>
      abs_le_of_env (hw.nonneg n z) (Env.planV_le_envelope (hw.envelope hr) n z p)
    have e : (model G).memory.planV (fun y => y j0) 1 F (n + 1) z p =
        (model G).look (fun y => y j0) 1 (fun z => (model G).memory.planV (fun y => y j0) 1 F n z p) z a := by
      rw [← DensityModel.look_eq]; simp only [Env.planV, hp, ← ha]
    have hm := mean_step (j0 := j0) hx z a n K
    have hd := belief_marginal hP z.2.2 j0 (debt_integrable x hP μ C δ G.v n σ)
    have ht := tower (model G) z a (f := fun W => debt x C δ G.v n σ (W j0))
      ((debt_meas x C δ G.v n σ).comp (measurable_pi_apply j0)) hd.1 fun W => (Belief.lik_integral G.v_pos W).1
    have eo : ∀ y, owes x j0 C δ G.v n ((model G).upd z a y) =
        ∫ W, (model G).belief ((model G).upd z a y) W * debt x C δ G.v n σ (W j0) := fun y => by
      rw [owes, eσ]
      exact (belief_marginal ((model G).upd z a y).2.1.2 _ j0 (debt_integrable x ((model G).upd z a y).2.1.2 _ C δ G.v n σ)).2.symm
    have ht2 : ∫ y, (∫ W, (model G).belief ((model G).upd z a y) W * debt x C δ G.v n σ (W j0)) * (model G).pred z a y =
      ∫ w, Belief.normalVec z.2.1.1 μ w * debt x C δ G.v n σ w := ht.2.trans hd.2
    have ho := off_integral x j0 z (hβ0 n hn) hz
    -- one episode's shortfall is covered
    have key : best x j0 z - paid x j0 z a + ∫ w, Belief.normalVec z.2.1.1 μ w * debt x C δ G.v n σ w ≤
        owes x j0 C δ G.v (n + 1) z + 8 * (Fintype.card A * (2 * √b / β (n + 1) * Real.exp (-(β (n + 1) ^ 2 / 2)))) := by
      have il := lag_integrable x hP μ a
      have id := debt_integrable x hP μ C δ G.v n σ
      have id' := debt_integrable x hP μ C δ G.v (n + 1) (var x z)
      have e1 : best x j0 z - paid x j0 z a = ∫ w, Belief.normalVec z.2.1.1 μ w * lag x w a := by
        simp only [lag, mul_sub]
        rw [integral_sub (top_integrable x hP μ) (lin_integrable' hP μ (x a)), lin_mean hP, best_eq]; rfl
      rw [e1, ← integral_add il id]
      refine (integral_mono (il.add id) (id'.add (ho.1.const_mul 8)) fun w => ?_).trans ?_
      · simp only [Pi.add_apply]
        rw [← mul_add, mul_left_comm, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (normalVec_nonneg _ _ _)
        have hlag := lag_le x j0 z (h1 n hn) (h2 n hn) (hi n z) w
        rw [← ha] at hlag
        have s1 := owed_step (n := n) (s' := σ a) (lag_nonneg x w a) (var_nonneg x z a) hv (hβ0 n hn).le (hβb n hn)
          (off_nonneg x j0 (β (n + 1)) z w) hδ (fun h => step_own hv hP h)
          (fun h => le_antisymm ((step_form_le hv hP (x a)).trans_eq h) (form_nonneg (Belief.stepP_posDef hv hP) _)) hlag
        simp only [debt]
        classical
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), ← Finset.add_sum_erase _ _ (Finset.mem_univ a)]
        have s2 : ∑ a' ∈ Finset.univ.erase a, owed C δ G.v n (lag x w a') (σ a') ≤
            ∑ a' ∈ Finset.univ.erase a, owed C δ G.v (n + 1) (lag x w a') (var x z a') :=
          Finset.sum_le_sum fun a' _ => owed_mono (lag_nonneg x w a') (step_ratio_le hv hP (x a'))
        linarith
      · rw [integral_add' id' (ho.1.const_mul 8), integral_const_mul]
        have := ho.2
        unfold owes; linarith
    rw [e, Finset.sum_range_succ, ← hK]
    have i0 : Integrable fun y => (y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y
        - (∫ W, (model G).belief ((model G).upd z a y) W * debt x C δ G.v n σ (W j0)) * (model G).pred z a y := hm.1.sub ht.1
    calc ((n + 1 : ℕ) : ℝ) * best x j0 z - _ ≤ (paid x j0 z a + (n * best x j0 z - K))
          - ∫ w, Belief.normalVec z.2.1.1 μ w * debt x C δ G.v n σ w := by push_cast; linarith
      _ = _ := by rw [← hm.2, ← ht2, ← integral_sub hm.1 ht.1]
      _ ≤ _ := by
          refine integral_mono i0 (look_integrable hw mV bV z a) fun y => ?_
          dsimp only
          rw [← sub_mul]
          refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
          have h3 := ih (Nat.le_of_succ_le hn) ((model G).upd z a y) fun a' => by
            rw [eσ]; exact (step_form_le hv hP (x a')).trans (hz a')
          rw [eo] at h3
          simp only [NNReal.coe_one, one_mul]
          linarith

/-! ### What the prior says about the debt -/

/-- Price of telling two behaviours apart whose difference in pay has prior variance `s`. Grows like `log N`. -/
noncomputable def toll (C : ℝ) (N : ℕ) (s : ℝ) : ℝ := C / √s * (1 + Real.log (1 + N * s / C) / 2)

lemma toll_nonneg {C s : ℝ} {N : ℕ} (hC : 0 < C) (hs : 0 ≤ s) : 0 ≤ toll C N s :=
  mul_nonneg (by positivity) (add_nonneg zero_le_one (div_nonneg (Real.log_nonneg (le_add_of_nonneg_right (by positivity))) zero_le_two))

/-- Prior variance of the difference in pay between two behaviours. -/
def apart (x : A → k → ℝ) (z : Mem S k m) (a a' : A) : ℝ := (x a' - x a) ⬝ᵥ z.2.1.1 *ᵥ (x a' - x a)

lemma apart_nonneg (z : Mem S k m) (a a' : A) : 0 ≤ apart x z a a' := form_nonneg z.2.1.2 _

lemma mean_lag (z : Mem S k m) (a : A) :
    ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * lag x w a = best x j0 z - paid x j0 z a := by
  simp only [lag, mul_sub]
  rw [integral_sub (top_integrable x z.2.1.2 _) (lin_integrable' z.2.1.2 _ (x a)), lin_mean z.2.1.2, best_eq]; rfl

lemma pair_integrable (z : Mem S k m) (c : k → ℝ) {g : ℝ → ℝ} (hg : Measurable g) {M : ℝ} (h : ∀ u, |g u| ≤ M * |u|) :
    Integrable fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * g (c ⬝ᵥ w) := by
  refine ((lin_integrable z.2.1.2 (fun i => z.2.2 i j0) c).const_mul M).mono'
    ((normalVec_cont _ _).measurable.mul (hg.comp (by fun_prop : Continuous fun w : k → ℝ => c ⬝ᵥ w).measurable)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun w => ?_)
  have hn := normalVec_nonneg z.2.1.1 (fun i => z.2.2 i j0) w
  rw [norm_mul, Real.norm_of_nonneg hn, Real.norm_eq_abs]
  exact (mul_le_mul_of_nonneg_left (h _) hn).trans_eq (by ring)

/-- **The debt at the start**, from the prior alone. Behaviours with equal features contribute nothing. -/
theorem owes_le (z : Mem S k m) {C δ v : ℝ} (hC : 0 < C) (hδ : 0 ≤ δ) (hv : 0 < v) (N : ℕ) :
    owes x j0 C δ v N z ≤ ∑ a, (best x j0 z - paid x j0 z a + ∑ a', (toll C N (apart x z a a') + 4 * N * δ ^ 2 / √(apart x z a a'))) := by
  have hP := z.2.1.2
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
  let g1 : ℝ → ℝ := fun u => max 0 (u * min (N : ℝ) (C / u ^ 2))
  let g2 : ℝ → ℝ := fun u => if 0 < u ∧ u ≤ 4 * δ then N * u else 0
  have m0 : Measurable fun u : ℝ => C / u ^ 2 := measurable_const.div (measurable_id.pow_const 2)
  have m0' : Measurable fun u : ℝ => min (N : ℝ) (C / u ^ 2) := measurable_const.min m0
  have m0'' : Measurable fun u : ℝ => u * min (N : ℝ) (C / u ^ 2) := measurable_id.mul m0'
  have m1 : Measurable g1 := measurable_const.max m0''
  have m2 : Measurable g2 := Measurable.ite (measurableSet_Ioc (a := (0 : ℝ)) (b := 4 * δ)) (measurable_id.const_mul _) measurable_const
  have n1 : ∀ u, 0 ≤ g1 u := fun u => le_max_left _ _
  have n2 : ∀ u, 0 ≤ g2 u := fun u => by simp only [g2]; split_ifs with h; exacts [mul_nonneg hN h.1.le, le_rfl]
  have b1 : ∀ u, |g1 u| ≤ N * |u| := fun u => by
    rw [abs_of_nonneg (n1 u)]
    refine max_le (by positivity) ?_
    have h0 : 0 ≤ min (N : ℝ) (C / u ^ 2) := le_min hN (by positivity)
    calc u * min (N : ℝ) (C / u ^ 2) ≤ |u| * min (N : ℝ) (C / u ^ 2) := mul_le_mul_of_nonneg_right (le_abs_self u) h0
      _ ≤ |u| * N := mul_le_mul_of_nonneg_left (min_le_left _ _) (abs_nonneg u)
      _ = _ := mul_comm _ _
  have b2 : ∀ u, |g2 u| ≤ N * |u| := fun u => by
    rw [abs_of_nonneg (n2 u)]; simp only [g2]
    split_ifs
    · exact mul_le_mul_of_nonneg_left (le_abs_self u) hN
    · positivity
  let T : (k → ℝ) → A → ℝ := fun w a => lag x w a + ∑ a', (g1 ((x a' - x a) ⬝ᵥ w) + g2 ((x a' - x a) ⬝ᵥ w))
  have pt : ∀ w a, owed C δ v N (lag x w a) (var x z a) ≤ T w a := fun w a => by
    refine (owed_start (lag_nonneg x w a) hC.le hv.le (var_nonneg x z a)).trans ?_
    obtain ⟨a', ha'⟩ := exists_eq_ciSup_of_finite (f := fun a => x a ⬝ᵥ w)
    have e : lag x w a = (x a' - x a) ⬝ᵥ w := by rw [sub_dotProduct, lag, top, ← ha']
    have h := Finset.single_le_sum (f := fun a' => g1 ((x a' - x a) ⬝ᵥ w) + g2 ((x a' - x a) ⬝ᵥ w))
      (fun a' _ => add_nonneg (n1 _) (n2 _)) (Finset.mem_univ a')
    rw [← e] at h
    have h1 : lag x w a * min (N : ℝ) (C / lag x w a ^ 2) ≤ g1 (lag x w a) := le_max_right _ _
    have h2 : (if lag x w a ≤ 4 * δ then N * lag x w a else 0) ≤ g2 (lag x w a) := by
      rcases (lag_nonneg x w a).eq_or_lt with h0 | h0
      · rw [← h0]; simp [g2]
      · simp only [g2, h0, true_and]; exact le_rfl
    simp only [T]; linarith
  have ig1 : ∀ a a', Integrable fun w => Belief.normalVec z.2.1.1 μ w * g1 ((x a' - x a) ⬝ᵥ w) := fun a a' => pair_integrable (j0 := j0) z (x a' - x a) m1 b1
  have ig2 : ∀ a a', Integrable fun w => Belief.normalVec z.2.1.1 μ w * g2 ((x a' - x a) ⬝ᵥ w) := fun a a' => pair_integrable (j0 := j0) z (x a' - x a) m2 b2
  have il := fun a => lag_integrable x hP μ a
  have iS : ∀ a, Integrable fun w => ∑ a', (Belief.normalVec z.2.1.1 μ w * g1 ((x a' - x a) ⬝ᵥ w) + Belief.normalVec z.2.1.1 μ w * g2 ((x a' - x a) ⬝ᵥ w)) :=
    fun a => integrable_finsetSum _ fun a' _ => (ig1 a a').add (ig2 a a')
  have iT : ∀ a, Integrable fun w => Belief.normalVec z.2.1.1 μ w * lag x w a +
      ∑ a', (Belief.normalVec z.2.1.1 μ w * g1 ((x a' - x a) ⬝ᵥ w) + Belief.normalVec z.2.1.1 μ w * g2 ((x a' - x a) ⬝ᵥ w)) := fun a => (il a).add (iS a)
  have pair : ∀ a a', (∫ w, Belief.normalVec z.2.1.1 μ w * g1 ((x a' - x a) ⬝ᵥ w)) + ∫ w, Belief.normalVec z.2.1.1 μ w * g2 ((x a' - x a) ⬝ᵥ w) ≤
      toll C N (apart x z a a') + 4 * N * δ ^ 2 / √(apart x z a a') := fun a a' => by
    by_cases h : x a' - x a = 0
    · simp [h, apart, toll, g1, g2]
    · have hs := form_pos hP h
      rw [lin_integral hP μ _ m1, lin_integral hP μ _ m2]
      exact add_le_add (risk_integral _ hs hC N) (small_integral _ hs hδ N)
  calc owes x j0 C δ v N z ≤ ∫ w, ∑ a, (Belief.normalVec z.2.1.1 μ w * lag x w a +
        ∑ a', (Belief.normalVec z.2.1.1 μ w * g1 ((x a' - x a) ⬝ᵥ w) + Belief.normalVec z.2.1.1 μ w * g2 ((x a' - x a) ⬝ᵥ w))) := by
        refine integral_mono (debt_integrable x hP μ C δ v N _) (integrable_finsetSum _ fun a _ => iT a) fun w => ?_
        dsimp only [debt]
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun a _ => (mul_le_mul_of_nonneg_left (pt w a) (normalVec_nonneg _ _ _)).trans_eq ?_
        simp only [T, mul_add, Finset.mul_sum]; rfl
    _ = ∑ a, (best x j0 z - paid x j0 z a + ∑ a', ((∫ w, Belief.normalVec z.2.1.1 μ w * g1 ((x a' - x a) ⬝ᵥ w)) +
        ∫ w, Belief.normalVec z.2.1.1 μ w * g2 ((x a' - x a) ⬝ᵥ w))) := by
        rw [integral_finsetSum _ fun a _ => iT a]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_add (il a) (iS a), mean_lag]
        congr 1
        refine (integral_finsetSum _ fun a' _ => (ig1 a a').add (ig2 a a')).trans ?_
        exact Finset.sum_congr rfl fun a' _ => integral_add (ig1 a a') (ig2 a a')
    _ ≤ _ := Finset.sum_le_sum fun a _ => add_le_add_right (Finset.sum_le_sum fun a' _ => pair a a') _

/-- The debt at the start for the least favourable prior: the square root of `N`. -/
theorem owes_le_sqrt (z : Mem S k m) {C δ v : ℝ} (hC : 0 < C) (hδ : 0 ≤ δ) (hv : 0 < v) (N : ℕ) :
    owes x j0 C δ v N z ≤ ∑ a, (best x j0 z - paid x j0 z a) + Fintype.card A * (√(N * C) + 4 * N * δ) := by
  have hP := z.2.1.2
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
  have pt : ∀ w a, owed C δ v N (lag x w a) (var x z a) ≤ lag x w a + (√(N * C) + 4 * N * δ) := fun w a => by
    refine (owed_start (lag_nonneg x w a) hC.le hv.le (var_nonneg x z a)).trans ?_
    set d := lag x w a with hd
    have h0 : 0 ≤ d := lag_nonneg x w a
    have h1 : d * min (N : ℝ) (C / d ^ 2) ≤ √(N * C) := by
      refine Real.le_sqrt_of_sq_le ?_
      rcases h0.eq_or_lt with h | h
      · rw [← h]; simp; positivity
      have hm : 0 ≤ min (N : ℝ) (C / d ^ 2) := le_min hN (by positivity)
      calc (d * min (N : ℝ) (C / d ^ 2)) ^ 2 = d ^ 2 * (min (N : ℝ) (C / d ^ 2) * min (N : ℝ) (C / d ^ 2)) := by ring
        _ ≤ d ^ 2 * (N * (C / d ^ 2)) := by gcongr; exacts [min_le_left _ _, min_le_right _ _]
        _ = N * C := by field_simp
    have h2 : (if d ≤ 4 * δ then N * d else 0) ≤ 4 * N * δ := by
      split_ifs with h
      · nlinarith
      · positivity
    linarith
  have il := fun a => lag_integrable x hP μ a
  have hn := Belief.normalVec_integral hP μ
  have iT : ∀ a, Integrable fun w => Belief.normalVec z.2.1.1 μ w * lag x w a + Belief.normalVec z.2.1.1 μ w * (√(N * C) + 4 * N * δ) :=
    fun a => (il a).add (hn.1.mul_const _)
  calc owes x j0 C δ v N z ≤ ∫ w, ∑ a, (Belief.normalVec z.2.1.1 μ w * lag x w a + Belief.normalVec z.2.1.1 μ w * (√(N * C) + 4 * N * δ)) := by
        refine integral_mono (debt_integrable x hP μ C δ v N _) (integrable_finsetSum _ fun a _ => iT a) fun w => ?_
        dsimp only [debt]
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun a _ => (mul_le_mul_of_nonneg_left (pt w a) (normalVec_nonneg _ _ _)).trans_eq (mul_add _ _ _)
    _ = ∑ a, (best x j0 z - paid x j0 z a + (√(N * C) + 4 * N * δ)) := by
        rw [integral_finsetSum _ fun a _ => iT a]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_add (il a) (hn.1.mul_const _), mean_lag, integral_mul_const, hn.2, one_mul]
    _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-! ### Loss against every policy -/

/-- A plan worth `N` times the best behaviour's pay less `X` loses at most `X` to any policy, and so does an agent that replans over a
family containing it. -/
theorem loss_of_plan [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g)
    {z0 : Mem S k m} {N : ℕ} {X : ℝ} (h : N * best x j0 z0 - X ≤ (model G).memory.planV (fun y => y j0) 1 F N z0 p)
    (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤ X := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have h1 := (bayes_optimal G hB hB0 zero_le_one hr coord_growth one_pos z0 N).1.2 ⟨π, rfl⟩
  have h2 := V_le_best (j0 := j0) hx hB hB0 N z0
  have h4 := Env.planV_le_ret_replan (N := N) (x0 := z0) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hg p
  rw [← DensityModel.bayesReturn_eq one_pos hr hw] at h4
  have h5 := h.trans h4
  change _ ≤ (model G).bayesReturn (fun y => y j0) 1 z0 N
    ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) at h5
  linarith

/-- Bonus with `n` steps left for a prediction of variance `s`: `√(2 log (n + 1))` standard deviations. -/
noncomputable def logBonus (n : ℕ) (s : ℝ) : ℝ := √(2 * Real.log (n + 1)) * √s

lemma log_two_ge : (1 : ℝ) ≤ 2 * Real.log 2 := by
  have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ))
  norm_num at this ⊢; linarith

lemma sum_inv_le_log (N : ℕ) : ∑ i ∈ Finset.range N, 1 / ((i : ℝ) + 2) ≤ Real.log (N + 1) := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ]
    have h1 : (0 : ℝ) < n + 1 := by positivity
    have h := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < (n + 2) / (n + 1) by positivity)
    rw [Real.log_div (by positivity) h1.ne'] at h
    have e : 1 - (((n : ℝ) + 2) / (n + 1))⁻¹ = 1 / (n + 2) := by field_simp; ring
    rw [e] at h
    push_cast
    rw [show (n : ℝ) + 1 + 1 = n + 2 by ring]; linarith

/-- Value of the plan that always maximises predicted pay plus `logBonus`. -/
theorem log_bonus_plan (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (F : Plans P (Mem S k m) A) (p : P)
    (hp : ∀ n z, F.next n p z = p) (hi : ∀ n z a, paid x j0 z a + logBonus (n + 1) (var x z a) ≤
      paid x j0 z (F.act (n + 1) p z) + logBonus (n + 1) (var x z (F.act (n + 1) p z)))
    {b : ℝ} (z0 : Mem S k m) (h0 : ∀ a, var x z0 a ≤ b) (N : ℕ) :
    N * best x j0 z0 - (owes x j0 (32 * Real.log (N + 1) * G.v) 0 G.v N z0 + 16 * Fintype.card A * √b * Real.log (N + 1)) ≤
      (model G).memory.planV (fun y => y j0) 1 F N z0 p := by
  have hl : ∀ n : ℕ, 1 ≤ 2 * Real.log (((n + 1 : ℕ) : ℝ) + 1) := fun n => log_two_ge.trans (by
    have : Real.log 2 ≤ Real.log (((n + 1 : ℕ) : ℝ) + 1) := Real.log_le_log two_pos (by push_cast; linarith [Nat.cast_nonneg (α := ℝ) n])
    linarith)
  have hβ1 : ∀ n : ℕ, 1 ≤ √(2 * Real.log (((n + 1 : ℕ) : ℝ) + 1)) := fun n => Real.one_le_sqrt.2 (hl n)
  have h := sd_plan (N := N) (β := fun n => √(2 * Real.log (n + 1))) (bon := logBonus) (βb := √(2 * Real.log (N + 1))) (δ := 0) hx hB hB0 F p hp
    le_rfl (fun n _ => one_pos.trans_le (hβ1 n)) (fun n hn => ?_) (fun n _ s _ => le_rfl) (fun n _ s _ => (sub_zero _).le) hi N le_rfl z0 h0
  · have hL : 0 ≤ Real.log ((N : ℝ) + 1) := Real.log_nonneg (by linarith [Nat.cast_nonneg (α := ℝ) N])
    rw [Real.sq_sqrt (by positivity), show 16 * (2 * Real.log ((N : ℝ) + 1)) * G.v = 32 * Real.log (N + 1) * G.v by ring] at h
    refine le_trans (sub_le_sub_left (add_le_add_right ?_ _) _) h
    calc _ ≤ ∑ i ∈ Finset.range N, 16 * Fintype.card A * √b * (1 / ((i : ℝ) + 2)) := Finset.sum_le_sum fun i _ => ?_
      _ ≤ _ := by rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (sum_inv_le_log N) (by positivity)
    have h1 : (0 : ℝ) < ((i + 1 : ℕ) : ℝ) + 1 := by positivity
    have e : Real.exp (-(√(2 * Real.log (((i + 1 : ℕ) : ℝ) + 1)) ^ 2 / 2)) = 1 / ((i : ℝ) + 2) := by
      rw [Real.sq_sqrt (by linarith [hl i]), show -(2 * Real.log (((i + 1 : ℕ) : ℝ) + 1) / 2) = -Real.log (((i + 1 : ℕ) : ℝ) + 1) by ring,
        Real.exp_neg, Real.exp_log h1, one_div]
      push_cast; congr 1; ring
    rw [e]
    have : 2 * √b / √(2 * Real.log (((i + 1 : ℕ) : ℝ) + 1)) ≤ 2 * √b := div_le_self (by positivity) (hβ1 i)
    calc 8 * (Fintype.card A * (2 * √b / √(2 * Real.log (((i + 1 : ℕ) : ℝ) + 1)) * (1 / ((i : ℝ) + 2))))
        ≤ 8 * (Fintype.card A * (2 * √b * (1 / ((i : ℝ) + 2)))) := by gcongr
      _ = _ := by ring
  · refine Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) ?_) zero_le_two)
    have : ((n + 1 : ℕ) : ℝ) ≤ N := by exact_mod_cast hn
    linarith

/-- **Main theorem.** World: outcomes linear in the known features of finitely many behaviours, Gaussian noise of variance `v`, Gaussian
prior, all exact. Agent: in every episode maximise predicted pay plus `√(2 log (episodes left + 1))` times the standard deviation read
from the coverage matrix, or replan over any finite family of plans containing that one. Competitor: any policy, the Bayes optimum
included. For a given prior the loss over `N` episodes is of order `log N ^ 2`: `toll C N s = C / √s * (1 + log (1 + N s / C) / 2)`. -/
theorem log_bonus_loss [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z a, paid x j0 z a + logBonus (n + 1) (var x z a) ≤
      paid x j0 z (F.act (n + 1) p z) + logBonus (n + 1) (var x z (F.act (n + 1) p z)))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) {b : ℝ} {z0 : Mem S k m}
    (h0 : ∀ a, var x z0 a ≤ b) {N : ℕ} (hN : 1 ≤ N) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      ∑ a, ∑ a', toll (32 * Real.log (N + 1) * G.v) N (apart x z0 a a')
        + ∑ a, (best x j0 z0 - paid x j0 z0 a) + 16 * Fintype.card A * √b * Real.log (N + 1) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hL : 0 < Real.log ((N : ℝ) + 1) := Real.log_pos (by linarith)
  have hv := G.v_pos
  refine (loss_of_plan hx hB hB0 F p hg (log_bonus_plan hx hB hB0 F p hp hi z0 h0 N) π).trans ?_
  have h := owes_le (x := x) (j0 := j0) z0 (C := 32 * Real.log (N + 1) * G.v) (by positivity) le_rfl hv N
  simp only [Finset.sum_add_distrib, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div, add_zero] at h ⊢
  linarith

/-- **The same rule for a prior chosen after `N`**: the square root of `N` up to a logarithm, plus the prior's predicted gaps `best - paid` and
a term in its widest pay variance `b`. The last two do not grow with `N` if the priors stay bounded, but an arbitrary choice can make them large. -/
theorem log_bonus_worst_case [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z a, paid x j0 z a + logBonus (n + 1) (var x z a) ≤
      paid x j0 z (F.act (n + 1) p z) + logBonus (n + 1) (var x z (F.act (n + 1) p z)))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) {b : ℝ} {z0 : Mem S k m}
    (h0 : ∀ a, var x z0 a ≤ b) {N : ℕ} (hN : 1 ≤ N) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      Fintype.card A * √(N * (32 * Real.log (N + 1) * G.v))
        + ∑ a, (best x j0 z0 - paid x j0 z0 a) + 16 * Fintype.card A * √b * Real.log (N + 1) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hL : 0 < Real.log ((N : ℝ) + 1) := Real.log_pos (by linarith)
  have hv := G.v_pos
  refine (loss_of_plan hx hB hB0 F p hg (log_bonus_plan hx hB hB0 F p hp hi z0 h0 N) π).trans ?_
  have h := owes_le_sqrt (x := x) (j0 := j0) z0 (C := 32 * Real.log (N + 1) * G.v) (by positivity) le_rfl hv N
  simp only [mul_zero, add_zero] at h
  linarith

lemma toll_le {v s : ℝ} (hv : 0 < v) (hs : 0 ≤ s) {N : ℕ} (hN : 1 ≤ N) :
    toll (32 * Real.log (N + 1) * v) N s ≤ 32 * v / √s * (2 + Real.log (1 + s / v)) * (2 * Real.log (N + 1) ^ 2) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set L := Real.log ((N : ℝ) + 1) with hL
  have hL2 : 1 ≤ 2 * L := log_two_ge.trans (by
    have : Real.log 2 ≤ L := Real.log_le_log two_pos (by linarith)
    linarith)
  have hL0 : 0 < L := by linarith
  have hq : 0 ≤ Real.log (1 + s / v) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
  have h1 : Real.log (1 + N * s / (32 * L * v)) ≤ L + Real.log (1 + s / v) := by
    rw [hL, ← Real.log_mul (by positivity) (by positivity), ← hL]
    refine Real.log_le_log (by positivity) ?_
    have : N * s / (32 * L * v) ≤ N * (s / v) := by
      rw [mul_div_assoc]
      refine mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hs hv ?_) (by positivity)
      nlinarith
    have h2 : 0 ≤ s / v := by positivity
    nlinarith
  have h2 : 0 ≤ 32 * v / √s := by positivity
  unfold toll
  calc 32 * L * v / √s * (1 + Real.log (1 + N * s / (32 * L * v)) / 2)
      = 32 * v / √s * (L * (1 + Real.log (1 + N * s / (32 * L * v)) / 2)) := by ring
    _ ≤ 32 * v / √s * ((2 + Real.log (1 + s / v)) * (2 * L ^ 2)) := by
        refine mul_le_mul_of_nonneg_left ?_ h2
        have h3 : L * (1 + Real.log (1 + N * s / (32 * L * v)) / 2) ≤ L * (1 + (L + Real.log (1 + s / v)) / 2) := by gcongr
        nlinarith [mul_nonneg hq (by linarith : 0 ≤ L), mul_nonneg (mul_nonneg hq (by linarith : 0 ≤ L)) (by linarith : 0 ≤ 2 * L - 1),
          mul_nonneg (by linarith : 0 ≤ L) (by linarith : 0 ≤ 2 * L - 1)]
    _ = _ := by ring

/-- What the plan earns falls short of full knowledge by `log N ^ 2` for a fixed prior, with one constant for all lengths of life. -/
theorem log_bonus_plan_polylog (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (z0 : Mem S k m) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (F : Plans P (Mem S k m) A) (p : P), (∀ n z, F.next n p z = p) →
      (∀ n z a, paid x j0 z a + logBonus (n + 1) (var x z a) ≤
        paid x j0 z (F.act (n + 1) p z) + logBonus (n + 1) (var x z (F.act (n + 1) p z))) →
      ∀ N : ℕ, 1 ≤ N → N * best x j0 z0 - K * Real.log (N + 1) ^ 2 ≤ (model G).memory.planV (fun y => y j0) 1 F N z0 p := by
  obtain ⟨b, hb⟩ : ∃ b, ∀ a, var x z0 a ≤ b := ⟨⨆ a, var x z0 a, fun a => le_ciSup (Set.finite_range _).bddAbove a⟩
  have hv := G.v_pos
  have h1 : 0 ≤ ∑ a, (best x j0 z0 - paid x j0 z0 a) := Finset.sum_nonneg fun a _ => sub_nonneg.2 (paid_le_best x j0 z0 a)
  have h2 : 0 ≤ 16 * (Fintype.card A : ℝ) * √b := by positivity
  have h0 : 0 ≤ ∑ a, ∑ a', 32 * G.v / √(apart x z0 a a') * (2 + Real.log (1 + apart x z0 a a' / G.v)) * 2 :=
    Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun a' _ => by
      have := apart_nonneg (x := x) z0 a a'
      have := Real.log_nonneg (le_add_of_nonneg_right (a := (1 : ℝ)) (show 0 ≤ apart x z0 a a' / G.v by positivity))
      positivity
  refine ⟨∑ a, ∑ a', 32 * G.v / √(apart x z0 a a') * (2 + Real.log (1 + apart x z0 a a' / G.v)) * 2
    + 4 * ∑ a, (best x j0 z0 - paid x j0 z0 a) + 32 * Fintype.card A * √b, by linarith, fun F p hp hi N hN => ?_⟩
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  refine le_trans ?_ (log_bonus_plan hx hB hB0 F p hp hi z0 hb N)
  set L := Real.log ((N : ℝ) + 1) with hL
  have hL2 : 1 ≤ 2 * L := log_two_ge.trans (by
    have : Real.log 2 ≤ L := Real.log_le_log two_pos (by linarith)
    linarith)
  have hL0 : 0 < L := by linarith
  have ho := owes_le (x := x) (j0 := j0) z0 (C := 32 * L * G.v) (by positivity) le_rfl hv N
  simp only [Finset.sum_add_distrib, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div,
    add_zero] at ho
  have h3 : ∑ a, ∑ a', toll (32 * L * G.v) N (apart x z0 a a') ≤
      ∑ a, ∑ a', 32 * G.v / √(apart x z0 a a') * (2 + Real.log (1 + apart x z0 a a' / G.v)) * 2 * L ^ 2 :=
    Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun a' _ => (toll_le hv (apart_nonneg z0 a a') hN).trans_eq (by ring)
  simp only [← Finset.sum_mul] at h3 ⊢
  have h4 : 1 ≤ 4 * L ^ 2 := by nlinarith
  have h5 : L ≤ 2 * L ^ 2 := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left h4 h1, mul_le_mul_of_nonneg_left h5 h2]

/-- **Polylogarithmic for a fixed prior.** One constant for all lengths of life and all competitors. -/
theorem log_bonus_polylog [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z a, paid x j0 z a + logBonus (n + 1) (var x z a) ≤
      paid x j0 z (F.act (n + 1) p z) + logBonus (n + 1) (var x z (F.act (n + 1) p z)))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) (z0 : Mem S k m) :
    ∃ K : ℝ, ∀ N : ℕ, 1 ≤ N → ∀ π : Policy A (m → ℝ),
      (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤ K * Real.log (N + 1) ^ 2 := by
  obtain ⟨K, -, hK⟩ := log_bonus_plan_polylog (P := P) (j0 := j0) hx hB hB0 z0
  exact ⟨K, fun N hN π => loss_of_plan hx hB hB0 F p hg (hK F p hp hi N hN) π⟩

/-! ### The capped rule with a cap that grows -/

/-- The capped bonus with an arbitrary cap level `ℓ`; `bonus A t b` is the case `a = log |A| / t`, `ℓ = allow A t b`. -/
noncomputable def capped (t a ℓ s : ℝ) : ℝ := min (t / 2 * s + a) √(2 * ℓ * s)

lemma bonus_eq_capped (t b s : ℝ) : bonus A t b s = capped t (Real.log (Fintype.card A) / t) (allow A t b) s := rfl

lemma capped_le {t a ℓ s : ℝ} (hℓ : 0 ≤ ℓ) : capped t a ℓ s ≤ √(2 * ℓ) * √s :=
  (min_le_right _ _).trans_eq (Real.sqrt_mul (by positivity) s)

/-- Taking the smaller of the two bonuses costs at most `ℓ / t`. -/
lemma le_capped {t a ℓ s : ℝ} (ht : 0 < t) (ha : 0 ≤ a) (hℓ : 0 ≤ ℓ) (hs : 0 ≤ s) : √(2 * ℓ) * √s - ℓ / t ≤ capped t a ℓ s := by
  rw [capped, Real.sqrt_mul (by positivity) s]
  refine le_min ?_ (sub_le_self _ (by positivity))
  have h1 := Real.sq_sqrt hs
  have h2 := Real.sq_sqrt (show 0 ≤ 2 * ℓ by positivity)
  have e : t / 2 * s + a - (√(2 * ℓ) * √s - ℓ / t) = (t * √s - √(2 * ℓ)) ^ 2 / (2 * t) + a := by
    field_simp; linear_combination -t ^ 2 * h1 - h2
  have : 0 ≤ (t * √s - √(2 * ℓ)) ^ 2 / (2 * t) := by positivity
  linarith

/-- Value of the plan with the capped bonus, for any cap level `ℓ ≥ 1/2`. -/
theorem capped_plan (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (F : Plans P (Mem S k m) A) (p : P)
    (hp : ∀ n z, F.next n p z = p) {t c ℓ : ℝ} (ht : 0 < t) (hc : 0 ≤ c) (hℓ : 1 ≤ 2 * ℓ)
    (hi : ∀ n z a, paid x j0 z a + capped t c ℓ (var x z a) ≤ paid x j0 z (F.act (n + 1) p z) + capped t c ℓ (var x z (F.act (n + 1) p z)))
    {b : ℝ} (z0 : Mem S k m) (h0 : ∀ a, var x z0 a ≤ b) (N : ℕ) :
    N * best x j0 z0 - (owes x j0 (32 * ℓ * G.v) (ℓ / t) G.v N z0 + N * (16 * Fintype.card A * √b * Real.exp (-ℓ))) ≤
      (model G).memory.planV (fun y => y j0) 1 F N z0 p := by
  have hℓ0 : 0 ≤ ℓ := by linarith
  have hβ1 : 1 ≤ √(2 * ℓ) := Real.one_le_sqrt.2 hℓ
  have h := sd_plan (N := N) (β := fun _ => √(2 * ℓ)) (bon := fun _ => capped t c ℓ) (βb := √(2 * ℓ)) (δ := ℓ / t) hx hB hB0 F p hp
    (by positivity) (fun n _ => one_pos.trans_le hβ1) (fun n _ => le_rfl) (fun n _ s _ => capped_le hℓ0) (fun n _ s hs => le_capped ht hc hℓ0 hs)
    hi N le_rfl z0 h0
  rw [Real.sq_sqrt (by positivity), show 16 * (2 * ℓ) * G.v = 32 * ℓ * G.v by ring, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
    show -(2 * ℓ / 2) = -ℓ by ring] at h
  refine le_trans (sub_le_sub_left (add_le_add_right (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)) _) _) h
  have : 2 * √b / √(2 * ℓ) ≤ 2 * √b := div_le_self (by positivity) hβ1
  calc 8 * (Fintype.card A * (2 * √b / √(2 * ℓ) * Real.exp (-ℓ))) ≤ 8 * (Fintype.card A * (2 * √b * Real.exp (-ℓ))) := by gcongr
    _ = _ := by ring

/-- **The capped rule at any cap level**: the tolls, logarithmic in `N`; the price `4 N (ℓ / t) ^ 2 / √apart` of the bonus falling short of the cap
at small variances; and a leak of `exp (-ℓ)` per episode from giving up too early. At `ℓ = allow A t b` the leak is `N / t` up to constants, the
square root of `N` for `t` of order `√N`; at `ℓ = log (N + 1)` it is a constant. -/
theorem capped_loss [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p) {t c ℓ : ℝ} (ht : 0 < t) (hc : 0 ≤ c) (hℓ : 1 ≤ 2 * ℓ)
    (hi : ∀ n z a, paid x j0 z a + capped t c ℓ (var x z a) ≤ paid x j0 z (F.act (n + 1) p z) + capped t c ℓ (var x z (F.act (n + 1) p z)))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) {b : ℝ} {z0 : Mem S k m}
    (h0 : ∀ a, var x z0 a ≤ b) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      ∑ a, (best x j0 z0 - paid x j0 z0 a + ∑ a', (toll (32 * ℓ * G.v) N (apart x z0 a a') + 4 * N * (ℓ / t) ^ 2 / √(apart x z0 a a')))
        + N * (16 * Fintype.card A * √b * Real.exp (-ℓ)) := by
  have hv := G.v_pos
  have hℓ0 : 0 < ℓ := by linarith
  refine (loss_of_plan hx hB hB0 F p hg (capped_plan hx hB hB0 F p hp ht hc hℓ hi z0 h0 N) π).trans ?_
  exact add_le_add_left (owes_le z0 (by positivity) (by positivity) hv N) _

/-- The same with no division by `apart`, for priors chosen after `N`: of order `√N` up to a logarithm if `t` is of order `√N`, `ℓ` of order
`log N`, and `b` and the predicted gaps stay bounded. -/
theorem capped_loss_worst_case [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p) {t c ℓ : ℝ} (ht : 0 < t) (hc : 0 ≤ c) (hℓ : 1 ≤ 2 * ℓ)
    (hi : ∀ n z a, paid x j0 z a + capped t c ℓ (var x z a) ≤ paid x j0 z (F.act (n + 1) p z) + capped t c ℓ (var x z (F.act (n + 1) p z)))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) {b : ℝ} {z0 : Mem S k m}
    (h0 : ∀ a, var x z0 a ≤ b) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      ∑ a, (best x j0 z0 - paid x j0 z0 a) + Fintype.card A * (√(N * (32 * ℓ * G.v)) + 4 * N * (ℓ / t))
        + N * (16 * Fintype.card A * √b * Real.exp (-ℓ)) := by
  have hv := G.v_pos
  have hℓ0 : 0 < ℓ := by linarith
  refine (loss_of_plan hx hB hB0 F p hg (capped_plan hx hB hB0 F p hp ht hc hℓ hi z0 h0 N) π).trans ?_
  exact add_le_add_left (owes_le_sqrt z0 (by positivity) (by positivity) hv N) _

/-- **Repairing the cap.** With `log (N + 1)` for the cap level and a weight `t ≥ √(N / M)`, the capped rule loses at most a multiple of
`log N ^ 2` under a fixed prior. The constant depends on the prior, the features and the noise, not on `N`, `t`, the plans or `π`. -/
theorem capped_polylog [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (z0 : Mem S k m) :
    ∃ K : ℝ, ∀ N : ℕ, 1 ≤ N → ∀ t c M : ℝ, 0 < t → 0 ≤ c → N ≤ M * t ^ 2 → ∀ (F : Plans P (Mem S k m) A) (p : P), (∀ n z, F.next n p z = p) →
      (∀ n z a, paid x j0 z a + capped t c (Real.log (N + 1)) (var x z a) ≤
        paid x j0 z (F.act (n + 1) p z) + capped t c (Real.log (N + 1)) (var x z (F.act (n + 1) p z))) →
      ∀ (g : ℕ → Mem S k m → P) (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) (π : Policy A (m → ℝ)),
      (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤ K * (1 + M) * Real.log (N + 1) ^ 2 := by
  obtain ⟨b, hb⟩ : ∃ b, ∀ a, var x z0 a ≤ b := ⟨⨆ a, var x z0 a, fun a => le_ciSup (Set.finite_range _).bddAbove a⟩
  have hv := G.v_pos
  set S1 := ∑ a, ∑ a', 32 * G.v / √(apart x z0 a a') * (2 + Real.log (1 + apart x z0 a a' / G.v)) * 2 with hS1
  set S2 := ∑ a, ∑ a', 4 / √(apart x z0 a a') with hS2
  set S3 := ∑ a, (best x j0 z0 - paid x j0 z0 a) with hS3
  refine ⟨S1 + S2 + 4 * S3 + 64 * Fintype.card A * √b, fun N hN t c M ht hc hM F p hp hi g hg π => ?_⟩
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set L := Real.log ((N : ℝ) + 1) with hL
  have hL2 : 1 ≤ 2 * L := log_two_ge.trans (by
    have : Real.log 2 ≤ L := Real.log_le_log two_pos (by linarith)
    linarith)
  have hM0 : 0 ≤ M := by
    by_contra h
    have := mul_neg_of_neg_of_pos (not_le.1 h) (pow_pos ht 2)
    linarith
  refine (capped_loss hx hB hB0 F p hp ht hc hL2 hi hg hb N π).trans ?_
  have e : (N : ℝ) * (16 * Fintype.card A * √b * Real.exp (-L)) ≤ 16 * Fintype.card A * √b := by
    rw [hL, Real.exp_neg, Real.exp_log (by positivity)]
    calc (N : ℝ) * (16 * Fintype.card A * √b * ((N : ℝ) + 1)⁻¹) = 16 * Fintype.card A * √b * (N / (N + 1)) := by ring
      _ ≤ 16 * Fintype.card A * √b * 1 := mul_le_mul_of_nonneg_left ((div_le_one (by positivity)).2 (by linarith)) (by positivity)
      _ = _ := mul_one _
  have h1 : 0 ≤ S3 := Finset.sum_nonneg fun a _ => sub_nonneg.2 (paid_le_best x j0 z0 a)
  have h2 : 0 ≤ 16 * (Fintype.card A : ℝ) * √b := by positivity
  have h3 : ∑ a, ∑ a', toll (32 * L * G.v) N (apart x z0 a a') ≤ S1 * L ^ 2 := by
    rw [hS1, Finset.sum_mul]
    refine Finset.sum_le_sum fun a _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun a' _ => (toll_le hv (apart_nonneg z0 a a') hN).trans_eq (by ring)
  have h4 : ∑ a, ∑ a', 4 * N * (L / t) ^ 2 / √(apart x z0 a a') ≤ S2 * (M * L ^ 2) := by
    rw [hS2, Finset.sum_mul]
    refine Finset.sum_le_sum fun a _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun a' _ => ?_
    have : (N : ℝ) * (L / t) ^ 2 ≤ M * L ^ 2 := by
      rw [div_pow, ← mul_div_assoc, div_le_iff₀ (by positivity)]
      calc (N : ℝ) * L ^ 2 ≤ M * t ^ 2 * L ^ 2 := by gcongr
        _ = _ := by ring
    calc 4 * N * (L / t) ^ 2 / √(apart x z0 a a') = 4 / √(apart x z0 a a') * (N * (L / t) ^ 2) := by ring
      _ ≤ _ := by gcongr
  have p1 : 0 ≤ S1 := Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun a' _ => by
    have := apart_nonneg (x := x) z0 a a'
    have := Real.log_nonneg (le_add_of_nonneg_right (a := (1 : ℝ)) (show 0 ≤ apart x z0 a a' / G.v by positivity))
    positivity
  have p2 : 0 ≤ S2 := Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun a' _ => by positivity
  have h5 : 1 ≤ 4 * L ^ 2 := by nlinarith
  simp only [Finset.sum_add_distrib]
  rw [← hS3]
  have q1 := mul_le_mul_of_nonneg_left h5 h1
  have q2 := mul_le_mul_of_nonneg_left h5 h2
  have hK : 0 ≤ (S1 + 4 * S3 + 64 * Fintype.card A * √b) * M * L ^ 2 := by positivity
  have hK2 : 0 ≤ S2 * L ^ 2 := by positivity
  nlinarith

end Life

end Bamdp.Gaussian

#print axioms Bamdp.Gaussian.sd_plan
#print axioms Bamdp.Gaussian.log_bonus_loss
#print axioms Bamdp.Gaussian.log_bonus_polylog
#print axioms Bamdp.Gaussian.log_bonus_worst_case
#print axioms Bamdp.Gaussian.capped_loss
#print axioms Bamdp.Gaussian.capped_loss_worst_case
#print axioms Bamdp.Gaussian.capped_polylog
