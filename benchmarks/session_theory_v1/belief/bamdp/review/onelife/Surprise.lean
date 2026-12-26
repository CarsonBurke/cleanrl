import BamdpDrawLaw

/-!
`one_life` asks `η (D / γ) 2 K ≤ 1`, `K` the size of pay. So for perfect claims it still leaves a loss of `J D 2 K / γ`. Here the condition is on the largest surprise `E` instead. The proof is the author's, with `K + K` replaced.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace DrawLaw
universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
section Learner
variable {C : Type*} [mC : MeasurableSpace C]
variable {P : Measure C} {lam : Measure A} {k : C × A → ℝ} {m : ∀ t, Past S A O t × A → ℝ} {g : ∀ t, Past S A O (t + 1) → ℝ} {η : ℝ} [IsProbabilityMeasure P] [IsProbabilityMeasure lam] {γ D K E : ℝ} (F : Laws lam k γ D) (mm : ∀ t, Measurable (m t)) (bm : ∀ t y, |m t y| ≤ K) (mg : ∀ t, Measurable (g t)) (bg : ∀ t h, |g t h| ≤ K) (hη : 0 ≤ η)
include F mm bm hη mg bg

/-- `one_life` with the largest surprise `E` in the condition on the step, in place of `2 K`. Same proof. -/
theorem one_life_small {μ : Measure (Θ × S)} {q : World Θ S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] (hη0 : 0 < η) (hη1 : η * (D / γ * E) ≤ 1) (bE' : ∀ t h, |g t h - m t (h.1, h.2.1)| ≤ E)
    {ρ : C → ℝ} (mρ : Measurable ρ) {L : ℝ} (ρ0 : ∀ c, 0 < ρ c) (ρL : ∀ c, |ρ c| ≤ L) (iK : Integrable (fun c => ρ c * Real.log (ρ c)) P) (ρ1 : ∫ c, ρ c ∂P = 1) (N : ℕ) :
    ∑ t ∈ range N, mean μ q (instead (learner P lam k m g η) (lam.withDensity fun z => ENNReal.ofReal (∫ c, ρ c * k (c, z) ∂P)) t) (t + 1) (g t) - worth μ q (learner P lam k m g η) g N ≤
      (∫ c, ρ c * Real.log (ρ c) ∂P) / η + η * D * ∑ t ∈ range N, mean μ q (learner P lam k m g η) (t + 1) fun h => (g t h - m t (h.1, h.2.1)) ^ 2 / law P lam k m g η t (h.1, h.2.1) := by
  set π := learner P lam k m g η with hπ
  have hM : ∀ t, IsMarkovKernel (π t) := learner_markov F mm bm mg bg hη
  set kρ : A → ℝ := fun z => ∫ c, ρ c * k (c, z) ∂P with hkρ
  obtain ⟨bkρ, kρ1⟩ := mix (P := P) F mρ ρL (fun c => (ρ0 c).le) ρ1
  have mkρ : Measurable kρ := mix_meas F mρ
  set T := tot P lam k m g η with hT
  set Q := law P lam k m g η with hQ
  choose mT B bT using tot_ok (P := P) F mm bm mg bg hη
  have hQok := law_ok (P := P) F mm bm mg bg hη
  have Q0 : ∀ t y, 0 < Q t y := fun t y => F.pos.trans_le ((hQok t).2.1 y).1
  have bQ : ∀ t y, |Q t y| ≤ D := fun t y => by rw [abs_of_pos (Q0 t y)]; exact ((hQok t).2.1 y).2
  obtain ⟨z0⟩ : Nonempty A := nonempty_of_isProbabilityMeasure lam
  obtain ⟨c0⟩ : Nonempty C := nonempty_of_isProbabilityMeasure P
  have hD : 0 ≤ D := (abs_nonneg _).trans (kD F (c0, z0))
  -- the potential, and the total of the law compared with
  set Φ : ∀ t, Past S A O t → ℝ := fun t h => Real.log (∫ c, Real.exp (η * T t (h, c)) ∂P) with hΦ
  set G : ∀ t, Past S A O t → ℝ := fun t h => ∫ c, ρ c * T t (h, c) ∂P with hG
  set X : ∀ t, Past S A O (t + 1) → ℝ := fun t h => g t h - m t (h.1, h.2.1) with hX
  have B0 : ∀ t, Past S A O t → 0 ≤ B t := fun t p => (abs_nonneg _).trans (bT t (p, c0))
  have L0 : 0 ≤ L := (abs_nonneg _).trans (ρL c0)
  have K0 : ∀ t, Past S A O t → 0 ≤ K := fun t p => (abs_nonneg _).trans (bm t (p, z0))
  have mTp : ∀ t p, Measurable fun c => T t (p, c) := fun t p => (mT t).comp measurable_prodMk_left
  have mΦ : ∀ t, Measurable (Φ t) := fun t => (pm (f := fun y => Real.exp (η * T t y)) (Real.measurable_exp.comp ((mT t).const_mul η))).log
  have bE : ∀ t p c, |η * T t (p, c)| ≤ η * B t := fun t p c => by rw [abs_mul, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left (bT t _) hη
  have bΦ : ∀ t p, |Φ t p| ≤ η * B t := fun t p => by
    have hZ := exp_int_pos (P := P) ((mTp t p).const_mul η) (bE t p)
    have i1 := ib (P := P) (Real.measurable_exp.comp ((mTp t p).const_mul η)) (exp_bd (bE t p))
    have h1 := integral_mono (integrable_const (μ := P) (Real.exp (-(η * B t)))) i1 fun c => Real.exp_le_exp.2 (abs_le.1 (bE t p c)).1
    have h2 := integral_mono i1 (integrable_const (μ := P) (Real.exp (η * B t))) fun c => Real.exp_le_exp.2 (abs_le.1 (bE t p c)).2
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at h1 h2
    exact abs_le.2 ⟨(Real.le_log_iff_exp_le hZ).2 h1, (Real.log_le_iff_le_exp hZ).2 h2⟩
  have mG : ∀ t, Measurable (G t) := fun t => pm (f := fun y : Past S A O t × C => ρ y.2 * T t y) ((mρ.comp measurable_snd).mul (mT t))
  have iρ : Integrable ρ P := ib mρ ρL
  have iρT : ∀ t p, Integrable (fun c => ρ c * T t (p, c)) P := fun t p => iρ.mul_bdd (mTp t p).aestronglyMeasurable (Filter.Eventually.of_forall fun c => bT t _)
  have bG : ∀ t p, |G t p| ≤ B t := fun t p => by
    refine abs_integral_le_integral_abs.trans ?_
    have h1 := integral_mono (iρT t p).abs (iρ.mul_const (B t)) fun c => by
      beta_reduce; rw [abs_mul, abs_of_pos (ρ0 c)]; exact mul_le_mul_of_nonneg_left (bT t _) (ρ0 c).le
    rwa [integral_mul_const, ρ1, one_mul] at h1
  have mX : ∀ t, Measurable (X t) := fun t => (mg t).sub ((mm t).comp (act_meas t))
  have bX : ∀ t h, |X t h| ≤ E := bE'
  have mQh : ∀ t, Measurable fun h : Past S A O (t + 1) => Q t (h.1, h.2.1) := fun t => (hQok t).1.comp (act_meas t)
  -- integrals over the draw that is made
  have hlaw : ∀ t (p : Past S A O t) (ψ : A → ℝ), ∫ z, ψ z ∂π t p = ∫ z, Q t (p, z) * ψ z ∂lam := fun t p ψ => by
    have h1 : Measurable fun z => ENNReal.ofReal (Q t (p, z)) := ((hQok t).1.comp measurable_prodMk_left).ennreal_ofReal
    rw [hπ, learner_eq F mm bm mg bg hη, integral_withDensity_eq_integral_toReal_smul h1 (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun z => by
      beta_reduce; rw [ENNReal.toReal_ofReal (show 0 ≤ law P lam k m g η t (p, z) from (Q0 t (p, z)).le), smul_eq_mul])
  -- one step of the total
  have hstep : ∀ t (h : Past S A O (t + 1)), Φ (t + 1) h - Φ t h.1 ≤ η * (∫ z, m t (h.1, z) ∂π t h.1 + X t h) + η ^ 2 * (D * (X t h ^ 2 / Q t (h.1, h.2.1))) := fun t h => by
    obtain ⟨mw, w0, ⟨Lw, wL⟩, w1⟩ := wt_law (P := P) F mm bm hη (mT t) (bT t)
    set w : C → ℝ := fun c => wt P lam k m η t (T t) (h.1, c) with hw
    have mw' : Measurable w := mw.comp measurable_prodMk_left
    have iw : Integrable w P := ib mw' fun c => wL (h.1, c)
    have q0 := Q0 t (h.1, h.2.1)
    have mk' : Measurable fun c => k (c, h.2.1) := F.meas.comp measurable_prodMk_right
    set Y : C → ℝ := fun c => k (c, h.2.1) / Q t (h.1, h.2.1) * X t h with hY
    have hK := K0 _ h.1
    have hDγ : 0 ≤ D / γ * (E) := mul_nonneg (div_nonneg hD F.pos.le) ((abs_nonneg _).trans (bX t h))
    have bY : ∀ c, |Y c| ≤ D / γ * (E) := fun c => by
      rw [hY]; beta_reduce; rw [abs_mul, abs_div, abs_of_pos q0]
      exact mul_le_mul (div_le_div₀ hD (kD F _) F.pos ((hQok t).2.1 _).1) (bX t h) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have hB := B0 _ h.1
    have h1 := weigh (P := P) (T := fun c => T t (h.1, c)) (M := fun c => cl lam k m t (h.1, c)) (X := Y) (B := B t + K + D / γ * (E)) hη (mTp t h.1) ((cl_meas F mm bm t).comp measurable_prodMk_left) ((mk'.div_const _).mul_const _)
      (fun c => (bT t _).trans (by linarith)) (fun c => (cl_bd F mm bm t _).trans (by linarith)) (fun c => (bY c).trans (by linarith)) (fun c => (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (bY c)) hη).trans hη1) (w := w) (fun c => rfl)
    have iwk : Integrable (fun c => w c * k (c, h.2.1)) P := iw.mul_bdd mk'.aestronglyMeasurable (Filter.Eventually.of_forall fun c => kD F _)
    have hQw : ∫ c, w c * k (c, h.2.1) ∂P = Q t (h.1, h.2.1) := rfl
    have e1 : ∫ c, w c * Y c ∂P = X t h := by
      have : ∀ c, w c * Y c = (w c * k (c, h.2.1)) * (X t h / Q t (h.1, h.2.1)) := fun c => by rw [hY]; ring
      simp only [this]; rw [integral_mul_const, hQw, mul_div_cancel₀ _ q0.ne']
    have e2 : ∫ c, w c * cl lam k m t (h.1, c) ∂P = ∫ z, m t (h.1, z) ∂π t h.1 := by
      rw [hlaw, cl_mix F mm bm h.1 mw' fun c => wL (h.1, c)]; rfl
    have iwM : Integrable (fun c => w c * cl lam k m t (h.1, c)) P := iw.mul_bdd ((cl_meas F mm bm t).comp measurable_prodMk_left).aestronglyMeasurable (Filter.Eventually.of_forall fun c => cl_bd F mm bm t _)
    have iwY : Integrable (fun c => w c * Y c) P := iw.mul_bdd ((mk'.div_const _).mul_const _).aestronglyMeasurable (Filter.Eventually.of_forall bY)
    have e3 : ∫ c, w c * (cl lam k m t (h.1, c) + Y c) ∂P = ∫ z, m t (h.1, z) ∂π t h.1 + X t h := by
      simp only [mul_add]; rw [integral_add iwM iwY, e1, e2]
    have e4 : ∫ c, w c * Y c ^ 2 ∂P ≤ D * (X t h ^ 2 / Q t (h.1, h.2.1)) := by
      have h3 : ∀ c, w c * Y c ^ 2 ≤ (w c * k (c, h.2.1)) * (D * (X t h ^ 2 / Q t (h.1, h.2.1) ^ 2)) := fun c => by
        have h4 : w c * Y c ^ 2 = (w c * k (c, h.2.1)) * (k (c, h.2.1) * (X t h ^ 2 / Q t (h.1, h.2.1) ^ 2)) := by rw [hY]; ring
        rw [h4]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (F.hi _) (by positivity)) (mul_nonneg (w0 _) (F.pos.le.trans (F.lo _)))
      have iY2 : Integrable (fun c => w c * Y c ^ 2) P := iw.mul_bdd (c := (D / γ * (E)) ^ 2) (((mk'.div_const _).mul_const _).pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun c => by
        rw [Real.norm_eq_abs, abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (bY c) 2)
      refine (integral_mono iY2 (iwk.mul_const _) h3).trans (le_of_eq ?_)
      rw [integral_mul_const, hQw]; field_simp
    rw [e3] at h1
    refine le_trans h1 (add_le_add le_rfl (mul_le_mul_of_nonneg_left e4 (by positivity)))
  -- one step of the total of the law compared with
  have gstep : ∀ t (h : Past S A O (t + 1)), G (t + 1) h - G t h.1 = ∫ z, kρ z * m t (h.1, z) ∂lam + kρ h.2.1 / Q t (h.1, h.2.1) * X t h := fun t h => by
    have mk' : Measurable fun c => k (c, h.2.1) := F.meas.comp measurable_prodMk_right
    have i1 : Integrable (fun c => ρ c * cl lam k m t (h.1, c)) P := iρ.mul_bdd ((cl_meas F mm bm t).comp measurable_prodMk_left).aestronglyMeasurable (Filter.Eventually.of_forall fun c => cl_bd F mm bm t _)
    have i2 : Integrable (fun c => ρ c * k (c, h.2.1)) P := iρ.mul_bdd mk'.aestronglyMeasurable (Filter.Eventually.of_forall fun c => kD F _)
    have e1 : ∀ c, ρ c * T (t + 1) (h, c) - ρ c * T t (h.1, c) = ρ c * cl lam k m t (h.1, c) + (ρ c * k (c, h.2.1)) * (X t h / Q t (h.1, h.2.1)) := fun c => by
      have : T (t + 1) (h, c) = T t (h.1, c) + cl lam k m t (h.1, c) + k (c, h.2.1) / Q t (h.1, h.2.1) * X t h := rfl
      rw [this]; ring
    change ∫ c, ρ c * T (t + 1) (h, c) ∂P - ∫ c, ρ c * T t (h.1, c) ∂P = _
    rw [← integral_sub (iρT _ _) (iρT _ _)]
    simp only [e1]
    rw [integral_add i1 (i2.mul_const _), integral_mul_const, cl_mix F mm bm h.1 mρ ρL]
    ring
  -- means over the life
  have hm : ∀ t, mean μ q π (t + 1) (fun h => ∫ z, m t (h.1, z) ∂π t h.1) = mean μ q π (t + 1) fun h => m t (h.1, h.2.1) := fun t => by
    have mJ : Measurable fun p : Past S A O t => ∫ z, m t (p, z) ∂π t p := by
      simp only [hlaw]; exact pm (f := fun y => Q t y * m t y) ((hQok t).1.mul (mm t))
    rw [mean_past (f := fun p => ∫ z, m t (p, z) ∂π t p) mJ, mean_act (mm t) (bm t)]
  have mJ' : ∀ t, Measurable fun p : Past S A O t => ∫ z, m t (p, z) ∂π t p := fun t => by
    simp only [hlaw]; exact pm (f := fun y => Q t y * m t y) ((hQok t).1.mul (mm t))
  have bJ' : ∀ t p, |∫ z, m t (p, z) ∂π t p| ≤ K := fun t p => by
    refine abs_integral_le_integral_abs.trans ((integral_mono (ib (B := K) ((continuous_abs.measurable.comp ((mm t).comp measurable_prodMk_left))) fun z => by rw [Function.comp, abs_abs]; exact bm t _) (integrable_const K) fun z => bm t _).trans (by simp))
  have bX2 : ∀ t h, |X t h ^ 2 / Q t (h.1, h.2.1)| ≤ (E) ^ 2 / γ := fun t h => by
    rw [abs_div, abs_pow, abs_of_pos (Q0 _ _)]
    exact div_le_div₀ (by positivity) (pow_le_pow_left₀ (abs_nonneg _) (bX t h) 2) F.pos ((hQok t).2.1 _).1
  have mX2 : ∀ t, Measurable fun h => X t h ^ 2 / Q t (h.1, h.2.1) := fun t => ((mX t).pow_const 2).div (mQh t)
  have m1 : ∀ t, mean μ q π (t + 1) (Φ (t + 1)) - mean μ q π t (Φ t) ≤ η * mean μ q π (t + 1) (g t) + η ^ 2 * (D * mean μ q π (t + 1) fun h => X t h ^ 2 / Q t (h.1, h.2.1)) := fun t => by
    rw [← mean_past (mΦ t), ← mean_sub (int_bd (mΦ _) (bΦ _)) (int_bd (f := fun h : Past S A O (t + 1) => Φ t h.1) ((mΦ t).comp (past_meas t)) fun h => bΦ t _)]
    have i1 : Integrable (fun x : Θ × Past S A O (t + 1) => ∫ z, m t (x.2.1, z) ∂π t x.2.1) (life μ q π (t + 1)) := int_bd (f := fun h : Past S A O (t + 1) => ∫ z, m t (h.1, z) ∂π t h.1) ((mJ' t).comp (past_meas t)) fun h => bJ' t _
    have i2 := int_bd (μ := μ) (q := q) (π := π) (mX t) (bX t)
    have i3 := int_bd (μ := μ) (q := q) (π := π) (mX2 t) (bX2 t)
    have i4 := int_bd (μ := μ) (q := q) (π := π) (f := fun h : Past S A O (t + 1) => m t (h.1, h.2.1)) ((mm t).comp (act_meas t)) fun h => bm t _
    refine (integral_mono ((int_bd (mΦ _) (bΦ _)).sub (int_bd (f := fun h : Past S A O (t + 1) => Φ t h.1) ((mΦ t).comp (past_meas t)) fun h => bΦ t _)) (((i1.add i2).const_mul η).add ((i3.const_mul D).const_mul (η ^ 2))) fun x => hstep t x.2).trans (le_of_eq ?_)
    have e1 : mean μ q π (t + 1) (X t) = mean μ q π (t + 1) (g t) - mean μ q π (t + 1) fun h => m t (h.1, h.2.1) := mean_sub (int_bd (mg t) (bg t)) i4
    have e2 : ∫ x : Θ × Past S A O (t + 1), (∫ z, m t (x.2.1, z) ∂π t x.2.1 + X t x.2) ∂life μ q π (t + 1) = mean μ q π (t + 1) (g t) := by
      have e3 := hm t
      rw [integral_add i1 i2]
      change mean μ q π (t + 1) (fun h => ∫ z, m t (h.1, z) ∂π t h.1) + mean μ q π (t + 1) (X t) = _
      rw [e3, e1]; ring
    rw [← e2, mean, ← integral_const_mul, ← integral_const_mul, ← integral_const_mul]
    exact integral_add ((i1.add i2).const_mul η) ((i3.const_mul D).const_mul (η ^ 2))
  set ν := lam.withDensity fun z => ENNReal.ofReal (kρ z) with hν
  have kρ0 : ∀ z, 0 ≤ kρ z := fun z => F.pos.le.trans (bkρ z).1
  have pν : IsProbabilityMeasure ν := ⟨by
    rw [hν, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal (ib mkρ (B := D) fun z => by rw [abs_of_nonneg (kρ0 z)]; exact (bkρ z).2) (Filter.Eventually.of_forall kρ0), kρ1, ENNReal.ofReal_one]⟩
  have m2 : ∀ t, mean μ q π (t + 1) (G (t + 1)) - mean μ q π t (G t) = mean μ q (instead π ν t) (t + 1) (g t) := fun t => by
    have hI : ∀ s, IsMarkovKernel (instead π ν t s) := fun s => by unfold instead; split_ifs; exacts [inferInstance, hM s]
    have mR : Measurable fun y : Past S A O t × A => kρ y.2 / Q t y := (mkρ.comp measurable_snd).div (hQok t).1
    have bR : ∀ y : Past S A O t × A, |kρ y.2 / Q t y| ≤ D / γ := fun y => by
      rw [abs_div, abs_of_nonneg (kρ0 _), abs_of_pos (Q0 _ _)]; exact div_le_div₀ hD (bkρ _).2 F.pos ((hQok t).2.1 _).1
    have h1 : mean μ q (instead π ν t) (t + 1) (g t) = mean μ q π (t + 1) fun h => kρ h.2.1 / Q t (h.1, h.2.1) * g t h := by
      refine mean_once (π := π) (π' := instead π ν t) (R := fun y => kρ y.2 / Q t y) (fun s hs => ite_eq_right hs.ne) mR (fun y => div_nonneg (kρ0 _) (Q0 _ _).le) (fun p => ?_) (g t)
      have h2 : Measurable fun z => ENNReal.ofReal (Q t (p, z)) := ((hQok t).1.comp measurable_prodMk_left).ennreal_ofReal
      have h3 : Measurable fun z => ENNReal.ofReal (kρ z / Q t (p, z)) := (mR.comp (measurable_prodMk_left (x := p))).ennreal_ofReal
      have h4 : instead π ν t t = Kernel.const _ ν := ite_eq_left rfl
      rw [h4, Kernel.const_apply, hπ, learner_eq F mm bm mg bg hη, ← withDensity_mul _ h2 h3, hν]
      congr 1; funext z
      rw [Pi.mul_apply, ← ENNReal.ofReal_mul (Q0 _ _).le, mul_div_cancel₀ _ (Q0 _ _).ne']
    have mJ : Measurable fun p : Past S A O t => ∫ z, kρ z * m t (p, z) ∂lam := pm (f := fun y : Past S A O t × A => kρ y.2 * m t y) ((mkρ.comp measurable_snd).mul (mm t))
    have h5 : mean μ q π (t + 1) (fun h => kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1)) = mean μ q π (t + 1) fun h => ∫ z, kρ z * m t (h.1, z) ∂lam := by
      rw [mean_past (f := fun p => ∫ z, kρ z * m t (p, z) ∂lam) mJ, mean_act (ψ := fun y => kρ y.2 / Q t y * m t y) (L := D / γ * K) (mR.mul (mm t)) fun y => by rw [abs_mul]; exact mul_le_mul (bR y) (bm t y) (abs_nonneg _) (div_nonneg hD F.pos.le)]
      congr 1; funext p; rw [hlaw]
      refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
      beta_reduce; rw [← mul_assoc, mul_div_cancel₀ _ (Q0 _ _).ne']
    have mRh : Measurable fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) := mR.comp (act_meas t)
    have b1 : ∀ h : Past S A O (t + 1), |kρ h.2.1 / Q t (h.1, h.2.1) * g t h| ≤ D / γ * K := fun h => by rw [abs_mul]; exact mul_le_mul (bR (h.1, h.2.1)) (bg _ _) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have b2 : ∀ h : Past S A O (t + 1), |kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1)| ≤ D / γ * K := fun h => by rw [abs_mul]; exact mul_le_mul (bR (h.1, h.2.1)) (bm _ _) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have b3 : ∀ h : Past S A O (t + 1), |kρ h.2.1 / Q t (h.1, h.2.1) * X t h| ≤ D / γ * (E) := fun h => by rw [abs_mul]; exact mul_le_mul (bR (h.1, h.2.1)) (bX _ _) (abs_nonneg _) (div_nonneg hD F.pos.le)
    have bJ : ∀ p : Past S A O t, |∫ z, kρ z * m t (p, z) ∂lam| ≤ D * K := fun p => by
      have h7 : ∀ z, |kρ z * m t (p, z)| ≤ D * K := fun z => by rw [abs_mul, abs_of_nonneg (kρ0 z)]; exact mul_le_mul (bkρ z).2 (bm _ _) (abs_nonneg _) hD
      have m7 : Measurable fun z => kρ z * m t (p, z) := mkρ.mul ((mm t).comp measurable_prodMk_left)
      exact abs_integral_le_integral_abs.trans ((integral_mono (ib m7 h7).abs (integrable_const _) h7).trans (by simp))
    have h6 : mean μ q π (t + 1) (fun h => kρ h.2.1 / Q t (h.1, h.2.1) * X t h) = mean μ q π (t + 1) (fun h => kρ h.2.1 / Q t (h.1, h.2.1) * g t h) - mean μ q π (t + 1) fun h => kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1) := by
      rw [← mean_sub (a := fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) * g t h) (b := fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) * m t (h.1, h.2.1)) (int_bd (mRh.mul (mg t)) b1) (int_bd (mRh.mul ((mm t).comp (act_meas t))) b2)]
      congr 1; funext h; rw [hX]; ring
    rw [← mean_past (mG t), ← mean_sub (int_bd (mG _) (bG _)) (int_bd (f := fun h : Past S A O (t + 1) => G t h.1) ((mG t).comp (past_meas t)) fun h => bG t _)]
    simp only [gstep]
    rw [mean_add (a := fun h : Past S A O (t + 1) => ∫ z, kρ z * m t (h.1, z) ∂lam) (b := fun h : Past S A O (t + 1) => kρ h.2.1 / Q t (h.1, h.2.1) * X t h) (int_bd (mJ.comp (past_meas t)) fun h => bJ _) (int_bd (mRh.mul (mX t)) b3), h6, h5, h1]
    ring
  -- all steps together
  have s1 : mean μ q π N (Φ N) ≤ ∑ t ∈ range N, (η * mean μ q π (t + 1) (g t) + η ^ 2 * (D * mean μ q π (t + 1) fun h => X t h ^ 2 / Q t (h.1, h.2.1))) := by
    have h1 := sum_le_sum fun t (_ : t ∈ range N) => m1 t
    rw [sum_range_sub fun t => mean μ q π t (Φ t)] at h1
    have h2 : mean μ q π 0 (Φ 0) = 0 := by
      have : ∀ p, Φ 0 p = 0 := fun p => by simp [hΦ, hT, tot]
      simp [mean, this]
    linarith
  have s2 : mean μ q π N (G N) = ∑ t ∈ range N, mean μ q (instead π ν t) (t + 1) (g t) := by
    rw [← sum_congr rfl fun t _ => m2 t, sum_range_sub fun t => mean μ q π t (G t)]
    have h2 : mean μ q π 0 (G 0) = 0 := by
      have : ∀ p, G 0 p = 0 := fun p => by simp [hG, hT, tot]
      simp [mean, this]
    linarith
  have s3 : η * mean μ q π N (G N) - ∫ c, ρ c * Real.log (ρ c) ∂P ≤ mean μ q π N (Φ N) := by
    have hP := life_prob (μ := μ) (q := q) (π := π) N
    have h1 := integral_mono (((int_bd (μ := μ) (q := q) (π := π) (mG N) (bG N)).const_mul η).sub (integrable_const (∫ c, ρ c * Real.log (ρ c) ∂P))) (int_bd (mΦ N) (bΦ N)) fun x => compare (mTp N x.2) (fun c => bT N (x.2, c)) hη mρ ρ0 ρL iK ρ1
    have h2 : ∫ x : Θ × Past S A O N, (η * G N x.2 - ∫ c, ρ c * Real.log (ρ c) ∂P) ∂life μ q π N = η * mean μ q π N (G N) - ∫ c, ρ c * Real.log (ρ c) ∂P := by
      rw [integral_sub ((int_bd (mG N) (bG N)).const_mul η) (integrable_const _), integral_const_mul]; simp [mean]
    rw [← h2]; exact h1
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at s1
  rw [s2] at s3
  have h9 := s3.trans s1
  change _ - ∑ t ∈ range N, mean μ q π (t + 1) (g t) ≤ _
  set a := ∑ t ∈ range N, mean μ q (instead π ν t) (t + 1) (g t)
  set b := ∑ t ∈ range N, mean μ q π (t + 1) (g t)
  set v := ∑ t ∈ range N, mean μ q π (t + 1) fun h => X t h ^ 2 / Q t (h.1, h.2.1)
  set kl := ∫ c, ρ c * Real.log (ρ c) ∂P
  change a - b ≤ kl / η + η * D * v
  have h10 : η * (a - b) ≤ η * (kl / η + η * D * v) := by
    have : η * (kl / η + η * D * v) = kl + η ^ 2 * (D * v) := by field_simp
    rw [this]; linarith
  exact le_of_mul_le_mul_left h10 hη0
/-- `one_life_rate` in the same way: the step has room when claims are good. -/
theorem one_life_rate_small {μ : Measure (Θ × S)} {q : World Θ S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] {N : ℕ} {s J : ℝ} (hs0 : 0 < s) (hJ0 : 0 < J) (hND : 0 < N * D)
    (hηJ : η = √(J / (N * D)) / s) (hη1 : η * (D / γ * E) ≤ 1) (bE' : ∀ t h, |g t h - m t (h.1, h.2.1)| ≤ E)
    (hs : ∀ t (x : Θ × Past S A O t) (a : A), ∫⁻ o, ENNReal.ofReal ((g t (x.2, (a, o)) - m t (x.2, a)) ^ 2) ∂q t (x, a) ≤ ENNReal.ofReal (s ^ 2))
    {ρ : C → ℝ} (mρ : Measurable ρ) {L : ℝ} (ρ0 : ∀ c, 0 < ρ c) (ρL : ∀ c, |ρ c| ≤ L) (iK : Integrable (fun c => ρ c * Real.log (ρ c)) P) (ρ1 : ∫ c, ρ c ∂P = 1) (hJ : ∫ c, ρ c * Real.log (ρ c) ∂P ≤ J) :
    ∑ t ∈ range N, mean μ q (instead (learner P lam k m g η) (lam.withDensity fun z => ENNReal.ofReal (∫ c, ρ c * k (c, z) ∂P)) t) (t + 1) (g t) - worth μ q (learner P lam k m g η) g N ≤ 2 * s * √(N * D * J) := by
  have r0 : 0 < √(J / (N * D)) := Real.sqrt_pos.2 (div_pos hJ0 hND)
  have hη0 : 0 < η := hηJ ▸ div_pos r0 hs0
  refine (one_life_small F mm bm mg bg hη hη0 hη1 bE' mρ ρ0 ρL iK ρ1 N).trans ?_
  have hM : ∀ t, IsMarkovKernel (learner P lam k m g η t) := learner_markov F mm bm mg bg hη
  have h0 : ∀ t, mean μ q (learner P lam k m g η) (t + 1) (fun h => (g t h - m t (h.1, h.2.1)) ^ 2 / law P lam k m g η t (h.1, h.2.1)) ≤ s ^ 2 := fun t => by
    obtain ⟨mQ, bQ, -⟩ := law_ok (P := P) F mm bm mg bg hη t
    exact spread (X := fun h : Past S A O (t + 1) => g t h - m t (h.1, h.2.1)) (sq_nonneg s) mQ (fun y => F.pos.trans_le (bQ y).1) (learner_eq F mm bm mg bg hη t) ((mg t).sub ((mm t).comp (by fun_prop))) (hs t)
  have h1 := sum_le_sum fun t (_ : t ∈ range N) => h0 t
  rw [sum_const, card_range, nsmul_eq_mul] at h1
  have N0 : 0 < (N : ℝ) := (Nat.cast_nonneg N).lt_of_ne fun h => by rw [← h, zero_mul] at hND; exact hND.false
  have D0 : 0 < D := pos_of_mul_pos_right hND N0.le |>.trans_le le_rfl
  have h2 : √(N * D * J) = √(J / (N * D)) * (N * D) := by
    rw [show N * D * J = J / (N * D) * (N * D) ^ 2 by field_simp, Real.sqrt_mul (div_pos hJ0 hND).le, Real.sqrt_sq hND.le]
  have h3 : J = √(J / (N * D)) ^ 2 * (N * D) := by rw [Real.sq_sqrt (div_pos hJ0 hND).le]; field_simp
  calc _ ≤ J / η + η * D * (N * s ^ 2) := add_le_add (div_le_div_of_nonneg_right hJ hη0.le) (mul_le_mul_of_nonneg_left h1 (mul_pos hη0 D0).le)
    _ = 2 * s * √(N * D * J) := by
      rw [h2, hηJ]
      set w := √(J / (N * D))
      rw [h3]; field_simp; ring
end Learner
end DrawLaw
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.DrawLaw.one_life_small
#print axioms Bamdp.WholeLife.DrawLaw.one_life_rate_small
