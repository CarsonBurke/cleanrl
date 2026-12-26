import BamdpSmallSteps
import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# What the hypotheses of `BamdpWholeLife` and `BamdpSmallSteps` let in

* `any_claim_empty`: the conclusion of `any_claim`, word for word, from nothing but `q₀ = q₁ = q`. The ratio in it is not tied to the two policies, so `ρ = 1` will do and `hidden` is 0.
* `any_claim_tied`: the statement that was meant. The two worlds are worlds, and what stands for `hidden` is the chance itself.
* `tilt_dirac`: a policy without noise has `Tilt` to itself only.
* `gauss_shift`: no shift of the mean of a Gaussian keeps the ratio bounded. So `step`, `small_steps` and `kept` hold for no such step, neither of the noise on an act nor of a draw.
* `mean_surprise`: the `d` of `step` exists for all bounded claims, so `hdm` assumes nothing.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Review

universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]

/-- The conclusion of `any_claim` for any two policies, any pay and any `b`. No hypothesis of `any_claim` is used. -/
theorem any_claim_empty (π π' : Policy S A O) [∀ t, IsMarkovKernel (π t)] (g : ∀ t, Past S A O (t + 1) → ℝ≥0∞) (b : ℕ → ℝ≥0∞) :
    ∃ ρ : ∀ t, Past S A O t × A → ℝ≥0∞, ∀ (μ : Measure (Θ × S)) (q : World Θ S A O) (N : ℕ), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) →
      ∃ q₀ q₁ : World Θ S A O, (∀ t, life μ q₀ π t = life μ q π t ∧ life μ q₁ π t = life μ q π t) ∧
        ∀ c : ℝ≥0∞, ∑ t ∈ Finset.range N, b t * hidden μ q π ρ t ≤ (pay μ q₁ π' g N - c) + (c - pay μ q₀ π' g N) := by
  refine ⟨fun _ _ => 1, fun μ q N hμ hq => ⟨q, q, fun t => ⟨rfl, rfl⟩, fun c => ?_⟩⟩
  have h : ∀ t, hidden μ q π (fun _ _ => 1) t = 0 := fun t => by
    have := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    simp [hidden, ratio_one]
  simp [h]

/-- It is the conclusion of `any_claim`, to the letter. -/
example [StandardBorelSpace A] (π π' : Policy S A O) [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] {g : ∀ t, Past S A O (t + 1) → ℝ≥0∞} {b : ℕ → ℝ≥0∞} {lo hi : O} (hbt : ∀ t, b t ≠ ⊤)
    (hg : ∀ t, Measurable (g t)) (hb : ∀ t h, g t h ≤ b t) (hlo : ∀ t p a, g t (p, (a, lo)) = 0) (hhi : ∀ t p a, g t (p, (a, hi)) = b t) :
    type_of% (any_claim (Θ := Θ) π π' hbt hg hb hlo hhi) := any_claim_empty π π' g b

/-- **What `any_claim` should say.** `U` is what `π` never does. The gap is the largest pay at `t` times the chance that `π'` has by then done something in `U`, in the world `q` itself, and `q₀`, `q₁` are laws. -/
theorem any_claim_tied [StandardBorelSpace A] (π π' : Policy S A O) [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] :
    ∃ U : ∀ t, Set (Past S A O t × A), (∀ t, MeasurableSet (U t)) ∧ (∀ t p, π t p {a | (p, a) ∈ U t} = 0) ∧ (∀ t p, (π' t p).restrict {a | (p, a) ∈ U t}ᶜ ≪ π t p) ∧
      ∀ {g : ∀ t, Past S A O (t + 1) → ℝ≥0∞} {b : ℕ → ℝ≥0∞} {lo hi : O}, (∀ t, b t ≠ ⊤) → (∀ t, Measurable (g t)) → (∀ t h, g t h ≤ b t) → (∀ t p a, g t (p, (a, lo)) = 0) → (∀ t p a, g t (p, (a, hi)) = b t) →
      ∀ (μ : Measure (Θ × S)) (q : World Θ S A O) (N : ℕ), IsProbabilityMeasure μ → (∀ t, IsMarkovKernel (q t)) →
      ∃ q₀ q₁ : World Θ S A O, (∀ t, IsMarkovKernel (q₀ t)) ∧ (∀ t, IsMarkovKernel (q₁ t)) ∧ (∀ t, life μ q₀ π t = life μ q π t ∧ life μ q₁ π t = life μ q π t) ∧
        ∀ c : ℝ≥0∞, ∑ t ∈ Finset.range N, b t * life μ q π' (t + 1) (Prod.snd ⁻¹' Gone U (t + 1)) ≤ (pay μ q₁ π' g N - c) + (c - pay μ q₀ π' g N) := by
  obtain ⟨ρ, U, P⟩ := parts_exist π π'
  refine ⟨U, P.Um, P.never, fun t p => by rw [P.rest]; exact withDensity_absolutelyContinuous _ _, fun {g b lo hi} hbt hg hb hlo hhi μ q N _ _ => ?_⟩
  refine ⟨other q P.Um lo, other q P.Um hi, inferInstance, inferInstance, fun t => ⟨same_lives P (other_off P.Um lo) t, same_lives P (other_off P.Um hi) t⟩, fun c => le_trans ?_ tsub_le_tsub_add_tsub⟩
  have h2 : pay μ (other q P.Um lo) π' g N = ∑ t ∈ Finset.range N, shown μ q π ρ g t := by rw [pay_other P (c := fun _ => 0) hlo hg]; simp
  have hf : ∑ t ∈ Finset.range N, shown μ q π ρ g t ≠ ⊤ := ENNReal.sum_ne_top.2 fun t _ => by
    have := life_prob (μ := μ) (q := q) (π := π') (t + 1)
    have h4 : ∫⁻ x, g t x.2 ∂life μ q π' (t + 1) ≤ ∫⁻ _, b t ∂life μ q π' (t + 1) := lintegral_mono fun x => hb t _
    rw [lintegral_const, measure_univ, mul_one, cut (q := q) P (fun _ _ _ => rfl) hg] at h4
    exact ne_top_of_le_ne_top (hbt t) (le_self_add.trans h4)
  rw [h2, pay_other P hhi hg, Finset.sum_add_distrib, ENNReal.add_sub_cancel_left hf]
  exact Finset.sum_le_sum fun t _ => by rw [gone_mass P (q := q) (fun _ _ _ => rfl)]

/-- **A policy without noise has `Tilt` to itself only**: where `π` does `a` for certain, so does `π'`. -/
theorem tilt_dirac {π π' : Policy S A O} [∀ t, IsMarkovKernel (π' t)] {ρ : ∀ t, Past S A O t × A → ℝ} (T : Tilt π π' ρ) {t : ℕ} {p : Past S A O t} {a : A} (h : π t p = Measure.dirac a) : π' t p = π t p := by
  have hm : Measurable fun x => ENNReal.ofReal (ρ t (p, x)) := ((T.meas t).comp measurable_prodMk_left).ennreal_ofReal
  have h1 : (π t p).withDensity (fun x => ENNReal.ofReal (ρ t (p, x))) = ENNReal.ofReal (ρ t (p, a)) • π t p := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    rw [lintegral_withDensity_eq_lintegral_mul _ hm hf, h, lintegral_dirac' _ (hm.mul hf), lintegral_smul_measure, lintegral_dirac' _ hf]; rfl
  have h2 : π' t p Set.univ = 1 := measure_univ
  rw [T.eq, h1] at h2 ⊢
  have h3 : π t p Set.univ = 1 := by rw [h]; simp
  rw [smul_apply, h3, smul_eq_mul, mul_one] at h2
  rw [h2, one_smul]

/-- **No step of the mean of a Gaussian has a bounded ratio.** -/
theorem gauss_shift {m₀ m₁ : ℝ} {v : NNReal} (hv : v ≠ 0) (hm : m₀ ≠ m₁) {ρ : ℝ → ℝ} (hρ : Measurable ρ) (h : gaussianReal m₁ v = (gaussianReal m₀ v).withDensity fun a => ENNReal.ofReal (ρ a)) (B : ℝ) : ¬ ∀ a, ρ a ≤ B := by
  intro hB
  have hv0 : (0 : ℝ) < v := by positivity
  rw [gaussianReal_of_var_ne_zero _ hv, gaussianReal_of_var_ne_zero _ hv, ← withDensity_mul _ (measurable_gaussianPDF _ _) hρ.ennreal_ofReal] at h
  have h1 := (withDensity_eq_iff_of_sigmaFinite (measurable_gaussianPDF _ _).aemeasurable ((measurable_gaussianPDF _ _).mul hρ.ennreal_ofReal).aemeasurable).1 h
  -- where the ratio is above `B`
  set s : Set ℝ := {a | max B 1 * gaussianPDFReal m₀ v a < gaussianPDFReal m₁ v a} with hs
  have h2 : volume s = 0 := by
    refine measure_mono_null (fun a ha => ?_) h1
    simp only [hs, Set.mem_ofPred_eq] at ha
    simp only [Set.mem_compl_iff, Set.mem_ofPred_eq, Pi.mul_apply, gaussianPDF]
    intro h3
    rw [← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _)] at h3
    have h4 : 0 < gaussianPDFReal m₁ v a := gaussianPDFReal_pos _ _ _ hv
    have h5 := gaussianPDFReal_pos m₀ v a hv
    have h6 : ENNReal.ofReal (gaussianPDFReal m₀ v a * ρ a) ≤ ENNReal.ofReal (max B 1 * gaussianPDFReal m₀ v a) := ENNReal.ofReal_le_ofReal (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right ((hB a).trans (le_max_left _ _)) h5.le)
    exact absurd (h3.trans_le h6) (not_le.2 ((ENNReal.ofReal_lt_ofReal_iff h4).2 ha))
  have ho : IsOpen s := isOpen_lt (by unfold gaussianPDFReal; fun_prop) (by unfold gaussianPDFReal; fun_prop)
  have hne : s.Nonempty := by
    have hB1 : 0 < max B 1 := lt_max_of_lt_right one_pos
    refine ⟨(m₀ + m₁) / 2 + (v * (Real.log (max B 1) + 1)) / (m₁ - m₀), ?_⟩
    have hd : m₁ - m₀ ≠ 0 := sub_ne_zero.2 hm.symm
    simp only [hs, Set.mem_ofPred_eq, gaussianPDFReal]
    rw [mul_left_comm]
    refine mul_lt_mul_of_pos_left ?_ (by positivity)
    rw [← Real.exp_log hB1, ← Real.exp_add, Real.exp_lt_exp, Real.log_exp, ← sub_pos]
    have : ∀ L : ℝ, -((m₀ + m₁) / 2 + v * (L + 1) / (m₁ - m₀) - m₁) ^ 2 / (2 * v) - (L + -((m₀ + m₁) / 2 + v * (L + 1) / (m₁ - m₀) - m₀) ^ 2 / (2 * v)) = 1 := fun L => by field_simp; ring
    rw [this]; exact one_pos
  exact (ho.measure_pos volume hne).ne' h2

variable {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)]

/-- The `d` that `step` asks for exists, for all bounded claims in any world. -/
theorem mean_surprise {g : ∀ t, Past S A O (t + 1) → ℝ} {V : ∀ t, Past S A O t → ℝ} {D : ℝ} (hg : ∀ t, Measurable (g t)) (hV : ∀ t, Measurable (V t)) (hD0 : 0 ≤ D) (hD : ∀ t h, |drop g V t h| ≤ D) :
    ∃ d : ∀ t, Past S A O t → ℝ, (∀ t, Measurable (d t)) ∧ (∀ t p, |d t p| ≤ D) ∧ ∀ t (φ : Past S A O t → ℝ) (B : ℝ), Measurable φ → (∀ p, |φ p| ≤ B) → mean μ q π (t + 1) (fun h => φ h.1 * drop g V t h) = mean μ q π t fun p => φ p * d t p := by
  have h : ∀ t, ∃ a : Past S A O t → ℝ, Measurable a ∧ (∀ y, |a y| ≤ D) ∧ ∀ (φ : Past S A O t → ℝ) (B : ℝ), Measurable φ → (∀ y, |φ y| ≤ B) → mean μ q π (t + 1) (fun h => φ h.1 * drop g V t h) = mean μ q π (t + 1) fun h => φ h.1 * a h.1 := fun t => by
    have := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    exact given (life μ q π (t + 1)) (p := fun x => x.2.1) ((past_meas t).comp measurable_snd) (F := fun x => drop g V t x.2) ((drop_meas hg hV t).comp measurable_snd) hD0 fun x => hD t x.2
  choose d md bd hd using h
  exact ⟨d, md, bd, fun t φ B mφ hφ => (hd t φ B mφ hφ).trans (mean_past (f := fun p => φ p * d t p) (mφ.mul (md t)))⟩

end Review
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Review.any_claim_empty
#print axioms Bamdp.WholeLife.Review.any_claim_tied
#print axioms Bamdp.WholeLife.Review.tilt_dirac
#print axioms Bamdp.WholeLife.Review.gauss_shift
#print axioms Bamdp.WholeLife.Review.mean_surprise
