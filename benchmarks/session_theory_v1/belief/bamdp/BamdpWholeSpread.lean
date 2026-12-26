import BamdpSmallSteps
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Kernel.Composition.IntegralCompProd

/-!
# What a small step guarantees, with the spread of the pay in place of its bound

`step` counts how far the ratio so far is from 1 by its largest value, `(1 + κ) ^ t - 1`, and the surprise by its bound. The ratio is a fair game, though, so in the mean square its changes add up as squares.

* `spread`: the gain of any step is what the own lives say in the first order, `mean ((sum over the acts of ratio - 1) * pay of the life)`, up to `√(∏ (1 + v t) - 1 - ∑ v t)` times the spread of the pay of the life. `v t` bounds the mean square of `ratio - 1` at act `t` given the past, 0 where nothing changes. The ratio need not be bounded: `gauss_chi` has `v` for a shift of a Gaussian, `exp (δ² / s²) - 1`.
* `few`: if only `n` of the acts change, by at most the share `κ`, at most `n κ²` times the spread. In `small_steps` it is `κ² N³ K` instead. With `n = 1` nothing is left (`spread` with one `v`), as in `kept`.
* `step_rms`: the like of `step`. An error of the claims at `t` counts `κ √t` times its root mean square, not `κ t` times.
* The order is right (by hand). Fair coins as acts, `ratio = 1 + κ a`, and pay `(∑ a)² - N` at the end: the second order term is `κ² N (N - 1)`, and `spread` allows for the same and terms in `κ³`.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Review

/-- Cauchy and Schwarz for two functions. -/
lemma cs {X : Type*} [MeasurableSpace X] {P : Measure X} {f g : X → ℝ} (hf : MemLp f 2 P) (hg : MemLp g 2 P) : |∫ x, f x * g x ∂P| ≤ √(∫ x, f x ^ 2 ∂P) * √(∫ x, g x ^ 2 ∂P) := by
  have i1 := hf.integrable_sq
  have i2 := hg.integrable_sq
  have i3 : Integrable (fun x => f x * g x) P := hf.integrable_mul hg
  have h := discrim_le_zero (a := ∫ x, g x ^ 2 ∂P) (b := 2 * ∫ x, f x * g x ∂P) (c := ∫ x, f x ^ 2 ∂P) fun l => by
    have h1 : ∫ x, (f x + l * g x) ^ 2 ∂P = (∫ x, g x ^ 2 ∂P) * (l * l) + 2 * (∫ x, f x * g x ∂P) * l + ∫ x, f x ^ 2 ∂P := by
      have h2 : ∀ x, (f x + l * g x) ^ 2 = l * l * g x ^ 2 + 2 * l * (f x * g x) + f x ^ 2 := fun x => by ring
      have j1 : Integrable (fun x => l * l * g x ^ 2) P := i2.const_mul _
      have j2 : Integrable (fun x => 2 * l * (f x * g x)) P := i3.const_mul _
      have j3 : Integrable (fun x => l * l * g x ^ 2 + 2 * l * (f x * g x)) P := j1.add j2
      simp only [h2]
      rw [integral_add j3 i1, integral_add j1 j2, integral_const_mul, integral_const_mul]; ring
    rw [← h1]; exact integral_nonneg fun x => sq_nonneg _
  rw [discrim] at h
  rw [← Real.sqrt_mul (integral_nonneg fun x => sq_nonneg _)]
  exact Real.abs_le_sqrt (by nlinarith)

universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q : World Θ S A O} {π π' : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)]
  {ρ : ∀ t, Past S A O t × A → ℝ} {N : ℕ} {K C κ : ℝ} {v : ℕ → ℝ}

/-- The ratio of a policy to another has mean 1 over the acts of the other. -/
lemma rho_one (T : Tilt π π' ρ) (t : ℕ) (p : Past S A O t) : Integrable (fun a => ρ t (p, a)) (π t p) ∧ ∫ a, ρ t (p, a) ∂π t p = 1 := by
  have hm : Measurable fun a => ρ t (p, a) := (T.meas t).comp measurable_prodMk_left
  have h1 : ∫⁻ a, ENNReal.ofReal (ρ t (p, a)) ∂π t p = 1 := by
    have h : π' t p Set.univ = 1 := measure_univ
    rwa [T.eq, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at h
  have hi : Integrable (fun a => ρ t (p, a)) (π t p) := (lintegral_ofReal_ne_top_iff_integrable hm.aestronglyMeasurable (Filter.Eventually.of_forall fun a => T.nonneg _ _)).1 (by rw [h1]; exact ENNReal.one_ne_top)
  exact ⟨hi, by rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun a => T.nonneg _ _) hm.aestronglyMeasurable, h1, ENNReal.toReal_one]⟩

lemma past_pres (t : ℕ) : MeasurePreserving (fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1)) (life μ q π (t + 1)) (life μ q π t) := by
  have hp : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := Measurable.prodMk measurable_fst ((past_meas t).comp measurable_snd)
  refine ⟨hp, Measure.ext_of_lintegral _ fun f hf => ?_⟩
  have hfp : Measurable fun x : Θ × Past S A O (t + 1) => f (x.1, x.2.1) := hf.comp hp
  rw [lintegral_map hf hp, lint_succ t hfp]; simp

lemma act_pres (t : ℕ) : MeasurePreserving (fun x : Θ × Past S A O (t + 1) => ((x.1, x.2.1), x.2.2.1)) (life μ q π (t + 1)) (life μ q π t ⊗ₘ (π t).comap Prod.snd measurable_snd) := by
  have hp : Measurable fun x : Θ × Past S A O (t + 1) => ((x.1, x.2.1), x.2.2.1) := Measurable.prodMk (Measurable.prodMk measurable_fst ((past_meas t).comp measurable_snd)) (measurable_snd.comp ((act_meas t).comp measurable_snd))
  refine ⟨hp, Measure.ext_of_lintegral _ fun f hf => ?_⟩
  have hfp : Measurable fun x : Θ × Past S A O (t + 1) => f ((x.1, x.2.1), x.2.2.1) := hf.comp hp
  have := life_prob (μ := μ) (q := q) (π := π) t
  rw [lintegral_map hf hp, lint_succ t hfp, Measure.lintegral_compProd hf]
  simp [Kernel.comap_apply]

/-- In the mean over the own lives the ratio of an act is 1, whatever came before. -/
lemma zero_mean (T : Tilt π π' ρ) {t : ℕ} {φ : Past S A O t → ℝ} (mφ : Measurable φ) (h : Integrable (fun x : Θ × Past S A O (t + 1) => φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1)) (life μ q π (t + 1))) :
    mean μ q π (t + 1) (fun h => φ h.1 * (ρ t (h.1, h.2.1) - 1)) = 0 := by
  have := life_prob (μ := μ) (q := q) (π := π) t
  have j := act_pres (μ := μ) (q := q) (π := π) t
  set F : (Θ × Past S A O t) × A → ℝ := fun y => φ y.1.2 * (ρ t (y.1.2, y.2) - 1)
  have mF : Measurable F := (mφ.comp (measurable_snd.comp measurable_fst)).mul (((T.meas t).comp (Measurable.prodMk (measurable_snd.comp measurable_fst) measurable_snd)).sub_const 1)
  have iF : Integrable F (life μ q π t ⊗ₘ (π t).comap Prod.snd measurable_snd) := (j.integrable_comp mF.aestronglyMeasurable).1 h
  have h1 := integral_map (μ := life μ q π (t + 1)) j.measurable.aemeasurable (f := F) mF.aestronglyMeasurable
  rw [j.map_eq, Measure.integral_compProd iF] at h1
  refine h1.symm.trans ?_
  have h2 : ∀ x : Θ × Past S A O t, ∫ a, F (x, a) ∂(π t) x.2 = 0 := fun x => by
    obtain ⟨i1, h3⟩ := rho_one T t x.2
    change ∫ a, φ x.2 * (ρ t (x.2, a) - 1) ∂π t x.2 = 0
    rw [integral_const_mul, integral_sub i1 (integrable_const _), h3]; simp
  simp only [Kernel.comap_apply, h2, integral_zero]

lemma mem_past {t : ℕ} {φ : Past S A O t → ℝ} (h : MemLp (fun x : Θ × Past S A O t => φ x.2) 2 (life μ q π t)) : MemLp (fun x : Θ × Past S A O (t + 1) => φ x.2.1) 2 (life μ q π (t + 1)) := h.comp_measurePreserving (past_pres t)

/-- The mean square of `ratio - 1` given the past. -/
def Within (π : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ) (v : ℕ → ℝ) : Prop := ∀ t p, ∫⁻ a, ENNReal.ofReal ((ρ t (p, a) - 1) ^ 2) ∂π t p ≤ ENNReal.ofReal (v t)

lemma sq_act (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) {t : ℕ} {φ : Past S A O t → ℝ} (mφ : Measurable φ) (h : MemLp (fun x : Θ × Past S A O t => φ x.2) 2 (life μ q π t)) :
    MemLp (fun x : Θ × Past S A O (t + 1) => φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1)) 2 (life μ q π (t + 1)) ∧
      mean μ q π (t + 1) (fun h => (φ h.1 * (ρ t (h.1, h.2.1) - 1)) ^ 2) ≤ v t * mean μ q π t fun p => φ p ^ 2 := by
  have i := h.integrable_sq
  have mf : Measurable fun x : Θ × Past S A O (t + 1) => φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1) := (mφ.comp ((past_meas t).comp measurable_snd)).mul (((T.meas t).comp ((act_meas t).comp measurable_snd)).sub_const 1)
  have m2 : Measurable fun x : Θ × Past S A O t => ENNReal.ofReal (φ x.2 ^ 2) := ((mφ.comp measurable_snd).pow_const 2).ennreal_ofReal
  have h1 : ∫⁻ x, ENNReal.ofReal ((φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1)) ^ 2) ∂life μ q π (t + 1) ≤ ENNReal.ofReal (v t * mean μ q π t fun p => φ p ^ 2) := by
    rw [lint_succ t (f := fun x => ENNReal.ofReal ((φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1)) ^ 2)) (mf.pow_const 2).ennreal_ofReal, ENNReal.ofReal_mul (hv0 t), mean, ofReal_integral_eq_lintegral_ofReal i (Filter.Eventually.of_forall fun x => sq_nonneg _), ← lintegral_const_mul _ m2]
    refine lintegral_mono fun x => ?_
    simp only [lintegral_const, measure_univ, mul_one, mul_pow]
    have m3 : Measurable fun a => ENNReal.ofReal ((ρ t (x.2, a) - 1) ^ 2) := ((((T.meas t).comp measurable_prodMk_left).sub_const 1).pow_const 2).ennreal_ofReal
    rw [lintegral_congr fun a => ENNReal.ofReal_mul (sq_nonneg (φ x.2)), lintegral_const_mul _ m3, mul_comm]
    exact mul_le_mul_left (hv t x.2) _
  have i2 : Integrable (fun x : Θ × Past S A O (t + 1) => (φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1)) ^ 2) (life μ q π (t + 1)) :=
    (lintegral_ofReal_ne_top_iff_integrable (mf.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun x => sq_nonneg _)).1 (ne_top_of_le_ne_top ENNReal.ofReal_ne_top h1)
  refine ⟨(memLp_two_iff_integrable_sq mf.aestronglyMeasurable).2 i2, ?_⟩
  rw [← ofReal_integral_eq_lintegral_ofReal i2 (Filter.Eventually.of_forall fun x => sq_nonneg _)] at h1
  exact (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (hv0 t) (integral_nonneg fun x => sq_nonneg _))).1 h1

/-- One more fair change: the squares add up. -/
lemma sq_add (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) {t : ℕ} {φ ψ : Past S A O t → ℝ} (mφ : Measurable φ) (mψ : Measurable ψ)
    (h : MemLp (fun x : Θ × Past S A O t => φ x.2) 2 (life μ q π t)) (h' : MemLp (fun x : Θ × Past S A O t => ψ x.2) 2 (life μ q π t)) :
    MemLp (fun x : Θ × Past S A O (t + 1) => ψ x.2.1 + φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1)) 2 (life μ q π (t + 1)) ∧
      mean μ q π (t + 1) (fun h => (ψ h.1 + φ h.1 * (ρ t (h.1, h.2.1) - 1)) ^ 2) ≤ (mean μ q π t fun p => ψ p ^ 2) + v t * mean μ q π t fun p => φ p ^ 2 := by
  obtain ⟨h1, h2⟩ := sq_act (μ := μ) (q := q) T hv0 hv mφ h
  have h3 := mem_past h'
  have i3 : Integrable (fun x : Θ × Past S A O (t + 1) => ψ x.2.1 * (φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1))) (life μ q π (t + 1)) := h3.integrable_mul h1
  have h4 : mean μ q π (t + 1) (fun h => ψ h.1 * φ h.1 * (ρ t (h.1, h.2.1) - 1)) = 0 := zero_mean T (φ := fun p => ψ p * φ p) (mψ.mul mφ) (by simpa only [mul_assoc] using i3)
  refine ⟨h3.add h1, ?_⟩
  have h5 : (fun h : Past S A O (t + 1) => (ψ h.1 + φ h.1 * (ρ t (h.1, h.2.1) - 1)) ^ 2) = fun h => (ψ h.1 ^ 2 + 2 * (ψ h.1 * φ h.1 * (ρ t (h.1, h.2.1) - 1))) + (φ h.1 * (ρ t (h.1, h.2.1) - 1)) ^ 2 := by funext h; ring
  have i4 : Integrable (fun x : Θ × Past S A O (t + 1) => 2 * (ψ x.2.1 * φ x.2.1 * (ρ t (x.2.1, x.2.2.1) - 1))) (life μ q π (t + 1)) := by simpa only [mul_assoc] using i3.const_mul 2
  rw [h5, mean_add (a := fun h : Past S A O (t + 1) => ψ h.1 ^ 2 + 2 * (ψ h.1 * φ h.1 * (ρ t (h.1, h.2.1) - 1))) (h3.integrable_sq.add i4) h1.integrable_sq, mean_add (a := fun h : Past S A O (t + 1) => ψ h.1 ^ 2) h3.integrable_sq i4]
  have h6 : mean μ q π (t + 1) (fun h => 2 * (ψ h.1 * φ h.1 * (ρ t (h.1, h.2.1) - 1))) = 0 := by rw [mean, integral_const_mul]; exact mul_eq_zero_of_right _ h4
  rw [h6, add_zero, mean_past (f := fun p => ψ p ^ 2) (mψ.pow_const 2)]
  exact add_le_add le_rfl h2

/-- What the step says of the past in the first order: the sum of `ratio - 1`. -/
def lin (ρ : ∀ t, Past S A O t × A → ℝ) : ∀ t, Past S A O t → ℝ
  | 0, _ => 0
  | t + 1, h => lin ρ t h.1 + 1 * (ρ t (h.1, h.2.1) - 1)

lemma lin_meas (h : ∀ t, Measurable (ρ t)) : ∀ t, Measurable (lin ρ t)
  | 0 => measurable_const
  | t + 1 => ((lin_meas h t).comp (past_meas t)).add ((((h t).comp (act_meas t)).sub_const 1).const_mul 1)

lemma one_mem (t : ℕ) : MemLp (fun _ : Θ × Past S A O t => (1 : ℝ)) 2 (life μ q π t) := by
  have := life_prob (μ := μ) (q := q) (π := π) t; exact memLp_const 1

lemma lin_sq (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) : ∀ t, MemLp (fun x : Θ × Past S A O t => lin ρ t x.2) 2 (life μ q π t) ∧ mean μ q π t (fun p => lin ρ t p ^ 2) ≤ ∑ s ∈ range t, v s
  | 0 => ⟨by have := life_prob (μ := μ) (q := q) (π := π) 0; exact memLp_const 0, by simp [lin, mean]⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := lin_sq T hv0 hv t
    have h3 := sq_add (μ := μ) (q := q) T hv0 hv (φ := fun _ => 1) measurable_const (lin_meas T.meas t) (one_mem t) h1
    have := life_prob (μ := μ) (q := q) (π := π) t
    refine ⟨h3.1, h3.2.trans ?_⟩
    rw [sum_range_succ]
    exact add_le_add h2 (by simp [mean])

lemma rat_sq (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) : ∀ t, MemLp (fun x : Θ × Past S A O t => rat ρ t x.2) 2 (life μ q π t) ∧ mean μ q π t (fun p => rat ρ t p ^ 2) ≤ ∏ s ∈ range t, (1 + v s)
  | 0 => ⟨by have := life_prob (μ := μ) (q := q) (π := π) 0; exact memLp_const 1, by have := life_prob (μ := μ) (q := q) (π := π) 0; simp [rat, mean]⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := rat_sq T hv0 hv t
    have h3 := sq_add (μ := μ) (q := q) T hv0 hv (rat_meas T.meas t) (rat_meas T.meas t) h1 h1
    have e : ∀ h : Past S A O (t + 1), rat ρ t h.1 + rat ρ t h.1 * (ρ t (h.1, h.2.1) - 1) = rat ρ (t + 1) h := fun h => by rw [rat]; ring
    simp only [e] at h3
    refine ⟨h3.1, h3.2.trans ?_⟩
    rw [prod_range_succ]; nlinarith [hv0 t]

lemma rat_mean (T : Tilt π π' ρ) (t : ℕ) : mean μ q π t (rat ρ t) = 1 := by
  have h := mean_tilt (μ := μ) (q := q) T t fun _ => 1
  have := life_prob (μ := μ) (q := q) (π := π') t
  simpa [mean] using h.symm

lemma off_sq (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) (t : ℕ) : MemLp (fun x : Θ × Past S A O t => rat ρ t x.2 - 1) 2 (life μ q π t) ∧ mean μ q π t (fun p => (rat ρ t p - 1) ^ 2) ≤ ∏ s ∈ range t, (1 + v s) - 1 := by
  obtain ⟨h1, h2⟩ := rat_sq (μ := μ) (q := q) T hv0 hv t
  have hP := life_prob (μ := μ) (q := q) (π := π) t
  refine ⟨h1.sub (one_mem t), ?_⟩
  have i1 : Integrable (fun x : Θ × Past S A O t => rat ρ t x.2) (life μ q π t) := h1.integrable one_le_two
  have e : (fun p : Past S A O t => (rat ρ t p - 1) ^ 2) = fun p => rat ρ t p ^ 2 - (2 * rat ρ t p - 1) := by funext p; ring
  have h3 : mean μ q π t (fun p => 2 * rat ρ t p - 1) = 1 := by
    have h4 := rat_mean (μ := μ) (q := q) T t
    rw [mean] at h4 ⊢
    rw [integral_sub (i1.const_mul 2) (integrable_const _), integral_const_mul, h4]; simp; norm_num
  rw [e, mean_sub (b := fun p : Past S A O t => 2 * rat ρ t p - 1) h1.integrable_sq ((i1.const_mul 2).sub (integrable_const _)), h3]
  linarith

/-- What is left of the ratio after its first order. -/
def rest (ρ : ∀ t, Past S A O t × A → ℝ) (t : ℕ) (p : Past S A O t) : ℝ := rat ρ t p - 1 - lin ρ t p

lemma rest_succ (t : ℕ) (h : Past S A O (t + 1)) : rest ρ (t + 1) h = rest ρ t h.1 + (rat ρ t h.1 - 1) * (ρ t (h.1, h.2.1) - 1) := by rw [rest, rest, rat, lin]; ring

lemma rest_meas (h : ∀ t, Measurable (ρ t)) (t : ℕ) : Measurable (rest ρ t) := ((rat_meas h t).sub_const 1).sub (lin_meas h t)

lemma rest_sq (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) : ∀ t, MemLp (fun x : Θ × Past S A O t => rest ρ t x.2) 2 (life μ q π t) ∧ mean μ q π t (fun p => rest ρ t p ^ 2) ≤ ∏ s ∈ range t, (1 + v s) - 1 - ∑ s ∈ range t, v s
  | 0 => ⟨by have := life_prob (μ := μ) (q := q) (π := π) 0; simp [rest, rat, lin], by simp [rest, rat, lin, mean]⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := rest_sq T hv0 hv t
    obtain ⟨h4, h5⟩ := off_sq (μ := μ) (q := q) T hv0 hv t
    have h3 := sq_add (μ := μ) (q := q) T hv0 hv ((rat_meas T.meas t).sub_const 1) (rest_meas T.meas t) h4 h1
    simp only [← rest_succ] at h3
    refine ⟨h3.1, h3.2.trans ?_⟩
    rw [prod_range_succ, sum_range_succ]; nlinarith [hv0 t]

/-- What was remembered at the start. -/
def beg : ∀ t, Past S A O t → S
  | 0, p => p
  | t + 1, h => beg t h.1

lemma beg_meas : ∀ t, Measurable (beg (S := S) (A := A) (O := O) t)
  | 0 => measurable_id
  | t + 1 => (beg_meas t).comp (past_meas t)

/-- What is left has mean 0, whatever was remembered at the start. -/
lemma rest_beg (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) {b : S → ℝ} (mb : Measurable b) (hb : ∀ s, |b s| ≤ C) : ∀ t, mean μ q π t (fun p => rest ρ t p * b (beg t p)) = 0
  | 0 => by simp [rest, rat, lin, mean]
  | t + 1 => by
    have hP := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    have mB : ∀ t, Measurable fun p : Past S A O t => b (beg t p) := fun t => mb.comp (beg_meas t)
    have B : MemLp (fun x : Θ × Past S A O (t + 1) => b (beg t x.2.1)) 2 (life μ q π (t + 1)) := MemLp.of_bound (((mB t).comp (past_meas t)).comp measurable_snd).aestronglyMeasurable C (Filter.Eventually.of_forall fun x => hb _)
    have i1 : Integrable (fun x : Θ × Past S A O (t + 1) => rest ρ t x.2.1 * b (beg t x.2.1)) (life μ q π (t + 1)) := (mem_past (rest_sq T hv0 hv t).1).integrable_mul B
    have i2 : Integrable (fun x : Θ × Past S A O (t + 1) => (rat ρ t x.2.1 - 1) * (ρ t (x.2.1, x.2.2.1) - 1) * b (beg t x.2.1)) (life μ q π (t + 1)) := (sq_act T hv0 hv ((rat_meas T.meas t).sub_const 1) (off_sq T hv0 hv t).1).1.integrable_mul B
    have i3 : Integrable (fun x : Θ × Past S A O (t + 1) => (rat ρ t x.2.1 - 1) * b (beg t x.2.1) * (ρ t (x.2.1, x.2.2.1) - 1)) (life μ q π (t + 1)) := i2.congr (Filter.Eventually.of_forall fun x => by ring)
    have e : (fun h : Past S A O (t + 1) => rest ρ (t + 1) h * b (beg (t + 1) h)) = fun h => rest ρ t h.1 * b (beg t h.1) + (rat ρ t h.1 - 1) * b (beg t h.1) * (ρ t (h.1, h.2.1) - 1) := by funext h; rw [rest_succ, beg]; ring
    rw [e, mean_add (a := fun h : Past S A O (t + 1) => rest ρ t h.1 * b (beg t h.1)) i1 i3, mean_past (f := fun p => rest ρ t p * b (beg t p)) ((rest_meas T.meas t).mul (mB t)), rest_beg T hv0 hv mb hb t,
      zero_mean T (φ := fun p => (rat ρ t p - 1) * b (beg t p)) (((rat_meas T.meas t).sub_const 1).mul (mB t)) i3, add_zero]

variable {g : ∀ t, Past S A O (t + 1) → ℝ} {V : ∀ t, Past S A O t → ℝ}

/-- The pay of a life. -/
def tot (g : ∀ t, Past S A O (t + 1) → ℝ) : ∀ t, Past S A O t → ℝ
  | 0, _ => 0
  | t + 1, h => tot g t h.1 + g t h

lemma tot_meas (hg : ∀ t, Measurable (g t)) : ∀ t, Measurable (tot g t)
  | 0 => measurable_const
  | t + 1 => ((tot_meas hg t).comp (past_meas t)).add (hg t)

lemma tot_bd (hgK : ∀ t h, |g t h| ≤ K) : ∀ t p, |tot g t p| ≤ t * K
  | 0, _ => by simp [tot]
  | t + 1, p => by rw [tot]; push_cast; rw [add_mul, one_mul]; exact (abs_add_le _ _).trans (add_le_add (tot_bd hgK t _) (hgK _ _))

lemma worth_tot (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) : ∀ N, worth μ q π g N = mean μ q π N (tot g N)
  | 0 => by simp [worth, tot, mean]
  | N + 1 => by
    rw [worth, sum_range_succ, ← worth, worth_tot hg hgK N, ← mean_past (tot_meas hg N)]
    exact (mean_add (a := fun h : Past S A O (N + 1) => tot g N h.1) (int_bd ((tot_meas hg N).comp (past_meas N)) fun p => tot_bd hgK N _) (int_bd (hg N) (hgK N))).symm

/-- The spread of the pay of the own lives around `b`, which may go by what was remembered at the start. -/
noncomputable def about (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (g : ∀ t, Past S A O (t + 1) → ℝ) (N : ℕ) (b : S → ℝ) : ℝ := √(mean μ q π N fun p => (tot g N p - b (beg N p)) ^ 2)

/-- **A step and what the own lives say of it in the first order.** No claims are needed. `v t` bounds the mean square of `ratio - 1` at act `t` given the past; the ratio itself may be without bound. The first order is the mean of (sum of `ratio - 1` over the acts) × (pay of the life). What is left is at most `√(∏ (1 + v t) - 1 - ∑ v t)`, about `(∑ v t) / √2`, times the spread of the pay around any `b`. If one act changes, nothing is left. -/
theorem spread (T : Tilt π π' ρ) (hv0 : ∀ t, 0 ≤ v t) (hv : Within π ρ v) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) {b : S → ℝ} (mb : Measurable b) (hb : ∀ s, |b s| ≤ C) (N : ℕ) :
    |worth μ q π' g N - worth μ q π g N - mean μ q π N (fun p => lin ρ N p * tot g N p)| ≤ √(∏ t ∈ range N, (1 + v t) - 1 - ∑ t ∈ range N, v t) * about μ q π g N b := by
  have hP := life_prob (μ := μ) (q := q) (π := π) N
  obtain ⟨r1, r2⟩ := rest_sq (μ := μ) (q := q) T hv0 hv N
  have l1 := (lin_sq (μ := μ) (q := q) T hv0 hv N).1
  have mB : Measurable fun p : Past S A O N => b (beg N p) := mb.comp (beg_meas N)
  have G1 : MemLp (fun x : Θ × Past S A O N => tot g N x.2) 2 (life μ q π N) := MemLp.of_bound ((tot_meas hg N).comp measurable_snd).aestronglyMeasurable (N * K) (Filter.Eventually.of_forall fun x => tot_bd hgK N _)
  have B1 : MemLp (fun x : Θ × Past S A O N => b (beg N x.2)) 2 (life μ q π N) := MemLp.of_bound (mB.comp measurable_snd).aestronglyMeasurable C (Filter.Eventually.of_forall fun x => hb _)
  have i1 : Integrable (fun x : Θ × Past S A O N => lin ρ N x.2 * tot g N x.2) (life μ q π N) := l1.integrable_mul G1
  have i2 : Integrable (fun x : Θ × Past S A O N => rest ρ N x.2 * tot g N x.2) (life μ q π N) := r1.integrable_mul G1
  have i3 : Integrable (fun x : Θ × Past S A O N => rest ρ N x.2 * b (beg N x.2)) (life μ q π N) := r1.integrable_mul B1
  have i4 : Integrable (fun x : Θ × Past S A O N => tot g N x.2) (life μ q π N) := G1.integrable one_le_two
  have e1 : (fun p : Past S A O N => rat ρ N p * tot g N p) = fun p => (tot g N p + lin ρ N p * tot g N p) + rest ρ N p * tot g N p := by funext p; rw [rest]; ring
  have e2 : mean μ q π N (fun p => rest ρ N p * (tot g N p - b (beg N p))) = mean μ q π N fun p => rest ρ N p * tot g N p := by
    have h1 := mean_sub (a := fun p : Past S A O N => rest ρ N p * tot g N p) (b := fun p : Past S A O N => rest ρ N p * b (beg N p)) i2 i3
    rw [rest_beg T hv0 hv mb hb N, sub_zero] at h1
    rw [← h1]; congr 1; funext p; ring
  rw [worth_tot hg hgK, worth_tot hg hgK, mean_tilt T, e1, mean_add (a := fun p : Past S A O N => tot g N p + lin ρ N p * tot g N p) (i4.add i1) i2, mean_add (a := tot g N) i4 i1, ← e2]
  have h1 := cs r1 (G1.sub B1)
  rw [show ∀ a b c : ℝ, a + b + c - a - b = c by intros; ring]
  refine h1.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt r2) (Real.sqrt_nonneg _))

/-- A bound on the ratio is one on the mean square. -/
lemma within_of (hκ : ∀ t y, |ρ t y - 1| ≤ κ) {D : Finset ℕ} (hD : ∀ t ∉ D, ∀ y, ρ t y = 1) : Within π ρ fun t => if t ∈ D then κ ^ 2 else 0 := fun t p => by
  by_cases h : t ∈ D
  · simp only [ite_eq_left h]
    calc _ ≤ ∫⁻ _, ENNReal.ofReal (κ ^ 2) ∂π t p := lintegral_mono fun a => ENNReal.ofReal_le_ofReal (sq_le_sq' (abs_le.1 (hκ t _)).1 (abs_le.1 (hκ t _)).2)
      _ = _ := by simp
  · simp [ite_eq_right h, hD t h]

lemma small_sqrt {n : ℕ} (h : n * κ ^ 2 ≤ 1) : √((1 + κ ^ 2) ^ n - 1 - n * κ ^ 2) ≤ n * κ ^ 2 := by
  have h0 : 0 ≤ (n : ℝ) * κ ^ 2 := by positivity
  refine Real.sqrt_le_iff.2 ⟨h0, ?_⟩
  have h1 : (1 + κ ^ 2) ^ n ≤ Real.exp (n * κ ^ 2) := by
    rw [mul_comm, mul_comm, Real.exp_natCast_mul]; exact pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (κ ^ 2)]) n
  have h2 := (abs_le.1 (Real.abs_exp_sub_one_sub_id_le (by rwa [abs_of_nonneg h0]))).2
  linarith

/-- **Few acts change.** If only the acts at the times in `D` change, `n` of them, and none by more than the share `κ`, the gain is what the own lives say in the first order, up to `n κ²` times the spread of the pay. The length of the life is not in it. -/
theorem few (T : Tilt π π' ρ) (hκ : ∀ t y, |ρ t y - 1| ≤ κ) {D : Finset ℕ} (hD : ∀ t ∉ D, ∀ y, ρ t y = 1) (hDN : D ⊆ range N) (hn : #D * κ ^ 2 ≤ 1) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) {b : S → ℝ} (mb : Measurable b) (hb : ∀ s, |b s| ≤ C) :
    |worth μ q π' g N - worth μ q π g N - mean μ q π N (fun p => lin ρ N p * tot g N p)| ≤ #D * κ ^ 2 * about μ q π g N b := by
  have h := spread (μ := μ) (q := q) T (fun t => by split_ifs <;> positivity) (within_of (π := π) hκ hD) hg hgK mb hb N
  refine h.trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
  have e1 : ∑ t ∈ range N, (if t ∈ D then κ ^ 2 else 0) = #D * κ ^ 2 := by rw [sum_ite_mem, inter_eq_right.2 hDN, sum_const, nsmul_eq_mul]
  have e2 : ∏ t ∈ range N, (1 + if t ∈ D then κ ^ 2 else 0) = (1 + κ ^ 2) ^ #D := by
    have : ∀ t, (1 + if t ∈ D then κ ^ 2 else 0) = if t ∈ D then 1 + κ ^ 2 else 1 := fun t => by split_ifs <;> simp
    simp only [this]; rw [prod_ite_mem, inter_eq_right.2 hDN, prod_const]
  rw [e1, e2]; exact small_sqrt hn

/-! ### By surprises -/

lemma lin_bd (hκ : ∀ t y, |ρ t y - 1| ≤ κ) : ∀ t p, |lin ρ t p| ≤ t * κ
  | 0, _ => by simp [lin]
  | t + 1, p => by rw [lin, one_mul]; push_cast; rw [add_mul, one_mul]; exact (abs_add_le _ _).trans (add_le_add (lin_bd hκ t _) (hκ _ _))

/-- The surprises so far. -/
def sofar (g : ∀ t, Past S A O (t + 1) → ℝ) (V : ∀ t, Past S A O t → ℝ) (t : ℕ) (p : Past S A O t) : ℝ := tot g t p + V t p - V 0 (beg t p)

/-- The first order, act by act, for any claims. -/
lemma first_order (T : Tilt π π' ρ) (hκ : ∀ t y, |ρ t y - 1| ≤ κ) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (V t)) (hVK : ∀ t h, |V t h| ≤ C) :
    ∀ n, mean μ q π n (fun p => lin ρ n p * sofar g V n p) = ∑ t ∈ range n, (mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) + mean μ q π (t + 1) fun h => lin ρ t h.1 * drop g V t h)
  | 0 => by simp [lin, mean]
  | n + 1 => by
    have mS : Measurable (sofar g V n) := ((tot_meas hg n).add (hV n)).sub ((hV 0).comp (beg_meas n))
    have bS : ∀ p, |sofar g V n p| ≤ n * K + C + C := fun p => (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (tot_bd hgK n p) (hVK _ _))) (hVK _ _))
    have mr : Measurable fun h : Past S A O (n + 1) => ρ n (h.1, h.2.1) - 1 := ((T.meas n).comp (act_meas n)).sub_const 1
    have ml := lin_meas T.meas n
    have md := drop_meas hg hV n
    have bd := drop_bd hgK hVK n
    have i1 : Integrable (fun x : Θ × Past S A O (n + 1) => lin ρ n x.2.1 * sofar g V n x.2.1) (life μ q π (n + 1)) := int_bd (f := fun h : Past S A O (n + 1) => lin ρ n h.1 * sofar g V n h.1) ((ml.mul mS).comp (past_meas n)) (K := n * κ * (n * K + C + C)) fun h => by rw [abs_mul]; exact mul_le_mul (lin_bd hκ _ _) (bS _) (abs_nonneg _) ((abs_nonneg _).trans (lin_bd hκ n h.1))
    have i2 : Integrable (fun x : Θ × Past S A O (n + 1) => sofar g V n x.2.1 * (ρ n (x.2.1, x.2.2.1) - 1)) (life μ q π (n + 1)) := int_bd (f := fun h : Past S A O (n + 1) => sofar g V n h.1 * (ρ n (h.1, h.2.1) - 1)) ((mS.comp (past_meas n)).mul mr) (K := (n * K + C + C) * κ) fun h => by rw [abs_mul]; exact mul_le_mul (bS _) (hκ _ _) (abs_nonneg _) ((abs_nonneg _).trans (bS h.1))
    have i3 : Integrable (fun x : Θ × Past S A O (n + 1) => (ρ n (x.2.1, x.2.2.1) - 1) * drop g V n x.2) (life μ q π (n + 1)) := int_bd (f := fun h : Past S A O (n + 1) => (ρ n (h.1, h.2.1) - 1) * drop g V n h) (mr.mul md) (K := κ * (K + C + C)) fun h => by rw [abs_mul]; exact mul_le_mul (hκ _ _) (bd _) (abs_nonneg _) ((abs_nonneg _).trans (hκ n (h.1, h.2.1)))
    have i4 : Integrable (fun x : Θ × Past S A O (n + 1) => lin ρ n x.2.1 * drop g V n x.2) (life μ q π (n + 1)) := int_bd (f := fun h : Past S A O (n + 1) => lin ρ n h.1 * drop g V n h) ((ml.comp (past_meas n)).mul md) (K := n * κ * (K + C + C)) fun h => by rw [abs_mul]; exact mul_le_mul (lin_bd hκ _ _) (bd _) (abs_nonneg _) ((abs_nonneg _).trans (lin_bd hκ n h.1))
    have e : (fun h : Past S A O (n + 1) => lin ρ (n + 1) h * sofar g V (n + 1) h) = fun h => (lin ρ n h.1 * sofar g V n h.1 + sofar g V n h.1 * (ρ n (h.1, h.2.1) - 1)) + ((ρ n (h.1, h.2.1) - 1) * drop g V n h + lin ρ n h.1 * drop g V n h) := by
      funext h; rw [lin, sofar, tot, beg, sofar, drop]; ring
    rw [e, mean_add (a := fun h : Past S A O (n + 1) => lin ρ n h.1 * sofar g V n h.1 + sofar g V n h.1 * (ρ n (h.1, h.2.1) - 1)) (i1.add i2) (i3.add i4), mean_add (a := fun h : Past S A O (n + 1) => lin ρ n h.1 * sofar g V n h.1) i1 i2, mean_add (a := fun h : Past S A O (n + 1) => (ρ n (h.1, h.2.1) - 1) * drop g V n h) i3 i4,
      zero_mean T mS i2, mean_past (f := fun p => lin ρ n p * sofar g V n p) (ml.mul mS), first_order T hκ hg hgK hV hVK n, sum_range_succ, add_zero]

/-- **`step` with squares.** The hypotheses of `step`; `b` is any function of what was remembered at the start. An error of the claims at `t` counts `κ √t` times its root mean square, and the last term is `√((1 + κ²)^N - 1 - N κ²)`, about `N κ² / √2`, times the spread of the pay of the life. In `step` it is about `κ² N² / 2` times the largest surprise, which is itself of the order of the pay of the life. -/
theorem step_rms (T : Tilt π π' ρ) (hκ0 : 0 ≤ κ) (hκ : ∀ t y, |ρ t y - 1| ≤ κ) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (V t)) (hVK : ∀ t h, |V t h| ≤ C) (h0 : ∀ h, V N h = 0)
    {D : ℝ} {d : ∀ t, Past S A O t → ℝ} (hd : ∀ t, Measurable (d t)) (hdD : ∀ t p, |d t p| ≤ D)
    (hdm : ∀ t < N, ∀ (φ : Past S A O t → ℝ) (B : ℝ), Measurable φ → (∀ p, |φ p| ≤ B) → mean μ q π (t + 1) (fun h => φ h.1 * drop g V t h) = mean μ q π t fun p => φ p * d t p) {b : S → ℝ} (mb : Measurable b) {C' : ℝ} (hb : ∀ s, |b s| ≤ C') :
    ∑ t ∈ range N, (mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) - κ * √t * √(mean μ q π t fun p => d t p ^ 2)) - √((1 + κ ^ 2) ^ N - 1 - N * κ ^ 2) * about μ q π g N b ≤ worth μ q π' g N - worth μ q π g N := by
  have hv : Within π ρ fun _ => κ ^ 2 := fun t p => by
    calc _ ≤ ∫⁻ _, ENNReal.ofReal (κ ^ 2) ∂π t p := lintegral_mono fun a => ENNReal.ofReal_le_ofReal (sq_le_sq' (abs_le.1 (hκ t _)).1 (abs_le.1 (hκ t _)).2)
      _ = _ := by simp
  have hv0 : ∀ _ : ℕ, 0 ≤ κ ^ 2 := fun _ => sq_nonneg _
  have h := (abs_le.1 (spread (μ := μ) (q := q) T hv0 hv hg hgK mb hb N)).1
  simp only [prod_const, sum_const, card_range, nsmul_eq_mul] at h
  -- the first order by surprises
  have hl : ∀ t, mean μ q π t (fun p => lin ρ t p * V 0 (beg t p)) = 0 := fun t => by
    induction t with
    | zero => simp [lin, mean]
    | succ t ih =>
      have mB : Measurable fun p : Past S A O t => V 0 (beg t p) := (hV 0).comp (beg_meas t)
      have i1 : Integrable (fun x : Θ × Past S A O (t + 1) => lin ρ t x.2.1 * V 0 (beg t x.2.1)) (life μ q π (t + 1)) := int_bd (f := fun h : Past S A O (t + 1) => lin ρ t h.1 * V 0 (beg t h.1)) (((lin_meas T.meas t).mul mB).comp (past_meas t)) (K := t * κ * C) fun h => by rw [abs_mul]; exact mul_le_mul (lin_bd hκ _ _) (hVK _ _) (abs_nonneg _) (by positivity)
      have i2 : Integrable (fun x : Θ × Past S A O (t + 1) => V 0 (beg t x.2.1) * (ρ t (x.2.1, x.2.2.1) - 1)) (life μ q π (t + 1)) := int_bd (f := fun h : Past S A O (t + 1) => V 0 (beg t h.1) * (ρ t (h.1, h.2.1) - 1)) ((mB.comp (past_meas t)).mul (((T.meas t).comp (act_meas t)).sub_const 1)) (K := C * κ) fun h => by rw [abs_mul]; exact mul_le_mul (hVK _ _) (hκ _ _) (abs_nonneg _) ((abs_nonneg _).trans (hVK 0 (beg t h.1)))
      have e : (fun h : Past S A O (t + 1) => lin ρ (t + 1) h * V 0 (beg (t + 1) h)) = fun h => lin ρ t h.1 * V 0 (beg t h.1) + V 0 (beg t h.1) * (ρ t (h.1, h.2.1) - 1) := by funext h; rw [lin, beg]; ring
      rw [e, mean_add (a := fun h : Past S A O (t + 1) => lin ρ t h.1 * V 0 (beg t h.1)) i1 i2, zero_mean T mB i2, mean_past (f := fun p => lin ρ t p * V 0 (beg t p)) ((lin_meas T.meas t).mul mB), ih, add_zero]
  have e1 : mean μ q π N (fun p => lin ρ N p * tot g N p) = mean μ q π N fun p => lin ρ N p * sofar g V N p := by
    have i1 : Integrable (fun x : Θ × Past S A O N => lin ρ N x.2 * tot g N x.2) (life μ q π N) := int_bd (f := fun p => lin ρ N p * tot g N p) ((lin_meas T.meas N).mul (tot_meas hg N)) (K := N * κ * (N * K)) fun p => by rw [abs_mul]; exact mul_le_mul (lin_bd hκ _ _) (tot_bd hgK _ _) (abs_nonneg _) (by positivity)
    have i2 : Integrable (fun x : Θ × Past S A O N => lin ρ N x.2 * V 0 (beg N x.2)) (life μ q π N) := int_bd (f := fun p => lin ρ N p * V 0 (beg N p)) ((lin_meas T.meas N).mul ((hV 0).comp (beg_meas N))) (K := N * κ * C) fun p => by rw [abs_mul]; exact mul_le_mul (lin_bd hκ _ _) (hVK _ _) (abs_nonneg _) (by positivity)
    have h1 := mean_sub (a := fun p : Past S A O N => lin ρ N p * tot g N p) (b := fun p : Past S A O N => lin ρ N p * V 0 (beg N p)) i1 i2
    rw [hl, sub_zero] at h1
    rw [← h1]; congr 1; funext p; rw [sofar, h0]; ring
  have e2 : ∑ t ∈ range N, (mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) - κ * √t * √(mean μ q π t fun p => d t p ^ 2)) ≤ mean μ q π N fun p => lin ρ N p * tot g N p := by
    rw [e1, first_order T hκ hg hgK hV hVK N]
    refine sum_le_sum fun t ht => ?_
    have hP := life_prob (μ := μ) (q := q) (π := π) t
    rw [hdm t (mem_range.1 ht) (lin ρ t) _ (lin_meas T.meas t) (lin_bd hκ t), sub_eq_add_neg]
    refine add_le_add le_rfl (neg_le_of_abs_le ?_)
    obtain ⟨l1, l2⟩ := lin_sq (μ := μ) (q := q) T hv0 hv t
    have d1 : MemLp (fun x : Θ × Past S A O t => d t x.2) 2 (life μ q π t) := MemLp.of_bound ((hd t).comp measurable_snd).aestronglyMeasurable D (Filter.Eventually.of_forall fun x => hdD t _)
    refine (cs l1 d1).trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
    simp only [sum_const, card_range, nsmul_eq_mul] at l2
    refine (Real.sqrt_le_sqrt l2).trans (le_of_eq ?_)
    rw [mul_comm, Real.sqrt_mul (sq_nonneg κ), Real.sqrt_sq hκ0]
  linarith

/-! ### A shift of a Gaussian -/

/-- **The step that `step` leaves out.** From `N(m, s²)` to `N(m + δ, s²)` the ratio is without bound, but its mean square off 1 is `exp (δ² / s²) - 1`. -/
theorem gauss_chi (m δ : ℝ) (s : NNReal) (hs : s ≠ 0) : ∫⁻ a, ENNReal.ofReal ((Real.exp ((δ * (a - m) - δ ^ 2 / 2) / s) - 1) ^ 2) ∂gaussianReal m s = ENNReal.ofReal (Real.exp (δ ^ 2 / s) - 1) := by
  have hs0 : (s : ℝ) ≠ 0 := by simpa using hs
  have mg : ∀ t, ∫ a, Real.exp (t * a) ∂gaussianReal m s = Real.exp (m * t + s * t ^ 2 / 2) := fun t => congrFun (mgf_id_gaussianReal (μ := m) (v := s)) t
  have ig : ∀ t, Integrable (fun a => Real.exp (t * a)) (gaussianReal m s) := fun t => integrable_exp_mul_gaussianReal t
  have e : ∀ a, (Real.exp ((δ * (a - m) - δ ^ 2 / 2) / s) - 1) ^ 2 = Real.exp (-(2 * δ * m + δ ^ 2) / s) * Real.exp (2 * δ / s * a) - 2 * Real.exp (-(δ * m + δ ^ 2 / 2) / s) * Real.exp (δ / s * a) + 1 := fun a => by
    have h1 : Real.exp (-(2 * δ * m + δ ^ 2) / s) * Real.exp (2 * δ / s * a) = Real.exp ((δ * (a - m) - δ ^ 2 / 2) / s) ^ 2 := by rw [← Real.exp_add, ← Real.exp_natCast_mul]; congr 1; push_cast; field_simp; ring
    have h2 : Real.exp (-(δ * m + δ ^ 2 / 2) / s) * Real.exp (δ / s * a) = Real.exp ((δ * (a - m) - δ ^ 2 / 2) / s) := by rw [← Real.exp_add]; congr 1; field_simp; ring
    rw [h1, mul_assoc 2, h2]; ring
  have j1 : Integrable (fun a => Real.exp (-(2 * δ * m + δ ^ 2) / s) * Real.exp (2 * δ / s * a)) (gaussianReal m s) := (ig _).const_mul _
  have j2 : Integrable (fun a => 2 * Real.exp (-(δ * m + δ ^ 2 / 2) / s) * Real.exp (δ / s * a)) (gaussianReal m s) := (ig _).const_mul _
  have j3 : Integrable (fun a => Real.exp (-(2 * δ * m + δ ^ 2) / s) * Real.exp (2 * δ / s * a) - 2 * Real.exp (-(δ * m + δ ^ 2 / 2) / s) * Real.exp (δ / s * a)) (gaussianReal m s) := j1.sub j2
  have i : Integrable (fun a => (Real.exp ((δ * (a - m) - δ ^ 2 / 2) / s) - 1) ^ 2) (gaussianReal m s) := by
    simp only [e]; exact j3.add (integrable_const _)
  rw [← ofReal_integral_eq_lintegral_ofReal i (Filter.Eventually.of_forall fun a => sq_nonneg _)]
  congr 1
  simp only [e]
  rw [integral_add j3 (integrable_const _), integral_sub j1 j2, integral_const_mul, integral_const_mul, mg, mg, mul_assoc 2 (Real.exp _), ← Real.exp_add, ← Real.exp_add]
  have h1 : -(2 * δ * m + δ ^ 2) / s + (m * (2 * δ / s) + s * (2 * δ / s) ^ 2 / 2) = δ ^ 2 / s := by field_simp; ring
  have h2 : -(δ * m + δ ^ 2 / 2) / s + (m * (δ / s) + s * (δ / s) ^ 2 / 2) = 0 := by field_simp; ring
  rw [h1, h2]; simp; ring

/-- And it is the ratio of the two. -/
theorem gauss_ratio (m δ : ℝ) (s : NNReal) (hs : s ≠ 0) : gaussianReal (m + δ) s = (gaussianReal m s).withDensity fun a => ENNReal.ofReal (Real.exp ((δ * (a - m) - δ ^ 2 / 2) / s)) := by
  have hs0 : (s : ℝ) ≠ 0 := by simpa using hs
  rw [gaussianReal_of_var_ne_zero _ hs, gaussianReal_of_var_ne_zero _ hs, ← withDensity_mul _ (measurable_gaussianPDF _ _) (by fun_prop)]
  congr 1; funext a
  rw [Pi.mul_apply, gaussianPDF, gaussianPDF, ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), gaussianPDFReal, gaussianPDFReal, mul_assoc (√(2 * Real.pi * s))⁻¹, ← Real.exp_add]
  congr 3; field_simp; ring

end Review
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Review.spread
#print axioms Bamdp.WholeLife.Review.few
#print axioms Bamdp.WholeLife.Review.step_rms
#print axioms Bamdp.WholeLife.Review.gauss_chi
#print axioms Bamdp.WholeLife.Review.gauss_ratio
