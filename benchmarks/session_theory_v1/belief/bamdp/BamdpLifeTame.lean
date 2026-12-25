import BamdpLifeNoise

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal
open Bamdp.Gaussian Bamdp.Frozen
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.LifeList

section Mix

/-- The likelihood ratio of a normal guess about the mean is a mixture of exponentials. `z` noise, `v` its size, `q` the variance of the guess, `d` its error. -/
lemma mix_point {v q : ℝ} (hv : 0 < v) (hq : 0 < q) (z d x : ℝ) : Real.exp (x * z - x ^ 2 * v / 2) * Belief.normal (d / v) (q / v ^ 2) x =
    √(v / (v + q)) * Real.exp (z ^ 2 / (2 * v) - (z - d) ^ 2 / (2 * (v + q))) * Belief.normal ((z * q + d * v) / (v * (v + q))) (q / (v * (v + q))) x := by
  have hs : 0 < v + q := by linarith
  unfold Belief.normal
  have e1 : (√(2 * Real.pi * (q / v ^ 2)))⁻¹ = √(v / (v + q)) * (√(2 * Real.pi * (q / (v * (v + q)))))⁻¹ := by
    rw [← Real.sqrt_inv, ← Real.sqrt_inv, ← Real.sqrt_mul (by positivity)]
    congr 1; field_simp
  rw [e1]
  have e2 : x * z - x ^ 2 * v / 2 + -((q / v ^ 2)⁻¹ * (x - d / v) ^ 2) / 2 = z ^ 2 / (2 * v) - (z - d) ^ 2 / (2 * (v + q)) + -((q / (v * (v + q)))⁻¹ * (x - (z * q + d * v) / (v * (v + q))) ^ 2) / 2 := by
    field_simp; ring
  calc _ = √(v / (v + q)) * (√(2 * Real.pi * (q / (v * (v + q)))))⁻¹ * (Real.exp (x * z - x ^ 2 * v / 2) * Real.exp (-((q / v ^ 2)⁻¹ * (x - d / v) ^ 2) / 2)) := by ring
    _ = _ := by rw [← Real.exp_add, e2, Real.exp_add]; ring

lemma normal_nn (m s x : ℝ) : 0 ≤ Belief.normal m s x := by unfold Belief.normal; positivity

lemma normal_one (m : ℝ) {s : ℝ} (hs : 0 < s) : ∫⁻ x, ENNReal.ofReal (Belief.normal m s x) = 1 := by
  rw [← ofReal_integral_eq_lintegral_ofReal (Belief.normal_integral _ hs).1 (ae_of_all _ fun x => normal_nn _ _ _), (Belief.normal_integral _ hs).2, ENNReal.ofReal_one]

lemma mix {v q : ℝ} (hv : 0 < v) (hq : 0 < q) (z d : ℝ) : ∫⁻ x : ℝ, ENNReal.ofReal (Real.exp (x * z - x ^ 2 * v / 2)) * ENNReal.ofReal (Belief.normal (d / v) (q / v ^ 2) x) =
    ENNReal.ofReal (√(v / (v + q)) * Real.exp (z ^ 2 / (2 * v) - (z - d) ^ 2 / (2 * (v + q)))) := by
  have hs : 0 < v + q := by linarith
  simp_rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), mix_point hv hq z d, ENNReal.ofReal_mul (show 0 ≤ √(v / (v + q)) * Real.exp (z ^ 2 / (2 * v) - (z - d) ^ 2 / (2 * (v + q))) by positivity)]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, normal_one _ (by positivity), mul_one]
end Mix

section Draw
variable {Ω : Type*} {𝒢 : MeasurableSpace Ω} {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr]

/-- **Noise no wilder than normal noise of size `v`**: `z` is `m` in the mean given `𝒢`, and its exponential means are at most those of a normal draw. `K` is any weight that is known. -/
def Tame {Ω : Type*} {mΩ : MeasurableSpace Ω} (Pr : Measure Ω) (𝒢 : MeasurableSpace Ω) (v : ℝ) (m z : Ω → ℝ) : Prop :=
  ∀ (x : ℝ) (K : Ω → ℝ≥0∞), Measurable[𝒢] K → ∫⁻ ω, K ω * ENNReal.ofReal (Real.exp (x * (z ω - m ω) - x ^ 2 * v / 2)) ∂Pr ≤ ∫⁻ ω, K ω ∂Pr

/-- A `Tame` draw keeps the likelihood ratio of any normal guess at most 1 in the mean. -/
lemma tame_ratio (h𝒢 : 𝒢 ≤ mΩ) {v : ℝ} (hv : 0 < v) {m y q d : Ω → ℝ} (T : Tame Pr 𝒢 v m y) (mm : Measurable[𝒢] m) (my : Measurable y) (mq : Measurable[𝒢] q) (md : Measurable[𝒢] d)
    (hq : ∀ ω, 0 ≤ q ω) (hd : ∀ ω, q ω = 0 → d ω = 0) {K : Ω → ℝ≥0∞} (mK : Measurable[𝒢] K) :
    ∫⁻ ω, K ω * ENNReal.ofReal (√(v / (v + q ω)) * Real.exp ((y ω - m ω) ^ 2 / (2 * v) - ((y ω - m ω) - d ω) ^ 2 / (2 * (v + q ω)))) ∂Pr ≤ ∫⁻ ω, K ω ∂Pr := by
  let w : Ω → ℝ → ℝ≥0∞ := fun ω x => if 0 < q ω then K ω * ENNReal.ofReal (Belief.normal (d ω / v) (q ω / v ^ 2) x) else 0
  let e : Ω → ℝ → ℝ≥0∞ := fun ω x => ENNReal.ofReal (Real.exp (x * (y ω - m ω) - x ^ 2 * v / 2))
  let K0 : Ω → ℝ≥0∞ := fun ω => if 0 < q ω then 0 else K ω
  have mw : Measurable[𝒢.prod (borel ℝ)] (Function.uncurry w) := by
    let _ : MeasurableSpace Ω := 𝒢
    refine Measurable.ite (measurableSet_lt measurable_const (mq.comp measurable_fst)) ((mK.comp measurable_fst).mul ?_) measurable_const
    unfold Belief.normal
    have a1 : Measurable fun p : Ω × ℝ => q p.1 := mq.comp measurable_fst
    have a2 : Measurable fun p : Ω × ℝ => d p.1 := md.comp measurable_fst
    fun_prop
  have mw' : Measurable (Function.uncurry w) := mw.mono (sup_le_sup (MeasurableSpace.comap_mono h𝒢) le_rfl) le_rfl
  have mm' := mm.mono h𝒢 le_rfl
  have me : Measurable (Function.uncurry e) := by
    have a1 : Measurable fun p : Ω × ℝ => m p.1 := mm'.comp measurable_fst
    have a2 : Measurable fun p : Ω × ℝ => y p.1 := my.comp measurable_fst
    simp only [Function.uncurry_def, e]; fun_prop
  have mK0 : Measurable K0 := (Measurable.ite (measurableSet_lt measurable_const mq) measurable_const mK).mono h𝒢 le_rfl
  have h1 : ∀ ω, K ω * ENNReal.ofReal (√(v / (v + q ω)) * Real.exp ((y ω - m ω) ^ 2 / (2 * v) - ((y ω - m ω) - d ω) ^ 2 / (2 * (v + q ω)))) = K0 ω + ∫⁻ x, w ω x * e ω x := fun ω => by
    by_cases h : 0 < q ω
    · simp only [K0, w, e, h, ite_true, zero_add]
      rw [← mix hv h, ← lintegral_const_mul _ (by unfold Belief.normal; fun_prop)]
      exact lintegral_congr fun x => by ring
    · have h0 : q ω = 0 := le_antisymm (not_lt.1 h) (hq ω)
      simp only [K0, w, h, ite_false, zero_mul, lintegral_zero, add_zero]
      rw [hd ω h0, h0]
      simp only [add_zero, sub_zero, sub_self, Real.exp_zero, mul_one, div_self hv.ne', Real.sqrt_one, ENNReal.ofReal_one]
  have h2 : ∀ ω, K ω = K0 ω + ∫⁻ x, w ω x := fun ω => by
    by_cases h : 0 < q ω
    · simp only [K0, w, h, ite_true, zero_add]
      rw [lintegral_const_mul _ (by unfold Belief.normal; fun_prop), normal_one _ (by positivity), mul_one]
    · simp only [K0, w, h, ite_false, lintegral_zero, add_zero]
  simp_rw [h1]
  conv_rhs => rw [lintegral_congr h2]
  rw [lintegral_add_left mK0, lintegral_add_left mK0, lintegral_lintegral_swap (mw'.mul me).aemeasurable, lintegral_lintegral_swap mw'.aemeasurable]
  refine add_le_add le_rfl (lintegral_mono fun x => T x (fun ω => w ω x) ?_)
  let _ : MeasurableSpace Ω := 𝒢
  exact mw.comp measurable_prodMk_right

/-- **Pay between 0 and `p` with a known mean is tame**, of size `p ^ 2`, whatever its law and however it depends on the past. -/
theorem tame_of_bounded (h𝒢 : 𝒢 ≤ mΩ) {p : ℝ} (hp : 0 < p) {m y : Ω → ℝ} (mm : Measurable[𝒢] m) (my : Measurable y) (hy : ∀ ω, 0 ≤ y ω ∧ y ω ≤ p) (hm : ∀ ω, 0 ≤ m ω ∧ m ω ≤ p)
    (mean : ∀ K : Ω → ℝ≥0∞, Measurable[𝒢] K → ∫⁻ ω, K ω * ENNReal.ofReal (y ω) ∂Pr = ∫⁻ ω, K ω * ENNReal.ofReal (m ω) ∂Pr) : Tame Pr 𝒢 (p ^ 2) m y := by
  -- the chord of `exp` over `[0, p]`
  have chord : ∀ a s : ℝ, 0 ≤ a → a ≤ 1 → Real.exp (a * s) ≤ (1 - a) + a * Real.exp s := fun a s h0 h1 => by
    have := convexOn_exp.2 (Set.mem_univ 0) (Set.mem_univ s) (sub_nonneg.2 h1) h0 (by ring)
    simpa using this
  have two : ∀ a s : ℝ, 0 ≤ a → a ≤ 1 → (1 - a) + a * Real.exp s ≤ Real.exp (a * s + s ^ 2 / 2) := fun a s h0 h1 => by
    have key : ∀ z, |z| ≤ 1 → Real.exp (z * s) ≤ Real.cosh s + z * Real.sinh s := fun z hz => by
      obtain ⟨z1, z2⟩ := abs_le.1 hz
      have := convexOn_exp.2 (Set.mem_univ (-s)) (Set.mem_univ s) (show 0 ≤ (1 - z) / 2 by linarith) (show 0 ≤ (1 + z) / 2 by linarith) (by ring)
      rw [Real.cosh_eq, Real.sinh_eq]
      simp only [smul_eq_mul] at this
      rw [show (1 - z) / 2 * -s + (1 + z) / 2 * s = z * s by ring] at this; linarith
    have k1 := mul_le_mul_of_nonneg_left (key (-a) (by rw [abs_neg, abs_le]; constructor <;> linarith)) (sub_nonneg.2 h1)
    have k2 := mul_le_mul_of_nonneg_left (key (1 - a) (by rw [abs_le]; constructor <;> linarith)) h0
    have k3 := Real.cosh_le_exp_half_sq s
    have k4 : (1 - a) + a * Real.exp s = Real.exp (a * s) * ((1 - a) * Real.exp (-a * s) + a * Real.exp ((1 - a) * s)) := by
      have e1 : Real.exp (a * s) * Real.exp (-a * s) = 1 := by rw [← Real.exp_add]; simp
      have e2 : Real.exp (a * s) * Real.exp ((1 - a) * s) = Real.exp s := by rw [← Real.exp_add]; congr 1; ring
      linear_combination (-(1 - a)) * e1 - a * e2
    rw [k4, Real.exp_add]
    exact mul_le_mul_of_nonneg_left (by linarith) (Real.exp_nonneg _)
  intro x K mK
  have mK' := mK.mono h𝒢 le_rfl
  have mm' := mm.mono h𝒢 le_rfl
  by_cases hK : ∫⁻ ω, K ω ∂Pr = ⊤
  · rw [hK]; exact le_top
  let E : Ω → ℝ≥0∞ := fun ω => ENNReal.ofReal (Real.exp (-(x * m ω) - x ^ 2 * p ^ 2 / 2))
  have mE : Measurable[𝒢] E := by
    let _ : MeasurableSpace Ω := 𝒢
    exact (Real.measurable_exp.comp (((mm.const_mul x).neg).sub_const _)).ennreal_ofReal
  -- one line of pay, whose mean is known
  have line : ∀ G : Ω → ℝ≥0∞, Measurable[𝒢] G → ∫⁻ ω, G ω ∂Pr ≠ ⊤ → ∫⁻ ω, G ω * ENNReal.ofReal ((1 - y ω / p) + y ω / p * Real.exp (x * p)) ∂Pr = ∫⁻ ω, G ω * ENNReal.ofReal ((1 - m ω / p) + m ω / p * Real.exp (x * p)) ∂Pr := fun G mG hG => by
    have mG' := mG.mono h𝒢 le_rfl
    have pull : ∀ {u : Ω → ℝ}, Measurable u → (∀ ω, 0 ≤ u ω ∧ u ω ≤ p) → ∫⁻ ω, G ω * ENNReal.ofReal ((1 - u ω / p) + u ω / p * Real.exp (x * p)) ∂Pr =
        ∫⁻ ω, G ω * ENNReal.ofReal (1 - u ω / p) ∂Pr + ENNReal.ofReal (Real.exp (x * p) / p) * ∫⁻ ω, G ω * ENNReal.ofReal (u ω) ∂Pr := fun {u} mu hu => by
      have a1 : Measurable fun ω => G ω * ENNReal.ofReal (u ω) := mG'.mul mu.ennreal_ofReal
      have a2 : Measurable fun ω => G ω * ENNReal.ofReal (1 - u ω / p) := mG'.mul (measurable_const.sub (mu.div_const p)).ennreal_ofReal
      rw [← lintegral_const_mul _ a1, ← lintegral_add_left a2]
      refine lintegral_congr fun ω => ?_
      have h1 : 0 ≤ 1 - u ω / p := sub_nonneg.2 ((div_le_one hp).2 (hu ω).2)
      have h2 : 0 ≤ u ω / p * Real.exp (x * p) := mul_nonneg (div_nonneg (hu ω).1 hp.le) (Real.exp_nonneg _)
      rw [ENNReal.ofReal_add h1 h2, show u ω / p * Real.exp (x * p) = Real.exp (x * p) / p * u ω by ring, ENNReal.ofReal_mul (by positivity)]; ring
    have rest : ∀ {u : Ω → ℝ}, Measurable u → (∀ ω, 0 ≤ u ω ∧ u ω ≤ p) → ∫⁻ ω, G ω * ENNReal.ofReal (1 - u ω / p) ∂Pr + ENNReal.ofReal (1 / p) * ∫⁻ ω, G ω * ENNReal.ofReal (u ω) ∂Pr = ∫⁻ ω, G ω ∂Pr := fun {u} mu hu => by
      have a1 : Measurable fun ω => G ω * ENNReal.ofReal (u ω) := mG'.mul mu.ennreal_ofReal
      have a2 : Measurable fun ω => G ω * ENNReal.ofReal (1 - u ω / p) := mG'.mul (measurable_const.sub (mu.div_const p)).ennreal_ofReal
      rw [← lintegral_const_mul _ a1, ← lintegral_add_left a2]
      refine lintegral_congr fun ω => ?_
      have h1 : 0 ≤ 1 - u ω / p := sub_nonneg.2 ((div_le_one hp).2 (hu ω).2)
      have h3 : ENNReal.ofReal (1 - u ω / p) + ENNReal.ofReal (1 / p) * ENNReal.ofReal (u ω) = 1 := by
        rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add h1 (mul_nonneg (by positivity) (hu ω).1), ← ENNReal.ofReal_one]; congr 1; ring
      calc _ = G ω * (ENNReal.ofReal (1 - u ω / p) + ENNReal.ofReal (1 / p) * ENNReal.ofReal (u ω)) := by ring
        _ = _ := by rw [h3, mul_one]
    have r1 := rest my hy
    have r2 := rest mm' hm
    rw [mean G mG] at r1
    have hfin : ENNReal.ofReal (1 / p) * ∫⁻ ω, G ω * ENNReal.ofReal (m ω) ∂Pr ≠ ⊤ := ne_top_of_le_ne_top hG (by rw [← r2]; exact le_add_self)
    have r3 := (ENNReal.add_left_inj hfin).1 (r1.trans r2.symm)
    rw [pull my hy, pull mm' hm, mean G mG, r3]
  let G : Ω → ℝ≥0∞ := fun ω => K ω * E ω
  have mG : Measurable[𝒢] G := by
    let _ : MeasurableSpace Ω := 𝒢
    exact mK.mul mE
  have hG : ∫⁻ ω, G ω ∂Pr ≠ ⊤ := by
    refine ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.ofReal_ne_top (r := Real.exp (|x| * p))) hK) ?_
    rw [← lintegral_const_mul _ mK']
    refine lintegral_mono fun ω => ?_
    simp only [G, E]
    rw [mul_comm]
    refine mul_le_mul' (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)) le_rfl
    have h1 := neg_abs_le (x * m ω)
    have h2 : 0 ≤ x ^ 2 * p ^ 2 / 2 := by positivity
    rw [abs_mul, abs_of_nonneg (hm ω).1] at h1
    have h3 := mul_le_mul_of_nonneg_left (hm ω).2 (abs_nonneg x)
    linarith
  calc _ ≤ ∫⁻ ω, G ω * ENNReal.ofReal ((1 - y ω / p) + y ω / p * Real.exp (x * p)) ∂Pr := lintegral_mono fun ω => by
        simp only [G, E]
        rw [mul_assoc, ← ENNReal.ofReal_mul (Real.exp_nonneg _)]
        gcongr
        rw [show x * (y ω - m ω) - x ^ 2 * p ^ 2 / 2 = (-(x * m ω) - x ^ 2 * p ^ 2 / 2) + y ω / p * (x * p) by field_simp; ring, Real.exp_add]
        exact mul_le_mul_of_nonneg_left (chord _ _ (div_nonneg (hy ω).1 hp.le) ((div_le_one hp).2 (hy ω).2)) (Real.exp_nonneg _)
    _ = ∫⁻ ω, G ω * ENNReal.ofReal ((1 - m ω / p) + m ω / p * Real.exp (x * p)) ∂Pr := line G mG hG
    _ ≤ _ := lintegral_mono fun ω => by
        have h1 := two (m ω / p) (x * p) (div_nonneg (hm ω).1 hp.le) ((div_le_one hp).2 (hm ω).2)
        have h2 : ENNReal.ofReal (Real.exp (-(x * m ω) - x ^ 2 * p ^ 2 / 2)) * ENNReal.ofReal ((1 - m ω / p) + m ω / p * Real.exp (x * p)) ≤ 1 := by
          rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_one]
          refine ENNReal.ofReal_le_ofReal ((mul_le_mul_of_nonneg_left h1 (Real.exp_nonneg _)).trans_eq ?_)
          rw [← Real.exp_add, ← Real.exp_zero]; congr 1; field_simp; ring
        simp only [G, E]; rw [mul_assoc]
        exact (mul_le_mul' le_rfl h2).trans_eq (mul_one _)

end Draw

section Tame
variable {k Ω : Type*} [Fintype k] [DecidableEq k] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}

variable {v : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ}

lemma score_ratio (hv : 0 < v) {P : Matrix k k ℝ} (hP : P.PosDef) (φ S θ : k → ℝ) (y : ℝ) : score (Belief.stepP v φ P) (S + (y - φ ⬝ᵥ S) • Belief.gain v P φ) θ =
    score P S θ * (√(v / (v + φ ⬝ᵥ P *ᵥ φ)) * Real.exp ((y - φ ⬝ᵥ θ) ^ 2 / (2 * v) - ((y - φ ⬝ᵥ θ) - (φ ⬝ᵥ S - φ ⬝ᵥ θ)) ^ 2 / (2 * (v + φ ⬝ᵥ P *ᵥ φ)))) := by
  have hs : 0 < v + φ ⬝ᵥ P *ᵥ φ := Belief.spread_pos hv hP
  have hd := Belief.det_stepP (φ := φ) hv hP
  have hE := Belief.bayes_step (φ := φ) hv hP S θ y
  change _ * (v + φ ⬝ᵥ P *ᵥ φ) = _ at hd
  have hd' : (Belief.stepP v φ P).det = P.det * (v / (v + φ ⬝ᵥ P *ᵥ φ)) := by field_simp; linarith
  rw [score, score, hd', Real.sqrt_mul hP.det_pos.le]
  have : Real.exp (Belief.energy (Belief.stepP v φ P) (S + (y - φ ⬝ᵥ S) • Belief.gain v P φ) θ / 2) =
      Real.exp (Belief.energy P S θ / 2) * Real.exp ((y - φ ⬝ᵥ θ) ^ 2 / (2 * v) - ((y - φ ⬝ᵥ θ) - (φ ⬝ᵥ S - φ ⬝ᵥ θ)) ^ 2 / (2 * (v + φ ⬝ᵥ P *ᵥ φ))) := by
    rw [← Real.exp_add]; congr 1
    simp only [Belief.spread] at hE
    have e : ((y - φ ⬝ᵥ θ) - (φ ⬝ᵥ S - φ ⬝ᵥ θ)) = y - φ ⬝ᵥ S := by ring
    rw [e]; field_simp at hE ⊢; linarith
  rw [this]; ring

/-- **`sure_life` for any noise that is no wilder than normal noise.** -/
theorem sure_tame [Nonempty k] {φ : Ω → ℕ → k → ℝ} {y : Ω → ℕ → ℝ} (mφ : ∀ t, Measurable[ℱ t] fun ω => φ ω t) (my : ∀ t, Measurable[ℱ (t + 1)] fun ω => y ω t) (hv : 0 < v) (hP : P0.PosDef)
    {δ : ℝ} (hδ : 0 < δ) (n : ℕ) (T : ∀ t < n, Tame Pr (ℱ t) v (fun ω => φ ω t ⬝ᵥ θ) fun ω => y ω t) :
    Pr {ω | ∃ t ≤ n, Belief.energy P0 S0 θ + (Real.log P0.det - Real.log (cov v P0 (φ ω) t).det) + 2 * Real.log (1 / δ) ≤ Belief.energy (cov v P0 (φ ω) t) (center v P0 S0 (φ ω) (y ω) t) θ} ≤ ENNReal.ofReal δ := by
  have hm : ∀ t, Measurable[ℱ t] (fun ω => cov v P0 (φ ω) t) ∧ Measurable[ℱ t] (fun ω => center v P0 S0 (φ ω) (y ω) t) := fun t => by
    let _ : MeasurableSpace Ω := ℱ t
    have h := meas_memory (ℓ := 0) (S0 := S0) (t := t) hv hP (fun u hu => (mφ u).mono (ℱ.mono hu.le) le_rfl) (fun u hu => (my u).mono (ℱ.mono hu) le_rfl) t le_rfl
    exact ⟨h.1, h.2.1⟩
  have ms : ∀ {X : Type _} [MeasurableSpace X] {P : X → Matrix k k ℝ} {S : X → k → ℝ}, Measurable P → Measurable S → Measurable fun x => ENNReal.ofReal (score (P x) (S x) θ) := fun h1 h2 =>
    (((Real.measurable_exp.comp ((meas_dot (measurable_const.sub h2) (meas_mulVec (meas_inv h1) (measurable_const.sub h2))).div_const 2)).mul (meas_det h1).sqrt)).ennreal_ofReal
  let M : ℕ → Ω → ℝ≥0∞ := fun t ω => ENNReal.ofReal (score (cov v P0 (φ ω) (min t n)) (center v P0 S0 (φ ω) (y ω) (min t n)) θ)
  have hv' := ville (Pr := Pr) (ℱ := ℱ) (M := M)
    (fun t => by
      have h := hm (min t n)
      let _ : MeasurableSpace Ω := ℱ t
      exact ms (h.1.mono (ℱ.mono (min_le_left _ _)) le_rfl) (h.2.mono (ℱ.mono (min_le_left _ _)) le_rfl)) (fun t A hA => ?_) (ENNReal.ofReal (score P0 S0 θ / δ)) n
  · have s0 : 0 < score P0 S0 θ := by have := hP.det_pos; unfold score; positivity
    have h1 : ∫⁻ ω, M 0 ω ∂Pr = ENNReal.ofReal (score P0 S0 θ) := by simp [M, cov, center]
    rw [h1] at hv'
    refine le_trans (measure_mono fun ω hω => ?_) ((ENNReal.le_div_iff_mul_le (Or.inl (ENNReal.ofReal_pos.2 (by positivity)).ne') (Or.inl ENNReal.ofReal_ne_top)).2 ((mul_comm _ _).trans_le hv') |>.trans_eq ?_)
    · obtain ⟨t, ht, h⟩ := hω
      refine ⟨t, ht, ENNReal.ofReal_le_ofReal ?_⟩
      rw [min_eq_left ht]
      have d := (cov_pos (φ := φ ω) hv hP t).det_pos
      have e : ∀ {P : Matrix k k ℝ} (_ : 0 < P.det) (S), score P S θ = Real.exp (Belief.energy P S θ / 2 + Real.log P.det / 2) := fun {P} hd S => by
        rw [score, Real.exp_add, ← Real.log_sqrt hd.le, Real.exp_log (Real.sqrt_pos.2 hd)]
      have e1 : (1 : ℝ) / δ = Real.exp (Real.log (1 / δ)) := (Real.exp_log (by positivity)).symm
      rw [e hP.det_pos, e d, div_eq_mul_one_div, e1, ← Real.exp_add]
      refine Real.exp_le_exp.2 ?_
      linarith
    · rw [← ENNReal.ofReal_div_of_pos (by positivity)]
      congr 1; field_simp
  · by_cases ht : t < n
    swap
    · simp only [M, min_eq_right (not_lt.1 ht), min_eq_right (show n ≤ t + 1 by omega)]; exact le_rfl
    simp only [M, min_eq_left (show t + 1 ≤ n by omega), min_eq_left ht.le]
    obtain ⟨m1, m2⟩ := hm t
    have mA := ℱ.le _ _ hA
    have e1 : ∀ g : Ω → ℝ≥0∞, ∫⁻ ω in A, g ω ∂Pr = ∫⁻ ω, A.indicator (fun _ => 1) ω * g ω ∂Pr := fun g => by
      rw [← lintegral_indicator mA]
      refine lintegral_congr fun ω => ?_
      by_cases h : ω ∈ A <;> simp [h]
    rw [e1, e1]
    have sn : ∀ ω, 0 ≤ score (cov v P0 (φ ω) t) (center v P0 S0 (φ ω) (y ω) t) θ := fun ω => by unfold score; positivity
    have hr := tame_ratio (ℱ.le t) hv (T t ht) (K := fun ω => A.indicator (fun _ => 1) ω * ENNReal.ofReal (score (cov v P0 (φ ω) t) (center v P0 S0 (φ ω) (y ω) t) θ))
      (q := fun ω => φ ω t ⬝ᵥ cov v P0 (φ ω) t *ᵥ φ ω t) (d := fun ω => φ ω t ⬝ᵥ center v P0 S0 (φ ω) (y ω) t - φ ω t ⬝ᵥ θ)
      (by let _ : MeasurableSpace Ω := ℱ t; exact meas_dot (mφ t) measurable_const) ((my t).mono (ℱ.le _) le_rfl)
      (by let _ : MeasurableSpace Ω := ℱ t; exact meas_dot (mφ t) (meas_mulVec m1 (mφ t)))
      (by let _ : MeasurableSpace Ω := ℱ t; exact (meas_dot (mφ t) m2).sub (meas_dot (mφ t) measurable_const))
      (fun ω => form_nonneg (cov_pos hv hP t) _) (fun ω h => by
        by_contra hne
        have h0 : φ ω t ≠ 0 := fun h0 => hne (by rw [h0]; simp)
        have := (cov_pos (φ := φ ω) hv hP t).dotProduct_mulVec_pos h0
        simp only [star_trivial] at this; exact this.ne' h)
      (by let _ : MeasurableSpace Ω := ℱ t; exact (measurable_const.indicator hA).mul (ms m1 m2))
    refine le_trans (le_of_eq (lintegral_congr fun ω => ?_)) hr
    have h3 := score_ratio hv (cov_pos (φ := φ ω) hv hP t) (φ ω t) (center v P0 S0 (φ ω) (y ω) t) θ (y ω t)
    simp only [cov, center]
    rw [h3, ENNReal.ofReal_mul (sn ω), mul_assoc]

/-- **The noise of the episodes that count, at all times at once.** `c t`: whether episode `t` counts. -/
theorem sum_tame {m y : Ω → ℕ → ℝ} (mm : ∀ t, Measurable[ℱ t] fun ω => m ω t) (my : ∀ t, Measurable[ℱ (t + 1)] fun ω => y ω t) (hv : 0 < v) (c : ℕ → Prop) {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) (n : ℕ)
    (T : ∀ t < n, Tame Pr (ℱ t) v (fun ω => m ω t) fun ω => y ω t) :
    Pr {ω | ∃ x ≤ n, √(2 * v * n * Real.log (1 / δ)) < ∑ t ∈ range x, if c t then m ω t - y ω t else 0} ≤ ENNReal.ofReal δ := by
  have hL : 0 ≤ Real.log (1 / δ) := Real.log_nonneg (by rw [le_div_iff₀ hδ]; linarith)
  rcases Nat.eq_zero_or_pos n with h0 | hn
  · subst h0
    refine (measure_mono_null (t := ∅) (fun ω h => ?_) measure_empty).trans_le (zero_le)
    obtain ⟨x, hx, h⟩ := h
    rw [Nat.le_zero.1 hx, range_zero, sum_empty] at h
    exact absurd (Real.sqrt_nonneg _) (not_le.2 h)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set Z := √(2 * v * n * Real.log (1 / δ)) with hZ
  have hZ2 : Z ^ 2 = 2 * v * n * Real.log (1 / δ) := Real.sq_sqrt (by positivity)
  let x0 : ℝ := Z / (v * n)
  have hx0 : 0 ≤ x0 := by positivity
  let g : ℕ → Ω → ℝ := fun t ω => if t < n ∧ c t then -x0 * (y ω t - m ω t) - (-x0) ^ 2 * v / 2 else 0
  let M : ℕ → Ω → ℝ≥0∞ := fun t ω => ENNReal.ofReal (Real.exp (∑ i ∈ range t, g i ω))
  have mg : ∀ t, Measurable[ℱ (t + 1)] (g t) := fun t => by
    let _ : MeasurableSpace Ω := ℱ (t + 1)
    have h1 := (mm t).mono (ℱ.mono (Nat.le_succ t)) le_rfl
    simp only [g]; split_ifs
    · exact (((my t).sub h1).const_mul _).sub_const _
    · exact measurable_const
  have mM : ∀ t, Measurable[ℱ t] (M t) := fun t => by
    let _ : MeasurableSpace Ω := ℱ t
    exact (Real.measurable_exp.comp (Finset.measurable_sum _ fun i hi => (mg i).mono (ℱ.mono (mem_range.1 hi)) le_rfl)).ennreal_ofReal
  have hV := ville (Pr := Pr) (ℱ := ℱ) mM (fun t A hA => ?_) (ENNReal.ofReal (1 / δ)) n
  · have h1 : ∫⁻ ω, M 0 ω ∂Pr = 1 := by simp [M]
    rw [h1] at hV
    refine le_trans (measure_mono fun ω hω => ?_) ((ENNReal.le_div_iff_mul_le (Or.inl (ENNReal.ofReal_pos.2 (by positivity)).ne') (Or.inl ENNReal.ofReal_ne_top)).2 ((mul_comm _ _).trans_le hV) |>.trans_eq ?_)
    · obtain ⟨x, hx, h⟩ := hω
      refine ⟨x, hx, ENNReal.ofReal_le_ofReal ?_⟩
      rw [← Real.exp_log (show 0 < 1 / δ by positivity)]
      refine Real.exp_le_exp.2 ?_
      have h2 : x0 * (∑ t ∈ range x, if c t then m ω t - y ω t else 0) - x * (x0 ^ 2 * v / 2) ≤ ∑ i ∈ range x, g i ω := by
        rw [mul_sum, ← card_range x, ← nsmul_eq_mul, ← sum_const, card_range, ← sum_sub_distrib]
        refine sum_le_sum fun i hi => ?_
        have : i < n := (mem_range.1 hi).trans_le hx
        simp only [g, this, true_and]; split_ifs
        · linarith
        · have : 0 ≤ x0 ^ 2 * v / 2 := by positivity
          linarith
      have h3 : x0 * Z ≤ x0 * (∑ t ∈ range x, if c t then m ω t - y ω t else 0) := mul_le_mul_of_nonneg_left h.le hx0
      have h4 : (x : ℝ) * (x0 ^ 2 * v / 2) ≤ n * (x0 ^ 2 * v / 2) := mul_le_mul_of_nonneg_right (by exact_mod_cast hx) (by positivity)
      have h5 : x0 * Z = 2 * Real.log (1 / δ) := by
        simp only [x0]; rw [div_mul_eq_mul_div, ← pow_two, hZ2]; field_simp
      have h6 : n * (x0 ^ 2 * v / 2) = Real.log (1 / δ) := by
        simp only [x0]; rw [div_pow, hZ2]; field_simp
      linarith
    · rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_div_of_pos (by positivity)]
      congr 1; field_simp
  · have mA := ℱ.le _ _ hA
    have e1 : ∀ g : Ω → ℝ≥0∞, ∫⁻ ω in A, g ω ∂Pr = ∫⁻ ω, A.indicator (fun _ => 1) ω * g ω ∂Pr := fun g => by
      rw [← lintegral_indicator mA]
      refine lintegral_congr fun ω => ?_
      by_cases h : ω ∈ A <;> simp [h]
    have e2 : ∀ ω, M (t + 1) ω = M t ω * ENNReal.ofReal (Real.exp (g t ω)) := fun ω => by
      simp only [M]; rw [sum_range_succ, Real.exp_add, ENNReal.ofReal_mul (Real.exp_nonneg _)]
    rw [e1, e1]
    by_cases h : t < n ∧ c t
    · refine le_trans (le_of_eq (lintegral_congr fun ω => ?_)) (T t h.1 (-x0) (fun ω => A.indicator (fun _ => 1) ω * M t ω) ?_)
      · rw [e2, ← mul_assoc]; simp only [g, h, ite_true, and_true]
      · let _ : MeasurableSpace Ω := ℱ t
        exact (measurable_const.indicator hA).mul (mM t)
    · refine le_of_eq (lintegral_congr fun ω => ?_)
      rw [e2]; simp only [g, h, ite_false, Real.exp_zero, ENNReal.ofReal_one, mul_one]

/-- Normal noise is tame. -/
theorem tame_of_noisy {𝒢 : ℕ → MeasurableSpace Ω} (hv : 0 < v) {φ : Ω → ℕ → k → ℝ} {y : Ω → ℕ → ℝ} (mφ : ∀ t, Measurable[𝒢 t] fun ω => φ ω t) (h : Noisy Pr 𝒢 v θ φ y) (t : ℕ) :
    Tame Pr (𝒢 t) v (fun ω => φ ω t ⬝ᵥ θ) fun ω => y ω t := by
  intro x K mK
  rw [h t (fun ω r => K ω * ENNReal.ofReal (Real.exp (x * (r - φ ω t ⬝ᵥ θ) - x ^ 2 * v / 2))) (by
    let _ : MeasurableSpace Ω := 𝒢 t
    have a1 : Measurable fun p : Ω × ℝ => φ p.1 t ⬝ᵥ θ := (meas_dot (mφ t) measurable_const).comp measurable_fst
    refine (mK.comp measurable_fst).mul ?_
    fun_prop)]
  refine lintegral_mono fun ω => le_of_eq ?_
  have e : ∀ r, K ω * ENNReal.ofReal (Real.exp (x * (r - φ ω t ⬝ᵥ θ) - x ^ 2 * v / 2)) * ENNReal.ofReal (Belief.normal (φ ω t ⬝ᵥ θ) v r) = K ω * ENNReal.ofReal (Belief.normal (φ ω t ⬝ᵥ θ + x * v) v r) := fun r => by
    rw [mul_assoc, ← ENNReal.ofReal_mul (Real.exp_nonneg _)]
    congr 2
    unfold Belief.normal
    rw [mul_left_comm, ← Real.exp_add]; congr 2; field_simp; ring
  simp_rw [e]
  rw [lintegral_const_mul _ (by unfold Belief.normal; fun_prop), normal_one _ hv, mul_one]

end Tame
end Bamdp.LifeList

#print axioms Bamdp.LifeList.tame_of_bounded
#print axioms Bamdp.LifeList.sure_tame
#print axioms Bamdp.LifeList.sum_tame
#print axioms Bamdp.LifeList.tame_of_noisy
