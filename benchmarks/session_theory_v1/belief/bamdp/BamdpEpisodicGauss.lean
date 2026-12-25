import BamdpEpisodic
import BamdpRate

/-!
# Decisions inside episodes, with unknown dynamics

`N` episodes of `H` steps. An outcome is `W φ(s, a)` plus Gaussian noise, the next state and the pay are known functions of the outcome,
and `W` has a Gaussian prior that is right: independent rows with one shared covariance. Noise is independent with one known variance.
The memory is the exact KDA memory.

The rule (`Follows`) replans at every step. It plans to the end of the current episode only, inside the memory, with the memory moving as
the plan unfolds, and pays itself `lam` per nat of `log det P` a step removes. There is no sampling and no confidence level.

`episodic_loss` and `episodic_rate` bound its Bayes loss against every history-dependent policy. For pay in `[0, 1]` the loss is at most
`H (√(1.08 N m d J) + 2 J)`, `J` being the log det room of the whole life, about `d log (N H)`. That rate needs `lam` tuned to `N`; for a
fixed `lam` only `episodic_loss` speaks. `Cart` is a world where all hypotheses hold.

Why there is no extra `√H`: a change of world is paid for in relative entropy step by step (`gauss_swap`), against a cautious value whose
caution is paid for once per episode (`oracle_le_index`). Why there are no tails: the exchange rate between the two may depend on the pair
of worlds, and only its mean over two draws from the belief is needed (`apart_mean_mean`).

Borrowed: comparing with a second draw from the belief (posterior sampling, Strens; Osband, Russo and Van Roy), pricing information against
loss (Russo and Van Roy; Hao and Lattimore), log det accounting (linear bandits and linear mixture MDPs).

Assumed: features, noise level, `move` and the prior are known; features are bounded; actions are finite; pay is a function of the outcome
alone, never negative, at most `ρ` per step and `C` per episode; every episode has `H` steps and starts in the same state; the rule's plan
inside the memory is exact, or within `ε` at every memory.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]

section Algebra

variable {P P0 : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

/-- A write lowers the variance of any readout by no larger factor than it lowers the volume. -/
lemma step_form_ge (hv : 0 < v) (hP : P.PosDef) (x : k → ℝ) :
    (x ⬝ᵥ P *ᵥ x) * (Belief.stepP v φ P).det ≤ P.det * (x ⬝ᵥ Belief.stepP v φ P *ᵥ x) := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have hd := Belief.det_stepP (φ := φ) hv hP
  have e : x ⬝ᵥ Belief.stepP v φ P *ᵥ x = x ⬝ᵥ P *ᵥ x - (Belief.spread v P φ)⁻¹ * (φ ⬝ᵥ P *ᵥ x) ^ 2 := by
    have h : Belief.stepP v φ P = P - vecMulVec (Belief.gain v P φ) (φ ᵥ* P) := by
      rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
    have h2 : vecMulVec (Belief.gain v P φ) (φ ᵥ* P) *ᵥ x = (φ ⬝ᵥ P *ᵥ x) • Belief.gain v P φ := by
      rw [vecMulVec_mulVec, ← dotProduct_mulVec]; simp
    rw [h, Matrix.sub_mulVec, h2, dotProduct_sub, dotProduct_smul, Belief.gain, dotProduct_smul, smul_eq_mul, smul_eq_mul, symm_form hP φ x]
    ring
  have cs := form_sq_le hP φ x
  have p0 := hP.det_pos
  have f0 := form_nonneg hP x
  rw [e]
  have hd' : (Belief.stepP v φ P).det = P.det * (v / Belief.spread v P φ) := by field_simp; linarith
  rw [hd', mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ p0.le
  have hsp : Belief.spread v P φ = v + φ ⬝ᵥ P *ᵥ φ := rfl
  rw [mul_div_assoc', div_le_iff₀ hs, sub_mul, mul_right_comm, inv_mul_cancel₀ hs.ne', one_mul, hsp]
  linarith

/-- `u` seen along `φ` is no larger than its length in units of the belief times the belief's width along `φ`. -/
lemma dot_sq_le (hP : P.PosDef) (φ u : k → ℝ) : (φ ⬝ᵥ u) ^ 2 ≤ (φ ⬝ᵥ P *ᵥ φ) * (u ⬝ᵥ P⁻¹ *ᵥ u) := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have h := form_sq_le hP φ (P⁻¹ *ᵥ u)
  have e : P *ᵥ (P⁻¹ *ᵥ u) = u := by rw [mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  rwa [e, dotProduct_comm (P⁻¹ *ᵥ u) u] at h

end Algebra

section Moments

/-- Second moment of a normal around any point. -/
lemma normal_second (b : ℝ) : Integrable (fun t => (t + b) ^ 2 * Belief.normal 0 1 t) ∧ ∫ t, (t + b) ^ 2 * Belief.normal 0 1 t = 1 + b ^ 2 := by
  have e : ∀ t, (t + b) ^ 2 * Belief.normal 0 1 t = gaussianPDFReal 0 1 t • (t + b) ^ 2 := fun t => by
    rw [normal_eq 0 one_pos, smul_eq_mul, mul_comm, Real.toNNReal_one]
  have hL : MemLp (fun t : ℝ => t) 2 (gaussianReal 0 1) := memLp_id_gaussianReal 2
  have i1 : Integrable (fun t : ℝ => t) (gaussianReal 0 1) := hL.integrable (by norm_num)
  have i2 : Integrable (fun t : ℝ => t ^ 2) (gaussianReal 0 1) := hL.integrable_sq
  have v2 : ∫ t, t ^ 2 ∂(gaussianReal 0 1) = 1 := by
    have h := variance_eq_integral (X := fun y : ℝ => y) (μ := gaussianReal 0 1) aemeasurable_id
    rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
    simpa using h.symm
  have e2 : ∀ t : ℝ, (t + b) ^ 2 = t ^ 2 + (2 * b * t + b ^ 2) := fun t => by ring
  have i3 : Integrable (fun t : ℝ => 2 * b * t + b ^ 2) (gaussianReal 0 1) := (i1.const_mul _).add (integrable_const _)
  have i : Integrable (fun t : ℝ => (t + b) ^ 2) (gaussianReal 0 1) := by simp only [e2]; exact i2.add i3
  have hv : ∫ t, (t + b) ^ 2 ∂(gaussianReal 0 1) = 1 + b ^ 2 := by
    simp only [e2]
    rw [integral_add i2 i3, integral_add (i1.const_mul _) (integrable_const _), integral_const_mul, integral_id_gaussianReal, v2]
    simp
  simp only [e]
  constructor
  · rw [gaussianReal_of_var_ne_zero _ one_ne_zero, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at i
    simpa only [toReal_gaussianPDF] using i
  · rw [← integral_gaussianReal_eq_integral_smul one_ne_zero]; exact hv

/-- **Mean squared distance from `a` to a draw from the belief**, in units of the belief: the number of features, plus how far its centre is. -/
lemma energy_mean {P : Matrix k k ℝ} (hP : P.PosDef) (μ a : k → ℝ) :
    Integrable (fun w => Belief.normalVec P μ w * Belief.energy P a w) ∧
      ∫ w, Belief.normalVec P μ w * Belief.energy P a w = Fintype.card k + Belief.energy P a μ := by
  obtain ⟨y, hy, hyP⟩ := Belief.exists_factor hP.inv
  have en : ∀ a w, Belief.energy P a w = ∑ i, (y *ᵥ (w - a)) i ^ 2 := fun a w => by
    rw [Belief.energy, hyP, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]; simp [dotProduct, sq]
  set b := y *ᵥ (μ - a) with hb
  let f : k → k → ℝ → ℝ := fun i l t => (if l = i then (t + b i) ^ 2 else 1) * Belief.normal 0 1 t
  have hf : ∀ i l, Integrable (f i l) := fun i l => by
    by_cases h : l = i
    · simpa [f, h] using (normal_second (b i)).1
    · simpa [f, h] using (Belief.normal_integral 0 one_pos).1
  let F : (k → ℝ) → ℝ := fun z => ∑ i, ∏ l, f i l (z l)
  have iF : ∀ i, Integrable (fun z : k → ℝ => ∏ l, f i l (z l)) := fun i => Integrable.fintype_prod (hf i)
  have hF : Integrable F := integrable_finsetSum _ fun i _ => iF i
  have hFv : ∫ z, F z = Fintype.card k + Belief.energy P a μ := by
    rw [integral_finsetSum _ fun i _ => iF i, en]
    have : ∀ i, ∫ z : k → ℝ, ∏ l, f i l (z l) = 1 + b i ^ 2 := fun i => by
      rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single i]
      · simpa [f] using (normal_second (b i)).2
      · intro l _ h; simpa [f, h] using (Belief.normal_integral 0 one_pos).2
      · simp
    simp only [this, Finset.sum_add_distrib]; simp [hb]
  have cn : Continuous (Belief.normal 0 1) := by unfold Belief.normal; fun_prop
  have cf : ∀ i l, Continuous (f i l) := fun i l => by
    by_cases h : l = i
    · simp only [f, h, ite_true]; fun_prop
    · simp only [f, h, ite_false]; fun_prop
  have hFc : Continuous F := continuous_finsetSum _ fun i _ => continuous_finsetProd _ fun l _ => (cf i l).comp (continuous_apply l)
  obtain ⟨hi, hv⟩ := Belief.integral_comp_matrix hFc hF hy
  have key : ∀ w, Belief.normalVec P μ w * Belief.energy P a w = |y.det| * F (y *ᵥ (w - μ)) := fun w => by
    have e1 : ∀ i, (y *ᵥ (w - a)) i = (y *ᵥ (w - μ)) i + b i := fun i => by
      rw [hb, ← Pi.add_apply, ← mulVec_add]; congr 2; abel
    have e2 : ∀ i, ∏ l, f i l ((y *ᵥ (w - μ)) l) = ((y *ᵥ (w - μ)) i + b i) ^ 2 * ∏ l, Belief.normal 0 1 ((y *ᵥ (w - μ)) l) := fun i => by
      simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]
    have e3 : Belief.normalVec P μ w = |y.det| * ∏ l, Belief.normal 0 1 ((y *ᵥ (w - μ)) l) := by
      rw [Belief.normalVec, Belief.energy_factor hyP, Belief.sqrt_det_factor hyP]
      simp only [Belief.normal, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, mul_one, inv_one, one_mul, sub_zero, mul_inv, inv_inv,
        inv_pow]
      rw [mul_comm ((√(2 * Real.pi) ^ _)⁻¹), mul_assoc]
      congr 2
      exact Finset.prod_congr rfl fun i _ => by congr 1; ring
    simp only [F, e2, en, e1, e3, ← Finset.sum_mul]; ring
  simp only [key]
  refine ⟨(hi.comp_sub_right μ).const_mul _, ?_⟩
  rw [integral_const_mul, integral_sub_right_eq_self (fun w => F (y *ᵥ w)) μ, hv, hFv, ← mul_assoc, mul_inv_cancel₀ (abs_ne_zero.2 hy), one_mul]

end Moments

/-! ### Changing the world -/

section Swap

variable [DecidableEq m] {v : ℝ} {φ : k → ℝ}

lemma lik_mean (hv : 0 < v) (W : m → k → ℝ) (j : m) :
    Integrable (fun y : m → ℝ => y j * Belief.lik v φ W y) ∧ ∫ y : m → ℝ, y j * Belief.lik v φ W y = φ ⬝ᵥ W j := by
  let f : m → ℝ → ℝ := fun l t => (if l = j then t else 1) * Belief.normal (φ ⬝ᵥ W l) v t
  have e : ∀ y : m → ℝ, y j * Belief.lik v φ W y = ∏ l, f l (y l) := fun y => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]; rfl
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · simpa [f, h] using (normal_mean _ hv).1
    · simpa [f, h] using (Belief.normal_integral _ hv).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simpa [f] using (normal_mean (φ ⬝ᵥ W j) hv).2
  · intro l _ h; simpa [f, h] using (Belief.normal_integral (φ ⬝ᵥ W l) hv).2
  · simp

/-- Price of living in `W` with plans made for `W'`: squared difference of the predicted outcomes, over twice the noise. -/
noncomputable def swapCost (v : ℝ) (φ : k → ℝ) (W' W : m → k → ℝ) : ℝ := (2 * v)⁻¹ * ∑ j, (φ ⬝ᵥ (W j - W' j)) ^ 2

/-- Log density ratio of an outcome between two worlds. -/
noncomputable def ratio (v : ℝ) (φ : k → ℝ) (W' W : m → k → ℝ) (y : m → ℝ) : ℝ :=
  ∑ j, (v⁻¹ * (φ ⬝ᵥ (W j - W' j)) * y j + (2 * v)⁻¹ * ((φ ⬝ᵥ W' j) ^ 2 - (φ ⬝ᵥ W j) ^ 2))

lemma ratio_spec (hv : 0 < v) (W' W : m → k → ℝ) (y : m → ℝ) :
    Belief.lik v φ W y * Real.exp (-ratio v φ W' W y) = Belief.lik v φ W' y := by
  unfold Belief.lik ratio
  rw [← Finset.sum_neg_distrib, Real.exp_sum, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [Belief.normal, Belief.normal, mul_assoc, ← Real.exp_add, dotProduct_sub]
  congr 2; field_simp; ring

lemma ratio_mean (hv : 0 < v) (W' W : m → k → ℝ) : Integrable (fun y => ratio v φ W' W y * Belief.lik v φ W y) ∧
    ∫ y, ratio v φ W' W y * Belief.lik v φ W y = swapCost v φ W' W := by
  have hp := Belief.lik_integral (φ := φ) hv W
  have hm := lik_mean (φ := φ) hv W
  have e : ∀ y, ratio v φ W' W y * Belief.lik v φ W y = ∑ j, (v⁻¹ * (φ ⬝ᵥ (W j - W' j)) * (y j * Belief.lik v φ W y)
      + (2 * v)⁻¹ * ((φ ⬝ᵥ W' j) ^ 2 - (φ ⬝ᵥ W j) ^ 2) * Belief.lik v φ W y) := fun y => by
    rw [ratio, Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by ring
  have i : ∀ j, Integrable (fun y => v⁻¹ * (φ ⬝ᵥ (W j - W' j)) * (y j * Belief.lik v φ W y)
      + (2 * v)⁻¹ * ((φ ⬝ᵥ W' j) ^ 2 - (φ ⬝ᵥ W j) ^ 2) * Belief.lik v φ W y) := fun j => ((hm j).1.const_mul _).add (hp.1.const_mul _)
  simp only [e]
  refine ⟨integrable_finsetSum _ fun j _ => i j, ?_⟩
  rw [integral_finsetSum _ fun j _ => i j, swapCost, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_add ((hm j).1.const_mul _) (hp.1.const_mul _), integral_const_mul, integral_const_mul, (hm j).2, hp.2, dotProduct_sub]
  field_simp; ring

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A]

/-- Gibbs' inequality between two worlds with the same Gaussian noise. -/
theorem gauss_swap (G : Setup S A k m) (W' : m → k → ℝ) : (model G).Swap W' fun W s a => swapCost G.v (G.φ s a) W' W := by
  intro W s a F hF l hl hlF hF1
  change ∫ y, Real.log (F y) * Belief.lik G.v (G.φ s a) W y ≤ Real.log (∫ y, F y * Belief.lik G.v (G.φ s a) W' y) + swapCost G.v (G.φ s a) W' W
  set φ := G.φ s a
  have hv := G.v_pos
  have hp := Belief.lik_integral (φ := φ) hv W
  have hq := Belief.lik_integral (φ := φ) hv W'
  have hR := ratio_mean (φ := φ) hv W' W
  have p0 : ∀ W y, 0 ≤ Belief.lik G.v φ W y := fun W y => (model G).lik_nonneg W s a y
  have F0 := fun y => hl.trans_le (hlF y)
  have iF : Integrable fun y => F y * Belief.lik G.v φ W' y := hq.1.bdd_mul (c := 1) hF.aestronglyMeasurable
    (Filter.Eventually.of_forall fun y => by rw [Real.norm_of_nonneg (F0 y).le]; exact hF1 y)
  have iL : Integrable fun y => Real.log (F y) * Belief.lik G.v φ W y := hp.1.bdd_mul (c := -Real.log l) hF.log.aestronglyMeasurable
    (Filter.Eventually.of_forall fun y => by
      rw [Real.norm_of_nonpos (Real.log_nonpos (F0 y).le (hF1 y))]; exact neg_le_neg (Real.log_le_log hl (hlF y)))
  set c := ∫ y, F y * Belief.lik G.v φ W' y with hc
  have c0 : 0 < c := hl.trans_le (DensityModel.mean_mem (p0 W') hq.2 hF hlF hF1).1
  have pt : ∀ y, Real.log (F y) * Belief.lik G.v φ W y ≤ c⁻¹ * (F y * Belief.lik G.v φ W' y)
      + ((Real.log c - 1) * Belief.lik G.v φ W y + ratio G.v φ W' W y * Belief.lik G.v φ W y) := fun y => by
    have ht : 0 < F y * Real.exp (-ratio G.v φ W' W y) / c := div_pos (mul_pos (F0 y) (Real.exp_pos _)) c0
    have h1 := Real.log_le_sub_one_of_pos ht
    rw [Real.log_div (mul_pos (F0 y) (Real.exp_pos _)).ne' c0.ne', Real.log_mul (F0 y).ne' (Real.exp_pos _).ne', Real.log_exp] at h1
    have h2 := mul_le_mul_of_nonneg_right h1 (p0 W y)
    rw [← ratio_spec (φ := φ) hv W' W y]
    have e : F y * Real.exp (-ratio G.v φ W' W y) / c * Belief.lik G.v φ W y
        = c⁻¹ * (F y * (Belief.lik G.v φ W y * Real.exp (-ratio G.v φ W' W y))) := by ring
    rw [← e]; linarith
  have i2 : Integrable fun y => (Real.log c - 1) * Belief.lik G.v φ W y + ratio G.v φ W' W y * Belief.lik G.v φ W y := (hp.1.const_mul _).add hR.1
  refine (integral_mono iL ((iF.const_mul _).add i2) pt).trans (le_of_eq ?_)
  dsimp only [Pi.add_apply]
  rw [integral_add (iF.const_mul _) i2, integral_add (hp.1.const_mul _) hR.1, integral_const_mul, integral_const_mul, ← hc,
    inv_mul_cancel₀ c0.ne', hp.2, hR.2]
  ring

end Swap

/-! ### What a step teaches -/

section Rule

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] [Nonempty k] (G : Setup S A k m)

/-- What one step teaches: the drop of `log det P`, which is `log (1 + variance probed / noise)`. All of it is read from the memory. -/
noncomputable def info {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) : (model G).Info where
  gain z a := Real.log (1 + G.φ z.1 a ⬝ᵥ z.2.1.1 *ᵥ G.φ z.1 a / G.v)
  room n z := room G.v L n z.2.1.1
  gain_meas a := by
    have hP : Measurable fun z : Mem S k m => z.2.1.1 := measurable_subtypeVal.comp measurable_snd.fst
    have hφ : Measurable fun z : Mem S k m => G.φ z.1 a := G.φ_meas.comp (f := fun z : Mem S k m => (z.1, a)) (measurable_fst.prodMk measurable_const)
    exact (((meas_dot hφ (meas_mulVec hP hφ)).div_const _).const_add _).log
  gain_nonneg z a := Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (form_nonneg z.2.1.2 _) G.v_pos.le))
  room_nonneg n z := room_nonneg G.v_pos hL0 z.2.1.2 n
  step n z a _ := room_step G.v_pos (hL z.1 a) z.2.1.2 n

end Rule

/-! ### The price of not knowing the world, once per episode -/

section Price

variable {v : ℝ} {P : Matrix k k ℝ}

/-- Squared distance between two worlds, in units of the belief. -/
noncomputable def apart (P : Matrix k k ℝ) (W' W : m → k → ℝ) : ℝ := ∑ j, Belief.energy P (W' j) (W j)

lemma apart_nonneg (hP : P.PosDef) (W' W : m → k → ℝ) : 0 ≤ apart P W' W := Finset.sum_nonneg fun _ _ => form_nonneg hP.inv _

lemma swapCost_le (hv : 0 < v) (hP : P.PosDef) (φ : k → ℝ) (W' W : m → k → ℝ) :
    swapCost v φ W' W ≤ (2 * v)⁻¹ * ((φ ⬝ᵥ P *ᵥ φ) * apart P W' W) := by
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [apart, Finset.mul_sum]
  exact Finset.sum_le_sum fun j _ => dot_sq_le hP φ _

lemma energy_symm (P : Matrix k k ℝ) (a b : k → ℝ) : Belief.energy P a b = Belief.energy P b a := by
  have : b - a = -(a - b) := by abel
  rw [Belief.energy, Belief.energy, this, mulVec_neg, neg_dotProduct_neg]

variable [DecidableEq m]

lemma apart_mean (hP : P.PosDef) (T : Matrix k m ℝ) (W' : m → k → ℝ) :
    Integrable (fun W => Belief.belief P T W * apart P W' W) ∧
      ∫ W, Belief.belief P T W * apart P W' W = ∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => T i j) := by
  have h := fun j => energy_mean hP (fun i => T i j) (W' j)
  have b := fun j => belief_marginal hP T j (F := fun w => Belief.energy P (W' j) w) (h j).1
  simp only [apart, Finset.mul_sum]
  refine ⟨integrable_finsetSum _ fun j _ => (b j).1, ?_⟩
  rw [integral_finsetSum _ fun j _ => (b j).1]
  exact Finset.sum_congr rfl fun j _ => (b j).2.trans (h j).2

/-- Two draws from the same belief are `2 d` apart on average, per output. -/
lemma apart_mean_mean (hP : P.PosDef) (T : Matrix k m ℝ) :
    Integrable (fun W' : m → k → ℝ => Belief.belief P T W' * ∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => T i j)) ∧
      ∫ W' : m → k → ℝ, Belief.belief P T W' * ∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => T i j)
        = 2 * (Fintype.card m * Fintype.card k) := by
  have h := fun j => energy_mean hP (fun i => T i j) (fun i => T i j)
  have b := fun j => belief_marginal hP T j (F := fun w => Belief.energy P (fun i => T i j) w) (h j).1
  have z : ∀ a : k → ℝ, Belief.energy P a a = 0 := fun a => by simp [Belief.energy]
  have hB := Belief.belief_integral hP T
  have e : ∀ W' : m → k → ℝ, Belief.belief P T W' * ∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => T i j) =
      ∑ j, (Belief.belief P T W' * Fintype.card k + Belief.belief P T W' * Belief.energy P (fun i => T i j) (W' j)) := fun W' => by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by rw [energy_symm]; ring
  have i : ∀ j, Integrable (fun W' : m → k → ℝ => Belief.belief P T W' * Fintype.card k
      + Belief.belief P T W' * Belief.energy P (fun i => T i j) (W' j)) := fun j => (hB.1.mul_const _).add (b j).1
  simp only [e]
  refine ⟨integrable_finsetSum _ fun j _ => i j, ?_⟩
  rw [integral_finsetSum _ fun j _ => i j]
  have : ∀ j, ∫ W' : m → k → ℝ, (Belief.belief P T W' * Fintype.card k + Belief.belief P T W' * Belief.energy P (fun i => T i j) (W' j)) =
      2 * Fintype.card k := fun j => by
    rw [integral_add (hB.1.mul_const _) (b j).1, integral_mul_const, hB.2, (b j).2, (h j).2, z]; ring
  simp only [this, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring

/-- Bonus per unit of caution. It tends to `1 / 2` as the write-off level `ℓ` tends to `0`. -/
noncomputable def slack (ℓ : ℝ) : ℝ := Real.exp ℓ * (Real.exp ℓ - 1) / (2 * ℓ)

lemma slack_nonneg {ℓ : ℝ} (hℓ : 0 < ℓ) : 0 ≤ slack ℓ :=
  div_nonneg (mul_nonneg (Real.exp_pos _).le (by have := Real.add_one_le_exp ℓ; linarith)) (by positivity)

lemma le_log_chord {x ℓ : ℝ} (hx : 0 ≤ x) (hℓ : 0 < ℓ) (h : Real.log (1 + x) ≤ ℓ) : x ≤ (Real.exp ℓ - 1) / ℓ * Real.log (1 + x) := by
  have p : 0 < 1 + x := by linarith
  set u := Real.log (1 + x) with hu
  have u0 : 0 ≤ u := Real.log_nonneg (by linarith)
  have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ ℓ) (show 0 ≤ 1 - u / ℓ from sub_nonneg.2 ((div_le_one hℓ).2 h))
    (show 0 ≤ u / ℓ from div_nonneg u0 hℓ.le) (by ring)
  simp only [smul_eq_mul, Real.exp_zero, mul_zero, zero_add, mul_one, div_mul_cancel₀ _ hℓ.ne'] at hc
  rw [hu, Real.exp_log p, ← hu] at hc
  have e : (Real.exp ℓ - 1) / ℓ * u = u / ℓ * Real.exp ℓ - u / ℓ := by ring
  rw [e]; linarith

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] [Nonempty k] [Finite A] [Nonempty A] [MeasurableSingletonClass A]
  {G : Setup S A k m} {r : (m → ℝ) → ℝ} {ρ L C κ ℓ lam : ℝ} {H : ℕ} {s0 : S}

/-- **Knowing the world for one episode is worth at most `C² m d / (4 κ)` more than the index.** The number of steps in the episode does not
appear. -/
theorem known_le_index (hr : Measurable r) (h0 : ∀ y, 0 ≤ r y) (hρ : ∀ y, r y ≤ ρ) (E : Episodes G.move r H s0 C) (hC : 0 < C) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hκ : 0 < κ) (hℓ : 0 < ℓ) (hlam : κ * slack ℓ + C / ℓ ≤ lam) (z : Mem S k m) (hz : E.on H z.1) :
    (model G).known r H z.1 z ≤ (model G).index r (info G hL0 hL) lam H z + C ^ 2 / (4 * κ) * (Fintype.card m * Fintype.card k) := by
  have hP := z.2.1.2
  have hv := G.v_pos
  set P := z.2.1.1 with hPd
  have dP := hP.det_pos
  have cost : ∀ (ε : ℝ), 0 < ε → ∀ (W' W : m → k → ℝ) (z' : Mem S k m) (a : A),
      (∀ x, (x ⬝ᵥ P *ᵥ x) * z'.2.1.1.det ≤ P.det * (x ⬝ᵥ z'.2.1.1 *ᵥ x)) → Real.log P.det - Real.log z'.2.1.1.det < ℓ →
      (info G hL0 hL).gain z' a < ℓ →
      swapCost G.v (G.φ z'.1 a) W' W / ((apart P W' W + ε) / κ) ≤ κ * slack ℓ * (info G hL0 hL).gain z' a := by
    intro ε hε W' W z' a h1 h2 h3
    set φ := G.φ z'.1 a with hφ
    have dP' := z'.2.1.2.det_pos
    set P' := z'.2.1.1 with hP'
    have X0 := apart_nonneg hP W' W
    have q0 := form_nonneg hP φ
    have q1 := form_nonneg z'.2.1.2 φ
    have g3 : Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v) < ℓ := h3
    have r1 : P.det ≤ Real.exp ℓ * P'.det := by
      have := Real.exp_le_exp.2 h2.le
      rwa [Real.exp_sub, Real.exp_log dP, Real.exp_log dP', div_le_iff₀ dP'] at this
    have r2 : φ ⬝ᵥ P *ᵥ φ ≤ Real.exp ℓ * (φ ⬝ᵥ P' *ᵥ φ) := by
      have := (h1 φ).trans (mul_le_mul_of_nonneg_right r1 q1)
      refine le_of_mul_le_mul_right (this.trans_eq (by ring)) dP'
    have r3 := le_log_chord (div_nonneg q1 hv.le) hℓ g3.le
    have r4 : swapCost G.v φ W' W / ((apart P W' W + ε) / κ) ≤ κ * ((2 * G.v)⁻¹ * (φ ⬝ᵥ P *ᵥ φ)) := by
      rw [div_div_eq_mul_div, div_le_iff₀ (by linarith)]
      have c0 : 0 ≤ (2 * G.v)⁻¹ * (φ ⬝ᵥ P *ᵥ φ) := by positivity
      have := swapCost_le hv hP φ W' W
      have h5 : (2 * G.v)⁻¹ * ((φ ⬝ᵥ P *ᵥ φ) * apart P W' W) ≤ (2 * G.v)⁻¹ * (φ ⬝ᵥ P *ᵥ φ) * (apart P W' W + ε) := by
        rw [← mul_assoc]; exact mul_le_mul_of_nonneg_left (by linarith) c0
      calc _ ≤ (2 * G.v)⁻¹ * (φ ⬝ᵥ P *ᵥ φ) * (apart P W' W + ε) * κ := mul_le_mul_of_nonneg_right (this.trans h5) hκ.le
        _ = _ := by ring
    have r5 : (2 * G.v)⁻¹ * (φ ⬝ᵥ P *ᵥ φ) ≤ slack ℓ * Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v) := by
      calc (2 * G.v)⁻¹ * (φ ⬝ᵥ P *ᵥ φ) ≤ (2 * G.v)⁻¹ * (Real.exp ℓ * (φ ⬝ᵥ P' *ᵥ φ)) := mul_le_mul_of_nonneg_left r2 (by positivity)
        _ = Real.exp ℓ / 2 * (φ ⬝ᵥ P' *ᵥ φ / G.v) := by field_simp
        _ ≤ Real.exp ℓ / 2 * ((Real.exp ℓ - 1) / ℓ * Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v)) := mul_le_mul_of_nonneg_left r3 (by positivity)
        _ = _ := by unfold slack; field_simp
    refine r4.trans ((mul_le_mul_of_nonneg_left r5 hκ.le).trans_eq ?_)
    change _ = κ * slack ℓ * Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v)
    ring
  have one : ∀ ε > 0, ∀ W', (model G).oracle r H W' z.1 ≤ (model G).index r (info G hL0 hL) lam H z
      + C ^ 2 / 8 * ((∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => z.2.2 i j) + ε) / κ) := by
    intro ε hε W'
    have hA := apart_mean hP z.2.2 W'
    have hB := Belief.belief_integral hP z.2.2
    have e : ∀ W, Belief.belief P z.2.2 W * ((apart P W' W + ε) / κ) = κ⁻¹ * (Belief.belief P z.2.2 W * apart P W' W) + ε / κ * Belief.belief P z.2.2 W :=
      fun W => by ring
    have i : Integrable fun W => Belief.belief P z.2.2 W * ((apart P W' W + ε) / κ) := by
      simp only [e]; exact (hA.1.const_mul _).add (hB.1.const_mul _)
    have mη : Measurable fun W : m → k → ℝ => (apart P W' W + ε) / κ := by
      have : Continuous fun W : m → k → ℝ => (apart P W' W + ε) / κ := by unfold apart Belief.energy; fun_prop
      exact this.measurable
    have h := DensityModel.oracle_le_index (D := model G) (I := info G hL0 hL) (θ' := W') hr h0 hρ E hC (gauss_swap G W')
      (η := fun W => (apart P W' W + ε) / κ) (fun W => div_pos (by linarith [apart_nonneg hP W' W]) hκ) mη
      (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hlam
      (Inv := fun z' : Mem S k m => ∀ x, (x ⬝ᵥ P *ᵥ x) * z'.2.1.1.det ≤ P.det * (x ⬝ᵥ z'.2.1.1 *ᵥ x))
      (spent := fun z' : Mem S k m => Real.log P.det - Real.log z'.2.1.1.det)
      (fun z' a y h x => by
        have p' := z'.2.1.2
        have d1 := p'.det_pos
        have d2 := (Belief.stepP_posDef (φ := G.φ z'.1 a) hv p').det_pos
        have g1 := step_form_ge (φ := G.φ z'.1 a) hv p' x
        change (x ⬝ᵥ P *ᵥ x) * (Belief.stepP G.v (G.φ z'.1 a) z'.2.1.1).det ≤ P.det * (x ⬝ᵥ Belief.stepP G.v (G.φ z'.1 a) z'.2.1.1 *ᵥ x)
        refine le_of_mul_le_mul_right ?_ d1
        have g2 := mul_le_mul_of_nonneg_right (h x) d2.le
        have g3 := mul_le_mul_of_nonneg_left g1 dP.le
        linarith)
      (fun z' a y => by
        have := logdet_step (φ := G.φ z'.1 a) hv z'.2.1.2
        change Real.log P.det - Real.log (Belief.stepP G.v (G.φ z'.1 a) z'.2.1.1).det = Real.log P.det - Real.log z'.2.1.1.det
          + Real.log (1 + G.φ z'.1 a ⬝ᵥ z'.2.1.1 *ᵥ G.φ z'.1 a / G.v)
        linarith)
      (fun W z' a => cost ε hε W' W z' a) (z := z) hz (fun x => (mul_comm _ _).le) (sub_self _) i
    refine h.trans (le_of_eq ?_)
    congr 2
    change ∫ W, Belief.belief P z.2.2 W * ((apart P W' W + ε) / κ) = _
    simp only [e]
    rw [integral_add (hA.1.const_mul _) (hB.1.const_mul _), integral_const_mul, integral_const_mul, hA.2, hB.2]; ring
  have two : ∀ ε > 0, (model G).known r H z.1 z ≤ (model G).index r (info G hL0 hL) lam H z
      + C ^ 2 / 8 * ((2 * (Fintype.card m * Fintype.card k) + ε) / κ) := by
    intro ε hε
    have hA := apart_mean_mean hP z.2.2
    have hB := Belief.belief_integral hP z.2.2
    set J := (model G).index r (info G hL0 hL) lam H z
    have e : ∀ W' : m → k → ℝ, Belief.belief P z.2.2 W' * (J + C ^ 2 / 8 * ((∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => z.2.2 i j) + ε) / κ))
        = (J + C ^ 2 / 8 * (ε / κ)) * Belief.belief P z.2.2 W'
          + C ^ 2 / 8 / κ * (Belief.belief P z.2.2 W' * ∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => z.2.2 i j)) := fun W' => by ring
    have b := DensityModel.oracle_mem (D := model G) hr h0 hρ H
    have iO := DensityModel.int_belief (D := model G) (DensityModel.oracle_meas_world hr H z.1) (C := H * ρ)
      (fun W => by rw [abs_of_nonneg (b W _).1]; exact (b W _).2) z
    calc (model G).known r H z.1 z ≤ ∫ W' : m → k → ℝ, ((J + C ^ 2 / 8 * (ε / κ)) * Belief.belief P z.2.2 W'
          + C ^ 2 / 8 / κ * (Belief.belief P z.2.2 W' * ∑ j, (Fintype.card k + Belief.energy P (W' j) fun i => z.2.2 i j))) := by
          refine integral_mono iO ((hB.1.const_mul _).add (hA.1.const_mul _)) fun W' => ?_
          dsimp only
          rw [← e]
          exact mul_le_mul_of_nonneg_left (one ε hε W') ((model G).belief_nonneg z W')
      _ = _ := by rw [integral_add (hB.1.const_mul _) (hA.1.const_mul _), integral_const_mul, integral_const_mul, hB.2, hA.2]; ring
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have h := two (8 * κ * δ / C ^ 2) (by positivity)
  refine h.trans (le_of_eq ?_)
  field_simp; ring

end Price

/-! ### The loss of a life -/

section Loss

variable [DecidableEq m] {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] [Nonempty k] [Finite A] [Nonempty A] [MeasurableSingletonClass A]
  {G : Setup S A k m} {r : (m → ℝ) → ℝ} {ρ L C κ ℓ lam ε J : ℝ} {H : ℕ} {s0 : S}

/-- `g h z` is the action taken from memory `z` when `h` steps of the episode follow this one. It is within `ε` of the best value of
expected pay to the end of the episode, computed inside the memory, plus `lam` nats-price for what the steps teach. -/
structure Follows (G : Setup S A k m) (r : (m → ℝ) → ℝ) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (lam ε : ℝ)
    (g : ℕ → Mem S k m → A) : Prop where
  meas : ∀ h, Measurable (g h)
  near : ∀ h z a, (model G).score r (info G hL0 hL) lam h z a ≤ (model G).score r (info G hL0 hL) lam h z (g h z) + ε

/-- With `n` steps of life to go, `(n - 1) % H` of them remain in the episode after this one. -/
def clock (H : ℕ) (g : ℕ → Mem S k m → A) (n : ℕ) : Mem S k m → A := g ((n - 1) % H)

/-- The exact rule exists and can be chosen measurably. -/
lemma exists_follows (hr : Measurable r) (h0 : ∀ y, 0 ≤ r y) (hρ : ∀ y, r y ≤ ρ) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hlam : 0 ≤ lam) : ∃ g, Follows G r hL0 hL lam 0 g := by
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun h z a => (model G).score r (info G hL0 hL) lam h z a) fun h a =>
    (DensityModel.look_meas hr (DensityModel.index_mem (D := model G) (I := info G hL0 hL) hr h0 hρ hlam h).1 a).add
      (((info G hL0 hL).gain_meas a).const_mul lam)
  exact ⟨g, hg.meas, fun h z a => by rw [add_zero]; exact hg.le h z a⟩

/-- **Episodic loss with unknown dynamics.** `N` episodes of `H` steps, `W` drawn from the Gaussian belief in `z0`. Against every
history-dependent policy, the rule loses at most a price for not knowing `W`, paid once per episode, plus `lam` times the information
there is to be had in the whole life. -/
theorem episodic_loss (hr : Measurable r) (h0 : ∀ y, 0 ≤ r y) (hρ : ∀ y, r y ≤ ρ) (E : Episodes G.move r H s0 C) (hC : 0 < C)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hκ : 0 < κ) (hℓ : 0 < ℓ) (hlam : κ * slack ℓ + C / ℓ ≤ lam)
    {g : ℕ → Mem S k m → A} (hg : Follows G r hL0 hL lam ε g) {z0 : Mem S k m} (hz : z0.1 = s0) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn r 1 z0 (N * H) π
        - (model G).bayesReturn r 1 z0 (N * H) ((model G).play z0 (N * H) (clock H g) fun _ => hg.meas _)
      ≤ N * (C ^ 2 / (4 * κ) * (Fintype.card m * Fintype.card k)) + (N * H : ℕ) * ε + lam * room G.v L (N * H) z0.2.1.1 := by
  have lam0 : 0 ≤ lam := le_trans (add_nonneg (mul_nonneg hκ.le (slack_nonneg hℓ)) (by positivity)) hlam
  let F : Plans Unit (Mem S k m) A :=
    { act := fun n _ => clock H g n, next := fun _ _ _ => (), act_meas := fun n => (hg.meas _).comp measurable_snd, next_meas := fun _ _ => measurable_const }
  have hb : IsGreedy ((model G).memory.planV r 1 F) (fun _ _ => ()) := ⟨fun _ => measurable_const, fun _ _ _ => le_rfl⟩
  refine DensityModel.priced_life_loss (D := model G) (I := info G hL0 hL) hr h0 hρ lam0 E F () (fun _ _ => rfl) (fun n z => ?_)
    (fun z h => ?_) hb hz N π
  · refine ciSup_le fun a => ?_
    have := hg.near (n % H) z a
    change (model G).score r (info G hL0 hL) lam (n % H) z a ≤ (model G).score r (info G hL0 hL) lam (n % H) z (g ((n + 1 - 1) % H) z) + ε
    rwa [Nat.add_sub_cancel]
  · have h' : z.1 = s0 := h
    have := known_le_index hr h0 hρ E hC hL0 hL hκ hℓ hlam z (h' ▸ E.start)
    rwa [h'] at this

/-- The price per nat that balances the two terms, for `N` episodes with at most `J` nats to be had. -/
noncomputable def price (C ℓ M J : ℝ) (N : ℕ) : ℝ := C * (√(N * M * slack ℓ * J) / (2 * J) + 1 / ℓ)

lemma slack_pos {ℓ : ℝ} (hℓ : 0 < ℓ) : 0 < slack ℓ :=
  div_pos (mul_pos (Real.exp_pos _) (by have := Real.add_one_lt_exp hℓ.ne'; linarith)) (by positivity)

/-- **The rate**, for a rule told `N` in advance. `H` enters through the most an episode can pay, `C`, through the logarithm in `J`, and
through planning error if there is any. -/
theorem episodic_rate [Nonempty m] (hr : Measurable r) (h0 : ∀ y, 0 ≤ r y) (hρ : ∀ y, r y ≤ ρ) (E : Episodes G.move r H s0 C) (hC : 0 < C)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hℓ : 0 < ℓ) {N : ℕ} (hN : 0 < N) {z0 : Mem S k m} (hz : z0.1 = s0)
    (hJ : 0 < J) (hroom : room G.v L (N * H) z0.2.1.1 ≤ J) {g : ℕ → Mem S k m → A}
    (hg : Follows G r hL0 hL (price C ℓ (Fintype.card m * Fintype.card k) J N) ε g) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn r 1 z0 (N * H) π
        - (model G).bayesReturn r 1 z0 (N * H) ((model G).play z0 (N * H) (clock H g) fun _ => hg.meas _)
      ≤ C * (√(N * (Fintype.card m * Fintype.card k) * slack ℓ * J) + J / ℓ) + (N * H : ℕ) * ε := by
  have w := slack_pos hℓ
  have M0 : (0 : ℝ) < Fintype.card m * Fintype.card k := mul_pos (Nat.cast_pos.2 Fintype.card_pos) (Nat.cast_pos.2 Fintype.card_pos)
  set M : ℝ := Fintype.card m * Fintype.card k with hM
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have q0 : 0 < √(N * M * slack ℓ * J) := Real.sqrt_pos.2 (by positivity)
  have q2 : √(N * M * slack ℓ * J) ^ 2 = N * M * slack ℓ * J := Real.sq_sqrt (by positivity)
  set q := √(N * M * slack ℓ * J) with hq
  have p0 : 0 ≤ price C ℓ M J N := by unfold price; rw [← hq]; positivity
  have h := episodic_loss (κ := C * q / (2 * slack ℓ * J)) hr h0 hρ E hC hL0 hL (by positivity) hℓ
    (by unfold price; rw [← hq]; exact le_of_eq (by field_simp)) hg hz N π
  refine h.trans ?_
  have h1 := mul_le_mul_of_nonneg_left hroom p0
  have e1 : N * (C ^ 2 / (4 * (C * q / (2 * slack ℓ * J))) * M) = C * q / 2 := by
    have : N * (C ^ 2 / (4 * (C * q / (2 * slack ℓ * J))) * M) = C * (N * M * slack ℓ * J) / (2 * q) := by field_simp; ring
    rw [this, ← q2]; field_simp
  have e2 : price C ℓ M J N * J = C * q / 2 + C * (J / ℓ) := by unfold price; rw [← hq]; field_simp
  rw [← hM, e1]; linarith

lemma exp_one_bounds : 2.7 ≤ Real.exp 1 ∧ Real.exp 1 ≤ 2.72 := by
  have h1 := Real.sum_le_exp_of_nonneg (zero_le_one' ℝ) 6
  have h2 := Real.exp_bound' (zero_le_one' ℝ) le_rfl (n := 7) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h1 h2
  norm_num at h1 h2 ⊢
  constructor <;> linarith

lemma slack_half : slack (1 / 2) ≤ 1.08 := by
  have h1 := exp_one_bounds.2
  have h2 := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 1 / 2 by norm_num) 5
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h2
  have e : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by rw [← Real.exp_add]; norm_num
  have : slack (1 / 2) = Real.exp 1 - Real.exp (1 / 2) := by rw [slack, mul_sub, e]; norm_num
  rw [this]; norm_num at h2 ⊢; linarith

/-- Pay in `[0, 1]` per step and an exact rule: loss at most `H (√(1.08 N m d J) + 2 J)`. -/
theorem episodic_rate_unit [Nonempty m] (hr : Measurable r) (h0 : ∀ y, 0 ≤ r y) (hρ : ∀ y, r y ≤ 1) (E : Episodes G.move r H s0 H) (hH : 0 < H)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) {N : ℕ} (hN : 0 < N) {z0 : Mem S k m} (hz : z0.1 = s0)
    (hJ : 0 < J) (hroom : room G.v L (N * H) z0.2.1.1 ≤ J) {g : ℕ → Mem S k m → A}
    (hg : Follows G r hL0 hL (price H (1 / 2) (Fintype.card m * Fintype.card k) J N) 0 g) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn r 1 z0 (N * H) π
        - (model G).bayesReturn r 1 z0 (N * H) ((model G).play z0 (N * H) (clock H g) fun _ => hg.meas _)
      ≤ H * (√(1.08 * (N * (Fintype.card m * Fintype.card k) * J)) + 2 * J) := by
  have h := episodic_rate hr h0 hρ E (Nat.cast_pos.2 hH) hL0 hL (by norm_num) hN hz hJ hroom hg π
  refine h.trans ?_
  rw [mul_zero, add_zero]
  refine mul_le_mul_of_nonneg_left (add_le_add (Real.sqrt_le_sqrt ?_) (le_of_eq (by ring))) (Nat.cast_nonneg H)
  have : (0 : ℝ) ≤ N * (Fintype.card m * Fintype.card k) * J := by positivity
  nlinarith [slack_half]

/-- With exact planning the bound per episode tends to `0` as life gets longer, at any episode length. The rule is retuned for each `N`. -/
theorem episodic_rate_vanishes (P : Matrix k k ℝ) (hP : P.PosDef) {v L : ℝ} (hv : 0 < v) (hL : 0 < L) (C ℓ M : ℝ) {H : ℕ} (hH : 0 < H) :
    Filter.Tendsto (fun N : ℕ => C * (√(N * M * slack ℓ * room v L (N * H) P) + room v L (N * H) P / ℓ) / N) Filter.atTop (nhds 0) := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hc : 0 < H * (L / v) := mul_pos (Nat.cast_pos.2 hH) (div_pos hL hv)
  have h1 := rate_vanishes 1 0 (M * slack ℓ / 2) (Real.log P.det) (Fintype.card k) P⁻¹.trace _ hc (trace_inv_pos hP) hd
  have h2 := (rate_vanishes 1 0 (1 / 2) (Real.log P.det) (Fintype.card k) P⁻¹.trace _ hc (trace_inv_pos hP) hd).pow 2
  have e : ∀ N : ℕ, Real.log P.det + Fintype.card k * Real.log ((P⁻¹.trace + N * (H * (L / v))) / Fintype.card k) = room v L (N * H) P := fun N => by
    rw [room]; push_cast; rw [mul_assoc]
  simp only [e, add_zero, one_mul] at h1 h2
  have h3 := (h1.add (h2.div_const ℓ)).const_mul C
  rw [zero_pow two_ne_zero, zero_div, add_zero, mul_zero] at h3
  refine h3.congr' ((Filter.eventually_gt_atTop 0).mono fun N hN => ?_)
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have r0 := room_nonneg hv hL.le hP (N * H)
  have s1 : √(N * room v L (N * H) P) ^ 2 = N * room v L (N * H) P := Real.sq_sqrt (by positivity)
  have a1 : 2 * (N : ℝ) * (M * slack ℓ / 2) * room v L (N * H) P = N * M * slack ℓ * room v L (N * H) P := by ring
  have a2 : 2 * (N : ℝ) * (1 / 2) * room v L (N * H) P = N * room v L (N * H) P := by ring
  simp only [a1, a2, div_pow, s1]
  field_simp

end Loss

/-! ### A world where every hypothesis holds

A position in `[-1, 1]` and a choice of push. Where the push leads and what it pays are both unknown linear functions of position and push,
seen through noise. Pay is clipped to `[0, 1]`. After `H` steps the position returns to `0`. -/

namespace Cart

/-- Clip to `[l, 1]`. -/
noncomputable def clip (l x : ℝ) : ℝ := max l (min 1 x)

lemma clip_meas (l : ℝ) : Measurable (clip l) := measurable_const.max (measurable_const.min measurable_id)
lemma clip_ge (l x : ℝ) : l ≤ clip l x := le_max_left _ _
lemma clip_le {l : ℝ} (h : l ≤ 1) (x : ℝ) : clip l x ≤ 1 := max_le h (min_le_left _ _)

noncomputable def cart (H : ℕ) : Setup (ℕ × ℝ) Bool (Fin 2) (Fin 2) where
  φ s a := ![clip (-1) s.2, if a then 1 else 0]
  φ_meas := by
    refine measurable_pi_iff.2 fun i => ?_
    fin_cases i
    · exact (clip_meas _).comp measurable_fst.snd
    · exact (Measurable.of_discrete (f := fun a : Bool => if a then (1 : ℝ) else 0)).comp measurable_snd
  v := 1
  v_pos := one_pos
  move s _ y := if s.1 + 1 < H then (s.1 + 1, clip (-1) (y 0)) else (0, 0)
  move_meas := by
    have h1 : Measurable fun p : ((ℕ × ℝ) × Bool) × (Fin 2 → ℝ) => p.1.1.1 := measurable_fst.fst.fst
    have h2 : Measurable fun n : ℕ => n + 1 := Measurable.of_discrete
    refine Measurable.ite ?_ ((h2.comp h1).prodMk ((clip_meas _).comp ((measurable_pi_apply 0).comp measurable_snd))) measurable_const
    exact h1 (MeasurableSet.of_discrete (s := {n : ℕ | n + 1 < H}))

noncomputable def pay (y : Fin 2 → ℝ) : ℝ := clip 0 (y 1)

lemma pay_meas : Measurable pay := (clip_meas _).comp (measurable_pi_apply 1)

lemma feat (H : ℕ) (s : ℕ × ℝ) (a : Bool) : (cart H).φ s a ⬝ᵥ (cart H).φ s a ≤ 2 := by
  have h1 := clip_ge (-1) s.2
  have h2 := clip_le (l := -1) (by norm_num) s.2
  have : clip (-1) s.2 * clip (-1) s.2 ≤ 1 := by nlinarith
  cases a <;> simp [cart, dotProduct, Fin.sum_univ_two] <;> linarith

def episodes {H : ℕ} (hH : 0 < H) : Episodes (cart H).move pay H (0, 0) H where
  on h s := if h = 0 then s = (0, 0) else s.1 + h = H
  start := by simp [hH.ne']
  step {h s} a o hs := by
    simp only [Nat.succ_ne_zero, ite_false] at hs
    by_cases h0 : h = 0
    · subst h0; simp only [cart, ite_true]; rw [ite_eq_right (by omega)]
    · simp only [h0, ite_false, cart]; rw [ite_eq_left (by omega)]; dsimp only; omega
  reset hs := by simpa using hs
  cap h _ := h
  cap_nonneg h _ := Nat.cast_nonneg h
  cap_step {h _} _ o _ := by have := clip_le (l := 0) zero_le_one (o 1); simp only [pay]; push_cast; linarith
  cap_le {h s} hs := by
    by_cases h0 : h = 0
    · subst h0; simp
    · simp only [h0, ite_false] at hs; exact Nat.cast_le.2 (by omega)

/-- Standard normal prior on all four numbers. -/
noncomputable def start : Mem (ℕ × ℝ) (Fin 2) (Fin 2) := ((0, 0), ⟨1, PosDef.one⟩, 0)

lemma room_cart (H N : ℕ) : room (cart H).v 2 (N * H) start.2.1.1 = 2 * Real.log (1 + N * H) := by
  simp only [room, start, cart, det_one, Real.log_one, inv_one, trace_one, Fintype.card_fin, zero_add]
  push_cast; congr 2; ring

/-- The rule for `N` episodes of the cart. -/
def Rule (H N : ℕ) (g : ℕ → Mem (ℕ × ℝ) (Fin 2) (Fin 2) → Bool) : Prop :=
  Follows (cart H) pay zero_le_two (feat H) (price H (1 / 2) (Fintype.card (Fin 2) * Fintype.card (Fin 2)) (2 * Real.log (1 + N * H)) N) 0 g

/-- **All hypotheses hold together**, at every episode length and count: the exact rule exists, and whatever follows it has the stated
loss. -/
theorem cart_loss {H N : ℕ} (hH : 0 < H) (hN : 0 < N) :
    (∃ g, Rule H N g) ∧ ∀ g (hg : Rule H N g) (π : Policy Bool (Fin 2 → ℝ)),
      (model (cart H)).bayesReturn pay 1 start (N * H) π
          - (model (cart H)).bayesReturn pay 1 start (N * H) ((model (cart H)).play start (N * H) (clock H g) fun _ => hg.meas _)
        ≤ H * (√(1.08 * (N * 4 * (2 * Real.log (1 + N * H)))) + 2 * (2 * Real.log (1 + N * H))) := by
  have x0 : (0 : ℝ) < N * H := mul_pos (Nat.cast_pos.2 hN) (Nat.cast_pos.2 hH)
  have J0 : 0 < 2 * Real.log (1 + N * H) := mul_pos two_pos (Real.log_pos (by linarith))
  have p0 : 0 ≤ price H (1 / 2) (Fintype.card (Fin 2) * Fintype.card (Fin 2)) (2 * Real.log (1 + N * H)) N := by unfold price; positivity
  have b0 : ∀ y, 0 ≤ pay y := fun y => clip_ge _ _
  have b1 : ∀ y, pay y ≤ 1 := fun y => clip_le zero_le_one _
  refine ⟨exists_follows (G := cart H) pay_meas b0 b1 zero_le_two (feat H) p0, fun g hg π => ?_⟩
  have h := episodic_rate_unit pay_meas b0 b1 (episodes hH) hH zero_le_two (feat H) hN (z0 := start) rfl J0 (room_cart H N).le hg π
  refine h.trans (le_of_eq ?_)
  norm_num

/-- In numbers: over 100000 episodes of 10 steps, no policy beats the rule by more than 35400. For scale, simulated and not proved: knowing
the world earns about 478000, and a fair coin loses about 116000 to that. -/
theorem cart_hundred_thousand (g : ℕ → Mem (ℕ × ℝ) (Fin 2) (Fin 2) → Bool) (hg : Rule 10 100000 g) (π : Policy Bool (Fin 2 → ℝ)) :
    (model (cart 10)).bayesReturn pay 1 start (100000 * 10) π
        - (model (cart 10)).bayesReturn pay 1 start (100000 * 10)
            ((model (cart 10)).play start (100000 * 10) (clock 10 g) fun _ => hg.meas _) ≤ 35400 := by
  refine ((cart_loss (H := 10) (N := 100000) (by norm_num) (by norm_num)).2 g hg π).trans ?_
  have l1 : Real.log (1 + (100000 : ℕ) * (10 : ℕ)) ≤ 14 := by
    rw [Real.log_le_iff_le_exp (by positivity)]
    have h2 : Real.exp 14 = Real.exp 1 ^ 14 := by rw [← Real.exp_natCast_mul]; norm_num
    rw [h2]
    refine le_trans ?_ (pow_le_pow_left₀ (by norm_num) exp_one_bounds.1 14)
    norm_num
  generalize Real.log (1 + (100000 : ℕ) * (10 : ℕ)) = x at l1 ⊢
  have l2 : √(1.08 * ((100000 : ℕ) * 4 * (2 * x))) ≤ 3480 := by
    refine Real.sqrt_le_iff.2 ⟨by norm_num, ?_⟩
    push_cast at l1 ⊢; linarith
  push_cast at l1 l2 ⊢; linarith

end Cart

end Bamdp.Gaussian

section Axioms

#print axioms Bamdp.Gaussian.known_le_index
#print axioms Bamdp.Gaussian.episodic_loss
#print axioms Bamdp.Gaussian.episodic_rate
#print axioms Bamdp.Gaussian.episodic_rate_unit
#print axioms Bamdp.Gaussian.episodic_rate_vanishes
#print axioms Bamdp.Gaussian.Cart.cart_loss
#print axioms Bamdp.Gaussian.Cart.cart_hundred_thousand

end Axioms
