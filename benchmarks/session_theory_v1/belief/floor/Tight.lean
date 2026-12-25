import Forget
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# `plan_in_memory` cannot be improved in general

Two families of lives with binary actions and observations, each of any length `N`.
`additive_tight`: the bound of `plan_in_memory`, constant included, is approached to within a factor `1 + 3ε`.
`long_life_tight`: a return in `[0,1]`, prediction loss spread evenly over all `N` steps, and still a true loss of order `√K`
with a constant that does not depend on `N`.
In both, the planning agent is the strict optimum of the model among all agents.
-/

open MeasureTheory ProbabilityTheory InformationTheory Real Budget
open scoped ENNReal NNReal

namespace Floor

/-! ### Coins -/

/-- A coin showing `true` with probability `p` (clamped to `[0,1]`, so that it is always a probability). -/
noncomputable def coin (p : ℝ) : Measure Bool :=
  ENNReal.ofReal (max 0 (min 1 p)) • Measure.dirac true + ENNReal.ofReal (1 - max 0 (min 1 p)) • Measure.dirac false

instance (p : ℝ) : IsProbabilityMeasure (coin p) := ⟨by
  have h0 : 0 ≤ max 0 (min 1 p) := le_max_left _ _
  have h1 : max 0 (min 1 p) ≤ 1 := max_le zero_le_one (min_le_left _ _)
  simp only [coin, add_apply, smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_add h0 (by linarith)]; simp⟩

theorem coin_eq {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    coin p = ENNReal.ofReal p • Measure.dirac true + ENNReal.ofReal (1 - p) • Measure.dirac false := by
  simp [coin, min_eq_right h1, max_eq_right h0]

theorem integral_coin {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (f : Bool → ℝ) : ∫ o, f o ∂coin p = p * f true + (1 - p) * f false := by
  have := Measure.smul_finite (Measure.dirac true) (ENNReal.ofReal_ne_top (r := p))
  have := Measure.smul_finite (Measure.dirac false) (ENNReal.ofReal_ne_top (r := 1 - p))
  rw [coin_eq h0 h1, integral_add_measure (.of_finite) (.of_finite), integral_smul_measure, integral_smul_measure,
    integral_dirac, integral_dirac, ENNReal.toReal_ofReal h0, ENNReal.toReal_ofReal (by linarith), smul_eq_mul, smul_eq_mul]

/-- KL between two coins, in closed form. -/
theorem klDiv_coin {p r : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (r0 : 0 < r) (r1 : r < 1) :
    klDiv (coin p) (coin r) ≠ ∞ ∧
      (klDiv (coin p) (coin r)).toReal = p * log (p / r) + (1 - p) * log ((1 - p) / (1 - r)) := by
  set f : Bool → ℝ≥0∞ := fun o => bif o then ENNReal.ofReal (p / r) else ENNReal.ofReal ((1 - p) / (1 - r)) with hf
  have hfm : Measurable f := measurable_of_finite f
  have hd : coin p = (coin r).withDensity f := by
    refine Measure.ext_of_lintegral _ fun g hg => ?_
    rw [lintegral_withDensity_eq_lintegral_mul _ hfm hg, coin_eq h0 h1, coin_eq r0.le r1.le]
    simp only [lintegral_add_measure, lintegral_smul_measure, lintegral_dirac, Pi.mul_apply, smul_eq_mul, hf, Bool.cond_true, Bool.cond_false,
      ← mul_assoc]
    rw [← ENNReal.ofReal_mul r0.le, ← ENNReal.ofReal_mul (by linarith), mul_div_cancel₀ _ r0.ne',
      mul_div_cancel₀ _ (by linarith : (1 - r) ≠ 0)]
  have hac : coin p ≪ coin r := hd ▸ withDensity_absolutelyContinuous _ _
  refine ⟨klDiv_ne_top hac .of_finite, ?_⟩
  have hrn : (coin p).rnDeriv (coin r) =ᵐ[coin r] f := hd ▸ Measure.rnDeriv_withDensity _ hfm
  rw [toReal_klDiv_eq_integral_klFun hac, integral_congr_ae (g := fun o => klFun (f o).toReal)
    (hrn.mono fun o ho => by simp only [ho]), integral_coin r0.le r1.le]
  have a1 : 0 ≤ p / r := by positivity
  have a2 : 0 ≤ (1 - p) / (1 - r) := div_nonneg (by linarith) (by linarith)
  have r2 : 1 - r ≠ 0 := by linarith
  simp only [hf, Bool.cond_true, Bool.cond_false, ENNReal.toReal_ofReal a1, ENNReal.toReal_ofReal a2, klFun_apply]
  field_simp
  ring

theorem klDiv_coin_pos {p r : ℝ} (h0 : 0 < p) (h1 : p < 1) (r0 : 0 < r) (r1 : r < 1) (h : p ≠ r) :
    klDiv (coin p) (coin r) ≠ 0 := by
  rw [Ne, klDiv_eq_zero_iff]
  intro e
  have := congrArg (fun m : Measure Bool => ∫ o, (bif o then (1 : ℝ) else 0) ∂m) e
  simp only [integral_coin h0.le h1.le, integral_coin r0.le r1.le] at this
  simp at this; exact h this

/-- Second-order size of the KL, sharp in the leading term: true odds tilted by `x`, model tilted the other way by `y`. -/
theorem klDiv_coin_le {x y : ℝ} (hx : 0 < x) (hx' : x ≤ 1 / 2) (hy : 0 ≤ y) (hy' : y ≤ 1 / 2) :
    (klDiv (coin ((1 + x) / 2)) (coin ((1 - y) / 2))).toReal ≤ x ^ 2 / 2 + 4 / 3 * x ^ 4 + x * y + 7 / 4 * y ^ 2 := by
  rw [(klDiv_coin (by linarith) (by linarith) (by linarith) (by linarith)).2]
  have e1 : (1 + x) / 2 / ((1 - y) / 2) = (1 + x) / (1 - y) := by field_simp
  have e2 : (1 - (1 + x) / 2) / (1 - (1 - y) / 2) = (1 - x) / (1 + y) := by
    rw [show 1 - (1 + x) / 2 = (1 - x) / 2 by ring, show 1 - (1 - y) / 2 = (1 + y) / 2 by ring]; field_simp
  rw [e1, e2, log_div (by linarith) (by linarith), log_div (by linarith) (by linarith)]
  have a : log ((1 + x) / (1 - x)) ≤ 2 * x + 8 / 3 * x ^ 3 := by
    have h := log_div_le_sum_range_add hx.le (by linarith) 1
    have : x ^ 3 / (1 - x ^ 2) ≤ 4 / 3 * x ^ 3 := by
      rw [div_le_iff₀ (by nlinarith)]; nlinarith [mul_nonneg (pow_pos hx 3).le (by nlinarith : 0 ≤ 1 / 4 - x ^ 2)]
    norm_num at h; linarith
  rw [log_div (by linarith) (by linarith)] at a
  have b : log (1 + x) + log (1 - x) ≤ -x ^ 2 := by
    rw [← log_mul (by linarith) (by linarith)]
    have := log_le_sub_one_of_pos (x := (1 + x) * (1 - x)) (by nlinarith)
    linarith
  have c : -log (1 - y) ≤ y + 2 * y ^ 2 := by
    have h := one_sub_inv_le_log_of_pos (x := 1 - y) (by linarith)
    have : (1 - y)⁻¹ ≤ 1 + y + 2 * y ^ 2 := by rw [inv_le_iff_one_le_mul₀ (by linarith)]; nlinarith [mul_nonneg hy hy]
    linarith
  have d : -log (1 + y) ≤ -y + y ^ 2 := by
    have h := one_sub_inv_le_log_of_pos (x := 1 + y) (by linarith)
    have : (1 + y)⁻¹ ≤ 1 - y + y ^ 2 := by rw [inv_le_iff_one_le_mul₀ (by linarith)]; nlinarith [pow_nonneg hy 3]
    linarith
  have a' := mul_le_mul_of_nonneg_left a hx.le
  have c' := mul_le_mul_of_nonneg_left c (by linarith : 0 ≤ 1 + x)
  have d' := mul_le_mul_of_nonneg_left d (by linarith : 0 ≤ 1 - x)
  have := mul_nonneg (by linarith : 0 ≤ 1 / 2 - x) (sq_nonneg y)
  nlinarith

/-! ### Lives of binary actions and observations -/

theorem hist_finite_aux : ∀ n, Finite (Hist Bool Bool n) ∧ MeasurableSingletonClass (Hist Bool Bool n)
  | 0 => ⟨inferInstanceAs (Finite PUnit), inferInstanceAs (MeasurableSingletonClass PUnit)⟩
  | n + 1 => by
    obtain ⟨_, _⟩ := hist_finite_aux n
    exact ⟨inferInstanceAs (Finite (Hist Bool Bool n × (Bool × Bool))),
      inferInstanceAs (MeasurableSingletonClass (Hist Bool Bool n × (Bool × Bool)))⟩
instance (n : ℕ) : Finite (Hist Bool Bool n) := (hist_finite_aux n).1
instance (n : ℕ) : MeasurableSingletonClass (Hist Bool Bool n) := (hist_finite_aux n).2

/-- A world in which action `a` shows a fresh coin of bias `p a`. -/
noncomputable def coins (p : Bool → ℝ) : World Bool Bool := fun _ =>
  (⟨fun a => coin (p a), measurable_of_finite _⟩ : Kernel Bool Bool).comap Prod.snd measurable_snd

/-- The agent that always plays `a`. -/
noncomputable def always (a : Bool) : Agent Bool Bool := fun _ => Kernel.const _ (Measure.dirac a)

theorem coins_apply (p : Bool → ℝ) (n : ℕ) (z : Hist Bool Bool n × Bool) : coins p n z = coin (p z.2) := rfl
instance (p : Bool → ℝ) (n : ℕ) : IsMarkovKernel (coins p n) := ⟨fun z => by rw [coins_apply]; infer_instance⟩
instance (a : Bool) (n : ℕ) : IsMarkovKernel (always a n) := by unfold always; infer_instance

variable {p r : Bool → ℝ} {ρ : Agent Bool Bool} [∀ n, IsMarkovKernel (ρ n)]

/-- The history `h` followed by action `a` and observation `o`. -/
def snoc {n : ℕ} (h : Hist Bool Bool n) (a o : Bool) : Hist Bool Bool (n + 1) := (h, a, o)

/-- One step of life, as an iterated average. -/
theorem integral_step (hp : ∀ a, 0 ≤ p a ∧ p a ≤ 1) (n : ℕ) (F : Hist Bool Bool (n + 1) → ℝ) :
    ∫ z, F z ∂life (coins p) ρ (n + 1) =
      ∫ h, ∫ a, (p a * F (snoc h a true) + (1 - p a) * F (snoc h a false)) ∂ρ n h ∂life (coins p) ρ n := by
  refine (Measure.integral_compProd (μ := life (coins p) ρ n) (κ := ρ n ⊗ₖ coins p n) (f := F) .of_finite).trans ?_
  refine integral_congr_ae (.of_forall fun h => ?_)
  dsimp only
  rw [ProbabilityTheory.integral_compProd .of_finite]
  exact integral_congr_ae (.of_forall fun a => by
    dsimp only; rw [coins_apply, integral_coin (hp a).1 (hp a).2]; rfl)

/-- If on the data the truth and the model both show action-independent coins, the step's loss is the KL between the coins. -/
theorem excess_coin {b c : ℝ} (n : ℕ) (hb : ∀ᵐ z ∂data (coins p) ρ n, p z.2 = b) (hc : ∀ᵐ z ∂data (coins p) ρ n, r z.2 = c) :
    excess (coins p) (coins r) ρ n = klDiv (coin b) (coin c) := by
  rw [excess_eq, Measure.compProd_congr (κ := coins p n) (η := Kernel.const _ (coin b)) (hb.mono fun z hz => by
      rw [coins_apply, hz, Kernel.const_apply]),
    Measure.compProd_congr (κ := coins r n) (η := Kernel.const _ (coin c)) (hc.mono fun z hz => by
      rw [coins_apply, hz, Kernel.const_apply]), Measure.compProd_const, Measure.compProd_const,
    ← klDiv_map_of_leftInverse measurable_swap measurable_swap Prod.swap_swap, Measure.prod_swap, Measure.prod_swap,
    ← Measure.compProd_const, ← Measure.compProd_const, klDiv_compProd_left]

theorem data_always (w : World Bool Bool) [∀ n, IsMarkovKernel (w n)] (a : Bool) (n : ℕ) : ∀ᵐ z ∂data w (always a) n, z.2 = a :=
  Measure.ae_compProd_of_ae_ae (measurable_snd (measurableSet_singleton a)) (.of_forall fun _ => by simp [always])

/-! ### Additive returns: the bound is approached, constant included, at every length -/

/-- Total reward: action `true` pays the coin it shows, action `false` pays `1/2`. Every reward is in `[0,1]`. -/
noncomputable def gain : ∀ n, Hist Bool Bool n → ℝ
  | 0, _ => 0
  | n + 1, h => gain n h.1 + if h.2.1 then (if h.2.2 then 1 else 0) else 1 / 2

/-- How often action `true` was played. -/
noncomputable def pulls : ∀ n, Hist Bool Bool n → ℝ
  | 0, _ => 0
  | n + 1, h => pulls n h.1 + if h.2.1 then 1 else 0

/-- Action `true` shows a coin of bias `1/2 + d`, action `false` a fair coin. -/
noncomputable def arm (d : ℝ) : Bool → ℝ := fun a => if a then 1 / 2 + d else 1 / 2

@[simp] theorem gain_snoc {n : ℕ} (h : Hist Bool Bool n) (a o : Bool) :
    gain (n + 1) (snoc h a o) = gain n h + if a then (if o then 1 else 0) else 1 / 2 := rfl
@[simp] theorem pulls_snoc {n : ℕ} (h : Hist Bool Bool n) (a o : Bool) :
    pulls (n + 1) (snoc h a o) = pulls n h + if a then 1 else 0 := rfl

theorem const_add_integral {α : Type*} [Finite α] [MeasurableSpace α] [MeasurableSingletonClass α] (m : Measure α)
    [IsProbabilityMeasure m] (c : ℝ) (f : α → ℝ) : ∫ a, (c + f a) ∂m = c + ∫ a, f a ∂m := by
  rw [integral_add .of_finite .of_finite]; simp

theorem arm_mem {d : ℝ} (hd : |d| ≤ 1 / 2) (a : Bool) : 0 ≤ arm d a ∧ arm d a ≤ 1 := by
  obtain ⟨h1, h2⟩ := abs_le.mp hd
  cases a <;> simp only [arm] <;> constructor <;> norm_num <;> linarith

theorem pulls_nonneg : ∀ n h, 0 ≤ pulls n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (pulls_nonneg n h.1) (by split_ifs <;> norm_num)

/-- Expected gain of any agent whatever: `n/2` plus the tilt times the expected number of plays of `true`. -/
theorem mean_gain {d : ℝ} (hd : |d| ≤ 1 / 2) (n : ℕ) :
    ∫ h, gain n h ∂life (coins (arm d)) ρ n = n / 2 + d * ∫ h, pulls n h ∂life (coins (arm d)) ρ n := by
  induction n with
  | zero => simp [gain, pulls]
  | succ n ih =>
    rw [integral_step (arm_mem hd), integral_step (arm_mem hd)]
    have e1 : ∀ h, ∫ a, (arm d a * gain (n + 1) (snoc h a true) + (1 - arm d a) * gain (n + 1) (snoc h a false)) ∂ρ n h =
        gain n h + 1 / 2 + d * ∫ a, (if a then 1 else 0) ∂ρ n h := fun h => by
      rw [← integral_const_mul, ← const_add_integral]
      refine integral_congr_ae (.of_forall fun a => ?_)
      cases a <;> simp [arm] <;> ring
    have e2 : ∀ h, ∫ a, (arm d a * pulls (n + 1) (snoc h a true) + (1 - arm d a) * pulls (n + 1) (snoc h a false)) ∂ρ n h =
        pulls n h + ∫ a, (if a then 1 else 0) ∂ρ n h := fun h => by
      rw [← const_add_integral]
      refine integral_congr_ae (.of_forall fun a => ?_)
      cases a <;> simp <;> ring
    simp only [e1, e2]
    rw [integral_add .of_finite .of_finite, integral_add .of_finite .of_finite, integral_add .of_finite .of_finite,
      integral_const_mul, ih]
    simp; ring

theorem pulls_always (w : World Bool Bool) [∀ n, IsMarkovKernel (w n)] (a : Bool) (n : ℕ) :
    ∀ᵐ h ∂life w (always a) n, pulls n h = if a then (n : ℝ) else 0 := by
  induction n with
  | zero => simp [pulls]
  | succ n ih =>
    refine Measure.ae_compProd_of_ae_ae (μ := life w (always a) n) (κ := always a n ⊗ₖ w n) (Set.toFinite _).measurableSet ?_
    filter_upwards [ih] with h hh
    refine Kernel.ae_compProd_of_ae_ae (Set.toFinite _).measurableSet ?_
    simp only [always, Kernel.const_apply, ae_dirac_eq, Filter.eventually_pure]
    refine .of_forall fun o => ?_
    cases a <;> simp [pulls, hh]

/-- The total gain of always playing `true` has sub-Gaussian spread `n/4`, the sum of the per-step spreads. -/
theorem gain_subgaussian {d : ℝ} (hd : |d| ≤ 1 / 2) (n : ℕ) :
    HasSubgaussianMGF (fun h => gain n h - n * (1 / 2 + d)) (n / 4) (life (coins (arm d)) (always true) n) := by
  refine ⟨fun t => .of_finite, fun t => ?_⟩
  induction n with
  | zero => simp [mgf, gain]
  | succ n ih =>
    have hd' := arm_mem hd true
    simp only [arm, ite_true] at hd'
    have hH : (1 / 2 + d) * exp (t * (1 - (1 / 2 + d))) + (1 - (1 / 2 + d)) * exp (t * (0 - (1 / 2 + d))) ≤ exp (t ^ 2 / 8) := by
      have h := (hasSubgaussianMGF_of_mem_Icc (μ := coin (1 / 2 + d)) (X := fun o => if o then (1 : ℝ) else 0) (a := 0) (b := 1)
        (measurable_of_finite _).aemeasurable (.of_forall fun o => by cases o <;> simp)).mgf_le t
      rw [mgf, integral_coin hd'.1 hd'.2, integral_coin hd'.1 hd'.2] at h
      convert h using 2 <;> simp; ring
    rw [mgf, integral_step (arm_mem hd)]
    simp only [always, Kernel.const_apply, integral_dirac]
    have e : ∀ h, arm d true * exp (t * (gain (n + 1) (snoc h true true) - ((n + 1 : ℕ) : ℝ) * (1 / 2 + d))) +
        (1 - arm d true) * exp (t * (gain (n + 1) (snoc h true false) - ((n + 1 : ℕ) : ℝ) * (1 / 2 + d))) =
        exp (t * (gain n h - n * (1 / 2 + d))) *
          ((1 / 2 + d) * exp (t * (1 - (1 / 2 + d))) + (1 - (1 / 2 + d)) * exp (t * (0 - (1 / 2 + d)))) := fun h => by
      have s1 : ∀ u : ℝ, exp (t * (gain n h + u - (n + 1) * (1 / 2 + d))) =
          exp (t * (gain n h - n * (1 / 2 + d))) * exp (t * (u - (1 / 2 + d))) := fun u => by rw [← exp_add]; ring_nf
      simp only [arm, gain_snoc, ite_true, Nat.cast_add, Nat.cast_one, Bool.false_eq_true, ite_false, s1]
      ring
    simp only [e]
    rw [integral_mul_const]
    refine (mul_le_mul ih hH (add_nonneg (mul_nonneg hd'.1 (exp_pos _).le) (mul_nonneg (by linarith) (exp_pos _).le)) (exp_pos _).le).trans (le_of_eq ?_)
    rw [← exp_add]; congr 1; push_cast; ring

/-- MAIN (tightness with constants). For every length `N ≥ 1` and every `0 < ε ≤ 1/4` there is a truth `w`, a model `q` and an
additive return with rewards in `[0,1]`, such that the planner `ρq`
* is optimal in the model among all agents `ρ`, losing exactly `ε²` for every expected play of the other action;
* has no prediction loss at all on the data it collects itself;
* loses `N ε` in truth to `ρs`, whose accumulated prediction loss `K` is finite and positive and equally spread over the steps;
and the bound of `plan_in_memory`, `√(2 · (N/4) · K)`, with `N/4` the proved spread of the return, exceeds that loss by a
factor of at most `1 + 3ε`. At `N = 1` the return is in `[0,1]` and the bound is `√(K/2)`. -/
theorem additive_tight {ε : ℝ} (h0 : 0 < ε) (h1 : ε ≤ 1 / 4) {N : ℕ} (hN : 1 ≤ N) :
    let w := coins (arm ε); let q := coins (arm (-ε ^ 2)); let ρs := always true; let ρq := always false
    let K := ∑ n ∈ Finset.range N, excess w q ρs n
    (∀ ρ : Agent Bool Bool, (∀ n, IsMarkovKernel (ρ n)) →
        ∫ h, gain N h ∂life q ρ N = ∫ h, gain N h ∂life q ρq N - ε ^ 2 * ∫ h, pulls N h ∂life q ρ N) ∧
      (∑ n ∈ Finset.range N, excess w q ρq n = 0) ∧
      (∀ n, excess w q ρs n = excess w q ρs 0) ∧ K ≠ ∞ ∧ K ≠ 0 ∧
      HasSubgaussianMGF (fun h => gain N h - ∫ z, gain N z ∂life q ρs N) (N / 4) (life q ρs N) ∧
      ∫ h, gain N h ∂life w ρs N - ∫ h, gain N h ∂life w ρq N = N * ε ∧
      √(2 * (N / 4) * K.toReal) ≤ (1 + 3 * ε) * (∫ h, gain N h ∂life w ρs N - ∫ h, gain N h ∂life w ρq N) := by
  intro w q ρs ρq K
  have hw : |ε| ≤ 1 / 2 := by rw [abs_of_pos h0]; linarith
  have hq : |-ε ^ 2| ≤ 1 / 2 := by rw [abs_neg, abs_of_nonneg (sq_nonneg _)]; nlinarith
  have pt : ∀ v : World Bool Bool, (∀ n, IsMarkovKernel (v n)) → ∫ h, pulls N h ∂life v (always true) N = N := fun v _ => by
    rw [integral_congr_ae (pulls_always v true N)]; simp
  have pf : ∀ v : World Bool Bool, (∀ n, IsMarkovKernel (v n)) → ∫ h, pulls N h ∂life v (always false) N = 0 := fun v _ => by
    rw [integral_congr_ae (pulls_always v false N)]; simp
  have hk : ∀ n, excess w q ρs n = klDiv (coin (1 / 2 + ε)) (coin (1 / 2 + -ε ^ 2)) := fun n =>
    excess_coin n ((data_always w true n).mono fun z hz => by simp [hz, arm]) ((data_always w true n).mono fun z hz => by simp [hz, arm])
  have hf : ∀ n, excess w q ρq n = 0 := fun n => by
    rw [excess_coin (b := 1 / 2) (c := 1 / 2) n ((data_always w false n).mono fun z hz => by simp [hz, arm])
      ((data_always w false n).mono fun z hz => by simp [hz, arm]), klDiv_self]
  have hr : 0 < 1 / 2 + -ε ^ 2 := by nlinarith
  have hK : K = N * klDiv (coin (1 / 2 + ε)) (coin (1 / 2 + -ε ^ 2)) := by simp [K, hk]
  have hloss : ∫ h, gain N h ∂life w ρs N - ∫ h, gain N h ∂life w ρq N = N * ε := by
    rw [mean_gain hw, mean_gain hw, pt w inferInstance, pf w inferInstance]; ring
  refine ⟨fun ρ _ => ?_, by simp [hf], fun n => by rw [hk, hk], ?_, ?_, ?_, hloss, ?_⟩
  · rw [mean_gain hq, mean_gain hq, pf q inferInstance]; ring
  · rw [hK]; exact ENNReal.mul_ne_top (by simp) (klDiv_coin (by linarith) (by linarith) hr (by nlinarith)).1
  · rw [hK]
    exact mul_ne_zero (by simp; omega) (klDiv_coin_pos (by linarith) (by linarith) hr (by nlinarith) (by nlinarith))
  · have := gain_subgaussian hq N
    rwa [show ∫ z, gain N z ∂life q ρs N = N * (1 / 2 + -ε ^ 2) by rw [mean_gain hq, pt q inferInstance]; ring]
  · rw [hloss]
    have hb := klDiv_coin_le (x := 2 * ε) (y := 2 * ε ^ 2) (by linarith) (by linarith) (by positivity) (by nlinarith)
    rw [show (1 + 2 * ε) / 2 = 1 / 2 + ε by ring, show (1 - 2 * ε ^ 2) / 2 = 1 / 2 + -ε ^ 2 by ring] at hb
    apply Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
    rw [hK, ENNReal.toReal_mul, ENNReal.toReal_natCast]
    set k := (klDiv (coin (1 / 2 + ε)) (coin (1 / 2 + -ε ^ 2))).toReal
    have : k ≤ 2 * ((1 + 3 * ε) * ε) ^ 2 := by
      have := mul_nonneg (pow_nonneg h0.le 3) (by linarith : 0 ≤ 1 / 4 - ε)
      nlinarith [pow_pos h0 3, pow_pos h0 4]
    calc 2 * (N / 4) * (N * k) = N ^ 2 / 2 * k := by ring
      _ ≤ N ^ 2 / 2 * (2 * ((1 + 3 * ε) * ε) ^ 2) := by gcongr
      _ = _ := by ring

/-! ### Long lives with a return in `[0,1]`: evenly spread loss still costs `√K` -/

/-- The first action of the life. -/
def first : ∀ n, Hist Bool Bool n → Bool
  | 0, _ => false
  | 1, h => h.2.1
  | n + 2, h => first (n + 1) h.1

/-- Number of `true` observations minus number of `false` ones. -/
noncomputable def lead : ∀ n, Hist Bool Bool n → ℝ
  | 0, _ => 0
  | n + 1, h => lead n h.1 + if h.2.2 then 1 else -1

@[simp] theorem lead_snoc {n : ℕ} (h : Hist Bool Bool n) (a o : Bool) :
    lead (n + 1) (snoc h a o) = lead n h + if o then 1 else -1 := rfl
@[simp] theorem first_snoc_zero (h : Hist Bool Bool 0) (a o : Bool) : first 1 (snoc h a o) = a := rfl
@[simp] theorem first_snoc {n : ℕ} (h : Hist Bool Bool (n + 1)) (a o : Bool) :
    first (n + 2) (snoc h a o) = first (n + 1) h := rfl

/-- First action `false` settles for a sure `1/2`. First action `true` is paid at the end of life by a bounded function of the
`N` observations, centred just below `1/2`. -/
noncomputable def prize (τ : ℝ) (N : ℕ) (h : Hist Bool Bool N) : ℝ :=
  if first N h then (1 / 2 - τ) * (1 + sin (lead N h / √N)) else 1 / 2

/-- Every observation is a coin of odds `(1+x) : (1-x)`, whatever is done. -/
noncomputable def drift (x : ℝ) : World Bool Bool := coins fun _ => (1 + x) / 2
instance (x : ℝ) (n : ℕ) : IsMarkovKernel (drift x n) := by unfold drift; infer_instance

theorem drift_step {x : ℝ} (hx : |x| ≤ 1) (n : ℕ) (F : Hist Bool Bool (n + 1) → ℝ) :
    ∫ z, F z ∂life (drift x) ρ (n + 1) =
      ∫ h, ∫ a, ((1 + x) / 2 * F (snoc h a true) + (1 - (1 + x) / 2) * F (snoc h a false)) ∂ρ n h ∂life (drift x) ρ n := by
  obtain ⟨h1, h2⟩ := abs_le.mp hx
  exact integral_step (p := fun _ => (1 + x) / 2) (fun _ => ⟨by linarith, by linarith⟩) n F

theorem drift_sin {x : ℝ} (hx : |x| ≤ 1) (b : ℝ) (n : ℕ) :
    ∫ h, sin (b * lead (n + 1) h) ∂life (drift x) ρ (n + 1) =
      cos b * ∫ h, sin (b * lead n h) ∂life (drift x) ρ n + x * sin b * ∫ h, cos (b * lead n h) ∂life (drift x) ρ n := by
  rw [drift_step hx, ← integral_const_mul, ← integral_const_mul, ← integral_add .of_finite .of_finite]
  refine integral_congr_ae (.of_forall fun h => ?_)
  simp only [lead_snoc, ite_true, Bool.false_eq_true, ite_false, mul_add, mul_one, mul_neg, sin_add, sin_neg, cos_neg,
    integral_const, probReal_univ, one_smul]
  ring

theorem drift_cos {x : ℝ} (hx : |x| ≤ 1) (b : ℝ) (n : ℕ) :
    ∫ h, cos (b * lead (n + 1) h) ∂life (drift x) ρ (n + 1) =
      cos b * ∫ h, cos (b * lead n h) ∂life (drift x) ρ n - x * sin b * ∫ h, sin (b * lead n h) ∂life (drift x) ρ n := by
  rw [drift_step hx, ← integral_const_mul, ← integral_const_mul, ← integral_sub .of_finite .of_finite]
  refine integral_congr_ae (.of_forall fun h => ?_)
  simp only [lead_snoc, ite_true, Bool.false_eq_true, ite_false, mul_add, mul_one, mul_neg, cos_add, sin_neg, cos_neg,
    integral_const, probReal_univ, one_smul]
  ring

/-- With fair coins nothing an agent does gives the paid function a mean other than zero. -/
theorem fair_first (b : ℝ) : ∀ n, ∫ h, (if first n h then sin (b * lead n h) else 0) ∂life (drift 0) ρ n = 0
  | 0 => by simp [first]
  | 1 => by
    rw [drift_step (by simp)]
    refine (integral_congr_ae (g := fun _ => 0) (.of_forall fun h => ?_)).trans (by simp)
    refine (integral_congr_ae (g := fun _ => 0) (.of_forall fun a => ?_)).trans (by simp)
    have l0 : lead 0 h = 0 := rfl
    cases a <;> simp only [first_snoc_zero, lead_snoc, l0, ite_true, Bool.false_eq_true, ite_false, mul_zero, zero_add, mul_one,
      mul_neg, sin_neg, add_zero]
    ring
  | n + 2 => by
    have ih := fair_first b (n + 1)
    refine Eq.trans ?_ ((congrArg (cos b * ·) ih).trans (mul_zero _))
    rw [drift_step (by simp), ← integral_const_mul]
    refine integral_congr_ae (.of_forall fun h => ?_)
    simp only [first_snoc, lead_snoc, ite_true, Bool.false_eq_true, ite_false, mul_add, mul_one, mul_neg, sin_add, sin_neg,
      cos_neg, integral_const, probReal_univ, one_smul]
    split_ifs <;> ring

theorem first_always (w : World Bool Bool) [∀ n, IsMarkovKernel (w n)] (a : Bool) :
    ∀ n, ∀ᵐ h ∂life w (always a) (n + 1), first (n + 1) h = a
  | 0 => by
    refine Measure.ae_compProd_of_ae_ae (μ := life w (always a) 0) (κ := always a 0 ⊗ₖ w 0) (Set.toFinite _).measurableSet
      (.of_forall fun h => Kernel.ae_compProd_of_ae_ae (Set.toFinite _).measurableSet ?_)
    simp only [always, Kernel.const_apply, ae_dirac_eq, Filter.eventually_pure]
    exact .of_forall fun o => rfl
  | n + 1 => by
    refine Measure.ae_compProd_of_ae_ae (μ := life w (always a) (n + 1)) (κ := always a (n + 1) ⊗ₖ w (n + 1))
      (Set.toFinite _).measurableSet ?_
    filter_upwards [first_always w a n] with h hh
    exact .of_forall fun z => hh

/-- Growth of the sine mean under a small rotation `s` and shrinkage `c` per step. -/
theorem rotation_lower {S C : ℕ → ℝ} {c s : ℝ} (hS : S 0 = 0) (hC : C 0 = 1) (hS' : ∀ n, S (n + 1) = c * S n + s * C n)
    (hC' : ∀ n, C (n + 1) = c * C n - s * S n) (c0 : 0 ≤ c) (c1 : c ≤ 1) (s0 : 0 ≤ s) {N : ℕ}
    (hB : (N * s) ^ 2 / 2 ≤ c ^ N) : N * s * (c ^ N - (N * s) ^ 2 / 2) ≤ S N := by
  set B := (N * s) ^ 2 / 2 with hBdef
  suffices h : ∀ n ≤ N, S n ≤ n * s ∧ C n ≤ 1 ∧ c ^ n - (n * s) ^ 2 / 2 ≤ C n ∧ n * s * (c ^ n - B) ≤ S n from (h N le_rfl).2.2.2
  intro n
  induction n with
  | zero => intro _; simp [hS, hC]
  | succ n ih =>
    intro hn
    obtain ⟨i1, i2, i3, i4⟩ := ih (by omega)
    have hcn : B ≤ c ^ n := hB.trans (pow_le_pow_of_le_one c0 c1 (by omega))
    have hns : 0 ≤ (n : ℝ) * s := by positivity
    have hSn : 0 ≤ S n := (mul_nonneg hns (by linarith)).trans i4
    have hnN : (n : ℝ) * s ≤ N * s := by gcongr; omega
    have hnB : (n * s) ^ 2 / 2 ≤ B := by rw [hBdef]; gcongr
    have hB0 : 0 ≤ B := by positivity
    have hpow : c ^ (n + 1) ≤ c ^ n := pow_le_pow_of_le_one c0 c1 (by omega)
    rw [hS', hC']; push_cast
    refine ⟨?_, ?_, ?_, ?_⟩
    · nlinarith [mul_le_mul_of_nonneg_left i2 s0, mul_le_mul_of_nonneg_right c1 hSn]
    · nlinarith [mul_le_mul_of_nonneg_left i2 c0, mul_nonneg s0 hSn]
    · have a1 := mul_le_mul_of_nonneg_left i3 c0
      have a2 := mul_le_mul_of_nonneg_left i1 s0
      have a3 := mul_le_mul_of_nonneg_right c1 (by positivity : 0 ≤ (n * s) ^ 2 / 2)
      rw [pow_succ]; nlinarith [sq_nonneg s]
    · have a1 := mul_le_mul_of_nonneg_left i4 c0
      have a2 := mul_le_mul_of_nonneg_left (show c ^ (n + 1) - B ≤ C n by linarith) s0
      have a3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right c1 hB0) hns
      rw [pow_succ] at a2 ⊢; nlinarith

/-- MAIN (long lives). For every length `N ≥ 1` and every `0 < κ ≤ 1/2`, with per-step tilt `x = κ/√N`, there is a truth, a model
and a return in `[0,1]` such that the planner `ρq` is optimal in the model among all agents (losing exactly `κ/64` times
the probability of the other first action), every agent has the same prediction loss at every step, the total `K` is
finite, positive and at most `κ²`, and the planner truly loses at least `√K/8` (and at least `κ/9`) to `ρs`.
The constants do not depend on `N`: spreading the prediction loss thinly over a long life does not make it cheaper. -/
theorem long_life_tight {κ : ℝ} (h0 : 0 < κ) (h1 : κ ≤ 1 / 2) {N : ℕ} (hN : 1 ≤ N) :
    let w := drift (κ / √N); let q := drift 0; let ρs := always true; let ρq := always false
    let G := prize (κ / 64) N; let K := ∑ n ∈ Finset.range N, excess w q ρs n
    (∀ h, 0 ≤ G h ∧ G h ≤ 1) ∧
      (∀ ρ : Agent Bool Bool, (∀ n, IsMarkovKernel (ρ n)) →
        ∫ h, G h ∂life q ρ N = ∫ h, G h ∂life q ρq N - κ / 64 * ∫ h, (if first N h then 1 else 0) ∂life q ρ N) ∧
      (∀ ρ : Agent Bool Bool, (∀ n, IsMarkovKernel (ρ n)) → ∀ n, excess w q ρ n = excess w q ρs 0) ∧
      K ≠ ∞ ∧ K ≠ 0 ∧ K.toReal ≤ κ ^ 2 ∧
      √K.toReal / 8 ≤ ∫ h, G h ∂life w ρs N - ∫ h, G h ∂life w ρq N ∧
      κ / 9 ≤ ∫ h, G h ∂life w ρs N - ∫ h, G h ∂life w ρq N := by
  intro w q ρs ρq G K
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set b : ℝ := 1 / √N with hb
  have hsq : 1 ≤ √N := Real.one_le_sqrt.mpr hN'
  have b0 : 0 < b := by positivity
  have b1 : b ≤ 1 := by rw [hb, div_le_one (by linarith)]; exact hsq
  have hNb : N * b ^ 2 = 1 := by rw [hb, div_pow, Real.sq_sqrt (by linarith)]; field_simp
  have hx : κ / √N = κ * b := by rw [hb]; ring
  have x0 : 0 < κ * b := by positivity
  have x1 : κ * b ≤ 1 / 2 := by nlinarith
  have hx1 : |κ * b| ≤ 1 := by rw [abs_of_pos x0]; linarith
  have hG : G = fun h => if first N h then (1 / 2 - κ / 64) * (1 + sin (b * lead N h)) else 1 / 2 := by
    funext h; simp only [G, prize, hb]; congr 4; ring
  obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
  have gf : ∀ v : World Bool Bool, (∀ n, IsMarkovKernel (v n)) → ∫ h, G h ∂life v ρq (m + 1) = 1 / 2 := fun v _ => by
    rw [integral_congr_ae (g := fun _ => 1 / 2) ((first_always v false m).mono fun h hh => by simp [hG, hh])]; simp
  have hk : ∀ ρ : Agent Bool Bool, (∀ n, IsMarkovKernel (ρ n)) → ∀ n,
      excess w q ρ n = klDiv (coin ((1 + κ * b) / 2)) (coin ((1 - 0) / 2)) := fun ρ _ n => by
    simp only [w, q, hx, drift]
    exact excess_coin n (.of_forall fun _ => rfl) (.of_forall fun _ => by simp)
  have hK : K = (m + 1 : ℕ) * klDiv (coin ((1 + κ * b) / 2)) (coin ((1 - 0) / 2)) := by simp [K, hk ρs inferInstance]
  have hKle : K.toReal ≤ 5 / 6 * κ ^ 2 := by
    rw [hK, ENNReal.toReal_mul, ENNReal.toReal_natCast]
    have h := klDiv_coin_le (y := 0) x0 x1 le_rfl (by norm_num)
    have h2 : (κ * b) ^ 4 ≤ (κ * b) ^ 2 / 4 := by nlinarith [mul_nonneg (sq_nonneg (κ * b)) (by nlinarith : 0 ≤ 1 / 4 - (κ * b) ^ 2)]
    calc ((m + 1 : ℕ) : ℝ) * _ ≤ ((m + 1 : ℕ) : ℝ) * (5 / 6 * (κ * b) ^ 2) := by gcongr; linarith
      _ = 5 / 6 * κ ^ 2 * (((m + 1 : ℕ) : ℝ) * b ^ 2) := by ring
      _ = _ := by rw [hNb, mul_one]
  have hsin : 9 / 32 * κ ≤ ∫ h, sin (b * lead (m + 1) h) ∂life w ρs (m + 1) := by
    have sb0 : 3 / 4 * b ≤ sin b := by nlinarith [sin_gt_sub_cube b0, mul_nonneg b0.le (by nlinarith : 0 ≤ 1 - b ^ 2)]
    have sb1 : sin b ≤ b := sin_le b0.le
    have cb0 : 1 - b ^ 2 / 2 ≤ cos b := one_sub_sq_div_two_le_cos
    have hNs : ((m + 1 : ℕ) : ℝ) * (κ * b * sin b) = κ * (((m + 1 : ℕ) : ℝ) * b * sin b) := by ring
    have l1 : 3 / 4 ≤ ((m + 1 : ℕ) : ℝ) * b * sin b := by
      calc (3 / 4 : ℝ) = ((m + 1 : ℕ) : ℝ) * b * (3 / 4 * b) := by linear_combination (-3 / 4) * hNb
        _ ≤ _ := by gcongr
    have l2 : ((m + 1 : ℕ) : ℝ) * b * sin b ≤ 1 := by
      calc _ ≤ ((m + 1 : ℕ) : ℝ) * b * b := by gcongr
        _ = 1 := by linear_combination hNb
    have hc : 1 / 2 ≤ cos b ^ (m + 1) := by
      have h := one_add_mul_le_pow (a := -(b ^ 2 / 2)) (by nlinarith) (m + 1)
      have : (1 + -(b ^ 2 / 2)) ^ (m + 1) ≤ cos b ^ (m + 1) := pow_le_pow_left₀ (by nlinarith) (by linarith) _
      have e : 1 + ((m + 1 : ℕ) : ℝ) * -(b ^ 2 / 2) = 1 / 2 := by linear_combination (-1 / 2) * hNb
      linarith
    set u := ((m + 1 : ℕ) : ℝ) * b * sin b
    have u1 : 3 / 4 * κ ≤ κ * u := by nlinarith
    have u2 : κ * u ≤ 1 / 2 := by nlinarith
    have u3 : (κ * u) ^ 2 / 2 ≤ 1 / 8 := by nlinarith
    have := rotation_lower (S := fun n => ∫ h, sin (b * lead n h) ∂life w ρs n) (C := fun n => ∫ h, cos (b * lead n h) ∂life w ρs n)
      (c := cos b) (s := κ * b * sin b) (N := m + 1) (by simp [lead]) (by simp [lead])
      (fun n => by simp only [w, hx]; exact drift_sin hx1 b n) (fun n => by simp only [w, hx]; exact drift_cos hx1 b n)
      (by nlinarith) (cos_le_one b) (by nlinarith) (by rw [hNs]; linarith)
    rw [hNs] at this
    nlinarith
  have hloss : 1 / 9 * κ + κ / 100 ≤ ∫ h, G h ∂life w ρs (m + 1) - ∫ h, G h ∂life w ρq (m + 1) := by
    rw [gf w inferInstance, integral_congr_ae (g := fun h => (1 / 2 - κ / 64) * (1 + sin (b * lead (m + 1) h)))
      ((first_always w true m).mono fun h hh => by simp [hG, hh]), integral_const_mul, const_add_integral]
    nlinarith
  have hr : (0 : ℝ) < (1 - 0) / 2 := by norm_num
  refine ⟨fun h => ?_, fun ρ _ => ?_, fun ρ _ n => by rw [hk ρ inferInstance, hk ρs inferInstance], ?_, ?_, ?_, ?_, ?_⟩
  · have h2 := neg_one_le_sin (b * lead (m + 1) h); have h3 := sin_le_one (b * lead (m + 1) h)
    simp only [hG]; split_ifs
    · constructor <;> nlinarith
    · norm_num
  · rw [gf q inferInstance]
    have e : ∀ h, G h = 1 / 2 + (-(κ / 64) * (if first (m + 1) h then 1 else 0) +
        (1 / 2 - κ / 64) * (if first (m + 1) h then sin (b * lead (m + 1) h) else 0)) := fun h => by
      simp only [hG]; split_ifs <;> ring
    simp only [e]
    rw [const_add_integral, integral_add .of_finite .of_finite, integral_const_mul, integral_const_mul, fair_first]
    ring
  · rw [hK]; exact ENNReal.mul_ne_top (by simp) (klDiv_coin (by linarith) (by linarith) hr (by norm_num)).1
  · rw [hK]; exact mul_ne_zero (by simp) (klDiv_coin_pos (by linarith) (by linarith) hr (by norm_num) (by linarith))
  · nlinarith [sq_nonneg κ]
  · have : √K.toReal ≤ 24 / 25 * κ := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith [sq_nonneg κ]⟩
    linarith
  · linarith

end Floor
#print axioms Floor.additive_tight
#print axioms Floor.long_life_tight
