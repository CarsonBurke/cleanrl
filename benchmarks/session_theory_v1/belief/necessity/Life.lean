import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Tactic

/-! # One life in an unknown world: definitions, and the Gaussian facts used everywhere -/

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal ENNReal

namespace Necessity

variable {A : Type*}

/-- Everything the agent can use from now on: the time and all rewards since the merge (padded with zeros).
Its own past actions are a function of these, so this is the full history. -/
abbrev Policy (A : Type*) := ℕ → (ℕ → ℝ) → A

/-- `Y t a` is the reward that behaviour `a` would pay at time `t`. Only the chosen one is seen. -/
def hist (π : Policy A) (Y : ℕ → A → ℝ) : ℕ → ℕ → ℝ
  | 0 => 0
  | t + 1 => Function.update (hist π Y t) t (Y t (π t (hist π Y t)))

def act (π : Policy A) (Y : ℕ → A → ℝ) (t : ℕ) : A := π t (hist π Y t)

/-- Expected (noise-free) reward collected over the rest of life in the world with behaviour values `θ`. -/
def earned (π : Policy A) (θ : A → ℝ) (Y : ℕ → A → ℝ) (H : ℕ) : ℝ := ∑ t ∈ range H, θ (act π Y t)

def table (θ : A → ℝ) (H : ℕ) (ε : Fin H × A → ℝ) : ℕ → A → ℝ :=
  fun t a => θ a + if h : t < H then ε (⟨t, h⟩, a) else 0

noncomputable def noise (A : Type*) [Fintype A] (H : ℕ) (s : ℝ≥0) : Measure (Fin H × A → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 s

instance [Fintype A] (H : ℕ) (s : ℝ≥0) : IsProbabilityMeasure (noise A H s) := by
  unfold noise; infer_instance

/-- Value of `π` over the remaining `H` steps when the belief about behaviour values is `Q`, noise variance `s`. -/
noncomputable def value [Fintype A] (Q : Measure (A → ℝ)) (s : ℝ≥0) (H : ℕ) (π : Policy A) : ℝ :=
  ∫ p, earned π p.1 (table p.1 H p.2) H ∂(Q.prod (noise A H s))

/-! ### Measurability and integrability -/

section Meas
variable [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A]

/-- Policies are measurable in the history at every time. -/
def Meas (π : Policy A) : Prop := ∀ t, Measurable (π t)

lemma measurable_pick {Ω : Type*} [MeasurableSpace Ω] {f : Ω → A} {g : Ω → A → ℝ} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun ω => g ω (f ω) := by
  classical
  have : (fun ω => g ω (f ω)) = fun ω => ∑ a, if f ω = a then g ω a else 0 := by
    funext ω; simp
  rw [this]
  refine Finset.measurable_sum _ fun a _ => ?_
  exact Measurable.ite (hf (measurableSet_singleton a)) ((measurable_pi_apply a).comp hg) measurable_const

lemma measurable_hist {π : Policy A} (hπ : Meas π) (t : ℕ) : Measurable fun Y : ℕ → A → ℝ => hist π Y t := by
  induction t with
  | zero => exact measurable_const
  | succ t ih =>
    have h1 : Measurable fun Y : ℕ → A → ℝ => Y t (π t (hist π Y t)) :=
      measurable_pick ((hπ t).comp ih) (measurable_pi_apply t)
    refine Measurable.of_eval fun u => ?_
    by_cases hu : u = t
    · subst hu; simpa [hist] using h1
    · simpa [hist, Function.update_of_ne hu, Function.comp_def] using (measurable_pi_apply u).comp ih

lemma measurable_act {π : Policy A} (hπ : Meas π) (t : ℕ) : Measurable fun Y : ℕ → A → ℝ => act π Y t :=
  (hπ t).comp (measurable_hist hπ t)

omit [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma measurable_table (H : ℕ) : Measurable fun p : (A → ℝ) × (Fin H × A → ℝ) => table p.1 H p.2 := by
  refine Measurable.of_eval fun t => Measurable.of_eval fun a => ?_
  unfold table
  by_cases h : t < H <;> simp only [h, dite_true, dite_false] <;> fun_prop

lemma measurable_earned {Ω : Type*} [MeasurableSpace Ω] {π : Policy A} (hπ : Meas π) {θ : Ω → A → ℝ}
    {Y : Ω → ℕ → A → ℝ} (hθ : Measurable θ) (hY : Measurable Y) (H : ℕ) :
    Measurable fun ω => earned π (θ ω) (Y ω) H :=
  Finset.measurable_sum _ fun t _ => measurable_pick ((measurable_act hπ t).comp hY) hθ

omit [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma abs_earned_le (π : Policy A) (θ : A → ℝ) (Y : ℕ → A → ℝ) (H : ℕ) :
    |earned π θ Y H| ≤ H * ∑ a, |θ a| := by
  unfold earned
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ t ∈ range H, |θ (act π Y t)| ≤ ∑ _t ∈ range H, ∑ a, |θ a| :=
        Finset.sum_le_sum fun t _ => Finset.single_le_sum (f := fun a => |θ a|) (fun a _ => abs_nonneg _) (mem_univ _)
    _ = H * ∑ a, |θ a| := by simp

lemma integrable_earned {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {π : Policy A} (hπ : Meas π) {θ : Ω → A → ℝ}
    {Y : Ω → ℕ → A → ℝ} (hθ : Measurable θ) (hY : Measurable Y) (H : ℕ) (hi : ∀ a, Integrable (fun ω => θ ω a) P) :
    Integrable (fun ω => earned π (θ ω) (Y ω) H) P := by
  refine Integrable.mono' (g := fun ω => H * ∑ a, |θ ω a|) ?_ (measurable_earned hπ hθ hY H).aestronglyMeasurable
    (.of_forall fun ω => by simpa using abs_earned_le π (θ ω) (Y ω) H)
  exact (integrable_finsetSum _ fun a _ => (hi a).abs).const_mul _

end Meas

/-! ### Gaussian facts -/

lemma integrable_id_gauss (m : ℝ) (v : ℝ≥0) : Integrable (fun x => x) (gaussianReal m v) :=
  (memLp_id_gaussianReal (μ := m) (v := v) 1).integrable le_rfl

lemma integral_sq_gauss (v : ℝ≥0) : ∫ x, x ^ 2 ∂gaussianReal 0 v = v := by
  have h := variance_fun_id_gaussianReal (μ := 0) (v := v)
  have hm : MemLp (fun x : ℝ => x) 2 (gaussianReal 0 v) := memLp_id_gaussianReal (μ := 0) (v := v) 2
  rw [variance_eq_sub hm] at h
  simpa using h

lemma integrable_sq_gauss (m : ℝ) (v : ℝ≥0) : Integrable (fun x => x ^ 2) (gaussianReal m v) :=
  (memLp_id_gaussianReal (μ := m) (v := v) 2).integrable_sq

lemma integral_abs_gauss_le (v : ℝ≥0) : ∫ x, |x| ∂gaussianReal 0 v ≤ √v := by
  have h := ProbabilityTheory.variance_nonneg (fun x => |x|) (gaussianReal 0 v)
  have hm : MemLp (fun x : ℝ => |x|) 2 (gaussianReal 0 v) := (memLp_id_gaussianReal (μ := 0) (v := v) 2).abs
  rw [variance_eq_sub hm] at h
  have e : (∫ x, ((fun x : ℝ => |x|) ^ 2) x ∂gaussianReal 0 v) = v := by simpa using integral_sq_gauss v
  rw [e] at h
  exact Real.le_sqrt_of_sq_le (by linarith)

/-- `E[max(x,0)] = sqrt(v / 2π)`. -/
lemma integral_pos_gauss (v : ℝ≥0) : ∫ x, max x 0 ∂gaussianReal 0 v = √(v / (2 * Real.pi)) := by
  rcases eq_or_ne v 0 with rfl | hv
  · simp [gaussianReal_zero_var]
  have hv' : (0 : ℝ) < v := by positivity
  rw [integral_gaussianReal_eq_integral_smul hv]
  have e : (fun x => gaussianPDFReal 0 v x • max x 0) =
      Set.indicator (Set.Ioi 0) fun x => gaussianPDFReal 0 v x * x := by
    funext x
    by_cases hx : 0 < x
    · simp [hx, max_eq_left hx.le]
    · simp [hx, max_eq_right (not_lt.1 hx)]
  rw [e, integral_indicator measurableSet_Ioi]
  have hd : ∀ x ∈ Set.Ici (0 : ℝ), HasDerivAt (fun x => -(v : ℝ) * gaussianPDFReal 0 v x)
      (gaussianPDFReal 0 v x * x) x := by
    intro x _
    unfold gaussianPDFReal
    have h1 : HasDerivAt (fun x : ℝ => -(x - 0) ^ 2 / (2 * v)) (-(2 * x) / (2 * v)) x := by
      have := ((hasDerivAt_pow 2 x).neg).div_const (2 * (v : ℝ))
      simpa using this
    convert (h1.exp.const_mul (√(2 * Real.pi * v))⁻¹).const_mul (-(v : ℝ)) using 1
    field_simp
  have hlim : Filter.Tendsto (fun x => -(v : ℝ) * gaussianPDFReal 0 v x) Filter.atTop (nhds 0) := by
    have h2 : Filter.Tendsto (fun x : ℝ => -(x - 0) ^ 2 / (2 * v)) Filter.atTop Filter.atBot := by
      have h3 : Filter.Tendsto (fun x : ℝ => (1 / (2 * (v : ℝ))) * x ^ 2) Filter.atTop Filter.atTop :=
        (Filter.tendsto_pow_atTop two_ne_zero).const_mul_atTop (by positivity)
      refine (Filter.tendsto_neg_atTop_atBot.comp h3).congr fun x => ?_
      simp; ring
    have h4 := ((Real.tendsto_exp_atBot.comp h2).const_mul (√(2 * Real.pi * v))⁻¹).const_mul (-(v : ℝ))
    simpa [gaussianPDFReal, Function.comp_def] using h4
  have hint : IntegrableOn (fun x => gaussianPDFReal 0 v x * x) (Set.Ioi 0) := by
    refine integrableOn_Ioi_deriv_of_nonneg' hd (fun x hx => ?_) hlim
    exact mul_nonneg (gaussianPDFReal_nonneg _ _ _) (le_of_lt hx)
  rw [integral_Ioi_of_hasDerivAt_of_tendsto' hd hint hlim]
  have hπ := Real.pi_pos
  rw [eq_comm, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by simp [gaussianPDFReal]; positivity)]
  simp only [gaussianPDFReal, sub_self, zero_sub, neg_mul, neg_neg]
  have hs : √(2 * Real.pi * v) * √(2 * Real.pi * v) = 2 * Real.pi * v := Real.mul_self_sqrt (by positivity)
  have hs' : √(2 * Real.pi * v) ≠ 0 := by positivity
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, neg_zero, zero_div, Real.exp_zero, mul_one]
  rw [show (v : ℝ) * (√(2 * Real.pi * v))⁻¹ * (v * (√(2 * Real.pi * v))⁻¹)
    = v * v / (√(2 * Real.pi * v) * √(2 * Real.pi * v)) by field_simp, hs]
  field_simp

/-- **Value of a noisy sign.** For centred jointly Gaussian `X, S`: acting on the sign of `S` earns
`cov(X,S) / sqrt(2π Var S)`. Exact. -/
lemma integral_mul_pos {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {X S : Ω → ℝ}
    (hG : HasGaussianLaw (fun ω => (X ω, S ω)) P) (hmX : Measurable X) (hmS : Measurable S)
    (hX : ∫ ω, X ω ∂P = 0) (hS : ∫ ω, S ω ∂P = 0) (hv : Var[S; P] ≠ 0) :
    ∫ ω, (if 0 < S ω then X ω else 0) ∂P = cov[X, S; P] / √(2 * Real.pi * Var[S; P]) := by
  set V := Var[S; P] with hV
  have hV0 : 0 < V := lt_of_le_of_ne (variance_nonneg _ _) (Ne.symm hv)
  set κ := cov[X, S; P] / V with hκ
  have gX : HasGaussianLaw X P := hG.fst
  have gS : HasGaussianLaw S P := hG.snd
  have iX := gX.integrable
  have iS := gS.integrable
  let U : Ω → ℝ := fun ω => X ω - κ * S ω
  have hU0 : ∫ ω, U ω ∂P = 0 := by
    simp only [U]; rw [integral_sub iX (iS.const_mul _), integral_const_mul, hX, hS]; simp
  have hUS : HasGaussianLaw (fun ω => (U ω, S ω)) P := by
    have := hG.map_fun ((ContinuousLinearMap.fst ℝ ℝ ℝ - κ • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
      (ContinuousLinearMap.snd ℝ ℝ ℝ))
    simpa [U] using this
  have hcov : cov[U, S; P] = 0 := by
    have : cov[U, S; P] = cov[X, S; P] - κ * cov[S, S; P] := by
      simp only [U]
      rw [covariance_fun_sub_left gX.memLp_two (gS.memLp_two.const_mul _) gS.memLp_two, covariance_const_mul_left]
    rw [this, covariance_self hmS.aemeasurable, hκ, ← hV]; field_simp; ring
  have hind : IndepFun U S P := hUS.indepFun_of_covariance_eq_zero hcov
  have hmU : Measurable U := hmX.sub (hmS.const_mul _)
  let f : ℝ → ℝ := fun y => if 0 < y then 1 else 0
  have hf : Measurable f := Measurable.ite measurableSet_Ioi measurable_const measurable_const
  have hind' : IndepFun U (fun ω => f (S ω)) P := hind.comp measurable_id hf
  have split : ∀ ω, (if 0 < S ω then X ω else 0) = κ * max (S ω) 0 + U ω * f (S ω) := by
    intro ω
    by_cases h : 0 < S ω
    · simp [h, f, U, max_eq_left h.le]
    · simp [h, f, max_eq_right (not_lt.1 h)]
  have i1 : Integrable (fun ω => max (S ω) 0) P := iS.pos_part
  have i2 : Integrable (fun ω => U ω * f (S ω)) P := by
    refine Integrable.mono' (iX.sub (iS.const_mul κ)).abs (hmU.mul (hf.comp hmS)).aestronglyMeasurable
      (.of_forall fun ω => ?_)
    by_cases h : 0 < S ω <;> simp [f, h, U]
  simp_rw [split]
  rw [integral_add (i1.const_mul _) i2, integral_const_mul,
    hind'.integral_fun_mul_eq_mul_integral hmU.aestronglyMeasurable (hf.comp hmS).aestronglyMeasurable, hU0, zero_mul,
    add_zero]
  have hlaw : P.map S = gaussianReal 0 V.toNNReal := by rw [gS.map_eq_gaussianReal, hS]
  have : ∫ ω, max (S ω) 0 ∂P = ∫ x, max x 0 ∂(P.map S) :=
    (integral_map hmS.aemeasurable (f := fun x : ℝ => max x 0) (by fun_prop)).symm
  rw [this, hlaw, integral_pos_gauss, Real.coe_toNNReal _ hV0.le, hκ, Real.sqrt_div hV0.le,
    Real.sqrt_mul (by positivity) V]
  have h1 : √V * √V = V := Real.mul_self_sqrt hV0.le
  have h2 : √V ≠ 0 := by positivity
  have h3 : √(2 * Real.pi) ≠ 0 := by positivity
  field_simp
  rw [Real.sq_sqrt hV0.le]

end Necessity
