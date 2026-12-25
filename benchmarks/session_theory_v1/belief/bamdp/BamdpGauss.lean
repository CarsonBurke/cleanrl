import BamdpDiscounted
import Gauss
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Topology.Instances.Matrix

/-!
# The linear-Gaussian world with a KDA memory meets every hypothesis, with unbounded rewards

World: `y = W φ(s, a) + noise`, `W` unknown with a Gaussian prior, features bounded, `y` holding next state and reward.
Memory: physical state, coverage `P`, readout `S`. The reward may be any measurable function of `y` of linear growth.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]

/-! ### Linear algebra of one step -/

section Algebra

variable {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

lemma symm_form (hP : P.PosDef) (x y : k → ℝ) : y ⬝ᵥ P *ᵥ x = x ⬝ᵥ P *ᵥ y := by
  have ht : Pᵀ = P := by simpa [conjTranspose_eq_transpose_of_trivial] using hP.isHermitian.eq
  rw [dotProduct_mulVec, ← mulVec_transpose, ht, dotProduct_comm]

lemma form_nonneg (hP : P.PosDef) (x : k → ℝ) : 0 ≤ x ⬝ᵥ P *ᵥ x := by
  simpa only [star_trivial] using hP.posSemidef.dotProduct_mulVec_nonneg x

lemma form_sq_le (hP : P.PosDef) (x y : k → ℝ) : (x ⬝ᵥ P *ᵥ y) ^ 2 ≤ (x ⬝ᵥ P *ᵥ x) * (y ⬝ᵥ P *ᵥ y) := by
  have h : ∀ t : ℝ, 0 ≤ (y ⬝ᵥ P *ᵥ y) * (t * t) + (2 * (x ⬝ᵥ P *ᵥ y)) * t + x ⬝ᵥ P *ᵥ x := by
    intro t
    have := form_nonneg hP (x + t • y)
    simp only [mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul,
      symm_form hP x y] at this
    linarith
  have := discrim_le_zero h
  rw [discrim] at this
  linarith

lemma row_abs_le (hP : P.PosDef) (φ : k → ℝ) (i : k) : |(P *ᵥ φ) i| ≤ √(P i i) * √(φ ⬝ᵥ P *ᵥ φ) := by
  have h := form_sq_le hP (Pi.single i 1) φ
  simp only [single_dotProduct, one_mul, mulVec_single_one, col_apply] at h
  rw [← Real.sqrt_mul hP.posSemidef.diag_nonneg]
  exact Real.abs_le_sqrt h

/-- Total standard deviation the memory carries. -/
noncomputable def doubt (P : Matrix k k ℝ) : ℝ := ∑ i, √(P i i)

lemma doubt_nonneg (P : Matrix k k ℝ) : 0 ≤ doubt P := Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _

lemma sqrt_form_le (hP : P.PosDef) {B : ℝ} (hB : ∀ i, |φ i| ≤ B) : √(φ ⬝ᵥ P *ᵥ φ) ≤ B * doubt P := by
  set q := √(φ ⬝ᵥ P *ᵥ φ) with hq
  have h : q * q ≤ B * doubt P * q := by
    rw [hq, Real.mul_self_sqrt (form_nonneg hP φ), ← hq]
    calc φ ⬝ᵥ P *ᵥ φ ≤ ∑ i, |φ i| * |(P *ᵥ φ) i| :=
          Finset.sum_le_sum fun i _ => (le_abs_self _).trans_eq (abs_mul _ _)
      _ ≤ ∑ i, B * (√(P i i) * q) := Finset.sum_le_sum fun i _ =>
          mul_le_mul (hB i) (row_abs_le hP φ i) (abs_nonneg _) ((abs_nonneg _).trans (hB i))
      _ = B * doubt P * q := by rw [doubt, Finset.mul_sum, Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
  rcases (Real.sqrt_nonneg (φ ⬝ᵥ P *ᵥ φ)).eq_or_lt with h0 | h0
  · rcases isEmpty_or_nonempty k with hk | ⟨⟨i⟩⟩
    · simp [hq, dotProduct, doubt]
    · rw [hq, ← h0]; exact mul_nonneg ((abs_nonneg _).trans (hB i)) (doubt_nonneg P)
  · exact le_of_mul_le_mul_right h h0

lemma sqrt_spread_le (hv : 0 < v) (hP : P.PosDef) {B : ℝ} (hB : ∀ i, |φ i| ≤ B) :
    √(Belief.spread v P φ) ≤ √v + B * doubt P := by
  have h0 := form_nonneg hP φ
  have h1 : √(Belief.spread v P φ) ≤ √v + √(φ ⬝ᵥ P *ᵥ φ) := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    have := mul_nonneg (Real.sqrt_nonneg v) (Real.sqrt_nonneg (φ ⬝ᵥ P *ᵥ φ))
    rw [add_sq, Real.sq_sqrt hv.le, Real.sq_sqrt h0, Belief.spread]
    linarith
  exact h1.trans (by gcongr; exact sqrt_form_le hP hB)

lemma gain_le (hv : 0 < v) (hP : P.PosDef) (i : k) :
    |Belief.gain v P φ i| * √(Belief.spread v P φ) ≤ √(P i i) := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have h1 : √(φ ⬝ᵥ P *ᵥ φ) ≤ √(Belief.spread v P φ) := Real.sqrt_le_sqrt (by unfold Belief.spread; linarith)
  have h2 := (row_abs_le hP φ i).trans (mul_le_mul_of_nonneg_left h1 (Real.sqrt_nonneg _))
  rw [Belief.gain, Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_pos (inv_pos.2 hs)]
  calc (Belief.spread v P φ)⁻¹ * |(P *ᵥ φ) i| * √(Belief.spread v P φ)
      ≤ (Belief.spread v P φ)⁻¹ * (√(P i i) * √(Belief.spread v P φ)) * √(Belief.spread v P φ) := by gcongr
    _ = √(P i i) * ((Belief.spread v P φ)⁻¹ * (√(Belief.spread v P φ) * √(Belief.spread v P φ))) := by ring
    _ = √(P i i) := by rw [Real.mul_self_sqrt hs.le, inv_mul_cancel₀ hs.ne', mul_one]

lemma stepP_diag_le (hv : 0 < v) (hP : P.PosDef) (i : k) : Belief.stepP v φ P i i ≤ P i i := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have ht : Pᵀ = P := by simpa [conjTranspose_eq_transpose_of_trivial] using hP.isHermitian.eq
  have e : Belief.stepP v φ P i i = P i i - Belief.gain v P φ i * (P *ᵥ φ) i := by
    have h1 : (φ ᵥ* P) i = (P *ᵥ φ) i := by rw [← mulVec_transpose, ht]
    rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul, ← h1]
    simp [vecMulVec_apply]
  rw [e, Belief.gain, Pi.smul_apply, smul_eq_mul, mul_assoc]
  have := mul_nonneg (inv_pos.2 hs).le (mul_self_nonneg ((P *ᵥ φ) i))
  linarith

lemma doubt_step_le (hv : 0 < v) (hP : P.PosDef) : doubt (Belief.stepP v φ P) ≤ doubt P :=
  Finset.sum_le_sum fun i _ => Real.sqrt_le_sqrt (stepP_diag_le hv hP i)

lemma stepS_abs_le (S : Matrix k m ℝ) (y : m → ℝ) (i : k) (j : m) :
    |Belief.stepS v φ y P S i j| ≤ |S i j| + |Belief.gain v P φ i| * |y j - φ ⬝ᵥ fun i => S i j| := by
  have h := congrFun (Belief.stepS_col (v := v) (P := P) (φ := φ) S y j) i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at h
  rw [h, mul_comm, ← abs_mul]
  exact abs_add_le _ _

end Algebra

/-! ### Moments of the prediction -/

lemma normal_eq (μ : ℝ) {s : ℝ} (hs : 0 < s) (y : ℝ) : Belief.normal μ s y = gaussianPDFReal μ s.toNNReal y := by
  rw [Belief.normal, gaussianPDFReal_def]
  simp only [Real.coe_toNNReal s hs.le]
  congr 2
  field_simp

lemma abs_moment (μ : ℝ) {s : ℝ} (hs : 0 < s) :
    Integrable (fun y => |y - μ| * Belief.normal μ s y) ∧ ∫ y, |y - μ| * Belief.normal μ s y ≤ √s := by
  set V : ℝ≥0 := s.toNNReal with hV
  have hVs : (V : ℝ) = s := Real.coe_toNNReal s hs.le
  have hV0 : V ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have hL : MemLp (fun y => y - μ) 2 (gaussianReal μ V) := (memLp_id_gaussianReal 2).sub (memLp_const μ)
  have i1 : Integrable (fun y => |y - μ|) (gaussianReal μ V) := (hL.integrable (by norm_num)).abs
  have i2 : Integrable (fun y => (y - μ) ^ 2) (gaussianReal μ V) := hL.integrable_sq
  have var : ∫ y, (y - μ) ^ 2 ∂(gaussianReal μ V) = s := by
    have h := variance_eq_integral (X := fun y : ℝ => y) (μ := gaussianReal μ V) aemeasurable_id
    rw [variance_fun_id_gaussianReal, integral_id_gaussianReal, hVs] at h
    exact h.symm
  have key : ∫ y, |y - μ| ∂(gaussianReal μ V) ≤ √s := by
    have hr := Real.sqrt_pos.2 hs
    have hb : ∀ y, |y - μ| ≤ √s / 2 + (2 * √s)⁻¹ * (y - μ) ^ 2 := by
      intro y
      have h1 := sq_nonneg (|y - μ| - √s)
      have h2 : (y - μ) ^ 2 = |y - μ| ^ 2 := (sq_abs _).symm
      rw [h2, ← sub_nonneg]
      have : √s / 2 + (2 * √s)⁻¹ * |y - μ| ^ 2 - |y - μ| = (2 * √s)⁻¹ * (|y - μ| - √s) ^ 2 := by field_simp; ring
      rw [this]; positivity
    refine (integral_mono i1 ((integrable_const _).add (i2.const_mul _)) hb).trans_eq ?_
    simp only [Pi.add_apply]
    rw [integral_add (integrable_const _) (i2.const_mul _), integral_const_mul, var, integral_const]
    simp only [probReal_univ, one_smul]
    field_simp
    rw [Real.sq_sqrt hs.le]; ring
  have e : ∀ y, |y - μ| * Belief.normal μ s y = gaussianPDFReal μ V y • |y - μ| := fun y => by
    rw [normal_eq μ hs, smul_eq_mul, mul_comm]
  simp only [e]
  constructor
  · rw [gaussianReal_of_var_ne_zero _ hV0,
      integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF μ V)
        (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at i1
    simpa only [toReal_gaussianPDF] using i1
  · rwa [← integral_gaussianReal_eq_integral_smul hV0]

variable {v : ℝ} {P : Matrix k k ℝ} {φ : k → ℝ}

/-- The surprise in each component has mean size at most the predictive standard deviation. -/
lemma surprise_moment (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (j : m) :
    Integrable (fun y : m → ℝ => |y j - φ ⬝ᵥ fun i => S i j| * Belief.pred v φ P S y) ∧
      ∫ y : m → ℝ, |y j - φ ⬝ᵥ fun i => S i j| * Belief.pred v φ P S y ≤ √(Belief.spread v P φ) := by
  classical
  have hs := Belief.spread_pos (φ := φ) hv hP
  set c : m → ℝ := fun j => φ ⬝ᵥ fun i => S i j with hc
  let f : m → ℝ → ℝ := fun l t => (if l = j then |t - c l| else 1) * Belief.normal (c l) (Belief.spread v P φ) t
  have e : ∀ y : m → ℝ, |y j - c j| * Belief.pred v φ P S y = ∏ l, f l (y l) := by
    intro y
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]
    rfl
  have hf : ∀ l, Integrable (f l) := by
    intro l
    by_cases h : l = j
    · simpa [f, h] using (abs_moment (c j) hs).1
    · simpa [f, h] using (Belief.normal_integral (c l) hs).1
  change Integrable (fun y : m → ℝ => |y j - c j| * _) ∧ ∫ y : m → ℝ, |y j - c j| * _ ≤ _
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simpa [f] using (abs_moment (c j) hs).2
  · intro l _ h
    simpa [f, h] using (Belief.normal_integral (c l) hs).2
  · simp

/-- Affine functions of the surprises. -/
lemma affine_moment (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (a b : ℝ) (hb : 0 ≤ b) :
    Integrable (fun y : m → ℝ => (a + b * ∑ j, |y j - φ ⬝ᵥ fun i => S i j|) * Belief.pred v φ P S y) ∧
      ∫ y : m → ℝ, (a + b * ∑ j, |y j - φ ⬝ᵥ fun i => S i j|) * Belief.pred v φ P S y
        ≤ a + b * (Fintype.card m * √(Belief.spread v P φ)) := by
  have hp := Belief.pred_integral (φ := φ) hv hP S
  have hM := surprise_moment (φ := φ) hv hP S
  have e : ∀ y : m → ℝ, (a + b * ∑ j, |y j - φ ⬝ᵥ fun i => S i j|) * Belief.pred v φ P S y
      = a * Belief.pred v φ P S y + b * ∑ j, |y j - φ ⬝ᵥ fun i => S i j| * Belief.pred v φ P S y := fun y => by
    rw [← Finset.sum_mul]; ring
  have hI : Integrable (fun y : m → ℝ => ∑ j, |y j - φ ⬝ᵥ fun i => S i j| * Belief.pred v φ P S y) :=
    integrable_finsetSum _ fun j _ => (hM j).1
  simp only [e]
  refine ⟨(hp.1.const_mul a).add (hI.const_mul b), ?_⟩
  rw [integral_add (hp.1.const_mul a) (hI.const_mul b), integral_const_mul, integral_const_mul, hp.2, mul_one,
    integral_finsetSum _ fun j _ => (hM j).1]
  gcongr
  refine (Finset.sum_le_sum fun j _ => (hM j).2).trans_eq ?_
  simp

/-! ### The model -/

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A]

/-- Memories: physical state, coverage, readout. -/
abbrev Mem (S k m : Type*) [Fintype k] := S × {P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ

/-- What is known in advance: features, noise level, and which part of an observation is the next physical state. -/
structure Setup (S A k m : Type*) [MeasurableSpace S] [MeasurableSpace A] where
  φ : S → A → k → ℝ
  φ_meas : Measurable fun p : S × A => φ p.1 p.2
  v : ℝ
  v_pos : 0 < v
  move : S → A → (m → ℝ) → S
  move_meas : Measurable fun p : (S × A) × (m → ℝ) => move p.1.1 p.1.2 p.2

section Meas

variable {X : Type*} [MeasurableSpace X]

lemma meas_entry {n l : Type*} {f : X → Matrix n l ℝ} (hf : Measurable f) (i : n) (j : l) : Measurable fun x => f x i j :=
  (measurable_pi_apply j).comp ((measurable_pi_apply i).comp hf)

lemma meas_matrix {n l : Type*} {f : X → Matrix n l ℝ} (hf : ∀ i j, Measurable fun x => f x i j) : Measurable f :=
  Measurable.of_eval fun i => Measurable.of_eval fun j => hf i j

lemma meas_dot {n : Type*} [Fintype n] {f g : X → n → ℝ} (hf : Measurable f) (hg : Measurable g) :
    Measurable fun x => f x ⬝ᵥ g x :=
  Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp hf).mul ((measurable_pi_apply i).comp hg)

lemma meas_mulVec {n l : Type*} [Fintype l] {f : X → Matrix n l ℝ} {g : X → l → ℝ} (hf : Measurable f) (hg : Measurable g) :
    Measurable fun x => f x *ᵥ g x :=
  Measurable.of_eval fun i => meas_dot ((measurable_pi_apply i).comp hf) hg

lemma meas_normal {f g h : X → ℝ} (hf : Measurable f) (hg : Measurable g) (hh : Measurable h) :
    Measurable fun x => Belief.normal (f x) (g x) (h x) := by
  unfold Belief.normal; fun_prop

lemma meas_det {f : X → Matrix k k ℝ} (hf : Measurable f) : Measurable fun x => (f x).det :=
  (Continuous.matrix_det continuous_id).measurable.comp hf

lemma meas_inv {f : X → Matrix k k ℝ} (hf : Measurable f) : Measurable fun x => (f x)⁻¹ := by
  refine meas_matrix fun i j => ?_
  simp only [Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul]
  exact (meas_det hf).inv.mul (meas_entry ((Continuous.matrix_adjugate continuous_id).measurable.comp hf) i j)

lemma meas_spread (v : ℝ) {P : X → Matrix k k ℝ} {φ : X → k → ℝ} (hP : Measurable P) (hφ : Measurable φ) :
    Measurable fun x => Belief.spread v (P x) (φ x) :=
  (meas_dot hφ (meas_mulVec hP hφ)).const_add v

lemma meas_gain (v : ℝ) {P : X → Matrix k k ℝ} {φ : X → k → ℝ} (hP : Measurable P) (hφ : Measurable φ) (i : k) :
    Measurable fun x => Belief.gain v (P x) (φ x) i :=
  (meas_spread v hP hφ).inv.mul ((measurable_pi_apply i).comp (meas_mulVec hP hφ))

lemma meas_kda {n : Type*} {g φ : X → k → ℝ} {y : X → n → ℝ} {T : X → Matrix k n ℝ} (hg : ∀ i, Measurable fun x => g x i)
    (hφ : Measurable φ) (hy : Measurable y) (hT : Measurable T) :
    Measurable fun x => Belief.kda (g x) (φ x) (y x) (T x) := by
  refine meas_matrix fun i j => ?_
  simp only [Belief.kda, Matrix.add_apply, Matrix.mul_apply, Matrix.sub_apply, vecMulVec_apply]
  refine Measurable.add (Finset.measurable_sum _ fun l _ => ?_) ((hg i).mul ((measurable_pi_apply j).comp hy))
  exact (((hg i).mul ((measurable_pi_apply l).comp hφ)).const_sub _).mul (meas_entry hT l j)

end Meas

lemma normal_nonneg (μ s y : ℝ) : 0 ≤ Belief.normal μ s y := by unfold Belief.normal; positivity

/-- The linear-Gaussian world and its KDA memory, as an instance of the general theorem. Nothing is left to assume. -/
noncomputable def model (G : Setup S A k m) :
    DensityModel (volume : Measure (m → k → ℝ)) (volume : Measure (m → ℝ)) S (Mem S k m) A where
  lik W s a y := Belief.lik G.v (G.φ s a) W y
  lik_meas := by
    have hφ : Measurable fun p : ((m → k → ℝ) × (S × A)) × (m → ℝ) => G.φ p.1.2.1 p.1.2.2 := G.φ_meas.comp measurable_fst.snd
    exact Finset.measurable_prod _ fun j _ => meas_normal (meas_dot hφ ((measurable_pi_apply j).comp measurable_fst.fst))
      measurable_const ((measurable_pi_apply j).comp measurable_snd)
  lik_nonneg _ _ _ _ := Finset.prod_nonneg fun _ _ => normal_nonneg _ _ _
  lik_one W s a := (Belief.lik_integral G.v_pos W).2
  move := G.move
  move_meas := G.move_meas
  belief z W := Belief.belief z.2.1.1 z.2.2 W
  belief_meas := by
    have hP : Measurable fun p : Mem S k m × (m → k → ℝ) => p.1.2.1.1 := measurable_subtypeVal.comp measurable_fst.snd.fst
    have hS : Measurable fun p : Mem S k m × (m → k → ℝ) => p.1.2.2 := measurable_fst.snd.snd
    refine Finset.measurable_prod _ fun j _ => ?_
    have hd : Measurable fun p : Mem S k m × (m → k → ℝ) => p.2 j - fun i => p.1.2.2 i j :=
      ((measurable_pi_apply j).comp measurable_snd).sub (Measurable.of_eval fun i => meas_entry hS i j)
    have he := meas_dot hd (meas_mulVec (meas_inv hP) hd)
    exact (((meas_det hP).sqrt.const_mul _).inv).mul (he.neg.div_const 2).exp
  belief_nonneg z W := Finset.prod_nonneg fun _ _ => by unfold Belief.normalVec; positivity
  belief_one z := (Belief.belief_integral z.2.1.2 z.2.2).2
  pred z a y := Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y
  pred_meas := by
    have hP : Measurable fun p : (Mem S k m × A) × (m → ℝ) => p.1.1.2.1.1 :=
      measurable_subtypeVal.comp measurable_fst.fst.snd.fst
    have hS : Measurable fun p : (Mem S k m × A) × (m → ℝ) => p.1.1.2.2 := measurable_fst.fst.snd.snd
    have hφ : Measurable fun p : (Mem S k m × A) × (m → ℝ) => G.φ p.1.1.1 p.1.2 :=
      G.φ_meas.comp (measurable_fst.fst.fst.prodMk measurable_fst.snd)
    exact Finset.measurable_prod _ fun j _ => meas_normal (meas_dot hφ (Measurable.of_eval fun i => meas_entry hS i j))
      (meas_spread _ hP hφ) ((measurable_pi_apply j).comp measurable_snd)
  pred_nonneg _ _ _ := Finset.prod_nonneg fun _ _ => normal_nonneg _ _ _
  pred_one z a := (Belief.pred_integral G.v_pos z.2.1.2 z.2.2).2
  upd z a y := (G.move z.1 a y, ⟨Belief.stepP G.v (G.φ z.1 a) z.2.1.1, Belief.stepP_posDef G.v_pos z.2.1.2⟩,
    Belief.stepS G.v (G.φ z.1 a) y z.2.1.1 z.2.2)
  upd_meas := by
    have hP : Measurable fun p : (Mem S k m × A) × (m → ℝ) => p.1.1.2.1.1 :=
      measurable_subtypeVal.comp measurable_fst.fst.snd.fst
    have hS : Measurable fun p : (Mem S k m × A) × (m → ℝ) => p.1.1.2.2 := measurable_fst.fst.snd.snd
    have hφ : Measurable fun p : (Mem S k m × A) × (m → ℝ) => G.φ p.1.1.1 p.1.2 :=
      G.φ_meas.comp (measurable_fst.fst.fst.prodMk measurable_fst.snd)
    have hg := fun i => meas_gain G.v hP hφ i
    exact (G.move_meas.comp ((measurable_fst.fst.fst.prodMk measurable_fst.snd).prodMk measurable_snd)).prodMk
      ((Measurable.subtype_mk (meas_kda hg hφ measurable_const hP)).prodMk (meas_kda hg hφ measurable_snd hS))
  phys z := z.1
  phys_meas := measurable_fst
  phys_upd _ _ _ := rfl
  bayes z a W y := Belief.conjugate G.v_pos z.2.1.2 z.2.2 W y

/-! ### Growth with unbounded rewards -/

/-- Size of a memory: readout entries, and `L` times the total standard deviation. -/
noncomputable def size (L : ℝ) (z : Mem S k m) : ℝ := 1 + ∑ i, ∑ j, |z.2.2 i j| + L * doubt z.2.1.1

/-- Mean reward size per unit of `size`. -/
noncomputable def rate (G : Setup S A k m) (B C : ℝ) : ℝ := C * (1 + B + Fintype.card m * (√G.v + B))

lemma size_meas (L : ℝ) : Measurable (size (S := S) (k := k) (m := m) L) := by
  have hP : Measurable fun z : Mem S k m => z.2.1.1 := measurable_subtypeVal.comp measurable_snd.fst
  have hS : Measurable fun z : Mem S k m => z.2.2 := measurable_snd.snd
  refine Measurable.add (measurable_const.add (Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => ?_))
    ((Finset.measurable_sum _ fun i _ => (meas_entry hP i i).sqrt).const_mul _)
  exact measurable_norm.comp (meas_entry hS i j)

lemma size_nonneg {L : ℝ} (hL : 0 ≤ L) (z : Mem S k m) : 0 ≤ size L z :=
  add_nonneg (add_nonneg zero_le_one (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _))
    (mul_nonneg hL (doubt_nonneg _))

/-- The arithmetic of `size_step`. -/
lemma size_arith {u N q M B C L c g σ : ℝ} (hv0 : 0 ≤ u) (hN0 : 0 ≤ N) (hq0 : 0 ≤ q) (hM0 : 0 ≤ M) (hB0 : 0 ≤ B) (hC : 0 ≤ C)
    (hL : 1 ≤ L) (hc : 0 ≤ c) (hgσ : g * σ ≤ q) (hσB : σ ≤ u + B * q) :
    C * (1 + B * N) + c * (1 + N + L * q) + (C + c * g) * (M * σ)
      ≤ (C * (1 + B + M * (u + B)) + c * (1 + M / L)) * (1 + N + L * q) := by
  have hL0 : 0 < L := lt_of_lt_of_le one_pos hL
  have k1 : C * (1 + B * N) + C * (M * σ) ≤ C * (1 + B + M * (u + B)) * (1 + N + L * q) := by
    have a1 : M * σ ≤ M * (u + B * q) := mul_le_mul_of_nonneg_left hσB hM0
    have a2 : q ≤ L * q := le_mul_of_one_le_left hq0 hL
    have a3 : 1 + B * N ≤ (1 + B) * (1 + N + L * q) := by nlinarith [mul_nonneg hB0 hq0, mul_nonneg hB0 (hq0.trans a2)]
    have a4 : u + B * q ≤ (u + B) * (1 + N + L * q) := by
      nlinarith [mul_nonneg hv0 hN0, mul_nonneg hv0 (hq0.trans a2), mul_nonneg hB0 hN0, mul_le_mul_of_nonneg_left a2 hB0]
    have a5 := mul_le_mul_of_nonneg_left a4 hM0
    calc C * (1 + B * N) + C * (M * σ) = C * (1 + B * N + M * σ) := by ring
      _ ≤ C * ((1 + B) * (1 + N + L * q) + M * ((u + B) * (1 + N + L * q))) :=
          mul_le_mul_of_nonneg_left (add_le_add a3 (a1.trans a5)) hC
      _ = _ := by ring
  have k2 : c * (1 + N + L * q) + c * (M * (g * σ)) ≤ c * (1 + M / L) * (1 + N + L * q) := by
    have b1 : M * (g * σ) ≤ M * q := mul_le_mul_of_nonneg_left hgσ hM0
    have b2 : M * q ≤ M / L * (1 + N + L * q) := by
      have : M / L * (1 + N + L * q) = M / L * (1 + N) + M * q := by field_simp
      rw [this]; exact le_add_of_nonneg_left (by positivity)
    calc _ = c * (1 + N + L * q + M * (g * σ)) := by ring
      _ ≤ c * (1 + N + L * q + M / L * (1 + N + L * q)) := mul_le_mul_of_nonneg_left (add_le_add_right (b1.trans b2) _) hc
      _ = _ := by ring
  calc _ = (C * (1 + B * N) + C * (M * σ)) + (c * (1 + N + L * q) + c * (M * (g * σ))) := by ring
    _ ≤ _ := add_le_add k1 k2
    _ = _ := by ring

/-- One step of life multiplies the expected size by at most `1 + card m / L`. -/
lemma size_step (G : Setup S A k m) {B C L : ℝ} (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hC : 0 ≤ C) (hL : 1 ≤ L)
    {r : (m → ℝ) → ℝ} (hr : Measurable r) (hrC : ∀ y, |r y| ≤ C * (1 + ∑ j, |y j|)) {c : ℝ} (hc : 0 ≤ c)
    (z : Mem S k m) (a : A) :
    Integrable (fun y => (|r y| + c * size L ((model G).upd z a y)) * (model G).pred z a y) ∧
      ∫ y, (|r y| + c * size L ((model G).upd z a y)) * (model G).pred z a y
        ≤ (rate G B C + c * (1 + Fintype.card m / L)) * size L z := by
  obtain ⟨s, ⟨P, hP⟩, T⟩ := z
  have hL0 : 0 < L := lt_of_lt_of_le one_pos hL
  set φ := G.φ s a with hφ
  set σ := √(Belief.spread G.v P φ) with hσ
  set g : ℝ := ∑ i, |Belief.gain G.v P φ i| with hg
  set N : ℝ := ∑ i, ∑ j, |T i j| with hN
  set q := doubt P with hq
  set M : ℝ := (Fintype.card m : ℝ) with hM
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hq0 : 0 ≤ q := doubt_nonneg P
  have hg0 : 0 ≤ g := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hM0 : 0 ≤ M := Nat.cast_nonneg _
  have hgσ : g * σ ≤ q := by
    rw [hg, Finset.sum_mul]; exact Finset.sum_le_sum fun i _ => gain_le G.v_pos hP i
  have hσB : σ ≤ √G.v + B * q := sqrt_spread_le G.v_pos hP (hB s a)
  let e : (m → ℝ) → ℝ := fun y => ∑ j, |y j - φ ⬝ᵥ fun i => T i j|
  have hmean : ∑ j, |φ ⬝ᵥ fun i => T i j| ≤ B * N := by
    calc ∑ j, |φ ⬝ᵥ fun i => T i j| ≤ ∑ j, ∑ i, B * |T i j| := Finset.sum_le_sum fun j _ =>
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => by
            rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hB s a i) (abs_nonneg _))
      _ = B * N := by rw [Finset.sum_comm, hN, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
  have hrew : ∀ y, |r y| ≤ C * (1 + B * N) + C * e y := by
    intro y
    refine (hrC y).trans ?_
    have : ∑ j, |y j| ≤ B * N + e y := by
      refine le_trans ?_ (add_le_add_left hmean (e y))
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun j _ => ?_
      have := abs_add_le (φ ⬝ᵥ fun i => T i j) (y j - φ ⬝ᵥ fun i => T i j)
      rwa [add_sub_cancel] at this
    nlinarith
  have hsz : ∀ y, size L ((model G).upd (s, ⟨P, hP⟩, T) a y) ≤ (1 + N + L * q) + g * e y := by
    intro y
    have h1 : ∑ i, ∑ j, |Belief.stepS G.v φ y P T i j| ≤ N + g * e y := by
      rw [hN, hg, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun j _ => stepS_abs_le T y i j
    have h2 : L * doubt (Belief.stepP G.v φ P) ≤ L * q := mul_le_mul_of_nonneg_left (doubt_step_le G.v_pos hP) hL0.le
    change 1 + ∑ i, ∑ j, |Belief.stepS G.v φ y P T i j| + L * doubt (Belief.stepP G.v φ P) ≤ _
    linarith
  have hA := affine_moment (φ := φ) G.v_pos hP T (C * (1 + B * N) + c * (1 + N + L * q)) (C + c * g)
    (add_nonneg hC (mul_nonneg hc hg0))
  have hp0 : ∀ y, 0 ≤ Belief.pred G.v φ P T y := fun y => (model G).pred_nonneg (s, ⟨P, hP⟩, T) a y
  have hle : ∀ y, |r y| + c * size L ((model G).upd (s, ⟨P, hP⟩, T) a y)
      ≤ C * (1 + B * N) + c * (1 + N + L * q) + (C + c * g) * e y := by
    intro y
    have := mul_le_mul_of_nonneg_left (hsz y) hc
    have := hrew y
    nlinarith
  have hn : ∀ y, 0 ≤ |r y| + c * size L ((model G).upd (s, ⟨P, hP⟩, T) a y) := fun y =>
    add_nonneg (abs_nonneg _) (mul_nonneg hc (size_nonneg hL0.le _))
  have hm : Measurable fun y => (|r y| + c * size L ((model G).upd (s, ⟨P, hP⟩, T) a y)) * Belief.pred G.v φ P T y := by
    have h1 : Measurable fun y => |r y| := measurable_norm.comp hr
    have h2 : Measurable fun y => size L ((model G).upd (s, ⟨P, hP⟩, T) a y) := (size_meas L).comp ((model G).upd_meas' _ a)
    have h3 : Measurable fun y => Belief.pred G.v φ P T y := (model G).pred_meas' (s, ⟨P, hP⟩, T) a
    exact (h1.add (h2.const_mul c)).mul h3
  have hI : Integrable fun y => (|r y| + c * size L ((model G).upd (s, ⟨P, hP⟩, T) a y)) * Belief.pred G.v φ P T y := by
    refine hA.1.mono' hm.aestronglyMeasurable (Filter.Eventually.of_forall fun y => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg (hn y) (hp0 y))]
    exact mul_le_mul_of_nonneg_right (hle y) (hp0 y)
  refine ⟨hI, ((integral_mono hI hA.1 fun y => mul_le_mul_of_nonneg_right (hle y) (hp0 y)).trans hA.2).trans ?_⟩
  change _ ≤ (C * (1 + B + M * (√G.v + B)) + c * (1 + M / L)) * (1 + N + L * q)
  exact size_arith (Real.sqrt_nonneg G.v) hN0 hq0 hM0 hB0 hC hL hc hgσ hσB

/-- Growth constants for `n` steps, never below `D`. -/
noncomputable def coef (γ : ℝ≥0) (K M D : ℝ) : ℕ → ℝ
  | 0 => D
  | n + 1 => D + K + γ * coef γ K M D n * (1 + M)

lemma le_coef (γ : ℝ≥0) {K M D : ℝ} (hK : 0 ≤ K) (hM : 0 ≤ M) (hD : 0 ≤ D) : ∀ n, D ≤ coef γ K M D n
  | 0 => le_rfl
  | n + 1 => by
    have := mul_nonneg (mul_nonneg (NNReal.coe_nonneg γ) (hD.trans (le_coef γ hK hM hD n))) (by linarith : 0 ≤ 1 + M)
    rw [coef]; linarith

/-- **The growth hypothesis holds for the linear-Gaussian world with bounded features and any reward of linear growth in the
observation**, for instance the reward coordinate itself, which is Gaussian and unbounded. `D` is free, so the bound can be
made to cover any table of linear growth. -/
theorem growth (G : Setup S A k m) {B C : ℝ} (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hC : 0 ≤ C)
    {r : (m → ℝ) → ℝ} (hr : Measurable r) (hrC : ∀ y, |r y| ≤ C * (1 + ∑ j, |y j|)) (γ : ℝ≥0)
    {D : ℝ} (hD : 0 ≤ D) :
    (model G).Growth r γ fun n z => coef γ (rate G B C) (Fintype.card m) D n * size 1 z := by
  have hK : 0 ≤ rate G B C := by unfold rate; positivity
  have hc := fun n => hD.trans (le_coef γ hK (Nat.cast_nonneg (α := ℝ) (Fintype.card m)) hD n)
  have key := fun n z a => size_step G hB hB0 hC le_rfl hr hrC (mul_nonneg (NNReal.coe_nonneg γ) (hc n)) z a
  refine ⟨fun n => (size_meas 1).const_mul _, fun n z => mul_nonneg (hc n) (size_nonneg zero_le_one z), fun n z a => ?_,
    fun n z a => ?_⟩
  · refine (key n z a).1.congr (Filter.Eventually.of_forall fun y => ?_)
    dsimp only
    rw [mul_assoc (γ : ℝ)]
  · refine le_trans (le_of_eq (integral_congr_ae (Filter.Eventually.of_forall fun y => ?_))) ((key n z a).2.trans ?_)
    · dsimp only
      rw [mul_assoc (γ : ℝ)]
    · exact mul_le_mul_of_nonneg_right (by rw [div_one, coef]; linarith) (size_nonneg zero_le_one z)

/-- The whole of Theorem 2 for the linear-Gaussian world, with no hypothesis left about beliefs or integrability. -/
theorem bayes_optimal [Finite A] [Nonempty A] [MeasurableSingletonClass A] (G : Setup S A k m) {B C : ℝ}
    (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hC : 0 ≤ C) {r : (m → ℝ) → ℝ} (hr : Measurable r)
    (hrC : ∀ y, |r y| ≤ C * (1 + ∑ j, |y j|)) {γ : ℝ≥0} (hγ : 0 < γ) (z0 : Mem S k m) (N : ℕ) :
    IsGreatest (Set.range ((model G).bayesReturn r γ z0 N)) ((model G).V r γ N z0) ∧
      ∃ g : ℕ → Mem S k m → A, ∃ hg : ∀ n, Measurable (g n),
        (model G).bayesReturn r γ z0 N ((model G).play z0 N g hg) = (model G).V r γ N z0 :=
  DensityModel.bayes_optimal hγ hr (growth G hB hB0 hC hr hrC γ le_rfl) z0 N

/-- Theorem 3 for the linear-Gaussian world: any measurable table of linear growth in the memory, any greedy rule in it, any
history-dependent competitor. -/
theorem greedy_loss (G : Setup S A k m) {B C D : ℝ} (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hC : 0 ≤ C) (hD : 0 ≤ D)
    {r : (m → ℝ) → ℝ} (hr : Measurable r) (hrC : ∀ y, |r y| ≤ C * (1 + ∑ j, |y j|)) {γ : ℝ≥0} (hγ : 0 < γ) (z0 : Mem S k m)
    (N : ℕ) {Q : ℕ → Mem S k m → A → ℝ} (hQ : ∀ n, Measurable fun q : Mem S k m × A => Q n q.1 q.2)
    (hQD : ∀ n z a, |Q n z a| ≤ D * size 1 z) {g : ℕ → Mem S k m → A} (hg : IsGreedy Q g) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn r γ z0 N π - (model G).bayesReturn r γ z0 N ((model G).play z0 N g hg.meas) ≤
      ∑ j ∈ Finset.range N, (γ : ℝ) ^ j *
        ((model G).bayesMean z0 ((model G).play z0 N g hg.meas) j ((model G).bellmanErr r γ Q (N - 1 - j))
          - (model G).bayesMean z0 π j ((model G).bellmanErr r γ Q (N - 1 - j))) := by
  have hK : 0 ≤ rate G B C := by unfold rate; positivity
  refine DensityModel.greedy_loss hγ hr (growth G hB hB0 hC hr hrC γ hD) z0 N hQ (fun n z a => (hQD n z a).trans ?_) hg π
  exact mul_le_mul_of_nonneg_right (le_coef γ hK (Nat.cast_nonneg _) hD n) (size_nonneg zero_le_one z)

/-- For every `β < 1` the linear-Gaussian world also has a stationary growth bound, so the endless discounted problem is covered. -/
theorem growthS (G : Setup S A k m) {B C : ℝ} (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hC : 0 ≤ C)
    {r : (m → ℝ) → ℝ} (hr : Measurable r) (hrC : ∀ y, |r y| ≤ C * (1 + ∑ j, |y j|)) {β : ℝ≥0} (hβ : β < 1) :
    ∃ w, (model G).GrowthS r β w := by
  have hb0 : (0 : ℝ) ≤ β := NNReal.coe_nonneg β
  have hb1 : (β : ℝ) < 1 := by exact_mod_cast hβ
  set M : ℝ := (Fintype.card m : ℝ) with hM
  have hM0 : 0 ≤ M := Nat.cast_nonneg _
  have hK : 0 ≤ rate G B C := by unfold rate; positivity
  have hd : 0 < 1 - (β : ℝ) := by linarith
  set L : ℝ := 1 + β * M / (1 - β) with hL
  have hL1 : 1 ≤ L := le_add_of_nonneg_right (by positivity)
  have hL0 : 0 < L := by linarith
  have hlt : β * (1 + M / L) < 1 := by
    have h1 : β * M < (1 - β) * L := by rw [hL, mul_add, mul_div_cancel₀ _ hd.ne']; linarith
    have h2 : β * M / L < 1 - β := by rwa [div_lt_iff₀ hL0]
    calc β * (1 + M / L) = β + β * M / L := by ring
      _ < 1 := by linarith
  set c : ℝ := rate G B C / (1 - β * (1 + M / L)) with hc
  have hc0 : 0 ≤ c := div_nonneg hK (by linarith)
  have hfix : rate G B C + β * c * (1 + M / L) = c := by
    have : c * (1 - β * (1 + M / L)) = rate G B C := div_mul_cancel₀ _ (by linarith)
    linarith
  have key := fun z a => size_step G hB hB0 hC hL1 hr hrC (mul_nonneg hb0 hc0) z a
  refine ⟨fun z => c * size L z, (size_meas L).const_mul _, fun z => mul_nonneg hc0 (size_nonneg hL0.le z), fun z a => ?_,
    fun z a => ?_⟩
  · refine (key z a).1.congr (Filter.Eventually.of_forall fun y => ?_)
    dsimp only
    rw [mul_assoc (β : ℝ)]
  · refine le_trans (le_of_eq (integral_congr_ae (Filter.Eventually.of_forall fun y => ?_))) ((key z a).2.trans_eq ?_)
    · dsimp only
      rw [mul_assoc (β : ℝ)]
    · rw [← hM, hfix]

/-- Endless discounted life in the linear-Gaussian world: one stationary rule on the KDA memory is Bayes-optimal from every
initial memory, among all history-dependent policies. -/
theorem discounted_optimal [Finite A] [Nonempty A] [MeasurableSingletonClass A] (G : Setup S A k m) {B C : ℝ}
    (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hC : 0 ≤ C) {r : (m → ℝ) → ℝ} (hr : Measurable r)
    (hrC : ∀ y, |r y| ≤ C * (1 + ∑ j, |y j|)) {γ : ℝ≥0} (hγ : 0 < γ) (hγ1 : γ < 1) :
    ∃ Vs : Mem S k m → ℝ, (∀ z, Vs z = ⨆ a, (model G).look r γ Vs z a) ∧
      (∀ z0, IsGreatest (Set.range ((model G).bayesDisc r γ z0)) (Vs z0)) ∧
      ∃ g : Mem S k m → A, ∃ hg : Measurable g, ∀ z0, (model G).bayesDisc r γ z0 ((model G).playS z0 g hg) = Vs z0 := by
  obtain ⟨β, h1, h2⟩ := exists_between hγ1
  obtain ⟨w, hw⟩ := growthS G hB hB0 hC hr hrC h2
  obtain ⟨Vs, -, hfix, hmax, hatt, -⟩ := DensityModel.discounted_optimal hγ h1 hr hw
  exact ⟨Vs, hfix, hmax, hatt⟩

end Bamdp.Gaussian

section Axioms
open Bamdp
#print axioms DensityModel.memAfter_is_posterior
#print axioms DensityModel.bayesReturn_eq
#print axioms DensityModel.bayesReturn_integrable
#print axioms DensityModel.bayes_optimal_of_selector
#print axioms DensityModel.bayes_optimal
#print axioms DensityModel.Qopt_isGreatest
#print axioms DensityModel.greedy_loss
#print axioms DensityModel.greedy_loss_optimal
#print axioms DensityModel.greedy_return
#print axioms DensityModel.discounted_greedy_loss
#print axioms DensityModel.discounted_optimal
#print axioms Bamdp.Gaussian.growth
#print axioms Bamdp.Gaussian.bayes_optimal
#print axioms Bamdp.Gaussian.greedy_loss
#print axioms Bamdp.Gaussian.discounted_optimal
end Axioms
