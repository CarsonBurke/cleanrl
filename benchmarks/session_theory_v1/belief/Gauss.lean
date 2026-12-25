import Kda
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.LinearAlgebra.Matrix.SchurComplement

/-!
# The KDA state is the posterior, as probability densities

`belief` is the Gaussian density over all unknown weights that a memory `(P, S)` stands for, `lik` the density of one observation in
the world with weights `W`, `pred` the density the memory predicts. `conjugate` is Bayes' rule for one step of life. Everything is normalized.
-/

open Matrix MeasureTheory Real

namespace Belief

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]

/-- One-dimensional normal density. -/
noncomputable def normal (μ s y : ℝ) : ℝ := (√(2 * π * s))⁻¹ * exp (-(s⁻¹ * (y - μ) ^ 2) / 2)

/-- Normal density over a weight vector, mean `μ`, covariance `P`. -/
noncomputable def normalVec (P : Matrix k k ℝ) (μ w : k → ℝ) : ℝ :=
  (√(2 * π) ^ Fintype.card k * √P.det)⁻¹ * exp (-energy P μ w / 2)

omit [Fintype k] [DecidableEq k] in
theorem normal_integral (μ : ℝ) {s : ℝ} (hs : 0 < s) : Integrable (normal μ s) ∧ ∫ y, normal μ s y = 1 := by
  have h : ∀ y, normal μ s y = (√(2 * π * s))⁻¹ * exp (-(s⁻¹ / 2) * (y - μ) ^ 2) := fun y => by unfold normal; congr 2; ring
  have hb : 0 < s⁻¹ / 2 := by positivity
  simp only [funext h]
  refine ⟨((integrable_exp_neg_mul_sq hb).comp_sub_right μ).const_mul _, ?_⟩
  rw [integral_const_mul, integral_sub_right_eq_self (fun y => exp (-(s⁻¹ / 2) * y ^ 2)) μ, integral_gaussian,
    show π / (s⁻¹ / 2) = 2 * π * s by field_simp]
  exact inv_mul_cancel₀ (by positivity)

open scoped MatrixOrder ComplexOrder in
theorem exists_factor {A : Matrix k k ℝ} (hA : A.PosDef) : ∃ y : Matrix k k ℝ, y.det ≠ 0 ∧ A = yᵀ * y := by
  obtain ⟨y, hy, h⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.mp hA.isStrictlyPositive
  exact ⟨y, ((Matrix.isUnit_iff_isUnit_det _).mp hy).ne_zero, by rw [h, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]⟩

/-- The standard Gaussian integral over `k → ℝ`. -/
theorem std_integral : Integrable (fun z : k → ℝ => ∏ i, exp (-(1 / 2) * z i ^ 2)) ∧
    ∫ z : k → ℝ, ∏ i, exp (-(1 / 2) * z i ^ 2) = √(2 * π) ^ Fintype.card k := by
  refine ⟨Integrable.fintype_prod (f := fun (_ : k) (x : ℝ) => exp (-(1 / 2) * x ^ 2)) fun _ => integrable_exp_neg_mul_sq (by norm_num), ?_⟩
  rw [integral_fintype_prod_volume_eq_prod (fun (_ : k) (x : ℝ) => exp (-(1 / 2) * x ^ 2))]
  simp only [integral_gaussian, Finset.prod_const, Finset.card_univ]; congr 2; ring

/-- Change of variables by an invertible matrix. -/
theorem integral_comp_matrix {f : (k → ℝ) → ℝ} (hfc : Continuous f) (hfi : Integrable f) {y : Matrix k k ℝ} (hy : y.det ≠ 0) :
    Integrable (fun w => f (y *ᵥ w)) ∧ ∫ w, f (y *ᵥ w) = |y.det|⁻¹ * ∫ z, f z := by
  have hmap := Real.map_matrix_volume_pi_eq_smul_volume_pi hy
  have hmeas : Measurable y.mulVecLin := (LinearMap.continuous_of_finiteDimensional _).measurable
  constructor
  · have : Integrable f (Measure.map y.mulVecLin volume) := by rw [hmap]; exact hfi.smul_measure ENNReal.ofReal_ne_top
    exact this.comp_measurable hmeas
  · have h := integral_map (μ := volume) hmeas.aemeasurable (hfc.aestronglyMeasurable (μ := Measure.map y.mulVecLin volume))
    rw [hmap, integral_smul_measure, ENNReal.toReal_ofReal (abs_nonneg _), abs_inv, smul_eq_mul] at h
    exact h.symm

theorem energy_factor {P y : Matrix k k ℝ} (h : P⁻¹ = yᵀ * y) (μ w : k → ℝ) :
    exp (-energy P μ w / 2) = ∏ i, exp (-(1 / 2) * (y *ᵥ (w - μ)) i ^ 2) := by
  have : energy P μ w = ∑ i, (y *ᵥ (w - μ)) i ^ 2 := by
    rw [energy, h, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]; simp [dotProduct, sq]
  rw [this, ← Real.exp_sum, ← Finset.mul_sum]; congr 1; ring

theorem sqrt_det_factor {P y : Matrix k k ℝ} (h : P⁻¹ = yᵀ * y) : √P.det = |y.det|⁻¹ := by
  have h1 : P⁻¹.det = y.det ^ 2 := by rw [h, det_mul, det_transpose, sq]
  have h2 : P.det = (y.det ^ 2)⁻¹ := by rw [← h1, det_nonsing_inv, Ring.inverse_eq_inv', inv_inv]
  rw [h2, Real.sqrt_inv, Real.sqrt_sq_eq_abs]

theorem normalVec_integral {P : Matrix k k ℝ} (hP : P.PosDef) (μ : k → ℝ) :
    Integrable (normalVec P μ) ∧ ∫ w, normalVec P μ w = 1 := by
  obtain ⟨y, hy, hyP⟩ := exists_factor hP.inv
  obtain ⟨hi, hv⟩ := integral_comp_matrix (by fun_prop) std_integral.1 hy
  have he : normalVec P μ = fun w => (√(2 * π) ^ Fintype.card k * √P.det)⁻¹ * ∏ i, exp (-(1 / 2) * (y *ᵥ (w - μ)) i ^ 2) := by
    funext w; rw [normalVec, energy_factor hyP]
  rw [he]
  refine ⟨(hi.comp_sub_right μ).const_mul _, ?_⟩
  rw [integral_const_mul, integral_sub_right_eq_self (fun w => ∏ i, exp (-(1 / 2) * (y *ᵥ w) i ^ 2)) μ, hv, std_integral.2,
    sqrt_det_factor hyP, mul_comm (√(2 * π) ^ _)]
  exact inv_mul_cancel₀ (by positivity)

variable {v : ℝ} {P : Matrix k k ℝ} {φ : k → ℝ}

theorem det_stepP (hv : 0 < v) (hP : P.PosDef) : (stepP v φ P).det * spread v P φ = P.det * v := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have h1 : (stepP v φ P)⁻¹.det = P⁻¹.det * (1 + v⁻¹ * (φ ⬝ᵥ P *ᵥ φ)) := by
    rw [stepP_inv hv hP, show v⁻¹ • vecMulVec φ φ = replicateCol Unit (v⁻¹ • φ) * replicateRow Unit φ by
      rw [← vecMulVec_eq Unit, smul_vecMulVec], det_add_replicateCol_mul_replicateRow hP.inv.det_pos.ne'.isUnit, nonsing_inv_nonsing_inv _ hu]
    congr 2
    simp [Matrix.mul_apply, dotProduct, mulVec, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have hp' := (stepP_posDef (φ := φ) hv hP).det_pos.ne'
  rw [det_nonsing_inv, det_nonsing_inv, Ring.inverse_eq_inv'] at h1
  have hp := hP.det_pos.ne'
  unfold spread
  field_simp at h1 ⊢
  linarith

/-- Bayes' rule for one output. -/
theorem normal_step (hv : 0 < v) (hP : P.PosDef) (μ w : k → ℝ) (y : ℝ) :
    normalVec P μ w * normal (φ ⬝ᵥ w) v y =
      normal (φ ⬝ᵥ μ) (spread v P φ) y * normalVec (stepP v φ P) (μ + (y - φ ⬝ᵥ μ) • gain v P φ) w := by
  have hs := spread_pos (φ := φ) hv hP
  have hd := det_stepP (φ := φ) hv hP
  have hP0 := hP.det_pos
  have hP1 := (stepP_posDef (φ := φ) hv hP).det_pos
  have hc : √P.det * √(2 * π * v) = √(2 * π * spread v P φ) * √(stepP v φ P).det := by
    rw [← Real.sqrt_mul hP0.le, ← Real.sqrt_mul (by positivity)]; congr 1; linear_combination (-(2 * π)) * hd
  have hE := bayes_step (φ := φ) hv hP μ w y
  unfold normalVec normal
  rw [mul_mul_mul_comm, ← Real.exp_add, mul_mul_mul_comm, ← Real.exp_add, ← mul_inv, ← mul_inv]
  congr 1
  · congr 1; linear_combination (√(2 * π) ^ Fintype.card k) * hc
  · congr 1; linarith

/-- Density over all weights, one row per output, that a memory stands for. -/
noncomputable def belief (P : Matrix k k ℝ) (S : Matrix k m ℝ) (W : m → k → ℝ) : ℝ := ∏ j, normalVec P (fun i => S i j) (W j)
/-- Density of an observation in world `W`: `y = W φ + noise`. -/
noncomputable def lik (v : ℝ) (φ : k → ℝ) (W : m → k → ℝ) (y : m → ℝ) : ℝ := ∏ j, normal (φ ⬝ᵥ W j) v (y j)
/-- Density the memory assigns to the next observation. -/
noncomputable def pred (v : ℝ) (φ : k → ℝ) (P : Matrix k k ℝ) (S : Matrix k m ℝ) (y : m → ℝ) : ℝ :=
  ∏ j, normal (φ ⬝ᵥ fun i => S i j) (spread v P φ) (y j)

/-- MAIN. Belief times likelihood = prediction times the belief after ONE KDA STEP. Features `φ` may depend on the past in any way. -/
theorem conjugate (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (W : m → k → ℝ) (y : m → ℝ) :
    belief P S W * lik v φ W y = pred v φ P S y * belief (stepP v φ P) (stepS v φ y P S) W := by
  simp only [belief, lik, pred, ← Finset.prod_mul_distrib, stepS_col]
  exact Finset.prod_congr rfl fun j _ => normal_step hv hP _ _ _

theorem belief_integral (hP : P.PosDef) (S : Matrix k m ℝ) :
    Integrable (belief P S) ∧ ∫ W, belief P S W = 1 := by
  refine ⟨Integrable.fintype_prod (f := fun j => normalVec P fun i => S i j) fun j => (normalVec_integral hP _).1, ?_⟩
  exact (integral_fintype_prod_volume_eq_prod (fun j => normalVec P fun i => S i j)).trans
    (Finset.prod_eq_one fun j _ => (normalVec_integral hP _).2)

theorem lik_integral (hv : 0 < v) (W : m → k → ℝ) : Integrable (lik v φ W) ∧ ∫ y, lik v φ W y = 1 := by
  refine ⟨Integrable.fintype_prod (f := fun j => normal (φ ⬝ᵥ W j) v) fun j => (normal_integral _ hv).1, ?_⟩
  exact (integral_fintype_prod_volume_eq_prod (fun j => normal (φ ⬝ᵥ W j) v)).trans
    (Finset.prod_eq_one fun j _ => (normal_integral _ hv).2)

theorem pred_integral (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) :
    Integrable (pred v φ P S) ∧ ∫ y, pred v φ P S y = 1 := by
  refine ⟨Integrable.fintype_prod (f := fun j => normal (φ ⬝ᵥ fun i => S i j) (spread v P φ)) fun j =>
    (normal_integral _ (spread_pos hv hP)).1, ?_⟩
  exact (integral_fintype_prod_volume_eq_prod (fun j => normal (φ ⬝ᵥ fun i => S i j) (spread v P φ))).trans
    (Finset.prod_eq_one fun j _ => (normal_integral _ (spread_pos hv hP)).2)

end Belief
#print axioms Belief.normalVec_integral
#print axioms Belief.conjugate
#print axioms Belief.belief_integral
#print axioms Belief.pred_integral
