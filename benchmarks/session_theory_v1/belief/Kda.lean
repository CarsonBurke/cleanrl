import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic

/-!
# A KDA state that is the exact Bayes posterior

World: one step returns `y = W φ + noise`, `φ = φ(s, a)` any known features, `W` unknown with a Gaussian prior, noise variance `v`.
`y` has several components (next state and reward), all sharing the features, so the memory has one readout column each.

Memory: `P` (coverage, how unsure we are along each feature direction) and `S` (readout). One KDA step erases along `φ` and
writes along `g`, both applied to the block `[P | S]`:  `[P | S] ← (I - g φᵀ) [P | S] + g [0 | yᵀ]`, with `g = P φ / (v + φᵀ P φ)`
read from the state. Plain KDA is the special case `g = β φ`.
-/

open Matrix

namespace Belief

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]

/-- The Kimi Delta Attention update with a write direction `g` that may differ from the erase key `φ`. -/
def kda {n : Type*} (g φ : k → ℝ) (y : n → ℝ) (S : Matrix k n ℝ) : Matrix k n ℝ := (1 - vecMulVec g φ) * S + vecMulVec g y

/-- Predictive variance factor of the next observation at features `φ`. -/
def spread (v : ℝ) (P : Matrix k k ℝ) (φ : k → ℝ) : ℝ := v + φ ⬝ᵥ P *ᵥ φ

noncomputable def gain (v : ℝ) (P : Matrix k k ℝ) (φ : k → ℝ) : k → ℝ := (spread v P φ)⁻¹ • P *ᵥ φ

/-- Both blocks move by the same KDA update; coverage is written with value zero. -/
noncomputable def stepP (v : ℝ) (φ : k → ℝ) (P : Matrix k k ℝ) : Matrix k k ℝ := kda (gain v P φ) φ 0 P
noncomputable def stepS (v : ℝ) (φ : k → ℝ) (y : m → ℝ) (P : Matrix k k ℝ) (S : Matrix k m ℝ) : Matrix k m ℝ :=
  kda (gain v P φ) φ y S

variable {v : ℝ} {P : Matrix k k ℝ} {φ : k → ℝ}

theorem spread_pos (hv : 0 < v) (hP : P.PosDef) : 0 < spread v P φ := by
  have := hP.posSemidef.dotProduct_mulVec_nonneg φ
  simp only [star_trivial] at this
  unfold spread; linarith

/-- The coverage update is exact: precision grows by `φ φᵀ / v`. -/
theorem stepP_mul (hv : 0 < v) (hP : P.PosDef) : stepP v φ P * (P⁻¹ + v⁻¹ • vecMulVec φ φ) = 1 := by
  have hs := (spread_pos (φ := φ) hv hP).ne'
  have hu : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have e1 : vecMulVec (gain v P φ) φ * vecMulVec φ φ = (φ ⬝ᵥ φ) • vecMulVec (gain v P φ) φ := by
    rw [vecMulVec_mul_vecMulVec]; simp [vecMulVec_smul]
  have e2 : P * vecMulVec φ φ = spread v P φ • vecMulVec (gain v P φ) φ := by
    rw [mul_vecMulVec, gain, smul_vecMulVec, smul_smul, mul_inv_cancel₀ hs, one_smul]
  have e3 : vecMulVec (gain v P φ) φ * P * vecMulVec φ φ = (φ ⬝ᵥ P *ᵥ φ) • vecMulVec (gain v P φ) φ := by
    rw [Matrix.mul_assoc, mul_vecMulVec, vecMulVec_mul_vecMulVec, vecMulVec_smul]
  have e0 : vecMulVec (gain v P φ) (0 : k → ℝ) = 0 := by ext; simp [vecMulVec_apply]
  rw [stepP, kda, e0, add_zero, Matrix.sub_mul, Matrix.one_mul, Matrix.sub_mul, Matrix.mul_add, Matrix.mul_add,
    mul_nonsing_inv _ hu, Matrix.mul_assoc _ P P⁻¹, mul_nonsing_inv _ hu, Matrix.mul_one, Matrix.mul_smul, Matrix.mul_smul, e2, e3]
  have : v⁻¹ * spread v P φ - v⁻¹ * (φ ⬝ᵥ P *ᵥ φ) = 1 := by unfold spread; field_simp; ring
  rw [smul_smul, smul_smul]
  calc _ = 1 + (v⁻¹ * spread v P φ - v⁻¹ * (φ ⬝ᵥ P *ᵥ φ)) • vecMulVec (gain v P φ) φ - vecMulVec (gain v P φ) φ := by
        rw [sub_smul]; abel
    _ = 1 := by rw [this, one_smul]; abel

theorem stepP_inv (hv : 0 < v) (hP : P.PosDef) : (stepP v φ P)⁻¹ = P⁻¹ + v⁻¹ • vecMulVec φ φ :=
  Matrix.inv_eq_right_inv (stepP_mul hv hP)

theorem stepP_posDef (hv : 0 < v) (hP : P.PosDef) : (stepP v φ P).PosDef := by
  have h : (P⁻¹ + v⁻¹ • vecMulVec φ φ).PosDef := hP.inv.add_posSemidef (by
    have := (posSemidef_vecMulVec_self_star φ).smul (inv_nonneg.mpr hv.le); simpa using this)
  have := h.inv
  rwa [← stepP_inv hv hP, Matrix.nonsing_inv_nonsing_inv] at this
  exact (Matrix.isUnit_iff_isUnit_det _).mp (IsUnit.of_mul_eq_one _ (stepP_mul hv hP))

/-- Negative log density (times two, constants dropped) of a row of weights `w` under the memory. -/
noncomputable def energy (P : Matrix k k ℝ) (μ w : k → ℝ) : ℝ := (w - μ) ⬝ᵥ P⁻¹ *ᵥ (w - μ)

/-- THE EXACT BAYES STEP, for one output column. Belief before times likelihood of the observation equals predictive times belief
after, as an identity in the unknown weights `w`. It holds for features chosen in any way from the past. -/
theorem bayes_step (hv : 0 < v) (hP : P.PosDef) (μ w : k → ℝ) (y : ℝ) :
    energy P μ w + v⁻¹ * (y - φ ⬝ᵥ w) ^ 2 =
      (spread v P φ)⁻¹ * (y - φ ⬝ᵥ μ) ^ 2 + energy (stepP v φ P) (μ + (y - φ ⬝ᵥ μ) • gain v P φ) w := by
  have hs := (spread_pos (φ := φ) hv hP).ne'
  have hu : IsUnit P.det := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have hsym : P⁻¹ᵀ = P⁻¹ := by simpa using hP.inv.isHermitian.eq
  have hg : P⁻¹ *ᵥ gain v P φ = (spread v P φ)⁻¹ • φ := by
    rw [gain, mulVec_smul, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have hφg : φ ⬝ᵥ gain v P φ = (spread v P φ)⁻¹ * (spread v P φ - v) := by
    rw [gain, dotProduct_smul, smul_eq_mul]; unfold spread; ring
  set d := w - μ with hd
  set e := y - φ ⬝ᵥ μ with he
  set g := gain v P φ with hgdef
  set s := spread v P φ with hsdef
  have hw : y - φ ⬝ᵥ w = e - φ ⬝ᵥ d := by rw [he, hd, dotProduct_sub]; ring
  have hsub : w - (μ + e • g) = d - e • g := by rw [hd]; abel
  have hcross : g ⬝ᵥ P⁻¹ *ᵥ d = s⁻¹ * (φ ⬝ᵥ d) := by
    rw [dotProduct_mulVec, ← mulVec_transpose, hsym, hg, smul_dotProduct, smul_eq_mul]
  have hrank : ∀ x : k → ℝ, x ⬝ᵥ vecMulVec φ φ *ᵥ x = (φ ⬝ᵥ x) ^ 2 := fun x => by
    rw [vecMulVec_mulVec]; simp [dotProduct_smul, dotProduct_comm x φ, sq]
  rw [hw, energy, energy, stepP_inv hv hP, hsub, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, hrank, smul_eq_mul,
    ← hd]
  clear_value d e g s
  rw [mulVec_sub, mulVec_smul, hg, dotProduct_sub, sub_dotProduct, sub_dotProduct, dotProduct_sub φ]
  simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul, hcross, dotProduct_comm d φ, dotProduct_comm g φ, hφg]
  field_simp
  ring

/-- The readout block of the memory performs exactly that belief update, column by column. -/
theorem stepS_col (S : Matrix k m ℝ) (y : m → ℝ) (j : m) :
    (fun i => stepS v φ y P S i j) = (fun i => S i j) + (y j - φ ⬝ᵥ fun i => S i j) • gain v P φ := by
  ext i
  simp only [stepS, kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul, Matrix.add_apply, Matrix.sub_apply, vecMulVec_apply,
    Pi.add_apply, Pi.smul_apply, smul_eq_mul, vecMul]
  ring

end Belief
#print axioms Belief.stepP_inv
#print axioms Belief.stepP_posDef
#print axioms Belief.bayes_step
#print axioms Belief.stepS_col
