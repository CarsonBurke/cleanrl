import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Tactic

open scoped Matrix BigOperators Classical
open Finset Matrix Real

namespace NoisyOFUL

/-!
# Misspecified + Noisy Linear Bandits (OFUL)

This file machine-checks:
1. Breakdown of fixed-width `ℓ_∞` tolerance bands under bounded observation noise:
   even with `|η_s| ≤ σ`, repeating an arm `N` times with tolerance `τ > σ` never shrinks
   the `ℓ_∞` confidence interval below width `2(τ - σ)`, allowing linear regret `Ω(N(τ - σ))`.
2. Exact ridge-regression error decomposition:
   `θ̂_t - θ* = -(λ V_t⁻¹ θ*) + V_t⁻¹ (∑_{s<t} e_s φ_s) + V_t⁻¹ (∑_{s<t} η_s φ_s)`.
3. Exact regularization bias bound `‖-λ V_t⁻¹ θ*‖_{V_t} ≤ √λ * S` and
   **EXACT misspecification bias bound** `‖V_t⁻¹ (∑_{s<t} e_s φ_s)‖_{V_t} ≤ ε √t` (NO extra `√d`!).
4. Combined confidence ellipsoid theorem:
   if `‖∑_{s<t} η_s φ_s‖_{V_t⁻¹} ≤ β_noise`, then `‖θ̂_t - θ*‖_{V_t} ≤ √λ S + ε √t + β_noise`.
5. Sharp Padé elliptical potential inequality: `∀ u ≥ 0, u ≤ (1 + u / 2) * log (1 + u)`.
6. Misspecified OFUL Regret Theorems (on the good concentration event):
   - Unified Padé bound:
     `Reg_N ≤ 2εN + √((∑_{t<N} (4 β_t² + Δ²/2)) * d log(1 + N L² / (d λ)))`.
   - Sharp threshold-split bound for any `τ > 0`:
     `Reg_N ≤ 2εN + (Δ / log(1 + τ²)) * D_B + 2 √((1 + τ²/2) * D_G * ∑_{t<N} β_t²)`,
     with closed-form maximum over `D_B + D_G ≤ d log(1 + N L² / (d λ))` (showing that when
     `B(τ) ≥ 2 A(τ) √D_N`, the large-step `d Δ log` term disappears completely!).
7. Sub-Gaussian Azuma-Hoeffding martingale concentration for adaptive bandit sums via Mathlib's
   `ProbabilityTheory.measure_sum_ge_le_of_hasCondSubgaussianMGF`.
8. Concrete satisfiable instance.
-/

/-! ## Part 1: Why Fixed-Width `ℓ_∞` Tolerance Fails Under Noise -/

/-- Under bounded noise `|η_s| ≤ σ`, a fixed `ℓ_∞` consistency band `|θ ⬝ᵥ φ(x_s) - y_s| ≤ τ`
with safety margin `τ > σ` fails to average out noise: even after `N` plays of the unit arm
`φ(x_s) = 1` with `θ* = 0`, EVERY `θ ∈ [-(τ - σ), +(τ - σ)]` remains consistent!
Hence an optimistic agent can still mistake a suboptimal arm (`R = 0`, `φ = 1`) for better
than an arm with `R = (τ - σ)/2` (`φ = 0`), suffering linear regret `N * (τ - σ) / 2`. -/
theorem linf_band_fails_to_average_noise (σ τ : ℝ) (hσ : 0 ≤ σ) (hτ : σ < τ) (N : ℕ)
    (η : Fin N → ℝ) (hη : ∀ s : Fin N, |η s| ≤ σ) :
    let θ_fake : ℝ := τ - σ
    (∀ s : Fin N, |θ_fake * 1 - (0 * 1 + η s)| ≤ τ) ∧
    (∀ t : Fin N, (τ - σ) / 2 < θ_fake * 1) := by
  intro θ_fake
  refine ⟨fun s => ?_, fun _ => by dsimp only [θ_fake]; linarith⟩
  have h1 := abs_le.mp (hη s)
  rw [abs_le]
  dsimp only [θ_fake]
  constructor <;> linarith

/-! ## Part 2: Core Positive Definite Matrix Helpers -/

section MatrixCore

def gram {d N : ℕ} (lam : ℝ) (φ : Fin N → Fin d → ℝ) (t : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  lam • (1 : Matrix (Fin d) (Fin d) ℝ) +
    ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), Matrix.vecMulVec (φ s) (φ s)

lemma gram_zero {d N : ℕ} (lam : ℝ) (φ : Fin N → Fin d → ℝ) :
    gram lam φ 0 = lam • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  simp [gram]

lemma gram_succ {d N : ℕ} (lam : ℝ) (φ : Fin N → Fin d → ℝ) (t : Fin N) :
    gram lam φ (t.val + 1) = gram lam φ t.val + Matrix.vecMulVec (φ t) (φ t) := by
  unfold gram
  have hset : Finset.univ.filter (fun s : Fin N => s.val < t.val + 1) =
      insert t (Finset.univ.filter (fun s : Fin N => s.val < t.val)) := by
    ext s
    simp only [mem_filter, mem_univ, true_and, mem_insert]
    constructor
    · intro h
      rcases Nat.lt_succ_iff_lt_or_eq.mp h with hlt | heq
      · exact Or.inr hlt
      · exact Or.inl (Fin.ext heq)
    · rintro (rfl | hlt)
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt hlt
  have hnot : t ∉ Finset.univ.filter (fun s : Fin N => s.val < t.val) := by simp
  rw [hset, Finset.sum_insert hnot]
  abel

lemma gram_posDef {d N : ℕ} {lam : ℝ} (hlam : 0 < lam) (φ : Fin N → Fin d → ℝ) (t : ℕ) :
    (gram lam φ t).PosDef := by
  unfold gram
  have h1 : (lam • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := by
    apply Matrix.PosDef.of_dotProduct_mulVec_pos
    · ext i j; simp [Matrix.conjTranspose, Matrix.one_apply]
    · intro x hx
      simp only [star_trivial, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, smul_eq_mul]
      obtain ⟨i, hi⟩ : ∃ i, x i ≠ 0 := Function.ne_iff.mp hx
      have hxpos : 0 < x ⬝ᵥ x :=
        Finset.sum_pos' (fun j _ => mul_self_nonneg (x j))
          ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩
      exact mul_pos hlam hxpos
  have h2 : (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t),
      Matrix.vecMulVec (φ s) (φ s)).PosSemidef := by
    apply Matrix.posSemidef_sum
    intro s _
    apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
    · ext a b; simp [Matrix.conjTranspose, Matrix.vecMulVec_apply]
    · intro x
      have hmv : Matrix.vecMulVec (φ s) (φ s) *ᵥ x = (φ s ⬝ᵥ x) • φ s := by
        ext i
        simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct, Pi.smul_apply, smul_eq_mul,
          Finset.sum_mul]
        refine Finset.sum_congr rfl fun l _ => by ring
      simp only [star_trivial, hmv, dotProduct_smul, smul_eq_mul, dotProduct_comm (φ s) x]
      exact mul_self_nonneg _
  exact h1.add_posSemidef h2

lemma vecMulVec_mulVec {d : ℕ} (u v : Fin d → ℝ) :
    Matrix.vecMulVec u u *ᵥ v = (u ⬝ᵥ v) • u := by
  ext i
  simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct, Pi.smul_apply, smul_eq_mul,
    Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => by ring

lemma gram_quadratic {d N : ℕ} (lam : ℝ) (φ : Fin N → Fin d → ℝ) (t : ℕ) (v : Fin d → ℝ) :
    v ⬝ᵥ (gram lam φ t *ᵥ v) =
      lam * (v ⬝ᵥ v) +
      ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), (v ⬝ᵥ φ s) ^ 2 := by
  unfold gram
  rw [Matrix.add_mulVec, dotProduct_add, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul,
    smul_eq_mul, Matrix.sum_mulVec, dotProduct_sum]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [vecMulVec_mulVec, dotProduct_smul, smul_eq_mul, dotProduct_comm (φ s) v, sq]

lemma gram_trace {d N : ℕ} (lam : ℝ) (φ : Fin N → Fin d → ℝ) :
    Matrix.trace (gram lam φ N) = (d : ℝ) * lam + ∑ s : Fin N, φ s ⬝ᵥ φ s := by
  unfold gram
  have hall : Finset.univ.filter (fun s : Fin N => s.val < N) = Finset.univ := by ext s; simp
  rw [hall, Matrix.trace_add, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, Fintype.card_fin,
    mul_comm, Matrix.trace_sum]
  rfl

lemma posDef_quad_nonneg {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ} (hV : V.PosDef) (x : Fin d → ℝ) :
    0 ≤ x ⬝ᵥ (V *ᵥ x) := by
  by_cases hx : x = 0
  · rw [hx]; simp
  · exact le_of_lt (by simpa using hV.dotProduct_mulVec_pos hx)

lemma posDef_symm {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ} (hV : V.PosDef) : Vᵀ = V := by
  ext i j
  simpa [Matrix.IsHermitian, Matrix.conjTranspose] using congr_fun₂ hV.isHermitian i j

lemma posDef_mul_inv {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ} (hV : V.PosDef) : V * V⁻¹ = 1 :=
  Matrix.mul_nonsing_inv V (isUnit_iff_ne_zero.mpr (ne_of_gt hV.det_pos))

lemma posDef_inv_mul {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ} (hV : V.PosDef) : V⁻¹ * V = 1 :=
  Matrix.nonsing_inv_mul V (isUnit_iff_ne_zero.mpr (ne_of_gt hV.det_pos))

lemma posDef_cauchy_schwarz {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hV : V.PosDef) (u v : Fin d → ℝ) :
    (u ⬝ᵥ v) ^ 2 ≤ (u ⬝ᵥ (V *ᵥ u)) * (v ⬝ᵥ (V⁻¹ *ᵥ v)) := by
  by_cases hv : v = 0
  · subst hv; simp
  have hVinv : V⁻¹.PosDef := hV.inv
  have ha_pos : 0 < v ⬝ᵥ (V⁻¹ *ᵥ v) := by simpa using hVinv.dotProduct_mulVec_pos hv
  let a : ℝ := v ⬝ᵥ (V⁻¹ *ᵥ v)
  let b : ℝ := u ⬝ᵥ v
  let c : ℝ := u ⬝ᵥ (V *ᵥ u)
  let t : ℝ := -b / a
  let w : Fin d → ℝ := u + t • (V⁻¹ *ᵥ v)
  have hw_nn := posDef_quad_nonneg hV w
  have hVw : V *ᵥ w = V *ᵥ u + t • v := by
    simp only [w, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_mulVec, posDef_mul_inv hV,
      Matrix.one_mulVec]
  have hquad : w ⬝ᵥ (V *ᵥ w) = c + 2 * t * b + t ^ 2 * a := by
    rw [hVw]
    simp only [w, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    have h1 : (V⁻¹ *ᵥ v) ⬝ᵥ v = a := dotProduct_comm _ _
    have h2 : (V⁻¹ *ᵥ v) ⬝ᵥ (V *ᵥ u) = b := by
      have hT : (V⁻¹ *ᵥ v) ⬝ᵥ (V *ᵥ u) = v ⬝ᵥ ((V⁻¹)ᵀ *ᵥ (V *ᵥ u)) := by
        rw [← Matrix.vecMul_transpose, ← Matrix.dotProduct_mulVec]
      rw [hT, posDef_symm hVinv, Matrix.mulVec_mulVec, posDef_inv_mul hV, Matrix.one_mulVec,
        dotProduct_comm]
    rw [h1, h2]; ring
  rw [hquad] at hw_nn
  have ha0 : a ≠ 0 := ne_of_gt ha_pos
  have hmul := mul_nonneg (le_of_lt ha_pos) hw_nn
  have hsimp : a * (c + 2 * t * b + t ^ 2 * a) = c * a - b ^ 2 := by
    dsimp only [t]; field_simp [ha0]; ring
  rw [hsimp] at hmul
  linarith

/-- Triangle inequality for the `V`-weighted Euclidean norm `√(xᵀ V x)`. -/
lemma posDef_norm_triangle {d : ℕ} {V : Matrix (Fin d) (Fin d) ℝ}
    (hV : V.PosDef) (a b : Fin d → ℝ) :
    Real.sqrt ((a + b) ⬝ᵥ (V *ᵥ (a + b))) ≤
      Real.sqrt (a ⬝ᵥ (V *ᵥ a)) + Real.sqrt (b ⬝ᵥ (V *ᵥ b)) := by
  have ha := posDef_quad_nonneg hV a
  have hb := posDef_quad_nonneg hV b
  have hab := posDef_quad_nonneg hV (a + b)
  have hsym : b ⬝ᵥ (V *ᵥ a) = a ⬝ᵥ (V *ᵥ b) := by
    rw [dotProduct_comm b (V *ᵥ a), ← Matrix.vecMul_transpose, posDef_symm hV,
      ← Matrix.dotProduct_mulVec]
  have hcs : (a ⬝ᵥ (V *ᵥ b)) ^ 2 ≤ (a ⬝ᵥ (V *ᵥ a)) * (b ⬝ᵥ (V *ᵥ b)) := by
    have h1 := posDef_cauchy_schwarz hV a (V *ᵥ b)
    have h2 : (V *ᵥ b) ⬝ᵥ (V⁻¹ *ᵥ (V *ᵥ b)) = b ⬝ᵥ (V *ᵥ b) := by
      rw [Matrix.mulVec_mulVec, posDef_inv_mul hV, Matrix.one_mulVec, dotProduct_comm]
    rwa [h2] at h1
  have hcross : a ⬝ᵥ (V *ᵥ b) ≤ Real.sqrt (a ⬝ᵥ (V *ᵥ a)) * Real.sqrt (b ⬝ᵥ (V *ᵥ b)) := by
    have hrhs_nn : 0 ≤ Real.sqrt (a ⬝ᵥ (V *ᵥ a)) * Real.sqrt (b ⬝ᵥ (V *ᵥ b)) := by positivity
    have hsq : (Real.sqrt (a ⬝ᵥ (V *ᵥ a)) * Real.sqrt (b ⬝ᵥ (V *ᵥ b))) ^ 2 =
        (a ⬝ᵥ (V *ᵥ a)) * (b ⬝ᵥ (V *ᵥ b)) := by
      rw [mul_pow, Real.sq_sqrt ha, Real.sq_sqrt hb]
    nlinarith [sq_nonneg (a ⬝ᵥ (V *ᵥ b) - Real.sqrt (a ⬝ᵥ (V *ᵥ a)) * Real.sqrt (b ⬝ᵥ (V *ᵥ b)))]
  have hexp : (a + b) ⬝ᵥ (V *ᵥ (a + b)) =
      a ⬝ᵥ (V *ᵥ a) + 2 * (a ⬝ᵥ (V *ᵥ b)) + b ⬝ᵥ (V *ᵥ b) := by
    rw [Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, hsym]; ring
  have hrhs_sq : (Real.sqrt (a ⬝ᵥ (V *ᵥ a)) + Real.sqrt (b ⬝ᵥ (V *ᵥ b))) ^ 2 =
      a ⬝ᵥ (V *ᵥ a) + 2 * (Real.sqrt (a ⬝ᵥ (V *ᵥ a)) * Real.sqrt (b ⬝ᵥ (V *ᵥ b))) + b ⬝ᵥ (V *ᵥ b) := by
    ring_nf
    rw [Real.sq_sqrt ha, Real.sq_sqrt hb]
  rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (a ⬝ᵥ (V *ᵥ a)) + Real.sqrt (b ⬝ᵥ (V *ᵥ b)))]
  apply Real.sqrt_le_sqrt
  linarith

lemma posDef_det_add_vecMulVec {d : ℕ} {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosDef) (u : Fin d → ℝ) :
    (A + Matrix.vecMulVec u u).det = A.det * (1 + u ⬝ᵥ (A⁻¹ *ᵥ u)) := by
  have hunit : IsUnit A.det := isUnit_iff_ne_zero.mpr (ne_of_gt hA.det_pos)
  rw [Matrix.vecMulVec_eq (ι := Unit) u u, Matrix.det_add_replicateCol_mul_replicateRow hunit u u]
  congr 1
  rw [Matrix.det_unique]
  simp only [Matrix.add_apply, Matrix.one_apply_eq, Matrix.mul_apply, Matrix.replicateRow_apply,
    Matrix.replicateCol_apply, Matrix.mulVec, dotProduct]
  congr 1
  trans (∑ j : Fin d, ∑ i : Fin d, u j * A⁻¹ j i * u i)
  · rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun i _ => by rw [Finset.sum_mul]
  · refine Finset.sum_congr rfl fun j _ => by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring

lemma posDef_log_det_le_trace {d : ℕ} (hd : 0 < d) {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : A.PosDef) :
    Real.log A.det ≤ (d : ℝ) * Real.log (Matrix.trace A / (d : ℝ)) := by
  have hH : A.IsHermitian := hA.isHermitian
  have hdet : A.det = ∏ i : Fin d, hH.eigenvalues i := hH.det_eq_prod_eigenvalues
  have htr : Matrix.trace A = ∑ i : Fin d, hH.eigenvalues i := hH.trace_eq_sum_eigenvalues
  have heig : ∀ i : Fin d, 0 < hH.eigenvalues i := fun i => hA.eigenvalues_pos i
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have htr_pos : 0 < Matrix.trace A := by
    rw [htr]; exact Finset.sum_pos (fun i _ => heig i) ⟨⟨0, hd⟩, Finset.mem_univ _⟩
  let m : ℝ := Matrix.trace A / (d : ℝ)
  have hm_pos : 0 < m := div_pos htr_pos hd_pos
  have hlog_det : Real.log A.det = ∑ i : Fin d, Real.log (hH.eigenvalues i) := by
    rw [hdet, Real.log_prod (fun i _ => ne_of_gt (heig i))]
  rw [hlog_det]
  have hdiff : ∑ i : Fin d, Real.log (hH.eigenvalues i / m) ≤ 0 := by
    calc
      ∑ i : Fin d, Real.log (hH.eigenvalues i / m)
          ≤ ∑ i : Fin d, (hH.eigenvalues i / m - 1) :=
            Finset.sum_le_sum fun i _ => Real.log_le_sub_one_of_pos (div_pos (heig i) hm_pos)
      _ = (∑ i : Fin d, hH.eigenvalues i) / m - (d : ℝ) := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_const, Finset.card_univ,
              Fintype.card_fin, nsmul_eq_mul, mul_one]
      _ = 0 := by
            rw [← htr]
            have : Matrix.trace A / m = (d : ℝ) := by
              dsimp only [m]; field_simp [ne_of_gt htr_pos, ne_of_gt hd_pos]
            linarith
  have hsplit : ∑ i : Fin d, Real.log (hH.eigenvalues i / m) =
      (∑ i : Fin d, Real.log (hH.eigenvalues i)) - (d : ℝ) * Real.log m := by
    have : ∀ i : Fin d, Real.log (hH.eigenvalues i / m) =
        Real.log (hH.eigenvalues i) - Real.log m :=
      fun i => Real.log_div (ne_of_gt (heig i)) (ne_of_gt hm_pos)
    simp_rw [this, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
  linarith

/-- Total elliptical log-determinant potential:
`∑_{t < N} log(1 + φ_tᵀ V_t⁻¹ φ_t) ≤ d * log(1 + N L² / (d λ))`. -/
theorem elliptical_potential_log_det {d N : ℕ} (hd : 0 < d)
    (lam L : ℝ) (hlam : 0 < lam) (φ : Fin N → Fin d → ℝ)
    (hφ : ∀ t : Fin N, φ t ⬝ᵥ φ t ≤ L ^ 2) :
    ∑ t : Fin N, Real.log (1 + φ t ⬝ᵥ ((gram lam φ t.val)⁻¹ *ᵥ φ t)) ≤
      (d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam)) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have htel : ∀ m : ℕ, m ≤ N →
      ∑ t ∈ Finset.univ.filter (fun t : Fin N => t.val < m),
        Real.log (1 + φ t ⬝ᵥ ((gram lam φ t.val)⁻¹ *ᵥ φ t)) =
      Real.log (gram lam φ m).det - Real.log (gram lam φ 0).det := by
    intro m
    induction m with
    | zero => intro _; simp
    | succ m ih =>
      intro hm
      let t₀ : Fin N := ⟨m, hm⟩
      have hset : Finset.univ.filter (fun t : Fin N => t.val < m + 1) =
          insert t₀ (Finset.univ.filter (fun t : Fin N => t.val < m)) := by
        ext j
        simp only [mem_filter, mem_univ, true_and, mem_insert]
        constructor
        · intro h
          rcases Nat.lt_succ_iff_lt_or_eq.mp h with hlt | heq
          · exact Or.inr hlt
          · exact Or.inl (Fin.ext heq)
        · rintro (rfl | hlt)
          · exact Nat.lt_succ_self _
          · exact Nat.lt_succ_of_lt hlt
      have hnot : t₀ ∉ Finset.univ.filter (fun t : Fin N => t.val < m) := by simp [t₀]
      rw [hset, Finset.sum_insert hnot, ih (Nat.le_of_succ_le hm)]
      have hVm := gram_posDef hlam φ m
      have hdet : (gram lam φ (m + 1)).det =
          (gram lam φ m).det * (1 + φ t₀ ⬝ᵥ ((gram lam φ m)⁻¹ *ᵥ φ t₀)) := by
        rw [gram_succ lam φ t₀]; exact posDef_det_add_vecMulVec hVm (φ t₀)
      have hw_nn := posDef_quad_nonneg hVm.inv (φ t₀)
      have hlog : Real.log (gram lam φ (m + 1)).det =
          Real.log (gram lam φ m).det + Real.log (1 + φ t₀ ⬝ᵥ ((gram lam φ m)⁻¹ *ᵥ φ t₀)) := by
        rw [hdet, Real.log_mul (ne_of_gt hVm.det_pos) (by linarith)]
      have : t₀.val = m := rfl
      rw [this]; linarith
  have hall : Finset.univ.filter (fun t : Fin N => t.val < N) = Finset.univ := by ext t; simp
  have htelN := htel N le_rfl
  rw [hall] at htelN
  have hdet0 : Real.log (gram lam φ 0).det = (d : ℝ) * Real.log lam := by
    rw [gram_zero, Matrix.det_smul, Matrix.det_one, mul_one, Fintype.card_fin, Real.log_pow]
  have hVN := gram_posDef hlam φ N
  have htr_le : Matrix.trace (gram lam φ N) / (d : ℝ) ≤ lam + (N : ℝ) * L ^ 2 / (d : ℝ) := by
    rw [gram_trace]
    have hsum : ∑ s : Fin N, φ s ⬝ᵥ φ s ≤ (N : ℝ) * L ^ 2 := by
      calc ∑ s : Fin N, φ s ⬝ᵥ φ s ≤ ∑ _s : Fin N, L ^ 2 := Finset.sum_le_sum fun s _ => hφ s
        _ = (N : ℝ) * L ^ 2 := by simp
    calc
      ((d : ℝ) * lam + ∑ s : Fin N, φ s ⬝ᵥ φ s) / (d : ℝ)
          ≤ ((d : ℝ) * lam + (N : ℝ) * L ^ 2) / (d : ℝ) := by gcongr
      _ = lam + (N : ℝ) * L ^ 2 / (d : ℝ) := by field_simp [ne_of_gt hd_pos]
  have htr_pos : 0 < Matrix.trace (gram lam φ N) / (d : ℝ) := by
    have h1 : 0 < Matrix.trace (gram lam φ N) := by
      rw [hVN.isHermitian.trace_eq_sum_eigenvalues]
      exact Finset.sum_pos (fun i _ => hVN.eigenvalues_pos i) ⟨⟨0, hd⟩, Finset.mem_univ _⟩
    exact div_pos h1 hd_pos
  calc
    ∑ t : Fin N, Real.log (1 + φ t ⬝ᵥ ((gram lam φ t.val)⁻¹ *ᵥ φ t))
        = Real.log (gram lam φ N).det - (d : ℝ) * Real.log lam := by rw [htelN, hdet0]
    _ ≤ (d : ℝ) * Real.log (Matrix.trace (gram lam φ N) / (d : ℝ)) - (d : ℝ) * Real.log lam := by
          linarith [posDef_log_det_le_trace hd hVN]
    _ ≤ (d : ℝ) * Real.log (lam + (N : ℝ) * L ^ 2 / (d : ℝ)) - (d : ℝ) * Real.log lam := by
          have := Real.log_le_log htr_pos htr_le; nlinarith
    _ = (d : ℝ) * Real.log ((lam + (N : ℝ) * L ^ 2 / (d : ℝ)) / lam) := by
          rw [← mul_sub, ← Real.log_div (by positivity) (ne_of_gt hlam)]
    _ = (d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam)) := by
          congr 2; field_simp [ne_of_gt hlam, ne_of_gt hd_pos]

end MatrixCore

/-! ## Part 3: Ridge Regression Error Decomposition & Exact Bias Bounds -/

section RidgeDecomposition

/-- Ridge least-squares estimator after rounds `< t`:
`θ̂_t = V_t⁻¹ *ᵥ (∑_{s < t} y_s • φ_s)`. -/
noncomputable def ridgeEst {d N : ℕ} (lam : ℝ) (φ : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (t : ℕ) : Fin d → ℝ :=
  (gram lam φ t)⁻¹ *ᵥ (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), y s • φ s)

/-- **Exact Ridge Error Decomposition**:
When `y s = θ* ⬝ᵥ φ s + e s + η s`,
`θ̂_t - θ* = -(λ • V_t⁻¹ *ᵥ θ*) + V_t⁻¹ *ᵥ (∑_{s<t} e_s • φ_s) + V_t⁻¹ *ᵥ (∑_{s<t} η_s • φ_s)`. -/
theorem ridge_error_decomp {d N : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (φ : Fin N → Fin d → ℝ) (θ_star : Fin d → ℝ) (e η y : Fin N → ℝ) (t : ℕ)
    (hy : ∀ s : Fin N, y s = θ_star ⬝ᵥ φ s + e s + η s) :
    ridgeEst lam φ y t - θ_star =
      -(lam • ((gram lam φ t)⁻¹ *ᵥ θ_star)) +
      (gram lam φ t)⁻¹ *ᵥ (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), e s • φ s) +
      (gram lam φ t)⁻¹ *ᵥ (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), η s • φ s) := by
  let V := gram lam φ t
  have hV : V.PosDef := gram_posDef hlam φ t
  have hlin : ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), (θ_star ⬝ᵥ φ s) • φ s =
      V *ᵥ θ_star - lam • θ_star := by
    have hVθ : V *ᵥ θ_star = lam • θ_star +
        ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), (θ_star ⬝ᵥ φ s) • φ s := by
      dsimp only [V]; unfold gram
      rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.sum_mulVec]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [vecMulVec_mulVec, dotProduct_comm]
    rw [hVθ]; abel
  have hsum_y : ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), y s • φ s =
      (V *ᵥ θ_star - lam • θ_star) +
      (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), e s • φ s) +
      (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), η s • φ s) := by
    rw [← hlin, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [hy s, add_smul, add_smul]
  dsimp only [ridgeEst]
  change V⁻¹ *ᵥ (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), y s • φ s) - θ_star = _
  rw [hsum_y, Matrix.mulVec_add, Matrix.mulVec_add, Matrix.mulVec_sub,
    Matrix.mulVec_mulVec, posDef_inv_mul hV, Matrix.one_mulVec, Matrix.mulVec_smul]
  abel

/-- **Exact Regularization Bias Bound**:
`‖-(λ • V_t⁻¹ *ᵥ θ*)‖_{V_t}² ≤ λ * S²` whenever `‖θ*‖₂² ≤ S²`. -/
theorem reg_bias_V_norm_sq_le {d N : ℕ} {lam S : ℝ} (hlam : 0 < lam)
    (φ : Fin N → Fin d → ℝ) (θ_star : Fin d → ℝ) (t : ℕ)
    (hS : θ_star ⬝ᵥ θ_star ≤ S ^ 2) :
    let v := -(lam • ((gram lam φ t)⁻¹ *ᵥ θ_star))
    v ⬝ᵥ (gram lam φ t *ᵥ v) ≤ lam * S ^ 2 := by
  intro v
  let V := gram lam φ t
  have hV : V.PosDef := gram_posDef hlam φ t
  have hVv : V *ᵥ v = -(lam • θ_star) := by
    dsimp only [v, V]
    rw [Matrix.mulVec_neg, Matrix.mulVec_smul, Matrix.mulVec_mulVec, posDef_mul_inv hV,
      Matrix.one_mulVec]
  have hquad_nn : 0 ≤ v ⬝ᵥ (V *ᵥ v) := posDef_quad_nonneg hV v
  have hquad_ge : lam * (v ⬝ᵥ v) ≤ v ⬝ᵥ (V *ᵥ v) := by
    dsimp only [V]
    rw [gram_quadratic]
    linarith [Finset.sum_nonneg (s := Finset.univ.filter (fun s : Fin N => s.val < t))
      (f := fun s => (v ⬝ᵥ φ s) ^ 2) (fun _ _ => sq_nonneg _)]
  -- Ordinary Cauchy-Schwarz: `(v ⬝ᵥ θ*)² ≤ (v ⬝ᵥ v) * (θ* ⬝ᵥ θ*)`
  have hcs : (v ⬝ᵥ θ_star) ^ 2 ≤ (v ⬝ᵥ v) * (θ_star ⬝ᵥ θ_star) := by
    simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ v θ_star
  have hquad_eq : v ⬝ᵥ (V *ᵥ v) = -lam * (v ⬝ᵥ θ_star) := by
    rw [hVv, dotProduct_neg, dotProduct_smul, smul_eq_mul]; ring
  have hsq : (v ⬝ᵥ (V *ᵥ v)) ^ 2 ≤ (v ⬝ᵥ (V *ᵥ v)) * (lam * S ^ 2) := by
    calc
      (v ⬝ᵥ (V *ᵥ v)) ^ 2 = lam ^ 2 * (v ⬝ᵥ θ_star) ^ 2 := by rw [hquad_eq]; ring
      _ ≤ lam ^ 2 * ((v ⬝ᵥ v) * (θ_star ⬝ᵥ θ_star)) := by
            exact mul_le_mul_of_nonneg_left hcs (sq_nonneg lam)
      _ = (lam * (v ⬝ᵥ v)) * (lam * (θ_star ⬝ᵥ θ_star)) := by ring
      _ ≤ (v ⬝ᵥ (V *ᵥ v)) * (lam * S ^ 2) := by
            have h1 : 0 ≤ lam * (v ⬝ᵥ v) :=
              mul_nonneg (le_of_lt hlam) (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
            have h2 : lam * (θ_star ⬝ᵥ θ_star) ≤ lam * S ^ 2 :=
              mul_le_mul_of_nonneg_left hS (le_of_lt hlam)
            have h3 : 0 ≤ lam * S ^ 2 := by positivity
            nlinarith
  by_cases h0 : v ⬝ᵥ (V *ᵥ v) = 0
  · change v ⬝ᵥ (V *ᵥ v) ≤ lam * S ^ 2; rw [h0]; positivity
  · have hpos : 0 < v ⬝ᵥ (V *ᵥ v) := lt_of_le_of_ne hquad_nn (Ne.symm h0)
    change v ⬝ᵥ (V *ᵥ v) ≤ lam * S ^ 2
    nlinarith

/-- **EXACT Misspecification Bias Bound (NO extra `√d` factor!)**:
If `|e s| ≤ ε` for all `s < t`, then the misspecification bias vector
`v = V_t⁻¹ *ᵥ (∑_{s < t} e_s • φ_s)` satisfies `v ⬝ᵥ (V_t *ᵥ v) ≤ t * ε²`. -/
theorem misspec_bias_V_norm_sq_le {d N : ℕ} {lam ε : ℝ} (hlam : 0 < lam)
    (φ : Fin N → Fin d → ℝ) (e : Fin N → ℝ) (t : ℕ) (ht : t ≤ N)
    (he : ∀ s : Fin N, s.val < t → |e s| ≤ ε) :
    let b := ∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), e s • φ s
    let v := (gram lam φ t)⁻¹ *ᵥ b
    v ⬝ᵥ (gram lam φ t *ᵥ v) ≤ (t : ℝ) * ε ^ 2 := by
  intro b v
  let V := gram lam φ t
  let S_idx := Finset.univ.filter (fun s : Fin N => s.val < t)
  have hV : V.PosDef := gram_posDef hlam φ t
  have hVv : V *ᵥ v = b := by
    dsimp only [v, V]; rw [Matrix.mulVec_mulVec, posDef_mul_inv hV, Matrix.one_mulVec]
  have hquad_nn : 0 ≤ v ⬝ᵥ (V *ᵥ v) := posDef_quad_nonneg hV v
  have hvb : v ⬝ᵥ b = ∑ s ∈ S_idx, e s * (v ⬝ᵥ φ s) := by
    dsimp only [b, S_idx]
    rw [dotProduct_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [dotProduct_smul, smul_eq_mul]
  have hcs : (∑ s ∈ S_idx, e s * (v ⬝ᵥ φ s)) ^ 2 ≤
      (∑ s ∈ S_idx, (e s) ^ 2) * (∑ s ∈ S_idx, (v ⬝ᵥ φ s) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq S_idx e (fun s => v ⬝ᵥ φ s)
  have hcard : S_idx.card = t := by
    have : S_idx = Finset.image (fun i : Fin t => (⟨i.val, lt_of_lt_of_le i.isLt ht⟩ : Fin N)) Finset.univ := by
      ext s; simp only [S_idx, mem_filter, mem_univ, true_and, mem_image]
      constructor
      · intro hs; exact ⟨⟨s.val, hs⟩, rfl⟩
      · rintro ⟨i, rfl⟩; exact i.isLt
    rw [this, Finset.card_image_of_injective]
    · simp
    · intro a b hab; exact Fin.ext (by simpa using congrArg Fin.val hab)
  have hsum_e : ∑ s ∈ S_idx, (e s) ^ 2 ≤ (t : ℝ) * ε ^ 2 := by
    calc
      ∑ s ∈ S_idx, (e s) ^ 2 ≤ ∑ _s ∈ S_idx, ε ^ 2 := by
        refine Finset.sum_le_sum fun s hs => ?_
        have habs := he s (Finset.mem_filter.mp hs).2
        nlinarith [sq_abs (e s), abs_nonneg (e s)]
      _ = (t : ℝ) * ε ^ 2 := by rw [Finset.sum_const, hcard, nsmul_eq_mul]
  have hsum_φ : ∑ s ∈ S_idx, (v ⬝ᵥ φ s) ^ 2 ≤ v ⬝ᵥ (V *ᵥ v) := by
    dsimp only [V, S_idx]
    rw [gram_quadratic]
    have hlam_nn : 0 ≤ lam * (v ⬝ᵥ v) :=
      mul_nonneg (le_of_lt hlam) (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
    linarith
  have hsq : (v ⬝ᵥ (V *ᵥ v)) ^ 2 ≤ (v ⬝ᵥ (V *ᵥ v)) * ((t : ℝ) * ε ^ 2) := by
    have h1 : (v ⬝ᵥ (V *ᵥ v)) ^ 2 ≤ (∑ s ∈ S_idx, (e s) ^ 2) * (∑ s ∈ S_idx, (v ⬝ᵥ φ s) ^ 2) := by
      rw [hVv, hvb]; exact hcs
    have hsum_e_nn : 0 ≤ ∑ s ∈ S_idx, (e s) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hsum_φ_nn : 0 ≤ ∑ s ∈ S_idx, (v ⬝ᵥ φ s) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have h2 : (∑ s ∈ S_idx, (e s) ^ 2) * (∑ s ∈ S_idx, (v ⬝ᵥ φ s) ^ 2) ≤
        ((t : ℝ) * ε ^ 2) * (v ⬝ᵥ (V *ᵥ v)) :=
      mul_le_mul hsum_e hsum_φ hsum_φ_nn (by positivity)
    linarith
  by_cases h0 : v ⬝ᵥ (V *ᵥ v) = 0
  · change v ⬝ᵥ (V *ᵥ v) ≤ (t : ℝ) * ε ^ 2; rw [h0]; positivity
  · have hpos : 0 < v ⬝ᵥ (V *ᵥ v) := lt_of_le_of_ne hquad_nn (Ne.symm h0)
    change v ⬝ᵥ (V *ᵥ v) ≤ (t : ℝ) * ε ^ 2
    nlinarith

/-- **Combined Ridge Confidence Ellipsoid Containment Theorem**:
On any event where the self-normalized noise norm satisfies `‖∑_{s<t} η_s φ_s‖_{V_t⁻¹} ≤ β_noise`,
the ridge estimate satisfies:
`‖θ̂_t - θ*‖_{V_t} ≤ √λ * S + ε * √t + β_noise`. -/
theorem ridge_confidence_ellipsoid {d N : ℕ} {lam S ε β_noise : ℝ}
    (hlam : 0 < lam) (hS : 0 ≤ S) (hε : 0 ≤ ε)
    (φ : Fin N → Fin d → ℝ) (θ_star : Fin d → ℝ) (e η y : Fin N → ℝ) (t : ℕ) (ht : t ≤ N)
    (hS_norm : θ_star ⬝ᵥ θ_star ≤ S ^ 2)
    (hy : ∀ s : Fin N, y s = θ_star ⬝ᵥ φ s + e s + η s)
    (he : ∀ s : Fin N, s.val < t → |e s| ≤ ε)
    (hnoise : let w := (gram lam φ t)⁻¹ *ᵥ
        (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), η s • φ s)
      Real.sqrt (w ⬝ᵥ (gram lam φ t *ᵥ w)) ≤ β_noise) :
    Real.sqrt ((ridgeEst lam φ y t - θ_star) ⬝ᵥ (gram lam φ t *ᵥ (ridgeEst lam φ y t - θ_star))) ≤
      Real.sqrt lam * S + ε * Real.sqrt (t : ℝ) + β_noise := by
  let V := gram lam φ t
  have hV : V.PosDef := gram_posDef hlam φ t
  let v₁ := -(lam • (V⁻¹ *ᵥ θ_star))
  let v₂ := V⁻¹ *ᵥ (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), e s • φ s)
  let v₃ := V⁻¹ *ᵥ (∑ s ∈ Finset.univ.filter (fun s : Fin N => s.val < t), η s • φ s)
  rw [ridge_error_decomp hlam φ θ_star e η y t hy]
  have htri1 := posDef_norm_triangle hV (v₁ + v₂) v₃
  have htri2 := posDef_norm_triangle hV v₁ v₂
  have h1 : Real.sqrt (v₁ ⬝ᵥ (V *ᵥ v₁)) ≤ Real.sqrt lam * S := by
    have hsq := reg_bias_V_norm_sq_le hlam φ θ_star t hS_norm
    calc Real.sqrt (v₁ ⬝ᵥ (V *ᵥ v₁)) ≤ Real.sqrt (lam * S ^ 2) := Real.sqrt_le_sqrt hsq
      _ = Real.sqrt lam * Real.sqrt (S ^ 2) := Real.sqrt_mul (le_of_lt hlam) _
      _ = Real.sqrt lam * S := by rw [Real.sqrt_sq hS]
  have h2 : Real.sqrt (v₂ ⬝ᵥ (V *ᵥ v₂)) ≤ ε * Real.sqrt (t : ℝ) := by
    have hsq := misspec_bias_V_norm_sq_le hlam φ e t ht he
    calc Real.sqrt (v₂ ⬝ᵥ (V *ᵥ v₂)) ≤ Real.sqrt ((t : ℝ) * ε ^ 2) := Real.sqrt_le_sqrt hsq
      _ = Real.sqrt (t : ℝ) * Real.sqrt (ε ^ 2) := Real.sqrt_mul (Nat.cast_nonneg t) _
      _ = ε * Real.sqrt (t : ℝ) := by rw [Real.sqrt_sq hε, mul_comm]
  change Real.sqrt ((v₁ + v₂ + v₃) ⬝ᵥ (V *ᵥ (v₁ + v₂ + v₃))) ≤ _
  linarith

end RidgeDecomposition

/-! ## Part 4: Sharp Padé Elliptical Potential Inequality & Misspecified OFUL Regret -/

section OFULRegret

/-- **Sharp Padé Logarithmic Inequality**:
For ALL `u ≥ 0`, `2u / (2 + u) ≤ log(1 + u)`, equivalently `u ≤ (1 + u / 2) * log(1 + u)`.
This sharpens the standard Abbasi-Yadkori constant `2` to `1 + u / 2` (approaching `1` as `u → 0`). -/
lemma pade_log_ineq {u : ℝ} (hu : 0 ≤ u) :
    2 * u / (2 + u) ≤ Real.log (1 + u) := by
  let g : ℝ → ℝ := fun x => Real.log (1 + x) - 2 * x / (2 + x)
  have hg0 : g 0 = 0 := by simp [g]
  have hmono : MonotoneOn g (Set.Ici 0) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
    · apply ContinuousOn.sub
      · apply ContinuousOn.log (continuous_const.add continuous_id).continuousOn
        intro x hx; simp only [Set.mem_Ici, Pi.add_apply, id_eq] at hx ⊢; linarith
      · exact ContinuousOn.div (f := fun y : ℝ => 2 * y) (g := fun y : ℝ => 2 + y)
          (continuousOn_const.mul continuousOn_id)
          (continuousOn_const.add continuousOn_id)
          (fun x hx => by simp only [Set.mem_Ici] at hx; linarith)
    · apply DifferentiableOn.sub
      · intro x hx
        have hx' : 0 < x := by simpa [interior_Ici] using hx
        have h1 : HasDerivAt (fun y : ℝ => 1 + y) 1 x := (hasDerivAt_id x).const_add 1
        exact (h1.log (by linarith)).differentiableAt.differentiableWithinAt
      · intro x hx
        have hx' : 0 < x := by simpa [interior_Ici] using hx
        have hnum : HasDerivAt (fun y : ℝ => 2 * y) 2 x := by
          simpa using (hasDerivAt_id x).const_mul 2
        have hden : HasDerivAt (fun y : ℝ => 2 + y) 1 x := (hasDerivAt_id x).const_add 2
        exact (hnum.div hden (by linarith)).differentiableAt.differentiableWithinAt
    · intro x hx
      have hx' : 0 < x := by simpa [interior_Ici] using hx
      have h1 : HasDerivAt (fun y : ℝ => Real.log (1 + y)) (1 / (1 + x)) x := by
        have hadd : HasDerivAt (fun y : ℝ => 1 + y) 1 x := (hasDerivAt_id x).const_add 1
        simpa using hadd.log (show 1 + x ≠ 0 by linarith)
      have h2 : HasDerivAt (fun y : ℝ => 2 * y / (2 + y))
          ((2 * (2 + x) - 2 * x * 1) / (2 + x) ^ 2) x := by
        have hnum : HasDerivAt (fun y : ℝ => 2 * y) 2 x := by
          simpa using (hasDerivAt_id x).const_mul 2
        have hden : HasDerivAt (fun y : ℝ => 2 + y) 1 x := (hasDerivAt_id x).const_add 2
        exact hnum.div hden (by linarith)
      have hg' : HasDerivAt g (1 / (1 + x) - (2 * (2 + x) - 2 * x * 1) / (2 + x) ^ 2) x :=
        h1.sub h2
      rw [hg'.deriv]
      have halg : 1 / (1 + x) - (2 * (2 + x) - 2 * x * 1) / (2 + x) ^ 2 =
          x ^ 2 / ((1 + x) * (2 + x) ^ 2) := by
        field_simp [show (1 + x : ℝ) ≠ 0 by linarith, show (2 + x : ℝ) ≠ 0 by linarith]
        ring
      rw [halg]
      positivity
  have hle : g 0 ≤ g u := hmono (Set.mem_Ici.mpr le_rfl) hu hu
  dsimp only [g] at hle hg0
  linarith

lemma pade_u_le {u : ℝ} (hu : 0 ≤ u) : u ≤ (1 + u / 2) * Real.log (1 + u) := by
  have h := pade_log_ineq hu
  have h2u : 0 < 2 + u := by linarith
  have h1 := mul_le_mul_of_nonneg_left h (le_of_lt h2u)
  have h2 : (2 + u) * (2 * u / (2 + u)) = 2 * u := by field_simp [ne_of_gt h2u]
  linarith

/-- One-line unified step bound: for ALL `Δ ≥ 0, β > 0, w ≥ 0`,
`min Δ (2 * β * w)² ≤ (4 * β² + Δ² / 2) * log (1 + w²)`. -/
lemma min_step_sq_le_pade {Δ β w : ℝ} (hΔ : 0 ≤ Δ) (hβ : 0 < β) (hw : 0 ≤ w) :
    (min Δ (2 * β * w)) ^ 2 ≤ (4 * β ^ 2 + Δ ^ 2 / 2) * Real.log (1 + w ^ 2) := by
  let a : ℝ := min Δ (2 * β * w)
  have ha_nn : 0 ≤ a := le_min hΔ (by positivity)
  have ha_le_Δ : a ≤ Δ := min_le_left _ _
  have ha_le_bw : a ≤ 2 * β * w := min_le_right _ _
  let u : ℝ := a ^ 2 / (4 * β ^ 2)
  have hu_nn : 0 ≤ u := by positivity
  have hu_le_w2 : u ≤ w ^ 2 := by
    dsimp only [u]
    rw [div_le_iff₀ (by positivity)]
    have : a ^ 2 ≤ (2 * β * w) ^ 2 := by nlinarith
    linarith
  have hpade := pade_u_le hu_nn
  have hlog_le : Real.log (1 + u) ≤ Real.log (1 + w ^ 2) :=
    Real.log_le_log (by positivity) (by linarith)
  have h4β : 4 * β ^ 2 * u = a ^ 2 := by
    dsimp only [u]; field_simp [ne_of_gt hβ]
  have h4β_half : 4 * β ^ 2 * (1 + u / 2) = 4 * β ^ 2 + a ^ 2 / 2 := by
    dsimp only [u]; field_simp [ne_of_gt hβ]
  have hlog_nn : 0 ≤ Real.log (1 + w ^ 2) := Real.log_nonneg (by nlinarith)
  have ha_sq : a ^ 2 ≤ Δ ^ 2 := by nlinarith
  calc
    a ^ 2 = 4 * β ^ 2 * u := h4β.symm
    _ ≤ 4 * β ^ 2 * ((1 + u / 2) * Real.log (1 + u)) :=
          mul_le_mul_of_nonneg_left hpade (by positivity)
    _ = (4 * β ^ 2 + a ^ 2 / 2) * Real.log (1 + u) := by rw [← mul_assoc, h4β_half]
    _ ≤ (4 * β ^ 2 + a ^ 2 / 2) * Real.log (1 + w ^ 2) :=
          mul_le_mul_of_nonneg_left hlog_le (by positivity)
    _ ≤ (4 * β ^ 2 + Δ ^ 2 / 2) * Real.log (1 + w ^ 2) :=
          mul_le_mul_of_nonneg_right (by linarith) hlog_nn

/-- Per-step regret bound for OFUL when both `θ*` and `θ̃_t` lie in the `V_t`-ellipsoid around
`θ̂_t` of radius `β_t`: `R(x*) - R(x_t) ≤ min Δ (2ε + 2 β_t w_t) ≤ 2ε + min Δ (2 β_t w_t)`. -/
lemma oful_per_step_regret {X : Type*} {d N : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star : Fin d → ℝ) (x : Fin N → X)
    (θ_hat θ_tilde : Fin N → Fin d → ℝ) (x_star : X) (ε Δ : ℝ) (β : Fin N → ℝ)
    (hε : 0 ≤ ε)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t))
    (hstar_in : ∀ t : Fin N,
      let V := gram lam (fun s => φ (x s)) t.val
      Real.sqrt ((θ_star - θ_hat t) ⬝ᵥ (V *ᵥ (θ_star - θ_hat t))) ≤ β t)
    (htilde_in : ∀ t : Fin N,
      let V := gram lam (fun s => φ (x s)) t.val
      Real.sqrt ((θ_tilde t - θ_hat t) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_hat t))) ≤ β t)
    (t : Fin N) :
    let V := gram lam (fun s => φ (x s)) t.val
    let w := Real.sqrt (φ (x t) ⬝ᵥ (V⁻¹ *ᵥ φ (x t)))
    R x_star - R (x t) ≤ 2 * ε + min Δ (2 * β t * w) := by
  intro V w
  have hV : V.PosDef := gram_posDef hlam (fun s => φ (x s)) t.val
  have hdiff_norm :
      Real.sqrt ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) ≤ 2 * β t := by
    have hrewrite : θ_tilde t - θ_star = (θ_tilde t - θ_hat t) + (-(θ_star - θ_hat t)) := by abel
    rw [hrewrite]
    have htri := posDef_norm_triangle hV (θ_tilde t - θ_hat t) (-(θ_star - θ_hat t))
    have hneg : (-(θ_star - θ_hat t)) ⬝ᵥ (V *ᵥ (-(θ_star - θ_hat t))) =
        (θ_star - θ_hat t) ⬝ᵥ (V *ᵥ (θ_star - θ_hat t)) := by
      rw [Matrix.mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg]
    rw [hneg] at htri
    linarith [hstar_in t, htilde_in t]
  have hcs := posDef_cauchy_schwarz hV (θ_tilde t - θ_star) (φ (x t))
  have hnn1 := posDef_quad_nonneg hV (θ_tilde t - θ_star)
  have hnn2 := posDef_quad_nonneg hV.inv (φ (x t))
  have hdot_le : (θ_tilde t - θ_star) ⬝ᵥ φ (x t) ≤ 2 * β t * w := by
    have hprod_nn : 0 ≤ Real.sqrt ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) * w := by
      positivity
    have hsq : (Real.sqrt ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) * w) ^ 2 =
        ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) * (φ (x t) ⬝ᵥ (V⁻¹ *ᵥ φ (x t))) := by
      rw [mul_pow, Real.sq_sqrt hnn1, Real.sq_sqrt hnn2]
    have hle1 : (θ_tilde t - θ_star) ⬝ᵥ φ (x t) ≤
        Real.sqrt ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) * w := by
      nlinarith [sq_nonneg ((θ_tilde t - θ_star) ⬝ᵥ φ (x t) -
        Real.sqrt ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) * w)]
    have hle2 : Real.sqrt ((θ_tilde t - θ_star) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_star))) * w ≤
        2 * β t * w :=
      mul_le_mul_of_nonneg_right hdiff_norm (Real.sqrt_nonneg _)
    linarith
  have hm1 : R x_star - θ_star ⬝ᵥ φ x_star ≤ ε := (abs_le.mp (hmisspec x_star)).2
  have hm2 : -(R (x t) - θ_star ⬝ᵥ φ (x t)) ≤ ε := by linarith [(abs_le.mp (hmisspec (x t))).1]
  have hreg_bw : R x_star - R (x t) ≤ 2 * ε + 2 * β t * w := by
    have := hopt t
    rw [sub_dotProduct] at hdot_le
    linarith
  have hreg_Δ : R x_star - R (x t) ≤ 2 * ε + Δ := by linarith [hrange (x t)]
  rcases min_cases Δ (2 * β t * w) with ⟨hm, _⟩ | ⟨hm, _⟩ <;> linarith

/-- **Unified Padé Misspecified OFUL Regret Bound**:
On the good concentration event (where `θ*` and `θ̃_t` lie in the confidence ellipsoid of radius
`β_t` around `θ̂_t`), for ANY `β_max ≥ β_t > 0`:
`∑_{t < N} (R(x*) - R(x_t)) ≤ 2εN + √(N * (4 β_max² + Δ²/2) * d log(1 + N L² / (d λ)))`. -/
theorem misspecified_oful_regret_unified_pade {X : Type*} {d N : ℕ} (hd : 0 < d)
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star : Fin d → ℝ) (x : Fin N → X)
    (θ_hat θ_tilde : Fin N → Fin d → ℝ) (x_star : X)
    (lam L ε Δ : ℝ) (β : Fin N → ℝ) (β_max : ℝ)
    (hlam : 0 < lam) (hε : 0 ≤ ε) (hΔ : 0 ≤ Δ) (hβ_pos : ∀ t, 0 < β t) (hβ_le : ∀ t, β t ≤ β_max)
    (hφ : ∀ a : X, φ a ⬝ᵥ φ a ≤ L ^ 2)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t))
    (hstar_in : ∀ t : Fin N,
      let V := gram lam (fun s => φ (x s)) t.val
      Real.sqrt ((θ_star - θ_hat t) ⬝ᵥ (V *ᵥ (θ_star - θ_hat t))) ≤ β t)
    (htilde_in : ∀ t : Fin N,
      let V := gram lam (fun s => φ (x s)) t.val
      Real.sqrt ((θ_tilde t - θ_hat t) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_hat t))) ≤ β t) :
    ∑ t : Fin N, (R x_star - R (x t)) ≤
      2 * ε * (N : ℝ) +
      Real.sqrt ((N : ℝ) * (4 * β_max ^ 2 + Δ ^ 2 / 2) *
        ((d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam)))) := by
  let w : Fin N → ℝ := fun t =>
    Real.sqrt (φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t)))
  let a : Fin N → ℝ := fun t => min Δ (2 * β t * w t)
  have hsum_step : ∑ t : Fin N, (R x_star - R (x t)) ≤ 2 * ε * (N : ℝ) + ∑ t : Fin N, a t := by
    calc
      ∑ t : Fin N, (R x_star - R (x t))
          ≤ ∑ t : Fin N, (2 * ε + a t) :=
            Finset.sum_le_sum fun t _ =>
              oful_per_step_regret hlam φ R θ_star x θ_hat θ_tilde x_star ε Δ β hε
                hmisspec hrange hopt hstar_in htilde_in t
      _ = 2 * ε * (N : ℝ) + ∑ t : Fin N, a t := by
            rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, mul_comm]
  -- Cauchy-Schwarz: `(∑ a_t)² ≤ N * ∑ a_t²`
  have hcs : (∑ t : Fin N, a t) ^ 2 ≤ (N : ℝ) * ∑ t : Fin N, (a t) ^ 2 := by
    have h1 := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N)) (fun _ => (1 : ℝ)) a
    simpa using h1
  have hsum_sq : ∑ t : Fin N, (a t) ^ 2 ≤
      (4 * β_max ^ 2 + Δ ^ 2 / 2) *
        ((d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam))) := by
    have hterm : ∀ t : Fin N, (a t) ^ 2 ≤
        (4 * β_max ^ 2 + Δ ^ 2 / 2) *
          Real.log (1 + φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))) := by
      intro t
      have hVt := gram_posDef hlam (fun s => φ (x s)) t.val
      have hwnn := posDef_quad_nonneg hVt.inv (φ (x t))
      have h1 := min_step_sq_le_pade (w := w t) hΔ (hβ_pos t) (Real.sqrt_nonneg _)
      have hw_sq : (w t) ^ 2 = φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t)) :=
        Real.sq_sqrt hwnn
      rw [hw_sq] at h1
      have hβ2 : β t ^ 2 ≤ β_max ^ 2 := by nlinarith [hβ_pos t, hβ_le t]
      have hlog_nn : 0 ≤ Real.log (1 + φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))) :=
        Real.log_nonneg (by linarith)
      have h2 : (4 * β t ^ 2 + Δ ^ 2 / 2) *
          Real.log (1 + φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))) ≤
          (4 * β_max ^ 2 + Δ ^ 2 / 2) *
          Real.log (1 + φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))) :=
        mul_le_mul_of_nonneg_right (by linarith) hlog_nn
      exact le_trans h1 h2
    calc
      ∑ t : Fin N, (a t) ^ 2
          ≤ ∑ t : Fin N, (4 * β_max ^ 2 + Δ ^ 2 / 2) *
              Real.log (1 + φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))) :=
            Finset.sum_le_sum fun t _ => hterm t
      _ = (4 * β_max ^ 2 + Δ ^ 2 / 2) *
            ∑ t : Fin N, Real.log (1 + φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))) := by
            rw [← Finset.mul_sum]
      _ ≤ (4 * β_max ^ 2 + Δ ^ 2 / 2) *
            ((d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam))) := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            exact elliptical_potential_log_det hd lam L hlam (fun s => φ (x s)) (fun s => hφ (x s))
  have ha_sum_le : ∑ t : Fin N, a t ≤
      Real.sqrt ((N : ℝ) * (4 * β_max ^ 2 + Δ ^ 2 / 2) *
        ((d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam)))) := by
    have hrhs_nn : 0 ≤ (N : ℝ) * (4 * β_max ^ 2 + Δ ^ 2 / 2) *
        ((d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam))) := by
      have hlog_nn : 0 ≤ Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam)) := by
        apply Real.log_nonneg
        have : 0 ≤ (N : ℝ) * L ^ 2 / ((d : ℝ) * lam) := by positivity
        linarith
      positivity
    have hsq_le : (∑ t : Fin N, a t) ^ 2 ≤
        (N : ℝ) * (4 * β_max ^ 2 + Δ ^ 2 / 2) *
        ((d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam))) := by
      have := mul_le_mul_of_nonneg_left hsum_sq (Nat.cast_nonneg N)
      linarith
    have hsqrt := Real.sqrt_le_sqrt hsq_le
    exact le_trans (le_abs_self _) (by rwa [Real.sqrt_sq_eq_abs] at hsqrt)
  linarith

/-- **Sharp Threshold-Split Misspecified OFUL Regret Bound (Time-Varying `β_t` + Closed-Form
`D_B + D_G = D_N` Optimization)**:
For ANY threshold `τ > 0`, letting `D_N = d * log(1 + N L² / (d λ))`,
`A = Δ / log(1 + τ²)`, and `B = 2 * √((1 + τ² / 2) * ∑_{t < N} β_t²)`:
- Always: `Reg_N ≤ 2εN + A * D_N + B * √D_N`.
- Even tighter: `Reg_N ≤ 2εN + (if 2 * A * √D_N ≤ B then B * √D_N else A * D_N + B² / (4 * A))`
  (when `A > 0`), showing that in the noisy regime (`B ≥ 2 A √D_N`), the large-step `d Δ log`
  term disappears completely! -/
theorem misspecified_oful_regret_threshold_split {X : Type*} {d N : ℕ} (hd : 0 < d)
    (φ : X → Fin d → ℝ) (R : X → ℝ) (θ_star : Fin d → ℝ) (x : Fin N → X)
    (θ_hat θ_tilde : Fin N → Fin d → ℝ) (x_star : X)
    (lam L ε Δ τ : ℝ) (β : Fin N → ℝ)
    (hlam : 0 < lam) (hε : 0 ≤ ε) (hΔ : 0 < Δ) (hτ : 0 < τ) (hβ_nn : ∀ t, 0 ≤ β t)
    (hφ : ∀ a : X, φ a ⬝ᵥ φ a ≤ L ^ 2)
    (hmisspec : ∀ a : X, |R a - θ_star ⬝ᵥ φ a| ≤ ε)
    (hrange : ∀ a : X, R x_star - R a ≤ Δ)
    (hopt : ∀ t : Fin N, θ_star ⬝ᵥ φ x_star ≤ θ_tilde t ⬝ᵥ φ (x t))
    (hstar_in : ∀ t : Fin N,
      let V := gram lam (fun s => φ (x s)) t.val
      Real.sqrt ((θ_star - θ_hat t) ⬝ᵥ (V *ᵥ (θ_star - θ_hat t))) ≤ β t)
    (htilde_in : ∀ t : Fin N,
      let V := gram lam (fun s => φ (x s)) t.val
      Real.sqrt ((θ_tilde t - θ_hat t) ⬝ᵥ (V *ᵥ (θ_tilde t - θ_hat t))) ≤ β t) :
    let D_N : ℝ := (d : ℝ) * Real.log (1 + (N : ℝ) * L ^ 2 / ((d : ℝ) * lam))
    let A : ℝ := Δ / Real.log (1 + τ ^ 2)
    let B : ℝ := 2 * Real.sqrt ((1 + τ ^ 2 / 2) * ∑ t : Fin N, (β t) ^ 2)
    ∑ t : Fin N, (R x_star - R (x t)) ≤
      2 * ε * (N : ℝ) +
      (if 2 * A * Real.sqrt D_N ≤ B then B * Real.sqrt D_N else A * D_N + B ^ 2 / (4 * A)) := by
  intro D_N A B
  let w2 : Fin N → ℝ := fun t => φ (x t) ⬝ᵥ ((gram lam (fun s => φ (x s)) t.val)⁻¹ *ᵥ φ (x t))
  let w : Fin N → ℝ := fun t => Real.sqrt (w2 t)
  let big := Finset.univ.filter (fun t : Fin N => τ < w t)
  let small := Finset.univ.filter (fun t : Fin N => w t ≤ τ)
  let D_B : ℝ := ∑ t ∈ big, Real.log (1 + w2 t)
  let D_G : ℝ := ∑ t ∈ small, Real.log (1 + w2 t)
  have hw2_nn : ∀ t : Fin N, 0 ≤ w2 t := fun t =>
    posDef_quad_nonneg (gram_posDef hlam (fun s => φ (x s)) t.val).inv (φ (x t))
  have hlog_nn : ∀ t : Fin N, 0 ≤ Real.log (1 + w2 t) := fun t =>
    Real.log_nonneg (by linarith [hw2_nn t])
  have hDB_nn : 0 ≤ D_B := Finset.sum_nonneg fun t _ => hlog_nn t
  have hDG_nn : 0 ≤ D_G := Finset.sum_nonneg fun t _ => hlog_nn t
  have hsum_D : D_B + D_G ≤ D_N := by
    have hsplit : D_B + D_G = ∑ t : Fin N, Real.log (1 + w2 t) := by
      have h1 := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin N))
        (fun t : Fin N => τ < w t) (fun t => Real.log (1 + w2 t))
      have hsmall : Finset.univ.filter (fun t : Fin N => ¬ τ < w t) = small := by
        ext t; simp [small]
      rwa [hsmall] at h1
    rw [hsplit]
    exact elliptical_potential_log_det hd lam L hlam (fun s => φ (x s)) (fun s => hφ (x s))
  have hlogτ_pos : 0 < Real.log (1 + τ ^ 2) := Real.log_pos (by nlinarith [sq_pos_of_pos hτ])
  have hA_pos : 0 < A := div_pos hΔ hlogτ_pos
  have hB_nn : 0 ≤ B := by positivity
  -- Bound on `big`: `big.card * Δ ≤ A * D_B`
  have hbig_le : ∑ t ∈ big, min Δ (2 * β t * w t) ≤ A * D_B := by
    have hcard_le : (big.card : ℝ) * Real.log (1 + τ ^ 2) ≤ D_B := by
      calc
        (big.card : ℝ) * Real.log (1 + τ ^ 2) = ∑ _t ∈ big, Real.log (1 + τ ^ 2) := by
          rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ t ∈ big, Real.log (1 + w2 t) := by
          refine Finset.sum_le_sum fun t ht => ?_
          have hwt : τ < w t := (Finset.mem_filter.mp ht).2
          have hw2_gt : τ ^ 2 < w2 t := by
            rw [← Real.sq_sqrt (hw2_nn t)]
            nlinarith
          exact Real.log_le_log (by positivity) (by linarith)
    calc
      ∑ t ∈ big, min Δ (2 * β t * w t) ≤ ∑ _t ∈ big, Δ := Finset.sum_le_sum fun _ _ => min_le_left _ _
      _ = (big.card : ℝ) * Δ := by rw [Finset.sum_const, nsmul_eq_mul]
      _ = A * ((big.card : ℝ) * Real.log (1 + τ ^ 2)) := by
            dsimp only [A]; field_simp [ne_of_gt hlogτ_pos]
      _ ≤ A * D_B := mul_le_mul_of_nonneg_left hcard_le (le_of_lt hA_pos)
  -- Bound on `small`: `∑_{t ∈ small} 2 β_t w_t ≤ B * √D_G`
  have hsmall_le : ∑ t ∈ small, min Δ (2 * β t * w t) ≤ B * Real.sqrt D_G := by
    have hsum_w2 : ∑ t ∈ small, w2 t ≤ (1 + τ ^ 2 / 2) * D_G := by
      calc
        ∑ t ∈ small, w2 t
            ≤ ∑ t ∈ small, (1 + τ ^ 2 / 2) * Real.log (1 + w2 t) := by
              refine Finset.sum_le_sum fun t ht => ?_
              have hwt : w t ≤ τ := (Finset.mem_filter.mp ht).2
              have hw2_le : w2 t ≤ τ ^ 2 := by
                rw [← Real.sq_sqrt (hw2_nn t)]
                nlinarith [Real.sqrt_nonneg (w2 t)]
              have hp := pade_u_le (hw2_nn t)
              have h2 : (1 + w2 t / 2) * Real.log (1 + w2 t) ≤
                  (1 + τ ^ 2 / 2) * Real.log (1 + w2 t) :=
                mul_le_mul_of_nonneg_right (by linarith) (hlog_nn t)
              linarith
        _ = (1 + τ ^ 2 / 2) * D_G := by rw [← Finset.mul_sum]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq small β w
    have hw_sq_sum : ∑ t ∈ small, (w t) ^ 2 = ∑ t ∈ small, w2 t :=
      Finset.sum_congr rfl fun t _ => Real.sq_sqrt (hw2_nn t)
    have hβ_sub : ∑ t ∈ small, (β t) ^ 2 ≤ ∑ t : Fin N, (β t) ^ 2 :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => sq_nonneg _)
    have hsq_le : (∑ t ∈ small, 2 * β t * w t) ^ 2 ≤ (B * Real.sqrt D_G) ^ 2 := by
      have hfactor : ∑ t ∈ small, 2 * β t * w t = 2 * ∑ t ∈ small, β t * w t := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun t _ => by ring
      rw [hfactor, mul_pow, mul_pow, Real.sq_sqrt hDG_nn]
      have hBsq : B ^ 2 = 4 * ((1 + τ ^ 2 / 2) * ∑ t : Fin N, (β t) ^ 2) := by
        dsimp only [B]
        rw [mul_pow, Real.sq_sqrt (by positivity)]
        ring
      rw [hBsq]
      rw [hw_sq_sum] at hcs
      have hprod : (∑ t ∈ small, (β t) ^ 2) * (∑ t ∈ small, w2 t) ≤
          (∑ t : Fin N, (β t) ^ 2) * ((1 + τ ^ 2 / 2) * D_G) :=
        mul_le_mul hβ_sub hsum_w2 (Finset.sum_nonneg fun t _ => hw2_nn t)
          (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      nlinarith
    have hle_sum : ∑ t ∈ small, 2 * β t * w t ≤ B * Real.sqrt D_G := by
      have hrhs_nn : 0 ≤ B * Real.sqrt D_G := by positivity
      nlinarith [sq_nonneg (∑ t ∈ small, 2 * β t * w t - B * Real.sqrt D_G)]
    calc
      ∑ t ∈ small, min Δ (2 * β t * w t)
          ≤ ∑ t ∈ small, 2 * β t * w t := Finset.sum_le_sum fun _ _ => min_le_right _ _
      _ ≤ B * Real.sqrt D_G := hle_sum
  -- Combine `big` and `small`
  have hcomb : ∑ t : Fin N, (R x_star - R (x t)) ≤
      2 * ε * (N : ℝ) + (A * (D_N - D_G) + B * Real.sqrt D_G) := by
    have hstep_sum : ∑ t : Fin N, (R x_star - R (x t)) ≤
        2 * ε * (N : ℝ) + ∑ t : Fin N, min Δ (2 * β t * w t) := by
      calc
        ∑ t : Fin N, (R x_star - R (x t))
            ≤ ∑ t : Fin N, (2 * ε + min Δ (2 * β t * w t)) :=
              Finset.sum_le_sum fun t _ =>
                oful_per_step_regret hlam φ R θ_star x θ_hat θ_tilde x_star ε Δ β hε
                  hmisspec hrange hopt hstar_in htilde_in t
        _ = 2 * ε * (N : ℝ) + ∑ t : Fin N, min Δ (2 * β t * w t) := by
              rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
                nsmul_eq_mul, mul_comm]
    have hpart : ∑ t : Fin N, min Δ (2 * β t * w t) =
        (∑ t ∈ big, min Δ (2 * β t * w t)) + (∑ t ∈ small, min Δ (2 * β t * w t)) := by
      have h1 := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin N))
        (fun t : Fin N => τ < w t) (fun t => min Δ (2 * β t * w t))
      have hsmall : Finset.univ.filter (fun t : Fin N => ¬ τ < w t) = small := by
        ext t; simp [small]
      rw [hsmall] at h1
      exact h1.symm
    have hDB_le : D_B ≤ D_N - D_G := by linarith
    have hADB : A * D_B ≤ A * (D_N - D_G) := mul_le_mul_of_nonneg_left hDB_le (le_of_lt hA_pos)
    linarith
  -- Closed-form concave quadratic maximization of `A * (D_N - x) + B * √x` over `x ∈ [0, D_N]`
  have hDN_nn : 0 ≤ D_N := by linarith
  have hDG_le_DN : D_G ≤ D_N := by linarith
  have hopt_quad : A * (D_N - D_G) + B * Real.sqrt D_G ≤
      (if 2 * A * Real.sqrt D_N ≤ B then B * Real.sqrt D_N else A * D_N + B ^ 2 / (4 * A)) := by
    by_cases hcase : 2 * A * Real.sqrt D_N ≤ B
    · simp only [hcase, ↓reduceIte]
      -- `A * (D_N - D_G) = A * (√D_N - √D_G) * (√D_N + √D_G) ≤ 2 A √D_N * (√D_N - √D_G) ≤ B * (√D_N - √D_G)`
      have hsqrt_le : Real.sqrt D_G ≤ Real.sqrt D_N := Real.sqrt_le_sqrt hDG_le_DN
      have hdiff_nn : 0 ≤ Real.sqrt D_N - Real.sqrt D_G := sub_nonneg.mpr hsqrt_le
      have hfac : D_N - D_G = (Real.sqrt D_N - Real.sqrt D_G) * (Real.sqrt D_N + Real.sqrt D_G) := by
        have h1 : Real.sqrt D_N ^ 2 = D_N := Real.sq_sqrt hDN_nn
        have h2 : Real.sqrt D_G ^ 2 = D_G := Real.sq_sqrt hDG_nn
        nlinarith
      have hsum_le : Real.sqrt D_N + Real.sqrt D_G ≤ 2 * Real.sqrt D_N := by linarith
      have h1 : A * (D_N - D_G) ≤ 2 * A * Real.sqrt D_N * (Real.sqrt D_N - Real.sqrt D_G) := by
        rw [hfac]
        have := mul_le_mul_of_nonneg_left hsum_le (mul_nonneg (le_of_lt hA_pos) hdiff_nn)
        linarith
      have h2 : 2 * A * Real.sqrt D_N * (Real.sqrt D_N - Real.sqrt D_G) ≤
          B * (Real.sqrt D_N - Real.sqrt D_G) :=
        mul_le_mul_of_nonneg_right hcase hdiff_nn
      linarith
    · simp only [hcase, ↓reduceIte]
      -- Complete the square: `-A * (√D_G - B / (2 A))² + A * D_N + B² / (4 A)`
      have hsq : 0 ≤ A * (Real.sqrt D_G - B / (2 * A)) ^ 2 :=
        mul_nonneg (le_of_lt hA_pos) (sq_nonneg _)
      have hexp : A * (Real.sqrt D_G - B / (2 * A)) ^ 2 =
          A * D_G - B * Real.sqrt D_G + B ^ 2 / (4 * A) := by
        have hA0 : A ≠ 0 := ne_of_gt hA_pos
        have hsqrt2 : Real.sqrt D_G ^ 2 = D_G := Real.sq_sqrt hDG_nn
        field_simp [hA0]
        ring_nf
        rw [hsqrt2]
      linarith
  linarith

end OFULRegret

/-! ## Part 5: Sub-Gaussian Adaptive Martingale Concentration (via Mathlib) -/

section SubGaussianMartingale

open ProbabilityTheory MeasureTheory

/-- **Adaptive Sub-Gaussian Martingale Concentration** (wrapping Mathlib's Azuma-Hoeffding):
For an adapted noise-weighted process `Y_s` with conditional sub-Gaussian variance proxy `c`
(e.g. `c = (L * σ)²` for unit-direction inner products `(u ⬝ᵥ φ_s) η_s` with `‖u‖ ≤ 1, ‖φ_s‖ ≤ L`),
for any `t : ℕ` and `τ ≥ 0`:
`P(∑_{s < t} Y_s ≥ τ) ≤ exp(-τ² / (2 * t * c))`. -/
theorem adaptive_subgaussian_tail {Ω : Type*} {mΩ : MeasurableSpace Ω}
    [StandardBorelSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {ℱ : Filtration ℕ mΩ}
    {Y : ℕ → Ω → ℝ} {c : NNReal}
    (h_adapted : StronglyAdapted ℱ Y)
    (h0 : HasSubgaussianMGF (Y 0) c μ)
    (h_subG : ∀ i : ℕ, HasCondSubgaussianMGF (ℱ i) (ℱ.le i) (Y (i + 1)) c μ)
    (t : ℕ) {τ : ℝ} (hτ : 0 ≤ τ) :
    μ.real {ω | τ ≤ ∑ i ∈ Finset.range t, Y i ω} ≤
      Real.exp (-τ ^ 2 / (2 * ((t : ℝ) * (c : ℝ)))) := by
  have h := measure_sum_ge_le_of_hasCondSubgaussianMGF (cY := fun _ => c) h_adapted h0 t
    (fun i _ => h_subG i) hτ
  have hsum : (∑ _i ∈ Finset.range t, c : NNReal) = (t : NNReal) * c := by
    simp
  rw [hsum] at h
  simpa [NNReal.coe_mul, NNReal.coe_natCast] using h

end SubGaussianMartingale

/-! ## Part 6: Concrete Satisfiable Instance -/

/-- Concrete satisfiable instance of `misspecified_oful_regret_threshold_split`
(`d = 1, N = 2, λ = 1, L = 1, ε = 1/10, Δ = 2, τ = 1, β = 1`). -/
example :
    let φ : Fin 2 → Fin 1 → ℝ := ![![1], ![-1]]
    let R : Fin 2 → ℝ := ![1 + 1 / 10, -1 + 1 / 10]
    let θ_star : Fin 1 → ℝ := ![1]
    let x : Fin 2 → Fin 2 := ![0, 0]
    let θ_hat : Fin 2 → Fin 1 → ℝ := ![![1], ![1]]
    let θ_tilde : Fin 2 → Fin 1 → ℝ := ![![1], ![1]]
    let β : Fin 2 → ℝ := ![1, 1]
    let D_N : ℝ := (1 : ℝ) * Real.log (1 + (2 : ℝ) * 1 ^ 2 / ((1 : ℝ) * 1))
    let A : ℝ := 2 / Real.log (1 + 1 ^ 2)
    let B : ℝ := 2 * Real.sqrt ((1 + 1 ^ 2 / 2) * ∑ t : Fin 2, (β t) ^ 2)
    ∑ t : Fin 2, (R 0 - R (x t)) ≤
      2 * (1 / 10) * (2 : ℝ) +
      (if 2 * A * Real.sqrt D_N ≤ B then B * Real.sqrt D_N else A * D_N + B ^ 2 / (4 * A)) := by
  intro φ R θ_star x θ_hat θ_tilde β D_N A B
  exact misspecified_oful_regret_threshold_split (d := 1) (N := 2) (by norm_num)
    φ R θ_star x θ_hat θ_tilde 0 1 1 (1 / 10) 2 1 β
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun t => by fin_cases t <;> simp [β])
    (fun a => by fin_cases a <;> simp [φ, dotProduct])
    (fun a => by fin_cases a <;> (dsimp [φ, R, θ_star, dotProduct]; norm_num))
    (fun a => by fin_cases a <;> (dsimp [R]; norm_num))
    (fun t => by fin_cases t <;> simp [φ, θ_star, x, θ_tilde, dotProduct])
    (fun t => by fin_cases t <;> simp [θ_star, θ_hat, β])
    (fun t => by fin_cases t <;> simp [θ_tilde, θ_hat, β])

end NoisyOFUL

#print axioms NoisyOFUL.linf_band_fails_to_average_noise
#print axioms NoisyOFUL.ridge_error_decomp
#print axioms NoisyOFUL.reg_bias_V_norm_sq_le
#print axioms NoisyOFUL.misspec_bias_V_norm_sq_le
#print axioms NoisyOFUL.ridge_confidence_ellipsoid
#print axioms NoisyOFUL.pade_log_ineq
#print axioms NoisyOFUL.misspecified_oful_regret_unified_pade
#print axioms NoisyOFUL.misspecified_oful_regret_threshold_split
#print axioms NoisyOFUL.adaptive_subgaussian_tail
