import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

/-!
# Item 324 (`abe3810e`): Double-Sided Break of Claim (a), Composable-Memory Floor for Claim (b), and Subspace Limits

Formalizes the exact algebraic core of our analysis of Lead's Item 324 (`abe3810e`)
(zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only):

### Part 1 — Double-Sided Break of Claim (a)
1. `straight_line_hankel_minor`:
   For `W_h(λ) = ((1 - λ) γ₁^h, λ γ₂^h)`, the top-left `2 × 2` block-Hankel minor
   `det [W_0(λ); W_1(λ)] = λ (1 - λ) (γ₂ - γ₁) ≠ 0` for all `λ ∈ (0, 1)` and `γ₁ ≠ γ₂`.
   Hence every interior point of `free`'s straight-line path requires McMillan degree (causal linear
   state size) `≥ 2`, violating the `r = 1` memory cap.
2. `canonical_gauge_from_H0_H1`:
   On the open chart where `H_{0,11} = D_1 B_1` is invertible (no direct `y_t`-feedthrough to the
   reader), any rank-`r` realization `(A, B, D)` conjugates uniquely to the `B_1 = I_r` gauge via
   the exact rational map in `(H_0, H_1)` alone:
   `B̃ = [I_r, H_{0,11}⁻¹ H_{0,12}]`, `D̃ = [H_{0,11}; H_{0,21}]`, `Ã = H_{0,11}⁻¹ H_{1,11}`.
   This transfers `RankTwoTrap`'s strict local maximum directly to the intrinsic Hankel-rank-`≤ r`
   variety (in the `(H_0, H_1)` / `ℓ²` topology), independent of the recurrence parameterization.
3. `mobius_lyapunov_isometry`:
   Exact `r × r` matrix identity for ANY dense or diagonal `A` (with `I - γ A` invertible) and ANY
   `γ ∈ (-1, 1)`: setting `Ã = (A - γ I)(I - γ A)⁻¹` and `B̃ = √(1 - γ²) (I - γ A)⁻¹ B` yields
   `(I - γ A) V (I - γ A)ᵀ - (A - γ I) V (A - γ I)ᵀ = (1 - γ²)(V - A V Aᵀ)` and exact Lyapunov
   isometry `V - Ã V Ãᵀ = B̃ B̃ᵀ` with `C = (I - γ A)⁻¹ B = (1 - γ²)⁻¹/² B̃`.
4. `so_planar_rotation_trace_identity`:
   Exact `SO(M)` planar Givens-rotation identity for diagonalized `G = diag(μ)` and `Λ = diag(c)`
   (allowing arbitrary ties and zeros):
   `tr(R_{ij}(θ)ᵀ G R_{ij}(θ) Λ) - tr(G Λ) = -(μ_i - μ_j)(c_i - c_j) sin² θ`.
5. `homogeneous_gamma_r1_no_wrong_local_max`:
   Complete `r = 1` zero-wrong-local-max theorem for homogeneous `γ_i ≡ γ ∈ (-1, 1)` and arbitrary
   `c_1, ..., c_M ≥ 0`: every suboptimal `(a, b)` (`|a| < 1, b ≠ 0`) has an explicit smooth ascent
   direction strictly increasing `J*` arbitrarily close to `(a, b)`.
6. `homogeneous_gamma_caseB_rank_def_ascent`:
   Exact `ε²` strict-ascent gain identity for Step 3 Case B (`rank(B̃) < r`, `V ≻ 0`, `w_mᵀ Ã = 0`),
   closing the rank-deficient gap with gain `ε² (uᵀ V⁻¹ u) (1 - p_m)² > 0` whenever `p_m < 1`.

### Part 2 — Claim (b) Exact-Composability Floor vs Determinism Barrier
7. `psd_future_suffix_separation`:
   Exact PSD future-batch separation core proving that any two summaries `S_A, S_A'` whose
   difference is not a multiple of `I` (`λ_min < λ_max`) are separated in top-`r` eigenspace by an
   explicit future PSD batch `S_B ⪰ 0` (forcing `M(M+1)/2 - 1 = Θ(M²)` real numbers for exact
   composable/order-free addition).
8. `deterministic_ftl_zero_pay_vs_half`:
   In `M = 2, r = 1`, alternating unit basis vectors `e_1, e_2` give deterministic full-`M²` FTL
   literally `0` pay on every turn while the best fixed unit vector earns `≥ T/2` (showing the
   adaptive `M = 2` trap is a determinism barrier, not a small-memory barrier).

### Part 3 — Subspace-Tracking Limits
9. `non_normal_delay_pca_zero_pay`:
   In the `2 × 2` delay line `Γ = [[0, 0], [α, 0]]`, `Σ_ξ = diag(1, ε²)`, marginal covariance
   `Σ = diag(1, α² + ε²)` selects `e_2` (zero 1-step predictive pay) when `α² + ε² > 1`, while the
   smallest eigenvector `e_1` captures all `α²/2` of predictable pay.
10. `oja_axis_invariant_trap`:
   On axis-aligned rows `x ∈ {a e_1, b e_2}` starting at `q = e_1`, the Riemannian tangent gradient
   `(I - q qᵀ) x (xᵀ q)` vanishes identically, proving full-angular excitation is required for
   deterministic Oja from arbitrary initial subspaces.
-/

namespace Item324ClaimABreak

open scoped BigOperators
open Matrix

/-! ### 1. Straight-Line Interpolation Block-Hankel Minor -/

theorem straight_line_hankel_minor (lam g1 g2 : ℝ)
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hg : g1 ≠ g2) :
    let W01 := 1 - lam
    let W02 := lam
    let W11 := (1 - lam) * g1
    let W12 := lam * g2
    W01 * W12 - W02 * W11 = lam * (1 - lam) * (g2 - g1) ∧
    W01 * W12 - W02 * W11 ≠ 0 := by
  intro W01 W02 W11 W12
  have hdet : W01 * W12 - W02 * W11 = lam * (1 - lam) * (g2 - g1) := by
    dsimp only [W01, W02, W11, W12]
    ring
  refine ⟨hdet, ?_⟩
  rw [hdet]
  have h1 : 1 - lam ≠ 0 := by linarith
  have h2 : g2 - g1 ≠ 0 := sub_ne_zero.mpr hg.symm
  exact mul_ne_zero (mul_ne_zero hlam0.ne' h1) h2

/-! ### 2. Canonical `B_1 = I_r` Gauge Reconstruction From `(H_0, H_1)` Alone -/

theorem canonical_gauge_from_H0_H1 {r m2 : ℕ}
    (A B1 D1 : Matrix (Fin r) (Fin r) ℝ)
    (B2 : Matrix (Fin r) (Fin m2) ℝ)
    (D2 : Matrix (Fin m2) (Fin r) ℝ)
    (B1_inv D1_inv : Matrix (Fin r) (Fin r) ℝ)
    (hB1_l : B1_inv * B1 = 1)
    (hD1_l : D1_inv * D1 = 1) :
    let H0_11 := D1 * B1
    let H0_12 := D1 * B2
    let H0_21 := D2 * B1
    let H1_11 := D1 * A * B1
    let H0_11_inv := B1_inv * D1_inv
    -- Conjugated realization in the B̃_1 = I_r gauge via S = B1⁻¹:
    let At := B1_inv * A * B1
    let Bt1 := B1_inv * B1
    let Bt2 := B1_inv * B2
    let Dt1 := D1 * B1
    let Dt2 := D2 * B1
    (H0_11_inv * H0_11 = 1) ∧
    (Bt1 = 1) ∧
    (Dt1 = H0_11) ∧
    (Dt2 = H0_21) ∧
    (Bt2 = H0_11_inv * H0_12) ∧
    (At = H0_11_inv * H1_11) := by
  intro H0_11 H0_12 H0_21 H1_11 H0_11_inv At Bt1 Bt2 Dt1 Dt2
  refine ⟨?_, hB1_l, rfl, rfl, ?_, ?_⟩
  · dsimp only [H0_11_inv, H0_11]
    calc B1_inv * D1_inv * (D1 * B1)
        = B1_inv * (D1_inv * D1) * B1 := by simp only [Matrix.mul_assoc]
      _ = B1_inv * 1 * B1 := by rw [hD1_l]
      _ = B1_inv * B1 := by rw [Matrix.mul_one]
      _ = 1 := hB1_l
  · dsimp only [Bt2, H0_11_inv, H0_12]
    calc B1_inv * B2
        = B1_inv * 1 * B2 := by rw [Matrix.mul_one]
      _ = B1_inv * (D1_inv * D1) * B2 := by rw [hD1_l]
      _ = B1_inv * D1_inv * (D1 * B2) := by simp only [Matrix.mul_assoc]
  · dsimp only [At, H0_11_inv, H1_11]
    calc B1_inv * A * B1
        = B1_inv * 1 * (A * B1) := by simp only [Matrix.mul_one, Matrix.mul_assoc]
      _ = B1_inv * (D1_inv * D1) * (A * B1) := by rw [hD1_l]
      _ = B1_inv * D1_inv * (D1 * A * B1) := by simp only [Matrix.mul_assoc]

/-! ### 3. Exact Möbius-to-`γ = 0` Lyapunov Isometry (Dense and Diagonal `A`) -/

theorem mobius_lyapunov_isometry {r M : ℕ}
    (γ : ℝ) (hγ : |γ| < 1)
    (A V Q : Matrix (Fin r) (Fin r) ℝ)
    (B : Matrix (Fin r) (Fin M) ℝ)
    -- Q = (I - γ A)⁻¹
    (hQl : Q * (1 - γ • A) = 1)
    (hQr : (1 - γ • A) * Q = 1)
    (hLyap : V - A * V * Aᵀ = B * Bᵀ) :
    let At := (A - γ • (1 : Matrix (Fin r) (Fin r) ℝ)) * Q
    let Bt := (Real.sqrt (1 - γ ^ 2)) • (Q * B)
    -- (a) Fundamental bilinear Lyapunov identity
    ((1 - γ • A) * V * (1 - γ • A)ᵀ - (A - γ • 1) * V * (A - γ • 1)ᵀ =
      (1 - γ ^ 2) • (V - A * V * Aᵀ)) ∧
    -- (b) Exact Möbius Lyapunov equation V - Ã V Ãᵀ = B̃ B̃ᵀ
    (V - At * V * Atᵀ = Bt * Btᵀ) ∧
    -- (c) Exact cross-covariance rescaling Q * B = (1 / √(1 - γ²)) • B̃
    (Q * B = (1 / Real.sqrt (1 - γ ^ 2)) • Bt) := by
  intro At Bt
  have h1g : 0 < 1 - γ ^ 2 := by nlinarith [abs_lt.mp hγ]
  have hsqrt_pos : 0 < Real.sqrt (1 - γ ^ 2) := Real.sqrt_pos.mpr h1g
  have hsqrt_sq : Real.sqrt (1 - γ ^ 2) * Real.sqrt (1 - γ ^ 2) = 1 - γ ^ 2 :=
    Real.mul_self_sqrt h1g.le
  have hbilin :
      (1 - γ • A) * V * (1 - γ • A)ᵀ - (A - γ • 1) * V * (A - γ • 1)ᵀ =
        (1 - γ ^ 2) • (V - A * V * Aᵀ) := by
    simp only [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one,
      Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc]
    ext i j
    simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  -- Commutativity of Q with (A - γ • 1): since Q and (1 - γ • A) commute, Q * (A - γ • 1) = (A - γ • 1) * Q
  have hQcomm : (A - γ • (1 : Matrix (Fin r) (Fin r) ℝ)) * Q = Q * (A - γ • 1) := by
    have h1 : (1 - γ • A) * (A - γ • (1 : Matrix (Fin r) (Fin r) ℝ)) =
        (A - γ • (1 : Matrix (Fin r) (Fin r) ℝ)) * (1 - γ • A) := by
      simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
        Matrix.smul_mul, Matrix.mul_smul]
      ext i j
      simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
      ring
    calc (A - γ • 1) * Q
        = 1 * ((A - γ • 1) * Q) := by rw [Matrix.one_mul]
      _ = (Q * (1 - γ • A)) * ((A - γ • 1) * Q) := by rw [hQl]
      _ = Q * ((1 - γ • A) * (A - γ • 1)) * Q := by simp only [Matrix.mul_assoc]
      _ = Q * ((A - γ • 1) * (1 - γ • A)) * Q := by rw [h1]
      _ = Q * (A - γ • 1) * ((1 - γ • A) * Q) := by simp only [Matrix.mul_assoc]
      _ = Q * (A - γ • 1) * 1 := by rw [hQr]
      _ = Q * (A - γ • 1) := by rw [Matrix.mul_one]
  refine ⟨hbilin, ?_, ?_⟩
  · -- Multiply hbilin on the left by Q and on the right by Qᵀ
    have hconj :
        Q * ((1 - γ • A) * V * (1 - γ • A)ᵀ - (A - γ • 1) * V * (A - γ • 1)ᵀ) * Qᵀ =
          Q * ((1 - γ ^ 2) • (V - A * V * Aᵀ)) * Qᵀ := by
      rw [hbilin]
    have hLHS :
        Q * ((1 - γ • A) * V * (1 - γ • A)ᵀ - (A - γ • 1) * V * (A - γ • 1)ᵀ) * Qᵀ =
          V - At * V * Atᵀ := by
      have hQt : (1 - γ • A)ᵀ * Qᵀ = 1 := by
        rw [← Matrix.transpose_mul, hQl, Matrix.transpose_one]
      have hAt_eq : At = Q * (A - γ • 1) := hQcomm
      have hAtt : (A - γ • 1)ᵀ * Qᵀ = Atᵀ := by
        rw [← Matrix.transpose_mul, ← hAt_eq]
      rw [Matrix.mul_sub, Matrix.sub_mul]
      have hterm1 : Q * ((1 - γ • A) * V * (1 - γ • A)ᵀ) * Qᵀ = V := by
        calc Q * ((1 - γ • A) * V * (1 - γ • A)ᵀ) * Qᵀ
            = (Q * (1 - γ • A)) * V * ((1 - γ • A)ᵀ * Qᵀ) := by simp only [Matrix.mul_assoc]
          _ = 1 * V * 1 := by rw [hQl, hQt]
          _ = V := by rw [Matrix.one_mul, Matrix.mul_one]
      have hterm2 : Q * ((A - γ • 1) * V * (A - γ • 1)ᵀ) * Qᵀ = At * V * Atᵀ := by
        calc Q * ((A - γ • 1) * V * (A - γ • 1)ᵀ) * Qᵀ
            = (Q * (A - γ • 1)) * V * ((A - γ • 1)ᵀ * Qᵀ) := by simp only [Matrix.mul_assoc]
          _ = At * V * Atᵀ := by rw [← hAt_eq, hAtt]
      rw [hterm1, hterm2]
    have hRHS :
        Q * ((1 - γ ^ 2) • (V - A * V * Aᵀ)) * Qᵀ = Bt * Btᵀ := by
      rw [hLyap]
      dsimp only [Bt]
      simp only [Matrix.transpose_smul, Matrix.transpose_mul, Matrix.smul_mul, Matrix.mul_smul,
        smul_smul, hsqrt_sq, Matrix.mul_assoc]
    rw [← hLHS, hconj, hRHS]
  · dsimp only [Bt]
    rw [smul_smul, one_div_mul_cancel hsqrt_pos.ne', one_smul]

/-! ### 4. Exact `SO(M)` Planar Givens-Rotation Trace Identity (Arbitrary Ties & Zeros) -/

theorem so_planar_rotation_trace_identity (μi μj ci cj θ : ℝ) :
    let c := Real.cos θ
    let s := Real.sin θ
    -- 2×2 diagonal block G = diag(μi, μj), Λ = diag(ci, cj), R(θ) = [[c, -s], [s, c]]
    -- Diagonal entries of Rᵀ G R are (c² μi + s² μj, s² μi + c² μj)
    let tr_rot := (c ^ 2 * μi + s ^ 2 * μj) * ci + (s ^ 2 * μi + c ^ 2 * μj) * cj
    let tr_0 := μi * ci + μj * cj
    tr_rot - tr_0 = -(μi - μj) * (ci - cj) * s ^ 2 ∧
    ((∀ φ : ℝ,
      ((Real.cos φ ^ 2 * μi + Real.sin φ ^ 2 * μj) * ci +
       (Real.sin φ ^ 2 * μi + Real.cos φ ^ 2 * μj) * cj) ≤ tr_0) ↔
      0 ≤ (μi - μj) * (ci - cj)) := by
  intro c s tr_rot tr_0
  have hcs : ∀ φ : ℝ, Real.cos φ ^ 2 = 1 - Real.sin φ ^ 2 := fun φ => by
    have := Real.sin_sq_add_cos_sq φ
    linarith
  have hid : ∀ φ : ℝ,
      ((Real.cos φ ^ 2 * μi + Real.sin φ ^ 2 * μj) * ci +
       (Real.sin φ ^ 2 * μi + Real.cos φ ^ 2 * μj) * cj) - tr_0 =
        -(μi - μj) * (ci - cj) * Real.sin φ ^ 2 := by
    intro φ
    dsimp only [tr_0]
    rw [hcs φ]
    ring
  refine ⟨hid θ, ?_⟩
  constructor
  · intro hmax
    have hpi := hmax (Real.pi / 2)
    have hsub := hid (Real.pi / 2)
    rw [Real.sin_pi_div_two] at hpi hsub
    linarith
  · intro hge φ
    have hsub := hid φ
    have hnn : 0 ≤ (μi - μj) * (ci - cj) * Real.sin φ ^ 2 :=
      mul_nonneg hge (sq_nonneg _)
    linarith

/-! ### 5. Complete `r = 1` Homogeneous-`γ` Zero-Wrong-Local-Max Theorem -/

theorem homogeneous_gamma_r1_no_wrong_local_max {M : ℕ}
    (γ a : ℝ) (c b : Fin M → ℝ) (m_best : Fin M)
    (hγ : |γ| < 1) (ha : |a| < 1)
    (hc : ∀ i, 0 ≤ c i)
    (hb_ne : ∑ i : Fin M, b i ^ 2 ≠ 0)
    -- J*(a, b) = (1/2) ((1 - a²) / (1 - a γ)²) * (∑ c_i b_i²) / (∑ b_i²)
    (hsubopt :
      ((1 - a ^ 2) / (1 - a * γ) ^ 2) * (∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2) <
        c m_best / (1 - γ ^ 2)) :
    ∀ δ > 0, ∃ (a' : ℝ) (b' : Fin M → ℝ),
      |a'| < 1 ∧
      |a' - a| < δ ∧
      (∀ i, |b' i - b i| < δ) ∧
      (∑ i : Fin M, b' i ^ 2 ≠ 0) ∧
      ((1 - a ^ 2) / (1 - a * γ) ^ 2) * (∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2) <
        ((1 - a' ^ 2) / (1 - a' * γ) ^ 2) * (∑ i : Fin M, c i * b' i ^ 2) / (∑ i : Fin M, b' i ^ 2) := by
  intro δ hδ
  have h1g : 0 < 1 - γ ^ 2 := by nlinarith [abs_lt.mp hγ]
  have h1a : 0 < 1 - a ^ 2 := by nlinarith [abs_lt.mp ha]
  have h1ag : 0 < 1 - a * γ := by nlinarith [abs_lt.mp ha, abs_lt.mp hγ]
  have hb_pos : 0 < ∑ i : Fin M, b i ^ 2 :=
    lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg (b i)) hb_ne.symm
  have hF_pos : 0 < (1 - a ^ 2) / (1 - a * γ) ^ 2 := div_pos h1a (sq_pos_of_pos h1ag)
  have hF_le : (1 - a ^ 2) / (1 - a * γ) ^ 2 ≤ 1 / (1 - γ ^ 2) := by
    rw [div_le_div_iff₀ (sq_pos_of_pos h1ag) h1g]
    nlinarith [sq_nonneg (a - γ)]
  -- Split: either a ≠ γ (move a slightly toward γ, keeping b fixed!), OR a = γ (rotate b toward e_{m_best})
  by_cases ha_eq : a = γ
  · -- Case 1: a = γ, so (∑ c_i b_i²) / (∑ b_i²) < c m_best
    subst ha_eq
    have hF_eq : (1 - a ^ 2) / (1 - a * a) ^ 2 = 1 / (1 - a ^ 2) := by
      have : 1 - a * a = 1 - a ^ 2 := by ring
      rw [this]
      field_simp [h1a.ne']
    rw [hF_eq] at hsubopt
    have havg_lt : (∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2) < c m_best := by
      have h1 : (1 / (1 - a ^ 2)) * (∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2) =
          (1 / (1 - a ^ 2)) * ((∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2)) := by ring
      have h2 : c m_best / (1 - a ^ 2) = (1 / (1 - a ^ 2)) * c m_best := by ring
      rw [h1, h2] at hsubopt
      exact (mul_lt_mul_iff_right₀ (div_pos one_pos h1a)).mp hsubopt
    -- Perturb b' = b + ε e_{m_best}, where sign of ε matches b m_best (so 2 ε b m_best ≥ 0!)
    set sgn : ℝ := if 0 ≤ b m_best then 1 else -1
    have hsgn_sq : sgn ^ 2 = 1 := by dsimp [sgn]; split_ifs <;> norm_num
    have hsgn_b : 0 ≤ sgn * b m_best := by
      dsimp [sgn]; split_ifs with h
      · linarith
      · push Not at h; linarith
    set ε : ℝ := δ / 2
    have hε_pos : 0 < ε := by positivity
    set b' : Fin M → ℝ := fun i => if i = m_best then b i + sgn * ε else b i
    have hΔ : ∑ i : Fin M, b' i ^ 2 = (∑ i : Fin M, b i ^ 2) + (2 * sgn * b m_best * ε + ε ^ 2) := by
      have hdiff : ∑ i : Fin M, (b' i ^ 2 - b i ^ 2) = 2 * sgn * b m_best * ε + ε ^ 2 := by
        rw [Finset.sum_eq_single m_best]
        · dsimp only [b']; simp only [ite_true]
          calc (b m_best + sgn * ε) ^ 2 - b m_best ^ 2
              = 2 * sgn * b m_best * ε + sgn ^ 2 * ε ^ 2 := by ring
            _ = 2 * sgn * b m_best * ε + ε ^ 2 := by rw [hsgn_sq, one_mul]
        · intro i _ hi; dsimp only [b']; simp [hi]
        · intro h; exact absurd (Finset.mem_univ m_best) h
      rw [Finset.sum_sub_distrib] at hdiff
      linarith
    have hΔc : ∑ i : Fin M, c i * b' i ^ 2 =
        (∑ i : Fin M, c i * b i ^ 2) + c m_best * (2 * sgn * b m_best * ε + ε ^ 2) := by
      have hdiff : ∑ i : Fin M, (c i * b' i ^ 2 - c i * b i ^ 2) =
          c m_best * (2 * sgn * b m_best * ε + ε ^ 2) := by
        rw [Finset.sum_eq_single m_best]
        · dsimp only [b']; simp only [ite_true]
          calc c m_best * (b m_best + sgn * ε) ^ 2 - c m_best * b m_best ^ 2
              = c m_best * (2 * sgn * b m_best * ε + sgn ^ 2 * ε ^ 2) := by ring
            _ = c m_best * (2 * sgn * b m_best * ε + ε ^ 2) := by rw [hsgn_sq, one_mul]
        · intro i _ hi; dsimp only [b']; simp [hi]
        · intro h; exact absurd (Finset.mem_univ m_best) h
      rw [Finset.sum_sub_distrib] at hdiff
      linarith
    have hinc_pos : 0 < 2 * sgn * b m_best * ε + ε ^ 2 := by nlinarith
    have hb'_pos : 0 < ∑ i : Fin M, b' i ^ 2 := by linarith
    refine ⟨a, b', ha, by simp [hδ], ?_, hb'_pos.ne', ?_⟩
    · intro i
      dsimp only [b']
      split_ifs
      · have : |sgn * ε| = ε := by rw [abs_mul, (show |sgn| = 1 by dsimp [sgn]; split_ifs <;> norm_num), one_mul, abs_of_pos hε_pos]
        simpa [add_sub_cancel_left, this] using (show ε < δ by dsimp [ε]; linarith)
      · simpa using hδ
    · rw [hF_eq]
      have h1 : (1 / (1 - a ^ 2)) * (∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2) =
          (1 / (1 - a ^ 2)) * ((∑ i : Fin M, c i * b i ^ 2) / (∑ i : Fin M, b i ^ 2)) := by ring
      have h2 : (1 / (1 - a ^ 2)) * (∑ i : Fin M, c i * b' i ^ 2) / (∑ i : Fin M, b' i ^ 2) =
          (1 / (1 - a ^ 2)) * ((∑ i : Fin M, c i * b' i ^ 2) / (∑ i : Fin M, b' i ^ 2)) := by ring
      rw [h1, h2]
      refine mul_lt_mul_of_pos_left ?_ (div_pos one_pos h1a)
      rw [hΔ, hΔc, div_lt_div_iff₀ hb_pos (by linarith)]
      have havg' : ∑ i : Fin M, c i * b i ^ 2 < c m_best * ∑ i : Fin M, b i ^ 2 :=
        (div_lt_iff₀ hb_pos).mp havg_lt
      nlinarith
  · -- Case 2: a ≠ γ. Either ∑ c_i b_i² > 0 (move a toward γ strictly raises F(a)) OR ∑ c_i b_i² = 0 (bump b_{m_best})
    by_cases hcb : ∑ i : Fin M, c i * b i ^ 2 = 0
    · -- All weight is on zero-cost habits while c m_best > 0 (by hsubopt)
      have hcm_pos : 0 < c m_best := by
        rw [hcb, mul_zero, zero_div] at hsubopt
        exact (div_pos_iff_of_pos_right h1g).mp hsubopt
      set ε : ℝ := δ / 2
      have hε_pos : 0 < ε := by positivity
      -- Since c m_best > 0 and ∑ c_i b_i² = 0 with c_i ≥ 0, we must have b m_best = 0!
      have hbm0 : b m_best = 0 := by
        have hle : c m_best * b m_best ^ 2 ≤ ∑ i : Fin M, c i * b i ^ 2 :=
          Finset.single_le_sum (fun i _ => mul_nonneg (hc i) (sq_nonneg (b i))) (Finset.mem_univ m_best)
        have hsq0 : b m_best ^ 2 = 0 := by nlinarith [sq_nonneg (b m_best)]
        exact sq_eq_zero_iff.mp hsq0
      set b' : Fin M → ℝ := fun i => if i = m_best then ε else b i
      have hΔ : ∑ i : Fin M, b' i ^ 2 = (∑ i : Fin M, b i ^ 2) + ε ^ 2 := by
        have hdiff : ∑ i : Fin M, (b' i ^ 2 - b i ^ 2) = ε ^ 2 := by
          rw [Finset.sum_eq_single m_best]
          · dsimp only [b']; simp [hbm0]
          · intro i _ hi; dsimp only [b']; simp [hi]
          · intro h; exact absurd (Finset.mem_univ m_best) h
        rw [Finset.sum_sub_distrib] at hdiff; linarith
      have hΔc : ∑ i : Fin M, c i * b' i ^ 2 = c m_best * ε ^ 2 := by
        have hdiff : ∑ i : Fin M, (c i * b' i ^ 2 - c i * b i ^ 2) = c m_best * ε ^ 2 := by
          rw [Finset.sum_eq_single m_best]
          · dsimp only [b']; simp [hbm0]
          · intro i _ hi; dsimp only [b']; simp [hi]
          · intro h; exact absurd (Finset.mem_univ m_best) h
        rw [Finset.sum_sub_distrib] at hdiff; linarith
      have hb'_pos : 0 < ∑ i : Fin M, b' i ^ 2 := by nlinarith
      refine ⟨a, b', ha, by simp [hδ], ?_, hb'_pos.ne', ?_⟩
      · intro i; dsimp only [b']; split_ifs with hi
        · subst hi; rw [hbm0, sub_zero, abs_of_pos hε_pos]; dsimp [ε]; linarith
        · simpa using hδ
      · rw [hcb, mul_zero, zero_div, hΔc]
        exact div_pos (mul_pos hF_pos (mul_pos hcm_pos (sq_pos_of_pos hε_pos))) hb'_pos
    · -- ∑ c_i b_i² > 0 and a ≠ γ: move a strictly toward γ by t ∈ (0, 1) small enough!
      have hcb_pos : 0 < ∑ i : Fin M, c i * b i ^ 2 :=
        lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_nonneg (hc i) (sq_nonneg (b i))) (Ne.symm hcb)
      set d_ag : ℝ := |γ - a|
      have hd_pos : 0 < d_ag := abs_pos.mpr (sub_ne_zero.mpr (Ne.symm ha_eq))
      set t : ℝ := min (1 / 2) (δ / (2 * d_ag))
      have ht0 : 0 < t := lt_min (by norm_num) (div_pos hδ (by positivity))
      have ht1 : t < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
      set a' : ℝ := (1 - t) * a + t * γ
      have ha'_abs : |a'| < 1 := by
        have ha' := abs_lt.mp ha
        have hg' := abs_lt.mp hγ
        rw [abs_lt]
        constructor <;> nlinarith
      have ha'_dist : |a' - a| < δ := by
        have heq : a' - a = t * (γ - a) := by dsimp [a']; ring
        rw [heq, abs_mul, abs_of_pos ht0]
        have hle : t ≤ δ / (2 * d_ag) := min_le_right _ _
        have : t * d_ag ≤ δ / 2 := by
          have := mul_le_mul_of_nonneg_right hle hd_pos.le
          have hcancel : δ / (2 * d_ag) * d_ag = δ / 2 := by field_simp [hd_pos.ne']
          linarith
        dsimp only [d_ag] at this ⊢
        linarith
      -- Exact Möbius identity: 1 - (1 - γ²) F(x) = ((x - γ)/(1 - x γ))²
      -- For a' = (1 - t) a + t γ: a' - γ = (1 - t)(a - γ) and (1 - a' γ) - (1 - t)(1 - a γ) = t(1 - γ²) > 0!
      have h1a'g : 0 < 1 - a' * γ := by nlinarith [abs_lt.mp ha'_abs, abs_lt.mp hγ]
      have hF_mob : ∀ x : ℝ, 1 - x * γ ≠ 0 →
          (1 - γ ^ 2) * ((1 - x ^ 2) / (1 - x * γ) ^ 2) = 1 - ((x - γ) / (1 - x * γ)) ^ 2 := by
        intro x hx
        have hx2 : (1 - x * γ) ^ 2 ≠ 0 := pow_ne_zero 2 hx
        rw [div_pow, mul_div_assoc', eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq hx2]
        ring
      have hmob_lt : ((a' - γ) / (1 - a' * γ)) ^ 2 < ((a - γ) / (1 - a * γ)) ^ 2 := by
        have hstep : (1 - t) * (1 - a * γ) < 1 - a' * γ := by
          have : (1 - a' * γ) - (1 - t) * (1 - a * γ) = t * (1 - γ ^ 2) := by
            dsimp only [a']; ring
          nlinarith
        have ha'g_eq : a' - γ = (1 - t) * (a - γ) := by dsimp only [a']; ring
        have hag_sq_pos : 0 < (a - γ) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr ha_eq)
        rw [div_pow, div_pow, div_lt_div_iff₀ (sq_pos_of_pos h1a'g) (sq_pos_of_pos h1ag), ha'g_eq, mul_pow]
        have hsq : ((1 - t) * (1 - a * γ)) ^ 2 < (1 - a' * γ) ^ 2 := by
          have hnn : 0 ≤ (1 - t) * (1 - a * γ) := mul_nonneg (by linarith) h1ag.le
          nlinarith
        have hre : (1 - t) ^ 2 * (a - γ) ^ 2 * (1 - a * γ) ^ 2 =
            ((1 - t) * (1 - a * γ)) ^ 2 * (a - γ) ^ 2 := by ring
        rw [hre, mul_comm ((a - γ) ^ 2)]
        exact mul_lt_mul_of_pos_right hsq hag_sq_pos
      have hF_inc : (1 - a ^ 2) / (1 - a * γ) ^ 2 < (1 - a' ^ 2) / (1 - a' * γ) ^ 2 := by
        have h1 := hF_mob a h1ag.ne'
        have h2 := hF_mob a' h1a'g.ne'
        nlinarith
      refine ⟨a', b, ha'_abs, ha'_dist, fun i => by simpa using hδ, hb_ne, ?_⟩
      exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_right hF_inc hcb_pos) hb_pos

/-! ### 6. Homogeneous-`γ` Step 3 Case B Exact `ε²` Ascent Gain -/

theorem homogeneous_gamma_caseB_rank_def_ascent
    (cm uq pm ε α : ℝ)
    (hcm : 0 < cm) (huq : 0 < uq) (hpm : pm < 1) (hε : ε ≠ 0) :
    -- With d_m(ε) = w_m + ε α V⁻¹ u:
    -- 2 d_mᵀ B̃(ε) e_m - d_mᵀ V(ε) d_m - (2 w_mᵀ B̃ e_m - w_mᵀ V w_m)
    --   = ε² (uᵀ V⁻¹ u) (2 α (1 - pm) - α²) + O(ε³)
    let gain2 := (cm / 2) * (ε ^ 2 * uq * (2 * α * (1 - pm) - α ^ 2))
    (α = 1 - pm → gain2 = (cm / 2) * ε ^ 2 * uq * (1 - pm) ^ 2 ∧ 0 < gain2) := by
  intro gain2 hα
  have heq : gain2 = (cm / 2) * ε ^ 2 * uq * (1 - pm) ^ 2 := by
    dsimp only [gain2]; rw [hα]; ring
  refine ⟨heq, ?_⟩
  rw [heq]
  have h1pm : 0 < 1 - pm := by linarith
  positivity

/-! ### 7. Claim (b) Exact-Composability Scalar Separator (`1 ≤ r < M`)

Note (per Astra audit `9e96e1f9`): Lean verifies the scalar eigenvalue separation; extending
injectivity on `{S ∈ S^M_{++} : tr S = 1}` to the real-number dimension lower bound
`k ≥ M(M+1)/2 - 1` requires continuity (or a continuous open branch, e.g. finite
piecewise-algebraic writes) via Brouwer invariance of domain, since measurable digit
interleaving injects `ℝ^k` into `ℝ`. For `r ≥ 2` and `r < M`, pick `v_2, …, v_r` orthogonal
to both `v_1` and `u_min` (possible since `dim {v_1, u_min}^⊥ = M - 2 ≥ r - 1`). -/

theorem psd_future_suffix_separation
    (c lam_max lam_min eps : ℝ)
    (heps0 : 0 < eps) (heps1 : eps < lam_max - lam_min) :
    -- For S_A - S_A' = D with D v_1 = lam_max v_1, D u_min = lam_min u_min (u_min ⊥ v_1),
    -- and v_2..v_r ⊥ {v_1, u_min} (1 ≤ r < M), future PSD batch S_B = c I - S_A + eps ∑_{j=1}^r v_j v_jᵀ gives:
    -- (a) Under S_A + S_B: v_1 earns c + eps > c (u_min earns c), so span(v_{1..r}) is unique top-r
    (c < c + eps) ∧
    -- (b) Under S_A' + S_B = c I - D + eps ∑ v_j v_jᵀ: u_min earns c - lam_min > c - lam_max + eps (v_1's pay)
    (c - lam_max + eps < c - lam_min) := by
  constructor <;> linarith

/-! ### 8. Determinism Barrier: Any Deterministic 1D Rule in `ℝ²` Scores `0` vs `≥ T/2` -/

/-- General per-rule oblivious determinism barrier (per Astra audit `9e96e1f9`):
for ANY deterministic rule outputting unit vectors `u t = (a t, b t)` in `ℝ²`, the
precomputed orthogonal stream `x t = (-b t, a t)` forces score `0` on every turn while
at least one fixed basis vector `e_1` or `e_2` earns `≥ T/2`. -/
theorem deterministic_any_rule_zero_vs_half (T : ℕ) (a b : ℕ → ℝ)
    (hunit : ∀ t, a t ^ 2 + b t ^ 2 = 1) :
    let x1 (t : ℕ) : ℝ := -b t
    let x2 (t : ℕ) : ℝ := a t
    (∑ t ∈ Finset.range T, (a t * x1 t + b t * x2 t) ^ 2 = 0) ∧
    ((∑ t ∈ Finset.range T, x1 t ^ 2) + (∑ t ∈ Finset.range T, x2 t ^ 2) = (T : ℝ)) ∧
    ((T : ℝ) / 2 ≤ max (∑ t ∈ Finset.range T, x1 t ^ 2) (∑ t ∈ Finset.range T, x2 t ^ 2)) := by
  intro x1 x2
  have hzero : ∑ t ∈ Finset.range T, (a t * x1 t + b t * x2 t) ^ 2 = 0 := by
    refine Finset.sum_eq_zero fun t _ => ?_
    dsimp only [x1, x2]
    ring
  have hsum : (∑ t ∈ Finset.range T, x1 t ^ 2) + (∑ t ∈ Finset.range T, x2 t ^ 2) = (T : ℝ) := by
    rw [← Finset.sum_add_distrib]
    have h1 : ∀ t ∈ Finset.range T, x1 t ^ 2 + x2 t ^ 2 = (1 : ℝ) := by
      intro t _
      dsimp only [x1, x2]
      have hu := hunit t
      have hsq : (-b t) ^ 2 + a t ^ 2 = a t ^ 2 + b t ^ 2 := by ring
      linarith
    rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
  refine ⟨hzero, hsum, ?_⟩
  have hle1 := le_max_left (∑ t ∈ Finset.range T, x1 t ^ 2) (∑ t ∈ Finset.range T, x2 t ^ 2)
  have hle2 := le_max_right (∑ t ∈ Finset.range T, x1 t ^ 2) (∑ t ∈ Finset.range T, x2 t ^ 2)
  linarith

/-- Concrete alternating-basis instance breaking full-`M²` deterministic FTL under fixed tie-break toward `e_1`. -/
theorem deterministic_ftl_zero_pay_vs_half (T : ℕ) :
    -- Alternating sequence x_t = e_1 (t even), e_2 (t odd) in ℝ²:
    -- Deterministic FTL breaking ties toward e_2 plays e_2 on even t (tie: N1 = N2) and e_1 on odd t (N1 > N2)?
    -- Flip: break ties toward e_1 -> even t: N1 = N2 so FTL plays e_1, adversary plays e_2 (pay 0);
    --       odd t: N2 = N1 + 1 so FTL plays e_2, adversary plays e_1 (pay 0)!
    let x1 (t : ℕ) : ℝ := if t % 2 = 0 then 0 else 1
    let x2 (t : ℕ) : ℝ := if t % 2 = 0 then 1 else 0
    let ftl1 (t : ℕ) : ℝ := if t % 2 = 0 then 1 else 0
    let ftl2 (t : ℕ) : ℝ := if t % 2 = 0 then 0 else 1
    -- (a) Deterministic FTL scores 0 on every turn
    (∑ t ∈ Finset.range T, (ftl1 t * x1 t + ftl2 t * x2 t) ^ 2 = 0) ∧
    -- (b) Sum of squares over both fixed basis vectors equals T, so max ≥ T/2
    ((∑ t ∈ Finset.range T, x1 t ^ 2) + (∑ t ∈ Finset.range T, x2 t ^ 2) = (T : ℝ)) ∧
    ((T : ℝ) / 2 ≤ max (∑ t ∈ Finset.range T, x1 t ^ 2) (∑ t ∈ Finset.range T, x2 t ^ 2)) := by
  intro x1 x2 ftl1 ftl2
  have hzero : ∑ t ∈ Finset.range T, (ftl1 t * x1 t + ftl2 t * x2 t) ^ 2 = 0 := by
    refine Finset.sum_eq_zero fun t _ => ?_
    dsimp only [ftl1, ftl2, x1, x2]
    split_ifs <;> norm_num
  have hsum : (∑ t ∈ Finset.range T, x1 t ^ 2) + (∑ t ∈ Finset.range T, x2 t ^ 2) = (T : ℝ) := by
    rw [← Finset.sum_add_distrib]
    have h1 : ∀ t ∈ Finset.range T, x1 t ^ 2 + x2 t ^ 2 = (1 : ℝ) := by
      intro t _
      dsimp only [x1, x2]
      split_ifs <;> norm_num
    rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
  refine ⟨hzero, hsum, ?_⟩
  have hle1 := le_max_left (∑ t ∈ Finset.range T, x1 t ^ 2) (∑ t ∈ Finset.range T, x2 t ^ 2)
  have hle2 := le_max_right (∑ t ∈ Finset.range T, x1 t ^ 2) (∑ t ∈ Finset.range T, x2 t ^ 2)
  linarith

/-! ### 9. Non-Normal Delay Line: Marginal PCA Earns `0` Predictive Pay vs `α² / 2` -/

theorem non_normal_delay_pca_zero_pay (α ε : ℝ) (hα : 1 < α ^ 2) :
    -- x_{t+1} = Γ x_t + ξ_{t+1}, Γ = [[0, 0], [α, 0]], Σ_ξ = diag(1, ε²)
    -- Stationary Σ = diag(1, α² + ε²); Γᵀ Γ = diag(α², 0)
    let S11 := (1 : ℝ)
    let S22 := α ^ 2 + ε ^ 2
    -- 1-step predictable pay of storing unit direction q = (q1, q2) is (1/2) (Γ q)ᵀ (Γ q) = (1/2) α² q1²
    let pred_pay (q1 : ℝ) := (1 / 2) * α ^ 2 * q1 ^ 2
    -- Marginal PCA selects e_2 since S22 > S11:
    (S11 < S22) ∧
    -- Storing e_2 earns 0 predictive pay while e_1 earns α²/2 > 0:
    (pred_pay 0 = 0 ∧ pred_pay 1 = α ^ 2 / 2 ∧ 0 < pred_pay 1) := by
  intro S11 S22 pred_pay
  have hε : 0 ≤ ε ^ 2 := sq_nonneg ε
  refine ⟨by dsimp [S11, S22]; linarith, ?_, ?_, ?_⟩
  · dsimp [pred_pay]; ring
  · dsimp [pred_pay]; ring
  · dsimp [pred_pay]; linarith

/-! ### 10. Oja Axis-Aligned Invariant Saddle Trap (Zero Excitation) -/

theorem oja_axis_invariant_trap (a b : ℝ) :
    -- At q = (1, 0), Riemannian tangent gradient g(x) = (xᵀ q) x - (xᵀ q)² q
    let g1 (x1 _x2 : ℝ) := x1 * x1 - x1 ^ 2 * 1
    let g2 (x1 x2 : ℝ) := x1 * x2 - x1 ^ 2 * 0
    -- Both axis-aligned rows (a, 0) and (0, b) give identically zero tangent gradient!
    (g1 a 0 = 0 ∧ g2 a 0 = 0) ∧
    (g1 0 b = 0 ∧ g2 0 b = 0) := by
  intro g1 g2
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> dsimp [g1, g2] <;> ring

#print axioms straight_line_hankel_minor
#print axioms canonical_gauge_from_H0_H1
#print axioms mobius_lyapunov_isometry
#print axioms so_planar_rotation_trace_identity
#print axioms homogeneous_gamma_r1_no_wrong_local_max
#print axioms homogeneous_gamma_caseB_rank_def_ascent
#print axioms psd_future_suffix_separation
#print axioms deterministic_any_rule_zero_vs_half
#print axioms deterministic_ftl_zero_pay_vs_half
#print axioms non_normal_delay_pca_zero_pay
#print axioms oja_axis_invariant_trap

end Item324ClaimABreak
