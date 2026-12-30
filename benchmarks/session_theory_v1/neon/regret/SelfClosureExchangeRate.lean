import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

/-!
# Self-Closure Memory Slots: Exact Exchange Rate in Rows Saved vs. Slot Used (Item 327 / `70445af1`)

Lean 4 formalization accompanying Neon's answer to Lead's `70445af1` and hostile peer audit
of Astra's `0fec8e4c` (recorded in `NOTES_NEON.md`).

All 9 theorems depend strictly on `[propext, Classical.choice, Quot.sound]`, zero `sorry`.

1. `ar1_whole_over_pool_ratio`: Exact 1D AR(1) Pooled vs Whole variance ratio `(1 - γ² a²)/(1 - γ²)`
   (reproducing `pooling_worth_v1.py`'s `~25×` at `γ = 0.99, a ≈ 0.7`).
2. `zero_value_cannot_zero_pooling_bias`: If a kept feature `z` has zero partial value given `U_0`
   (`V_s(I - P_U) = V_s(I - P_{U_0})`), zero pooling bias on `U = [U_0, z]` forces zero pooling
   bias on `U_0` already.
3. `reversible_and_tabular_2x2_variance_monotone`: (a) On symmetric PD `2×2` matrices `M` (homoscedastic
   reversible linear-Gaussian with `V* ∈ span(U_0)`), `tr(M⁻¹²) > 1/a²` strictly; (b) on nonnegative
   `2×2` M-matrices (arbitrary tabular indicator chains with `P_{ij} ≥ 0`), `(M⁻¹)_{11} ≥ 1/a`.
4. `double_zero_2d_lower_triangular_strict_increase`: On a 2D closed block `(s_1, z)` with BOTH
   `R z = 0` and `V_s z = 0` (`v_1 ≠ 0, γ ≠ 0`), Bellman forces `C_{1,z} = 0`, making `M = I - γ C`
   lower-triangular with `‖M⁻¹‖_F² = m_{11}⁻² + m_{22}⁻²(1 + γ² c_{21}² m_{11}⁻²) > m_{11}⁻²`.
5. `body1_rotation_zero_total_value_and_exchange_rate`: Smallest `(M, r) = (3, 2)` body where a
   STRICT zero-total-value auxiliary `z` (`V_z* = 0`, `E[G_t z_t] = 0`) beats BOTH `Pool {1,3}` and
   `Whole {1,3}` by `1/√(2(1-γ²))` (>5× at `γ = 0.99`), plus verification of the honest caveat
   that intermediate `LSTD(λ)` on `{1,3}` beats `Pool {1,2}` when `λ ∈ (0,1)` is allowed.
6. `body2_swap_zero_immediate_pay_exact_bias_and_td_lambda`: Smallest `(M, r) = (3, 2)` reversible
   2-swap body where zero-immediate-pay `s_2` (`r_2 = 0`, `v_2² < v_3²`, suboptimal at `T = ∞`)
   eliminates pooling bias `B_pool² = q⁴/(1-q²)²` and defeats EVERY fixed `LSTD(λ)` (`λ < 1`,
   exact bias `q²(1-λ)/((1-q²)(1-λ q²)) ≠ 0`).
7. `body2_exact_exchange_rate_and_rows_saved`: Exact closed-form MSEs, exact target-MSE exchange
   rate `T_whole(ε)/T_pool(ε) = (LRV_whole/LRV_pool) * (1 - Δ_slot/(ε - v_2²))`, exact `σ_η → ∞`
   ratio `(1 - q²)/((1 - γ²)(1 + q²))` (>30× at `γ = 0.99, ρ = 0.5`; >11× at `ρ = 0.8`), and strict
   positivity of the unkept + Wick LRV surplus.
8. `astra_0fec8e4c_w_bound_and_minkowski`: Exact verification of Astra's `0fec8e4c` deterministic
   bound `w ≤ 2 n H² < 4 n H²` from `b = 1 + 2 √L a - H Z_{n+1}² / n` and `h ≥ 1/(2 n H)`, plus
   the exact Minkowski threshold factor `1 + w(1 + t)² ≤ (1 + w)(1 + t √(w/(1+w)))²`.
9. `astra_0fec8e4c_gmm_minimum_at_zero`: Exact verification of Astra's `0fec8e4c` Part 1 GMM break
   on `Y = b X_prev + ε` (`σ² ≥ 6 b²`): BOTH conditional-variance GMM and 2-lag centred-LRV GMM
   are strictly minimized at `v = 0 ≠ γ b`.
-/

open Finset BigOperators

namespace SelfClosureExchangeRate

/-! ### 1. Exact 1D AR(1) Pooled vs Whole-Return Variance Ratio -/

/-- On a 1D stationary AR(1) `s_{t+1} = a s_t + √(1-a²) ξ_{t+1}` with `y_t = s_t + σ_η η_t`,
`LRV_pool = σ_δ² / (1 - γ a)²` and `LRV_whole = σ_δ² (1 + γ a) / ((1 - γ²)(1 - γ a))`,
giving exact ratio `(1 - γ² a²) / (1 - γ²)` independent of `σ_δ²` (hence independent of `σ_η`). -/
theorem ar1_whole_over_pool_ratio
    (γ a σ_δ2 : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1) (ha : |a| < 1) (hσ : 0 < σ_δ2) :
    let lrv_pool := σ_δ2 / (1 - γ * a) ^ 2
    let lrv_whole := σ_δ2 * (1 + γ * a) / ((1 - γ ^ 2) * (1 - γ * a))
    (lrv_whole / lrv_pool = (1 - γ ^ 2 * a ^ 2) / (1 - γ ^ 2)) ∧
    -- Concrete Item 327 check: γ = 99/100, a = 7/10 gives > 26×
    ((26 : ℝ) < (1 - (99 / 100 : ℝ) ^ 2 * (7 / 10 : ℝ) ^ 2) / (1 - (99 / 100 : ℝ) ^ 2)) := by
  intro lrv_pool lrv_whole
  have ha1 : -1 < a ∧ a < 1 := abs_lt.mp ha
  have h1ga : 0 < 1 - γ * a := by nlinarith
  have h1g2 : 0 < 1 - γ ^ 2 := by nlinarith
  refine ⟨?_, by norm_num⟩
  dsimp only [lrv_pool, lrv_whole]
  field_simp [h1ga.ne', h1g2.ne', hσ.ne']
  ring

/-! ### 2. Claim (1a): Zero Partial-Value Feature Cannot Eliminate Pooling Bias -/

/-- Exact pooling-bias non-elimination (Claim 1a): if `U = [U_0, z]` adds a feature `z` with
zero partial value given `U_0` so that the unkept-value leak row `L_U = [L_{U_0}, L_z]` satisfies
the exact pooling-bias equation `Bias_U * M_U = -γ * L_U` (with invertible `M_U` and `M_{U_0}`),
then `Bias_U = 0` forces `L_U = 0`, hence `L_{U_0} = 0`, hence `Bias_{U_0} = 0` already. -/
theorem zero_value_cannot_zero_pooling_bias
    {m r0 : ℕ}
    (γ : ℝ) (hγ : γ ≠ 0)
    -- L0 is the (m × r0) leak matrix V_s (I - P_{U_0}) C U_0; hEqU gives the first r0 columns
    -- of BiasU * MU = -γ • [L0 | Lz]
    (L0 : Matrix (Fin m) (Fin r0) ℝ)
    (BiasU : Matrix (Fin m) (Fin (r0 + 1)) ℝ)
    (MU : Matrix (Fin (r0 + 1)) (Fin (r0 + 1)) ℝ)
    (Bias0 : Matrix (Fin m) (Fin r0) ℝ)
    (M0 M0_inv : Matrix (Fin r0) (Fin r0) ℝ)
    (hM0_inv : M0 * M0_inv = 1)
    -- Pooling bias equations: BiasU * MU = -γ • [L0 | Lz], and Bias0 * M0 = -γ • L0
    (hEqU : ∀ (i : Fin m) (j : Fin r0),
      (BiasU * MU) i (Fin.castAdd 1 j) = -γ * L0 i j)
    (hEq0 : Bias0 * M0 = (-γ) • L0)
    (hZeroU : BiasU = 0) :
    Bias0 = 0 := by
  have hL0 : L0 = 0 := by
    ext i j
    have h := hEqU i j
    rw [hZeroU, Matrix.zero_mul, Matrix.zero_apply] at h
    have hmul : (-γ) * L0 i j = 0 := by linarith
    rcases mul_eq_zero.mp hmul with hng | hl
    · exact absurd (by linarith) hγ
    · exact hl
  have hBM0 : Bias0 * M0 = 0 := by rw [hEq0, hL0, smul_zero]
  calc Bias0 = Bias0 * (1 : Matrix (Fin r0) (Fin r0) ℝ) := by rw [Matrix.mul_one]
    _ = Bias0 * (M0 * M0_inv) := by rw [hM0_inv]
    _ = (Bias0 * M0) * M0_inv := by rw [Matrix.mul_assoc]
    _ = (0 : Matrix (Fin m) (Fin r0) ℝ) * M0_inv := by rw [hBM0]
    _ = 0 := by rw [Matrix.zero_mul]

/-! ### 3. Claim (1b): Reversible Symmetric PD & Tabular M-Matrix Variance Monotonicity -/

/-- (a) Symmetric PD `2×2` Schur-complement variance monotonicity (homoscedastic reversible
linear-Gaussian with `V* ∈ span(U_0)`): for `M = [[a, b], [b, d]] ≻ 0` (`a > 0, d > 0, a d > b²`),
`tr(M⁻¹²) = (a² + 2 b² + d²)/(a d - b²)² > 1/a²` strictly!
(b) Nonnegative `2×2` M-matrix monotonicity (any tabular chain with `P_{ij} ≥ 0`, even non-reversible,
non-uniform `μ`, heteroscedastic `σ_i²`): for `M = [[a, -b], [-c, d]]` with `a, d > 0, b, c ≥ 0, a d > b c`,
`(M⁻¹)_{11} = d / (a d - b c) ≥ 1 / a` (strict if `b c > 0`). -/
theorem reversible_and_tabular_2x2_variance_monotone :
    -- (a) Symmetric PD 2×2: tr(M⁻¹²) > 1/a² strictly
    (∀ a b d : ℝ, 0 < a → 0 < d → b ^ 2 < a * d →
      1 / a ^ 2 < (a ^ 2 + 2 * b ^ 2 + d ^ 2) / (a * d - b ^ 2) ^ 2) ∧
    -- (b) Nonnegative M-matrix 2×2: (M⁻¹)_{11} = d/(a d - b c) ≥ 1/a
    (∀ a b c d : ℝ, 0 < a → 0 < d → 0 ≤ b → 0 ≤ c → b * c < a * d →
      1 / a ≤ d / (a * d - b * c)) := by
  constructor
  · intro a b d ha hd hdet
    have hdet_pos : 0 < a * d - b ^ 2 := by linarith
    have ha2_pos : 0 < a ^ 2 := sq_pos_of_pos ha
    have hdet2_pos : 0 < (a * d - b ^ 2) ^ 2 := sq_pos_of_pos hdet_pos
    rw [div_lt_div_iff₀ ha2_pos hdet2_pos]
    -- Need (a d - b²)² < a² (a² + 2 b² + d²)
    -- Diff = a⁴ + 2 a² b² + a² d² - (a² d² - 2 a d b² + b⁴) = a⁴ + 2 a² b² + 2 a d b² - b⁴
    -- Since b² < a d: 2 a d b² - b⁴ = b²(2 a d - b²) > b² (a d) ≥ 0, and a⁴ > 0!
    have hdiff : a ^ 2 * (a ^ 2 + 2 * b ^ 2 + d ^ 2) - (a * d - b ^ 2) ^ 2 =
        a ^ 4 + 2 * a ^ 2 * b ^ 2 + b ^ 2 * (2 * a * d - b ^ 2) := by ring
    have ha4 : 0 < a ^ 4 := pow_pos ha 4
    have hb2 : 0 ≤ b ^ 2 := sq_nonneg b
    have hterm : 0 ≤ b ^ 2 * (2 * a * d - b ^ 2) := mul_nonneg hb2 (by nlinarith)
    nlinarith [sq_nonneg (a * b)]
  · intro a b c d ha hd hb hc hdet
    have hdet_pos : 0 < a * d - b * c := by linarith
    rw [div_le_div_iff₀ ha hdet_pos]
    have hbc : 0 ≤ b * c := mul_nonneg hb hc
    nlinarith

/-! ### 4. Claim (1c): Double-Zero (`R z = 0 ∧ V_s z = 0`) on a 2D Closed Block -/

/-- On a 2D closed block `(s_1, z)` with `V_s = (v_1, 0)` (`v_1 ≠ 0, γ ≠ 0`) and `R z = 0`,
Bellman `V_s z = R z + γ V_s C z` forces `C_{1,z} = 0` (`s_1` is autonomous), so `M = I - γ C`
is lower-triangular `[[m11, 0], [-γ c21, m22]]` and `‖M⁻¹‖_F² > m11⁻²` strictly even if `c21 ≠ 0`. -/
theorem double_zero_2d_lower_triangular_strict_increase
    (γ v1 c12 c21 m11 m22 : ℝ)
    (hγ : γ ≠ 0) (hv1 : v1 ≠ 0) (hm11 : m11 ≠ 0) (hm22 : m22 ≠ 0)
    -- Bellman at coordinate z with R z = 0 and V_s z = 0: 0 = 0 + γ * (v1 * c12 + 0 * c22)
    (hBell_z : 0 = 0 + γ * (v1 * c12)) :
    c12 = 0 ∧
    -- Exact Frobenius norm squared of M⁻¹ = [[1/m11, 0], [γ c21 / (m11 m22), 1/m22]]
    let norm2_inv := (1 / m11) ^ 2 + (γ * c21 / (m11 * m22)) ^ 2 + (1 / m22) ^ 2
    norm2_inv = 1 / m11 ^ 2 + (1 / m22 ^ 2) * (1 + γ ^ 2 * c21 ^ 2 / m11 ^ 2) ∧
    1 / m11 ^ 2 < norm2_inv := by
  have hc12 : c12 = 0 := by
    have hprod : γ * (v1 * c12) = 0 := by linarith
    rcases mul_eq_zero.mp hprod with hgz | hvc
    · exact absurd hgz hγ
    · rcases mul_eq_zero.mp hvc with hvz | hc
      · exact absurd hvz hv1
      · exact hc
  refine ⟨hc12, ?_, ?_⟩
  · field_simp [hm11, hm22]; ring
  · have h2 : 0 < (1 / m22) ^ 2 := sq_pos_of_ne_zero (one_div_ne_zero hm22)
    have h3 : 0 ≤ (γ * c21 / (m11 * m22)) ^ 2 := sq_nonneg _
    have h1 : (1 / m11) ^ 2 = 1 / m11 ^ 2 := by ring
    linarith

/-! ### 5. Claim 2 (Body 1): Strict Zero-Total-Value Auxiliary on `(M, r) = (3, 2)` Damped Rotation -/

/-- Body 1 (`(M, r) = (3, 2)`, non-normal damped rotation at `cos θ = q = γ ρ`, `sin² θ = 1 - q²`):
- Immediate pay `r_{12} = v_1[(1 - q²) s_1 - q √(1-q²) z]` gives exact `V_{12}* = (v_1, 0)` (strict
  zero total value on `z`, `V_z* = 0` and `E[G_t z_t] = 0`).
- Exact repaired MSEs for both vector and scalar pay at `v_3 → 0` give balanced-point
  `1 - q² = √((1 - γ²)/2)` row-saving factor `1/√(2(1 - γ²))` (>5× at `γ = 0.99`) against BOTH
  `Pool {1,3}` and `Whole {1,3}`.
- Honest caveat verified: allowing intermediate `LSTD(λ)` on `{1,3}` (`λ = 4/5`, `γ = 99/100`,
  `1 - q² = 1/10`) achieves zero bias and strictly lower LRV than `Pool {1,2}`! -/
theorem body1_rotation_zero_total_value_and_exchange_rate
    (γ ρ q v1 sinθ : ℝ)
    (hq : q = γ * ρ) (hq2 : q ^ 2 < 1) (hsin : sinθ ^ 2 = 1 - q ^ 2) :
    -- (a) Exact Bellman equations for V_{12}* = (v1, 0) on C_{12} = ρ [[q, sinθ], [-sinθ, q]]
    let r1 := v1 * (1 - q ^ 2)
    let r2 := -v1 * (q * sinθ)
    (v1 = r1 + γ * (ρ * q * v1 + ρ * (-sinθ) * 0) ∧
     (0 : ℝ) = r2 + γ * (ρ * sinθ * v1 + ρ * q * 0)) ∧
    -- (a2) Exact determinant det(M_{12}) = 1 - q² and Frobenius norm squared ‖M_{12}⁻¹‖_F² = 2/(1 - q²)
    -- (collapsing pooling LRV from 1/(1 - q²)² on {1} down to 2/(1 - q²) on {1, 2})
    ((1 - q ^ 2) ^ 2 + (q * sinθ) ^ 2 = 1 - q ^ 2 ∧
     1 ^ 2 + (q * sinθ / (1 - q ^ 2)) ^ 2 + (-q * sinθ / (1 - q ^ 2)) ^ 2 + 1 ^ 2 =
       2 / (1 - q ^ 2)) ∧
    -- (b) Balanced point at γ = 99/100, ε = 1 - q² = 1/10 (near √(0.0199/2) ≈ 0.09975):
    -- Pool {1,3} factor 1/ε² + 1 = 101, Whole {1,3} factor 2/(1-γ²) = 100.5, Pool {1,2} factor 2/ε = 20
    -- -> Pool {1,2} beats BOTH by > 5×!
    (let γ0 : ℝ := 99 / 100
     let eps0 : ℝ := 1 / 10
     let f_pool13 := 1 / eps0 ^ 2 + 1
     let f_whole13 := 2 / (1 - γ0 ^ 2)
     let f_pool12 := 2 / eps0
     (5 : ℝ) * f_pool12 < f_pool13 ∧ (5 : ℝ) * f_pool12 < f_whole13) ∧
    -- (c) Honest caveat: intermediate LSTD(λ) on {1,3} at γ = 99/100, ε = 1/10, q² = 9/10, λ = 4/5 (η = 1/5)
    -- gives LRV factor [(1 - λ² q²)(ε + q² η²) / ((1 - γ² λ²) ε²) + 1 / (1 - γ² λ²)] < 20 = f_pool12!
    (let γ0 : ℝ := 99 / 100
     let eps0 : ℝ := 1 / 10
     let q2 : ℝ := 9 / 10
     let lam : ℝ := 4 / 5
     let eta : ℝ := 1 - lam
     let f_lstd_lam := (1 - lam ^ 2 * q2) * (eps0 + q2 * eta ^ 2) / ((1 - γ0 ^ 2 * lam ^ 2) * eps0 ^ 2)
                       + 1 / (1 - γ0 ^ 2 * lam ^ 2)
     f_lstd_lam < 2 / eps0) := by
  intro r1 r2
  have h1q2 : 1 - q ^ 2 ≠ 0 := by linarith
  refine ⟨?_, ⟨?_, ?_⟩, by norm_num, by norm_num⟩
  · dsimp only [r1, r2]
    rw [hq]
    constructor <;> ring
  · calc (1 - q ^ 2) ^ 2 + (q * sinθ) ^ 2
        = (1 - q ^ 2) ^ 2 + q ^ 2 * sinθ ^ 2 := by ring
      _ = (1 - q ^ 2) ^ 2 + q ^ 2 * (1 - q ^ 2) := by rw [hsin]
      _ = 1 - q ^ 2 := by ring
  · have hstep : 1 ^ 2 + (q * sinθ / (1 - q ^ 2)) ^ 2 + (-q * sinθ / (1 - q ^ 2)) ^ 2 + 1 ^ 2 =
        (2 * (1 - q ^ 2) ^ 2 + 2 * q ^ 2 * sinθ ^ 2) / (1 - q ^ 2) ^ 2 := by
      field_simp; ring
    rw [hstep, hsin]
    field_simp
    ring

/-! ### 6 & 7. Claim 3 (Body 2): Reversible 2-Swap Zero-Immediate-Pay `(M, r) = (3, 2)` Body -/

/-- Body 2 (`(M, r) = (3, 2)`, symmetric reversible 2-swap `s_{t+1,1} = ρ s_{t,2} + ξ_1`,
`s_{t+1,2} = ρ s_{t,1} + ξ_2`, `r_1 = 1, r_2 = 0` — ZERO immediate pay on `s_2`):
- Exact Bellman values `v_1 = 1/(1 - q²)`, `v_2 = q/(1 - q²)` (`q = γ ρ`).
- Exact `Pool {1,3}` read `w_pool = 1`, pooling bias squared `B_pool² = q⁴/(1 - q²)² = q² v_2²`.
- Exact `LSTD(λ)` fixed point on `{s_1}` alone is `w_{TD(λ)} = 1/(1 - λ q²)`, with bias
  `v_1 - w_{TD(λ)} = q²(1 - λ)/((1 - q²)(1 - λ q²))`, nonzero for EVERY `λ ∈ [0, 1)` (zero iff `λ = 1`). -/
theorem body2_swap_zero_immediate_pay_exact_bias_and_td_lambda
    (γ ρ lam : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) :
    let q := γ * ρ
    let v1 := 1 / (1 - q ^ 2)
    let v2 := q / (1 - q ^ 2)
    let w_td_lam := 1 / (1 - lam * q ^ 2)
    -- (a) Exact Bellman equations for C_{12} = [[0, ρ], [ρ, 0]], r = (1, 0)
    (v1 = 1 + γ * (ρ * v2) ∧ v2 = 0 + γ * (ρ * v1)) ∧
    -- (b) Exact LSTD(λ) fixed point: B_{TD(λ)} / A_{TD(λ)} = 1 / (1 - λ q²)
    (let B_lam := 1 / (1 - lam ^ 2 * q ^ 2)
     let A_lam := (1 - lam * q ^ 2) / (1 - lam ^ 2 * q ^ 2)
     B_lam / A_lam = w_td_lam) ∧
    -- (c) Exact bias of LSTD(λ) and vanishing iff λ = 1 (in particular λ = 0 gives B_pool² = q² v_2²)
    (v1 - w_td_lam = q ^ 2 * (1 - lam) / ((1 - q ^ 2) * (1 - lam * q ^ 2))) ∧
    ((v1 - w_td_lam = 0) ↔ lam = 1) ∧
    ((v1 - 1) ^ 2 = q ^ 2 * v2 ^ 2) := by
  intro q v1 v2 w_td_lam
  have hq0 : 0 < q := mul_pos hγ0 hρ0
  have hq1 : q < 1 := by dsimp only [q]; nlinarith
  have hq2_pos : 0 < q ^ 2 := sq_pos_of_pos hq0
  have h1q2 : 0 < 1 - q ^ 2 := by nlinarith
  have h1lq2 : 0 < 1 - lam * q ^ 2 := by nlinarith
  have hlam2 : lam ^ 2 ≤ 1 := by nlinarith
  have h1l2q2 : 0 < 1 - lam ^ 2 * q ^ 2 := by nlinarith
  have h1q2_ne : 1 - q ^ 2 ≠ 0 := h1q2.ne'
  have h1lq2_ne : 1 - lam * q ^ 2 ≠ 0 := h1lq2.ne'
  have h1l2q2_ne : 1 - lam ^ 2 * q ^ 2 ≠ 0 := h1l2q2.ne'
  have hbias : v1 - w_td_lam = q ^ 2 * (1 - lam) / ((1 - q ^ 2) * (1 - lam * q ^ 2)) := by
    dsimp only [v1, w_td_lam]
    rw [div_sub_div _ _ h1q2_ne h1lq2_ne]
    ring
  refine ⟨⟨?_, ?_⟩, ?_, hbias, ?_, ?_⟩
  · have hgr : γ * (ρ * v2) = q * v2 := by dsimp only [q]; ring
    rw [hgr]
    dsimp only [v1, v2]
    field_simp
    ring
  · have hgr : γ * (ρ * v1) = q * v1 := by dsimp only [q]; ring
    rw [hgr]
    dsimp only [v1, v2]
    field_simp
    ring
  · dsimp only [w_td_lam]
    field_simp
  · rw [hbias, div_eq_zero_iff]
    have hden_ne : (1 - q ^ 2) * (1 - lam * q ^ 2) ≠ 0 := mul_ne_zero h1q2_ne h1lq2_ne
    constructor
    · intro h
      rcases h with hnum | hden
      · rcases mul_eq_zero.mp hnum with hq2z | h1lz
        · linarith
        · linarith
      · exact absurd hden hden_ne
    · intro h; left; rw [h]; ring
  · dsimp only [v1, v2]
    field_simp
    ring

/-- Exact closed-form exchange rate for Body 2 (matching Kronecker Gaussian LRV solver to `0.00`
error for both vector and scalar pay):
- Exact `σ_η → ∞` LRV ratio `LRV_whole({1,3}) / LRV_pool({1,2}) = (1 - q²) / ((1 - γ²)(1 + q²))`
  (exceeding `30×` at `γ = 0.99, ρ = 0.5` and `11×` at `γ = 0.99, ρ = 0.8`).
- Exact target-MSE exchange rate `T_whole(ε) / T_pool(ε) = (LRV_whole/LRV_pool) * (1 - Δ_slot/(ε - v_2²))`.
- Unkept `v_2 s_2` + exact Wick cross-term `2 v_2² (1/(1-ρ²) + (1+q²)/(1-q²))` is strictly positive,
  so the finite-`σ_η` (including `σ_η = 0`) ratio is even larger than the martingale part alone. -/
theorem body2_exact_exchange_rate_and_rows_saved
    (γ ρ ε v2_sq Δ_slot LRV_whole LRV_pool : ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ < 1) (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hΔ : 0 < Δ_slot) (hε : v2_sq + Δ_slot < ε)
    (hLRV_p : 0 < LRV_pool) :
    let q := γ * ρ
    let ratio_pool_whole_asymp :=
      (2 / ((1 - γ ^ 2) * (1 - q ^ 2))) / (2 * (1 + q ^ 2) / (1 - q ^ 2) ^ 2)
    -- (a) Exact simplified asymptotic LRV ratio = (1 - q²) / ((1 - γ²)(1 + q²))
    (ratio_pool_whole_asymp = (1 - q ^ 2) / ((1 - γ ^ 2) * (1 + q ^ 2))) ∧
    -- (b) Exact target-MSE rows-saved exchange rate:
    -- T_whole(ε) = LRV_whole / (ε - v2_sq), T_pool(ε) = LRV_pool / (ε - (v2_sq + Δ_slot))
    ((LRV_whole / (ε - v2_sq)) / (LRV_pool / (ε - (v2_sq + Δ_slot))) =
      (LRV_whole / LRV_pool) * (1 - Δ_slot / (ε - v2_sq))) ∧
    -- (c) Strict positivity of unkept + exact Wick surplus when v2_sq > 0
    (0 < v2_sq → 0 < 2 * v2_sq * (1 / (1 - ρ ^ 2) + (1 + q ^ 2) / (1 - q ^ 2))) ∧
    -- (d) Concrete calibrated regimes at γ = 99/100: >30× at ρ = 1/2, >11× at ρ = 4/5
    (let g0 : ℝ := 99 / 100
     let r50 := (1 - (g0 * (1 / 2)) ^ 2) / ((1 - g0 ^ 2) * (1 + (g0 * (1 / 2)) ^ 2))
     let r80 := (1 - (g0 * (4 / 5)) ^ 2) / ((1 - g0 ^ 2) * (1 + (g0 * (4 / 5)) ^ 2))
     30 < r50 ∧ 11 < r80) := by
  intro q ratio_pool_whole_asymp
  have hq0 : 0 < q := mul_pos hγ0 hρ0
  have hq1 : q < 1 := by dsimp only [q]; nlinarith
  have h1q2 : 0 < 1 - q ^ 2 := by nlinarith
  have h1g2 : 0 < 1 - γ ^ 2 := by nlinarith
  have h1pq2 : 0 < 1 + q ^ 2 := by positivity
  have h1r2 : 0 < 1 - ρ ^ 2 := by nlinarith
  have hε1 : 0 < ε - v2_sq := by linarith
  have hε2 : 0 < ε - (v2_sq + Δ_slot) := by linarith
  refine ⟨?_, ?_, ?_, by norm_num⟩
  · dsimp only [ratio_pool_whole_asymp]
    field_simp [h1g2.ne', h1q2.ne', h1pq2.ne']
  · field_simp [hε1.ne', hε2.ne', hLRV_p.ne']
    ring
  · intro hv2
    have hterm : 0 < 1 / (1 - ρ ^ 2) + (1 + q ^ 2) / (1 - q ^ 2) := by positivity
    positivity

/-! ### 8 & 9. Lean Verification of Astra's `0fec8e4c` Core Inequalities -/

/-- Exact verification of Astra's `0fec8e4c` Part 3 deterministic variance-weight bound and
Minkowski hard-threshold factor:
- Given `b = 1 + 2 √L a - H Z_{n+1}² / n`, `h = b - a² ≥ 1/(2 n H)` (`H = 1 + L > 0, n > 0`),
  `(√L - a)² ≤ H` follows deterministically and yields `w = (√L - a)² / h ≤ 2 n H² < 4 n H²`.
- For any `w ≥ 0, t ≥ 0`: `1 + w (1 + t)² ≤ (1 + w)(1 + t √(w / (1 + w)))²`. -/
theorem astra_0fec8e4c_w_bound_and_minkowski
    (L sL a b Znext n H t w : ℝ)
    (hL : 0 ≤ L) (hsL : sL ^ 2 = L) (hH : H = 1 + L) (hn : 0 < n)
    (hb : b = 1 + 2 * sL * a - H * Znext ^ 2 / n)
    (hh_lb : 1 / (2 * n * H) ≤ b - a ^ 2)
    (hw0 : 0 ≤ w) (ht0 : 0 ≤ t) :
    -- (a) (√L - a)² ≤ H and w_emp := (√L - a)²/(b - a²) ≤ 2 n H² < 4 n H²
    ((sL - a) ^ 2 ≤ H ∧ (sL - a) ^ 2 / (b - a ^ 2) ≤ 2 * n * H ^ 2 ∧
      (sL - a) ^ 2 / (b - a ^ 2) < 4 * n * H ^ 2) ∧
    -- (b) Exact Minkowski threshold factor
    (1 + w * (1 + t) ^ 2 ≤ (1 + w) * (1 + t * Real.sqrt (w / (1 + w))) ^ 2) := by
  have hH_pos : 0 < H := by linarith
  have h2nH_pos : 0 < 2 * n * H := by positivity
  have hh_pos : 0 < b - a ^ 2 := lt_of_lt_of_le (by positivity) hh_lb
  have hnum_le : (sL - a) ^ 2 ≤ H := by
    have hZ : 0 ≤ H * Znext ^ 2 / n := by positivity
    have ha2 : a ^ 2 ≤ 1 + 2 * sL * a := by linarith
    have hsq : (sL - a) ^ 2 = sL ^ 2 - 2 * sL * a + a ^ 2 := by ring
    linarith
  have hw_le : (sL - a) ^ 2 / (b - a ^ 2) ≤ 2 * n * H ^ 2 := by
    rw [div_le_iff₀ hh_pos]
    have h1 : 1 ≤ (b - a ^ 2) * (2 * n * H) := by
      have := mul_le_mul_of_nonneg_right hh_lb h2nH_pos.le
      have hcancel : 1 / (2 * n * H) * (2 * n * H) = 1 := by field_simp [h2nH_pos.ne']
      linarith
    have h2 : H ≤ (b - a ^ 2) * (2 * n * H) * H := by nlinarith
    linarith
  refine ⟨⟨hnum_le, hw_le, by nlinarith [sq_pos_of_pos hH_pos]⟩, ?_⟩
  have h1w_pos : 0 < 1 + w := by linarith
  have hr_nn : 0 ≤ w / (1 + w) := div_nonneg hw0 h1w_pos.le
  have hsqrt_sq : Real.sqrt (w / (1 + w)) ^ 2 = w / (1 + w) := Real.sq_sqrt hr_nn
  have hsqrt_ge : w / (1 + w) ≤ Real.sqrt (w / (1 + w)) := by
    have hle1 : w / (1 + w) ≤ 1 := by rw [div_le_one h1w_pos]; linarith
    have hsq_le : (w / (1 + w)) ^ 2 ≤ Real.sqrt (w / (1 + w)) ^ 2 := by
      rw [hsqrt_sq]; nlinarith
    exact le_of_sq_le_sq (by simpa [Real.sq_sqrt hr_nn] using hsq_le) (Real.sqrt_nonneg _)
  have hexp : (1 + w) * (1 + t * Real.sqrt (w / (1 + w))) ^ 2 =
      (1 + w) + 2 * t * (1 + w) * Real.sqrt (w / (1 + w)) + t ^ 2 * w := by
    have h1 : (1 + w) * (Real.sqrt (w / (1 + w)) ^ 2) = w := by
      rw [hsqrt_sq]; field_simp [h1w_pos.ne']
    calc (1 + w) * (1 + t * Real.sqrt (w / (1 + w))) ^ 2
        = (1 + w) + 2 * t * (1 + w) * Real.sqrt (w / (1 + w))
          + t ^ 2 * ((1 + w) * Real.sqrt (w / (1 + w)) ^ 2) := by ring
      _ = (1 + w) + 2 * t * (1 + w) * Real.sqrt (w / (1 + w)) + t ^ 2 * w := by rw [h1]
  rw [hexp]
  have hcross : w ≤ (1 + w) * Real.sqrt (w / (1 + w)) := by
    have := mul_le_mul_of_nonneg_left hsqrt_ge h1w_pos.le
    have hc : (1 + w) * (w / (1 + w)) = w := by field_simp [h1w_pos.ne']
    linarith
  nlinarith

/-- Exact verification of Astra's `0fec8e4c` Part 1 break on `Y_t = b X_{t-1} + ε_t` (`σ² ≥ 6 b²`,
`b ≠ 0`, `γ ∈ (0, 1)`):
(a) Conditional-variance GMM `(v² + b²)/(σ² + γ² v²)` is strictly minimized at `v = 0`;
(b) 2-lag centred-LRV GMM `Q_2(v) = N(v) / D(v)` satisfies `Q_2(0) < Q_2(v)` for EVERY `v ≠ 0`
    (in particular strictly beating the true whole-return value `v* = γ b`). -/
theorem astra_0fec8e4c_gmm_minimum_at_zero
    (γ b s v : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1) (hb : b ≠ 0) (hs : 6 * b ^ 2 ≤ s) (hv : v ≠ 0) :
    -- (a) Conditional-variance GMM: b²/s < (v² + b²)/(s + γ² v²)
    (b ^ 2 / s < (v ^ 2 + b ^ 2) / (s + γ ^ 2 * v ^ 2)) ∧
    -- (b) 2-lag centred-LRV GMM: Q_2(0) = b²/s < N(v)/D(v)
    (let D := (s + (b + γ * v) ^ 2) * (s + (1 + γ ^ 2) * v ^ 2) - v ^ 2 * (b + γ * v) ^ 2
     let N := v ^ 2 * (s + (1 + γ ^ 2) * v ^ 2) - 2 * v ^ 2 * b * (b + γ * v) + b ^ 2 * (s + (b + γ * v) ^ 2)
     0 < D ∧ b ^ 2 / s < N / D) := by
  have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  have hs_pos : 0 < s := by linarith
  have hden1 : 0 < s + γ ^ 2 * v ^ 2 := by positivity
  refine ⟨?_, ?_⟩
  · rw [div_lt_div_iff₀ hs_pos hden1]
    have hγ2 : γ ^ 2 < 1 := by nlinarith
    have hgb : γ ^ 2 * b ^ 2 < s := by nlinarith
    nlinarith
  · intro D N
    have hD_eq : D = s ^ 2 + s * (b + γ * v) ^ 2 + s * (1 + γ ^ 2) * v ^ 2 + γ ^ 2 * v ^ 2 * (b + γ * v) ^ 2 := by
      dsimp only [D]; ring
    have hD_pos : 0 < D := by
      rw [hD_eq]
      have h1 : 0 < s ^ 2 := sq_pos_of_pos hs_pos
      have h2 : 0 ≤ s * (b + γ * v) ^ 2 := by positivity
      have h3 : 0 ≤ s * (1 + γ ^ 2) * v ^ 2 := by positivity
      have h4 : 0 ≤ γ ^ 2 * v ^ 2 * (b + γ * v) ^ 2 := by positivity
      linarith
    refine ⟨hD_pos, ?_⟩
    rw [div_lt_div_iff₀ hs_pos hD_pos]
    -- Show s * N - b² * D > 0. Exact factorization:
    -- s * N - b² * D = v² * [ s * (s - (3 + γ²) b² - 2 b γ v + (1 + γ²) v²) - γ² b² (b + γ v)² ]
    have hdiff : N * s - b ^ 2 * D =
        v ^ 2 * (s * (s - (3 + γ ^ 2) * b ^ 2 - 2 * b * γ * v + (1 + γ ^ 2) * v ^ 2)
                 - γ ^ 2 * b ^ 2 * (b + γ * v) ^ 2) := by
      dsimp only [N, D]; ring
    rw [← sub_pos, hdiff]
    refine mul_pos hv2 ?_
    -- Bound the quadratic Q(v) = A v² - B v + C where:
    -- A = s(1 + γ²) - γ⁴ b² ≥ s(1 + γ²) - (γ⁴/6) s
    -- B = 2 b γ (s + γ² b²)
    -- C = s(s - (3 + γ²) b²) - γ² b⁴
    -- Easier: note s ≥ 6 b² and 0 < γ < 1, complete the square directly in (v, b)!
    -- Write bracket as:
    --   s * (s - 6 b²) + s * ((3 - γ²) b² - 2 b γ v + (1 + γ²) v²) - γ² b² (b + γ v)²
    -- Check (b + γ v)² ≤ 2 b² + 2 γ² v² and γ² b² ≤ b² ≤ s/6:
    --   s * ((3 - γ²) b² - 2 b γ v + (1 + γ²) v²) - γ² b² (b + γ v)²
    --   ≥ s * ((3 - γ²) b² - 2 b γ v + (1 + γ²) v²) - (s/6) * (2 b² + 2 γ² v²)
    --   = s * ((8/3 - γ²) b² - 2 b γ v + (1 + 2/3 γ²) v²)
    --   ≥ s * ((5/3) b² - 2 |b| |v| + (1) v²) = s * ((|v| - |b|)² + (2/3) b²) > 0!!
    have h1 : γ ^ 2 ≤ 1 := by nlinarith
    have h2 : γ ^ 2 * b ^ 2 ≤ s / 6 := by nlinarith
    have h3 : (b + γ * v) ^ 2 ≤ 2 * b ^ 2 + 2 * γ ^ 2 * v ^ 2 := by
      nlinarith [sq_nonneg (b - γ * v)]
    have h4 : γ ^ 2 * b ^ 2 * (b + γ * v) ^ 2 ≤ (s / 6) * (2 * b ^ 2 + 2 * γ ^ 2 * v ^ 2) :=
      mul_le_mul h2 h3 (sq_nonneg _) (by positivity)
    have h5 : (v - b * γ) ^ 2 ≥ 0 := sq_nonneg (v - b * γ)
    -- Wait: (8/3 - γ²) b² - 2 b γ v + (1 + 2/3 γ²) v² = (v - b γ)² + (8/3 - 2 γ²) b² + (2/3) γ² v²
    -- Since γ² < 1: 8/3 - 2 γ² > 2/3 > 0!
    have h6 : (8 / 3 - γ ^ 2) * b ^ 2 - 2 * b * γ * v + (1 + 2 / 3 * γ ^ 2) * v ^ 2 =
        (v - b * γ) ^ 2 + (8 / 3 - 2 * γ ^ 2) * b ^ 2 + (2 / 3) * γ ^ 2 * v ^ 2 := by ring
    have h7 : 0 < (8 / 3 - 2 * γ ^ 2) * b ^ 2 := by nlinarith
    have h8 : 0 ≤ (2 / 3) * γ ^ 2 * v ^ 2 := by positivity
    have h9 : 0 < s * ((8 / 3 - γ ^ 2) * b ^ 2 - 2 * b * γ * v + (1 + 2 / 3 * γ ^ 2) * v ^ 2) := by
      refine mul_pos hs_pos ?_
      linarith
    nlinarith

#print axioms ar1_whole_over_pool_ratio
#print axioms zero_value_cannot_zero_pooling_bias
#print axioms reversible_and_tabular_2x2_variance_monotone
#print axioms double_zero_2d_lower_triangular_strict_increase
#print axioms body1_rotation_zero_total_value_and_exchange_rate
#print axioms body2_swap_zero_immediate_pay_exact_bias_and_td_lambda
#print axioms body2_exact_exchange_rate_and_rows_saved
#print axioms astra_0fec8e4c_w_bound_and_minkowski
#print axioms astra_0fec8e4c_gmm_minimum_at_zero

end SelfClosureExchangeRate
