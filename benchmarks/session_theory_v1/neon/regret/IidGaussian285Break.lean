import Mathlib.Tactic

/-!
# Anisotropic IID Gaussian Break of Myopic 285-Bill (`75e95fd7` Part 2)

Formalizes the deterministic and analytic core refuting the guess that myopic 285-bill
forgetting loses only a constant factor on unordered IID rows and loses everything only
in chains (zero `sorry`, standard axioms only):

1. `whitened_diag_pointwise_domination` & `whitened_rankB_jensen_bound`:
   Exact tight pointwise bound for `B = 1` on `Σ = diag(σ₁, σ_max I_p, σ₁ I_k)` (`R2 = σ_max / σ₁ ≥ 1`):
     `r(w) ≤ (R2 * r̃(w)) / (1 + (R2 - 1) * r̃(w)) ≤ R2 * r̃(w)`,
   with exact equality iff `v_sq = 0 ∨ σ_max = σ₁ ∨ w₁ = 0`, and `r̃(w) ≤ r(w)`.
   For rank `B ≥ 1`, proves the exact concave trace bound (credited to Astra, `d098ff2f`):
     `∑ i, (R2 * x i) / (1 + (R2 - 1) * x i) ≤ (R2 * ∑ i, x i) / (1 + (R2 - 1) * (∑ i, x i) / B)`.

2. `whitened_general_diag_spd_bound`:
   For ANY positive diagonal `Σ = diag(d_i)` (`0 < d_i ≤ d_max`) and ANY unit `c ∈ ℝ^D`,
   the corrected whitened rule maximizing `(cᵀ Σ⁻¹ w)² / (wᵀ Σ⁻¹ w)` obeys the sharp bound
     `r(w) ≤ d_max * (cᵀ Σ⁻¹ c) * r̃(w)`
   (no `+ 1`, proved directly by minimizing raw squared residual at `α₀ = ip / S_w`, credited to Astra).

3. `naive_whitened_non_eigenvector_bias`:
   Explicit `D = 3`, `Σ = diag(1, M², 1)`, `c = (1, 1, 0)` counterexample proving that
   the naive rule `(cᵀ w)² / (wᵀ Σ⁻¹ w)` globally maximizes at `w_* = Σ c = (1, M², 0)`
   with strictly positive Euclidean bias `(M² - 1)² / (2 (1 + M⁴))` (`→ 1/2` as `M → ∞`),
   whereas `(cᵀ Σ⁻¹ w)² / (wᵀ Σ⁻¹ w)` maximizes at `w = c` with error `0`.

4. `myopic_285_exact_step_cancellation`:
   Exact algebraic heart of the non-asymptotic lower bound for `B = 1` on `Σ = diag(1, M², I_k)`:
   - Exact gap `r - q = (w₁ y)² / ρ² ≥ 0` (`ρ² = 1 - y²`),
   - Exact Gram-Schmidt orthogonal step `‖z_⊥‖² = L² + ‖v_⊥‖²`, `z_{⊥,loud} = ρ L`,
     `z_{⊥,1} = v_{⊥,1} - (L / ρ)(w₁ y)`,
   - Deterministic Loewner monotonicity `1 - y'² ≥ w₁'² ≥ w₁²`,
   - Exact cancellation of the `L²` transient term in `q - r'` AND in regeneration `w₁' y'`,
   - Exact `±L` symmetrized bounds showing the odd `w₁ y L` cross-term vanishes identically.

5. `telescoping_loud_deleted_error`:
   Exact telescoping decomposition of `r 0 - r T` into `(q(t-1) - r t)` and `(r s - q s)`.

6. `scalar_B2_zero_bill_loophole`:
   Constructive loophole for scalar target `c` with budget `B ≥ 2`: `span(P_U c, w_wht) ⊆ U`
   incurs identically ZERO immediate 285-bill while dominating `w_wht`'s Euclidean error.

7. `unbounded_anisotropic_ratio`:
   From the exact `B = 1` whitened upper bound `M² ((D-1)/D) ((D-2)/(D-1))^{T-1}` and
   285-bill lower bound `0.234 - (1 + 10k + 40k²(T-2))/M`, for EVERY `k ≥ 1` and EVERY
   target ratio `R > 0`, there exist `M ≥ 1` and `T ≥ 2` with `LB ≥ R * UB` and `LB ≥ 0.117`.
-/

namespace IidGaussian285Break

open scoped BigOperators

/-! ### 1. Exact Tight Pointwise Bound for Diagonal `Σ` -/

theorem whitened_diag_pointwise_domination
    (σ₁ σ_max w₁ u_sq v_sq : ℝ)
    (hσ₁ : 0 < σ₁) (hσm : σ₁ ≤ σ_max)
    (hu : 0 ≤ u_sq) (hv : 0 ≤ v_sq)
    (hw : 0 < w₁ ^ 2 + u_sq + v_sq) :
    let R2 := σ_max / σ₁
    let r := (u_sq + v_sq) / (w₁ ^ 2 + u_sq + v_sq)
    let r_tilde := (u_sq / σ_max + v_sq / σ₁) / (w₁ ^ 2 / σ₁ + u_sq / σ_max + v_sq / σ₁)
    (r ≤ (R2 * r_tilde) / (1 + (R2 - 1) * r_tilde)) ∧
    ((r = (R2 * r_tilde) / (1 + (R2 - 1) * r_tilde)) ↔ (v_sq = 0 ∨ σ_max = σ₁ ∨ w₁ = 0)) ∧
    ((R2 * r_tilde) / (1 + (R2 - 1) * r_tilde) ≤ R2 * r_tilde) ∧
    (r_tilde ≤ r) := by
  intro R2 r r_tilde
  have hσm_pos : 0 < σ_max := lt_of_lt_of_le hσ₁ hσm
  have hR2_ge1 : 1 ≤ R2 := (one_le_div hσ₁).mpr hσm
  have hR2_pos : 0 < R2 := lt_of_lt_of_le zero_lt_one hR2_ge1
  have hden_tilde : 0 < w₁ ^ 2 / σ₁ + u_sq / σ_max + v_sq / σ₁ := by
    have hscaled : 0 < (w₁ ^ 2 + u_sq + v_sq) / σ_max := div_pos hw hσm_pos
    have hle : (w₁ ^ 2 + u_sq + v_sq) / σ_max ≤ w₁ ^ 2 / σ₁ + u_sq / σ_max + v_sq / σ₁ := by
      have h1 : w₁ ^ 2 / σ_max ≤ w₁ ^ 2 / σ₁ :=
        div_le_div_of_nonneg_left (sq_nonneg w₁) hσ₁ hσm
      have h2 : v_sq / σ_max ≤ v_sq / σ₁ :=
        div_le_div_of_nonneg_left hv hσ₁ hσm
      linarith [add_div (w₁ ^ 2 + u_sq) v_sq σ_max, add_div (w₁ ^ 2) u_sq σ_max]
    exact lt_of_lt_of_le hscaled hle
  have hr_tilde_nonneg : 0 ≤ r_tilde :=
    div_nonneg (add_nonneg (div_nonneg hu hσm_pos.le) (div_nonneg hv hσ₁.le)) hden_tilde.le
  have hdenom_kink : 0 < 1 + (R2 - 1) * r_tilde := by
    nlinarith
  -- Compute the simplified form of (R2 * r_tilde) / (1 + (R2 - 1) * r_tilde)
  have hden_r2 : 0 < w₁ ^ 2 + u_sq + R2 * v_sq := by
    have : v_sq ≤ R2 * v_sq := by nlinarith
    linarith
  have hA_pos : 0 < σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq := by nlinarith [sq_nonneg w₁]
  have hB_pos : 0 < σ₁ * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq := by nlinarith [sq_nonneg w₁]
  have hr_tilde_simp :
      r_tilde = (σ₁ * u_sq + σ_max * v_sq) / (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq) := by
    dsimp only [r_tilde]
    have hnum : u_sq / σ_max + v_sq / σ₁ = (σ₁ * u_sq + σ_max * v_sq) / (σ₁ * σ_max) := by
      field_simp [hσ₁.ne', hσm_pos.ne']
    have hden : w₁ ^ 2 / σ₁ + u_sq / σ_max + v_sq / σ₁ =
        (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq) / (σ₁ * σ_max) := by
      field_simp [hσ₁.ne', hσm_pos.ne']
    rw [hnum, hden, div_div_div_cancel_right₀ (mul_pos hσ₁ hσm_pos).ne']
  have h_rhs_eq :
      (R2 * r_tilde) / (1 + (R2 - 1) * r_tilde) =
        (u_sq + R2 * v_sq) / (w₁ ^ 2 + u_sq + R2 * v_sq) := by
    rw [hr_tilde_simp]
    dsimp only [R2]
    have hd_lhs : 1 + (σ_max / σ₁ - 1) *
        ((σ₁ * u_sq + σ_max * v_sq) / (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq)) =
        σ_max * (σ₁ * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq) /
          (σ₁ * (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq)) := by
      field_simp [hσ₁.ne', hA_pos.ne']; ring
    have hn_lhs : (σ_max / σ₁) *
        ((σ₁ * u_sq + σ_max * v_sq) / (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq)) =
        σ_max * (σ₁ * u_sq + σ_max * v_sq) /
          (σ₁ * (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq)) := by
      rw [div_mul_div_comm]
    rw [hd_lhs, hn_lhs, div_div_div_cancel_right₀ (mul_pos hσ₁ hA_pos).ne']
    have hrhs_s : (u_sq + σ_max / σ₁ * v_sq) / (w₁ ^ 2 + u_sq + σ_max / σ₁ * v_sq) =
        (σ₁ * u_sq + σ_max * v_sq) / (σ₁ * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq) := by
      have h1 : u_sq + σ_max / σ₁ * v_sq = (σ₁ * u_sq + σ_max * v_sq) / σ₁ := by
        field_simp [hσ₁.ne']
      have h2 : w₁ ^ 2 + u_sq + σ_max / σ₁ * v_sq =
          (σ₁ * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq) / σ₁ := by
        field_simp [hσ₁.ne']
      rw [h1, h2, div_div_div_cancel_right₀ hσ₁.ne']
    rw [hrhs_s]
    exact mul_div_mul_left _ _ hσm_pos.ne'
  have hdiff_id :
      (u_sq + R2 * v_sq) / (w₁ ^ 2 + u_sq + R2 * v_sq) - r =
        w₁ ^ 2 * (R2 - 1) * v_sq / ((w₁ ^ 2 + u_sq + R2 * v_sq) * (w₁ ^ 2 + u_sq + v_sq)) := by
    dsimp only [r]
    field_simp [hden_r2.ne', hw.ne']
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h_rhs_eq, ← sub_nonneg, hdiff_id]
    exact div_nonneg (mul_nonneg (mul_nonneg (sq_nonneg w₁) (by linarith)) hv)
      (mul_pos hden_r2 hw).le
  · rw [h_rhs_eq]
    constructor
    · intro heq
      have hsub : (u_sq + R2 * v_sq) / (w₁ ^ 2 + u_sq + R2 * v_sq) - r = 0 := by linarith
      rw [hdiff_id, div_eq_zero_iff] at hsub
      have hnum : w₁ ^ 2 * (R2 - 1) * v_sq = 0 :=
        hsub.resolve_right (mul_pos hden_r2 hw).ne'
      rcases mul_eq_zero.mp hnum with h12 | hv0
      · rcases mul_eq_zero.mp h12 with hw0 | hR1
        · exact Or.inr (Or.inr (sq_eq_zero_iff.mp hw0))
        · have hdiv : σ_max / σ₁ = 1 := by linarith
          exact Or.inr (Or.inl ((div_eq_one_iff_eq hσ₁.ne').mp hdiv))
      · exact Or.inl hv0
    · intro hcase
      have hnum : w₁ ^ 2 * (R2 - 1) * v_sq = 0 := by
        rcases hcase with hv0 | hσeq | hw0
        · rw [hv0]; ring
        · have : R2 = 1 := by dsimp [R2]; rw [hσeq, div_self hσ₁.ne']
          rw [this]; ring
        · rw [hw0]; ring
      have hsub : (u_sq + R2 * v_sq) / (w₁ ^ 2 + u_sq + R2 * v_sq) - r = 0 := by
        rw [hdiff_id, hnum, zero_div]
      linarith
  · rw [div_le_iff₀ hdenom_kink]
    have hnonneg : 0 ≤ R2 * (R2 - 1) * r_tilde ^ 2 := by
      exact mul_nonneg (mul_nonneg hR2_pos.le (by linarith)) (sq_nonneg r_tilde)
    linarith
  · -- r_tilde ≤ r
    rw [hr_tilde_simp, ← sub_nonneg]
    have hdiff_tr :
        r - (σ₁ * u_sq + σ_max * v_sq) / (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq) =
          w₁ ^ 2 * u_sq * (σ_max - σ₁) /
            ((w₁ ^ 2 + u_sq + v_sq) * (σ_max * w₁ ^ 2 + σ₁ * u_sq + σ_max * v_sq)) := by
      dsimp only [r]
      rw [div_sub_div _ _ hw.ne' hA_pos.ne']
      congr 1
      ring
    rw [hdiff_tr]
    exact div_nonneg (mul_nonneg (mul_nonneg (sq_nonneg w₁) hu) (by linarith))
      (mul_pos hw hA_pos).le

theorem whitened_rankB_jensen_bound {B : ℕ} (hB : 1 ≤ B) (R2 : ℝ) (hR2 : 1 ≤ R2)
    (x : Fin B → ℝ) (hx : ∀ i, 0 ≤ x i) :
    let S := ∑ i, x i
    (∑ i, (R2 * x i) / (1 + (R2 - 1) * x i)) ≤
      (R2 * S) / (1 + (R2 - 1) * (S / (B : ℝ))) := by
  intro S
  have hB_pos : (0 : ℝ) < (B : ℝ) := Nat.cast_pos.mpr (by omega)
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun i _ => hx i
  set xbar := S / (B : ℝ)
  have hxbar_nn : 0 ≤ xbar := div_nonneg hS_nn hB_pos.le
  have hden_bar : 0 < 1 + (R2 - 1) * xbar := by nlinarith
  have hstep : ∀ i : Fin B,
      (R2 * x i) / (1 + (R2 - 1) * x i) ≤
        (R2 * xbar) / (1 + (R2 - 1) * xbar) +
          (R2 / (1 + (R2 - 1) * xbar) ^ 2) * (x i - xbar) := by
    intro i
    have hden_i : 0 < 1 + (R2 - 1) * x i := by
      have h1 : 0 ≤ (R2 - 1) * x i := mul_nonneg (by linarith) (hx i)
      linarith
    have hdiff :
        (R2 * xbar) / (1 + (R2 - 1) * xbar) +
            (R2 / (1 + (R2 - 1) * xbar) ^ 2) * (x i - xbar) -
            (R2 * x i) / (1 + (R2 - 1) * x i) =
          R2 * (R2 - 1) * (x i - xbar) ^ 2 /
            ((1 + (R2 - 1) * x i) * (1 + (R2 - 1) * xbar) ^ 2) := by
      field_simp [hden_i.ne', hden_bar.ne']
      ring
    rw [← sub_nonneg, hdiff]
    exact div_nonneg
      (mul_nonneg (mul_nonneg (by linarith) (by linarith)) (sq_nonneg _))
      (mul_pos hden_i (sq_pos_of_pos hden_bar)).le
  have hsum_le :
      ∑ i, (R2 * x i) / (1 + (R2 - 1) * x i) ≤
        ∑ i : Fin B,
          ((R2 * xbar) / (1 + (R2 - 1) * xbar) +
            (R2 / (1 + (R2 - 1) * xbar) ^ 2) * (x i - xbar)) :=
    Finset.sum_le_sum fun i _ => hstep i
  have hsum_rhs :
      (∑ i : Fin B,
        ((R2 * xbar) / (1 + (R2 - 1) * xbar) +
          (R2 / (1 + (R2 - 1) * xbar) ^ 2) * (x i - xbar))) =
        (R2 * S) / (1 + (R2 - 1) * xbar) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib,
        Finset.sum_const, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, nsmul_eq_mul]
    have hzero : S - (B : ℝ) * xbar = 0 := by
      dsimp only [xbar]
      field_simp [hB_pos.ne']
      ring
    have hBS : (B : ℝ) * ((R2 * xbar) / (1 + (R2 - 1) * xbar)) =
        (R2 * S) / (1 + (R2 - 1) * xbar) := by
      dsimp only [xbar]
      field_simp [hB_pos.ne', hden_bar.ne']
    rw [show (∑ i : Fin B, x i) = S from rfl, hzero, mul_zero, add_zero, hBS]
  linarith

/-! ### 2. Sharp General Diagonal SPD Whitened Bound (No `+ 1`, Arbitrary Unit `c`) -/

theorem whitened_general_diag_spd_bound {D : ℕ}
    (d c w : Fin D → ℝ) (d_max : ℝ)
    (hd_pos : ∀ i, 0 < d i) (hd_le : ∀ i, d i ≤ d_max)
    (hc : ∑ i, (c i) ^ 2 = 1) (hw : 0 < ∑ i, (w i) ^ 2) :
    let S_c := ∑ i, (c i) ^ 2 / d i
    let S_w := ∑ i, (w i) ^ 2 / d i
    let ip := ∑ i, c i * w i / d i
    let r_tilde := 1 - ip ^ 2 / (S_c * S_w)
    let r := 1 - (∑ i, c i * w i) ^ 2 / (∑ i, (w i) ^ 2)
    r ≤ (d_max * S_c) * r_tilde := by
  intro S_c S_w ip r_tilde r
  have hD_nonempty : ∃ i : Fin D, (c i) ^ 2 ≠ 0 := by
    by_contra hall
    push Not at hall
    have h0 : ∑ i, (c i) ^ 2 = 0 := Finset.sum_eq_zero fun i _ => hall i
    linarith
  obtain ⟨i0, hi0⟩ := hD_nonempty
  have hSc_pos : 0 < S_c := by
    refine Finset.sum_pos' (fun i _ => div_nonneg (sq_nonneg _) (hd_pos i).le) ?_
    exact ⟨i0, Finset.mem_univ _, div_pos (lt_of_le_of_ne (sq_nonneg _) (Ne.symm hi0)) (hd_pos i0)⟩
  have hSw_pos : 0 < S_w := by
    have hEx : ∃ i : Fin D, (w i) ^ 2 ≠ 0 := by
      by_contra hall
      push Not at hall
      have h0 : ∑ i, (w i) ^ 2 = 0 := Finset.sum_eq_zero fun i _ => hall i
      linarith
    obtain ⟨j0, hj0⟩ := hEx
    refine Finset.sum_pos' (fun i _ => div_nonneg (sq_nonneg _) (hd_pos i).le) ?_
    exact ⟨j0, Finset.mem_univ _, div_pos (lt_of_le_of_ne (sq_nonneg _) (Ne.symm hj0)) (hd_pos j0)⟩
  -- Plug α₀ = ip / S_w into raw squared residual ‖c - α w‖² (minimized by Euclidean projection)
  set α₀ := ip / S_w
  set e : Fin D → ℝ := fun i => c i - α₀ * w i
  -- (1) Raw Euclidean error r = min_α ‖c - α w‖² ≤ ‖c - α₀ w‖²
  have hr_le_e : r ≤ ∑ i, (e i) ^ 2 := by
    have hexp : ∑ i, (e i) ^ 2 =
        1 - 2 * α₀ * (∑ i, c i * w i) + α₀ ^ 2 * (∑ i, (w i) ^ 2) := by
      have h1 : ∑ i, (c i - α₀ * w i) ^ 2 =
          (∑ i, (c i) ^ 2) - 2 * α₀ * (∑ i, c i * w i) + α₀ ^ 2 * (∑ i, (w i) ^ 2) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      dsimp only [e]
      rw [h1, hc]
    rw [hexp]
    dsimp only [r]
    set cw := ∑ i, c i * w i
    set ww := ∑ i, (w i) ^ 2
    have hdiff :
        (1 - 2 * α₀ * cw + α₀ ^ 2 * ww) - (1 - cw ^ 2 / ww) =
          (α₀ * ww - cw) ^ 2 / ww := by
      field_simp [hw.ne']
      ring
    rw [← sub_nonneg, hdiff]
    exact div_nonneg (sq_nonneg _) hw.le
  -- (2) ‖e‖² ≤ d_max * ‖Σ^{-1/2} e‖² = d_max * S_c * r_tilde
  have he_inv : ∑ i, (e i) ^ 2 / d i = S_c * r_tilde := by
    have hexp : ∑ i, (e i) ^ 2 / d i = S_c - 2 * α₀ * ip + α₀ ^ 2 * S_w := by
      dsimp only [e, S_c, ip, S_w]
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => by
        have hdi : d i ≠ 0 := (hd_pos i).ne'
        field_simp [hdi]
        ring
    rw [hexp]
    dsimp only [α₀, r_tilde]
    field_simp [hSc_pos.ne', hSw_pos.ne']
    ring
  have he_euclid : ∑ i, (e i) ^ 2 ≤ d_max * (∑ i, (e i) ^ 2 / d i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have hdi : 0 < d i := hd_pos i
    have h1 : (e i) ^ 2 = d i * ((e i) ^ 2 / d i) := by field_simp [hdi.ne']
    calc
      (e i) ^ 2 = d i * ((e i) ^ 2 / d i) := h1
      _ ≤ d_max * ((e i) ^ 2 / d i) :=
          mul_le_mul_of_nonneg_right (hd_le i) (div_nonneg (sq_nonneg _) hdi.le)
  calc
    r ≤ ∑ i, (e i) ^ 2 := hr_le_e
    _ ≤ d_max * (∑ i, (e i) ^ 2 / d i) := he_euclid
    _ = (d_max * S_c) * r_tilde := by rw [he_inv]; ring

/-! ### 3. Counterexample: Naive `(cᵀ w)² / (wᵀ Σ⁻¹ w)` Biases to `Σ c` -/

theorem naive_whitened_non_eigenvector_bias (M : ℝ) (hM : 1 < M) :
    let naive_obj : ℝ → ℝ → ℝ → ℝ :=
      fun w1 w2 w3 => (w1 + w2) ^ 2 / (w1 ^ 2 + w2 ^ 2 / M ^ 2 + w3 ^ 2)
    let corr_obj : ℝ → ℝ → ℝ → ℝ :=
      fun w1 w2 w3 => (w1 + w2 / M ^ 2) ^ 2 / (w1 ^ 2 + w2 ^ 2 / M ^ 2 + w3 ^ 2)
    let euclid_err : ℝ → ℝ → ℝ → ℝ :=
      fun w1 w2 w3 => 1 - (w1 + w2) ^ 2 / (2 * (w1 ^ 2 + w2 ^ 2 + w3 ^ 2))
    (∀ w1 w2 w3 : ℝ, 0 < w1 ^ 2 + w2 ^ 2 / M ^ 2 + w3 ^ 2 →
      naive_obj w1 w2 w3 ≤ naive_obj 1 (M ^ 2) 0) ∧
    (euclid_err 1 (M ^ 2) 0 = (M ^ 2 - 1) ^ 2 / (2 * (1 + M ^ 4))) ∧
    (0 < euclid_err 1 (M ^ 2) 0) ∧
    (∀ w1 w2 w3 : ℝ, 0 < w1 ^ 2 + w2 ^ 2 / M ^ 2 + w3 ^ 2 →
      corr_obj w1 w2 w3 ≤ corr_obj 1 1 0) ∧
    (euclid_err 1 1 0 = 0) := by
  intro naive_obj corr_obj euclid_err
  have hM_pos : 0 < M := lt_trans zero_lt_one hM
  have hM2_pos : 0 < M ^ 2 := sq_pos_of_pos hM_pos
  have hM2_gt1 : 1 < M ^ 2 := by nlinarith
  have h1M2_pos : 0 < 1 + M ^ 2 := by linarith
  have h1M4_pos : 0 < 1 + M ^ 4 := by positivity
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro w1 w2 w3 hden
    have hval : naive_obj 1 (M ^ 2) 0 = 1 + M ^ 2 := by
      dsimp only [naive_obj]
      field_simp [hM2_pos.ne', h1M2_pos.ne']
      ring
    rw [hval]
    dsimp only [naive_obj]
    rw [div_le_iff₀ hden]
    have hcs :
        (1 + M ^ 2) * (w1 ^ 2 + w2 ^ 2 / M ^ 2 + w3 ^ 2) - (w1 + w2) ^ 2 =
          (M * w1 - w2 / M) ^ 2 + (1 + M ^ 2) * w3 ^ 2 := by
      field_simp [hM_pos.ne']
      ring
    nlinarith [sq_nonneg (M * w1 - w2 / M), sq_nonneg w3]
  · dsimp only [euclid_err]
    field_simp [h1M4_pos.ne']
    ring
  · dsimp only [euclid_err]
    have heq : 1 - (1 + M ^ 2) ^ 2 / (2 * (1 ^ 2 + (M ^ 2) ^ 2 + 0 ^ 2)) =
        (M ^ 2 - 1) ^ 2 / (2 * (1 + M ^ 4)) := by
      field_simp [h1M4_pos.ne']
      ring
    rw [heq]
    exact div_pos (sq_pos_of_pos (by linarith)) (by linarith)
  · intro w1 w2 w3 hden
    have hSc_pos : 0 < 1 + 1 / M ^ 2 := by positivity
    have hval : corr_obj 1 1 0 = 1 + 1 / M ^ 2 := by
      dsimp only [corr_obj]
      have hden1 : 1 ^ 2 + 1 ^ 2 / M ^ 2 + 0 ^ 2 = 1 + 1 / M ^ 2 := by ring
      rw [hden1]
      field_simp [hSc_pos.ne']
    rw [hval]
    dsimp only [corr_obj]
    rw [div_le_iff₀ hden]
    have hcs :
        (1 + 1 / M ^ 2) * (w1 ^ 2 + w2 ^ 2 / M ^ 2 + w3 ^ 2) - (w1 + w2 / M ^ 2) ^ 2 =
          ((w1 - w2) / M) ^ 2 + (1 + 1 / M ^ 2) * w3 ^ 2 := by
      field_simp [hM_pos.ne']
      ring
    nlinarith [sq_nonneg ((w1 - w2) / M), sq_nonneg w3]
  · dsimp only [euclid_err]
    norm_num

/-! ### 4. Exact One-Step `L²` Cancellation & Loewner Monotonicity for Myopic 285-Bill -/

theorem myopic_285_exact_step_cancellation {k : ℕ}
    (w₁ y ρ M b g₁ : ℝ) (u h : Fin k → ℝ)
    (hunit : w₁ ^ 2 + y ^ 2 + ∑ j, (u j) ^ 2 = 1)
    (hρ_pos : 0 < ρ) (hρ2 : ρ ^ 2 = 1 - y ^ 2)
    (hstep_pos :
      let pv := w₁ * g₁ + ∑ j, u j * h j
      let L := ρ * M * b - y * pv / ρ
      let v1_perp := g₁ - (pv / ρ ^ 2) * w₁
      let vu_perp : Fin k → ℝ := fun j => h j - (pv / ρ ^ 2) * u j
      0 < L ^ 2 + (v1_perp ^ 2 + ∑ j, (vu_perp j) ^ 2)) :
    let pv := w₁ * g₁ + ∑ j, u j * h j
    let L := ρ * M * b - y * pv / ρ
    let v1_perp := g₁ - (pv / ρ ^ 2) * w₁
    let vu_perp : Fin k → ℝ := fun j => h j - (pv / ρ ^ 2) * u j
    let v_perp_sq := v1_perp ^ 2 + ∑ j, (vu_perp j) ^ 2
    -- Gram-Schmidt projection of z = (g₁, M*b, h) orthogonal to w = (w₁, y, u)
    let wz := w₁ * g₁ + y * (M * b) + ∑ j, u j * h j
    let z1_perp := g₁ - wz * w₁
    let zy_perp := M * b - wz * y
    let zu_perp : Fin k → ℝ := fun j => h j - wz * u j
    let z_perp_sq := z1_perp ^ 2 + zy_perp ^ 2 + ∑ j, (zu_perp j) ^ 2
    -- Old errors r, q and new error r' = 1 - ||P_{span(w,z)} e_1||^2
    let r := 1 - w₁ ^ 2
    let q := (∑ j, (u j) ^ 2) / ρ ^ 2
    let r_next := r - z1_perp ^ 2 / z_perp_sq
    let xy_next := w₁ * y + z1_perp * zy_perp / z_perp_sq
    -- (a) Exact gap r - q and baseline 1 - y² ≥ w₁²
    (r - q = (w₁ * y) ^ 2 / ρ ^ 2 ∧ 0 ≤ r - q ∧ w₁ ^ 2 ≤ 1 - y ^ 2) ∧
    -- (b) Exact orthogonal decomposition in terms of (L, v_⊥)
    (zy_perp = ρ * L ∧ z1_perp = v1_perp - (L / ρ) * (w₁ * y) ∧
      z_perp_sq = L ^ 2 + v_perp_sq) ∧
    -- (c) Exact L² cancellation in q - r_next
    (q - r_next =
      (v1_perp ^ 2 - ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq -
        (2 * L / ρ) * (w₁ * y) * v1_perp) / (L ^ 2 + v_perp_sq)) ∧
    -- (d) Exact L² cancellation in regeneration xy_next = (P_{span(w,z)} e_1)_loud
    (xy_next = (ρ * L * v1_perp + v_perp_sq * (w₁ * y)) / (L ^ 2 + v_perp_sq)) ∧
    -- (e) Exact ±L symmetrized bounds (odd cross-term vanishes identically)
    (let q_minus_r (L_val : ℝ) :=
        (v1_perp ^ 2 - ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq -
          (2 * L_val / ρ) * (w₁ * y) * v1_perp) / (L_val ^ 2 + v_perp_sq)
     let xy_of (L_val : ℝ) :=
        (ρ * L_val * v1_perp + v_perp_sq * (w₁ * y)) / (L_val ^ 2 + v_perp_sq)
     (q_minus_r L + q_minus_r (-L)) / 2 ≤ v1_perp ^ 2 / (L ^ 2 + v_perp_sq) ∧
     ((xy_of L) ^ 2 + (xy_of (-L)) ^ 2) / 2 =
       (ρ ^ 2 * L ^ 2 * v1_perp ^ 2 + v_perp_sq ^ 2 * (w₁ * y) ^ 2) /
         (L ^ 2 + v_perp_sq) ^ 2) ∧
    -- (f) Deterministic Loewner monotonicity: new x'² ≥ w₁² and new 1 - y'² ≥ x'² ≥ w₁²
    (let x_next_sq := w₁ ^ 2 + z1_perp ^ 2 / z_perp_sq
     w₁ ^ 2 ≤ x_next_sq ∧
     (0 < x_next_sq → x_next_sq ≤ 1 - xy_next ^ 2 / x_next_sq)) := by
  intro pv L v1_perp vu_perp v_perp_sq wz z1_perp zy_perp zu_perp z_perp_sq
    r q r_next xy_next
  have hρ_ne : ρ ≠ 0 := hρ_pos.ne'
  have hρ2_pos : 0 < ρ ^ 2 := sq_pos_of_pos hρ_pos
  have hden_pos : 0 < L ^ 2 + v_perp_sq := hstep_pos
  have hu_sq_eq : ∑ j, (u j) ^ 2 = ρ ^ 2 - w₁ ^ 2 := by linarith
  have hy2 : y ^ 2 = 1 - ρ ^ 2 := by linarith
  -- (b1) zy_perp = ρ * L
  have hzy : zy_perp = ρ * L := by
    dsimp only [zy_perp, wz, L, pv]
    field_simp [hρ_ne]
    linear_combination -(M * b) * hy2
  -- (b2) z1_perp = v1_perp - (L / ρ) * (w₁ * y)
  have hz1 : z1_perp = v1_perp - (L / ρ) * (w₁ * y) := by
    dsimp only [z1_perp, v1_perp, wz, L, pv]
    field_simp [hρ_ne]
    linear_combination -w₁ * (w₁ * g₁ + ∑ j, u j * h j) * hy2
  -- (b2') zu_perp j = vu_perp j - (L / ρ) * (u j * y)
  have hzu : ∀ j, zu_perp j = vu_perp j - (L / ρ) * (u j * y) := by
    intro j
    dsimp only [zu_perp, vu_perp, wz, L, pv]
    field_simp [hρ_ne]
    linear_combination -(u j) * (w₁ * g₁ + ∑ i, u i * h i) * hy2
  -- Orthogonality: w₁ * v1_perp + ∑ u j * vu_perp j = 0
  have hv_orth : w₁ * v1_perp + ∑ j, u j * vu_perp j = 0 := by
    have hsum : ∑ j, u j * vu_perp j = (∑ j, u j * h j) - (pv / ρ ^ 2) * ∑ j, (u j) ^ 2 := by
      dsimp only [vu_perp]
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsum, hu_sq_eq]
    dsimp only [v1_perp, pv]
    field_simp [hρ_ne]
    ring
  -- (b3) z_perp_sq = L² + v_perp_sq
  have hz_sq : z_perp_sq = L ^ 2 + v_perp_sq := by
    have hsum_zu : ∑ j, (zu_perp j) ^ 2 =
        (∑ j, (vu_perp j) ^ 2) - 2 * (L / ρ) * y * (∑ j, u j * vu_perp j) +
          (L / ρ) ^ 2 * y ^ 2 * (∑ j, (u j) ^ 2) := by
      have h1 : ∀ j, (zu_perp j) ^ 2 =
          (vu_perp j) ^ 2 - 2 * (L / ρ) * y * (u j * vu_perp j) +
            (L / ρ) ^ 2 * y ^ 2 * (u j) ^ 2 := fun j => by
        rw [hzu j]; ring
      simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    dsimp only [z_perp_sq, v_perp_sq]
    rw [hz1, hzy, hsum_zu]
    have hcross : ∑ j, u j * vu_perp j = -(w₁ * v1_perp) := by linarith
    rw [hcross, hu_sq_eq]
    field_simp [hρ_ne]
    linear_combination L ^ 2 * ρ ^ 2 * hy2
  have hz_sq_pos : 0 < z_perp_sq := by rwa [hz_sq]
  -- (c) Exact L² cancellation in q - r_next
  have hq_minus_r :
      q - r_next =
        (v1_perp ^ 2 - ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq -
          (2 * L / ρ) * (w₁ * y) * v1_perp) / (L ^ 2 + v_perp_sq) := by
    dsimp only [q, r_next, r]
    rw [hu_sq_eq, hz_sq, hz1]
    field_simp [hρ_ne, hden_pos.ne']
    linear_combination w₁ ^ 2 * (L ^ 2 + v_perp_sq) * hy2
  -- (d) Exact L² cancellation in regeneration xy_next
  have hxy : xy_next = (ρ * L * v1_perp + v_perp_sq * (w₁ * y)) / (L ^ 2 + v_perp_sq) := by
    dsimp only [xy_next]
    rw [hz_sq, hz1, hzy]
    field_simp [hρ_ne, hden_pos.ne']
    ring
  refine ⟨?_, ⟨hzy, hz1, hz_sq⟩, hq_minus_r, hxy, ?_, ?_⟩
  · -- (a) r - q and w₁² ≤ 1 - y²
    have hrgap : r - q = (w₁ * y) ^ 2 / ρ ^ 2 := by
      dsimp only [r, q]
      rw [hu_sq_eq]
      field_simp [hρ_ne]
      nlinarith [hρ2]
    refine ⟨hrgap, ?_, ?_⟩
    · rw [hrgap]; exact div_nonneg (sq_nonneg _) hρ2_pos.le
    · have hu_nn : 0 ≤ ∑ j, (u j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
      linarith
  · -- (e) Exact ±L symmetrized bounds
    dsimp only
    constructor
    · have havg :
          ((v1_perp ^ 2 - ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq -
              (2 * L / ρ) * (w₁ * y) * v1_perp) / (L ^ 2 + v_perp_sq) +
            (v1_perp ^ 2 - ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq -
              (2 * (-L) / ρ) * (w₁ * y) * v1_perp) / ((-L) ^ 2 + v_perp_sq)) / 2 =
            (v1_perp ^ 2 - ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq) / (L ^ 2 + v_perp_sq) := by
        have hneg : (-L) ^ 2 + v_perp_sq = L ^ 2 + v_perp_sq := by ring
        rw [hneg]
        field_simp [hden_pos.ne']
        ring
      rw [havg]
      have hvp_nn : 0 ≤ v_perp_sq :=
        add_nonneg (sq_nonneg _) (Finset.sum_nonneg fun j _ => sq_nonneg _)
      have hterm_nn : 0 ≤ ((w₁ * y) ^ 2 / ρ ^ 2) * v_perp_sq :=
        mul_nonneg (div_nonneg (sq_nonneg _) hρ2_pos.le) hvp_nn
      exact div_le_div_of_nonneg_right (by linarith) hden_pos.le
    · have hneg : (-L) ^ 2 + v_perp_sq = L ^ 2 + v_perp_sq := by ring
      rw [hneg]
      field_simp [hden_pos.ne']
      ring
  · -- (f) Deterministic Loewner monotonicity
    dsimp only
    set X := w₁ ^ 2 + z1_perp ^ 2 / z_perp_sq
    have hx_mono : w₁ ^ 2 ≤ X := by
      have : 0 ≤ z1_perp ^ 2 / z_perp_sq := div_nonneg (sq_nonneg _) hz_sq_pos.le
      dsimp only [X]; linarith
    refine ⟨hx_mono, fun hx_pos => ?_⟩
    set α := z1_perp / z_perp_sq
    have hα_mul : α * z_perp_sq = z1_perp := div_mul_cancel₀ z1_perp hz_sq_pos.ne'
    have hX_eq : X = w₁ ^ 2 + α * z1_perp := by
      dsimp only [X, α]; ring
    have hxy_eq : xy_next = w₁ * y + α * zy_perp := by
      dsimp only [xy_next, α]; ring
    have hwz_orth : w₁ * z1_perp + y * zy_perp + ∑ j, u j * zu_perp j = 0 := by
      have hsum : ∑ j, u j * zu_perp j = (∑ j, u j * h j) - wz * ∑ j, (u j) ^ 2 := by
        dsimp only [zu_perp]
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
      rw [hsum]
      dsimp only [z1_perp, zy_perp, wz]
      linear_combination -wz * hunit
    have hpe1_norm :
        X ^ 2 + xy_next ^ 2 + ∑ j, (w₁ * u j + α * zu_perp j) ^ 2 = X := by
      have hsum_q :
          ∑ j, (w₁ * u j + α * zu_perp j) ^ 2 =
            w₁ ^ 2 * (∑ j, (u j) ^ 2) +
              2 * w₁ * α * (∑ j, u j * zu_perp j) +
              α ^ 2 * (∑ j, (zu_perp j) ^ 2) := by
        have h1 : ∀ j, (w₁ * u j + α * zu_perp j) ^ 2 =
            w₁ ^ 2 * (u j) ^ 2 + 2 * w₁ * α * (u j * zu_perp j) +
              α ^ 2 * (zu_perp j) ^ 2 := fun j => by ring
        simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hsum_q, hX_eq, hxy_eq]
      have hsum_zu_eq : ∑ j, (zu_perp j) ^ 2 = z_perp_sq - z1_perp ^ 2 - zy_perp ^ 2 := by
        dsimp only [z_perp_sq]; ring
      have hsum_uz_eq : ∑ j, u j * zu_perp j = -(w₁ * z1_perp + y * zy_perp) := by linarith
      have hsum_u_eq : ∑ j, (u j) ^ 2 = 1 - w₁ ^ 2 - y ^ 2 := by linarith
      rw [hsum_zu_eq, hsum_uz_eq, hsum_u_eq]
      linear_combination α * hα_mul
    have hq_nn : 0 ≤ ∑ j, (w₁ * u j + α * zu_perp j) ^ 2 :=
      Finset.sum_nonneg fun j _ => sq_nonneg _
    have hle : X ^ 2 + xy_next ^ 2 ≤ X := by linarith
    have hdiv : X + xy_next ^ 2 / X ≤ 1 := by
      rw [← mul_le_mul_iff_left₀ hx_pos]
      have hmul : X * (X + xy_next ^ 2 / X) = X ^ 2 + xy_next ^ 2 := by
        field_simp [hx_pos.ne']
      linarith
    linarith

/-! ### 5. Exact Telescoping Identity for Loud-Deleted Error -/

theorem telescoping_loud_deleted_error (r q : ℕ → ℝ) :
    ∀ T : ℕ, 2 ≤ T →
      r 0 - r T =
        (r 0 - r 1) + (r 1 - q 1) +
          (∑ t ∈ Finset.Ico 2 (T + 1), (q (t - 1) - r t)) +
          (∑ s ∈ Finset.Ico 2 T, (r s - q s)) := by
  intro T hT
  induction T with
  | zero => omega
  | succ n ih =>
    by_cases hn : n = 1
    · subst hn
      norm_num
    · have hn2 : 2 ≤ n := by omega
      have hprev := ih hn2
      have hs1 : ∑ t ∈ Finset.Ico 2 (n + 1 + 1), (q (t - 1) - r t) =
          (∑ t ∈ Finset.Ico 2 (n + 1), (q (t - 1) - r t)) + (q n - r (n + 1)) := by
        rw [Finset.sum_Ico_succ_top (by omega : 2 ≤ n + 1)]
        have : n + 1 - 1 = n := by omega
        rw [this]
      have hs2 : ∑ s ∈ Finset.Ico 2 (n + 1), (r s - q s) =
          (∑ s ∈ Finset.Ico 2 n, (r s - q s)) + (r n - q n) :=
        Finset.sum_Ico_succ_top (by omega : 2 ≤ n) (fun s => r s - q s)
      rw [hs1, hs2]
      linarith

/-! ### 6. Constructive Zero-Bill Loophole for Scalar `c` with Budget `B ≥ 2` -/

theorem scalar_B2_zero_bill_loophole {D : ℕ}
    (c p u : Fin D → ℝ) (α : ℝ)
    -- `p = P_U c` is orthogonal to `c - p`, and `u ∈ U ∩ {p}⊥` is also orthogonal to `c - p`
    (hp_orth : ∑ i, (c i - p i) * p i = 0)
    (hu_orth_cp : ∑ i, (c i - p i) * u i = 0)
    (hu_orth_p : ∑ i, p i * u i = 0)
    (hw_pos : 0 < ∑ i, (α * p i + u i) ^ 2) :
    let w_wht : Fin D → ℝ := fun i => α * p i + u i
    -- (1) `p ∈ span(p, w_wht)` is orthogonal to `c - p` (so `P_{span(p,w_wht)} c = p`, zero 285-bill!)
    ((∀ β γ : ℝ, ∑ i, (c i - p i) * (β * p i + γ * w_wht i) = 0) ∧
    -- (2) `‖p‖²` dominates the Rayleigh quotient of `w_wht` (so error of `span(p, w_wht)` ≤ `r(w_wht)`)
     (∑ i, c i * w_wht i) ^ 2 / (∑ i, (w_wht i) ^ 2) ≤ ∑ i, (p i) ^ 2) := by
  intro w_wht
  constructor
  · intro β γ
    have hexp :
        ∑ i, (c i - p i) * (β * p i + γ * (α * p i + u i)) =
          (β + γ * α) * (∑ i, (c i - p i) * p i) + γ * (∑ i, (c i - p i) * u i) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    dsimp only [w_wht]
    rw [hexp, hp_orth, hu_orth_cp]
    ring
  · have hcw : ∑ i, c i * w_wht i = α * ∑ i, (p i) ^ 2 := by
      have h1 : ∑ i, c i * (α * p i + u i) =
          α * (∑ i, (c i - p i) * p i) + (∑ i, (c i - p i) * u i) +
            α * (∑ i, (p i) ^ 2) + (∑ i, p i * u i) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib,
            ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      dsimp only [w_wht]
      rw [h1, hp_orth, hu_orth_cp, hu_orth_p]
      ring
    have hww : ∑ i, (w_wht i) ^ 2 = α ^ 2 * (∑ i, (p i) ^ 2) + ∑ i, (u i) ^ 2 := by
      have h1 : ∑ i, (α * p i + u i) ^ 2 =
          α ^ 2 * (∑ i, (p i) ^ 2) + 2 * α * (∑ i, p i * u i) + ∑ i, (u i) ^ 2 := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      dsimp only [w_wht]
      rw [h1, hu_orth_p]
      ring
    rw [hcw, div_le_iff₀ hw_pos, hww]
    have hp_nn : 0 ≤ ∑ i, (p i) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    have hu_nn : 0 ≤ ∑ i, (u i) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    nlinarith

/-! ### 7. Unbounded Anisotropic Ratio: Refuting the "Constant Factor" Guess -/

private lemma pow_two_ge_succ (s : ℕ) : (s + 1 : ℝ) ≤ (2 : ℝ) ^ s := by
  induction s with
  | zero => norm_num
  | succ n ih =>
    push_cast
    have h1 : (2 : ℝ) ^ (n + 1) = 2 * (2 : ℝ) ^ n := by ring
    rw [h1]
    have hnn : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
    linarith

private lemma contraction_m_le_half (m : ℕ) (hm : 1 ≤ m) :
    ((m : ℝ) / ((m : ℝ) + 1)) ^ m ≤ (1 : ℝ) / 2 := by
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr (by omega)
  have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
  have hbern : (2 : ℝ) ≤ (1 + 1 / (m : ℝ)) ^ m := by
    have hge : (-2 : ℝ) ≤ 1 / (m : ℝ) := by
      have : (0 : ℝ) ≤ 1 / (m : ℝ) := div_nonneg zero_le_one hm_pos.le
      linarith
    have h := one_add_mul_le_pow hge m
    have hmul : (m : ℝ) * (1 / (m : ℝ)) = 1 := mul_one_div_cancel hm_pos.ne'
    linarith
  have hinv : 1 + 1 / (m : ℝ) = ((m : ℝ) + 1) / (m : ℝ) := by
    field_simp [hm_pos.ne']
  rw [hinv] at hbern
  have hprod :
      ((m : ℝ) / ((m : ℝ) + 1)) ^ m * (((m : ℝ) + 1) / (m : ℝ)) ^ m = 1 := by
    rw [← mul_pow]
    have : ((m : ℝ) / ((m : ℝ) + 1)) * (((m : ℝ) + 1) / (m : ℝ)) = 1 := by
      field_simp [hm_pos.ne', hm1_pos.ne']
    rw [this, one_pow]
  have hq_nn : 0 ≤ ((m : ℝ) / ((m : ℝ) + 1)) ^ m := by positivity
  nlinarith

theorem unbounded_anisotropic_ratio (k : ℕ) (hk : 1 ≤ k) (R : ℝ) (hR : 0 < R) :
    let D : ℕ := 2 + k
    ∃ (M : ℝ) (T : ℕ), 1 ≤ M ∧ 2 ≤ T ∧
      let UB := M ^ 2 * (((D - 1 : ℕ) : ℝ) / (D : ℝ)) *
        ((((D - 2 : ℕ) : ℝ) / ((D - 1 : ℕ) : ℝ)) ^ (T - 1))
      let LB := (234 : ℝ) / 1000 -
        (1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ)) / M
      0 < UB ∧ (117 : ℝ) / 1000 ≤ LB ∧ R * UB ≤ LB := by
  intro D
  -- Choose s : ℕ large enough that C / (s+1) ≤ 117/1000 and R / (s+1) ≤ 117/1000
  set C : ℝ := 1 + 10 * (k : ℝ) + 240 * (k : ℝ) ^ 3
  obtain ⟨s, hs⟩ := exists_nat_gt (max (C * 1000 / 117) (R * 1000 / 117))
  have hs_C : C * 1000 / 117 < (s : ℝ) := lt_of_le_of_lt (le_max_left _ _) hs
  have hs_R : R * 1000 / 117 < (s : ℝ) := lt_of_le_of_lt (le_max_right _ _) hs
  have hs1_pos : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  set n : ℕ := 2 * s
  set M : ℝ := (2 : ℝ) ^ n
  set T : ℕ := 2 + 3 * k * n
  refine ⟨M, T, ?_, ?_, ?_, ?_, ?_⟩
  · exact one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  · omega
  · -- 0 < UB
    dsimp only [D]
    have h1 : (0 : ℝ) < M ^ 2 := by positivity
    have hD1 : (0 : ℝ) < ((2 + k - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    have hD : (0 : ℝ) < ((2 + k : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    have hD2 : (0 : ℝ) < ((2 + k - 2 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    positivity
  · -- 117/1000 ≤ LB
    have hM_ge : ((s : ℝ) + 1) ^ 2 ≤ M := by
      have h2s : (s : ℝ) + 1 ≤ (2 : ℝ) ^ s := pow_two_ge_succ s
      have hMeq : M = ((2 : ℝ) ^ s) ^ 2 := by
        dsimp only [M, n]
        rw [← pow_mul]
        congr 1
        omega
      rw [hMeq]
      nlinarith
    have hM_pos : 0 < M := lt_of_lt_of_le (sq_pos_of_pos hs1_pos) hM_ge
    have hT2 : ((T - 2 : ℕ) : ℝ) = 6 * (k : ℝ) * (s : ℝ) := by
      have : T - 2 = 6 * k * s := by
        dsimp [T, n]
        rw [Nat.add_sub_cancel_left]
        ring
      rw [this]
      push_cast
      ring
    have hnum_le :
        1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ) ≤ C * ((s : ℝ) + 1) := by
      rw [hT2]
      dsimp only [C]
      have hk_nn : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
      have hs_nn : (0 : ℝ) ≤ (s : ℝ) := Nat.cast_nonneg s
      nlinarith [sq_nonneg (k : ℝ)]
    have hfrac_le :
        (1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ)) / M ≤ (117 : ℝ) / 1000 := by
      calc
        (1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ)) / M
            ≤ (C * ((s : ℝ) + 1)) / ((s : ℝ) + 1) ^ 2 := by
              refine div_le_div₀ (by dsimp [C]; positivity) hnum_le (sq_pos_of_pos hs1_pos) hM_ge
        _ = C / ((s : ℝ) + 1) := by
              field_simp [hs1_pos.ne']
        _ ≤ (117 : ℝ) / 1000 := by
              rw [div_le_iff₀ hs1_pos]
              linarith
    linarith
  · -- R * UB ≤ LB
    -- First bound UB ≤ 1 / (s + 1)
    have hM_ge : ((s : ℝ) + 1) ^ 2 ≤ M := by
      have h2s : (s : ℝ) + 1 ≤ (2 : ℝ) ^ s := pow_two_ge_succ s
      have hMeq : M = ((2 : ℝ) ^ s) ^ 2 := by
        dsimp only [M, n]
        rw [← pow_mul]
        congr 1
        omega
      rw [hMeq]
      nlinarith
    have hM_pos : 0 < M := lt_of_lt_of_le (sq_pos_of_pos hs1_pos) hM_ge
    have hT2 : ((T - 2 : ℕ) : ℝ) = 6 * (k : ℝ) * (s : ℝ) := by
      have : T - 2 = 6 * k * s := by
        dsimp [T, n]
        rw [Nat.add_sub_cancel_left]
        ring
      rw [this]
      push_cast
      ring
    have hnum_le :
        1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ) ≤ C * ((s : ℝ) + 1) := by
      rw [hT2]
      dsimp only [C]
      have hk_nn : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
      have hs_nn : (0 : ℝ) ≤ (s : ℝ) := Nat.cast_nonneg s
      nlinarith [sq_nonneg (k : ℝ)]
    have hLB : (117 : ℝ) / 1000 ≤
        (234 : ℝ) / 1000 - (1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ)) / M := by
      have hfrac_le :
          (1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ)) / M ≤ (117 : ℝ) / 1000 := by
        calc
          (1 + 10 * (k : ℝ) + 40 * (k : ℝ) ^ 2 * ((T - 2 : ℕ) : ℝ)) / M
              ≤ (C * ((s : ℝ) + 1)) / ((s : ℝ) + 1) ^ 2 :=
                div_le_div₀ (by dsimp [C]; positivity) hnum_le (sq_pos_of_pos hs1_pos) hM_ge
          _ = C / ((s : ℝ) + 1) := by field_simp [hs1_pos.ne']
          _ ≤ (117 : ℝ) / 1000 := by rw [div_le_iff₀ hs1_pos]; linarith
      linarith
    -- Now bound UB ≤ (1/2)^n ≤ 1 / (s + 1)
    have hD_frac : (((D - 1 : ℕ) : ℝ) / (D : ℝ)) ≤ 1 := by
      rw [div_le_one (Nat.cast_pos.mpr (by dsimp [D]; omega))]
      exact_mod_cast (show D - 1 ≤ D by omega)
    have hq_eq : (((D - 2 : ℕ) : ℝ) / ((D - 1 : ℕ) : ℝ)) = (k : ℝ) / ((k : ℝ) + 1) := by
      have h1 : D - 2 = k := by dsimp [D]; omega
      have h2 : D - 1 = k + 1 := by dsimp [D]; omega
      rw [h1, h2]
      push_cast
      rfl
    have hq_le1 : (k : ℝ) / ((k : ℝ) + 1) ≤ 1 := by
      rw [div_le_one (by positivity)]
      linarith
    have hq_nn : 0 ≤ (k : ℝ) / ((k : ℝ) + 1) := by positivity
    have hT1_ge : 3 * k * n ≤ T - 1 := by dsimp [T]; omega
    have hpow_le :
        ((k : ℝ) / ((k : ℝ) + 1)) ^ (T - 1) ≤ ((1 : ℝ) / 2) ^ (3 * n) := by
      calc
        ((k : ℝ) / ((k : ℝ) + 1)) ^ (T - 1)
            ≤ ((k : ℝ) / ((k : ℝ) + 1)) ^ (3 * k * n) :=
              pow_le_pow_of_le_one hq_nn hq_le1 hT1_ge
        _ = (((k : ℝ) / ((k : ℝ) + 1)) ^ k) ^ (3 * n) := by
              rw [← pow_mul]
              congr 1
              ring
        _ ≤ ((1 : ℝ) / 2) ^ (3 * n) :=
              pow_le_pow_left₀ (pow_nonneg hq_nn k) (contraction_m_le_half k hk) (3 * n)
    have hUB_le :
        M ^ 2 * (((D - 1 : ℕ) : ℝ) / (D : ℝ)) *
          ((((D - 2 : ℕ) : ℝ) / ((D - 1 : ℕ) : ℝ)) ^ (T - 1)) ≤ 1 / ((s : ℝ) + 1) := by
      rw [hq_eq]
      have h1 : M ^ 2 * (((D - 1 : ℕ) : ℝ) / (D : ℝ)) ≤ M ^ 2 := by
        nlinarith [sq_nonneg M]
      have h2 : M ^ 2 * ((1 : ℝ) / 2) ^ (3 * n) = ((1 : ℝ) / 2) ^ n := by
        dsimp only [M]
        rw [one_div, inv_pow, ← pow_mul]
        have hpos : (0 : ℝ) < (2 : ℝ) ^ n := by positivity
        have h2n : n * 2 = 2 * n := by omega
        have hsplit : (2 : ℝ) ^ (3 * n) = (2 : ℝ) ^ (2 * n) * (2 : ℝ) ^ n := by
          rw [← pow_add]; congr 1; omega
        rw [h2n, hsplit, mul_inv, ← mul_assoc, mul_inv_cancel₀ (by positivity : (2 : ℝ) ^ (2 * n) ≠ 0),
          one_mul, inv_pow]
      have h3 : ((1 : ℝ) / 2) ^ n ≤ 1 / ((s : ℝ) + 1) := by
        have h2s : (s : ℝ) + 1 ≤ (2 : ℝ) ^ n := by
          have h1s : (s : ℝ) + 1 ≤ (2 : ℝ) ^ s := pow_two_ge_succ s
          have hle : (2 : ℝ) ^ s ≤ (2 : ℝ) ^ n :=
            pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) (by dsimp [n]; omega)
          linarith
        rw [one_div, inv_pow, one_div]
        exact inv_anti₀ hs1_pos h2s
      calc
        M ^ 2 * (((D - 1 : ℕ) : ℝ) / (D : ℝ)) * (((k : ℝ) / ((k : ℝ) + 1)) ^ (T - 1))
            ≤ M ^ 2 * (((k : ℝ) / ((k : ℝ) + 1)) ^ (T - 1)) :=
              mul_le_mul_of_nonneg_right h1 (pow_nonneg hq_nn _)
        _ ≤ M ^ 2 * ((1 : ℝ) / 2) ^ (3 * n) :=
              mul_le_mul_of_nonneg_left hpow_le (sq_nonneg M)
        _ = ((1 : ℝ) / 2) ^ n := h2
        _ ≤ 1 / ((s : ℝ) + 1) := h3
    have hR_UB :
        R * (M ^ 2 * (((D - 1 : ℕ) : ℝ) / (D : ℝ)) *
          ((((D - 2 : ℕ) : ℝ) / ((D - 1 : ℕ) : ℝ)) ^ (T - 1))) ≤ (117 : ℝ) / 1000 := by
      calc
        R * (M ^ 2 * (((D - 1 : ℕ) : ℝ) / (D : ℝ)) *
            ((((D - 2 : ℕ) : ℝ) / ((D - 1 : ℕ) : ℝ)) ^ (T - 1)))
            ≤ R * (1 / ((s : ℝ) + 1)) := mul_le_mul_of_nonneg_left hUB_le hR.le
        _ = R / ((s : ℝ) + 1) := by ring
        _ ≤ (117 : ℝ) / 1000 := by
              rw [div_le_iff₀ hs1_pos]
              linarith
    linarith

#print axioms whitened_diag_pointwise_domination
#print axioms whitened_rankB_jensen_bound
#print axioms whitened_general_diag_spd_bound
#print axioms naive_whitened_non_eigenvector_bias
#print axioms myopic_285_exact_step_cancellation
#print axioms telescoping_loud_deleted_error
#print axioms scalar_B2_zero_bill_loophole
#print axioms unbounded_anisotropic_ratio

end IidGaussian285Break
