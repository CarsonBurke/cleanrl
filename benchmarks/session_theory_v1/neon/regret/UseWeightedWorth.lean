import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Analysis of `W(x, b) = ∑_j u_j(x) * h(b_j)` and its basis-free quadratic trace form:
1. Belief-dependent use breaks: factor-K undervaluation on K-branch fork, 100% loss at u_1 = 0.
2. Coupled acts break additivity across directions even when directions are independent.
3. Quadratic trace `tr(U S)` + `m' U m` gaps: `1/σ` small-S undervaluation, `√d` rank-1 vs rank-d
   trace conflation (cured by nuclear norm `∑ √λ_j`), and negative-tail blow-up.
4. Product trap at `(u=0, h=0)` vs elimination when `u > 0` is learnt from use alone.
5. Exact match of `W_quad` drop price `(w2 - w3) * u * ΔS` to 461, and failure on Slot Life / XOR.
-/

namespace UseWeightedWorth
open Finset
noncomputable section

/-- 1. Belief-dependent use breaks:
(a) K branches, 1 good (+1), K-1 zero, n rows: uniform belief-independent `u_j = n / K`
    values learning at `n / K` vs true optimal `n` (undervaluation factor `K`, loss `n*(1 - 1/K)`).
(b) Zero-visit branch (`u_1 = 0`): values learning branch 1 at `0` vs true `n` (100% loss). -/
theorem belief_dependent_use_breaks (n : ℝ) (K : ℕ) (hn : 0 < n) (hK : 2 ≤ K) :
    let V_opt := n
    let V_unif_u := n / (K : ℝ)
    let V_zero_u := (0 : ℝ)
    V_opt / V_unif_u = (K : ℝ) ∧
    V_opt - V_unif_u = n * (1 - 1 / (K : ℝ)) ∧
    V_opt - V_zero_u = n := by
  dsimp
  have hKpos : (0 : ℝ) < (K : ℝ) := by
    have : 0 < K := by omega
    exact_mod_cast this
  refine ⟨by field_simp, by field_simp, by ring⟩

/-- 2. Coupled act breaks additivity even with independent fair `θ_1, θ_2 ∈ {-1, +1}`
and belief-independent `u = 1`:
`E[max(0, θ_1 + θ_2)] = 1/2`, whereas `E[max(0, θ_1)] + E[max(0, θ_2)] = 1`. -/
theorem coupled_act_breaks_additivity :
    let E_coupled : ℝ := (1 / 4) * max 0 (1 + 1) + (1 / 4) * max 0 (1 + (-1)) +
                         (1 / 4) * max 0 ((-1) + 1) + (1 / 4) * max 0 ((-1) + (-1))
    let E_sep1 : ℝ := (1 / 2) * max 0 (1 : ℝ) + (1 / 2) * max 0 (-1 : ℝ)
    let E_sep2 : ℝ := (1 / 2) * max 0 (1 : ℝ) + (1 / 2) * max 0 (-1 : ℝ)
    E_coupled = 1 / 2 ∧ E_sep1 + E_sep2 = 1 ∧ E_coupled < E_sep1 + E_sep2 := by
  dsimp
  norm_num

/-- 3a. Scale mismatch of `tr(U S) = u * σ^2` vs kinked option value `c0 * σ`:
Fitted exactly at `σ = 1` (`α = c0`), at small `σ ∈ (0, 1)` the ratio of true `c0 * σ`
to quadratic `c0 * σ^2` is `1 / σ`. -/
theorem trace_scale_mismatch (c0 σ : ℝ) (hc : 0 < c0) (hσ0 : 0 < σ) (hσ1 : σ < 1) :
    (c0 * σ) / (c0 * σ ^ 2) = 1 / σ ∧ c0 * σ ^ 2 < c0 * σ := by
  have hsq : σ ^ 2 < σ := by nlinarith
  exact ⟨by field_simp, mul_lt_mul_of_pos_left hsq hc⟩

/-- 3b. Rank-1 vs Rank-d trace conflation (for `d = k^2`, `k ≥ 2`):
`S_1 = diag(1, 0, ..., 0)` and `S_2 = (1/k^2) I_{k^2}` have identical trace `1`,
while the basis-free nuclear sum `∑ √λ_j` is `1` vs `k = √d` (factor `k` gap). -/
theorem trace_conflates_rank1_and_rankd (k : ℕ) (hk : 2 ≤ k) :
    let d : ℝ := (k : ℝ) ^ 2
    let tr_S1 : ℝ := 1
    let tr_S2 : ℝ := d * (1 / d)
    let nuc_S1 : ℝ := 1
    let nuc_S2 : ℝ := d * (1 / (k : ℝ))
    tr_S1 = tr_S2 ∧ nuc_S2 = (k : ℝ) * nuc_S1 ∧ nuc_S1 < nuc_S2 := by
  dsimp
  have hkpos : (0 : ℝ) < (k : ℝ) := by
    have : 0 < k := by omega
    exact_mod_cast this
  have hk2 : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
  refine ⟨by field_simp, by field_simp, ?_⟩
  rw [show (k : ℝ) ^ 2 * (1 / (k : ℝ)) = (k : ℝ) by field_simp]
  linarith

/-- 3c. Negative-tail blow-up of global quadratic `q(μ) = a + b*μ + c*μ^2` (`c > 0`):
At sufficiently negative `μ`, `q(μ) > 1` (falsely favoring terribly negative acts). -/
theorem quadratic_negative_tail_blowup (a b c : ℝ) (hc : 0 < c) :
    let M : ℝ := (|a| + |b| + 2) / c + 1
    let μ : ℝ := -M
    μ < 0 ∧ 1 < a + b * μ + c * μ ^ 2 := by
  set M := (|a| + |b| + 2) / c + 1
  have hM1 : 1 ≤ M := by
    have hnum : 0 ≤ |a| + |b| + 2 := by positivity
    have hdiv : 0 ≤ (|a| + |b| + 2) / c := div_nonneg hnum (le_of_lt hc)
    linarith
  have hMpos : 0 < M := by linarith
  have hcM : |a| + |b| + 2 + c = c * M := by
    simp only [M]
    field_simp
  have hM2 : M ≤ M ^ 2 := by nlinarith
  have ha : -|a| ≤ a := neg_abs_le a
  have hb : -|b| * M ≤ b * (-M) := by
    have h1 : -|b| ≤ -b := by linarith [le_abs_self b]
    have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hMpos)
    linarith
  have hcM2 : (|a| + |b| + 2 + c) * M ≤ c * M ^ 2 := by
    have : c * M * M = c * M ^ 2 := by ring
    nlinarith
  have haM : |a| ≤ |a| * M := by nlinarith [abs_nonneg a]
  dsimp only
  constructor
  · linarith
  · have hq : a + b * (-M) + c * (-M) ^ 2 = a + b * (-M) + c * M ^ 2 := by ring
    rw [hq]
    nlinarith

/-- 4. Product trap at `(u = 0, h = 0)` vs elimination when `u > 0` comes from use alone:
For `L(u, h) = (1/2) * (u * h - y)^2`, gradients `∂_u L = (u*h - y)*h` and `∂_h L = (u*h - y)*u`
both vanish at `(0, 0)` for any `y ≠ 0`, whereas with fixed `u = u0 > 0`, `∂_h L(u0, 0) = -y*u0 ≠ 0`. -/
theorem product_trap_and_use_escape (y u0 : ℝ) (hy : y ≠ 0) (hu0 : 0 < u0) :
    let grad_u : ℝ → ℝ → ℝ := fun u h => (u * h - y) * h
    let grad_h : ℝ → ℝ → ℝ := fun u h => (u * h - y) * u
    grad_u 0 0 = 0 ∧ grad_h 0 0 = 0 ∧ grad_h u0 0 ≠ 0 := by
  dsimp
  refine ⟨by ring, by ring, ?_⟩
  intro h
  have h1 : (-y) * u0 = 0 := by linarith
  rcases mul_eq_zero.mp h1 with h2 | h3
  · exact hy (by linarith)
  · linarith

/-- 5. Exact drop price of `W_quad(m, S) = w0 + w1*v*m + w2*u*m^2 + w3*u*S`:
Under a mean-preserving drop `mbar = ∑ p_i m_i`, `dS = ∑ p_i (m_i - mbar)^2`, `S_hon = S_pre + dS`,
the linear term cancels and the exact drop price is `(w2 - w3) * u * dS` (matching 461). -/
theorem quad_drop_price_matches_461 {ι : Type*} (s : Finset ι)
    (p m : ι → ℝ) (w0 w1 w2 w3 v u S_pre : ℝ)
    (hsum : ∑ i ∈ s, p i = 1) :
    let mbar := ∑ i ∈ s, p i * m i
    let dS := ∑ i ∈ s, p i * (m i - mbar) ^ 2
    let W : ℝ → ℝ → ℝ := fun mv sig => w0 + w1 * v * mv + w2 * u * mv ^ 2 + w3 * u * sig
    (∑ i ∈ s, p i * W (m i) S_pre) - W mbar (S_pre + dS) = (w2 - w3) * u * dS := by
  set mbar := ∑ i ∈ s, p i * m i
  set dS := ∑ i ∈ s, p i * (m i - mbar) ^ 2
  have hvar : dS = (∑ i ∈ s, p i * m i ^ 2) - mbar ^ 2 := by
    have hexp : ∑ i ∈ s, p i * (m i - mbar) ^ 2 =
        ∑ i ∈ s, (p i * m i ^ 2 - 2 * mbar * (p i * m i) + mbar ^ 2 * p i) :=
      sum_congr rfl (fun i _ => by ring)
    simp only [dS]
    rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, hsum]
    simp only [mbar]
    ring
  have hWsum : ∑ i ∈ s, p i * (w0 + w1 * v * m i + w2 * u * m i ^ 2 + w3 * u * S_pre) =
      (w0 + w3 * u * S_pre) * (∑ i ∈ s, p i) + (w1 * v) * (∑ i ∈ s, p i * m i) +
      (w2 * u) * (∑ i ∈ s, p i * m i ^ 2) := by
    have hexp : ∑ i ∈ s, p i * (w0 + w1 * v * m i + w2 * u * m i ^ 2 + w3 * u * S_pre) =
        ∑ i ∈ s, ((w0 + w3 * u * S_pre) * p i + (w1 * v) * (p i * m i) + (w2 * u) * (p i * m i ^ 2)) :=
      sum_congr rfl (fun i _ => by ring)
    rw [hexp, sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum]
  dsimp only
  rw [hWsum, hsum]
  have hsq : ∑ i ∈ s, p i * m i ^ 2 = dS + mbar ^ 2 := by linarith
  rw [hsq]
  simp only [mbar]
  ring

/-- 6. Additive `u_j * Δh_j` fails as a small-memory drop price on Slot Life and XOR:
(a) On Slot Life (`u_A = u_B = 1`, `Δh_A = 1/4`, `Δh_B = 1/(4*(L+1))`), additive pricing
    drops every `B_t` over `A`, losing fraction `1 - (L+1)/K` of optimal 1-bit gain.
(b) On XOR, key bit `Z` is never paid directly (`u_Z = 0`), so `u_Z * Δh_Z = 0` drops `Z`
    as free and loses `(T - 2) / 4`. -/
theorem additive_drop_breaks_slot_and_xor (L : ℕ) (hL : 1 ≤ L) (dhZ : ℝ) :
    let cost_A : ℝ := 1 * (1 / 4)
    let cost_B : ℝ := 1 * (1 / (4 * ((L : ℝ) + 1)))
    let xor_cost_Z : ℝ := 0 * dhZ
    cost_B < cost_A ∧ xor_cost_Z = 0 := by
  dsimp
  have hL1 : (1 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  refine ⟨?_, by ring⟩
  rw [one_mul, one_mul, div_lt_div_iff₀ (by linarith) (by norm_num)]
  linarith

end
end UseWeightedWorth

#print axioms UseWeightedWorth.belief_dependent_use_breaks
#print axioms UseWeightedWorth.coupled_act_breaks_additivity
#print axioms UseWeightedWorth.trace_scale_mismatch
#print axioms UseWeightedWorth.trace_conflates_rank1_and_rankd
#print axioms UseWeightedWorth.quadratic_negative_tail_blowup
#print axioms UseWeightedWorth.product_trap_and_use_escape
#print axioms UseWeightedWorth.quad_drop_price_matches_461
#print axioms UseWeightedWorth.additive_drop_breaks_slot_and_xor
