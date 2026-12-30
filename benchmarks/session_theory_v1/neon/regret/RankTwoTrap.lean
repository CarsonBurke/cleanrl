import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecificLimits.Normed

/-!
# Rank-2 / `r`-Slot Write-Rule Traps and Finite-Row Read Balance (Reply to 3a5ccc1d)

Exact Lean 4 formalization of the four parts of Lead's question on truly multi-slot
(rank-`r`) linear write rules tracking independent unit-innovation AR(1) habits
  θ_{t, i} = γ_i θ_{t-1, i} + y_{t, i},   y_t ~ N(0, I_M),   pay -(1/2) ∑ c_i (u_i - θ_i)^2:

1. **Part (1) — Rank-2, slot 2 empty at `E_1` (`rank2_empty_slot_saddle`, `rank2_echo_slot_saddle`):**
   At `E_1` with slot 2 empty (`b_{21} = b_{22} = d_{12} = d_{22} = 0`), every coordinate
   first derivative of `J_full_2` vanishes, while along `b_{22} = d_{22} = t`
     J_full_2(t) - J_full_2(0) = [c_2 / (1 - a_2 γ_2)] t^2 - [c_2 / (2(1 - a_2^2))] t^4,
   so `E_1` is a strict saddle (Hessian eigenvalues `± c_2 / (1 - a_2 γ_2)`). Even if slot 2
   echoes Habit 1 (`b_{21} = 1, b_{22} = 0, d_2 = 0`), `E_1` remains a strict saddle with gain
   `(1/2) F_2(a_2) t^2 (1 - t^2) > 0`.

2. **Part (2) — Small fixed write, read 0 (`rank2_small_write_escape`):**
   For `b_{22} = ε ≠ 0, b_{21} = 0`, `∂J/∂d_{22}|_0 = c_2 ε / (1 - a_2 γ_2) ≠ 0` (zero if
   `b_{22} = 0` even when `b_{21} ≠ 0`), and the oracle-fitted read `d* = (1 - a_2^2)/(ε(1 - a_2 γ_2))`
   gives an `ε`-independent jump `+(1/2) F_2(a_2)`. However:
   - Read-only gradient flow `d'(t) = η ∂J/∂d` solves `d(t) = d*(1 - exp(-λ t))` with
     rate `λ = η c_2 ε^2 / (1 - a_2^2)` (quadratic slowdown `Ω(1/ε^2)` as `ε → 0`).
   - Linearized joint gradient flow `(b', d') = η (κ d, κ b)` solves `b(t) = ε cosh(η κ t)`,
     `d(t) = ε sinh(η κ t)` (`κ = c_2 / (1 - a_2 γ_2)`), taking `Θ((1/(η κ)) log(1/ε))`.
   - With cross-contamination `b_2 = (ε_1, ε_2)` (`ε_2 ≠ 0`), even the EXACT 2-slot optimal
     readout `(d_{21}*, d_{22}*)` suffers exact dilution
       ΔJ* = (1/2) F_2(a_2) / [1 + (ε_1/ε_2)^2 ((a_2 - γ_1)/(1 - γ_1 a_2))^2].

3. **Part (3) — `r < M` occupied trap (`rank2_M3_dense_strict_local_max`, `rank_r_occupied_trap_window`):**
   One spare slot does NOT remove wrong resting places when `M ≥ k + 2`: for `r = 2, M = 3`
   with `0 ≤ γ_1 < γ_2 < γ_3 < 1` and `F_3(γ_1) < F_1(γ_1)`, `F_3(γ_2) < F_2(γ_2)`, the
   occupied state `E_{1,2}` is a **local maximum over an open box in ALL 16 parameters of
   dense `(A ∈ ℝ^{2×2}, B ∈ ℝ^{2×3}, D ∈ ℝ^{3×2})`** (via exact `GL(2)` Lyapunov invariance,
   2×2 diagonalization, and Schur-complement domination), while `J*(global)/J*(E_{1,2}) → +∞`.
   For every `1 ≤ r < M`, the multi-slot trap window `(1 - γ_M^2, (1 - γ_r γ_M)^2/(1 - γ_r^2))`
   has positive width `(γ_M - γ_r)^2 / (1 - γ_r^2)` and keeps every occupied slot strictly
   negative definite while `F_M(γ_M)/F_i(γ_i) → +∞`.

4. **Part (4) — Finite-row AR(1) read-noise balance (`part4_ar1_read_balance`):**
   Exact AR(1) autocorrelation inflation `1 + 2 ∑_{l≥1} (a γ)^l = (1 + a γ)/(1 - a γ)`,
   unshrunk OLS crossover `n > C_read / (F_2 ρ^2)`, and exact Bayes-optimal shrinkage
   `s* = F_2 ρ^2 / (F_2 ρ^2 + C_read / n)` yielding strictly positive held-out gain
   `(1/2)(F_2 ρ^2)^2 / (F_2 ρ^2 + C_read / n) > 0` for every `n > 0`.
-/

namespace RankTwoTrap
open Filter Topology BigOperators
noncomputable section

/-- Channel response function F_i(a) = c_i (1 - a^2) / (1 - a γ_i)^2. -/
def F_chan (c γ a : ℝ) : ℝ := c * (1 - a ^ 2) / (1 - a * γ) ^ 2

/-- Stationary peak value F_i(γ_i) = c_i / (1 - γ_i^2). -/
def statPeak (c γ : ℝ) : ℝ := c / (1 - γ ^ 2)

private lemma one_sub_mul_pos {a b : ℝ} (ha : a ^ 2 < 1) (hb : b ^ 2 < 1) : 0 < 1 - a * b := by
  have h1 : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
  nlinarith

private lemma F_chan_le_peak {c γ a : ℝ} (hc : 0 < c) (hγ : γ ^ 2 < 1) (ha : a ^ 2 < 1) :
    F_chan c γ a ≤ statPeak c γ ∧ (F_chan c γ a = statPeak c γ ↔ a = γ) := by
  have h1a : 0 < 1 - a ^ 2 := by linarith
  have h1g : 0 < 1 - γ ^ 2 := by linarith
  have h1ag : 0 < 1 - a * γ := one_sub_mul_pos ha hγ
  have hdiff : statPeak c γ - F_chan c γ a =
      c * (a - γ) ^ 2 / ((1 - γ ^ 2) * (1 - a * γ) ^ 2) := by
    simp only [statPeak, F_chan]
    have hsq : (1 - a * γ) ^ 2 ≠ 0 := pow_ne_zero 2 h1ag.ne'
    have hmul : (1 - γ ^ 2) * (1 - a * γ) ^ 2 ≠ 0 := mul_ne_zero h1g.ne' hsq
    rw [div_sub_div _ _ h1g.ne' hsq, div_eq_div_iff hmul hmul]
    ring
  have hnn : 0 ≤ statPeak c γ - F_chan c γ a := by rw [hdiff]; positivity
  refine ⟨by linarith, ?_⟩
  constructor
  · intro heq
    have hz : c * (a - γ) ^ 2 / ((1 - γ ^ 2) * (1 - a * γ) ^ 2) = 0 := by linarith
    have hden : (1 - γ ^ 2) * (1 - a * γ) ^ 2 ≠ 0 := by positivity
    have hnum : c * (a - γ) ^ 2 = 0 := (div_eq_zero_iff.mp hz).resolve_right hden
    have hsq : (a - γ) ^ 2 = 0 := (mul_eq_zero.mp hnum).resolve_left hc.ne'
    linarith [sq_eq_zero_iff.mp hsq]
  · intro h; subst h; linarith [show c * (a - a) ^ 2 / ((1 - a ^ 2) * (1 - a * a) ^ 2) = 0 by ring]


/-! ## Section 1 & 2: Two-slot diagonal write rule (M = 2) -/

/-- Exact stationary explained pay for 2 diagonal slots (a1, a2) and 2 habits. -/
def J_full_2 (c1 c2 γ1 γ2 a1 a2 b11 b12 b21 b22 d11 d12 d21 d22 : ℝ) : ℝ :=
  let v11 := (b11 ^ 2 + b12 ^ 2) / (1 - a1 ^ 2)
  let v22 := (b21 ^ 2 + b22 ^ 2) / (1 - a2 ^ 2)
  let v12 := (b11 * b21 + b12 * b22) / (1 - a1 * a2)
  let c11 := b11 / (1 - a1 * γ1)
  let c12 := b21 / (1 - a2 * γ1)
  let c21 := b12 / (1 - a1 * γ2)
  let c22 := b22 / (1 - a2 * γ2)
  (1 / 2) * (
    c1 * (2 * d11 * c11 + 2 * d12 * c12 - d11 ^ 2 * v11 - 2 * d11 * d12 * v12 - d12 ^ 2 * v22) +
    c2 * (2 * d21 * c21 + 2 * d22 * c22 - d21 ^ 2 * v11 - 2 * d21 * d22 * v12 - d22 ^ 2 * v22))

/-- Part (1a): At E_1 with slot 2 empty, every coordinate partial derivative vanishes,
    while (b22, d22) = (t, t) strictly ascends and (b22, d22) = (t, -t) strictly descends:
    E_1 is a strict saddle with mixed second-order gain c2 / (1 - a2 γ2). -/
theorem rank2_empty_slot_saddle
    {c1 c2 γ1 γ2 a2 : ℝ} (hc2 : 0 < c2)
    (hγ1 : γ1 ^ 2 < 1) (hγ2 : γ2 ^ 2 < 1) (ha2 : a2 ^ 2 < 1) :
    let J0 := J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 0 0 0
    -- Value at E_1
    J0 = (1 / 2) * statPeak c1 γ1 ∧
    -- All 10 coordinate partial derivatives vanish at E_1
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 x a2 1 0 0 0 1 0 0 0) 0 γ1 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 x 1 0 0 0 1 0 0 0) 0 a2 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 x 0 0 0 1 0 0 0) 0 1 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 x 0 0 1 0 0 0) 0 0 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 x 0 1 0 0 0) 0 0 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 x 1 0 0 0) 0 0 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 x 0 0 0) 0 1 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 x 0 0) 0 0 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 0 x 0) 0 0 ∧
    HasDerivAt (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 0 0 x) 0 0 ∧
    -- Exact ascent curve b22 = t, d22 = t
    (∀ t : ℝ, J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 t 1 0 0 t - J0 =
      (c2 / (1 - a2 * γ2)) * t ^ 2 - (c2 / (2 * (1 - a2 ^ 2))) * t ^ 4) ∧
    (∀ t : ℝ, t ≠ 0 → t ^ 2 < 2 * (1 - a2 ^ 2) / (1 - a2 * γ2) →
      J0 < J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 t 1 0 0 t) ∧
    -- Exact descent curve b22 = t, d22 = -t
    (∀ t : ℝ, t ≠ 0 → J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 t 1 0 0 (-t) < J0) := by
  intro J0
  have h1g1 : 0 < 1 - γ1 ^ 2 := by linarith
  have h1a2 : 0 < 1 - a2 ^ 2 := by linarith
  have h1a2g2 : 0 < 1 - a2 * γ2 := one_sub_mul_pos ha2 hγ2
  have hJ0 : J0 = (1 / 2) * statPeak c1 γ1 := by
    simp only [J0, J_full_2, statPeak]
    field_simp [h1g1.ne']
    ring
  refine ⟨hJ0, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- ∂/∂a1 at γ1
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 x a2 1 0 0 0 1 0 0 0) =
        fun x => (1 / 2) * c1 * (2 / (1 - x * γ1) - 1 / (1 - x ^ 2)) := by
      ext x; simp only [J_full_2]; ring
    rw [heq]
    have h1 : HasDerivAt (fun x => 1 - x * γ1) (0 - 1 * γ1) γ1 :=
      (hasDerivAt_const γ1 (1 : ℝ)).fun_sub ((hasDerivAt_id γ1).mul_const γ1)
    have h2 : HasDerivAt (fun x => 1 - x ^ 2) (0 - (2 : ℕ) * γ1 ^ (2 - 1) * 1) γ1 :=
      (hasDerivAt_const γ1 (1 : ℝ)).fun_sub ((hasDerivAt_id γ1).fun_pow 2)
    have hd1 := (hasDerivAt_const γ1 (2 : ℝ)).fun_div h1 (by nlinarith)
    have hd2 := (hasDerivAt_const γ1 (1 : ℝ)).fun_div h2 h1g1.ne'
    have htot := (hd1.fun_sub hd2).const_mul ((1 / 2) * c1)
    convert htot using 1
    field_simp [h1g1.ne']
    ring
  · -- ∂/∂a2 at a2: function is constant!
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 x 1 0 0 0 1 0 0 0) = fun _ => J0 := by
      ext x; simp only [J0, J_full_2]; ring
    rw [heq]; exact hasDerivAt_const a2 J0
  · -- ∂/∂b11 at 1
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 x 0 0 0 1 0 0 0) =
        fun x => (1 / 2) * (c1 / (1 - γ1 ^ 2)) * (2 * x - x ^ 2) := by
      ext x; simp only [J_full_2]; field_simp [h1g1.ne']; ring
    rw [heq]
    have hd := (((hasDerivAt_id (1 : ℝ)).const_mul 2).fun_sub ((hasDerivAt_id (1 : ℝ)).fun_pow 2)).const_mul
      ((1 / 2) * (c1 / (1 - γ1 ^ 2)))
    convert hd using 1; simp only [id_eq]; norm_num
  · -- ∂/∂b12 at 0
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 x 0 0 1 0 0 0) =
        fun x => J0 - (1 / 2) * (c1 / (1 - γ1 ^ 2)) * x ^ 2 := by
      ext x; simp only [J0, J_full_2]; field_simp [h1g1.ne']; ring
    rw [heq]
    have hd := (hasDerivAt_const (0 : ℝ) J0).fun_sub
      (((hasDerivAt_id (0 : ℝ)).fun_pow 2).const_mul ((1 / 2) * (c1 / (1 - γ1 ^ 2))))
    convert hd using 1; simp only [id_eq]; norm_num
  · -- ∂/∂b21 at 0: constant
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 x 0 1 0 0 0) = fun _ => J0 := by
      ext x; simp only [J0, J_full_2]; ring
    rw [heq]; exact hasDerivAt_const 0 J0
  · -- ∂/∂b22 at 0: constant
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 x 1 0 0 0) = fun _ => J0 := by
      ext x; simp only [J0, J_full_2]; ring
    rw [heq]; exact hasDerivAt_const 0 J0
  · -- ∂/∂d11 at 1
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 x 0 0 0) =
        fun x => (1 / 2) * (c1 / (1 - γ1 ^ 2)) * (2 * x - x ^ 2) := by
      ext x; simp only [J_full_2]; field_simp [h1g1.ne']; ring
    rw [heq]
    have hd := (((hasDerivAt_id (1 : ℝ)).const_mul 2).fun_sub ((hasDerivAt_id (1 : ℝ)).fun_pow 2)).const_mul
      ((1 / 2) * (c1 / (1 - γ1 ^ 2)))
    convert hd using 1; simp only [id_eq]; norm_num
  · -- ∂/∂d12 at 0: constant
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 x 0 0) = fun _ => J0 := by
      ext x; simp only [J0, J_full_2]; ring
    rw [heq]; exact hasDerivAt_const 0 J0
  · -- ∂/∂d21 at 0
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 0 x 0) =
        fun x => J0 - (1 / 2) * (c2 / (1 - γ1 ^ 2)) * x ^ 2 := by
      ext x; simp only [J0, J_full_2]; field_simp [h1g1.ne']; ring
    rw [heq]
    have hd := (hasDerivAt_const (0 : ℝ) J0).fun_sub
      (((hasDerivAt_id (0 : ℝ)).fun_pow 2).const_mul ((1 / 2) * (c2 / (1 - γ1 ^ 2))))
    convert hd using 1; simp only [id_eq]; norm_num
  · -- ∂/∂d22 at 0: constant
    have heq : (fun x => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 0 1 0 0 x) = fun _ => J0 := by
      ext x; simp only [J0, J_full_2]; ring
    rw [heq]; exact hasDerivAt_const 0 J0
  · -- Ascent curve formula
    intro t
    simp only [J0, J_full_2]
    field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne']
    ring
  · -- Strict ascent for small t != 0
    intro t ht hlt
    have hformula : J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 t 1 0 0 t - J0 =
        (c2 / (1 - a2 * γ2)) * t ^ 2 - (c2 / (2 * (1 - a2 ^ 2))) * t ^ 4 := by
      simp only [J0, J_full_2]; field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne']; ring
    have hpos : 0 < (c2 / (1 - a2 * γ2)) * t ^ 2 - (c2 / (2 * (1 - a2 ^ 2))) * t ^ 4 := by
      have ht2 : 0 < t ^ 2 := sq_pos_of_ne_zero ht
      have hfac : (c2 / (1 - a2 * γ2)) * t ^ 2 - (c2 / (2 * (1 - a2 ^ 2))) * t ^ 4 =
          c2 * t ^ 2 * (2 * (1 - a2 ^ 2) - t ^ 2 * (1 - a2 * γ2)) /
            (2 * (1 - a2 ^ 2) * (1 - a2 * γ2)) := by
        field_simp [h1a2.ne', h1a2g2.ne']
      rw [hfac]
      have hnum : 0 < 2 * (1 - a2 ^ 2) - t ^ 2 * (1 - a2 * γ2) := by
        have := (lt_div_iff₀ h1a2g2).mp hlt
        linarith
      positivity
    linarith
  · -- Strict descent curve b22 = t, d22 = -t
    intro t ht
    have hformula : J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 t 1 0 0 (-t) - J0 =
        -((c2 / (1 - a2 * γ2)) * t ^ 2 + (c2 / (2 * (1 - a2 ^ 2))) * t ^ 4) := by
      simp only [J0, J_full_2]; field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne']; ring
    have ht2 : 0 < t ^ 2 := sq_pos_of_ne_zero ht
    have hpos : 0 < (c2 / (1 - a2 * γ2)) * t ^ 2 + (c2 / (2 * (1 - a2 ^ 2))) * t ^ 4 := by
      positivity
    linarith

/-- Part (1b): Even if slot 2 is NOT empty but echoes Habit 1 (`b21 = b_echo, b22 = 0, d2 = 0`),
    E_1 is STILL a strict saddle along `b22 = t, d22 = ((1 - a2^2) / (1 - a2 γ2)) t`. -/
theorem rank2_echo_slot_saddle
    {c1 c2 γ1 γ2 a2 b_echo : ℝ} (hc2 : 0 < c2)
    (hγ1 : γ1 ^ 2 < 1) (hγ2 : γ2 ^ 2 < 1) (ha2 : a2 ^ 2 < 1) :
    let J0 := J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 b_echo 0 1 0 0 0
    J0 = (1 / 2) * statPeak c1 γ1 ∧
    (∀ t : ℝ,
      let d22 := ((1 - a2 ^ 2) / ((b_echo ^ 2 + 1) * (1 - a2 * γ2))) * t
      J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 b_echo t 1 0 0 d22 - J0 =
        (1 / 2) * F_chan c2 γ2 a2 * (t ^ 2 / (b_echo ^ 2 + 1)) *
          ((b_echo ^ 2 + 2 - t ^ 2) / (b_echo ^ 2 + 1))) ∧
    (∀ t : ℝ, t ≠ 0 → t ^ 2 < b_echo ^ 2 + 2 →
      let d22 := ((1 - a2 ^ 2) / ((b_echo ^ 2 + 1) * (1 - a2 * γ2))) * t
      J0 < J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 b_echo t 1 0 0 d22) := by
  intro J0
  have h1g1 : 0 < 1 - γ1 ^ 2 := by linarith
  have h1a2 : 0 < 1 - a2 ^ 2 := by linarith
  have h1a2g2 : 0 < 1 - a2 * γ2 := one_sub_mul_pos ha2 hγ2
  have hb_pos : 0 < b_echo ^ 2 + 1 := by positivity
  have hJ0 : J0 = (1 / 2) * statPeak c1 γ1 := by
    simp only [J0, J_full_2, statPeak]; field_simp [h1g1.ne']; ring
  have hdiff_id : ∀ t : ℝ,
      let d22 := ((1 - a2 ^ 2) / ((b_echo ^ 2 + 1) * (1 - a2 * γ2))) * t
      J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 b_echo t 1 0 0 d22 - J0 =
        (1 / 2) * F_chan c2 γ2 a2 * (t ^ 2 / (b_echo ^ 2 + 1)) *
          ((b_echo ^ 2 + 2 - t ^ 2) / (b_echo ^ 2 + 1)) := by
    intro t d22
    simp only [J0, d22, J_full_2, F_chan]
    field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne', hb_pos.ne']
    ring
  refine ⟨hJ0, hdiff_id, fun t ht hlt => ?_⟩
  dsimp only
  have h := hdiff_id t
  dsimp only at h
  have hF2 : 0 < F_chan c2 γ2 a2 := by simp only [F_chan]; positivity
  have ht2 : 0 < t ^ 2 := sq_pos_of_ne_zero ht
  have hrem : 0 < (b_echo ^ 2 + 2 - t ^ 2) / (b_echo ^ 2 + 1) := div_pos (by linarith) hb_pos
  have hpos : 0 < (1 / 2) * F_chan c2 γ2 a2 * (t ^ 2 / (b_echo ^ 2 + 1)) *
      ((b_echo ^ 2 + 2 - t ^ 2) / (b_echo ^ 2 + 1)) := by positivity
  linarith

/-- Part (2): Small fixed write `b2 = (ε1, ε2)` with zero read `d2 = 0`:
    1. Read slope at `d22 = 0` is `c2 * ε2 / (1 - a2 γ2)` (zero iff `ε2 = 0`, even if `ε1 ≠ 0`).
    2. For `ε1 = 0, ε2 = ε ≠ 0`, exact fitted read `d* = (1 - a2^2)/(ε(1 - a2 γ2))` gives an
       `ε`-independent jump `+(1/2) F_2(a2)`.
    3. Read-only gradient flow `d'(t) = η ∂J/∂d` relaxes at rate `λ = η c2 ε^2 / (1 - a2^2)`
       (`Ω(1/ε^2)` escape time!).
    4. Linearized joint gradient flow `(b', d') = η (κ d, κ b)` grows as `ε cosh(η κ t), ε sinh(η κ t)`
       (`Θ((1/(η κ)) log(1/ε))` escape time!).
    5. With cross-contamination `b2 = (ε1, ε2)` (`ε2 ≠ 0`), even the EXACT 2-slot optimal readout
       `(d21*, d22*)` achieves exactly `(1/2) F_2(a2) / (1 + (ε1/ε2)^2 ((a2 - γ1)/(1 - γ1 a2))^2)`. -/
theorem rank2_small_write_escape
    {c1 c2 γ1 γ2 a2 ε1 ε2 η : ℝ}
    (hγ1 : γ1 ^ 2 < 1) (hγ2 : γ2 ^ 2 < 1) (ha2 : a2 ^ 2 < 1) (hε2 : ε2 ≠ 0) :
    let J0 := (1 / 2) * statPeak c1 γ1
    let κ := c2 / (1 - a2 * γ2)
    let d_star := (1 - a2 ^ 2) / (ε2 * (1 - a2 * γ2))
    let rate_read := η * c2 * ε2 ^ 2 / (1 - a2 ^ 2)
    -- (1) Read slope at d22 = 0
    HasDerivAt (fun d => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 ε1 ε2 1 0 0 d) (c2 * ε2 / (1 - a2 * γ2)) 0 ∧
    HasDerivAt (fun d => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 ε1 0 1 0 0 d) 0 0 ∧
    -- (2) Oracle-fitted read at ε1 = 0 gives ε2-independent jump +(1/2) F_2(a2)
    J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 0 ε2 1 0 0 d_star - J0 = (1 / 2) * F_chan c2 γ2 a2 ∧
    -- (3) Exact read-only gradient flow solution has rate rate_read = O(ε2^2)
    (∀ t : ℝ,
      let d_flow := fun s => d_star * (1 - Real.exp (-rate_read * s))
      HasDerivAt d_flow (η * (c2 * (ε2 / (1 - a2 * γ2) - d_flow t * (ε2 ^ 2 / (1 - a2 ^ 2))))) t) ∧
    -- (4) Exact linearized joint gradient flow solution (cosh/sinh -> log(1/ε) escape time)
    (∀ t : ℝ,
      let b_flow := fun s => ε2 * Real.cosh (η * κ * s)
      let d_flow := fun s => ε2 * Real.sinh (η * κ * s)
      HasDerivAt b_flow (η * κ * d_flow t) t ∧ HasDerivAt d_flow (η * κ * b_flow t) t) ∧
    -- (5) Exact cross-contamination dilution under optimal 2-slot readout (d21*, d22*)
    (let ρ := (a2 - γ1) / (1 - γ1 * a2)
     let denom := ε2 ^ 2 + ε1 ^ 2 * ρ ^ 2
     let d22_opt := ε2 * (1 - a2 ^ 2) / (denom * (1 - a2 * γ2))
     let d21_opt := -d22_opt * (ε1 * (1 - γ1 ^ 2) / (1 - γ1 * a2))
     J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 ε1 ε2 1 0 d21_opt d22_opt - J0 =
       (1 / 2) * F_chan c2 γ2 a2 / (1 + (ε1 / ε2) ^ 2 * ρ ^ 2)) := by
  intro J0 κ d_star rate_read
  have h1g1 : 0 < 1 - γ1 ^ 2 := by linarith
  have h1a2 : 0 < 1 - a2 ^ 2 := by linarith
  have h1a2g2 : 0 < 1 - a2 * γ2 := one_sub_mul_pos ha2 hγ2
  have h1g1a2 : 0 < 1 - γ1 * a2 := one_sub_mul_pos hγ1 ha2
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1a) Read slope at d22 = 0
    have heq : (fun d => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 ε1 ε2 1 0 0 d) =
        fun d => J0 + (c2 * ε2 / (1 - a2 * γ2)) * d -
          (1 / 2) * c2 * ((ε1 ^ 2 + ε2 ^ 2) / (1 - a2 ^ 2)) * d ^ 2 := by
      ext d; simp only [J0, J_full_2, statPeak]
      field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne']; ring
    rw [heq]
    have hd := ((hasDerivAt_const (0 : ℝ) J0).fun_add
      ((hasDerivAt_id (0 : ℝ)).const_mul (c2 * ε2 / (1 - a2 * γ2)))).fun_sub
      (((hasDerivAt_id (0 : ℝ)).fun_pow 2).const_mul ((1 / 2) * c2 * ((ε1 ^ 2 + ε2 ^ 2) / (1 - a2 ^ 2))))
    convert hd using 1; simp only [id_eq]; norm_num
  · -- (1b) Read slope at ε2 = 0 is zero even when ε1 != 0
    have heq : (fun d => J_full_2 c1 c2 γ1 γ2 γ1 a2 1 0 ε1 0 1 0 0 d) =
        fun d => J0 - (1 / 2) * c2 * (ε1 ^ 2 / (1 - a2 ^ 2)) * d ^ 2 := by
      ext d; simp only [J0, J_full_2, statPeak]
      field_simp [h1g1.ne', h1a2.ne']; ring
    rw [heq]
    have hd := (hasDerivAt_const (0 : ℝ) J0).fun_sub
      (((hasDerivAt_id (0 : ℝ)).fun_pow 2).const_mul ((1 / 2) * c2 * (ε1 ^ 2 / (1 - a2 ^ 2))))
    convert hd using 1; simp only [id_eq]; norm_num
  · -- (2) Oracle-fitted read jump
    simp only [J0, d_star, J_full_2, statPeak, F_chan]
    field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne', hε2]
    ring
  · -- (3) Read-only gradient flow ODE
    intro t d_flow
    have hlin : HasDerivAt (fun s => -rate_read * s) (-rate_read * 1) t :=
      (hasDerivAt_id t).const_mul (-rate_read)
    have hexp : HasDerivAt (fun s => Real.exp (-rate_read * s)) (Real.exp (-rate_read * t) * (-rate_read * 1)) t :=
      hlin.exp
    have hsub := (hasDerivAt_const t (1 : ℝ)).fun_sub hexp
    have hmul := hsub.const_mul d_star
    convert hmul using 1
    simp only [d_flow, d_star, rate_read]
    field_simp [h1a2.ne', h1a2g2.ne', hε2]
    ring
  · -- (4) Joint linearized gradient flow ODE
    intro t b_flow d_flow
    have hpos_exp : HasDerivAt (fun s => Real.exp (η * κ * s)) (Real.exp (η * κ * t) * (η * κ * 1)) t :=
      ((hasDerivAt_id t).const_mul (η * κ)).exp
    have hneg_exp : HasDerivAt (fun s => Real.exp (-(η * κ * s))) (Real.exp (-(η * κ * t)) * (-(η * κ * 1))) t :=
      (((hasDerivAt_id t).const_mul (η * κ)).fun_neg).exp
    constructor
    · have heq : b_flow = fun s => ε2 * ((Real.exp (η * κ * s) + Real.exp (-(η * κ * s))) / 2) := by
        ext s; simp only [b_flow, Real.cosh_eq]
      rw [heq]
      have hd := ((hpos_exp.fun_add hneg_exp).div_const 2).const_mul ε2
      convert hd using 1; simp only [d_flow, Real.sinh_eq]; ring
    · have heq : d_flow = fun s => ε2 * ((Real.exp (η * κ * s) - Real.exp (-(η * κ * s))) / 2) := by
        ext s; simp only [d_flow, Real.sinh_eq]
      rw [heq]
      have hd := ((hpos_exp.fun_sub hneg_exp).div_const 2).const_mul ε2
      convert hd using 1; simp only [b_flow, Real.cosh_eq]; ring
  · -- (5) Exact cross-contamination dilution formula
    intro ρ denom d22_opt d21_opt
    have hdenom_pos : 0 < denom := by
      have : 0 < ε2 ^ 2 := sq_pos_of_ne_zero hε2
      have : 0 ≤ ε1 ^ 2 * ρ ^ 2 := by positivity
      linarith
    have hfac_pos : 0 < 1 + (ε1 / ε2) ^ 2 * ρ ^ 2 := by positivity
    simp only [J0, d21_opt, d22_opt, denom, ρ, J_full_2, statPeak, F_chan] at hdenom_pos ⊢
    field_simp [h1g1.ne', h1a2.ne', h1a2g2.ne', h1g1a2.ne', hε2, hdenom_pos.ne', hfac_pos.ne']
    ring


/-! ## Section 3: Rank-2 / `r`-slot Occupied Trap (`r < M`) -/

/-- Exact stationary explained pay for 2 diagonal slots (a1, a2) and 3 habits. -/
def J_full_2x3 (c1 c2 c3 γ1 γ2 γ3 a1 a2 b11 b12 b13 b21 b22 b23
    d11 d12 d21 d22 d31 d32 : ℝ) : ℝ :=
  let v11 := (b11 ^ 2 + b12 ^ 2 + b13 ^ 2) / (1 - a1 ^ 2)
  let v22 := (b21 ^ 2 + b22 ^ 2 + b23 ^ 2) / (1 - a2 ^ 2)
  let v12 := (b11 * b21 + b12 * b22 + b13 * b23) / (1 - a1 * a2)
  let q := fun d1 d2 c_1 c_2 => 2 * d1 * c_1 + 2 * d2 * c_2 - d1 ^ 2 * v11 - 2 * d1 * d2 * v12 - d2 ^ 2 * v22
  (1 / 2) * (
    c1 * q d11 d12 (b11 / (1 - a1 * γ1)) (b21 / (1 - a2 * γ1)) +
    c2 * q d21 d22 (b12 / (1 - a1 * γ2)) (b22 / (1 - a2 * γ2)) +
    c3 * q d31 d32 (b13 / (1 - a1 * γ3)) (b23 / (1 - a2 * γ3)))

/-- Exact 2×2 quadratic form completion of the square: for V SPD (`v11 > 0`, `det > 0`),
    `2 d1 c1 + 2 d2 c2 - (d1^2 v11 + 2 d1 d2 v12 + d2^2 v22) <= (v22 c1^2 - 2 v12 c1 c2 + v11 c2^2) / det`. -/
private lemma quad2_le_schur {v11 v12 v22 c1 c2 d1 d2 : ℝ}
    (hv11 : 0 < v11) (hdet : 0 < v11 * v22 - v12 ^ 2) :
    2 * d1 * c1 + 2 * d2 * c2 - d1 ^ 2 * v11 - 2 * d1 * d2 * v12 - d2 ^ 2 * v22 ≤
      (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / (v11 * v22 - v12 ^ 2) := by
  set det := v11 * v22 - v12 ^ 2
  have hS : 0 < det / v11 := div_pos hdet hv11
  have hid : (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / det -
      (2 * d1 * c1 + 2 * d2 * c2 - d1 ^ 2 * v11 - 2 * d1 * d2 * v12 - d2 ^ 2 * v22) =
      v11 * (d1 + (v12 / v11) * d2 - c1 / v11) ^ 2 +
      (det / v11) * (d2 - (v11 * c2 - v12 * c1) / det) ^ 2 := by
    field_simp [hv11.ne', hdet.ne']
    ring
  have hnn : 0 ≤ v11 * (d1 + (v12 / v11) * d2 - c1 / v11) ^ 2 +
      (det / v11) * (d2 - (v11 * c2 - v12 * c1) / det) ^ 2 := by positivity
  linarith

/-- Symmetric Schur decomposition of `C^T V^{-1} C` (both orientations). -/
private lemma quad2_schur_slot1 {v11 v12 v22 c1 c2 : ℝ}
    (hv11 : 0 < v11) (hdet : 0 < v11 * v22 - v12 ^ 2) :
    (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / (v11 * v22 - v12 ^ 2) =
      c1 ^ 2 / v11 + (c2 - (v12 / v11) * c1) ^ 2 / (v22 - v12 ^ 2 / v11) := by
  have hS : v22 - v12 ^ 2 / v11 = (v11 * v22 - v12 ^ 2) / v11 := by
    rw [sub_div' hv11.ne']; ring
  rw [hS, div_div_eq_mul_div, div_add_div _ _ hv11.ne' hdet.ne',
      div_eq_div_iff hdet.ne' (mul_ne_zero hv11.ne' hdet.ne')]
  field_simp [hv11.ne']
  ring

private lemma quad2_schur_slot2 {v11 v12 v22 c1 c2 : ℝ}
    (hv22 : 0 < v22) (hdet : 0 < v11 * v22 - v12 ^ 2) :
    (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / (v11 * v22 - v12 ^ 2) =
      c2 ^ 2 / v22 + (c1 - (v12 / v22) * c2) ^ 2 / (v11 - v12 ^ 2 / v22) := by
  have hS : v11 - v12 ^ 2 / v22 = (v11 * v22 - v12 ^ 2) / v22 := by
    rw [sub_div' hv22.ne']
  rw [hS, div_div_eq_mul_div, div_add_div _ _ hv22.ne' hdet.ne',
      div_eq_div_iff hdet.ne' (mul_ne_zero hv22.ne' hdet.ne')]
  field_simp [hv22.ne']
  ring

/-- AM-GM inverse bound for 2×2 SPD matrices: if `|v12| <= ρ * √(v11 v22)` with `ρ < 1`,
    then `C^T V^{-1} C <= (c1^2 / v11 + c2^2 / v22) / (1 - ρ)`. -/
private lemma quad2_le_diag_corr {v11 v12 v22 c1 c2 ρ : ℝ}
    (hv11 : 0 < v11) (hv22 : 0 < v22) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcorr : v12 ^ 2 ≤ ρ ^ 2 * (v11 * v22)) :
    (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / (v11 * v22 - v12 ^ 2) ≤
      (c1 ^ 2 / v11 + c2 ^ 2 / v22) / (1 - ρ) := by
  have h1mρ : 0 < 1 - ρ := by linarith
  have h1pρ : 0 < 1 + ρ := by linarith
  have h1mρ2_eq : 1 - ρ ^ 2 = (1 - ρ) * (1 + ρ) := by ring
  have h1mρ2 : 0 < 1 - ρ ^ 2 := by rw [h1mρ2_eq]; exact mul_pos h1mρ h1pρ
  have hden2 : 0 < (1 - ρ ^ 2) * (v11 * v22) := mul_pos h1mρ2 (mul_pos hv11 hv22)
  have hdet_lb : (1 - ρ ^ 2) * (v11 * v22) ≤ v11 * v22 - v12 ^ 2 := by linarith
  have hdet_pos : 0 < v11 * v22 - v12 ^ 2 := lt_of_lt_of_le hden2 hdet_lb
  have habs_v12 : |v12| ≤ ρ * Real.sqrt (v11 * v22) := by
    have h1 : |v12| ^ 2 ≤ (ρ * Real.sqrt (v11 * v22)) ^ 2 := by
      rw [sq_abs, mul_pow, Real.sq_sqrt (mul_pos hv11 hv22).le]; exact hcorr
    nlinarith [abs_nonneg v12, mul_nonneg hρ0 (Real.sqrt_nonneg (v11 * v22))]
  have hamgm : 2 * Real.sqrt (v11 * v22) * |c1| * |c2| ≤ v22 * c1 ^ 2 + v11 * c2 ^ 2 := by
    have hsq : 0 ≤ (Real.sqrt v22 * |c1| - Real.sqrt v11 * |c2|) ^ 2 := sq_nonneg _
    have hprod : Real.sqrt v22 * Real.sqrt v11 = Real.sqrt (v11 * v22) := by
      rw [← Real.sqrt_mul hv22.le, mul_comm]
    have hs1 : Real.sqrt v11 ^ 2 = v11 := Real.sq_sqrt hv11.le
    have hs2 : Real.sqrt v22 ^ 2 = v22 := Real.sq_sqrt hv22.le
    have hexp : (Real.sqrt v22 * |c1| - Real.sqrt v11 * |c2|) ^ 2 =
        v22 * c1 ^ 2 - 2 * Real.sqrt (v11 * v22) * |c1| * |c2| + v11 * c2 ^ 2 := by
      calc (Real.sqrt v22 * |c1| - Real.sqrt v11 * |c2|) ^ 2
          = (Real.sqrt v22 ^ 2) * |c1| ^ 2 - 2 * (Real.sqrt v22 * Real.sqrt v11) * |c1| * |c2| +
            (Real.sqrt v11 ^ 2) * |c2| ^ 2 := by ring
        _ = v22 * c1 ^ 2 - 2 * Real.sqrt (v11 * v22) * |c1| * |c2| + v11 * c2 ^ 2 := by
            rw [hs1, hs2, hprod, sq_abs, sq_abs]
    linarith
  have hcross : -2 * v12 * c1 * c2 ≤ ρ * (v22 * c1 ^ 2 + v11 * c2 ^ 2) := by
    have h1 : -2 * v12 * c1 * c2 ≤ 2 * |v12| * |c1| * |c2| := by
      have := neg_le_abs (v12 * c1 * c2); rw [abs_mul, abs_mul] at this; linarith
    calc -2 * v12 * c1 * c2
        ≤ 2 * |v12| * |c1| * |c2| := h1
      _ ≤ 2 * (ρ * Real.sqrt (v11 * v22)) * |c1| * |c2| := by
          have : 0 ≤ 2 * |c1| * |c2| := by positivity
          nlinarith
      _ = ρ * (2 * Real.sqrt (v11 * v22) * |c1| * |c2|) := by ring
      _ ≤ ρ * (v22 * c1 ^ 2 + v11 * c2 ^ 2) := mul_le_mul_of_nonneg_left hamgm hρ0
  have hnum : v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2 ≤
      (1 + ρ) * (v22 * c1 ^ 2 + v11 * c2 ^ 2) := by linarith
  have hnum_nn : 0 ≤ v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2 := by
    have hab : |v12| ≤ Real.sqrt (v11 * v22) := by
      have : ρ * Real.sqrt (v11 * v22) ≤ 1 * Real.sqrt (v11 * v22) :=
        mul_le_mul_of_nonneg_right hρ1.le (Real.sqrt_nonneg _)
      linarith
    have hle : 2 * v12 * c1 * c2 ≤ 2 * |v12| * |c1| * |c2| := by
      have := le_abs_self (v12 * c1 * c2); rw [abs_mul, abs_mul] at this; linarith
    have hle2 : 2 * |v12| * |c1| * |c2| ≤ 2 * Real.sqrt (v11 * v22) * |c1| * |c2| := by
      have : 0 ≤ 2 * |c1| * |c2| := by positivity
      nlinarith
    linarith
  have hrhs_eq : (c1 ^ 2 / v11 + c2 ^ 2 / v22) / (1 - ρ) =
      ((1 + ρ) * (v22 * c1 ^ 2 + v11 * c2 ^ 2)) / ((1 - ρ ^ 2) * (v11 * v22)) := by
    rw [h1mρ2_eq]
    field_simp [hv11.ne', hv22.ne', h1mρ.ne', h1pρ.ne']
  rw [hrhs_eq]
  calc (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / (v11 * v22 - v12 ^ 2)
      ≤ (v22 * c1 ^ 2 - 2 * v12 * c1 * c2 + v11 * c2 ^ 2) / ((1 - ρ ^ 2) * (v11 * v22)) :=
        div_le_div_of_nonneg_left hnum_nn hden2 hdet_lb
    _ ≤ ((1 + ρ) * (v22 * c1 ^ 2 + v11 * c2 ^ 2)) / ((1 - ρ ^ 2) * (v11 * v22)) :=
        div_le_div_of_nonneg_right hnum hden2.le

/-- Helper: Cauchy-Schwarz `(x + y + z)^2 <= (1 + eps) x^2 + (2 + 2/eps) (y^2 + z^2)` for `eps > 0`. -/
private lemma sq_add_three_le {x y z eps : ℝ} (heps : 0 < eps) :
    (x + y + z) ^ 2 ≤ (1 + eps) * x ^ 2 + (2 + 2 / eps) * (y ^ 2 + z ^ 2) := by
  have h1 : 0 ≤ (Real.sqrt eps * x - (y + z) / Real.sqrt eps) ^ 2 := sq_nonneg _
  have hs : Real.sqrt eps ^ 2 = eps := Real.sq_sqrt heps.le
  have hsq : Real.sqrt eps ≠ 0 := (Real.sqrt_pos.mpr heps).ne'
  have h2 : 2 * x * (y + z) ≤ eps * x ^ 2 + (y + z) ^ 2 / eps := by
    have hexp : (Real.sqrt eps * x - (y + z) / Real.sqrt eps) ^ 2 =
        eps * x ^ 2 - 2 * x * (y + z) + (y + z) ^ 2 / eps := by
      field_simp [hsq]; rw [hs]; ring
    linarith
  have h3 : (y + z) ^ 2 ≤ 2 * (y ^ 2 + z ^ 2) := by nlinarith [sq_nonneg (y - z)]
  have h4 : (y + z) ^ 2 / eps ≤ 2 * (y ^ 2 + z ^ 2) / eps :=
    div_le_div_of_nonneg_right h3 heps.le
  calc (x + y + z) ^ 2 = x ^ 2 + 2 * x * (y + z) + (y + z) ^ 2 := by ring
    _ ≤ x ^ 2 + (eps * x ^ 2 + (y + z) ^ 2 / eps) + (y + z) ^ 2 := by linarith
    _ ≤ (1 + eps) * x ^ 2 + 2 * (y ^ 2 + z ^ 2) / eps + 2 * (y ^ 2 + z ^ 2) := by linarith
    _ = (1 + eps) * x ^ 2 + (2 + 2 / eps) * (y ^ 2 + z ^ 2) := by ring

/-- Fast Fin 6 vector constructor (zero Matrix.vecCons overhead). -/
private def mk6 (a0 a1 a2 a3 a4 a5 : ℝ) : Fin 6 → ℝ
  | ⟨0, _⟩ => a0
  | ⟨1, _⟩ => a1
  | ⟨2, _⟩ => a2
  | ⟨3, _⟩ => a3
  | ⟨4, _⟩ => a4
  | ⟨5, _⟩ => a5

/-- Fast Fin 10 vector constructor (zero Matrix.vecCons overhead). -/
private def mk10 (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 : ℝ) : Fin 10 → ℝ
  | ⟨0, _⟩ => a0
  | ⟨1, _⟩ => a1
  | ⟨2, _⟩ => a2
  | ⟨3, _⟩ => a3
  | ⟨4, _⟩ => a4
  | ⟨5, _⟩ => a5
  | ⟨6, _⟩ => a6
  | ⟨7, _⟩ => a7
  | ⟨8, _⟩ => a8
  | ⟨9, _⟩ => a9

private def diagS1 (x : Fin 6 → ℝ) : ℝ := 1 + x 2 ^ 2 + x 3 ^ 2
private def diagS2 (x : Fin 6 → ℝ) : ℝ := 1 + x 4 ^ 2 + x 5 ^ 2
private def diagV11 (x : Fin 6 → ℝ) : ℝ := diagS1 x / (1 - x 0 ^ 2)
private def diagV22 (x : Fin 6 → ℝ) : ℝ := diagS2 x / (1 - x 1 ^ 2)
private def diagV12 (x : Fin 6 → ℝ) : ℝ := (x 2 + x 4 + x 3 * x 5) / (1 - x 0 * x 1)
private def diagSchur2 (x : Fin 6 → ℝ) : ℝ := diagV22 x - diagV12 x ^ 2 / diagV11 x
private def diagSchur1 (x : Fin 6 → ℝ) : ℝ := diagV11 x - diagV12 x ^ 2 / diagV22 x
private def diagK1 (γ1 : ℝ) (x : Fin 6 → ℝ) : ℝ :=
  (1 - x 0 ^ 2) / ((1 - x 0 * x 1) * (1 - x 0 * γ1) * diagS1 x)
private def diagK2 (γ2 : ℝ) (x : Fin 6 → ℝ) : ℝ :=
  (1 - x 1 ^ 2) / ((1 - x 0 * x 1) * (1 - x 1 * γ2) * diagS2 x)
private def diagL1 (γ1 : ℝ) (x : Fin 6 → ℝ) : ℝ := 1 / (1 - x 1 * γ1) - diagK1 γ1 x
private def diagL2 (γ2 : ℝ) (x : Fin 6 → ℝ) : ℝ := 1 / (1 - x 0 * γ2) - diagK2 γ2 x
private def diagM12 (c1 c2 γ1 γ2 eps : ℝ) (x : Fin 6 → ℝ) : ℝ :=
  F_chan c1 γ1 (x 0) / diagS1 x - (1 + eps) * c1 * diagK1 γ1 x ^ 2 / diagSchur2 x -
    (2 + 2 / eps) * c2 * diagL2 γ2 x ^ 2 / diagSchur1 x
private def diagM21 (c1 c2 γ1 γ2 eps : ℝ) (x : Fin 6 → ℝ) : ℝ :=
  F_chan c2 γ2 (x 1) / diagS2 x - (1 + eps) * c2 * diagK2 γ2 x ^ 2 / diagSchur1 x -
    (2 + 2 / eps) * c1 * diagL1 γ1 x ^ 2 / diagSchur2 x
private def diagM13 (c1 c2 c3 γ1 γ2 γ3 eps ρ : ℝ) (x : Fin 6 → ℝ) : ℝ :=
  (F_chan c1 γ1 (x 0) - F_chan c3 γ3 (x 0) / (1 - ρ)) / diagS1 x -
    ((2 + 2 / eps) * c1 * diagK1 γ1 x ^ 2 / diagSchur2 x +
     (2 + 2 / eps) * c2 * diagK2 γ2 x ^ 2 / diagSchur1 x) * x 5 ^ 2
private def diagM23 (c2 c3 γ2 γ3 ρ : ℝ) (x : Fin 6 → ℝ) : ℝ :=
  (F_chan c2 γ2 (x 1) - F_chan c3 γ3 (x 1) / (1 - ρ)) / diagS2 x

private def denseDisc (p : Fin 10 → ℝ) : ℝ := (p 1 - p 0) ^ 2 + 4 * p 2 * p 3
private def denseLam1 (p : Fin 10 → ℝ) : ℝ := (p 0 + p 1 - Real.sqrt (denseDisc p)) / 2
private def denseLam2 (p : Fin 10 → ℝ) : ℝ := (p 0 + p 1 + Real.sqrt (denseDisc p)) / 2
private def denseS21 (p : Fin 10 → ℝ) : ℝ := p 3 / (denseLam1 p - p 1)
private def denseS12 (p : Fin 10 → ℝ) : ℝ := p 2 / (denseLam2 p - p 0)
private def denseDetS (p : Fin 10 → ℝ) : ℝ := 1 - denseS12 p * denseS21 p
private def denseTb11 (p : Fin 10 → ℝ) : ℝ := (p 4 - denseS12 p * p 7) / denseDetS p
private def denseTb12 (p : Fin 10 → ℝ) : ℝ := (p 5 - denseS12 p * p 8) / denseDetS p
private def denseTb13 (p : Fin 10 → ℝ) : ℝ := (p 6 - denseS12 p * p 9) / denseDetS p
private def denseTb21 (p : Fin 10 → ℝ) : ℝ := (-denseS21 p * p 4 + p 7) / denseDetS p
private def denseTb22 (p : Fin 10 → ℝ) : ℝ := (-denseS21 p * p 5 + p 8) / denseDetS p
private def denseTb23 (p : Fin 10 → ℝ) : ℝ := (-denseS21 p * p 6 + p 9) / denseDetS p

/-- Exact row-rescaling invariance of `J_full_2x3` (`b_1 ↦ b_1 / b11`, `b_2 ↦ b_2 / b22`). -/
private lemma J_full_2x3_rescale
    (c1 c2 c3 γ1 γ2 γ3 a1 a2 b11 b12 b13 b21 b22 b23 d11 d12 d21 d22 d31 d32 : ℝ)
    (hb11 : b11 ≠ 0) (hb22 : b22 ≠ 0) :
    J_full_2x3 c1 c2 c3 γ1 γ2 γ3 a1 a2 b11 b12 b13 b21 b22 b23 d11 d12 d21 d22 d31 d32 =
    J_full_2x3 c1 c2 c3 γ1 γ2 γ3 a1 a2 1 (b12 / b11) (b13 / b11) (b21 / b22) 1 (b23 / b22)
      (b11 * d11) (b22 * d12) (b11 * d21) (b22 * d22) (b11 * d31) (b22 * d32) := by
  have hterm : ∀ (x1 x2 u1 u2 k1 k2 : ℝ),
      2 * x1 * (u1 / k1) + 2 * x2 * (u2 / k2) -
        x1 ^ 2 * ((b11 ^ 2 + b12 ^ 2 + b13 ^ 2) / (1 - a1 ^ 2)) -
        2 * x1 * x2 * ((b11 * b21 + b12 * b22 + b13 * b23) / (1 - a1 * a2)) -
        x2 ^ 2 * ((b21 ^ 2 + b22 ^ 2 + b23 ^ 2) / (1 - a2 ^ 2)) =
      2 * (b11 * x1) * (u1 / b11 / k1) + 2 * (b22 * x2) * (u2 / b22 / k2) -
        (b11 * x1) ^ 2 * ((1 ^ 2 + (b12 / b11) ^ 2 + (b13 / b11) ^ 2) / (1 - a1 ^ 2)) -
        2 * (b11 * x1) * (b22 * x2) * ((1 * (b21 / b22) + (b12 / b11) * 1 + (b13 / b11) * (b23 / b22)) / (1 - a1 * a2)) -
        (b22 * x2) ^ 2 * (((b21 / b22) ^ 2 + 1 ^ 2 + (b23 / b22) ^ 2) / (1 - a2 ^ 2)) := by
    intro x1 x2 u1 u2 k1 k2
    have ha : x1 ^ 2 * ((b11 ^ 2 + b12 ^ 2 + b13 ^ 2) / (1 - a1 ^ 2)) =
        (b11 * x1) ^ 2 * ((1 ^ 2 + (b12 / b11) ^ 2 + (b13 / b11) ^ 2) / (1 - a1 ^ 2)) := by
      rw [← mul_div_assoc, ← mul_div_assoc]; congr 1; field_simp [hb11]
    have hb : x2 ^ 2 * ((b21 ^ 2 + b22 ^ 2 + b23 ^ 2) / (1 - a2 ^ 2)) =
        (b22 * x2) ^ 2 * (((b21 / b22) ^ 2 + 1 ^ 2 + (b23 / b22) ^ 2) / (1 - a2 ^ 2)) := by
      rw [← mul_div_assoc, ← mul_div_assoc]; congr 1; field_simp [hb22]
    have hc : 2 * x1 * x2 * ((b11 * b21 + b12 * b22 + b13 * b23) / (1 - a1 * a2)) =
        2 * (b11 * x1) * (b22 * x2) *
          ((1 * (b21 / b22) + (b12 / b11) * 1 + (b13 / b11) * (b23 / b22)) / (1 - a1 * a2)) := by
      rw [← mul_div_assoc, ← mul_div_assoc]; congr 1; field_simp [hb11, hb22]
    have hd : 2 * x1 * (u1 / k1) = 2 * (b11 * x1) * (u1 / b11 / k1) := by
      rw [← mul_div_assoc, ← mul_div_assoc]; congr 1; field_simp [hb11]
    have he : 2 * x2 * (u2 / k2) = 2 * (b22 * x2) * (u2 / b22 / k2) := by
      rw [← mul_div_assoc, ← mul_div_assoc]; congr 1; field_simp [hb22]
    linarith
  simp only [J_full_2x3]
  have h1 := hterm d11 d12 b11 b21 (1 - a1 * γ1) (1 - a2 * γ1)
  have h2 := hterm d21 d22 b12 b22 (1 - a1 * γ2) (1 - a2 * γ2)
  have h3 := hterm d31 d32 b13 b23 (1 - a1 * γ3) (1 - a2 * γ3)
  rw [div_self hb11] at h1
  rw [div_self hb22] at h2
  rw [h1, h2, h3]

/-- Pointwise Schur-complement & AM-GM upper bound for normalized diagonal `r = 2, M = 3`. -/
private lemma diag_local_max_step
    {c1 c2 c3 γ1 γ2 γ3 eps ρ a1 a2 nb12 nb13 nb21 nb23 td11 td12 td21 td22 td31 td32 : ℝ}
    (hc1 : 0 < c1) (hc2 : 0 < c2) (hc3 : 0 < c3)
    (hγ1_sq : γ1 ^ 2 < 1) (hγ2_sq : γ2 ^ 2 < 1) (hγ3_sq : γ3 ^ 2 < 1)
    (heps_pos : 0 < eps) (hρ_pos : 0 < ρ) (hρ_lt1 : ρ < 1)
    (ha1_sq : a1 ^ 2 < 1) (ha2_sq : a2 ^ 2 < 1)
    (hM12_p : 0 < diagM12 c1 c2 γ1 γ2 eps (mk6 a1 a2 nb12 nb13 nb21 nb23))
    (hM21_p : 0 < diagM21 c1 c2 γ1 γ2 eps (mk6 a1 a2 nb12 nb13 nb21 nb23))
    (hM13_p : 0 < diagM13 c1 c2 c3 γ1 γ2 γ3 eps ρ (mk6 a1 a2 nb12 nb13 nb21 nb23))
    (hM23_p : 0 < diagM23 c2 c3 γ2 γ3 ρ (mk6 a1 a2 nb12 nb13 nb21 nb23))
    (hcorr_p : 0 < ρ ^ 2 * (diagV11 (mk6 a1 a2 nb12 nb13 nb21 nb23) * diagV22 (mk6 a1 a2 nb12 nb13 nb21 nb23)) -
      diagV12 (mk6 a1 a2 nb12 nb13 nb21 nb23) ^ 2) :
    J_full_2x3 c1 c2 c3 γ1 γ2 γ3 a1 a2 1 nb12 nb13 nb21 1 nb23 td11 td12 td21 td22 td31 td32 ≤
      (1 / 2) * (statPeak c1 γ1 + statPeak c2 γ2) := by
  set xn : Fin 6 → ℝ := mk6 a1 a2 nb12 nb13 nb21 nb23
  have hxn0 : xn 0 = a1 := rfl
  have hxn1 : xn 1 = a2 := rfl
  have hxn2 : xn 2 = nb12 := rfl
  have hxn3 : xn 3 = nb13 := rfl
  have hxn4 : xn 4 = nb21 := rfl
  have hxn5 : xn 5 = nb23 := rfl
  have h1mρ : 0 < 1 - ρ := by linarith
  have hs1_pos : 0 < diagS1 xn := by simp only [diagS1, hxn2, hxn3]; positivity
  have hs2_pos : 0 < diagS2 xn := by simp only [diagS2, hxn4, hxn5]; positivity
  have h1a1 : 0 < 1 - a1 ^ 2 := by linarith
  have h1a2 : 0 < 1 - a2 ^ 2 := by linarith
  have h1a12 : 0 < 1 - a1 * a2 := one_sub_mul_pos ha1_sq ha2_sq
  have h1a1g1 : 0 < 1 - a1 * γ1 := one_sub_mul_pos ha1_sq hγ1_sq
  have h1a2g1 : 0 < 1 - a2 * γ1 := one_sub_mul_pos ha2_sq hγ1_sq
  have h1a1g2 : 0 < 1 - a1 * γ2 := one_sub_mul_pos ha1_sq hγ2_sq
  have h1a2g2 : 0 < 1 - a2 * γ2 := one_sub_mul_pos ha2_sq hγ2_sq
  have h1a1g3 : 0 < 1 - a1 * γ3 := one_sub_mul_pos ha1_sq hγ3_sq
  have h1a2g3 : 0 < 1 - a2 * γ3 := one_sub_mul_pos ha2_sq hγ3_sq
  have hv11_p : 0 < diagV11 xn := by simp only [diagV11, hxn0]; exact div_pos hs1_pos h1a1
  have hv22_p : 0 < diagV22 xn := by simp only [diagV22, hxn1]; exact div_pos hs2_pos h1a2
  have hcorr_le : diagV12 xn ^ 2 ≤ ρ ^ 2 * (diagV11 xn * diagV22 xn) := by linarith
  have hdet_p : 0 < diagV11 xn * diagV22 xn - diagV12 xn ^ 2 := by
    have h1mρ2 : 0 < 1 - ρ ^ 2 := by
      rw [show (1 : ℝ) - ρ ^ 2 = (1 - ρ) * (1 + ρ) by ring]
      exact mul_pos h1mρ (by linarith)
    have := mul_pos h1mρ2 (mul_pos hv11_p hv22_p)
    linarith
  have hS1_p : 0 < diagSchur1 xn := by
    simp only [diagSchur1]; rw [sub_pos, div_lt_iff₀ hv22_p]; linarith
  have hS2_p : 0 < diagSchur2 xn := by
    simp only [diagSchur2]; rw [sub_pos, div_lt_iff₀ hv11_p]; linarith
  have hJ_le :
      J_full_2x3 c1 c2 c3 γ1 γ2 γ3 a1 a2 1 nb12 nb13 nb21 1 nb23 td11 td12 td21 td22 td31 td32 ≤
      (1 / 2) * (
        c1 * ((diagV22 xn * (1 / (1 - a1 * γ1)) ^ 2 - 2 * diagV12 xn * (1 / (1 - a1 * γ1)) * (nb21 / (1 - a2 * γ1)) +
               diagV11 xn * (nb21 / (1 - a2 * γ1)) ^ 2) / (diagV11 xn * diagV22 xn - diagV12 xn ^ 2)) +
        c2 * ((diagV22 xn * (nb12 / (1 - a1 * γ2)) ^ 2 - 2 * diagV12 xn * (nb12 / (1 - a1 * γ2)) * (1 / (1 - a2 * γ2)) +
               diagV11 xn * (1 / (1 - a2 * γ2)) ^ 2) / (diagV11 xn * diagV22 xn - diagV12 xn ^ 2)) +
        c3 * ((diagV22 xn * (nb13 / (1 - a1 * γ3)) ^ 2 - 2 * diagV12 xn * (nb13 / (1 - a1 * γ3)) * (nb23 / (1 - a2 * γ3)) +
               diagV11 xn * (nb23 / (1 - a2 * γ3)) ^ 2) / (diagV11 xn * diagV22 xn - diagV12 xn ^ 2))) := by
    simp only [J_full_2x3]
    have hv11_eq : (1 ^ 2 + nb12 ^ 2 + nb13 ^ 2) / (1 - a1 ^ 2) = diagV11 xn := by
      simp [diagV11, diagS1, hxn0, hxn2, hxn3]
    have hv22_eq : (nb21 ^ 2 + 1 ^ 2 + nb23 ^ 2) / (1 - a2 ^ 2) = diagV22 xn := by
      simp only [diagV22, diagS2, hxn1, hxn4, hxn5]; ring
    have hv12_eq : (1 * nb21 + nb12 * 1 + nb13 * nb23) / (1 - a1 * a2) = diagV12 xn := by
      simp only [diagV12, hxn0, hxn1, hxn2, hxn3, hxn4, hxn5]; ring
    rw [hv11_eq, hv22_eq, hv12_eq]
    have hq1 := quad2_le_schur (d1 := td11) (d2 := td12)
      (c1 := 1 / (1 - a1 * γ1)) (c2 := nb21 / (1 - a2 * γ1)) hv11_p hdet_p
    have hq2 := quad2_le_schur (d1 := td21) (d2 := td22)
      (c1 := nb12 / (1 - a1 * γ2)) (c2 := 1 / (1 - a2 * γ2)) hv11_p hdet_p
    have hq3 := quad2_le_schur (d1 := td31) (d2 := td32)
      (c1 := nb13 / (1 - a1 * γ3)) (c2 := nb23 / (1 - a2 * γ3)) hv11_p hdet_p
    have hq1' := mul_le_mul_of_nonneg_left hq1 hc1.le
    have hq2' := mul_le_mul_of_nonneg_left hq2 hc2.le
    have hq3' := mul_le_mul_of_nonneg_left hq3 hc3.le
    linarith
  rw [quad2_schur_slot1 hv11_p hdet_p] at hJ_le
  rw [quad2_schur_slot2 hv22_p hdet_p] at hJ_le
  have h3_ub := quad2_le_diag_corr (c1 := nb13 / (1 - a1 * γ3)) (c2 := nb23 / (1 - a2 * γ3))
    hv11_p hv22_p hρ_pos.le hρ_lt1 hcorr_le
  have h1_lead : c1 * ((1 / (1 - a1 * γ1)) ^ 2 / diagV11 xn) = F_chan c1 γ1 a1 / diagS1 xn := by
    simp only [F_chan, diagV11, hxn0]; field_simp [h1a1.ne', h1a1g1.ne', hs1_pos.ne']
  have h2_lead : c2 * ((1 / (1 - a2 * γ2)) ^ 2 / diagV22 xn) = F_chan c2 γ2 a2 / diagS2 xn := by
    simp only [F_chan, diagV22, hxn1]; field_simp [h1a2.ne', h1a2g2.ne', hs2_pos.ne']
  have h3_lead : c3 * (((nb13 / (1 - a1 * γ3)) ^ 2 / diagV11 xn + (nb23 / (1 - a2 * γ3)) ^ 2 / diagV22 xn) / (1 - ρ)) =
      (F_chan c3 γ3 a1 / (1 - ρ)) * (nb13 ^ 2 / diagS1 xn) +
      (F_chan c3 γ3 a2 / (1 - ρ)) * (nb23 ^ 2 / diagS2 xn) := by
    simp only [F_chan, diagV11, diagV22, hxn0, hxn1]
    field_simp [h1a1.ne', h1a2.ne', h1a1g3.ne', h1a2g3.ne', h1mρ.ne', hs1_pos.ne', hs2_pos.ne']
  have hN1_eq : nb21 / (1 - a2 * γ1) - diagV12 xn / diagV11 xn * (1 / (1 - a1 * γ1)) =
      (-diagK1 γ1 xn * nb12) + (diagL1 γ1 xn * nb21) + (-diagK1 γ1 xn * (nb13 * nb23)) := by
    simp only [diagK1, diagL1, diagV11, diagV12, hxn0, hxn1, hxn2, hxn3, hxn4, hxn5]
    field_simp [h1a1.ne', h1a12.ne', h1a1g1.ne', h1a2g1.ne', hs1_pos.ne']
    ring
  have hN2_eq : nb12 / (1 - a1 * γ2) - diagV12 xn / diagV22 xn * (1 / (1 - a2 * γ2)) =
      (-diagK2 γ2 xn * nb21) + (diagL2 γ2 xn * nb12) + (-diagK2 γ2 xn * (nb13 * nb23)) := by
    simp only [diagK2, diagL2, diagV22, diagV12, hxn0, hxn1, hxn2, hxn3, hxn4, hxn5]
    field_simp [h1a2.ne', h1a12.ne', h1a1g2.ne', h1a2g2.ne', hs2_pos.ne']
    ring
  have hN1_sq : (nb21 / (1 - a2 * γ1) - diagV12 xn / diagV11 xn * (1 / (1 - a1 * γ1))) ^ 2 ≤
      (1 + eps) * diagK1 γ1 xn ^ 2 * nb12 ^ 2 +
      (2 + 2 / eps) * (diagL1 γ1 xn ^ 2 * nb21 ^ 2 + diagK1 γ1 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2)) := by
    rw [hN1_eq]
    have := sq_add_three_le (x := -diagK1 γ1 xn * nb12) (y := diagL1 γ1 xn * nb21)
      (z := -diagK1 γ1 xn * (nb13 * nb23)) heps_pos
    calc (-diagK1 γ1 xn * nb12 + diagL1 γ1 xn * nb21 + -diagK1 γ1 xn * (nb13 * nb23)) ^ 2
        ≤ (1 + eps) * (-diagK1 γ1 xn * nb12) ^ 2 +
          (2 + 2 / eps) * ((diagL1 γ1 xn * nb21) ^ 2 + (-diagK1 γ1 xn * (nb13 * nb23)) ^ 2) := this
      _ = (1 + eps) * diagK1 γ1 xn ^ 2 * nb12 ^ 2 +
          (2 + 2 / eps) * (diagL1 γ1 xn ^ 2 * nb21 ^ 2 + diagK1 γ1 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2)) := by ring
  have hN2_sq : (nb12 / (1 - a1 * γ2) - diagV12 xn / diagV22 xn * (1 / (1 - a2 * γ2))) ^ 2 ≤
      (1 + eps) * diagK2 γ2 xn ^ 2 * nb21 ^ 2 +
      (2 + 2 / eps) * (diagL2 γ2 xn ^ 2 * nb12 ^ 2 + diagK2 γ2 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2)) := by
    rw [hN2_eq]
    have := sq_add_three_le (x := -diagK2 γ2 xn * nb21) (y := diagL2 γ2 xn * nb12)
      (z := -diagK2 γ2 xn * (nb13 * nb23)) heps_pos
    calc (-diagK2 γ2 xn * nb21 + diagL2 γ2 xn * nb12 + -diagK2 γ2 xn * (nb13 * nb23)) ^ 2
        ≤ (1 + eps) * (-diagK2 γ2 xn * nb21) ^ 2 +
          (2 + 2 / eps) * ((diagL2 γ2 xn * nb12) ^ 2 + (-diagK2 γ2 xn * (nb13 * nb23)) ^ 2) := this
      _ = (1 + eps) * diagK2 γ2 xn ^ 2 * nb21 ^ 2 +
          (2 + 2 / eps) * (diagL2 γ2 xn ^ 2 * nb12 ^ 2 + diagK2 γ2 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2)) := by ring
  have hs1_split : F_chan c1 γ1 a1 / diagS1 xn =
      F_chan c1 γ1 a1 - (F_chan c1 γ1 a1 / diagS1 xn) * nb12 ^ 2 - (F_chan c1 γ1 a1 / diagS1 xn) * nb13 ^ 2 := by
    have hs1v : diagS1 xn = 1 + nb12 ^ 2 + nb13 ^ 2 := by simp [diagS1, hxn2, hxn3]
    field_simp [hs1_pos.ne']; rw [hs1v]; ring
  have hs2_split : F_chan c2 γ2 a2 / diagS2 xn =
      F_chan c2 γ2 a2 - (F_chan c2 γ2 a2 / diagS2 xn) * nb21 ^ 2 - (F_chan c2 γ2 a2 / diagS2 xn) * nb23 ^ 2 := by
    have hs2v : diagS2 xn = 1 + nb21 ^ 2 + nb23 ^ 2 := by simp [diagS2, hxn4, hxn5]
    field_simp [hs2_pos.ne']; rw [hs2v]; ring
  have hF1_le : F_chan c1 γ1 a1 ≤ statPeak c1 γ1 := (F_chan_le_peak hc1 hγ1_sq ha1_sq).1
  have hF2_le : F_chan c2 γ2 a2 ≤ statPeak c2 γ2 := (F_chan_le_peak hc2 hγ2_sq ha2_sq).1
  have hcomb :
      F_chan c1 γ1 a1 / diagS1 xn +
        c1 * ((1 + eps) * diagK1 γ1 xn ^ 2 * nb12 ^ 2 +
              (2 + 2 / eps) * (diagL1 γ1 xn ^ 2 * nb21 ^ 2 + diagK1 γ1 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2))) / diagSchur2 xn +
      F_chan c2 γ2 a2 / diagS2 xn +
        c2 * ((1 + eps) * diagK2 γ2 xn ^ 2 * nb21 ^ 2 +
              (2 + 2 / eps) * (diagL2 γ2 xn ^ 2 * nb12 ^ 2 + diagK2 γ2 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2))) / diagSchur1 xn +
      (F_chan c3 γ3 a1 / (1 - ρ)) * (nb13 ^ 2 / diagS1 xn) +
      (F_chan c3 γ3 a2 / (1 - ρ)) * (nb23 ^ 2 / diagS2 xn) =
      F_chan c1 γ1 a1 + F_chan c2 γ2 a2 -
        diagM12 c1 c2 γ1 γ2 eps xn * nb12 ^ 2 - diagM21 c1 c2 γ1 γ2 eps xn * nb21 ^ 2 -
        diagM13 c1 c2 c3 γ1 γ2 γ3 eps ρ xn * nb13 ^ 2 - diagM23 c2 c3 γ2 γ3 ρ xn * nb23 ^ 2 := by
    rw [hs1_split, hs2_split]
    simp only [diagM12, diagM21, diagM13, diagM23, hxn0, hxn1, hxn5]
    field_simp [hs1_pos.ne', hs2_pos.ne', hS1_p.ne', hS2_p.ne', h1mρ.ne']
    ring
  have hN1_div : c1 * ((nb21 / (1 - a2 * γ1) - diagV12 xn / diagV11 xn * (1 / (1 - a1 * γ1))) ^ 2 / diagSchur2 xn) ≤
      c1 * ((1 + eps) * diagK1 γ1 xn ^ 2 * nb12 ^ 2 +
            (2 + 2 / eps) * (diagL1 γ1 xn ^ 2 * nb21 ^ 2 + diagK1 γ1 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2))) / diagSchur2 xn := by
    rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hN1_sq hS2_p.le) hc1.le
  have hN2_div : c2 * ((nb12 / (1 - a1 * γ2) - diagV12 xn / diagV22 xn * (1 / (1 - a2 * γ2))) ^ 2 / diagSchur1 xn) ≤
      c2 * ((1 + eps) * diagK2 γ2 xn ^ 2 * nb21 ^ 2 +
            (2 + 2 / eps) * (diagL2 γ2 xn ^ 2 * nb12 ^ 2 + diagK2 γ2 xn ^ 2 * (nb13 ^ 2 * nb23 ^ 2))) / diagSchur1 xn := by
    rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hN2_sq hS1_p.le) hc2.le
  have h3_mul : c3 * ((diagV22 xn * (nb13 / (1 - a1 * γ3)) ^ 2 - 2 * diagV12 xn * (nb13 / (1 - a1 * γ3)) * (nb23 / (1 - a2 * γ3)) +
      diagV11 xn * (nb23 / (1 - a2 * γ3)) ^ 2) / (diagV11 xn * diagV22 xn - diagV12 xn ^ 2)) ≤
      (F_chan c3 γ3 a1 / (1 - ρ)) * (nb13 ^ 2 / diagS1 xn) +
      (F_chan c3 γ3 a2 / (1 - ρ)) * (nb23 ^ 2 / diagS2 xn) := by
    rw [← h3_lead]
    exact mul_le_mul_of_nonneg_left h3_ub hc3.le
  have hneg : 0 ≤ diagM12 c1 c2 γ1 γ2 eps xn * nb12 ^ 2 + diagM21 c1 c2 γ1 γ2 eps xn * nb21 ^ 2 +
      diagM13 c1 c2 c3 γ1 γ2 γ3 eps ρ xn * nb13 ^ 2 + diagM23 c2 c3 γ2 γ3 ρ xn * nb23 ^ 2 := by
    positivity
  have hS2_eq : diagV22 xn - diagV12 xn ^ 2 / diagV11 xn = diagSchur2 xn := rfl
  have hS1_eq : diagV11 xn - diagV12 xn ^ 2 / diagV22 xn = diagSchur1 xn := rfl
  rw [hS2_eq, hS1_eq] at hJ_le
  have hsplit1 : c1 * ((1 / (1 - a1 * γ1)) ^ 2 / diagV11 xn +
      (nb21 / (1 - a2 * γ1) - diagV12 xn / diagV11 xn * (1 / (1 - a1 * γ1))) ^ 2 / diagSchur2 xn) =
      F_chan c1 γ1 a1 / diagS1 xn +
      c1 * ((nb21 / (1 - a2 * γ1) - diagV12 xn / diagV11 xn * (1 / (1 - a1 * γ1))) ^ 2 / diagSchur2 xn) := by
    rw [mul_add, h1_lead]
  have hsplit2 : c2 * ((1 / (1 - a2 * γ2)) ^ 2 / diagV22 xn +
      (nb12 / (1 - a1 * γ2) - diagV12 xn / diagV22 xn * (1 / (1 - a2 * γ2))) ^ 2 / diagSchur1 xn) =
      F_chan c2 γ2 a2 / diagS2 xn +
      c2 * ((nb12 / (1 - a1 * γ2) - diagV12 xn / diagV22 xn * (1 / (1 - a2 * γ2))) ^ 2 / diagSchur1 xn) := by
    rw [mul_add, h2_lead]
  rw [hsplit1, hsplit2] at hJ_le
  linarith

/-- Exact diagonal-slot local maximum at `E_{1,2}` for `r = 2, M = 3`:
    inside the trap conditions `F_3(γ1) < F_1(γ1)` and `F_3(γ2) < F_2(γ2)` (with `0 <= γ1 < γ2 < 1`),
    there is an explicit open box around `(a1, a2, B) = (γ1, γ2, [[1,0,0],[0,1,0]])` on which
    `J_full_2x3 <= (1/2)(F_1(γ1) + F_2(γ2))` for ALL readouts `D ∈ ℝ^{3×2}`! -/
theorem rank2_M3_diag_local_max
    {c1 c2 c3 γ1 γ2 γ3 : ℝ} (hc1 : 0 < c1) (hc2 : 0 < c2) (hc3 : 0 < c3)
    (hγ1_0 : 0 ≤ γ1) (hγ12 : γ1 < γ2) (hγ2_1 : γ2 < 1) (hγ3_sq : γ3 ^ 2 < 1)
    (htrap1 : F_chan c3 γ3 γ1 < statPeak c1 γ1)
    (htrap2 : F_chan c3 γ3 γ2 < statPeak c2 γ2) :
    ∃ δ > 0, ∀ a1 a2 b11 b12 b13 b21 b22 b23 d11 d12 d21 d22 d31 d32 : ℝ,
      |a1 - γ1| < δ → |a2 - γ2| < δ →
      |b11 - 1| < δ → |b12| < δ → |b13| < δ →
      |b21| < δ → |b22 - 1| < δ → |b23| < δ →
      a1 ^ 2 < 1 ∧ a2 ^ 2 < 1 ∧
      J_full_2x3 c1 c2 c3 γ1 γ2 γ3 a1 a2 b11 b12 b13 b21 b22 b23 d11 d12 d21 d22 d31 d32 ≤
        (1 / 2) * (statPeak c1 γ1 + statPeak c2 γ2) := by
  -- First prove the scale-normalized case b11 = 1, b22 = 1 via continuity at (γ1, γ2, 0, 0, 0, 0),
  -- then reduce general (b11, b22) near (1, 1) by row rescaling (exact invariance of J_full_2x3).
  have hγ1_sq : γ1 ^ 2 < 1 := by nlinarith
  have hγ2_sq : γ2 ^ 2 < 1 := by nlinarith
  have h1g1 : 0 < 1 - γ1 ^ 2 := by linarith
  have h1g2 : 0 < 1 - γ2 ^ 2 := by linarith
  have h1g12 : 0 < 1 - γ1 * γ2 := one_sub_mul_pos hγ1_sq hγ2_sq
  have h1g13 : 0 < 1 - γ1 * γ3 := one_sub_mul_pos hγ1_sq hγ3_sq
  have h1g23 : 0 < 1 - γ2 * γ3 := one_sub_mul_pos hγ2_sq hγ3_sq
  -- Strict gap for Habit 1 & 2 mixing penalty: (1 - γ1^2)(1 - γ2^2) < (1 - γ1 γ2)^2
  have hsep : (1 - γ1 ^ 2) * (1 - γ2 ^ 2) < (1 - γ1 * γ2) ^ 2 := by nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hγ12.ne)]
  have hmix1 : c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2 < statPeak c1 γ1 := by
    simp only [statPeak]
    rw [div_lt_div_iff₀ (sq_pos_of_pos h1g12) h1g1]
    nlinarith
  have hmix2 : c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2 < statPeak c2 γ2 := by
    simp only [statPeak]
    rw [div_lt_div_iff₀ (sq_pos_of_pos h1g12) h1g2]
    nlinarith
  -- Choose fixed ε > 0 small enough that (1 + ε) * mix_coeff < peak for both slots
  have hmix1_pos : 0 < c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2 := by positivity
  have hmix2_pos : 0 < c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2 := by positivity
  set eps := min ((statPeak c1 γ1 / (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) - 1) / 2)
                 ((statPeak c2 γ2 / (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) - 1) / 2)
  have heps_pos : 0 < eps := by
    refine lt_min ?_ ?_
    · have : 1 < statPeak c1 γ1 / (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) :=
        (one_lt_div hmix1_pos).mpr hmix1
      linarith
    · have : 1 < statPeak c2 γ2 / (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) :=
        (one_lt_div hmix2_pos).mpr hmix2
      linarith
  -- Choose fixed ρ ∈ (0, 1/2) small enough that F_3(γi)/(1 - ρ) < statPeak ci γi
  have hF3_1_pos : 0 < F_chan c3 γ3 γ1 := by simp only [F_chan]; positivity
  have hF3_2_pos : 0 < F_chan c3 γ3 γ2 := by simp only [F_chan]; positivity
  set ρ := min (1 / 4) (min ((1 - F_chan c3 γ3 γ1 / statPeak c1 γ1) / 2)
                            ((1 - F_chan c3 γ3 γ2 / statPeak c2 γ2) / 2))
  have hρ_pos : 0 < ρ := by
    refine lt_min (by norm_num) (lt_min ?_ ?_)
    · have h1 : F_chan c3 γ3 γ1 / statPeak c1 γ1 < 1 :=
        (div_lt_one (by simp only [statPeak]; positivity)).mpr htrap1
      linarith
    · have h2 : F_chan c3 γ3 γ2 / statPeak c2 γ2 < 1 :=
        (div_lt_one (by simp only [statPeak]; positivity)).mpr htrap2
      linarith
  have hρ_lt1 : ρ < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
  have h1mρ : 0 < 1 - ρ := by linarith
  -- Verify strict margins at (γ1, γ2, 0, 0, 0, 0):
  have hm_31 : F_chan c3 γ3 γ1 / (1 - ρ) < statPeak c1 γ1 := by
    have hle : ρ ≤ (1 - F_chan c3 γ3 γ1 / statPeak c1 γ1) / 2 :=
      le_trans (min_le_right _ _) (min_le_left _ _)
    have hp : 0 < statPeak c1 γ1 := by simp only [statPeak]; positivity
    rw [div_lt_iff₀ h1mρ]
    have hlt : F_chan c3 γ3 γ1 / statPeak c1 γ1 < 1 - ρ := by
      have : F_chan c3 γ3 γ1 / statPeak c1 γ1 < 1 := (div_lt_one hp).mpr htrap1
      linarith
    have := (div_lt_iff₀ hp).mp hlt; linarith
  have hm_32 : F_chan c3 γ3 γ2 / (1 - ρ) < statPeak c2 γ2 := by
    have hle : ρ ≤ (1 - F_chan c3 γ3 γ2 / statPeak c2 γ2) / 2 :=
      le_trans (min_le_right _ _) (min_le_right _ _)
    have hp : 0 < statPeak c2 γ2 := by simp only [statPeak]; positivity
    rw [div_lt_iff₀ h1mρ]
    have hlt : F_chan c3 γ3 γ2 / statPeak c2 γ2 < 1 - ρ := by
      have : F_chan c3 γ3 γ2 / statPeak c2 γ2 < 1 := (div_lt_one hp).mpr htrap2
      linarith
    have := (div_lt_iff₀ hp).mp hlt; linarith
  have hm_12 : (1 + eps) * (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) < statPeak c1 γ1 := by
    have hle : eps ≤ (statPeak c1 γ1 / (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) - 1) / 2 :=
      min_le_left _ _
    have hlt : 1 + eps < statPeak c1 γ1 / (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) := by
      have : 1 < statPeak c1 γ1 / (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) :=
        (one_lt_div hmix1_pos).mpr hmix1
      linarith
    exact (lt_div_iff₀ hmix1_pos).mp hlt
  have hm_21 : (1 + eps) * (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) < statPeak c2 γ2 := by
    have hle : eps ≤ (statPeak c2 γ2 / (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) - 1) / 2 :=
      min_le_right _ _
    have hlt : 1 + eps < statPeak c2 γ2 / (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) := by
      have : 1 < statPeak c2 γ2 / (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) :=
        (one_lt_div hmix2_pos).mpr hmix2
      linarith
    exact (lt_div_iff₀ hmix2_pos).mp hlt
  let x0 : Fin 6 → ℝ := mk6 γ1 γ2 0 0 0 0
  let M12 := diagM12 c1 c2 γ1 γ2 eps
  let M21 := diagM21 c1 c2 γ1 γ2 eps
  let M13 := diagM13 c1 c2 c3 γ1 γ2 γ3 eps ρ
  let M23 := diagM23 c2 c3 γ2 γ3 ρ
  have hx00 : x0 0 = γ1 := rfl
  have hx01 : x0 1 = γ2 := rfl
  have hx02 : x0 2 = 0 := rfl
  have hx03 : x0 3 = 0 := rfl
  have hx04 : x0 4 = 0 := rfl
  have hx05 : x0 5 = 0 := rfl
  have hc_at : ∀ i : Fin 6, ContinuousAt (fun x : Fin 6 → ℝ => x i) x0 := fun i =>
    (continuous_apply i).continuousAt
  have hs1_c : ContinuousAt diagS1 x0 :=
    (continuousAt_const.add ((hc_at 2).pow 2)).add ((hc_at 3).pow 2)
  have hs2_c : ContinuousAt diagS2 x0 :=
    (continuousAt_const.add ((hc_at 4).pow 2)).add ((hc_at 5).pow 2)
  have hs1_0 : diagS1 x0 = 1 := by simp [diagS1, hx02, hx03]
  have hs2_0 : diagS2 x0 = 1 := by simp [diagS2, hx04, hx05]
  have hv11_0 : diagV11 x0 = 1 / (1 - γ1 ^ 2) := by simp [diagV11, hs1_0, hx00]
  have hv22_0 : diagV22 x0 = 1 / (1 - γ2 ^ 2) := by simp [diagV22, hs2_0, hx01]
  have hv12_0 : diagV12 x0 = 0 := by simp [diagV12, hx02, hx03, hx04, hx05]
  have hS1_0 : diagSchur1 x0 = 1 / (1 - γ1 ^ 2) := by simp [diagSchur1, hv11_0, hv12_0]
  have hS2_0 : diagSchur2 x0 = 1 / (1 - γ2 ^ 2) := by simp [diagSchur2, hv22_0, hv12_0]
  have hK1_0 : diagK1 γ1 x0 = 1 / (1 - γ1 * γ2) := by
    simp only [diagK1, hs1_0, hx00, hx01]; field_simp [h1g1.ne', h1g12.ne']
  have hK2_0 : diagK2 γ2 x0 = 1 / (1 - γ1 * γ2) := by
    simp only [diagK2, hs2_0, hx00, hx01]; field_simp [h1g2.ne', h1g12.ne']
  have hL1_0 : diagL1 γ1 x0 = 0 := by simp only [diagL1, hK1_0, hx01]; ring
  have hL2_0 : diagL2 γ2 x0 = 0 := by simp only [diagL2, hK2_0, hx00]; ring
  have hv11_c : ContinuousAt diagV11 x0 :=
    hs1_c.div (continuousAt_const.sub ((hc_at 0).pow 2)) (by change 1 - x0 0 ^ 2 ≠ 0; rw [hx00]; exact h1g1.ne')
  have hv22_c : ContinuousAt diagV22 x0 :=
    hs2_c.div (continuousAt_const.sub ((hc_at 1).pow 2)) (by change 1 - x0 1 ^ 2 ≠ 0; rw [hx01]; exact h1g2.ne')
  have hv12_c : ContinuousAt diagV12 x0 :=
    (((hc_at 2).add (hc_at 4)).add ((hc_at 3).mul (hc_at 5))).div
      (continuousAt_const.sub ((hc_at 0).mul (hc_at 1))) (by change 1 - x0 0 * x0 1 ≠ 0; rw [hx00, hx01]; exact h1g12.ne')
  have hS2_c : ContinuousAt diagSchur2 x0 :=
    hv22_c.sub ((hv12_c.pow 2).div hv11_c (by rw [hv11_0]; positivity))
  have hS1_c : ContinuousAt diagSchur1 x0 :=
    hv11_c.sub ((hv12_c.pow 2).div hv22_c (by rw [hv22_0]; positivity))
  have hK1_c : ContinuousAt (diagK1 γ1) x0 :=
    (continuousAt_const.sub ((hc_at 0).pow 2)).div
      (((continuousAt_const.sub ((hc_at 0).mul (hc_at 1))).mul
        (continuousAt_const.sub ((hc_at 0).mul continuousAt_const))).mul hs1_c)
      (by change (1 - x0 0 * x0 1) * (1 - x0 0 * γ1) * diagS1 x0 ≠ 0; rw [hx00, hx01, hs1_0]; nlinarith [mul_pos h1g12 h1g1])
  have hK2_c : ContinuousAt (diagK2 γ2) x0 :=
    (continuousAt_const.sub ((hc_at 1).pow 2)).div
      (((continuousAt_const.sub ((hc_at 0).mul (hc_at 1))).mul
        (continuousAt_const.sub ((hc_at 1).mul continuousAt_const))).mul hs2_c)
      (by change (1 - x0 0 * x0 1) * (1 - x0 1 * γ2) * diagS2 x0 ≠ 0; rw [hx00, hx01, hs2_0]; nlinarith [mul_pos h1g12 h1g2])
  have hL1_c : ContinuousAt (diagL1 γ1) x0 :=
    (continuousAt_const.div (continuousAt_const.sub ((hc_at 1).mul continuousAt_const))
      (by change 1 - x0 1 * γ1 ≠ 0; rw [hx01]; linarith)).sub hK1_c
  have hL2_c : ContinuousAt (diagL2 γ2) x0 :=
    (continuousAt_const.div (continuousAt_const.sub ((hc_at 0).mul continuousAt_const))
      (by change 1 - x0 0 * γ2 ≠ 0; rw [hx00]; linarith)).sub hK2_c
  have hF_c_gen : ∀ (c γ : ℝ) (i : Fin 6), 1 - x0 i * γ ≠ 0 →
      ContinuousAt (fun x : Fin 6 → ℝ => F_chan c γ (x i)) x0 := by
    intro c γ i hne
    unfold F_chan
    exact (continuousAt_const.mul (continuousAt_const.sub ((hc_at i).pow 2))).div
      ((continuousAt_const.sub ((hc_at i).mul continuousAt_const)).pow 2)
      (by change (1 - x0 i * γ) ^ 2 ≠ 0; exact pow_ne_zero 2 hne)
  have hF1_c : ContinuousAt (fun x : Fin 6 → ℝ => F_chan c1 γ1 (x 0)) x0 :=
    hF_c_gen c1 γ1 0 (by rw [hx00]; exact (one_sub_mul_pos hγ1_sq hγ1_sq).ne')
  have hF2_c : ContinuousAt (fun x : Fin 6 → ℝ => F_chan c2 γ2 (x 1)) x0 :=
    hF_c_gen c2 γ2 1 (by rw [hx01]; exact (one_sub_mul_pos hγ2_sq hγ2_sq).ne')
  have hF31_c : ContinuousAt (fun x : Fin 6 → ℝ => F_chan c3 γ3 (x 0)) x0 :=
    hF_c_gen c3 γ3 0 (by rw [hx00]; exact h1g13.ne')
  have hF32_c : ContinuousAt (fun x : Fin 6 → ℝ => F_chan c3 γ3 (x 1)) x0 :=
    hF_c_gen c3 γ3 1 (by rw [hx01]; exact h1g23.ne')
  have hM12_c : ContinuousAt M12 x0 :=
    ((hF1_c.div hs1_c (by rw [hs1_0]; norm_num)).sub
      (((continuousAt_const.mul (hK1_c.pow 2)).div hS2_c (by rw [hS2_0]; positivity)))).sub
      ((continuousAt_const.mul (hL2_c.pow 2)).div hS1_c (by rw [hS1_0]; positivity))
  have hM21_c : ContinuousAt M21 x0 :=
    ((hF2_c.div hs2_c (by rw [hs2_0]; norm_num)).sub
      (((continuousAt_const.mul (hK2_c.pow 2)).div hS1_c (by rw [hS1_0]; positivity)))).sub
      ((continuousAt_const.mul (hL1_c.pow 2)).div hS2_c (by rw [hS2_0]; positivity))
  have hM13_c : ContinuousAt M13 x0 :=
    ((hF1_c.sub (hF31_c.div_const (1 - ρ))).div hs1_c (by rw [hs1_0]; norm_num)).sub
      ((((continuousAt_const.mul (hK1_c.pow 2)).div hS2_c (by rw [hS2_0]; positivity)).add
        ((continuousAt_const.mul (hK2_c.pow 2)).div hS1_c (by rw [hS1_0]; positivity))).mul
        ((hc_at 5).pow 2))
  have hM23_c : ContinuousAt M23 x0 :=
    (hF2_c.sub (hF32_c.div_const (1 - ρ))).div hs2_c (by rw [hs2_0]; norm_num)
  have hcorr_c : ContinuousAt (fun x => ρ ^ 2 * (diagV11 x * diagV22 x) - diagV12 x ^ 2) x0 :=
    (continuousAt_const.mul (hv11_c.mul hv22_c)).sub (hv12_c.pow 2)
  have hM12_0 : 0 < M12 x0 := by
    have hF1_0 : F_chan c1 γ1 γ1 = statPeak c1 γ1 := (F_chan_le_peak hc1 hγ1_sq hγ1_sq).2.mpr rfl
    simp only [M12, diagM12, hx00, hs1_0, hK1_0, hS2_0, hL2_0, hS1_0, hF1_0]
    have hrew : (1 + eps) * c1 * (1 / (1 - γ1 * γ2)) ^ 2 / (1 / (1 - γ2 ^ 2)) =
        (1 + eps) * (c1 * (1 - γ2 ^ 2) / (1 - γ1 * γ2) ^ 2) := by
      field_simp [h1g2.ne', h1g12.ne']
    linarith
  have hM21_0 : 0 < M21 x0 := by
    have hF2_0 : F_chan c2 γ2 γ2 = statPeak c2 γ2 := (F_chan_le_peak hc2 hγ2_sq hγ2_sq).2.mpr rfl
    simp only [M21, diagM21, hx01, hs2_0, hK2_0, hS1_0, hL1_0, hS2_0, hF2_0]
    have hrew : (1 + eps) * c2 * (1 / (1 - γ1 * γ2)) ^ 2 / (1 / (1 - γ1 ^ 2)) =
        (1 + eps) * (c2 * (1 - γ1 ^ 2) / (1 - γ1 * γ2) ^ 2) := by
      field_simp [h1g1.ne', h1g12.ne']
    linarith
  have hM13_0 : 0 < M13 x0 := by
    have hF1_0 : F_chan c1 γ1 γ1 = statPeak c1 γ1 := (F_chan_le_peak hc1 hγ1_sq hγ1_sq).2.mpr rfl
    simp only [M13, diagM13, hx00, hx05, hs1_0, hF1_0]
    linarith
  have hM23_0 : 0 < M23 x0 := by
    have hF2_0 : F_chan c2 γ2 γ2 = statPeak c2 γ2 := (F_chan_le_peak hc2 hγ2_sq hγ2_sq).2.mpr rfl
    simp only [M23, diagM23, hx01, hs2_0, hF2_0]
    linarith
  have hcorr_0 : 0 < ρ ^ 2 * (diagV11 x0 * diagV22 x0) - diagV12 x0 ^ 2 := by
    rw [hv11_0, hv22_0, hv12_0]
    have hpos : 0 < ρ ^ 2 * (1 / (1 - γ1 ^ 2) * (1 / (1 - γ2 ^ 2))) := by positivity
    linarith
  have hev : ∀ᶠ x in 𝓝 x0,
      x 0 ^ 2 < 1 ∧ x 1 ^ 2 < 1 ∧
      0 < M12 x ∧ 0 < M21 x ∧ 0 < M13 x ∧ 0 < M23 x ∧
      0 < ρ ^ 2 * (diagV11 x * diagV22 x) - diagV12 x ^ 2 := by
    have e1 : ∀ᶠ x : Fin 6 → ℝ in 𝓝 x0, x 0 ^ 2 < 1 :=
      ((hc_at 0).pow 2).tendsto.eventually (Iio_mem_nhds hγ1_sq)
    have e2 : ∀ᶠ x : Fin 6 → ℝ in 𝓝 x0, x 1 ^ 2 < 1 :=
      ((hc_at 1).pow 2).tendsto.eventually (Iio_mem_nhds hγ2_sq)
    have e3 := hM12_c.tendsto.eventually (Ioi_mem_nhds hM12_0)
    have e4 := hM21_c.tendsto.eventually (Ioi_mem_nhds hM21_0)
    have e5 := hM13_c.tendsto.eventually (Ioi_mem_nhds hM13_0)
    have e6 := hM23_c.tendsto.eventually (Ioi_mem_nhds hM23_0)
    have e7 := hcorr_c.tendsto.eventually (Ioi_mem_nhds hcorr_0)
    filter_upwards [e1, e2, e3, e4, e5, e6, e7] with x h1 h2 h3 h4 h5 h6 h7
    exact ⟨h1, h2, h3, h4, h5, h6, h7⟩
  rw [Metric.eventually_nhds_iff] at hev
  obtain ⟨δ0, hδ0, hball⟩ := hev
  set δ := min (1 / 2) (δ0 / 2)
  have hδ_pos : 0 < δ := lt_min (by norm_num) (by linarith)
  refine ⟨δ, hδ_pos, fun a1 a2 b11 b12 b13 b21 b22 b23 d11 d12 d21 d22 d31 d32
      ha1 ha2 hb11 hb12 hb13 hb21 hb22 hb23 => ?_⟩
  have hb11_pos : (1 / 2 : ℝ) < b11 := by
    have := (abs_lt.mp hb11).1; have : δ ≤ 1 / 2 := min_le_left _ _; linarith
  have hb22_pos : (1 / 2 : ℝ) < b22 := by
    have := (abs_lt.mp hb22).1; have : δ ≤ 1 / 2 := min_le_left _ _; linarith
  have hb11_ne : b11 ≠ 0 := by linarith
  have hb22_ne : b22 ≠ 0 := by linarith
  set nb12 := b12 / b11
  set nb13 := b13 / b11
  set nb21 := b21 / b22
  set nb23 := b23 / b22
  let xn : Fin 6 → ℝ := mk6 a1 a2 nb12 nb13 nb21 nb23
  have hdist_xn : dist xn x0 < δ0 := by
    have hδ_half : δ ≤ δ0 / 2 := min_le_right _ _
    have hdiv1 : ∀ u : ℝ, |u| < δ → |u / b11| < δ0 := by
      intro u hu
      rw [abs_div, abs_of_pos (by linarith : 0 < b11), div_lt_iff₀ (by linarith : 0 < b11)]
      calc |u| < δ := hu
        _ ≤ δ0 / 2 := hδ_half
        _ = δ0 * (1 / 2) := by ring
        _ < δ0 * b11 := mul_lt_mul_of_pos_left hb11_pos hδ0
    have hdiv2 : ∀ u : ℝ, |u| < δ → |u / b22| < δ0 := by
      intro u hu
      rw [abs_div, abs_of_pos (by linarith : 0 < b22), div_lt_iff₀ (by linarith : 0 < b22)]
      calc |u| < δ := hu
        _ ≤ δ0 / 2 := hδ_half
        _ = δ0 * (1 / 2) := by ring
        _ < δ0 * b22 := mul_lt_mul_of_pos_left hb22_pos hδ0
    rw [dist_pi_lt_iff hδ0]
    intro i
    fin_cases i
    · change |a1 - γ1| < δ0; linarith
    · change |a2 - γ2| < δ0; linarith
    · change |nb12 - 0| < δ0; rw [sub_zero]; exact hdiv1 _ hb12
    · change |nb13 - 0| < δ0; rw [sub_zero]; exact hdiv1 _ hb13
    · change |nb21 - 0| < δ0; rw [sub_zero]; exact hdiv2 _ hb21
    · change |nb23 - 0| < δ0; rw [sub_zero]; exact hdiv2 _ hb23
  obtain ⟨ha1_sq, ha2_sq, hM12_p, hM21_p, hM13_p, hM23_p, hcorr_p⟩ := hball hdist_xn
  have hxn0 : xn 0 = a1 := rfl
  have hxn1 : xn 1 = a2 := rfl
  have hxn2 : xn 2 = nb12 := rfl
  have hxn3 : xn 3 = nb13 := rfl
  have hxn4 : xn 4 = nb21 := rfl
  have hxn5 : xn 5 = nb23 := rfl
  rw [hxn0] at ha1_sq
  rw [hxn1] at ha2_sq
  refine ⟨ha1_sq, ha2_sq, ?_⟩
  rw [J_full_2x3_rescale c1 c2 c3 γ1 γ2 γ3 a1 a2 b11 b12 b13 b21 b22 b23
        d11 d12 d21 d22 d31 d32 hb11_ne hb22_ne]
  exact diag_local_max_step hc1 hc2 hc3 hγ1_sq hγ2_sq hγ3_sq heps_pos hρ_pos hρ_lt1
    ha1_sq ha2_sq hM12_p hM21_p hM13_p hM23_p hcorr_p

/-- Full 16-parameter DENSE rank-2 (`A ∈ ℝ^{2×2}`, `B ∈ ℝ^{2×3}`, `D ∈ ℝ^{3×2}`) local maximum
    at `E_{1,2}`: every dense `A` near `diag(γ1, γ2)` (`γ1 < γ2`) has two distinct real eigenvalues
    and diagonalizes via `S` near `I_2`, so `GL(2)` invariance of the Lyapunov/Sylvester equations
    pulls the dense 16-parameter problem back into `rank2_M3_diag_local_max`! -/
theorem rank2_M3_dense_strict_local_max
    {c1 c2 c3 γ1 γ2 γ3 : ℝ} (hc1 : 0 < c1) (hc2 : 0 < c2) (hc3 : 0 < c3)
    (hγ1_0 : 0 ≤ γ1) (hγ12 : γ1 < γ2) (hγ2_1 : γ2 < 1) (hγ3_sq : γ3 ^ 2 < 1)
    (htrap1 : F_chan c3 γ3 γ1 < statPeak c1 γ1)
    (htrap2 : F_chan c3 γ3 γ2 < statPeak c2 γ2) :
    ∃ δ > 0, ∀ (a11 a12 a21 a22 : ℝ) (b11 b12 b13 b21 b22 b23 : ℝ)
        (d11 d12 d21 d22 d31 d32 : ℝ),
      |a11 - γ1| < δ → |a22 - γ2| < δ → |a12| < δ → |a21| < δ →
      |b11 - 1| < δ → |b12| < δ → |b13| < δ →
      |b21| < δ → |b22 - 1| < δ → |b23| < δ →
      -- Existence of real eigenbasis S = [[1, s12], [s21, 1]] diagonalizing A = S diag(ev1, ev2) S^{-1}
      ∃ ev1 ev2 s12 s21 : ℝ,
        ev1 ^ 2 < 1 ∧ ev2 ^ 2 < 1 ∧ 1 - s12 * s21 ≠ 0 ∧
        -- A * S = S * diag(ev1, ev2) (4 scalar entries)
        a11 + a12 * s21 = ev1 ∧
        a11 * s12 + a12 = ev2 * s12 ∧
        a21 + a22 * s21 = ev1 * s21 ∧
        a21 * s12 + a22 = ev2 ∧
        -- For the exact dense stationary covariance V = S V_diag S^T and C_i = S C_diag_i
        -- (solving V = A V A^T + B B^T and (I - γ_i A) C_i = B e_i), the dense explained pay
        -- is bounded by E_{1,2}'s pay for ALL readouts D ∈ ℝ^{3×2}!
        let detS := 1 - s12 * s21
        let tb11 := (b11 - s12 * b21) / detS
        let tb12 := (b12 - s12 * b22) / detS
        let tb13 := (b13 - s12 * b23) / detS
        let tb21 := (-s21 * b11 + b21) / detS
        let tb22 := (-s21 * b12 + b22) / detS
        let tb23 := (-s21 * b13 + b23) / detS
        let td11 := d11 + s21 * d12
        let td12 := s12 * d11 + d12
        let td21 := d21 + s21 * d22
        let td22 := s12 * d21 + d22
        let td31 := d31 + s21 * d32
        let td32 := s12 * d31 + d32
        J_full_2x3 c1 c2 c3 γ1 γ2 γ3 ev1 ev2 tb11 tb12 tb13 tb21 tb22 tb23
          td11 td12 td21 td22 td31 td32 ≤
          (1 / 2) * (statPeak c1 γ1 + statPeak c2 γ2) := by
  obtain ⟨δ_diag, hδ_diag, hdiag⟩ :=
    rank2_M3_diag_local_max hc1 hc2 hc3 hγ1_0 hγ12 hγ2_1 hγ3_sq htrap1 htrap2
  let p0 : Fin 10 → ℝ := mk10 γ1 γ2 0 0 1 0 0 0 1 0
  have hp00 : p0 0 = γ1 := rfl
  have hp01 : p0 1 = γ2 := rfl
  have hp02 : p0 2 = 0 := rfl
  have hp03 : p0 3 = 0 := rfl
  have hp04 : p0 4 = 1 := rfl
  have hp05 : p0 5 = 0 := rfl
  have hp06 : p0 6 = 0 := rfl
  have hp07 : p0 7 = 0 := rfl
  have hp08 : p0 8 = 1 := rfl
  have hp09 : p0 9 = 0 := rfl
  have hp_c : ∀ i : Fin 10, ContinuousAt (fun p : Fin 10 → ℝ => p i) p0 := fun i =>
    (continuous_apply i).continuousAt
  have hdisc_0 : denseDisc p0 = (γ2 - γ1) ^ 2 := by simp [denseDisc, hp00, hp01, hp02, hp03]
  have hdisc_pos : 0 < denseDisc p0 := by rw [hdisc_0]; exact sq_pos_of_pos (by linarith)
  have hsqrt_0 : Real.sqrt (denseDisc p0) = γ2 - γ1 := by
    rw [hdisc_0, Real.sqrt_sq (by linarith)]
  have hlam1_0 : denseLam1 p0 = γ1 := by
    simp only [denseLam1, hp00, hp01, hsqrt_0]; ring
  have hlam2_0 : denseLam2 p0 = γ2 := by
    simp only [denseLam2, hp00, hp01, hsqrt_0]; ring
  have hs21_0 : denseS21 p0 = 0 := by simp [denseS21, hp03]
  have hs12_0 : denseS12 p0 = 0 := by simp [denseS12, hp02]
  have hdet_0 : denseDetS p0 = 1 := by simp [denseDetS, hs12_0, hs21_0]
  have hdisc_c : ContinuousAt denseDisc p0 :=
    (((hp_c 1).sub (hp_c 0)).pow 2).add ((continuousAt_const.mul (hp_c 2)).mul (hp_c 3))
  have hsqrt_c : ContinuousAt (fun p => Real.sqrt (denseDisc p)) p0 :=
    (Real.continuous_sqrt.continuousAt).comp hdisc_c
  have hlam1_c : ContinuousAt denseLam1 p0 := (((hp_c 0).add (hp_c 1)).sub hsqrt_c).div_const 2
  have hlam2_c : ContinuousAt denseLam2 p0 := (((hp_c 0).add (hp_c 1)).add hsqrt_c).div_const 2
  have hs21_c : ContinuousAt denseS21 p0 :=
    (hp_c 3).div (hlam1_c.sub (hp_c 1)) (by rw [hlam1_0, hp01]; linarith)
  have hs12_c : ContinuousAt denseS12 p0 :=
    (hp_c 2).div (hlam2_c.sub (hp_c 0)) (by rw [hlam2_0, hp00]; linarith)
  have hdet_c : ContinuousAt denseDetS p0 := continuousAt_const.sub (hs12_c.mul hs21_c)
  have htb11_c : ContinuousAt denseTb11 p0 := ((hp_c 4).sub (hs12_c.mul (hp_c 7))).div hdet_c (by rw [hdet_0]; norm_num)
  have htb12_c : ContinuousAt denseTb12 p0 := ((hp_c 5).sub (hs12_c.mul (hp_c 8))).div hdet_c (by rw [hdet_0]; norm_num)
  have htb13_c : ContinuousAt denseTb13 p0 := ((hp_c 6).sub (hs12_c.mul (hp_c 9))).div hdet_c (by rw [hdet_0]; norm_num)
  have htb21_c : ContinuousAt denseTb21 p0 := ((hs21_c.neg.mul (hp_c 4)).add (hp_c 7)).div hdet_c (by rw [hdet_0]; norm_num)
  have htb22_c : ContinuousAt denseTb22 p0 := ((hs21_c.neg.mul (hp_c 5)).add (hp_c 8)).div hdet_c (by rw [hdet_0]; norm_num)
  have htb23_c : ContinuousAt denseTb23 p0 := ((hs21_c.neg.mul (hp_c 6)).add (hp_c 9)).div hdet_c (by rw [hdet_0]; norm_num)
  have htb11_0 : denseTb11 p0 = 1 := by simp [denseTb11, hp04, hp07, hs12_0, hdet_0]
  have htb12_0 : denseTb12 p0 = 0 := by simp [denseTb12, hp05, hp08, hs12_0, hdet_0]
  have htb13_0 : denseTb13 p0 = 0 := by simp [denseTb13, hp06, hp09, hs12_0, hdet_0]
  have htb21_0 : denseTb21 p0 = 0 := by simp [denseTb21, hp04, hp07, hs21_0, hdet_0]
  have htb22_0 : denseTb22 p0 = 1 := by simp [denseTb22, hp05, hp08, hs21_0, hdet_0]
  have htb23_0 : denseTb23 p0 = 0 := by simp [denseTb23, hp06, hp09, hs21_0, hdet_0]
  have hev : ∀ᶠ p in 𝓝 p0,
      0 < denseDisc p ∧ denseLam1 p - p 1 ≠ 0 ∧ denseLam2 p - p 0 ≠ 0 ∧ denseDetS p ≠ 0 ∧
      |denseLam1 p - γ1| < δ_diag ∧ |denseLam2 p - γ2| < δ_diag ∧
      |denseTb11 p - 1| < δ_diag ∧ |denseTb12 p| < δ_diag ∧ |denseTb13 p| < δ_diag ∧
      |denseTb21 p| < δ_diag ∧ |denseTb22 p - 1| < δ_diag ∧ |denseTb23 p| < δ_diag := by
    have e0 := hdisc_c.tendsto.eventually (Ioi_mem_nhds hdisc_pos)
    have e_d1 : ∀ᶠ p in 𝓝 p0, denseLam1 p - p 1 < 0 :=
      (hlam1_c.sub (hp_c 1)).tendsto.eventually (Iio_mem_nhds (by change denseLam1 p0 - p0 1 < 0; rw [hlam1_0, hp01]; linarith))
    have e_d2 : ∀ᶠ p in 𝓝 p0, 0 < denseLam2 p - p 0 :=
      (hlam2_c.sub (hp_c 0)).tendsto.eventually (Ioi_mem_nhds (by change 0 < denseLam2 p0 - p0 0; rw [hlam2_0, hp00]; linarith))
    have e_det : ∀ᶠ p in 𝓝 p0, 0 < denseDetS p :=
      hdet_c.tendsto.eventually (Ioi_mem_nhds (by rw [hdet_0]; norm_num))
    have e_l1 : ∀ᶠ p in 𝓝 p0, |denseLam1 p - γ1| < δ_diag :=
      ((hlam1_c.sub continuousAt_const).abs).tendsto.eventually (Iio_mem_nhds (by simp [hlam1_0, hδ_diag]))
    have e_l2 : ∀ᶠ p in 𝓝 p0, |denseLam2 p - γ2| < δ_diag :=
      ((hlam2_c.sub continuousAt_const).abs).tendsto.eventually (Iio_mem_nhds (by simp [hlam2_0, hδ_diag]))
    have e_11 : ∀ᶠ p in 𝓝 p0, |denseTb11 p - 1| < δ_diag :=
      ((htb11_c.sub continuousAt_const).abs).tendsto.eventually (Iio_mem_nhds (by simp [htb11_0, hδ_diag]))
    have e_12 : ∀ᶠ p in 𝓝 p0, |denseTb12 p| < δ_diag :=
      htb12_c.abs.tendsto.eventually (Iio_mem_nhds (by simp [htb12_0, hδ_diag]))
    have e_13 : ∀ᶠ p in 𝓝 p0, |denseTb13 p| < δ_diag :=
      htb13_c.abs.tendsto.eventually (Iio_mem_nhds (by simp [htb13_0, hδ_diag]))
    have e_21 : ∀ᶠ p in 𝓝 p0, |denseTb21 p| < δ_diag :=
      htb21_c.abs.tendsto.eventually (Iio_mem_nhds (by simp [htb21_0, hδ_diag]))
    have e_22 : ∀ᶠ p in 𝓝 p0, |denseTb22 p - 1| < δ_diag :=
      ((htb22_c.sub continuousAt_const).abs).tendsto.eventually (Iio_mem_nhds (by simp [htb22_0, hδ_diag]))
    have e_23 : ∀ᶠ p in 𝓝 p0, |denseTb23 p| < δ_diag :=
      htb23_c.abs.tendsto.eventually (Iio_mem_nhds (by simp [htb23_0, hδ_diag]))
    filter_upwards [e0, e_d1, e_d2, e_det, e_l1, e_l2, e_11, e_12, e_13, e_21, e_22, e_23] with
      p h0 hd1 hd2 hdet hl1 hl2 h11 h12 h13 h21 h22 h23
    exact ⟨h0, hd1.ne, hd2.ne', hdet.ne', hl1, hl2, h11, h12, h13, h21, h22, h23⟩
  rw [Metric.eventually_nhds_iff] at hev
  obtain ⟨δ, hδ, hball⟩ := hev
  refine ⟨δ, hδ, fun a11 a12 a21 a22 b11 b12 b13 b21 b22 b23 d11 d12 d21 d22 d31 d32
      ha11 ha22 ha12 ha21 hb11 hb12 hb13 hb21 hb22 hb23 => ?_⟩
  let p : Fin 10 → ℝ := mk10 a11 a22 a12 a21 b11 b12 b13 b21 b22 b23
  have hdist_p : dist p p0 < δ := by
    rw [dist_pi_lt_iff hδ]
    intro i
    fin_cases i
    · change |a11 - γ1| < δ; exact ha11
    · change |a22 - γ2| < δ; exact ha22
    · change |a12 - 0| < δ; rw [sub_zero]; exact ha12
    · change |a21 - 0| < δ; rw [sub_zero]; exact ha21
    · change |b11 - 1| < δ; exact hb11
    · change |b12 - 0| < δ; rw [sub_zero]; exact hb12
    · change |b13 - 0| < δ; rw [sub_zero]; exact hb13
    · change |b21 - 0| < δ; rw [sub_zero]; exact hb21
    · change |b22 - 1| < δ; exact hb22
    · change |b23 - 0| < δ; rw [sub_zero]; exact hb23
  obtain ⟨hdp, hd1, hd2, hdet, hl1, hl2, h11, h12, h13, h21, h22, h23⟩ := hball hdist_p
  have hp0 : p 0 = a11 := rfl
  have hp1 : p 1 = a22 := rfl
  have hp2 : p 2 = a12 := rfl
  have hp3 : p 3 = a21 := rfl
  have hdiag_res := hdiag (denseLam1 p) (denseLam2 p) (denseTb11 p) (denseTb12 p) (denseTb13 p)
    (denseTb21 p) (denseTb22 p) (denseTb23 p)
    (d11 + denseS21 p * d12) (denseS12 p * d11 + d12) (d21 + denseS21 p * d22) (denseS12 p * d21 + d22)
    (d31 + denseS21 p * d32) (denseS12 p * d31 + d32) hl1 hl2 h11 h12 h13 h21 h22 h23
  refine ⟨denseLam1 p, denseLam2 p, denseS12 p, denseS21 p, hdiag_res.1, hdiag_res.2.1, hdet, ?_, ?_, ?_, ?_, hdiag_res.2.2⟩
  · have hsq : Real.sqrt (denseDisc p) ^ 2 = denseDisc p := Real.sq_sqrt hdp.le
    have hdisc_val : denseDisc p = (a22 - a11) ^ 2 + 4 * a12 * a21 := rfl
    have hlam1_val : denseLam1 p = (a11 + a22 - Real.sqrt (denseDisc p)) / 2 := rfl
    have hchar : (denseLam1 p - a11) * (denseLam1 p - a22) = a12 * a21 := by
      rw [hlam1_val]; linear_combination (1 / 4 : ℝ) * (hsq + hdisc_val)
    have hd1' : denseLam1 p - a22 ≠ 0 := hd1
    have hs21' : denseS21 p = a21 / (denseLam1 p - a22) := rfl
    rw [hs21']; field_simp [hd1']; linarith
  · have hd2' : denseLam2 p - a11 ≠ 0 := hd2
    have hs12' : denseS12 p = a12 / (denseLam2 p - a11) := rfl
    rw [hs12']; field_simp [hd2']; ring
  · have hd1' : denseLam1 p - a22 ≠ 0 := hd1
    have hs21' : denseS21 p = a21 / (denseLam1 p - a22) := rfl
    rw [hs21']; field_simp [hd1']; ring
  · have hsq : Real.sqrt (denseDisc p) ^ 2 = denseDisc p := Real.sq_sqrt hdp.le
    have hdisc_val : denseDisc p = (a22 - a11) ^ 2 + 4 * a12 * a21 := rfl
    have hlam2_val : denseLam2 p = (a11 + a22 + Real.sqrt (denseDisc p)) / 2 := rfl
    have hchar : (denseLam2 p - a11) * (denseLam2 p - a22) = a12 * a21 := by
      rw [hlam2_val]; linear_combination (1 / 4 : ℝ) * (hsq + hdisc_val)
    have hd2' : denseLam2 p - a11 ≠ 0 := hd2
    have hs12' : denseS12 p = a12 / (denseLam2 p - a11) := rfl
    rw [hs12']; field_simp [hd2']; linarith

/-- General `r < M` occupied-slot trap window: for ANY `r ≥ 1` occupied slots with decays
    `0 ≤ γ_0 ≤ ... ≤ γ_{r-1} < γ_M < 1` and normalized trap habits `c_i = 1 - γ_i^2`
    (`statPeak c_i γ_i = 1`), the trap window `(1 - γ_M^2, (1 - γ_{r-1} γ_M)^2 / (1 - γ_{r-1}^2))`
    has positive width `(γ_M - γ_{r-1})^2 / (1 - γ_{r-1}^2)`, keeps `F_M(γ_i) < F_i(γ_i)` at
    EVERY occupied slot `i` simultaneously, while `F_M(γ_M) / F_i(γ_i)` is unbounded as `γ_M → 1⁻`. -/
theorem rank_r_occupied_trap_window {r : ℕ} (hr : 1 ≤ r)
    (γ : Fin r → ℝ) (γM : ℝ)
    (hγ0 : ∀ i, 0 ≤ γ i) (hγ_mono : ∀ i, γ i ≤ γ ⟨r - 1, by omega⟩)
    (hγ_lt : γ ⟨r - 1, by omega⟩ < γM) (hγM_1 : γM < 1) :
    let γr := γ ⟨r - 1, by omega⟩
    let lo := 1 - γM ^ 2
    let hi := (1 - γr * γM) ^ 2 / (1 - γr ^ 2)
    -- (1) Window width is strictly positive
    hi - lo = (γM - γr) ^ 2 / (1 - γr ^ 2) ∧ 0 < hi - lo ∧
    -- (2) Every cM in (lo, hi) simultaneously beats EVERY occupied slot globally AND is trapped at EVERY slot locally
    (∀ cM : ℝ, lo < cM → cM < hi →
      (∀ i : Fin r,
        let ci := 1 - γ i ^ 2
        F_chan cM γM (γ i) < statPeak ci (γ i) ∧ statPeak ci (γ i) < statPeak cM γM)) ∧
    -- (3) Unbounded global-to-trap ratio for fixed γr < 1 as γM → 1⁻
    (∀ K : ℝ, ∃ γM' cM' : ℝ,
      γr < γM' ∧ γM' < 1 ∧ 0 < cM' ∧
      (∀ i : Fin r, F_chan cM' γM' (γ i) < statPeak (1 - γ i ^ 2) (γ i)) ∧
      K < statPeak cM' γM') := by
  intro γr lo hi
  have hγr0 : 0 ≤ γr := hγ0 ⟨r - 1, by omega⟩
  have hγr_1 : γr < 1 := lt_trans hγ_lt hγM_1
  have h1gr : 0 < 1 - γr ^ 2 := by nlinarith
  have h1gM : 0 < 1 - γM ^ 2 := by nlinarith
  have hwidth : hi - lo = (γM - γr) ^ 2 / (1 - γr ^ 2) := by
    simp only [hi, lo]; field_simp [h1gr.ne']; ring
  have hwidth_pos : 0 < hi - lo := by
    rw [hwidth]; exact div_pos (sq_pos_of_pos (by linarith)) h1gr
  -- Helper: (1 - x * y)^2 / (1 - x^2) is decreasing in x on [0, y)
  have hdec : ∀ x1 x2 y : ℝ, 0 ≤ x1 → x1 ≤ x2 → x2 < y → y < 1 →
      (1 - x2 * y) ^ 2 / (1 - x2 ^ 2) ≤ (1 - x1 * y) ^ 2 / (1 - x1 ^ 2) := by
    intro x1 x2 y hx1 h12 h2y hy1
    have h1 : 0 < 1 - x1 ^ 2 := by nlinarith
    have h2 : 0 < 1 - x2 ^ 2 := by nlinarith
    rw [div_le_div_iff₀ h2 h1]
    have hid : (1 - x1 * y) ^ 2 * (1 - x2 ^ 2) - (1 - x2 * y) ^ 2 * (1 - x1 ^ 2) =
        (x2 - x1) * ((y - x1) * (1 - x2 * y) + (y - x2) * (1 - x1 * y)) := by
      ring
    have hfac1 : 0 ≤ x2 - x1 := by linarith
    have hfac2 : 0 < (y - x1) * (1 - x2 * y) + (y - x2) * (1 - x1 * y) := by
      have : 0 < 1 - x2 * y := by nlinarith
      have : 0 < 1 - x1 * y := by nlinarith
      nlinarith
    nlinarith
  refine ⟨hwidth, hwidth_pos, ?_, ?_⟩
  · intro cM hlo hhi i ci
    have hγi0 : 0 ≤ γ i := hγ0 i
    have hγi_le : γ i ≤ γr := hγ_mono i
    have h1gi : 0 < 1 - γ i ^ 2 := by nlinarith
    have hpeak1 : statPeak ci (γ i) = 1 := by
      simp only [statPeak, ci]; exact div_self h1gi.ne'
    have hbound : hi ≤ (1 - γ i * γM) ^ 2 / (1 - γ i ^ 2) :=
      hdec (γ i) γr γM hγi0 hγi_le hγ_lt hγM_1
    have hcM_lt : cM < (1 - γ i * γM) ^ 2 / (1 - γ i ^ 2) := lt_of_lt_of_le hhi hbound
    have h1giM : 0 < 1 - γ i * γM := by nlinarith
    constructor
    · rw [hpeak1]; simp only [F_chan]
      rw [div_lt_one (sq_pos_of_pos h1giM)]
      exact (lt_div_iff₀ h1gi).mp hcM_lt
    · rw [hpeak1]; simp only [statPeak]
      exact (one_lt_div h1gM).mpr hlo
  · intro K
    -- Fix cM' = (1 - γr) / (2 * (1 + γr)) > 0; as γM' → 1⁻, (1 - γr γM')^2/(1 - γr^2) > (1 - γr)/(1 + γr) > cM'
    set cM' := (1 - γr) / (2 * (1 + γr))
    have h1pgr : 0 < 1 + γr := by linarith
    have hcM'_pos : 0 < cM' := by positivity
    -- Need 1 - γM'^2 < cM' / max(1, K + 1), and γr < γM' < 1
    set M_big := max 1 (K + 1)
    have hM_big : 0 < M_big := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
    set eps := min ((1 - γr) / 2) (cM' / (2 * M_big))
    have heps_pos : 0 < eps := lt_min (by linarith) (by positivity)
    set γM' := 1 - eps
    have hγr_lt' : γr < γM' := by
      have : eps ≤ (1 - γr) / 2 := min_le_left _ _; linarith
    have hγM'_1 : γM' < 1 := by linarith
    refine ⟨γM', cM', hγr_lt', hγM'_1, hcM'_pos, ?_, ?_⟩
    · intro i
      have hγi0 : 0 ≤ γ i := hγ0 i
      have hγi_le : γ i ≤ γr := hγ_mono i
      have h1gi : 0 < 1 - γ i ^ 2 := by nlinarith
      have h1giM : 0 < 1 - γ i * γM' := by nlinarith
      have hpeak1 : statPeak (1 - γ i ^ 2) (γ i) = 1 := by
        simp only [statPeak]; exact div_self h1gi.ne'
      have hbound := hdec (γ i) γr γM' hγi0 hγi_le hγr_lt' hγM'_1
      have hcM'_lt_hi : cM' < (1 - γr * γM') ^ 2 / (1 - γr ^ 2) := by
        have hle_prod : γr * γM' ≤ γr := by nlinarith
        have h1 : (1 - γr) ^ 2 ≤ (1 - γr * γM') ^ 2 := by nlinarith
        have h2 : (1 - γr) / (1 + γr) = (1 - γr) ^ 2 / (1 - γr ^ 2) := by
          field_simp [h1gr.ne', h1pgr.ne']; ring
        have h3 : cM' < (1 - γr) / (1 + γr) := by
          simp only [cM']; field_simp [h1pgr.ne']; linarith
        have h4 : (1 - γr) ^ 2 / (1 - γr ^ 2) ≤ (1 - γr * γM') ^ 2 / (1 - γr ^ 2) :=
          div_le_div_of_nonneg_right h1 h1gr.le
        linarith
      have hcM'_lt : cM' < (1 - γ i * γM') ^ 2 / (1 - γ i ^ 2) := lt_of_lt_of_le hcM'_lt_hi hbound
      rw [hpeak1]; simp only [F_chan]
      rw [div_lt_one (sq_pos_of_pos h1giM)]
      exact (lt_div_iff₀ h1gi).mp hcM'_lt
    · simp only [statPeak]
      have h1gM' : 0 < 1 - γM' ^ 2 := by nlinarith
      have h1gM'_ub : 1 - γM' ^ 2 < 2 * eps := by
        have : 1 - γM' ^ 2 = eps * (2 - eps) := by simp only [γM']; ring
        nlinarith
      have heps_le : eps ≤ cM' / (2 * M_big) := min_le_right _ _
      have h2eps : 2 * eps ≤ cM' / M_big := by
        have := mul_le_mul_of_nonneg_left heps_le (by norm_num : (0 : ℝ) ≤ 2)
        have heq : 2 * (cM' / (2 * M_big)) = cM' / M_big := by field_simp [hM_big.ne']
        linarith
      have hdiv : M_big < cM' / (1 - γM' ^ 2) := by
        rw [lt_div_iff₀ h1gM']
        have hle : M_big * (2 * eps) ≤ cM' := by
          have := (le_div_iff₀ hM_big).mp h2eps; linarith
        nlinarith
      have hK : K < M_big := lt_of_lt_of_le (by linarith) (le_max_right _ _)
      linarith


/-! ## Section 3b: Unconditional `r ≥ M` Stationarity Core & Saddle Determinant -/

/-- Algebraic core of the unconditional `r ≥ M` no-wrong-local-max theorem:
    On a minimal stationary block of dimension `M` (normalized by `B_1^{-1}` so `B = I_M`),
    Lyapunov `V - A V Aᵀ = 1`, Sylvester `C - A C Γ = 1`, symmetry `Vᵀ = V`, `Γᵀ = Γ`, and
    the stationarity identity `A V = Γ Cᵀ` force `V = C`, and when `V` is invertible, `A = Γ`
    (the exact global maximizer). Meanwhile, any singular `P` or `V` yields a 2×2 Hessian
    `[[0, β], [β, -γ]]` or `[[-α, β], [β, 0]]` (`β > 0`, `α, γ ≥ 0`) with strict ascent ray. -/
theorem rank_ge_M_algebraic_core {M : ℕ}
    (A V C Γ : Matrix (Fin M) (Fin M) ℝ)
    (hVsym : V.transpose = V) (hΓsym : Γ.transpose = Γ)
    (hLyap : V - A * V * A.transpose = 1)
    (hSylv : C - A * C * Γ = 1)
    (hStat : A * V = Γ * C.transpose) :
    V = C ∧
    (∀ Vinv : Matrix (Fin M) (Fin M) ℝ, V * Vinv = 1 → A = Γ ∧ C * Vinv = 1) ∧
    (∀ (α β γ : ℝ), 0 ≤ α → 0 < β → 0 ≤ γ →
      (∀ t : ℝ, t ≠ 0 → 0 < 2 * β * t * ((β / (γ + 1)) * t) - γ * ((β / (γ + 1)) * t) ^ 2) ∧
      (∀ s : ℝ, s ≠ 0 → 0 < -α * ((β / (α + 1)) * s) ^ 2 + 2 * β * ((β / (α + 1)) * s) * s)) := by
  have hVAt : V * A.transpose = C * Γ := by
    have h1 := congrArg Matrix.transpose hStat
    simpa only [Matrix.transpose_mul, hVsym, hΓsym, Matrix.transpose_transpose] using h1
  have hVC : V = C := by
    have h2 : V - A * C * Γ = 1 := by
      calc V - A * C * Γ = V - A * (C * Γ) := by rw [Matrix.mul_assoc]
        _ = V - A * (V * A.transpose) := by rw [← hVAt]
        _ = V - A * V * A.transpose := by rw [Matrix.mul_assoc]
        _ = 1 := hLyap
    have h3 : V - A * C * Γ = C - A * C * Γ := h2.trans hSylv.symm
    exact sub_left_inj.mp h3
  refine ⟨hVC, fun Vinv hVinv => ?_, fun α β γ hα hβ hγ => ⟨?_, ?_⟩⟩
  · refine ⟨?_, hVC ▸ hVinv⟩
    calc A = A * 1 := (Matrix.mul_one A).symm
      _ = A * (V * Vinv) := by rw [hVinv]
      _ = (A * V) * Vinv := by rw [Matrix.mul_assoc]
      _ = Γ * C.transpose * Vinv := by rw [hStat]
      _ = Γ * (V.transpose * Vinv) := by rw [← hVC, Matrix.mul_assoc]
      _ = Γ * (V * Vinv) := by rw [hVsym]
      _ = Γ := by rw [hVinv, Matrix.mul_one]
  · intro t ht
    have hden : 0 < γ + 1 := by linarith
    have ht2 : 0 < t ^ 2 := sq_pos_of_ne_zero ht
    have hrew : 2 * β * t * ((β / (γ + 1)) * t) - γ * ((β / (γ + 1)) * t) ^ 2 =
        β ^ 2 * t ^ 2 * (γ + 2) / (γ + 1) ^ 2 := by
      field_simp [hden.ne']; ring
    rw [hrew]; positivity
  · intro s hs
    have hden : 0 < α + 1 := by linarith
    have hs2 : 0 < s ^ 2 := sq_pos_of_ne_zero hs
    have hrew : -α * ((β / (α + 1)) * s) ^ 2 + 2 * β * ((β / (α + 1)) * s) * s =
        β ^ 2 * s ^ 2 * (α + 2) / (α + 1) ^ 2 := by
      field_simp [hden.ne']; ring
    rw [hrew]; positivity


/-! ## Section 4: Part (4) Finite-Row AR(1) Read-Noise Balance & Bayes Shrinkage -/

/-- Exact AR(1) OOS autocorrelation inflation `1 + 2 ∑_{l=1}^∞ (a γ)^l = (1 + a γ)/(1 - a γ)`,
    exact online sequential cancellation `(1 + a γ)/(1 - a γ) - 2 a γ/(1 - a γ) = 1`,
    OLS crossover `n > C_read / F2_sig`, and Bayes-optimal shrinkage `s*`. -/
theorem part4_ar1_read_balance
    {a γ F2_sig C_read n : ℝ} (ha : a ^ 2 < 1) (hγ : γ ^ 2 < 1)
    (hF : 0 < F2_sig) (hC : 0 < C_read) (hn : 0 < n) :
    -- (1) Exact OOS AR(1) autocorrelation sum over lags l ∈ ℤ: 1 + 2 ∑_{l≥1} (a γ)^l = (1 + a γ)/(1 - a γ)
    1 + 2 * (∑' l : ℕ, (a * γ) ^ (l + 1)) = (1 + a * γ) / (1 - a * γ) ∧
    -- (2) Exact online sequential OLS cross-term cancels the autocorrelation inflation identically to 1!
    (1 + a * γ) / (1 - a * γ) - 2 * (a * γ) / (1 - a * γ) = 1 ∧
    -- (3) Unshrunk OLS (s = 1) net per-turn gain is positive iff n > C_read / F2_sig
    ((1 / 2) * (F2_sig - C_read / n) > 0 ↔ C_read / F2_sig < n) ∧
    -- (4) Exact Bayes-optimal shrinkage s* = F2_sig / (F2_sig + C_read / n) ∈ (0, 1)
    --     maximizes held-out gain (1/2) * ((2 s - s^2) F2_sig - s^2 C_read / n) globally,
    --     with STRICTLY POSITIVE peak for EVERY finite n > 0!
    (let s_star := F2_sig / (F2_sig + C_read / n)
     let net := fun s => (1 / 2) * ((2 * s - s ^ 2) * F2_sig - s ^ 2 * (C_read / n))
     0 < s_star ∧ s_star < 1 ∧
     net s_star = (1 / 2) * F2_sig ^ 2 / (F2_sig + C_read / n) ∧
     0 < net s_star ∧
     ∀ s : ℝ, net s ≤ net s_star) := by
  have habs : |a * γ| < 1 := by
    rw [abs_lt]
    have h1 : 0 < 1 - a * γ := one_sub_mul_pos ha hγ
    have h2 : 0 < 1 + a * γ := by nlinarith [sq_nonneg (a + γ)]
    exact ⟨by linarith, by linarith⟩
  have h1mag : 1 - a * γ ≠ 0 := (one_sub_mul_pos ha hγ).ne'
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hshift : (∑' l : ℕ, (a * γ) ^ (l + 1)) = (a * γ) * (∑' l : ℕ, (a * γ) ^ l) := by
      have : (fun l : ℕ => (a * γ) ^ (l + 1)) = fun l => (a * γ) * (a * γ) ^ l := by
        ext l; rw [pow_succ']
      rw [this, tsum_mul_left]
    rw [hshift, tsum_geometric_of_abs_lt_one habs]
    field_simp [h1mag]
    ring
  · field_simp [h1mag]; ring
  · constructor
    · intro h
      have h1 : C_read / n < F2_sig := by linarith
      have h2 : C_read < F2_sig * n := (div_lt_iff₀ hn).mp h1
      exact (div_lt_iff₀ hF).mpr (by linarith)
    · intro h
      have h1 : C_read < n * F2_sig := (div_lt_iff₀ hF).mp h
      have h2 : C_read / n < F2_sig := (div_lt_iff₀ hn).mpr (by linarith)
      linarith
  · intro s_star net
    have hden : 0 < F2_sig + C_read / n := by positivity
    have hpeak : net s_star = (1 / 2) * F2_sig ^ 2 / (F2_sig + C_read / n) := by
      simp only [net, s_star]; field_simp [hden.ne']; ring
    refine ⟨div_pos hF hden, (div_lt_one hden).mpr (by linarith [div_pos hC hn]), hpeak,
      by rw [hpeak]; positivity, fun s => ?_⟩
    have hgap : net s_star - net s = (1 / 2) * (F2_sig + C_read / n) * (s - s_star) ^ 2 := by
      rw [hpeak]; simp only [net, s_star]; field_simp [hden.ne']; ring
    have hnn : 0 ≤ (1 / 2) * (F2_sig + C_read / n) * (s - s_star) ^ 2 := by positivity
    linarith

end
end RankTwoTrap

#print axioms RankTwoTrap.rank2_empty_slot_saddle
#print axioms RankTwoTrap.rank2_echo_slot_saddle
#print axioms RankTwoTrap.rank2_small_write_escape
#print axioms RankTwoTrap.rank2_M3_diag_local_max
#print axioms RankTwoTrap.rank2_M3_dense_strict_local_max
#print axioms RankTwoTrap.rank_r_occupied_trap_window
#print axioms RankTwoTrap.rank_ge_M_algebraic_core
#print axioms RankTwoTrap.part4_ar1_read_balance
