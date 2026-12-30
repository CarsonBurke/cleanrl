import Mathlib.Tactic

/-!
# Write-Rule Local Maximum Trap (Item 283) and Rank-1 Arbitrary-Width Pullback

Exact formalization of the stationary explained pay of a 1-slot linear write rule
  w_t = a w_{t-1} + b_1 y_{t,1} + b_2 y_{t,2}   (|a| < 1),   u_t = d w_t
tracking two independent unit-innovation AR(1) habits
  theta_{t,i} = gamma_i theta_{t-1,i} + y_{t,i},   y_t ~ N(0, I_2)
under quadratic pay r_t = -(1/2) sum_i c_i (u_{t,i} - theta_{t,i})^2:

1. **Stationary moments & exact `F_i(a)` form:**
   The stationary variance `vw = (b_1^2 + b_2^2) / (1 - a^2)` and cross-covariances
   `cw_i = b_i / (1 - a gamma_i)` solve the exact Lyapunov fixed-point equations.
   Maximizing over the readout `d = (d_1, d_2)` gives
     J*(a, b_1, b_2) = (1/2) * (lambda * F_1(a) + (1 - lambda) * F_2(a)),
   where `lambda = b_1^2 / (b_1^2 + b_2^2)` and
     F_i(a) = c_i (1 - a^2) / (1 - a gamma_i)^2,
   peaking uniquely at `a = gamma_i` with `F_i(gamma_i) = c_i / (1 - gamma_i^2)`.

2. **Universal trap window, global max at `E_2`, and strict local max at `E_1`:**
   For every `0 <= gamma_1 < gamma_2 < 1`, the window
     (1 - gamma_2^2) / (1 - gamma_1^2) < c_2 / c_1 < ((1 - gamma_1 gamma_2) / (1 - gamma_1^2))^2
   has strictly positive width `(gamma_2 - gamma_1)^2 / (1 - gamma_1^2)^2`.
   Inside this window, Habit 2 strictly beats Habit 1 globally (`E_2` is the unique
   global maximizer modulo scale over all `|a| < 1`, `(b_1, b_2) != 0`, `d in R^2`),
   yet `E_1 = (gamma_1, 1, 0, 1, 0)` is a strict local maximizer of the full joint pay
   `J_full(a, b_1, b_2, d_1, d_2)` (in fact, over the entire open strip `|a - gamma_1| < eta`
   and ALL `(b_1, b_2) != 0`, `d in R^2`). Verified concretely at `(1, 1/2)` vs `(3/10, 9/10)`.

3. **Unbounded global-to-trap ratio:**
   For `(c_1, gamma_1) = (1, 1/2)` and `c_2 = 2/5`, for every `M : R` there exists
   `gamma_2 in (3/4, 1)` where `E_1` remains a strict local maximum of `J_full` while
   `J*(E_2) / J*(E_1) > M`.

4. **Arbitrary-width `N` rank-1 distributed write keeps the `E_1` local maximum:**
   For any width `N >= 1`, a rank-1 distributed write `h_t = u (p^T h_{t-1} + q^T y_t)`
   with linear readout `u_t = D h_t` has exact stationary pay
     J_wide_rank1(u, p, q, D) = J_full(p . u, q_0, q_1, D_0 . u, D_1 . u).
   Inside the trap window, every distributed realization of `E_1` (including the maximally
   spread uniform realization `u_k = p_k = sqrt(gamma_1 / N)`) is a genuine local maximum
   over an open box in all `(u, p, q, D)` parameters: spare width at fixed rank 1 never
   turns `E_1` into a saddle.
-/

namespace WriteRuleTrap
open Filter Topology BigOperators
noncomputable section

/-! ## Section 1: Stationary moments and exact `F_i(a)` form -/

/-- Stationary variance Var(w_t) = (b1^2 + b2^2) / (1 - a^2) of w_t = a w_{t-1} + b1 y1 + b2 y2. -/
def statVar (a b1 b2 : ℝ) : ℝ := (b1 ^ 2 + b2 ^ 2) / (1 - a ^ 2)

/-- Stationary cross-covariance Cov(w_t, theta_{t,i}) = b_i / (1 - a gamma_i). -/
def statCov (a γ b : ℝ) : ℝ := b / (1 - a * γ)

/-- Channel response function F_i(a) = c_i (1 - a^2) / (1 - a gamma_i)^2. -/
def F_chan (c γ a : ℝ) : ℝ := c * (1 - a ^ 2) / (1 - a * γ) ^ 2

/-- Stationary peak value g_i = c_i / (1 - gamma_i^2). -/
def statPeak (c γ : ℝ) : ℝ := c / (1 - γ ^ 2)

/-- Stationary explained pay per turn J_full(a, b1, b2, d1, d2) (up to the constant -1/2 sum c_i Var(theta_i)). -/
def J_full (c1 c2 γ1 γ2 a b1 b2 d1 d2 : ℝ) : ℝ :=
  let vw := statVar a b1 b2
  let cw1 := statCov a γ1 b1
  let cw2 := statCov a γ2 b2
  (1 / 2) * (c1 * (2 * d1 * cw1 - d1 ^ 2 * vw) + c2 * (2 * d2 * cw2 - d2 ^ 2 * vw))

/-- Oracle-readout stationary explained pay J*(a, b1, b2) = (1/2) [ lambda F_1(a) + (1 - lambda) F_2(a) ]. -/
def J_star (c1 c2 γ1 γ2 a b1 b2 : ℝ) : ℝ :=
  let s := b1 ^ 2 + b2 ^ 2
  (1 / 2) * ((b1 ^ 2 / s) * F_chan c1 γ1 a + (b2 ^ 2 / s) * F_chan c2 γ2 a)

/-- Verification that statVar and statCov satisfy the exact stationary Lyapunov fixed-point equations. -/
theorem stationary_moment_equations {a γ b1 b2 : ℝ} (ha : a ^ 2 < 1) (hαγ : a * γ ≠ 1) :
    statVar a b1 b2 = a ^ 2 * statVar a b1 b2 + (b1 ^ 2 + b2 ^ 2) ∧
    statCov a γ b1 = a * γ * statCov a γ b1 + b1 := by
  have h1 : 1 - a ^ 2 ≠ 0 := by linarith
  have h2 : 1 - a * γ ≠ 0 := sub_ne_zero.mpr hαγ.symm
  constructor
  · simp only [statVar]; field_simp [h1]; ring
  · simp only [statCov]; field_simp [h2]; ring

/-- For |a| < 1 and |γ| < 1, 1 - a γ > 0. -/
private lemma one_sub_mul_pos {a γ : ℝ} (ha : a ^ 2 < 1) (hγ : γ ^ 2 < 1) : 0 < 1 - a * γ := by
  have h1 : (a - γ) ^ 2 ≥ 0 := sq_nonneg (a - γ)
  have h2 : 2 * (a * γ) ≤ a ^ 2 + γ ^ 2 := by linarith
  linarith

/-- Completing the square in (d1, d2): J_full <= J_star with exact equality iff d_i = cw_i / vw. -/
theorem J_full_le_J_star {c1 c2 γ1 γ2 a b1 b2 d1 d2 : ℝ}
    (hc1 : 0 < c1) (hc2 : 0 < c2)
    (ha : a ^ 2 < 1) (hγ1 : γ1 ^ 2 < 1) (hγ2 : γ2 ^ 2 < 1)
    (hb : 0 < b1 ^ 2 + b2 ^ 2) :
    J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 ≤ J_star c1 c2 γ1 γ2 a b1 b2 ∧
    (J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 = J_star c1 c2 γ1 γ2 a b1 b2 ↔
      d1 = statCov a γ1 b1 / statVar a b1 b2 ∧
      d2 = statCov a γ2 b2 / statVar a b1 b2) := by
  set vw := statVar a b1 b2
  set cw1 := statCov a γ1 b1
  set cw2 := statCov a γ2 b2
  have h1a : 0 < 1 - a ^ 2 := by linarith
  have h1g1 : 0 < 1 - a * γ1 := one_sub_mul_pos ha hγ1
  have h1g2 : 0 < 1 - a * γ2 := one_sub_mul_pos ha hγ2
  have hvw : 0 < vw := div_pos hb h1a
  have h_diff : J_star c1 c2 γ1 γ2 a b1 b2 - J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 =
      (1 / 2) * (c1 * vw * (d1 - cw1 / vw) ^ 2 + c2 * vw * (d2 - cw2 / vw) ^ 2) := by
    simp only [J_star, J_full, F_chan, vw, cw1, cw2, statVar, statCov]
    field_simp [hb.ne', h1a.ne', h1g1.ne', h1g2.ne']
    ring
  have hge : 0 ≤ (1 / 2) * (c1 * vw * (d1 - cw1 / vw) ^ 2 + c2 * vw * (d2 - cw2 / vw) ^ 2) := by
    positivity
  refine ⟨by linarith, ⟨?_, ?_⟩⟩
  · intro heq
    have hz : c1 * vw * (d1 - cw1 / vw) ^ 2 + c2 * vw * (d2 - cw2 / vw) ^ 2 = 0 := by linarith
    have h1 : (d1 - cw1 / vw) ^ 2 = 0 := by
      have : 0 ≤ c2 * vw * (d2 - cw2 / vw) ^ 2 := by positivity
      have : c1 * vw * (d1 - cw1 / vw) ^ 2 ≤ 0 := by linarith
      have : 0 ≤ c1 * vw * (d1 - cw1 / vw) ^ 2 := by positivity
      have hprod : c1 * vw * (d1 - cw1 / vw) ^ 2 = 0 := by linarith
      exact (mul_eq_zero.mp hprod).resolve_left (mul_pos hc1 hvw).ne'
    have h2 : (d2 - cw2 / vw) ^ 2 = 0 := by
      have : 0 ≤ c1 * vw * (d1 - cw1 / vw) ^ 2 := by positivity
      have : c2 * vw * (d2 - cw2 / vw) ^ 2 ≤ 0 := by linarith
      have : 0 ≤ c2 * vw * (d2 - cw2 / vw) ^ 2 := by positivity
      have hprod : c2 * vw * (d2 - cw2 / vw) ^ 2 = 0 := by linarith
      exact (mul_eq_zero.mp hprod).resolve_left (mul_pos hc2 hvw).ne'
    exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp h1), sub_eq_zero.mp (sq_eq_zero_iff.mp h2)⟩
  · rintro ⟨hd1, hd2⟩
    rw [hd1, hd2] at h_diff
    have hz : (1 / 2 : ℝ) * (c1 * vw * (cw1 / vw - cw1 / vw) ^ 2 +
        c2 * vw * (cw2 / vw - cw2 / vw) ^ 2) = 0 := by ring
    rw [hd1, hd2]
    linarith

/-- Exact peak identity for F_chan: statPeak c γ - F_chan c γ a = c (a - γ)^2 / ((1 - γ^2)(1 - a γ)^2). -/
theorem F_chan_le_peak {c γ a : ℝ} (hc : 0 < c) (hγ : γ ^ 2 < 1) (ha : a ^ 2 < 1) :
    statPeak c γ - F_chan c γ a = c * (a - γ) ^ 2 / ((1 - γ ^ 2) * (1 - a * γ) ^ 2) ∧
    F_chan c γ a ≤ statPeak c γ ∧
    (F_chan c γ a = statPeak c γ ↔ a = γ) := by
  have h1g : 0 < 1 - γ ^ 2 := by linarith
  have h1ag : 0 < 1 - a * γ := one_sub_mul_pos ha hγ
  have hid : statPeak c γ - F_chan c γ a = c * (a - γ) ^ 2 / ((1 - γ ^ 2) * (1 - a * γ) ^ 2) := by
    simp only [statPeak, F_chan]
    have h2 : (1 - a * γ) ^ 2 ≠ 0 := pow_ne_zero 2 h1ag.ne'
    have h3 : (1 - γ ^ 2) * (1 - a * γ) ^ 2 ≠ 0 := mul_ne_zero h1g.ne' h2
    rw [div_sub_div _ _ h1g.ne' h2, div_eq_div_iff (mul_ne_zero h1g.ne' h2) h3]
    ring
  have hnn : 0 ≤ c * (a - γ) ^ 2 / ((1 - γ ^ 2) * (1 - a * γ) ^ 2) := by positivity
  refine ⟨hid, by linarith, ⟨?_, ?_⟩⟩
  · intro heq
    have hz : c * (a - γ) ^ 2 / ((1 - γ ^ 2) * (1 - a * γ) ^ 2) = 0 := by linarith
    have hnum : c * (a - γ) ^ 2 = 0 := (div_eq_zero_iff.mp hz).resolve_right (by positivity)
    have hsq : (a - γ) ^ 2 = 0 := (mul_eq_zero.mp hnum).resolve_left hc.ne'
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
  · rintro rfl
    have hz : c * (a - a) ^ 2 / ((1 - a ^ 2) * (1 - a * a) ^ 2) = 0 := by ring
    linarith

/-! ## Section 2: Universal trap window, global ceiling at E_2, and strict local max at E_1 -/

/-- Exact positive width of the universal trap window for every 0 <= γ1 < γ2 < 1. -/
theorem trap_window_width {γ1 γ2 : ℝ} (h0 : 0 ≤ γ1) (h12 : γ1 < γ2) (h2 : γ2 < 1) :
    ((1 - γ1 * γ2) / (1 - γ1 ^ 2)) ^ 2 - (1 - γ2 ^ 2) / (1 - γ1 ^ 2) =
      (γ2 - γ1) ^ 2 / (1 - γ1 ^ 2) ^ 2 ∧
    (1 - γ2 ^ 2) / (1 - γ1 ^ 2) < ((1 - γ1 * γ2) / (1 - γ1 ^ 2)) ^ 2 := by
  have h1g : 0 < 1 - γ1 ^ 2 := by nlinarith
  have hid : ((1 - γ1 * γ2) / (1 - γ1 ^ 2)) ^ 2 - (1 - γ2 ^ 2) / (1 - γ1 ^ 2) =
      (γ2 - γ1) ^ 2 / (1 - γ1 ^ 2) ^ 2 := by
    field_simp [h1g.ne']
    ring
  have hpos : 0 < (γ2 - γ1) ^ 2 / (1 - γ1 ^ 2) ^ 2 := by
    have : 0 < (γ2 - γ1) ^ 2 := sq_pos_of_pos (by linarith)
    positivity
  exact ⟨hid, by linarith⟩

/-- Inside the universal trap window:
    1. Habit 2 strictly beats Habit 1 globally (E_2 > E_1), and F_2(γ1) < F_1(γ1), F_1(γ2) < F_2(γ2).
    2. E_2 is the unique global maximizer (modulo scale) of J_full over all |a| < 1, (b1, b2) != 0, d in R^2.
    3. E_1 is a strict local maximizer (modulo scale) of J_full over an entire open strip |a - γ1| < eta
       and ALL (b1, b2) != 0, d in R^2 (no jump in b or d can beat E_1 while |a - γ1| < eta). -/
theorem trap_window_local_and_global {c1 c2 γ1 γ2 : ℝ}
    (hc1 : 0 < c1) (hc2 : 0 < c2)
    (h0 : 0 ≤ γ1) (h12 : γ1 < γ2) (h2 : γ2 < 1)
    (hwin_lo : (1 - γ2 ^ 2) / (1 - γ1 ^ 2) < c2 / c1)
    (hwin_hi : c2 / c1 < ((1 - γ1 * γ2) / (1 - γ1 ^ 2)) ^ 2) :
    -- Peak comparisons
    statPeak c1 γ1 < statPeak c2 γ2 ∧
    F_chan c2 γ2 γ1 < F_chan c1 γ1 γ1 ∧
    F_chan c1 γ1 γ2 < F_chan c2 γ2 γ2 ∧
    J_star c1 c2 γ1 γ2 γ1 1 0 < J_star c1 c2 γ1 γ2 γ2 0 1 ∧
    -- Global ceiling at E_2
    (∀ a b1 b2 d1 d2 : ℝ, a ^ 2 < 1 → 0 < b1 ^ 2 + b2 ^ 2 →
      J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 ≤ J_star c1 c2 γ1 γ2 γ2 0 1 ∧
      (J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 = J_star c1 c2 γ1 γ2 γ2 0 1 ↔
        a = γ2 ∧ b1 = 0 ∧ d1 = 0 ∧ d2 = b2⁻¹)) ∧
    -- Full-strip strict local maximum at E_1
    (∃ η : ℝ, 0 < η ∧ ∀ a b1 b2 d1 d2 : ℝ, |a - γ1| < η → 0 < b1 ^ 2 + b2 ^ 2 →
      a ^ 2 < 1 ∧
      J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 ≤ J_star c1 c2 γ1 γ2 γ1 1 0 ∧
      (J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 = J_star c1 c2 γ1 γ2 γ1 1 0 ↔
        a = γ1 ∧ b2 = 0 ∧ d1 = b1⁻¹ ∧ d2 = 0)) := by
  have hγ1_sq : γ1 ^ 2 < 1 := by nlinarith
  have hγ2_sq : γ2 ^ 2 < 1 := by nlinarith
  have h1g1 : 0 < 1 - γ1 ^ 2 := by linarith
  have h1g2 : 0 < 1 - γ2 ^ 2 := by linarith
  have h1g12 : 0 < 1 - γ1 * γ2 := by nlinarith
  have hF1_at_g1 : F_chan c1 γ1 γ1 = statPeak c1 γ1 := (F_chan_le_peak hc1 hγ1_sq hγ1_sq).2.2.mpr rfl
  have hF2_at_g2 : F_chan c2 γ2 γ2 = statPeak c2 γ2 := (F_chan_le_peak hc2 hγ2_sq hγ2_sq).2.2.mpr rfl
  have hpeak_lt : statPeak c1 γ1 < statPeak c2 γ2 := by
    simp only [statPeak]
    rw [div_lt_div_iff₀ h1g1 h1g2]
    have hmul := (div_lt_div_iff₀ h1g1 hc1).mp hwin_lo
    linarith
  have hF2_lt_F1 : F_chan c2 γ2 γ1 < F_chan c1 γ1 γ1 := by
    rw [hF1_at_g1]
    simp only [F_chan, statPeak]
    have hmul : c2 * (1 - γ1 ^ 2) ^ 2 < c1 * (1 - γ1 * γ2) ^ 2 := by
      have h1 : ((1 - γ1 * γ2) / (1 - γ1 ^ 2)) ^ 2 = (1 - γ1 * γ2) ^ 2 / (1 - γ1 ^ 2) ^ 2 := by
        rw [div_pow]
      rw [h1, div_lt_div_iff₀ hc1 (sq_pos_of_pos h1g1)] at hwin_hi
      linarith
    rw [div_lt_div_iff₀ (sq_pos_of_pos h1g12) h1g1]
    linarith
  have hF1_lt_F2 : F_chan c1 γ1 γ2 < F_chan c2 γ2 γ2 := by
    have h1 := (F_chan_le_peak hc1 hγ1_sq hγ2_sq).2.1
    rw [hF2_at_g2]
    linarith
  have hE1_val : J_star c1 c2 γ1 γ2 γ1 1 0 = (1 / 2) * statPeak c1 γ1 := by
    simp [J_star, hF1_at_g1]
  have hE2_val : J_star c1 c2 γ1 γ2 γ2 0 1 = (1 / 2) * statPeak c2 γ2 := by
    simp [J_star, hF2_at_g2]
  refine ⟨hpeak_lt, hF2_lt_F1, hF1_lt_F2, by rw [hE1_val, hE2_val]; linarith, ?_, ?_⟩
  · -- Global ceiling at E_2
    intro a b1 b2 d1 d2 ha hb
    have hle_star := J_full_le_J_star (d1 := d1) (d2 := d2) hc1 hc2 ha hγ1_sq hγ2_sq hb
    have hF1_le : F_chan c1 γ1 a ≤ statPeak c1 γ1 := (F_chan_le_peak hc1 hγ1_sq ha).2.1
    have hF2_le : F_chan c2 γ2 a ≤ statPeak c2 γ2 := (F_chan_le_peak hc2 hγ2_sq ha).2.1
    have hstar_le : J_star c1 c2 γ1 γ2 a b1 b2 ≤ (1 / 2) * statPeak c2 γ2 := by
      simp only [J_star]
      have hw1 : 0 ≤ b1 ^ 2 / (b1 ^ 2 + b2 ^ 2) := by positivity
      have hw2 : 0 ≤ b2 ^ 2 / (b1 ^ 2 + b2 ^ 2) := by positivity
      have hsum : b1 ^ 2 / (b1 ^ 2 + b2 ^ 2) + b2 ^ 2 / (b1 ^ 2 + b2 ^ 2) = 1 := by
        field_simp [hb.ne']
      have h1 : (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * F_chan c1 γ1 a ≤
          (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c2 γ2 :=
        mul_le_mul_of_nonneg_left (by linarith) hw1
      have h2 : (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * F_chan c2 γ2 a ≤
          (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c2 γ2 :=
        mul_le_mul_of_nonneg_left hF2_le hw2
      have hsum_mul : (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c2 γ2 +
          (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c2 γ2 = statPeak c2 γ2 := by
        rw [← add_mul, hsum, one_mul]
      linarith
    rw [hE2_val]
    refine ⟨le_trans hle_star.1 hstar_le, ⟨?_, ?_⟩⟩
    · intro heq
      have hfull_eq : J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 = J_star c1 c2 γ1 γ2 a b1 b2 :=
        le_antisymm hle_star.1 (by linarith)
      have hstar_eq : J_star c1 c2 γ1 γ2 a b1 b2 = (1 / 2) * statPeak c2 γ2 := by linarith
      obtain ⟨hd1, hd2⟩ := hle_star.2.mp hfull_eq
      -- From hstar_eq, b1 must be 0 (since F_chan c1 γ1 a <= statPeak c1 γ1 < statPeak c2 γ2)
      have hgap_id : (1 / 2) * statPeak c2 γ2 - J_star c1 c2 γ1 γ2 a b1 b2 =
          (1 / 2) * ((b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c2 γ2 - F_chan c1 γ1 a) +
                     (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c2 γ2 - F_chan c2 γ2 a)) := by
        simp only [J_star]; field_simp [hb.ne']; ring
      have hterm1_nn : 0 ≤ (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c2 γ2 - F_chan c1 γ1 a) :=
        mul_nonneg (by positivity) (by linarith)
      have hterm2_nn : 0 ≤ (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c2 γ2 - F_chan c2 γ2 a) :=
        mul_nonneg (by positivity) (by linarith)
      have ht1_zero : (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c2 γ2 - F_chan c1 γ1 a) = 0 := by linarith
      have ht2_zero : (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c2 γ2 - F_chan c2 γ2 a) = 0 := by linarith
      have hpos_gap : 0 < statPeak c2 γ2 - F_chan c1 γ1 a := by linarith
      have hb1_div : b1 ^ 2 / (b1 ^ 2 + b2 ^ 2) = 0 := (mul_eq_zero.mp ht1_zero).resolve_right hpos_gap.ne'
      have hb1 : b1 = 0 := sq_eq_zero_iff.mp ((div_eq_zero_iff.mp hb1_div).resolve_right hb.ne')
      have hb2_pos : 0 < b2 ^ 2 := by rw [hb1] at hb; linarith
      have hb2_ne : b2 ≠ 0 := fun h => by simp [h] at hb2_pos
      have hF2_eq : F_chan c2 γ2 a = statPeak c2 γ2 := by
        have hpos_w2 : 0 < b2 ^ 2 / (b1 ^ 2 + b2 ^ 2) := div_pos hb2_pos hb
        have : statPeak c2 γ2 - F_chan c2 γ2 a = 0 := (mul_eq_zero.mp ht2_zero).resolve_left hpos_w2.ne'
        linarith
      have ha_eq : a = γ2 := (F_chan_le_peak hc2 hγ2_sq ha).2.2.mp hF2_eq
      refine ⟨ha_eq, hb1, ?_, ?_⟩
      · rw [hb1] at hd1; simp [statCov] at hd1; exact hd1
      · rw [ha_eq, hb1] at hd2
        simp only [statCov, statVar, sq, zero_mul, zero_add] at hd2
        have hne1 : 1 - γ2 * γ2 ≠ 0 := by nlinarith
        rw [hd2]; field_simp [hne1, hb2_ne]
    · rintro ⟨rfl, rfl, rfl, rfl⟩
      have hb2_ne : b2 ≠ 0 := fun h => by simp [h] at hb
      simp only [J_full, statVar, statCov, statPeak]
      field_simp [h1g2.ne', hb2_ne]
      ring
  · -- Full-strip strict local maximum at E_1
    -- Since F_chan c2 γ2 is continuous at γ1 and F_chan c2 γ2 γ1 < statPeak c1 γ1,
    -- there exists η > 0 such that |a - γ1| < η implies a^2 < 1 and F_chan c2 γ2 a < statPeak c1 γ1.
    have hcont : ContinuousAt (fun a => F_chan c2 γ2 a) γ1 := by
      unfold F_chan
      refine ContinuousAt.div ?_ ?_ (pow_ne_zero 2 h1g12.ne')
      · exact continuousAt_const.mul (continuousAt_const.sub (continuous_pow 2).continuousAt)
      · exact ((continuous_const.sub (continuous_id.mul continuous_const)).pow 2).continuousAt
    have hlt_at_g1 : F_chan c2 γ2 γ1 < statPeak c1 γ1 := by linarith [hF1_at_g1, hF2_lt_F1]
    have hev : ∀ᶠ a in 𝓝 γ1, F_chan c2 γ2 a < statPeak c1 γ1 :=
      hcont.tendsto.eventually (Iio_mem_nhds hlt_at_g1)
    rw [Metric.eventually_nhds_iff] at hev
    obtain ⟨η0, hη0, hball⟩ := hev
    set η := min η0 (1 - γ1)
    have hη_pos : 0 < η := lt_min hη0 (by linarith)
    refine ⟨η, hη_pos, fun a b1 b2 d1 d2 hdist hb => ?_⟩
    have ha_abs_lt : |a| < 1 := by
      rw [abs_lt] at hdist ⊢
      have hle : η ≤ 1 - γ1 := min_le_right _ _
      constructor <;> linarith
    have ha : a ^ 2 < 1 := by nlinarith [abs_lt.mp ha_abs_lt]
    have hF2_lt : F_chan c2 γ2 a < statPeak c1 γ1 := by
      apply hball
      rw [Real.dist_eq]
      exact lt_of_lt_of_le hdist (min_le_left _ _)
    have hle_star := J_full_le_J_star (d1 := d1) (d2 := d2) hc1 hc2 ha hγ1_sq hγ2_sq hb
    have hF1_le : F_chan c1 γ1 a ≤ statPeak c1 γ1 := (F_chan_le_peak hc1 hγ1_sq ha).2.1
    have hstar_le : J_star c1 c2 γ1 γ2 a b1 b2 ≤ (1 / 2) * statPeak c1 γ1 := by
      simp only [J_star]
      have hw1 : 0 ≤ b1 ^ 2 / (b1 ^ 2 + b2 ^ 2) := by positivity
      have hw2 : 0 ≤ b2 ^ 2 / (b1 ^ 2 + b2 ^ 2) := by positivity
      have hsum : b1 ^ 2 / (b1 ^ 2 + b2 ^ 2) + b2 ^ 2 / (b1 ^ 2 + b2 ^ 2) = 1 := by
        field_simp [hb.ne']
      have h1 : (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * F_chan c1 γ1 a ≤
          (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c1 γ1 :=
        mul_le_mul_of_nonneg_left hF1_le hw1
      have h2 : (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * F_chan c2 γ2 a ≤
          (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c1 γ1 :=
        mul_le_mul_of_nonneg_left hF2_lt.le hw2
      have hsum_mul : (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c1 γ1 +
          (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * statPeak c1 γ1 = statPeak c1 γ1 := by
        rw [← add_mul, hsum, one_mul]
      linarith
    rw [hE1_val]
    refine ⟨ha, le_trans hle_star.1 hstar_le, ⟨?_, ?_⟩⟩
    · intro heq
      have hfull_eq : J_full c1 c2 γ1 γ2 a b1 b2 d1 d2 = J_star c1 c2 γ1 γ2 a b1 b2 :=
        le_antisymm hle_star.1 (by linarith)
      have hstar_eq : J_star c1 c2 γ1 γ2 a b1 b2 = (1 / 2) * statPeak c1 γ1 := by linarith
      obtain ⟨hd1, hd2⟩ := hle_star.2.mp hfull_eq
      have hgap_id : (1 / 2) * statPeak c1 γ1 - J_star c1 c2 γ1 γ2 a b1 b2 =
          (1 / 2) * ((b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c1 γ1 - F_chan c1 γ1 a) +
                     (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c1 γ1 - F_chan c2 γ2 a)) := by
        simp only [J_star]; field_simp [hb.ne']; ring
      have hterm1_nn : 0 ≤ (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c1 γ1 - F_chan c1 γ1 a) :=
        mul_nonneg (by positivity) (by linarith)
      have hterm2_nn : 0 ≤ (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c1 γ1 - F_chan c2 γ2 a) :=
        mul_nonneg (by positivity) (by linarith)
      have ht1_zero : (b1 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c1 γ1 - F_chan c1 γ1 a) = 0 := by linarith
      have ht2_zero : (b2 ^ 2 / (b1 ^ 2 + b2 ^ 2)) * (statPeak c1 γ1 - F_chan c2 γ2 a) = 0 := by linarith
      have hpos_gap : 0 < statPeak c1 γ1 - F_chan c2 γ2 a := by linarith
      have hb2_div : b2 ^ 2 / (b1 ^ 2 + b2 ^ 2) = 0 := (mul_eq_zero.mp ht2_zero).resolve_right hpos_gap.ne'
      have hb2 : b2 = 0 := sq_eq_zero_iff.mp ((div_eq_zero_iff.mp hb2_div).resolve_right hb.ne')
      have hb1_pos : 0 < b1 ^ 2 := by rw [hb2] at hb; linarith
      have hb1_ne : b1 ≠ 0 := fun h => by simp [h] at hb1_pos
      have hF1_eq : F_chan c1 γ1 a = statPeak c1 γ1 := by
        have hpos_w1 : 0 < b1 ^ 2 / (b1 ^ 2 + b2 ^ 2) := div_pos hb1_pos hb
        have : statPeak c1 γ1 - F_chan c1 γ1 a = 0 := (mul_eq_zero.mp ht1_zero).resolve_left hpos_w1.ne'
        linarith
      have ha_eq : a = γ1 := (F_chan_le_peak hc1 hγ1_sq ha).2.2.mp hF1_eq
      refine ⟨ha_eq, hb2, ?_, ?_⟩
      · rw [ha_eq, hb2] at hd1
        simp only [statCov, statVar, sq, zero_mul, add_zero] at hd1
        have hne1 : 1 - γ1 * γ1 ≠ 0 := by nlinarith
        rw [hd1]; field_simp [hne1, hb1_ne]
      · rw [hb2] at hd2; simp [statCov] at hd2; exact hd2
    · rintro ⟨rfl, rfl, rfl, rfl⟩
      have hb1_ne : b1 ≠ 0 := fun h => by simp [h] at hb
      simp only [J_full, statVar, statCov, statPeak]
      field_simp [h1g1.ne', hb1_ne]
      ring

/-- Concrete witness: (c1, γ1) = (1, 1/2) vs (c2, γ2) = (3/10, 9/10).
    F_1(1/2) = 4/3 < 30/19 = F_2(9/10), F_2(1/2) = 90/121 < 4/3, F_1(9/10) = 76/121 < 30/19,
    E_1 is a strict local max on an open strip in a, and E_2 is the global max. -/
theorem concrete_trap_1_05_03_09 :
    F_chan 1 (1 / 2) (1 / 2) = 4 / 3 ∧
    F_chan (3 / 10) (9 / 10) (9 / 10) = 30 / 19 ∧
    F_chan (3 / 10) (9 / 10) (1 / 2) = 90 / 121 ∧
    F_chan 1 (1 / 2) (9 / 10) = 76 / 121 ∧
    J_star 1 (3 / 10) (1 / 2) (9 / 10) (1 / 2) 1 0 <
      J_star 1 (3 / 10) (1 / 2) (9 / 10) (9 / 10) 0 1 ∧
    (∃ η : ℝ, 0 < η ∧ ∀ a b1 b2 d1 d2 : ℝ, |a - 1 / 2| < η → 0 < b1 ^ 2 + b2 ^ 2 →
      J_full 1 (3 / 10) (1 / 2) (9 / 10) a b1 b2 d1 d2 ≤
        J_star 1 (3 / 10) (1 / 2) (9 / 10) (1 / 2) 1 0) := by
  have hmain := trap_window_local_and_global
    (c1 := 1) (c2 := 3 / 10) (γ1 := 1 / 2) (γ2 := 9 / 10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  refine ⟨by unfold F_chan; norm_num, by unfold F_chan; norm_num,
          by unfold F_chan; norm_num, by unfold F_chan; norm_num,
          hmain.2.2.2.1, ?_⟩
  obtain ⟨η, hη, hloc⟩ := hmain.2.2.2.2.2
  exact ⟨η, hη, fun a b1 b2 d1 d2 hd hb => (hloc a b1 b2 d1 d2 hd hb).2.1⟩


/-! ## Section 3: Unbounded global-to-trap ratio -/

/-- For (c1, γ1) = (1, 1/2) and c2 = 2/5, for every M : ℝ there exists γ2 in (3/4, 1) such that
    E_1 is a strict local maximum of J_full while J*(E_2) / J*(E_1) > M. -/
theorem unbounded_ratio_trap :
    ∀ M : ℝ, ∃ γ2 : ℝ, 3 / 4 < γ2 ∧ γ2 < 1 ∧
      M < J_star 1 (2 / 5) (1 / 2) γ2 γ2 0 1 / J_star 1 (2 / 5) (1 / 2) γ2 (1 / 2) 1 0 ∧
      (∃ η : ℝ, 0 < η ∧ ∀ a b1 b2 d1 d2 : ℝ, |a - 1 / 2| < η → 0 < b1 ^ 2 + b2 ^ 2 →
        J_full 1 (2 / 5) (1 / 2) γ2 a b1 b2 d1 d2 ≤
          J_star 1 (2 / 5) (1 / 2) γ2 (1 / 2) 1 0) := by
  intro M
  set B := max M 0 + 1
  have hB : 0 < B := by positivity
  -- Need 1 - γ2^2 < 3 / (10 B); choose η0 = min (1/8) (1 / (10 B)), γ2 = 1 - η0.
  set η0 := min (1 / 8) (1 / (10 * B))
  have hη0_pos : 0 < η0 := lt_min (by norm_num) (div_pos one_pos (by linarith))
  have hη0_le1 : η0 ≤ 1 / 8 := min_le_left _ _
  have hη0_le2 : η0 ≤ 1 / (10 * B) := min_le_right _ _
  set γ2 := 1 - η0
  have hγ2_lo : 3 / 4 < γ2 := by linarith
  have hγ2_hi : γ2 < 1 := by linarith
  have hwin_lo : (1 - γ2 ^ 2) / (1 - (1 / 2 : ℝ) ^ 2) < (2 / 5 : ℝ) / 1 := by
    have h1 : 1 - γ2 ^ 2 < 3 / 10 := by
      have : 1 - γ2 ^ 2 = η0 * (2 - η0) := by ring
      nlinarith
    have h2 : (1 - (1 / 2 : ℝ) ^ 2) = 3 / 4 := by norm_num
    rw [h2]
    linarith
  have hwin_hi : (2 / 5 : ℝ) / 1 < ((1 - (1 / 2) * γ2) / (1 - (1 / 2 : ℝ) ^ 2)) ^ 2 := by
    -- Since γ2 < 1, 1 - γ2/2 > 1/2, so ((1 - γ2/2) / (3/4))^2 > (2/3)^2 = 4/9 > 2/5!
    have h1 : (1 - (1 / 2 : ℝ) * γ2) / (1 - (1 / 2 : ℝ) ^ 2) > 2 / 3 := by
      have : 1 - (1 / 2 : ℝ) ^ 2 = 3 / 4 := by norm_num
      rw [this]; linarith
    have h2 : (4 / 9 : ℝ) < ((1 - (1 / 2 : ℝ) * γ2) / (1 - (1 / 2 : ℝ) ^ 2)) ^ 2 := by
      nlinarith
    linarith
  have hmain := trap_window_local_and_global
    (c1 := 1) (c2 := 2 / 5) (γ1 := 1 / 2) (γ2 := γ2)
    (by norm_num) (by norm_num) (by norm_num) (by linarith) hγ2_hi hwin_lo hwin_hi
  have hden_pos : 0 < 1 - γ2 ^ 2 := by nlinarith
  have hJ1 : J_star 1 (2 / 5) (1 / 2) γ2 (1 / 2) 1 0 = 2 / 3 := by
    simp [J_star, F_chan]; norm_num
  have hJ2 : J_star 1 (2 / 5) (1 / 2) γ2 γ2 0 1 = 1 / (5 * (1 - γ2 ^ 2)) := by
    simp only [J_star, F_chan, sq, zero_mul, one_mul, zero_add, zero_div,
               div_self (by norm_num : (1 : ℝ) ≠ 0)]
    have hne : 1 - γ2 * γ2 ≠ 0 := by nlinarith
    field_simp [hne]
  have hratio : J_star 1 (2 / 5) (1 / 2) γ2 γ2 0 1 / J_star 1 (2 / 5) (1 / 2) γ2 (1 / 2) 1 0 =
      3 / (10 * (1 - γ2 ^ 2)) := by
    rw [hJ1, hJ2]; field_simp [hden_pos.ne']; ring
  have hden_lt : 1 - γ2 ^ 2 < 3 / (10 * B) := by
    have h1 : 1 - γ2 ^ 2 = η0 * (2 - η0) := by ring
    have h2 : η0 * (2 - η0) ≤ 2 * η0 := by nlinarith
    have h3 : 2 * η0 ≤ 2 / (10 * B) := by
      have ha := mul_le_mul_of_nonneg_left hη0_le2 (by norm_num : (0 : ℝ) ≤ 2)
      have hb : 2 * (1 / (10 * B)) = 2 / (10 * B) := by ring
      linarith
    have h4 : 2 / (10 * B) < 3 / (10 * B) := div_lt_div_of_pos_right (by norm_num) (by linarith)
    linarith
  have hB_lt : B < 3 / (10 * (1 - γ2 ^ 2)) := by
    rw [lt_div_iff₀ (by linarith)]
    have hmul := mul_lt_mul_of_pos_left hden_lt (by linarith : (0 : ℝ) < 10 * B)
    have hcancel : 10 * B * (3 / (10 * B)) = 3 := by field_simp [hB.ne']
    linarith
  have hM_lt : M < B := lt_of_le_of_lt (le_max_left M 0) (lt_add_one _)
  refine ⟨γ2, hγ2_lo, hγ2_hi, by rw [hratio]; linarith, ?_⟩
  obtain ⟨η, hη, hloc⟩ := hmain.2.2.2.2.2
  exact ⟨η, hη, fun a b1 b2 d1 d2 hd hb => (hloc a b1 b2 d1 d2 hd hb).2.1⟩


/-! ## Section 4: Arbitrary-width `N` rank-1 distributed write keeps the `E_1` local maximum -/

/-- Inner product in ℝ^N. -/
def dotN {N : ℕ} (x y : Fin N → ℝ) : ℝ := ∑ k : Fin N, x k * y k

/-- Stationary explained pay of a width-N rank-1 distributed write
      h_t = u (p^T h_{t-1} + q^T y_t),   u_t = D h_t,
    which pulls back J_full via the smooth surjection (u, p, q, D) ↦ (p·u, q_0, q_1, D_0·u, D_1·u). -/
def J_wide_rank1 {N : ℕ} (c1 c2 γ1 γ2 : ℝ)
    (u p : Fin N → ℝ) (q : Fin 2 → ℝ) (D : Fin 2 → Fin N → ℝ) : ℝ :=
  J_full c1 c2 γ1 γ2 (dotN p u) (q 0) (q 1) (dotN (D 0) u) (dotN (D 1) u)

/-- For EVERY width N >= 1, inside the trap window:
    (1) There exists a maximally spread uniform distributed realization of E_1
        (u_k = p_k = sqrt(γ1 / N) for all k when γ1 > 0, or u_k = 1/sqrt N, p_k = 0 when γ1 = 0).
    (2) EVERY distributed realization (u0, p0, q0, D0) of E_1 is a genuine local maximum of
        J_wide_rank1 over an open box in all (u, p, q, D) parameters — spare width at fixed rank 1
        never turns E_1 into a saddle — while E_2 strictly beats it globally. -/
theorem wide_rank1_keeps_E1_trap {N : ℕ} (hN : 0 < N) {c1 c2 γ1 γ2 : ℝ}
    (hc1 : 0 < c1) (hc2 : 0 < c2)
    (h0 : 0 ≤ γ1) (h12 : γ1 < γ2) (h2 : γ2 < 1)
    (hwin_lo : (1 - γ2 ^ 2) / (1 - γ1 ^ 2) < c2 / c1)
    (hwin_hi : c2 / c1 < ((1 - γ1 * γ2) / (1 - γ1 ^ 2)) ^ 2) :
    -- (1) Concrete uniform distributed realization of E_1 and of E_2 (showing strict global gap)
    (∃ u0 p0 : Fin N → ℝ, ∃ q0 : Fin 2 → ℝ, ∃ D0 : Fin 2 → Fin N → ℝ,
      dotN p0 u0 = γ1 ∧ q0 0 = 1 ∧ q0 1 = 0 ∧ dotN (D0 0) u0 = 1 ∧ dotN (D0 1) u0 = 0 ∧
      ∃ u2 p2 : Fin N → ℝ, ∃ q2 : Fin 2 → ℝ, ∃ D2 : Fin 2 → Fin N → ℝ,
        J_wide_rank1 c1 c2 γ1 γ2 u0 p0 q0 D0 < J_wide_rank1 c1 c2 γ1 γ2 u2 p2 q2 D2) ∧
    -- (2) EVERY distributed realization of E_1 is a genuine local maximum in all (u, p, q, D)
    (∀ u0 p0 : Fin N → ℝ, ∀ q0 : Fin 2 → ℝ, ∀ D0 : Fin 2 → Fin N → ℝ,
      dotN p0 u0 = γ1 → q0 0 = 1 → q0 1 = 0 → dotN (D0 0) u0 = 1 → dotN (D0 1) u0 = 0 →
      ∃ δ : ℝ, 0 < δ ∧
        ∀ u p : Fin N → ℝ, ∀ q : Fin 2 → ℝ, ∀ D : Fin 2 → Fin N → ℝ,
          (∀ k, |u k - u0 k| < δ) → (∀ k, |p k - p0 k| < δ) →
          (∀ i, |q i - q0 i| < δ) →
          J_wide_rank1 c1 c2 γ1 γ2 u p q D ≤ J_wide_rank1 c1 c2 γ1 γ2 u0 p0 q0 D0) := by
  have hmain := trap_window_local_and_global hc1 hc2 h0 h12 h2 hwin_lo hwin_hi
  have hγ1_sq : γ1 ^ 2 < 1 := by nlinarith
  have hγ2_sq : γ2 ^ 2 < 1 := by nlinarith
  have hN_pos : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hN_ne : (N : ℝ) ≠ 0 := hN_pos.ne'
  have hsqrtN_pos : 0 < Real.sqrt N := Real.sqrt_pos.mpr hN_pos
  have hsqrtN_sq : Real.sqrt N ^ 2 = N := Real.sq_sqrt hN_pos.le
  constructor
  · -- Uniform distributed witnesses for E_1 and E_2
    let u0 : Fin N → ℝ := fun _ => 1 / Real.sqrt N
    let p0 : Fin N → ℝ := fun _ => γ1 / Real.sqrt N
    let q0 : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0
    let D0 : Fin 2 → Fin N → ℝ := fun i _ => if i = 0 then 1 / Real.sqrt N else 0
    let p2 : Fin N → ℝ := fun _ => γ2 / Real.sqrt N
    let q2 : Fin 2 → ℝ := fun i => if i = 0 then 0 else 1
    let D2 : Fin 2 → Fin N → ℝ := fun i _ => if i = 0 then 0 else 1 / Real.sqrt N
    have hdot_u : dotN u0 u0 = 1 := by
      simp only [dotN, u0, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hsqrtN_pos.ne']; rw [hsqrtN_sq]
    have hdot_p0 : dotN p0 u0 = γ1 := by
      simp only [dotN, p0, u0, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hsqrtN_pos.ne']; rw [hsqrtN_sq]; ring
    have hdot_p2 : dotN p2 u0 = γ2 := by
      simp only [dotN, p2, u0, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hsqrtN_pos.ne']; rw [hsqrtN_sq]; ring
    have hdot_D00 : dotN (D0 0) u0 = 1 := by
      change dotN u0 u0 = 1; exact hdot_u
    have hdot_D01 : dotN (D0 1) u0 = 0 := by simp [dotN, D0]
    have hdot_D20 : dotN (D2 0) u0 = 0 := by simp [dotN, D2]
    have hdot_D21 : dotN (D2 1) u0 = 1 := by
      change dotN u0 u0 = 1; exact hdot_u
    refine ⟨u0, p0, q0, D0, hdot_p0, by simp [q0], by simp [q0], hdot_D00, hdot_D01,
            u0, p2, q2, D2, ?_⟩
    have hE1_eq : J_wide_rank1 c1 c2 γ1 γ2 u0 p0 q0 D0 = J_star c1 c2 γ1 γ2 γ1 1 0 := by
      simp only [J_wide_rank1, hdot_p0, hdot_D00, hdot_D01, q0, ↓reduceIte, Fin.one_eq_zero_iff,
                 Nat.succ_ne_self]
      have hloc := (hmain.2.2.2.2.2)
      obtain ⟨η, hη, hf⟩ := hloc
      exact (hf γ1 1 0 1 0 (by simp [hη]) (by norm_num)).2.2.mpr ⟨rfl, rfl, by norm_num, rfl⟩
    have hE2_eq : J_wide_rank1 c1 c2 γ1 γ2 u0 p2 q2 D2 = J_star c1 c2 γ1 γ2 γ2 0 1 := by
      simp only [J_wide_rank1, hdot_p2, hdot_D20, hdot_D21, q2, ↓reduceIte, Fin.one_eq_zero_iff,
                 Nat.succ_ne_self]
      exact (hmain.2.2.2.2.1 γ2 0 1 0 1 hγ2_sq (by norm_num)).2.mpr ⟨rfl, rfl, rfl, by norm_num⟩
    rw [hE1_eq, hE2_eq]
    exact hmain.2.2.2.1
  · -- Local optimality around ANY distributed realization of E_1
    intro u0 p0 q0 D0 hp0 hq00 hq01 hD00 hD01
    obtain ⟨η, hη, hloc⟩ := hmain.2.2.2.2.2
    -- Bound |dotN p u - dotN p0 u0| <= N * (delta * M_u + delta * M_p + delta^2)
    set M := ∑ k : Fin N, (|u0 k| + |p0 k|)
    have hM_nn : 0 ≤ M := Finset.sum_nonneg (fun k _ => by positivity)
    set δ := min (1 / 2) (η / (M + N + 1))
    have hδ_pos : 0 < δ := lt_min (by norm_num) (div_pos hη (by linarith))
    have hδ_le_half : δ ≤ 1 / 2 := min_le_left _ _
    have hδ_le_frac : δ ≤ η / (M + N + 1) := min_le_right _ _
    refine ⟨δ, hδ_pos, fun u p q D hu hp hq => ?_⟩
    have hq0_pos : 0 < q 0 ^ 2 + q 1 ^ 2 := by
      have h0q := hq 0
      rw [hq00, abs_lt] at h0q
      have : 1 / 2 < q 0 := by linarith
      nlinarith [sq_nonneg (q 1)]
    have hdot_close : |dotN p u - γ1| < η := by
      rw [← hp0]
      have hdiff_sum : dotN p u - dotN p0 u0 =
          ∑ k : Fin N, ((p k - p0 k) * u0 k + p0 k * (u k - u0 k) + (p k - p0 k) * (u k - u0 k)) := by
        simp only [dotN, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      rw [hdiff_sum]
      have htri : |∑ k : Fin N, ((p k - p0 k) * u0 k + p0 k * (u k - u0 k) +
          (p k - p0 k) * (u k - u0 k))| ≤
          ∑ k : Fin N, (|p k - p0 k| * |u0 k| + |p0 k| * |u k - u0 k| +
            |p k - p0 k| * |u k - u0 k|) := by
        calc |∑ k : Fin N, _| ≤ ∑ k : Fin N, |((p k - p0 k) * u0 k + p0 k * (u k - u0 k) +
              (p k - p0 k) * (u k - u0 k))| := Finset.abs_sum_le_sum_abs _ _
          _ ≤ _ := Finset.sum_le_sum fun k _ => by
              have h1 := abs_add_le ((p k - p0 k) * u0 k + p0 k * (u k - u0 k)) ((p k - p0 k) * (u k - u0 k))
              have h2 := abs_add_le ((p k - p0 k) * u0 k) (p0 k * (u k - u0 k))
              simp only [abs_mul] at h1 h2
              linarith
      have hterm : ∑ k : Fin N, (|p k - p0 k| * |u0 k| + |p0 k| * |u k - u0 k| +
          |p k - p0 k| * |u k - u0 k|) ≤ δ * (M + N) := by
        have h1 : ∑ k : Fin N, (|p k - p0 k| * |u0 k| + |p0 k| * |u k - u0 k| +
            |p k - p0 k| * |u k - u0 k|) ≤
            ∑ k : Fin N, (δ * |u0 k| + δ * |p0 k| + δ) := by
          refine Finset.sum_le_sum fun k _ => ?_
          have huk := (hu k).le
          have hpk := (hp k).le
          have ha1 : |p k - p0 k| * |u0 k| ≤ δ * |u0 k| := mul_le_mul_of_nonneg_right hpk (abs_nonneg _)
          have ha2 : |p0 k| * |u k - u0 k| ≤ |p0 k| * δ := mul_le_mul_of_nonneg_left huk (abs_nonneg _)
          have ha3 : |p k - p0 k| * |u k - u0 k| ≤ δ * δ :=
            mul_le_mul hpk huk (abs_nonneg _) hδ_pos.le
          have ha4 : δ * δ ≤ δ := by nlinarith
          linarith
        have h2 : ∑ k : Fin N, (δ * |u0 k| + δ * |p0 k| + δ) = δ * (M + N) := by
          simp only [M, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
                     Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
        linarith
      have hlt_eta : δ * (M + N) < η := by
        have h1 : δ * (M + N) ≤ (η / (M + N + 1)) * (M + N) :=
          mul_le_mul_of_nonneg_right hδ_le_frac (by linarith)
        have h2 : (η / (M + N + 1)) * (M + N) < η := by
          rw [div_mul_eq_mul_div, div_lt_iff₀ (by linarith : (0 : ℝ) < M + N + 1)]
          nlinarith
        linarith
      linarith
    have hE1_val : J_wide_rank1 c1 c2 γ1 γ2 u0 p0 q0 D0 = J_star c1 c2 γ1 γ2 γ1 1 0 := by
      simp only [J_wide_rank1, hp0, hq00, hq01, hD00, hD01]
      exact (hloc γ1 1 0 1 0 (by simp [hη]) (by norm_num)).2.2.mpr ⟨rfl, rfl, by norm_num, rfl⟩
    rw [hE1_val]
    exact (hloc (dotN p u) (q 0) (q 1) (dotN (D 0) u) (dotN (D 1) u) hdot_close hq0_pos).2.1

end
end WriteRuleTrap

#print axioms WriteRuleTrap.stationary_moment_equations
#print axioms WriteRuleTrap.J_full_le_J_star
#print axioms WriteRuleTrap.F_chan_le_peak
#print axioms WriteRuleTrap.trap_window_width
#print axioms WriteRuleTrap.trap_window_local_and_global
#print axioms WriteRuleTrap.concrete_trap_1_05_03_09
#print axioms WriteRuleTrap.unbounded_ratio_trap
#print axioms WriteRuleTrap.wide_rank1_keeps_E1_trap
