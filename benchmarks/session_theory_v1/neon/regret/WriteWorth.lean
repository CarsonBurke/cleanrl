import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

/-!
Exact write-plus-act accounting, miscalibrated-belief break, approximate-belief
extension of 450, wishful-writing / untried-act witnesses, and exact 1-bit XOR
no-lookahead lower bound across all 16 encoders.
-/

namespace WriteWorth
open Finset
noncomputable section

lemma telescope_sub (f : ℕ → ℝ) (T : ℕ) :
    ∑ t ∈ range T, (f t - f (t + 1)) = f 0 - f T := by
  induction T with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih]
    ring

/-- 1a. Exact finite-life accounting for ANY carried memory using honest
conditional posteriors `b_hon t = P*(· | s_t, Z_t)` and `b_pre (t+1) = P*(· | W_{t+1})`.
Needs only `V_hon T = 0` and the honest-posterior Bellman identity
`Q_hon t = r t + V_pre (t + 1)` (expectations along the lived course). -/
theorem honest_write_act_telescope (T : ℕ)
    (V_hon V_pre Q_hon r : ℕ → ℝ)
    (hVT : V_hon T = 0)
    (hQ : ∀ t < T, Q_hon t = r t + V_pre (t + 1)) :
    V_hon 0 - ∑ t ∈ range T, r t =
      (∑ t ∈ range T, (V_pre (t + 1) - V_hon (t + 1))) +
      (∑ t ∈ range T, (V_hon t - Q_hon t)) := by
  have htel := telescope_sub V_hon T
  have hsplit : ∑ t ∈ range T, (V_hon t - r t - V_hon (t + 1)) =
      (∑ t ∈ range T, (V_pre (t + 1) - V_hon (t + 1))) +
      (∑ t ∈ range T, (V_hon t - Q_hon t)) := by
    rw [← sum_add_distrib]
    refine sum_congr rfl (fun t ht => ?_)
    have h := hQ t (mem_range.mp ht)
    linarith
  have hleft : ∑ t ∈ range T, (V_hon t - r t - V_hon (t + 1)) =
      V_hon 0 - ∑ t ∈ range T, r t := by
    have hre : ∑ t ∈ range T, (V_hon t - r t - V_hon (t + 1)) =
        (∑ t ∈ range T, (V_hon t - V_hon (t + 1))) - ∑ t ∈ range T, r t := by
      rw [← sum_sub_distrib]
      refine sum_congr rfl (fun t _ => by ring)
    rw [hre, htel, hVT, sub_zero]
  linarith

/-- 1b. Per-write nonnegativity by Jensen: if `V` has a supporting functional `g`
at `b_bar = ∑ p_i b_i` (satisfied by any convex `V*`), then `∑ p_i V(b_i) - V(b_bar) ≥ 0`. -/
theorem write_loss_nonneg_jensen {ι : Type*} (s : Finset ι)
    (p b Vb : ι → ℝ) (Vbar g : ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i)
    (hsum : ∑ i ∈ s, p i = 1)
    (hsup : ∀ i ∈ s, Vb i ≥ Vbar + g * (b i - ∑ j ∈ s, p j * b j)) :
    0 ≤ (∑ i ∈ s, p i * Vb i) - Vbar := by
  set bbar := ∑ j ∈ s, p j * b j
  have hcenter : ∑ i ∈ s, p i * (b i - bbar) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, bbar, sub_self]
  have hge : ∑ i ∈ s, p i * (Vbar + g * (b i - bbar)) ≤ ∑ i ∈ s, p i * Vb i :=
    sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hsup i hi) (hp i hi))
  have hlhs : ∑ i ∈ s, p i * (Vbar + g * (b i - bbar)) = Vbar := by
    have h1 : ∑ i ∈ s, p i * (Vbar + g * (b i - bbar)) =
        (∑ i ∈ s, p i * Vbar) + g * (∑ i ∈ s, p i * (b i - bbar)) := by
      rw [mul_sum, ← sum_add_distrib]
      refine sum_congr rfl (fun i _ => by ring)
    rw [h1, ← sum_mul, hsum, one_mul, hcenter, mul_zero, add_zero]
  linarith

/-- 1c. Exact 3-term identity when plugging a believed posterior `b_hat` into `V*`:
miscalibration adds the 3rd forecast-drift term. -/
theorem believed_three_term_telescope (T : ℕ)
    (V_hat V_pre_hat V_pre_hat_q Q_hat r_hat r_true : ℕ → ℝ)
    (hVT : V_hat T = 0)
    (hQ : ∀ t < T, Q_hat t = r_hat t + V_pre_hat_q (t + 1)) :
    V_hat 0 - ∑ t ∈ range T, r_true t =
      (∑ t ∈ range T, (V_pre_hat (t + 1) - V_hat (t + 1))) +
      (∑ t ∈ range T, (V_hat t - Q_hat t)) +
      (∑ t ∈ range T, ((r_hat t + V_pre_hat_q (t + 1)) - (r_true t + V_pre_hat (t + 1)))) := by
  have htel := telescope_sub V_hat T
  have hsum : ∑ t ∈ range T, (V_hat t - r_true t - V_hat (t + 1)) =
      (∑ t ∈ range T, (V_pre_hat (t + 1) - V_hat (t + 1))) +
      (∑ t ∈ range T, (V_hat t - Q_hat t)) +
      (∑ t ∈ range T, ((r_hat t + V_pre_hat_q (t + 1)) - (r_true t + V_pre_hat (t + 1)))) := by
    rw [← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl (fun t ht => ?_)
    have h := hQ t (mem_range.mp ht)
    linarith
  have hleft : ∑ t ∈ range T, (V_hat t - r_true t - V_hat (t + 1)) =
      V_hat 0 - ∑ t ∈ range T, r_true t := by
    have hre : ∑ t ∈ range T, (V_hat t - r_true t - V_hat (t + 1)) =
        (∑ t ∈ range T, (V_hat t - V_hat (t + 1))) - ∑ t ∈ range T, r_true t := by
      rw [← sum_sub_distrib]
      refine sum_congr rfl (fun t _ => by ring)
    rw [hre, htel, hVT, sub_zero]
  linarith

/-- 1d. Flipped-belief witness (`T = 2`, fair `θ ∈ {0, 1}`, lossless `Z_1 = θ`,
believed `b_hat_1 = 1 - θ`, safe pays `1/2`, risky pays `θ`).
True regret is `1/2`; honest Case 1 gives `write=0, act=1/2`; believed Case 2 gives
`write=0` (with outcome `θ=0` negative at `-1/2`), `act=0`, and 3rd miscalibration term `1/2`. -/
theorem flipped_belief_witness :
    let V_opt : ℝ := 3 / 4
    let r_actual : ℝ := (1 / 2) * (1 / 2) + (1 / 2) * 0
    let true_regret := V_opt - r_actual
    -- Case 1 (honest posterior b_hon = θ):
    let write_hon : ℝ := (1 / 2) * (1 - 1) + (1 / 2) * (1 / 2 - 1 / 2)
    let act_hon : ℝ := (1 / 2) * (1 - 1 / 2) + (1 / 2) * (1 / 2 - 0)
    -- Case 2 (believed posterior b_hat = 1 - θ):
    let write_hat_theta0 : ℝ := (1 / 2 : ℝ) - 1
    let write_hat : ℝ := (1 / 2) * (1 - 1 / 2) + (1 / 2) * write_hat_theta0
    let act_hat : ℝ := (1 / 2) * (1 / 2 - 1 / 2) + (1 / 2) * (1 - 1)
    let miscal_term : ℝ := (1 / 2) * (1 / 2 - 1 / 2) + (1 / 2) * (1 - 0)
    true_regret = 1 / 2 ∧
    write_hon = 0 ∧ act_hon = 1 / 2 ∧ write_hon + act_hon = true_regret ∧
    write_hat_theta0 = -(1 / 2) ∧
    write_hat = 0 ∧ act_hat = 0 ∧ write_hat + act_hat ≠ true_regret ∧
    write_hat + act_hat + miscal_term = true_regret := by
  dsimp
  norm_num

/-- 2a. Exact finite-life telescope for Astra's 450 (`L*G + h`) under approximate forecasts.
Separates 450's `T*H/L + (C_T - C_0) + ∑ excl`, 451's carried-G* drift,
leader G-drift, and 1-step `(r+h)` + Bellman tolerance errors. -/
theorem approx_450_telescope (T : ℕ) (L H : ℝ) (hL : 0 < L)
    (C Gstar_true Gstar_carry G_lead r_true excl drift_lead err_rh tol : ℕ → ℝ)
    (h_surv : ∀ t < T, L * Gstar_carry t ≤ C t)
    (h_lead : ∀ t < T, C t ≤ L * G_lead t + H)
    (h_step : ∀ t < T,
      r_true t ≥ G_lead t + C t - C (t + 1) - excl t - drift_lead t - err_rh t - tol t) :
    ∑ t ∈ range T, (Gstar_true t - r_true t) ≤
      (T : ℝ) * (H / L) + (C T - C 0) +
      (∑ t ∈ range T, excl t) +
      (∑ t ∈ range T, (Gstar_true t - Gstar_carry t)) +
      (∑ t ∈ range T, drift_lead t) +
      (∑ t ∈ range T, (err_rh t + tol t)) := by
  have htel : ∑ t ∈ range T, (C (t + 1) - C t) = C T - C 0 := by
    have h := telescope_sub C T
    have hneg : ∑ t ∈ range T, (C (t + 1) - C t) = - ∑ t ∈ range T, (C t - C (t + 1)) := by
      rw [← sum_neg_distrib]
      refine sum_congr rfl (fun t _ => by ring)
    linarith
  have hconst : ∑ _t ∈ range T, (H / L) = (T : ℝ) * (H / L) := by
    simp
  have hpt : ∀ t ∈ range T,
      Gstar_true t - r_true t ≤
        (H / L) + (C (t + 1) - C t) + excl t +
        (Gstar_true t - Gstar_carry t) + drift_lead t + (err_rh t + tol t) := by
    intro t ht
    have hlt := mem_range.mp ht
    have hs := h_surv t hlt
    have hl := h_lead t hlt
    have hst := h_step t hlt
    have hG : Gstar_carry t - G_lead t ≤ H / L := by
      have h1 : L * (Gstar_carry t - G_lead t) ≤ H := by linarith
      exact (le_div_iff₀ hL).mpr (by linarith)
    linarith
  have hsum := sum_le_sum hpt
  simp only [sum_add_distrib, hconst, htel] at hsum ⊢
  linarith

/-- 2b. Wishful-writing and untried-act exclusion witnesses.
(i) Wishful writing: 2 worlds `θ ∈ {0,1}`, risky pays `2θ - 1`, safe pays `0`;
honest memory gives `V(Z=1) = T-1 > 0 = V(Z=0)`, mean pay `(T-1)/2`;
always writing `Z=1` to maximize `V(Z)` earns `0`, losing `(T-1)/2`.
(ii) Untried-act exclusion: safe pays `1/2`, risky pays `1`; approximate `q` predicts
safe exactly (`R = 0`) and risky as `0`, excluding `g* = 1` at `t = 0` and losing `T/2`. -/
theorem wishful_and_untried_act_witness (T : ℕ) (hT : 1 ≤ T) :
    let honest_pay : ℝ := (1 / 2) * ((T : ℝ) - 1) + (1 / 2) * 0
    let wishful_pay : ℝ := (1 / 2) * ((T : ℝ) - 1) + (1 / 2) * (-((T : ℝ) - 1))
    let untried_opt : ℝ := (T : ℝ) * 1
    let untried_safe : ℝ := (T : ℝ) * (1 / 2)
    honest_pay - wishful_pay = ((T : ℝ) - 1) / 2 ∧
    0 ≤ honest_pay - wishful_pay ∧
    untried_opt - untried_safe = (T : ℝ) / 2 := by
  dsimp
  have hTr : (1 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  refine ⟨by ring, by linarith, by ring⟩

/-- Exact per-step gain over `1/2` in Body 1 (`y1 = θ xor Za`) for a deterministic
1-bit encoder `f : Bool × Bool → Bool`, multiplied by 16 for exact integer arithmetic.
Wait: for each `m ∈ {false, true}`, `|n0(m) - n1(m)|` is the imbalance of `Za` inside `f⁻¹(m)`. -/
def imbalanceA (f : Bool → Bool → Bool) (m : Bool) : ℤ :=
  let c0 : ℤ := (if f false false = m then 1 else 0) + (if f false true = m then 1 else 0)
  let c1 : ℤ := (if f true false = m then 1 else 0) + (if f true true = m then 1 else 0)
  |c0 - c1|

def imbalanceB (f : Bool → Bool → Bool) (m : Bool) : ℤ :=
  let c0 : ℤ := (if f false false = m then 1 else 0) + (if f true false = m then 1 else 0)
  let c1 : ℤ := (if f false true = m then 1 else 0) + (if f true true = m then 1 else 0)
  |c0 - c1|

/-- 3a. For EVERY deterministic 1-bit encoder `f : Bool → Bool → Bool` of `(Za, Zb)`,
the sum of Body 1 and Body 2 gains (in units of `1/16`) is at most `4` (i.e. `1/4`). -/
theorem xor_1bit_encoder_sum_le_four (f00 f01 f10 f11 : Bool) :
    let f : Bool → Bool → Bool := fun a b =>
      match a, b with
      | false, false => f00
      | false, true => f01
      | true, false => f10
      | true, true => f11
    (imbalanceA f false + imbalanceA f true) +
    (imbalanceB f false + imbalanceB f true) ≤ 4 := by
  fin_cases f00 <;> fin_cases f01 <;> fin_cases f10 <;> fin_cases f11 <;>
    decide

/-- 3b. Consequence for ANY randomized 1-bit write at `t = 0` blind to Body 1 vs Body 2:
average gain across Body 1 and Body 2 is at most `1/8` per step (`t ≥ 2`), so worst-case
regret against the optimal 1-bit write (gain `1/4` per step) is at least `(T - 2) / 8`. -/
theorem xor_two_body_no_lookahead_lower (T : ℕ) (hT : 2 ≤ T)
    (g1 g2 : ℝ) (hsum : g1 + g2 ≤ 1 / 4) :
    let reg1 : ℝ := (1 / 4 - g1) * ((T : ℝ) - 2)
    let reg2 : ℝ := (1 / 4 - g2) * ((T : ℝ) - 2)
    ((T : ℝ) - 2) / 8 ≤ max reg1 reg2 := by
  dsimp
  have hTr : (0 : ℝ) ≤ (T : ℝ) - 2 := by
    have : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
    linarith
  have havg : ((T : ℝ) - 2) / 8 ≤ (1 / 2) * ((1 / 4 - g1) * ((T : ℝ) - 2) +
      (1 / 4 - g2) * ((T : ℝ) - 2)) := by
    have h1 : 1 / 4 ≤ (1 / 4 - g1) + (1 / 4 - g2) := by linarith
    nlinarith
  rcases le_total ((1 / 4 - g1) * ((T : ℝ) - 2)) ((1 / 4 - g2) * ((T : ℝ) - 2)) with h | h
  · rw [max_eq_right h]; linarith
  · rw [max_eq_left h]; linarith

end
end WriteWorth

#print axioms WriteWorth.honest_write_act_telescope
#print axioms WriteWorth.write_loss_nonneg_jensen
#print axioms WriteWorth.believed_three_term_telescope
#print axioms WriteWorth.flipped_belief_witness
#print axioms WriteWorth.approx_450_telescope
#print axioms WriteWorth.wishful_and_untried_act_witness
#print axioms WriteWorth.xor_1bit_encoder_sum_le_four
#print axioms WriteWorth.xor_two_body_no_lookahead_lower
