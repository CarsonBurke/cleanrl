import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Exact expected pay, saddle vs local-maximum classification, 455 write/act
decomposition, multi-bit parity & idle-carry correlation reduction, and
discrete-time escape lower bound for the smallest recurring XOR life.
-/

namespace RecurringXorSaddle
open Finset
noncomputable section

/-- Exact expected episode pay for the smallest recurring XOR life (k = 1):
Row 0 shows fair bit Z ∈ {0,1}; writer sets M = 1 with prob w0 (if Z=0) or w1 (if Z=1).
Row 1 shows Y = θ xor Z (θ fair, independent of Z); reader picks risky (pay θ)
with prob p_{m,y} and safe (pay c) otherwise.
Explicit sum over all 8 outcomes (Z, θ, M) ∈ {0,1}^3. -/
def xorPay (c w0 w1 p00 p01 p10 p11 : ℝ) : ℝ :=
  -- (Z=0, θ=0 => Y=0):
  (1 / 4) * ((1 - w0) * (p00 * 0 + (1 - p00) * c) + w0 * (p10 * 0 + (1 - p10) * c)) +
  -- (Z=0, θ=1 => Y=1):
  (1 / 4) * ((1 - w0) * (p01 * 1 + (1 - p01) * c) + w0 * (p11 * 1 + (1 - p11) * c)) +
  -- (Z=1, θ=0 => Y=1):
  (1 / 4) * ((1 - w1) * (p01 * 0 + (1 - p01) * c) + w1 * (p11 * 0 + (1 - p11) * c)) +
  -- (Z=1, θ=1 => Y=0):
  (1 / 4) * ((1 - w1) * (p00 * 1 + (1 - p00) * c) + w1 * (p10 * 1 + (1 - p10) * c))

/-- 1. Exact closed form of `xorPay` in terms of `wbar = (w0+w1)/2`, `dw = w1-w0`,
`pbar1 = (p10+p11)/2`, `pbar0 = (p00+p01)/2`, `dp = (p10-p11) + (p01-p00)`. -/
theorem xor_exact_pay (c w0 w1 p00 p01 p10 p11 : ℝ) :
    let wbar := (w0 + w1) / 2
    let dw := w1 - w0
    let pbar1 := (p10 + p11) / 2
    let pbar0 := (p00 + p01) / 2
    let dp := (p10 - p11) + (p01 - p00)
    xorPay c w0 w1 p00 p01 p10 p11 =
      c + ((1 - 2 * c) / 2) * (wbar * pbar1 + (1 - wbar) * pbar0) + (1 / 8) * dw * dp := by
  dsimp [xorPay]
  ring

/-- 2a. Exact 1-bit parity-combining step for k bits:
Given prior parity correlation `dw_prev = W1 - W0` (with `P(M=1|P=0)=W0`, `P(M=1|P=1)=W1`)
and an arbitrary 4-parameter stochastic write `w_{m,z} = P(M'=1 | M=m, Z=z)` on a fresh
fair bit `Z`, the new correlation `W1' - W0'` with `P' = P xor Z` equals `d * (W1 - W0)`
where `d = ((w01 + w10) - (w00 + w11)) / 2`. -/
theorem parity_correlation_step (W0 W1 w00 w01 w10 w11 : ℝ) :
    -- P(M'=1 | P'=0): half (P=0, Z=0) + half (P=1, Z=1)
    let W0' := (1 / 2) * ((1 - W0) * w00 + W0 * w10) + (1 / 2) * ((1 - W1) * w01 + W1 * w11)
    -- P(M'=1 | P'=1): half (P=0, Z=1) + half (P=1, Z=0)
    let W1' := (1 / 2) * ((1 - W0) * w01 + W0 * w11) + (1 / 2) * ((1 - W1) * w00 + W1 * w10)
    let d := ((w01 + w10) - (w00 + w11)) / 2
    W1' - W0' = d * (W1 - W0) := by
  dsimp
  ring

/-- 2b. Exact idle carry step: transition `P(M'=1|M=0)=r0`, `P(M'=1|M=1)=r1` multiplies
parity correlation `W1 - W0` by `ρ = r1 - r0`. -/
theorem idle_correlation_step (W0 W1 r0 r1 : ℝ) :
    let W0' := (1 - W0) * r0 + W0 * r1
    let W1' := (1 - W1) * r0 + W1 * r1
    W1' - W0' = (r1 - r0) * (W1 - W0) := by
  dsimp
  ring

/-- 3. At `c = 1/2`, "keeps nothing, stays safe" (`w0 = w1 = wbar`, `p = 0`) is a
strict saddle inside the flat manifold `{dw = 0} ∪ {dp = 0}`:
explicit improving direction (`+ε^2/4`) and worsening direction (`-ε^2/4`). -/
theorem saddle_at_half (wbar ε : ℝ) :
    xorPay (1 / 2) wbar wbar 0 0 0 0 = 1 / 2 ∧
    xorPay (1 / 2) wbar (wbar + ε) 0 ε ε 0 = 1 / 2 + ε ^ 2 / 4 ∧
    xorPay (1 / 2) wbar (wbar + ε) ε 0 0 ε = 1 / 2 - ε ^ 2 / 4 ∧
    (∀ p00 p01 p10 p11, xorPay (1 / 2) wbar wbar p00 p01 p10 p11 = 1 / 2) ∧
    (∀ w0 w1, xorPay (1 / 2) w0 w1 0 0 0 0 = 1 / 2) := by
  refine ⟨by dsimp [xorPay]; ring, by dsimp [xorPay]; ring, by dsimp [xorPay]; ring,
    fun _ _ _ _ => by dsimp [xorPay]; ring, fun _ _ => by dsimp [xorPay]; ring⟩

/-- 4a. For `c ∈ (1/2, 1)`, EVERY interior "keeps nothing, stays safe" point
(`w0 = w1 = wbar ∈ (0, 1)`, `p = 0`) is a TRUE LOCAL MAXIMUM:
on the open ball `|w1 - w0| < 4 * (c - 1/2) * min wbar (1 - wbar)` with `p_{my} ≥ 0`,
`xorPay ≤ c`, with STRICT `< c` whenever `p00 + p01 + p10 + p11 > 0`. -/
theorem local_max_above_half (c w0 w1 p00 p01 p10 p11 : ℝ)
    (hc : 1 / 2 < c)
    (hp00 : 0 ≤ p00) (hp01 : 0 ≤ p01) (hp10 : 0 ≤ p10) (hp11 : 0 ≤ p11)
    (hball : |w1 - w0| < 4 * (c - 1 / 2) * min ((w0 + w1) / 2) (1 - (w0 + w1) / 2)) :
    xorPay c w0 w1 p00 p01 p10 p11 ≤ c ∧
    (0 < p00 + p01 + p10 + p11 → xorPay c w0 w1 p00 p01 p10 p11 < c) := by
  set wbar := (w0 + w1) / 2
  set dw := w1 - w0
  set μ := min wbar (1 - wbar)
  set γ := c - 1 / 2
  have hγ : 0 < γ := sub_pos.mpr hc
  have hμ1 : μ ≤ wbar := min_le_left _ _
  have hμ2 : μ ≤ 1 - wbar := min_le_right _ _
  have hpay : xorPay c w0 w1 p00 p01 p10 p11 =
      c - γ * (wbar * ((p10 + p11) / 2) + (1 - wbar) * ((p00 + p01) / 2)) +
      (1 / 8) * dw * ((p10 - p11) + (p01 - p00)) := by
    have h := xor_exact_pay c w0 w1 p00 p01 p10 p11
    dsimp at h
    rw [h]
    simp only [wbar, dw, γ]
    ring
  have hP1 : 0 ≤ (p10 + p11) / 2 := by linarith
  have hP0 : 0 ≤ (p00 + p01) / 2 := by linarith
  have hlin : μ * ((p10 + p11 + p00 + p01) / 2) ≤
      wbar * ((p10 + p11) / 2) + (1 - wbar) * ((p00 + p01) / 2) := by
    have h1 := mul_le_mul_of_nonneg_right hμ1 hP1
    have h2 := mul_le_mul_of_nonneg_right hμ2 hP0
    linarith
  have hdp_abs : |(p10 - p11) + (p01 - p00)| ≤ p10 + p11 + p00 + p01 := by
    rw [abs_le]
    constructor <;> linarith
  have hprod : dw * ((p10 - p11) + (p01 - p00)) ≤ |dw| * (p10 + p11 + p00 + p01) := by
    calc dw * ((p10 - p11) + (p01 - p00))
        ≤ |dw * ((p10 - p11) + (p01 - p00))| := le_abs_self _
      _ = |dw| * |(p10 - p11) + (p01 - p00)| := abs_mul _ _
      _ ≤ |dw| * (p10 + p11 + p00 + p01) :=
          mul_le_mul_of_nonneg_left hdp_abs (abs_nonneg _)
  have hcoef : 0 < γ * μ / 2 - |dw| / 8 := by
    have : |dw| < 4 * γ * μ := hball
    linarith
  have hS : 0 ≤ p10 + p11 + p00 + p01 := by linarith
  have hbound : xorPay c w0 w1 p00 p01 p10 p11 ≤
      c - (γ * μ / 2 - |dw| / 8) * (p10 + p11 + p00 + p01) := by
    have hlin' := mul_le_mul_of_nonneg_left hlin (le_of_lt hγ)
    linarith [hpay, hlin', hprod]
  constructor
  · nlinarith
  · intro hpos
    have : 0 < (γ * μ / 2 - |dw| / 8) * (p10 + p11 + p00 + p01) :=
      mul_pos hcoef (by linarith)
    linarith

/-- 4b. At the degenerate corner `w0 = w1 = 0, p = 0`, `c ∈ (1/2, 1)` is a saddle
(moving `w1 = ε, p10 = ε` gives `c + (1 - c) ε^2 / 4 > c`). -/
theorem corner_saddle_above_half (c ε : ℝ) :
    xorPay c 0 ε 0 0 ε 0 = c + ((1 - c) / 4) * ε ^ 2 := by
  dsimp [xorPay]
  ring

/-- 5a. Exact 455 accounting at `c = 1/2` for ALL `(w0, w1, p) ∈ [0,1]^6`:
Honest-posterior optimal value is `1/2 + |w1 - w0|/4`, so
`WriteLoss = (1 - |dw|)/4 ≥ 0`, `ActShortfall = (2|dw| - dw*dp)/8 ≥ 0`,
`WriteLoss + ActShortfall = 3/4 - xorPay`.
At `dp = 0`, `WriteLoss + ActShortfall = 1/4` identically (rising ActShortfall
exactly cancels falling WriteLoss!). -/
theorem write_act_split_half (w0 w1 p00 p01 p10 p11 : ℝ)
    (hw0 : 0 ≤ w0) (hw0' : w0 ≤ 1) (hw1 : 0 ≤ w1) (hw1' : w1 ≤ 1)
    (hp00 : 0 ≤ p00) (hp00' : p00 ≤ 1) (hp01 : 0 ≤ p01) (hp01' : p01 ≤ 1)
    (hp10 : 0 ≤ p10) (hp10' : p10 ≤ 1) (hp11 : 0 ≤ p11) (hp11' : p11 ≤ 1) :
    let wbar := (w0 + w1) / 2
    let dw := w1 - w0
    let dp := (p10 - p11) + (p01 - p00)
    let V_hon := (1 / 4) * (max wbar w1 + max wbar w0 +
                            max (1 - wbar) (1 - w1) + max (1 - wbar) (1 - w0))
    let write_loss := (3 / 4) - V_hon
    let act_shortfall := V_hon - xorPay (1 / 2) w0 w1 p00 p01 p10 p11
    V_hon = 1 / 2 + |dw| / 4 ∧
    write_loss = (1 - |dw|) / 4 ∧
    act_shortfall = (2 * |dw| - dw * dp) / 8 ∧
    0 ≤ write_loss ∧
    0 ≤ act_shortfall ∧
    write_loss + act_shortfall = 3 / 4 - xorPay (1 / 2) w0 w1 p00 p01 p10 p11 := by
  dsimp
  have hpay := xor_exact_pay (1 / 2) w0 w1 p00 p01 p10 p11
  dsimp at hpay
  have hV : (1 / 4 : ℝ) * (max ((w0 + w1) / 2) w1 + max ((w0 + w1) / 2) w0 +
      max (1 - (w0 + w1) / 2) (1 - w1) + max (1 - (w0 + w1) / 2) (1 - w0)) =
      1 / 2 + |w1 - w0| / 4 := by
    rcases le_total w0 w1 with h | h
    · rw [abs_of_nonneg (by linarith),
          max_eq_right (by linarith), max_eq_left (by linarith),
          max_eq_left (by linarith), max_eq_right (by linarith)]
      ring
    · rw [abs_of_nonpos (by linarith),
          max_eq_left (by linarith), max_eq_right (by linarith),
          max_eq_right (by linarith), max_eq_left (by linarith)]
      ring
  have hdw_le : |w1 - w0| ≤ 1 := by
    rw [abs_le]; constructor <;> linarith
  have hdp_le : |(p10 - p11) + (p01 - p00)| ≤ 2 := by
    rw [abs_le]; constructor <;> linarith
  have hact_nn : 0 ≤ (2 * |w1 - w0| - (w1 - w0) * ((p10 - p11) + (p01 - p00))) / 8 := by
    have hmul : (w1 - w0) * ((p10 - p11) + (p01 - p00)) ≤ 2 * |w1 - w0| := by
      calc (w1 - w0) * ((p10 - p11) + (p01 - p00))
          ≤ |(w1 - w0) * ((p10 - p11) + (p01 - p00))| := le_abs_self _
        _ = |w1 - w0| * |(p10 - p11) + (p01 - p00)| := abs_mul _ _
        _ ≤ |w1 - w0| * 2 := mul_le_mul_of_nonneg_left hdp_le (abs_nonneg _)
        _ = 2 * |w1 - w0| := by ring
    linarith
  refine ⟨hV, by linarith, by linarith, by linarith, by linarith, by ring⟩

/-- 5b. For `c ∈ (1/2, 1)`, inside the basin `|w1 - w0| ≤ 4*(c - 1/2)*min wbar (1-wbar)`,
even the honest-posterior optimal value `V_hon` is identically flat at `c`,
so `WriteLoss = (1 - c)/2` (100% of regret, zero slope!) and `ActShortfall(w, 0) = 0`. -/
theorem write_act_basin_above_half (c w0 w1 : ℝ) (hc : 1 / 2 ≤ c)
    (hball : |w1 - w0| ≤ 4 * (c - 1 / 2) * min ((w0 + w1) / 2) (1 - (w0 + w1) / 2)) :
    let wbar := (w0 + w1) / 2
    let V_hon := (1 / 4) * (max (2 * c * wbar) w1 + max (2 * c * wbar) w0 +
                            max (2 * c * (1 - wbar)) (1 - w1) + max (2 * c * (1 - wbar)) (1 - w0))
    V_hon = c ∧ (1 + c) / 2 - V_hon = (1 - c) / 2 ∧
    V_hon - xorPay c w0 w1 0 0 0 0 = 0 := by
  dsimp
  have h1 : |w1 - w0| ≤ 4 * (c - 1 / 2) * ((w0 + w1) / 2) := by
    have hle : min ((w0 + w1) / 2) (1 - (w0 + w1) / 2) ≤ (w0 + w1) / 2 := min_le_left _ _
    nlinarith
  have h2 : |w1 - w0| ≤ 4 * (c - 1 / 2) * (1 - (w0 + w1) / 2) := by
    have hle : min ((w0 + w1) / 2) (1 - (w0 + w1) / 2) ≤ 1 - (w0 + w1) / 2 := min_le_right _ _
    nlinarith
  have h1' := abs_le.mp h1
  have h2' := abs_le.mp h2
  have hV : (1 / 4 : ℝ) * (max (2 * c * ((w0 + w1) / 2)) w1 + max (2 * c * ((w0 + w1) / 2)) w0 +
      max (2 * c * (1 - (w0 + w1) / 2)) (1 - w1) + max (2 * c * (1 - (w0 + w1) / 2)) (1 - w0)) = c := by
    rw [max_eq_left (by linarith), max_eq_left (by linarith),
        max_eq_left (by linarith), max_eq_left (by linarith)]
    ring
  have hzero : xorPay c w0 w1 0 0 0 0 = c := by dsimp [xorPay]; ring
  exact ⟨hV, by linarith, by linarith⟩

lemma pow_sub_le_mul (k : ℕ) (x y : ℝ) (hx : 0 ≤ x) (hxy : x ≤ y) :
    y ^ (k + 1) - x ^ (k + 1) ≤ ((k + 1 : ℕ) : ℝ) * (y - x) * y ^ k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hy : 0 ≤ y := le_trans hx hxy
    have hsub : 0 ≤ y ^ (k + 1) - x ^ (k + 1) := by
      have := pow_le_pow_left₀ hx hxy (k + 1)
      linarith
    have h1 : x * (y ^ (k + 1) - x ^ (k + 1)) ≤ y * (y ^ (k + 1) - x ^ (k + 1)) :=
      mul_le_mul_of_nonneg_right hxy hsub
    have h2 : y * (y ^ (k + 1) - x ^ (k + 1)) ≤ y * (((k + 1 : ℕ) : ℝ) * (y - x) * y ^ k) :=
      mul_le_mul_of_nonneg_left ih hy
    have hsplit : y ^ (k + 2) - x ^ (k + 2) =
        (y - x) * y ^ (k + 1) + x * (y ^ (k + 1) - x ^ (k + 1)) := by
      rw [pow_succ, pow_succ]; ring
    have hrhs : ((k + 2 : ℕ) : ℝ) * (y - x) * y ^ (k + 1) =
        (y - x) * y ^ (k + 1) + y * (((k + 1 : ℕ) : ℝ) * (y - x) * y ^ k) := by
      push_cast; rw [pow_succ]; ring
    linarith

/-- 6a. One-step reciprocal-power bound for discrete gradient ascent on a degree `r+2`
monomial (`r = k - 1 ≥ 1`): if `0 < x ≤ y ≤ x + α * x^(r+1)` then
`1 / x^r - 1 / y^r ≤ r * α`. -/
lemma inv_pow_step_bound (r : ℕ) (hr : 1 ≤ r) (x y α : ℝ)
    (hx : 0 < x) (hxy : x ≤ y) (hstep : y ≤ x + α * x ^ (r + 1)) :
    1 / x ^ r - 1 / y ^ r ≤ (r : ℝ) * α := by
  have hy : 0 < y := lt_of_lt_of_le hx hxy
  have hxr : 0 < x ^ r := pow_pos hx r
  have hyr : 0 < y ^ r := pow_pos hy r
  have hgeom : y ^ r - x ^ r ≤ (r : ℝ) * (y - x) * y ^ (r - 1) := by
    have h := pow_sub_le_mul (r - 1) x y (le_of_lt hx) hxy
    have hreq : (r - 1) + 1 = r := by omega
    rw [hreq] at h
    exact h
  have hyr_eq : y ^ r = y * y ^ (r - 1) := by
    have : r = (r - 1) + 1 := by omega
    conv_lhs => rw [this, pow_succ]
    ring
  have hsub : 1 / x ^ r - 1 / y ^ r = (y ^ r - x ^ r) / (x ^ r * y ^ r) := by
    field_simp
  rw [hsub, div_le_iff₀ (mul_pos hxr hyr)]
  have h1 : (r : ℝ) * (y - x) * y ^ (r - 1) ≤ (r : ℝ) * (α * x ^ (r + 1)) * y ^ (r - 1) := by
    have hr0 : (0 : ℝ) ≤ (r : ℝ) := Nat.cast_nonneg r
    have hy1 : 0 ≤ y ^ (r - 1) := pow_nonneg (le_of_lt hy) _
    have hdx : y - x ≤ α * x ^ (r + 1) := by linarith
    nlinarith [mul_le_mul_of_nonneg_left hdx hr0]
  have h2 : (r : ℝ) * (α * x ^ (r + 1)) * y ^ (r - 1) ≤ (r : ℝ) * α * (x ^ r * y ^ r) := by
    have hα0 : 0 ≤ α := by
      have : 0 ≤ α * x ^ (r + 1) := by linarith
      exact nonneg_of_mul_nonneg_left this (pow_pos hx (r + 1))
    have hr0 : (0 : ℝ) ≤ (r : ℝ) := Nat.cast_nonneg r
    have hprod : x ^ (r + 1) * y ^ (r - 1) ≤ x ^ r * y ^ r := by
      rw [pow_succ, hyr_eq]
      have h0 : 0 ≤ x ^ r * y ^ (r - 1) := mul_nonneg (le_of_lt hxr) (pow_nonneg (le_of_lt hy) _)
      nlinarith
    have hcoeff : 0 ≤ (r : ℝ) * α := mul_nonneg hr0 hα0
    calc (r : ℝ) * (α * x ^ (r + 1)) * y ^ (r - 1)
        = ((r : ℝ) * α) * (x ^ (r + 1) * y ^ (r - 1)) := by ring
      _ ≤ ((r : ℝ) * α) * (x ^ r * y ^ r) := mul_le_mul_of_nonneg_left hprod hcoeff
      _ = (r : ℝ) * α * (x ^ r * y ^ r) := by ring
  linarith

/-- 6b. Exact discrete-time escape lower bound for degree `r + 2` (`r = k - 1 ≥ 1`):
if `0 < x t ≤ x (t+1) ≤ x t + α * (x t)^(r+1)` for all `t < T`, then
`1 / (x 0)^r - 1 / (x T)^r ≤ T * r * α`, so `T ≥ (x_0^(-r) - x_T^(-r)) / (r * α)`. -/
theorem power_law_escape_time_discrete (r T : ℕ) (hr : 1 ≤ r) (α : ℝ) (x : ℕ → ℝ)
    (hpos : ∀ t ≤ T, 0 < x t)
    (hmono : ∀ t < T, x t ≤ x (t + 1))
    (hstep : ∀ t < T, x (t + 1) ≤ x t + α * x t ^ (r + 1)) :
    1 / x 0 ^ r - 1 / x T ^ r ≤ (T : ℝ) * ((r : ℝ) * α) := by
  induction T with
  | zero => simp
  | succ n ih =>
    have hprev := ih
      (fun t ht => hpos t (Nat.le_succ_of_le ht))
      (fun t ht => hmono t (Nat.lt_succ_of_lt ht))
      (fun t ht => hstep t (Nat.lt_succ_of_lt ht))
    have hlast := inv_pow_step_bound r hr (x n) (x (n + 1)) α
      (hpos n (Nat.le_succ n)) (hmono n (Nat.lt_succ_self n)) (hstep n (Nat.lt_succ_self n))
    rw [Nat.cast_succ]
    linarith

end
end RecurringXorSaddle

#print axioms RecurringXorSaddle.xor_exact_pay
#print axioms RecurringXorSaddle.parity_correlation_step
#print axioms RecurringXorSaddle.idle_correlation_step
#print axioms RecurringXorSaddle.saddle_at_half
#print axioms RecurringXorSaddle.local_max_above_half
#print axioms RecurringXorSaddle.corner_saddle_above_half
#print axioms RecurringXorSaddle.write_act_split_half
#print axioms RecurringXorSaddle.write_act_basin_above_half
#print axioms RecurringXorSaddle.power_law_escape_time_discrete
