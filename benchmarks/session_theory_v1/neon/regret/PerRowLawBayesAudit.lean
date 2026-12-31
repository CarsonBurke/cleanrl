import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Audit of per-row Bayesian law learning on unknown linear-Gaussian streams, one stream,
no replay (§55, response to Lead `9fc5dc8d`):
1. `observed_mniw_sufficient_stat_exact`: When the state `x` is directly observed, the exact
   Bayesian log-likelihood quadratic form `λ0 (a - m0)^2 + ∑ (x_{s+1} - a x_s)^2` collapses
   with zero approximation to `λT (a - bT / λT)^2 + (cT - bT^2 / λT)` using only three
   running sufficient statistics `(λT, bT, cT)` (no rate, no window, no replay).
2. `hidden_state_em_inflation_without_variance`: In the emission M-step (`y = c x + e`,
   `m = E[x | y_{1:t}]`, `E[m^2] = s_m > 0`, `Var(x | y_{1:t}) = V > 0`), the tower property
   gives `E[y m] = E[y x] = c (s_m + V)`. Dropping `V` from the denominator (`s_m`) strictly
   INFLATES the slope (`c (s_m + V) / s_m > c`), while including `V` (`s_m + V`) recovers `c`.
3. `one_lag_em_zero_emission_saddle`: In 1-lag online EM with unknown emission `c`, `c_hat = 0`
   gives Kalman gain `K = 0`, filtered mean `m = 0`, and zero imputed cross-moment `y * m = 0`,
   creating an exact saddle fixed point `c_new = 0` regardless of true `c* ≠ 0`.
4. `unweighted_em_slow_rate_witness`: Under unweighted running sums (`γ_k = 1/k`, no rate)
   and missing-information fraction `λ = 3/4 > 1/2` (`1 - λ = 1/4`), the per-step squared
   contraction `(1 - 1/(4k))^2` strictly exceeds `(k - 1)/k` for all `k ≥ 2` (slower than `1/n`).
5. `noisy_ar1_infinite_lag_weights`: For scalar noisy AR(1) with `0 < a < 1` and Kalman gain
   `0 < K < 1`, every lag `k : ℕ` carries strictly positive innovations weight
   `a * K * ((1 - K) * a)^k > 0`, so no finite lag window captures the exact filter.
-/

open Finset

namespace PerRowLawBayesAudit

/-- 1. Observed state: exact conjugate Bayes posterior depends only on running `(λT, bT, cT)`. -/
theorem observed_mniw_sufficient_stat_exact
    (T : ℕ) (x : ℕ → ℝ) (lam0 m0 a : ℝ) (hlam0 : 0 < lam0) :
    let lamT := lam0 + ∑ s ∈ range T, (x s) ^ 2
    let bT := lam0 * m0 + ∑ s ∈ range T, x (s + 1) * x s
    let cT := lam0 * m0 ^ 2 + ∑ s ∈ range T, (x (s + 1)) ^ 2
    lam0 * (a - m0) ^ 2 + ∑ s ∈ range T, (x (s + 1) - a * x s) ^ 2 =
      lamT * (a - bT / lamT) ^ 2 + (cT - bT ^ 2 / lamT) := by
  dsimp only
  have hsum_nonneg : 0 ≤ ∑ s ∈ range T, (x s) ^ 2 :=
    sum_nonneg fun s _ => sq_nonneg (x s)
  have hlamT_pos : 0 < lam0 + ∑ s ∈ range T, (x s) ^ 2 := by linarith
  have hlamT_ne : lam0 + ∑ s ∈ range T, (x s) ^ 2 ≠ 0 := ne_of_gt hlamT_pos
  have hexp :
      ∑ s ∈ range T, (x (s + 1) - a * x s) ^ 2 =
        (∑ s ∈ range T, (x (s + 1)) ^ 2)
        - 2 * a * (∑ s ∈ range T, x (s + 1) * x s)
        + a ^ 2 * (∑ s ∈ range T, (x s) ^ 2) := by
    have h1 : ∀ s ∈ range T,
        (x (s + 1) - a * x s) ^ 2 =
          (x (s + 1)) ^ 2 - 2 * a * (x (s + 1) * x s) + a ^ 2 * (x s) ^ 2 := by
      intro s _; ring
    rw [sum_congr rfl h1, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum]
  rw [hexp]
  field_simp [hlamT_ne]
  ring

/-- 2. Hidden state emission M-step: `E[y m] = c (s_m + V)`, so dropping `V` strictly inflates `c`. -/
theorem hidden_state_em_inflation_without_variance
    (c s_m V : ℝ) (hc : 0 < c) (hsm : 0 < s_m) (hV : 0 < V) :
    let c_plug := (c * (s_m + V)) / s_m
    let c_em := (c * (s_m + V)) / (s_m + V)
    c < c_plug ∧ c_em = c := by
  dsimp only
  have hden : 0 < s_m + V := by linarith
  refine ⟨?_, ?_⟩
  · rw [lt_div_iff₀ hsm]
    nlinarith
  · field_simp [ne_of_gt hden]

/-- 3. 1-lag online EM: `c_hat = 0` is an exact saddle fixed point for any true `c* ≠ 0`. -/
theorem one_lag_em_zero_emission_saddle
    (V R y S_xx : ℝ) (hR : 0 < R) (hS : 0 < S_xx) :
    let c_hat : ℝ := 0
    let K := V * c_hat / (c_hat ^ 2 * V + R)
    let m := K * y
    let c_new := (y * m) / S_xx
    K = 0 ∧ m = 0 ∧ c_new = 0 := by
  dsimp only
  have hRne : R ≠ 0 := ne_of_gt hR
  have hSne : S_xx ≠ 0 := ne_of_gt hS
  refine ⟨?_, ?_, ?_⟩ <;> field_simp [hRne, hSne] <;> ring

/-- 4. Unweighted 1-lag EM (`γ_k = 1/k`) with missing-info `λ = 3/4 > 1/2` beats `1/n` decay
    (strictly slower contraction per step at every `k ≥ 2`). -/
theorem unweighted_em_slow_rate_witness (k : ℝ) (hk : 2 ≤ k) :
    (1 - 1 / (4 * k)) ^ 2 > (k - 1) / k := by
  have hk_pos : 0 < k := by linarith
  have h4k_pos : 0 < 4 * k := by linarith
  have h1 : (1 - 1 / (4 * k)) ^ 2 - (k - 1) / k = (8 * k + 1) / (16 * k ^ 2) := by
    field_simp [ne_of_gt hk_pos]
    ring
  have hpos : 0 < (8 * k + 1) / (16 * k ^ 2) := by positivity
  linarith

/-- 5. Noisy AR(1) innovations filter has strictly nonzero weight at EVERY finite lag `k`. -/
theorem noisy_ar1_infinite_lag_weights
    (a K : ℝ) (ha0 : 0 < a) (hK0 : 0 < K) (hK1 : K < 1) (k : ℕ) :
    0 < a * K * ((1 - K) * a) ^ k := by
  have h1K : 0 < 1 - K := by linarith
  have hbase : 0 < (1 - K) * a := mul_pos h1K ha0
  have hpow : 0 < ((1 - K) * a) ^ k := pow_pos hbase k
  exact mul_pos (mul_pos ha0 hK0) hpow

end PerRowLawBayesAudit
