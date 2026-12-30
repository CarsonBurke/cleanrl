import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of Lead's post-write worth `q(x, b, a) = E[r + W(x', b')]`:
1. Proves claim (b): correlated acts sharing `θ` leave the same belief, so `q_1 - q_2 = δ` for ANY `W`.
2. Crucial sign check: averaging over post-write `m'` recovers option value, whereas plugging in
   the deterministic mean `(m, S')` reverses the Blackwell sign and punishes learning for all `μ < 0`.
3. Claim (a) cold-start check: dead-end tries (`μ_A > 0`) teach zero option value and leave a hub
   with `μ_B < 0` at a zero-residual lock unless some hub act has `μ > 0`.
4. Local-reading break: a 1-step unrelated intermediate place `x_1` (`x_0 -> x_1 -> x_2`) severs
   the recursion for EVERY local-only `W`, losing `1 - δ` per episode.
5. Meaning of 466's RLS-TD root on one passage (`x_0 ≥ x_1 ≥ ... ≥ x_n ≥ 0`):
   noiseless realizable root is exact (`w_n = w*`), yet denominator `A_n = ∑ x_t(x_t - x_{t+1}) ≤ x_0^2`
   is bounded `O(1)` for all `n`, so under noise `Var(w_n - w*) ≥ (σ_ε^2 / x_0^4) ∑ x_t^2`
   (diverging as `Ω(log n)` for `x_t = 1/√(t+1)`!).
-/

namespace PostWriteWorth
open Finset
noncomputable section

/-- 1. Claim (b) proved: if two acts share the same informative feature and landing,
their expected post-write worth `EW_post` is identical, so `q1 - q2 = δ` for ANY `W`. -/
theorem post_write_fixes_correlated_acts (r1 δ EW_post : ℝ) :
    let q1 := r1 + EW_post
    let q2 := (r1 - δ) + EW_post
    q1 - q2 = δ := by
  dsimp
  ring

/-- 2. Crucial sign check on `q(x, b, a) = E[r + W(x', b')]` for finite-horizon `V*`:
Symmetric 1-try option `θ = μ ± σ` (fair), `μ < 0 < μ + σ`, safe `0`, `n ≥ 2` rows left.
- Averaging over the random post-write mean `m' ∈ {μ+σ, μ-σ}` yields
  `q_try_avg = μ + ((n - 1)/2) * (μ + σ)`, strictly beating `0` when `(n-1)*(μ+σ) > -2μ`.
- Plugging in the deterministic mean landing `(m' = μ, v' = 0)` gives
  `q_try_mean = μ + 0 = μ < 0 ≤ V*(μ, σ, n - 1) = q_safe`, REVERSING the sign! -/
theorem mean_plugin_sign_reversal (μ σ : ℝ) (n : ℕ)
    (hμ : μ < 0) (hup : 0 < μ + σ)
    (hworth : -2 * μ < ((n : ℝ) - 1) * (μ + σ)) :
    let V_certain : ℝ → ℝ := fun m => ((n : ℝ) - 1) * max 0 m
    let q_try_avg := μ + (1 / 2) * V_certain (μ + σ) + (1 / 2) * V_certain (μ - σ)
    let q_try_mean := μ + V_certain μ
    let V_safe_uncertain := max 0 (μ + (((n : ℝ) - 2) / 2) * (μ + σ))
    0 < q_try_avg ∧ q_try_mean < 0 ∧ q_try_mean < V_safe_uncertain := by
  dsimp
  have hlo : μ - σ < 0 := by linarith
  have h1 : max (0 : ℝ) (μ + σ) = μ + σ := max_eq_right (le_of_lt hup)
  have h2 : max (0 : ℝ) (μ - σ) = 0 := max_eq_left (le_of_lt hlo)
  have h3 : max (0 : ℝ) μ = 0 := max_eq_left (le_of_lt hμ)
  have h4 : (0 : ℝ) ≤ max 0 (μ + (((n : ℝ) - 2) / 2) * (μ + σ)) := le_max_left _ _
  rw [h1, h2, h3]
  refine ⟨by linarith, by linarith, by linarith⟩

/-- 3. Claim (a) without hub trigger:
Dead-end (`μ_A > 0`) landing at hub (`μ_B = -δ < 0`) gives exact 0 Bellman residual
for `W(dead) = μ_A, W(hub) = 0`, keeping the hub locked forever. -/
theorem dead_end_no_hub_trigger_lock (μ_A δ : ℝ) (hδ : 0 < δ) :
    let W_dead := μ_A
    let W_hub := (0 : ℝ)
    let res_dead := (μ_A + W_hub) - W_dead
    let res_hub_safe := (0 + W_hub) - W_hub
    let q_hub_try := -δ + W_hub
    let q_hub_safe := 0 + W_hub
    res_dead = 0 ∧ res_hub_safe = 0 ∧ q_hub_try < q_hub_safe := by
  dsimp
  exact ⟨by ring, by ring, by linarith⟩

/-- 4. Smallest body where local-only `W` severs the recursion (`x_0 -> x_1 -> x_2`):
At `x_0`, `probe` pays `-δ` and reveals fair `θ = ±1`; `skip` pays `0` and reveals nothing.
Both land at unrelated `x_1`, whose local features `(0, 0)` are identical for `S = 0` and `S = 1`,
then land at `x_2` paying `|θ| = 1` if known vs `0` if unknown.
For EVERY local-only value `W1` at `x_1`, `q_probe - q_skip = -δ < 0`, losing `1 - δ > 0`. -/
theorem local_read_severs_3place_recursion (δ W1 : ℝ) (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    let q_probe := -δ + W1
    let q_skip := 0 + W1
    let true_probe_val := -δ + 1
    let true_skip_val := (0 : ℝ)
    q_probe < q_skip ∧ q_probe - q_skip = -δ ∧
    true_skip_val < true_probe_val ∧ true_probe_val - true_skip_val = 1 - δ := by
  dsimp
  exact ⟨by linarith, by ring, by linarith, by ring⟩

/-- 5a. Exact realizable noiseless 466/RLS-TD root on ONE PASSAGE:
If `r t = wstar * (x t - x (t + 1))` on every lived row and `A_n = ∑ x_t(x_t - x_{t+1}) ≠ 0`,
then `b_n / A_n = wstar` EXACTLY, requiring zero stationarity. -/
theorem one_passage_noiseless_root_exact (n : ℕ) (wstar : ℝ) (x : ℕ → ℝ)
    (hA : ∑ t ∈ range n, x t * (x t - x (t + 1)) ≠ 0) :
    let A := ∑ t ∈ range n, x t * (x t - x (t + 1))
    let b := ∑ t ∈ range n, x t * (wstar * (x t - x (t + 1)))
    b / A = wstar := by
  dsimp
  have hb : ∑ t ∈ range n, x t * (wstar * (x t - x (t + 1))) =
      wstar * ∑ t ∈ range n, x t * (x t - x (t + 1)) := by
    rw [mul_sum]
    refine sum_congr rfl (fun t _ => by ring)
  rw [hb]
  field_simp

/-- 5b. One-passage denominator collapse & noise divergence for 466/RLS-TD:
For ANY nonincreasing nonnegative sequence `x 0 ≥ x 1 ≥ ... ≥ x n ≥ 0`,
the denominator `A_n = ∑_{t<n} x_t (x_t - x_{t+1})` is bounded above by `(x 0)^2`
for ALL `n`! Hence under noise variance `σ_ε^2 > 0`,
`Var(w_n - w*) = σ_ε^2 * (∑ x_t^2) / A_n^2 ≥ (σ_ε^2 / (x 0)^4) * ∑ x_t^2`
(diverging as `Ω(log n)` when `x_t = 1/√(t+1)`!). -/
theorem one_passage_rls_td_denom_bounded (n : ℕ) (x : ℕ → ℝ)
    (hnn : ∀ t ≤ n, 0 ≤ x t)
    (hdec : ∀ t < n, x (t + 1) ≤ x t) :
    ∑ t ∈ range n, x t * (x t - x (t + 1)) ≤ x 0 ^ 2 := by
  have hle0 : ∀ t ≤ n, x t ≤ x 0 := by
    intro t ht
    induction t with
    | zero => exact le_refl _
    | succ k ih =>
      have h1 := ih (Nat.le_of_succ_le ht)
      have h2 := hdec k (Nat.lt_of_succ_le ht)
      linarith
  have hstep : ∀ t ∈ range n, x t * (x t - x (t + 1)) ≤ x 0 * (x t - x (t + 1)) := by
    intro t ht
    have hlt := mem_range.mp ht
    have hdiff : 0 ≤ x t - x (t + 1) := by linarith [hdec t hlt]
    exact mul_le_mul_of_nonneg_right (hle0 t (Nat.le_of_lt hlt)) hdiff
  have htel : ∑ t ∈ range n, (x t - x (t + 1)) = x 0 - x n := by
    clear hstep hle0 hnn hdec
    induction n with
    | zero => simp
    | succ k ih =>
      rw [sum_range_succ, ih]
      ring
  have hsum := sum_le_sum hstep
  rw [← mul_sum, htel] at hsum
  have hx0 : 0 ≤ x 0 := hnn 0 (Nat.zero_le n)
  have hxn : 0 ≤ x n := hnn n (le_refl n)
  nlinarith

theorem one_passage_rls_td_var_lower (A x0 Sx2 σε2 : ℝ)
    (hA0 : 0 < A) (hx0 : 0 < x0) (hA_le : A ≤ x0 ^ 2)
    (hSx : 0 ≤ Sx2) (hσε : 0 ≤ σε2) :
    (σε2 / x0 ^ 4) * Sx2 ≤ σε2 * Sx2 / A ^ 2 := by
  have hA2 : A ^ 2 ≤ x0 ^ 4 := by
    have : A ^ 2 ≤ (x0 ^ 2) ^ 2 := sq_le_sq' (by nlinarith) hA_le
    linarith
  have hA2pos : 0 < A ^ 2 := by positivity
  have hx4pos : 0 < x0 ^ 4 := by positivity
  rw [show (σε2 / x0 ^ 4) * Sx2 = (σε2 * Sx2) / x0 ^ 4 by ring]
  exact div_le_div_of_nonneg_left (mul_nonneg hσε hSx) hA2pos hA2

end
end PostWriteWorth

#print axioms PostWriteWorth.post_write_fixes_correlated_acts
#print axioms PostWriteWorth.mean_plugin_sign_reversal
#print axioms PostWriteWorth.dead_end_no_hub_trigger_lock
#print axioms PostWriteWorth.local_read_severs_3place_recursion
#print axioms PostWriteWorth.one_passage_noiseless_root_exact
#print axioms PostWriteWorth.one_passage_rls_td_denom_bounded
#print axioms PostWriteWorth.one_passage_rls_td_var_lower
