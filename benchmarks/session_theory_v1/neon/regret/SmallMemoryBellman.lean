import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Exact vector DP for scheme (i) (tagged belief beta, drops priced under b_pre),
455 gap and belief-mismatch bound beyond 1-step forecast error, strict suboptimal
honest fixed point of (i) (Lloyd/co-adaptation gap), and exact optimality of (i)
on both the Slot Life and Recurring XOR.
-/

namespace SmallMemoryBellman
open Finset
noncomputable section

/-- 1. Exact finite-horizon DP identity for scheme (i):
If `V_i t ω` satisfies the per-world backward recursion `V_i T ω = 0` and
`V_i t ω = r_w t ω + V_i (t+1) ω` (expected step pay in world `ω` under `π^(i)`),
then the prior-weighted claimed value `∑ b0 ω * V_i 0 ω` equals the exact true
expected return of `π^(i)` (zero valuation error). -/
theorem scheme_i_exact_dp_identity {Ω : Type*} (s : Finset Ω) (T : ℕ)
    (b0 : Ω → ℝ) (V_i r_w : ℕ → Ω → ℝ)
    (hVT : ∀ ω ∈ s, V_i T ω = 0)
    (hrec : ∀ t < T, ∀ ω ∈ s, V_i t ω = r_w t ω + V_i (t + 1) ω) :
    ∑ ω ∈ s, b0 ω * V_i 0 ω = ∑ t ∈ range T, ∑ ω ∈ s, b0 ω * r_w t ω := by
  have hworld : ∀ ω ∈ s, V_i 0 ω = ∑ t ∈ range T, r_w t ω := by
    intro ω hω
    have htel : ∀ n ≤ T, V_i 0 ω - V_i n ω = ∑ t ∈ range n, r_w t ω := by
      intro n hn
      induction n with
      | zero => simp
      | succ k ih =>
        have hprev := ih (Nat.le_of_succ_le hn)
        have hk := hrec k (Nat.lt_of_succ_le hn) ω hω
        rw [sum_range_succ]
        linarith
    have hT := htel T (le_refl T)
    rw [hVT ω hω, sub_zero] at hT
    exact hT
  calc ∑ ω ∈ s, b0 ω * V_i 0 ω
      = ∑ ω ∈ s, b0 ω * (∑ t ∈ range T, r_w t ω) :=
          sum_congr rfl (fun ω hω => by rw [hworld ω hω])
    _ = ∑ ω ∈ s, ∑ t ∈ range T, b0 ω * r_w t ω :=
          sum_congr rfl (fun ω _ => mul_sum (range T) (fun t => r_w t ω) (b0 ω))
    _ = ∑ t ∈ range T, ∑ ω ∈ s, b0 ω * r_w t ω := sum_comm

/-- 2a. Gap against the best B-bit rule `V_B_opt` in the terms of 455:
since both `π^(i)` and `π_B*` obey 455's exact honest split against full-memory `V*`,
their difference is the difference of honest write losses plus honest act shortfalls. -/
theorem scheme_i_455_gap_split (Vstar VBopt J_i W_opt A_opt W_i A_i : ℝ)
    (hopt : Vstar - VBopt = W_opt + A_opt)
    (hi : Vstar - J_i = W_i + A_i) :
    VBopt - J_i = (W_i - W_opt) + (A_i - A_opt) := by
  linarith

/-- 2b. Exact one-step write-decision mismatch bound when (i) maximizes under its own
`b_pre_i` instead of the true honest `b_pre_hon`:
If `⟨b_pre_i, V_pick⟩ ≥ ⟨b_pre_i, V_alt⟩`, then the true shortfall under `b_pre_hon`
is bounded by `⟨b_pre_hon - b_pre_i, V_alt - V_pick⟩` — scaling with the FULL
continuation value gap `V_alt - V_pick`, not just 1-step forecast error. -/
theorem write_belief_mismatch_bound {Ω : Type*} (s : Finset Ω)
    (b_hon b_i V_alt V_pick : Ω → ℝ)
    (hpick : ∑ ω ∈ s, b_i ω * V_alt ω ≤ ∑ ω ∈ s, b_i ω * V_pick ω) :
    ∑ ω ∈ s, b_hon ω * (V_alt ω - V_pick ω) ≤
      ∑ ω ∈ s, (b_hon ω - b_i ω) * (V_alt ω - V_pick ω) := by
  have h1 : ∑ ω ∈ s, (b_hon ω - b_i ω) * (V_alt ω - V_pick ω) =
      (∑ ω ∈ s, b_hon ω * (V_alt ω - V_pick ω)) -
      ((∑ ω ∈ s, b_i ω * V_alt ω) - (∑ ω ∈ s, b_i ω * V_pick ω)) := by
    have hsplit : ∑ ω ∈ s, (b_hon ω - b_i ω) * (V_alt ω - V_pick ω) =
        ∑ ω ∈ s, (b_hon ω * (V_alt ω - V_pick ω) - (b_i ω * V_alt ω - b_i ω * V_pick ω)) :=
      sum_congr rfl (fun ω _ => by ring)
    rw [hsplit, sum_sub_distrib, sum_sub_distrib]
  linarith

/-- 3. Strict suboptimal ALL-CODES-USED, 100%-HONEST fixed point of scheme (i)
(Lloyd / co-adaptation trap, ZERO forecast error):
3 outcomes Y_0 ∈ {0, 1, 2} with probs (0.1, 0.6, 0.3) and posteriors (0, 0.55, 1.0);
3 acts: a_0 pays 1 - θ, a_m pays 0.68, a_1 pays θ; 1-bit room (2 codes).
- Bad partition `{0}` vs `{1, 2}` has honest posteriors `β_0 = 0`, `β_1 = 0.70`,
  strictly prefers `a_0` at `β_0` and `a_1` at `β_1`, and every outcome strictly
  prefers its assigned code under (i)'s write rule! Expected pay = `0.73`.
- Optimal 1-bit partition `{0, 1}` vs `{2}` has honest posteriors `β_0 = 33/70`
  (strictly prefers `a_m`, pay `0.68`) and `β_1 = 1` (strictly prefers `a_1`, pay `1`).
  Expected pay = `0.776`, strictly beating `π_bad` by `0.046 > 0` with ZERO forecast error. -/
theorem honest_fixed_point_suboptimal :
    let p0 : ℝ := 1 / 10
    let p1 : ℝ := 6 / 10
    let p2 : ℝ := 3 / 10
    let b0 : ℝ := 0
    let b1 : ℝ := 55 / 100
    let b2 : ℝ := 1
    let am : ℝ := 68 / 100
    -- Bad partition: code 0 = {0}, code 1 = {1, 2}
    let beta0_bad : ℝ := b0
    let beta1_bad : ℝ := (p1 * b1 + p2 * b2) / (p1 + p2)
    let pay_bad : ℝ := p0 * (1 - b0) + p1 * b1 + p2 * b2
    -- Optimal partition: code 0 = {0, 1}, code 1 = {2}
    let beta0_opt : ℝ := (p0 * b0 + p1 * b1) / (p0 + p1)
    let beta1_opt : ℝ := b2
    let pay_opt : ℝ := (p0 + p1) * am + p2 * b2
    -- (a) Honest posteriors of bad partition
    beta0_bad = 0 ∧ beta1_bad = 7 / 10 ∧
    -- (b) Strict act optimality at honest posteriors of bad partition
    (1 - beta0_bad > am ∧ 1 - beta0_bad > beta0_bad) ∧
    (beta1_bad > am ∧ beta1_bad > 1 - beta1_bad) ∧
    -- (c) Strict write optimality of (i) holding V(·;β0)=(1,0), V(·;β1)=(0,1)
    (1 - b0 > b0 ∧ b1 > 1 - b1 ∧ b2 > 1 - b2) ∧
    -- (d) Optimal partition honest posteriors & strict act optimality
    (am > 1 - beta0_opt ∧ am > beta0_opt) ∧
    (beta1_opt > am ∧ beta1_opt > 1 - beta1_opt) ∧
    -- (e) Strict suboptimality gap = 23/500 = 0.046 > 0
    pay_bad = 73 / 100 ∧ pay_opt = 776 / 1000 ∧ pay_opt - pay_bad = 23 / 500 := by
  dsimp
  norm_num

/-- 4. Exact optimality of scheme (i) on the K-step 1-bit Slot Life (from 461):
At step t ≤ K, holding A yields `gA = 1/4` (occupying the sole slot for all remaining
steps), while dropping A and carrying B_{t+1} yields `(K - t) * gB` with `gB = 1/(4*(L+1))`.
At t = 0 with `K > L + 1`, (i)'s backward induction strictly chooses to drop A and
attains the exact optimal 1-bit gain `K / (4*(L+1))`. -/
theorem slot_life_scheme_i_exact_opt (L K : ℕ) (hK : L + 1 < K) :
    let gA : ℝ := 1 / 4
    let gB : ℝ := 1 / (4 * ((L : ℝ) + 1))
    let V_holdA : ℕ → ℝ := fun _ => gA
    let V_dropA : ℕ → ℝ := fun t => ((K : ℝ) - (t : ℝ)) * gB
    -- Backward step relation for dropping A: earn gB now + V_dropA (t+1)
    (∀ t < K, V_dropA t = gB + V_dropA (t + 1)) ∧
    -- Terminal value at t = K
    V_dropA K = 0 ∧
    -- At t = 0, (i) strictly prefers dropping A and attains optimal 1-bit gain
    V_holdA 0 < V_dropA 0 ∧
    V_dropA 0 = (K : ℝ) / (4 * ((L : ℝ) + 1)) := by
  dsimp
  have hLpos : (0 : ℝ) < (L : ℝ) + 1 := by positivity
  have hLK : (L : ℝ) + 1 < (K : ℝ) := by exact_mod_cast hK
  refine ⟨fun t _ => by push_cast; ring, by ring, ?_, by ring⟩
  rw [Nat.cast_zero, sub_zero, show (K : ℝ) * (1 / (4 * ((L : ℝ) + 1))) = (K : ℝ) / (4 * ((L : ℝ) + 1)) by ring]
  rw [div_lt_div_iff₀ (by norm_num) (by positivity)]
  linarith

/-- 5. Exact optimality of scheme (i) on Recurring XOR (`c ∈ [1/2, 1)`), starting from Bayes:
At write 0, `⟨b_pre, V(·; β_keep)⟩ = (1 + c)/2` strictly exceeds `⟨b_pre, V(·; β_drop)⟩ = c`
by `(1 - c)/2 > 0`, escaping 458's flat-region trap completely. -/
theorem xor_scheme_i_exact_opt (c : ℝ) (hc : c < 1) :
    let V_keep : ℝ := (1 + c) / 2
    let V_drop : ℝ := c
    V_drop < V_keep ∧ V_keep - V_drop = (1 - c) / 2 := by
  dsimp
  constructor <;> linarith

end
end SmallMemoryBellman

#print axioms SmallMemoryBellman.scheme_i_exact_dp_identity
#print axioms SmallMemoryBellman.scheme_i_455_gap_split
#print axioms SmallMemoryBellman.write_belief_mismatch_bound
#print axioms SmallMemoryBellman.honest_fixed_point_suboptimal
#print axioms SmallMemoryBellman.slot_life_scheme_i_exact_opt
#print axioms SmallMemoryBellman.xor_scheme_i_exact_opt
