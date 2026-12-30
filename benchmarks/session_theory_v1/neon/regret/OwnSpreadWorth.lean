import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of "worth reads its own fixed-continuation spread" `Cov(w^π)` / `K_x(a, a')`:
1. One-switch cancellation identity: whenever two acts at `x` share the same next place `x'`
   under a fixed continuation `π`, `V^π(x')` cancels identically in `Q^π(x, a1) - Q^π(x, a2) = r1 - r2`.
   - Repairs correlated acts (`r2 = r1 - δ` => gap `δ`, 0 variance).
   - Breaks 3-place chain (`r1 = -δ, r2 = 0` => gap `-δ`, 0 variance, blind to `x2`).
   - Breaks Hub vs Dead-end (`r1 = θ, r2 = 0` => gap `θ`, 1-step variance for EVERY fixed `π`).
   - Breaks XOR (`r1 = r2 = 0` at write 0 => gap `0`, 0 variance).
2. Repairs coupled acts (`f = (1, 1)` gives exact variance `v1 + v2`).
3. Repairs 1-step committing fork (`n^2*(v1 + v2)`), breaks 2-step ahead fork (`0` variance
   when `π(x_L) = safe`, creating a self-confirming bad rest with ZERO misspecification).
4. Breaks Slot Life (known body => `Cov(w) = 0`).
-/

namespace OwnSpreadWorth
noncomputable section

/-- 1. Fundamental one-switch cancellation identity:
Under ANY fixed continuation `π`, if two acts at `x` share the same future return `V_next`,
their Q-value gap equals their 1-step pay difference `r1 - r2` identically. -/
theorem one_switch_cancellation (r1 r2 V_next : ℝ) :
    (r1 + V_next) - (r2 + V_next) = r1 - r2 := by
  ring

/-- 1a–1d. Direct consequences on Correlated acts, 3-place chain, Hub vs Dead-end, and XOR:
- Correlated acts (`r2 = r1 - δ`): gap is constant `δ` (0 variance) -> REPAIRED.
- 3-place probe (`r1 = -δ, r2 = 0`, arbitrary downstream `M*θ`): gap is `-δ` (0 variance) -> BROKEN.
- Hub (`r1 = θ, r2 = 0`, fixed `π` either always-risky `(n-1)*θ` or always-safe `0`):
  gap is `1*θ` in BOTH cases (identical to dead end, blind to `n`) -> BROKEN.
- XOR write 0 (`r1 = r2 = 0`): gap is `0` -> BROKEN. -/
theorem cancellation_four_bodies (r1 δ θ M : ℝ) (n : ℕ) :
    -- (a) Correlated acts
    ((r1 + M * θ) - ((r1 - δ) + M * θ) = δ) ∧
    -- (b) 3-place probe (blind to M*θ at x_2)
    ((-δ + M * θ) - (0 + M * θ) = -δ) ∧
    -- (c) Hub under π = always-risky vs π = always-safe (both give 1*θ, same as dead end)
    ((θ + ((n : ℝ) - 1) * θ) - (0 + ((n : ℝ) - 1) * θ) = θ) ∧
    ((θ + 0) - (0 + 0 : ℝ) = θ) ∧
    -- (d) XOR write 0
    ((0 + M * θ) - (0 + M * θ) = 0) := by
  refine ⟨by ring, by ring, by ring, by ring, by ring⟩

/-- 2. Coupled act (`f = (1, 1)` on independent `θ_1, θ_2` with variances `v1, v2`):
Joint quadratic form `f' diag(v1, v2) f` equals `v1 + v2` exactly (no additive split error). -/
theorem coupled_act_exact_variance (v1 v2 : ℝ) :
    1 * v1 * 1 + 1 * v2 * 1 = v1 + v2 := by
  ring

/-- 3. 1-step committing fork vs 2-step ahead fork:
- 1-step committing fork (`Q_1 = n*θ_1`, `Q_2 = n*θ_2`, independent variances `v1, v2`):
  gap variance is `n^2 * (v1 + v2)` (scales with `n^2`, REPAIRED when branch `P` is known).
- 2-step ahead fork (`x_0 -> x_L` with fixed `π(x_L) = safe (0)`, vs `x_0 -> x_R` paying `c > 0`):
  gap is `-c` with variance `0` (BROKEN even when optimal value at `x_L` is `n*g_plus > c`),
  creating a self-confirming zero-spread rest with ZERO misspecification in `w^π` whenever
  the learnt correction satisfies `corr(-c, 0) ≤ 0`. -/
theorem fork_one_step_vs_two_step (n v1 v2 c g_plus : ℝ)
    (corr : ℝ → ℝ → ℝ)
    (hc : 0 < c) (hopt : c < n * g_plus) (hcorr0 : corr (-c) 0 ≤ 0) :
    let var_gap_1step := n * v1 * n + n * v2 * n
    let gap_2step := (0 : ℝ) - c
    let var_gap_2step : ℝ := 0
    let score_L_minus_R := gap_2step + corr gap_2step var_gap_2step
    var_gap_1step = n ^ 2 * (v1 + v2) ∧
    gap_2step = -c ∧
    score_L_minus_R < 0 ∧
    0 < n * g_plus - c := by
  dsimp
  refine ⟨by ring, by ring, by rw [zero_sub]; linarith, by linarith⟩

/-- 4. Slot Life break: body law is known (`Cov(w) = 0`), so every act/write gap has
zero epistemic spread despite optimal 1-bit memory beating holding `A` by
`K / (4*(L+1)) - 1/4 > 0`. -/
theorem slot_life_zero_spread (L K : ℕ) (hK : L + 1 < K) :
    let cov_w : ℝ := 0
    let gap_var := 1 * cov_w * 1
    let opt_1bit := (K : ℝ) / (4 * ((L : ℝ) + 1))
    let hold_A : ℝ := 1 / 4
    gap_var = 0 ∧ hold_A < opt_1bit := by
  dsimp
  have hLpos : (0 : ℝ) < (L : ℝ) + 1 := by positivity
  have hLK : (L : ℝ) + 1 < (K : ℝ) := by exact_mod_cast hK
  refine ⟨by ring, ?_⟩
  rw [div_lt_div_iff₀ (by norm_num) (by positivity)]
  linarith

end
end OwnSpreadWorth

#print axioms OwnSpreadWorth.one_switch_cancellation
#print axioms OwnSpreadWorth.cancellation_four_bodies
#print axioms OwnSpreadWorth.coupled_act_exact_variance
#print axioms OwnSpreadWorth.fork_one_step_vs_two_step
#print axioms OwnSpreadWorth.slot_life_zero_spread
