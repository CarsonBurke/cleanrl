import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Audit of growing + refit + re-choose (487 + 488) with worths learnt from lived rows via 466
(`6cc2edc9`):
1. `rechoose_error_bound_and_tightness`: Per-write loss threshold (`g* ≥ g_hat - 2e`), whole-life
   loss bound (`≥ -2 e M_chg` over new-life changed mass `M_chg ≤ T`), and exact tightness
   (`-T(2e - η)` for arbitrary `0 < η < 2e`).
2. `off_support_old_zero_error_unbounded_new_loss`: Exact zero error on old-life writes `q_old`
   does not bound new-life loss: shifting to an unvisited belief loses an arbitrary cliff `L > 0`.
3. `mean_body_worth_466_switches_wrongly`: 466's worth-of-mean-body nonlinearity bias on a
   1-state self-loop (`P ∈ {0, 4/5}`, `r = 1` vs sure `2`): mean-body worth `5/3 < 2` switches
   away, while true posterior-expected worth is `3 > 2` (loses `1` in expectation).
4. `new_traffic_covariance_flips_expected_gain`: Even with exact posterior mean `E[D] = +1/2 > 0`,
   negative covariance with new-life traffic `q_new(θ) = θ` gives `E[q_new * D] = -1/2 < 0`.
5. `cantelli_margin_scale_vs_multiplier`: Distribution-free Cantelli bound
   `P(X ≤ 0) ≤ σ^2 / (σ^2 + μ^2) = 1 / (1 + (μ/σ)^2)`: the belief fixes the scale `σ`,
   while the dimensionless multiplier `z = μ/σ` comes from risk tolerance `δ`, not the belief.
6. `reversible_vs_irreversible_bayes_margin`: Risk-neutral reversible Bayes switches even at a
   strictly negative mean gap `-δ_0 < 0` (`(σ - 3 δ_0)/2 > 0` for `δ_0 < σ/3`), whereas
   irreversible switching with cost `c_sw` requires `μ > c_sw / H`.
-/

namespace GrowRechooseNoiseAudit
open Finset
noncomputable section

/-- 1. Per-write and whole-life error bounds for greedy re-choice (488) with tightness:
(a) Per-write: `|ε_new| ≤ e`, `|ε_old| ≤ e` gives `g* ≥ g_hat - 2e` (so `g_hat ≥ 2e → g* ≥ 0`).
(b) Whole-life: over changed writes `S` with new-life masses `q u ≥ 0`, `∑_{u ∈ S} q u g* u ≥ -2 e ∑ q u`.
(c) Tightness: on `T` writes with `g* = -(2e - η)`, `ε_new = +e`, `ε_old = -e`, every write has
    `g_hat = η > 0` yet total pay change is `-T * (2e - η) < 0`. -/
theorem rechoose_error_bound_and_tightness
    {U : Type*} (S : Finset U) (q g_hat g_star ε_new ε_old : U → ℝ)
    (e η T : ℝ) (hη : η < 2 * e) (hT : 1 ≤ T)
    (hq : ∀ u ∈ S, 0 ≤ q u)
    (hrel : ∀ u ∈ S, g_star u = g_hat u - (ε_new u - ε_old u))
    (hgh : ∀ u ∈ S, 0 ≤ g_hat u)
    (hεn : ∀ u ∈ S, |ε_new u| ≤ e)
    (hεo : ∀ u ∈ S, |ε_old u| ≤ e) :
    (∀ u ∈ S, g_hat u - 2 * e ≤ g_star u) ∧
    (-(2 * e * ∑ u ∈ S, q u) ≤ ∑ u ∈ S, q u * g_star u) ∧
    ((-(2 * e - η) + (e - (-e)) = η) ∧ T * (-(2 * e - η)) < 0) := by
  have hpt : ∀ u ∈ S, g_hat u - 2 * e ≤ g_star u := by
    intro u hu
    have h1 := (abs_le.mp (hεn u hu)).2
    have h2 := (abs_le.mp (hεo u hu)).1
    have hr := hrel u hu
    linarith
  refine ⟨hpt, ?_, by ring, by nlinarith⟩
  have hterm : ∀ u ∈ S, q u * (-(2 * e)) ≤ q u * g_star u := by
    intro u hu
    have h1 := hpt u hu
    have h2 := hgh u hu
    have h3 : -(2 * e) ≤ g_star u := by linarith
    exact mul_le_mul_of_nonneg_left h3 (hq u hu)
  calc -(2 * e * ∑ u ∈ S, q u)
      = ∑ u ∈ S, q u * (-(2 * e)) := by
          rw [← sum_mul]
          ring
    _ ≤ ∑ u ∈ S, q u * g_star u := sum_le_sum hterm

/-- 2. Off-support extrapolation cliff:
On 2 step-1 states `(S_0, S_un)`, old-life masses `(1, 0)` give exact ZERO old-life weighted error
while `S_un` has extrapolation error `L > 0`. Switching to `new` (masses `(0, 1)`) loses `L`. -/
theorem off_support_old_zero_error_unbounded_new_loss (L : ℝ) (hL : 0 < L) :
    let old_err_weighted := (1 : ℝ) * 0 + (0 : ℝ) * L
    let new_loss := (0 : ℝ) * 0 + (1 : ℝ) * L
    old_err_weighted = 0 ∧ new_loss = L ∧ 0 < new_loss := by
  dsimp
  exact ⟨by ring, by ring, by linarith⟩

/-- 3. 466 mean-body nonlinearity bias (`(I - E[P])⁻¹ r ≠ E[(I - P)⁻¹ r]`):
1-state self-loop with stay probability `P ∈ {0, 4/5}` (equally likely, mean `2/5`) and `r = 1`,
compared against sure continuation `2`:
- 466 mean-body worth is `1 / (1 - 2/5) = 5/3 < 2`, so greedy re-choice switches away to `2`.
- True posterior-expected worth is `(1/2)*(1 + 5) = 3 > 2`: switching LOSES `1` in expectation! -/
theorem mean_body_worth_466_switches_wrongly :
    let w_mean_body : ℝ := 1 / (1 - (2 / 5 : ℝ))
    let w_post_mean : ℝ := (1 / 2) * (1 / (1 - 0)) + (1 / 2) * (1 / (1 - (4 / 5 : ℝ)))
    let alt : ℝ := 2
    w_mean_body = 5 / 3 ∧ w_mean_body < alt ∧ w_post_mean = 3 ∧ alt - w_post_mean = -1 := by
  dsimp
  norm_num

/-- 4. New-life traffic covariance flips posterior-expected gain even with exact `E[D] > 0`:
Two equally likely worlds `θ ∈ {0, 1}`; new-life mass at `X` is `q(θ) = θ`; true gain at `X` is
`D(0) = +2`, `D(1) = -1`. Then `E[D] = +1/2 > 0`, yet `E[q * D] = -1/2 < 0`
(covariance `Cov(q, D) = -3/4` overwhelms `E[q] * E[D] = +1/4`). -/
theorem new_traffic_covariance_flips_expected_gain :
    let Eq : ℝ := (1 / 2) * 0 + (1 / 2) * 1
    let ED : ℝ := (1 / 2) * 2 + (1 / 2) * (-1)
    let EqD : ℝ := (1 / 2) * (0 * 2) + (1 / 2) * (1 * (-1))
    ED = 1 / 2 ∧ EqD = -(1 / 2) ∧ EqD - Eq * ED = -(3 / 4) := by
  dsimp
  norm_num

/-- 5. Distribution-free Cantelli bound:
For any finite probability law `p(ω) ≥ 0` (`∑ p = 1`) on `X(ω)` with mean `μ > 0` and variance
`σ^2 = ∑ p(ω) (X(ω) - μ)^2`, the loss probability satisfies `P(X ≤ 0) ≤ σ^2 / (σ^2 + μ^2)`.
Thus the belief gives the scale `σ`, while the multiplier `z = μ / σ` is set by risk tolerance. -/
theorem cantelli_margin_scale_vs_multiplier
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (p X : Ω → ℝ) (μ σ2 : ℝ)
    (hp : ∀ ω, 0 ≤ p ω) (hsum : ∑ ω : Ω, p ω = 1)
    (hμ : 0 < μ) (hmean : ∑ ω : Ω, p ω * X ω = μ)
    (hvar : ∑ ω : Ω, p ω * (X ω - μ) ^ 2 = σ2) :
    let P_loss := ∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω
    P_loss * (σ2 + μ ^ 2) ≤ σ2 := by
  dsimp
  have hσ2 : 0 ≤ σ2 := by
    rw [← hvar]
    exact sum_nonneg (fun ω _ => mul_nonneg (hp ω) (sq_nonneg _))
  set t : ℝ := σ2 / μ
  have ht : 0 ≤ t := div_nonneg hσ2 (le_of_lt hμ)
  -- For every ω with X ω ≤ 0, (μ + t)^2 ≤ (μ - X ω + t)^2
  have hle : ∀ ω ∈ univ.filter (fun ω => X ω ≤ 0),
      p ω * (μ + t) ^ 2 ≤ p ω * (μ - X ω + t) ^ 2 := by
    intro ω hω
    have hx : X ω ≤ 0 := (mem_filter.mp hω).2
    have h1 : 0 ≤ μ + t := by linarith
    have h2 : μ + t ≤ μ - X ω + t := by linarith
    have hsq : (μ + t) ^ 2 ≤ (μ - X ω + t) ^ 2 := by nlinarith
    exact mul_le_mul_of_nonneg_left hsq (hp ω)
  have hstep1 : (∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω) * (μ + t) ^ 2 ≤
      ∑ ω : Ω, p ω * (μ - X ω + t) ^ 2 := by
    calc (∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω) * (μ + t) ^ 2
        = ∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω * (μ + t) ^ 2 := sum_mul _ _ _
      _ ≤ ∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω * (μ - X ω + t) ^ 2 := sum_le_sum hle
      _ ≤ ∑ ω : Ω, p ω * (μ - X ω + t) ^ 2 :=
            sum_le_univ_sum_of_nonneg (fun ω => mul_nonneg (hp ω) (sq_nonneg _))
  have hexp : ∑ ω : Ω, p ω * (μ - X ω + t) ^ 2 = σ2 + t ^ 2 := by
    have hrew : ∀ ω : Ω, p ω * (μ - X ω + t) ^ 2 =
        p ω * (X ω - μ) ^ 2 - 2 * t * (p ω * X ω) + (2 * t * μ + t ^ 2) * p ω := by
      intro ω; ring
    rw [sum_congr rfl (fun ω _ => hrew ω), sum_add_distrib, sum_sub_distrib,
        ← mul_sum, ← mul_sum, hvar, hmean, hsum]
    ring
  rw [hexp] at hstep1
  -- Substitute t = σ2 / μ and clear μ^2 > 0
  have hμne : μ ≠ 0 := ne_of_gt hμ
  have hμ2pos : 0 < μ ^ 2 := by positivity
  have hmul : (∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω) * (σ2 + μ ^ 2) ^ 2 ≤
      σ2 * (σ2 + μ ^ 2) := by
    have h1 : (μ + t) ^ 2 = (σ2 + μ ^ 2) ^ 2 / μ ^ 2 := by
      simp only [t]; field_simp; ring
    have h2 : σ2 + t ^ 2 = σ2 * (σ2 + μ ^ 2) / μ ^ 2 := by
      simp only [t]; field_simp; ring
    rw [h1, h2] at hstep1
    have h3 := mul_le_mul_of_nonneg_right hstep1 (le_of_lt hμ2pos)
    have hL : (∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω) * ((σ2 + μ ^ 2) ^ 2 / μ ^ 2) * μ ^ 2 =
        (∑ ω ∈ univ.filter (fun ω => X ω ≤ 0), p ω) * (σ2 + μ ^ 2) ^ 2 := by
      field_simp
    have hR : σ2 * (σ2 + μ ^ 2) / μ ^ 2 * μ ^ 2 = σ2 * (σ2 + μ ^ 2) := by
      field_simp
    linarith
  have hpos : 0 < σ2 + μ ^ 2 := by linarith
  nlinarith

/-- 6. Reversible learning switches even at a strictly negative mean gap `-δ0 < 0`:
Symmetric 2-point belief `v_new = v_old - δ0 ± σ` (`0 < δ0 < σ/3`).
Trying `new` on step 1 and reverting if low earns `(σ - 3*δ0)/2 > 0` over staying on `old`,
showing risk-neutral reversible Bayes wants a NEGATIVE margin, not a positive safety margin! -/
theorem reversible_vs_irreversible_bayes_margin (v_old δ0 σ : ℝ)
    (hδ : 0 < δ0) (hσ : 3 * δ0 < σ) :
    let mean_gap := (v_old - δ0) - v_old
    let val_stay := 2 * v_old
    let val_try :=
      (v_old - δ0) + (1 / 2 : ℝ) * max (v_old - δ0 + σ) v_old +
                     (1 / 2 : ℝ) * max (v_old - δ0 - σ) v_old
    mean_gap < 0 ∧ val_try - val_stay = (σ - 3 * δ0) / 2 ∧ val_stay < val_try := by
  dsimp
  have h1 : v_old ≤ v_old - δ0 + σ := by linarith
  have h2 : v_old - δ0 - σ ≤ v_old := by linarith
  rw [max_eq_left h1, max_eq_right h2]
  refine ⟨by linarith, by ring, by linarith⟩

end
end GrowRechooseNoiseAudit

#print axioms GrowRechooseNoiseAudit.rechoose_error_bound_and_tightness
#print axioms GrowRechooseNoiseAudit.off_support_old_zero_error_unbounded_new_loss
#print axioms GrowRechooseNoiseAudit.mean_body_worth_466_switches_wrongly
#print axioms GrowRechooseNoiseAudit.new_traffic_covariance_flips_expected_gain
#print axioms GrowRechooseNoiseAudit.cantelli_margin_scale_vs_multiplier
#print axioms GrowRechooseNoiseAudit.reversible_vs_irreversible_bayes_margin
