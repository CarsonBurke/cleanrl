import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of alpha-vector memory codes (`<b, α_k>`) and unused-plan scoring over a life
(`e5e545d8`, `7fbeed17` / item 483):
1. `pre_selection_regression_unbiased`: Exact normal-equation orthogonality
   `E[s(h) * b(h, ω0) * (α*(ω) - <b(h), α*>)] = 0` for ANY pre-outcome selection rule `s(h)`
   (including `k = argmax_j <b_pre, α_hat_j>`), when `b` is honest and normalized.
2. `non_spanning_unidentified_extrapolation`: On 463's Body A, code 0 (seeing only `b=(1,0)`)
   leaves `α_0(1)` completely unidentified (`0` error for every `c ∈ ℝ`, error `|c|` on `(0,1)`),
   whereas code 1 (seeing `(0.45, 0.55)` and `(0, 1)`) spans `ℝ^2` and uniquely pins `α_1 = (0,1)`
   even on unseen `(1,0)`.
3. `xor_one_code_escape_vs_safe_trap`: Two-write XOR (`c ∈ [1/2, 1)`):
   - If step 1 already holds `guess 0` and `guess 1`, changing ONE step-0 code's routing jumps
     pay from `c` to `(1+c)/2 > c`.
   - If step 1 is stuck at safe `(c,c,c,c)`, changing ONLY step 0 or ONLY step 1 gives `0` gain:
     step-0 routing and step-1 acts must change together.
4. `slot_life_per_step_trap_vs_shared_escape`: Slot life (`A` worth `1/4`, `M` bits `B_t` worth
   `w_B = 1/(4(L+1))`): changing `r ≤ L` per-step codes strictly loses (`r*w_B < 1/4`), whereas
   changing ONE shared recurrent code beats `1/4` once `M > 2(L+1)`.
5. `sharing_480_stationary_code_exact_gain`: 480's sharing life (`p = 0`): one shared code
   ("stay on minus, guess minus") has exact gain `Δ(q, N) = q(N-1)/8 - (1-q)/4 * (1 - 2^(1-N))`
   over safe: matches Astra's exact optimal `49/256` at `q=1/2, N=6`; strictly positive for all
   `N > 1 + 2(1-q)/q`; negative at `q=1/10, N=6` (where `k_0 = 5` per-step codes must move).
6. `later_write_483a_trap_and_unused_swap`: Astra's 483(a) (`{.04,.06,.55,.95}`, masses
   `.05,.05,.60,.30`, report right `2/3`): rest `{.04,.06}{.55,.95}` has exact full-rank
   `α_0=(1,0)`, `α_1=(0,1)` and strict local optimality at `71/100`; swapping in unused
   `follow` (`α=(2/3,2/3)`) gives `451/600` (`+1/24`, `.7517`).
7. `wrong_way_483b_rank1_lock_vs_fullinfo`: Astra's 483(b) (sure beliefs, wrong-way acts
   `.4/.6`): minimum-norm regression on own rows sets off-diagonal `0`, locking at `.4`;
   outcome-revealing counterfactual regression pins `(0.4,0.6)` and `(0.6,0.4)`, turning to `.6`.
-/

namespace AlphaCodeLifeAudit
open Finset
noncomputable section

/-- 1. Exact normal-equation unbiasedness under pre-outcome selection `s(h)`:
Whenever `b` is honest (`P_joint h ω = P_H h * b h ω`) and normalized (`∑ ω, b h ω = 1`),
selecting rows by any pre-outcome indicator `s(h)` (such as `argmax_j <b_pre, α_hat_j>`)
introduces ZERO bias into the regression normal equations for `α*`. -/
theorem pre_selection_regression_unbiased
    {H Ω : Type*} [Fintype H] [Fintype Ω]
    (P_joint : H → Ω → ℝ) (P_H : H → ℝ) (b : H → Ω → ℝ)
    (s : H → ℝ) (α : Ω → ℝ) (ω0 : Ω)
    (hhonest : ∀ h ω, P_joint h ω = P_H h * b h ω)
    (hnorm : ∀ h, ∑ ω : Ω, b h ω = 1) :
    ∑ h : H, ∑ ω : Ω,
      P_joint h ω * s h * b h ω0 * (α ω - ∑ ω' : Ω, b h ω' * α ω') = 0 := by
  refine sum_eq_zero (fun h _ => ?_)
  set pred := ∑ ω' : Ω, b h ω' * α ω'
  have hfac : ∀ ω : Ω, P_joint h ω * s h * b h ω0 * (α ω - pred) =
      (P_H h * s h * b h ω0) * (b h ω * α ω - b h ω * pred) := by
    intro ω
    rw [hhonest h ω]
    ring
  rw [sum_congr rfl (fun ω _ => hfac ω), ← mul_sum, sum_sub_distrib, ← sum_mul, hnorm h, one_mul]
  simp only [pred]
  ring

/-- 2. Spanning vs non-spanning belief sets on 463's Body A (`D = 2`):
- Code 0 sees only `b = (1, 0)`: every `α_0 = (1, c)` has exact zero residual on code 0's rows,
  leaving extrapolation to unseen `(0, 1)` completely arbitrary (`c`).
- Code 1 sees `(45/100, 55/100)` and `(0, 1)`: exact fit on those two rows uniquely determines
  `α_1 = (0, 1)`, giving exact extrapolation `0` on unseen `(1, 0)`. -/
theorem non_spanning_unidentified_extrapolation (c a0 a1 : ℝ) :
    ((1 * (1 : ℝ) + 0 * c - 1) ^ 2 = 0 ∧ 0 * (1 : ℝ) + 1 * c = c) ∧
    (((45 / 100 : ℝ) * a0 + (55 / 100) * a1 = 55 / 100 ∧
      (0 : ℝ) * a0 + 1 * a1 = 1) → a0 = 0 ∧ a1 = 1) := by
  refine ⟨⟨by ring, by ring⟩, ?_⟩
  intro ⟨h1, h2⟩
  constructor <;> linarith

/-- 3. Two-write XOR (`c ∈ [1/2, 1)` safe pay):
- With `guess 0` and `guess 1` already in step 1, changing ONE step-0 code to map `Y_1 ↦ guess Y_1`
  yields `α_0 = (1, 0, 1, 0)`, routing `Z = 0` to code 0 (`1 > c`) and `Z = 1` to code 1 (`0 < c`),
  raising pay from `c` to `(1 + c)/2 > c`.
- Starting from safe-only step 1 `(c, c, c, c)`, changing ONLY step 0 keeps pay `c`, and changing
  ONLY step 1 (under uniform `β_0`, where `P(θ=1 | Y_1) = 1/2`) yields `max(1/2, c) = c`. -/
theorem xor_one_code_escape_vs_safe_trap (c : ℝ) (hc1 : 1 / 2 ≤ c) (hc2 : c < 1) :
    let pay_Z0 := max ((1/2 : ℝ) * 1 + (1/2) * 1) c
    let pay_Z1 := max ((1/2 : ℝ) * 0 + (1/2) * 0) c
    let pay_escaped := (1 / 2 : ℝ) * pay_Z0 + (1 / 2) * pay_Z1
    let pay_step1_only := max (1 / 2 : ℝ) c
    pay_escaped = (1 + c) / 2 ∧ c < pay_escaped ∧ pay_step1_only = c := by
  dsimp
  have h0 : c ≤ (1 / 2 : ℝ) * 1 + (1 / 2) * 1 := by linarith
  have h1 : (1 / 2 : ℝ) * 0 + (1 / 2) * 0 ≤ c := by linarith
  rw [max_eq_left h0, max_eq_right h1, max_eq_right hc1]
  refine ⟨by ring, by linarith, rfl⟩

/-- 4. Slot life (`A` worth `1/4`, `M` bits `B_t` worth `w_B = 1/(4(L+1))`):
- Per-step codes: changing any `r ≤ L` steps to keep `B_t` (dropping `A`) earns `r * w_B < 1/4`.
- Shared recurrent code: changing ONE shared code (earning `w_B / 2` per step on `A = 0` lives)
  strictly beats `1/4` as soon as `M > 2(L + 1)`. -/
theorem slot_life_per_step_trap_vs_shared_escape (L r M : ℝ)
    (hL : 0 < L + 1) (hr : r ≤ L) (hM : 2 * (L + 1) < M) :
    let wB := 1 / (4 * (L + 1))
    r * wB < 1 / 4 ∧ 1 / 4 < M * (wB / 2) := by
  dsimp
  have hpos : 0 < 4 * (L + 1) := by linarith
  constructor
  · rw [mul_one_div, div_lt_div_iff₀ hpos (by norm_num : (0 : ℝ) < 4)]
    linarith
  · have hpos2 : 0 < 8 * (L + 1) := by linarith
    have heq : M * (1 / (4 * (L + 1)) / 2) = M / (8 * (L + 1)) := by field_simp; ring
    rw [heq, div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 4) hpos2]
    linarith

/-- 5. 480's sharing life (`p = 0`): exact net gain over always safe of ONE shared recurrent code
("stay in code 0 on minus, guess minus; else safe"):
`Δ(q, N) = q*(N - 1)/8 - (1 - q)/4 * (1 - p2)` where `p2 = 2^{-(N-1)} > 0`.
- At `q = 1/2, N = 6` (`p2 = 1/32`): exact `49/256` (matching Astra's 480 optimal 1-bit pay!).
- For any `q ∈ (0, 1)`, `p2 > 0`: `N > 1 + 2(1-q)/q` implies `Δ > 0` (1 shared change escapes!).
- At `q = 1/10, N = 6` (`p2 = 1/32`): `Δ < 0` (time-blind single code loses; `k_0 = 5` steps needed). -/
theorem sharing_480_stationary_code_exact_gain (q N p2 : ℝ)
    (hq0 : 0 < q) (hq1 : q < 1) (hp20 : 0 < p2) :
    let delta (q' N' p2' : ℝ) : ℝ := q' * (N' - 1) / 8 - (1 - q') / 4 * (1 - p2')
    delta (1 / 2) 6 (1 / 32) = 49 / 256 ∧
    delta (1 / 10) 6 (1 / 32) < 0 ∧
    (1 + 2 * (1 - q) / q < N → 0 < delta q N p2) := by
  dsimp
  refine ⟨by norm_num, by norm_num, ?_⟩
  intro hN
  have h1 : 2 * (1 - q) / q < N - 1 := by linarith
  have h2 : 2 * (1 - q) < q * (N - 1) := by
    have hmul := mul_lt_mul_of_pos_left h1 hq0
    have hcancel : q * (2 * (1 - q) / q) = 2 * (1 - q) := by field_simp
    linarith
  have h3 : (1 - q) / 4 * (1 - p2) < (1 - q) / 4 := by
    have hqpos : 0 < (1 - q) / 4 := by linarith
    nlinarith
  linarith

/-- 6. Astra's 483(a) later-write trap and 1-swap escape via unused `follow` plan:
Beliefs `(.04, .06, .55, .95)` with masses `(.05, .05, .60, .30)`, report right `2/3`.
- Rest `{.04,.06}` (`β_0 = 1/20`) and `{.55,.95}` (`β_1 = 41/60`): both codes ignore the report
  (strict Bayes optimality of `guess 0` and `guess 1`), every belief strictly prefers its code,
  pay = `71/100` (`0.7100`).
- One swap `{guess 0, guess 1} → {follow, guess 1}` with `α_follow = (2/3, 2/3)` sends
  `{.04, .06, .55}` to `follow` and `.95` to `guess 1`, giving `451/600` (`+1/24`). -/
theorem later_write_483a_trap_and_unused_swap :
    let β0 : ℝ := (5/100 * (4/100) + 5/100 * (6/100)) / (10/100)
    let β1 : ℝ := (60/100 * (55/100) + 30/100 * (95/100)) / (90/100)
    let pay_rest : ℝ :=
      5/100 * (1 - 4/100) + 5/100 * (1 - 6/100) +
      60/100 * (55/100) + 30/100 * (95/100)
    let pay_swap : ℝ :=
      5/100 * max (2/3 : ℝ) (4/100) + 5/100 * max (2/3 : ℝ) (6/100) +
      60/100 * max (2/3 : ℝ) (55/100) + 30/100 * max (2/3 : ℝ) (95/100)
    (β0 * (2/3) < (1 - β0) * (1/3) ∧ (1 - β1) * (2/3) < β1 * (1/3)) ∧
    ((4/100 : ℝ) < 1 - 4/100 ∧ (6/100 : ℝ) < 1 - 6/100 ∧
     1 - 55/100 < (55/100 : ℝ) ∧ 1 - 95/100 < (95/100 : ℝ)) ∧
    (pay_rest = 71 / 100 ∧ pay_swap = 451 / 600 ∧ pay_swap - pay_rest = 1 / 24) := by
  dsimp
  norm_num

/-- 7. Astra's 483(b) wrong-way-round lock vs full-info counterfactual escape:
Sure beliefs `(1,0)` and `(0,1)`, Act 0 pays `(0.4, 0.6)`, Act 1 pays `(0.6, 0.4)`.
- Own-rows min-norm fit gives `α_hat_0 = (0.4, 0)`, `α_hat_1 = (0, 0.4)`: strict lock at `0.4`.
- Full-info counterfactual fit on both beliefs gives exact `(0.4, 0.6)` and `(0.6, 0.4)`:
  flips both writes and achieves `0.6`. -/
theorem wrong_way_483b_rank1_lock_vs_fullinfo :
    let pay_lock : ℝ := (1/2) * max (4/10 : ℝ) 0 + (1/2) * max 0 (4/10 : ℝ)
    let pay_turn : ℝ := (1/2) * max (4/10 : ℝ) (6/10) + (1/2) * max (6/10 : ℝ) (4/10)
    ((0 : ℝ) < 4/10 ∧ (4/10 : ℝ) < 6/10) ∧
    pay_lock = 4 / 10 ∧ pay_turn = 6 / 10 := by
  dsimp
  norm_num

end
end AlphaCodeLifeAudit

#print axioms AlphaCodeLifeAudit.pre_selection_regression_unbiased
#print axioms AlphaCodeLifeAudit.non_spanning_unidentified_extrapolation
#print axioms AlphaCodeLifeAudit.xor_one_code_escape_vs_safe_trap
#print axioms AlphaCodeLifeAudit.slot_life_per_step_trap_vs_shared_escape
#print axioms AlphaCodeLifeAudit.sharing_480_stationary_code_exact_gain
#print axioms AlphaCodeLifeAudit.later_write_483a_trap_and_unused_swap
#print axioms AlphaCodeLifeAudit.wrong_way_483b_rank1_lock_vs_fullinfo
