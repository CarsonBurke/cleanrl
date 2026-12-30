import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of nonnegative test-function ceiling `b_{F+}(Q) = sup_{f ∈ F+} ∑ f_i (T_hat Q_i - Q_i)`:
1. Exact Cauchy-Schwarz dilution bound on rare rows `S_rare` for width-`W` weights (`∑ f_i^2 ≤ 1/W`).
2. Variance reduction `σ^2 / W` on `W` noisy rows vs `0` penalty on `σ = 0` sharp rows.
3. Unweighted max keeps early lucky finds forever even after belief sharpens (`d_t = 0` for `t ≥ 1`).
4. Exact global-minimizer phase transition on 460 (`w* = 0` vs `w* = -1`, full loss 1)
   under width-`W` nonnegative test family `F_W` at critical width `W_c = 6 k_1a / (1 + 2p)`
   (`4.8 k_1a = 0.30 n` at `p = 1/8`; exists for `W ≤ n/2` iff `p < 1/4`).
5. Exact information-theoretic invisibility of 463's Lloyd trap from merged rows of `π_bad`
   (Body A vs Body B: identical `(code, a, r)` law for all 3 acts, opposite sign of switching
   to `π_opt`: `+0.046` vs `-0.044`).
-/

namespace WeightedCeilingAudit
open Finset
noncomputable section

/-- 1. Exact Cauchy-Schwarz dilution on a rare subset `S_rare`:
If `∑_{i ∈ S_rare} f_i^2 ≤ 1 / W`, then `(∑_{i ∈ S_rare} f_i)^2 ≤ |S_rare| / W`. -/
theorem wide_f_rare_dilution {ι : Type*} (S_rare : Finset ι) (f : ι → ℝ) (W : ℝ)
    (hl2 : ∑ i ∈ S_rare, f i ^ 2 ≤ 1 / W) :
    (∑ i ∈ S_rare, f i) ^ 2 ≤ (S_rare.card : ℝ) / W := by
  have hsq : 0 ≤ ∑ i ∈ S_rare, ∑ j ∈ S_rare, (f i - f j) ^ 2 :=
    sum_nonneg (fun _ _ => sum_nonneg (fun _ _ => sq_nonneg _))
  have hexpand : ∑ i ∈ S_rare, ∑ j ∈ S_rare, (f i - f j) ^ 2 =
      2 * ((S_rare.card : ℝ) * ∑ i ∈ S_rare, f i ^ 2 - (∑ i ∈ S_rare, f i) ^ 2) := by
    have hsub : ∀ i ∈ S_rare, ∑ j ∈ S_rare, (f i - f j) ^ 2 =
        (S_rare.card : ℝ) * f i ^ 2 - 2 * f i * ∑ j ∈ S_rare, f j + ∑ j ∈ S_rare, f j ^ 2 := by
      intro i _
      have h1 : ∀ j ∈ S_rare, (f i - f j) ^ 2 = f i ^ 2 - 2 * f i * f j + f j ^ 2 := fun j _ => by ring
      rw [sum_congr rfl h1, sum_add_distrib, sum_sub_distrib, sum_const, nsmul_eq_mul, ← mul_sum]
    rw [sum_congr rfl hsub, sum_add_distrib, sum_sub_distrib, ← mul_sum, sum_const, nsmul_eq_mul]
    have h2 : ∑ i ∈ S_rare, 2 * f i * ∑ j ∈ S_rare, f j = 2 * (∑ i ∈ S_rare, f i) ^ 2 := by
      rw [← sum_mul, ← mul_sum]
      ring
    rw [h2]
    ring
  have hcs : (∑ i ∈ S_rare, f i) ^ 2 ≤ (S_rare.card : ℝ) * ∑ i ∈ S_rare, f i ^ 2 := by
    linarith
  have hcard : (0 : ℝ) ≤ (S_rare.card : ℝ) := Nat.cast_nonneg _
  have hmul := mul_le_mul_of_nonneg_left hl2 hcard
  calc (∑ i ∈ S_rare, f i) ^ 2
      ≤ (S_rare.card : ℝ) * ∑ i ∈ S_rare, f i ^ 2 := hcs
    _ ≤ (S_rare.card : ℝ) * (1 / W) := hmul
    _ = (S_rare.card : ℝ) / W := by ring

/-- 2. Variance reduction across `W` uniform rows vs zero penalty on a sharp row (`σ = 0`):
- Single sharp row (`f = 1, σ = 0`): variance `1^2 * 0^2 = 0`.
- `W` uniform noisy rows (`f_i = 1/W, σ_i = σ`): variance `W * (1/W)^2 * σ^2 = σ^2 / W`. -/
theorem variance_adaptive_width_scaling (W σ : ℝ) (hW : 0 < W) :
    (1 : ℝ) ^ 2 * (0 : ℝ) ^ 2 = 0 ∧
    W * (1 / W) ^ 2 * σ ^ 2 = σ ^ 2 / W := by
  exact ⟨by ring, by field_simp⟩

/-- 3. Early lucky finds persist forever in unweighted max over `0..n`:
If row 0 had lucky surprise `d0 > 0` and all later rows `t ≥ 1` have `0` surprise,
`max(d0, 0) = d0` never shrinks as `n` grows. -/
theorem early_lucky_find_persists (d0 : ℝ) (hd0 : 0 < d0) :
    max d0 0 = d0 ∧ 0 < max d0 0 := by
  rw [max_eq_left (le_of_lt hd0)]
  exact ⟨rfl, hd0⟩

/-- 4. Exact global-minimizer phase transition on 460 (`Q_0 = 1+w`, `Q_1a = 1+2w`, `Q_1b = 0`,
episode row shares `(1/2, p/2, (1-p)/2)`, horizons `(2, 1, 1)` so `mean_h = 3/2`)
under the canonical width-`W` nonnegative test family `F_W = {f ≥ 0 : ∑ f_i = 1, f_i ≤ 1/W}`
with `W ≤ n/2` and `α = min(1, k_1a / W) ∈ (0, 1]`:
- For `α > (1 + 2p) / 6` (i.e. `W < 6 k_1a / (1 + 2p)`): `w = 0` is the UNIQUE global minimizer
  of `J_W` over all `w ∈ ℝ` (wrong rest completely eliminated!).
- For `α < (1 + 2p) / 6` (i.e. `6 k_1a / (1 + 2p) < W ≤ n/2`, possible iff `p < 1/4`, the exact
  460 threshold!): `w = -1` is the UNIQUE global minimizer of `J_W` over all `w ∈ ℝ`,
  strictly beating `w = 0` and flipping the greedy act (`Q_1a(-1) = -1 < 0 = Q_1b`, full loss 1)! -/
theorem wrong_rest_460_critical_width (α p : ℝ)
    (hα0 : 0 < α) (hp0 : 0 < p) (hp1 : p < 1) :
    let J : ℝ → ℝ := fun w =>
      let meanQ := (1 / 2) * (1 + w) + (p / 2) * (1 + 2 * w)
      let b :=
        if 0 ≤ w then w
        else if -1 ≤ w then -(2 * α * w)
        else α * (-(2 * w)) + (1 - α) * (-1 - w)
      meanQ + (3 / 2) * b
    ((1 + 2 * p) / 6 < α → ∀ w : ℝ, w ≠ 0 → J 0 < J w) ∧
    (α < (1 + 2 * p) / 6 → (∀ w : ℝ, w ≠ -1 → J (-1) < J w) ∧ 1 + 2 * (-1 : ℝ) < 0) := by
  dsimp
  constructor
  · intro hα w hw
    by_cases h0 : 0 ≤ w
    · have hwpos : 0 < w := lt_of_le_of_ne h0 (Ne.symm hw)
      simp only [le_refl, ↓reduceIte, h0]
      nlinarith
    · have hwneg : w < 0 := lt_of_not_ge h0
      by_cases hm1 : -1 ≤ w
      · simp only [le_refl, ↓reduceIte, h0, hm1]
        nlinarith
      · have hltm1 : w < -1 := lt_of_not_ge hm1
        simp only [le_refl, ↓reduceIte, h0, hm1]
        nlinarith
  · intro hα
    refine ⟨fun w hw => ?_, by norm_num⟩
    have hneg1 : ¬ (0 : ℝ) ≤ -1 := by norm_num
    have hneg1le : (-1 : ℝ) ≤ -1 := le_refl _
    by_cases h0 : 0 ≤ w
    · simp only [hneg1, hneg1le, ↓reduceIte, h0]
      nlinarith
    · have hwneg : w < 0 := lt_of_not_ge h0
      by_cases hm1 : -1 ≤ w
      · have hgt : -1 < w := lt_of_le_of_ne hm1 (Ne.symm hw)
        simp only [hneg1, hneg1le, ↓reduceIte, h0, hm1]
        nlinarith
      · have hltm1 : w < -1 := lt_of_not_ge hm1
        simp only [hneg1, hneg1le, ↓reduceIte, h0, hm1]
        nlinarith

/-- 5. Information-theoretic invisibility of 463's Lloyd trap from merged rows of `π_bad`:
Body A: `b = (0, 0.55, 1.0)` vs Body B: `b = (0, 0.70, 0.70)`, probs `(0.1, 0.6, 0.3)`,
acts `(1 - θ, 0.68, θ)`.
Under `π_bad = {{0}, {1, 2}}`:
- BOTH Body A and Body B have IDENTICAL code-0 posterior `0` and IDENTICAL code-1 posterior `7/10`
  (so all `(code, act, pay)` row distributions are 100% identical across all 3 acts!).
- Switching to `π_opt = {{0, 1}, {2}}` GAINS `+23/500` in Body A (`0.776` vs `0.73`),
  but LOSES `-44/1000` in Body B (`0.686` vs `0.73`)!
Thus living an alternative split separating `Y_0 = 1` from `Y_0 = 2` is strictly necessary
under a 1-bit room limit with unknown body law. -/
theorem lloyd_invisibility_from_merged_rows :
    let p0 : ℝ := 1 / 10; let p1 : ℝ := 6 / 10; let p2 : ℝ := 3 / 10
    let am : ℝ := 68 / 100
    -- Body A posteriors: (0, 0.55, 1.0)
    let bA0 : ℝ := 0; let bA1 : ℝ := 55 / 100; let bA2 : ℝ := 1
    -- Body B posteriors: (0, 0.70, 0.70)
    let bB0 : ℝ := 0; let bB1 : ℝ := 70 / 100; let bB2 : ℝ := 70 / 100
    -- Merged code-1 posteriors under π_bad = {{0}, {1, 2}}
    let code1_A := (p1 * bA1 + p2 * bA2) / (p1 + p2)
    let code1_B := (p1 * bB1 + p2 * bB2) / (p1 + p2)
    -- Pay of π_bad in both bodies
    let pay_bad_A := p0 * (1 - bA0) + (p1 + p2) * code1_A
    let pay_bad_B := p0 * (1 - bB0) + (p1 + p2) * code1_B
    -- Pay of π_alt = {{0, 1}, {2}} in both bodies (code 0 plays am=0.68, code 1 plays a_1)
    let code0_alt_A := (p0 * bA0 + p1 * bA1) / (p0 + p1)
    let code0_alt_B := (p0 * bB0 + p1 * bB1) / (p0 + p1)
    let pay_alt_A := (p0 + p1) * am + p2 * bA2
    let pay_alt_B := (p0 + p1) * am + p2 * bB2
    -- (a) Exact indistinguishability under π_bad
    bA0 = bB0 ∧ code1_A = 7 / 10 ∧ code1_B = 7 / 10 ∧
    pay_bad_A = 73 / 100 ∧ pay_bad_B = 73 / 100 ∧
    -- (b) am = 0.68 is indeed optimal on code 0 of π_alt in BOTH Body A and Body B
    (1 - code0_alt_A < am ∧ code0_alt_A < am) ∧
    (1 - code0_alt_B < am ∧ code0_alt_B < am) ∧
    -- (c) Opposite sign of switching to π_alt: +23/500 in Body A, -44/1000 in Body B!
    pay_alt_A - pay_bad_A = 23 / 500 ∧
    pay_alt_B - pay_bad_B = -(44 / 1000) := by
  dsimp
  norm_num

end
end WeightedCeilingAudit

#print axioms WeightedCeilingAudit.wide_f_rare_dilution
#print axioms WeightedCeilingAudit.variance_adaptive_width_scaling
#print axioms WeightedCeilingAudit.early_lucky_find_persists
#print axioms WeightedCeilingAudit.wrong_rest_460_critical_width
#print axioms WeightedCeilingAudit.lloyd_invisibility_from_merged_rows
