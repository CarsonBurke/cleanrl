import Mathlib.Tactic

/-!
# A second moment bound for a write's effect on the remaining life

Interleave command and outcome observations. On a command substep let
`u` be the increment of the command score, on other substeps zero.
`M` is conditional mean total pay rescaled to [0,1]. At a command,
`R * ΔM` is the corresponding advantage when total pay has range R.
The score times advantage reading divided by R is the bracket below.

The only probabilistic input needed is that the next change of M has
mean zero against functions of the present M and the bracket already
accumulated. The proof works for any nonnegative finite path weights.
It uses no moment assumptions on future scores beyond the square sum.
A fitted critic's predictions need not be changes of this martingale.
-/

namespace ScoreBracket
noncomputable section
open Finset

def weight (m : ℝ) : ℝ := 1 + 8 / 3 * m * (1 - m)

private lemma weight_ge_one {y : ℝ} (hy : y ∈ Set.Icc (0:ℝ) 1) :
    1 ≤ weight y := by
  have := mul_nonneg hy.1 (sub_nonneg.mpr hy.2)
  unfold weight
  linarith

private lemma cubic {s : ℝ} (hs : 0 ≤ s) :
    weight s * (s + 3 / 8) ≤ 27 / 16 := by
  rw [← sub_nonneg]
  convert show 0 ≤ 8 / 3 * (s - 3 / 4) ^ 2 * (s + 7 / 8) by positivity using 1
  unfold weight
  ring

private lemma coefficient {m y : ℝ} (hm : m ∈ Set.Icc (0:ℝ) 1)
    (hy : y ∈ Set.Icc (0:ℝ) 1) :
    weight y * ((y - m)^2 + 3 / 8 * weight y) ≤ 27 / 16 := by
  have hp : 0 ≤ weight y := le_trans zero_le_one (weight_ge_one hy)
  rcases le_total m y with h | h
  · refine le_trans (mul_le_mul_of_nonneg_left ?_ hp) (cubic hy.1)
    have sq : (y - m)^2 ≤ y^2 := by gcongr; linarith [hm.1]
    unfold weight
    linarith
  · have matchWeight : weight (1 - y) = weight y := by unfold weight; ring
    have b := cubic (sub_nonneg.mpr hy.2)
    rw [matchWeight] at b
    refine le_trans (mul_le_mul_of_nonneg_left ?_ hp) b
    have sq : (m - y)^2 ≤ (1 - y)^2 := by gcongr; linarith [hm.2]
    unfold weight
    linarith

/-- One pathwise step. The linear term in the change of the forecast
has a coefficient known before this step. -/
theorem one_step {m y : ℝ} (hm : m ∈ Set.Icc (0:ℝ) 1)
    (hy : y ∈ Set.Icc (0:ℝ) 1) (x u : ℝ) :
    weight y * (x + u * (y - m))^2 - weight m * x^2 ≤
      8 / 3 * (1 - 2*m) * x^2 * (y - m) + 27 / 16 * u^2 := by
  have c := mul_le_mul_of_nonneg_right (coefficient hm hy) (sq_nonneg u)
  have sq := sq_nonneg ((y - m)*x - 3/8 * weight y*u)
  unfold weight at *
  linarith only [c, sq]

def bracket (M u : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ i ∈ range n, u i * (M (i+1) - M i)

def predictable (m x : ℝ) : ℝ := 8 / 3 * (1 - 2*m) * x^2

/-- The finite pathwise inequality keeps the signed correction. -/
theorem pathwise (M u : ℕ → ℝ) (n : ℕ) (bounded : ∀ i ≤ n, M i ∈ Set.Icc (0:ℝ) 1) :
    bracket M u n ^ 2 ≤
      (∑ i ∈ range n, predictable (M i) (bracket M u i) * (M (i+1) - M i)) +
        27 / 16 * ∑ i ∈ range n, u i ^ 2 := by
  let F := fun i => weight (M i) * bracket M u i ^ 2
  have step (i : ℕ) (hi : i ∈ range n) :
      F (i+1) - F i ≤
        predictable (M i) (bracket M u i) * (M (i+1) - M i) + 27 / 16 * u i ^ 2 := by
    have lt := mem_range.mp hi
    simpa only [F, bracket, predictable, sum_range_succ] using
      one_step (bounded i lt.le) (bounded (i+1) lt) (bracket M u i) (u i)
  have total := sum_le_sum step
  rw [sum_range_sub F, sum_add_distrib, ← mul_sum] at total
  have initial : F 0 = 0 := by simp [F, bracket]
  rw [initial, sub_zero] at total
  exact le_trans (le_mul_of_one_le_left (sq_nonneg _) (weight_ge_one (bounded n le_rfl))) total

/-- The squared reading is at most 27/16 times squared pay range
times expected score energy, in expectation over complete histories.
The martingale condition is stated only for the two predictable reads
needed for this argument. -/
theorem second_moment {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (M u : Ω → ℕ → ℝ) (n : ℕ) (R : ℝ)
    (hp : ∀ ω, 0 ≤ p ω)
    (bounded : ∀ ω i, i ≤ n → M ω i ∈ Set.Icc (0:ℝ) 1)
    (mart : ∀ i < n, ∀ f : ℝ → ℝ → ℝ,
      ∑ ω, p ω * (f (M ω i) (bracket (M ω) (u ω) i) * (M ω (i+1) - M ω i)) = 0) :
    ∑ ω, p ω * (R * bracket (M ω) (u ω) n)^2 ≤
      27 / 16 * R^2 * ∑ ω, p ω * ∑ i ∈ range n, u ω i ^ 2 := by
  have b := sum_le_sum (s := univ) fun ω _ =>
    mul_le_mul_of_nonneg_left (pathwise (M ω) (u ω) n (bounded ω)) (hp ω)
  simp only [mul_add, sum_add_distrib] at b
  have cancel : (∑ ω, p ω * ∑ i ∈ range n,
      predictable (M ω i) (bracket (M ω) (u ω) i) * (M ω (i+1) - M ω i)) = 0 := by
    simp only [mul_sum]
    rw [sum_comm]
    exact sum_eq_zero fun i hi => mart i (mem_range.mp hi) predictable
  rw [cancel, zero_add] at b
  have scale := mul_le_mul_of_nonneg_left b (sq_nonneg R)
  refine le_trans (le_of_eq ?_) (le_trans scale (le_of_eq ?_))
  · rw [mul_sum]
    exact sum_congr rfl fun ω _ => by ring
  · rw [mul_sum, mul_sum]
    exact sum_congr rfl fun ω _ => by ring

end
end ScoreBracket

#print axioms ScoreBracket.one_step
#print axioms ScoreBracket.pathwise
#print axioms ScoreBracket.second_moment
