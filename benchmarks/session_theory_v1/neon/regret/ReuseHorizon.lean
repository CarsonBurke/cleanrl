import Mathlib.Tactic

/-!
# How many turns a reading is reused: `1 / l = 1 / L + z / p`

One direction of the weights, known to precision `p`; ordinary life adds `z` to it every turn; `L` turns are left.
What being unsure of the direction loses a turn is proportional to `1 / precision` (quadratic pay, act at the mean).
A reading had now is worth, at each later turn, only what ordinary life has not taught by then.

* An extra row of ordinary size saves, summed over the `L` turns, exactly `(z / p ^ 2) * reuse p z L`
  (`early_row_total`), with `reuse p z L = L * p / (p + L * z)`, that is `1 / l = 1 / L + z / p` (`inv_reuse`).
* A small reading of any size saves its first-turn saving times a number between `l` and `l + 1` (`small_reading_total`).
* `l` is at most the turns left, and at most `p / z`, the turns ordinary life needs to double what is known.

So `l` is no number to guess and is not one number: it belongs to a direction, and `p` and `z` are there to be read in how
the weights are held and how that changes.  Taken for granted: later rows add the same `z` whatever is learnt now.
Where learning changes what is lived afterwards, `z` and the loss a turn change too, and this is not the worth of it.
This is a statement on worth, not a rule for choosing acts.
-/

open scoped BigOperators
open Finset

namespace ReuseHorizon

/-- Turns over which a reading is reused. -/
noncomputable def reuse (p z : ℝ) (L : ℕ) : ℝ := L * p / (p + L * z)

variable {p z : ℝ}

lemma held_pos (hp : 0 < p) (hz : 0 ≤ z) (j : ℕ) : 0 < p + j * z := by positivity

theorem inv_reuse (hp : 0 < p) (hz : 0 ≤ z) {L : ℕ} (hL : 0 < L) : (reuse p z L)⁻¹ = (L : ℝ)⁻¹ + z / p := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have := held_pos hp hz L
  unfold reuse
  field_simp

theorem reuse_le_left (hp : 0 < p) (hz : 0 ≤ z) (L : ℕ) : reuse p z L ≤ L := by
  have := held_pos hp hz L
  rw [reuse, div_le_iff₀ this]
  nlinarith [mul_nonneg (mul_nonneg (Nat.cast_nonneg (α := ℝ) L) (Nat.cast_nonneg (α := ℝ) L)) hz]

theorem reuse_le_doubling (hp : 0 < p) (hz : 0 < z) (L : ℕ) : reuse p z L ≤ p / z := by
  have := held_pos hp hz.le L
  rw [reuse, div_le_div_iff₀ this hz]
  nlinarith [sq_nonneg p]

/-- Where ordinary life teaches nothing, a reading is reused for all the turns left. -/
theorem reuse_unvisited (hp : 0 < p) (L : ℕ) : reuse p 0 L = L := by
  unfold reuse
  field_simp
  ring

/-- **An ordinary row had early**: what it saves over the turns left, exactly. -/
theorem early_row_total (hp : 0 < p) (hz : 0 ≤ z) (L : ℕ) :
    ∑ j ∈ range L, (1 / (p + j * z) - 1 / (p + z + j * z)) = z / p ^ 2 * reuse p z L := by
  have h : ∀ j : ℕ, 1 / (p + j * z) - 1 / (p + z + j * z) = 1 / (p + j * z) - 1 / (p + (j + 1 : ℕ) * z) := fun j => by
    push_cast
    ring_nf
  simp_rw [h]
  rw [sum_range_sub' (fun j : ℕ => 1 / (p + (j : ℝ) * z))]
  have := held_pos hp hz L
  unfold reuse
  simp only [Nat.cast_zero, zero_mul, add_zero]
  field_simp
  ring

lemma step_total (hp : 0 < p) (hz : 0 ≤ z) (L : ℕ) :
    ∑ j ∈ range L, 1 / ((p + j * z) * (p + (j + 1 : ℕ) * z)) = reuse p z L / p ^ 2 := by
  induction L with
  | zero => simp [reuse]
  | succ L ih =>
      have h0 := held_pos hp hz L
      have h1 := held_pos hp hz (L + 1)
      rw [sum_range_succ, ih]
      unfold reuse
      push_cast at h1 ⊢
      field_simp
      ring

/-- **A small reading**: its saving a turn falls as `1 / (p + j z) ^ 2`; over the turns left that is between `l` and `l + 1`
times the first turn's. -/
theorem small_reading_total (hp : 0 < p) (hz : 0 ≤ z) (L : ℕ) :
    reuse p z L * (1 / p ^ 2) ≤ ∑ j ∈ range L, 1 / (p + j * z) ^ 2 ∧
      ∑ j ∈ range L, 1 / (p + j * z) ^ 2 ≤ (reuse p z L + 1) * (1 / p ^ 2) := by
  constructor
  · rw [mul_one_div, ← step_total hp hz]
    refine sum_le_sum fun j _ => ?_
    have h0 := held_pos hp hz j
    refine one_div_le_one_div_of_le (by positivity) ?_
    rw [sq]
    gcongr
    linarith
  · have hr : ∀ n : ℕ, ∑ j ∈ range n, 1 / (p + (j + 1 : ℕ) * z) ^ 2 ≤ reuse p z n / p ^ 2 := fun n => by
      rw [← step_total hp hz]
      refine sum_le_sum fun j _ => ?_
      have h0 := held_pos hp hz j
      have h1 := held_pos hp hz (j + 1)
      refine one_div_le_one_div_of_le (by positivity) ?_
      rw [sq]
      gcongr
      linarith
    have hlast : 0 ≤ 1 / (p + (L : ℝ) * z) ^ 2 := by positivity
    have hshift := sum_range_succ (fun j : ℕ => 1 / (p + (j : ℝ) * z) ^ 2) L
    rw [sum_range_succ'] at hshift
    simp only [Nat.cast_zero, zero_mul, add_zero] at hshift
    have := hr L
    rw [add_mul, mul_one_div, one_mul]
    linarith

end ReuseHorizon
