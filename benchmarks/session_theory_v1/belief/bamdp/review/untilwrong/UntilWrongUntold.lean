import BamdpUntoldPrior

/-!
# Checks on `BamdpUntoldPrior`

* `fixed`: **the `√K` of `price` is for a prior that shrinks with `K`.** Where the coin's favour `ε` stays as it is, one agent, told neither the side nor `ε`, is behind who is told by `1 / ε` at most, however many the stretches.
* `mend`: in the room, bettering one act at a time does find the good agent, in two steps, if the act INSIDE is asked about as well. `act_by_act` fails by asking only at places that are met, not by going one act at a time.
-/

open Finset
namespace Bamdp
namespace UntoldPrior
namespace Checks

/-! ### A prior that stays as it is -/
section Fixed

/-- By how much heads are ahead of tails. The end says if the call was right. -/
def ahead : Past Bool Bool → ℤ
  | [] => 0
  | s :: R => ahead R + if s.1 = s.2 then 1 else -1

/-- Calls the side that is ahead. It is told nothing. -/
def leader : Coin Bool Bool where
  p R c := if c = decide (0 ≤ ahead R) then 1 else 0
  nn _ _ := by split_ifs <;> norm_num
  one R := by simp

/-- The same, seen from side `s`. -/
def for' (s : Bool) (R : Past Bool Bool) : ℤ := if s then ahead R else -ahead R

/-- **A price that doesn't grow.** Told `s`, one is paid `1/2 + ε` a stretch. `leader` is behind that by `1 / ε` at most in ANY number of stretches. -/
theorem fixed {ε : ℝ} (hε : 0 < ε) (h1 : ε < 1 / 2) (s : Bool) (K : ℕ) : K * (1 / 2 + ε) - lived (fun _ c => call hε.le h1.le s c) right leader K [] ≤ 1 / ε := by
  have p0 : 0 < 1 / 2 + ε := by linarith
  have m0 : 0 < 1 / 2 - ε := by linarith
  set q := √((1 / 2 + ε) * (1 / 2 - ε)) with hq
  have q2 : q ^ 2 = (1 / 2 + ε) * (1 / 2 - ε) := Real.sq_sqrt (by positivity)
  have q0 : 0 < q := Real.sqrt_pos.2 (by positivity)
  set r := q / (1 / 2 + ε) with hr
  have r0 : 0 < r := by positivity
  have r1 : r ≤ 1 := (div_le_one p0).2 (by nlinarith)
  have e1 : (1 / 2 + ε) * r = q := by rw [hr]; field_simp
  have e2 : (1 / 2 - ε) * r⁻¹ = q := by rw [hr, inv_div]; field_simp; linarith
  have two : ∀ d : ℤ, (1 / 2 + ε) * r ^ (d + 1) + (1 / 2 - ε) * r ^ (d - 1) = 2 * q * r ^ d := fun d => by
    rw [zpow_add_one₀ r0.ne', zpow_sub_one₀ r0.ne']
    linear_combination r ^ d * e1 + r ^ d * e2
  have key : ∀ (n : ℕ) R, n * (1 / 2 + ε) - lived (fun _ c => call hε.le h1.le s c) right leader n R ≤ 2 * ε * r ^ for' s R * ∑ k ∈ range n, (2 * q) ^ k := fun n => by
    induction n with
    | zero => intro R; simp [lived]
    | succ n ih =>
      intro R
      have g : ∑ k ∈ range (n + 1), (2 * q) ^ k = 2 * q * ∑ k ∈ range n, (2 * q) ^ k + 1 := by rw [sum_range_succ', mul_sum]; simp only [pow_succ, pow_zero]; congr 1; exact sum_congr rfl fun k _ => by ring
      set G := ∑ k ∈ range n, (2 * q) ^ k
      have z : 0 < r ^ for' s R := zpow_pos r0 _
      set c := decide (0 ≤ ahead R) with hc
      have l : lived (fun _ c => call hε.le h1.le s c) right leader (n + 1) R = (call hε.le h1.le s c).m fun e => right e + lived (fun _ c => call hε.le h1.le s c) right leader n ((c, e) :: R) := by
        rw [lived]; simp [leader, ← hc]
      have t := ih ((c, true) :: R)
      have f := ih ((c, false) :: R)
      rw [l, call_m, g]
      by_cases h : c = s
      · have a1 : for' s ((c, true) :: R) = for' s R + 1 := by rw [h]; cases s <;> simp [for', ahead]; ring
        have a2 : for' s ((c, false) :: R) = for' s R - 1 := by rw [h]; cases s <;> simp [for', ahead] <;> ring
        rw [a1] at t; rw [a2] at f
        have t' := mul_le_mul_of_nonneg_left t p0.le
        have f' := mul_le_mul_of_nonneg_left f m0.le
        have w := congrArg (fun x => 2 * ε * G * x) (two (for' s R))
        simp only [h, ite_true, right, Bool.false_eq_true, ite_false] at t' f' ⊢; push_cast
        have : 0 ≤ 2 * ε * r ^ for' s R := by positivity
        linarith
      · have hcs : c = !s := by revert h; cases c <;> cases s <;> simp
        have hd : decide (0 ≤ ahead R) = !s := hc ▸ hcs
        have a1 : for' s ((c, true) :: R) = for' s R - 1 := by rw [hcs]; cases s <;> simp [for', ahead] <;> ring
        have a2 : for' s ((c, false) :: R) = for' s R + 1 := by rw [hcs]; cases s <;> simp [for', ahead]; ring
        have low : for' s R ≤ 0 := by cases s <;> simp [for'] at hd ⊢ <;> omega
        have big : 1 ≤ r ^ for' s R := one_le_zpow_of_nonpos₀ r0 r1 low
        rw [a1] at t; rw [a2] at f
        have t' := mul_le_mul_of_nonneg_left t m0.le
        have f' := mul_le_mul_of_nonneg_left f p0.le
        have w := congrArg (fun x => 2 * ε * G * x) (two (for' s R))
        simp only [h, ite_true, right, Bool.false_eq_true, ite_false] at t' f' ⊢; push_cast
        have : 2 * ε * 1 ≤ 2 * ε * r ^ for' s R := mul_le_mul_of_nonneg_left big (by linarith)
        linarith
  have h := key K []
  have u : for' s [] = 0 := by cases s <;> simp [for', ahead]
  rw [u, zpow_zero, mul_one] at h
  refine h.trans ?_
  have q1 : 2 * q ≤ 1 - 2 * ε ^ 2 := by
    have : (2 * q) ^ 2 ≤ (1 - 2 * ε ^ 2) ^ 2 := by rw [mul_pow, q2]; nlinarith [sq_nonneg (ε ^ 2)]
    exact le_of_sq_le_sq this (by nlinarith)
  have geo : (∑ k ∈ range K, (2 * q) ^ k) * (1 - 2 * q) ≤ 1 := by
    have := geom_sum_mul_neg (2 * q) K
    rw [this]; linarith [pow_nonneg (by positivity : 0 ≤ 2 * q) K]
  have G0 : 0 ≤ ∑ k ∈ range K, (2 * q) ^ k := sum_nonneg fun k _ => by positivity
  rw [le_div_iff₀ hε]
  nlinarith [mul_le_mul_of_nonneg_left q1 G0]
end Fixed

/-! ### One act at a time, asked inside as well -/

/-- Stays out, and would act rightly inside. -/
def ready : ℕ → Bool × ℝ → Bool := fun _ h => h.1

/-- **Two steps mend `shy`.** By its exact critic of its own acts the right act inside is better by 1. Once that is changed, going in is better by `n / 2`, by the exact critic of `ready`. -/
theorem mend (T n : ℕ) (x : ℝ) : Ladder.price ((room T).L ()) (Ladder.earn ((room T).L ()) shy) n (true, x) true = -1 ∧ Ladder.price ((room T).L ()) (Ladder.earn ((room T).L ()) ready) n (false, x) true = -(n / 2) := by
  have r : ∀ (n : ℕ) x, Ladder.earn ((room T).L ()) ready n (true, x) = n := fun n => by
    induction n with
    | zero => intro x; simp [Ladder.earn]
    | succ n ih => intro x; rw [room_step, Bool.true_or, ih]; simp [gives, ready]; ring
  constructor
  · rw [Ladder.price, lost_in fun _ _ => rfl]
    have := lost_in (T := T) (σ := shy) (fun _ _ => rfl) n (x + 1)
    simp [room, gives] at this ⊢; rw [this]
  · rw [Ladder.price, stays fun _ _ => rfl]
    have := r n (x + 1 / 2)
    simp [room, gives] at this ⊢; rw [this]; ring
end Checks
end UntoldPrior
end Bamdp

#print axioms Bamdp.UntoldPrior.Checks.fixed
#print axioms Bamdp.UntoldPrior.Checks.mend
