import BamdpRivalWays

/-!
# Changing one's mind never leaves it with less than the best way held, in the mean

`BamdpRivalWays` asked that errors in worth not grow with the turns to go. For the worth of going a way FROM NOW ON they do grow, so that bound says nothing there; nor did it count what changing ways costs. Neither is needed.

Let `held k ν w` be what going way `w` for the `k` turns left is worth from place `ν`, whatever changing to it costs included, in the MEAN over what may be hidden given the news at `ν`. The agent goes the way held best, and picks afresh each turn.

* `never`: what it gets, in the mean given the news, is at least what ANY way is held to be worth. A mean of worths is the mean of what it will be once more is seen (`tower`), so a change is made only for something held better, its cost included. Changes do cost: in one simulation they were over half of what was lost beside knowing beforehand. They are paid for by what is held.
* `apart`: let `G h w` be the worth of `w` if `h` is so, with weights `β` given the news. Then the best way for each `h`, known beforehand, is worth in the mean at most the best held, and the root of the summed spreads of `G h w` about their means.
* `life`: let the agent depart while more than `x` is left to learn, each such turn losing at most `A` beside the best known beforehand, and let that best be worth at most `S` more than what is held best once at most `x` is left. Then over the life it loses at most `S + (A / κ) (height X - height (x / (1 + x)))`.

**Reading.** What not knowing costs once departures end is paid ONCE, for the whole life to come, and not at every change of mind. By hand: the worth of a way over `T` turns is unsure by at most the order of `T` times the root of doubt, so `S` is of the order `T √x`, and with `x` fit to the life the loss is of the order `T^(2/3)`: less and less a turn, near ties, costs of changing and all.

## Limits

* The list of ways is there to measure by, not a part to build in: `BamdpOwnWorth` has an agent with acts and one worth only.
* Beside the best of finitely many FIXED ways, each gone from now on, not beside the best way to live. The agent itself may do better than all of them.
* `held` is the mean of the worths over what may be, NOT the worth in the mean body. The two differ where worth bends with what is hidden. How an agent comes to hold such means is asked for, not shown (`tower` says they must fit each other from turn to turn, as a Bellman equation over news).
* `A` holds all a departing turn can lose, by later states too; `S` is asked for every number of turns to go up to the life's length `n`, as it grows with them. That `x` ends departures is a way to prove, not a part to build in.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace ChangeOfMind
open PaidByDoubt

variable {N O W H : Type*} [Fintype O] [Fintype W] [Fintype H]

/-- What the agent gets that goes the way held best, picking afresh each turn: `r ν w` is had by going `w` for one turn, `π ν w` says what is seen then. -/
def gets (r : N → W → ℝ) (π : N → W → O → ℝ) (next : N → W → O → N) (pick : ℕ → N → W) : ℕ → N → ℝ
  | 0, _ => 0
  | k + 1, ν => r ν (pick (k + 1) ν) + ∑ o, π ν (pick (k + 1) ν) o * gets r π next pick k (next ν (pick (k + 1) ν) o)

variable {r : N → W → ℝ} {π : N → W → O → ℝ} {next : N → W → O → N} {pick : ℕ → N → W} {held : ℕ → N → W → ℝ}

/-- **It never pays for changing its mind**, in the mean. -/
theorem never (π0 : ∀ ν w o, 0 ≤ π ν w o) (none : ∀ ν w, held 0 ν w ≤ 0) (tower : ∀ k ν w, held (k + 1) ν w ≤ r ν w + ∑ o, π ν w o * held k (next ν w o) w) (picks : ∀ k ν w, held k ν w ≤ held k ν (pick k ν)) :
    ∀ k ν w, held k ν w ≤ gets r π next pick k ν
  | 0, ν, w => none ν w
  | k + 1, ν, w => by
    refine (picks _ ν w).trans ((tower k ν _).trans ?_)
    exact add_le_add le_rfl (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (never π0 none tower picks k _ _) (π0 _ _ o))

/-- **What knowing beforehand would be worth.** -/
theorem apart {β : H → ℝ} (β0 : ∀ h, 0 ≤ β h) (β1 : ∑ h, β h = 1) (G : H → W → ℝ) (best : H → W) {i : W} (picks : ∀ w, ∑ h, β h * G h w ≤ ∑ h, β h * G h i) :
    ∑ h, β h * G h (best h) ≤ ∑ h, β h * G h i + √(∑ w, ∑ h, β h * (G h w - ∑ g, β g * G g w) ^ 2) := by
  set μ : W → ℝ := fun w => ∑ g, β g * G g w with hμ
  have a : ∑ h, β h * G h (best h) ≤ μ i + ∑ h, β h * (G h (best h) - μ (best h)) := by
    have : ∑ h, β h * G h (best h) = ∑ h, β h * μ (best h) + ∑ h, β h * (G h (best h) - μ (best h)) := by
      rw [← sum_add_distrib]; exact sum_congr rfl fun h _ => by ring
    rw [this]
    have b : ∑ h, β h * μ (best h) ≤ ∑ h, β h * μ i := sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (picks _) (β0 h)
    rw [← sum_mul, β1, one_mul] at b
    linarith
  refine a.trans (add_le_add le_rfl (Real.le_sqrt_of_sq_le ?_))
  have cs := sum_mul_sq_le_sq_mul_sq (univ : Finset H) (fun h => √(β h)) fun h => √(β h) * (G h (best h) - μ (best h))
  have e1 : ∀ h, √(β h) * (√(β h) * (G h (best h) - μ (best h))) = β h * (G h (best h) - μ (best h)) := fun h => by rw [← mul_assoc, Real.mul_self_sqrt (β0 h)]
  have e2 : ∀ h, (√(β h) * (G h (best h) - μ (best h))) ^ 2 = β h * (G h (best h) - μ (best h)) ^ 2 := fun h => by rw [mul_pow, Real.sq_sqrt (β0 h)]
  simp only [e1, e2, Real.sq_sqrt (β0 _), β1, one_mul] at cs
  refine cs.trans ?_
  rw [sum_comm]
  exact sum_le_sum fun h _ => single_le_sum (f := fun w => β h * (G h w - μ w) ^ 2) (fun w _ => mul_nonneg (β0 h) (sq_nonneg _)) (mem_univ (best h))

open Classical in
/-- What is got by departing while more than `x` is left, and after that going the way held best. -/
noncomputable def lives (r : N → W → ℝ) (π : N → W → O → ℝ) (next : N → W → O → N) (pick : ℕ → N → W) (X : N → ℝ) (x : ℝ) (rd : N → ℝ) (πd : N → O → ℝ) (nextd : N → O → N) : ℕ → N → ℝ
  | 0, _ => 0
  | k + 1, ν => if x < X ν then rd ν + ∑ o, πd ν o * lives r π next pick X x rd πd nextd k (nextd ν o) else gets r π next pick (k + 1) ν

/-- **A whole life**, beside the best way known beforehand, worth `best k ν` in the mean. -/
theorem life (π0 : ∀ ν w o, 0 ≤ π ν w o) (none : ∀ ν w, held 0 ν w ≤ 0) (tower : ∀ k ν w, held (k + 1) ν w ≤ r ν w + ∑ o, π ν w o * held k (next ν w o) w) (picks : ∀ k ν w, held k ν w ≤ held k ν (pick k ν))
    {X : N → ℝ} (X0 : ∀ ν, 0 < X ν) {x κ A S : ℝ} (x0 : 0 < x) (κ0 : 0 < κ) (A0 : 0 ≤ A) (S0 : 0 ≤ S) {rd : N → ℝ} {πd : N → O → ℝ} {nextd : N → O → N} (d0 : ∀ ν o, 0 ≤ πd ν o) (d1 : ∀ ν, ∑ o, πd ν o = 1)
    (leaves : ∀ ν o, x < X ν → X ν / (1 + X ν) ≤ X (nextd ν o)) (steps : ∀ ν, x < X ν → ∑ o, πd ν o * height (X (nextd ν o)) ≤ height (X ν) - κ)
    {best : ℕ → N → ℝ} (start : ∀ ν, best 0 ν ≤ 0) (departs : ∀ k ν, x < X ν → best (k + 1) ν ≤ rd ν + ∑ o, πd ν o * best k (nextd ν o) + A) {n : ℕ} (known : ∀ k ≤ n, ∀ ν, X ν ≤ x → best k ν ≤ held k ν (pick k ν) + S) :
    ∀ k ≤ n, ∀ ν, (X ν ≤ x → best k ν - lives r π next pick X x rd πd nextd k ν ≤ S) ∧
      (x < X ν → best k ν - lives r π next pick X x rd πd nextd k ν ≤ S + A / κ * (height (X ν) - height (x / (1 + x))))
  | 0, _, ν => by
    have s := start ν
    refine ⟨fun _ => by simp only [lives]; linarith, fun h => ?_⟩
    have := height_mono (by positivity) ((div_le_self x0.le (by linarith : (1 : ℝ) ≤ 1 + x)).trans h.le)
    have : 0 ≤ A / κ * (height (X ν) - height (x / (1 + x))) := mul_nonneg (by positivity) (by linarith)
    simp only [lives]; linarith
  | k + 1, kn, ν => by
    have ih := life π0 none tower picks X0 x0 κ0 A0 S0 d0 d1 leaves steps start departs known k (Nat.le_of_succ_le kn)
    constructor
    · intro h
      simp only [lives]; rw [ite_eq_right (not_lt.2 h)]
      linarith [known (k + 1) kn ν h, never π0 none tower picks (k + 1) ν (pick (k + 1) ν)]
    · intro h
      set y := x / (1 + x) with hy
      set K := A / κ with hK
      have K0 : 0 ≤ K := by positivity
      have nx : ∀ o, best k (nextd ν o) - lives r π next pick X x rd πd nextd k (nextd ν o) ≤ S + K * (height (X (nextd ν o)) - height y) := fun o => by
        by_cases g : x < X (nextd ν o)
        · exact (ih _).2 g
        · have l1 : y ≤ X (nextd ν o) := by
            refine le_trans ?_ (leaves ν o h)
            have := X0 ν
            rw [hy, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
          have : 0 ≤ K * (height (X (nextd ν o)) - height y) := mul_nonneg K0 (by linarith [height_mono (by positivity) l1])
          linarith [(ih _).1 (not_lt.1 g)]
      have a := sum_le_sum fun o (_ : o ∈ (univ : Finset O)) => mul_le_mul_of_nonneg_left (nx o) (d0 ν o)
      have e : ∀ o, πd ν o * (S + K * (height (X (nextd ν o)) - height y)) = πd ν o * (S - K * height y) + K * (πd ν o * height (X (nextd ν o))) := fun o => by ring
      rw [sum_congr rfl fun o _ => e o, sum_add_distrib, ← sum_mul, d1, ← mul_sum] at a
      simp only [mul_sub, sum_sub_distrib] at a
      have b := mul_le_mul_of_nonneg_left (steps ν h) K0
      have c : K * (height (X ν) - κ) = K * height (X ν) - A := by rw [hK]; field_simp
      rw [c] at b
      have := departs k ν h
      simp only [lives]; rw [ite_eq_left h]
      linarith

end ChangeOfMind
end Bamdp
#print axioms Bamdp.ChangeOfMind.never
#print axioms Bamdp.ChangeOfMind.apart
#print axioms Bamdp.ChangeOfMind.life
