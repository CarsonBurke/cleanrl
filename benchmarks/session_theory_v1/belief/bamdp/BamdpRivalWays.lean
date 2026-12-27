import BamdpLifeInBody

/-!
# Where one way of moving takes over from another

`BamdpLifeInBody` asks that use lose in step with doubt. Where there are rival ways to go on, the best one jumps with what is hidden, and near a tie a small error picks the wrong one: what is lost goes with the error and not its square. How much is that over a life?

* `wrong`: let the worth of each way be believed to within `e`. Then going the way believed best loses at most `2 e`.
* `rare`: and for ANY `t > 0` at most `(2 e)² / t`, but for `t` where some way is worse than the best by more than 0 and at most `t` (`Tie`). For a wrong way that is worse by more than `t` needs `2 e > t`.
* `whole`: so over a life of `n` turns, with error squared in the mean at most `C` for each unit of doubt and near ties met at most `m` times in the mean, all that is lost is at most `(4 C / t) M + t m`, `M` the bound of `BamdpLifeInBody.learns` with price `P t / (4 C)`.

**Reading.** `t` is no part of the agent: the bound holds for each, so for the best. With `x` and `t` fit to the life, by hand: if a near tie is met at every turn (`m = n`) the loss is of the order `(C P D / κ)^(1/3) T^(2/3)`; if near ties of size `t` are met in a share `ρ t` of turns, `T^(3/5)`. So exploring costs less and less a turn there too, only more slowly. Ties cost little where they are close, and are told apart fast where they aren't.

## Limits

* That errors in worth are in step with the error in what is hidden and don't grow with the turns to go is asked for (`errs`), and for the worth of going a way FROM NOW ON it is false: that error grows with the turns to go, and the bound then says nothing. It may hold for the worth of a way for one turn and the best after it, where changing ways costs little. `BamdpChangeOfMind` does without it, and counts what changing costs.
* With one margin for good the power `2/3` holds only while `t` is below it; after that the loss goes as `√T` (by hand).
* Finitely many ways at each turn. For acts that vary smoothly every turn has a near tie and `BamdpLifeInBody.near` is the right thing to ask.
* All limits of `BamdpLifeInBody`.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace RivalWays
open LifeInBody

variable {W : Type*} {worth held : W → ℝ} {i j : W} {e t : ℝ}

/-- **The way believed best loses at most twice the error.** -/
theorem wrong (err : ∀ w, |held w - worth w| ≤ e) (picks : ∀ w, held w ≤ held i) : worth j - worth i ≤ 2 * e := by
  have h1 := abs_le.1 (err i)
  have h2 := abs_le.1 (err j)
  linarith [picks j, h1.2, h2.1]

/-- Some way is worse than `j`, and by no more than `t`. -/
def Tie (worth : W → ℝ) (j : W) (t : ℝ) : Prop := ∃ w, 0 < worth j - worth w ∧ worth j - worth w ≤ t

open Classical in
/-- **And but for near ties at most the error squared.** -/
theorem rare (t0 : 0 < t) (err : ∀ w, |held w - worth w| ≤ e) (picks : ∀ w, held w ≤ held i) : worth j - worth i ≤ 4 / t * e ^ 2 + t * (if Tie worth j t then 1 else 0) := by
  have h := wrong (j := j) err picks
  have sq : 0 ≤ 4 / t * e ^ 2 := by positivity
  split_ifs with q
  · by_cases s : worth j - worth i ≤ t
    · linarith
    · have : 2 * e ≤ 4 / t * e ^ 2 := by
        rw [div_mul_eq_mul_div, le_div_iff₀ t0]; nlinarith [not_le.1 s]
      linarith
  · by_cases s : 0 < worth j - worth i
    · have u : t < worth j - worth i := by
        by_contra g; exact q ⟨i, s, not_lt.1 g⟩
      have : 2 * e ≤ 4 / t * e ^ 2 := by
        rw [div_mul_eq_mul_div, le_div_iff₀ t0]; nlinarith
      linarith
    · linarith [not_lt.1 s]

variable {N O H : Type*} [Fintype O] [Fintype H]

open Classical in
/-- **A whole life among rival ways.** `worth h μ w` is what way `w` is worth at `μ`, `held` what it is held to be, `goes` the way taken, `best` the best. -/
theorem whole {q : H → ℝ} (q0 : ∀ h, 0 ≤ q h) (q1 : ∑ h, q h = 1) {π : H → N → O → ℝ} {next : H → N → O → N} (π0 : ∀ h ν o, 0 ≤ π h ν o) {X : H → N → ℝ} {lost : H → N → ℝ} {x P C t m : ℝ} (C0 : 0 < C) (t0 : 0 < t) {n : ℕ} {ν : H → N}
    {worth held : H → N → W → ℝ} {goes best : H → N → W} {e : H → N → ℝ} (err : ∀ h μ w, |held h μ w - worth h μ w| ≤ e h μ) (picks : ∀ h μ w, held h μ w ≤ held h μ (goes h μ))
    (pay : ∀ h μ, lost h μ ≤ (worth h μ (best h μ) - worth h μ (goes h μ)) + toll (X h) x P μ)
    (errs : ∑ h, q h * along (π h) (next h) (fun μ => e h μ ^ 2) n (ν h) ≤ C * ∑ h, q h * along (π h) (next h) (X h) n (ν h))
    (ties : ∑ h, q h * along (π h) (next h) (fun μ => if Tie (worth h μ) (best h μ) t then 1 else 0) n (ν h) ≤ m)
    {M : ℝ} (learned : ∀ h, along (π h) (next h) (fun μ => X h μ + toll (X h) x (P / (4 / t * C)) μ) n (ν h) ≤ M) :
    ∑ h, q h * along (π h) (next h) (lost h) n (ν h) ≤ 4 / t * C * M + t * m := by
  refine LifeInBody.whole (U := fun h μ => worth h μ (best h μ) - worth h μ (goes h μ)) q0 q1 π0 (by positivity) pay ?_ learned
  have each : ∀ h, along (π h) (next h) (fun μ => worth h μ (best h μ) - worth h μ (goes h μ)) n (ν h)
      ≤ 4 / t * along (π h) (next h) (fun μ => e h μ ^ 2) n (ν h) + t * along (π h) (next h) (fun μ => if Tie (worth h μ) (best h μ) t then 1 else 0) n (ν h) := fun h => by
    refine (along_mono (π0 h) (fun μ => rare t0 (err h μ) (picks h μ)) n _).trans (le_of_eq ?_)
    rw [along_add (fun μ => 4 / t * e h μ ^ 2) (fun μ => t * if Tie (worth h μ) (best h μ) t then 1 else 0), along_mul, along_mul]
  have a := sum_le_sum fun h (_ : h ∈ (univ : Finset H)) => mul_le_mul_of_nonneg_left (each h) (q0 h)
  refine a.trans ?_
  have s : ∀ h, q h * (4 / t * along (π h) (next h) (fun μ => e h μ ^ 2) n (ν h) + t * along (π h) (next h) (fun μ => if Tie (worth h μ) (best h μ) t then 1 else 0) n (ν h))
      = 4 / t * (q h * along (π h) (next h) (fun μ => e h μ ^ 2) n (ν h)) + t * (q h * along (π h) (next h) (fun μ => if Tie (worth h μ) (best h μ) t then 1 else 0) n (ν h)) := fun h => by ring
  rw [sum_congr rfl fun h _ => s h, sum_add_distrib, ← mul_sum, ← mul_sum]
  have b1 := mul_le_mul_of_nonneg_left errs (by positivity : 0 ≤ 4 / t)
  have b2 := mul_le_mul_of_nonneg_left ties t0.le
  linarith

end RivalWays
end Bamdp
#print axioms Bamdp.RivalWays.wrong
#print axioms Bamdp.RivalWays.rare
#print axioms Bamdp.RivalWays.whole
