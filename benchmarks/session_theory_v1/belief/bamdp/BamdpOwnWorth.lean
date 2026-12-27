import BamdpChangeOfMind

/-!
# No list of ways: an agent that goes by its own worth

In `BamdpChangeOfMind` the agent picks from a list of ways. A list is no part to build in: here there are only acts, and ONE worth `V k ν` of having come to `ν` with `k` turns to go, `ν` all that was seen. The agent acts by it, in any way at all.

* `short`: how much `V` at a place promises beyond what the agent's own act there brings: its return and `V` where it leads. `owed`: the mean sum of that along the agent's OWN life.
* `kept`: what the agent gets is EXACTLY what `V` promises, less what is owed. For any `V`, right or wrong.
* `beats`: so if `V` promises at least as much as a way `w` is worth, less `S`, the agent gets at least that, less `S` and what is owed.
* `from_ways`: ways of going on need only be there to measure by. The best worth of any list of them is a `V` with nothing owed, for an agent that takes the act of the best at each turn. So what `BamdpChangeOfMind` shows of a list holds of this one too.

**Reading.** For the acts it does take, what an agent gets is what its worth promises less what is owed, and only places it comes to itself bear on that. WHICH acts it takes is another matter: an agent that picks by `V` is steered by `V` at places it has never been. Held too low there, a good place is never tried, nothing is owed, and nothing in its own life tells it so. So a worth true along its own life is not enough. The mean over what may be hidden isn't put in: the mean of what follows on the same news IS that mean, for lives drawn from what may be.

## Limits

* Well known in substance, and near to a restating: `kept` is `BamdpPriceInBody.by_gaps` over news, `from_ways` with `beats` gives back `BamdpChangeOfMind.never`. `act` is any acts at all; nothing here ties it to `V`. It says what a worth must do, not that learning gets there: `V` may promise little and keep it, and then the agent gets little (`beats` asks for the promise). To promise what more knowing would bring it must have been seen to come of it.
* In ONE life the body is one. The mean over bodies can come only of what was lived before, or of what looks alike within the life; how much that takes is `BamdpHowManyLives` and `BamdpWithin`.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace OwnWorth

variable {N O A W : Type*} [Fintype O]

/-- What an agent gets that does `act k ν`. -/
def gets (r : N → A → ℝ) (π : N → A → O → ℝ) (next : N → A → O → N) (act : ℕ → N → A) : ℕ → N → ℝ
  | 0, _ => 0
  | k + 1, ν => r ν (act (k + 1) ν) + ∑ o, π ν (act (k + 1) ν) o * gets r π next act k (next ν (act (k + 1) ν) o)

/-- What `V` promises beyond what the act brings. -/
def short (r : N → A → ℝ) (π : N → A → O → ℝ) (next : N → A → O → N) (act : ℕ → N → A) (V : ℕ → N → ℝ) (k : ℕ) (ν : N) : ℝ := V (k + 1) ν - (r ν (act (k + 1) ν) + ∑ o, π ν (act (k + 1) ν) o * V k (next ν (act (k + 1) ν) o))

/-- That, summed along the agent's own life. -/
def owed (r : N → A → ℝ) (π : N → A → O → ℝ) (next : N → A → O → N) (act : ℕ → N → A) (V : ℕ → N → ℝ) : ℕ → N → ℝ
  | 0, _ => 0
  | k + 1, ν => short r π next act V k ν + ∑ o, π ν (act (k + 1) ν) o * owed r π next act V k (next ν (act (k + 1) ν) o)

variable {r : N → A → ℝ} {π : N → A → O → ℝ} {next : N → A → O → N} {act : ℕ → N → A} {V : ℕ → N → ℝ}

/-- **It gets what it promises itself, less what is owed.** -/
theorem kept (V0 : ∀ ν, V 0 ν = 0) : ∀ k ν, gets r π next act k ν = V k ν - owed r π next act V k ν
  | 0, ν => by simp [gets, owed, V0]
  | k + 1, ν => by
    simp only [gets, owed, short, kept V0 k, mul_sub, sum_sub_distrib]; ring

theorem beats (V0 : ∀ ν, V 0 ν = 0) {k : ℕ} {ν : N} {worth S : ℝ} (promises : worth - S ≤ V k ν) : worth - S - owed r π next act V k ν ≤ gets r π next act k ν := by
  rw [kept V0]; linarith

/-- **Ways only to measure by.** `does k ν w` is the act way `w` asks for. -/
theorem from_ways (π0 : ∀ ν a o, 0 ≤ π ν a o) {held : ℕ → N → W → ℝ} {best : ℕ → N → W} {does : ℕ → N → W → A} (tower : ∀ k ν w, held (k + 1) ν w = r ν (does (k + 1) ν w) + ∑ o, π ν (does (k + 1) ν w) o * held k (next ν (does (k + 1) ν w) o) w)
    (top : ∀ k ν w, held k ν w ≤ held k ν (best k ν)) :
    ∀ k ν, owed r π next (fun k ν => does k ν (best k ν)) (fun k ν => held k ν (best k ν)) k ν ≤ 0
  | 0, _ => le_rfl
  | k + 1, ν => by
    have a := sum_le_sum fun o (_ : o ∈ (univ : Finset O)) => mul_le_mul_of_nonneg_left (from_ways π0 tower top k (next ν (does (k + 1) ν (best (k + 1) ν)) o)) (π0 ν (does (k + 1) ν (best (k + 1) ν)) o)
    have b := sum_le_sum fun o (_ : o ∈ (univ : Finset O)) => mul_le_mul_of_nonneg_left (top k (next ν (does (k + 1) ν (best (k + 1) ν)) o) (best (k + 1) ν)) (π0 ν (does (k + 1) ν (best (k + 1) ν)) o)
    simp only [mul_zero, sum_const_zero] at a
    simp only [owed, short]
    rw [tower]; linarith

end OwnWorth
end Bamdp
#print axioms Bamdp.OwnWorth.kept
#print axioms Bamdp.OwnWorth.beats
#print axioms Bamdp.OwnWorth.from_ways
