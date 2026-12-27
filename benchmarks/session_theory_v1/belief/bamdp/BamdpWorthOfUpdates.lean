import BamdpWorthOfLearning
import Mathlib.Analysis.Calculus.Deriv.Pow

/-!
# What an update is worth, with nothing said of doubt

The loss is that of the whole life, the agent's own later updates in it. At each stretch something happens, and the agent either updates (`write`) or would not (`keep`). The state may hold all:
the body, the past, every weight.

* `worth_of_learning`: all that learning brings is the mean sum, over the life as lived, of the worth of each update, **each priced with the weights held from there on**.
* `marginal`: price each with the agent's own later updates in it, and the sum is another thing: how the return moves if updates are taken a little less often. Updates that help
  each other are then counted twice, those that stand in for each other not at all.
* `before_and_after`: with weights held, and a return that bends evenly along the update, its worth is the mean of the slopes at the old and the new weights, times the update.

The first two are Astra's, the third the reviewer's. No belief, sureness or scale is in them.

Limits. These say what an update was worth, not which to make. The slopes must come from other experience than the update did, or noise counts as gain. Outcomes are finite in number.
-/

noncomputable section
open Finset
namespace BamdpWorthOfUpdates

structure Life (X O : Type*) where
  chance : ℕ → X → O → ℝ
  reward : ℕ → X → O → ℝ
  write : ℕ → X → O → X
  keep : ℕ → X → O → X

variable {X O : Type*} [Fintype O] (L : Life X O)

/-- Expected whole return with probability a of using the proposed update at each opportunity. -/
def V (a : ℝ) : ℕ → X → ℝ
  | 0, _ => 0
  | n+1, x => ∑ o, L.chance n x o * (L.reward n x o +
        a * V a n (L.write n x o) + (1-a) * V a n (L.keep n x o))

/-- Sum of write contrasts. Visitation uses a, continuation in each contrast uses b. -/
def credit (a b : ℝ) : ℕ → X → ℝ
  | 0, _ => 0
  | n+1, x => ∑ o, L.chance n x o *
        (V L b n (L.write n x o) - V L b n (L.keep n x o) +
          a * credit a b n (L.write n x o) + (1-a) * credit a b n (L.keep n x o))

theorem finite_change (a b : ℝ) (n : ℕ) (x : X) :
    V L a n x - V L b n x = (a-b) * credit L a b n x := by
  induction n generalizing x with
  | zero => simp [V, credit]
  | succ n ih =>
    rw [V,V,credit, ← sum_sub_distrib,mul_sum]
    refine sum_congr rfl fun o _ => ?_
    have h := ih (L.write n x o)
    have k := ih (L.keep n x o)
    linear_combination L.chance n x o * a * h + L.chance n x o * (1-a) * k

/-- Full value of learning measured along the actual life. -/
theorem worth_of_learning (n : ℕ) (x : X) :
    V L 1 n x - V L 0 n x = credit L 1 0 n x := by
  simpa using finite_change L 1 0 n x

/-- If the critic includes future learning, the diagonal sum is a marginal derivative. -/
theorem marginal (a : ℝ) (n : ℕ) (x : X) :
    HasDerivAt (fun z => V L z n x) (credit L a a n x) a := by
  induction n generalizing x with
  | zero => simpa [V,credit] using (hasDerivAt_const a (0 : ℝ))
  | succ n ih =>
    simp only [V, credit]
    refine HasDerivAt.fun_sum fun o _ => ?_
    have h := (((hasDerivAt_const a (L.reward n x o)).add
      ((hasDerivAt_id' a).mul (ih (L.write n x o)))).add
      (((hasDerivAt_id' a).const_sub 1).mul (ih (L.keep n x o)))).const_mul (L.chance n x o)
    convert h using 1
    ring

/-- The two endpoint representations of the same finite change. -/
theorem either_endpoint (n : ℕ) (x : X) :
    credit L 1 0 n x = credit L 0 1 n x := by
  have h := finite_change L 0 1 n x
  rw [← worth_of_learning]
  linarith

/-- **The slopes before and after an update tell its worth.** `J` is the return along the way from the old weights (`0`) to the new (`1`); it bends evenly there. -/
theorem before_and_after {J : ℝ → ℝ} {g h : ℝ} (quad : ∀ s, J s = J 0 + g * s + h * s ^ 2) :
    HasDerivAt J g 0 ∧ HasDerivAt J (g + 2 * h) 1 ∧ J 1 - J 0 = (g + (g + 2 * h)) / 2 := by
  have d : ∀ t, HasDerivAt J (g + 2 * h * t) t := fun t => by
    have e : J = fun s => J 0 + g * s + h * s ^ 2 := funext quad
    rw [e]
    refine ((((hasDerivAt_id' t).const_mul g).const_add (J 0)).add (((hasDerivAt_id' t).pow 2).const_mul h)).congr_deriv ?_
    simp; ring
  exact ⟨by simpa using d 0, by simpa using d 1, by rw [quad 1]; ring⟩

#print axioms worth_of_learning
#print axioms before_and_after
#print axioms finite_change
#print axioms marginal
#print axioms either_endpoint

end BamdpWorthOfUpdates
