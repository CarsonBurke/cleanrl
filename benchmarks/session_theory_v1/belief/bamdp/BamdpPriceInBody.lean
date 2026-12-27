import BamdpBodyShows

/-!
# What a departure costs in a body, later states and all

In `BamdpPaidByDoubt` a departing turn has a price `P`. In a body a departure also moves all later states. Does that make its price grow with the life?

The body is any: next state `f x a z`, noise `z` with weights `q`, return `r x a`, neither linear. `V n x` is what `n` turns from `x` are worth, by the best way to live or by any other measure. `gap` is what an act falls short of `V`, if from then on all goes as `V` says. A life (`Life`) picks at each turn an act of use and a departure, each by all that was seen and drawn before.

* `by_gaps`: what a life gets less than `V` is EXACTLY the sum of the gaps of its own acts, at the states it comes to itself (well known).
* `price`: let `gap` bend by at most `b` in the act: `gap (m + w) ≤ gap m + slope ⬝ w + (b / 2) |w|²`. Then a departure of mean nought adds at most `(b / 2) E|w|²` to the gap of use at its own turn, and nothing more: the life loses at most the gaps of its use and `b / 2` times all its departures squared.

**Reading.** Later states are in `V`, so a departure is paid for once. `b` is how sharply what is still to come bends in the act, which may be larger than the bend of the return of one turn, but doesn't grow by there being more departures. Measure by the best way to live: by the worth of a poor one `b` can be huge (2e8 after 50 turns, by numbers, for no use at all where the body runs away). With `P = (b / 2) E|w|²` this is the price a turn that `BamdpPaidByDoubt` asks for. An agent needn't be told `b`: it is the bend of its own value of acts.

## Limits

* The gaps of use are at the states the life comes to, moved there by its departures, and departures can make them larger: beside the same use without departures these cost more than the bill where use is off its best (7 times, by numbers, for a chain of 4 with acts 30 % too strong).
* That `b` stays within bounds over the turns to go is asked for. In a body linear with a square return it is the bend of `r` and of the value to go, by the acts (by hand); where `V` has a cusp pointing up at the best state there is none, and the cost goes like the size of a departure and not its square. A break away from the best state, or one that comes of choosing the better of ways, does no such harm (by numbers).
* Weights and draws finite.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace PriceInBody

variable {X n Z S : Type} [Fintype n] [Fintype Z] [Fintype S]

/-- How to live for so many turns: an act of use, a departure for each draw, and what follows each draw and news. -/
inductive Life (n Z S : Type) : ℕ → Type
  | done : Life n Z S 0
  | turn {k : ℕ} (m : n → ℝ) (w : S → n → ℝ) (next : S → Z → Life n Z S k) : Life n Z S (k + 1)

variable (q : Z → ℝ) (p : S → ℝ) (r : X → (n → ℝ) → ℝ) (f : X → (n → ℝ) → Z → X) (V : ℕ → X → ℝ)

/-- What a life gets, in the mean. -/
def gets : ∀ {k}, Life n Z S k → X → ℝ
  | _, .done, _ => 0
  | _, .turn m w next, x => ∑ s, p s * (r x (m + w s) + ∑ z, q z * gets (next s z) (f x (m + w s) z))

/-- What an act falls short, with `k` turns to go after it. -/
def gap (k : ℕ) (x : X) (a : n → ℝ) : ℝ := V (k + 1) x - (r x a + ∑ z, q z * V k (f x a z))

/-- The gaps of all acts of a life. -/
def gaps : ∀ {k}, Life n Z S k → X → ℝ
  | _, .done, _ => 0
  | _, .turn (k := k) m w next, x => ∑ s, p s * (gap q r f V k x (m + w s) + ∑ z, q z * gaps (next s z) (f x (m + w s) z))

/-- The gaps of its use alone, at the states it comes to, and `b / 2` times its departures squared. -/
noncomputable def bill (b : ℝ) : ∀ {k}, Life n Z S k → X → ℝ
  | _, .done, _ => 0
  | _, .turn (k := k) m w next, x => gap q r f V k x m + b / 2 * ∑ s, p s * (w s ⬝ᵥ w s) + ∑ s, p s * ∑ z, q z * bill b (next s z) (f x (m + w s) z)

/-- Departures have mean nought. -/
def Even : ∀ {k}, Life n Z S k → Prop
  | _, .done => True
  | _, .turn _ w next => ∑ s, p s • w s = 0 ∧ ∀ s z, Even (next s z)

variable {q p r f V}

/-- **What a life loses is its gaps.** -/
theorem by_gaps (p1 : ∑ s, p s = 1) (V0 : ∀ x, V 0 x = 0) : ∀ {k} (g : Life n Z S k) (x : X), V k x - gets q p r f g x = gaps q p r f V g x
  | _, .done, x => by simp [gets, gaps, V0]
  | _, .turn (k := k) m w next, x => by
    have ih := fun s z => by_gaps p1 V0 (next s z) (f x (m + w s) z)
    simp only [gets, gaps, gap, ← ih]
    have e : ∀ s, p s * (V (k + 1) x - (r x (m + w s) + ∑ z, q z * V k (f x (m + w s) z)) + ∑ z, q z * (V k (f x (m + w s) z) - gets q p r f (next s z) (f x (m + w s) z)))
        = p s * V (k + 1) x - p s * (r x (m + w s) + ∑ z, q z * gets q p r f (next s z) (f x (m + w s) z)) := fun s => by
      simp only [mul_sub (q _), sum_sub_distrib]; ring
    simp only [e, sum_sub_distrib, ← sum_mul, p1, one_mul]

/-- **A departure is paid for once.** -/
theorem price (q0 : ∀ z, 0 ≤ q z) (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) (V0 : ∀ x, V 0 x = 0) {b : ℝ} (slope : ℕ → X → (n → ℝ) → n → ℝ)
    (bend : ∀ k x m w, gap q r f V k x (m + w) ≤ gap q r f V k x m + slope k x m ⬝ᵥ w + b / 2 * (w ⬝ᵥ w)) {k : ℕ} (g : Life n Z S k) (hg : Even p g) (x : X) :
    V k x - gets q p r f g x ≤ bill q p r f V b g x := by
  rw [by_gaps p1 V0]
  induction g generalizing x with
  | done => simp [gaps, bill]
  | turn m w next ih =>
    rename_i k
    obtain ⟨h0, h1⟩ := hg
    simp only [gaps, bill]
    have flat : ∑ s, p s * (slope k x m ⬝ᵥ w s) = 0 := by
      have : slope k x m ⬝ᵥ (∑ s, p s • w s) = 0 := by rw [h0, dotProduct_zero]
      rw [dotProduct_sum] at this
      simpa only [dotProduct_smul, smul_eq_mul] using this
    have each : ∀ s ∈ (univ : Finset S), p s * (gap q r f V k x (m + w s) + ∑ z, q z * gaps q p r f V (next s z) (f x (m + w s) z))
        ≤ p s * gap q r f V k x m + p s * (slope k x m ⬝ᵥ w s) + b / 2 * (p s * (w s ⬝ᵥ w s)) + p s * ∑ z, q z * bill q p r f V b (next s z) (f x (m + w s) z) := fun s _ => by
      have h := mul_le_mul_of_nonneg_left (add_le_add (bend k x m (w s)) (sum_le_sum fun z (_ : z ∈ (univ : Finset Z)) => mul_le_mul_of_nonneg_left (ih s z (h1 s z) (f x (m + w s) z)) (q0 z))) (p0 s)
      refine h.trans (le_of_eq ?_); ring
    refine (sum_le_sum each).trans (le_of_eq ?_)
    rw [sum_add_distrib, sum_add_distrib, sum_add_distrib, ← sum_mul, p1, flat, ← mul_sum]; ring

end PriceInBody
end Bamdp
#print axioms Bamdp.PriceInBody.by_gaps
#print axioms Bamdp.PriceInBody.price
