import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# A critic of the memory alone can be exact and give a good write no credit

A hidden bit `θ`. The agent first sees a fair key `K`, and writes one bit `m`: the key with chance `p`, a coin `J` of its own else. Later it sees `Y = K xor θ` and says `m xor Y`. It is paid 1 if that is `θ`.

* `worth`: to write the key is worth `1 / 2` more than to write the coin, by the return itself.
* `blind`: a critic of all that the agent then holds, `(m, Y)`, that is EXACTLY right in the mean for each of them, says the same after either write. The credit it gives the write is zero.
* `blind_before`: so does an exact critic of the bit `m`, before `Y` comes.
* `sees`: an exact critic that is also shown the key `K` that was there to be written gives the write all it is worth, `1 / 2`.

Why. A TD step gives the write the credit of what the critic says of the state after it. The state `m` doesn't tell whether it is the key or the coin, so the critic has to give their mean to both. It has no error left that it could see. That holds for whatever learns such a critic: how it is fitted, or how sure it is of it (as a Kalman filter on the same inputs would be), doesn't come in.

So where a memory is judged by its own critic, credit has to reach the write by the return that came after it, or by a critic that is shown, in training only, more of the record than the agent goes on with.

## Limits

* One example with two bits: it shows that this can fail, not how often it does. If the state after a write told all that matters of the record, nothing would be lost.
* About means that are known exactly. Nothing on the noise of a whole return, which is what one pays for not using a critic.
* The key is seen when it is written. Nothing on a write whose worth hangs on things never seen.
* Not new in kind, from memory and not looked up: TD fails where the state isn't Markov; critics that see more than the actor.
-/

open Finset
namespace Bamdp
namespace WriteCredit

/-- What chance settles: the hidden bit, the key, the coin, and whether the key is written. -/
abbrev Draw := Bool × Bool × Bool × Bool

variable (p : ℝ)

/-- The chance of a draw. -/
noncomputable def mass (x : Draw) : ℝ := (if x.2.2.2 then p else 1 - p) / 8
def bit (x : Draw) : Bool := if x.2.2.2 then x.2.1 else x.2.2.1
def later (x : Draw) : Bool := xor x.2.1 x.1
/-- One if `m xor Y` is the hidden bit. -/
def pay (x : Draw) : ℝ := if xor (bit x) (later x) = x.1 then 1 else 0

/-- `v` is exactly the mean of the pay for each thing that `z` can be. -/
def Exact {Z : Type*} [DecidableEq Z] (z : Draw → Z) (v : Z → ℝ) : Prop := ∀ c, ∑ x, (if z x = c then mass p x * (pay x - v c) else 0) = 0

/-- The mean of `f` when the write is `h`: `h = true` is the key. -/
noncomputable def after (h : Bool) (f : Draw → ℝ) : ℝ := (∑ a, ∑ b, ∑ c, f (a, b, c, h)) / 8

/-- By the return, the key is worth a half more. -/
theorem worth : after true pay - after false pay = 1 / 2 := by
  simp only [after, Fintype.sum_bool, pay, bit, later]; norm_num

variable {p}

/-- An exact critic of all the agent holds after the write says one thing. -/
lemma only {v : Bool × Bool → ℝ} (hv : Exact p (fun x => (bit x, later x)) v) (c : Bool × Bool) : v c = (1 + p) / 2 := by
  have h := hv c
  obtain ⟨m, y⟩ := c
  cases m <;> cases y <;> simp [Fintype.sum_prod_type, mass, pay, bit, later] at h <;> linarith

/-- **No credit**, from a critic with no error. -/
theorem blind {v : Bool × Bool → ℝ} (hv : Exact p (fun x => (bit x, later x)) v) : after true (fun x => v (bit x, later x)) - after false (fun x => v (bit x, later x)) = 0 := by
  simp only [after, only hv]; ring

/-- Nor before `Y` is seen. -/
theorem blind_before {v : Bool → ℝ} (hv : Exact p bit v) : after true (fun x => v (bit x)) - after false (fun x => v (bit x)) = 0 := by
  have s : ∀ c, v c = (1 + p) / 2 := fun c => by
    have h := hv c
    cases c <;> simp [Fintype.sum_prod_type, mass, pay, bit, later] at h <;> linarith
  simp only [after, s]; ring

/-- **All of it**, from an exact critic that is shown the key as well. -/
theorem sees (p0 : 0 < p) (p1 : p < 1) {v : Bool × Bool → ℝ} (hv : Exact p (fun x => (x.2.1, bit x)) v) : after true (fun x => v (x.2.1, bit x)) - after false (fun x => v (x.2.1, bit x)) = 1 / 2 := by
  have s : ∀ k m, v (k, m) = if m = k then 1 else 0 := fun k m => by
    have h := hv (k, m)
    cases k <;> cases m <;> simp [Fintype.sum_prod_type, mass, pay, bit, later] at h ⊢ <;>
      first | (rcases h with h | h <;> linarith) | nlinarith
  simp only [after, Fintype.sum_bool, s, bit]; norm_num

/-- Exact critics of the memory are there to be had. -/
theorem there_is : Exact p (fun x => (bit x, later x)) fun _ => (1 + p) / 2 := fun c => by
  obtain ⟨m, y⟩ := c
  cases m <;> cases y <;> simp [Fintype.sum_prod_type, mass, pay, bit, later] <;> ring

end WriteCredit
end Bamdp
#print axioms Bamdp.WriteCredit.worth
#print axioms Bamdp.WriteCredit.blind
#print axioms Bamdp.WriteCredit.blind_before
#print axioms Bamdp.WriteCredit.sees
#print axioms Bamdp.WriteCredit.there_is
