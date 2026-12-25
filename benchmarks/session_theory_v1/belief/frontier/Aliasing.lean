import Mathlib.Tactic
import Mathlib.Data.Fintype.Lattice

/-!
# With a lossy memory, solving Bellman's equation can miss the best agent that memory allows

Two decisions. The first leads to one of two situations, `next true` or `next false`, which the memory stores identically.
The only reward of size 1 is behind `true`; choosing `false` pays `ε` at once and nothing later.
`w` is how often the data under the shared memory came from situation `true`: it may be anything.
-/

namespace Aliasing

/-- Immediate reward of the first decision. -/
def first (ε : ℝ) (u : Bool) : ℝ := if u then 0 else ε
/-- Reward of the second decision `a` in situation `s`. -/
def second (s a : Bool) : ℝ := if s && a then 1 else 0
/-- What an agent really earns. Its second decision may use everything that happened. -/
def ret (ε : ℝ) (u : Bool) (a : Bool → Bool) : ℝ := first ε u + second u (a u)

/-- Action values at the shared memory: the exact regression of reward on (memory, action), at data mixture `w`. -/
def qSecond (w : ℝ) (a : Bool) : ℝ := w * second true a + (1 - w) * second false a
/-- Action values of the first decision: the exact Bellman backup through the memory. -/
def qFirst (ε w : ℝ) (u : Bool) : ℝ := first ε u + max (qSecond w true) (qSecond w false)

/-- Whatever the data, the exact Bellman solution on the memory makes the first decision that earns only `ε`,
whatever is then done. The agent `(true, always true)` needs no more memory and earns 1, the most ANY agent can earn. -/
theorem bellman_misses_frontier {ε : ℝ} (h0 : 0 < ε) (h1 : ε ≤ 1) :
    (∀ w u, (∀ u', qFirst ε w u' ≤ qFirst ε w u) → ∀ a, ret ε u a = ε) ∧
    ret ε true (fun _ => true) = 1 ∧ ∀ u a, ret ε u a ≤ 1 := by
  refine ⟨fun w u hu a => ?_, by simp [ret, first, second], fun u a => ?_⟩
  · cases u
    · simp [ret, first, second]
    · have := hu false
      simp only [qFirst, first] at this
      norm_num at this
      linarith
  · cases u <;> cases h : a true <;> simp [ret, first, second, h] <;> linarith

end Aliasing
#print axioms Aliasing.bellman_misses_frontier
