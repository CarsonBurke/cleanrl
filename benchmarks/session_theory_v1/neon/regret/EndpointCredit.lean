import MemoryBill

/-!
# Credit grouped by its endpoint on one changing course

Use the same eventual quantity u for every comparison in a block. The
two observations at each time are the pre-command and post-command
histories. No stationarity, independence or repeating memory is needed.

In the second identity z is the predictable trace used to correct the
level, Y its cumulative sum and L the short trace. With geometric weights,
L + Y is the entire prefix score.
-/

namespace EndpointCredit
noncomputable section
open Finset MemoryBill
variable {Ω H A : Type*} [Fintype Ω] {p : Ω → ℝ}

/-- Over the block, predicting a fixed endpoint improves by the command
part plus the landing part, with equality. Arbitrary initial histories. -/
theorem split (hp : ∀ i, 0 ≤ p i) (u : Ω → ℝ) (n : ℕ)
    (x : ℕ → Ω → H) (a : ℕ → Ω → A)
    (hx : ∀ t < n, ∀ i j, a t i = a t j → x t i = x t j)
    (ha : ∀ t < n, ∀ i j, x (t+1) i = x (t+1) j → a t i = a t j) :
    let m := fun t => mean p u (x t)
    let b := fun t => mean p u (a t)
    (∑ t ∈ range n, cost p (b t) (m t)) +
      (∑ t ∈ range n, cost p (m (t+1)) (b t)) + cost p u (m n) = cost p u (m 0) := by
  intro m b
  have step (t : ℕ) (ht : t ∈ range n) :
      cost p (b t) (m t) + cost p (m (t+1)) (b t) =
        cost p u (m t) - cost p u (m (t+1)) := by
    have v : visible (a t) (m t) :=
      fun i j h => visible_mean p u _ _ _ (hx t (mem_range.mp ht) i j h)
    have w : visible (x (t+1)) (b t) :=
      fun i j h => visible_mean p u _ _ _ (ha t (mem_range.mp ht) i j h)
    have h₁ : cost p u (m t) = cost p u (b t) + cost p (b t) (m t) := projection hp u v
    have h₂ : cost p u (b t) = cost p u (m (t+1)) + cost p (m (t+1)) (b t) :=
      projection hp u w
    linarith only [h₁, h₂]
  rw [← sum_add_distrib, sum_congr rfl step, sum_range_sub' (fun t => cost p u (m t))]
  ring

/-- The cumulative instrument is exactly regression against suffixes.
The end term remains explicit when the record stops early. -/
theorem summation (z U : ℕ → ℝ) (n : ℕ) :
    ∑ j ∈ range n, (∑ i ∈ range (j+1), z i) * (U j - U (j+1)) =
      (∑ j ∈ range n, z j * U j) - (∑ j ∈ range n, z j) * U n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih, sum_range_succ, sum_range_succ]
    ring

/-- One coordinate of an exact least-squares end correction on this tape
gives exactly the longer trace, even if the data matrix is singular. -/
theorem full_trace (z U V c L : ℕ → ℝ) (n : ℕ)
    (anchor : U n = V n)
    (fit : ∑ j ∈ range n, z j * (U j - V j - c j) = 0) :
    let d := fun j => U j - U (j+1) + V (j+1) - V j
    (∑ j ∈ range n, L j * d j) + (∑ j ∈ range n, z j * c j) =
      ∑ j ∈ range n, (L j + ∑ i ∈ range (j+1), z i) * d j := by
  intro d
  have eq (j : ℕ) : d j = (U j - V j) - (U (j+1) - V (j+1)) := by unfold d; ring
  simp_rw [eq, add_mul, sum_add_distrib]
  rw [summation z (fun j => U j - V j) n, anchor, sub_self, mul_zero, sub_zero]
  simp only [mul_sub, sum_sub_distrib] at fit ⊢
  linarith only [fit]

end
end EndpointCredit

#print axioms EndpointCredit.split
#print axioms EndpointCredit.summation
#print axioms EndpointCredit.full_trace
