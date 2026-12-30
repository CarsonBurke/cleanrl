import Mathlib.Tactic

/-!
# One row of pay can answer several earlier forecasts

Indexes start from zero. The trace is the input sum including the current row.
The first three identities apply to vectors and matrices, including a changing
read whose intermediate predictions cancel. The final results concern scalar
scores and the outer-product analogue in one direction.
-/

open Finset

namespace PayPrefix

noncomputable section

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

def past (z : ℕ → E) (n : ℕ) : E := ∑ j ∈ range n, z j

def payoff (r : ℕ → ℝ) (n i : ℕ) : ℝ := ∑ j ∈ Ico i n, r j

/-- A moving read leaves exactly one endpoint term on an unfinished prefix. -/
theorem moving (r q : ℕ → ℝ) (z : ℕ → E) (n : ℕ) :
    (∑ i ∈ range n, (q i • z i + (r i + q (i+1) - q i) • past z (i+1))) =
      (∑ i ∈ range n, r i • past z (i+1)) + q n • past z n := by
  calc
    _ = ∑ i ∈ range n, (r i • past z (i+1) +
        (q (i+1) • past z (i+1) - q i • past z i)) := by
      refine sum_congr rfl fun i _ => ?_
      simp only [past, sum_range_succ]
      module
    _ = _ := by
      rw [sum_add_distrib, sum_range_sub (fun i => q i • past z i) n]
      simp [past]

theorem paid_step (r : ℕ → ℝ) {i n : ℕ} (hi : i < n) :
    r i + payoff r n (i+1) = payoff r n i := by
  unfold payoff
  rw [sum_Ico_eq_sub r hi, sum_Ico_eq_sub r hi.le, sum_range_succ]
  ring

/-- There is no later label in the right-hand sum. -/
theorem forward (r : ℕ → ℝ) (z : ℕ → E) (n : ℕ) :
    (∑ i ∈ range n, payoff r n i • z i) = ∑ i ∈ range n, r i • past z (i+1) := by
  have h := moving r (payoff r n) z n
  have hz : payoff r n n = 0 := by simp [payoff]
  rw [hz, zero_smul, add_zero] at h
  rw [← h]
  refine sum_congr rfl fun i hi => ?_
  rw [paid_step r (mem_range.mp hi), sub_self, zero_smul, add_zero]

theorem self_read (r q : ℕ → ℝ) (z : ℕ → E) (n : ℕ) (h : q n = 0) :
    (∑ i ∈ range n, (q i • z i + (r i + q (i+1) - q i) • past z (i+1))) =
      ∑ i ∈ range n, payoff r n i • z i := by
  rw [moving, forward, h, zero_smul, add_zero]

/-- Two reads can be compared exactly using only the running sums of their issues. -/
theorem score (r f : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ range n, ((payoff r n i - f i)^2 - (payoff r n i)^2) / 2) =
      ∑ i ∈ range n, ((f i)^2/2 - r i * past f (i+1)) := by
  calc
    _ = ∑ i ∈ range n, ((f i)^2/2 - payoff r n i • f i) := by
      refine sum_congr rfl fun i _ => ?_
      simp only [smul_eq_mul]
      ring
    _ = _ := by
      rw [sum_sub_distrib, forward, sum_sub_distrib]
      simp only [smul_eq_mul]

theorem use_count (r : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ range n, payoff r n i) = ∑ j ∈ range n, (j+1:ℝ) * r j := by
  have h := forward r (fun _ => (1:ℝ)) n
  simpa [past, mul_comm] using h

/-- Adding each new pay changes the energy of all earlier suffixes. The
cross terms cannot in general be reconstructed just from the elapsed count. -/
theorem energy (r : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ range n, (payoff r n i)^2) =
      ∑ j ∈ range n, ((j+1:ℝ) * (r j)^2 + 2 * r j * ∑ i ∈ range j, (i+1:ℝ) * r i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ (f := fun j : ℕ =>
      (j+1:ℝ) * (r j)^2 + 2 * r j * ∑ i ∈ range j, (i+1:ℝ) * r i)]
    have h : (∑ i ∈ range n, payoff r (n+1) i ^ 2) =
        (∑ i ∈ range n, payoff r n i ^ 2) +
        2 * r n * (∑ i ∈ range n, payoff r n i) + n * (r n)^2 := by
      calc
        _ = ∑ i ∈ range n, (payoff r n i ^ 2 + 2 * r n * payoff r n i + (r n)^2) := by
          refine sum_congr rfl fun i hi => ?_
          simp only [payoff, sum_Ico_succ_top (mem_range.mp hi).le]
          ring
        _ = _ := by
          rw [sum_add_distrib, sum_add_distrib, ← mul_sum]
          simp
    have hend : payoff r (n+1) n = r n := by simp [payoff]
    rw [h, hend, ih, use_count]
    ring

end

end PayPrefix

#print axioms PayPrefix.moving
#print axioms PayPrefix.paid_step
#print axioms PayPrefix.forward
#print axioms PayPrefix.self_read
#print axioms PayPrefix.score
#print axioms PayPrefix.use_count
#print axioms PayPrefix.energy
