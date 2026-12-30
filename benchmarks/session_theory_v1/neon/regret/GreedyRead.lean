import SmallMemoryPay

/-!
Algebra for a greedy read on a moving record. The true score in the
first comparison includes full continuation from the fine landing.
-/
namespace GreedyRead
open Finset
noncomputable section

/-- Scores at the reference and issued acts, respectively. The residual
continuation has range L across those acts. -/
theorem act (q b qhat bhat r s p t f g er ep L : ℝ)
    (left : q = qhat+r+p+f) (right : b = bhat+s+t+g)
    (greedy : qhat ≤ bhat)
    (reward1 : r ≤ er) (reward2 : -er ≤ s)
    (landing1 : p ≤ ep) (landing2 : -ep ≤ t)
    (continuation : f-g ≤ L) :
    q-b ≤ 2*er+2*ep+L := by linarith

/-- Summation with 304 as the course premise. -/
theorem bill (n : ℕ) (V R : ℝ) (loss write bound : ℕ → ℝ)
    (course : V-R = (∑ t ∈ range n, loss t) + ∑ t ∈ range n, write t)
    (estimate : ∀ t < n, loss t ≤ bound t) :
    V-R ≤ ∑ t ∈ range n, (write t+bound t) := by
  rw [course, add_comm, sum_add_distrib]
  exact add_le_add le_rfl (sum_le_sum fun i hi => estimate i (mem_range.mp hi))

/-- oldAtNew is the score of the outgoing maximizer on the new data. -/
theorem switches (n : ℕ) (v oldAtNew : ℕ → ℝ) :
    (∑ t ∈ range n, (v (t+1)-oldAtNew t)) =
    v n-v 0 - ∑ t ∈ range n, (oldAtNew t-v t) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, ih]
    ring

/-- Given a bound on the change of each action score, the sum of the
two margins at a switch is at most twice that bound. -/
theorem margins (oldA oldB newA newB c : ℝ)
    (drop : oldA-newA ≤ c) (rise : newB-oldB ≤ c) :
    (oldA-oldB)+(newB-newA) ≤ 2*c := by linarith

/-- One step of the two-phase zero-report recurrence for unnormalized
posterior masses, including the strict crossing in each direction. -/
theorem alternating (q : ℝ) (pos : 0 < q) :
    2*q < 3*q ∧ 3*q*(1/4) < 2*q*(1/2) ∧
    2*q*(1/2)*(1/4) = 2*(q/8) ∧ 3*q*(1/4)*(1/2) = 3*(q/8) ∧
    0 < q/8 := by
  constructor
  · linarith
  constructor
  · linarith
  constructor
  · ring
  constructor
  · ring
  · linarith

/-- Fine minus coarse value over a common course. If there is no
further erasure, the difference is a sum of differences of act gaps. -/
theorem later (n : ℕ) (fine coarse af ac pay : ℕ → ℝ)
    (f : ∀ t < n, fine t = pay t + fine (t+1) + af t)
    (c : ∀ t < n, coarse t = pay t + coarse (t+1) + ac t) :
    fine 0 - coarse 0 =
      (∑ t ∈ range n, (af t-ac t)) + (fine n - coarse n) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have prev := ih (fun t ht => f t (Nat.lt_succ_of_lt ht))
      (fun t ht => c t (Nat.lt_succ_of_lt ht))
    rw [sum_range_succ]
    linarith only [prev, f n (Nat.lt_succ_self n), c n (Nat.lt_succ_self n)]

/-- Two scores (0,d). A winning positive act loses only a negative
margin under the fine comparison, and conversely. -/
theorem edge (d : ℝ) :
    max 0 d - d = max 0 (-d) ∧ max 0 d - 0 = max 0 d := by
  rcases le_total 0 d with h | h
  · rw [max_eq_right h, max_eq_left (neg_nonpos.mpr h)]
    constructor <;> ring
  · rw [max_eq_left h, max_eq_right (neg_nonneg.mpr h)]
    constructor <;> ring

/-- Conditional on a single coarse cell, d is the fine margin of the
positive act and m the coarse margin. The Jensen gap is exactly the
fine margin lost by the coarse winner, including a fixed convention at 0. -/
theorem flip_price {I : Type*} [Fintype I] (w d : I → ℝ) (m : ℝ)
    (honest : ∑ i, w i*d i = m) :
    (∑ i, w i*max 0 (d i)) - max 0 m =
      if 0 ≤ m then ∑ i, w i*max 0 (-d i) else ∑ i, w i*max 0 (d i) := by
  by_cases hm : 0 ≤ m
  · rw [ite_eq_left hm, max_eq_right hm, ← honest, ← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [← mul_sub, (edge (d i)).1]
  · rw [ite_eq_right hm, max_eq_left (le_of_not_ge hm), sub_zero]

/-- Split one write between the current coarse choice and the right
to remember the fine distinction after it. -/
theorem continuation {I : Type*} [Fintype I] (w best same : I → ℝ)
    (coarse : ℝ) (pos : ∀ i, 0 ≤ w i) (wins : ∀ i, same i ≤ best i)
    (retention : coarse ≤ ∑ i, w i*same i) :
    (∑ i, w i*best i) - coarse =
      (∑ i, w i*(best i-same i)) + ((∑ i, w i*same i) - coarse) ∧
    0 ≤ ∑ i, w i*(best i-same i) ∧
    0 ≤ (∑ i, w i*same i) - coarse := by
  refine ⟨?_, ?_, sub_nonneg.mpr retention⟩
  · simp only [mul_sub, sum_sub_distrib]
    ring
  · exact sum_nonneg fun i _ => mul_nonneg (pos i) (sub_nonneg.mpr (wins i))

/-- The probability of a positive hidden sign is 1/4+p/2. -/
theorem random_pay (p : ℝ) :
    p*(1-(1/4+p/2))+(1-p)*(1/4+p/2)+p/4 =
      41/64 - (p-5/8)^2 := by ring

theorem endpoints :
    (41:ℝ)/64 - (0-5/8)^2 = 1/4 ∧
    (41:ℝ)/64 - (1-5/8)^2 = 1/2 ∧
    (41:ℝ)/64 - 1/2 = 9/64 := by norm_num

theorem old_bias :
    (1:ℝ)/4 / (1+1/4) = 1/5 ∧
    ((3:ℝ)/4-1/4)/(1+3/4) = 2/7 ∧
    (2:ℝ)/7-1/4*(5/7) = 3/28 := by norm_num

end
end GreedyRead
