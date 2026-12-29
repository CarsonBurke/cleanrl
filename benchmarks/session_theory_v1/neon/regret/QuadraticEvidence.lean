import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# How much can later writes earn on repeated quadratic decisions?

Use coordinates in which the fixed positive definite cost of an act is
half its squared norm. For cost matrix H these are H^(1/2) u and the
slope is H^(-1/2) θ. A belief records the mean and the trace of the
covariance in those coordinates. Regret relative to knowing the slope
is half the sum of that trace and squared distance from the mean.

The course is supplied. A forecast may be the posterior after one write
or after any number of writes. Only two tower identities are required.
The law of observations may depend on the earlier commands, so different
courses need not learn at the same rate.

The life theorem uses T = n+1 decisions. At decision zero both courses
issue u. The comparison is with freezing u for the next n decisions.
No assumption that the commands follow the posterior mean is needed.
-/

open Finset
open scoped RealInnerProductSpace

namespace QuadraticEvidence
noncomputable section

variable {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype ι]

structure Belief (E : Type*) where
  m : E
  P : ℝ
  nn : 0 ≤ P

def rate (u m : E) : ℝ := ⟪u, m⟫ - ‖u‖^2 / 2

def bill (b : Belief E) (u : E) : ℝ := b.P + ‖u - b.m‖^2

def moment (b : Belief E) : ℝ := b.P + ‖b.m‖^2

omit [InnerProductSpace ℝ E] in
theorem bill_nonneg (b : Belief E) (u : E) : 0 ≤ bill b u :=
  add_nonneg b.nn (sq_nonneg _)

theorem regret (b : Belief E) (u : E) :
    moment b / 2 - rate u b.m = bill b u / 2 := by
  rw [moment, rate, bill, norm_sub_sq_real]
  ring

structure Update (b : Belief E) (ι : Type*) [Fintype ι] where
  w : ι → ℝ
  child : ι → Belief E
  nn : ∀ i, 0 ≤ w i
  mass : ∑ i, w i = 1
  mean : ∑ i, w i • (child i).m = b.m
  second : ∑ i, w i * moment (child i) = moment b

namespace Update
variable {b : Belief E} (D : Update b ι)

/-- The conditional mean of the frozen command stays put. -/
theorem frozen (u : E) :
    ∑ i, D.w i * rate u (D.child i).m = rate u b.m := by
  have m := congrArg (fun v : E => ⟪u, v⟫) D.mean
  simp only [inner_sum, real_inner_smul_right] at m
  simp only [rate, mul_sub, sum_sub_distrib, ← sum_mul, D.mass, one_mul, m]

def left (v : ι → E) : ℝ := ∑ i, D.w i * bill (D.child i) (v i)

theorem left_nn (v : ι → E) : 0 ≤ D.left v :=
  sum_nonneg fun i _ => mul_nonneg (D.nn i) (bill_nonneg ..)

theorem after_rate (v : ι → E) :
    ∑ i, D.w i * rate (v i) (D.child i).m = (moment b - D.left v) / 2 := by
  rw [left, ← D.second, ← sum_sub_distrib, sum_div]
  refine sum_congr rfl fun i _ => ?_
  linarith [congrArg (fun y : ℝ => D.w i * y) (regret (D.child i) (v i))]

/-- Advantage of handing over, evaluated with the same new knowledge
for both the old command and the updated command. -/
def handover (u : E) (v : ι → E) : ℝ :=
  ∑ i, D.w i * (rate (v i) (D.child i).m - rate u (D.child i).m)

theorem handover_eq (u : E) (v : ι → E) :
    D.handover u v = (bill b u - D.left v) / 2 := by
  simp only [handover, mul_sub, sum_sub_distrib, D.frozen, D.after_rate]
  linarith [regret b u]

theorem tracked :
    D.handover b.m (fun i => (D.child i).m) =
      (b.P - ∑ i, D.w i * (D.child i).P) / 2 := by
  simp [D.handover_eq, bill, left]

theorem motion :
    ∑ i, D.w i * ‖(D.child i).m - b.m‖^2 = b.P - ∑ i, D.w i * (D.child i).P := by
  have cost (m n : E) : rate n n - rate m n = ‖n - m‖^2 / 2 := by
    rw [norm_sub_sq_real, real_inner_comm m n]
    simp only [rate, real_inner_self_eq_norm_sq]
    ring
  have h := D.tracked
  simp only [handover, cost, ← mul_div_assoc, ← sum_div] at h
  linarith

end Update

variable {b : Belief E} (L : ℕ → Update b ι) (u : E) (v : ℕ → ι → E)

/-- L i is the distribution of the learner's belief at future decision
i+1, given the current history. The command v may depend on which child
was reached. No independence across decisions is assumed. -/
def gain (n : ℕ) : ℝ := ∑ i ∈ range n, (L i).handover u (v i)

theorem gain_eq (n : ℕ) :
    gain L u v n =
      (n * bill b u - ∑ i ∈ range n, (L i).left (v i)) / 2 := by
  simp only [gain, Update.handover_eq, ← sum_div, sum_sub_distrib, sum_const,
    card_range, nsmul_eq_mul]

theorem gain_bound (n : ℕ) : gain L u v n ≤ n * bill b u / 2 := by
  rw [gain_eq]
  have : 0 ≤ ∑ i ∈ range n, (L i).left (v i) :=
    sum_nonneg fun i _ => (L i).left_nn _
  linarith

theorem gain_equality (n : ℕ) :
    gain L u v n = n * bill b u / 2 ↔
      ∀ i < n, (L i).left (v i) = 0 := by
  rw [gain_eq]
  have h : (∑ i ∈ range n, (L i).left (v i)) = 0 ↔
      ∀ i < n, (L i).left (v i) = 0 := by
    rw [sum_eq_zero_iff_of_nonneg (fun i _ => (L i).left_nn (v i))]
    simp
  rw [← h]
  constructor <;> intro <;> linarith

theorem gain_bound_tracked (n : ℕ) :
    gain L b.m v n ≤ n * b.P / 2 := by
  simpa [bill] using gain_bound L b.m v n

/-- When the given commands track the posterior mean, the entire gain
is half the sum of the expected squared moves from the current mean. -/
theorem gain_motion (n : ℕ) :
    gain L b.m (fun i w => ((L i).child w).m) n =
      (∑ i ∈ range n, ∑ w, (L i).w w * ‖((L i).child w).m - b.m‖^2) / 2 := by
  rw [gain, sum_div]
  exact sum_congr rfl fun i _ => by rw [Update.motion, Update.tracked]

/-- A pathwise version of the movement check. A fixed set of repeated
linear questions can be folded into the choice of m before the test. -/
theorem movement_test (m : ℕ → E) (n : ℕ) :
    ‖m n - m 0‖^2 - ∑ i ∈ range n, ‖m (i+1) - m i‖^2 =
      2 * ∑ i ∈ range n, ⟪m i - m 0, m (i+1) - m i⟫ := by
  induction n with
  | zero => simp
  | succ n ih =>
    have add : (m n - m 0) + (m (n+1) - m n) = m (n+1) - m 0 := by abel
    have sq := norm_add_sq_real (m n - m 0) (m (n+1) - m n)
    rw [add] at sq
    rw [sum_range_succ, sum_range_succ]
    linarith

/-- Each summand on the right above has conditional mean zero, with the
first factor fixed before seeing the update. -/
theorem predictable (D : Update b ι) (z : E) :
    ∑ i, D.w i * ⟪z, (D.child i).m - b.m⟫ = 0 := by
  have h := congrArg (fun v : E => ⟪z, v⟫) D.mean
  simp only [inner_sum, real_inner_smul_right] at h
  rw [show (∑ i, D.w i * ⟪z, (D.child i).m - b.m⟫) =
      ∑ i, (D.w i * ⟪z, (D.child i).m⟫ - D.w i * ⟪z, b.m⟫) from
        sum_congr rfl (fun i _ => by rw [inner_sub_right, mul_sub])]
  rw [sum_sub_distrib, h, ← sum_mul, D.mass, one_mul, sub_self]

end
end QuadraticEvidence

#print axioms QuadraticEvidence.regret
#print axioms QuadraticEvidence.Update.handover_eq
#print axioms QuadraticEvidence.Update.motion
#print axioms QuadraticEvidence.gain_eq
#print axioms QuadraticEvidence.gain_bound
#print axioms QuadraticEvidence.gain_equality
#print axioms QuadraticEvidence.gain_bound_tracked
#print axioms QuadraticEvidence.gain_motion
#print axioms QuadraticEvidence.movement_test
#print axioms QuadraticEvidence.predictable
