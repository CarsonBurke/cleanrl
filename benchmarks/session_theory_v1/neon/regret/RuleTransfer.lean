import Mathlib.Tactic

/-!
# How far the action values of one rule determine those of another

For a finite body use the sup norms on state values E and state-action
values F. Each Markov expectation P is linear and nonexpansive. A read
p turns action values into state values at each remaining length. It may
be a supplied rule, or a common nonlinear read such as a statewise maximum.

Compare two stationary bodies. A bound on their entire action values for
p, up to some length, controls their disagreement on another read q to
the extent that its continuation values lie in the affine span seen by p.
The zero-length continuation is available, so the span can include linear
combinations. A shift on which both transitions agree costs nothing.

This is an identification result conditional on the given inequalities.
Values at unvisited acts are not observations, and agreement of posterior
means alone need not imply agreement between the two underlying bodies.
-/

namespace RuleTransfer
noncomputable section
open Finset

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

structure Body (E F : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] where
  r : F
  P : E →ₗ[ℝ] F
  short : ∀ u, ‖P u‖ ≤ ‖u‖

structure Read (E F : Type*) [NormedAddCommGroup E] [NormedAddCommGroup F] where
  run : ℕ → F → E
  terminal : run 0 0 = 0
  short : ∀ j u v, ‖run j u - run j v‖ ≤ ‖u - v‖

variable (A B : Body E F) (p q : Read E F)

def Q : ℕ → F
  | 0 => 0
  | j+1 => A.r + A.P (p.run j (Q j))

def V (j : ℕ) : E := p.run j (Q A p j)

@[simp] theorem V_zero : V A p 0 = 0 := p.terminal
@[simp] theorem Q_one : Q A p 1 = A.r := by
  simp [Q, p.terminal]

/-- One common continuation u, two bodies. This map is affine in u. -/
def gap (u : E) : F := (A.r - B.r) + (A.P - B.P) u

theorem step (j : ℕ) :
    Q A p (j+1) - Q B p (j+1) =
      gap A B (V A p j) + B.P (V A p j - V B p j) := by
  change A.r + A.P (V A p j) - (B.r + B.P (V B p j)) = _
  rw [gap, LinearMap.sub_apply, map_sub]
  abel

/-- An old continuation is valuable as evidence because the reward and
movement enter its one-step image together. -/
theorem old_gap {j : ℕ} {e e' : ℝ}
    (now : ‖Q A p j - Q B p j‖ ≤ e)
    (later : ‖Q A p (j+1) - Q B p (j+1)‖ ≤ e') :
    ‖gap A B (V A p j)‖ ≤ e + e' := by
  have h : gap A B (V A p j) =
      (Q A p (j+1) - Q B p (j+1)) - B.P (V A p j - V B p j) := by
    rw [step, add_sub_cancel_right]
  rw [h]
  have hV : ‖V A p j - V B p j‖ ≤ e := (p.short j _ _).trans now
  exact (norm_sub_le _ _).trans
    ((add_le_add later ((B.short _).trans hV)).trans (add_comm e' e).le)

/-- Interpolate the affine one-step image. The shift z may be a
constant, or anything else that has the same image in both bodies. -/
theorem affine_gap (I : Finset ℕ) (c : ℕ → ℝ) (u z : E)
    (hc : ∑ i ∈ I, c i = 1) (hz : A.P z = B.P z) :
    gap A B u =
      (A.P - B.P) (u - (z + ∑ i ∈ I, c i • V A p i)) +
      ∑ i ∈ I, c i • gap A B (V A p i) := by
  have hz' : (A.P - B.P) z = 0 := sub_eq_zero.mpr hz
  simp only [gap, map_sub, map_add, hz', map_sum, map_smul, smul_add, sum_add_distrib,
    ← sum_smul, hc, one_smul]
  abel

theorem transfer_row {I : Finset ℕ} {c e : ℕ → ℝ} {u z : E} {ε : ℝ}
    (old : ∀ i ∈ I, ‖Q A p i - Q B p i‖ ≤ e i ∧
      ‖Q A p (i+1) - Q B p (i+1)‖ ≤ e (i+1))
    (hc : ∑ i ∈ I, c i = 1) (hz : A.P z = B.P z)
    (near : ‖u - (z + ∑ i ∈ I, c i • V A p i)‖ ≤ ε) :
    ‖gap A B u‖ ≤ 2 * ε + ∑ i ∈ I, |c i| * (e i + e (i+1)) := by
  rw [affine_gap A B p I c u z hc hz]
  apply (norm_add_le _ _).trans
  apply add_le_add
  · rw [LinearMap.sub_apply, two_mul]
    exact (norm_sub_le _ _).trans (add_le_add ((A.short _).trans near) ((B.short _).trans near))
  · refine (norm_sum_le _ _).trans (sum_le_sum fun i hi => ?_)
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left
      (old_gap A B p (old i hi).1 (old i hi).2) (abs_nonneg _)

/-- Only the first body's continuations have to admit the approximation. -/
theorem accumulated (H : ℕ) :
    ‖Q A q H - Q B q H‖ ≤ ∑ j ∈ range H, ‖gap A B (V A q j)‖ := by
  induction H with
  | zero => simp [Q]
  | succ j ih =>
    rw [step, sum_range_succ, add_comm (∑ i ∈ range j, _) _]
    exact (norm_add_le _ _).trans (add_le_add le_rfl
      ((B.short _).trans ((q.short j _ _).trans ih)))

/-- A stable transfer theorem at all lengths. A signed expansion incurs
its absolute coefficient weights. With a convex combination the total
weight is one. The ages in I need not reach the new horizon H. -/
theorem transfer {I : Finset ℕ} {H : ℕ} {e ε : ℕ → ℝ}
    {c : ℕ → ℕ → ℝ} {z : ℕ → E}
    (old : ∀ i ∈ I, ‖Q A p i - Q B p i‖ ≤ e i ∧
      ‖Q A p (i+1) - Q B p (i+1)‖ ≤ e (i+1))
    (hc : ∀ j < H, ∑ i ∈ I, c j i = 1)
    (hz : ∀ j < H, A.P (z j) = B.P (z j))
    (near : ∀ j < H, ‖V A q j - (z j + ∑ i ∈ I, c j i • V A p i)‖ ≤ ε j) :
    ‖Q A q H - Q B q H‖ ≤
      ∑ j ∈ range H, (2 * ε j + ∑ i ∈ I, |c j i| * (e i + e (i+1))) := by
  refine (accumulated A B q H).trans (sum_le_sum fun j hj => ?_)
  have lt := mem_range.mp hj
  exact transfer_row A B p old (hc j lt) (hz j lt) (near j lt)

/-- Exact signatures leave only approximation error. -/
theorem exact_signatures {I : Finset ℕ} {H : ℕ} {ε : ℕ → ℝ}
    {c : ℕ → ℕ → ℝ} {z : ℕ → E}
    (old : ∀ i ∈ I, Q A p i = Q B p i ∧ Q A p (i+1) = Q B p (i+1))
    (hc : ∀ j < H, ∑ i ∈ I, c j i = 1)
    (hz : ∀ j < H, A.P (z j) = B.P (z j))
    (near : ∀ j < H, ‖V A q j - (z j + ∑ i ∈ I, c j i • V A p i)‖ ≤ ε j) :
    ‖Q A q H - Q B q H‖ ≤ 2 * ∑ j ∈ range H, ε j := by
  have h := transfer A B p q (e := fun _ => 0)
    (fun i hi => by simp [(old i hi).1, (old i hi).2]) hc hz near
  simpa only [zero_add, mul_zero, sum_const_zero, add_zero, mul_sum] using h

/-- Approximate old signatures suffice when no cancellation is needed. -/
theorem convex_transfer {I : Finset ℕ} {H : ℕ} {δ : ℝ} {ε : ℕ → ℝ}
    {c : ℕ → ℕ → ℝ} {z : ℕ → E}
    (old : ∀ i ∈ I, ‖Q A p i - Q B p i‖ ≤ δ ∧ ‖Q A p (i+1) - Q B p (i+1)‖ ≤ δ)
    (hc : ∀ j < H, ∑ i ∈ I, c j i = 1)
    (pos : ∀ j < H, ∀ i ∈ I, 0 ≤ c j i)
    (hz : ∀ j < H, A.P (z j) = B.P (z j))
    (near : ∀ j < H, ‖V A q j - (z j + ∑ i ∈ I, c j i • V A p i)‖ ≤ ε j) :
    ‖Q A q H - Q B q H‖ ≤ 2 * ∑ j ∈ range H, (ε j + δ) := by
  rw [mul_sum]
  refine (transfer A B p q (e := fun _ => δ) old hc hz near).trans
    (sum_le_sum fun j hj => ?_)
  have lt := mem_range.mp hj
  have h : ∑ i ∈ I, |c j i| = 1 :=
    (sum_congr rfl (fun i hi => abs_of_nonneg (pos j lt i hi))).trans (hc j lt)
  rw [← sum_mul, h]
  exact le_of_eq (by ring)

/-- Exact converse for two specified bodies. Their action values agree
through H precisely when the one-step images of the first body's
continuations agree before H. -/
theorem same_iff (H : ℕ) :
    (∀ j ≤ H, Q A p j = Q B p j) ↔ (∀ j < H, gap A B (V A p j) = 0) := by
  constructor
  · intro same j hj
    have v : V A p j = V B p j := by rw [V, V, same j hj.le]
    have s := step A B p j
    rw [same (j+1) hj, v, sub_self, sub_self, map_zero, add_zero] at s
    exact v.symm ▸ s.symm
  · intro same j hj
    induction j with
    | zero => rfl
    | succ j ih =>
      have v : V A p j = V B p j := by rw [V, V, ih (by omega)]
      apply sub_eq_zero.mp
      rw [step, same j hj, v, sub_self, map_zero, add_zero]

/-- At the first disagreement no propagation estimate is necessary.
This works also for a nonlinear continuation read. -/
theorem first_gap {j : ℕ} (earlier : ∀ i < j, gap A B (V A q i) = 0) :
    Q A q (j+1) - Q B q (j+1) = gap A B (V A q j) := by
  have v : V A q j = V B q j := by
    rw [V, V, (same_iff A B q j).mpr earlier j le_rfl]
  rw [step, v, sub_self, map_zero, add_zero]

end
end RuleTransfer

#print axioms RuleTransfer.step
#print axioms RuleTransfer.old_gap
#print axioms RuleTransfer.affine_gap
#print axioms RuleTransfer.transfer_row
#print axioms RuleTransfer.accumulated
#print axioms RuleTransfer.transfer
#print axioms RuleTransfer.exact_signatures
#print axioms RuleTransfer.convex_transfer
#print axioms RuleTransfer.same_iff
#print axioms RuleTransfer.first_gap
