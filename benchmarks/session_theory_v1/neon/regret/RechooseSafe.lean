import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-! A life of `T` writes with codes shared by all moments. `m t k w`: mass with which the life AS
LIVED NOW holds code `k` while the hidden state is `w`, at moment `t`. `F t k w j w'`: known law of the
sight/hidden step under code `k`'s act, the sight being part of the target. `α t k w`: worth of going
on as before. The route is re-chosen; the claim: it never pays less than before. -/
namespace RechooseSafe
open Finset

variable {K W Y : Type*} [Fintype K] [Fintype W] [Fintype Y] [DecidableEq K]

/-- What the re-chosen life pays is exactly what the old one paid plus, over all writes as lived now,
the worth gained by each new route. `q t k y w`: mass now lived of (code, sight, hidden). -/
theorem exact_change (T : ℕ) (m : ℕ → K → W → ℝ) (q : ℕ → K → Y → W → ℝ)
    (r : K → W → ℝ) (L : K → W → Y → W → ℝ) (α : ℕ → K → W → ℝ)
    (old new : ℕ → K → Y → K)
    (hq : ∀ t k y w', q t k y w' = ∑ w, m t k w * L k w y w')
    (hm : ∀ t j w', m (t+1) j w' = ∑ k, ∑ y, if new t k y = j then q t k y w' else 0)
    (hα : ∀ t, t < T → ∀ k w,
      α t k w = r k w + ∑ y, ∑ w', L k w y w' * α (t+1) (old t k y) w')
    (hend : ∀ k w, α T k w = 0) :
    ∑ t ∈ range T, ∑ k, ∑ w, m t k w * r k w = ∑ k, ∑ w, m 0 k w * α 0 k w
      + ∑ t ∈ range T, (∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (new t k y) w'
        - ∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (old t k y) w') := by
  have key : ∀ t, t < T → ∑ k, ∑ w, m t k w * r k w
      = ∑ k, ∑ w, m t k w * α t k w - ∑ j, ∑ w', m (t+1) j w' * α (t+1) j w'
        + (∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (new t k y) w'
          - ∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (old t k y) w') := by
    intro t ht
    have e1 : ∑ k, ∑ w, m t k w * α t k w = ∑ k, ∑ w, m t k w * r k w
        + ∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (old t k y) w' := by
      rw [← sum_add_distrib]
      refine sum_congr rfl fun k _ => ?_
      simp_rw [hα t ht k, mul_add, sum_add_distrib, hq, sum_mul, mul_sum]
      congr 1
      rw [sum_comm]
      refine sum_congr rfl fun y _ => ?_
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => (mul_assoc _ _ _).symm
    have e2 : ∑ j, ∑ w', m (t+1) j w' * α (t+1) j w'
        = ∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (new t k y) w' := by
      simp_rw [hm, sum_mul, ite_mul, zero_mul]
      calc _ = ∑ j, ∑ k, ∑ y, ∑ w', (if new t k y = j then q t k y w' * α (t+1) j w' else 0) := by
            refine sum_congr rfl fun j _ => ?_
            rw [sum_comm]
            refine sum_congr rfl fun k _ => ?_
            rw [sum_comm]
        _ = _ := by
            rw [sum_comm]
            refine sum_congr rfl fun k _ => ?_
            rw [sum_comm]
            refine sum_congr rfl fun y _ => ?_
            rw [sum_comm]
            exact sum_congr rfl fun w' _ => by simp
    rw [e1, e2]; linarith
  have ind : ∀ n, n ≤ T → ∑ t ∈ range n, ∑ k, ∑ w, m t k w * r k w
      = ∑ k, ∑ w, m 0 k w * α 0 k w - ∑ k, ∑ w, m n k w * α n k w
      + ∑ t ∈ range n, (∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (new t k y) w'
        - ∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (old t k y) w') := by
    intro n
    induction n with
    | zero => intro _; simp
    | succ n ih =>
      intro h
      rw [sum_range_succ, sum_range_succ _ n, ih (by omega), key n (by omega)]; linarith
  have := ind T le_rfl
  simpa [hend] using this

/-- So a new rule, by moment or one for all moments, never pays less if in total it does not lower
the worth of the writes as lived now. -/
theorem never_worse (T : ℕ) (m : ℕ → K → W → ℝ) (q : ℕ → K → Y → W → ℝ)
    (r : K → W → ℝ) (L : K → W → Y → W → ℝ) (α : ℕ → K → W → ℝ)
    (old new : ℕ → K → Y → K)
    (hq : ∀ t k y w', q t k y w' = ∑ w, m t k w * L k w y w')
    (hm : ∀ t j w', m (t+1) j w' = ∑ k, ∑ y, if new t k y = j then q t k y w' else 0)
    (hα : ∀ t, t < T → ∀ k w,
      α t k w = r k w + ∑ y, ∑ w', L k w y w' * α (t+1) (old t k y) w')
    (hend : ∀ k w, α T k w = 0)
    (hbest : 0 ≤ ∑ t ∈ range T, (∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (new t k y) w'
        - ∑ k, ∑ y, ∑ w', q t k y w' * α (t+1) (old t k y) w')) :
    ∑ k, ∑ w, m 0 k w * α 0 k w ≤ ∑ t ∈ range T, ∑ k, ∑ w, m t k w * r k w := by
  rw [exact_change T m q r L α old new hq hm hα hend]; linarith

#print axioms exact_change
#print axioms never_worse
end RechooseSafe
