import RateCostClosure

/-!
# Reuse when a write redirects later learning

P acts on the whole state of the supplied learner, including its memory and any
retained physical state. A "free" write leaves the same L paid uses still to
come. This is a comparison of two specified initial laws. It does not supply an
additional real turn. At a reset the two states can have the same physical law.
Within a walk the comparison usually also includes a change of physical state.

An ordinary extra write telescopes even when it changes where every later row
comes from. A different first write costs one likelihood ratio. Its dependence
on the later course is real and can reverse the sign.
-/

open Finset
namespace RateCostClosure.Write
noncomputable section
variable {S O : Type*} [Fintype O] (M : Write S O)

/-- Total conditional mean of a state read over the L uses, starting now. -/
def totalRead (f : S → ℝ) (L : ℕ) : S → ℝ :=
  ∑ j ∈ range L, M.ahead f j

theorem totalRead_apply (f : S → ℝ) (L : ℕ) (s : S) :
    M.totalRead f L s = ∑ j ∈ range L, M.ahead f j s := by
  simp only [totalRead, Finset.sum_apply]

theorem totalRead_pay (L : ℕ) :
    M.totalRead M.b L = M.paid L := by
  induction L with
  | zero => simp [totalRead, paid]
  | succ L ih =>
    rw [paid_increment, ← ih]
    exact Finset.sum_range_succ _ L

/-- Starting one ordinary write ahead only changes the endpoints. -/
theorem ordinary_shift (f : S → ℝ) (L : ℕ) :
    M.P (M.totalRead f L) - M.totalRead f L = M.ahead f L - f := by
  simp only [totalRead, map_sum]
  rw [← sum_sub_distrib]
  exact Finset.sum_range_sub (M.ahead f) L

theorem ordinary_pay (L : ℕ) (s : S) :
    M.P (M.paid L) s - M.paid L s = M.ahead M.b L s - M.b s := by
  rw [← totalRead_pay]
  exact congrFun (M.ordinary_shift M.b L) s

/-- Saving in a nonnegative loss read v, without any fixed-information assumption. -/
def saving (v : S → ℝ) (L : ℕ) (s : S) :=
  M.totalRead v L s - M.P (M.totalRead v L) s

theorem ordinary_saving (v : S → ℝ) (L : ℕ) (s : S) :
    M.saving v L s = v s - M.ahead v L s := by
  have h := congrFun (M.ordinary_shift v L) s
  simp only [Pi.sub_apply] at h
  unfold saving
  linarith

/-- A harmonic told rate lets one turn a reduction of risk into real pay. -/
theorem saving_is_pay (v told : S → ℝ) (hb : M.b = told - v) (ht : M.P told = told)
    (L : ℕ) (s : S) :
    M.P (M.paid L) s - M.paid L s = M.saving v L s := by
  have he : M.ahead told L = told := by
    induction L with
    | zero => rfl
    | succ L ih => rw [ahead, ih, ht]
  rw [ordinary_pay, hb, ahead_sub, he, ordinary_saving]
  simp only [Pi.sub_apply]
  ring

/-- Effective reuse in units of the actual first-period reduction.
    A positive first-period reduction is required for this interpretation. -/
def uses (v : S → ℝ) (L : ℕ) (s : S) :=
  M.saving v L s / (v s - M.P v s)

theorem uses_range (v : S → ℝ) (hv : 0 ≤ v) (hm : M.P v ≤ v)
    (L : ℕ) (s : S) (hs : 0 < v s - M.P v s) :
    1 ≤ M.uses v (L+1) s ∧ M.uses v (L+1) s ≤ v s / (v s - M.P v s) := by
  have hall : ∀ i, 0 ≤ M.ahead v i ∧ M.ahead v i ≤ v := by
    intro i
    induction i with
    | zero => exact ⟨hv, le_rfl⟩
    | succ k ih =>
      have hp := M.P_mono ih.1
      rw [map_zero] at hp
      exact ⟨hp, (M.P_mono ih.2).trans hm⟩
  have hlo : M.ahead v (L+1) s ≤ M.P v s := M.P_mono (hall L).2 s
  have hhi : 0 ≤ M.ahead v (L+1) s := (hall (L+1)).1 s
  rw [uses, ordinary_saving]
  exact ⟨(one_le_div hs).mpr (sub_le_sub_left hlo _),
    div_le_div_of_nonneg_right (sub_le_self _ hhi) hs.le⟩

/-- E[ v_j ζ_j ] / E[v_j] is the relevant average fractional reduction.
    When the denominator vanishes, the remaining risk is already zero. -/
def fraction (v : S → ℝ) (j : ℕ) (s : S) :=
  M.ahead (v - M.P v) j s / M.ahead v j s

lemma ahead_shift (f : S → ℝ) (j : ℕ) :
    M.ahead (M.P f) j = M.ahead f (j+1) := by
  induction j with
  | zero => rfl
  | succ j ih => rw [ahead, ih]; rfl

theorem remaining_risk (v : S → ℝ) (L : ℕ) (s : S)
    (hp : ∀ j < L, 0 < M.ahead v j s) :
    M.ahead v L s = v s * ∏ j ∈ range L, (1 - M.fraction v j s) := by
  induction L with
  | zero => simp [ahead]
  | succ L ih =>
    rw [Finset.prod_range_succ, ← mul_assoc, ← ih (fun j hj => hp j (by omega)),
      fraction, ahead_sub, ahead_shift, Pi.sub_apply]
    have h0 := hp L (by omega)
    field_simp
    ring

/-- A supplied, absolutely continuous modification of the *first* row only. -/
structure First (s : S) where
  w : O → ℝ
  nonneg : ∀ o, 0 ≤ w o
  unit : ∑ o, M.prob s o * w o = 1

def firstMean (s : S) (Q : M.First s) (f : S → ℝ) :=
  ∑ o, M.prob s o * Q.w o * f (M.next s o)

def covFirst (s : S) (Q : M.First s) (f : S → ℝ) :=
  ∑ o, M.prob s o * (Q.w o - 1) * (f (M.next s o) - M.P f s)

/-- The answer needs one ratio only, even though all subsequent visits can change. -/
theorem first_split (s : S) (Q : M.First s) (f : S → ℝ) :
    M.firstMean s Q f = M.P f s + M.covFirst s Q f := by
  have hz : (∑ o, M.prob s o * (Q.w o - 1)) = 0 := by
    simp only [mul_sub, mul_one, sum_sub_distrib, Q.unit, M.total, sub_self]
  unfold covFirst
  simp only [mul_sub (M.prob s _ * _) (f _) (M.P f s), sum_sub_distrib, ← sum_mul, hz,
    zero_mul, sub_zero]
  have ht : (∑ o, M.prob s o * (Q.w o - 1) * f (M.next s o)) =
      M.firstMean s Q f - M.P f s := by
    simp only [firstMean, P_apply, mul_sub, mul_one, sub_mul, sum_sub_distrib]
  rw [ht]
  ring

theorem supplied_pay (s : S) (Q : M.First s) (L : ℕ) :
    M.firstMean s Q (M.paid L) - M.paid L s =
      M.ahead M.b L s - M.b s + M.covFirst s Q (M.paid L) := by
  rw [first_split, ← ordinary_pay]
  ring

theorem supplied_saving (s : S) (Q : M.First s) (v : S → ℝ) (L : ℕ) :
    M.totalRead v L s - M.firstMean s Q (M.totalRead v L) =
      v s - M.ahead v L s - M.covFirst s Q (M.totalRead v L) := by
  rw [first_split, ← ordinary_saving]
  unfold saving
  ring

/-- The variance of the conditional continuation suffices. Using the whole
    realized sum instead only increases this variance by conditional variance. -/
theorem selection_bound (s : S) (Q : M.First s) (f : S → ℝ) :
    (M.covFirst s Q f) ^ 2 ≤
      (∑ o, M.prob s o * (Q.w o - 1) ^ 2) *
      ∑ o, M.prob s o * (f (M.next s o) - M.P f s) ^ 2 := by
  unfold covFirst
  apply Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul
  · exact fun i _ => mul_nonneg (M.nonneg s i) (sq_nonneg _)
  · exact fun i _ => mul_nonneg (M.nonneg s i) (sq_nonneg _)
  · intro i _
    exact le_of_eq (by ring)

theorem totalRead_succ (f : S → ℝ) (L : ℕ) :
    M.totalRead f (L+1) = f + M.P (M.totalRead f L) := by
  have h := M.ordinary_shift f L
  rw [show M.totalRead f (L+1) = M.totalRead f L + M.ahead f L
      from Finset.sum_range_succ _ L]
  rw [sub_eq_sub_iff_add_eq_add] at h
  rw [add_comm f, h, add_comm]

/-! ## A pair of commands with the same immediate reduction

Each first command leaves risk u. One starts a sequence where the next write
settles the rest, the other a sequence with no further reduction. A fair mixture
is the ordinary law. Rewards of this example are the negatives of risks.
-/

namespace Redirect

inductive State where
  | start | openNext | stalled | settled

open State

def risk (u : ℝ) : State → ℝ
  | start => 1
  | openNext => u
  | stalled => u
  | settled => 0

def learner (u : ℝ) : Write State Bool where
  prob _ _ := 1/2
  nonneg _ _ := by norm_num
  total _ := by norm_num [Fintype.sum_bool]
  next s o := match s with
    | start => if o then openNext else stalled
    | openNext => settled
    | stalled => stalled
    | settled => settled
  pay s _ := -risk u s

def single (u : ℝ) (choice : Bool) : (learner u).First start where
  w o := if o = choice then 2 else 0
  nonneg o := by split <;> norm_num
  unit := by cases choice <;> norm_num [learner, Fintype.sum_bool]

lemma expectations (u : ℝ) (f : State → ℝ) :
    (learner u).P f start = (f openNext + f stalled)/2 ∧
    (learner u).P f openNext = f settled ∧ (learner u).P f stalled = f stalled ∧
    (learner u).P f settled = f settled := by
  simp [P_apply, learner]
  ring

lemma totals (u : ℝ) (k : ℕ) :
    (learner u).totalRead (risk u) k settled = 0 ∧
    (learner u).totalRead (risk u) k stalled = (k:ℝ) * u := by
  induction k with
  | zero => simp [totalRead]
  | succ k ih =>
    obtain ⟨_, _, hb, hc⟩ := expectations u ((learner u).totalRead (risk u) k)
    rw [totalRead_succ, Pi.add_apply, Pi.add_apply, hb, hc, ih.1, ih.2]
    simp [risk]
    ring

theorem cases_of_write (u : ℝ) (k : ℕ) :
    (learner u).totalRead (risk u) (k+2) start = 1 + ((k:ℝ)+2)*u/2 ∧
    (learner u).firstMean start (single u true) ((learner u).totalRead (risk u) (k+2)) = u ∧
    (learner u).firstMean start (single u false) ((learner u).totalRead (risk u) (k+2)) =
      ((k:ℝ)+2)*u := by
  have good : ∀ j, (learner u).totalRead (risk u) (j+1) openNext = u := by
    intro j
    obtain ⟨_, ho, _⟩ := expectations u ((learner u).totalRead (risk u) j)
    rw [totalRead_succ, Pi.add_apply, ho, (totals u j).1]
    simp [risk]
  have hs := (expectations u ((learner u).totalRead (risk u) (k+1))).1
  constructor
  · rw [totalRead_succ, Pi.add_apply, hs, good, (totals u (k+1)).2]
    simp [risk]
    ring
  · have hf : ∀ f : State → ℝ, (learner u).firstMean start (single u true) f = f openNext ∧
        (learner u).firstMean start (single u false) f = f stalled := by
      intro f
      norm_num [firstMean, learner, single, Fintype.sum_bool]
    rw [(hf _).1, (hf _).2, good, (totals u (k+2)).2]
    push_cast
    exact ⟨rfl, rfl⟩

/-- At 100 uses, the two effects are respectively 51 and −48 initial reductions. -/
theorem opposite_uses :
    let u : ℝ := 1/2
    let V := (learner u).totalRead (risk u) 100
    (V start - (learner u).firstMean start (single u true) V) / (1-u) = 51 ∧
      (V start - (learner u).firstMean start (single u false) V) / (1-u) = -48 := by
  obtain ⟨hs, hg, hb⟩ := cases_of_write (1/2) 98
  norm_num at hs hg hb
  dsimp only
  rw [hs, hg, hb]
  norm_num

end Redirect

#print axioms ordinary_pay
#print axioms uses_range
#print axioms remaining_risk
#print axioms supplied_pay
#print axioms supplied_saving
#print axioms selection_bound
#print axioms Redirect.opposite_uses

end
end RateCostClosure.Write
