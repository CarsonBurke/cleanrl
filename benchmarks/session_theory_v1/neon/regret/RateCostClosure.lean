import Mathlib.Tactic

/-!
# A rate and a cost for the actual changing learner

The state S includes the physical state, all persistent weights and any private
memory used on the next turn. It can be infinite. O enumerates the possible
outcomes of the *one actual write* of a supplied learner. A continuing learner
may change its behavior on every row while this law stays fixed.

The terminal read c is the rate attainable by holding the resulting rule on
fresh independent resets. The identities also apply to arbitrary c. Interpreting
a line beyond its end as achievable requires the stated reset and reuse premise.

No optimization over probes, body simulation, new reward or discount appears.
-/

namespace RateCostClosure

open Finset
noncomputable section

/-- A conditional law for the observed pay and the actual next memory. -/
structure Write (S O : Type*) [Fintype O] where
  prob : S → O → ℝ
  nonneg : ∀ s o, 0 ≤ prob s o
  total : ∀ s, ∑ o, prob s o = 1
  next : S → O → S
  pay : S → O → ℝ

namespace Write

variable {S O : Type*} [Fintype O] (M : Write S O)

/-- Conditional expectation after one row. -/
def P : (S → ℝ) →ₗ[ℝ] (S → ℝ) where
  toFun f s := ∑ o, M.prob s o * f (M.next s o)
  map_add' f g := by
    ext s
    simp [mul_add, Finset.sum_add_distrib]
  map_smul' c f := by
    ext s
    simp [Finset.mul_sum, mul_left_comm]

lemma P_apply (f : S → ℝ) (s : S) :
    M.P f s = ∑ o, M.prob s o * f (M.next s o) := rfl

/-- The mean pay of the coming row, with the learner doing what it does now. -/
def b (s : S) : ℝ := ∑ o, M.prob s o * M.pay s o

lemma P_mono {f g : S → ℝ} (h : f ≤ g) : M.P f ≤ M.P g := by
  intro s
  exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (h _) (M.nonneg s o)

lemma P_const (a : ℝ) : M.P (fun _ => a) = fun _ => a := by
  ext s
  rw [P_apply, ← Finset.sum_mul, M.total, one_mul]

/-- E of a fixed read k writes later. This is a mathematical conditional mean,
    with a one-row target. It does not prescribe generating future inputs. -/
def ahead (f : S → ℝ) : ℕ → S → ℝ
  | 0 => f
  | k + 1 => M.P (ahead f k)

/-- Expected pay while the supplied learner is writing. -/
def paid : ℕ → S → ℝ
  | 0 => 0
  | k + 1 => M.b + M.P (paid k)

/-- The rate at the end of the specified stretch, conditional at its start. -/
def rate (c : S → ℝ) (k : ℕ) := M.ahead c k

/-- Positive values mean pay forgone relative to the final rate. -/
def cost (c : S → ℝ) (k : ℕ) : S → ℝ :=
  fun s => (k : ℝ) * M.rate c k s - M.paid k s

@[simp] theorem rate_zero (c : S → ℝ) : M.rate c 0 = c := rfl

@[simp] theorem cost_zero (c : S → ℝ) : M.cost c 0 = 0 := by
  ext s
  simp [cost, paid]

/-- Decreasing the remaining length at every write gives a martingale.
    A fixed-horizon read at consecutive states need not be a martingale. -/
theorem rate_succ (c : S → ℝ) (k : ℕ) :
    M.rate c (k+1) = M.P (M.rate c k) := rfl

theorem cost_succ (c : S → ℝ) (k : ℕ) :
    M.cost c (k+1) = M.P (M.cost c k) + M.rate c (k+1) - M.b := by
  have hc : M.cost c k = (k : ℝ) • M.rate c k - M.paid k := by
    ext s
    rfl
  rw [hc, map_sub, map_smul, rate_succ]
  ext s
  simp only [cost, paid, rate_succ, Pi.add_apply, Pi.sub_apply, Pi.smul_apply,
    smul_eq_mul, Nat.cast_add, Nat.cast_one]
  ring

/-- Both entries use the same lived row, including its actual write. -/
theorem row_targets (c : S → ℝ) (k : ℕ) (s : S) :
    (M.rate c (k+1) s, M.cost c (k+1) s) =
    (∑ o, M.prob s o * M.rate c k (M.next s o),
     ∑ o, M.prob s o *
       (M.cost c k (M.next s o) + M.rate c k (M.next s o) - M.pay s o)) := by
  rw [cost_succ, rate_succ]
  simp only [Pi.add_apply, Pi.sub_apply, P_apply, b, mul_add, mul_sub,
    Finset.sum_add_distrib, Finset.sum_sub_distrib]

/-- The line predicts this stretch followed by n uses at its terminal rate. -/
theorem line_value (c : S → ℝ) (k n : ℕ) (s : S) :
    ((k : ℝ) + n) * M.rate c k s - M.cost c k s =
      M.paid k s + n * M.rate c k s := by
  unfold cost
  ring

/-- The terminal read is a submartingale if it is a greedy Bayesian rate. -/
theorem rate_mono (c : S → ℝ) (hc : c ≤ M.P c) (k : ℕ) :
    M.rate c k ≤ M.rate c (k+1) := by
  induction k with
  | zero => exact hc
  | succ k ih => exact M.P_mono ih

theorem rate_ge (c : S → ℝ) (hc : c ≤ M.P c) (k : ℕ) :
    c ≤ M.rate c k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih => exact ih.trans (M.rate_mono c hc k)

/-- No sign constraint is imposed by definition. The sign follows from the
    greedy baseline dominating the current pay and improving in expectation. -/
theorem cost_nonneg (c : S → ℝ) (hc : c ≤ M.P c) (hb : M.b ≤ c) (k : ℕ) :
    0 ≤ M.cost c k := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [cost_succ, sub_nonneg]
    have hp := M.P_mono ih
    rw [map_zero] at hp
    exact (hb.trans (M.rate_ge c hc (k+1))).trans (le_add_of_nonneg_left hp)

/-- Identifying all expected learning-period pays identifies each future payoff. -/
theorem paid_increment (k : ℕ) :
    M.paid (k+1) = M.paid k + M.ahead M.b k := by
  induction k with
  | zero => simp [paid, ahead]
  | succ k ih =>
    calc
      M.paid (k+2) = M.b + M.P (M.paid (k+1)) := rfl
      _ = M.b + M.P (M.paid k + M.ahead M.b k) := by rw [ih]
      _ = M.paid (k+1) + M.ahead M.b (k+1) := by
        rw [map_add, ← add_assoc]
        rfl

/-- A read identifies f if no two states with the same read disagree about f. -/
def Identifies {A : Type*} (z : S → A) (f : S → ℝ) : Prop :=
  ∀ s t, z s = z t → f s = f t

/-- Exact minimal closure. Equality of whole next-state distributions is stronger
    than necessary. The result is about a fixed learner, including all its writes. -/
theorem closed_iff {A : Type*} (z : S → A) (c : S → ℝ) :
    (∀ k, Identifies z (M.rate c k) ∧ Identifies z (M.cost c k)) ↔
    (∀ k, Identifies z (M.ahead c k) ∧ Identifies z (M.ahead M.b k)) := by
  constructor
  · intro h
    have hp : ∀ k, Identifies z (M.paid k) := by
      intro k s t hst
      have eq := (h k).2 s t hst
      unfold cost at eq
      rw [(h k).1 s t hst] at eq
      exact sub_right_inj.mp eq
    intro k
    refine ⟨(h k).1, ?_⟩
    intro s t hst
    have eq := hp (k+1) s t hst
    rw [paid_increment, Pi.add_apply, Pi.add_apply, hp k s t hst] at eq
    exact add_left_cancel eq
  · intro h
    have hp : ∀ k, Identifies z (M.paid k) := by
      intro k
      induction k with
      | zero =>
        intro s t _
        rfl
      | succ k ih =>
        intro s t hst
        rw [paid_increment, Pi.add_apply, Pi.add_apply, ih s t hst, (h k).2 s t hst]
    intro k
    refine ⟨(h k).1, ?_⟩
    intro s t hst
    unfold cost
    have eq : M.rate c k s = M.rate c k t := (h k).1 s t hst
    rw [eq, hp k s t hst]

/-- The smallest linear space of reads containing both one-turn questions
    and stable under the true write's conditional expectation. -/
def directions (c : S → ℝ) : Submodule ℝ (S → ℝ) :=
  Submodule.span ℝ (Set.range (M.ahead c) ∪ Set.range (M.ahead M.b))

theorem ahead_mem_left (c : S → ℝ) (k : ℕ) :
    M.ahead c k ∈ M.directions c :=
  Submodule.subset_span (Or.inl ⟨k, rfl⟩)

theorem ahead_mem_right (c : S → ℝ) (k : ℕ) :
    M.ahead M.b k ∈ M.directions c :=
  Submodule.subset_span (Or.inr ⟨k, rfl⟩)

theorem directions_closed (c : S → ℝ) :
    M.directions c ≤ (M.directions c).comap M.P := by
  apply Submodule.span_le.mpr
  rintro _ (⟨k, rfl⟩ | ⟨k, rfl⟩)
  · exact M.ahead_mem_left c (k+1)
  · exact M.ahead_mem_right c (k+1)

theorem directions_le (c : S → ℝ) (V : Submodule ℝ (S → ℝ))
    (hc : c ∈ V) (hb : M.b ∈ V) (hp : V ≤ V.comap M.P) :
    M.directions c ≤ V := by
  have h : ∀ f ∈ V, ∀ k, M.ahead f k ∈ V := by
    intro f hf k
    induction k with
    | zero => exact hf
    | succ k ih => exact hp ih
  apply Submodule.span_le.mpr
  rintro _ (⟨k, rfl⟩ | ⟨k, rfl⟩)
  · exact h c hc k
  · exact h M.b hb k

/-- Predicting both heads by linear readout is equivalent to covering the
    generated space. No assumption that every feature predicts itself. -/
theorem linear_iff (c : S → ℝ) (V : Submodule ℝ (S → ℝ)) :
    (∀ k, M.rate c k ∈ V ∧ M.cost c k ∈ V) ↔ M.directions c ≤ V := by
  constructor
  · intro h
    have hp : ∀ k, M.paid k ∈ V := by
      intro k
      have eq : M.paid k = (k : ℝ) • M.rate c k - M.cost c k := by
        ext s
        simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, cost]
        ring
      rw [eq]
      exact V.sub_mem (V.smul_mem _ (h k).1) (h k).2
    apply Submodule.span_le.mpr
    rintro _ (⟨k, rfl⟩ | ⟨k, rfl⟩)
    · exact (h k).1
    · have hi := V.sub_mem (hp (k+1)) (hp k)
      rw [paid_increment, add_sub_cancel_left] at hi
      exact hi
  · intro h
    have hp : ∀ k, M.paid k ∈ V := by
      intro k
      induction k with
      | zero => exact V.zero_mem
      | succ k ih =>
        rw [paid_increment]
        exact V.add_mem ih (h (M.ahead_mem_right c k))
    intro k
    have hr : M.rate c k ∈ V := h (M.ahead_mem_left c k)
    exact ⟨hr, V.sub_mem (V.smul_mem (k : ℝ) hr) (hp k)⟩

/-! ## Transfer with a changing pay unit

For a full state s the scalar τ s is the unit in which its claims are read.
The unit may change at every write. All normalized interpretations require
strictly positive scales. A zero initial scale gives no such interpretation.
-/

/-- The signed future observation f, expressed in the starting unit. -/
def mark (τ f : S → ℝ) (k : ℕ) : S → ℝ :=
  fun s => M.ahead f k s / τ s

/-- The conditional mean of the next claim change. -/
def drift (c : S → ℝ) := M.P c - c

/-- The conditional mean of the next pay less the current claim. -/
def gap (c : S → ℝ) := M.b - c

/-- One-row bootstrap, converting back to the unit of the starting state. -/
def transport (τ : S → ℝ) : (S → ℝ) →ₗ[ℝ] (S → ℝ) where
  toFun f s := M.P (τ * f) s / τ s
  map_add' f g := by
    ext s
    simp only [mul_add, map_add, Pi.add_apply, add_div]
  map_smul' a f := by
    ext s
    rw [mul_smul_comm, map_smul]
    simp only [Pi.smul_apply, smul_eq_mul, mul_div_assoc, RingHom.id_apply]

theorem transport_row (τ f : S → ℝ) (s : S) :
    M.transport τ f s =
      ∑ o, M.prob s o * ((τ (M.next s o) / τ s) * f (M.next s o)) := by
  change M.P (τ * f) s / τ s = _
  rw [P_apply, Finset.sum_div]
  refine Finset.sum_congr rfl fun o _ => ?_
  simp only [Pi.mul_apply]
  ring

theorem mark_succ {τ : S → ℝ} (hτ : ∀ s, 0 < τ s) (f : S → ℝ) (k : ℕ) :
    M.mark τ f (k+1) = M.transport τ (M.mark τ f k) := by
  have h : τ * M.mark τ f k = M.ahead f k := by
    ext s
    simp only [Pi.mul_apply, mark]
    field_simp [(hτ s).ne']
  ext s
  change M.P (M.ahead f k) s / τ s = M.P (τ * M.mark τ f k) s / τ s
  rw [h]

/-- A one-row change is measured at the written state, even with a new unit. -/
theorem drift_row (τ c : S → ℝ) (s : S) :
    M.mark τ (M.drift c) 0 s =
      ∑ o, M.prob s o * ((c (M.next s o) - c s) / τ s) := by
  simp only [mark, ahead, drift, Pi.sub_apply, P_apply, ← mul_div_assoc,
    ← Finset.sum_div, mul_sub, sum_sub_distrib, ← Finset.sum_mul, M.total, one_mul]

theorem gap_row (τ c : S → ℝ) (s : S) :
    M.mark τ (M.gap c) 0 s =
      ∑ o, M.prob s o * ((M.pay s o - c s) / τ s) := by
  simp only [mark, ahead, gap, Pi.sub_apply, b, ← mul_div_assoc,
    ← Finset.sum_div, mul_sub, sum_sub_distrib, ← Finset.sum_mul, M.total, one_mul]

def gain (τ c : S → ℝ) (k : ℕ) (s : S) :=
  (M.rate c k s - c s) / τ s

def debt (τ c : S → ℝ) (k : ℕ) (s : S) :=
  M.cost c k s / τ s

/-- The value above the baseline per unit, at a supplied horizon L. -/
def line (τ c : S → ℝ) (k : ℕ) (L : ℝ) (s : S) :=
  L * M.gain τ c k s - M.debt τ c k s

lemma ahead_sub (f g : S → ℝ) (k : ℕ) :
    M.ahead (f-g) k = M.ahead f k - M.ahead g k := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [ahead, ih, map_sub]

lemma ahead_drift (c : S → ℝ) (k : ℕ) :
    M.ahead (M.drift c) k = M.rate c (k+1) - M.rate c k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change M.P (M.ahead (M.drift c) k) = M.P (M.rate c (k+1)) - M.P (M.rate c k)
    rw [ih, map_sub]

theorem gain_succ (τ c : S → ℝ) (k : ℕ) (s : S) :
    M.gain τ c (k+1) s = M.gain τ c k s + M.mark τ (M.drift c) k s := by
  simp only [gain, mark, ahead_drift, Pi.sub_apply]
  ring

theorem debt_succ (τ c : S → ℝ) (k : ℕ) (s : S) :
    M.debt τ c (k+1) s = M.debt τ c k s +
      ((k : ℝ) + 1) * M.mark τ (M.drift c) k s - M.mark τ (M.gap c) k s := by
  simp only [debt, cost, mark, ahead_drift, gap, ahead_sub, Pi.sub_apply,
    paid_increment, Pi.add_apply, Nat.cast_add, Nat.cast_one]
  unfold rate
  ring

/-- The two short signed readings completely determine the slope and cost
    of the line. No reward is added for a positive change alone. -/
theorem line_succ (τ c : S → ℝ) (k : ℕ) (L : ℝ) (s : S) :
    M.line τ c (k+1) L s = M.line τ c k L s +
      ((L - 1 - k) * M.mark τ (M.drift c) k s + M.mark τ (M.gap c) k s) := by
  simp only [line, gain_succ, debt_succ]
  ring

theorem line_sum (τ c : S → ℝ) (k : ℕ) (L : ℝ) (s : S) :
    M.line τ c k L s =
      ∑ j ∈ Finset.range k,
        ((L - 1 - j) * M.mark τ (M.drift c) j s + M.mark τ (M.gap c) j s) := by
  induction k with
  | zero => simp [line, gain, debt]
  | succ k ih => rw [line_succ, Finset.sum_range_succ, ih]

/-- A transfer bound on the two specific states. The weights are exact.
    All errors with like signs attain equality when L ≥ k. -/
theorem transfer_bound (τ c : S → ℝ) (k : ℕ) (L : ℝ) (s t : S) :
    |M.line τ c k L s - M.line τ c k L t| ≤
      ∑ j ∈ Finset.range k,
        (|L - 1 - j| * |M.mark τ (M.drift c) j s - M.mark τ (M.drift c) j t| +
          |M.mark τ (M.gap c) j s - M.mark τ (M.gap c) j t|) := by
  rw [line_sum, line_sum, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine Finset.sum_le_sum fun j _ => ?_
  rw [add_sub_add_comm, ← mul_sub, ← abs_mul]
  exact abs_add_le _ _

/-- Two different kinds of place can be included in a single state space via
    disjoint union. They need only agree on these conditional mean sequences. -/
theorem transfer_iff (τ c : S → ℝ) (s t : S) :
    (∀ k, M.gain τ c k s = M.gain τ c k t ∧ M.debt τ c k s = M.debt τ c k t) ↔
    (∀ j, M.mark τ (M.drift c) j s = M.mark τ (M.drift c) j t ∧
          M.mark τ (M.gap c) j s = M.mark τ (M.gap c) j t) := by
  constructor
  · intro h k
    have hr := (h (k+1)).1
    rw [gain_succ, gain_succ, (h k).1] at hr
    have hd := add_left_cancel hr
    have hc := (h (k+1)).2
    rw [debt_succ, debt_succ, (h k).2, hd] at hc
    exact ⟨hd, sub_right_inj.mp hc⟩
  · intro h k
    induction k with
    | zero => simp [gain, debt]
    | succ k ih =>
      simp only [gain_succ, debt_succ, (h k).1, (h k).2, ih.1, ih.2, and_self]

/-- The span of both short forecasts at all delays less than r. -/
def early (τ c : S → ℝ) (r : ℕ) : Submodule ℝ (S → ℝ) :=
  Submodule.span ℝ {f | ∃ i < r, f = M.mark τ (M.drift c) i ∨ f = M.mark τ (M.gap c) i}

theorem early_mem (τ c : S → ℝ) {i r : ℕ} (hi : i < r) :
    M.mark τ (M.drift c) i ∈ M.early τ c r ∧
      M.mark τ (M.gap c) i ∈ M.early τ c r :=
  ⟨Submodule.subset_span ⟨i, hi, Or.inl rfl⟩, Submodule.subset_span ⟨i, hi, Or.inr rfl⟩⟩

theorem early_closed {τ : S → ℝ} (hτ : ∀ s, 0 < τ s) (c : S → ℝ) (r : ℕ)
    (hd : M.mark τ (M.drift c) r ∈ M.early τ c r)
    (ha : M.mark τ (M.gap c) r ∈ M.early τ c r) :
    M.early τ c r ≤ (M.early τ c r).comap (M.transport τ) := by
  have h : ∀ i ≤ r, M.mark τ (M.drift c) i ∈ M.early τ c r ∧
      M.mark τ (M.gap c) i ∈ M.early τ c r := by
    intro i hi
    rcases hi.eq_or_lt with e|e
    · exact e.symm ▸ And.intro hd ha
    · exact M.early_mem τ c e
  apply Submodule.span_le.mpr
  rintro _ ⟨i, hi, rfl|rfl⟩
  · change M.transport τ (M.mark τ (M.drift c) i) ∈ M.early τ c r
    rw [← mark_succ M hτ]
    exact (h (i+1) hi).1
  · change M.transport τ (M.mark τ (M.gap c) i) ∈ M.early τ c r
    rw [← mark_succ M hτ]
    exact (h (i+1) hi).2

/-- A dependence of the two next reads on the earlier ones *as functions*
    propagates to all delays. A fit on one subset alone does not suffice. -/
theorem short_to_long {τ : S → ℝ} (hτ : ∀ s, 0 < τ s) (c : S → ℝ) (r : ℕ)
    (hd : M.mark τ (M.drift c) r ∈ M.early τ c r)
    (ha : M.mark τ (M.gap c) r ∈ M.early τ c r)
    (s t : S)
    (agree : ∀ i < r, M.mark τ (M.drift c) i s = M.mark τ (M.drift c) i t ∧
           M.mark τ (M.gap c) i s = M.mark τ (M.gap c) i t) :
    ∀ k, M.gain τ c k s = M.gain τ c k t ∧ M.debt τ c k s = M.debt τ c k t := by
  let same : Submodule ℝ (S → ℝ) :=
    { carrier := {f | f s = f t}
      add_mem' := by
        intro f g (hf : f s = f t) (hg : g s = g t)
        show (f+g) s = (f+g) t
        simp only [Pi.add_apply, hf, hg]
      zero_mem' := rfl
      smul_mem' := by
        intro x f (hf : f s = f t)
        show (x • f) s = (x • f) t
        simp only [Pi.smul_apply, hf] }
  have sub : M.early τ c r ≤ same := by
    apply Submodule.span_le.mpr
    rintro _ ⟨i, hi, rfl|rfl⟩
    · exact (agree i hi).1
    · exact (agree i hi).2
  have all : ∀ i, M.mark τ (M.drift c) i ∈ M.early τ c r ∧
      M.mark τ (M.gap c) i ∈ M.early τ c r := by
    intro i
    induction i with
    | zero =>
      cases r with
      | zero => exact ⟨hd, ha⟩
      | succ r => exact M.early_mem τ c (Nat.zero_lt_succ r)
    | succ i ih =>
      have h := M.early_closed hτ c r hd ha
      rw [M.mark_succ hτ, M.mark_succ hτ]
      exact ⟨h ih.1, h ih.2⟩
  apply (M.transfer_iff τ c s t).mpr
  exact fun i => ⟨sub (all i).1, sub (all i).2⟩

/-! ## Delayed information

A supplied procedure pays a fixed outlay on every read. One kind of memory can
use the answer only after n+1 reads. The other never can. For instance, a sign
worth one when guessed correctly and minus one otherwise is the parity of n+1
independent fair bits in the first case, independent of all bits in the second.
The read below keeps only the number seen and the kind of experiment. This
suffices for the greedy *rate* (zero until known), not for issuing the guess.
The Lean result concerns the resulting rate and pay, not a sensor model.
-/

namespace Delay

def process (outlay : ℝ) : Write (Bool × ℕ) Unit where
  prob _ _ := 1
  nonneg _ _ := zero_le_one
  total _ := by simp
  next s _ := (s.1, s.2+1)
  pay _ _ := -outlay

def terminal (n : ℕ) (s : Bool × ℕ) : ℝ :=
  if s.1 = true ∧ n < s.2 then 1 else 0

lemma advance (p : ℝ) (f : Bool × ℕ → ℝ) (k : ℕ) (x : Bool) (i : ℕ) :
    (process p).ahead f k (x,i) = f (x,i+k) := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih =>
    rw [ahead, P_apply]
    simp only [process, Fintype.sum_unique, one_mul]
    change (process p).ahead f k (x,i+1) = _
    rw [ih]
    congr 2
    omega

lemma spent (p : ℝ) (k : ℕ) (x : Bool) (i : ℕ) :
    (process p).paid k (x,i) = -(k : ℝ) * p := by
  induction k generalizing i with
  | zero => simp [paid]
  | succ k ih =>
    rw [paid, Pi.add_apply, P_apply]
    change (process p).b (x,i) + ∑ o : Unit, (1:ℝ) * (process p).paid k (x,i+1) = _
    simp only [Fintype.sum_unique, one_mul]
    rw [ih]
    simp [b, process]
    ring

/-- For every number of short observations, equality of the two signed
    forecasts through that delay need not settle the very next one. -/
theorem early_equal (p : ℝ) (n j : ℕ) (hj : j < n) (x : Bool) :
    (process p).mark 1 ((process p).drift (terminal n)) j (x,0) = 0 ∧
      (process p).mark 1 ((process p).gap (terminal n)) j (x,0) = -p := by
  have h0 : ¬n < j := by omega
  have h1 : ¬n < j+1 := by omega
  simp only [mark, advance, zero_add, Pi.one_apply, div_one]
  simp [drift, gap, P_apply, b, process, terminal, h0, h1]

/-- From that point on the predicted lines can differ by the entire remaining
    exploitation horizon. Both courses spend exactly the same amount. -/
theorem line_difference (p : ℝ) (n : ℕ) (L : ℝ) :
    (process p).line 1 (terminal n) (n+1) L (true,0) -
      (process p).line 1 (terminal n) (n+1) L (false,0) = L - ((n:ℝ)+1) := by
  simp only [line, gain, debt, cost, rate, advance, spent, Pi.one_apply, div_one]
  simp [terminal]
  ring

end Delay

#print axioms row_targets
#print axioms closed_iff
#print axioms linear_iff
#print axioms transfer_bound
#print axioms transfer_iff
#print axioms short_to_long
#print axioms Delay.line_difference

end Write
end
end RateCostClosure
