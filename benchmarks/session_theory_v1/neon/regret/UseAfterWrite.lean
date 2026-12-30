import Mathlib.Tactic

/-!
# What a memory write loses on later uses

Finite exogenous rows. On a use, the payoff shortfall of an answer a is
λ(a-B)²/2. The mass below is the product of the probability of a world
and its nonnegative λ. B, λ, cue frequencies and the evidence can all be
unknown and dependent. Null cells need no special convention beyond 0/0=0.

We compare each supplied write with keeping its input and retaining all
later evidence for free in both alternatives. The total over these local
comparisons and the actual read errors is exactly the lifetime shortfall
against a reader with the entire record.

This is the real-readout version. A restricted action set gives the same
projection price when it contains every required posterior mean. Fixed
visits alone do not suffice if a read changes what the next rows reveal.
-/

namespace UseAfterWrite
open Finset
open scoped Classical
noncomputable section

variable {Ω K L : Type*} [Fintype Ω]

structure Stage (Ω : Type*) where
  mass : Ω → ℝ
  nn : ∀ ω, 0 ≤ mass ω
  truth : Ω → ℝ

namespace Stage
variable (s : Stage Ω)

def cell (f : Ω → K) (k : K) := univ.filter (fun ω => f ω = k)

def mean (f : Ω → K) (k : K) :=
  (∑ ω ∈ cell f k, s.mass ω * s.truth ω) / (∑ ω ∈ cell f k, s.mass ω)

def answer (f : Ω → K) (ω : Ω) := s.mean f (f ω)

def gap (x y : Ω → ℝ) := ∑ ω, s.mass ω * (x ω - y ω)^2 / 2
def loss (a : Ω → ℝ) := s.gap a s.truth
def bestLoss (f : Ω → K) := s.loss (s.answer f)

theorem gap_nn (x y : Ω → ℝ) : 0 ≤ s.gap x y := by
  apply sum_nonneg
  intro ω _
  have := s.nn ω
  positivity

theorem centered (f : Ω → K) (k : K) :
    ∑ ω ∈ cell f k, s.mass ω * (s.mean f k - s.truth ω) = 0 := by
  by_cases h : ∑ ω ∈ cell f k, s.mass ω = 0
  · have hz := (sum_eq_zero_iff_of_nonneg (s := cell f k)
      (f := s.mass) (fun i _ => s.nn i)).mp h
    exact sum_eq_zero fun i hi => by rw [hz i hi, zero_mul]
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, mean]
  rw [mul_div_cancel₀ _ h, sub_self]

/-- No assumption that the scale λ is readable from the signal. -/
theorem projection (f : Ω → K) (a : K → ℝ) :
    s.loss (a ∘ f) = s.bestLoss f + s.gap (a ∘ f) (s.answer f) := by
  have ho :
      ∑ ω, s.mass ω * (s.mean f (f ω) - s.truth ω) * (a (f ω) - s.mean f (f ω)) = 0 := by
    rw [← sum_fiberwise_of_maps_to (s := univ) (t := univ.image f)
      (g := f) (fun ω h => mem_image_of_mem _ h)]
    apply sum_eq_zero
    intro k _
    change (∑ ω ∈ cell f k, _) = 0
    calc
      _ = ∑ ω ∈ cell f k, s.mass ω * (s.mean f k - s.truth ω) * (a k - s.mean f k) := by
        refine sum_congr rfl fun ω hω => ?_
        rw [(mem_filter.mp hω).2]
      _ = 0 := by rw [← sum_mul, s.centered, zero_mul]
  unfold bestLoss loss gap answer
  rw [← add_zero (_ + _), ← ho, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun ω _ => ?_
  simp only [Function.comp_apply]
  ring

theorem optimal (f : Ω → K) (a : K → ℝ) :
    s.bestLoss f ≤ s.loss (a ∘ f) := by
  rw [s.projection]
  exact le_add_of_nonneg_right (s.gap_nn _ _)

/-- Equality of the value gap and the weighted price of the lost read. -/
theorem garble (f : Ω → K) (g : K → L) :
    s.bestLoss (g ∘ f) - s.bestLoss f =
      s.gap (s.answer (g ∘ f)) (s.answer f) := by
  have h := s.projection f (s.mean (g ∘ f) ∘ g)
  exact sub_eq_iff_eq_add'.mpr h

end Stage

/-- The row carries all evidence available to the write, including
any private randomization it uses. The cue is also retained explicitly. `cue j` is observed before
reading out at j. There is no restriction on joint dependence. -/
structure Stream (Ω W X I : Type*) where
  use : ℕ → Stage Ω
  row : ℕ → Ω → X
  cue : ℕ → Ω → I
  start : Ω → W
  write : ℕ → W → I → X → W
  read : ℕ → W → I → ℝ

abbrev Key (W X I : Type*) := W × (ℕ → Option (I × X)) × I

namespace Stream
variable {W X I : Type*} (L : Stream Ω W X I)

def state : ℕ → Ω → W
  | 0, ω => L.start ω
  | t+1, ω => L.write t (state t ω) (L.cue t ω) (L.row t ω)

/-- First t rows compressed, rows t through j-1 kept whole. -/
def key (t j : ℕ) (ω : Ω) : Key W X I :=
  (L.state t ω, fun n => if t ≤ n ∧ n < j then some (L.cue n ω, L.row n ω) else none, L.cue j ω)

def forget (t : ℕ) (k : Key W X I) : Key W X I :=
  ((k.2.1 t).elim k.1 (fun ix => L.write t k.1 ix.1 ix.2), fun n => if n = t then none else k.2.1 n, k.2.2)

omit [Fintype Ω] in
theorem after {t j : ℕ} (h : t < j) :
    L.key (t+1) j = L.forget t ∘ L.key t j := by
  funext ω
  simp only [key, forget, Function.comp_apply, le_refl, h, and_self, ite_true,
    Option.elim_some, Prod.mk.injEq, state, true_and, and_true]
  funext n
  by_cases e : n = t
  · subst n
    simp
  · have h' : (t+1 ≤ n) = (t ≤ n) := propext (by omega)
    simp [h', e]

def issued (j : ℕ) (ω : Ω) := L.read j (L.state j ω) (L.cue j ω)
def best (t j : ℕ) := (L.use j).answer (L.key t j)
def error (t j : ℕ) := (L.use j).bestLoss (L.key t j)

/-- The cost of a specific write at a specific later use. -/
def price (t j : ℕ) := (L.use j).gap (L.best (t+1) j) (L.best t j)
def lag (j : ℕ) := (L.use j).gap (L.issued j) (L.best j j)
def charge (T t : ℕ) := ∑ j ∈ range T, if t < j then L.price t j else 0

theorem drop {t j : ℕ} (h : t < j) :
    L.error (t+1) j - L.error t j = L.price t j := by
  unfold error price best
  rw [L.after h]
  exact (L.use j).garble _ _

theorem read_error (j : ℕ) :
    (L.use j).loss (L.issued j) = L.error j j + L.lag j :=
  (L.use j).projection (L.key j j) (fun k => L.read j k.1 k.2.2)

/-- Compare the two free-retention continuations at a write. The
forecaster can use the whole intervening record at every future use. -/
def fullValue (T t : ℕ) (afterWrite : Bool) :=
  -∑ j ∈ range T, if t < j then L.error (if afterWrite then t+1 else t) j else 0

def continuation (T t : ℕ) (afterWrite : Bool) (a : ℕ → Key W X I → ℝ) :=
  -∑ j ∈ range T, if t < j then (L.use j).loss (a j ∘ L.key (if afterWrite then t+1 else t) j) else 0

theorem full_optimal (T t : ℕ) (afterWrite : Bool) :
    IsGreatest (Set.range (L.continuation T t afterWrite)) (L.fullValue T t afterWrite) := by
  constructor
  · exact ⟨fun j => (L.use j).mean (L.key (if afterWrite then t+1 else t) j), rfl⟩
  · rintro _ ⟨a, rfl⟩
    apply neg_le_neg
    refine sum_le_sum fun j _ => ?_
    split
    · exact (L.use j).optimal _ _
    · exact le_rfl

theorem write_value (T t : ℕ) :
    L.fullValue T t false - L.fullValue T t true = L.charge T t := by
  unfold fullValue charge
  rw [neg_sub_neg, ← sum_sub_distrib]
  refine sum_congr rfl fun j _ => ?_
  split
  · exact L.drop ‹t < j›
  · ring

theorem charge_nn (T t : ℕ) : 0 ≤ L.charge T t := by
  refine sum_nonneg fun j _ => ?_
  split
  · exact (L.use j).gap_nn _ _
  · exact le_rfl

theorem one_use {j T : ℕ} (hj : j < T) :
    (L.use j).loss (L.issued j) - L.error 0 j =
      L.lag j + ∑ t ∈ range T, if t < j then L.price t j else 0 := by
  have h := sum_congr (s₁ := range j) rfl (fun t ht => L.drop (mem_range.mp ht))
  rw [sum_range_sub (fun t => L.error t j)] at h
  have hr : (range T).filter (fun t => t < j) = range j := by
    ext t
    simp only [mem_filter, mem_range]
    omega
  rw [← sum_filter, hr, ← h, L.read_error]
  ring

/-- Full-record loss plus a nonnegative bill for the actual reads and
one nonnegative bill per write, priced in the units of pay. -/
theorem lifetime (T : ℕ) :
    (∑ j ∈ range T, (L.use j).loss (L.issued j)) - (∑ j ∈ range T, L.error 0 j) =
      (∑ j ∈ range T, L.lag j) + ∑ t ∈ range T, L.charge T t := by
  rw [← sum_sub_distrib]
  have h := sum_congr (s₁ := range T) rfl (fun j hj => L.one_use (mem_range.mp hj))
  rw [h, sum_add_distrib]
  exact congrArg (_ + ·) sum_comm

end Stream
end
end UseAfterWrite

#print axioms UseAfterWrite.Stage.projection
#print axioms UseAfterWrite.Stage.optimal
#print axioms UseAfterWrite.Stage.garble
#print axioms UseAfterWrite.Stream.after
#print axioms UseAfterWrite.Stream.drop
#print axioms UseAfterWrite.Stream.write_value
#print axioms UseAfterWrite.Stream.charge_nn
#print axioms UseAfterWrite.Stream.one_use
#print axioms UseAfterWrite.Stream.lifetime
#print axioms UseAfterWrite.Stream.full_optimal
