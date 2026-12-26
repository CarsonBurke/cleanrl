import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Tactic.Linarith

/-!
# A lifetime ratio for a given menu of continuations

B is a belief including the public input, or the whole history. U b is b U,
the expected informed value. For a given controller the quote of memory m
at b is the remaining value of running it from m (or a lower bound).
L is the supremum of those quotes. The controller need only deliver L at
the starting law. It never gets a fresh best memory for free at later times.

`menu_ratio` compares its actual payoff J with the supremum of the returns
of arbitrary rivals. Take all full-history policies for the Bayes comparison.
The assumptions on a rival concern only its state-action laws, expected pay,
and vanishing tails, not its performance relative to the controller.

The local assumption is required also for actions the controller never takes.
It allows NO positive defect for an action free to informed control.
The proof needs no sign assumption on pay, no optimal selector, no independence
of observations and no restriction on the cardinality of the memory space.
-/

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology

namespace Bamdp.Astra.Menu

variable {B A M : Type*} [MeasurableSpace B] [MeasurableSpace A]

/-- A memory index names a continuation of the same frozen controller.
The least-upper-bound assumption includes finiteness of the quoted envelope. -/
structure Quotes (B M : Type*) where
  v : B → M → ℝ
  L : B → ℝ
  best : ∀ b, IsLUB (Set.range (v b)) (L b)

noncomputable def mean (μ : Measure (B × A)) (f : B → ℝ) : ℝ :=
  ∫ z, f z.1 ∂μ

/-- Occupancy identities for a rival starting at b. A terminated life stays
in a zero-pay cemetery state. The action can use the entire past. -/
structure Rival (b : B) (r : B × A → ℝ) (P : Kernel (B × A) B) where
  law : ℕ → Measure (B × A)
  prob : ∀ t, IsProbabilityMeasure (law t)
  start : ∀ f : B → ℝ, Measurable f → mean (law 0) f = f b
  flow : ∀ t (f : B → ℝ), Measurable f →
    Integrable (fun z => f z.1) (law (t+1)) →
    Integrable (fun z => ∫ y, f y ∂P z) (law t) ∧
      (∫ z, ∫ y, f y ∂P z ∂law t) = mean (law (t+1)) f
  reward : ∀ t, Integrable r (law t)
  pay : ℝ
  total : Tendsto (fun n => ∑ t ∈ range n, ∫ z, r z ∂law t) atTop (𝓝 pay)

/-- Integrability and the transversality condition for a value. -/
structure Tail (μ : ℕ → Measure (B × A)) (f : B → ℝ) : Prop where
  measurable : Measurable f
  integrable : ∀ n, Integrable (fun z => f z.1) (μ n)
  vanishes : Tendsto (fun n => mean (μ n) f) atTop (𝓝 0)

/-- The defect is bounded by a multiple of the informed opportunity cost. -/
def Local (r : B × A → ℝ) (P : Kernel (B × A) B) (U L : B → ℝ) (ρ : ℝ) : Prop :=
  ∀ z, r z + (∫ y, L y ∂P z) - L z.1 ≤
    (ρ - 1) * (U z.1 - r z - ∫ y, U y ∂P z)

variable {b : B} {r : B × A → ℝ} {P : Kernel (B × A) B} {U L : B → ℝ} {ρ : ℝ}

theorem free_action (test : Local r P U L ρ) (z : B × A)
    (free : U z.1 - r z - (∫ y, U y ∂P z) = 0) :
    r z + (∫ y, L y ∂P z) ≤ L z.1 := by
  have h := test z
  rw [free, mul_zero] at h
  exact sub_nonpos.mp h

/-- Integrate the pointwise test along a rival, then telescope. -/
theorem against (p : Rival b r P) (test : Local r P U L ρ)
    (hu : Tail p.law U) (hl : Tail p.law L) :
    ρ * p.pay ≤ L b + (ρ - 1) * U b := by
  have partialBound (n : ℕ) :
      ρ * (∑ t ∈ range n, ∫ z, r z ∂p.law t) + mean (p.law n) L +
        (ρ - 1) * mean (p.law n) U ≤ L b + (ρ - 1) * U b := by
    induction n with
    | zero => simp [p.start L hl.measurable, p.start U hu.measurable]
    | succ n ih =>
      obtain ⟨il, el⟩ := p.flow n L hl.measurable (hl.integrable (n+1))
      obtain ⟨iu, eu⟩ := p.flow n U hu.measurable (hu.integrable (n+1))
      have h := integral_mono (((p.reward n).add il).sub (hl.integrable n))
        ((((hu.integrable n).sub (p.reward n)).sub iu).const_mul (ρ - 1)) test
      rw [integral_sub' ((p.reward n).add il) (hl.integrable n),
        integral_add' (p.reward n) il, integral_const_mul,
        integral_sub' ((hu.integrable n).sub (p.reward n)) iu,
        integral_sub' (hu.integrable n) (p.reward n), el, eu] at h
      rw [sum_range_succ]
      unfold mean at *
      linarith only [ih, h]
  have lim := (((tendsto_const_nhds (x := ρ)).mul p.total).add hl.vanishes).add
    ((tendsto_const_nhds (x := ρ - 1)).mul hu.vanishes)
  simpa only [mul_zero, add_zero] using le_of_tendsto' lim partialBound

/-- If every initial quote is covered by the actual payoff J, a local test
of the quoted envelope suffices. No maximizing rival needs to exist. -/
theorem menu_ratio {I : Type*} [Nonempty I] (C : Quotes B M) (p : I → Rival b r P)
    {J : ℝ} (init : ∀ m, C.v b m ≤ J) (hρ : 1 ≤ ρ)
    (test : Local r P U C.L ρ)
    (hu : ∀ i, Tail (p i).law U) (hl : ∀ i, Tail (p i).law C.L) :
    U b - J ≤ ρ * (U b - ⨆ i, (p i).pay) := by
  have pos : 0 < ρ := lt_of_lt_of_le zero_lt_one hρ
  have delivered : C.L b ≤ J := (C.best b).2 (by rintro _ ⟨m, rfl⟩; exact init m)
  have bound : (⨆ i, (p i).pay) ≤ (C.L b + (ρ - 1) * U b) / ρ := by
    refine ciSup_le fun i => (le_div_iff₀' pos).mpr ?_
    exact against (p i) test (hu i) (hl i)
  have h := (le_div_iff₀' pos).mp bound
  linarith only [delivered, h]

/-- In loss coordinates the local test reads D ≤ ρ c + E D'.
Suppose an experiment has a common, uninformative component of mass 1-p,
and the menu can finish at cost at most d. Only the informative part
can reduce the loss, so a lower bound on the price of that part suffices. -/
theorem paid_diagnostic {D post d p cost : ℝ} (cap : D ≤ d) (hp : 0 ≤ p)
    (common : (1 - p) * D ≤ post) (price : p * d ≤ ρ * cost) :
    D ≤ ρ * cost + post := by
  linarith only [common, (mul_le_mul_of_nonneg_left cap hp).trans price]

omit [MeasurableSpace B] in
/-- Conservatively quote a delivered value v by scaling its informed loss.
Taking the envelope commutes with this change, even for an infinite menu. -/
theorem lower_quotes (C : Quotes B M) (b : B) (u : ℝ) (hρ : 1 ≤ ρ)
    (cap : ∀ m, C.v b m ≤ u) :
    (∀ m, u - ρ * (u - C.v b m) ≤ C.v b m) ∧
    IsLUB (Set.range fun m => u - ρ * (u - C.v b m)) (u - ρ * (u - C.L b)) := by
  have pos := zero_lt_one.trans_le hρ
  refine ⟨fun m => ?_, ?_, ?_⟩
  · linarith only [mul_le_mul_of_nonneg_right hρ (sub_nonneg.mpr (cap m))]
  · rintro _ ⟨m, rfl⟩
    have hm : C.v b m ≤ C.L b := (C.best b).1 ⟨m, rfl⟩
    exact sub_le_sub_left (mul_le_mul_of_nonneg_left (sub_le_sub_left hm u) pos.le) u
  · intro z hz
    have h : C.L b ≤ u - (u - z) / ρ := by
      apply (C.best b).2
      rintro _ ⟨m, rfl⟩
      have hm : u - ρ * (u - C.v b m) ≤ z := hz ⟨m, rfl⟩
      rw [le_sub_comm, div_le_iff₀' pos]
      linarith only [hm]
    rw [le_sub_comm, div_le_iff₀' pos] at h
    linarith only [h]

/-- At a last decision of informed value u and best deliverable pay g,
the conservative envelope passes the local test for every available pay a.
Before a free observation the remaining test compares the actual quote with
the expected conservative envelope. -/
theorem last_decision {u g a : ℝ} (hρ : 1 ≤ ρ) (best : a ≤ g) :
    a - (u - ρ * (u - g)) ≤ (ρ - 1) * (u - a) := by
  linarith only [mul_le_mul_of_nonneg_left best (zero_le_one.trans hρ)]

/-- For one merged cell let q y m already include the mass of observation y.
The loss against a single common continuation vanishes exactly when that
continuation wins on every row. In particular this holds for a best common
continuation. No uniqueness of the row winners is required. -/
theorem merge_price {Y : Type*} [Fintype Y] (q : Y → M → ℝ)
    (pick : Y → M) (win : ∀ y m, q y m ≤ q y (pick y)) (common : M) :
    0 ≤ (∑ y, q y (pick y)) - ∑ y, q y common ∧
    ((∑ y, q y (pick y)) - (∑ y, q y common) = 0 ↔
      ∀ y m, q y m ≤ q y common) := by
  have h : ∀ y ∈ (univ : Finset Y), 0 ≤ q y (pick y) - q y common :=
    fun y _ => sub_nonneg.mpr (win y common)
  rw [← sum_sub_distrib]
  refine ⟨sum_nonneg h, ?_⟩
  rw [sum_eq_zero_iff_of_nonneg h]
  constructor
  · intro eq y m
    exact (win y m).trans_eq (sub_eq_zero.mp (eq y (mem_univ y)))
  · intro best y _
    exact sub_eq_zero.mpr (le_antisymm (best y (pick y)) (win y common))

end Bamdp.Astra.Menu

#print axioms Bamdp.Astra.Menu.menu_ratio
#print axioms Bamdp.Astra.Menu.lower_quotes
#print axioms Bamdp.Astra.Menu.merge_price
