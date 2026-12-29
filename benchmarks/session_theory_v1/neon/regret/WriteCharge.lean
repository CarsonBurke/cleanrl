import MergeCharge

/-!
# The cost of each past write at one later use

Fix the weights of full histories as visited by a supplied course. A
write is charged only for a distinction that the subsequent record cannot
recover. To separate the writes, the information available at cut i is
the state at i together with all rows from i up to the use. The cuts
become coarser in order, even when the sequence of states alone does not.

The sum is the exact price of merging full histories at that use, with a
separate nonnegative term for reading the surviving state poorly. This
is a statement about fixed use values and fixed visits. In a comparison
with the optimal program the values must be the full optimal continuation
values, which a compressed record may not identify.
-/

namespace WriteCharge
open Finset MergeCharge
noncomputable section

variable {Ω A K L : Type*} [Nonempty A]

private theorem lift_read {κ : Ω → K} {proj : Ω → L}
    (coarse : ∀ x y, κ x = κ y → proj x = proj y) (a : L → A) :
    ∃ b : K → A, ∀ x, b (κ x) = a (proj x) := by
  classical
  have h (k : K) : ∃ z : A, ∀ x, κ x = k → z = a (proj x) := by
    by_cases hk : ∃ x, κ x = k
    · obtain ⟨y,hy⟩ := hk
      exact ⟨a (proj y), fun x hx => congrArg a (coarse y x (hy.trans hx.symm))⟩
    · exact ⟨Classical.arbitrary A, fun x hx => False.elim (hk ⟨x,hx⟩)⟩
  choose b hb using h
  exact ⟨b, fun x => hb (κ x) x rfl⟩

variable [Fintype Ω] [Fintype A] [Fintype K] [Fintype L] [DecidableEq K] [DecidableEq L]
    (μ : Ω → ℝ) (Q : Ω → A → ℝ)

theorem coarser_costs_more {κ : Ω → K} {proj : Ω → L}
    (coarse : ∀ x y, κ x = κ y → proj x = proj y) :
    cost μ κ Q ≤ cost μ proj Q := by
  obtain ⟨a, ha⟩ := attained μ proj Q
  obtain ⟨b, hb⟩ := lift_read coarse a
  rw [← ha]
  simpa only [hb] using lower μ κ Q b

theorem no_loss {κ : Ω → K} (hμ : ∀ x, 0 ≤ μ x) (hκ : Function.Injective κ) :
    cost μ κ Q = 0 := by
  have h (x : Ω) : ∃ a, best Q x = Q x a := by
    obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' univ_nonempty (Q x)
    exact ⟨a, ha⟩
  choose a ha using h
  obtain ⟨b, hb⟩ := lift_read (κ := κ) (proj := id) (fun _ _ h => hκ h) a
  have hu := lower μ κ Q b
  simp only [hb, id_eq, ← ha, sub_self, mul_zero, sum_const_zero] at hu
  exact le_antisymm hu (cost_nonneg μ κ Q hμ)

variable {S R : Type*}
    {T : ℕ} (state : ℕ → Ω → S) (row : Ω → Fin T → R)

/-- The suffix at i is disclosed only to price the i-th write.
No stored suffix is required of the program. -/
def view (i : ℕ) (x : Ω) : S × (Fin T → Option R) :=
  (state i x, fun j => if i ≤ j.val then some (row x j) else none)

/-- Include any innovations that affected the write in the row. -/
def writes : Prop :=
  ∀ (i : Fin T) x y, state i.val x = state i.val y → row x i = row y i →
    state (i.val+1) x = state (i.val+1) y

omit [Fintype Ω] in
theorem coarser_view (hw : writes state row) (i : ℕ) (hi : i < T)
    (x y : Ω) (h : view state row i x = view state row i y) :
    view state row (i+1) x = view state row (i+1) y := by
  have hs : state i x = state i y := congrArg Prod.fst h
  have hr := congrArg Prod.snd h
  have hr' : row x ⟨i,hi⟩ = row y ⟨i,hi⟩ := by
    simpa [view] using congrFun hr ⟨i,hi⟩
  refine Prod.ext (hw ⟨i,hi⟩ x y hs hr') ?_
  funext j
  by_cases hj : i + 1 ≤ j.val
  · have hj' : i ≤ j.val := by omega
    simpa only [view, ite_eq_left hj, ite_eq_left hj'] using congrFun hr j
  · simp only [view, ite_eq_right hj]

omit [Fintype Ω] in
theorem full_view (hall : Function.Injective (fun x => (state 0 x, row x))) :
    Function.Injective (view state row 0) := by
  intro x y h
  have h₀ : state 0 x = state 0 y := congrArg Prod.fst h
  refine hall (Prod.ext h₀ ?_)
  funext j
  simpa [view] using congrFun (congrArg Prod.snd h) j

variable [Fintype S] [Fintype R] [DecidableEq S] [DecidableEq R]

theorem last_view : cost μ (view state row T) Q = cost μ (state T) Q := by
  apply le_antisymm
  · apply coarser_costs_more μ Q
    intro x y h
    have hs : state T x = state T y := congrArg Prod.fst h
    exact hs
  · refine coarser_costs_more μ Q (fun x y h => Prod.ext h ?_)
    funext j
    have ht : ¬ T ≤ j.val := Nat.not_le_of_gt j.isLt
    simp [view, ht]

def charge (i : ℕ) :=
  cost μ (view state row (i+1)) Q - cost μ (view state row i) Q

theorem charge_nonneg (hw : writes state row) (i : ℕ) (hi : i < T) :
    0 ≤ charge μ Q state row i :=
  sub_nonneg.mpr (coarser_costs_more μ Q (coarser_view state row hw i hi))

/-- No information is lost twice. If the initial record is already
compressed its cost must also be included. -/
theorem sum_charge : ∑ i ∈ range T, charge μ Q state row i =
    cost μ (state T) Q - cost μ (view state row 0) Q := by
  have h := sum_range_sub (fun i => cost μ (view state row i) Q) T
  rw [last_view] at h
  exact h

theorem total (hμ : ∀ x, 0 ≤ μ x)
    (hall : Function.Injective (fun x => (state 0 x, row x))) :
    ∑ i ∈ range T, charge μ Q state row i = cost μ (state T) Q := by
  rw [sum_charge, no_loss μ Q hμ (full_view state row hall), sub_zero]

/-- For a supplied read, the price of each write and the price of the
final shared choice exhaust the use loss. No common action level enters. -/
theorem use_split (hμ : ∀ x, 0 ≤ μ x)
    (hall : Function.Injective (fun x => (state 0 x, row x))) (a : S → A) :
    ∑ x, μ x * (best Q x - Q x (a (state T x))) =
    ∑ i ∈ range T, charge μ Q state row i +
      ∑ s, (best (score μ (state T) Q) s - score μ (state T) Q s (a s)) := by
  rw [total μ Q state row hμ hall]
  exact MergeCharge.split μ (state T) Q a

/-- One exact test of harmless forgetting. On the finer record there
exists an optimal read that factors through the coarser record. -/
theorem free_iff (hw : writes state row) (i : ℕ) (hi : i < T) : charge μ Q state row i = 0 ↔
    ∃ a : S × (Fin T → Option R) → A,
      (∑ x, μ x * (best Q x - Q x (a (view state row (i+1) x)))) =
        cost μ (view state row i) Q := by
  unfold charge
  rw [sub_eq_zero]
  constructor
  · intro h
    obtain ⟨a, ha⟩ := attained μ (view state row (i+1)) Q
    exact ⟨a, ha.trans h⟩
  · rintro ⟨a, ha⟩
    have hle := coarser_costs_more μ Q (coarser_view state row hw i hi)
    exact le_antisymm ((lower μ (view state row (i+1)) Q a).trans ha.le) hle

/-! For a quadratic use, whiten the desired read by the square root of its
curvature. Its conditional mean then has the following normal equations.
The cost of one write is half the squared move of this conditional mean.
Full support is unnecessary. -/

open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Conditional mean in normal-equation form on a finite history space. -/
def fitted (κ : Ω → K) (d : Ω → E) (a : K → E) : Prop :=
  ∀ u : K → E, ∑ x, μ x * ⟪d x - a (κ x), u (κ x)⟫ = 0

def risk (d f : Ω → E) := ∑ x, μ x * ‖d x - f x‖^2 / 2

omit [Fintype K] [Fintype L] [DecidableEq K] [DecidableEq L] in
theorem quadratic {κ : Ω → K} {proj : Ω → L} {d : Ω → E} {a : K → E}
    (ha : fitted μ κ d a) (hc : ∀ x y, κ x = κ y → proj x = proj y)
    (b : L → E) : risk μ d (b ∘ proj) =
      risk μ d (a ∘ κ) + risk μ (a ∘ κ) (b ∘ proj) := by
  obtain ⟨f, hf⟩ := lift_read hc b
  have hz := ha (fun k => a k - f k)
  simp only [hf] at hz
  conv_rhs => rw [← add_zero (risk μ d (a ∘ κ) + _), ← hz]
  unfold risk
  rw [← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun x _ => ?_
  simp only [Function.comp_apply]
  conv_lhs => rw [show d x - b (proj x) =
      (d x - a (κ x)) + (a (κ x) - b (proj x)) by abel, norm_add_sq_real]
  ring

variable (d : Ω → E) (a : ℕ → S × (Fin T → Option R) → E)

omit [Fintype S] [Fintype R] [DecidableEq S] [DecidableEq R] in

/-- At a single use every earlier write is charged for a squared difference
of conditional reads. The intervening rows are available on both sides
of the relevant comparison, except for the row being written. -/
theorem quadratic_total (hw : writes state row)
    (ha : ∀ i < T, fitted μ (view state row i) d (a i)) :
    risk μ d (a T ∘ view state row T) =
    risk μ d (a 0 ∘ view state row 0) +
    ∑ i ∈ range T, risk μ (a i ∘ view state row i) (a (i+1) ∘ view state row (i+1)) := by
  have h (i : ℕ) (hi : i ∈ range T) :
      risk μ (a i ∘ view state row i) (a (i+1) ∘ view state row (i+1)) =
      risk μ d (a (i+1) ∘ view state row (i+1)) - risk μ d (a i ∘ view state row i) := by
    rw [quadratic μ (ha i (mem_range.mp hi))
      (coarser_view state row hw i (mem_range.mp hi)) (a (i+1))]
    ring
  rw [sum_congr rfl h]
  have tel := sum_range_sub (fun i => risk μ d (a i ∘ view state row i)) T
  rw [tel]
  ring

end
end WriteCharge

#print axioms WriteCharge.coarser_costs_more
#print axioms WriteCharge.charge_nonneg
#print axioms WriteCharge.sum_charge
#print axioms WriteCharge.total
#print axioms WriteCharge.use_split
#print axioms WriteCharge.free_iff
#print axioms WriteCharge.quadratic
#print axioms WriteCharge.quadratic_total
