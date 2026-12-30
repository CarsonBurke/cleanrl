import UseAfterWrite

/-!
# Which pasts a memory must keep apart

Item 308, with exogenous rows. In the profile table a cell is a past h
and a later situation z, including its date, intervening evidence and
current cue. Its mass is their joint probability times conditional mean
scale. Its truth is the optimal weighted answer given both h and z.
-/

namespace UseProfiles
open Finset UseAfterWrite
open scoped Classical
noncomputable section

variable {Ω K W H Z X I : Type*} [Fintype Ω]

/-- Ordered pairs count every disagreement twice. A zero-mass group costs zero. -/
def pairCost (s : Stage Ω) (f : Ω → K) (k : K) : ℝ :=
  (∑ i ∈ Stage.cell f k, ∑ j ∈ Stage.cell f k,
    s.mass i * s.mass j * (s.truth i - s.truth j) ^ 2) /
    (4 * ∑ i ∈ Stage.cell f k, s.mass i)

theorem cell_pairs (s : Stage Ω) (f : Ω → K) (k : K) :
    (∑ i ∈ Stage.cell f k, s.mass i * (s.mean f k - s.truth i) ^ 2 / 2) =
      pairCost s f k := by
  let q (i : Ω) := s.mass i * (s.mean f k - s.truth i) ^ 2 / 2
  let u (i : Ω) := s.mass i * (s.mean f k - s.truth i)
  have hu : ∑ i ∈ Stage.cell f k, u i = 0 := s.centered f k
  have expand (i j : Ω) :
      s.mass i * s.mass j * (s.truth i - s.truth j) ^ 2 =
        q i * (2 * s.mass j) + s.mass i * (2 * q j) - u i * (2 * u j) := by
    unfold q u
    ring
  unfold pairCost
  by_cases hz : ∑ i ∈ Stage.cell f k, s.mass i = 0
  · have h := (sum_eq_zero_iff_of_nonneg (s := Stage.cell f k)
      (f := s.mass) (fun i _ => s.nn i)).mp hz
    rw [hz, mul_zero, div_zero]
    exact sum_eq_zero fun i hi => by rw [h i hi, zero_mul, zero_div]
  apply (eq_div_iff (mul_ne_zero (by norm_num : (4 : ℝ) ≠ 0) hz)).mpr
  change (∑ i ∈ Stage.cell f k, q i) * _ = _
  simp only [expand, sum_sub_distrib, sum_add_distrib, ← mul_sum, ← sum_mul, hu]
  ring

theorem price_pairs (s : Stage Ω) (f : Ω → K) :
    s.bestLoss f = ∑ k ∈ univ.image f, pairCost s f k := by
  unfold Stage.bestLoss Stage.loss Stage.gap
  rw [← sum_fiberwise_of_maps_to (s := univ) (t := univ.image f)
    (g := f) (fun i hi => mem_image_of_mem _ hi)]
  refine sum_congr rfl fun k _ => ?_
  rw [← cell_pairs]
  refine sum_congr rfl fun i hi => ?_
  rw [Stage.answer, (mem_filter.mp hi).2]

theorem price_zero_iff (s : Stage Ω) (f : Ω → K) :
    s.bestLoss f = 0 ↔ ∀ i j, f i = f j → 0 < s.mass i → 0 < s.mass j →
      s.truth i = s.truth j := by
  constructor
  · intro h
    have eq (i : Ω) (hi : 0 < s.mass i) : s.mean f (f i) = s.truth i := by
      have hz := (sum_eq_zero_iff_of_nonneg (s := univ)
        (f := fun j => s.mass j * (s.answer f j - s.truth j) ^ 2 / 2)
        (fun j _ => by have := s.nn j; positivity)).mp h i (mem_univ i)
      have hmul := (div_eq_zero_iff.mp hz).resolve_right (by norm_num)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((mul_eq_zero.mp hmul).resolve_left hi.ne'))
    intro i j hij hi hj
    rw [← eq i hi, ← eq j hj, hij]
  · intro h
    rw [price_pairs]
    refine sum_eq_zero fun k _ => ?_
    unfold pairCost
    refine div_eq_zero_iff.mpr (.inl ?_)
    refine sum_eq_zero fun i hi => sum_eq_zero fun j hj => ?_
    have he := (mem_filter.mp hi).2.trans (mem_filter.mp hj).2.symm
    rcases (s.nn i).eq_or_lt with h₁ | h₁
    · rw [← h₁, zero_mul, zero_mul]
    rcases (s.nn j).eq_or_lt with h₂ | h₂
    · rw [← h₂, mul_zero, zero_mul]
    simp [h i j he h₁ h₂]

/-- The readout keeps the later situation. Only the past passes through the writer. -/
def key (write : H → W) (hz : H × Z) : W × Z := (write hz.1, hz.2)

def Clash (s : Stage (H × Z)) (h g : H) : Prop :=
  ∃ z, 0 < s.mass (h, z) ∧ 0 < s.mass (g, z) ∧ s.truth (h, z) ≠ s.truth (g, z)

/-- A free write is exactly a proper coloring of the conflict relation. -/
theorem free_write_iff [Fintype H] [Fintype Z] (s : Stage (H × Z)) (write : H → W) :
    s.bestLoss (key write) = 0 ↔ ∀ h g, Clash s h g → write h ≠ write g := by
  rw [price_zero_iff]
  constructor
  · rintro he h g ⟨z, hh, hg, hne⟩ hw
    exact hne (he (h, z) (g, z) (by simp [key, hw]) hh hg)
  · rintro sep ⟨h, z⟩ ⟨g, t⟩ he hh hg
    simp only [key, Prod.mk.injEq] at he
    rcases he with ⟨hw, rfl⟩
    exact of_not_not fun hne => sep h g ⟨z, hh, hg, hne⟩ hw

/-- Replace the raw truth by its best answer before the write. This leaves
exactly the additional loss caused by the write, with all other noise removed. -/
def profile (s : Stage Ω) (f : Ω → K) : Stage Ω := { s with truth := s.answer f }

theorem readout_charge (s : Stage Ω) (f : Ω → K) (g : K → W) :
    s.bestLoss (g ∘ f) - s.bestLoss f = (profile s f).bestLoss (g ∘ f) := by
  let p := profile s f
  let k := g ∘ f
  have split (a : W → ℝ) : s.loss (a ∘ k) = s.bestLoss f + p.loss (a ∘ k) :=
    s.projection f (a ∘ g)
  apply le_antisymm
  · rw [sub_le_iff_le_add']
    exact (s.optimal k (p.mean k)).trans_eq (split _)
  · rw [le_sub_iff_add_le']
    exact (add_le_add le_rfl (p.optimal k (s.mean k))).trans_eq (split _).symm

/-- The ordered-pair formula applied to the actual write and later use of item 304. -/
theorem stream_price (L : Stream Ω W X I) {t j : ℕ} (h : t < j) :
    L.price t j = ∑ k ∈ univ.image (L.key (t+1) j),
      pairCost (profile (L.use j) (L.key t j)) (L.key (t+1) j) k := by
  rw [← L.drop h, Stream.error, Stream.error, L.after h, readout_charge, price_pairs]
  congr 2
  exact Subsingleton.elim _ _

/-- No later use loses anything exactly when the fine answers agree within
each retained key on the positive-weight worlds of that use. -/
theorem stream_free_iff (L : Stream Ω W X I) (T t : ℕ) :
    L.charge T t = 0 ↔ ∀ j < T, t < j → ∀ i l,
      L.key (t+1) j i = L.key (t+1) j l →
      0 < (L.use j).mass i → 0 < (L.use j).mass l → L.best t j i = L.best t j l := by
  unfold Stream.charge
  rw [sum_eq_zero_iff_of_nonneg (by
    intro j _
    split
    · exact (L.use j).gap_nn _ _
    · exact le_rfl)]
  simp only [mem_range, ite_eq_right_iff]
  refine forall_congr' fun j => forall_congr' fun _ => forall_congr' fun h => ?_
  rw [← L.drop h, Stream.error, Stream.error, L.after h, readout_charge, price_zero_iff]
  rfl

#print axioms cell_pairs
#print axioms price_pairs
#print axioms free_write_iff
#print axioms readout_charge
#print axioms stream_price
#print axioms stream_free_iff

end
end UseProfiles
