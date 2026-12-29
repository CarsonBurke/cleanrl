import AdaptiveTie

/-!
# The evidence that survives a finite memory write

Consider two laws for U = (old memory, new row). Both the old memory
and the new memory are functions of U. The row can depend on the past
and the new memory may discard any part of U.

The overlap of the laws factors in two ways, before and after the
write. The exact extra squared risk for a fixed difference between the
two answers is the squared change in posterior probability times that
difference squared. We also compare this price to the loss of overlap
information, including at probability-zero outcomes.
-/

namespace AdaptiveTie.Row
open Real Finset
open scoped Classical
noncomputable section

variable {U Z W : Type*} [Fintype U] [Fintype Z] [Fintype W]

/-- Members of one memory cell. -/
def cell (f : U → Z) (z : Z) := Finset.univ.filter (fun u => f u = z)

theorem group_sum (f : U → Z) (v : U → ℝ) (g : Z → ℝ) :
    ∑ z, (∑ u ∈ cell f z, v u) * g z = ∑ u, v u * g (f u) := by
  simp only [cell, sum_filter, sum_mul, ite_mul, zero_mul]
  rw [sum_comm]
  simp

theorem group_total (f : U → Z) (v : U → ℝ) :
    ∑ z, ∑ u ∈ cell f z, v u = ∑ u, v u := by
  simpa using group_sum f v (fun _ => 1)

variable (r : Row U)

/-- Push both laws through the same memory map. -/
def push (f : U → Z) : Row Z where
  p z := ∑ u ∈ cell f z, r.p u
  q z := ∑ u ∈ cell f z, r.q u
  hp _ := sum_nonneg fun _ _ => r.hp _
  hq _ := sum_nonneg fun _ _ => r.hq _
  sumP := (group_total f r.p).trans r.sumP
  sumQ := (group_total f r.q).trans r.sumQ

theorem aff_nonneg : 0 ≤ r.aff := sum_nonneg fun _ _ => by positivity

theorem cell_le (f : U → Z) (z : Z) :
    ∑ u ∈ cell f z, √(r.p u) * √(r.q u) ≤ √((r.push f).p z) * √((r.push f).q z) :=
  Real.sum_sqrt_mul_sqrt_le (cell f z) r.hp r.hq

theorem aff_le (f : U → Z) : r.aff ≤ (r.push f).aff := by
  unfold aff
  rw [← group_total f (fun u => √(r.p u) * √(r.q u))]
  exact sum_le_sum fun z _ => r.cell_le f z

/-- Overlap of what the cell forgets, given the cell. Its weight in
the formula below is zero if either law never reaches the cell. -/
def inside (f : U → Z) (z : Z) :=
  ∑ u ∈ cell f z, √(r.p u / (r.push f).p z) * √(r.q u / (r.push f).q z)

theorem cell_factor (f : U → Z) (z : Z) :
    √((r.push f).p z) * √((r.push f).q z) * r.inside f z =
      ∑ u ∈ cell f z, √(r.p u) * √(r.q u) := by
  have hp := (r.push f).hp z
  have hq := (r.push f).hq z
  by_cases hz : √((r.push f).p z) * √((r.push f).q z) = 0
  · rw [hz, zero_mul]
    exact le_antisymm (sum_nonneg fun _ _ => by positivity) ((r.cell_le f z).trans_eq hz)
  have hp' : √((r.push f).p z) ≠ 0 := left_ne_zero_of_mul hz
  have hq' : √((r.push f).q z) ≠ 0 := right_ne_zero_of_mul hz
  rw [inside, mul_sum]
  refine sum_congr rfl fun u _ => ?_
  rw [Real.sqrt_div (r.hp u), Real.sqrt_div (r.hq u)]
  field_simp

theorem factor (f : U → Z) :
    ∑ z, √((r.push f).p z) * √((r.push f).q z) * r.inside f z = r.aff := by
  simp_rw [r.cell_factor f]
  exact group_total f _

/-- The ratio is a normalized geometric average of the conditional
affinities. This variant of the preceding identity is defined whenever
the two laws overlap on U. -/
def overlapRatio (f : U → Z) :=
  (∑ z, √((r.push f).p z) * √((r.push f).q z) * r.inside f z) / (r.push f).aff

def evidence := -Real.log r.aff

theorem ratio_bounds (f : U → Z) (ha : 0 < r.aff) :
    0 < r.overlapRatio f ∧ r.overlapRatio f ≤ 1 := by
  have hb := ha.trans_le (r.aff_le f)
  rw [overlapRatio, r.factor]
  exact ⟨div_pos ha hb, (div_le_one hb).mpr (r.aff_le f)⟩

/-- For r on (old memory, row), take old to be the first projection
and write to be the actual update. Use factor directly at zero overlap. -/
theorem evidence_write (old : U → Z) (write : U → W) (ha : 0 < r.aff) :
    (r.push write).evidence = (r.push old).evidence -
      Real.log (r.overlapRatio old) + Real.log (r.overlapRatio write) := by
  have ho := ha.trans_le (r.aff_le old)
  have hw := ha.trans_le (r.aff_le write)
  simp only [evidence, overlapRatio, r.factor, Real.log_div ha.ne' ho.ne',
    Real.log_div ha.ne' hw.ne']
  ring

/-- Risk for reading the law indicator under squared error. Multiply
by d² for two answers with separation d and a common visible offset. -/
def risk (p : ℝ) := ∑ u, r.mass p u * (r.post p u * (1 - r.post p u))

def lost (f : U → Z) (p : ℝ) :=
  ∑ u, r.mass p u * (r.post p u - (r.push f).post p (f u)) ^ 2

theorem push_avg (f : U → Z) (p : ℝ) (g : Z → ℝ) :
    (∑ z, (r.push f).mass p z * g z) = ∑ u, r.mass p u * g (f u) := by
  simp only [mass, push, add_mul, mul_assoc, sum_add_distrib, ← mul_sum, group_sum]

theorem orthogonal (f : U → Z) {p : ℝ} (hp : Valid p) (g : Z → ℝ) :
    ∑ u, r.mass p u * ((r.post p u - (r.push f).post p (f u)) * g (f u)) = 0 := by
  have he : ∑ z, (r.push f).mass p z * ((r.push f).post p z * g z) =
      ∑ u, r.mass p u * (r.post p u * g (f u)) := by
    simp only [← mul_assoc, posterior_mass _ hp]
    simp only [push, mul_assoc p, ← mul_sum, group_sum]
  rw [r.push_avg f p (fun z => (r.push f).post p z * g z)] at he
  simp only [sub_mul, mul_sub, sum_sub_distrib]
  exact sub_eq_zero.mpr he.symm

theorem price (f : U → Z) {p : ℝ} (hp : Valid p) :
    (r.push f).risk p = r.risk p + r.lost f p := by
  have he := r.orthogonal f hp (fun z => 1 - 2 * (r.push f).post p z)
  unfold risk lost
  rw [r.push_avg f p (fun z => (r.push f).post p z * (1 - (r.push f).post p z))]
  conv_rhs => rw [← sub_zero (_ + _), ← he]
  rw [← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

/-- New evidence about the law and evidence lost in the write. Either
term can be larger, including when every act is chosen from past rows. -/
theorem risk_write (old : U → Z) (write : U → W) {p : ℝ} (hp : Valid p) :
    (r.push write).risk p = (r.push old).risk p - r.lost old p + r.lost write p := by
  rw [r.price old hp, r.price write hp]
  ring

theorem lost_nonneg (f : U → Z) {p : ℝ} (hp : Valid p) : 0 ≤ r.lost f p :=
  sum_nonneg fun u _ => mul_nonneg (r.mass_nn hp u) (sq_nonneg _)

theorem no_loss (f : U → Z) {p : ℝ} (hp : Valid p) :
    r.lost f p = 0 ↔ ∀ u, 0 < r.mass p u → r.post p u = (r.push f).post p (f u) := by
  rw [lost, sum_eq_zero_iff_of_nonneg (fun u _ => mul_nonneg (r.mass_nn hp u) (sq_nonneg _))]
  constructor
  · intro h u hu
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((mul_eq_zero.mp (h u (mem_univ _))).resolve_left hu.ne'))
  · intro h u _
    rcases (r.mass_nn hp u).eq_or_lt with hz | hz
    · rw [← hz, zero_mul]
    · simp [h u hz]

private theorem square_avg {p : ℝ} (h : Valid p) (g : U → ℝ) :
    (∑ u, r.mass p u * g u) ^ 2 ≤ ∑ u, r.mass p u * (g u) ^ 2 := by
  have he := sum_sq_le_sum_mul_sum_of_sq_le_mul Finset.univ
    (r := fun u => r.mass p u * g u) (f := r.mass p) (g := fun u => r.mass p u * (g u) ^ 2)
    (fun u _ => r.mass_nn h u) (fun u _ => mul_nonneg (r.mass_nn h u) (sq_nonneg _))
    (fun _ _ => le_of_eq (by ring))
  rwa [r.mass_sum, one_mul] at he

/-- Direct application to the terminal state experiment. No positivity
of the path affinities or fixed amount of evidence is required. -/
theorem risk_bounds {p : ℝ} (h : Valid p) :
    (amp p * r.aff) ^ 2 ≤ r.risk p ∧ r.risk p ≤ amp p * r.aff / 2 := by
  rw [← r.one_step h]
  constructor
  · have hv := r.square_avg h (fun u => amp (r.post p u))
    simp_rw [amp_sq (r.post_valid h _)] at hv
    exact hv
  · rw [risk, sum_div]
    refine sum_le_sum fun u _ => ?_
    rw [← amp_sq (r.post_valid h u), mul_div_assoc]
    apply mul_le_mul_of_nonneg_left _ (r.mass_nn h u)
    have hn : 0 ≤ amp (r.post p u) := sqrt_nonneg _
    nlinarith [amp_le (r.post_valid h u)]

def gap (f : U → Z) (p : ℝ) := amp p * ((r.push f).aff - r.aff)

private theorem gap_eq (f : U → Z) {p : ℝ} (hp : Valid p) :
    r.gap f p = ∑ u, r.mass p u *
      (amp ((r.push f).post p (f u)) - amp (r.post p u)) := by
  rw [gap, mul_sub, ← (r.push f).one_step hp, ← r.one_step hp,
    r.push_avg f p (fun z => amp ((r.push f).post p z))]
  simp only [mul_sub, sum_sub_distrib]

private theorem weighted_gap (f : U → Z) {p : ℝ} (hp : Valid p)
    (g : Z → ℝ) (hg : ∀ z, 0 ≤ g z) :
    0 ≤ ∑ u, r.mass p u *
      ((amp ((r.push f).post p (f u)) - amp (r.post p u)) * g (f u)) := by
  simp only [sub_mul, mul_sub, sum_sub_distrib]
  apply sub_nonneg.mpr
  rw [← r.push_avg f p (fun z => amp ((r.push f).post p z) * g z)]
  simp only [← mul_assoc, posterior_amp _ hp]
  simp only [mul_assoc (amp p), ← mul_sum]
  apply mul_le_mul_of_nonneg_left _ (sqrt_nonneg _)
  rw [← group_sum f (fun u => √(r.p u) * √(r.q u)) g]
  exact sum_le_sum fun z _ => mul_le_mul_of_nonneg_right (r.cell_le f z) (hg z)

private theorem amp_diff {u v : ℝ} (hu : Valid u) (hv : Valid v) :
    (amp u - amp v) ^ 2 ≤ |u - v| := by
  have hnu : 0 ≤ amp u := sqrt_nonneg _
  have hnv : 0 ≤ amp v := sqrt_nonneg _
  have he : (amp u - amp v) ^ 2 ≤ |amp u ^ 2 - amp v ^ 2| := by
    rcases le_total (amp u) (amp v) with h | h
    · nlinarith [neg_le_abs (amp u ^ 2 - amp v ^ 2)]
    · nlinarith [le_abs_self (amp u ^ 2 - amp v ^ 2)]
  rw [amp_sq hu, amp_sq hv,
    show u * (1 - u) - v * (1 - v) = (u - v) * (1 - u - v) by ring, abs_mul] at he
  have hb : |1 - u - v| ≤ 1 := abs_le.mpr
    ⟨by linarith [hu.2, hv.2], by linarith [hu.1, hv.1]⟩
  exact he.trans (mul_le_of_le_one_right (abs_nonneg _) hb)

theorem fourth_le (f : U → Z) {p : ℝ} (hp : Valid p) :
    r.gap f p ^ 4 ≤ r.lost f p := by
  let g := fun u => amp ((r.push f).post p (f u)) - amp (r.post p u)
  have hs : (r.gap f p) ^ 2 ≤ ∑ u, r.mass p u * |r.post p u - (r.push f).post p (f u)| := by
    rw [r.gap_eq f hp]
    refine (r.square_avg hp g).trans (sum_le_sum fun u _ => ?_)
    apply mul_le_mul_of_nonneg_left _ (r.mass_nn hp u)
    rw [abs_sub_comm]
    exact amp_diff ((r.push f).post_valid hp _) (r.post_valid hp _)
  rw [show 4 = 2 * 2 by rfl, pow_mul]
  refine (pow_le_pow_left₀ (sq_nonneg _) hs 2).trans ?_
  have hb := r.square_avg hp (fun u => |r.post p u - (r.push f).post p (f u)|)
  simpa only [sq_abs, lost] using hb

theorem lost_le (f : U → Z) {p : ℝ} (hp : Valid p) :
    r.lost f p ≤ r.gap f p := by
  let v := (r.push f).post p
  have hg := r.weighted_gap f hp (fun z => 1 - 2 * amp (v z))
    (fun z => by linarith [amp_le ((r.push f).post_valid hp z)])
  have ho := r.orthogonal f hp (fun z => 1 - 2 * v z)
  refine le_trans ?_ ((add_le_of_nonpos_right ho.le).trans (sub_le_self (r.gap f p) hg))
  rw [r.gap_eq f hp, ← sum_sub_distrib, ← sum_add_distrib]
  unfold lost
  refine sum_le_sum fun u _ => ?_
  rw [← mul_sub, ← mul_add]
  apply mul_le_mul_of_nonneg_left _ (r.mass_nn hp u)
  dsimp [v]
  nlinarith [amp_sq (r.post_valid hp u), amp_sq ((r.push f).post_valid hp (f u)),
    sq_nonneg (amp (r.post p u) - amp ((r.push f).post p (f u)))]

/-- At a nondegenerate prior, preserving the overlap is equivalent to
preserving the posterior on every possible row. -/
theorem aff_eq_iff (f : U → Z) {p : ℝ} (hp : 0 < p) (hp' : p < 1) :
    (r.push f).aff = r.aff ↔
    ∀ u, 0 < r.mass p u → r.post p u = (r.push f).post p (f u) := by
  have h : Valid p := ⟨hp.le, hp'.le⟩
  rw [← r.no_loss f h]
  constructor
  · intro he
    have hg := r.lost_le f h
    simp only [gap, he, sub_self, mul_zero] at hg
    exact hg.antisymm (r.lost_nonneg f h)
  · intro he
    have hg := r.fourth_le f h
    rw [he] at hg
    have hz := le_antisymm hg (by positivity)
    have ha : 0 < amp p := Real.sqrt_pos.mpr (mul_pos hp (sub_pos.mpr hp'))
    have hb := (pow_eq_zero_iff (by decide : 4 ≠ 0)).mp hz
    exact sub_eq_zero.mp ((mul_eq_zero.mp hb).resolve_left ha.ne')

end
end AdaptiveTie.Row

#print axioms AdaptiveTie.Row.factor
#print axioms AdaptiveTie.Row.ratio_bounds
#print axioms AdaptiveTie.Row.evidence_write
#print axioms AdaptiveTie.Row.price
#print axioms AdaptiveTie.Row.risk_write
#print axioms AdaptiveTie.Row.no_loss
#print axioms AdaptiveTie.Row.risk_bounds
#print axioms AdaptiveTie.Row.fourth_le
#print axioms AdaptiveTie.Row.lost_le
#print axioms AdaptiveTie.Row.aff_eq_iff
