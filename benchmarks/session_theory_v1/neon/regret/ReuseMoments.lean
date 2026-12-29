import Mathlib.Tactic

/-!
# Reuse from two or three marks

Suppose the saving at delay `j` is a fixed, finite, nonnegative mixture of powers
of retention factors in `[0,1]`. Two marks bound every later saving. A third
bounds the error in the geometric lower estimate by a multiple of the weighted
variance. These are conditional bounds on savings at arbitrary delays. They
do not infer a mixture from three observations or select a horizon or an act.
-/

open Finset

namespace ReuseMoments

noncomputable section

/-- Remainder after removing the tangent to `x ↦ x ^ j` at `r`. -/
private def rem (x r : ℝ) (j : ℕ) : ℝ := x ^ j - r ^ j - j * r ^ (j - 1) * (x - r)

private lemma rem_succ (x r : ℝ) (j : ℕ) :
    rem x r (j + 1) = x * rem x r j + j * r ^ (j - 1) * (x - r) ^ 2 := by
  cases j with
  | zero => simp [rem]
  | succ j =>
    simp only [rem, Nat.succ_sub_one, Nat.cast_succ, pow_succ]
    ring

private lemma rem_two (x r : ℝ) : rem x r 2 = (x - r) ^ 2 := by
  norm_num [rem]
  ring

private lemma rem_bounds {x r : ℝ} (hx : x ∈ Set.Icc (0 : ℝ) 1)
    (hr : r ∈ Set.Icc (0 : ℝ) 1) (j : ℕ) :
    0 ≤ rem x r j ∧ rem x r j ≤ (j.choose 2 : ℝ) * (x - r) ^ 2 := by
  induction j with
  | zero => simp [rem]
  | succ j ih =>
    rw [rem_succ, Nat.choose_succ_succ j 1, Nat.choose_one_right, Nat.cast_add,
      add_comm (j : ℝ) (j.choose 2 : ℝ), add_mul]
    constructor
    · exact add_nonneg (mul_nonneg hx.1 ih.1)
        (mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg hr.1 _)) (sq_nonneg _))
    · exact add_le_add ((mul_le_of_le_one_left ih.1 hx.2).trans ih.2)
        (mul_le_mul_of_nonneg_right
          (mul_le_of_le_one_right (Nat.cast_nonneg _) (pow_le_one₀ hr.1 hr.2)) (sq_nonneg _))

structure Mixture (ι : Type*) [Fintype ι] where
  w : ι → ℝ
  q : ι → ℝ
  hw : ∀ i, 0 ≤ w i
  hq : ∀ i, q i ∈ Set.Icc (0 : ℝ) 1
  mass_pos : 0 < ∑ i, w i

namespace Mixture

variable {ι : Type*} [Fintype ι] (m : Mixture ι)

/-- Saving at delay `j`. -/
def g (j : ℕ) : ℝ := ∑ i, m.w i * m.q i ^ j

/-- Mean retention, as read from the first two marks. -/
def r : ℝ := m.g 1 / m.g 0

lemma g_zero_pos : 0 < m.g 0 := by simpa [g] using m.mass_pos

lemma r_mem : m.r ∈ Set.Icc (0 : ℝ) 1 := by
  refine ⟨div_nonneg ?_ m.g_zero_pos.le, (div_le_one m.g_zero_pos).mpr ?_⟩
  · exact sum_nonneg fun i _ => mul_nonneg (m.hw i) (pow_nonneg (m.hq i).1 _)
  · simp only [g, pow_one, pow_zero, mul_one]
    exact sum_le_sum fun i _ => mul_le_of_le_one_right (m.hw i) (m.hq i).2

/-- The linear term vanishes because the tangent is taken at the weighted mean. -/
private lemma sum_rem (j : ℕ) :
    ∑ i, m.w i * rem (m.q i) m.r j = m.g j - m.g 0 * m.r ^ j := by
  have h : m.g 1 - m.g 0 * m.r = 0 := by
    rw [r, mul_div_cancel₀ _ m.g_zero_pos.ne', sub_self]
  calc
    _ = ∑ i, (m.w i * m.q i ^ j - m.w i * m.r ^ j -
        (m.w i * m.q i - m.w i * m.r) * (j * m.r ^ (j - 1))) :=
      sum_congr rfl fun i _ => by unfold rem; ring
    _ = m.g j - m.g 0 * m.r ^ j - (m.g 1 - m.g 0 * m.r) * (j * m.r ^ (j - 1)) := by
      simp only [g, pow_zero, pow_one, mul_one, sum_sub_distrib, ← sum_mul]
    _ = _ := by rw [h, zero_mul, sub_zero]

/-- Error in the original units of saving, including at delays zero and one. -/
theorem error (j : ℕ) :
    0 ≤ m.g j - m.g 0 * m.r ^ j ∧
      m.g j - m.g 0 * m.r ^ j ≤ (j.choose 2 : ℝ) * (m.g 2 - m.g 0 * m.r ^ 2) := by
  rw [← m.sum_rem j, ← m.sum_rem 2, mul_sum]
  constructor
  · exact sum_nonneg fun i _ => mul_nonneg (m.hw i) (rem_bounds (m.hq i) m.r_mem j).1
  · refine sum_le_sum fun i _ => ?_
    rw [rem_two, mul_left_comm (j.choose 2 : ℝ)]
    exact mul_le_mul_of_nonneg_left (rem_bounds (m.hq i) m.r_mem j).2 (m.hw i)

/-- Two marks give a geometric lower bound and a constant upper bound. -/
theorem two_mark {j : ℕ} (hj : 1 ≤ j) :
    m.g 0 * m.r ^ j ≤ m.g j ∧ m.g j ≤ m.g 1 := by
  refine ⟨sub_nonneg.mp (m.error j).1, ?_⟩
  simp only [g, pow_one]
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
    (pow_le_of_le_one (m.hq i).1 (m.hq i).2 (Nat.ne_of_gt hj)) (m.hw i)

/-- The normalized error is bounded by the retention variance times `j choose 2`. -/
theorem three_mark (j : ℕ) :
    0 ≤ m.g j / m.g 0 - m.r ^ j ∧
      m.g j / m.g 0 - m.r ^ j ≤ (j.choose 2 : ℝ) * (m.g 2 / m.g 0 - m.r ^ 2) := by
  have h (k : ℕ) : m.g k / m.g 0 - m.r ^ k = (m.g k - m.g 0 * m.r ^ k) / m.g 0 := by
    rw [sub_div, mul_div_cancel_left₀ _ m.g_zero_pos.ne']
  rw [h j, h 2, ← mul_div_assoc]
  exact ⟨div_nonneg (m.error j).1 m.g_zero_pos.le,
    div_le_div_of_nonneg_right (m.error j).2 m.g_zero_pos.le⟩

/-- Zero retention variance certifies geometric reuse at every delay. -/
theorem exact_of_equal (h : m.g 0 * m.g 2 = m.g 1 ^ 2) (j : ℕ) :
    m.g j = m.g 0 * m.r ^ j := by
  have hz : m.g 2 - m.g 0 * m.r ^ 2 = 0 := by
    rw [r, div_pow, ← h]
    field_simp [m.g_zero_pos.ne']
    ring
  have e := m.error j
  rw [hz, mul_zero] at e
  exact sub_eq_zero.mp (le_antisymm e.2 e.1)

/-- Any nonnegative weighting of a prefix, using both upper bounds pointwise. -/
theorem weighted_bounds (a : ℕ → ℝ) (ha : ∀ j, 0 ≤ a j) (n : ℕ) :
    (∑ j ∈ range n, a j * (m.g 0 * m.r ^ j)) ≤ ∑ j ∈ range n, a j * m.g j ∧
    (∑ j ∈ range n, a j * m.g j) ≤ ∑ j ∈ range n, a j *
      min (if j = 0 then m.g 0 else m.g 1)
        (m.g 0 * m.r ^ j + (j.choose 2 : ℝ) * (m.g 2 - m.g 0 * m.r ^ 2)) := by
  constructor
  · exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (sub_nonneg.mp (m.error j).1) (ha j)
  · refine sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (le_min ?_ ?_) (ha j)
    · split
      · next h => rw [h]
      · next h => exact (m.two_mark (Nat.one_le_iff_ne_zero.mpr h)).2
    · exact sub_le_iff_le_add'.mp (m.error j).2

private def endpoints (b t : ℝ) (hb : 0 < b) (ht : t ∈ Set.Icc (0 : ℝ) 1) : Mixture Bool where
  w i := if i then b * t else b - b * t
  q i := if i then 1 else 0
  hw i := by
    cases i
    · exact sub_nonneg.mpr (mul_le_of_le_one_right hb.le ht.2)
    · exact mul_nonneg hb.le ht.1
  hq i := by cases i <;> simp
  mass_pos := by simpa [Fintype.sum_bool] using hb

/-- For any admissible first marks `b` and `b * t`, each two-mark bound is
attained at all delays by a single mixture. -/
theorem two_mark_sharp (b t : ℝ) (hb : 0 < b) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    ∃ lo : Mixture Unit, ∃ hi : Mixture Bool, (∀ j : ℕ, lo.g j = b * t ^ j) ∧
      hi.g 0 = b ∧ ∀ j : ℕ, 1 ≤ j → hi.g j = b * t := by
  let lo : Mixture Unit := ⟨fun _ => b, fun _ => t, fun _ => hb.le, fun _ => ht, by simpa using hb⟩
  refine ⟨lo, endpoints b t hb ht, ?_, ?_, ?_⟩
  · simp [g, lo]
  · simp [g, endpoints]
  · intro j hj
    simp [g, endpoints, zero_pow (Nat.ne_of_gt hj)]

/-- Equally weighted endpoints make the geometric estimate strict at delay two. -/
example : let m := endpoints 2 (1 / 2) (by norm_num) (by norm_num [Set.mem_Icc])
    m.g 0 = 2 ∧ m.g 1 = 1 ∧ m.g 2 = 1 ∧ m.g 0 * m.r ^ 2 < m.g 2 := by
  norm_num [g, r, endpoints, Fintype.sum_bool]

end Mixture

end

#print axioms Mixture.two_mark
#print axioms Mixture.two_mark_sharp
#print axioms Mixture.three_mark
#print axioms Mixture.exact_of_equal
#print axioms Mixture.weighted_bounds

end ReuseMoments
