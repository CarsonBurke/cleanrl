import Mathlib.Tactic

/-!
# Distinct moving hinges are linearly independent

At p = 1 / (4 − y), multiplication by 4 − y moves the breakpoint to y = w.
Subtract the relation at y = 0. At the second active breakpoint (or y = 1
if there is only one), exactly the first active hinge has risen.
-/

namespace MovingHinges
open Finset

noncomputable def slack (w p : ℝ) := max (w * p) (4 * p - 1) - 2 * w * p

private lemma scaled (w y : ℝ) (hy : y ≤ 1) :
    slack w (1 / (4 - y)) * (4 - y) = max w y - 2 * w := by
  have hd : 0 < 4 - y := by linarith
  have cancel (u : ℝ) : u * (1 / (4 - y)) * (4 - y) = u := by field_simp
  rw [slack, sub_mul, max_mul_of_nonneg _ _ hd.le, cancel, cancel, sub_mul, cancel,
    one_mul, sub_sub_cancel]

theorem independent {ι : Type} [Fintype ι] (w : ι → ℝ)
    (hw : ∀ i, w i ∈ Set.Ioo (0 : ℝ) 1) (hinj : Function.Injective w) :
    LinearIndependent ℝ (fun i => fun p : Set.Ioo (0 : ℝ) (1/2) => slack (w i) (p : ℝ)) := by
  classical
  rw [Fintype.linearIndependent_iff]
  intro c hc k
  have eval (y : ℝ) (hy : y ≤ 1) : ∑ j, c j * (max (w j) y - 2 * w j) = 0 := by
    have hd : 0 < 4 - y := by linarith
    have hp : 1 / (4 - y) ∈ Set.Ioo (0 : ℝ) (1/2) :=
      ⟨one_div_pos.mpr hd, (div_lt_iff₀ hd).mpr (by linarith)⟩
    have h := congrFun hc ⟨_, hp⟩
    rw [Finset.sum_apply] at h
    simpa only [Pi.smul_apply, smul_eq_mul, Pi.zero_apply, sum_mul, mul_assoc,
      scaled _ _ hy, zero_mul] using congrArg (· * (4 - y)) h
  have rise (y : ℝ) (hy : y ≤ 1) : ∑ j, c j * (max (w j) y - w j) = 0 := by
    calc
      _ = (∑ j, c j * (max (w j) y - 2 * w j)) -
          ∑ j, c j * (max (w j) 0 - 2 * w j) := by
        rw [← sum_sub_distrib]
        refine sum_congr rfl fun j _ => ?_
        rw [max_eq_left (hw j).1.le]
        ring
      _ = _ := by rw [eval y hy, eval 0 zero_le_one, sub_self]
  by_contra hk
  let s := univ.filter fun j => c j ≠ 0
  obtain ⟨i, hi, hmin⟩ := s.exists_min_image w ⟨k, mem_filter.mpr ⟨mem_univ _, hk⟩⟩
  let t : Finset ℝ := insert 1 ((s.erase i).image w)
  have ht : 1 ∈ t := mem_insert_self _ _
  let y := t.min' ⟨1, ht⟩
  have hiy : w i < y := by
    refine (lt_min'_iff _ _).mpr ?_
    intro v hv
    rcases mem_insert.mp hv with rfl | hv
    · exact (hw i).2
    obtain ⟨j, hj, rfl⟩ := mem_image.mp hv
    obtain ⟨hne, hjs⟩ := mem_erase.mp hj
    exact lt_of_le_of_ne (hmin j hjs) (hinj.ne hne.symm)
  have h := rise y (t.min'_le 1 ht)
  rw [sum_eq_single i, max_eq_right hiy.le] at h
  · exact (mem_filter.mp hi).2 ((mul_eq_zero.mp h).resolve_right (sub_ne_zero.mpr hiy.ne'))
  · intro j hj hji
    by_cases hz : c j = 0
    · rw [hz, zero_mul]
    have hjs : j ∈ s.erase i := mem_erase.mpr ⟨hji, mem_filter.mpr ⟨hj, hz⟩⟩
    have hyj : y ≤ w j := t.min'_le _ (mem_insert_of_mem (mem_image_of_mem w hjs))
    rw [max_eq_left hyj, sub_self, mul_zero]
  · exact fun h => False.elim (h (mem_univ i))

#print axioms independent

end MovingHinges
