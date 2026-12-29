import NoiselessRead

/-!
# How repeated unresolved action comparisons add up

Compare an issued act with one supplied alternative at each time. Its
feature difference is cᵢ, alternative minus issued. The fitted centre
does not favour the alternative. We bound the sum of squared positive
gaps in true value, so mistakes of opposite signs cannot cancel.

Only a fixed common coefficient and the features still outside the
span at each turn enter the proof. No probability law on the rows
is required. The first bound uses their Gram matrix. The second
counts how quickly later equations settle the comparisons. The delay
is a property of the given rows, never a cut in the objective.
-/

namespace NoiselessRead
noncomputable section
open scoped RealInnerProductSpace
open Finset Submodule

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {I : Type*} [Fintype I]

/-- K can be the largest eigenvalue of the Gram matrix. -/
def Frame (u : I → E) (K : ℝ) : Prop :=
  ∀ a : I → ℝ, ‖∑ i, a i • u i‖ ^ 2 ≤ K * ∑ i, a i ^ 2

theorem frame_read {u : I → E} {K : ℝ} (hk : 0 ≤ K) (h : Frame u K) (v : E) :
    ∑ i, ⟪u i,v⟫ ^ 2 ≤ K * ‖v‖ ^ 2 := by
  let a : I → ℝ := fun i => ⟪u i,v⟫
  have he : ⟪∑ i, a i • u i,v⟫ = ∑ i, a i ^ 2 := by
    simp only [sum_inner, real_inner_smul_left, a, pow_two]
  have hb := real_inner_mul_inner_self_le (∑ i, a i • u i) v
  simp only [he, real_inner_self_eq_norm_sq] at hb
  have hc := hb.trans (mul_le_mul_of_nonneg_right (h a) (sq_nonneg ‖v‖))
  change ∑ i, a i ^ 2 ≤ K * ‖v‖ ^ 2
  rcases (show 0 ≤ ∑ i, a i ^ 2 from sum_nonneg fun _ _ => sq_nonneg _).eq_or_lt with hz | hz
  · exact hz.ge.trans (mul_nonneg hk (sq_nonneg _))
  · exact le_of_mul_le_mul_left (by convert hc using 1; ring) hz

/-- A computable upper bound using only pairwise inner products. -/
theorem gram_bound (u : I → E) {K : ℝ} (h : ∀ i, ∑ j, |⟪u i,u j⟫| ≤ K) :
    Frame u K := by
  intro a
  let g (i j : I) := a i ^ 2 * |⟪u i,u j⟫|
  have hb : ∑ i, ∑ j, g i j ≤ K * ∑ i, a i ^ 2 := by
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    unfold g
    rw [← mul_sum, mul_comm K]
    exact mul_le_mul_of_nonneg_left (h i) (sq_nonneg _)
  have hpoint (i j : I) : 2 * ⟪a i • u i, a j • u j⟫ ≤ g i j + g j i := by
    unfold g
    rw [real_inner_smul_left, real_inner_smul_right, real_inner_comm (u i) (u j)]
    have he := le_abs_self (a i * (a j * ⟪u i,u j⟫))
    rw [abs_mul, abs_mul] at he
    have hf := mul_nonneg (sq_nonneg (|a i| - |a j|)) (abs_nonneg ⟪u i,u j⟫)
    rw [sub_sq, sq_abs, sq_abs] at hf
    linarith
  have he : 2 * ‖∑ i, a i • u i‖ ^ 2 ≤ (∑ i, ∑ j, g i j) + ∑ i, ∑ j, g j i := by
    rw [← real_inner_self_eq_norm_sq, sum_inner, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [inner_sum, mul_sum, ← sum_add_distrib]
    exact sum_le_sum fun j _ => hpoint i j
  rw [sum_comm (f := fun i j => g j i)] at he
  linarith

variable [FiniteDimensional ℝ E]

def pending (S : I → Submodule ℝ E) (c : I → E) (i : I) := residual (S i) (c i)

theorem cumulative (S₀ : Submodule ℝ E) (S : I → Submodule ℝ E) (c : I → E)
    (θ : E) (hs : ∀ i, S₀ ≤ S i)
    (ha : ∀ i, ⟪c i,(S i).starProjection θ⟫ ≤ 0)
    {K : ℝ} (hk : 0 ≤ K) (hf : Frame (pending S c) K) :
    ∑ i, (max 0 ⟪c i,θ⟫) ^ 2 ≤ K * (‖θ‖ ^ 2 - ‖S₀.starProjection θ‖ ^ 2) := by
  have he : ‖θ‖ ^ 2 - ‖S₀.starProjection θ‖ ^ 2 = ‖residual S₀ θ‖ ^ 2 := by
    linarith [split_norm S₀ θ]
  rw [he]
  refine le_trans (sum_le_sum fun i _ => ?_) (frame_read hk hf (residual S₀ θ))
  have hz := ((S i).mem_orthogonal' _).mp (residual_mem (S i) (c i)) _
    (hs i (S₀.starProjection_apply_mem θ))
  rw [pending, show residual S₀ θ = θ - S₀.starProjection θ by rfl, inner_sub_right, hz, sub_zero,
    residual, inner_sub_left, (S i).inner_starProjection_left_eq_right]
  rcases le_total ⟪c i,θ⟫ 0 with h | h
  · rw [max_eq_left h, zero_pow (by decide : 2 ≠ 0)]
    exact sq_nonneg _
  · rw [max_eq_right h]
    exact pow_le_pow_left₀ h (by linarith [ha i]) _

/-- The cost of tracking the fitted centre is exactly the energy it
has recovered. Changes in orthogonal directions do not interfere. -/
theorem centre_shift {S T : Submodule ℝ E} (h : S ≤ T) (θ : E) :
    ‖T.starProjection θ - S.starProjection θ‖ ^ 2 =
      ‖T.starProjection θ‖ ^ 2 - ‖S.starProjection θ‖ ^ 2 := by
  have hs := S.starProjection_apply_mem θ
  have he : ⟪S.starProjection θ, T.starProjection θ⟫ = ‖S.starProjection θ‖ ^ 2 := by
    rw [projection_reads (h hs), ← projection_reads hs θ, real_inner_self_eq_norm_sq]
  rw [norm_sub_sq_real, real_inner_comm, he]
  ring

theorem shift_sum (S : ℕ → Submodule ℝ E) (hs : Monotone S) (θ : E) (N d : ℕ) :
    ∑ i ∈ range N, ‖(S (i+d)).starProjection θ - (S i).starProjection θ‖ ^ 2 ≤
      d * (‖θ‖ ^ 2 - ‖(S 0).starProjection θ‖ ^ 2) := by
  let e (i : ℕ) := ‖(S i).starProjection θ‖ ^ 2
  have hstep (i : ℕ) :
      ‖(S (i+d)).starProjection θ - (S i).starProjection θ‖ ^ 2 = e (i+d) - e i :=
    centre_shift (hs (Nat.le_add_right i d)) θ
  simp_rw [hstep]
  have he : ∑ i ∈ range N, (e (i+d) - e i) = ∑ j ∈ range d, (e (N+j) - e j) := by
    simp_rw [add_comm _ d, sum_sub_distrib]
    have h₁ := sum_range_add e N d
    have h₂ := sum_range_add e d N
    rw [add_comm d N] at h₂
    linarith
  rw [he]
  have hb (j : ℕ) : e (N+j) - e j ≤ ‖θ‖ ^ 2 - e 0 := by
    have hm : e 0 ≤ e j := by
      have hv := centre_shift (hs (Nat.zero_le j)) θ
      unfold e
      linarith [sq_nonneg ‖(S j).starProjection θ - (S 0).starProjection θ‖]
    exact sub_le_sub (pow_le_pow_left₀ (norm_nonneg _) ((S (N+j)).norm_starProjection_apply_le θ) 2) hm
  exact (sum_le_sum fun j _ => hb j).trans_eq (by simp [e, mul_sub])

/-- The alternative's positive advantage in the true body can exceed
the later uncertainty only by what the fitted centre has since moved. -/
theorem delayed (S : ℕ → Submodule ℝ E) (hs : Monotone S) (θ : E)
    (N d : ℕ) (c : ℕ → E) {R L : ℝ} (hr : ‖θ‖ ≤ R)
    (hc : ∀ i < N, ‖c i‖ ≤ L) (ha : ∀ i < N, ⟪c i,(S i).starProjection θ⟫ ≤ 0) :
    ∑ i ∈ range N, (max 0 (⟪c i,θ⟫ -
      width (S (i+d)) ((S (i+d)).starProjection θ) (c i) R)) ^ 2 ≤
      L ^ 2 * (d * (‖θ‖ ^ 2 - ‖(S 0).starProjection θ‖ ^ 2)) := by
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (shift_sum S hs θ N d) (sq_nonneg L))
  rw [mul_sum]
  refine sum_le_sum fun i hi => ?_
  have ht := mem_range.mp hi
  let v := (S (i+d)).starProjection θ - (S i).starProjection θ
  have hb := read_bound (S := S (i+d)) (v := θ) (m := (S (i+d)).starProjection θ)
    rfl hr (c i)
  have hp : ⟪c i,v⟫ ≤ L * ‖v‖ :=
    (le_abs_self _).trans ((abs_real_inner_le_norm _ _).trans
      (mul_le_mul_of_nonneg_right (hc i ht) (norm_nonneg _)))
  have hn : 0 ≤ L * ‖v‖ :=
    mul_nonneg ((norm_nonneg _).trans (hc i ht)) (norm_nonneg _)
  rw [← mul_pow]
  apply pow_le_pow_left₀ (le_max_left _ _)
  refine max_le hn ?_
  have he : ⟪c i,v⟫ = ⟪c i,(S (i+d)).starProjection θ⟫ - ⟪c i,(S i).starProjection θ⟫ :=
    inner_sub_right _ _ _
  linarith [ha i ht, (abs_le.mp hb).2]

/-- Exact coverage within d turns makes the remaining width vanish.
Extend S constantly beyond the record to stop the bound at its end. -/
theorem settled_later (S : ℕ → Submodule ℝ E) (hs : Monotone S) (θ : E)
    (N d : ℕ) (c : ℕ → E) {L : ℝ}
    (hc : ∀ i < N, ‖c i‖ ≤ L) (ha : ∀ i < N, ⟪c i,(S i).starProjection θ⟫ ≤ 0)
    (hd : ∀ i < N, c i ∈ S (i+d)) :
    ∑ i ∈ range N, (max 0 ⟪c i,θ⟫) ^ 2 ≤
      L ^ 2 * (d * (‖θ‖ ^ 2 - ‖(S 0).starProjection θ‖ ^ 2)) := by
  refine le_trans ?_ (delayed S hs θ N d c le_rfl hc ha)
  apply le_of_eq
  exact sum_congr rfl fun i hi => by
    simp [width, (residual_zero _ _).mpr (hd i (mem_range.mp hi))]

end
end NoiselessRead

#print axioms NoiselessRead.frame_read
#print axioms NoiselessRead.gram_bound
#print axioms NoiselessRead.cumulative
#print axioms NoiselessRead.centre_shift
#print axioms NoiselessRead.shift_sum
#print axioms NoiselessRead.delayed
#print axioms NoiselessRead.settled_later
