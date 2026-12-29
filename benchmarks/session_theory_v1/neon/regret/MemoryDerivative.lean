import ProgramRows
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# Changes of memory at a fixed physical row

Hold fixed the state, issued command, realized pay and landing. Vary
the incoming memory, including any parameter carried in the program.
The right-hand side of the resulting family of linear equations is
constant. Its derivative is an exact homogeneous equation. It can add
rank to the equations at one memory but never beyond the span of the
whole family. No derivative of the physical transition is used here.

All curves below are about the given continuation. The same physical
record is used throughout. Existence of the feature derivatives and
a common representation across the memories are substantive premises.
-/

namespace ProgramRows
noncomputable section
open scoped RealInnerProductSpace
open Finset NoiselessRead

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem homogeneous {t y : ℝ} {z : ℝ → E} {v θ : E} (hz : HasDerivAt z v t)
    (he : ∀ u, ⟪z u, θ⟫ = y) : ⟪v,θ⟫ = 0 := by
  have hd := hz.inner ℝ (hasDerivAt_const t θ)
  simp only [he, inner_zero_right, zero_add] at hd
  exact hd.unique (hasDerivAt_const _ _)

theorem derivative_mem [FiniteDimensional ℝ E] {t : ℝ} {z : ℝ → E} {v : E}
    {L : Submodule ℝ E} (hz : HasDerivAt z v t) (he : ∀ u, z u ∈ L) : v ∈ L := by
  have hh := homogeneous (θ := NoiselessRead.residual L v) (y := 0) hz
    (fun u => (L.mem_orthogonal _).mp (residual_mem L v) _ (he u))
  rw [self_residual] at hh
  exact (residual_zero L _).mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hh))

variable {S A B J : Type*} [Fintype J]
variable (D : Body S A) (P : Program S A B J) (F : Features S A B E)

theorem memory_test {r : Row S A} (hr : D.Lived r) {T : ℕ} {θ : E}
    (hq : Represents D P F T θ) {h : ℕ} (ht : h < T)
    {b : ℝ → B} {t : ℝ} {v : E}
    (hd : HasDerivAt (fun u => test P F r h (b u)) v t) :
    ⟪v, θ⟫ = 0 :=
  homogeneous hd (fun u => exact_row D P F hr hq ht (b u))

/-- Even without differentiability two readings of a real row have
exactly the same right-hand side. -/
theorem memory_difference {r : Row S A} (hr : D.Lived r) {T : ℕ} {θ : E}
    (hq : Represents D P F T θ) {h : ℕ} (ht : h < T) (b b' : B) :
    ⟪test P F r h b - test P F r h b', θ⟫ = 0 := by
  rw [inner_sub_left, exact_row D P F hr hq ht, exact_row D P F hr hq ht, sub_self]

/-- The derivative of an act contrast at a command the reference
actually issued. All direct effects of changing the context cancel.
The first argument of f can contain arbitrary state and memory changes
along the given curve. -/
theorem action_only {U : Type*} [NormedAddCommGroup U] [NormedSpace ℝ U]
    {t : ℝ} {a : ℝ → U} {v : U} {f : ℝ × U → E} {L : (ℝ × U) →L[ℝ] E}
    (ha : HasDerivAt a v t) (hf : HasFDerivAt f L (t, a t)) :
    HasDerivAt (fun u => f (u,a u) - f (u,a t)) (L (0,v)) t := by
  have hm := (hasDerivAt_id' t).prodMk ha
  have hc := (hasDerivAt_id' t).prodMk (hasDerivAt_const t (a t))
  have hp := hf.comp_hasDerivAt t hm
  have hq := hf.comp_hasDerivAt t hc
  have h := hp.fun_sub hq
  rw [← map_sub, show ((1,v) - (1,0) : ℝ × U) = (0,v) by ext <;> simp] at h
  exact h

variable {T : ℕ} {t : ℝ} {path : ℝ → Path S A B} {θ : E} {c : ℕ → E}

/-- Differentiate the reference through its own writes under a fixed
physical record. Only the comparison features need derivatives. -/
theorem life_derivative (hq : Represents D P F T θ)
    (hl : ∀ u, Linked P (path u) T)
    (hr : ∀ j < T, ∀ u, (path u).row j = (path t).row j)
    (ht : ∀ j < T, D.Lived ((path t).row j))
    (hc : ∀ j < T, HasDerivAt (fun u => comparison P F (path u) j) (c j) t) :
    HasDerivAt (fun u => reference D P (path u) T) ⟪∑ j ∈ range T, c j, θ⟫ t := by
  have hd := HasDerivAt.fun_sum (u := range T)
    (A := fun j u => comparison P F (path u) j) (A' := c)
    (fun j hj => hc j (mem_range.mp hj))
  have hi := hd.inner ℝ (hasDerivAt_const t θ)
  simp only [inner_zero_right, zero_add] at hi
  have he (u : ℝ) :
      ⟪∑ j ∈ range T, comparison P F (path u) j, θ⟫ +
        (∑ j ∈ range T, ((path t).row j).pay) = reference D P (path u) T := by
    have hf (j : ℕ) (hj : j < T) : D.Lived ((path u).row j) := by rw [hr j hj]; exact ht j hj
    rw [gap D P F (path u) hq (hl u) hf,
      sum_congr rfl (show ∀ j ∈ range T, ((path u).row j).pay = ((path t).row j).pay from
        fun j hj => congrArg Row.pay (hr j (mem_range.mp hj) u)), sub_add_cancel]
  have hn := hi.add_const (∑ j ∈ range T, ((path t).row j).pay)
  simp_rw [he] at hn
  exact hn

/-- If the span includes the memory variants of the row, the unknown
part of the whole derivative is exactly the unknown part of the
initial reference derivative. -/
theorem derivative_residual [FiniteDimensional ℝ E]
    {L : Submodule ℝ E} {v : E}
    (hl : ∀ u, Linked P (path u) T)
    (hs : ∀ u, ∀ j < T, stepFeature P F (path u) j ∈ L)
    (hv : HasDerivAt (fun u => startFeature P F (path u) T) v t)
    (hc : ∀ j < T, HasDerivAt (fun u => comparison P F (path u) j) (c j) t) :
    NoiselessRead.residual L (∑ j ∈ range T, c j) = NoiselessRead.residual L v := by
  have hd := HasDerivAt.fun_sum (u := range T)
    (A := fun j u => comparison P F (path u) j) (A' := c)
    (fun j hj => hc j (mem_range.mp hj))
  have hm : v - ∑ j ∈ range T, c j ∈ L := by
    apply derivative_mem (hv.fun_sub hd)
    intro u
    rw [← telescope P F (path u) (hl u), add_sub_cancel_left]
    exact L.sum_mem fun j hj => hs u j (mem_range.mp hj)
  have he := Submodule.starProjection_eq_self_iff.mpr hm
  rw [map_sub] at he
  unfold NoiselessRead.residual
  rw [sub_eq_iff_eq_add.mp he]
  abel

namespace TwoTurns

/-- First pay u, landing x, write b' = u b, last command b', last
pay v x b'. A candidate for initial value is m + n b. -/
def predicted (m n b : ℝ) := m + n * b
def last (v x a : ℝ) := v * x * a
def equation (u x m n v b : ℝ) := predicted m n b - last v x (u*b)

theorem realized (u x v b : ℝ) :
    predicted u (u*x*v) b = u + last v x (u*b) := by
  unfold predicted last
  ring

theorem slope (u x m n v b : ℝ) :
    HasDerivAt (equation u x m n v) (n - u*x*v) b := by
  unfold equation predicted last
  convert ((hasDerivAt_id' b).const_mul n |>.const_add m).fun_sub
    (((hasDerivAt_id' b).const_mul u).const_mul (v*x)) using 1
  ring

/-- At b=0 both observed rows together leave n completely free. -/
theorem at_zero (u x m n v : ℝ) :
    (equation u x m n v 0 = u ∧ last v x 0 = 0) ↔ m = u := by
  simp [equation, predicted, last]

/-- When the terminal coefficient is the same m, one additional
homogeneous equation identifies the slope of the whole course. -/
theorem tied (u x m n : ℝ) :
    (equation u x m n m 0 = u ∧ HasDerivAt (equation u x m n m) 0 0) ↔
    (m = u ∧ n = u^2*x) := by
  have he := slope u x m n m 0
  constructor
  · rintro ⟨hr,hs⟩
    have hm := (at_zero u x m n m).mp ⟨hr, by simp [last]⟩
    subst m
    exact ⟨rfl, by linarith [he.unique hs]⟩
  · rintro ⟨rfl,rfl⟩
    exact ⟨((at_zero _ _ _ _ _).mpr rfl).1, by convert he using 1; ring⟩

/-- With an unrelated terminal coefficient both signs of a nonzero
slope satisfy every memory variant of both observed rows. -/
theorem untied (u x : ℝ) (hn : u*x ≠ 0) :
    ∃ v w : ℝ, u*x*v ≠ u*x*w ∧
      (∀ b, equation u x u (u*x*v) v b = u ∧ equation u x u (u*x*w) w b = u) ∧
      last v x 0 = last w x 0 := by
  refine ⟨1,-1, ?_, fun b => ?_, by simp [last]⟩
  · intro h
    exact hn (by linarith)
  · simp only [equation, realized, add_sub_cancel_right, and_self]

end TwoTurns

end
end ProgramRows

#print axioms ProgramRows.derivative_mem
#print axioms ProgramRows.memory_test
#print axioms ProgramRows.memory_difference
#print axioms ProgramRows.action_only
#print axioms ProgramRows.life_derivative
#print axioms ProgramRows.derivative_residual
#print axioms ProgramRows.TwoTurns.at_zero
#print axioms ProgramRows.TwoTurns.tied
#print axioms ProgramRows.TwoTurns.untied
