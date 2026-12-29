import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic

/-!
# What exact lived equations settle about a given act read

An arbitrary, possibly adaptive, record supplies linear equations
⟪zᵢ,θ⟫ = yᵢ. This file conditions on the equations, path by path. No
independence, distributional assumption, or positive sampling floor
is needed. A read can be an act contrast, a directional derivative,
or any fixed linear functional selected after the record is known.

The sharpness statements concern all coefficients satisfying the
equations and an optional norm bound. A known body law can impose
further restrictions. Conditioning on all the information in a
landing can differ from conditioning only on the equations it gives.
-/

namespace NoiselessRead
noncomputable section
open scoped RealInnerProductSpace Classical
open Submodule

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
variable {I : Type*}

/-- The part of a read that the rows leave open. -/
def residual (S : Submodule ℝ E) (c : E) := c - S.starProjection c

def rows (z : I → E) := span ℝ (Set.range z)

def Fits (z : I → E) (y : I → ℝ) (v : E) := ∀ i, ⟪z i, v⟫ = y i

theorem residual_mem (S : Submodule ℝ E) (c : E) : residual S c ∈ Sᗮ :=
  sub_starProjection_mem_orthogonal c

theorem residual_zero (S : Submodule ℝ E) (c : E) : residual S c = 0 ↔ c ∈ S := by
  rw [residual, sub_eq_zero, eq_comm, starProjection_eq_self_iff]

theorem residual_project (S : Submodule ℝ E) (c : E) : S.starProjection (residual S c) = 0 :=
  eq_starProjection_of_mem_orthogonal S.zero_mem (by simpa using residual_mem S c)

theorem projection_reads {S : Submodule ℝ E} {x : E} (hx : x ∈ S) (v : E) :
    ⟪x, S.starProjection v⟫ = ⟪x, v⟫ := by
  rw [← S.inner_starProjection_left_eq_right, starProjection_eq_self_iff.mpr hx]

theorem fits_iff {z : I → E} {y : I → ℝ} {θ : E} (h : Fits z y θ) (v : E) :
    Fits z y v ↔ (rows z).starProjection v = (rows z).starProjection θ := by
  constructor
  · intro hv
    have hall : rows z ≤ LinearMap.ker (innerₗ E (v - θ)) := by
      apply span_le.mpr
      rintro _ ⟨i, rfl⟩
      apply LinearMap.mem_ker.mpr
      change ⟪v - θ, z i⟫ = 0
      rw [real_inner_comm, inner_sub_right, hv, h, sub_self]
    have hd : v - θ ∈ (rows z)ᗮ :=
      ((rows z).mem_orthogonal' _).mpr fun x hx => LinearMap.mem_ker.mp (hall hx)
    rw [← sub_eq_zero, ← map_sub]
    exact eq_starProjection_of_mem_orthogonal (rows z).zero_mem (by simpa)
  · intro hv i
    have hz : z i ∈ rows z := subset_span (Set.mem_range_self i)
    rw [← projection_reads hz v, hv, projection_reads hz, h]

theorem projection_fit {z : I → E} {y : I → ℝ} {θ : E} (h : Fits z y θ) :
    Fits z y ((rows z).starProjection θ) :=
  (fits_iff h _).mpr (starProjection_eq_self_iff.mpr ((rows z).starProjection_apply_mem _))

theorem split_norm (S : Submodule ℝ E) (v : E) :
    ‖v‖ ^ 2 = ‖S.starProjection v‖ ^ 2 + ‖residual S v‖ ^ 2 := by
  have hp := (S.mem_orthogonal _).mp (residual_mem S v) _ (S.starProjection_apply_mem v)
  have hh := norm_add_sq_real (S.starProjection v) (residual S v)
  rw [hp, mul_zero, add_zero, residual, add_sub_cancel] at hh
  exact hh

/-- The unique minimum norm solution follows from this exact identity. -/
theorem fit_energy {z : I → E} {y : I → ℝ} {θ v : E} (h : Fits z y θ) (hv : Fits z y v) :
    ‖v‖ ^ 2 = ‖(rows z).starProjection θ‖ ^ 2 + ‖v - (rows z).starProjection θ‖ ^ 2 := by
  rw [← (fits_iff h v).mp hv]
  exact split_norm (rows z) v

theorem residual_pair (S : Submodule ℝ E) (c v : E) :
    ⟪residual S c, residual S v⟫ = ⟪c, v⟫ - ⟪c, S.starProjection v⟫ := by
  have hp := (S.mem_orthogonal _).mp (residual_mem S v) _ (S.starProjection_apply_mem c)
  unfold residual at *
  rw [inner_sub_left, hp, sub_zero, inner_sub_right]

theorem self_residual (S : Submodule ℝ E) (c : E) :
    ⟪c, residual S c⟫ = ‖residual S c‖ ^ 2 := by
  have hp := (S.mem_orthogonal _).mp (residual_mem S c) _ (S.starProjection_apply_mem c)
  unfold residual at hp ⊢
  conv_rhs => rw [← real_inner_self_eq_norm_sq, inner_sub_left]
  rw [hp, sub_zero]

/-- A read outside the span can take any value in the unbounded class. -/
theorem unseen {S : Submodule ℝ E} {c : E} (hc : c ∉ S) (v : E) (t : ℝ) :
    ∃ w : E, S.starProjection w = S.starProjection v ∧ ⟪c, w⟫ = t := by
  have hn : ‖residual S c‖ ≠ 0 := norm_ne_zero_iff.mpr (mt (residual_zero S c).mp hc)
  refine ⟨v + ((t - ⟪c,v⟫) / ‖residual S c‖ ^ 2) • residual S c, ?_, ?_⟩
  · simp [map_add, residual_project]
  rw [inner_add_right, real_inner_smul_right, self_residual, div_mul_cancel₀ _ (pow_ne_zero _ hn)]
  ring

theorem settled_iff {z : I → E} {y : I → ℝ} {θ : E} (h : Fits z y θ) (c : E) :
    (∀ v, Fits z y v → ⟪c, v⟫ = ⟪c, θ⟫) ↔ c ∈ rows z := by
  constructor
  · intro ha
    by_contra hc
    obtain ⟨v, hv, he⟩ := unseen hc θ (⟪c, θ⟫ + 1)
    linarith [ha v ((fits_iff h v).mpr hv)]
  · intro hc v hv
    rw [← projection_reads hc v, (fits_iff h v).mp hv, projection_reads hc]

/-- The exact radius of the possible answers. R bounds the norm of
the true coefficient in the chosen coordinates. -/
def width (S : Submodule ℝ E) (m c : E) (R : ℝ) :=
  Real.sqrt (R ^ 2 - ‖m‖ ^ 2) * ‖residual S c‖

theorem width_nonneg (S : Submodule ℝ E) (m c : E) (R : ℝ) :
    0 ≤ width S m c R := by unfold width; positivity

theorem read_bound {S : Submodule ℝ E} {v m : E} {R : ℝ} (hm : S.starProjection v = m)
    (hr : ‖v‖ ≤ R) (c : E) :
    |⟪c, v⟫ - ⟪c, m⟫| ≤ width S m c R := by
  subst m
  rw [← residual_pair]
  refine (abs_real_inner_le_norm _ _).trans ?_
  rw [width, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
  apply Real.le_sqrt_of_sq_le
  linarith [split_norm S v, pow_le_pow_left₀ (norm_nonneg _) hr 2]

theorem attain {S : Submodule ℝ E} {m : E} {R : ℝ} (hm : m ∈ S)
    (hr : ‖m‖ ≤ R) (c : E) (a : ℝ) (ha : |a| ≤ width S m c R) :
    ∃ v, S.starProjection v = m ∧ ‖v‖ ≤ R ∧ ⟪c, v⟫ = ⟪c, m⟫ + a := by
  have hnm : S.starProjection m = m := starProjection_eq_self_iff.mpr hm
  by_cases hc : residual S c = 0
  · have hz : a = 0 := by simpa [width, hc] using ha
    exact ⟨m, hnm, hr, by rw [hz, add_zero]⟩
  have hn : 0 < ‖residual S c‖ := norm_pos_iff.mpr hc
  let t := a / ‖residual S c‖ ^ 2
  have hproj : S.starProjection (m + t • residual S c) = m := by
    simp [hnm, residual_project]
  refine ⟨m + t • residual S c, hproj, ?_, ?_⟩
  · have he : ⟪m, residual S c⟫ = 0 := (S.mem_orthogonal _).mp (residual_mem S c) m hm
    have hb : 0 ≤ R ^ 2 - ‖m‖ ^ 2 :=
      sub_nonneg.mpr (pow_le_pow_left₀ (norm_nonneg _) hr 2)
    have hq := pow_le_pow_left₀ (abs_nonneg a) ha 2
    rw [sq_abs, width, mul_pow, Real.sq_sqrt hb] at hq
    have ht : t ^ 2 * ‖residual S c‖ ^ 2 ≤ R ^ 2 - ‖m‖ ^ 2 := by
      unfold t
      field_simp
      linarith
    have hp : ‖m + t • residual S c‖ ^ 2 ≤ R ^ 2 := by
      rw [norm_add_sq_real, real_inner_smul_right, he, norm_smul, Real.norm_eq_abs, mul_pow,
        sq_abs]
      linarith
    nlinarith [norm_nonneg (m + t • residual S c), norm_nonneg m]
  · rw [inner_add_right, real_inner_smul_right, self_residual]
    exact congrArg (⟪c,m⟫ + ·) (div_mul_cancel₀ _ (pow_ne_zero 2 hn.ne'))

/-- For each proposed answer b there is a compatible coefficient with
absolute error at least the radius. Thus squaring the radius is the
exact minimax squared error of a scalar read. -/
theorem minimax {z : I → E} {y : I → ℝ} {θ : E} {R : ℝ}
    (h : Fits z y θ) (hr : ‖θ‖ ≤ R) (c : E) :
    let S := rows z
    let m := S.starProjection θ
    let r := width S m c R
    (∀ v, Fits z y v → ‖v‖ ≤ R → |⟪c, v⟫ - ⟪c, m⟫| ≤ r) ∧
    (∀ b : ℝ, ∃ v, Fits z y v ∧ ‖v‖ ≤ R ∧ r ≤ |⟪c, v⟫ - b|) := by
  intro S m r
  have hm : m ∈ S := S.starProjection_apply_mem θ
  have hm' : ‖m‖ ≤ R := (S.norm_starProjection_apply_le θ).trans hr
  have hr' : 0 ≤ r := width_nonneg _ _ _ _
  refine ⟨fun v hv hb => read_bound ((fits_iff h v).mp hv) hb c, fun b => ?_⟩
  by_cases hb : b ≤ ⟪c,m⟫
  · obtain ⟨v,hv,hv',he⟩ := attain hm hm' c r (abs_of_nonneg hr').le
    refine ⟨v, (fits_iff h v).mpr hv, hv', ?_⟩
    rw [he]
    exact le_trans (by linarith) (le_abs_self _)
  · obtain ⟨v,hv,hv',he⟩ := attain hm hm' c (-r) (by rw [abs_neg, abs_of_nonneg hr'])
    refine ⟨v, (fits_iff h v).mpr hv, hv', ?_⟩
    rw [he]
    exact le_trans (by linarith) (neg_le_abs _)

/-- A supplied act versus one alternative. Use the feature of the
alternative less the feature of the supplied act as c. If the supplied
act wins by m on the fitted centre, its worst shortfall is (r-m)₊. -/
theorem shortfall {z : I → E} {y : I → ℝ} {θ : E} {R : ℝ}
    (h : Fits z y θ) (hr : ‖θ‖ ≤ R) (c : E) :
    let S := rows z
    let m := S.starProjection θ
    IsGreatest {loss : ℝ | ∃ v, Fits z y v ∧ ‖v‖ ≤ R ∧ loss = max 0 ⟪c,v⟫}
      (max 0 (⟪c,m⟫ + width S m c R)) := by
  intro S m
  have hm : m ∈ S := S.starProjection_apply_mem θ
  have hm' : ‖m‖ ≤ R := (S.norm_starProjection_apply_le θ).trans hr
  obtain ⟨v, hv, hv', he⟩ := attain hm hm' c (width S m c R)
    (abs_of_nonneg (width_nonneg S m c R)).le
  refine ⟨⟨v, (fits_iff h v).mpr hv, hv', by rw [he]⟩, ?_⟩
  rintro _ ⟨u,hu,hb,rfl⟩
  have ha : |⟪c,u⟫ - ⟪c,m⟫| ≤ width S m c R := read_bound ((fits_iff h u).mp hu) hb c
  exact max_le_max le_rfl (by linarith [(abs_le.mp ha).2])

def extend (S : Submodule ℝ E) (z : E) := S ⊔ ℝ ∙ z

theorem project_step (S : Submodule ℝ E) (z θ : E) (hz : z ∉ S) :
    (extend S z).starProjection θ = S.starProjection θ +
      ((⟪z,θ⟫ - ⟪z,S.starProjection θ⟫) / ‖residual S z‖ ^ 2) • residual S z := by
  let v := residual S z
  let t := (⟪z,θ⟫ - ⟪z,S.starProjection θ⟫) / ‖v‖ ^ 2
  have hn : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr (mt (residual_zero S z).mp hz)
  have hle : S ≤ extend S z := le_sup_left
  have hm : v ∈ extend S z := (extend S z).sub_mem
    ((show ℝ ∙ z ≤ extend S z from le_sup_right) (mem_span_singleton_self z))
    (hle (S.starProjection_apply_mem _))
  apply eq_starProjection_of_mem_orthogonal
  · exact (extend S z).add_mem (hle (S.starProjection_apply_mem θ)) ((extend S z).smul_mem t hm)
  · rw [extend, ← inf_orthogonal, mem_inf]
    constructor
    · rw [← sub_sub]
      exact Sᗮ.sub_mem (residual_mem S θ) (Sᗮ.smul_mem t (residual_mem S z))
    · rw [mem_orthogonal_singleton_iff_inner_right, inner_sub_right, inner_add_right,
        real_inner_smul_right, self_residual, div_mul_cancel₀ _ (pow_ne_zero _ hn)]
      ring

/-- Reduction of the unknown squared length in a chosen read. A new
independent equation may still give zero reduction for that read. -/
theorem read_step (S : Submodule ℝ E) (z c : E) (hz : z ∉ S) :
    ‖residual (extend S z) c‖ ^ 2 =
      ‖residual S c‖ ^ 2 - ⟪c, residual S z⟫ ^ 2 / ‖residual S z‖ ^ 2 := by
  have he (T : Submodule ℝ E) : ‖residual T c‖ ^ 2 =
      ⟪c,c⟫ - ⟪c,T.starProjection c⟫ := by
    rw [← self_residual, residual, inner_sub_right]
  have hm : ⟪z,c⟫ - ⟪z,S.starProjection c⟫ = ⟪c,residual S z⟫ := by
    rw [← S.inner_starProjection_left_eq_right, ← inner_sub_left, real_inner_comm]
    rfl
  rw [he, he, project_step S z c hz, inner_add_right, real_inner_smul_right, hm]
  ring

omit [FiniteDimensional ℝ E] in
theorem repeated (S : Submodule ℝ E) {z : E} (hz : z ∈ S) : extend S z = S :=
  sup_eq_left.mpr (span_le.mpr (Set.singleton_subset_iff.mpr hz))

theorem increases (S : Submodule ℝ E) {z : E} (hz : z ∉ S) :
    Module.finrank ℝ S < Module.finrank ℝ (extend S z) := by
  apply finrank_lt_finrank_of_lt
  refine lt_of_le_not_ge le_sup_left (fun h => hz (h ?_))
  exact (show ℝ ∙ z ≤ extend S z from le_sup_right) (mem_span_singleton_self z)

def increasesIn : Submodule ℝ E → List E → ℕ
  | _, [] => 0
  | S, z :: zs => (if z ∈ S then 0 else 1) + increasesIn (extend S z) zs

theorem rank_budget (S : Submodule ℝ E) (zs : List E) :
    Module.finrank ℝ S + increasesIn S zs ≤ Module.finrank ℝ E := by
  induction zs generalizing S with
  | nil => simpa [increasesIn] using S.finrank_le
  | cons z zs ih =>
    rw [increasesIn]
    by_cases hz : z ∈ S
    · simpa [hz, repeated S hz] using ih S
    · simp only [hz, ↓reduceIte]
      have h := increases S hz
      have hb := ih (extend S z)
      omega

end
end NoiselessRead

#print axioms NoiselessRead.fits_iff
#print axioms NoiselessRead.projection_fit
#print axioms NoiselessRead.fit_energy
#print axioms NoiselessRead.settled_iff
#print axioms NoiselessRead.minimax
#print axioms NoiselessRead.shortfall
#print axioms NoiselessRead.project_step
#print axioms NoiselessRead.read_step
#print axioms NoiselessRead.rank_budget
