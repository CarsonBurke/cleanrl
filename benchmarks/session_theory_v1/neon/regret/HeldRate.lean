import AllLengths

/-!
# Linear drift under a held rule

The fixed part of the reward determines exactly which linear readings of
finite-horizon pay stay bounded. The remaining part telescopes along the
orbit of a single vector. No convergence of that orbit is required.
-/

namespace HeldRate
open AllLengths Module

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- Every scalar reading of every orbit stays bounded, with the bound
allowed to depend on both the starting vector and the reading. -/
def PowerBounded (P : Module.End ℝ E) : Prop :=
  ∀ (u : E) (ℓ : E →ₗ[ℝ] ℝ), ∃ R : ℝ, ∀ h : ℕ, |ℓ ((P ^ h) u)| ≤ R

variable {P : Module.End ℝ E} {r c u : E}

theorem value_eq (hc : P c = c) (hr : r = c + (u - P u)) (h : ℕ) :
    V P r h = (h : ℝ) • c + u - (P ^ h) u := by
  induction h with
  | zero => simp [V]
  | succ h ih =>
    rw [V, ih, map_sub, map_add, map_smul, hc, pow_succ', mul_apply_eq_comp,
      Nat.cast_succ, add_smul, one_smul, hr]
    abel

/-- The deviation from the line is bounded in absolute value at every horizon. -/
theorem bounded_remainder (hp : PowerBounded P) (hc : P c = c) (hr : r = c + (u - P u))
    (ℓ : E →ₗ[ℝ] ℝ) : ∃ B : ℝ, ∀ h : ℕ, |ℓ (V P r h) - (h : ℝ) * ℓ c| ≤ B := by
  obtain ⟨R, hR⟩ := hp u ℓ
  refine ⟨|ℓ u| + R, fun h => ?_⟩
  rw [value_eq hc hr, map_sub, map_add, map_smul, smul_eq_mul,
    sub_right_comm, add_sub_cancel_left]
  exact (abs_sub _ _).trans (add_le_add le_rfl (hR h))

theorem bounded_iff (hp : PowerBounded P) (hc : P c = c) (hr : r = c + (u - P u))
    (ℓ : E →ₗ[ℝ] ℝ) : (∃ R : ℝ, ∀ h : ℕ, |ℓ (V P r h)| ≤ R) ↔ ℓ c = 0 := by
  obtain ⟨B, hB⟩ := bounded_remainder hp hc hr ℓ
  constructor
  · rintro ⟨R, hR⟩
    by_contra hne
    obtain ⟨n, hn⟩ := exists_nat_gt ((R + B) / |ℓ c|)
    have hgt := (div_lt_iff₀ (abs_pos.mpr hne)).mp hn
    have hle := (abs_sub _ _).trans (add_le_add (hR n) (hB n))
    rw [sub_sub_cancel, abs_mul, Nat.abs_cast] at hle
    exact hgt.not_ge hle
  · intro hz
    exact ⟨B, fun h => by simpa only [hz, mul_zero, sub_zero] using hB h⟩

/-- A fixed vector in the range of 1 − P would create linear drift in
an orbit of P, unless the vector vanishes. -/
theorem fixed_disjoint (hp : PowerBounded P) :
    Disjoint (LinearMap.ker (1 - P)) (LinearMap.range (1 - P)) := by
  rw [Submodule.disjoint_def]
  rintro x hx ⟨v, hv⟩
  rw [LinearMap.mem_ker, LinearMap.sub_apply, one_apply_eq_self, sub_eq_zero] at hx
  rw [LinearMap.sub_apply, one_apply_eq_self] at hv
  have hr : (0 : E) = x + (-v - P (-v)) := by rw [← hv, map_neg]; abel
  have hzero : ∀ h, V P 0 h = 0 := by
    intro h
    induction h with
    | zero => rfl
    | succ h ih => rw [V, ih, map_zero, add_zero]
  apply (Module.forall_dual_apply_eq_zero_iff ℝ x).mp
  intro ℓ
  apply (bounded_iff hp hx.symm hr ℓ).mp
  exact ⟨0, fun h => by simp [hzero]⟩

theorem decompose [FiniteDimensional ℝ E] (hp : PowerBounded P) (r : E) :
    ∃ c u : E, P c = c ∧ r = c + (u - P u) := by
  let D := (1 - P)
  have htop : LinearMap.ker D ⊔ LinearMap.range D = ⊤ := by
    apply Submodule.eq_top_of_finrank_eq
    have h := Submodule.finrank_sup_add_finrank_inf_eq (LinearMap.ker D) (LinearMap.range D)
    have hd : Disjoint (LinearMap.ker D) (LinearMap.range D) := fixed_disjoint hp
    rw [hd.eq_bot, add_comm (finrank ℝ (LinearMap.ker D)),
      LinearMap.finrank_range_add_finrank_ker] at h
    simpa using h
  obtain ⟨c, hc, _, ⟨u, rfl⟩, he⟩ := Submodule.mem_sup.mp
    (show r ∈ LinearMap.ker D ⊔ LinearMap.range D by rw [htop]; trivial)
  rw [LinearMap.mem_ker] at hc
  change c - P c = 0 at hc
  exact ⟨c, u, (sub_eq_zero.mp hc).symm, he.symm⟩

/-- The rate is intrinsic even if the vector u representing the transient is not unique. -/
theorem rate_unique {c' u' : E} (hp : PowerBounded P)
    (hc : P c = c) (hr : r = c + (u - P u))
    (hc' : P c' = c') (hr' : r = c' + (u' - P u')) : c = c' := by
  apply sub_eq_zero.mp
  apply Submodule.disjoint_def.mp (fixed_disjoint hp) (c - c')
  · rw [LinearMap.mem_ker, LinearMap.sub_apply, one_apply_eq_self, map_sub, hc, hc', sub_self]
  · refine ⟨u' - u, ?_⟩
    rw [LinearMap.sub_apply, one_apply_eq_self, map_sub]
    have he : c + (u - P u) = c' + (u' - P u') := hr.symm.trans hr'
    rw [show c = c' + (u' - P u') - (u - P u) from eq_sub_of_add_eq he]
    abel

#print axioms value_eq
#print axioms bounded_remainder
#print axioms bounded_iff
#print axioms fixed_disjoint
#print axioms decompose
#print axioms rate_unique

end HeldRate
