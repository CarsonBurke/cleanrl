import CopyGain

/-!
# A copied lesson in a single shared linear critic

Here z is the **inverse** of a putative eigenvalue. An exponentially
nondecaying mode has ‖z‖ ≤ 1. With normalized complex direction u, the
own response g = u*G u is real. The response c = u*C u to the next-row
features can have any phase. The projected characteristic equation is

    (1 - (1+β-g)z + β z²)(1 - (1-α)z) = α z c.

This file excludes such a root when |c| < g and the two scalar gains
satisfy the matched bound. Projection onto the mode itself allows the
two matrices to mix different directions. No diagonalization of C or
commutation with G is assumed. The statement concerns constant gains.
-/

namespace SharedGain
noncomputable section
open Complex
open scoped ComplexConjugate

def momentum (β g : ℝ) (z : ℂ) : ℂ :=
  1 - ((1+β-g : ℝ) : ℂ)*z + (β : ℂ)*z^2

def copy (α : ℝ) (z : ℂ) : ℂ := 1 - ((1-α : ℝ) : ℂ)*z


variable {β g α : ℝ} {z : ℂ}

private theorem boundary (hb : 0 ≤ β) (hlt : β < 1) (hg : 0 < g)
    (hg' : g ≤ (1-β)^2) (ha : 0 < α) (ha' : α ≤ 1-β) (hz : ‖z‖ = 1) :
    α*g ≤ ‖momentum β g z * copy α z‖ := by
  let x := 1-z.re
  let s := -z.im
  have circle : s^2 = x*(2-x) := by
    have hh := Complex.sq_norm_sub_sq_re z
    rw [hz] at hh
    unfold s x
    linarith only [hh]
  obtain ⟨l,u⟩ := abs_le.mp ((abs_re_le_norm z).trans hz.le)
  have hx : 0 ≤ x := sub_nonneg.mpr u
  have hx' : x ≤ 2 := by unfold x; linarith
  have ht := (CopyGain.robust_threshold hb hlt ha (by linarith)).mpr ha' g hg hg' x hx hx'
  have hd : normSq (momentum β g z) = CopyGain.den β g x := by
    have he : momentum β g z * conj z =
        (⟨g-(1+β)*x,(1-β)*s⟩ : ℂ) := by
      have hc : z * conj z = 1 := by rw [mul_conj, normSq_eq_norm_sq, hz]; norm_num
      rw [show momentum β g z * conj z =
          conj z - ((1+β-g : ℝ) : ℂ)*(z*conj z) + (β : ℂ)*z*(z*conj z) by
            unfold momentum; ring, hc]
      apply Complex.ext <;> simp [x,s] <;> ring
    have ht' := congrArg normSq he
    rw [normSq_mul, normSq_conj, show normSq z = 1 by rw [normSq_eq_norm_sq,hz]; norm_num,
      mul_one] at ht'
    rw [ht', normSq_apply]
    unfold CopyGain.den
    linear_combination (1-β)^2*circle
  have hc : normSq (copy α z) = α^2 + 2*(1-α)*x := by
    have he : copy α z = (⟨α+(1-α)*x,(1-α)*s⟩ : ℂ) := by
      apply Complex.ext <;> simp [copy,x,s]
      ring
    rw [he, normSq_apply]
    linear_combination (1-α)^2*circle
  have hq : (α*g)^2 ≤ ‖momentum β g z * copy α z‖^2 := by
    rw [Complex.sq_norm, normSq_mul, hd, hc]
    unfold CopyGain.joint CopyGain.smoothing at ht
    field_simp at ht
    linarith only [ht]
  nlinarith only [hq, norm_nonneg (momentum β g z * copy α z)]

/-- A dilation z = ρζ preserves the matched-gain hypotheses. -/
private theorem dilate {ρ : ℝ} (hb : 0 ≤ β) (hlt : β < 1) (hg : g ≤ (1-β)^2)
    (hρ : 0 < ρ) (hr : ρ ≤ 1) :
    (1-ρ)*(1-β*ρ) + g*ρ ≤ (1-β*ρ^2)^2 := by
  have he : 0 ≤ 3 - β*(1+ρ+ρ^2) := by
    have h₁ : 1+ρ+ρ^2 ≤ 3 := by nlinarith
    nlinarith only [mul_le_mul_of_nonneg_left h₁ hb, hlt]
  have h₀ := mul_nonneg (mul_nonneg (mul_nonneg hb hρ.le) (sub_nonneg.mpr hr)) he
  linarith only [h₀, mul_le_mul_of_nonneg_right hg hρ.le]

/-- Exclude every root of modulus at most one in the inverse variable.
A simple radial substitution reduces the interior to the boundary. -/
theorem no_root (hb : 0 ≤ β) (hlt : β < 1) (hg : 0 < g)
    (hg' : g ≤ (1-β)^2) (ha : 0 < α) (ha' : α ≤ 1-β)
    {c : ℂ} (hc : ‖c‖ < g) (hz : ‖z‖ ≤ 1) :
    momentum β g z * copy α z ≠ (α : ℂ) * z * c := by
  by_cases h : z = 0
  · simp [momentum, copy, h]
  let ρ := ‖z‖
  have hρ : 0 < ρ := norm_pos_iff.mpr h
  have hr : ρ ≤ 1 := hz
  let ζ := z / (ρ : ℂ)
  have hζ : ‖ζ‖ = 1 := by
    unfold ζ
    rw [norm_div, norm_real, Real.norm_eq_abs, abs_of_pos hρ]
    exact div_self hρ.ne'
  have eqz : z = (ρ : ℂ)*ζ := (mul_div_cancel₀ z (by exact_mod_cast hρ.ne')).symm
  let b := β*ρ^2
  let d := (1-ρ)*(1-β*ρ)+g*ρ
  let a := 1-(1-α)*ρ
  have hb' : 0 ≤ b := by unfold b; positivity
  have bl : b < 1 := by
    unfold b
    nlinarith only [hlt, mul_le_mul_of_nonneg_left (show ρ^2 ≤ 1 by nlinarith) hb]
  have aa : α ≤ a := by
    unfold a
    linarith only [mul_nonneg (show 0 ≤ 1-α by linarith) (sub_nonneg.mpr hr)]
  have ab : a ≤ 1-b := by
    unfold a b
    linarith only [mul_le_mul_of_nonneg_right ha' hρ.le,
      mul_le_mul_of_nonneg_left (show ρ^2 ≤ ρ by nlinarith) hb]
  have dd : g*ρ ≤ d := by
    unfold d
    have hl : β*ρ ≤ 1 := by nlinarith
    exact le_add_of_nonneg_left (mul_nonneg (sub_nonneg.mpr hr) (sub_nonneg.mpr hl))
  have dp := lt_of_lt_of_le (mul_pos hg hρ) dd
  have hgain := boundary hb' bl dp (dilate hb hlt hg' hρ hr) (ha.trans_le aa) ab hζ
  rw [show momentum b d ζ = momentum β g z by
        rw [eqz]; unfold momentum b d; push_cast; ring,
      show copy a ζ = copy α z by rw [eqz]; unfold copy a; push_cast; ring] at hgain
  intro he
  rw [he, norm_mul, norm_mul, norm_real, Real.norm_eq_abs, abs_of_pos ha] at hgain
  have hu := mul_le_mul aa dd (mul_pos hg hρ).le (ha.trans_le aa).le
  change a*d ≤ α*ρ*‖c‖ at hgain
  linarith only [hgain, hu, mul_lt_mul_of_pos_left hc (mul_pos ha hρ)]

/-- G and C may mix all coordinates of one net. For a nonzero x one
can take f(v) = x* v / (x* x). Then the hypothesis is precisely the
numerical range bound and the gain cap in these coordinates.

The equalities use the inverse eigenvalue z, so the preceding x and y
are z • x and z • y. Neither is a free forcing in this result. -/
theorem no_mode {E : Type*} [AddCommGroup E] [Module ℂ E] (G C : E →ₗ[ℂ] E)
    (hb : 0 ≤ β) (hlt : β < 1) (ha : 0 < α) (ha' : α ≤ 1-β)
    (balance : ∀ x : E, x ≠ 0 → ∃ (f : E →ₗ[ℂ] ℂ) (g : ℝ),
       f x = 1 ∧ f (G x) = (g : ℂ) ∧ ‖f (C x)‖ < g ∧ g ≤ (1-β)^2)
    (hz : ‖z‖ ≤ 1) (x y : E)
    (step : x = z • (((1+β : ℝ) : ℂ) • x - G x - (β : ℂ) • (z • x) + C y))
    (lesson : y = (α : ℂ) • x + ((1-α : ℝ) : ℂ) • (z • y)) :
    x = 0 ∧ y = 0 := by
  have hc : copy α z • y = (α : ℂ) • x := by
    rw [copy, sub_smul, one_smul, mul_smul]
    exact sub_eq_of_eq_add lesson
  by_cases h : x = 0
  · rw [h, smul_zero] at hc
    have hn : copy α z ≠ 0 := by
      intro hz'
      have hh := congrArg norm (sub_eq_zero.mp hz')
      rw [norm_one, norm_mul, norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith : 0 ≤ 1-α)] at hh
      linarith only [hh, ha, mul_le_mul_of_nonneg_left hz (by linarith : 0 ≤ 1-α)]
    exact ⟨h,(smul_eq_zero.mp hc).resolve_left hn⟩
  obtain ⟨f,g,hf,hg,hc',hg'⟩ := balance x h
  have hp := lt_of_le_of_lt (norm_nonneg _) hc'
  have hs := congrArg f step
  simp only [map_smul, map_add, map_sub, hf, hg, smul_eq_mul] at hs
  have hy := congrArg (fun w => f (C w)) hc
  simp only [map_smul, smul_eq_mul] at hy
  exfalso
  apply no_root hb hlt hp hg' ha ha' hc' hz
  unfold momentum
  push_cast at hs ⊢
  linear_combination (copy α z)*hs + z*hy

end
end SharedGain

#print axioms SharedGain.no_root
#print axioms SharedGain.no_mode
