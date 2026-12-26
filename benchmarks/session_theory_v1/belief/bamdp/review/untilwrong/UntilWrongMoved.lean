import UntilWrongBest

/-!
# A reading of `ratio_moved` (`UntilWrongBest`)

* `moved_all`: the same agent, with nothing asked of `N` or `τ`: within `43 + 28 τ / (Y √N)` of any agent. At `τ = Y √N` that is the 71.
* `moved_told`: `ratio_moved` holds losses against 1 an act, which even who is told `v` may miss by `2 τ`. With those `2 τ` forgiven the rival it is within 92, if `τ` is also at most `m Y √N / 40`.
* `only_held`: with keys of length 1 at most, an act pays 1 only if its key IS `v`. So where 1 an act is to be had for each `v`, a body must hold still in the key: no gait, no turn of keys whose mean is `v`. It is the yardstick that asks for this, not `Goes`.
* `walker`: a body for `Goes` in which there is a way to go: a place in the ball, steps of `ρ` at most, `τ = ⌈2 / ρ⌉`, and the place is the key.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NearBest
namespace Moved
open Ladder LossyMemory Account HeldPlan Checks MeasureTheory

section Ratio
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map Unit Unit X} {go : G → U → X → G} {φ : G → U → Ball (Fin m × Bool)} {Y : ℝ}
variable {way : G → Ball (Fin m × Bool) → U} {T : Ball (Fin m × Bool) → G → ℕ} {τ : ℕ} [Nonempty (Fin m × Bool)]

/-- No act pays less than `-1` in the mean. -/
lemma worst (hm : 0 < m) (hY : 2 ≤ Y) (t : Fin m → Circle) (b : H → G) (nx : H → U → X × Bool → H) (σ : ℕ → H → U) : ∀ (n : ℕ) (h : H), (n : ℝ) - earn (there hm hY Q φ t b nx) σ n h ≤ 2 * n
  | 0, _ => by simp [earn]
  | n + 1, h => by
    set u := σ n h
    set p := (at' hm (two_pos.trans_le hY) (none_pays hY) ball_ok Q t).p () ((), φ (b h) u) with hp
    have pn : ∀ o, 0 ≤ p o := World.nn _ _ _
    have p1 : ∑ o, p o = 1 := World.one _ _ _
    have hpay : ∑ o, p o * (if o.2 then Y else -Y) = (φ (b h) u).1 ⬝ᵥ dir t := pays hm hY t (b h) u
    have bd := abs_le.1 (aim_le (f := fun (_ _ : Unit) => (0 : ℝ)) (Y := 2) (aim := fun a : Ball (Fin m × Bool) => a.1) (by simp) (dir_sq hm t).le (fun a => a.2) (φ (b h) u))
    have h1 : ∑ o, p o * (-(n : ℝ)) ≤ ∑ o, p o * earn (there hm hY Q φ t b nx) σ n (nx h u o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by linarith [worst hm hY t b nx σ n (nx h u o)]) (pn o)
    rw [← sum_mul, p1, one_mul] at h1
    rw [earn]
    change _ - ∑ o, p o * ((if o.2 then Y else -Y) + earn (there hm hY Q φ t b nx) σ n (nx h u o)) ≤ _
    simp only [mul_add, sum_add_distrib, hpay]
    push_cast; linarith [bd.1]

/-- `floor_short`, where the aim moves the body. -/
lemma short_moved (hm : 0 < m) (hY : 2 ≤ Y) {N : ℕ} (hN : 4 * N ≤ 3 * (m * Y) ^ 2) {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (h₀ : H) :
    (N : ℝ) / 4 ≤ ∫ t, ((N : ℝ) - earn (there hm hY Q φ t b nx) σ N h₀) ∂even m := by
  have h1 := floor_short hm (two_pos.trans_le hY) (none_pays hY) both_ok hN (Q := Q) (b := fun _ => ()) (nx := fun h a o => nx h a.2.1 o) (fun _ _ _ => rfl) (fun n h => ((), σ n h, φ (b h) (σ n h))) h₀
  simp only [told_none] at h1
  simp only [there_same]; exact h1

/-- What the agent loses, over `m Y √N`. -/
lemma visits_over (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) (g₀ : G) (t : Fin m → Circle) :
    0 < Y * √N ∧ (N : ℝ) - earn (there hm hY Q φ t Prod.fst (jot go T Y ⌈Y * √N⌉₊)) (visits way ⌈Y * √N⌉₊) N (g₀, 0, 0) ≤ 9.16 * (m * (Y * √N)) + 6 * m * τ := by
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hN0 : (0 : ℝ) < N := by have : 0 < 3 * (m * Y) ^ 2 := by positivity
                               linarith
  have h2 := visits_most (Q := Q) hm hY K t (by exact_mod_cast hN0) g₀
  have h3 : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp; ring
  rw [h3] at h2
  have h4 : 3.46 ≤ Y * √N := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt hN0.le]
    have e1 : 2 ≤ m * Y := by nlinarith
    have e2 : 3 ≤ (N : ℝ) := by nlinarith
    nlinarith
  refine ⟨by linarith, h2.trans ?_⟩
  set x := Y * √N
  have h8 : (m : ℝ) * 3.46 ≤ m * x := by gcongr
  have h9 : (τ : ℝ) * 1 ≤ τ * m := mul_le_mul_of_nonneg_left hm1 (Nat.cast_nonneg _)
  linarith

/-- The floor, in the same measure. -/
lemma floor_over (hm : 0 < m) (hY : 2 ≤ Y) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (h₀ : H) :
    0.21625 * (m * (Y * √N)) ≤ ∫ t, ((N : ℝ) - earn (there hm hY Q φ t b nx) σ N h₀) ∂even m := by
  refine le_trans ?_ (floor_moved (Q := Q) (φ := φ) (b := b) (nx := nx) hm hY hN σ h₀)
  have h5 : 1.73 ≤ √(3 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)
  have h7 : 0 ≤ (m : ℝ) * (Y * √N) := by positivity
  have := mul_le_mul_of_nonneg_right h5 h7
  linarith

/-- **`ratio_moved` for every `N` and every `τ`.** -/
theorem moved_all (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) (N : ℕ) {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (h₀ : H) (t : Fin m → Circle) :
    (N : ℝ) - earn (there hm hY Q φ t Prod.fst (jot go T Y ⌈Y * √N⌉₊)) (visits way ⌈Y * √N⌉₊) N (b h₀, 0, 0) ≤ (43 + 28 * (τ / (Y * √N))) * ∫ t, ((N : ℝ) - earn (there hm hY Q φ t b nx) σ N h₀) ∂even m := by
  have hq : 0 ≤ (τ : ℝ) / (Y * √N) := by positivity
  rcases le_total (3 * (m * Y) ^ 2) (4 * (N : ℝ)) with h | h
  · obtain ⟨hx, h1⟩ := visits_over (Q := Q) hm hY K h (b h₀) t
    refine h1.trans (le_trans ?_ (mul_le_mul_of_nonneg_left (floor_over (Q := Q) (φ := φ) (b := b) (nx := nx) hm hY h σ h₀) (by positivity)))
    set x := Y * √N
    have e : (43 + 28 * (τ / x)) * (0.21625 * (m * x)) = 43 * 0.21625 * (m * x) + 28 * 0.21625 * (m * τ) := by field_simp
    have : 0 ≤ (m : ℝ) * x := by positivity
    have : 0 ≤ (m : ℝ) * τ := by positivity
    rw [e]; linarith
  · have h1 := short_moved (Q := Q) (φ := φ) (b := b) (nx := nx) hm hY h σ h₀
    have h2 := worst (Q := Q) (φ := φ) hm hY t Prod.fst (jot go T Y ⌈Y * √N⌉₊) (visits way ⌈Y * √N⌉₊) N (b h₀, 0, 0)
    have h3 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
    refine h2.trans (le_trans ?_ (mul_le_mul_of_nonneg_left h1 (by positivity)))
    have := mul_nonneg hq h3
    linarith

/-- **Against who is told `v`**, who may miss `2 τ` (`knows`): these are forgiven the rival and not the agent. -/
theorem moved_told (hm : 0 < m) (hY : 2 ≤ Y) (K : Goes go φ way T τ) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) (hτ : τ ≤ Y * √N) (hτ' : 40 * τ ≤ m * (Y * √N)) {b : H → G} {nx : H → U → X × Bool → H} (σ : ℕ → H → U) (h₀ : H) (t : Fin m → Circle) :
    (N : ℝ) - earn (there hm hY Q φ t Prod.fst (jot go T Y ⌈Y * √N⌉₊)) (visits way ⌈Y * √N⌉₊) N (b h₀, 0, 0) ≤ 92 * (∫ t, ((N : ℝ) - earn (there hm hY Q φ t b nx) σ N h₀) ∂even m - 2 * τ) := by
  obtain ⟨hx, h1⟩ := visits_over (Q := Q) hm hY K hN (b h₀) t
  have h2 := floor_over (Q := Q) (φ := φ) (b := b) (nx := nx) hm hY hN σ h₀
  set x := Y * √N
  have h3 : (m : ℝ) * τ ≤ m * x := mul_le_mul_of_nonneg_left hτ (Nat.cast_nonneg _)
  linarith
end Ratio

/-- An act pays all there is only if its key is `v` itself. -/
theorem only_held {k : Type*} [Fintype k] {a v : k → ℝ} (ha : a ⬝ᵥ a ≤ 1) (hv : v ⬝ᵥ v = 1) (h : a ⬝ᵥ v = 1) : a = v := by
  have h1 : (a - v) ⬝ᵥ (a - v) ≤ 0 := by simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm v]; linarith
  exact sub_eq_zero.1 (dotProduct_self_eq_zero.1 (h1.antisymm (dot_nonneg _)))

/-! ### A body with a way to go -/
section Walk
variable {k : Type*} [Fintype k]

/-- How far apart. -/
noncomputable def gap (g a : Ball k) : ℝ := √((a.1 - g.1) ⬝ᵥ (a.1 - g.1))

lemma gap_zero {g a : Ball k} (h : gap g a ≤ 0) : g = a := by
  have h1 := (Real.sqrt_eq_zero (dot_nonneg _)).1 (h.antisymm (Real.sqrt_nonneg _))
  exact Subtype.ext (sub_eq_zero.1 (dotProduct_self_eq_zero.1 h1)).symm

lemma gap_two (g a : Ball k) : gap g a ≤ 2 := by
  refine Real.sqrt_le_iff.2 ⟨by norm_num, ?_⟩
  have h := dot_nonneg (a.1 + g.1)
  simp only [add_dotProduct, dotProduct_add, sub_dotProduct, dotProduct_sub, dotProduct_comm g.1] at h ⊢
  linarith [a.2, g.2]

/-- Part of the way. -/
def part (g a : Ball k) (c : ℝ) (h0 : 0 ≤ c) (h1 : c ≤ 1) : Ball k := ⟨g.1 + c • (a.1 - g.1), by
  have h := mul_nonneg (mul_nonneg h0 (sub_nonneg.2 h1)) (dot_nonneg (a.1 - g.1))
  have e : (g.1 + c • (a.1 - g.1)) ⬝ᵥ (g.1 + c • (a.1 - g.1)) = (1 - c) * (g.1 ⬝ᵥ g.1) + c * (a.1 ⬝ᵥ a.1) - c * (1 - c) * ((a.1 - g.1) ⬝ᵥ (a.1 - g.1)) := by
    simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, sub_dotProduct, dotProduct_sub, smul_eq_mul, dotProduct_comm g.1 a.1]; ring
  rw [e]
  have := mul_le_mul_of_nonneg_left g.2 (sub_nonneg.2 h1)
  have := mul_le_mul_of_nonneg_left a.2 h0
  linarith⟩

lemma gap_part (g a : Ball k) (c h0 h1) : gap (part g a c h0 h1) a = (1 - c) * gap g a := by
  have e : a.1 - (part g a c h0 h1).1 = (1 - c) • (a.1 - g.1) := by simp only [part]; ext i; simp; ring
  rw [gap, e, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.sqrt_mul (mul_self_nonneg _), Real.sqrt_mul_self (sub_nonneg.2 h1)]; rfl

open Classical in
/-- An act names where to; the body comes `ρ` nearer, or there. -/
noncomputable def strides (ρ : ℝ) (hρ : 0 < ρ) (g u : Ball k) (_ : Unit) : Ball k :=
  if h : gap g u ≤ ρ then u else part g u (ρ / gap g u) (div_nonneg hρ.le (Real.sqrt_nonneg _)) ((div_le_one (hρ.trans (not_le.1 h))).2 (not_le.1 h).le)

/-- **It meets `Goes`.** -/
theorem walker {m : ℕ} {ρ : ℝ} (hρ : 0 < ρ) : Goes (m := m) (strides ρ hρ) (fun g _ => g) (fun _ a => a) (fun a g => ⌈gap g a / ρ⌉₊) ⌈2 / ρ⌉₊ where
  most a g := Nat.ceil_mono (div_le_div_of_nonneg_right (gap_two g a) hρ.le)
  held a g h := by
    have h1 : gap g a ≤ 0 := by have := Nat.ceil_eq_zero.1 h; rwa [div_le_iff₀ hρ, zero_mul] at this
    refine ⟨gap_zero h1, fun x => ?_⟩
    rw [show strides ρ hρ g a x = a from dite_eq_left (h1.trans hρ.le)]
    simp [gap]
  nearer a g h x := by
    have h0 : 0 < gap g a / ρ := by
      by_contra hc; exact h (Nat.ceil_eq_zero.2 (not_lt.1 hc))
    by_cases h1 : gap g a ≤ ρ
    · rw [show strides ρ hρ g a x = a from dite_eq_left h1]
      have : ⌈gap a a / ρ⌉₊ = 0 := by simp [gap]
      have := Nat.ceil_pos.2 h0; omega
    · have hg := hρ.trans (not_le.1 h1)
      rw [show strides ρ hρ g a x = part g a (ρ / gap g a) _ _ from dite_eq_right h1, gap_part,
        show (1 - ρ / gap g a) * gap g a / ρ = gap g a / ρ - 1 by field_simp, Nat.ceil_sub_one]
      have := Nat.ceil_pos.2 h0; omega
end Walk

#print axioms moved_all
#print axioms moved_told
#print axioms only_held
#print axioms walker
end Moved
end NearBest
end Bamdp
