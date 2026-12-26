import BamdpGaitAgent

/-!
# A reading of `BamdpGaitAgent`

On a `Road` the lean is free in fact: `agent_most` lives on it. In general "the part of a key that isn't along its own aim" is an allowance once more. A body whose swing repeats the aim BEFORE this one (`echo`): it is a `Swing` (`echo_swing`), and there is a place and an act at which the key, less any multiple of its own aim, has `s²` and more on a circle (`echo_across`), so that the split by own aims counts `s²` an act as shown. The root stays (`echo_root`): a repeated aim tells no more than it told when it was the aim, and what it told was paid for.
`floor_circle` itself isn't at fault. Its split is free, and with the whole key put in the multiple it gives the root.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace GaitAgent
namespace Checks
open Ladder LossyMemory HeldPlan NearBest Gait
open Account hiding off

section Echo
variable {k : Type*} [Fintype k] {s Y : ℝ}

/-- The place: whether in the midst of a stride, and the last aim of the stride before. -/
def echo (k : Type*) [Fintype k] : Map (Bool × Ball k) (Ball k) Unit where
  c _ _ _ := 1
  go g u _ := if g.1 then (false, u) else (true, g.2)
  nn _ _ _ := zero_le_one
  one _ _ := by simp

/-- Forth with the old aim, back against it. -/
def way (s : ℝ) (g : Bool × Ball k) : ℝ := if g.1 then -s else s

/-- The aim, and `s` times the last one, forth and back. -/
def call (s : ℝ) (g : Bool × Ball k) (u : Ball k) : k → ℝ := u.1 + way s g • g.2.1

lemma way_le (hs : 0 ≤ s) (g : Bool × Ball k) : |way s g| ≤ s := by unfold way; split_ifs <;> simp [abs_of_nonneg hs]

lemma echo_swing (hs : 0 ≤ s) : Swing (echo k) (call s) (fun _ u => u.1) (fun g => if g.1 then -(s • g.2.1) else 0) s where
  ball _ u := u.2
  key g u w := by
    obtain ⟨_ | _, x⟩ := g <;> simp [call, way, echo]
  near g w hw := by
    split_ifs
    · rw [neg_dotProduct, smul_dotProduct, smul_eq_mul, abs_neg, abs_mul, abs_of_nonneg hs]
      exact mul_le_of_le_one_right hs (dot_le g.2.2 hw)
    · simpa using hs

lemma echo_small (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) : Small (call (k := k) s) Y where
  pos := by linarith
  half g u v hv := by
    rw [call, add_dotProduct, smul_dotProduct, smul_eq_mul]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have := mul_le_mul (way_le hs g) (dot_le g.2.2 hv) (abs_nonneg _) hs
    linarith [dot_le u.2 hv]
end Echo

section Root
open MeasureTheory Complex
variable {m : ℕ} {s Y : ℝ}

/-- **Across its own aim it swings by `s²`**, whatever multiple of the aim is taken off. -/
theorem echo_across (i : Fin m) : ∃ (g : Bool × Ball (Fin m × Bool)) (u : Ball (Fin m × Bool)), ∀ c : ℝ, s ^ 2 ≤ on (call s g u - c • u.1) i :=
  ⟨(false, ⟨Pi.single (i, true) 1, by simp⟩), ⟨Pi.single (i, false) 1, by simp⟩, fun c => by
    simp [on, call, way]; positivity⟩

/-- **And the root stays**, on every circle, for any agent and any record. `O`: what its aims are off there, squared, in the mean over the prior. -/
theorem echo_root (hm : 0 < m) (hs : 0 ≤ s) (hs2 : s ≤ 1 / 2) (hY : 2 * (1 + s) ≤ Y) {H : Type*} {b : H → Bool × Ball (Fin m × Bool)} {nx : H → Ball (Fin m × Bool) → Unit × Bool → H} (hb : ∀ h u o, b (nx h u o) = (echo _).go (b h) u o.1)
    (σ : ℕ → H → Ball (Fin m × Bool)) (N : ℕ) (h₀ : H) (i : Fin m) :
    let O := offs hm (echo_small hs hY) (echo _) (fun _ u => u.1) b nx σ N h₀ i
    N * (3 / 32 * Y ^ 2) ≤ (12 * O + 16) * (4 * (12 * O + 16) + 3 / 16 * m * Y ^ 2) := by
  intro O
  have K := echo_small (k := Fin m × Bool) hs hY
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hY0 := K.pos
  -- the key as a multiple of a point that is near `v` if both aims are
  set c : Bool × Ball (Fin m × Bool) → Ball (Fin m × Bool) → ℝ := fun g _ => 1 + way s g with hc
  set α : Bool × Ball (Fin m × Bool) → Ball (Fin m × Bool) → Fin m × Bool → ℝ := fun g u => (1 + way s g)⁻¹ • call s g u with hα
  have c1 : ∀ g : Bool × Ball (Fin m × Bool), 1 / 2 ≤ 1 + way s g := fun g => by linarith [(abs_le.1 (way_le hs g)).1]
  have near : ∀ t g u, off (α g u) t i ≤ 8 * off u.1 t i + 2 * off g.2.1 t i := fun t g u => by
    have h1 := c1 g
    have h0 : 0 < 1 + way s g := by linarith
    set q := (1 + way s g)⁻¹ with hq
    have q1 : q ≤ 2 := by rw [hq]; exact (inv_anti₀ (by norm_num) h1).trans (by norm_num)
    have q0 : 0 < q := inv_pos.2 h0
    have q3 : q * way s g = 1 - q := by rw [hq]; field_simp; ring
    have q4 : (1 - q) ^ 2 ≤ 1 := by nlinarith
    have one : ∀ x, (α g u x - dir t x) ^ 2 ≤ 8 * (u.1 x - dir t x) ^ 2 + 2 * (g.2.1 x - dir t x) ^ 2 := fun x => by
      have e : α g u x - dir t x = q * (u.1 x - dir t x) + (1 - q) * (g.2.1 x - dir t x) := by
        simp only [hα, call, Pi.smul_apply, Pi.add_apply, smul_eq_mul, ← hq]
        rw [mul_add, ← mul_assoc, q3]; ring
      rw [e]
      have a1 := sq_nonneg (q * (u.1 x - dir t x) - (1 - q) * (g.2.1 x - dir t x))
      have a2 := mul_le_mul_of_nonneg_right (show q ^ 2 ≤ 4 by nlinarith) (sq_nonneg (u.1 x - dir t x))
      have a3 := mul_le_mul_of_nonneg_right q4 (sq_nonneg (g.2.1 x - dir t x))
      nlinarith
    have h2 := one (i, true)
    have h3 := one (i, false)
    simp only [off]; linarith
  -- an aim is repeated twice, no more
  have pay : ∀ t n h, toll (lifeAt hm K (echo _) b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) n h ≤
      12 * toll (lifeAt hm K (echo _) b nx t) σ (fun n h => off (σ n h).1 t i) n h + (if (b h).1 then 2 else 4) * off (b h).2.1 t i := fun t n => by
    induction n with
    | zero => intro h; simp only [toll]; have := off_nonneg (b h).2.1 t i; split_ifs <;> linarith
    | succ n ih =>
      intro h
      set L := lifeAt hm K (echo _) b nx t
      set u := σ n h with hu
      have h1 : ∑ o, L.p h u o * toll L σ (fun n h => off (α (b h) (σ n h)) t i) n (L.next h u o) ≤ ∑ o, L.p h u o * (12 * toll L σ (fun n h => off (σ n h).1 t i) n (L.next h u o) + (if (b h).1 then 4 * off u.1 t i else 2 * off (b h).2.1 t i)) := sum_le_sum fun o _ => by
        refine mul_le_mul_of_nonneg_left ((ih _).trans (le_of_eq ?_)) (L.nn _ _ _)
        have e : b (L.next h u o) = (echo _).go (b h) u o.1 := hb h u o
        rw [e]; simp only [echo]; by_cases h5 : (b h).1 = true <;> simp [h5]
      simp only [mul_add, sum_add_distrib, ← sum_mul, L.one, one_mul, mul_left_comm _ (12 : ℝ), ← mul_sum] at h1
      have h2 := near t (b h) u
      have h3 := off_nonneg u.1 t i
      simp only [toll]
      by_cases h5 : (b h).1 = true
      · simp only [h5, ite_true] at h1 ⊢; linarith
      · simp only [h5, Bool.false_eq_true, ite_false] at h1 ⊢; linarith
  have four : ∀ t, off (b h₀).2.1 t i ≤ 4 := fun t => by
    have h3 : off (b h₀).2.1 t i ≤ ((b h₀).2.1 - dir t) ⬝ᵥ ((b h₀).2.1 - dir t) := by
      rw [off_sum]; exact single_le_sum (f := fun i => off (b h₀).2.1 t i) (fun i _ => off_nonneg _ _ _) (mem_univ i)
    have h5 := (abs_le.1 (dot_le (b h₀).2.2 (dir_sq hm t).le)).1
    have h6 := (b h₀).2.2
    simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm (dir t), dir_sq hm t] at h3
    linarith
  set O' := offs hm K (echo _) α b nx σ N h₀ i with hO'
  have O0 : 0 ≤ O := offs_nn hm K σ N h₀ i
  have O1 : 0 ≤ O' := offs_nn hm K σ N h₀ i
  have le : O' ≤ 12 * O + 16 := by
    have k1 : Continuous fun t => toll (lifeAt hm K (echo _) b nx t) σ (fun n h => off (α (b h) (σ n h)) t i) N h₀ := toll_cont hm K σ (e := fun t n h => off (α (b h) (σ n h)) t i) (fun _ _ => off_cont _ i) _ h₀
    have k2 : Continuous fun t => toll (lifeAt hm K (echo _) b nx t) σ (fun n h => off (σ n h).1 t i) N h₀ := toll_cont hm K σ (e := fun t n h => off (σ n h).1 t i) (fun _ _ => off_cont _ i) _ h₀
    have h1 := integral_mono (μ := even m) (fine k1) (((fine k2).const_mul 12).add (integrable_const (16 : ℝ))) fun t => by
      refine (pay t N h₀).trans (add_le_add le_rfl ?_)
      have := four t; have := off_nonneg (b h₀).2.1 t i
      split_ifs <;> linarith
    rw [integral_add' ((fine k2).const_mul 12) (integrable_const _), integral_const_mul] at h1
    simp only [integral_const, probReal_univ, one_smul] at h1
    exact h1
  have fl := floor_circle (Q := echo _) (b := b) (nx := nx) (φ := call s) (α := α) (c := c) (ℓ := 2) (F := fun _ => 0) hm K
    (fun g _ => abs_le.2 ⟨by linarith [c1 g], by linarith [(abs_le.1 (way_le hs g)).2]⟩) i (fun _ => le_rfl) σ N h₀ (fun t r j _ => by
      have z : ∀ g u, on (call s g u - c g u • α g u) i = 0 := fun g u => by
        have : 1 + way s g ≠ 0 := by linarith [c1 g]
        simp only [hα, hc]; rw [smul_inv_smul₀ this, sub_self]; simp [on]
      simp only [z]; rw [toll_ere, mul_zero])
  simp only [sum_const, card_range, nsmul_eq_mul, add_zero] at fl
  have p0 : 0 < (2 : ℝ) ^ 2 * O' + 3 / 16 * m * Y ^ 2 := by positivity
  rw [mul_div_assoc', div_le_iff₀ p0] at fl
  refine fl.trans (mul_le_mul le (by linarith) p0.le (by positivity))
end Root
end Checks
end GaitAgent
end Bamdp

#print axioms Bamdp.GaitAgent.Checks.echo_swing
#print axioms Bamdp.GaitAgent.Checks.echo_across
#print axioms Bamdp.GaitAgent.Checks.echo_root
