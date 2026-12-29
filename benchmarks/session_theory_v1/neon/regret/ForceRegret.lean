import ForceDisclosure

/-!
# A sure body with a shared force law

An impulse in one observed speed is paid until its effect dies. The
coefficient w counts these copies given the actual retention and resets.
The two walks may visit entirely different places. The price D for
that steering is kept separate from errors on our own actions.
-/

namespace ForceRegret
open Finset
noncomputable section

def clip (c g : ℝ) := max (-1) (min 1 (g / c))

lemma feasible (c g : ℝ) : clip c g ∈ Set.Icc (-1 : ℝ) 1 := by
  exact ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩

lemma normal {c : ℝ} (hc : 0 < c) (g : ℝ) {a : ℝ} (ha : a ∈ Set.Icc (-1 : ℝ) 1) :
    (g - c * clip c g) * (a - clip c g) ≤ 0 := by
  obtain ⟨hl, hu⟩ := ha
  unfold clip
  rcases le_total (g / c) (-1) with hlo | hlo
  · rw [max_eq_left ((min_le_right _ _).trans hlo)]
    exact mul_nonpos_of_nonpos_of_nonneg
      (by linarith [(div_le_iff₀ hc).mp hlo]) (by linarith)
  rw [max_eq_right (le_min (by norm_num) hlo)]
  rcases le_total 1 (g / c) with hhi | hhi
  · rw [min_eq_left hhi]
    exact mul_nonpos_of_nonneg_of_nonpos
      (by linarith [(le_div_iff₀ hc).mp hhi]) (by linarith)
  · rw [min_eq_right hhi, mul_div_cancel₀ _ hc.ne', sub_self, zero_mul]

def score (c g a : ℝ) := g * a - c * a^2 / 2

/-- The act is chosen from m. Its true linear coefficient is g. -/
theorem motor {c : ℝ} (hc : 0 < c) (g m : ℝ) {a : ℝ} (ha : a ∈ Set.Icc (-1 : ℝ) 1) :
    score c g a - score c g (clip c m) ≤ (g - m)^2 / (2*c) := by
  rw [le_div_iff₀ (by positivity)]
  unfold score
  have h := mul_nonpos_of_nonneg_of_nonpos hc.le (normal hc m ha)
  linarith only [h, sq_nonneg (g - m - c * (a - clip c m))]

variable {I : Type*} [Fintype I]

def offer (c d : ℝ) (g a : I → ℝ) := d + ∑ i, score c (g i) (a i)

def best (c d : ℝ) (g : I → ℝ) := offer c d g (fun i => clip c (g i))

lemma offer_le {c : ℝ} (hc : 0 < c) (d : ℝ) (g a : I → ℝ)
    (ha : ∀ i, a i ∈ Set.Icc (-1 : ℝ) 1) : offer c d g a ≤ best c d g := by
  apply add_le_add le_rfl
  refine sum_le_sum fun i _ => ?_
  exact sub_nonpos.mp (by simpa using motor hc (g i) (g i) (ha i))

theorem choice_loss {c : ℝ} (hc : 0 < c) (d : ℝ) (g m : I → ℝ) :
    best c d g - offer c d g (fun i => clip c (m i)) ≤
      (∑ i, (g i - m i)^2) / (2*c) := by
  rw [best, offer, offer, add_sub_add_left_eq_sub, ← sum_sub_distrib, sum_div]
  exact sum_le_sum fun i _ => motor hc _ _ (feasible _ _)

/-- v before each row. The actual new speed is v (t+1). A reset has zero
retention, with the new start included in the offset d. -/
structure Walk (I : Type*) where
  v : ℕ → ℝ
  d : ℕ → ℝ
  g : ℕ → I → ℝ
  act : ℕ → I → ℝ

variable (p q : Walk I) (L : ℕ) (ρ w : ℕ → ℝ)

def Body := ∀ t < L, p.v (t+1) = ρ t * p.v t + p.d t + ∑ i, p.g t i * p.act t i

def pay (c : ℝ) :=
  ∑ t ∈ range L, (p.v (t+1) - ∑ i, c * (p.act t i)^2 / 2)

def impulse (c : ℝ) (t : ℕ) :=
  offer c (w t * p.d t) (fun i => w t * p.g t i) (p.act t)

def ceiling (c : ℝ) (t : ℕ) :=
  best c (w t * p.d t) (fun i => w t * p.g t i)

def Copies := w L = 0 ∧ ∀ t < L, w t = 1 + ρ (t+1) * w (t+1)

/-- The copies are forced by the sum of real rewards. -/
lemma pay_eq (c : ℝ) (hp : Body p L ρ) (hw : Copies L ρ w) :
    pay p L c = ∑ t ∈ range L, impulse p w c t + ρ 0 * w 0 * p.v 0 := by
  let f := fun t => ρ t * w t * p.v t
  have he (t : ℕ) (ht : t ∈ range L) :
      p.v (t+1) - ∑ i, c * (p.act t i)^2 / 2 = impulse p w c t + (f t - f (t+1)) := by
    have hi := mem_range.mp ht
    have hs : impulse p w c t = w t * (p.d t + ∑ i, p.g t i * p.act t i) -
        ∑ i, c * (p.act t i)^2 / 2 := by
      simp only [impulse, offer, score, sum_sub_distrib, mul_add, mul_sum, mul_assoc]
      ring
    rw [hs]
    unfold f
    linarith only [congrArg (fun z => w t * z) (hp t hi),
      congrArg (fun z => z * p.v (t+1)) (hw.2 t hi)]
  rw [pay, sum_congr rfl he, sum_add_distrib, sum_range_sub']
  simp [f, hw.1]

/-- Any other walk q, even one knowing all unknowns. The slopes m
are the learner's own read of the weighted impulse on p. -/
theorem loss {c : ℝ} (hc : 0 < c) (hp : Body p L ρ) (hq : Body q L ρ)
    (hw : Copies L ρ w) (hs : p.v 0 = q.v 0)
    (ha : ∀ t < L, ∀ i, q.act t i ∈ Set.Icc (-1 : ℝ) 1)
    (D : ℕ → ℝ) (hD : ∀ t < L, ceiling q w c t - ceiling p w c t ≤ D t)
    (m : ℕ → I → ℝ) (issue : ∀ t < L, p.act t = fun i => clip c (m t i)) :
    pay q L c - pay p L c ≤ (∑ t ∈ range L, D t) +
      (∑ t ∈ range L, ∑ i, (w t * p.g t i - m t i)^2) / (2*c) := by
  rw [pay_eq q L ρ w c hq hw, pay_eq p L ρ w c hp hw, hs,
    add_sub_add_right_eq_sub, ← sum_sub_distrib, sum_div, ← sum_add_distrib]
  refine sum_le_sum fun t ht => ?_
  have hi := mem_range.mp ht
  have ht₁ : impulse q w c t ≤ ceiling q w c t := offer_le hc _ _ _ (ha t hi)
  have ht₂ : ceiling p w c t - impulse p w c t ≤
      (∑ i, (w t * p.g t i - m t i)^2) / (2*c) := by
    rw [impulse, issue t hi]
    exact choice_loss hc _ _ _
  linarith only [ht₁, ht₂, hD t hi]

/-- Set e to the unknown minus its fit before the row, extended by zero
from death on for this proof. Orthogonality is the least-change fit
property. A missing component need only be resolved where it matters. -/
theorem loss_delayed {c : ℝ} (hc : 0 < c) (hp : Body p L ρ) (hq : Body q L ρ)
    (hw : Copies L ρ w) (hs : p.v 0 = q.v 0)
    (ha : ∀ t < L, ∀ i, q.act t i ∈ Set.Icc (-1 : ℝ) 1)
    (D : ℕ → ℝ) (hD : ∀ t < L, ceiling q w c t - ceiling p w c t ≤ D t)
    (m : ℕ → I → ℝ) (issue : ∀ t < L, p.act t = fun i => clip c (m t i))
    {J : Type*} [Fintype J] (A : ℕ → (J → ℝ) →ₗ[ℝ] (I → ℝ)) (e : ℕ → J → ℝ)
    (herr : ∀ t < L, ∀ i, w t * p.g t i - m t i = A t (e t) i)
    (d : ℕ) (hdec : Antitone fun t => ∑ j, (e t j)^2)
    (horth : ∀ t < L, e (t+d) ⬝ᵥ (e t - e (t+d)) = 0)
    (hseen : ∀ t < L, A t (e (t+d)) = 0) {B : ℝ} (hb : 0 ≤ B)
    (hsens : ∀ t < L, ∀ x, ∑ i, (A t x i)^2 ≤ B * ∑ j, (x j)^2) :
    pay q L c - pay p L c ≤ (∑ t ∈ range L, D t) +
      (d : ℝ) * B * (∑ j, (e 0 j)^2) / (2*c) := by
  apply le_trans (loss p q L ρ w hc hp hq hw hs ha D hD m issue)
  refine add_le_add le_rfl (div_le_div_of_nonneg_right ?_ (by positivity))
  refine ForceDisclosure.delayed (fun t => ∑ j, (e t j)^2) _
    hb hdec (fun _ => sum_nonneg fun _ _ => sq_nonneg _) fun t ht => ?_
  simp_rw [herr t ht]
  exact ForceDisclosure.row (A t) _ _ (horth t ht) (hseen t ht) (hsens t ht)

#print axioms motor
#print axioms pay_eq
#print axioms loss
#print axioms loss_delayed

end
end ForceRegret
