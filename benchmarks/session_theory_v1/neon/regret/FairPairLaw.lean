import Mathlib.Tactic

/-!
# When pairs determine an entire course of observations

At a fresh place a fair hidden sign is drawn once. Conditional on that sign
the entries have independent probabilities μ i ± v i. An entry can specify
both a supplied channel and its observed outcome. The factorization applies
to any given sequence, including a branch consistent with a history-dependent
rule. No choice of channel is made in this file.

The proof is algebraic. Probabilities, normalization and shared meanings
across places are premises of the probabilistic interpretation.
-/

open Relation
namespace FairPairLaw
noncomputable section

variable {I : Type*}

def product (f : I → ℝ) : List I → ℝ
  | [] => 1
  | i :: is => f i * product f is

/-- Marginal probability, after averaging over the fair type. -/
def mass (μ v : I → ℝ) (is : List I) :=
  (product (μ + v) is + product (μ - v) is) / 2

private def signedMass (μ v : I → ℝ) (is : List I) :=
  (product (μ + v) is - product (μ - v) is) / 2

theorem one (μ v : I → ℝ) (i : I) : mass μ v [i] = μ i := by
  simp [mass, product]

theorem two (μ v : I → ℝ) (i j : I) :
    mass μ v [i,j] = μ i * μ j + v i * v j := by
  simp [mass, product]
  ring

private lemma mass_step (μ v : I → ℝ) (i : I) (is : List I) :
    mass μ v (i :: is) = μ i * mass μ v is + v i * signedMass μ v is := by
  simp only [mass, signedMass, product, Pi.add_apply, Pi.sub_apply]
  ring

private lemma signed_step (μ v : I → ℝ) (i : I) (is : List I) :
    signedMass μ v (i :: is) = v i * mass μ v is + μ i * signedMass μ v is := by
  simp only [mass, signedMass, product, Pi.add_apply, Pi.sub_apply]
  ring

/-- Only the products of two signed coordinates are needed. There is no need
to recover which type is positive. -/
theorem course_eq {μ v w : I → ℝ} (h : ∀ i j, v i * v j = w i * w j) (is : List I) :
    mass μ v is = mass μ w is := by
  suffices mass μ v is = mass μ w is ∧
      ∀ a, v a * signedMass μ v is = w a * signedMass μ w is from this.1
  induction is with
  | nil => simp [mass, signedMass, product]
  | cons i is ih =>
    constructor
    · rw [mass_step, mass_step, ih.1, ih.2 i]
    · intro a
      rw [signed_step, signed_step, ih.1]
      calc
        _ = (v a * v i) * mass μ w is + μ i * (v a * signedMass μ v is) := by ring
        _ = _ := by rw [h, ih.2 a]; ring

theorem from_singles_and_pairs {μ ν v w : I → ℝ}
    (h₁ : ∀ i, mass μ v [i] = mass ν w [i])
    (h₂ : ∀ i j, mass μ v [i,j] = mass ν w [i,j]) :
    ∀ is, mass μ v is = mass ν w is := by
  simp only [one] at h₁
  obtain rfl : μ = ν := funext h₁
  simp only [two, add_right_inj] at h₂
  exact course_eq h₂

/-! ## Partial overlap between channels

Here i indexes a scalar reading of a channel and v i is half the difference of
the two conditional means. Two independent observations through channels i,j
at one place have covariance v i * v j. For binary signs a component flip
simply swaps the channel's two conditional laws.
-/

/-- An observed pair in either order, with nonzero signal at each endpoint. -/
def edge (E : I → I → Prop) (v : I → ℝ) (i j : I) :=
  (E i j ∨ E j i) ∧ v i ≠ 0 ∧ v j ≠ 0

/-- Single-channel repeats and all observed cross-channel pairs agree. -/
def agrees (E : I → I → Prop) (v w : I → ℝ) :=
  (∀ i, v i * v i = w i * w i) ∧ (∀ i j, E i j → v i * v j = w i * w j)

lemma path_product {E : I → I → Prop} {v w : I → ℝ} (h : agrees E v w)
    {i j : I} (p : ReflTransGen (edge E v) i j) : v i * v j = w i * w j := by
  induction p with
  | refl => exact h.1 _
  | @tail b c _ e ih =>
      have hbc : v b * v c = w b * w c := by
        rcases e.1 with he | he
        · exact h.2 b c he
        · rw [mul_comm, h.2 c b he, mul_comm]
      apply mul_right_cancel₀ (mul_ne_zero e.2.1 e.2.1)
      calc
        _ = (v i * v b) * (v b * v c) := by ring
        _ = _ := by rw [ih, hbc, h.1 b]; ring

/-- Disconnected informative components admit opposite cross-predictions.
The witness preserves the magnitude of every channel. -/
theorem flip_component {E : I → I → Prop} {v : I → ℝ} {i j : I}
    (hn : ¬ ReflTransGen (edge E v) i j) :
    ∃ w, agrees E v w ∧ (∀ a, w a = v a ∨ w a = -v a) ∧ w i * w j = -(v i * v j) := by
  classical
  let P := fun a => ReflTransGen (edge E v) i a
  let w := fun a => if P a then -v a else v a
  have hf (a b : I) (he : E a b) (ha : v a ≠ 0) (hb : v b ≠ 0) : P a ↔ P b :=
    ⟨fun p => p.tail ⟨Or.inl he, ha, hb⟩, fun p => p.tail ⟨Or.inr he, hb, ha⟩⟩
  refine ⟨w, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro a
    simp only [w]
    split <;> ring
  · intro a b he
    by_cases ha : v a = 0
    · simp [w, ha]
    by_cases hb : v b = 0
    · simp [w, hb]
    simp only [w, hf a b he ha hb]
    split <;> ring
  · intro a
    unfold w
    split <;> simp
  · have hi : P i := .refl
    have hj : ¬ P j := hn
    simp [w, hi, hj]

/-- Exact identification criterion for a specified cross-channel product.
Same-channel pairs are assumed available. -/
theorem identifiable_iff (E : I → I → Prop) (v : I → ℝ) (i j : I) :
    (∀ w, agrees E v w → v i * v j = w i * w j) ↔
      v i = 0 ∨ v j = 0 ∨ ReflTransGen (edge E v) i j := by
  constructor
  · intro h
    by_contra hc
    push Not at hc
    obtain ⟨w, hw, _, hf⟩ := flip_component hc.2.2
    exact mul_ne_zero hc.1 hc.2.1 (by linarith [h w hw])
  · rintro (hi | hj | hp) w hw
    · have hz := hw.1 i
      rw [hi, zero_mul] at hz
      have hwi := or_self_iff.mp (mul_eq_zero.mp hz.symm)
      rw [hi, hwi, zero_mul, zero_mul]
    · have hz := hw.1 j
      rw [hj, zero_mul] at hz
      have hwj := or_self_iff.mp (mul_eq_zero.mp hz.symm)
      rw [hj, hwj, mul_zero, mul_zero]
    · exact path_product hw hp

theorem course_of_overlap {μ v w : I → ℝ} {E : I → I → Prop} (h : agrees E v w)
    (hc : ∀ i j, v i ≠ 0 → v j ≠ 0 → ReflTransGen (edge E v) i j) :
    ∀ is, mass μ v is = mass μ w is := by
  apply course_eq
  intro i j
  apply (identifiable_iff E v i j).mpr _ w h
  by_cases hi : v i = 0
  · exact Or.inl hi
  by_cases hj : v j = 0
  · exact Or.inr (Or.inl hj)
  exact Or.inr (Or.inr (hc i j hi hj))

#print axioms from_singles_and_pairs
#print axioms path_product
#print axioms flip_component
#print axioms identifiable_iff
#print axioms course_of_overlap
end
end FairPairLaw
