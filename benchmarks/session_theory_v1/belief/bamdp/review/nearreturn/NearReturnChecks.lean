import BamdpNearReturn

/-!
# Does the last piece of a practice bring something new? Checks by an independent reader

* `last_or_carried`: what `last_piece` asks for (`y`) exists exactly if the whole isn't put together from what was lived. So it is the same as saying that the key makes no use of likeness.
* `two_rates`: if pay is read as a line in how much it turns, two rates of turning lived pin the pay at every other, and no such `y` exists.
* `bend`: one more number in the key, that is 0 at all rates lived, opens it again.
-/

namespace Bamdp
namespace NearReturnChecks
open Finset Matrix

theorem last_or_carried {k : Type*} [Fintype k] [DecidableEq k] (d : ℕ → k → ℝ) (n : ℕ) (c : k → ℝ) :
    (∃ y : k → ℝ, (∀ t < n, d t ⬝ᵥ y = 0) ∧ c ⬝ᵥ y = 1) ↔ ¬ ∃ b : ℕ → ℝ, c = ∑ t ∈ range n, b t • d t := by
  constructor
  · rintro ⟨y, h, h1⟩ ⟨b, hb⟩
    rw [hb, sum_dotProduct, sum_eq_zero fun t ht => by rw [smul_dotProduct, h t (mem_range.1 ht), smul_zero]] at h1
    exact zero_ne_one h1
  · intro h
    rcases Lessons.put_together_or_free d n c with ⟨h1, -⟩ | h1
    · exact absurd h1 h
    · obtain ⟨y, h2, h3⟩ := h1 0 1
      exact ⟨y, fun t ht => by rw [h2 t ht, dotProduct_zero], h3⟩

/-- `θ 0 + θ 1 x` what an act pays that turns by `x`. -/
theorem two_rates {x₁ x₂ : ℝ} (h : x₁ ≠ x₂) (θ θ' : Fin 2 → ℝ) (e1 : ![1, x₁] ⬝ᵥ θ' = ![1, x₁] ⬝ᵥ θ) (e2 : ![1, x₂] ⬝ᵥ θ' = ![1, x₂] ⬝ᵥ θ) (x : ℝ) : ![1, x] ⬝ᵥ θ' = ![1, x] ⬝ᵥ θ := by
  simp only [dotProduct, Fin.sum_univ_two, cons_val_zero, cons_val_one] at *
  have e : θ' 1 = θ 1 := mul_left_cancel₀ (sub_ne_zero.2 h) (by linarith)
  rw [e] at e1 ⊢; linarith

theorem no_new {x₁ x₂ : ℝ} (h : x₁ ≠ x₂) (x : ℝ) : ¬ ∃ y : Fin 2 → ℝ, ![1, x₁] ⬝ᵥ y = 0 ∧ ![1, x₂] ⬝ᵥ y = 0 ∧ ![1, x] ⬝ᵥ y = 1 := fun ⟨y, h1, h2, h3⟩ => by
  have := two_rates h 0 y (by simpa using h1) (by simpa using h2) x
  rw [h3, dotProduct_zero] at this; exact one_ne_zero this

/-- `top` the most it turned so far. Any pay `p` at `x > top` fits what was lived. -/
theorem bend {top x : ℝ} (hx : top < x) (θ : Fin 3 → ℝ) (p : ℝ) : ∃ θ' : Fin 3 → ℝ, (∀ z ≤ top, ![1, z, max (z - top) 0] ⬝ᵥ θ' = ![1, z, max (z - top) 0] ⬝ᵥ θ) ∧ ![1, x, max (x - top) 0] ⬝ᵥ θ' = p := by
  have h : x - top ≠ 0 := (sub_pos.2 hx).ne'
  refine ⟨![θ 0, θ 1, (p - θ 0 - x * θ 1) / (x - top)], fun z hz => ?_, ?_⟩
  · simp [dotProduct, Fin.sum_univ_three, max_eq_right (sub_nonpos.2 hz)]
  · simp only [dotProduct, Fin.sum_univ_three, cons_val_zero, cons_val_one, cons_val_two, tail_cons, head_cons, max_eq_left (sub_pos.2 hx).le]
    field_simp; ring
end NearReturnChecks
end Bamdp

#print axioms Bamdp.NearReturnChecks.last_or_carried
#print axioms Bamdp.NearReturnChecks.two_rates
#print axioms Bamdp.NearReturnChecks.no_new
#print axioms Bamdp.NearReturnChecks.bend
