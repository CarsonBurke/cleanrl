import BamdpReading
import BamdpMoments

/-!
# Checks of `BamdpReading` and `never_tried`

* `change_right`: reading the **change** of worth, pay plus hope after less hope before, serves `life` as reading worth does. `ζ` is then the misfit of the change. Without this the 4.5% measured for the change belongs to no theorem.
* `same_first`: whether a kind has been tried by any moment doesn't depend on whether it is good. It holds for each way the dice may fall, so for learners that draw as well.
-/

open Finset Matrix
namespace Bamdp
namespace LatentChecks

section Change
open Reading Loops Trips
variable {S A k : Type*} [Fintype A] [Nonempty A] [Fintype k] [DecidableEq k] {lam ρ : ℝ}

noncomputable def byChange (lam β ζ : ℝ) (φ : S × A → k → ℝ) (η : ℕ → ℝ) (f : S → A → S) (r : S → A → ℝ) (cap : ℕ → S → A → ℝ) : Way S A k :=
  { byWorth lam β ζ φ η f r cap with rd := fun K V s a => V s + reads lam φ η (fun e => r e.1 e.2 + V (f e.1 e.2) - V e.1) K (φ (s, a)) }

theorem change_right {T : ℕ} (h : 0 < lam) {f : S → A → S} {r : S → A → ℝ} {η : ℕ → ℝ} {cap : ℕ → S → A → ℝ} {b ζ β : ℝ} {n : ℕ} {φ : S × A → k → ℝ} (hβ : β = √(lam * b + n * ζ ^ 2) + ρ) (hcap : ∀ m < T, ∀ s a, r s a + best f r m (f s a) ≤ cap m s a)
    {K : List (S × A)} (hK : K.length ≤ n) (hq : Quiet lam ρ φ η K)
    (lin : ∀ m < T, ∃ θ : k → ℝ, θ ⬝ᵥ θ ≤ b ∧ ∀ e : S × A, |r e.1 e.2 + (byChange lam β ζ φ η f r cap).hope K m (f e.1 e.2) - (byChange lam β ζ φ η f r cap).hope K m e.1 - φ e ⬝ᵥ θ| ≤ ζ) :
    Right (byChange lam β ζ φ η f r cap) f r T K where
  err m ht _ s a := by
    obtain ⟨θ, h1, h2⟩ := lin m ht
    have h3 := read h hK hq h1 h2 (φ (s, a))
    rw [← hβ] at h3
    have h4 := h2 (s, a)
    change |(byChange lam β ζ φ η f r cap).hope K m s + reads lam φ η (fun e => r e.1 e.2 + (byChange lam β ζ φ η f r cap).hope K m (f e.1 e.2) - (byChange lam β ζ φ η f r cap).hope K m e.1) K (φ (s, a)) - (r s a + (byChange lam β ζ φ η f r cap).hope K m (f s a))| ≤ β * √(width lam φ K (φ (s, a))) + ζ
    rw [abs_le] at h3 h4 ⊢
    constructor <;> linarith [h3.1, h3.2, h4.1, h4.2]
  cap := hcap
  trim m _ hm s := ⟨hm s, le_rfl⟩
end Change

theorem same_first {K : Type*} [DecidableEq K] (k : ℕ → K) (x : ℕ → (K → Bool) → Bool) (hx : ∀ j b b', (∀ i < j, x i b = true → b (k i) = b' (k i)) → (∀ i < j, x i b = x i b') → x j b = x j b') (κ : K) (b : K → Bool) (E : ℕ) :
    (∀ j < E, k j = κ → x j b = false) ↔ ∀ j < E, k j = κ → x j (Function.update b κ true) = false := by
  have key : ∀ b b' : K → Bool, (∀ i, i ≠ κ → b i = b' i) → (∀ j < E, k j = κ → x j b = false) → ∀ j < E, x j b = x j b' := fun b b' hbb never j => by
    induction j using Nat.strong_induction_on with
    | _ j ih =>
      intro hj
      refine hx j b b' (fun i hi ht => hbb _ fun e => ?_) fun i hi => ih i hi (hi.trans hj)
      rw [never i (hi.trans hj) e] at ht; exact absurd ht (by decide)
  have e : ∀ i, i ≠ κ → b i = Function.update b κ true i := fun i hi => (Function.update_of_ne hi _ _).symm
  constructor
  · intro h j hj hk; rw [← key b _ e h j hj]; exact h j hj hk
  · intro h j hj hk; rw [← key _ b (fun i hi => (e i hi).symm) h j hj]; exact h j hj hk

end LatentChecks
end Bamdp

#print axioms Bamdp.LatentChecks.change_right
#print axioms Bamdp.LatentChecks.same_first
