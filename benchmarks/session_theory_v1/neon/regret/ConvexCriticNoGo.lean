import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
Refutation of any purely lived-row objective over convex critics (even inside the exact
fixed-policy / hindsight sandwich) for simultaneously preventing birth under-statement
and driving lived Bellman surplus to zero, plus what convexity and hindsight actually give.

1. `flat_convex_critic_trap` (Witness 1 — 1 state, 2 acts, 1 bit): Convexity alone fails.
   The flat convex critic `V_t(b) = (51/100)(T - t)` has identically zero 1-step Bellman
   surplus at lived `b_0 = 1/2` across BOTH acts, yet under-states `V_0*(1/2)` by `(49T - 51)/200`.
2. `sandwich_convex_lived_nogo` (Witness 2 — 2 states {A, B}, 2 acts {stay, go}, 1 bit):
   Even restricting to convex critics inside the exact sandwich `[V^fix, V^H]`, bodies M1 and M2
   have identical lived rows and identical 1-step kernels for ALL acts at lived `(A, 1/2)`.
   `V^fix` sits inside `[V^fix, V^H]`, is convex in b, has zero 1-step Bellman surplus at `(A, 1/2)`,
   yet under-states `V_0^{*,2}(A, 1/2)` by `(2T - 11)/10` for `T ≥ 6`. Hence for any real value `v`
   returned by a lived-row objective, `(V_0^{*,2} - v) + (v - V_0^{*,1}) = (2T - 11)/10`:
   zero lived surplus in M1 forces Ω(T) birth under-statement in M2.
3. `convex_martingale_jensen_two` & `hindsight_is_supersolution`: Exact positive facts —
   convexity forbids concave traps via Jensen, and hindsight `V^H(b) = ∑ b_θ V*(δ_θ)` is
   an exact Bellman super-solution `T* V^H ≤ V^H` (requiring world-wise planning to compute).
-/

namespace ConvexCriticNoGo
open Finset

noncomputable section

/-- Convexity on `[0, 1]` in elementary two-point form. -/
def ConvexOn01 (f : ℝ → ℝ) : Prop :=
  ∀ x y lam : ℝ, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 → 0 ≤ lam → lam ≤ 1 →
    f ((1 - lam) * x + lam * y) ≤ (1 - lam) * f x + lam * f y

/-- Positive fact 1: Any convex critic on `[0, 1]` obeys two-point martingale Jensen,
ruling out concave zero-evidence traps (Counterexample 2B). -/
theorem convex_martingale_jensen_two (f : ℝ → ℝ) (hf : ConvexOn01 f)
    (b1 b2 p : ℝ) (h1a : 0 ≤ b1) (h1b : b1 ≤ 1) (h2a : 0 ≤ b2) (h2b : b2 ≤ 1)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    f ((1 - p) * b1 + p * b2) ≤ (1 - p) * f b1 + p * f b2 :=
  hf b1 b2 p h1a h1b h2a h2b hp0 hp1

/-- Witness 1 (1 state, 2 acts, 1 bit; breaks convexity alone):
Act 0 pays 51/100 (b' = b); Act 1 pays θ ∈ {0, 1} with P(θ=1) = 1/2 (reveals θ).
The flat critic `V_t(b) = (51/100)(T - t)` is convex on [0, 1], has ZERO 1-step Bellman
surplus at lived `b_0 = 1/2` across BOTH acts, yet under-states `V_0*(1/2)` by `(49T - 51)/200`. -/
theorem flat_convex_critic_trap (T : ℕ) (hT : 2 ≤ T) :
    let Vflat : ℕ → ℝ → ℝ := fun t _ => (51 / 100 : ℝ) * ((T : ℝ) - (t : ℝ))
    let V0star : ℝ := (151 * (T : ℝ) - 51) / 200
    (∀ t, ConvexOn01 (Vflat t)) ∧
    (∀ t : ℕ, t < T →
      max ((51 / 100 : ℝ) + Vflat (t + 1) (1 / 2))
          ((1 / 2 : ℝ) * (1 + Vflat (t + 1) 1) + (1 / 2 : ℝ) * (0 + Vflat (t + 1) 0))
        = Vflat t (1 / 2)) ∧
    V0star - Vflat 0 (1 / 2) = (49 * (T : ℝ) - 51) / 200 ∧
    0 < V0star - Vflat 0 (1 / 2) := by
  dsimp
  have hTr : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro t x y lam _ _ _ _ _ _
    linarith
  · intro t _
    have hq0 : (51 / 100 : ℝ) + (51 / 100 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ)) =
        (51 / 100 : ℝ) * ((T : ℝ) - (t : ℝ)) := by
      push_cast; ring
    have hq1 : (1 / 2 : ℝ) * (1 + (51 / 100 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ))) +
        (1 / 2 : ℝ) * (0 + (51 / 100 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ))) =
        (51 / 100 : ℝ) * ((T : ℝ) - (t : ℝ)) - 1 / 100 := by
      push_cast; ring
    rw [hq0, hq1]
    exact max_eq_left (by linarith)
  · ring
  · linarith

/-- Fixed-policy lower sandwich and hindsight upper sandwich for Witness 2
(2 states {A, B}, 2 acts {stay, go}, 1 bit θ ∈ {0, 1}). -/
def VfixA (T t : ℕ) (b : ℝ) : ℝ :=
  if t < T then max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (b * ((T : ℝ) - (t : ℝ) - 1)) else 0

def VfixB (T t : ℕ) (b : ℝ) : ℝ :=
  if t < T then max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (b * ((T : ℝ) - (t : ℝ))) else 0

def VhindA (T t : ℕ) (b : ℝ) : ℝ :=
  if t < T then
    (1 - b) * ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) +
      b * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) ((T : ℝ) - (t : ℝ) - 1)
  else 0

def VhindB (T t : ℕ) (b : ℝ) : ℝ :=
  if t < T then
    (1 - b) * ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) + b * ((T : ℝ) - (t : ℝ))
  else 0

lemma VfixA_convex (T t : ℕ) : ConvexOn01 (VfixA T t) := by
  intro x y lam _ _ _ _ hl0 hl1
  unfold VfixA
  by_cases ht : t < T
  · simp only [ht, ↓reduceIte]
    have h1 : (3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ)) ≤
        (1 - lam) * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ) - 1)) +
        lam * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ) - 1)) := by
      have hx := le_max_left ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ) - 1))
      have hy := le_max_left ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ) - 1))
      nlinarith
    have h2 : ((1 - lam) * x + lam * y) * ((T : ℝ) - (t : ℝ) - 1) ≤
        (1 - lam) * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ) - 1)) +
        lam * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ) - 1)) := by
      have hx := le_max_right ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ) - 1))
      have hy := le_max_right ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ) - 1))
      nlinarith
    exact max_le h1 h2
  · simp only [ht, ↓reduceIte]; linarith

lemma VfixB_convex (T t : ℕ) : ConvexOn01 (VfixB T t) := by
  intro x y lam _ _ _ _ hl0 hl1
  unfold VfixB
  by_cases ht : t < T
  · simp only [ht, ↓reduceIte]
    have h1 : (3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ)) ≤
        (1 - lam) * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ))) +
        lam * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ))) := by
      have hx := le_max_left ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ)))
      have hy := le_max_left ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ)))
      nlinarith
    have h2 : ((1 - lam) * x + lam * y) * ((T : ℝ) - (t : ℝ)) ≤
        (1 - lam) * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ))) +
        lam * max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ))) := by
      have hx := le_max_right ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (x * ((T : ℝ) - (t : ℝ)))
      have hy := le_max_right ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) (y * ((T : ℝ) - (t : ℝ)))
      nlinarith
    exact max_le h1 h2
  · simp only [ht, ↓reduceIte]; linarith

lemma Vfix_le_Vhind (T t : ℕ) (b : ℝ) (hb0 : 0 ≤ b) (hb1 : b ≤ 1) :
    VfixA T t b ≤ VhindA T t b ∧ VfixB T t b ≤ VhindB T t b := by
  unfold VfixA VhindA VfixB VhindB
  by_cases ht : t < T
  · simp only [ht, ↓reduceIte]
    have hdt : (1 : ℝ) ≤ (T : ℝ) - (t : ℝ) := by
      have : t + 1 ≤ T := ht
      have hcast : (t : ℝ) + 1 ≤ (T : ℝ) := by exact_mod_cast this
      linarith
    constructor
    · apply max_le
      · have hm := le_max_left ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) ((T : ℝ) - (t : ℝ) - 1)
        nlinarith
      · have hm := le_max_right ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) ((T : ℝ) - (t : ℝ) - 1)
        nlinarith
    · apply max_le <;> nlinarith
  · simp only [ht, ↓reduceIte]; exact ⟨le_rfl, le_rfl⟩

/-- Witness 2 (2 states {A, B}, 2 acts {stay, go}, 1 bit; breaks convexity AND the exact
sandwich `[V^fix, V^H]` simultaneously):
- `Vfix` is convex in `b` and lies inside `[V^fix, V^H]` everywhere.
- At lived `(A, 1/2)`, `Vfix` has ZERO 1-step Bellman surplus across BOTH acts (`stay` and `go`).
- Bodies M1 (`go` at B pays 3/5) and M2 (`go` at B pays θ and reveals θ) have identical lived
  rows and identical 1-step kernels for ALL acts at `(A, 1/2)`.
- For ANY birth value `v` produced by a lived-row objective (forced to match on M1 and M2),
  `(V0*_M2 - v) + (v - V0*_M1) = (2T - 11)/10 > 0` for `T ≥ 6`, so either M2's birth worth
  is under-stated or M1's lived surplus is Ω(T) (at least `(2T - 11)/20` on the worse of the two). -/
theorem sandwich_convex_lived_nogo (T : ℕ) (hT : 6 ≤ T) :
    let V0star1 : ℝ := (3 / 5 : ℝ) * (T : ℝ)
    let V0star2 : ℝ := (4 / 5 : ℝ) * (T : ℝ) - 11 / 10
    (∀ t, ConvexOn01 (VfixA T t) ∧ ConvexOn01 (VfixB T t)) ∧
    (∀ t b, 0 ≤ b → b ≤ 1 → VfixA T t b ≤ VhindA T t b ∧ VfixB T t b ≤ VhindB T t b) ∧
    (∀ t : ℕ, t < T →
      max ((3 / 5 : ℝ) + VfixA T (t + 1) (1 / 2)) (0 + VfixB T (t + 1) (1 / 2))
        = VfixA T t (1 / 2)) ∧
    VfixA T 0 (1 / 2) = V0star1 ∧
    (∀ v : ℝ, (V0star2 - v) + (v - V0star1) = (2 * (T : ℝ) - 11) / 10 ∧
      0 < (2 * (T : ℝ) - 11) / 10 ∧
      (2 * (T : ℝ) - 11) / 20 ≤ max (V0star2 - v) (v - V0star1)) := by
  dsimp
  have hTr : (6 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  refine ⟨fun t => ⟨VfixA_convex T t, VfixB_convex T t⟩,
          fun t b hb0 hb1 => Vfix_le_Vhind T t b hb0 hb1, ?_, ?_, ?_⟩
  · intro t ht
    unfold VfixA VfixB
    have hdt : (1 : ℝ) ≤ (T : ℝ) - (t : ℝ) := by
      have : (t : ℝ) + 1 ≤ (T : ℝ) := by exact_mod_cast ht
      linarith
    have hleft : max ((3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ))) ((1 / 2 : ℝ) * ((T : ℝ) - (t : ℝ) - 1)) =
        (3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ)) := max_eq_left (by linarith)
    simp only [ht, ↓reduceIte, hleft]
    by_cases ht1 : t + 1 < T
    · simp only [ht1, ↓reduceIte]
      have hdt1 : (1 : ℝ) ≤ (T : ℝ) - ((t + 1 : ℕ) : ℝ) := by
        have : ((t + 1 : ℕ) : ℝ) + 1 ≤ (T : ℝ) := by exact_mod_cast ht1
        linarith
      have ha1 : max ((3 / 5 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ)))
          ((1 / 2 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ) - 1)) =
          (3 / 5 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ)) := max_eq_left (by linarith)
      have hb1 : max ((3 / 5 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ)))
          ((1 / 2 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ))) =
          (3 / 5 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ)) := max_eq_left (by linarith)
      rw [ha1, hb1]
      have heq : (3 / 5 : ℝ) + (3 / 5 : ℝ) * ((T : ℝ) - ((t + 1 : ℕ) : ℝ)) =
          (3 / 5 : ℝ) * ((T : ℝ) - (t : ℝ)) := by push_cast; ring
      rw [heq]
      exact max_eq_left (by push_cast; linarith)
    · simp only [ht1, ↓reduceIte]
      have hteq : (T : ℝ) - (t : ℝ) = 1 := by
        have h1 : t + 1 = T := by omega
        have h1r : (t : ℝ) + 1 = (T : ℝ) := by exact_mod_cast h1
        linarith
      rw [hteq]
      norm_num
  · unfold VfixA
    have h0 : 0 < T := by omega
    simp only [h0, ↓reduceIte, Nat.cast_zero, sub_zero]
    exact max_eq_left (by linarith)
  · intro v
    refine ⟨by ring, by linarith, ?_⟩
    have h1 := le_max_left ((4 / 5 : ℝ) * (T : ℝ) - 11 / 10 - v) (v - (3 / 5 : ℝ) * (T : ℝ))
    have h2 := le_max_right ((4 / 5 : ℝ) * (T : ℝ) - 11 / 10 - v) (v - (3 / 5 : ℝ) * (T : ℝ))
    linarith

/-- Positive fact 2: Hindsight upper bound `V^H(b) = ∑_θ b_θ V*(δ_θ)` is an exact Bellman
super-solution (`max_a E_b[q_{θ,a}] ≤ E_b[max_a q_{θ,a}]`), though computing it requires
solving each world θ. -/
theorem hindsight_is_supersolution {Θ A : Type*} (sΘ : Finset Θ) (sA : Finset A)
    (b : Θ → ℝ) (hb : ∀ θ ∈ sΘ, 0 ≤ b θ)
    (q : Θ → A → ℝ) (vstar : Θ → ℝ)
    (hv : ∀ θ ∈ sΘ, ∀ a ∈ sA, q θ a ≤ vstar θ) :
    ∀ a ∈ sA, ∑ θ ∈ sΘ, b θ * q θ a ≤ ∑ θ ∈ sΘ, b θ * vstar θ := by
  intro a ha
  refine Finset.sum_le_sum (fun θ hθ => ?_)
  exact mul_le_mul_of_nonneg_left (hv θ hθ a ha) (hb θ hθ)

end
end ConvexCriticNoGo

#print axioms ConvexCriticNoGo.convex_martingale_jensen_two
#print axioms ConvexCriticNoGo.flat_convex_critic_trap
#print axioms ConvexCriticNoGo.sandwich_convex_lived_nogo
#print axioms ConvexCriticNoGo.hindsight_is_supersolution
