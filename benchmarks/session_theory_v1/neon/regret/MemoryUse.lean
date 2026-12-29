import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# Later use of a memory direction, tied to itself one turn on

Items 275 to 277 of REGRET_LINE.md. `K` is a finite set of rows, `p` their chances (they may depend on nothing else here),
`Φ k` what the write does to a change of memory when row `k` comes, `Q k` the cost of that change at the act of this turn.
1. `use` is the backward tie. A positive form shrunk by the writes bounds it for every length.
2. A write that flips a sign at random: the signed trace is nought, the use is not.
3. Slope and bend of one value over the memory, along a line, for finitely many acts with smooth chances: the exact recursion.
-/

namespace MemoryUse
open Finset
noncomputable section

section Tie
variable {K E : Type*} [Fintype K]

/-- Cost of losing a change `e` over `n` turns, squares taken before the average. -/
def use (p : K → ℝ) (Q : K → E → ℝ) (Φ : K → E → E) : ℕ → E → ℝ
  | 0, _ => 0
  | n + 1, e => ∑ k, p k * (Q k e + use p Q Φ n (Φ k e))

variable {p : K → ℝ} {Q : K → E → ℝ} {Φ : K → E → E}

theorem use_nonneg (hp : ∀ k, 0 ≤ p k) (hQ : ∀ k e, 0 ≤ Q k e) (n : ℕ) (e : E) :
    0 ≤ use p Q Φ n e := by
  induction n generalizing e with
  | zero => exact le_rfl
  | succ n ih => exact sum_nonneg fun k _ => mul_nonneg (hp k) (add_nonneg (hQ k e) (ih _))

/-- If the writes shrink a form `P` on average, the use is bounded for every length of life. -/
theorem use_le (hp : ∀ k, 0 ≤ p k) {P : E → ℝ} {c ρ : ℝ} (hc : 0 ≤ c) (hρ : ρ < 1)
    (hP : ∀ e, 0 ≤ P e) (hQ : ∀ e, ∑ k, p k * Q k e ≤ c * P e)
    (hΦ : ∀ e, ∑ k, p k * P (Φ k e) ≤ ρ * P e) (n : ℕ) (e : E) :
    use p Q Φ n e ≤ c / (1 - ρ) * P e := by
  have h1 : 0 < 1 - ρ := by linarith
  induction n generalizing e with
  | zero => exact mul_nonneg (div_nonneg hc h1.le) (hP e)
  | succ n ih =>
    calc use p Q Φ (n + 1) e
        ≤ ∑ k, p k * (Q k e + c / (1 - ρ) * P (Φ k e)) :=
          sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (add_le_add_right (ih _) _) (hp k)
      _ = ∑ k, p k * Q k e + c / (1 - ρ) * ∑ k, p k * P (Φ k e) := by
          rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun k _ => by ring
      _ ≤ c * P e + c / (1 - ρ) * (ρ * P e) :=
          add_le_add (hQ e) (mul_le_mul_of_nonneg_left (hΦ e) (div_nonneg hc h1.le))
      _ = c / (1 - ρ) * P e := by field_simp; ring

end Tie

section Flip

/-- The write multiplies the memory by `c` or `-c`, each with chance one half. -/
def flip (c : ℝ) (k : Bool) (e : ℝ) : ℝ := if k then c * e else -(c * e)

/-- The signed trace forgets at once. -/
theorem signed_nought (c e : ℝ) : ∑ k, (1 / 2 : ℝ) * flip c k e = 0 := by
  simp [flip]

/-- The use, with this turn's cost `e²`, adds up the squares. -/
theorem flip_use (c : ℝ) (n : ℕ) (e : ℝ) :
    use (fun _ : Bool => (1 / 2 : ℝ)) (fun _ e => e ^ 2) (flip c) n e
      = (∑ j ∈ range n, (c ^ 2) ^ j) * e ^ 2 := by
  induction n generalizing e with
  | zero => simp [use]
  | succ n ih =>
    simp only [use, ih, Fintype.sum_bool, flip, ite_true, Bool.false_eq_true, ite_false]
    rw [sum_range_succ']
    simp only [pow_succ, ← sum_mul]; ring

/-- With `c ≥ 1` it passes every bound, although the signed trace is nought. -/
theorem flip_grows {c : ℝ} (hc : 1 ≤ c) (n : ℕ) :
    (n : ℝ) ≤ use (fun _ : Bool => (1 / 2 : ℝ)) (fun _ e => e ^ 2) (flip c) n 1 := by
  rw [flip_use, one_pow, mul_one]
  calc (n : ℝ) = ∑ _j ∈ range n, (1 : ℝ) := by simp
    _ ≤ _ := sum_le_sum fun j _ => one_le_pow₀ (one_le_pow₀ hc)

end Flip

section OneValue
variable {A : Type*} [Fintype A]

/-- Value along a line of memories: chance of each act times pay now plus value at the memory written. -/
def value (π f : A → ℝ → ℝ) (r : A → ℝ) (V' : ℝ → ℝ) (t : ℝ) : ℝ :=
  ∑ a, π a t * (r a + V' (f a t))

variable {π π₁ π₂ f f₁ f₂ : A → ℝ → ℝ} {r : A → ℝ} {V' p' h' : ℝ → ℝ}

/-- Slope: score of the act times later pay, plus the later slope through the write. -/
theorem slope (hπ : ∀ a t, HasDerivAt (π a) (π₁ a t) t) (hf : ∀ a t, HasDerivAt (f a) (f₁ a t) t)
    (hV : ∀ x, HasDerivAt V' (p' x) x) (t : ℝ) :
    HasDerivAt (value π f r V')
      (∑ a, (π₁ a t * (r a + V' (f a t)) + π a t * (p' (f a t) * f₁ a t))) t := by
  unfold value
  exact HasDerivAt.fun_sum fun a _ =>
    (hπ a t).mul (((hV (f a t)).comp t (hf a t)).const_add (r a))

/-- Bend: the second slope is tied to the later slope and the later bend, and to nothing of the body. -/
theorem bend (hπ : ∀ a t, HasDerivAt (π a) (π₁ a t) t) (hπ₁ : ∀ a t, HasDerivAt (π₁ a) (π₂ a t) t)
    (hf : ∀ a t, HasDerivAt (f a) (f₁ a t) t) (hf₁ : ∀ a t, HasDerivAt (f₁ a) (f₂ a t) t)
    (hV : ∀ x, HasDerivAt V' (p' x) x) (hp : ∀ x, HasDerivAt p' (h' x) x) (t : ℝ) :
    HasDerivAt (fun t => ∑ a, (π₁ a t * (r a + V' (f a t)) + π a t * (p' (f a t) * f₁ a t)))
      (∑ a, (π₂ a t * (r a + V' (f a t)) + 2 * π₁ a t * (p' (f a t) * f₁ a t)
        + π a t * (h' (f a t) * f₁ a t ^ 2 + p' (f a t) * f₂ a t))) t := by
  refine HasDerivAt.fun_sum fun a _ => ?_
  have h1 := (hπ₁ a t).mul (((hV (f a t)).comp t (hf a t)).const_add (r a))
  have h2 := (hπ a t).mul (((hp (f a t)).comp t (hf a t)).mul (hf₁ a t))
  refine (h1.add h2).congr_deriv ?_
  simp only [Function.comp_apply, Pi.mul_apply]; ring

end OneValue
end
end MemoryUse
