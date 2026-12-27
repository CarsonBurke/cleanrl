import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-!
# What an act is worth by what it does to the weights

The state is what is seen and the agent's own weights, and a step of learning is part of how that state moves. `Kda` and `BamdpBelief` have it that a KDA memory with its sureness, `(m, P)`, is the whole belief where what comes is linear in known keys. Here: what is an act with key `f` worth through the weights it leaves?

What comes is `m · f + ξ`. The agent foresees `ξ` with mean nought and square `s = v + f · P f`. The write is `m + (ξ / s) P f`, and `P` loses `(P f)(P f)ᵀ / s`. Let `V m P` be what is still to be had, and take it up to second order in `m` and first in `P`: `c + b · m + m · H m + tr (G P)`.

* `worth`: the act is worth, through the weights, `(P f) · (H - G) (P f) / s`. Exact for such a `V`, for any chance with that mean and square. `c`, `b` and `m` drop out.
* `is_fall`, `over_life`: that is the fall of one number, `tr (M P)`, `M = H - G`. At one `M` all acts of a life together are worth that number at birth less what is left of it at the end; where `M` and `P` are nowhere below nought, no more than at birth. So looking ends by itself.
* `last_look`: if `n` turns by the weights follow and no more is learnt, `M` is `n K`, `K` the bend of what a turn is worth to who goes by weights `m`.
* `near`: for any `V`, off by at most the mean of what the second order misses.
* `joint`: with unknown moves what is seen next is itself the surprise. Then the slope of value in the weights differs from outcome to outcome, and an act is worth `(mean of ξ b) · P f / s` besides.
* `nothing_foreseen`: a memory that takes its own forecast for sure expects no write, so no act is worth anything by what it teaches, for any `V`.
* `noise_pays`: the plain write `m + β ξ f`, with chance `v` foreseen but no sureness held, prices an act at `β² v f · H f`, whether or not anything is left to learn there. With `β` fixed it never stops looking at noise.
* `sureness_not_enough`: two acts with one forecast and one sureness, in one memory, with worths `1 / (v + 1)` and nought.

**Reading.** What the agent needs of `V` is one matrix, `H - G`: what knowing is worth, by direction. It has the shape of the slope of value in the belief, and acts on `P f`, all that the act would teach about every key, not only its own. So a critic told only the forecast, the sureness at the act and the life left can't do, however well it is trained.

`K` is nought along whatever would not change what is done: with best acts `a m` and pay bent by `Q` in the act, it is half of `a'ᵀ Q a'` (by hand). So in `last_look` news is worth how far it would move the acts, times the turns left. That can be had from the actor itself.

## Limits

* `V` is given here. Nothing says how one life finds `M`, which hangs on the turns left, on what is seen, and on what will be learnt later. In `last_look` nothing is learnt later, and `n K` is far off both ways once more is: `BamdpLearntAnyway`.
* `near` says what is missed and doesn't bound it. Early in a life, or where a write would turn the acts over, the second order may be poor: a jump in what is best has no bend at all just beside it, and `M` would say that looking is worth nothing: `BamdpWorthOfSwitching`.
* One number comes at each act, linear in known keys. The keys of a network that learns move.
* `noise_pays` and `nothing_foreseen` are about what the memory itself foresees, not about how well it learns.
-/

namespace BamdpWorthOfLearning

open Finset Matrix

variable {k O : Type*} [Fintype k] [Fintype O]

/-- Chance with mean nought and square `s`. -/
structure Chance (p ξ : O → ℝ) (s : ℝ) : Prop where
  pos : ∀ o, 0 ≤ p o
  one : ∑ o, p o = 1
  mean : ∑ o, p o * ξ o = 0
  sq : ∑ o, p o * ξ o ^ 2 = s

/-- What comes at key `f` is foreseen this wide. -/
def width (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) : ℝ := v + f ⬝ᵥ P *ᵥ f

/-- The write to the weights. -/
noncomputable def write (v : ℝ) (P : Matrix k k ℝ) (f m : k → ℝ) (x : ℝ) : k → ℝ :=
  m + (x / width v P f) • (P *ᵥ f)

/-- What the write leaves unsure. -/
noncomputable def left (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) : Matrix k k ℝ :=
  P - (width v P f)⁻¹ • vecMulVec (P *ᵥ f) (P *ᵥ f)

/-- What is still to be had, to second order in the weights and first in what is unsure. -/
def ahead (c : ℝ) (b : k → ℝ) (H G : Matrix k k ℝ) (m : k → ℝ) (P : Matrix k k ℝ) : ℝ :=
  c + b ⬝ᵥ m + m ⬝ᵥ H *ᵥ m + (G * P).trace

/-- The mean of a value quadratic in a step along `d`. -/
lemma along {p ξ : O → ℝ} {s : ℝ} (h : Chance p ξ s) (b m d : k → ℝ) (H : Matrix k k ℝ) (r : ℝ) :
    ∑ o, p o * (b ⬝ᵥ (m + (ξ o * r) • d) + (m + (ξ o * r) • d) ⬝ᵥ H *ᵥ (m + (ξ o * r) • d))
      = b ⬝ᵥ m + m ⬝ᵥ H *ᵥ m + s * r ^ 2 * (d ⬝ᵥ H *ᵥ d) := by
  have e : ∀ o, p o * (b ⬝ᵥ (m + (ξ o * r) • d)
        + (m + (ξ o * r) • d) ⬝ᵥ H *ᵥ (m + (ξ o * r) • d))
      = p o * (b ⬝ᵥ m + m ⬝ᵥ H *ᵥ m)
        + p o * ξ o * (r * (b ⬝ᵥ d + m ⬝ᵥ H *ᵥ d + d ⬝ᵥ H *ᵥ m))
        + p o * ξ o ^ 2 * (r ^ 2 * (d ⬝ᵥ H *ᵥ d)) := by
    intro o
    simp only [dotProduct_add, add_dotProduct, mulVec_add, mulVec_smul, dotProduct_smul,
      smul_dotProduct, smul_eq_mul]
    ring
  simp_rw [e, sum_add_distrib, ← sum_mul, h.one, h.mean, h.sq]
  ring

/-- **What an act is worth through the weights.** -/
theorem worth {p ξ : O → ℝ} {v : ℝ} {P : Matrix k k ℝ} {f : k → ℝ} (h : Chance p ξ (width v P f))
    (hs : width v P f ≠ 0) (c : ℝ) (b m : k → ℝ) (H G : Matrix k k ℝ) :
    ∑ o, p o * ahead c b H G (write v P f m (ξ o)) (left v P f) - ahead c b H G m P
      = (P *ᵥ f) ⬝ᵥ (H - G) *ᵥ (P *ᵥ f) / width v P f := by
  have t : (G * left v P f).trace
      = (G * P).trace - (width v P f)⁻¹ * ((P *ᵥ f) ⬝ᵥ G *ᵥ (P *ᵥ f)) := by
    rw [left, Matrix.mul_sub, trace_sub, Matrix.mul_smul, trace_smul, mul_vecMulVec, trace_vecMulVec,
      smul_eq_mul, dotProduct_comm]
  have e : ∀ o, p o * ahead c b H G (write v P f m (ξ o)) (left v P f)
      = p o * (c + (G * left v P f).trace)
        + p o * (b ⬝ᵥ (m + (ξ o * (width v P f)⁻¹) • (P *ᵥ f))
          + (m + (ξ o * (width v P f)⁻¹) • (P *ᵥ f)) ⬝ᵥ H *ᵥ
            (m + (ξ o * (width v P f)⁻¹) • (P *ᵥ f))) := by
    intro o; simp only [ahead, write, div_eq_mul_inv]; ring
  simp_rw [e, sum_add_distrib]
  rw [← sum_mul, h.one, along h, t, ahead, sub_mulVec, dotProduct_sub]
  field_simp
  ring

/-- **That worth is the fall of one number**, `tr (M P)`: what being unsure still costs. -/
theorem is_fall (v : ℝ) (P M : Matrix k k ℝ) (f : k → ℝ) :
    (P *ᵥ f) ⬝ᵥ M *ᵥ (P *ᵥ f) / width v P f = (M * P).trace - (M * left v P f).trace := by
  rw [left, Matrix.mul_sub, trace_sub, Matrix.mul_smul, trace_smul, mul_vecMulVec, trace_vecMulVec,
    smul_eq_mul, dotProduct_comm]
  ring

/-- What is unsure along a life of acts. -/
noncomputable def unsure (v : ℝ) (P : Matrix k k ℝ) (f : ℕ → k → ℝ) : ℕ → Matrix k k ℝ
  | 0 => P
  | t + 1 => left v (unsure v P f t) (f t)

/-- **Over a life at one `M`** all acts together are worth what was unsure at birth less what still is. -/
theorem over_life (v : ℝ) (P M : Matrix k k ℝ) (f : ℕ → k → ℝ) (n : ℕ) :
    ∑ t ∈ range n, (unsure v P f t *ᵥ f t) ⬝ᵥ M *ᵥ (unsure v P f t *ᵥ f t)
        / width v (unsure v P f t) (f t)
      = (M * P).trace - (M * unsure v P f n).trace := by
  simp_rw [is_fall]
  exact sum_range_sub' (fun t => (M * unsure v P f t).trace) n

/-- **If this is the last look** and `n` turns by the weights follow, a turn being worth
`c + b · m + m · K m` to who goes by weights `m`, then `M` is `n K`. -/
theorem last_look {p ξ : O → ℝ} {v : ℝ} {P : Matrix k k ℝ} {f : k → ℝ} (h : Chance p ξ (width v P f))
    (hs : width v P f ≠ 0) (c : ℝ) (b m : k → ℝ) (K : Matrix k k ℝ) (n : ℝ) :
    ∑ o, p o * (n * ahead c b K 0 (write v P f m (ξ o)) (left v P f)) - n * ahead c b K 0 m P
      = n * ((P *ᵥ f) ⬝ᵥ K *ᵥ (P *ᵥ f)) / width v P f := by
  have w := worth h hs c b m K 0
  rw [sub_zero] at w
  rw [mul_div_assoc, ← w, mul_sub, mul_sum]
  congr 1
  exact sum_congr rfl fun o _ => by ring

/-- **For any value**, off by no more than the mean of what the second order misses. -/
theorem near {p ξ : O → ℝ} {v : ℝ} {P : Matrix k k ℝ} {f : k → ℝ} (h : Chance p ξ (width v P f))
    (hs : width v P f ≠ 0) (c : ℝ) (b m : k → ℝ) (H G : Matrix k k ℝ)
    (V : (k → ℝ) → Matrix k k ℝ → ℝ) (miss : O → ℝ) (h0 : V m P = ahead c b H G m P)
    (hV : ∀ o, |V (write v P f m (ξ o)) (left v P f)
      - ahead c b H G (write v P f m (ξ o)) (left v P f)| ≤ miss o) :
    |(∑ o, p o * V (write v P f m (ξ o)) (left v P f) - V m P)
      - (P *ᵥ f) ⬝ᵥ (H - G) *ᵥ (P *ᵥ f) / width v P f| ≤ ∑ o, p o * miss o := by
  rw [← worth h hs c b m H G, h0, sub_sub_sub_cancel_right, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun o _ => ?_)
  rw [← mul_sub, abs_mul, abs_of_nonneg (h.pos o)]
  exact mul_le_mul_of_nonneg_left (hV o) (h.pos o)

/-- **Where what is seen next goes with the surprise**, as with unknown moves, the value ahead has its own
`c o` and `b o` for each outcome, and one term more: how the slope in the weights goes with the surprise. -/
theorem joint {p ξ : O → ℝ} {v : ℝ} {P : Matrix k k ℝ} {f : k → ℝ} (h : Chance p ξ (width v P f))
    (hs : width v P f ≠ 0) (c : O → ℝ) (b : O → k → ℝ) (m : k → ℝ) (H G : Matrix k k ℝ) :
    ∑ o, p o * ahead (c o) (b o) H G (write v P f m (ξ o)) (left v P f)
        - ∑ o, p o * ahead (c o) (b o) H G m P
      = (∑ o, (p o * ξ o) • b o) ⬝ᵥ (P *ᵥ f) / width v P f
        + (P *ᵥ f) ⬝ᵥ (H - G) *ᵥ (P *ᵥ f) / width v P f := by
  have w := worth h hs 0 0 m H G
  have e : ∀ o, p o * ahead (c o) (b o) H G (write v P f m (ξ o)) (left v P f)
        - p o * ahead (c o) (b o) H G m P
      = ((p o * ξ o) • b o) ⬝ᵥ (P *ᵥ f) / width v P f
        + (p o * ahead 0 0 H G (write v P f m (ξ o)) (left v P f) - p o * ahead 0 0 H G m P) := by
    intro o
    simp only [ahead, write, dotProduct_add, dotProduct_smul, smul_dotProduct, smul_eq_mul,
      zero_dotProduct]
    ring
  rw [← sum_sub_distrib, sum_congr rfl fun o _ => e o, sum_add_distrib, ← sum_div,
    ← sum_dotProduct, sum_sub_distrib, ← sum_mul, h.one, one_mul, w]

/-- **Who takes the forecast for sure foresees no write.** -/
theorem nothing_foreseen (β : ℝ) (f m : k → ℝ) (V : (k → ℝ) → ℝ) :
    V (m + (β * (m ⬝ᵥ f - m ⬝ᵥ f)) • f) - V m = 0 := by simp

/-- **Who foresees chance but holds no sureness pays for noise**, for ever and everywhere alike. -/
theorem noise_pays {p ξ : O → ℝ} {v : ℝ} (h : Chance p ξ v) (β : ℝ) (b f m : k → ℝ)
    (H : Matrix k k ℝ) :
    ∑ o, p o * (b ⬝ᵥ (m + (ξ o * β) • f) + (m + (ξ o * β) • f) ⬝ᵥ H *ᵥ (m + (ξ o * β) • f))
      - (b ⬝ᵥ m + m ⬝ᵥ H *ᵥ m) = β ^ 2 * v * (f ⬝ᵥ H *ᵥ f) := by
  rw [along h]; ring

/-- The two acts of `sureness_not_enough`. -/
def one : Fin 2 → ℝ := ![1, 0]
def two : Fin 2 → ℝ := ![0, 1]

/-- **One forecast, one sureness, two worths.** Only what the first act teaches is of use. -/
theorem sureness_not_enough (v : ℝ) :
    let P : Matrix (Fin 2) (Fin 2) ℝ := 1
    let M : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 0]
    (0 : Fin 2 → ℝ) ⬝ᵥ one = (0 : Fin 2 → ℝ) ⬝ᵥ two ∧ width v P one = width v P two ∧
      (P *ᵥ one) ⬝ᵥ M *ᵥ (P *ᵥ one) / width v P one = 1 / (v + 1) ∧
      (P *ᵥ two) ⬝ᵥ M *ᵥ (P *ᵥ two) / width v P two = 0 := by
  simp [one, two, width, dotProduct, mulVec, Fin.sum_univ_two]

end BamdpWorthOfLearning

#print axioms BamdpWorthOfLearning.worth
#print axioms BamdpWorthOfLearning.is_fall
#print axioms BamdpWorthOfLearning.over_life
#print axioms BamdpWorthOfLearning.last_look
#print axioms BamdpWorthOfLearning.near
#print axioms BamdpWorthOfLearning.joint
#print axioms BamdpWorthOfLearning.nothing_foreseen
#print axioms BamdpWorthOfLearning.noise_pays
#print axioms BamdpWorthOfLearning.sureness_not_enough
