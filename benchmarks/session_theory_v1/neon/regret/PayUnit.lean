import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-!
# What to keep is judged in pay, after the later rows

Items 266, 273 and 274 of REGRET_LINE.md, on finite laws.
1. The pay of the act a belief calls for is a score whose excess is the regret. It is proper, not strictly.
2. A fact worth nothing for every act fixed beforehand can be worth 1/2 once a later row is seen.
3. Whatever the reader, telling theta from -theta costs at least theta^2 times the overlap of the two laws.
-/

namespace PayUnit
open Finset
noncomputable section

section Score
variable {Y A B : Type*} [Fintype Y]

/-- Pay foretold for act `a` when facts follow `p`. -/
def pay (u : A → Y → ℝ) (p : Y → ℝ) (a : A) : ℝ := ∑ y, p y * u a y

/-- Score of the report `q`: pay of the act it calls for. -/
def score (u : A → Y → ℝ) (act : (Y → ℝ) → A) (q : Y → ℝ) (y : Y) : ℝ := u (act q) y

/-- The act called for by `q` is best for `q`. -/
def Best (u : A → Y → ℝ) (act : (Y → ℝ) → A) : Prop := ∀ q a, pay u q a ≤ pay u q (act q)

variable {u : A → Y → ℝ} {act : (Y → ℝ) → A}

/-- The excess of the score is the regret of acting on `q` when `p` holds. -/
theorem excess_eq_regret (p q : Y → ℝ) :
    ∑ y, p y * (score u act p y - score u act q y) = pay u p (act p) - pay u p (act q) := by
  simp only [pay, score, mul_sub, sum_sub_distrib]

theorem proper (h : Best u act) (p q : Y → ℝ) :
    0 ≤ ∑ y, p y * (score u act p y - score u act q y) := by
  rw [excess_eq_regret]; exact sub_nonneg.mpr (h p _)

/-- The same excess is the gap of the best-pay envelope over its tangent at `q`. -/
theorem excess_eq_bregman (p q : Y → ℝ) :
    ∑ y, p y * (score u act p y - score u act q y)
      = pay u p (act p) - pay u q (act q) - ∑ y, (p y - q y) * u (act q) y := by
  rw [excess_eq_regret]; simp only [pay, sub_mul, sum_sub_distrib]; ring

/-- Beliefs that call for the same act cannot be told apart by it. -/
theorem same_act_no_excess {p q : Y → ℝ} (h : act p = act q) :
    ∑ y, p y * (score u act p y - score u act q y) = 0 := by
  rw [excess_eq_regret, h, sub_self]

end Score

section LaterRow

/-- A fair sign. -/
def sg (b : Bool) : ℝ := if b then 1 else -1

/-- Mean pay of the last use when fact `X` and later row `K` are fair and the act is `b X K`. -/
def last (b : Bool → Bool → ℝ) : ℝ :=
  (∑ x, ∑ k, (sg x * sg k * b x k - b x k ^ 2 / 2)) / 4

/-- For any act fixed before the row, the pay law averages to the same number whatever `X` is. -/
theorem fixed_act_blind (c : ℝ) (x : Bool) :
    ∑ k, (sg x * sg k * c - c ^ 2 / 2) = -c ^ 2 := by
  cases x <;> simp [sg]; all_goals ring

/-- Even the whole law of the pay is the same: the two values are swapped. -/
theorem fixed_act_same_law (c : ℝ) (φ : ℝ → ℝ) (x : Bool) :
    ∑ k, φ (sg x * sg k * c - c ^ 2 / 2) = φ (c - c ^ 2 / 2) + φ (-c - c ^ 2 / 2) := by
  cases x <;> simp [sg] <;> ring

/-- Without `X` in memory the last use earns nothing at best, even with the row in hand. -/
theorem without_fact (b : Bool → ℝ) : last (fun _ k => b k) ≤ 0 := by
  simp only [last, sg, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  nlinarith [sq_nonneg (b true), sq_nonneg (b false)]

/-- With `X` kept it earns one half, and no act does better. -/
theorem with_fact : last (fun x k => sg x * sg k) = 1 / 2 := by
  simp [last, sg]; norm_num

theorem with_fact_best (b : Bool → Bool → ℝ) : last b ≤ 1 / 2 := by
  simp only [last, sg, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  nlinarith [sq_nonneg (b true true - 1), sq_nonneg (b true false + 1),
    sq_nonneg (b false true + 1), sq_nonneg (b false false - 1)]

/-- Mean pay of the first use, act `a A`, for a fair sign `A`. -/
def first (δ ε : ℝ) (a : Bool → ℝ) : ℝ := (∑ s, (δ * sg s + ε * sg s * a s - a s ^ 2 / 2)) / 2

/-- Keeping `A` for the first use is worth at most `ε²/2`, and that is reached. -/
theorem first_best (δ ε : ℝ) (a : Bool → ℝ) : first δ ε a ≤ ε ^ 2 / 2 := by
  simp only [first, sg, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  nlinarith [sq_nonneg (a true - ε), sq_nonneg (a false + ε)]

theorem first_reached (δ ε : ℝ) : first δ ε (fun s => ε * sg s) = ε ^ 2 / 2 := by
  simp [first, sg]; ring

/-- Keeping what matters now earns less than keeping what will matter, for `ε < 1`. -/
theorem keep_for_later {δ ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε < 1) (a : Bool → ℝ) (b : Bool → ℝ) :
    first δ ε a + last (fun _ k => b k) < first δ ε (fun _ => 0) + last (fun x k => sg x * sg k) := by
  have h := first_best δ ε a
  have h' := without_fact b
  have h2 : first δ ε (fun _ => 0) = 0 := by simp [first, sg]
  rw [with_fact, h2]; nlinarith

end LaterRow

section Floor
variable {Ω : Type*} [Fintype Ω]

/-- Any reader `g`, biased or not, of a number that is `θ` under `p` and `-θ` under `q`. -/
theorem two_point (p q g : Ω → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i) (θ : ℝ) :
    θ ^ 2 * ∑ i, min (p i) (q i)
      ≤ (∑ i, p i * (g i - θ) ^ 2 + ∑ i, q i * (g i + θ) ^ 2) / 2 := by
  rw [← sum_add_distrib, mul_sum, sum_div]
  refine sum_le_sum fun i _ => ?_
  have h1 := mul_le_mul_of_nonneg_right (min_le_left (p i) (q i)) (sq_nonneg (g i - θ))
  have h2 := mul_le_mul_of_nonneg_right (min_le_right (p i) (q i)) (sq_nonneg (g i + θ))
  have h3 : 0 ≤ min (p i) (q i) * g i ^ 2 := mul_nonneg (le_min (hp i) (hq i)) (sq_nonneg _)
  nlinarith

end Floor
end
end PayUnit
