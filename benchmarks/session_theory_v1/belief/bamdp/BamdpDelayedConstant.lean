import BamdpDelayed

/-!
# The constant where acts cost, or reach the paid place later

The agent of `BamdpDelayed` beside any other agent on any record, in real pay, for bodies with known moves. One unbroken life, pay with normal chance `Y`, a normal prior, the exact filter.

**In short.** Let `m ≥ 2` paid directions be such that no kick reaches them, at once or later. An agent that takes the mean and a stray for `v`, acts by the settled rule for that and holds it long enough, falls short of the settled rule told `v` by at most `6 (1 + ε) √g m / (m - 1)` times what any other agent does, and a log (`near_best`). `Σ c²`, the size of the body, `N`, the prior and `Y` aren't in the factor; they are in the log's. **`g` is what stays**: a bound on what strays tell for their price, where a held one tells 1, so `g ≥ 1`. For place and speed `g = 1`, and the factor for two lines is any above 12 (`cart_near`). **`g` has no bound over all bodies, and holding is the wrong way to stray where all paid lines are like that.** Where a place springs to its other side at each act (`flip`), whoever holds falls behind at least `(2 S - 1) / 200` times as far as one who swings from side to side of the best place (`swings_beat`), and no agent does better than that one but for 25 (`swings_near`). `S` is as large as one likes.

It isn't slow bodies that are bad: they ask for longer holds, which goes into the log. The bad ones, left to themselves, answer some beat much more than a steady push, and pushing to rest there costs much more than the place does.

**1. The upper side**
* `fair_tight`, `owes_dark`, `every_body`: the reader's, for free acts (`review/untilwrong/UntilWrongAny.lean`), brought here with their lemmas.
* `loses_dark`: `3 (1 + θ) Y m √(J Σc² (N + J))` and logs, `J = r + 1` acts to a hold. `rough²` is gone from it, and unkicked directions alone count in `√N` (`Missed`; every body has such an `m`: `missed_any`).
* `long_hold`: **in every body there are holds with `J Σ c² ≤ 1 + η`.** The weights of `fades`, moved along and shared out. So a long hold is read as well as if the place were at rest from the first act.
* `slow_hold`: for one slow number `l` the best weights are `1 - λ l^j` in proportion; `J Σ c² ≤ J / (J - (1 + l) / (1 - l))`, so 3 at `J = 3 / (1 - l)`. It mends `slow_two` of the review, where `J = 2`.

**2. The floor**
* `floor_slow`: `(m - 1) Y √(N / g) / 2` less a number, for any agent, any record and lots, any start.
* `Stores`: what `g` is. An act tells, and leaves in the place to be told later, no more than was there and `g` times its price.
* `stores_charged`: each settled body where places are charged has some `g`. `stores_rest`: with `Z > 0`, what it costs to rest at a paid place over what that place itself is charged will do. For place and speed that is 1, as no push is needed there.

**3. Both, in real pay**
* `below`: what an agent earns short of a roof on the pay. `real_most`, `real_least`: beside the settled rule told `v` that is `lacks` over the life, but for a sum `N` isn't in. **No factor is lost** (the reader's `told_most` had `2 b`): acts long before the end count whole, as the place they spoil is charged for by then.
* `near_best`, `near_best_all`: `X` is what the other falls short of the settled rule told `v`, or more. `Charged` bodies with a roof; `Q > 0`, `R ≥ 0`, `Z ≥ 0` is enough (`roofed_all`), and place and speed is one (`cart_roofed`).

**4. Where to hold is wrong** (`flip`: `x' = a - x` on each line, paid `x' · v - x'² / 2 - S (S - 1) a² / 2`)
* To rest off the best place takes a push at each act. To be at `+u` and then at `-u` off it takes next to none.
* `hold_least`: strays held `2 S` acts or more lose `(m - 1) Y √(N / 14) / 2` whatever `S` is. Any stray, by lot or not.
* `flip_stores`: `g = (2 S - 1)²`. So any agent loses `(m - 1) Y √N / (2 (2 S - 1))`, less a number.
* `swing_from`: what any course of swings loses. `swings_most`: `13 Y √(N / 2) / (2 S - 1)` and a number, for some swings along the one line, then as many along the other, then none.
* **How the best should stray, in general (by hand, from memory of the bounded-real lemma):** the least `g` is the most, over all frequencies, that a stray of that beat tells for its price, over what one of beat nought tells. So `a = G m - K x + δ`, with `δ` a wave at the best beat, by a root of what isn't known. Shown for `flip` alone. The coin drawn anew at each act has all beats alike: there about `√(2 S - 1)` times the swings (by hand).

**Drawn** (job 47961; `flip`, two lines; 192 worlds from the prior, spread 1; `Y = 1`; start 0; loss by `lacks` at `1e4 / 1e5 / 1e6` acts, one error at the end in brackets):

      agent                       S = 2                   S = 5                   S = 10                  S = 20
      certainty                   1177 / .. / 1.2e5       131 / 1308 / 13081      29 / 294 / 2935         7.0 / 70 / 697 (51)
      coin, each act              116 / 322 / 934 (35)    76 / 244 / 712 (19)     37 / 166 / 535 (13)     13 / 85 / 375 (10)
      coin, held 3                157 / 426 / 1170 (37)   111 / 379 / 1037 (28)   47 / 242 / 849 (20)     13 / 106 / 575 (17)
      coin, held 2 S              155 / 437 / 1256 (43)   139 / 497 / 1432 (40)   55 / 401 / 1690 (53)    14 / 131 / 1048 (34)
      coin, held 6 S              167 / 459 / 1304 (43)   147 / 547 / 1584 (44)   55 / 414 / 1749 (48)    14 / 133 / 1113 (40)
      swings, not told N          76 / 203 / 568 (17)     35 / 97 / 280 (6)       21 / 55 / 155 (4)       15 / 31 / 80 (2)
      swings of `swings_most`     73 / 212 / 644 (14)     29 / 78 / 225 (4)       17 / 41 / 115 (2)       6.2 / 23 / 60 (1)
      floor, its `√N` part        17 / 53 / 167           5.6 / 18 / 56           2.6 / 8.3 / 26          1.3 / 4.1 / 13

At `1e6` acts the held coin is 2, 6, 11 and 14 times the swings that aren't told `N`. Those go by `√(bit S) F (1, ± 1)`, `F` a root of the spread, set anew after 2, 4, 8, .. pairs; that they do so well is drawn, not shown. At `S = 20` the held coin has hardly begun to tell, and does worse than certainty. On place and speed with two still lines the held coin is about 2.7 times the floor's `√N` part (job 47954, `BamdpDelayed`), where 12 is shown.

## Limits
* Moves known. The settled rule is given (`Settled`), and is the measure only where places are charged for: not in `x' = 2 x + a` with free ones (`runs_away`).
* In the mean over the prior the agents hold, and with normal chance in the pay. `N`, the prior and the start are any; the number beside the log grows with the hold, so with slow bodies and small `ε`, and is very large as proved. For place and speed at spread 1 and `ε = 1` the hold taken in the proof is 384,181 acts, that number at least 4e7, and the bound is better than never learning only from about 1e9 acts. With the best weights `loses_dark` is so from about 4,000 (job 47967).
* `m ≥ 2` only. With one unkicked direction or none the orders are those of `BamdpDelayed` and no factor is shown here (for free acts one direction is in `fair_lone_any`, `review/untilwrong/UntilWrongDelayed.lean`). By hand that factor may hang on the body even where `g = 1`: a long hold hears only the slow part of the kicks.
* How long to hold is picked from the body and `ε`; the agent must be told it. `long_hold` says there is such a hold, not a short one.
* `g` of `stores_charged` may be far above the least. That waves reach the least `g` in every body, and with it a factor free of the body, isn't shown.
* `swings_most` and `swings_beat`: the agent that swings is told `S`, `N` and how many swings, and its swings grow as `N^(1/4)`. Two lines. `hold_least` is for strays held `2 S` acts or more; shorter ones are drawn only. The factor `(2 S - 1) / 200` is more than 1 only from `S` = 101 on; below that it is drawn. That the holding agent isn't told `N` makes no difference (`swings_beat_told` in `review/untilwrong/UntilWrongDelayedConstant.lean`).
* Finitely many lots and kicks. `swings_beat` and `swings_near` hold from some `N₀` on that isn't worked out.

New against the older files: `loses_dark` with `long_hold`, `Stores` and the floor by it, real pay with no factor lost, all of 4. The floor's way is `floor_open`'s (the reader's), carried along the loop; `real_most` only telescopes; `Charged` is the reader's. From memory, not looked up: Cayley and Hamilton, the bounded-real lemma (Kalman, Yakubovich, Popov), that a system is best learnt by driving it at the beats it rings at (experiment design), Potter's root of the filter (1963), `√N` for unknown moves with known order (Simchowitz and Foster 2020). I don't know of this factor elsewhere, and didn't search.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace DelayedConstant
open NearBestMoves OnePrice LinearBody FullBelief FullBeliefAny Gaussian Body

/-! ### Fourth powers of a sum of lots -/

section Fourth
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- A sum of signs beside a fixed part: its fourth power is in the mean at most 3 times its square's mean squared. -/
lemma toss_four (y : k → ℝ) (a : ℝ) (s : Finset k) : toss (fun ε => (a + ∑ j ∈ s, y j * sgn (ε j)) ^ 4) ≤ 3 * (a ^ 2 + ∑ j ∈ s, y j ^ 2) ^ 2 := by
  induction s using Finset.induction_on with
  | empty => simp only [sum_empty, add_zero, toss_const]; nlinarith [sq_nonneg (a ^ 2)]
  | insert j s hj ih =>
    set R : (k → Bool) → ℝ := fun ε => a + ∑ i ∈ s, y i * sgn (ε i) with hR
    have hflip : ∀ ε, R (Function.update ε j (!ε j)) = R ε := fun ε => by
      simp only [hR]; congr 1
      refine sum_congr rfl fun i hi => ?_
      have : i ≠ j := fun h => hj (by rw [← h]; exact hi)
      rw [Function.update_of_ne this]
    have odd : toss (fun ε => sgn (ε j) * (4 * R ε ^ 3 * y j + 4 * R ε * y j ^ 3)) = 0 := toss_odd j fun ε => by
      rw [hflip, Function.update_self, sgn_not]; ring
    have sq : toss (fun ε => R ε ^ 2) = a ^ 2 + ∑ i ∈ s, y i ^ 2 := by
      have h := toss_sq a (fun i => if i ∈ s then y i else 0)
      have e : ∀ ε : k → Bool, ∑ i, (if i ∈ s then y i else 0) * sgn (ε i) = ∑ i ∈ s, y i * sgn (ε i) := fun ε => by
        simp only [ite_mul, zero_mul]; rw [sum_ite_mem, univ_inter]
      simp only [e] at h
      simp only [hR]; rw [h]; congr 1
      simp only [ite_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]; rw [sum_ite_mem, univ_inter]
    have e : ∀ ε : k → Bool, (a + ∑ i ∈ insert j s, y i * sgn (ε i)) ^ 4 = (R ε ^ 4 + (6 * y j ^ 2) * R ε ^ 2 + y j ^ 4) + sgn (ε j) * (4 * R ε ^ 3 * y j + 4 * R ε * y j ^ 3) := fun ε => by
      rw [sum_insert hj]
      have h1 : a + (y j * sgn (ε j) + ∑ i ∈ s, y i * sgn (ε i)) = R ε + y j * sgn (ε j) := by simp only [hR]; ring
      have h2 : sgn (ε j) ^ 2 = 1 := by rw [_root_.sq, sgn_sq]
      rw [h1]; linear_combination (6 * R ε ^ 2 * y j ^ 2 + 4 * R ε * y j ^ 3 * sgn (ε j) + y j ^ 4 * (sgn (ε j) ^ 2 + 1)) * h2
    simp only [e]
    rw [toss_add, odd, toss_add, toss_add, toss_mul, sq, toss_const, sum_insert hj]
    have h0 : 0 ≤ ∑ i ∈ s, y i ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    change toss (fun ε => R ε ^ 4) ≤ _ at ih
    nlinarith [sq_nonneg (y j ^ 2)]

variable {Ω : Type*} [Fintype Ω] [Nonempty Ω]

lemma lot_cauchy {f g : Ω → ℝ} : (lot fun o => f o * g o) ^ 2 ≤ (lot fun o => f o ^ 2) * lot fun o => g o ^ 2 := by
  have h1 : ∀ τ : ℝ, 0 ≤ (lot fun o => f o ^ 2) * (τ * τ) + (-(2 * lot fun o => f o * g o)) * τ + lot fun o => g o ^ 2 := fun τ => by
    have h2 : 0 ≤ lot fun o => (τ * f o - g o) ^ 2 := lot_nonneg fun _ => sq_nonneg _
    have e : ∀ o, (τ * f o - g o) ^ 2 = (τ ^ 2 * f o ^ 2 + (-(2 * τ)) * (f o * g o)) + g o ^ 2 := fun o => by ring
    simp only [e] at h2
    rw [lot_add, lot_add, lot_mul, lot_mul] at h2; linarith
  have h3 := discrim_le_zero h1
  rw [discrim] at h3; nlinarith

/-- **What is told through a chance that hangs on the lots.** `X` is what is looked for, `y + Σ U²` the chance it is seen through. Where fourth powers are held by `J`, only `J` times the mean of the second part counts, and `y` counts once. -/
lemma lot_seen {ι : Type*} [Fintype ι] {X : Ω → ℝ} {U : ι → Ω → ℝ} {y J : ℝ} (hy : 0 < y) (hJ : 0 ≤ J)
    (hX : (lot fun o => X o ^ 4) ≤ J * (lot fun o => X o ^ 2) ^ 2) (hU : ∀ i, (lot fun o => U i o ^ 4) ≤ J * (lot fun o => U i o ^ 2) ^ 2) :
    (lot fun o => X o ^ 2) / (y + J * ∑ i, lot fun o => U i o ^ 2) ≤ lot fun o => X o ^ 2 / (y + ∑ i, U i o ^ 2) := by
  set p := lot fun o => X o ^ 2 with hp
  have p0 : 0 ≤ p := lot_nonneg fun _ => sq_nonneg _
  set v := ∑ i, lot fun o => U i o ^ 2 with hv
  have v0 : 0 ≤ v := sum_nonneg fun _ _ => lot_nonneg fun _ => sq_nonneg _
  have cross : (lot fun o => X o ^ 2 * ∑ i, U i o ^ 2) ≤ J * p * v := by
    have e : (lot fun o => X o ^ 2 * ∑ i, U i o ^ 2) = ∑ i, lot fun o => X o ^ 2 * U i o ^ 2 := by rw [← lot_sum]; simp only [mul_sum]
    rw [e, hv, mul_sum]
    refine sum_le_sum fun i _ => ?_
    have u0 : 0 ≤ lot fun o => U i o ^ 2 := lot_nonneg fun _ => sq_nonneg _
    refine le_of_sq_le_sq (lot_cauchy.trans ?_) (by positivity)
    have e4 : ∀ x : ℝ, (x ^ 2) ^ 2 = x ^ 4 := fun x => by ring
    simp only [e4]
    refine (mul_le_mul hX (hU i) (lot_nonneg fun _ => by positivity) (by positivity)).trans (le_of_eq (by ring))
  set B := y + J * v with hB
  have B0 : 0 < B := by positivity
  have pt : ∀ o, 2 * B⁻¹ * X o ^ 2 + (-(B⁻¹ ^ 2)) * (y * X o ^ 2 + X o ^ 2 * ∑ i, U i o ^ 2) ≤ X o ^ 2 / (y + ∑ i, U i o ^ 2) := fun o => by
    set S := y + ∑ i, U i o ^ 2 with hS
    have S0 : 0 < S := by have : 0 ≤ ∑ i, U i o ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
                          positivity
    rw [le_div_iff₀ S0]
    have : X o ^ 2 - (2 * B⁻¹ * X o ^ 2 + -B⁻¹ ^ 2 * (y * X o ^ 2 + X o ^ 2 * ∑ i, U i o ^ 2)) * S = X o ^ 2 * (1 - B⁻¹ * S) ^ 2 := by rw [hS]; ring
    nlinarith [mul_nonneg (sq_nonneg (X o)) (sq_nonneg (1 - B⁻¹ * S))]
  refine le_trans ?_ (lot_le pt)
  rw [lot_add, lot_mul, lot_mul, lot_add, lot_mul, ← hp]
  have h1 := mul_le_mul_of_nonneg_left cross (sq_nonneg B⁻¹)
  have e : p / B = 2 * B⁻¹ * p - B⁻¹ ^ 2 * (y * p + J * p * v) := by rw [hB]; field_simp; ring
  rw [e]; linarith
end Fourth

section Upper
variable {k O L : Type*} [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L]

/-- Kicks with no rare great ones: the fourth power is held by the square of the second, `J` times. 3 for signs and for a normal chance; at most `4 · (how many kicks)` always (`mild_any`). -/
def Mild (D : Body k O) (J : ℝ) : Prop := 3 ≤ J ∧ ∀ (a : ℝ) (x : k → ℝ), (lot fun o => (a + x ⬝ᵥ D.κ o) ^ 4) ≤ J * (a ^ 2 + x ⬝ᵥ D.W *ᵥ x) ^ 2

lemma lin_mean (D : Body k O) (x : k → ℝ) : (lot fun o => x ⬝ᵥ D.κ o) = 0 := by rw [lot, ← mul_sum, ← dotProduct_sum, D.even]; simp

/-- Always: 4 times the number of kicks. -/
theorem mild_any (D : Body k O) : Mild D (4 * Fintype.card O) := by
  have n1 : (1 : ℝ) ≤ Fintype.card O := by exact_mod_cast Fintype.card_pos
  refine ⟨by linarith, fun a x => ?_⟩
  set n := (Fintype.card O : ℝ) with hn
  set q := x ⬝ᵥ D.W *ᵥ x with hq
  have eq : q = lot fun o => (x ⬝ᵥ D.κ o) ^ 2 := D.W_form x
  have q0 : 0 ≤ q := eq ▸ lot_nonneg fun _ => sq_nonneg _
  have h4 : (lot fun o => (x ⬝ᵥ D.κ o) ^ 4) ≤ n * q ^ 2 := by
    have h1 : ∀ o, (x ⬝ᵥ D.κ o) ^ 2 ≤ n * q := fun o => by
      rw [eq, lot, mul_sum]
      refine le_trans (le_of_eq ?_) (single_le_sum (f := fun o => n * (1 / (Fintype.card O : ℝ) * (x ⬝ᵥ D.κ o) ^ 2)) (fun _ _ => by positivity) (mem_univ o))
      rw [← hn]; field_simp
    have h2 : (lot fun o => (x ⬝ᵥ D.κ o) ^ 4) ≤ lot fun o => (n * q) * (x ⬝ᵥ D.κ o) ^ 2 := lot_le fun o => by
      have := mul_le_mul_of_nonneg_right (h1 o) (sq_nonneg (x ⬝ᵥ D.κ o)); nlinarith
    rw [lot_mul, ← eq] at h2; linarith
  have pt : ∀ o, (a + x ⬝ᵥ D.κ o) ^ 4 ≤ (a ^ 4 + (8 * a ^ 2) * (x ⬝ᵥ D.κ o) ^ 2) + (4 * a ^ 3) * (x ⬝ᵥ D.κ o) + 3 * (x ⬝ᵥ D.κ o) ^ 4 := fun o => by
    set t := x ⬝ᵥ D.κ o
    nlinarith [mul_nonneg (sq_nonneg t) (sq_nonneg (a - t))]
  refine (lot_le pt).trans ?_
  rw [lot_add, lot_add, lot_add, lot_const, lot_mul, lot_mul, lot_mul, lin_mean, ← eq]
  nlinarith [mul_nonneg (sq_nonneg a) q0, mul_nonneg (sub_nonneg.2 n1) (mul_nonneg (sq_nonneg a) q0), mul_nonneg (sub_nonneg.2 n1) (sq_nonneg (a ^ 2)), mul_nonneg (sub_nonneg.2 n1) (sq_nonneg q), sq_nonneg (a ^ 2)]

variable {D : Body k O} {J : ℝ}

/-- The lots and the kicks as one lot. -/
lemma lot_pair {A B : Type*} [Fintype A] [Fintype B] (f : A → B → ℝ) : (lot fun a => lot fun b => f a b) = lot fun p : A × B => f p.1 p.2 := by
  simp only [lot, Fintype.sum_prod_type, mul_sum, Fintype.card_prod]
  refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
  push_cast; rw [← mul_assoc]; congr 1; simp only [one_div, mul_inv]

lemma toss_lot (f : (k → Bool) → O → ℝ) : (toss fun ε => lot fun o => f ε o) = lot fun p : (k → Bool) × O => f p.1 p.2 := by rw [← lot_is_toss, lot_pair]

/-- The mean square of where the coins come down, along `x`. -/
noncomputable def far2 (D : Body k O) (h : St k) (x : k → ℝ) : ℝ := (x ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) + x ⬝ᵥ D.W *ᵥ x

lemma W_nn (x : k → ℝ) : 0 ≤ x ⬝ᵥ D.W *ᵥ x := by rw [W_form]; exact lot_nonneg fun _ => sq_nonneg _

lemma far2_nn (h x) : 0 ≤ far2 D h x := add_nonneg (add_nonneg (sq_nonneg _) (form_nonneg (spr_pos h) _)) (W_nn x)

lemma far2_eq (h : St k) (t : ℕ) (x : k → ℝ) : (lot fun p : (k → Bool) × O => ((D.coin t h p.1 + D.κ p.2) ⬝ᵥ x) ^ 2) = far2 D h x := by
  rw [← toss_lot (fun ε o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2), Body.told]; rfl

lemma far4 (hJ : Mild D J) (h : St k) (t : ℕ) (x : k → ℝ) : (lot fun p : (k → Bool) × O => ((D.coin t h p.1 + D.κ p.2) ⬝ᵥ x) ^ 4) ≤ J * far2 D h x ^ 2 := by
  set y : k → ℝ := (D.E *ᵥ x) ᵥ* h.2.1 with hy
  set s := ∑ j, y j ^ 2 with hs
  have es : s = (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) := by
    rw [hs, spr, ← mulVec_mulVec, dotProduct_mulVec, mulVec_transpose]; exact sum_congr rfl fun j _ => sq _
  have s0 : 0 ≤ s := sum_nonneg fun _ _ => sq_nonneg _
  have e : ∀ ε o, (D.coin t h ε + D.κ o) ⬝ᵥ x = (x ⬝ᵥ D.E *ᵥ h.1 + x ⬝ᵥ D.κ o) + ∑ j, y j * sgn (ε j) := fun ε o => by
    have h1 : ∑ j, y j * sgn (ε j) = (D.E *ᵥ x) ⬝ᵥ h.2.1 *ᵥ fun j => sgn (ε j) := by rw [dotProduct_mulVec]; rfl
    rw [h1, dotProduct_comm, dotProduct_add, coin, mulVec_add, dotProduct_add, dotProduct_mulVec x D.E (h.2.1 *ᵥ _), ← mulVec_transpose, E_symm]; ring
  rw [← lot_pair (fun ε o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 4)]
  have sw : (lot fun ε : k → Bool => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 4) = lot fun o => toss fun ε => ((x ⬝ᵥ D.E *ᵥ h.1 + x ⬝ᵥ D.κ o) + ∑ j, y j * sgn (ε j)) ^ 4 := by
    simp only [e, ← lot_is_toss]
    simp only [lot, mul_sum]; rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [sw]
  set a := x ⬝ᵥ D.E *ᵥ h.1 with ha
  set q := x ⬝ᵥ D.W *ᵥ x with hq
  have q0 : 0 ≤ q := W_nn x
  have one : ∀ o, (toss fun ε => ((a + x ⬝ᵥ D.κ o) + ∑ j, y j * sgn (ε j)) ^ 4) ≤ (a + x ⬝ᵥ D.κ o) ^ 4 + ((6 * s) * (a + x ⬝ᵥ D.κ o) ^ 2 + 3 * s ^ 2) := fun o => by
    -- the fixed part counts once, not 3 times
    set b := a + x ⬝ᵥ D.κ o
    have o1 : toss (fun ε => ∑ j, y j * sgn (ε j)) = 0 := by have := toss_line 0 y; simpa using this
    have o3 : toss (fun ε => (∑ j, y j * sgn (ε j)) ^ 3) = 0 := by
      have h1 : ∀ f : (k → Bool) → ℝ, toss f = toss fun ε => f fun j => !ε j := fun f => by
        simp only [toss]
        exact sum_nbij' (fun ε j => !ε j) (fun ε j => !ε j) (fun _ _ => mem_univ _) (fun _ _ => mem_univ _) (fun _ _ => by simp) (fun _ _ => by simp) (fun _ _ => by simp)
      have h2 := h1 fun ε => (∑ j, y j * sgn (ε j)) ^ 3
      have h3 : ∀ ε : k → Bool, (∑ j, y j * sgn (!ε j)) ^ 3 = (-1) * (∑ j, y j * sgn (ε j)) ^ 3 := fun ε => by
        simp only [sgn_not, mul_neg, sum_neg_distrib]; ring
      simp only [h3] at h2; rw [toss_mul] at h2; linarith
    have o2 : toss (fun ε => (∑ j, y j * sgn (ε j)) ^ 2) = s := by have := toss_sq 0 y; simpa using this
    have o4 : toss (fun ε => (∑ j, y j * sgn (ε j)) ^ 4) ≤ 3 * s ^ 2 := by have := toss_four y 0 univ; simpa using this
    have e4 : ∀ ε : k → Bool, (b + ∑ j, y j * sgn (ε j)) ^ 4 = (((b ^ 4 + (4 * b ^ 3) * ∑ j, y j * sgn (ε j)) + (6 * b ^ 2) * (∑ j, y j * sgn (ε j)) ^ 2) + (4 * b) * (∑ j, y j * sgn (ε j)) ^ 3) + (∑ j, y j * sgn (ε j)) ^ 4 := fun ε => by ring
    simp only [e4]
    rw [toss_add, toss_add, toss_add, toss_add, toss_const, toss_mul, toss_mul, toss_mul, o1, o2, o3]
    linarith
  refine (lot_le one).trans ?_
  have m2 : (lot fun o => (a + x ⬝ᵥ D.κ o) ^ 2) = a ^ 2 + q := by
    have e2 : ∀ o, (a + x ⬝ᵥ D.κ o) ^ 2 = (a ^ 2 + (2 * a) * (x ⬝ᵥ D.κ o)) + (x ⬝ᵥ D.κ o) ^ 2 := fun o => by ring
    simp only [e2]; rw [lot_add, lot_add, lot_const, lot_mul, lin_mean, ← W_form]; ring
  rw [lot_add, lot_add, lot_mul, lot_const, m2]
  have h1 := hJ.2 a x
  have h2 := hJ.1
  have e5 : far2 D h x = (a ^ 2 + q) + s := by rw [far2, es]; ring
  rw [e5]
  have p0 : 0 ≤ a ^ 2 + q := by positivity
  nlinarith [mul_nonneg p0 s0, mul_nonneg (sub_nonneg.2 h2) (mul_nonneg p0 s0), mul_nonneg (sub_nonneg.2 h2) (sq_nonneg s)]

/-! ### One act of the coins, the chance in the pay counted as it is now -/

/-- How far the best place lies out in the world `w`, and the kicks: `w · E w + tr (Q W)`, a pay. -/
noncomputable def size (D : Body k O) (w : k → ℝ) : ℝ := w ⬝ᵥ D.E *ᵥ w + (D.Q * D.W).trace

/-- Its mean under the belief. -/
noncomputable def sizes (D : Body k O) (h : St k) : ℝ := h.1 ⬝ᵥ D.E *ᵥ h.1 + (D.E * spr h).trace + (D.Q * D.W).trace

/-- The doubt in the pay itself, in the mean over the coins and the kicks. -/
noncomputable def dim (D : Body k O) (h : St k) : ℝ := ∑ j, far2 D h (h.2.1ᵀ j)

variable {H : Matrix k k ℝ}

lemma QW_eq (h1 : D.Q = Hᵀ * H) : (D.Q * D.W).trace = ∑ i, H i ⬝ᵥ D.W *ᵥ H i := by rw [h1, tr_form]

lemma QW_nn : 0 ≤ (D.Q * D.W).trace := by
  obtain ⟨H, h1, _⟩ := D.roots
  rw [QW_eq h1]; exact sum_nonneg fun i _ => W_nn _

lemma row_E (H : Matrix k k ℝ) (i : k) : D.E *ᵥ H i = (H * D.E) i := by
  conv_lhs => rw [← D.E_symm]
  rw [mulVec_transpose]; rfl

lemma E_sq (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (x : k → ℝ) : x ⬝ᵥ D.E *ᵥ x = ∑ i, ((H * D.E) i ⬝ᵥ x) ^ 2 := by
  conv_lhs => rw [h2]
  exact root_form _ _

lemma sizes_eq (h1 : D.Q = Hᵀ * H) (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (h : St k) : sizes D h = ∑ i, far2 D h (H i) := by
  have e : (D.E * spr h).trace = ∑ i, (H * D.E) i ⬝ᵥ spr h *ᵥ (H * D.E) i := by rw [← tr_form, ← h2]
  simp only [far2, sum_add_distrib]
  rw [sizes, QW_eq h1, e, E_sq h2]
  congr 2
  · refine sum_congr rfl fun i _ => ?_
    rw [← D.row_mul]; rfl
  · exact sum_congr rfl fun i _ => by rw [row_E]

lemma sizes_nn (h : St k) : 0 ≤ sizes D h := by
  obtain ⟨H, h1, h2⟩ := D.roots
  rw [sizes_eq h1 h2]; exact sum_nonneg fun i _ => far2_nn _ _

lemma size_nn (w : k → ℝ) : 0 ≤ size D w := add_nonneg (form_nonneg D.E_pos _) QW_nn

lemma size_mean (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (size D w) = ENNReal.ofReal (sizes D h) := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have e : ∀ w, size D w = (D.Q * D.W).trace + 1 * ∑ i, ((H * D.E) i ⬝ᵥ w - 0) ^ 2 := fun w => by rw [size, E_sq h2]; simp only [sub_zero]; ring
  simp only [e]
  refine (mean_sq h (fun i => (H * D.E) i) (fun _ => 0) zero_le_one QW_nn).trans ?_
  have e3 : (D.E * spr h).trace = ∑ i, (H * D.E) i ⬝ᵥ spr h *ᵥ (H * D.E) i := by rw [← tr_form, ← h2]
  rw [sizes, e3, E_sq h2, sum_add_distrib]; simp only [sub_zero]; congr 1; ring

lemma seen_as (h : St k) (z : k → ℝ) : z ⬝ᵥ spr h *ᵥ z = ∑ j, (z ⬝ᵥ h.2.1ᵀ j) ^ 2 := by
  have e : spr h = (h.2.1ᵀ)ᵀ * h.2.1ᵀ := by rw [transpose_transpose]; rfl
  rw [e, root_form]; exact sum_congr rfl fun j _ => by rw [dotProduct_comm]

lemma dim_nn (h : St k) : 0 ≤ dim D h := sum_nonneg fun _ _ => far2_nn _ _

/-- What an act tells along `x`, the chance in the pay raised only by `J` times the doubt there is. -/
lemma tells_row (hJ : Mild D J) (h : St k) (t : ℕ) (x : k → ℝ) :
    far2 D h x / (D.Y ^ 2 + J * dim D h) ≤ toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) := by
  rw [toss_lot (fun ε o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))]
  have h1 := lot_seen (Ω := (k → Bool) × O) (X := fun p => (D.coin t h p.1 + D.κ p.2) ⬝ᵥ x) (U := fun j p => (D.coin t h p.1 + D.κ p.2) ⬝ᵥ h.2.1ᵀ j) (y := D.Y ^ 2) (J := J) D.v_pos (by linarith [hJ.1])
    (by rw [far2_eq]; exact far4 hJ h t x) (fun j => by rw [far2_eq]; exact far4 hJ h t _)
  simp only [far2_eq] at h1
  simp only [seen_as]
  exact h1

/-- What is unknown and matters is no more than the root of the doubt in the pay. -/
lemma dim_low [Nonempty k] (h : St k) : (D.E * spr h).trace ^ 2 ≤ Fintype.card k * dim D h := by
  have e : (D.E * spr h).trace = ∑ j, h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.2.1ᵀ j := by
    have e1 : spr h = (h.2.1ᵀ)ᵀ * h.2.1ᵀ := by rw [transpose_transpose]; rfl
    rw [trace_mul_comm, e1, tr_form]
  rw [e]
  have cs := sum_mul_sq_le_sq_mul_sq univ (fun _ : k => (1 : ℝ)) (fun j => h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.2.1ᵀ j)
  simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at cs
  refine cs.trans ?_
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => ?_) (Nat.cast_nonneg _)
  have h1 : (h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.2.1ᵀ j) ^ 2 ≤ (D.E *ᵥ h.2.1ᵀ j) ⬝ᵥ spr h *ᵥ (D.E *ᵥ h.2.1ᵀ j) := by
    rw [seen_as, dotProduct_comm]
    exact single_le_sum (f := fun l => ((D.E *ᵥ h.2.1ᵀ j) ⬝ᵥ h.2.1ᵀ l) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
  have h2 := sq_nonneg (h.2.1ᵀ j ⬝ᵥ D.E *ᵥ h.1)
  have h3 := W_nn (D := D) (h.2.1ᵀ j)
  rw [far2]; linarith

/-- Doubt in the pay is told of, and what is told of is what matters. -/
lemma dim_told (h1 : D.Q = Hᵀ * H) (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (h : St k) : dim D h ^ 2 ≤ sizes D h * ∑ i, far2 D h (spr h *ᵥ (H * D.E) i) := by
  set U := ∑ i, far2 D h (spr h *ᵥ (H * D.E) i) with hU
  have key : ∀ τ : ℝ, 0 ≤ sizes D h * (τ * τ) + (-(2 * dim D h)) * τ + U := fun τ => by
    have pt : ∀ p : (k → Bool) × O, (2 * τ) * ∑ j, ((D.coin 0 h p.1 + D.κ p.2) ⬝ᵥ h.2.1ᵀ j) ^ 2 ≤ τ ^ 2 * (∑ i, ((D.coin 0 h p.1 + D.κ p.2) ⬝ᵥ H i) ^ 2) + ∑ i, ((D.coin 0 h p.1 + D.κ p.2) ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 := fun p => by
      set z := D.coin 0 h p.1 + D.κ p.2 with hz
      have h3 := upto D.E_pos (τ • z) (spr h *ᵥ z)
      have e1 : D.E⁻¹ = D.Q := by rw [Body.E, nonsing_inv_nonsing_inv _ D.hQ.det_pos.ne'.isUnit]
      rw [e1, h1, root_form, E_sq h2, smul_dotProduct, smul_eq_mul, seen_as] at h3
      have e2 : ∑ i, (H i ⬝ᵥ τ • z) ^ 2 = τ ^ 2 * ∑ i, (z ⬝ᵥ H i) ^ 2 := by
        rw [mul_sum]; exact sum_congr rfl fun i _ => by rw [dotProduct_smul, smul_eq_mul, dotProduct_comm (H i)]; ring
      have e3 : ∑ i, ((H * D.E) i ⬝ᵥ spr h *ᵥ z) ^ 2 = ∑ i, (z ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 := sum_congr rfl fun i _ => by rw [symm_form (spr_pos h)]
      rw [e2, e3] at h3; linarith
    have h4 := lot_le pt
    rw [lot_mul, lot_add, lot_mul, lot_sum, lot_sum, lot_sum] at h4
    simp only [far2_eq] at h4
    rw [← sizes_eq h1 h2, ← hU] at h4
    change 2 * τ * dim D h ≤ _ at h4; linarith
  have h5 := discrim_le_zero key
  rw [discrim] at h5; nlinarith

/-- **Where the doubt in the pay is great**, what matters is told of fast. -/
lemma act_rough [Nonempty k] (hJ : Mild D J) (h1 : D.Q = Hᵀ * H) (h2 : D.E = (H * D.E)ᵀ * (H * D.E)) (h : St k) (t : ℕ) {T θ : ℝ} (hT : 0 < T) (hθ : 0 < θ) (big : θ * D.Y ^ 2 ≤ J * dim D h) :
    3 / 2 * (D.E * spr h).trace - T / 2 * ∑ i, (toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))
      ≤ 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h / T := by
  have hv := D.v_pos
  have J0 : 0 < J := by linarith [hJ.1]
  have d0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set d := (Fintype.card k : ℝ) with hd
  set c := (D.E * spr h).trace with hc
  set V := dim D h with hV
  set Γ := sizes D h with hΓ
  set U := ∑ i, far2 D h (spr h *ᵥ (H * D.E) i) with hU
  have V0 : 0 < V := by
    have : 0 < J * V := lt_of_lt_of_le (by positivity) big
    exact (mul_pos_iff_of_pos_left J0).1 this
  have a1 : c ^ 2 ≤ d * V := dim_low h
  have a2 : V ^ 2 ≤ Γ * U := dim_told h1 h2 h
  have U0 : 0 ≤ U := sum_nonneg fun _ _ => far2_nn _ _
  have Γ0 : 0 < Γ := by
    rcases (sizes_nn (D := D) h).eq_or_lt with h0 | h0
    · rw [← hΓ] at h0; rw [← h0, zero_mul] at a2; exact absurd a2 (not_le.2 (by positivity))
    · exact h0
  have a3 : U / (D.Y ^ 2 + J * V) ≤ ∑ i, (toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (H * D.E) i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := by
    rw [hU, sum_div]; exact sum_le_sum fun i _ => tells_row hJ h t _
  set a := θ / (d * Γ * J * (1 + θ)) with ha
  have a0 : 0 < a := by positivity
  have a4 : a * c ^ 2 ≤ U / (D.Y ^ 2 + J * V) := by
    rw [le_div_iff₀ (by positivity)]
    have b1 : a * c ^ 2 ≤ a * (d * V) := mul_le_mul_of_nonneg_left a1 a0.le
    have b2 : D.Y ^ 2 + J * V ≤ J * V * ((1 + θ) / θ) := by
      have : J * V * ((1 + θ) / θ) = J * V / θ + J * V := by field_simp
      rw [this]; have : D.Y ^ 2 ≤ J * V / θ := by rw [le_div_iff₀ hθ]; linarith
      linarith
    calc a * c ^ 2 * (D.Y ^ 2 + J * V) ≤ a * (d * V) * (J * V * ((1 + θ) / θ)) := mul_le_mul b1 b2 (by positivity) (by positivity)
      _ = V ^ 2 / Γ := by rw [ha]; field_simp
      _ ≤ U := by rw [div_le_iff₀ Γ0]; linarith
  have a5 : 3 / 2 * c - T / 2 * (a * c ^ 2) ≤ 9 / 8 / (a * T) := by
    rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (a * T * c - 3 / 2)]
  have a6 : 9 / 8 / (a * T) = 9 / 8 * (1 + 1 / θ) * d * J * Γ / T := by rw [ha]; field_simp; ring
  have a7 := mul_le_mul_of_nonneg_left (a4.trans a3) (by positivity : 0 ≤ T / 2)
  rw [← a6]; linarith

/-- **Where it is small**, one row: only `1 + θ` on the chance. -/
lemma row_small (hJ : Mild D J) (h : St k) (t : ℕ) {T θ : ℝ} (hT : 0 < T) (hθ : 0 < θ) (small : J * dim D h ≤ θ * D.Y ^ 2) (e : k → ℝ) :
    3 / 2 * (e ⬝ᵥ spr h *ᵥ e) - T / 2 * toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ e) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))
      ≤ 2 * (e ⬝ᵥ spr h *ᵥ e) - (4 * ((1 + θ) * D.Y ^ 2))⁻¹ * (T * far2 D h (spr h *ᵥ e) + √(8 * T) * D.Y * ((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ (spr h *ᵥ e))) := by
  have hv := D.v_pos
  have hY := D.hY
  have J0 : 0 < J := by linarith [hJ.1]
  set x := spr h *ᵥ e with hx
  set N := far2 D h x with hN
  set R := (1 + θ) * D.Y ^ 2 with hR
  have R0 : 0 < R := by positivity
  have N0 : 0 ≤ N := far2_nn _ _
  have V0 := dim_nn (D := D) h
  have h1 : R⁻¹ * N ≤ toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := by
    refine le_trans ?_ (tells_row hJ h t x)
    rw [inv_mul_eq_div]
    exact div_le_div_of_nonneg_left N0 (by positivity) (by rw [hR]; linarith)
  set q := x ⬝ᵥ D.E *ᵥ x with hq
  have q0 : 0 ≤ q := form_nonneg D.E_pos x
  set A := (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) with hA
  have hAN : A ≤ N := by
    have := W_nn (D := D) x
    have := sq_nonneg (x ⬝ᵥ D.E *ᵥ h.1); rw [hN, far2]; linarith
  set μ := √(2 * R / T) with hμ
  have μ2 : μ ^ 2 = 2 * R / T := Real.sq_sqrt (by positivity)
  have h2 : 2 * μ * q - μ ^ 2 * (e ⬝ᵥ x) ≤ A := by
    have h3 := form_nonneg (spr_pos h) (D.E *ᵥ x - μ • e)
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, ← hA, ← hx, symm_form (spr_pos h) (D.E *ᵥ x) e, ← hx, dotProduct_comm (D.E *ᵥ x) x, ← hq] at h3
    simp only [smul_eq_mul] at h3
    linarith
  have h3 : √(8 * T) * D.Y ≤ 2 * T * μ := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (by positivity), mul_pow, μ2]
    have : (2 * T) ^ 2 * (2 * R / T) = 8 * T * R := by field_simp; ring
    rw [this]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [hR]; nlinarith
  have h4 : √(8 * T) * D.Y * q ≤ 2 * T * μ * q := mul_le_mul_of_nonneg_right h3 q0
  have h5 : T * (μ ^ 2 * (e ⬝ᵥ x)) = 2 * R * (e ⬝ᵥ x) := by rw [μ2]; field_simp
  have h6 : T * N + √(8 * T) * D.Y * q ≤ 2 * T * N + 2 * R * (e ⬝ᵥ x) := by nlinarith [mul_le_mul_of_nonneg_left h2 hT.le, mul_le_mul_of_nonneg_left hAN hT.le]
  have h7 : (4 * R)⁻¹ * (T * N + √(8 * T) * D.Y * q) ≤ T / 2 * (R⁻¹ * N) + 1 / 2 * (e ⬝ᵥ x) := by
    calc _ ≤ (4 * R)⁻¹ * (2 * T * N + 2 * R * (e ⬝ᵥ x)) := mul_le_mul_of_nonneg_left h6 (by positivity)
      _ = _ := by field_simp; ring
  have h8 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ T / 2)
  linarith

/-- One row against the worlds, the factor being a number. -/
lemma row_worlds (h : St k) {T R : ℝ} (hT : 0 < T) (hR : 0 < R) (e : k → ℝ) :
    ENNReal.ofReal (2 * (e ⬝ᵥ spr h *ᵥ e) - R⁻¹ * (T * far2 D h (spr h *ᵥ e) + √(8 * T) * D.Y * ((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ (spr h *ᵥ e))))
      ≤ ∫⁻ w, bel h w * ENNReal.ofReal (R * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) := by
  have hY := D.hY
  set x := spr h *ᵥ e with hx
  have ex : 0 ≤ e ⬝ᵥ x := form_nonneg (spr_pos h) e
  have W0 := W_nn (D := D) x
  have q0 : 0 ≤ x ⬝ᵥ D.E *ᵥ x := form_nonneg D.E_pos x
  have flip : ∀ w : k → ℝ, x ⬝ᵥ D.E *ᵥ w = (D.E *ᵥ x) ⬝ᵥ w := fun w => by rw [dotProduct_mulVec, ← mulVec_transpose, E_symm]
  have m1 : ∫⁻ w, bel h w * ENNReal.ofReal (R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x)) = ENNReal.ofReal (R⁻¹ * (T * far2 D h x + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x))) := by
    have e1 : ∀ w, R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x) = R⁻¹ * (T * (x ⬝ᵥ D.W *ᵥ x) + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x)) + R⁻¹ * T * ∑ _i : Unit, ((D.E *ᵥ x) ⬝ᵥ w - 0) ^ 2 := fun w => by
      rw [seen_form, flip w]; simp only [univ_unique, sum_singleton, sub_zero]; ring
    simp only [e1]
    refine (mean_sq h (fun _ : Unit => D.E *ᵥ x) (fun _ => 0) (by positivity) (by positivity)).trans ?_
    congr 1; rw [far2, flip h.1]; simp only [univ_unique, sum_singleton, sub_zero]; ring
  have pt : ∀ w, ENNReal.ofReal (2 * (e ⬝ᵥ x)) * bel h w ≤ bel h w * ENNReal.ofReal (R * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) + bel h w * ENNReal.ofReal (R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x)) := fun w => by
    have h1 := upto_mul (D.seen_pos hT w) e x (inv_pos.2 hR)
    rw [inv_inv] at h1
    rw [← mul_add, mul_comm, ← ENNReal.ofReal_add (mul_nonneg hR.le (form_nonneg (D.seen_pos hT w).inv e)) (mul_nonneg (by positivity) (form_nonneg (D.seen_pos hT w) x))]
    exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (by linarith)) _
  have ms : Measurable fun w => bel h w * ENNReal.ofReal (R⁻¹ * (x ⬝ᵥ D.seen T w *ᵥ x)) := by
    have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
    simp only [seen_form]
    exact (bel_meas h).mul (((((((meas_dot measurable_const h1).pow_const 2).add_const _).const_mul _).add_const _).const_mul _).ennreal_ofReal)
  have key := lintegral_mono (μ := volume) pt
  rw [lintegral_const_mul _ (bel_meas h), bel_one, mul_one, lintegral_add_right _ ms, m1] at key
  have N0 := far2_nn (D := D) h x
  exact ofReal_sub_le (by positivity) key

/-- **What act `T` may lose in the world `w`**, the doubt in the pay counted as it falls: the chance `Y²` raised by `1 + θ`, and a log's share of a pay as large as the places are. -/
noncomputable def owes (D : Body k O) (θ J T : ℝ) (w : k → ℝ) : ℝ := 4 * ((1 + θ) * D.Y ^ 2) * (D.E * (D.seen T w)⁻¹).trace + 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * size D w / T

lemma size_meas : Measurable (size D) := (meas_dot measurable_id (meas_mulVec measurable_const measurable_id)).add_const _

lemma tell_meas (T : ℝ) : Measurable fun w => (D.E * (D.seen T w)⁻¹).trace := by
  obtain ⟨G, hG⟩ := D.rows
  simp only [hG]
  exact Finset.measurable_sum _ fun i _ => meas_dot measurable_const (meas_mulVec (meas_inv (seen_meas T)) measurable_const)

lemma owes_meas (θ J T : ℝ) : Measurable fun w => ENNReal.ofReal (owes D θ J T w) :=
  (((tell_meas T).const_mul _).add ((size_meas.const_mul _).div_const _)).ennreal_ofReal

/-- **One act of the coins**, against what was unknown and what the worlds may lose. -/
lemma act2 [Nonempty k] (hJ : Mild D J) {θ : ℝ} (hθ : 0 < θ) (h : St k) (t : ℕ) :
    ENNReal.ofReal (toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2) ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ENNReal.ofReal (owes D θ J (t + 1) w) := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have hY := D.hY
  have J0 : 0 < J := by linarith [hJ.1]
  set G : k → k → ℝ := fun i => (H * D.E) i with hG'
  have hG : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, G i ⬝ᵥ C *ᵥ G i := fun C => by rw [← tr_form, ← h2]
  have hT : (0 : ℝ) < t + 1 := by positivity
  set F : k → ℝ := fun i => toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) with hF
  have e1 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) = (D.E * spr h).trace / 2 + (t + 1) / 2 * ((D.E * spr h).trace - ∑ i, F i) := by
    have h1 : ∀ ε, D.score (t + 1) h (D.coin t h ε) = D.short h.1 (D.coin t h ε) + (t + 1) / 2 * ((D.E * spr h).trace + (-1) * ∑ i, lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := fun ε => by
      rw [score, ← lot_sum]
      congr 2
      rw [show (lot fun o => (D.E * Belief.stepP (D.Y ^ 2) (D.coin t h ε + D.κ o) (spr h)).trace) = lot fun o => (D.E * spr h).trace + (-1) * ∑ i, ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) from by congr 1; funext o; rw [tr_step hG]; ring]
      rw [lot_add, lot_const, lot_mul]
    simp only [h1]
    rw [toss_add, coin_cost, toss_mul, toss_add, toss_const, toss_mul, toss_sum]; ring
  have c0 := tr_nn (D := D) h
  have s0 : ∀ w, 0 ≤ 4 * ((1 + θ) * D.Y ^ 2) * (D.E * (D.seen (t + 1) w)⁻¹).trace := fun w => by
    rw [hG]; exact mul_nonneg (by positivity) (sum_nonneg fun i _ => form_nonneg (D.seen_pos hT w).inv _)
  have e0 : ∀ w, 0 ≤ 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * size D w / (t + 1) := fun w => by have := size_nn (D := D) w; positivity
  rcases le_total (J * dim D h) (θ * D.Y ^ 2) with hs | hs
  · have e2 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2 = t / 2 * (D.E * spr h).trace + ∑ i, (3 / 2 * (G i ⬝ᵥ spr h *ᵥ G i) - (t + 1) / 2 * F i) := by
      have h2 := hG (spr h)
      rw [e1, sum_sub_distrib, ← mul_sum, ← mul_sum, ← h2]; ring
    rw [e2]
    refine ENNReal.ofReal_add_le.trans (add_le_add le_rfl ?_)
    calc _ ≤ ∑ i, ENNReal.ofReal (3 / 2 * (G i ⬝ᵥ spr h *ᵥ G i) - (t + 1) / 2 * F i) := ofReal_sum_le _ _
      _ ≤ ∑ i, ∫⁻ w, bel h w * ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2) * (G i ⬝ᵥ (D.seen (t + 1) w)⁻¹ *ᵥ G i)) := sum_le_sum fun i _ => (ENNReal.ofReal_le_ofReal (row_small hJ h t hT hθ hs (G i))).trans (row_worlds h hT (by positivity) (G i))
      _ = ∫⁻ w, bel h w * ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2) * (D.E * (D.seen (t + 1) w)⁻¹).trace) := by
        have m : ∀ i, Measurable fun w => bel h w * ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2) * (G i ⬝ᵥ (D.seen (t + 1) w)⁻¹ *ᵥ G i)) := fun i => (bel_meas h).mul ((meas_dot measurable_const (meas_mulVec (meas_inv (seen_meas _)) measurable_const)).const_mul _).ennreal_ofReal
        rw [← lintegral_finsetSum _ fun i _ => m i]
        refine lintegral_congr fun w => ?_
        rw [hG, mul_sum, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (by positivity) (form_nonneg (D.seen_pos hT w).inv _), mul_sum]
      _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (le_add_of_nonneg_right (e0 w))) _
  · have e2 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2 = t / 2 * (D.E * spr h).trace + (3 / 2 * (D.E * spr h).trace - (t + 1) / 2 * ∑ i, F i) := by rw [e1]; ring
    rw [e2]
    refine ENNReal.ofReal_add_le.trans (add_le_add le_rfl ((ENNReal.ofReal_le_ofReal (act_rough hJ h1 h2 h t hT hθ hs)).trans ?_))
    set K := 9 / 8 * (1 + 1 / θ) * Fintype.card k * J / (t + 1) with hK
    have K0 : 0 ≤ K := by positivity
    have e3 : 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h / (t + 1) = K * sizes D h := by rw [hK]; ring
    rw [e3, ENNReal.ofReal_mul K0, ← size_mean, ← lintegral_const_mul _ (show Measurable fun w => bel h w * ENNReal.ofReal (size D w) from (bel_meas h).mul size_meas.ennreal_ofReal)]
    refine lintegral_mono fun w => ?_
    rw [mul_left_comm, ← ENNReal.ofReal_mul K0]
    refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
    rw [owes, show K * size D w = 9 / 8 * (1 + 1 / θ) * Fintype.card k * J * size D w / (t + 1) by rw [hK]; ring]
    exact le_add_of_nonneg_left (s0 w)

variable {σ : ℕ → St k → L → k → ℝ}

/-- The potential of the file read, for any dues that are functions of the world. -/
theorem dues_any [Nonempty k] {R : ℕ → (k → ℝ) → ℝ≥0∞} (mR : ∀ t, Measurable (R t)) (one : ∀ (t : ℕ) h, ENNReal.ofReal (toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2) ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * R t w)
    (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (n) : ∀ t h, ∫⁻ w, bel h w * D.lost σ n t w h ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ∑ s ∈ range n, R (t + s) w := by
  induction n with
  | zero => intro t h; simp [lost]
  | succ n ih =>
    intro t h
    set S : (k → ℝ) → ℝ≥0∞ := fun w => ∑ s ∈ range n, R (t + 1 + s) w with hS
    have mS : Measurable S := Finset.measurable_sum _ fun s _ => mR _
    rw [lost_mean hσ]
    have step : ∀ l o, ∫⁻ y, ENNReal.ofReal (Belief.normal ((σ t h l + D.κ o) ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) (σ t h l + D.κ o)) y) * ∫⁻ w, bel (D.nx h (σ t h l + D.κ o) y) w * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y)
        ≤ ENNReal.ofReal ((t + 1) / 2 * (D.E * Belief.stepP (D.Y ^ 2) (σ t h l + D.κ o) (spr h)).trace) + ∫⁻ w, bel h w * S w := fun l o => by
      set z := σ t h l + D.κ o with hz
      have hs := Belief.spread_pos (φ := z) D.v_pos (spr_pos h)
      have mn : Measurable fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have one : ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) = 1 := by
        obtain ⟨h1, h2⟩ := Belief.normal_integral (z ⬝ᵥ h.1) hs
        rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normal_nonneg _ _ _), h2, ENNReal.ofReal_one]
      calc _ ≤ ∫⁻ y, (ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ENNReal.ofReal ((t + 1) / 2 * (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace) + ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * S w) := by
            refine lintegral_mono fun y => ?_
            rw [← mul_add]
            refine mul_le_mul_right ?_ _
            have h1 := ih (t + 1) (D.nx h z y)
            rw [nx_spr] at h1
            push_cast at h1 ⊢
            simpa [hS] using h1
        _ = _ := by rw [lintegral_add_left (mn.mul_const _), lintegral_mul_const _ mn, one, one_mul, stays mS]
    have e3 : ∀ w, bel h w * ∑ s ∈ range (n + 1), R (t + s) w = bel h w * R t w + bel h w * S w := fun w => by
      rw [sum_range_succ', add_comm, mul_add, hS, add_zero]
      congr 2; exact sum_congr rfl fun s _ => by rw [show t + (s + 1) = t + 1 + s by ring]
    simp only [e3]
    have md : Measurable fun w => bel h w * R t w := (bel_meas h).mul (mR t)
    rw [lintegral_add_left md, ← add_assoc]
    have t0 : ∀ z, 0 ≤ (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace := fun z => by rw [← D.nx_spr h z 0]; exact tr_nn _
    have sc : ∀ l, 0 ≤ D.score (t + 1) h (σ t h l) := fun l => add_nonneg (short_nn _ _) (mul_nonneg (by positivity) (lot_nonneg fun o => t0 _))
    calc _ ≤ mid fun l => ENNReal.ofReal (D.score (t + 1) h (σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * S w := by
          refine mid_mono fun l => ?_
          rw [short_mean]
          refine (add_le_add le_rfl (mid_mono (step l))).trans ?_
          rw [mid_add, mid_const, mid_lot fun o => mul_nonneg (by positivity) (t0 _), ← add_assoc, ← ENNReal.ofReal_add (add_nonneg (short_nn _ _) (by have := tr_nn (D := D) h; positivity)) (lot_nonneg fun o => mul_nonneg (by positivity) (t0 _)), lot_mul]
          refine le_of_eq ?_
          congr 2; rw [score]; ring
      _ = ENNReal.ofReal ((lot fun l => D.score (t + 1) h (σ t h l)) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * S w := by
          rw [mid_add, mid_const, mid_lot fun l => add_nonneg (sc l) (by have := tr_nn (D := D) h; positivity), lot_add, lot_const]
      _ ≤ _ := add_le_add ((ENNReal.ofReal_le_ofReal (add_le_add (hf t h) le_rfl)).trans (one t h)) le_rfl

/-- **The upper side with no `rough`**: `4 (1 + θ) Y²` in its place, for any `θ > 0`, and `9/8 (1 + 1/θ) d J` times a pay the size of the places for a log. Any mean in the prior. -/
theorem fair_tight [Nonempty k] (hJ : Mild D J) {θ : ℝ} (hθ : 0 < θ) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (h₀ : St k) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤ ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) := by
  have h1 := dues_any (R := fun t w => ENNReal.ofReal (owes D θ J (t + 1) w)) (fun t => owes_meas _ _ _) (fun t h => act2 hJ hθ h t) hσ hf N 0 h₀
  simpa using h1
end Upper

section Dark
variable {k O L R : Type*} [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L] [MeasurableSpace R] {D : Body k O}

lemma int_mul {X : Type*} [MeasurableSpace X] {μ : Measure X} (c : ℝ≥0∞) {f g : X → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) : ∫⁻ x, c * (f x * g x) ∂μ = c * ∫⁻ x, f x * g x ∂μ := lintegral_const_mul _ (hf.mul hg)
lemma int_add {X : Type*} [MeasurableSpace X] {μ : Measure X} {f g h : X → ℝ≥0∞} (hg : Measurable g) (hh : Measurable h) : ∫⁻ x, (f x + (g x + h x)) ∂μ = ∫⁻ x, f x ∂μ + (∫⁻ x, g x ∂μ + ∫⁻ x, h x ∂μ) := by
  rw [← lintegral_add_left hg]; exact lintegral_add_right _ (hg.add hh)

lemma int_add' {X : Type*} [MeasurableSpace X] {μ : Measure X} {f g h : X → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) : ∫⁻ x, (f x + g x + h x) ∂μ = ∫⁻ x, f x ∂μ + ∫⁻ x, g x ∂μ + ∫⁻ x, h x ∂μ := by
  rw [← lintegral_add_left hf]; exact lintegral_add_left (hf.add hg) _
/-- `P` picks out the directions the kicks tell nothing of, in the measure of `Q`; there are `m`. -/
structure Dark (D : Body k O) (P : Matrix k k ℝ) (m : ℝ) : Prop where
  symm : Pᵀ = P
  proj : P * D.E * P = P
  calm : ∀ o, P *ᵥ D.κ o = 0
  many : (D.E * P).trace = m

section Open
variable {P : Matrix k k ℝ} {m : ℝ}

lemma move {M : Matrix k k ℝ} (hM : Mᵀ = M) (x y : k → ℝ) : x ⬝ᵥ M *ᵥ y = (M *ᵥ x) ⬝ᵥ y := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hM]

lemma QE : D.Q * D.E = 1 := mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 D.hQ.isUnit)
lemma EQ : D.E * D.Q = 1 := nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).1 D.hQ.isUnit)
lemma Q_symm : D.Qᵀ = D.Q := by simpa [conjTranspose_eq_transpose_of_trivial] using D.hQ.isHermitian.eq

/-- `P` as a square in the measure of `E`. -/
lemma dark_sq (hP : P * D.E * P = P) (sP : Pᵀ = P) (x y : k → ℝ) : (P *ᵥ x) ⬝ᵥ D.E *ᵥ (P *ᵥ y) = x ⬝ᵥ P *ᵥ y := by
  rw [← move sP, mulVec_mulVec, mulVec_mulVec, hP]

lemma dark_nn (h : Dark D P m) (x : k → ℝ) : 0 ≤ x ⬝ᵥ P *ᵥ x := by rw [← dark_sq h.proj h.symm]; exact form_nonneg D.E_pos _

/-- They are some of all directions. -/
lemma dark_le (hP : P * D.E * P = P) (sP : Pᵀ = P) (x : k → ℝ) : x ⬝ᵥ P *ᵥ x ≤ x ⬝ᵥ D.Q *ᵥ x := by
  have h1 := form_nonneg D.E_pos (D.Q *ᵥ x - P *ᵥ x)
  have h2 : D.E *ᵥ (D.Q *ᵥ x) = x := by rw [mulVec_mulVec, EQ, one_mulVec]
  have h3 : (D.Q *ᵥ x) ⬝ᵥ D.E *ᵥ (P *ᵥ x) = x ⬝ᵥ P *ᵥ x := by rw [move D.E_symm, h2]
  rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, h3, dark_sq hP sP, h2, dotProduct_comm, dotProduct_comm (P *ᵥ x) x] at h1
  linarith

/-- The dark directions but the one the best place lies along. -/
noncomputable def rest (P : Matrix k k ℝ) (u : k → ℝ) : Matrix k k ℝ := P - (u ⬝ᵥ P *ᵥ u)⁻¹ • vecMulVec (P *ᵥ u) (P *ᵥ u)

lemma rest_symm (h : Pᵀ = P) (u : k → ℝ) : (rest P u)ᵀ = rest P u := by rw [rest, transpose_sub, transpose_smul, transpose_vecMulVec, h]

lemma rest_vec (P : Matrix k k ℝ) (u x : k → ℝ) : rest P u *ᵥ x = P *ᵥ x - ((u ⬝ᵥ P *ᵥ u)⁻¹ * ((P *ᵥ u) ⬝ᵥ x)) • (P *ᵥ u) := by
  rw [rest, sub_mulVec, smul_mulVec, vecMulVec_mulVec]; ext i; simp; ring

/-- Going to the best place tells nothing of the rest. -/
lemma rest_best (h : Dark D P m) (u : k → ℝ) : rest P u *ᵥ u = 0 := by
  rw [rest_vec, dotProduct_comm (P *ᵥ u) u]
  by_cases h0 : u ⬝ᵥ P *ᵥ u = 0
  · have : P *ᵥ u = 0 := by
      by_contra hne
      have h1 := D.E_pos.dotProduct_mulVec_pos hne
      rw [star_trivial, dark_sq h.proj h.symm, h0] at h1; exact lt_irrefl _ h1
    rw [this]; simp
  · rw [inv_mul_cancel₀ h0, one_smul, sub_self]

lemma rest_calm (h : Dark D P m) (u : k → ℝ) (o : O) : rest P u *ᵥ D.κ o = 0 := by
  rw [rest_vec, ← move h.symm, h.calm]; simp

lemma rest_proj (h : Dark D P m) (u : k → ℝ) : rest P u * D.E * rest P u = rest P u := by
  refine mulVec_injective (funext fun x => ?_)
  rw [← mulVec_mulVec, ← mulVec_mulVec]
  have h1 : ∀ y, rest P u *ᵥ (D.E *ᵥ (P *ᵥ y)) = rest P u *ᵥ y := fun y => by
    have e1 : P *ᵥ (D.E *ᵥ (P *ᵥ y)) = P *ᵥ y := by rw [mulVec_mulVec, mulVec_mulVec, h.proj]
    rw [rest_vec, rest_vec, e1, dark_sq h.proj h.symm, move h.symm u y]
  conv_lhs => rw [rest_vec P u x, mulVec_sub, mulVec_sub, mulVec_smul, mulVec_smul, h1, h1, rest_best h, smul_zero, sub_zero]

lemma rest_many (h : Dark D P m) (u : k → ℝ) : m - 1 ≤ (D.E * rest P u).trace := by
  have h1 : (D.E * vecMulVec (P *ᵥ u) (P *ᵥ u)).trace = u ⬝ᵥ P *ᵥ u := by
    rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm, dark_sq h.proj h.symm]
  rw [rest, Matrix.mul_sub, trace_sub, Matrix.mul_smul, trace_smul, h1, h.many, smul_eq_mul]
  by_cases h0 : u ⬝ᵥ P *ᵥ u = 0
  · rw [h0]; norm_num
  · rw [inv_mul_cancel₀ h0]

/-- What the questions along `P` cost: a trace. -/
lemma ask_cost {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) (hP : P * D.E * P = P) (sP : Pᵀ = P) (K : Matrix k k ℝ) : ∑ i, (P *ᵥ g i) ⬝ᵥ K *ᵥ (P *ᵥ g i) = (P * K).trace := by
  have h1 : ∀ i, (P *ᵥ g i) ⬝ᵥ K *ᵥ (P *ᵥ g i) = g i ⬝ᵥ (P * K * P) *ᵥ g i := fun i => by rw [← move sP, mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc]
  simp only [h1]
  rw [← hg, ← Matrix.mul_assoc, trace_mul_comm, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hP]

lemma ask_low (hP : P * D.E * P = P) (sP : Pᵀ = P) {K : Matrix k k ℝ} (hK : K.PosDef) : (P * K).trace ≤ (D.Q * K).trace := by
  obtain ⟨H, _, h1⟩ := Belief.exists_factor hK
  rw [trace_mul_comm P, trace_mul_comm D.Q, h1, tr_form, tr_form]
  exact sum_le_sum fun i _ => dark_le hP sP _

lemma ask_tells {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) (hP : P * D.E * P = P) (sP : Pᵀ = P) (z : k → ℝ) : ∑ i, ((P *ᵥ g i) ⬝ᵥ z) ^ 2 = z ⬝ᵥ P *ᵥ z := by
  have h1 := ask_cost hg hP sP (vecMulVec z z)
  have h2 : ∀ i, ((P *ᵥ g i) ⬝ᵥ z) ^ 2 = (P *ᵥ g i) ⬝ᵥ vecMulVec z z *ᵥ (P *ᵥ g i) := fun i => by
    rw [vecMulVec_mulVec, dotProduct_smul]; simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    rw [dotProduct_comm z]; ring
  simp only [h2, h1]
  rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm]

lemma rest_meas (P : Matrix k k ℝ) (g : k → ℝ) : Measurable fun w : k → ℝ => rest P (D.E *ᵥ w) *ᵥ g := by
  have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
  have h2 : Measurable fun w : k → ℝ => P *ᵥ (D.E *ᵥ w) := meas_mulVec measurable_const h1
  simp only [rest_vec]
  exact ((((meas_dot h1 h2).inv).mul (meas_dot h2 measurable_const)).smul h2).const_sub _

end Open
section Closed
variable {P : Matrix k k ℝ} {m c J θ : ℝ} {τ : ℕ → St k → L → k → ℝ}

lemma half {M : Matrix k k ℝ} (sM : Mᵀ = M) (hM : ∀ x, 0 ≤ x ⬝ᵥ M *ᵥ x) (x y : k → ℝ) {s : ℝ} (hs : 0 < s) : 2 * (x ⬝ᵥ M *ᵥ y) ≤ s * (y ⬝ᵥ M *ᵥ y) + s⁻¹ * (x ⬝ᵥ M *ᵥ x) := by
  have h1 := hM (s • y - x)
  have h2 : y ⬝ᵥ M *ᵥ x = x ⬝ᵥ M *ᵥ y := by rw [move sM, dotProduct_comm]
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, h2] at h1
  have h3 : s * (y ⬝ᵥ M *ᵥ y) + s⁻¹ * (x ⬝ᵥ M *ᵥ x) = s⁻¹ * (s * (s * (y ⬝ᵥ M *ᵥ y)) + x ⬝ᵥ M *ᵥ x) := by field_simp
  rw [h3, inv_mul_eq_div, le_div_iff₀ hs]; linarith

/-- What is left of a form that is worth `s` in the dark and `c` elsewhere. -/
lemma tr_dark (h : Dark D P m) {A : Matrix k k ℝ} (hA : A.PosDef) {s c : ℝ} (hs : 0 < s) (hc : 0 < c)
    (big : ∀ x, s * ((D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) + c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ A *ᵥ x) : (D.E * A⁻¹).trace ≤ m / s + (Fintype.card k - m) / c := by
  obtain ⟨g, hg⟩ := D.rows
  have sR : (D.Q - P)ᵀ = D.Q - P := by rw [transpose_sub, Q_symm, h.symm]
  have nR : ∀ x, 0 ≤ x ⬝ᵥ (D.Q - P) *ᵥ x := fun x => by have := dark_le h.proj h.symm x; rw [sub_mulVec, dotProduct_sub]; linarith
  have one : ∀ e : k → ℝ, e ⬝ᵥ A⁻¹ *ᵥ e ≤ s⁻¹ * (e ⬝ᵥ P *ᵥ e) + c⁻¹ * (e ⬝ᵥ (D.Q - P) *ᵥ e) := fun e => by
    set x := A⁻¹ *ᵥ e with hx
    have h1 : A *ᵥ x = e := by rw [hx, mulVec_mulVec, mul_nonsing_inv _ hA.det_pos.ne'.isUnit, one_mulVec]
    have h2 := big x
    rw [h1, dotProduct_comm x e] at h2
    have h3 := half h.symm (dark_nn h) e (D.E *ᵥ x) hs
    have h4 := half sR nR e (D.E *ᵥ x) hc
    have h5 : D.Q *ᵥ (D.E *ᵥ x) = x := by rw [mulVec_mulVec, QE, one_mulVec]
    have h6 : (D.E *ᵥ x) ⬝ᵥ x = x ⬝ᵥ D.E *ᵥ x := dotProduct_comm _ _
    rw [sub_mulVec, dotProduct_sub, h5, dotProduct_sub, h6] at h4
    linarith
  rw [hg]
  refine (sum_le_sum fun i _ => one (g i)).trans (le_of_eq ?_)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← hg, ← hg, Matrix.mul_sub, trace_sub, EQ, trace_one, h.many]
  ring

/-- The two parts of what the worlds may lose. -/
lemma owes_sum [Nonempty k] (hJ : 0 ≤ J) (hθ : 0 < θ) (h : St k) (N : ℕ) : ∫⁻ w, bel h w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) ≤
    ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2)) * (∑ s ∈ range N, ∫⁻ w, bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace) + ENNReal.ofReal (9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h * (1 + Real.log N)) := by
  have hY := D.hY
  have m1 : ∀ s : ℕ, Measurable fun w => ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace := fun s => (tell_meas _).ennreal_ofReal
  have s0 := sizes_nn (D := D) h
  set q := 9 / 8 * (1 + 1 / θ) * Fintype.card k * J with hq
  have q0 : 0 ≤ q := by positivity
  have tn : ∀ (s : ℕ) w, 0 ≤ (D.E * (D.seen (s + 1) w)⁻¹).trace := fun s w => by
    obtain ⟨g, hg⟩ := D.rows
    rw [hg]; exact sum_nonneg fun i _ => form_nonneg (D.seen_pos (by positivity) w).inv _
  have e : ∀ s : ℕ, ∫⁻ w, bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) = ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2)) * (∫⁻ w, bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace) + ENNReal.ofReal (q * sizes D h * (1 / ((s : ℝ) + 1))) := fun s => by
    have e1 : ∀ w, bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) = ENNReal.ofReal (4 * ((1 + θ) * D.Y ^ 2)) * (bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace) + ENNReal.ofReal (q * (1 / ((s : ℝ) + 1))) * (bel h w * ENNReal.ofReal (size D w)) := fun w => by
      have := size_nn (D := D) w
      rw [owes, ENNReal.ofReal_add (mul_nonneg (by positivity) (tn s w)) (by positivity), ENNReal.ofReal_mul (by positivity), show 9 / 8 * (1 + 1 / θ) * (Fintype.card k : ℝ) * J * size D w / ((s : ℝ) + 1) = q * (1 / ((s : ℝ) + 1)) * size D w by rw [hq]; ring, ENNReal.ofReal_mul (p := q * (1 / ((s : ℝ) + 1))) (by positivity)]
      ring
    have m2 : Measurable fun w => bel h w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace := (bel_meas h).mul (m1 s)
    simp only [e1]
    rw [lintegral_add_left (m2.const_mul _), int_mul _ (bel_meas h) (m1 s), int_mul _ (bel_meas h) size_meas.ennreal_ofReal, size_mean, ← ENNReal.ofReal_mul (by positivity)]
    congr 2; ring
  have e0 : ∫⁻ w, bel h w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) = ∑ s ∈ range N, ∫⁻ w, bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) := by
    have m3 : ∀ s ∈ range N, Measurable fun w => bel h w * ENNReal.ofReal (owes D θ J (s + 1) w) := fun s _ => (bel_meas h).mul (owes_meas _ _ _)
    rw [← lintegral_finsetSum _ m3]
    exact lintegral_congr fun w => mul_sum _ _ _
  rw [e0]
  simp only [e]
  rw [sum_add_distrib, ← mul_sum]
  refine add_le_add le_rfl ?_
  rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, ← mul_sum]
  exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (sum_inv N) (by positivity))

/-- **`3 Y √N` a dark direction and a log for the others**: any `Q`, any kicks, any mean in the prior, no axes. `c`: the least the kicks tell in the others, in the measure of `Q`. -/
theorem owes_dark [Nonempty k] (hJ : Mild D J) (hθ : 0 < θ) (h : Dark D P m) (hc : 0 < c) (m0 : 0 ≤ m) (m1 : m ≤ Fintype.card k)
    (lit : ∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ D.W *ᵥ x) (h₀ : St k) (N : ℕ) :
    ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (owes D θ J (s + 1) w) ≤ ENNReal.ofReal ((1 + θ) * (3 * D.Y * m * √N + 4 * D.Y ^ 2 * (Fintype.card k - m) / c * (1 + Real.log N))) + ENNReal.ofReal (9 / 8 * (1 + 1 / θ) * Fintype.card k * J * sizes D h₀ * (1 + Real.log N)) := by
  have hY := D.hY
  refine (owes_sum (by linarith [hJ.1]) hθ h₀ N).trans (add_le_add ?_ le_rfl)
  have dm : 0 ≤ (Fintype.card k : ℝ) - m := by linarith
  have h8 : 0 < √(8 : ℝ) := Real.sqrt_pos.2 (by norm_num)
  have one : ∀ s ∈ range N, ∫⁻ w, bel h₀ w * ENNReal.ofReal (D.E * (D.seen (s + 1) w)⁻¹).trace ≤ ENNReal.ofReal (m / (√8 * D.Y) * (1 / √((s : ℝ) + 1)) + (Fintype.card k - m) / c * (1 / ((s : ℝ) + 1))) := fun s _ => by
    have hT : (0 : ℝ) < s + 1 := by positivity
    refine (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _).trans (le_of_eq (by rw [lintegral_mul_const _ (bel_meas _), bel_one, one_mul]))
    refine (tr_dark h (D.seen_pos hT w) (s := √(8 * ((s : ℝ) + 1)) * D.Y) (c := (s + 1) * c) (by positivity) (by positivity) fun x => ?_).trans (le_of_eq ?_)
    · rw [D.seen_form]
      have h1 := mul_le_mul_of_nonneg_left (lit x) hT.le
      have h2 := dark_le h.proj h.symm (D.E *ᵥ x)
      rw [show D.Q *ᵥ (D.E *ᵥ x) = x by rw [mulVec_mulVec, QE, one_mulVec], dotProduct_comm _ x] at h2
      have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ √(8 * ((s : ℝ) + 1)) * D.Y)
      have h4 := mul_nonneg hT.le (sq_nonneg (x ⬝ᵥ D.E *ᵥ w))
      linarith
    · rw [Real.sqrt_mul (by norm_num)]; field_simp
  refine (mul_le_mul_right (sum_le_sum one) _).trans ?_
  rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [sum_add_distrib, ← mul_sum, ← mul_sum]
  have a1 := mul_le_mul_of_nonneg_left (sum_root N) (by positivity : 0 ≤ m / (√8 * D.Y))
  have a2 := mul_le_mul_of_nonneg_left (sum_inv N) (by positivity : 0 ≤ (Fintype.card k - m) / c)
  have a3 : 8 / √(8 : ℝ) ≤ 3 := by
    rw [div_le_iff₀ h8]; have := Real.sq_sqrt (show (0 : ℝ) ≤ 8 by norm_num); nlinarith
  have a4 := mul_le_mul_of_nonneg_right a3 (by positivity : 0 ≤ D.Y * m * √N)
  calc _ ≤ 4 * ((1 + θ) * D.Y ^ 2) * (m / (√8 * D.Y) * (2 * √N) + (Fintype.card k - m) / c * (1 + Real.log N)) := mul_le_mul_of_nonneg_left (add_le_add a1 a2) (by positivity)
    _ = (1 + θ) * (8 / √8 * (D.Y * m * √N) + 4 * D.Y ^ 2 * (Fintype.card k - m) / c * (1 + Real.log N)) := by field_simp; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (by positivity)

end Closed
section Axes

/-- **Axes that `Q` and the kicks share**, for any body: `p i · E p j` is one or nought, and `m i` is what the kicks tell of the `i`-th. -/
theorem axes (D : Body k O) : ∃ (A : Matrix k k ℝ) (m : k → ℝ), (∀ i, 0 ≤ m i) ∧ Aᵀ * A = D.Q ∧ A * D.E * Aᵀ = 1 ∧ ∀ x, x ⬝ᵥ D.W *ᵥ x = ∑ i, m i * ((A *ᵥ (D.E *ᵥ x)) i) ^ 2 := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have e1 : Hᵀ * (H * D.E) = 1 := by rw [← Matrix.mul_assoc, ← h1, QE]
  have e2 : H * D.E * Hᵀ = 1 := mul_eq_one_comm.1 e1
  have hM : (H * D.W * Hᵀ).PosSemidef := by
    refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_mul, transpose_mul, transpose_transpose, D.W_symm, Matrix.mul_assoc]
    · rw [star_trivial, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]; exact W_nn _
  set U : Matrix k k ℝ := (hM.isHermitian.eigenvectorUnitary).1 with hU
  have u1 : Uᵀ * U = 1 := by have := (mem_unitaryGroup_iff'.1 hM.isHermitian.eigenvectorUnitary.2); rwa [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] at this
  have u2 : U * Uᵀ = 1 := mul_eq_one_comm.1 u1
  set m := hM.isHermitian.eigenvalues with hm
  have spec : H * D.W * Hᵀ = U * diagonal m * Uᵀ := by
    have h := hM.isHermitian.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at h
    rw [h, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]; rfl
  refine ⟨Uᵀ * H, m, fun i => hM.eigenvalues_nonneg i, ?_, ?_, fun x => ?_⟩
  · rw [transpose_mul, transpose_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc U, u2, Matrix.one_mul, h1]
  · rw [transpose_mul, transpose_transpose, Matrix.mul_assoc Uᵀ, Matrix.mul_assoc Uᵀ, ← Matrix.mul_assoc (H * D.E), e2, Matrix.one_mul, u1]
  · have e3 : Hᵀ *ᵥ (H *ᵥ (D.E *ᵥ x)) = x := by rw [mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc, e1, one_mulVec]
    set y := H *ᵥ (D.E *ᵥ x) with hy
    have e4 : (Uᵀ * H) *ᵥ (D.E *ᵥ x) = Uᵀ *ᵥ y := by rw [← mulVec_mulVec]
    rw [e4]
    calc _ = y ⬝ᵥ (H * D.W * Hᵀ) *ᵥ y := by rw [← mulVec_mulVec, ← mulVec_mulVec, e3, dotProduct_mulVec y H, ← mulVec_transpose, e3]
      _ = _ := by
        rw [spec, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec y U, ← mulVec_transpose, dotProduct]
        exact sum_congr rfl fun i _ => by rw [mulVec_diagonal]; ring

lemma dia_form (A : Matrix k k ℝ) (c x : k → ℝ) : x ⬝ᵥ (Aᵀ * diagonal c * A) *ᵥ x = ∑ i, c i * ((A *ᵥ x) i) ^ 2 := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x, vecMul_transpose, dotProduct]
  exact sum_congr rfl fun i _ => by rw [mulVec_diagonal]; ring

/-- **Every body has its dark directions**, some whole number of them, and in all others the kicks tell at least `c`. One dark direction is a line. -/
theorem every_body (D : Body k O) : ∃ (m : ℕ) (P : Matrix k k ℝ) (c : ℝ), m ≤ Fintype.card k ∧ 0 < c ∧ Dark D P m ∧ (∀ x, c * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ D.W *ᵥ x) ∧
    (m = 1 → ∃ p, P = vecMulVec p p ∧ p ⬝ᵥ D.E *ᵥ p = 1 ∧ ∀ o, p ⬝ᵥ D.κ o = 0) := by
  classical
  obtain ⟨A, l, l0, hQ, hE, hW⟩ := axes D
  set B := univ.filter fun i => l i = 0 with hB
  set χ : k → ℝ := fun i => if l i = 0 then 1 else 0 with hχ
  have χ2 : diagonal χ * diagonal χ = diagonal χ := by rw [diagonal_mul_diagonal]; congr 1; funext i; simp only [hχ]; split_ifs <;> simp
  have calm : ∀ i, l i = 0 → ∀ o, A i ⬝ᵥ D.κ o = 0 := fun i hi o => by
    have h1 := hW (A i)
    have h2 : ∀ j, (A *ᵥ (D.E *ᵥ A i)) j = if j = i then 1 else 0 := fun j => by
      have := congrFun (congrFun hE j) i
      rw [Matrix.mul_assoc, Matrix.mul_apply, Matrix.one_apply] at this
      rw [← this]; rfl
    simp only [h2] at h1
    rw [sum_eq_zero fun j _ => by split_ifs with e <;> simp [e, hi], W_form] at h1
    have n0 : (0 : ℝ) < Fintype.card O := by exact_mod_cast Fintype.card_pos
    have h3 := (sum_eq_zero_iff_of_nonneg fun o _ => by positivity).1 (show ∑ o, 1 / (Fintype.card O : ℝ) * (A i ⬝ᵥ D.κ o) ^ 2 = 0 from h1) o (mem_univ o)
    exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 h3).resolve_left (by positivity))
  have hP : Dark D (Aᵀ * diagonal χ * A) (B.card : ℝ) := by
    refine ⟨?_, ?_, fun o => ?_, ?_⟩
    · rw [transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose, Matrix.mul_assoc]
    · calc _ = Aᵀ * diagonal χ * (A * D.E * Aᵀ) * diagonal χ * A := by simp only [Matrix.mul_assoc]
        _ = Aᵀ * (diagonal χ * diagonal χ) * A := by rw [hE]; simp only [Matrix.mul_assoc, Matrix.one_mul]
        _ = _ := by rw [χ2]
    · rw [← mulVec_mulVec, ← mulVec_mulVec]
      have : diagonal χ *ᵥ (A *ᵥ D.κ o) = 0 := by
        funext i; rw [mulVec_diagonal]; simp only [hχ]
        split_ifs with hi
        · rw [show (A *ᵥ D.κ o) i = A i ⬝ᵥ D.κ o from rfl, calm i hi o]; simp
        · simp
      rw [this, mulVec_zero]
    · rw [trace_mul_comm, Matrix.mul_assoc, Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc, hE, Matrix.mul_one, trace_diagonal, hB]
      simp [hχ]
  have e1 : ∀ x, x ⬝ᵥ D.E *ᵥ x = ∑ i, ((A *ᵥ (D.E *ᵥ x)) i) ^ 2 := fun x => by
    have h1 := root_form A (D.E *ᵥ x)
    rw [hQ, mulVec_mulVec x, QE, one_mulVec, dotProduct_comm] at h1; exact h1
  refine ⟨B.card, Aᵀ * diagonal χ * A, (∑ i ∈ univ.filter fun i => l i ≠ 0, (l i)⁻¹ + 1)⁻¹, card_le_univ _, ?_, hP, fun x => ?_, fun one => ?_⟩
  · have : 0 ≤ ∑ i ∈ univ.filter fun i => l i ≠ 0, (l i)⁻¹ := sum_nonneg fun i _ => inv_nonneg.2 (l0 i)
    positivity
  · rw [hW, e1, dia_form, ← sum_sub_distrib, mul_sum]
    refine sum_le_sum fun i _ => ?_
    simp only [hχ]
    split_ifs with hi
    · rw [hi]; simp
    · rw [zero_mul, sub_zero]
      refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
      have pi : 0 < l i := lt_of_le_of_ne (l0 i) (Ne.symm hi)
      have h1 : (l i)⁻¹ ≤ ∑ i ∈ univ.filter fun i => l i ≠ 0, (l i)⁻¹ := single_le_sum (f := fun i => (l i)⁻¹) (fun i _ => inv_nonneg.2 (l0 i)) (by simp [hi])
      have h0 := inv_pos.2 pi
      exact (inv_le_comm₀ (by linarith) pi).2 (by linarith)
  · obtain ⟨i, hi⟩ := card_eq_one.1 one
    have hi0 : l i = 0 := by have : i ∈ B := by rw [hi]; exact mem_singleton_self i
                             simpa [hB] using this
    have hχi : χ = fun j => if j = i then 1 else 0 := by
      funext j; simp only [hχ]
      have h1 : j ∈ B ↔ j = i := by rw [hi, mem_singleton]
      have h2 : l j = 0 ↔ j = i := by rw [← h1, hB]; simp
      simp only [h2]
    refine ⟨A i, ?_, ?_, calm i hi0⟩
    · ext a c
      rw [Matrix.mul_apply, vecMulVec_apply]
      simp [hχi, Matrix.mul_apply, diagonal_apply]
    · have := congrFun (congrFun hE i) i
      rw [Matrix.mul_assoc, Matrix.mul_apply, one_apply_eq] at this
      rw [← this]; rfl
end Axes
end Dark

open Delayed

/-! ### Stretch by stretch -/

section Stretch
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {σ : ℕ → St k → Λ → k → ℝ} {r : ℕ}

/-- **The potential, stretch by stretch**, for any dues `R` that one act of the free body the stretch amounts to is within. -/
theorem loses_any [Nonempty k] {c : ℕ → ℝ} (hc : Fades D.H D.L (r + 1) c) {R : ℕ → (k → ℝ) → ℝ≥0∞} (mR : ∀ t, Measurable (R t))
    (one : ∀ (t : ℕ) h, ENNReal.ofReal (toss (fun ε => (D.as hc.one).score (t + 1) h ((D.as hc.one).coin t h ε)) + (D.E * spr h).trace / 2) ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * R t w)
    (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : (D.as hc.one).Fair fun t h l => D.E *ᵥ σ t h l) (m) : ∀ t q x h,
    ∫⁻ w, bel h w * D.lost r σ (m * (r + 1)) t 0 q x w h ≤ (r + 1 : ℕ) * (ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ∑ j ∈ range m, R (t + j) w) := by
  set T := D.as hc.one with hT
  have eE : T.E = D.E := as_E D hc.one
  have eY : T.Y ^ 2 = D.Y ^ 2 * ∑ j ∈ range (r + 1), c j ^ 2 := by
    change (√(∑ j ∈ range (r + 1), c j ^ 2) * D.Y) ^ 2 = _
    rw [mul_pow, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), mul_comm]
  obtain ⟨g, hg⟩ := T.rows
  rw [eE] at hg
  induction m with
  | zero => intro t q x h; rw [Nat.zero_mul]; simp [Slow.lost]
  | succ m ih =>
    intro t q x h
    set R' : (k → ℝ) → ℝ≥0∞ := fun w => (r + 1 : ℕ) * ∑ j ∈ range m, R (t + 1 + j) w with hR
    have mR' : Measurable R' := (Finset.measurable_sum _ fun j _ => mR _).const_mul _
    have tr0 : 0 ≤ (D.E * spr h).trace := by rw [hg]; exact sum_nonneg fun _ _ => form_nonneg (spr_pos h) _
    have t0 : ∀ z, 0 ≤ (T.E * Belief.stepP (T.Y ^ 2) z (spr h)).trace := fun z => by rw [← T.nx_spr h z 0]; exact Body.tr_nn _
    have sc : ∀ l, 0 ≤ T.score (t + 1) h (D.E *ᵥ σ t h l) := fun l => add_nonneg (Body.short_nn _ _) (mul_nonneg (by positivity) (lot_nonneg fun o => t0 _))
    have mL := lost_meas (D := D) (r := r) hσ
    have each : ∀ l, ∫⁻ w, bel h w * D.walk (σ t h l) (D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (r + 1) x w h ≤ (r + 1 : ℕ) * ENNReal.ofReal (T.score (t + 1) h (D.E *ᵥ σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R' w := fun l => by
      set p := σ t h l with hp
      have h1 := walk_mean (D := D) (S := spr h) (R := R') mR' (q := p) (F := D.lost r σ (m * (r + 1)) (t + 1) 0 p) (b := (r + 1 : ℕ) * ((t + 1) / 2)) (mL _ (t + 1) 0 |>.at (measurable_const (a := p)) measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd) (by positivity) (fun x h _ => by
        refine (ih (t + 1) p x h).trans (le_of_eq ?_)
        have m1 : Measurable fun w => bel h w * ∑ j ∈ range m, R (t + 1 + j) w := (bel_meas h).mul (Finset.measurable_sum _ fun j _ => mR _)
        rw [mul_add, mul_assoc ((r + 1 : ℕ) : ℝ), ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
        congr 1
        · push_cast; rfl
        · rw [← lintegral_const_mul _ m1]; exact lintegral_congr fun w => by rw [hR]; ring) (r + 1) x h fun _ => le_rfl
      refine h1.trans ?_
      have h2 : (lot fun ω => (D.E * D.ends p (r + 1) x ω (spr h)).trace) ≤ lot fun ω => (T.E * Belief.stepP (T.Y ^ 2) (D.E *ᵥ p + T.κ ω) (spr h)).trace := lot_le fun ω => by
        rw [eE, hg, hg]
        refine sum_le_sum fun i _ => ?_
        have h3 := ends_le (D := D) p (fades_pos hc.one) x ω (spr_pos h) (g i)
        rwa [tot_fades hc, ← eY] at h3
      have mU : Measurable fun w => bel h w * ENNReal.ofReal ((p - w) ⬝ᵥ D.E *ᵥ (p - w) / 2) := (bel_meas h).mul (wrong_meas measurable_const measurable_id)
      have h4 : ∫⁻ w, bel h w * (((r + 1 : ℕ) : ℝ≥0∞) * ENNReal.ofReal ((p - w) ⬝ᵥ D.E *ᵥ (p - w) / 2) + R' w) = (r + 1 : ℕ) * ENNReal.ofReal (T.short h.1 (D.E *ᵥ p) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R' w := by
        have h5 := T.short_mean h (D.E *ᵥ p)
        simp only [hT, as_short, as_E] at h5
        rw [hT, as_short, ← h5, ← lintegral_const_mul _ mU, ← lintegral_add_left (mU.const_mul _)]
        exact lintegral_congr fun w => by ring
      rw [h4, ← add_assoc]
      refine add_le_add ?_ le_rfl
      have l0 : 0 ≤ lot fun ω => (T.E * Belief.stepP (T.Y ^ 2) (D.E *ᵥ p + T.κ ω) (spr h)).trace := lot_nonneg fun ω => t0 _
      calc _ ≤ ENNReal.ofReal ((r + 1 : ℕ) * ((t + 1) / 2 * lot fun ω => (T.E * Belief.stepP (T.Y ^ 2) (D.E *ᵥ p + T.κ ω) (spr h)).trace)) + (r + 1 : ℕ) * ENNReal.ofReal (T.short h.1 (D.E *ᵥ p) + (D.E * spr h).trace / 2) := by
            refine add_le_add (ENNReal.ofReal_le_ofReal ?_) le_rfl
            rw [← mul_assoc]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
        _ = _ := by
          rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast, ← mul_add, ← ENNReal.ofReal_add (mul_nonneg (by positivity) l0) (add_nonneg (Body.short_nn _ _) (by positivity))]
          congr 2; rw [Body.score]; ring
    have e0 : (m + 1) * (r + 1) = m * (r + 1) + (r + 1) := by ring
    have m3 : ∀ l, Measurable fun w => bel h w * D.walk (σ t h l) (D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (r + 1) x w h := fun l =>
      (bel_meas h).mul ((walk_meas (D := D) (q := σ t h l) (F := D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (mL _ (t + 1) 0 |>.at (measurable_const (a := σ t h l)) measurable_snd.fst measurable_snd.snd.fst measurable_snd.snd.snd) (r + 1)).at (F := fun _ => D.walk (σ t h l) (D.lost r σ (m * (r + 1)) (t + 1) 0 (σ t h l)) (r + 1)) (measurable_const (a := σ t h l)) measurable_const measurable_id measurable_const)
    have md : Measurable fun w => bel h w * R t w := (bel_meas h).mul (mR _)
    have mA : Measurable fun w => bel h w * ∑ j ∈ range m, R (t + 1 + j) w := (bel_meas h).mul (Finset.measurable_sum _ fun j _ => mR _)
    have e3 : ∫⁻ w, bel h w * ∑ j ∈ range (m + 1), R (t + j) w = (∫⁻ w, bel h w * R t w) + ∫⁻ w, bel h w * ∑ j ∈ range m, R (t + 1 + j) w := by
      rw [← lintegral_add_left md]
      refine lintegral_congr fun w => ?_
      have e4 : ∑ j ∈ range m, R (t + (j + 1)) w = ∑ j ∈ range m, R (t + 1 + j) w := sum_congr rfl fun j _ => by rw [show t + (j + 1) = t + 1 + j by ring]
      rw [sum_range_succ', e4, add_zero, add_comm, mul_add]
    have e5 : ∫⁻ w, bel h w * R' w = (r + 1 : ℕ) * ∫⁻ w, bel h w * ∑ j ∈ range m, R (t + 1 + j) w := by
      rw [← lintegral_const_mul _ mA]; exact lintegral_congr fun w => by rw [hR]; ring
    rw [e0]
    simp only [lost_stretch, ← mid_mul]
    rw [mid_int _ m3]
    calc _ ≤ mid fun l => ((r + 1 : ℕ) * ENNReal.ofReal (T.score (t + 1) h (D.E *ᵥ σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R' w) := mid_mono each
      _ = (r + 1 : ℕ) * ENNReal.ofReal ((lot fun l => T.score (t + 1) h (D.E *ᵥ σ t h l)) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R' w := by
          rw [mid_add, mid_const, mid_mul, Body.mid_lot fun l => add_nonneg (sc l) (by positivity), lot_add, lot_const]
      _ ≤ (r + 1 : ℕ) * (ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * R t w) + ∫⁻ w, bel h w * R' w := by
          refine add_le_add (mul_le_mul_right ((ENNReal.ofReal_le_ofReal (add_le_add (hf t h) le_rfl)).trans (one t h)) _) le_rfl
      _ = _ := by rw [e3, e5]; ring
end Stretch

/-! ### Kicks over a stretch, and longer holds -/

section Stretch
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {σ : ℕ → St k → Λ → k → ℝ} {r : ℕ} {F : ℝ}

/-- Kicks with no rare great ones, said so that sums of them are no worse (`shook_tame`). -/
def Tame (D : Slow s u k O) (F : ℝ) : Prop := 3 ≤ F ∧ ∀ (a : ℝ) (y : s → ℝ), (lot fun o => (a + y ⬝ᵥ D.κ o) ^ 4) ≤ a ^ 4 + F * (2 * a ^ 2 * (lot fun o => (y ⬝ᵥ D.κ o) ^ 2) + (lot fun o => (y ⬝ᵥ D.κ o) ^ 2) ^ 2)

lemma kick_mean (D : Slow s u k O) (y : s → ℝ) : (lot fun o => y ⬝ᵥ D.κ o) = 0 := by rw [lot, ← mul_sum, ← dotProduct_sum, D.even]; simp

/-- Always: 5 times the number of kicks. -/
theorem tame_any (D : Slow s u k O) : Tame D (5 * Fintype.card O) := by
  have n1 : (1 : ℝ) ≤ Fintype.card O := by exact_mod_cast Fintype.card_pos
  refine ⟨by linarith, fun a y => ?_⟩
  set n := (Fintype.card O : ℝ) with hn
  set q := lot fun o => (y ⬝ᵥ D.κ o) ^ 2 with hq
  have q0 : 0 ≤ q := lot_nonneg fun _ => sq_nonneg _
  have h4 : (lot fun o => (y ⬝ᵥ D.κ o) ^ 4) ≤ n * q ^ 2 := by
    have h1 : ∀ o, (y ⬝ᵥ D.κ o) ^ 2 ≤ n * q := fun o => by
      rw [hq, lot, mul_sum]
      refine le_trans (le_of_eq ?_) (single_le_sum (f := fun o => n * (1 / (Fintype.card O : ℝ) * (y ⬝ᵥ D.κ o) ^ 2)) (fun _ _ => by positivity) (mem_univ o))
      rw [← hn]; field_simp
    have h2 : (lot fun o => (y ⬝ᵥ D.κ o) ^ 4) ≤ lot fun o => (n * q) * (y ⬝ᵥ D.κ o) ^ 2 := lot_le fun o => by
      have := mul_le_mul_of_nonneg_right (h1 o) (sq_nonneg (y ⬝ᵥ D.κ o)); nlinarith
    rw [lot_mul, ← hq] at h2; linarith
  have pt : ∀ o, (a + y ⬝ᵥ D.κ o) ^ 4 ≤ (a ^ 4 + (8 * a ^ 2) * (y ⬝ᵥ D.κ o) ^ 2) + (4 * a ^ 3) * (y ⬝ᵥ D.κ o) + 3 * (y ⬝ᵥ D.κ o) ^ 4 := fun o => by
    set t := y ⬝ᵥ D.κ o
    nlinarith [mul_nonneg (sq_nonneg t) (sq_nonneg (a - t))]
  refine (lot_le pt).trans ?_
  rw [lot_add, lot_add, lot_add, lot_const, lot_mul, lot_mul, lot_mul, kick_mean, ← hq]
  have : 0 ≤ (n - 1) * (a ^ 2 * q) := mul_nonneg (by linarith) (by positivity)
  have : 0 ≤ n * q ^ 2 := by positivity
  nlinarith

/-- The kicks of a stretch, carried on and weighed, are no wilder than one kick. -/
lemma shook_tame (h : Tame D F) (n) : ∀ (c : ℕ → ℝ) (a : ℝ) (y : s → ℝ), (lot fun ω => (a + y ⬝ᵥ D.shook c n ω) ^ 4) ≤ a ^ 4 + F * (2 * a ^ 2 * (lot fun ω => (y ⬝ᵥ D.shook c n ω) ^ 2) + (lot fun ω => (y ⬝ᵥ D.shook c n ω) ^ 2) ^ 2) := by
  induction n with
  | zero => intro c a y; simp [Slow.shook, lot]
  | succ n ih =>
    intro c a y
    set c' : ℕ → ℝ := fun j => c (j + 1) with hc'
    set y' : s → ℝ := (D.carry c (n + 1))ᵀ *ᵥ y with hy'
    set V := lot fun ω => (y ⬝ᵥ D.shook c' n ω) ^ 2 with hV
    set v := lot fun o => (y' ⬝ᵥ D.κ o) ^ 2 with hv
    have e1 : ∀ o ω, y ⬝ᵥ D.shook c (n + 1) (Fin.cons o ω) = y' ⬝ᵥ D.κ o + y ⬝ᵥ D.shook c' n ω := fun o ω => by
      rw [shook_succ, Fin.cons_zero, Fin.tail_cons, dotProduct_add, hy', mulVec_transpose, ← dotProduct_mulVec]
    have hs : (lot fun ω => (y ⬝ᵥ D.shook c (n + 1) ω) ^ 2) = v + V := by
      rw [lot_cons]
      simp only [e1]
      have h3 : (lot fun ω => y ⬝ᵥ D.shook c' n ω) = 0 := by rw [lot, ← mul_sum, ← dotProduct_sum, shook_even]; simp
      have h2 : ∀ o, (lot fun ω => (y' ⬝ᵥ D.κ o + y ⬝ᵥ D.shook c' n ω) ^ 2) = (y' ⬝ᵥ D.κ o) ^ 2 + V := fun o => by
        have : ∀ ω, (y' ⬝ᵥ D.κ o + y ⬝ᵥ D.shook c' n ω) ^ 2 = ((y' ⬝ᵥ D.κ o) ^ 2 + (2 * (y' ⬝ᵥ D.κ o)) * (y ⬝ᵥ D.shook c' n ω)) + (y ⬝ᵥ D.shook c' n ω) ^ 2 := fun ω => by ring
        simp only [this]; rw [lot_add, lot_add, lot_const, lot_mul, h3]; ring
      simp only [h2]; rw [lot_add, lot_const]
    rw [hs, lot_cons]
    simp only [e1]
    have h2 : ∀ o, (lot fun ω => (a + (y' ⬝ᵥ D.κ o + y ⬝ᵥ D.shook c' n ω)) ^ 4) ≤ (a + y' ⬝ᵥ D.κ o) ^ 4 + F * (2 * (a + y' ⬝ᵥ D.κ o) ^ 2 * V + V ^ 2) := fun o => by
      simp only [← add_assoc]; exact ih c' _ y
    refine (lot_le h2).trans ?_
    have e2 : ∀ o, (a + y' ⬝ᵥ D.κ o) ^ 4 + F * (2 * (a + y' ⬝ᵥ D.κ o) ^ 2 * V + V ^ 2) = (((a + y' ⬝ᵥ D.κ o) ^ 4 + (2 * F * V) * (y' ⬝ᵥ D.κ o) ^ 2) + (4 * F * V * a) * (y' ⬝ᵥ D.κ o)) + F * (2 * a ^ 2 * V + V ^ 2) := fun o => by ring
    simp only [e2]
    rw [lot_add, lot_add, lot_add, lot_mul, lot_mul, lot_const, kick_mean]
    have := h.2 a y'
    linarith

/-- So a stretch is as mild as an act, however long. -/
theorem mild_stretch (h : Tame D F) {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) : Mild (D.as hc) F := by
  refine ⟨h.1, fun a x => ?_⟩
  have h1 := shook_tame h n c a (D.Hᵀ *ᵥ x)
  have e : ∀ ω : Fin n → O, D.Hᵀ *ᵥ x ⬝ᵥ D.shook c n ω = x ⬝ᵥ (D.as hc).κ ω := fun ω => by
    change _ = x ⬝ᵥ D.H *ᵥ D.shook c n ω
    rw [dotProduct_mulVec, ← mulVec_transpose]
  simp only [e] at h1
  rw [← Body.W_form] at h1
  refine h1.trans ?_
  have := W_nn (D := D.as hc) x
  have F3 := h.1
  nlinarith [mul_nonneg (by linarith : 0 ≤ F - 1) (sq_nonneg (a ^ 2))]

/-- **What a stretch's kicks don't tell of, no kick ever does**, if its last weight counts and it is longer than the body has numbers. -/
theorem reached_along {c : ℕ → ℝ} (hc : ∑ j ∈ range (r + 1), c j = 1) (top : c r ≠ 0) (long : Fintype.card s ≤ r) (x : k → ℝ) (h : x ⬝ᵥ (D.as hc).W *ᵥ x = 0) : ∀ i o, x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) = 0 := by
  set y := D.Hᵀ *ᵥ x with hy
  have flip : ∀ i o, x ⬝ᵥ D.H *ᵥ (D.L ^ i *ᵥ D.κ o) = y ⬝ᵥ D.L ^ i *ᵥ D.κ o := fun i o => by rw [dotProduct_mulVec, ← mulVec_transpose]
  have ex : ∀ (d : ℕ → ℝ) m o, y ⬝ᵥ D.carry d m *ᵥ D.κ o = ∑ l ∈ range m, d l * (y ⬝ᵥ D.L ^ l *ᵥ D.κ o) := fun d m o => by
    rw [Slow.carry, sum_mulVec, dotProduct_sum]; exact sum_congr rfl fun l _ => by rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
  have n0 : (0 : ℝ) < Fintype.card O := by exact_mod_cast Fintype.card_pos
  have zero : ∀ (j : Fin (r + 1)) o, ∑ l ∈ range (r + 1 - j), c (j + l) * (y ⬝ᵥ D.L ^ l *ᵥ D.κ o) = 0 := fun j o => by
    rw [kicks_tell] at h
    have h1 := (sum_eq_zero_iff_of_nonneg fun j _ => lot_nonneg fun _ => sq_nonneg _).1 h j (mem_univ j)
    have h2 := (sum_eq_zero_iff_of_nonneg fun o _ => by positivity).1 (show ∑ o, 1 / (Fintype.card O : ℝ) * (y ⬝ᵥ D.carry (fun l => c (j + l)) (r + 1 - j) *ᵥ D.κ o) ^ 2 = 0 from h1) o (mem_univ o)
    rw [← ex (fun l => c (j + l))]
    exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 h2).resolve_left (by positivity))
  have low : ∀ i, i ≤ r → ∀ o, y ⬝ᵥ D.L ^ i *ᵥ D.κ o = 0 := by
    intro i
    induction i using Nat.strong_induction_on with
    | _ i ih =>
      intro hi o
      have h1 := zero ⟨r - i, by omega⟩ o
      simp only [show r + 1 - (r - i) = i + 1 by omega] at h1
      rw [sum_range_succ, sum_eq_zero fun l hl => by rw [ih l (mem_range.1 hl) (by have := mem_range.1 hl; omega) o, mul_zero], zero_add, show r - i + i = r by omega] at h1
      exact (mul_eq_zero.1 h1).resolve_left top
  -- later than that by the rule's own polynomial
  intro i o
  rw [flip]
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    rcases le_or_gt i r with hi | hi
    · exact low i hi o
    set d := Fintype.card s with hd
    have deg : D.L.charpoly.natDegree = d := Matrix.charpoly_natDegree_eq_dim D.L
    have h1 := Matrix.aeval_self_charpoly D.L
    rw [Polynomial.aeval_eq_sum_range, deg, sum_range_succ, show D.L.charpoly.coeff d = 1 by rw [← deg]; exact (Matrix.charpoly_monic D.L).coeff_natDegree, one_smul] at h1
    have h2 : D.L ^ i = -∑ j ∈ range d, D.L.charpoly.coeff j • D.L ^ (j + (i - d)) := by
      have h3 : (∑ j ∈ range d, D.L.charpoly.coeff j • D.L ^ j + D.L ^ d) * D.L ^ (i - d) = 0 := by rw [h1, Matrix.zero_mul]
      rw [Matrix.add_mul, ← pow_add, show d + (i - d) = i by omega, Matrix.sum_mul] at h3
      rw [eq_neg_iff_add_eq_zero, add_comm, ← h3]
      congr 1; exact sum_congr rfl fun j _ => by rw [Matrix.smul_mul, pow_add]
    rw [h2, neg_mulVec, dotProduct_neg, sum_mulVec, dotProduct_sum, neg_eq_zero]
    exact sum_eq_zero fun j hj => by
      have := mem_range.1 hj
      rw [smul_mulVec, dotProduct_smul, ih _ (by omega), smul_zero]

/-! ### Weights for a longer stretch -/

/-- The mean of `m + 1` stretches begun one act after another, as one stretch. -/
noncomputable def longer (n m : ℕ) (c : ℕ → ℝ) (j : ℕ) : ℝ := 1 / ((m : ℝ) + 1) * ∑ i ∈ range (m + 1), if i ≤ j ∧ j ≤ i + n then c (j - i) else 0

lemma longer_sum {M : Type*} [AddCommGroup M] [Module ℝ M] (n m : ℕ) (c : ℕ → ℝ) (f : ℕ → M) : ∑ j ∈ range (n + m + 1), longer n m c j • f j = (1 / ((m : ℝ) + 1)) • ∑ i ∈ range (m + 1), ∑ l ∈ range (n + 1), c l • f (l + i) := by
  simp only [longer, mul_smul, sum_smul]
  rw [← smul_sum, sum_comm]
  congr 1
  refine sum_congr rfl fun i hi => ?_
  have hi := mem_range.1 hi
  simp only [ite_smul, zero_smul]
  rw [← sum_filter]
  refine (sum_nbij' (fun l => l + i) (fun j => j - i) ?_ ?_ ?_ ?_ ?_).symm
  · intro l hl; simp only [mem_filter, mem_range] at *; omega
  · intro j hj; simp only [mem_filter, mem_range] at *; omega
  · intro l _; simp
  · intro j hj; simp only [mem_filter, mem_range] at *; omega
  · intro l _; simp

/-- **Weights whose price is as near 1 as one likes**, in every body: the longer a `q` is held, the less is lost in reading it. -/
theorem longer_fades {H : Matrix k s ℝ} {L : Matrix s s ℝ} {n : ℕ} {c : ℕ → ℝ} (hc : Fades H L (n + 1) c) (m : ℕ) : Fades H L (n + m + 1) (longer n m c) := by
  have m0 : (m : ℝ) + 1 ≠ 0 := by positivity
  constructor
  · have h := longer_sum n m c (fun _ => (1 : ℝ))
    simp only [smul_eq_mul, mul_one] at h
    rw [h]; simp only [hc.one]; simp [m0]
  · rw [longer_sum n m c (fun j => L ^ (j + 1)), Matrix.mul_smul, Matrix.mul_sum, sum_eq_zero, smul_zero]
    intro i _
    have e : ∑ l ∈ range (n + 1), c l • L ^ (l + i + 1) = (∑ l ∈ range (n + 1), c l • L ^ (l + 1)) * L ^ i := by
      rw [Matrix.sum_mul]; exact sum_congr rfl fun l _ => by rw [Matrix.smul_mul, ← pow_add]; congr 2; ring
    rw [e, ← Matrix.mul_assoc, hc.gone, Matrix.zero_mul]

lemma longer_top (n m : ℕ) (c : ℕ → ℝ) (h : c n ≠ 0) : longer n m c (n + m) ≠ 0 := by
  rw [longer, sum_eq_single_of_mem m (by simp) fun i hi hne => ?_]
  · rw [ite_eq_left ⟨by omega, by omega⟩, show n + m - m = n by omega]; positivity
  · have := mem_range.1 hi
    rw [ite_eq_right (by omega)]

lemma longer_price {n : ℕ} {c : ℕ → ℝ} (h1 : ∑ j ∈ range (n + 1), c j = 1) {A : ℝ} (hA : ∑ j ∈ range (n + 1), |c j| ≤ A) (m : ℕ) :
    ∑ j ∈ range (n + m + 1), longer n m c j ^ 2 ≤ ((m + 1) + 2 * n * A ^ 2) / ((m : ℝ) + 1) ^ 2 := by
  have m0 : (0 : ℝ) < (m : ℝ) + 1 := by positivity
  have A0 : 0 ≤ A := (sum_nonneg fun _ _ => abs_nonneg _).trans hA
  -- each is within `A / (m + 1)`, and those in the middle are `1 / (m + 1)`
  have re : ∀ j, ∑ i ∈ range (m + 1), (if i ≤ j ∧ j ≤ i + n then c (j - i) else 0) = ∑ l ∈ (range (n + 1)).filter (fun l => l ≤ j ∧ j ≤ l + m), c l := fun j => by
    rw [← sum_filter]
    refine sum_nbij' (fun i => j - i) (fun l => j - l) ?_ ?_ ?_ ?_ ?_
    · intro i hi; simp only [mem_filter, mem_range] at *; omega
    · intro i hi; simp only [mem_filter, mem_range] at *; omega
    · intro i hi; simp only [mem_filter, mem_range] at *; omega
    · intro i hi; simp only [mem_filter, mem_range] at *; omega
    · intro i _; rfl
  have all : ∀ j, longer n m c j ^ 2 ≤ A ^ 2 / ((m : ℝ) + 1) ^ 2 := fun j => by
    rw [longer, re, one_div, inv_mul_eq_div, div_pow]
    refine div_le_div_of_nonneg_right (sq_le_sq' ?_ ?_) (by positivity)
    · have := (abs_sum_le_sum_abs c ((range (n + 1)).filter fun l => l ≤ j ∧ j ≤ l + m)).trans ((sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => abs_nonneg _).trans hA)
      linarith [neg_abs_le (∑ l ∈ (range (n + 1)).filter (fun l => l ≤ j ∧ j ≤ l + m), c l)]
    · exact (le_abs_self _).trans ((abs_sum_le_sum_abs _ _).trans ((sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => abs_nonneg _).trans hA))
  have mid : ∀ j, n ≤ j → j ≤ m → longer n m c j ^ 2 = 1 / ((m : ℝ) + 1) ^ 2 := fun j h2 h3 => by
    rw [longer, re, filter_true_of_mem fun l hl => by have := mem_range.1 hl; omega, h1, mul_one, div_pow, one_pow]
  have each : ∀ j ∈ range (n + m + 1), longer n m c j ^ 2 ≤ (if n ≤ j ∧ j ≤ m then 1 / ((m : ℝ) + 1) ^ 2 else 0) + (if j < n then A ^ 2 / ((m : ℝ) + 1) ^ 2 else 0) + (if m < j then A ^ 2 / ((m : ℝ) + 1) ^ 2 else 0) := fun j _ => by
    have p : 0 ≤ A ^ 2 / ((m : ℝ) + 1) ^ 2 := by positivity
    by_cases h2 : n ≤ j <;> by_cases h3 : j ≤ m
    · rw [mid j h2 h3, ite_eq_left ⟨h2, h3⟩, ite_eq_right (not_lt.2 h2), ite_eq_right (not_lt.2 h3)]; linarith
    · rw [ite_eq_right fun h => h3 h.2, ite_eq_right (not_lt.2 h2), ite_eq_left (not_le.1 h3)]; linarith [all j]
    · rw [ite_eq_right fun h => h2 h.1, ite_eq_left (not_le.1 h2), ite_eq_right (not_lt.2 h3)]; linarith [all j]
    · rw [ite_eq_right fun h => h2 h.1, ite_eq_left (not_le.1 h2), ite_eq_left (not_le.1 h3)]; linarith [all j]
  refine (sum_le_sum each).trans ?_
  rw [sum_add_distrib, sum_add_distrib, ← sum_filter, ← sum_filter, ← sum_filter, sum_const, sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul, nsmul_eq_mul]
  have c1 : (((range (n + m + 1)).filter fun j => n ≤ j ∧ j ≤ m).card : ℝ) ≤ m + 1 := by
    have : ((range (n + m + 1)).filter fun j => n ≤ j ∧ j ≤ m).card ≤ m + 1 := (card_le_card fun j hj => by simp only [mem_filter, mem_range] at *; omega).trans (card_range (m + 1)).le
    exact_mod_cast this
  have c2 : (((range (n + m + 1)).filter fun j => j < n).card : ℝ) ≤ n := by
    have : ((range (n + m + 1)).filter fun j => j < n).card ≤ n := (card_le_card fun j hj => by simp only [mem_filter, mem_range] at *; omega).trans (card_range n).le
    exact_mod_cast this
  have c3 : (((range (n + m + 1)).filter fun j => m < j).card : ℝ) ≤ n := by
    have : ((range (n + m + 1)).filter fun j => m < j).card ≤ n := (card_le_card (t := Ico (m + 1) (n + m + 1)) fun j hj => by simp only [mem_filter, mem_range, mem_Ico] at *; omega).trans (by simp)
    exact_mod_cast this
  have p1 : 0 ≤ 1 / ((m : ℝ) + 1) ^ 2 := by positivity
  have p2 : 0 ≤ A ^ 2 / ((m : ℝ) + 1) ^ 2 := by positivity
  calc _ ≤ (m + 1) * (1 / ((m : ℝ) + 1) ^ 2) + n * (A ^ 2 / ((m : ℝ) + 1) ^ 2) + n * (A ^ 2 / ((m : ℝ) + 1) ^ 2) := by gcongr
    _ = _ := by ring

/-- **In every body there is a hold whose reading costs next to nothing**: as many acts as one likes to begin with, the last one counted. -/
theorem long_hold (D : Slow s u k O) {η : ℝ} (hη : 0 < η) : ∃ (r : ℕ) (c : ℕ → ℝ), Fades D.H D.L (r + 1) c ∧ c r ≠ 0 ∧ Fintype.card s ≤ r ∧ ((r : ℝ) + 1) * ∑ j ∈ range (r + 1), c j ^ 2 ≤ 1 + η := by
  set n := Fintype.card s with hn
  set c₀ : ℕ → ℝ := fun j => D.L.charpoly.coeff j / (1 - D.L).det with hc₀
  have f0 : Fades D.H D.L (n + 1) c₀ := fades D.H D.L D.hold
  have t0 : c₀ n ≠ 0 := by
    have h1 : D.L.charpoly.coeff n = 1 := by
      have := (Matrix.charpoly_monic D.L).coeff_natDegree
      rwa [Matrix.charpoly_natDegree_eq_dim] at this
    simp only [hc₀, h1]; exact div_ne_zero one_ne_zero D.hold.ne_zero
  set A := ∑ j ∈ range (n + 1), |c₀ j| with hA
  set B : ℝ := n + 2 * n * A ^ 2 + 2 * n * A ^ 2 * n with hB
  have B0 : 0 ≤ B := by positivity
  obtain ⟨m, hm⟩ := exists_nat_ge (B / η)
  have m0 : (0 : ℝ) < (m : ℝ) + 1 := by positivity
  refine ⟨n + m, longer n m c₀, longer_fades f0 m, longer_top n m c₀ t0, by omega, ?_⟩
  have h1 := longer_price f0.one hA.ge m
  have hm' : B ≤ η * ((m : ℝ) + 1) := by rw [div_le_iff₀ hη] at hm; nlinarith
  push_cast
  refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
  rw [mul_div_assoc', div_le_iff₀ (by positivity)]
  have m1 : (1 : ℝ) ≤ (m : ℝ) + 1 := by have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
                                        linarith
  have h3 : (n : ℝ) * (2 * n * A ^ 2) ≤ (n : ℝ) * (2 * n * A ^ 2) * ((m : ℝ) + 1) := le_mul_of_one_le_right (by positivity) m1
  have h4 := mul_le_mul_of_nonneg_right hm' m0.le
  nlinarith
end Stretch

/-! ### The upper side, unkicked directions -/

section Missed
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {σ : ℕ → St k → Λ → k → ℝ} {r : ℕ} {F : ℝ} {P : Matrix k k ℝ} {m : ℝ}

/-- `P` picks out the paid directions that no kick reaches, at once or later, in the measure of what settling costs; there are `m`. -/
structure Missed (D : Slow s u k O) (P : Matrix k k ℝ) (m : ℝ) : Prop where
  symm : Pᵀ = P
  proj : P * D.E * P = P
  calm : ∀ i o, P *ᵥ (D.H *ᵥ (D.L ^ i *ᵥ D.κ o)) = 0
  many : (D.E * P).trace = m

lemma missed_carry (h : Missed D P m) (d : ℕ → ℝ) (n : ℕ) (o : O) : P *ᵥ (D.H *ᵥ (D.carry d n *ᵥ D.κ o)) = 0 := by
  rw [Slow.carry, sum_mulVec, mulVec_sum, mulVec_sum]
  exact sum_eq_zero fun l _ => by rw [smul_mulVec, mulVec_smul, mulVec_smul, h.calm, smul_zero]

/-- They are dark in the free body that a stretch amounts to, whatever the weights. -/
theorem Missed.dark (h : Missed D P m) {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) : Dark (D.as hc) P m := by
  refine ⟨h.symm, by rw [as_E]; exact h.proj, fun ω => ?_, by rw [as_E]; exact h.many⟩
  change P *ᵥ (D.H *ᵥ D.shook c n ω) = 0
  rw [Slow.shook, mulVec_sum, mulVec_sum]
  exact sum_eq_zero fun j _ => missed_carry h _ _ _

/-- What the kicks tell nothing of lies within the dark directions. -/
lemma dark_within {B : Body k O} {P P' : Matrix k k ℝ} {m m' c : ℝ} (h : Dark B P m) (h' : Dark B P' m') (hc : 0 < c)
    (lit : ∀ x, c * (x ⬝ᵥ B.E *ᵥ x - (B.E *ᵥ x) ⬝ᵥ P *ᵥ (B.E *ᵥ x)) ≤ x ⬝ᵥ B.W *ᵥ x) : P' = P * B.E * P' := by
  refine mulVec_injective (funext fun x => ?_)
  set y := P' *ᵥ x with hy
  have w0 : y ⬝ᵥ B.W *ᵥ y = 0 := by
    rw [W_form, lot, sum_eq_zero fun o _ => by rw [hy, ← move h'.symm, h'.calm, dotProduct_zero]; ring]
  have h1 := lit y
  rw [w0] at h1
  have h2 : y ⬝ᵥ B.E *ᵥ y - (B.E *ᵥ y) ⬝ᵥ P *ᵥ (B.E *ᵥ y) ≤ 0 := by by_contra hn; have := mul_pos hc (not_le.1 hn); linarith
  have h3 : (y - P *ᵥ (B.E *ᵥ y)) ⬝ᵥ B.E *ᵥ (y - P *ᵥ (B.E *ᵥ y)) ≤ 0 := by
    have e1 : (P *ᵥ (B.E *ᵥ y)) ⬝ᵥ B.E *ᵥ y = (B.E *ᵥ y) ⬝ᵥ P *ᵥ (B.E *ᵥ y) := dotProduct_comm _ _
    have e2 : y ⬝ᵥ B.E *ᵥ (P *ᵥ (B.E *ᵥ y)) = (B.E *ᵥ y) ⬝ᵥ P *ᵥ (B.E *ᵥ y) := move B.E_symm _ _
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, dark_sq h.proj h.symm, e1, e2]
    linarith
  have h4 : y - P *ᵥ (B.E *ᵥ y) = 0 := by
    by_contra hne
    have := B.E_pos.dotProduct_mulVec_pos hne
    rw [star_trivial] at this; linarith
  rw [← mulVec_mulVec, ← mulVec_mulVec, ← hy]; exact sub_eq_zero.1 h4

/-- **Every body has its missed directions**, some whole number of them, and any long enough stretch tells of all the others. -/
theorem missed_any (D : Slow s u k O) : ∃ (m : ℕ) (P : Matrix k k ℝ), m ≤ Fintype.card k ∧ Missed D P m ∧ ∀ (r : ℕ) (c : ℕ → ℝ) (hc : ∑ j ∈ range (r + 1), c j = 1), c r ≠ 0 → Fintype.card s ≤ r →
    ∃ b : ℝ, 0 < b ∧ ∀ x, b * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ (D.as hc).W *ᵥ x := by
  obtain ⟨r₀, c₀, f₀, t₀, l₀, -⟩ := long_hold D one_pos
  obtain ⟨m, P, b, hm, hb, hP, lit, -⟩ := every_body (D.as f₀.one)
  have sure : ∀ {r : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range (r + 1), c j = 1) (_ : c r ≠ 0) (_ : Fintype.card s ≤ r) {P : Matrix k k ℝ} {m : ℝ}, Dark (D.as hc) P m → Missed D P m := by
    intro r c hc top long P m hP
    refine ⟨hP.symm, by have := hP.proj; rwa [as_E] at this, fun i o => ?_, by have := hP.many; rwa [as_E] at this⟩
    refine dotProduct_eq_zero _ fun x => ?_
    have w0 : (P *ᵥ x) ⬝ᵥ (D.as hc).W *ᵥ (P *ᵥ x) = 0 := by
      rw [W_form, lot, sum_eq_zero fun o _ => by rw [← move hP.symm, hP.calm, dotProduct_zero]; ring]
    rw [dotProduct_comm, move hP.symm]
    exact reached_along hc top long _ w0 i o
  have hM := sure f₀.one t₀ l₀ hP
  refine ⟨m, P, hm, hM, fun r c hc top long => ?_⟩
  obtain ⟨m', P', b', -, hb', hP', lit', -⟩ := every_body (D.as hc)
  have hM' := sure hc top long hP'
  have e : P = P' := by
    have h1 := dark_within hP (hM'.dark f₀.one) hb lit
    have h2 := dark_within hP' (hM.dark hc) hb' lit'
    rw [as_E] at h1 h2
    have h3 := congrArg transpose h2
    rw [transpose_mul, transpose_mul, hM.symm, hM'.symm, D.E_symm, ← Matrix.mul_assoc] at h3
    rw [h1]; exact h3
  refine ⟨b', hb', fun x => ?_⟩
  have := lit' x
  rw [as_E] at this
  rw [e]; exact this
/-- **The upper side with its constant.** Any agent no worse than the coins by the one price, holding for `r + 1` acts: `3 Y √N` a missed direction, times `√((r + 1) Σ c²)`, and logs. Any mean in the prior, any start. -/
theorem loses_dark [Nonempty k] {c : ℕ → ℝ} (hc : Fades D.H D.L (r + 1) c) (hF : Tame D F) {θ : ℝ} (hθ : 0 < θ) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : (D.as hc.one).Fair fun t h l => D.E *ᵥ σ t h l)
    (hP : Missed D P m) (m0 : 0 ≤ m) (m1 : m ≤ Fintype.card k) {b : ℝ} (hb : 0 < b) (lit : ∀ x, b * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ P *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ (D.as hc.one).W *ᵥ x) (h : St k) (N : ℕ) (q x₀) :
    ∫⁻ w, bel h w * D.lost r σ N 0 0 q x₀ w h ≤ ENNReal.ofReal ((1 + θ) * (3 * D.Y * m * √((r + 1) * (∑ j ∈ range (r + 1), c j ^ 2) * (N + r + 1))) +
      (r + 1) * ((1 + θ) * (4 * (D.Y ^ 2 * ∑ j ∈ range (r + 1), c j ^ 2) * (Fintype.card k - m) / b) + 9 / 8 * (1 + 1 / θ) * Fintype.card k * F * sizes (D.as hc.one) h) * (1 + Real.log (N + 1))) := by
  set T := D.as hc.one with hT
  have hY := D.hY
  set ν := ∑ j ∈ range (r + 1), c j ^ 2 with hν
  have ν0 : 0 ≤ ν := sum_nonneg fun _ _ => sq_nonneg _
  have eY : T.Y = √ν * D.Y := rfl
  have eY2 : T.Y ^ 2 = D.Y ^ 2 * ν := by rw [eY, mul_pow, Real.sq_sqrt ν0]; ring
  have hM := mild_stretch hF hc.one
  set M : ℕ := N / (r + 1) + 1 with hMd
  have hN : N ≤ M * (r + 1) := by have := Nat.lt_div_mul_add (a := N) (Nat.succ_pos r); rw [hMd, Nat.add_mul, one_mul]; exact this.le
  have up := loses_any (D := D) (r := r) (σ := σ) hc (R := fun t w => ENNReal.ofReal (owes T θ F (t + 1) w)) (fun t => owes_meas _ _ _) (fun t h => by
    have := act2 (D := T) hM hθ h t
    rwa [hT, as_E, ← hT] at this) hσ hf M 0 q x₀ h
  simp only [Nat.cast_zero, zero_div, zero_mul, ENNReal.ofReal_zero, zero_add] at up
  have cl := owes_dark (D := T) hM hθ (hP.dark hc.one) hb m0 m1 (fun x => by have := lit x; rwa [hT, as_E]) h M
  refine (lintegral_mono fun w => mul_le_mul_right (lost_mono hN 0 0 q x₀ w h) _).trans (up.trans ((mul_le_mul_right cl _).trans ?_))
  have S0 := sizes_nn (D := T) h
  have hTY := T.hY
  have F0 : 0 ≤ F := by linarith [hF.1]
  have dm : 0 ≤ (Fintype.card k : ℝ) - m := by linarith
  have lM : 1 + Real.log M ≤ 1 + Real.log (N + 1) := by
    have : (M : ℝ) ≤ N + 1 := by rw [hMd]; push_cast; gcongr; exact_mod_cast Nat.div_le_self N (r + 1)
    have hM0 : (0 : ℝ) < M := by rw [hMd]; push_cast; positivity
    linarith [Real.log_le_log hM0 this]
  have lM0 : 0 ≤ 1 + Real.log M := by have := Real.log_natCast_nonneg M; linarith
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h1 : (r + 1 : ℝ) * M ≤ N + r + 1 := by
    have : (r + 1) * M ≤ N + r + 1 := by rw [hMd, mul_add, mul_one]; have := Nat.mul_div_le N (r + 1); omega
    exact_mod_cast this
  have h2 : (r + 1 : ℝ) * (√ν * √M) ≤ √((r + 1) * ν * (N + r + 1)) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [mul_pow, mul_pow, Real.sq_sqrt ν0, Real.sq_sqrt (Nat.cast_nonneg _)]
    calc _ = (r + 1) * ν * ((r + 1) * M) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)
  rw [eY2, eY]; push_cast
  have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (1 + θ) * (3 * D.Y * m))
  have h4 := mul_le_mul_of_nonneg_left lM (by positivity : 0 ≤ (r + 1) * ((1 + θ) * (4 * (D.Y ^ 2 * ν) * (Fintype.card k - m) / b) + 9 / 8 * (1 + 1 / θ) * Fintype.card k * F * sizes T h))
  calc _ = (1 + θ) * (3 * D.Y * m) * ((r + 1) * (√ν * √M)) + (r + 1) * ((1 + θ) * (4 * (D.Y ^ 2 * ν) * (Fintype.card k - m) / b) + 9 / 8 * (1 + 1 / θ) * Fintype.card k * F * sizes T h) * (1 + Real.log M) := by ring
    _ ≤ _ := by linarith
end Missed

/-! ### Any agent on any record -/

section Filter
variable {k O : Type*} [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] {D : Body k O}

/-- The filter is what is believed, for anything that comes after. -/
lemma bayes_any {f : (k → ℝ) → ℝ → ℝ≥0∞} (hf : Measurable fun p : (k → ℝ) × ℝ => f p.1 p.2) (h : St k) (z : k → ℝ) :
    ∫⁻ w, bel h w * ∫⁻ y, nrm D.Y (z ⬝ᵥ w) y * f w y = ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * f w y := by
  have key : ∀ w y, bel h w * nrm D.Y (z ⬝ᵥ w) y = ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * bel (D.nx h z y) w := fun w y => by
    simp only [bel, nrm, D.nx_spr]
    rw [← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (normal_nonneg _ _ _), Belief.normal_step D.v_pos (spr_pos h)]
    rfl
  have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm D.Y (z ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  have m3 : ∀ y, Measurable fun w => f w y := fun y => hf.comp (measurable_id.prodMk measurable_const)
  have m4 : ∀ w, Measurable fun y => f w y := fun w => hf.comp (measurable_const.prodMk measurable_id)
  calc _ = ∫⁻ w, ∫⁻ y, bel h w * (nrm D.Y (z ⬝ᵥ w) y * f w y) := lintegral_congr fun w => (lintegral_const_mul _ ((Body.nrm_meas _ _).mul (m4 w))).symm
    _ = ∫⁻ y, ∫⁻ w, bel h w * (nrm D.Y (z ⬝ᵥ w) y * f w y) := lintegral_lintegral_swap (((bel_meas h).comp measurable_fst).mul (m1.mul hf)).aemeasurable
    _ = _ := lintegral_congr fun y => by
      have h1 : Measurable fun w => bel (D.nx h z y) w * f w y := (bel_meas _).mul (m3 _)
      rw [← lintegral_const_mul _ h1]
      exact lintegral_congr fun w => by rw [← mul_assoc, key, mul_assoc]

/-- What an act leaves known along `v`, the other way about. -/
lemma known_step (h : St k) (v z : k → ℝ) (y : ℝ) : v ⬝ᵥ (spr (D.nx h z y))⁻¹ *ᵥ v = v ⬝ᵥ (spr h)⁻¹ *ᵥ v + (v ⬝ᵥ z) ^ 2 / D.Y ^ 2 := by
  rw [D.nx_spr, Belief.stepP_inv D.v_pos (spr_pos h), add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, vecMulVec_mulVec, dotProduct_smul, smul_eq_mul]
  simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm z v]; ring

end Filter

section Floor
variable {s u k O L R : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L] [MeasurableSpace R] {D : Slow s u k O}

/-- The place an act comes to. -/
noncomputable def come (D : Slow s u k O) (x : s → ℝ) (a : u → ℝ) (o : O) : s → ℝ := D.A *ᵥ x + D.B *ᵥ a + D.κ o

/-- **What any agent loses that keeps any record `R` and acts on it as it likes**, by lots if it likes: the act `a` is any, not the settled rule's for some `q`. `nx`: how the record goes on, from the lots drawn, the whole place come to, and the pay seen. -/
noncomputable def lostR (D : Slow s u k O) (nx : R → L → (s → ℝ) → ℝ → R) (σ : ℕ → R → L → u → ℝ) : ℕ → ℕ → (s → ℝ) → (k → ℝ) → R → ℝ≥0∞
  | 0, _, _, _, _ => 0
  | n + 1, t, x, w, r => mid fun l => ENNReal.ofReal (D.lacks w x (σ t r l)) + mid fun o => ∫⁻ y, nrm D.Y (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y)

/-- A record that the belief can be read off. -/
structure Keeps (D : Slow s u k O) (nx : R → L → (s → ℝ) → ℝ → R) (b : R → St k) (σ : ℕ → R → L → u → ℝ) : Prop where
  mn : ∀ l, Measurable fun p : R × (s → ℝ) × ℝ => nx p.1 l p.2.1 p.2.2
  ms : ∀ t l, Measurable fun r => σ t r l
  goes : ∀ r l x y, b (nx r l x y) = D.eye.nx (b r) (D.H *ᵥ x) y

variable {nx : R → L → (s → ℝ) → ℝ → R} {b : R → St k} {σ : ℕ → R → L → u → ℝ}

lemma act_meas {X : Type*} [MeasurableSpace X] {w : X → k → ℝ} {x : X → s → ℝ} (hw : Measurable w) (hx : Measurable x) : Measurable fun p => D.act (w p) (x p) :=
  (meas_mulVec measurable_const hw).sub (meas_mulVec measurable_const hx)

lemma lacks_meas {X : Type*} [MeasurableSpace X] {w : X → k → ℝ} {x : X → s → ℝ} {a : X → u → ℝ} (hw : Measurable w) (hx : Measurable x) (ha : Measurable a) : Measurable fun p => ENNReal.ofReal (D.lacks (w p) (x p) (a p)) := by
  have h1 := ha.sub (act_meas (D := D) hw hx)
  exact ((meas_dot h1 (meas_mulVec measurable_const h1)).div_const 2).ennreal_ofReal

lemma come_meas {X : Type*} [MeasurableSpace X] {x : X → s → ℝ} {a : X → u → ℝ} (hx : Measurable x) (ha : Measurable a) (o : O) : Measurable fun p => come D (x p) (a p) o :=
  ((meas_mulVec measurable_const hx).add (meas_mulVec measurable_const ha)).add_const _

universe v in
lemma lostR_meas (K : Keeps D nx b σ) (n) : ∀ (t : ℕ) {X : Type v} [MeasurableSpace X] {x : X → s → ℝ} {w : X → k → ℝ} {r : X → R}, Measurable x → Measurable w → Measurable r → Measurable fun p => lostR D nx σ n t (x p) (w p) (r p) := by
  induction n with
  | zero => intros; exact measurable_const
  | succ n ih =>
    intro t X _ x w r hx hw hr
    simp only [lostR]
    refine mid_meas fun l => ?_
    have ha : Measurable fun p => σ t (r p) l := (K.ms t l).comp hr
    refine (lacks_meas hw hx ha).add (mid_meas fun o => ?_)
    have hc := come_meas (D := D) hx ha o
    have hz : Measurable fun p => D.H *ᵥ come D (x p) (σ t (r p) l) o := meas_mulVec measurable_const hc
    refine Measurable.lintegral_prod_right' (f := fun q : X × ℝ => nrm D.Y (D.H *ᵥ come D (x q.1) (σ t (r q.1) l) o ⬝ᵥ w q.1) q.2 * lostR D nx σ n (t + 1) (come D (x q.1) (σ t (r q.1) l) o) (w q.1) (nx (r q.1) l (come D (x q.1) (σ t (r q.1) l) o) q.2)) ?_
    refine Measurable.mul (meas_normal (meas_dot (hz.comp measurable_fst) (hw.comp measurable_fst)) measurable_const measurable_snd).ennreal_ofReal ?_
    exact ih (t + 1) (hc.comp measurable_fst) (hw.comp measurable_fst) ((K.mn l).comp ((hr.comp measurable_fst).prodMk ((hc.comp measurable_fst).prodMk measurable_snd)))

/-- One act, by what is believed. -/
lemma lostR_mean (K : Keeps D nx b σ) (n t x r) : ∫⁻ w, bel (b r) w * lostR D nx σ (n + 1) t x w r =
    mid fun l => (∫⁻ w, bel (b r) w * ENNReal.ofReal (D.lacks w x (σ t r l))) + mid fun o => ∫⁻ y, ENNReal.ofReal (Belief.normal (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ (b r).1) (Belief.spread (D.Y ^ 2) (spr (b r)) (D.H *ᵥ come D x (σ t r l) o)) y) * ∫⁻ w, bel (b (nx r l (come D x (σ t r l) o) y)) w * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y) := by
  have mf : ∀ l o, Measurable fun p : (k → ℝ) × ℝ => lostR D nx σ n (t + 1) (come D x (σ t r l) o) p.1 (nx r l (come D x (σ t r l) o) p.2) := fun l o =>
    lostR_meas K n (t + 1) measurable_const measurable_fst ((K.mn l).comp (measurable_const.prodMk (measurable_const.prodMk measurable_snd)))
  have m0 : ∀ l o, Measurable fun w => ∫⁻ y, nrm D.Y (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y) := fun l o => by
    refine Measurable.lintegral_prod_right' (f := fun q : (k → ℝ) × ℝ => nrm D.Y (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ q.1) q.2 * lostR D nx σ n (t + 1) (come D x (σ t r l) o) q.1 (nx r l (come D x (σ t r l) o) q.2)) ?_
    exact (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal.mul (mf l o)
  have m1 : ∀ l, Measurable fun w => bel (b r) w * ENNReal.ofReal (D.lacks w x (σ t r l)) := fun l => (bel_meas _).mul (lacks_meas measurable_id measurable_const measurable_const)
  have m2 : ∀ l o, Measurable fun w => bel (b r) w * ∫⁻ y, nrm D.Y (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y) := fun l o => (bel_meas _).mul (m0 l o)
  simp only [lostR, ← mid_mul, mul_add]
  have m3 : ∀ l, Measurable fun w => bel (b r) w * ENNReal.ofReal (D.lacks w x (σ t r l)) + mid fun o => bel (b r) w * ∫⁻ y, nrm D.Y (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y) := fun l => (m1 l).add (mid_meas (m2 l))
  rw [mid_int _ m3]
  congr 1; funext l
  rw [lintegral_add_left (m1 l), mid_int _ (m2 l)]
  congr 2; funext o
  have h1 := bayes_any (D := D.eye) (f := fun w y => lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y)) (mf l o) (b r) (D.H *ᵥ come D x (σ t r l) o)
  refine h1.trans ?_
  simp only [K.goes]; rfl

/-- What is unknown costs, whatever the act. -/
lemma lacks_mean (h : St k) (x : s → ℝ) (a : u → ℝ) : ENNReal.ofReal ((D.E * spr h).trace / 2) ≤ ∫⁻ w, bel h w * ENNReal.ofReal (D.lacks w x a) := by
  have eE : D.eye.E = D.E := by change D.E⁻¹⁻¹ = D.E; exact nonsing_inv_nonsing_inv _ D.E_unit
  set c := a + D.K *ᵥ x with hc
  set q := D.E⁻¹ *ᵥ (D.Gᵀ *ᵥ (D.M *ᵥ c)) with hq
  have pt : ∀ w, D.eye.short w (D.E *ᵥ q) ≤ D.lacks w x a := fun w => by
    have e1 : D.eye.short w (D.E *ᵥ q) = (q - w) ⬝ᵥ D.E *ᵥ (q - w) / 2 := by
      rw [Body.short, eE, ← mulVec_sub]
      change D.E *ᵥ (q - w) ⬝ᵥ D.E⁻¹ *ᵥ D.E *ᵥ (q - w) / 2 = _
      rw [mulVec_mulVec _ D.E⁻¹, nonsing_inv_mul _ D.E_unit, one_mulVec, dotProduct_comm]
    have e2 : a - D.act w x = (c - D.G *ᵥ q) + D.G *ᵥ (q - w) := by rw [Slow.act, hc, mulVec_sub]; abel
    have e3 : ∀ y, (D.G *ᵥ y) ⬝ᵥ D.M *ᵥ (c - D.G *ᵥ q) = 0 := fun y => by
      have h1 : D.Gᵀ *ᵥ (D.M *ᵥ (D.G *ᵥ q)) = D.Gᵀ *ᵥ (D.M *ᵥ c) := by
        have : D.Gᵀ *ᵥ (D.M *ᵥ (D.G *ᵥ q)) = D.E *ᵥ q := by rw [mulVec_mulVec, mulVec_mulVec]; rfl
        rw [this, hq, mulVec_mulVec, mul_nonsing_inv _ D.E_unit, one_mulVec]
      have h2 : (D.G *ᵥ y) ⬝ᵥ D.M *ᵥ (c - D.G *ᵥ q) = y ⬝ᵥ D.Gᵀ *ᵥ (D.M *ᵥ (c - D.G *ᵥ q)) := by rw [dotProduct_mulVec y, vecMul_transpose]
      rw [h2, mulVec_sub, mulVec_sub, h1, sub_self, dotProduct_zero]
    have e4 : (c - D.G *ᵥ q) ⬝ᵥ D.M *ᵥ (D.G *ᵥ (q - w)) = 0 := by rw [symm_form D.hM]; exact e3 _
    have e5 : (D.G *ᵥ (q - w)) ⬝ᵥ D.M *ᵥ (D.G *ᵥ (q - w)) = (q - w) ⬝ᵥ D.E *ᵥ (q - w) := by
      rw [Slow.E, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec (q - w) D.Gᵀ, vecMul_transpose]
    have := form_nonneg D.hM (c - D.G *ᵥ q)
    rw [e1, Slow.lacks, e2, mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, e3, e4, e5]
    linarith
  calc _ ≤ ENNReal.ofReal (D.eye.short h.1 (D.E *ᵥ q) + (D.eye.E * spr h).trace / 2) := ENNReal.ofReal_le_ofReal (by rw [eE]; exact le_add_of_nonneg_left (short_nn _ _))
    _ = _ := (Body.short_mean (D := D.eye) h (D.E *ᵥ q)).symm
    _ ≤ _ := lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (pt w)) _

/-- Where strays alone lead, beside the best place's own way. -/
noncomputable def drive (D : Slow s u k O) (z : s → ℝ) (e : u → ℝ) : s → ℝ := D.L *ᵥ z + D.B *ᵥ e

lemma come_rest (x : s → ℝ) (w : k → ℝ) (a : u → ℝ) (o : O) (z : s → ℝ) : come D x a o - D.rest w - drive D z (a - D.act w x) = D.L *ᵥ (x - D.rest w - z) + D.κ o := by
  have h1 := D.rest_stays w
  have h2 : D.L *ᵥ x = D.A *ᵥ x - D.B *ᵥ (D.K *ᵥ x) := by rw [Slow.L, sub_mulVec, mulVec_mulVec]
  nth_rw 1 [← h1]
  rw [come, drive, Slow.act]; simp only [mulVec_sub, h2]; abel

lemma drive_meas {X : Type*} [MeasurableSpace X] {z : X → s → ℝ} {e : X → u → ℝ} (hz : Measurable z) (he : Measurable e) : Measurable fun p => drive D (z p) (e p) :=
  (meas_mulVec measurable_const hz).add (meas_mulVec measurable_const he)

lemma bel_add (h : St k) {F G : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) : (∫⁻ w, bel h w * F w) + ∫⁻ w, bel h w * G w = ∫⁻ w, bel h w * (F w + G w) := by
  have m : Measurable fun w => bel h w * F w := (bel_meas h).mul hF
  rw [← lintegral_add_left m]; simp only [mul_add]
lemma bel_mul (h : St k) (a : ℝ≥0∞) {F : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) : a * (∫⁻ w, bel h w * F w) = ∫⁻ w, bel h w * (a * F w) := by
  rw [← int_mul _ (bel_meas h) hF]; simp only [mul_left_comm a]

/-- **A floor for any agent on any record, along the closed loop.** `v i w` are questions put to it that hang on the world; they are of paid directions the best place doesn't tell of (`still`) nor any kick, at once or later (`deaf`). `V` is what the place strayed to may yet tell without another stray, `Q` what is still owed for: an act tells no more than it lets off `V`, and `ρ` times what it loses (`hear`). `G`: when that is asked. -/
theorem floor_path (K : Keeps D nx b σ) {g : k → k → ℝ} (hg : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) {v : k → (k → ℝ) → k → ℝ} (mv : ∀ i, Measurable (v i))
    (still : ∀ i w, v i w ⬝ᵥ D.E *ᵥ w = 0) (deaf : ∀ i w j o, v i w ⬝ᵥ D.H *ᵥ (D.L ^ j *ᵥ D.κ o) = 0)
    {G : ℕ → ℕ → R → (s → ℝ) → Prop} {V : R → (k → ℝ) → (s → ℝ) → ℝ} {Q : R → (k → ℝ) → ℝ} (V0 : ∀ r w z, 0 ≤ V r w z) (Q0 : ∀ r w, 0 ≤ Q r w)
    (mV : ∀ r {ζ : (k → ℝ) → s → ℝ}, Measurable ζ → Measurable fun w => V r w (ζ w)) (mQ : ∀ r, Measurable (Q r)) (fin : ∀ r h, ∫⁻ w, bel h w * ENNReal.ofReal (Q r w) ≠ ⊤)
    (same : ∀ r l x y, V (nx r l x y) = V (nx r l x 0) ∧ Q (nx r l x y) = Q (nx r l x 0)) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (ends : ∀ t r x w z, G 0 t r x → Q r w ≤ V r w z) (goes : ∀ n t r x l o y, G (n + 1) t r x → G n (t + 1) (nx r l (come D x (σ t r l) o) y) (come D x (σ t r l) o))
    (hear : ∀ n t r x l o w z, G (n + 1) t r x → ∑ i, (v i w ⬝ᵥ D.H *ᵥ drive D z (σ t r l - D.act w x)) ^ 2 + V (nx r l (come D x (σ t r l) o) 0) w (drive D z (σ t r l - D.act w x)) + Q r w ≤ V r w z + Q (nx r l (come D x (σ t r l) o) 0) w + ρ * D.lacks w x (σ t r l))
    {q : ℕ → ℝ} {C : ℝ} (q0 : ∀ t, 0 ≤ q t) (C0 : 0 ≤ C) (hC : ∀ t n, ∑ i ∈ range n, q (t + 1 + i) ^ 2 ≤ 2 * D.Y ^ 2 * C) (n) :
    ∀ t r x {ζ : (k → ℝ) → s → ℝ}, Measurable ζ → (∀ i w j, v i w ⬝ᵥ D.H *ᵥ (D.L ^ j *ᵥ (x - D.rest w - ζ w)) = 0) → G n t r x →
      ENNReal.ofReal (∑ i ∈ range n, q (t + i)) * (∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) + ENNReal.ofReal C * (∫⁻ w, bel (b r) w * ENNReal.ofReal (Q r w)) ≤
      ENNReal.ofReal (1 + C * ρ) * (∫⁻ w, bel (b r) w * lostR D nx σ n t x w r) + ENNReal.ofReal ((∑ i ∈ range n, q (t + i) ^ 2) / 2) * (∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr (b r))⁻¹ *ᵥ v i w)) + ENNReal.ofReal C * ∫⁻ w, bel (b r) w * ENNReal.ofReal (V r w (ζ w)) := by
  have hv : 0 < D.Y ^ 2 := by have := D.hY; positivity
  have mk : ∀ P : Matrix k k ℝ, Measurable fun w => ∑ i, v i w ⬝ᵥ P *ᵥ v i w := fun P => Finset.measurable_sum _ fun i _ => meas_dot (mv i) (meas_mulVec measurable_const (mv i))
  have mg : Measurable fun w => ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) := (Finset.measurable_sum _ fun i _ => meas_dot measurable_const (mv i)).ennreal_ofReal
  induction n with
  | zero =>
    intro t r x ζ _ _ hG
    simp only [sum_range_zero, ENNReal.ofReal_zero, zero_mul, zero_add, zero_div, add_zero]
    refine le_trans ?_ le_add_self
    exact mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (ends t r x w _ hG)) _) _
  | succ n ih =>
    intro t r x ζ mζ inv hG
    set h := b r with hh
    set S := ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w) with hS
    set Kn := ∫⁻ w, bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w) with hKn
    have k0 : ∀ w, 0 ≤ ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w := fun w => sum_nonneg fun i _ => form_nonneg (spr_pos h).inv _
    -- one act: what is unknown is no less than any question says
    have tr0 : 0 ≤ (D.E * spr h).trace := by rw [hg]; exact sum_nonneg fun i _ => form_nonneg (spr_pos h) _
    have one : ∀ l, ENNReal.ofReal (q t) * S ≤ (∫⁻ w, bel h w * ENNReal.ofReal (D.lacks w x (σ t r l))) + ENNReal.ofReal (q t ^ 2 / 2) * Kn := fun l => by
      have h1 : ∀ w, ENNReal.ofReal (q t) * (bel h w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) ≤ ENNReal.ofReal ((D.E * spr h).trace / 2) * bel h w + ENNReal.ofReal (q t ^ 2 / 2) * (bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w)) := fun w => by
        have h2 : q t * ∑ i, g i ⬝ᵥ v i w ≤ (D.E * spr h).trace / 2 + q t ^ 2 / 2 * ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w := by
          rw [hg, mul_sum, mul_sum, sum_div, ← sum_add_distrib]
          refine sum_le_sum fun i _ => ?_
          have h3 := upto (spr_pos h).inv (g i) (q t • v i w)
          rw [nonsing_inv_nonsing_inv _ (spr_pos h).det_pos.ne'.isUnit, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct] at h3
          simp only [smul_eq_mul] at h3; linarith
        have h4 := ENNReal.ofReal_le_ofReal h2
        rw [ENNReal.ofReal_mul (q0 t), ENNReal.ofReal_add (by positivity) (mul_nonneg (by positivity) (k0 w)), ENNReal.ofReal_mul (by positivity)] at h4
        calc _ = bel h w * (ENNReal.ofReal (q t) * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) := by ring
          _ ≤ bel h w * _ := mul_le_mul_right h4 _
          _ = _ := by ring
      have h5 := lintegral_mono (μ := volume) h1
      rw [int_mul _ (bel_meas h) mg, lintegral_add_left ((bel_meas h).const_mul _), lintegral_const_mul _ (bel_meas h), bel_one, mul_one, int_mul _ (bel_meas h) (mk _).ennreal_ofReal] at h5
      exact h5.trans (add_le_add (lacks_mean h x _) le_rfl)
    rw [lostR_mean K]
    set Lo : L → O → ℝ≥0∞ := fun l o => ∫⁻ y, ENNReal.ofReal (Belief.normal (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ (b r).1) (Belief.spread (D.Y ^ 2) (spr (b r)) (D.H *ᵥ come D x (σ t r l) o)) y) * ∫⁻ w, bel (b (nx r l (come D x (σ t r l) o) y)) w * lostR D nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y) with hLo
    set sh : L → ℝ≥0∞ := fun l => ∫⁻ w, bel h w * ENNReal.ofReal (D.lacks w x (σ t r l)) with hsh
    set a := ENNReal.ofReal ((∑ i ∈ range n, q (t + 1 + i) ^ 2) / 2) with ha
    set F := ENNReal.ofReal (1 + C * ρ) with hF
    set c := ENNReal.ofReal C with hc
    set Sl := ENNReal.ofReal (∑ i ∈ range n, q (t + 1 + i)) with hSl
    -- later acts, and this one
    have after : ∀ l o, Sl * S + c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r w)) ≤ F * Lo l o + a * Kn + ENNReal.ofReal (C * ρ) * sh l + c * ∫⁻ w, bel h w * ENNReal.ofReal (V r w (ζ w)) := fun l o => by
      set x' := come D x (σ t r l) o with hx'
      set z := D.H *ᵥ x' with hz
      set ζ' : (k → ℝ) → s → ℝ := fun w => drive D (ζ w) (σ t r l - D.act w x) with hζ'
      have mζ' : Measurable ζ' := drive_meas mζ ((act_meas measurable_id measurable_const).const_sub _)
      have inv' : ∀ i w j, v i w ⬝ᵥ D.H *ᵥ (D.L ^ j *ᵥ (x' - D.rest w - ζ' w)) = 0 := fun i w j => by
        rw [hx', hζ', come_rest, mulVec_add, mulVec_add, dotProduct_add, deaf, add_zero, mulVec_mulVec _ (D.L ^ j) D.L, ← pow_succ]; exact inv i w (j + 1)
      have reads : ∀ i w, v i w ⬝ᵥ z = v i w ⬝ᵥ D.H *ᵥ ζ' w := fun i w => by
        have h1 := inv' i w 0
        rw [pow_zero, one_mulVec, mulVec_sub, mulVec_sub, D.rest_paid, dotProduct_sub, dotProduct_sub, still] at h1
        rw [hz]; linarith
      set r' := nx r l x' 0 with hr'
      set p : ℝ → ℝ≥0∞ := fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) with hp
      have mp : Measurable p := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have e1 : ∀ {G : (k → ℝ) → ℝ≥0∞}, Measurable G → ∫⁻ y, p y * ∫⁻ w, bel (D.eye.nx h z y) w * G w = ∫⁻ w, bel h w * G w := fun hG => stays (D := D.eye) hG h z
      have mVr := (mV r' mζ').ennreal_ofReal
      have mQr := (mQ r').ennreal_ofReal
      have mK' : Measurable fun w => ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2) := ((mk _).add ((Finset.measurable_sum _ fun i _ => (meas_dot (mv i) measurable_const).pow_const 2).div_const _)).ennreal_ofReal
      have h1 : ∀ y, p y * (Sl * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) + p y * (c * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (Q r' w)) ≤ p y * (F * ∫⁻ w, bel (b (nx r l x' y)) w * lostR D nx σ n (t + 1) x' w (nx r l x' y)) + (p y * (a * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2)) + p y * (c * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (V r' w (ζ' w)))) := fun y => by
        rw [← mul_add, ← mul_add, ← mul_add]
        refine mul_le_mul_right ?_ _
        have h2 := ih (t + 1) (nx r l x' y) x' mζ' inv' (goes n t r x l o y hG)
        rw [K.goes, (same r l x' y).1, (same r l x' y).2] at h2
        have e2 : ∀ w, ∑ i, v i w ⬝ᵥ (spr (D.eye.nx h z y))⁻¹ *ᵥ v i w = ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2 := fun w => by
          rw [sum_div, ← sum_add_distrib]; exact sum_congr rfl fun i _ => known_step (D := D.eye) h _ z y
        simp only [← hh, ← hz] at h2
        simp only [e2] at h2
        rw [K.goes, ← hh, ← hz, ← add_assoc]; exact h2
      have h3 := lintegral_mono (μ := volume) h1
      have mb : ∀ {G : (k → ℝ) → ℝ≥0∞}, Measurable G → Measurable fun y => ∫⁻ w, bel (D.eye.nx h z y) w * G w := fun {G} hG => by
        refine Measurable.lintegral_prod_right' (f := fun q : ℝ × (k → ℝ) => bel (D.eye.nx h z q.1) q.2 * G q.2) ?_
        have hs : ∀ y, spr (D.eye.nx h z y) = Belief.stepP (D.Y ^ 2) z (spr h) := fun y => D.eye.nx_spr h z y
        refine Measurable.mul ?_ (hG.comp measurable_snd)
        have hm : Measurable fun q : ℝ × (k → ℝ) => q.2 - (D.eye.nx h z q.1).1 := measurable_snd.sub ((Body.nx_along (D := D.eye) h z).fst.comp measurable_fst)
        simp only [bel, hs]
        unfold Belief.normalVec Belief.energy
        exact (((meas_dot hm (meas_mulVec measurable_const hm)).neg.div_const 2).exp.const_mul _).ennreal_ofReal
      have mr : Measurable fun y => p y * (a * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + (∑ i, (v i w ⬝ᵥ z) ^ 2) / D.Y ^ 2)) := mp.mul ((mb mK').const_mul _)
      have mq : Measurable fun y => p y * (c * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (V r' w (ζ' w))) := mp.mul ((mb mVr).const_mul _)
      have mS : Measurable fun y => p y * (Sl * ∫⁻ w, bel (D.eye.nx h z y) w * ENNReal.ofReal (∑ i, g i ⬝ᵥ v i w)) := mp.mul ((mb mg).const_mul _)
      rw [int_add mr mq, lintegral_add_left mS] at h3
      simp only [mul_left_comm (p _)] at h3
      rw [int_mul _ mp (mb mg), e1 mg, int_mul _ mp (mb mQr), e1 mQr, int_mul _ mp (mb mK'), e1 mK', int_mul _ mp (mb mVr), e1 mVr, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top] at h3
      -- what this act tells
      set T : (k → ℝ) → ℝ := fun w => ∑ i, (v i w ⬝ᵥ z) ^ 2 with hT
      have T0 : ∀ w, 0 ≤ T w := fun w => sum_nonneg fun i _ => sq_nonneg _
      have mT : Measurable T := Finset.measurable_sum _ fun i _ => (meas_dot (mv i) measurable_const).pow_const 2
      have xs : ((∑ i ∈ range n, q (t + 1 + i) ^ 2) / 2) / D.Y ^ 2 ≤ C := by rw [div_le_iff₀ hv]; linarith [hC t n]
      set X := (∑ i ∈ range n, q (t + 1 + i) ^ 2) / 2 with hX
      have X0 : 0 ≤ X := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) zero_le_two
      have told : a * (∫⁻ w, bel h w * ENNReal.ofReal (∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + T w / D.Y ^ 2)) ≤ a * Kn + c * ∫⁻ w, bel h w * ENNReal.ofReal (T w) := by
        rw [hKn, bel_mul h _ mK', bel_mul h _ (mk _).ennreal_ofReal, bel_mul h _ mT.ennreal_ofReal, bel_add h ((mk _).ennreal_ofReal.const_mul _)]
        refine lintegral_mono fun w => mul_le_mul_right ?_ _
        rw [ha, hc, ← ENNReal.ofReal_mul X0, ← ENNReal.ofReal_mul X0, ← ENNReal.ofReal_mul C0, ← ENNReal.ofReal_add (mul_nonneg X0 (k0 w)) (mul_nonneg C0 (T0 w))]
        refine ENNReal.ofReal_le_ofReal ?_
        have := mul_le_mul_of_nonneg_right xs (T0 w)
        calc _ = X * ∑ i, v i w ⬝ᵥ (spr h)⁻¹ *ᵥ v i w + X / D.Y ^ 2 * T w := by ring
          _ ≤ _ := by linarith
      have mL : Measurable fun w => ENNReal.ofReal (D.lacks w x (σ t r l)) := lacks_meas measurable_id measurable_const measurable_const
      have mVz := (mV r mζ).ennreal_ofReal
      have mQz := (mQ r).ennreal_ofReal
      have ledger : c * (∫⁻ w, bel h w * ENNReal.ofReal (T w)) + c * (∫⁻ w, bel h w * ENNReal.ofReal (V r' w (ζ' w))) + c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r w)) ≤
          c * (∫⁻ w, bel h w * ENNReal.ofReal (V r w (ζ w))) + c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r' w)) + ENNReal.ofReal (C * ρ) * sh l := by
        rw [ENNReal.ofReal_mul C0, mul_assoc, ← mul_add, ← mul_add, ← mul_add, ← mul_add]
        refine mul_le_mul_right ?_ _
        have s1 : Measurable fun w => ENNReal.ofReal (T w) + ENNReal.ofReal (V r' w (ζ' w)) := mT.ennreal_ofReal.add mVr
        have s2 : Measurable fun w => ENNReal.ofReal (V r w (ζ w)) + ENNReal.ofReal (Q r' w) := mVz.add mQr
        rw [bel_mul h _ mL, bel_add h mT.ennreal_ofReal, bel_add h s1, bel_add h mVz, bel_add h s2]
        refine lintegral_mono fun w => mul_le_mul_right ?_ _
        have l0 : 0 ≤ D.lacks w x (σ t r l) := div_nonneg (form_nonneg D.hM _) zero_le_two
        rw [← ENNReal.ofReal_mul hρ, ← ENNReal.ofReal_add (T0 w) (V0 _ _ _), ← ENNReal.ofReal_add (add_nonneg (T0 w) (V0 _ _ _)) (Q0 _ _), ← ENNReal.ofReal_add (V0 _ _ _) (Q0 _ _), ← ENNReal.ofReal_add (add_nonneg (V0 _ _ _) (Q0 _ _)) (mul_nonneg hρ l0)]
        refine ENNReal.ofReal_le_ofReal ?_
        have e : T w = ∑ i, (v i w ⬝ᵥ D.H *ᵥ ζ' w) ^ 2 := sum_congr rfl fun i _ => by rw [reads]
        rw [e]; exact hear n t r x l o w (ζ w) hG
      have h4 := h3.trans (add_le_add le_rfl (add_le_add told le_rfl))
      have fQ : c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r' w)) ≠ ⊤ := ENNReal.mul_ne_top ENNReal.ofReal_ne_top (fin r' h)
      refine (ENNReal.add_le_add_iff_right fQ).1 ?_
      calc _ = (Sl * S + c * ∫⁻ w, bel h w * ENNReal.ofReal (Q r' w)) + c * ∫⁻ w, bel h w * ENNReal.ofReal (Q r w) := by ring
        _ ≤ _ := add_le_add h4 le_rfl
        _ = F * Lo l o + a * Kn + (c * (∫⁻ w, bel h w * ENNReal.ofReal (T w)) + c * (∫⁻ w, bel h w * ENNReal.ofReal (V r' w (ζ' w))) + c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r w))) := by simp only [hLo, hh]; ring
        _ ≤ _ := add_le_add le_rfl ledger
        _ = _ := by ring
    have each : ∀ l, ENNReal.ofReal (∑ i ∈ range (n + 1), q (t + i)) * S + c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r w)) ≤ F * (sh l + mid (Lo l)) + ENNReal.ofReal ((∑ i ∈ range (n + 1), q (t + i) ^ 2) / 2) * Kn + c * ∫⁻ w, bel h w * ENNReal.ofReal (V r w (ζ w)) := fun l => by
      have h1 := mid_mono (after l)
      rw [mid_const, mid_add, mid_const, mid_add, mid_const, mid_add, mid_const, mid_mul] at h1
      have h2 := add_le_add h1 (one l)
      have sh' : ∀ f : ℕ → ℝ, ∑ i ∈ range (n + 1), f (t + i) = ∑ i ∈ range n, f (t + 1 + i) + f t := fun f => by
        rw [sum_range_succ', add_zero]; congr 1; exact sum_congr rfl fun i _ => by rw [show t + (i + 1) = t + 1 + i by ring]
      rw [sh' q, sh' (fun i => q i ^ 2), add_div, ENNReal.ofReal_add (sum_nonneg fun i _ => q0 _) (q0 t), ENNReal.ofReal_add (div_nonneg (sum_nonneg fun i _ => sq_nonneg _) zero_le_two) (by positivity), add_mul]
      calc _ = Sl * S + c * (∫⁻ w, bel h w * ENNReal.ofReal (Q r w)) + ENNReal.ofReal (q t) * S := by ring
        _ ≤ _ := h2
        _ = _ := by
          have eF : F = 1 + ENNReal.ofReal (C * ρ) := by rw [hF, ENNReal.ofReal_add zero_le_one (mul_nonneg C0 hρ), ENNReal.ofReal_one]
          have eF' : F * sh l = sh l + ENNReal.ofReal (C * ρ) * sh l := by rw [eF, add_mul, one_mul]
          rw [mul_add F, add_mul, eF']; ring
    have h1 := mid_mono each
    rw [mid_const, mid_add, mid_add, mid_const, mid_const, mid_mul] at h1
    exact h1
end Floor

/-! ### What strays may tell, and the floor -/

section Stores
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {P : Matrix k k ℝ} {m g : ℝ} {S : Matrix s s ℝ}

/-- **What strays may tell for what they cost.** `S` is what a strayed place may yet tell without a further stray; an act tells (by `P`), and stores, no more than was stored and `g` times its price. A least such `g` is the most that a stray sent as a wave tells for its price (bounded-real lemma). -/
structure Stores (D : Slow s u k O) (P : Matrix k k ℝ) (S : Matrix s s ℝ) (g : ℝ) : Prop where
  psd : S.PosDef
  pos : 0 < g
  hears : ∀ z e, (D.H *ᵥ drive D z e) ⬝ᵥ P *ᵥ (D.H *ᵥ drive D z e) + drive D z e ⬝ᵥ S *ᵥ drive D z e ≤ z ⬝ᵥ S *ᵥ z + g * (e ⬝ᵥ D.M *ᵥ e)

lemma eye_E : D.eye.E = D.E := by change D.E⁻¹⁻¹ = D.E; exact nonsing_inv_nonsing_inv _ D.E_unit

lemma Missed.eye (h : Missed D P m) : Dark D.eye P m :=
  ⟨h.symm, by rw [eye_E]; exact h.proj, fun o => by change P *ᵥ (0 : k → ℝ) = 0; simp, by rw [eye_E]; exact h.many⟩

/-- Told by all directions, so by some. -/
lemma Stores.some (h : Stores D D.E⁻¹ S g) (hP : Missed D P m) : Stores D P S g :=
  ⟨h.psd, h.pos, fun z e => by have h1 := h.hears z e; have h2 := dark_le (D := D.eye) hP.eye.proj hP.symm (D.H *ᵥ drive D z e); change _ ≤ _ ⬝ᵥ D.E⁻¹ *ᵥ _ at h2; linarith⟩

/-- Where the rule comes to rest, as a map of `v`. -/
noncomputable def Slow.pull (D : Slow s u k O) : Matrix s k ℝ := (1 - D.L)⁻¹ * (D.B * D.G)
lemma pull_eq (w : k → ℝ) : Slow.pull D *ᵥ w = D.rest w := by rw [Slow.pull, Slow.rest, mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc]

/-- What the start may tell, being off the best place's rest. -/
noncomputable def far (D : Slow s u k O) (S : Matrix s s ℝ) (h : St k) (x : s → ℝ) : ℝ := (x - D.rest h.1) ⬝ᵥ S *ᵥ (x - D.rest h.1) + ((Slow.pull D)ᵀ * S * Slow.pull D * spr h).trace

lemma form_rows {J S : Matrix s s ℝ} (hJ : S = Jᵀ * J) (z : s → ℝ) : z ⬝ᵥ S *ᵥ z = ∑ i, (J i ⬝ᵥ z) ^ 2 := by
  rw [hJ, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, dotProduct]; exact sum_congr rfl fun i _ => (sq _).symm

lemma far_mean (hS : S.PosDef) (h : St k) (x : s → ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal ((x - D.rest w) ⬝ᵥ S *ᵥ (x - D.rest w)) = ENNReal.ofReal (far D S h x) := by
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hS
  set F := Slow.pull D with hF
  obtain ⟨U, hU⟩ : ∃ U : s → k → ℝ, U = fun i => (J * F) i := ⟨_, rfl⟩
  have e1 : ∀ w i, J i ⬝ᵥ (x - D.rest w) = -(U i ⬝ᵥ w - J i ⬝ᵥ x) := fun w i => by
    have : U i ⬝ᵥ w = J i ⬝ᵥ D.rest w := by rw [← pull_eq, hU]; exact congrFun (mulVec_mulVec w J F).symm i
    rw [this, dotProduct_sub]; ring
  have e2 : ∀ w, bel h w * ENNReal.ofReal ((x - D.rest w) ⬝ᵥ S *ᵥ (x - D.rest w)) = ∑ i, bel h w * ENNReal.ofReal ((U i ⬝ᵥ w - J i ⬝ᵥ x) ^ 2) := fun w => by
    rw [form_rows hJ, ← mul_sum, ENNReal.ofReal_sum_of_nonneg fun i _ => sq_nonneg _]
    congr 1; exact sum_congr rfl fun i _ => by rw [e1, neg_sq]
  simp only [e2]
  have ms : ∀ i ∈ univ, Measurable fun w => bel h w * ENNReal.ofReal ((U i ⬝ᵥ w - J i ⬝ᵥ x) ^ 2) := fun i _ => (bel_meas h).mul (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
  rw [lintegral_finsetSum _ ms]
  simp only [square]
  rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => add_nonneg (sq_nonneg _) (form_nonneg (spr_pos h) _), sum_add_distrib, far, form_rows hJ]
  congr 2
  · exact sum_congr rfl fun i _ => by rw [e1, neg_sq]
  · have : Fᵀ * S * F = (J * F)ᵀ * (J * F) := by rw [hJ, transpose_mul]; simp only [Matrix.mul_assoc]
    rw [this, Matrix.mul_assoc, trace_mul_comm, trace]
    refine sum_congr rfl fun i _ => ?_
    rw [diag_apply, Matrix.mul_assoc, Matrix.mul_apply, hU]; rfl

lemma rest_deaf (h : Missed D P m) (y : k → ℝ) (j : ℕ) (o : O) : rest P y *ᵥ (D.H *ᵥ (D.L ^ j *ᵥ D.κ o)) = 0 := by
  rw [rest_vec, ← move h.symm, h.calm]; simp

variable {L R : Type*} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b : R → St k} {σ : ℕ → R → L → u → ℝ}

/-- **Any agent on any record loses `(m - 1) Y √(N / g) / 2`**, less a number that `N` isn't in: any acts, lots and record, from any place, where no kick ever reaches `m` paid directions and strays tell no more than `g` for their price. -/
theorem floor_slow (K : Keeps D nx b σ) (h : Missed D P m) (hS : Stores D P S g) (N : ℕ) (r : R) (x₀ : s → ℝ) :
    ENNReal.ofReal ((m - 1) * (D.Y * √(N / g))) ≤ 2 * (∫⁻ w, bel (b r) w * lostR D nx σ N 0 x₀ w r) + ENNReal.ofReal ((D.Y ^ 2 * (D.E⁻¹ * (spr (b r))⁻¹).trace + far D S (b r) x₀) / (2 * g)) := by
  have hY := D.hY
  have g0 := hS.pos
  rcases Nat.eq_zero_or_pos N with h0 | hN
  · subst h0; simp
  have nn : (0 : ℝ) < N := by exact_mod_cast hN
  have hE := h.eye
  obtain ⟨ge, hg⟩ := D.eye.rows
  have hg' : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, ge i ⬝ᵥ C *ᵥ ge i := fun C => by rw [← hg, eye_E]
  set a : ℝ := D.Y * √(N / g) / N with ha
  have a0 : 0 ≤ a := by positivity
  have aN : N * a = D.Y * √(N / g) := by rw [ha]; field_simp
  have a2 : N * a ^ 2 = D.Y ^ 2 / g := by rw [ha, div_pow, mul_pow, Real.sq_sqrt (by positivity)]; field_simp
  have hP := fun w : k → ℝ => rest_proj hE (D.E *ᵥ w)
  have sP := fun w : k → ℝ => rest_symm h.symm (D.E *ᵥ w)
  have mr : Measurable fun w => x₀ - D.rest w := by simp only [← pull_eq]; exact (meas_mulVec measurable_const measurable_id).const_sub _
  have sees : ∀ w z, ∑ i, (rest P (D.E *ᵥ w) *ᵥ ge i ⬝ᵥ z) ^ 2 ≤ z ⬝ᵥ P *ᵥ z := fun w z => by
    rw [ask_tells hg (hP w) (sP w), rest_vec, dotProduct_sub, dotProduct_smul, smul_eq_mul, dotProduct_comm z (P *ᵥ (D.E *ᵥ w))]
    have := mul_nonneg (inv_nonneg.2 (dark_nn hE (D.E *ᵥ w))) (mul_self_nonneg ((P *ᵥ (D.E *ᵥ w)) ⬝ᵥ z))
    linarith
  have key := floor_path (G := fun _ _ _ _ => True) (V := fun _ _ z => z ⬝ᵥ S *ᵥ z) (Q := fun _ _ => 0) (ρ := 2 * g) (q := fun t => if t < N then a else 0) (C := 1 / (2 * g)) K hg' (v := fun i w => rest P (D.E *ᵥ w) *ᵥ ge i) (fun i => by have := rest_meas (D := D.eye) P (ge i); simpa only [eye_E] using this)
    (fun i w => by rw [← move (sP w), rest_best hE, dotProduct_zero]) (fun i w j o => by rw [← move (sP w), rest_deaf h, dotProduct_zero]) (fun _ _ z => form_nonneg hS.psd z) (fun _ _ => le_rfl)
    (fun _ _ hζ => meas_dot hζ (meas_mulVec measurable_const hζ)) (fun _ => measurable_const) (fun _ _ => by simp) (fun _ _ _ _ => ⟨rfl, rfl⟩) (by positivity) (fun _ _ _ _ z _ => form_nonneg hS.psd z) (fun _ _ _ _ _ _ _ _ => trivial)
    (fun n t r x l o w z _ => by
      have h1 := hS.hears z (σ t r l - D.act w x)
      have h2 := sees w (D.H *ᵥ drive D z (σ t r l - D.act w x))
      simp only [Slow.lacks]; linarith)
    (fun t => by split_ifs <;> positivity) (by positivity) (fun t n => by
      calc ∑ i ∈ range n, (if t + 1 + i < N then a else 0) ^ 2 = ∑ i ∈ (range n).filter (fun i => t + 1 + i < N), a ^ 2 := by rw [sum_filter]; exact sum_congr rfl fun i _ => by split_ifs <;> simp
        _ ≤ ∑ i ∈ range N, a ^ 2 := sum_le_sum_of_subset_of_nonneg (fun i hi => by simp only [mem_filter, mem_range] at hi ⊢; omega) fun _ _ _ => sq_nonneg _
        _ = N * a ^ 2 := by simp
        _ = _ := by rw [a2]; field_simp) N 0 r x₀ mr (fun i w j => by simp) trivial
  have e2 : ∑ i ∈ range N, (if 0 + i < N then a else 0) = N * a := by
    rw [sum_congr rfl fun i hi => ite_eq_left (by simpa using mem_range.1 hi)]; simp
  have e3 : ∑ i ∈ range N, (if 0 + i < N then a else 0) ^ 2 = N * a ^ 2 := by
    rw [sum_congr rfl fun i hi => by rw [ite_eq_left (by simpa using mem_range.1 hi)]]; simp
  simp only [e2, e3, ENNReal.ofReal_zero, mul_zero, lintegral_zero, add_zero] at key
  rw [far_mean hS.psd, aN, a2] at key
  have low : ENNReal.ofReal (m - 1) ≤ ∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, ge i ⬝ᵥ rest P (D.E *ᵥ w) *ᵥ ge i) := by
    calc _ = ∫⁻ w, ENNReal.ofReal (m - 1) * bel (b r) w := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
      _ ≤ _ := lintegral_mono fun w => by
        rw [mul_comm]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
        rw [← hg]; exact rest_many hE _
  have high : ∫⁻ w, bel (b r) w * ENNReal.ofReal (∑ i, (rest P (D.E *ᵥ w) *ᵥ ge i) ⬝ᵥ (spr (b r))⁻¹ *ᵥ (rest P (D.E *ᵥ w) *ᵥ ge i)) ≤ ENNReal.ofReal (D.E⁻¹ * (spr (b r))⁻¹).trace := by
    calc _ ≤ ∫⁻ w, ENNReal.ofReal (D.E⁻¹ * (spr (b r))⁻¹).trace * bel (b r) w := lintegral_mono fun w => by
          rw [mul_comm (ENNReal.ofReal _)]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
          rw [ask_cost hg (hP w) (sP w)]; exact ask_low (D := D.eye) (hP w) (sP w) (spr_pos _).inv
      _ = _ := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
  have trn : 0 ≤ (D.E⁻¹ * (spr (b r))⁻¹).trace := by
    obtain ⟨H, _, e⟩ := Belief.exists_factor D.E_pos.inv
    rw [e, tr_form]; exact sum_nonneg fun i _ => form_nonneg (spr_pos _).inv _
  have aa : 0 ≤ D.Y * √(N / g) := by positivity
  calc _ = ENNReal.ofReal (D.Y * √(N / g)) * ENNReal.ofReal (m - 1) := by rw [← ENNReal.ofReal_mul aa]; congr 1; ring
    _ ≤ _ := mul_le_mul_right low _
    _ ≤ _ := key
    _ ≤ _ := by
      rw [add_assoc]
      refine add_le_add (le_of_eq ?_) ?_
      · rw [show 1 + 1 / (2 * g) * (2 * g) = (2 : ℝ) by field_simp; norm_num]; norm_num
      · refine (add_le_add (mul_le_mul_right high _) le_rfl).trans (le_of_eq ?_)
        rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), add_div, ENNReal.ofReal_add (by positivity) (div_nonneg ?_ (by positivity))]
        · congr 2 <;> field_simp
        · refine add_nonneg (form_nonneg hS.psd _) ?_
          obtain ⟨J, _, hJ⟩ := Belief.exists_factor hS.psd
          have : (Slow.pull D)ᵀ * S * Slow.pull D = (J * Slow.pull D)ᵀ * (J * Slow.pull D) := by rw [hJ, transpose_mul]; simp only [Matrix.mul_assoc]
          rw [this, Matrix.mul_assoc, trace_mul_comm, trace]
          exact sum_nonneg fun i _ => by rw [diag_apply, Matrix.mul_assoc, Matrix.mul_apply]; exact form_nonneg (spr_pos (b r)) ((J * Slow.pull D) i)

end Stores

/-! ### Bodies where places are charged for -/

section Pay
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]

/-- **What is asked of the body so that running off never pays** (the reader's): each place, or how it got there, costs something. `W` weighs places; it falls by `η` an act but for what the act and the place are charged. -/
structure Charged (P : Moves s u) (Z W : Matrix s s ℝ) (η b : ℝ) : Prop where
  hW : W.PosDef
  η0 : 0 < η
  η1 : η ≤ 1
  b1 : 1 ≤ b
  hZ : ∀ y, 0 ≤ y ⬝ᵥ Z *ᵥ y
  wide : ∀ y, y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y ≤ b * (y ⬝ᵥ W *ᵥ y)
  seen : ∀ y e, (P.A *ᵥ y + P.B *ᵥ e) ⬝ᵥ W *ᵥ (P.A *ᵥ y + P.B *ᵥ e) ≤ (1 - η) * (y ⬝ᵥ W *ᵥ y) + (P.A *ᵥ y + P.B *ᵥ e) ⬝ᵥ P.Q *ᵥ (P.A *ᵥ y + P.B *ᵥ e) + e ⬝ᵥ P.R *ᵥ e

variable {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ}

lemma Charged.b0 (H : Charged P Z W η b) : 0 < b := by linarith [H.b1]
lemma Charged.st0 (H : Charged P Z W η b) : 0 ≤ 1 - η / b := by rw [sub_nonneg, div_le_one H.b0]; linarith [H.η1, H.b1]
lemma Charged.st1 (H : Charged P Z W η b) : 1 - η / b < 1 := by linarith [div_pos H.η0 H.b0]

lemma lot_form {N : Matrix s s ℝ} (hN : Nᵀ = N) (y : s → ℝ) : (lot fun o => (y + D.κ o) ⬝ᵥ N *ᵥ (y + D.κ o)) = y ⬝ᵥ N *ᵥ y + lot fun o => D.κ o ⬝ᵥ N *ᵥ D.κ o := by
  have e : ∀ o, (y + D.κ o) ⬝ᵥ N *ᵥ (y + D.κ o) = y ⬝ᵥ N *ᵥ y + 2 * (D.κ o ⬝ᵥ N *ᵥ y) + D.κ o ⬝ᵥ N *ᵥ D.κ o := fun o => by
    rw [mulVec_add, dotProduct_add, add_dotProduct, add_dotProduct, Moves.swap hN y (D.κ o)]; ring
  have z : (lot fun o => D.κ o ⬝ᵥ N *ᵥ y) = 0 := by rw [lot, ← mul_sum, ← sum_dotProduct, D.even]; simp
  simp only [e]; rw [lot_add, lot_add, lot_const, lot_mul, z]; ring

lemma off_act (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) (o : O) : come D x a o - D.rest w = come D (x - D.rest w) (a - D.act w (D.rest w)) o := by
  have h := D.rest_stays w
  have h2 : D.rest w = D.A *ᵥ D.rest w + D.B *ᵥ D.act w (D.rest w) := by
    nth_rw 1 [← h]; rw [Slow.act, Slow.L, mulVec_sub, sub_mulVec, mulVec_mulVec (D.rest w)]; abel
  nth_rw 1 [h2]; simp only [come, mulVec_sub]; abel

lemma off_lacks (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) : D.lacks w x a = D.lacks 0 (x - D.rest w) (a - D.act w (D.rest w)) := by
  have : a - D.act w x = a - D.act w (D.rest w) - D.act 0 (x - D.rest w) := by simp only [Slow.act, mulVec_sub, mulVec_zero]; abel
  rw [Slow.lacks, Slow.lacks, this]

lemma lacks_nn (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) : 0 ≤ D.lacks w x a := div_nonneg (form_nonneg D.hM _) zero_le_two

/-- The price of an act off the settled rule, by what it is charged now and leaves yet to pay. -/
lemma lacks_split (h : Settled P Z D) (y : s → ℝ) (e : u → ℝ) : D.lacks 0 y e = ((D.A *ᵥ y + D.B *ᵥ e) ⬝ᵥ P.Q *ᵥ (D.A *ᵥ y + D.B *ᵥ e) + (D.A *ᵥ y + D.B *ᵥ e) ⬝ᵥ Z *ᵥ (D.A *ᵥ y + D.B *ᵥ e) + e ⬝ᵥ P.R *ᵥ e - y ⬝ᵥ Z *ᵥ y) / 2 := by
  set z := D.A *ᵥ y + D.B *ᵥ e with hz
  have o1 := one_act h 0 y e
  have e1 : ∀ o, P.pays (D.Hᵀ *ᵥ 0) e (z + D.κ o) + D.worth Z 0 (z + D.κ o) = (-1 / 2) * ((z + D.κ o) ⬝ᵥ P.Q *ᵥ (z + D.κ o)) + (-1 / 2) * ((z + D.κ o) ⬝ᵥ Z *ᵥ (z + D.κ o)) + (-1 / 2) * (e ⬝ᵥ P.R *ᵥ e) := fun o => by
    simp only [Moves.pays, Slow.worth, mulVec_zero, dotProduct_zero]; ring
  rw [← hz] at o1
  simp only [e1] at o1
  rw [lot_add, lot_add, lot_const, lot_mul, lot_mul, lot_form P.hQ, lot_form h.symm] at o1
  simp only [Slow.worth, mulVec_zero, dotProduct_zero, add_mulVec, dotProduct_add] at o1
  rw [lot_add] at o1; linarith

lemma falls (h : Settled P Z D) (H : Charged P Z W η b) (y : s → ℝ) (e : u → ℝ) :
    (D.A *ᵥ y + D.B *ᵥ e) ⬝ᵥ Z *ᵥ (D.A *ᵥ y + D.B *ᵥ e) + (D.A *ᵥ y + D.B *ᵥ e) ⬝ᵥ W *ᵥ (D.A *ᵥ y + D.B *ᵥ e) ≤ 2 * D.lacks 0 y e + (1 - η / b) * (y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y) := by
  have b0 := H.b0
  have sn := H.seen y e
  rw [← h.A, ← h.B] at sn
  have wd : η / b * (y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y) ≤ η * (y ⬝ᵥ W *ᵥ y) := by
    refine (mul_le_mul_of_nonneg_left (H.wide y) (div_nonneg H.η0.le b0.le)).trans (le_of_eq ?_); field_simp
  rw [lacks_split h]; linarith

/-- How far a place is from where it rests. -/
noncomputable def off (D : Slow s u k O) (Z W : Matrix s s ℝ) (w : k → ℝ) (x : s → ℝ) : ℝ := ((x - D.rest w) ⬝ᵥ Z *ᵥ (x - D.rest w) + (x - D.rest w) ⬝ᵥ W *ᵥ (x - D.rest w)) / 2
/-- What the kicks of an act bring to it. -/
noncomputable def brings (D : Slow s u k O) (Z W : Matrix s s ℝ) : ℝ := ((lot fun o => D.κ o ⬝ᵥ Z *ᵥ D.κ o) + lot fun o => D.κ o ⬝ᵥ W *ᵥ D.κ o) / 2

lemma off_nn (H : Charged P Z W η b) (w x) : 0 ≤ off D Z W w x := div_nonneg (add_nonneg (H.hZ _) (form_nonneg H.hW _)) zero_le_two
lemma brings_nn (H : Charged P Z W η b) : 0 ≤ brings D Z W := div_nonneg (add_nonneg (lot_nonneg fun _ => H.hZ _) (lot_nonneg fun _ => form_nonneg H.hW _)) zero_le_two

/-- One act: to be far off has been paid for, and what one was off before counts for less. -/
lemma off_step (h : Settled P Z D) (H : Charged P Z W η b) (w x a) : (lot fun o => off D Z W w (come D x a o)) ≤ D.lacks w x a + (1 - η / b) * off D Z W w x + brings D Z W := by
  have sW : Wᵀ = W := by simpa [conjTranspose_eq_transpose_of_trivial] using H.hW.isHermitian.eq
  set y := x - D.rest w with hy
  set e := a - D.act w (D.rest w) with he
  set z := D.A *ᵥ y + D.B *ᵥ e with hz
  have ly : ∀ o, come D x a o - D.rest w = z + D.κ o := fun o => off_act w x a o
  have f1 : (lot fun o => off D Z W w (come D x a o)) = (z ⬝ᵥ Z *ᵥ z + z ⬝ᵥ W *ᵥ z) / 2 + brings D Z W := by
    have : ∀ o, off D Z W w (come D x a o) = 1 / 2 * ((z + D.κ o) ⬝ᵥ Z *ᵥ (z + D.κ o)) + 1 / 2 * ((z + D.κ o) ⬝ᵥ W *ᵥ (z + D.κ o)) := fun o => by rw [off, ly]; ring
    simp only [this]; rw [lot_add, lot_mul, lot_mul, lot_form h.symm, lot_form sW, brings]; ring
  have := falls h H y e
  rw [← hz] at this
  rw [f1, off_lacks, ← hy, ← he, off, ← hy]; linarith

/-- **Every charged body has a price of telling**: strays there tell no more than some `g` for what they cost. -/
theorem stores_charged (h : Settled P Z D) (H : Charged P Z W η b) : ∃ g S, Stores D D.E⁻¹ S g := by
  have b0 := H.b0
  have sZ : Z.PosSemidef := PosSemidef.of_dotProduct_mulVec_nonneg (by rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, h.symm]) fun x => by simpa using H.hZ x
  have hV : (Z + W).PosDef := by rw [add_comm]; exact H.hW.add_posSemidef sZ
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor D.E_pos.inv
  obtain ⟨c, c0, hc⟩ := held_by hV fun i => (J * D.H) i
  have told : ∀ z, (D.H *ᵥ z) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ z) ≤ c * (z ⬝ᵥ (Z + W) *ᵥ z) := fun z => by
    refine le_trans (le_of_eq ?_) (hc z)
    rw [hJ, root_form]; exact sum_congr rfl fun i _ => by rw [show J i ⬝ᵥ D.H *ᵥ z = (J *ᵥ (D.H *ᵥ z)) i from rfl, mulVec_mulVec]; rfl
  set ρ := 1 - η / b with hρ
  have r0 : 0 < 1 - ρ := by have := div_pos H.η0 b0; rw [hρ]; linarith
  have r1 : 0 ≤ ρ := H.st0
  -- one more of `c` than is let go of, so that it is never nought
  set α := c * (ρ + 1) / (1 - ρ) with hα
  have α0 : 0 < α := by positivity
  refine ⟨(c + α), α • (Z + W), hV.smul α0, by positivity, fun z e => ?_⟩
  have e0 : drive D z e = D.A *ᵥ z + D.B *ᵥ (e - D.K *ᵥ z) := by rw [drive, Slow.L, sub_mulVec, mulVec_sub, mulVec_mulVec]; abel
  have e1 : 2 * D.lacks 0 z (e - D.K *ᵥ z) = e ⬝ᵥ D.M *ᵥ e := by rw [Slow.lacks, Slow.act, mulVec_zero, zero_sub, sub_neg_eq_add, sub_add_cancel]; ring
  have f := falls h H z (e - D.K *ᵥ z)
  rw [← e0, e1, ← dotProduct_add, ← add_mulVec, ← dotProduct_add, ← add_mulVec] at f
  have t := told (drive D z e)
  have v0 := form_nonneg hV z
  have m0 := form_nonneg D.hM e
  simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]
  have a1 : (c + α) * ρ ≤ α := by
    have : α * (1 - ρ) = c * (ρ + 1) := by rw [hα]; field_simp
    nlinarith
  calc _ ≤ (c + α) * (drive D z e ⬝ᵥ (Z + W) *ᵥ drive D z e) := by linarith
    _ ≤ (c + α) * (e ⬝ᵥ D.M *ᵥ e + ρ * (z ⬝ᵥ (Z + W) *ᵥ z)) := mul_le_mul_of_nonneg_left f (by positivity)
    _ ≤ _ := by have := mul_le_mul_of_nonneg_right a1 v0; linarith

/-- **And it is known, where to rest at a paid place costs at most `g` times what the place itself is charged**: `g = 1` where no push is needed to rest. -/
theorem stores_rest (h : Settled P Z D) (hZ : Z.PosDef) (hR : P.R.PosSemidef) {g : ℝ} (hg : 0 < g) (cost : ∀ x, (D.H *ᵥ x) ⬝ᵥ D.E⁻¹ *ᵥ (D.H *ᵥ x) ≤ g * (x ⬝ᵥ P.Q *ᵥ x)) : Stores D D.E⁻¹ (g • Z) g := by
  refine ⟨hZ.smul hg, hg, fun z e => ?_⟩
  have e0 : drive D z e = D.A *ᵥ z + D.B *ᵥ (e - D.K *ᵥ z) := by rw [drive, Slow.L, sub_mulVec, mulVec_sub, mulVec_mulVec]; abel
  have e1 : 2 * D.lacks 0 z (e - D.K *ᵥ z) = e ⬝ᵥ D.M *ᵥ e := by rw [Slow.lacks, Slow.act, mulVec_zero, zero_sub, sub_neg_eq_add, sub_add_cancel]; ring
  have s := lacks_split h z (e - D.K *ᵥ z)
  rw [← e0] at s
  have r := hR.dotProduct_mulVec_nonneg (e - D.K *ᵥ z)
  rw [star_trivial] at r
  have c := cost (drive D z e)
  simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]
  have : g * (e ⬝ᵥ D.M *ᵥ e) = g * (drive D z e ⬝ᵥ P.Q *ᵥ drive D z e) + g * (drive D z e ⬝ᵥ Z *ᵥ drive D z e) + g * ((e - D.K *ᵥ z) ⬝ᵥ P.R *ᵥ (e - D.K *ᵥ z)) - g * (z ⬝ᵥ Z *ᵥ z) := by rw [← e1, s]; ring
  rw [this]; have := mul_nonneg hg.le r; linarith

end Pay

/-! ### Real pay -/

section Real
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {L R : Type*} [Fintype L] [Nonempty L]

/-- The mean pay of an act. -/
noncomputable def paid (D : Slow s u k O) (P : Moves s u) (w : k → ℝ) (x : s → ℝ) (a : u → ℝ) : ℝ := lot fun o => P.pays (D.Hᵀ *ᵥ w) a (come D x a o)
/-- What the settled rule told `w` earns an act, in the long run. -/
noncomputable def gains (D : Slow s u k O) (P : Moves s u) (Z : Matrix s s ℝ) (w : k → ℝ) : ℝ := (w ⬝ᵥ D.E *ᵥ w - lot fun o => D.κ o ⬝ᵥ (P.Q + Z) *ᵥ D.κ o) / 2

/-- **What an agent in the world `w` earns below `top w` an act**, summed over `n` acts, in the mean: its real pay, told from above so that the sum always stands. -/
noncomputable def below (D : Slow s u k O) (P : Moves s u) (top : (k → ℝ) → ℝ) (nx : R → L → (s → ℝ) → ℝ → R) (σ : ℕ → R → L → u → ℝ) : ℕ → ℕ → (s → ℝ) → (k → ℝ) → R → ℝ≥0∞
  | 0, _, _, _, _ => 0
  | n + 1, t, x, w, r => mid fun l => ENNReal.ofReal (top w - paid D P w x (σ t r l)) + mid fun o => ∫⁻ y, nrm D.Y (D.H *ᵥ come D x (σ t r l) o ⬝ᵥ w) y * below D P top nx σ n (t + 1) (come D x (σ t r l) o) w (nx r l (come D x (σ t r l) o) y)

/-- `W`, `η`, `b` as in `Charged`. No act pays more than `top`, no place is worth more than `cap`: so in any body that charges each place (`roofed_all`), and in place and speed. -/
structure Roofed (D : Slow s u k O) (P : Moves s u) (Z W : Matrix s s ℝ) (η b : ℝ) (top cap : (k → ℝ) → ℝ) : Prop where
  settled : Settled P Z D
  charged : Charged P Z W η b
  roof : ∀ w x a, paid D P w x a ≤ top w
  crest : ∀ w x, D.worth Z w x ≤ cap w

variable {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ} {nx : R → L → (s → ℝ) → ℝ → R} {σ : ℕ → R → L → u → ℝ}

lemma act_pays (h : Settled P Z D) (w x a) : paid D P w x a + (lot fun o => D.worth Z w (come D x a o)) = D.worth Z w x + gains D P Z w - D.lacks w x a := by
  have o := one_act h w x a
  rw [lot_add] at o; exact o

lemma Roofed.gap (H : Roofed D P Z W η b top cap) (w : k → ℝ) : 0 ≤ top w - gains D P Z w := by
  have h1 := act_pays H.settled w (D.rest w) (D.act w (D.rest w))
  have l0 : D.lacks w (D.rest w) (D.act w (D.rest w)) = 0 := by simp [Slow.lacks]
  have c0 : ∀ o, come D (D.rest w) (D.act w (D.rest w)) o = D.rest w + D.κ o := fun o => by
    have := off_act (D := D) w (D.rest w) (D.act w (D.rest w)) o
    simp only [sub_self, come, mulVec_zero, zero_add] at this
    rw [← this]; simp only [come]; abel
  have w0 : (lot fun o => D.worth Z w (come D (D.rest w) (D.act w (D.rest w)) o)) = D.worth Z w (D.rest w) - (lot fun o => D.κ o ⬝ᵥ Z *ᵥ D.κ o) / 2 := by
    set p := D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) with hp
    have e : ∀ o, D.worth Z w (come D (D.rest w) (D.act w (D.rest w)) o) = D.rest w ⬝ᵥ p + D.κ o ⬝ᵥ p + (-1 / 2) * ((D.rest w + D.κ o) ⬝ᵥ Z *ᵥ (D.rest w + D.κ o)) := fun o => by
      rw [c0, Slow.worth, ← hp, add_dotProduct (D.rest w) (D.κ o) p]; ring
    have z : (lot fun o => D.κ o ⬝ᵥ p) = 0 := by rw [lot, ← mul_sum, ← sum_dotProduct, D.even]; simp
    simp only [e]
    rw [lot_add, lot_add, lot_const, z, lot_mul, lot_form H.settled.symm, Slow.worth, ← hp]; ring
  have k0 : 0 ≤ lot fun o => D.κ o ⬝ᵥ Z *ᵥ D.κ o := lot_nonneg fun o => H.charged.hZ _
  have := H.roof w (D.rest w) (D.act w (D.rest w))
  rw [l0, w0] at h1; linarith

lemma nrm_const (c : ℝ) (b : ℝ≥0∞) : ∫⁻ y, nrm D.Y c y * b = b := by rw [lintegral_mul_const _ (Body.nrm_meas _ _), nrm_one D.hY, one_mul]

/-- The real pay is what `lacks` says, but for what the last place is worth: an agent earns no less. -/
theorem real_most (H : Roofed D P Z W η b top cap) (w : k → ℝ) (n) : ∀ t x r, below D P top nx σ n t x w r ≤ ENNReal.ofReal (n * (top w - gains D P Z w) + (cap w - D.worth Z w x)) + lostR D nx σ n t x w r := by
  induction n with
  | zero => intro t x r; exact zero_le
  | succ n ih =>
    intro t x r
    have d0 := H.gap w
    have hc := fun x => sub_nonneg.2 (H.crest w x)
    simp only [below, lostR]
    rw [← mid_const (O := L) (ENNReal.ofReal _), ← mid_add]
    refine mid_mono fun l => ?_
    set a := σ t r l with ha
    set F := fun o => ∫⁻ y, nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x a o) w (nx r l (come D x a o) y) with hF
    have h1 : ∀ o, ∫⁻ y, nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y * below D P top nx σ n (t + 1) (come D x a o) w (nx r l (come D x a o) y) ≤ ENNReal.ofReal (n * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o))) + F o := fun o => by
      refine (lintegral_mono fun y => mul_le_mul_right (ih _ _ _) _).trans (le_of_eq ?_)
      simp only [mul_add]
      rw [lintegral_add_left ((Body.nrm_meas _ _).mul_const _), nrm_const]
    refine (add_le_add le_rfl (mid_mono h1)).trans (le_of_eq ?_)
    rw [mid_add, mid_lot fun o => add_nonneg (mul_nonneg (Nat.cast_nonneg _) d0) (hc _), ← add_assoc, ← add_assoc, ← ENNReal.ofReal_add (sub_nonneg.2 (H.roof _ _ _)) (lot_nonneg fun o => add_nonneg (mul_nonneg (Nat.cast_nonneg _) d0) (hc _)),
      ← ENNReal.ofReal_add (add_nonneg (mul_nonneg (Nat.cast_nonneg _) d0) (hc _)) (lacks_nn _ _ _)]
    congr 2
    have e1 : (lot fun o => n * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o))) = n * (top w - gains D P Z w) + cap w - lot fun o => D.worth Z w (come D x a o) := by
      have : ∀ o, n * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o)) = (n * (top w - gains D P Z w) + cap w) + (-1) * D.worth Z w (come D x a o) := fun o => by ring
      simp only [this]; rw [lot_add, lot_const, lot_mul]; ring
    have e2 := act_pays H.settled w x a
    rw [e1]; push_cast; linarith

/-- What stays, however long the life: by what the first place and the last may be worth, and the kicks. -/
noncomputable def slack (D : Slow s u k O) (Z W : Matrix s s ℝ) (cap : (k → ℝ) → ℝ) (w : k → ℝ) : ℝ :=
  let p := D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w))
  cap w + (Z *ᵥ D.rest w - p) ⬝ᵥ W⁻¹ *ᵥ (Z *ᵥ D.rest w - p) + D.rest w ⬝ᵥ Z *ᵥ D.rest w / 2 - D.rest w ⬝ᵥ p

lemma last_worth (h : Settled P Z D) (H : Charged P Z W η b) (w x) : cap w - D.worth Z w x ≤ (1 - 1 / (2 * b)) * off D Z W w x + slack D Z W cap w := by
  have b0 := H.b0
  set p := D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) with hp
  set t := D.rest w with ht
  set y := x - t with hy
  set c := Z *ᵥ t - p with hc
  have hx : x = y + t := by rw [hy]; abel
  have w1 : -D.worth Z w x = y ⬝ᵥ Z *ᵥ y / 2 + y ⬝ᵥ c + t ⬝ᵥ Z *ᵥ t / 2 - t ⬝ᵥ p := by
    rw [Slow.worth, ← hp, hx, mulVec_add, dotProduct_add (y + t), add_dotProduct y t (Z *ᵥ y), add_dotProduct y t (Z *ᵥ t), add_dotProduct y t p, Moves.swap h.symm t y, hc, dotProduct_sub]; ring
  have w2 : y ⬝ᵥ c ≤ y ⬝ᵥ W *ᵥ y / 4 + c ⬝ᵥ W⁻¹ *ᵥ c := by
    have h1 := upto H.hW c ((1 / 2 : ℝ) • y)
    rw [dotProduct_smul, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul, dotProduct_comm c y] at h1
    linarith
  have w3 : 1 / (2 * b) * (y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y) ≤ y ⬝ᵥ W *ᵥ y / 2 := by
    refine (mul_le_mul_of_nonneg_left (H.wide y) (by positivity)).trans (le_of_eq ?_); field_simp
  have e : slack D Z W cap w = cap w + c ⬝ᵥ W⁻¹ *ᵥ c + t ⬝ᵥ Z *ᵥ t / 2 - t ⬝ᵥ p := rfl
  have e2 : off D Z W w x = (y ⬝ᵥ Z *ᵥ y + y ⬝ᵥ W *ᵥ y) / 2 := rfl
  rw [e, e2]; linarith

/-- How much a far place may still save at the end, `j` acts before it. -/
noncomputable def lure (η b : ℝ) (j : ℕ) : ℝ := (1 - 1 / (2 * b)) * (1 - η / b) ^ j
lemma lure_nn (H : Charged P Z W η b) (j) : 0 ≤ lure η b j := by
  have b1 := H.b1
  refine mul_nonneg ?_ (pow_nonneg H.st0 _)
  rw [sub_nonneg, div_le_one (by linarith)]; linarith
lemma lure_le (H : Charged P Z W η b) (j) : lure η b j ≤ (1 - η / b) ^ j := by
  have b0 := H.b0
  have b2 : 0 < 1 / (2 * b) := by positivity
  exact mul_le_of_le_one_left (pow_nonneg H.st0 _) (by linarith)
lemma lure_one (H : Charged P Z W η b) (j) : lure η b j ≤ 1 := (lure_le H j).trans (pow_le_one₀ H.st0 H.st1.le)

lemma least_from (H : Roofed D P Z W η b top cap) (w : k → ℝ) (S0 : 0 ≤ slack D Z W cap w) (J : ℕ) {e : ℝ} (e0 : 0 ≤ e) (e1 : e ≤ 1 - lure η b J)
    (base : ∀ t x r, ENNReal.ofReal (J * (top w - gains D P Z w) + (cap w - D.worth Z w x)) ≤ below D P top nx σ J t x w r + ENNReal.ofReal (lure η b J * off D Z W w x + (slack D Z W cap w + brings D Z W * ∑ i ∈ range J, (1 - η / b) ^ i))) (n) : ∀ t x r,
    ENNReal.ofReal ((J + n : ℕ) * (top w - gains D P Z w) + (cap w - D.worth Z w x)) + ENNReal.ofReal e * lostR D nx σ n t x w r ≤
      below D P top nx σ (J + n) t x w r + ENNReal.ofReal (lure η b (J + n) * off D Z W w x + (slack D Z W cap w + brings D Z W * ∑ i ∈ range (J + n), (1 - η / b) ^ i)) := by
  have C := H.charged
  have d0 := H.gap w
  have hc := fun x => sub_nonneg.2 (H.crest w x)
  have B0 := brings_nn (D := D) C
  have s0 := C.st0
  have on : ∀ x, 0 ≤ off D Z W w x := off_nn C w
  induction n with
  | zero => intro t x r; simpa [lostR] using base t x r
  | succ n ih =>
    intro t x r
    set j := J + n with hj
    set sj := slack D Z W cap w + brings D Z W * ∑ i ∈ range j, (1 - η / b) ^ i with hsj
    have sj0 : 0 ≤ sj := add_nonneg S0 (mul_nonneg B0 (sum_nonneg fun i _ => pow_nonneg s0 _))
    have τ0 := lure_nn C j
    have τ1 := lure_one C j
    have τe : e ≤ 1 - lure η b j := by
      refine e1.trans (sub_le_sub_left ?_ _)
      rw [lure, lure, hj, pow_add]
      have := lure_nn C J
      rw [lure] at this
      rw [← mul_assoc]; exact mul_le_of_le_one_right this (pow_le_one₀ s0 C.st1.le)
    rw [show J + (n + 1) = j + 1 by rw [hj]; ring]
    simp only [below, lostR]
    rw [← mid_mul, ← mid_const (O := L) (ENNReal.ofReal ((j + 1 : ℕ) * (top w - gains D P Z w) + (cap w - D.worth Z w x))), ← mid_const (O := L) (ENNReal.ofReal (lure η b (j + 1) * _ + _)), ← mid_add, ← mid_add]
    refine mid_mono fun l => ?_
    set a := σ t r l with ha
    set F := mid fun o => ∫⁻ y, nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x a o) w (nx r l (come D x a o) y) with hF
    set G := mid fun o => ∫⁻ y, nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y * below D P top nx σ j (t + 1) (come D x a o) w (nx r l (come D x a o) y) with hG
    have A0 : ∀ x, 0 ≤ j * (top w - gains D P Z w) + (cap w - D.worth Z w x) := fun x => add_nonneg (mul_nonneg (Nat.cast_nonneg _) d0) (hc _)
    have U0 : ∀ x, 0 ≤ lure η b j * off D Z W w x + sj := fun x => add_nonneg (mul_nonneg τ0 (on x)) sj0
    have h1 : ∀ o, ENNReal.ofReal (j * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o))) + ENNReal.ofReal e * (∫⁻ y, nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y * lostR D nx σ n (t + 1) (come D x a o) w (nx r l (come D x a o) y)) ≤
        (∫⁻ y, nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y * below D P top nx σ j (t + 1) (come D x a o) w (nx r l (come D x a o) y)) + ENNReal.ofReal (lure η b j * off D Z W w (come D x a o) + sj) := fun o => by
      have h2 := lintegral_mono (μ := volume) fun y => mul_le_mul_right (ih (t + 1) (come D x a o) (nx r l (come D x a o) y)) (nrm D.Y (D.H *ᵥ come D x a o ⬝ᵥ w) y)
      simp only [mul_add, mul_left_comm _ (ENNReal.ofReal e)] at h2
      rw [lintegral_add_left ((Body.nrm_meas _ _).mul_const _), lintegral_add_right _ ((Body.nrm_meas _ _).mul_const _), nrm_const, nrm_const, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top] at h2
      exact h2
    have h3 := mid_mono h1
    rw [mid_add, mid_add, mid_mul, mid_lot fun o => A0 _, mid_lot fun o => U0 _] at h3
    have e2 := act_pays H.settled w x a
    have l1 : (lot fun o => j * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o))) = j * (top w - gains D P Z w) + cap w - lot fun o => D.worth Z w (come D x a o) := by
      have : ∀ o, j * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o)) = (j * (top w - gains D P Z w) + cap w) + (-1) * D.worth Z w (come D x a o) := fun o => by ring
      simp only [this]; rw [lot_add, lot_const, lot_mul]; ring
    have l2 : (lot fun o => lure η b j * off D Z W w (come D x a o) + sj) ≤ lure η b j * D.lacks w x a + (lure η b (j + 1) * off D Z W w x + (slack D Z W cap w + brings D Z W * ∑ i ∈ range (j + 1), (1 - η / b) ^ i)) := by
      rw [lot_add, lot_const, lot_mul, sum_range_succ, hsj]
      have := mul_le_mul_of_nonneg_left (off_step H.settled C w x a) τ0
      have h4 := mul_le_mul_of_nonneg_right (lure_le C j) B0
      have h5 : lure η b (j + 1) = lure η b j * (1 - η / b) := by rw [lure, lure, pow_succ]; ring
      rw [h5]; linarith
    have ln := lacks_nn (D := D) w x a
    have t0 : 0 ≤ top w - paid D P w x a := sub_nonneg.2 (H.roof _ _ _)
    have L0 := lot_nonneg fun o => A0 (come D x a o)
    have e3 : ENNReal.ofReal ((j + 1 : ℕ) * (top w - gains D P Z w) + (cap w - D.worth Z w x)) + ENNReal.ofReal (D.lacks w x a) = ENNReal.ofReal (top w - paid D P w x a) + ENNReal.ofReal (lot fun o => j * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o))) := by
      rw [← ENNReal.ofReal_add (add_nonneg (mul_nonneg (Nat.cast_nonneg _) d0) (hc _)) ln, ← ENNReal.ofReal_add t0 L0, l1]; congr 1; push_cast; linarith
    have e4 : ENNReal.ofReal (lure η b j * D.lacks w x a) + ENNReal.ofReal e * ENNReal.ofReal (D.lacks w x a) ≤ ENNReal.ofReal (D.lacks w x a) := by
      rw [← ENNReal.ofReal_mul e0, ← ENNReal.ofReal_add (mul_nonneg τ0 ln) (mul_nonneg e0 ln)]
      refine ENNReal.ofReal_le_ofReal ?_
      have := mul_le_mul_of_nonneg_right τe ln; linarith
    have n2 : 0 ≤ lure η b (j + 1) * off D Z W w x + (slack D Z W cap w + brings D Z W * ∑ i ∈ range (j + 1), (1 - η / b) ^ i) :=
      add_nonneg (mul_nonneg (lure_nn C _) (on x)) (add_nonneg S0 (mul_nonneg B0 (sum_nonneg fun i _ => pow_nonneg s0 _)))
    refine (ENNReal.add_le_add_iff_left (ENNReal.ofReal_ne_top (r := lure η b j * D.lacks w x a))).1 ?_
    set Lk := ENNReal.ofReal (D.lacks w x a)
    calc _ = ENNReal.ofReal ((j + 1 : ℕ) * (top w - gains D P Z w) + (cap w - D.worth Z w x)) + (ENNReal.ofReal (lure η b j * D.lacks w x a) + ENNReal.ofReal e * Lk) + ENNReal.ofReal e * F := by ring
      _ ≤ ENNReal.ofReal ((j + 1 : ℕ) * (top w - gains D P Z w) + (cap w - D.worth Z w x)) + Lk + ENNReal.ofReal e * F := by gcongr
      _ = ENNReal.ofReal (top w - paid D P w x a) + (ENNReal.ofReal (lot fun o => j * (top w - gains D P Z w) + (cap w - D.worth Z w (come D x a o))) + ENNReal.ofReal e * F) := by rw [e3, add_assoc]
      _ ≤ ENNReal.ofReal (top w - paid D P w x a) + (G + ENNReal.ofReal (lure η b j * D.lacks w x a + (lure η b (j + 1) * off D Z W w x + (slack D Z W cap w + brings D Z W * ∑ i ∈ range (j + 1), (1 - η / b) ^ i)))) :=
          add_le_add le_rfl (h3.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal l2)))
      _ = _ := by rw [ENNReal.ofReal_add (mul_nonneg τ0 ln) n2]; ring

/-- **Nor can it earn much more, whatever it does and is told**: of what it lacks over all but the last `J` acts, all but a share `(1 - η / b)^J` is lost in real pay, less a sum that `N` isn't in. So the settled rule told `w` is the right measure, without a factor. -/
theorem real_least (H : Roofed D P Z W η b top cap) (w : k → ℝ) (S0 : 0 ≤ slack D Z W cap w) (J n t : ℕ) (x : s → ℝ) (r : R) :
    ENNReal.ofReal ((J + n : ℕ) * (top w - gains D P Z w)) + ENNReal.ofReal (1 - (1 - η / b) ^ J) * lostR D nx σ n t x w r ≤ below D P top nx σ (J + n) t x w r + ENNReal.ofReal (off D Z W w x + slack D Z W cap w + brings D Z W * (b / η)) := by
  have C := H.charged
  have s0 := C.st0
  have b0 := C.b0
  have one := least_from (nx := nx) (σ := σ) H w S0 0 (e := 0) le_rfl (by linarith [lure_one C 0]) (fun t x r => by
    simp only [below, sum_range_zero, mul_zero, Nat.cast_zero, zero_mul, zero_add, add_zero]
    refine ENNReal.ofReal_le_ofReal ((last_worth H.settled C w x).trans (le_of_eq ?_)); simp [lure]) J
  have two := least_from (nx := nx) (σ := σ) H w S0 J (e := 1 - (1 - η / b) ^ J) (sub_nonneg.2 (pow_le_one₀ s0 C.st1.le)) (by linarith [lure_le C J]) (fun t x r => by have := one t x r; simpa using this) n t x r
  have g : ∑ i ∈ range (J + n), (1 - η / b) ^ i ≤ b / η := by
    have h1 := geom_sum_eq C.st1.ne (J + n)
    have η0 := C.η0
    rw [h1, show 1 - η / b - 1 = -(η / b) by ring, div_neg, ← neg_div, neg_sub, div_le_iff₀ (by positivity), div_mul_div_cancel₀' (by positivity), div_self η0.ne']
    linarith [pow_nonneg s0 (J + n)]
  refine (add_le_add (ENNReal.ofReal_le_ofReal (by linarith [H.crest w x])) le_rfl).trans (two.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal ?_)))
  have h1 := mul_le_of_le_one_left (off_nn (D := D) C w x) (lure_one C (J + n))
  have h2 := mul_le_mul_of_nonneg_left g (brings_nn (D := D) C)
  linarith
end Real

/-! ### The holding agent as one with a record -/

section Own
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {τ : ℕ → St k → Λ → k → ℝ} {r : ℕ}

/-- What the agent that holds what it took for `v` writes down: the belief, what it holds, the acts left of it, the stretches begun, the place. -/
abbrev Own (s k : Type*) [Fintype k] [DecidableEq k] := St k × (k → ℝ) × ℕ × ℕ × (s → ℝ)

/-- What it holds for this act. -/
def holds (τ : ℕ → St k → Λ → k → ℝ) (R : Own s k) (l : Λ) : k → ℝ := if R.2.2.1 = 0 then τ R.2.2.2.1 R.1 l else R.2.1
/-- Its acts, -/
noncomputable def ownAct (D : Slow s u k O) (τ : ℕ → St k → Λ → k → ℝ) (_ : ℕ) (R : Own s k) (l : Λ) : u → ℝ := D.act (holds τ R l) R.2.2.2.2
/-- and its record. -/
noncomputable def ownNext (D : Slow s u k O) (τ : ℕ → St k → Λ → k → ℝ) (r : ℕ) (R : Own s k) (l : Λ) (x : s → ℝ) (y : ℝ) : Own s k :=
  (D.eye.nx R.1 (D.H *ᵥ x) y, holds τ R l, if R.2.2.1 = 0 then r else R.2.2.1 - 1, if R.2.2.1 = 0 then R.2.2.2.1 + 1 else R.2.2.2.1, x)

/-- It is one of the agents that the floors are for. -/
theorem lost_own (n) : ∀ t t' i q x w h, lostR D (ownNext D τ r) (ownAct D τ) n t x w (h, q, i, t', x) = D.lost r τ n t' i q x w h := by
  induction n with
  | zero => intros; rfl
  | succ n ih =>
    intro t t' i q x w h
    cases i with
    | zero =>
      rw [lostR, Slow.lost]; congr 1; funext l
      simp only [ownAct, ownNext, holds, ite_true, Slow.step]
      congr 2; funext o; refine lintegral_congr fun y => ?_
      rw [← ih (t + 1)]; rfl
    | succ i =>
      rw [lostR, Slow.lost]
      simp only [ownAct, ownNext, holds, Nat.add_one_ne_zero, ite_false, Slow.step, Nat.add_sub_cancel]
      rw [mid_const]
      congr 2; funext o; refine lintegral_congr fun y => ?_
      rw [← ih (t + 1)]; rfl

lemma holds_meas (hτ : ∀ t l, Measurable fun h => τ t h l) (l : Λ) : Measurable fun R : Own s k => holds τ R l := by
  unfold holds
  refine Measurable.ite (measurable_snd.snd.fst (measurableSet_singleton 0)) ?_ measurable_snd.fst
  have : Measurable fun p : ℕ × St k => τ p.1 p.2 l := measurable_from_prod_countable_right fun t => hτ t l
  exact this.comp (measurable_snd.snd.snd.fst.prodMk measurable_fst)

lemma own_keeps (hτ : ∀ t l, Measurable fun h => τ t h l) : Keeps D (ownNext D τ r) Prod.fst (ownAct D τ) where
  mn l := by
    have mR : Measurable fun p : Own s k × (s → ℝ) × ℝ => p.1 := measurable_fst
    have hx : Measurable fun p : Own s k × (s → ℝ) × ℝ => p.2.1 := measurable_snd.fst
    have hi : Measurable fun p : Own s k × (s → ℝ) × ℝ => p.1.2.2.1 := mR.snd.snd.fst
    refine (write_meas mR.fst (meas_mulVec measurable_const hx) measurable_snd.snd).prodMk (((holds_meas hτ l).comp mR).prodMk (Measurable.prodMk ?_ (Measurable.prodMk ?_ hx)))
    · exact Measurable.ite (hi (measurableSet_singleton 0)) measurable_const (hi.sub_const 1)
    · exact Measurable.ite (hi (measurableSet_singleton 0)) (mR.snd.snd.snd.fst.add_const 1) mR.snd.snd.snd.fst
  ms _ l := act_meas (holds_meas hτ l) measurable_snd.snd.snd.snd
  goes _ _ _ _ := rfl
end Own

/-! What is within a number and a square of `w` has a mean under any belief. -/
section Modest
variable {k : Type*} [Fintype k] [DecidableEq k]

def Modest (f : (k → ℝ) → ℝ) : Prop := Measurable f ∧ ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ ∀ w, f w ≤ a + b * ∑ i, w i ^ 2

lemma Modest.add {f g : (k → ℝ) → ℝ} (hf : Modest f) (hg : Modest g) : Modest fun w => f w + g w := by
  obtain ⟨mf, a, b, a0, b0, h⟩ := hf; obtain ⟨mg, a', b', a0', b0', h'⟩ := hg
  exact ⟨mf.add mg, a + a', b + b', by positivity, by positivity, fun w => by have := h w; have := h' w; nlinarith⟩
lemma Modest.mul {f : (k → ℝ) → ℝ} (hf : Modest f) {c : ℝ} (hc : 0 ≤ c) : Modest fun w => c * f w := by
  obtain ⟨mf, a, b, a0, b0, h⟩ := hf
  exact ⟨mf.const_mul c, c * a, c * b, by positivity, by positivity, fun w => (mul_le_mul_of_nonneg_left (h w) hc).trans (le_of_eq (by ring))⟩
lemma modest_const (c : ℝ) : Modest fun _ : k → ℝ => c := ⟨measurable_const, |c|, 0, abs_nonneg _, le_rfl, fun w => by have := le_abs_self c; linarith⟩

/-- What is a map of `w` and a number, row by row. -/
def Flat {s : Type*} [Fintype s] (f : (k → ℝ) → s → ℝ) : Prop := ∃ (F : Matrix s k ℝ) (a : s → ℝ), ∀ w, f w = F *ᵥ w + a
lemma Flat.meas {s : Type*} [Fintype s] {f : (k → ℝ) → s → ℝ} (h : Flat f) : Measurable f := by
  obtain ⟨F, a, e⟩ := h
  rw [show f = fun w => F *ᵥ w + a from funext e]; exact (meas_mulVec measurable_const measurable_id).add_const _

/-- Products of such. -/
lemma modest_dot {s : Type*} [Fintype s] {f g : (k → ℝ) → s → ℝ} (hf : Flat f) (hg : Flat g) : Modest fun w => f w ⬝ᵥ g w := by
  have mf := hf.meas; have mg := hg.meas
  have sq : ∀ {f : (k → ℝ) → s → ℝ}, Flat f → ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ ∀ w, ∑ i, f w i ^ 2 ≤ a + b * ∑ j, w j ^ 2 := by
    rintro f ⟨F, a, e⟩
    refine ⟨2 * ∑ i, a i ^ 2, 2 * ∑ i, ∑ j, F i j ^ 2, by positivity, by positivity, fun w => ?_⟩
    rw [mul_assoc, sum_mul, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    have h1 := sum_mul_sq_le_sq_mul_sq univ (fun j => F i j) w
    have h2 : f w i = (∑ j, F i j * w j) + a i := by rw [e]; rfl
    rw [h2]; nlinarith [sq_nonneg ((∑ j, F i j * w j) - a i)]
  obtain ⟨a, b, a0, b0, h⟩ := sq hf
  obtain ⟨a', b', a0', b0', h'⟩ := sq hg
  refine ⟨meas_dot mf mg, (a + a') / 2, (b + b') / 2, by positivity, by positivity, fun w => ?_⟩
  have h1 : f w ⬝ᵥ g w ≤ (∑ i, f w i ^ 2 + ∑ i, g w i ^ 2) / 2 := by
    rw [← sum_add_distrib, sum_div, dotProduct]; exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (f w i - g w i)]
  linarith [h w, h' w]

lemma Flat.map {s p : Type*} [Fintype s] [Fintype p] {f : (k → ℝ) → s → ℝ} (h : Flat f) (M : Matrix p s ℝ) : Flat fun w => M *ᵥ f w := by
  obtain ⟨F, a, e⟩ := h
  exact ⟨M * F, M *ᵥ a, fun w => by simp only [e, mulVec_add, mulVec_mulVec]⟩
lemma Flat.sub {s : Type*} [Fintype s] {f g : (k → ℝ) → s → ℝ} (h : Flat f) (h' : Flat g) : Flat fun w => f w - g w := by
  obtain ⟨F, a, e⟩ := h; obtain ⟨F', a', e'⟩ := h'
  exact ⟨F - F', a - a', fun w => by simp only [e, e', sub_mulVec]; abel⟩
lemma flat_id : Flat fun w : k → ℝ => w := ⟨1, 0, fun w => by simp⟩
lemma flat_const {s : Type*} [Fintype s] (a : s → ℝ) : Flat fun _ : k → ℝ => a := ⟨0, a, fun w => by simp⟩

lemma modest_mean {f : (k → ℝ) → ℝ} (hf : Modest f) (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (f w) ≠ ⊤ := by
  obtain ⟨mf, a, b, a0, b0, hw⟩ := hf
  have e := mean_sq h (fun i : k => Pi.single i (1 : ℝ)) (fun _ => 0) (r := b) (c := a) b0 a0
  refine ne_top_of_le_ne_top (b := ENNReal.ofReal _) ENNReal.ofReal_ne_top (le_trans (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _) e.le)
  simpa using hw w
end Modest

/-! ### Both together -/

section Near
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ}

lemma flat_rest (D : Slow s u k O) : Flat fun w => D.rest w := by simp only [← pull_eq]; exact flat_id.map _
lemma flat_lead (D : Slow s u k O) : Flat fun w : k → ℝ => D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) := ((flat_id.map _).map _).map _

lemma slack_modest (mc : Modest cap) : Modest (slack D Z W cap) := by
  have hr := flat_rest D
  have hp := flat_lead D
  have hd := (hr.map Z).sub hp
  have h := ((mc.add (modest_dot hd (hd.map W⁻¹))).add ((modest_dot hr (hr.map Z)).mul (c := 1 / 2) (by norm_num))).add (modest_dot ((flat_const 0).sub hr) hp)
  have e : slack D Z W cap = fun w => cap w + (Z *ᵥ D.rest w - D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w))) ⬝ᵥ W⁻¹ *ᵥ (Z *ᵥ D.rest w - D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w))) + 1 / 2 * (D.rest w ⬝ᵥ Z *ᵥ D.rest w) + (0 - D.rest w) ⬝ᵥ D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) := by
    funext w; simp only [slack, zero_sub, neg_dotProduct]; ring
  rw [e]; exact h

lemma off_modest (x : s → ℝ) : Modest fun w => off D Z W w x := by
  have hy := (flat_const (k := k) x).sub (flat_rest D)
  have h := ((modest_dot hy (hy.map Z)).add (modest_dot hy (hy.map W))).mul (c := 1 / 2) (by norm_num)
  have e : (fun w => off D Z W w x) = fun w => 1 / 2 * ((x - D.rest w) ⬝ᵥ Z *ᵥ (x - D.rest w) + (x - D.rest w) ⬝ᵥ W *ᵥ (x - D.rest w)) := by funext w; rw [off]; ring
  rw [e]; exact h

lemma first_modest (mc : Modest cap) (x : s → ℝ) : Modest fun w => cap w - D.worth Z w x := by
  have h := (mc.add (modest_dot ((flat_const (k := k) 0).sub (flat_const x)) (flat_lead D))).add (modest_const (x ⬝ᵥ Z *ᵥ x / 2))
  have e : (fun w => cap w - D.worth Z w x) = fun w => cap w + (0 - x) ⬝ᵥ D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) + x ⬝ᵥ Z *ᵥ x / 2 := by funext w; simp only [Slow.worth, zero_sub, neg_dotProduct]; ring
  rw [e]; exact h

lemma gap_modest (mt : Modest top) : Modest fun w => top w - gains D P Z w := by
  have h := (mt.add ((modest_dot ((flat_const (k := k) 0).sub flat_id) (flat_id.map D.E)).mul (c := 1 / 2) (by norm_num))).add (modest_const ((lot fun o => D.κ o ⬝ᵥ (P.Q + Z) *ᵥ D.κ o) / 2))
  have e : (fun w => top w - gains D P Z w) = fun w => top w + 1 / 2 * ((0 - w) ⬝ᵥ D.E *ᵥ w) + (lot fun o => D.κ o ⬝ᵥ (P.Q + Z) *ᵥ D.κ o) / 2 := by funext w; simp only [gains, zero_sub, neg_dotProduct]; ring
  rw [e]; exact h

lemma slack_nn (H : Roofed D P Z W η b top cap) (w : k → ℝ) : 0 ≤ slack D Z W cap w := by
  have h1 := last_worth (cap := cap) H.settled H.charged w (D.rest w)
  have h2 := H.crest w (D.rest w)
  have h3 : off D Z W w (D.rest w) = 0 := by simp [off]
  rw [h3] at h1; linarith

variable {L R : Type*} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ}

lemma below_most (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) (N : ℕ) (x : s → ℝ) (r : R) :
    ∫⁻ w, bel (b' r) w * below D P top nx σ N 0 x w r ≤ N * (∫⁻ w, bel (b' r) w * ENNReal.ofReal (top w - gains D P Z w)) + (∫⁻ w, bel (b' r) w * ENNReal.ofReal (cap w - D.worth Z w x)) + ∫⁻ w, bel (b' r) w * lostR D nx σ N 0 x w r := by
  set h := b' r with hh
  have g1 := (gap_modest (D := D) (P := P) (Z := Z) mt).1.ennreal_ofReal
  have g2 := (first_modest (D := D) (Z := Z) mc x).1.ennreal_ofReal
  have m1 : Measurable fun w => ENNReal.ofReal (N * (top w - gains D P Z w)) + ENNReal.ofReal (cap w - D.worth Z w x) := ((gap_modest (D := D) (P := P) (Z := Z) mt).1.const_mul _).ennreal_ofReal.add g2
  have e : ∀ w, ENNReal.ofReal (N * (top w - gains D P Z w)) = N * ENNReal.ofReal (top w - gains D P Z w) := fun w => by rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  rw [bel_mul h _ g1, bel_add h (g1.const_mul _), bel_add h (by simpa only [e] using m1)]
  refine lintegral_mono fun w => mul_le_mul_right ?_ _
  refine (real_most H w N 0 x r).trans (le_of_eq ?_)
  rw [ENNReal.ofReal_add (mul_nonneg (Nat.cast_nonneg _) (H.gap w)) (sub_nonneg.2 (H.crest w x)), e]

lemma below_least (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) (K : Keeps D nx b' σ) (J n : ℕ) (x : s → ℝ) (r : R) :
    (J + n : ℕ) * (∫⁻ w, bel (b' r) w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal (1 - (1 - η / b) ^ J) * (∫⁻ w, bel (b' r) w * lostR D nx σ n 0 x w r) ≤ (∫⁻ w, bel (b' r) w * below D P top nx σ (J + n) 0 x w r) + ∫⁻ w, bel (b' r) w * ENNReal.ofReal (off D Z W w x + slack D Z W cap w + brings D Z W * (b / η)) := by
  set h := b' r with hh
  have g1 := (gap_modest (D := D) (P := P) (Z := Z) mt).1.ennreal_ofReal
  have ml : Measurable fun w => lostR D nx σ n 0 x w r := lostR_meas K n 0 measurable_const measurable_id measurable_const
  have ms := (((off_modest (D := D) (Z := Z) (W := W) x).add (slack_modest (D := D) (Z := Z) (W := W) mc)).add (modest_const (brings D Z W * (b / η)))).1.ennreal_ofReal
  have ms' : Measurable fun w => bel h w * ENNReal.ofReal (off D Z W w x + slack D Z W cap w + brings D Z W * (b / η)) := (bel_meas h).mul ms
  have e : ∀ w, ENNReal.ofReal ((J + n : ℕ) * (top w - gains D P Z w)) = (J + n : ℕ) * ENNReal.ofReal (top w - gains D P Z w) := fun w => by rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  rw [bel_mul h _ g1, bel_mul h _ ml, bel_add h (g1.const_mul _), ← lintegral_add_right _ ms']
  refine lintegral_mono fun w => ?_
  rw [← mul_add]
  refine mul_le_mul_right ?_ _
  have := real_least (nx := nx) (σ := σ) H w (slack_nn H w) J n 0 x r
  rwa [e] at this

variable [Nonempty k] {S : Matrix s s ℝ} {g m : ℝ} {M : Matrix k k ℝ}

universe v v' in
/-- **In real pay, an agent that takes a stray and holds it long enough falls short of the settled rule told `v` by at most about `6 √g m / (m - 1)` times what any agent does on any record**, and a log. A body settled and charged; `m >= 2` paid directions no kick ever reaches; `g` the price of telling. `r + 1` acts to hold: known from the body, for any prior, start and `N`. `X` is what the other falls short of the settled rule told `v`, or more. -/
theorem near_best (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) (hP : Missed D M m) (hS : Stores D M S g) (two : 1 < m) (m1 : m ≤ Fintype.card k) (own : ∀ (r : ℕ) (c : ℕ → ℝ) (hc : ∑ j ∈ range (r + 1), c j = 1), c r ≠ 0 → Fintype.card s ≤ r →
      ∃ β : ℝ, 0 < β ∧ ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ M *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ (D.as hc).W *ᵥ x) {ε : ℝ} (hε : 0 < ε) :
    ∃ r : ℕ, ∀ (h₀ : St k) (q₀ : k → ℝ) (x₀ : s → ℝ), ∃ C : ℝ, ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (ownNext D coin r) (ownAct D coin) N 0 x₀ w (h₀, q₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * (6 * √g * m / (m - 1))) * X + ENNReal.ofReal (C * (1 + Real.log (N + 1))) := by
  have hY := D.hY
  have g0 := hS.pos
  have d0 : 0 < m - 1 := by linarith
  have CH := H.charged
  set θ := min 1 (ε / 4) with hθd
  have hθ : 0 < θ := lt_min one_pos (by linarith)
  have θ1 : θ ≤ 1 := min_le_left _ _
  have θ2 : θ ≤ ε / 4 := min_le_right _ _
  obtain ⟨r, c, hc, top', long, price⟩ := long_hold D hθ
  obtain ⟨β, hβ, lit⟩ := own r c hc.one top' long
  obtain ⟨J, hJ⟩ := exists_pow_lt_of_lt_one (show 0 < (ε / 4) / (1 + ε) by positivity) CH.st1
  set e := 1 - (1 - η / b) ^ J with he
  have e3 : 1 + 3 * θ ≤ (1 + ε) * e := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < 1 + ε)).1 hJ
    rw [he]; nlinarith
  have e0 : 0 < e := by by_contra hn; nlinarith [mul_nonneg (by linarith : 0 ≤ 1 + ε) (neg_nonneg.2 (not_lt.1 hn))]
  refine ⟨r, fun h₀ q₀ x₀ => ?_⟩
  set F := 5 * (Fintype.card O : ℝ) with hF
  set B := (r + 1) * ((1 + θ) * (4 * (D.Y ^ 2 * ∑ j ∈ range (r + 1), c j ^ 2) * (Fintype.card k - m) / β) + 9 / 8 * (1 + 1 / θ) * Fintype.card k * F * sizes (D.as hc.one) h₀) with hB
  set A := (1 + θ) * (3 * D.Y * m * √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2)) with hA
  set fl := ∫⁻ w, bel h₀ w * ENNReal.ofReal (off D Z W w x₀ + slack D Z W cap w + brings D Z W * (b / η)) with hfl
  set fi := ∫⁻ w, bel h₀ w * ENNReal.ofReal (cap w - D.worth Z w x₀) with hfi
  have fl_fin : fl ≠ ⊤ := modest_mean (((off_modest x₀).add (slack_modest mc)).add (modest_const _)) h₀
  have fi_fin : fi ≠ ⊤ := modest_mean (first_modest mc x₀) h₀
  set c0 := (D.Y ^ 2 * (D.E⁻¹ * (spr h₀)⁻¹).trace + far D S h₀ x₀) / (2 * g) with hc0
  set F0 := A * √g / ((m - 1) * D.Y) with hF0
  have A0 : 0 ≤ A := by positivity
  have F00 : 0 ≤ F0 := by positivity
  set C := |B| + A * √(J + r + 1) + fi.toReal + F0 * |c0| + 2 * F0 / e * fl.toReal with hCd
  have fin_J := A0
  refine ⟨C, fun {L R} _ _ _ {nx b' σ} K r₀ hr N X hX => ?_⟩
  set Eb := ∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w) with hEb
  have Eb_fin : Eb ≠ ⊤ := modest_mean (gap_modest mt) h₀
  have hτ : ∀ (t : ℕ) (l : k → Bool), Measurable fun h : St k => coin t h l := coin_meas
  have lg : 1 ≤ 1 + Real.log (N + 1) := by have := Real.log_nonneg (show (1 : ℝ) ≤ N + 1 by have := Nat.cast_nonneg (α := ℝ) N; linarith); linarith
  -- the agent itself
  have up1 := below_most (b' := Prod.fst) (nx := ownNext D coin r) (σ := ownAct D coin) H mt mc N x₀ (h₀, q₀, 0, 0, x₀)
  simp only [lost_own] at up1
  have up2 := loses_dark hc (tame_any D) hθ hτ (coin_fair hc.one) hP (by linarith) m1 hβ lit h₀ N q₀ x₀
  rw [← hB] at up2
  have n0 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have J0 : (0 : ℝ) ≤ J := Nat.cast_nonneg _
  have r00 : (0 : ℝ) ≤ r := Nat.cast_nonneg _
  -- the floor under the other, on all but the last acts
  have lo : ENNReal.ofReal (A * √(N - J : ℕ)) ≤ ENNReal.ofReal (2 * F0 / e) * X + ENNReal.ofReal (2 * F0 / e * fl.toReal + F0 * |c0|) := by
    rcases le_or_gt N J with hNJ | hNJ
    · rw [Nat.sub_eq_zero_of_le hNJ]; simp
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt hNJ
    set n' := n + 1 with hn'
    have e1 : J + n + 1 - J = n' := by omega
    have e2 : J + n + 1 = J + n' := by omega
    rw [e1]
    rw [e2] at hX
    have b1 := below_least H mt mc K J n' x₀ r₀
    rw [hr] at b1
    have b2 := b1.trans (add_le_add hX le_rfl)
    rw [add_assoc] at b2
    have b3 := (ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) Eb_fin)).1 b2
    have f := floor_slow K hP hS n' r₀ x₀
    rw [hr] at f
    set Lo := ∫⁻ w, bel h₀ w * lostR D nx σ n' 0 x₀ w r₀ with hLo
    have q1 : A * √(n' : ℕ) = F0 * ((m - 1) * (D.Y * √(n' / g))) := by
      rw [hF0, Real.sqrt_div (Nat.cast_nonneg _)]; field_simp
    calc _ = ENNReal.ofReal F0 * ENNReal.ofReal ((m - 1) * (D.Y * √(n' / g))) := by rw [q1, ENNReal.ofReal_mul F00]
      _ ≤ ENNReal.ofReal F0 * (2 * Lo + ENNReal.ofReal c0) := mul_le_mul_right f _
      _ = ENNReal.ofReal (2 * F0 / e) * (ENNReal.ofReal e * Lo) + ENNReal.ofReal F0 * ENNReal.ofReal c0 := by
        rw [mul_add, ← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul F00]
        rw [show F0 * 2 = 2 * F0 / e * e by field_simp, ENNReal.ofReal_mul (by positivity)]
      _ ≤ ENNReal.ofReal (2 * F0 / e) * (X + fl) + ENNReal.ofReal F0 * ENNReal.ofReal |c0| := add_le_add (mul_le_mul_right b3 _) (mul_le_mul_right (ENNReal.ofReal_le_ofReal (le_abs_self _)) _)
      _ = _ := by
        have : fl = ENNReal.ofReal fl.toReal := (ENNReal.ofReal_toReal fl_fin).symm
        rw [mul_add, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (by positivity : 0 ≤ 2 * F0 / e), ENNReal.ofReal_mul F00, ← this, add_assoc]
  have fac : 2 * F0 / e ≤ (1 + ε) * (6 * √g * m / (m - 1)) := by
    have p1 : √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2) ≤ 1 + θ := by
      refine (Real.sqrt_le_sqrt price).trans ?_
      rw [Real.sqrt_le_left (by positivity)]; nlinarith
    have p2 : (1 + θ) * √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2) ≤ (1 + ε) * e := by
      refine (mul_le_mul_of_nonneg_left p1 (by positivity)).trans ?_; nlinarith
    have p3 : 2 * F0 = (1 + θ) * √((r + 1) * ∑ j ∈ range (r + 1), c j ^ 2) * (6 * √g * m / (m - 1)) := by rw [hF0, hA]; field_simp; ring
    rw [div_le_iff₀ e0, p3]
    calc _ ≤ (1 + ε) * e * (6 * √g * m / (m - 1)) := mul_le_mul_of_nonneg_right p2 (by positivity)
      _ = _ := by ring
  have root : A * √(N + r + 1) ≤ A * √(N - J : ℕ) + A * √(J + r + 1) := by
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩) A0
    have h1 : (N : ℝ) ≤ (N - J : ℕ) + J := by exact_mod_cast Nat.sub_le_iff_le_add.1 le_rfl
    rw [add_sq, Real.sq_sqrt (Nat.cast_nonneg _), Real.sq_sqrt (by positivity)]
    have : 0 ≤ 2 * √((N - J : ℕ) : ℝ) * √(J + r + 1) := by positivity
    linarith
  have up3 : ENNReal.ofReal ((1 + θ) * (3 * D.Y * m * √((r + 1) * (∑ j ∈ range (r + 1), c j ^ 2) * (N + r + 1))) + B * (1 + Real.log (N + 1))) ≤ ENNReal.ofReal (A * √(N - J : ℕ)) + ENNReal.ofReal (A * √(J + r + 1) + |B| * (1 + Real.log (N + 1))) := by
    rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [Real.sqrt_mul (by positivity)]
    have := mul_le_mul_of_nonneg_right (le_abs_self B) (by linarith : 0 ≤ 1 + Real.log (N + 1 : ℝ))
    calc _ = A * √(N + r + 1) + B * (1 + Real.log (N + 1)) := by rw [hA]; ring
      _ ≤ _ := by linarith
  have fi' : fi = ENNReal.ofReal fi.toReal := (ENNReal.ofReal_toReal fi_fin).symm
  refine up1.trans ((add_le_add le_rfl (up2.trans (up3.trans (add_le_add lo le_rfl)))).trans ?_)
  change N * Eb + fi + _ ≤ _
  rw [fi']
  calc _ = N * Eb + ENNReal.ofReal (2 * F0 / e) * X + (ENNReal.ofReal fi.toReal + ENNReal.ofReal (2 * F0 / e * fl.toReal + F0 * |c0|) + ENNReal.ofReal (A * √(J + r + 1) + |B| * (1 + Real.log (N + 1)))) := by ring
    _ ≤ _ := by
      refine add_le_add (add_le_add le_rfl (mul_le_mul_left (ENNReal.ofReal_le_ofReal fac) _)) ?_
      rw [← ENNReal.ofReal_add ENNReal.toReal_nonneg (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      set y := 1 + Real.log (N + 1 : ℝ)
      have a1 : A * √(J + r + 1) ≤ A * √(J + r + 1) * y := le_mul_of_one_le_right (by positivity) lg
      have a2 : fi.toReal ≤ fi.toReal * y := le_mul_of_one_le_right ENNReal.toReal_nonneg lg
      have a3 : F0 * |c0| ≤ F0 * |c0| * y := le_mul_of_one_le_right (by positivity) lg
      have a4 : 2 * F0 / e * fl.toReal ≤ 2 * F0 / e * fl.toReal * y := le_mul_of_one_le_right (by positivity) lg
      rw [hCd]; linarith
end Near

/-! ### Which bodies -/

section Which
variable {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O]
variable {D : Slow s u k O} {P : Moves s u} {Z : Matrix s s ℝ}

/-- **Every body that charges each place is one**: `Q > 0`, `R >= 0`, `Z >= 0`. -/
theorem roofed_all (h : Settled P Z D) (hQ : P.Q.PosDef) (hR : P.R.PosSemidef) (hZ : Z.PosSemidef) : ∃ b top cap, Roofed D P Z P.Q 1 b top cap ∧ Modest top ∧ Modest cap := by
  have z0 : ∀ y, 0 ≤ y ⬝ᵥ Z *ᵥ y := fun y => by simpa using hZ.dotProduct_mulVec_nonneg y
  have r0 : ∀ y, 0 ≤ y ⬝ᵥ P.R *ᵥ y := fun y => by simpa using hR.dotProduct_mulVec_nonneg y
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor (hQ.add_posSemidef hZ)
  obtain ⟨a, a0, ha⟩ := held_by hQ J
  have ch : Charged P Z P.Q 1 (a + 1) := by
    refine ⟨hQ, one_pos, le_rfl, by linarith, z0, fun y => ?_, fun y e => by linarith [r0 e]⟩
    have h1 := root_form J y
    rw [← hJ, add_mulVec, dotProduct_add] at h1
    linarith [ha y, form_nonneg hQ y]
  have hv : Flat fun w : k → ℝ => D.Hᵀ *ᵥ w := flat_id.map _
  have hp : Flat fun w : k → ℝ => (1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w) := hv.map _
  refine ⟨a + 1, fun w => 1 / 2 * (D.Hᵀ *ᵥ w ⬝ᵥ P.Q⁻¹ *ᵥ (D.Hᵀ *ᵥ w)), fun w => 1 / 2 * (((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)) ⬝ᵥ P.Q⁻¹ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w))), ⟨h, ch, fun w x a => ?_, fun w x => ?_⟩,
    (modest_dot hv (hv.map _)).mul (by norm_num), (modest_dot hp (hp.map _)).mul (by norm_num)⟩
  · refine (lot_le fun o => ?_).trans (lot_const _).le
    have h1 := upto hQ (D.Hᵀ *ᵥ w) (come D x a o)
    rw [dotProduct_comm (D.Hᵀ *ᵥ w) (come D x a o)] at h1
    simp only [Moves.pays]; linarith [r0 a]
  · set p := (1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w) with hpd
    have h1 := upto hQ p (D.L *ᵥ x)
    have h2 : x ⬝ᵥ D.Lᵀ *ᵥ p = p ⬝ᵥ D.L *ᵥ x := by rw [dotProduct_mulVec x, vecMul_transpose, dotProduct_comm]
    have h3 := keeps_form D h x
    have h4 : x ⬝ᵥ (D.Kᵀ * P.R * D.K) *ᵥ x = (D.K *ᵥ x) ⬝ᵥ P.R *ᵥ (D.K *ᵥ x) := by rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec x D.Kᵀ, vecMul_transpose]
    simp only [add_mulVec, dotProduct_add] at h3
    rw [h4] at h3
    rw [Slow.worth, ← hpd, h2]
    linarith [z0 (D.L *ᵥ x), r0 (D.K *ᵥ x)]

/-- What a place may be worth at most, where every place has yet a price. -/
lemma crest_pos (hZ : Z.PosDef) : ∃ cap, (∀ w x, D.worth Z w x ≤ cap w) ∧ Modest cap := by
  have hp := flat_lead D
  refine ⟨fun w => 1 / 2 * ((D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w))) ⬝ᵥ Z⁻¹ *ᵥ (D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w)))), fun w x => ?_, (modest_dot hp (hp.map _)).mul (by norm_num)⟩
  have h1 := upto hZ (D.Lᵀ *ᵥ ((1 - D.L)ᵀ⁻¹ *ᵥ (D.Hᵀ *ᵥ w))) x
  rw [dotProduct_comm _ x] at h1
  rw [Slow.worth]; linarith

/-- Without kicks all paid directions are missed. -/
lemma missed_still (still : ∀ o, D.κ o = 0) : Missed D D.E⁻¹ (Fintype.card k) where
  symm := by rw [transpose_nonsing_inv, D.E_symm]
  proj := by rw [nonsing_inv_mul _ D.E_unit, Matrix.one_mul]
  calm i o := by simp [still]
  many := by rw [mul_nonsing_inv _ D.E_unit, trace_one]

lemma lit_still {n : ℕ} {c : ℕ → ℝ} (hc : ∑ j ∈ range n, c j = 1) : ∃ β : ℝ, 0 < β ∧ ∀ x, β * (x ⬝ᵥ D.E *ᵥ x - (D.E *ᵥ x) ⬝ᵥ D.E⁻¹ *ᵥ (D.E *ᵥ x)) ≤ x ⬝ᵥ (D.as hc).W *ᵥ x :=
  ⟨1, one_pos, fun x => by rw [mulVec_mulVec _ D.E⁻¹, nonsing_inv_mul _ D.E_unit, one_mulVec, dotProduct_comm (D.E *ᵥ x) x, sub_self, mul_zero]; exact W_nn _⟩

end Which

universe v v' in
/-- **For every body that is settled and charges each place**: it has `m` paid directions no kick ever reaches and a price of telling `g`, and where `m >= 2` the agent with coins that holds each stray `r + 1` acts falls short of the settled rule told `v` by at most about `6 √g m / (m - 1)` times what any agent does on any record, and a log, in real pay. -/
theorem near_best_all {s u k O : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Nonempty k] [Fintype O] [Nonempty O] {D : Slow s u k O} {P : Moves s u} {Z W : Matrix s s ℝ} {η b : ℝ} {top cap : (k → ℝ) → ℝ}
    (H : Roofed D P Z W η b top cap) (mt : Modest top) (mc : Modest cap) : ∃ (m : ℕ) (g : ℝ), 0 < g ∧ (∃ M, Missed D M m) ∧ (2 ≤ m → ∀ ε : ℝ, 0 < ε → ∃ r : ℕ, ∀ (h₀ : St k) (q₀ : k → ℝ) (x₀ : s → ℝ), ∃ C : ℝ,
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (s → ℝ) → ℝ → R} {b' : R → St k} {σ : ℕ → R → L → u → ℝ} (_ : Keeps D nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below D P top nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + X →
      ∫⁻ w, bel h₀ w * below D P top (ownNext D coin r) (ownAct D coin) N 0 x₀ w (h₀, q₀, 0, 0, x₀) ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D P Z w)) + ENNReal.ofReal ((1 + ε) * (6 * √g * m / (m - 1))) * X + ENNReal.ofReal (C * (1 + Real.log (N + 1)))) := by
  obtain ⟨m, M, hm, hM, lit⟩ := missed_any D
  obtain ⟨g, S, hS⟩ := stores_charged H.settled H.charged
  exact ⟨m, g, hS.pos, ⟨M, hM⟩, fun two ε hε => near_best H mt mc hM (hS.some hM) (by exact_mod_cast two) (by exact_mod_cast hm) lit hε⟩

section Cart
open scoped Kronecker
variable {O : Type*} [Fintype O] [Nonempty O]

lemma cart_charged : Charged (cartP (Fin 2)) (1 ⊗ₖ !![2, 3; 3, 6]) (1 ⊗ₖ !![1 / 4, 0; 0, 1 / 4]) (1 / 4) 32 := by
  refine ⟨two_pos (by norm_num) (by norm_num), by norm_num, by norm_num, by norm_num, fun y => ?_, fun y => ?_, fun y e => ?_⟩
  · rw [two_form]; exact sum_nonneg fun i _ => by nlinarith [sq_nonneg (2 * y (i, 0) + 3 * y (i, 1)), sq_nonneg (y (i, 1))]
  · rw [two_form, two_form, ← sum_add_distrib, mul_sum]
    exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (23 * y (i, 0) - 12 * y (i, 1)), sq_nonneg (y (i, 1))]
  · set z := (cartP (Fin 2)).A *ᵥ y + (cartP (Fin 2)).B *ᵥ e with hz
    have z0 : ∀ i, z (i, 0) = y (i, 0) + y (i, 1) := fun i => by
      simp [hz, cartP, cartA, cartB, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]
    have z1 : ∀ i, z (i, 1) = y (i, 1) + e (i, 0) := fun i => by
      simp [hz, cartP, cartA, cartB, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]
    have eR : e ⬝ᵥ (cartP (Fin 2)).R *ᵥ e = ∑ i, 3 * e (i, 0) ^ 2 := by
      simp only [cartP, mulVec, dotProduct, Fintype.sum_prod_type, kroneckerMap_apply, Matrix.one_apply, ite_mul, one_mul, zero_mul]
      refine sum_congr rfl fun i _ => ?_
      simp; ring
    have eQ : z ⬝ᵥ (cartP (Fin 2)).Q *ᵥ z = ∑ i, z (i, 0) ^ 2 := by
      change z ⬝ᵥ (1 ⊗ₖ !![1, 0; 0, 0]) *ᵥ z = _
      rw [two_form]; exact sum_congr rfl fun i _ => by ring
    rw [two_form, two_form, eR, eQ, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [z0, z1]
    nlinarith [sq_nonneg (y (i, 1) - 3 * (y (i, 0) + y (i, 1))), sq_nonneg (y (i, 1) - 4 * e (i, 0)), sq_nonneg (y (i, 1)), sq_nonneg (y (i, 0) + y (i, 1)), sq_nonneg (e (i, 0))]

variable {κ : O → Fin 2 × Fin 2 → ℝ} {even : ∑ o, κ o = 0} {Y : ℝ} {hY : 0 < Y}

lemma cart_Q (z : Fin 2 × Fin 2 → ℝ) : z ⬝ᵥ (cartP (Fin 2)).Q *ᵥ z = ∑ i, z (i, 0) ^ 2 := by
  change z ⬝ᵥ (1 ⊗ₖ !![1, 0; 0, 0]) *ᵥ z = _
  rw [two_form]; exact sum_congr rfl fun i _ => by ring

lemma cart_H (z : Fin 2 × Fin 2 → ℝ) (i) : ((cart (Fin 2) κ even Y hY).H *ᵥ z) i = z (i.1, 0) := by
  obtain ⟨i, a⟩ := i; fin_cases a
  change (cartH (Fin 2) *ᵥ z) _ = _
  simp [cartH, mulVec, dotProduct, Fintype.sum_prod_type, Matrix.one_apply]

lemma cart_R : (cartP (Fin 2)).R.PosSemidef := by
  have : (cartP (Fin 2)).R = (3 : ℝ) • 1 := by
    ext ⟨i, a⟩ ⟨j, b⟩; fin_cases a; fin_cases b
    by_cases h : i = j <;> simp [cartP, kroneckerMap_apply, h]
  rw [this]; exact (PosDef.one.smul (by norm_num)).posSemidef

lemma cart_Z : ((1 : Matrix (Fin 2) (Fin 2) ℝ) ⊗ₖ !![(2 : ℝ), 3; 3, 6]).PosDef := two_pos (by norm_num) (by norm_num)

lemma cart_roofed : ∃ cap, Roofed (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (1 ⊗ₖ !![2, 3; 3, 6]) (1 ⊗ₖ !![1 / 4, 0; 0, 1 / 4]) (1 / 4) 32 (fun w => 1 / 2 * (w ⬝ᵥ w)) cap ∧ Modest cap := by
  obtain ⟨cap, h1, h2⟩ := crest_pos (D := cart (Fin 2) κ even Y hY) cart_Z
  refine ⟨cap, ⟨cart_settled, cart_charged, fun w x a => ?_, h1⟩, h2⟩
  refine (lot_le fun o => ?_).trans (lot_const _).le
  generalize come (cart (Fin 2) κ even Y hY) x a o = z
  have r := cart_R.dotProduct_mulVec_nonneg a
  rw [star_trivial] at r
  have e : z ⬝ᵥ (cart (Fin 2) κ even Y hY).Hᵀ *ᵥ w = ∑ i : Fin 2, z (i, 0) * w (i, 0) := by
    rw [dotProduct_mulVec, vecMul_transpose, dotProduct, Fintype.sum_prod_type]
    exact sum_congr rfl fun i _ => by rw [Fin.sum_univ_one, cart_H]
  have e2 : w ⬝ᵥ w = ∑ i : Fin 2, w (i, 0) * w (i, 0) := by rw [dotProduct, Fintype.sum_prod_type]; exact sum_congr rfl fun i _ => by rw [Fin.sum_univ_one]
  have k : (∑ i : Fin 2, z (i, 0) * w (i, 0)) ≤ (∑ i : Fin 2, z (i, 0) ^ 2) / 2 + (∑ i : Fin 2, w (i, 0) * w (i, 0)) / 2 := by
    rw [sum_div, sum_div, ← sum_add_distrib]; exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (z (i, 0) - w (i, 0))]
  rw [Moves.pays, e, cart_Q, e2]; linarith

/-- To rest at a place takes no push, so a place strayed to costs what it tells: `g = 1`. -/
lemma cart_stores : Stores (cart (Fin 2) κ even Y hY) (cart (Fin 2) κ even Y hY).E⁻¹ ((1 : ℝ) • 1 ⊗ₖ !![2, 3; 3, 6]) 1 :=
  stores_rest cart_settled cart_Z cart_R one_pos fun x => by
    rw [cart_E, inv_one, one_mulVec, cart_Q, dotProduct, Fintype.sum_prod_type, one_mul]
    exact (sum_congr rfl fun i _ => by rw [Fin.sum_univ_one, cart_H]; ring).le

universe v v' in
/-- **Place and speed on two lines, no kicks: coins held long enough are within 12 of any agent, and a log**, in real pay, for any chance in the pay, any prior and start. Without the `1 + ε` hidden: any factor above 12, by how long one holds. -/
theorem cart_near (still : ∀ o, κ o = 0) {ε : ℝ} (hε : 0 < ε) : ∃ r : ℕ, ∀ (h₀ : St (Fin 2 × Fin 1)) (q₀ : Fin 2 × Fin 1 → ℝ) (x₀ : Fin 2 × Fin 2 → ℝ), ∃ C : ℝ,
      ∀ {L : Type v} {R : Type v'} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (Fin 2 × Fin 2 → ℝ) → ℝ → R} {b' : R → St (Fin 2 × Fin 1)} {σ : ℕ → R → L → Fin 2 × Fin 1 → ℝ} (_ : Keeps (cart (Fin 2) κ even Y hY) nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ) (X : ℝ≥0∞),
      ∫⁻ w, bel h₀ w * below (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (fun w => 1 / 2 * (w ⬝ᵥ w)) nx σ N 0 x₀ w r₀ ≤ N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (1 / 2 * (w ⬝ᵥ w) - gains (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (1 ⊗ₖ !![2, 3; 3, 6]) w)) + X →
      ∫⁻ w, bel h₀ w * below (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (fun w => 1 / 2 * (w ⬝ᵥ w)) (ownNext (cart (Fin 2) κ even Y hY) coin r) (ownAct (cart (Fin 2) κ even Y hY) coin) N 0 x₀ w (h₀, q₀, 0, 0, x₀) ≤
        N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (1 / 2 * (w ⬝ᵥ w) - gains (cart (Fin 2) κ even Y hY) (cartP (Fin 2)) (1 ⊗ₖ !![2, 3; 3, 6]) w)) + ENNReal.ofReal ((1 + ε) * 12) * X + ENNReal.ofReal (C * (1 + Real.log (N + 1))) := by
  obtain ⟨cap, H, mc⟩ := cart_roofed (κ := κ) (even := even) (hY := hY)
  have mt : Modest fun w : Fin 2 × Fin 1 → ℝ => 1 / 2 * (w ⬝ᵥ w) := (modest_dot flat_id flat_id).mul (by norm_num)
  have h := near_best.{v, v'} H mt mc (missed_still (D := cart (Fin 2) κ even Y hY) still) cart_stores (by simp) le_rfl (fun r c hc _ _ => lit_still hc) hε
  have e : (6 * √1 * (Fintype.card (Fin 2 × Fin 1) : ℝ) / (Fintype.card (Fin 2 × Fin 1) - 1)) = 12 := by simp; norm_num
  rw [e] at h; exact h
end Cart

/-! ### A place that springs to the other side -/

section Flip
variable (ι : Type*) [Fintype ι] [DecidableEq ι]

/-- `x' = a - x` on every line, paid `x' · v - x'² / 2 - S (S - 1) a² / 2`. -/
def flipP (S : ℝ) : Moves ι ι where
  A := (-1 : ℝ) • 1
  B := 1
  Q := 1
  R := (S * (S - 1)) • 1
  hQ := by simp
  hR := by simp

lemma flip_L (S : ℝ) : ((-1 : ℝ) • 1 - 1 * (-(1 / S)) • 1 : Matrix ι ι ℝ) = (-(1 - 1 / S)) • 1 := by
  rw [Matrix.one_mul, ← sub_smul]; congr 1; ring

lemma flip_inv {S : ℝ} (hS : 1 < S) : (1 - ((-1 : ℝ) • 1 - 1 * (-(1 / S)) • 1) : Matrix ι ι ℝ) * ((S / (2 * S - 1)) • 1) = 1 := by
  have h : 2 * S - 1 ≠ 0 := by linarith
  have h0 : S ≠ 0 := by linarith
  rw [flip_L, show (1 : Matrix ι ι ℝ) - (-(1 - 1 / S)) • 1 = (2 - 1 / S) • 1 by nth_rw 1 [← one_smul ℝ (1 : Matrix ι ι ℝ)]; rw [← sub_smul]; congr 1; ring,
    smul_mul_smul_comm, Matrix.one_mul, show (2 - 1 / S) * (S / (2 * S - 1)) = 1 by field_simp, one_smul]

/-- **A place that springs to the other side at each act, where acts cost**: to rest at a place takes a push at each act, to swing between a place and its other side takes none. Each line by itself, no kicks. The settled rule is `a = v / (S (2 S - 1)) + x / S`. -/
noncomputable def flip (S : ℝ) (hS : 1 < S) (Y : ℝ) (hY : 0 < Y) : Slow ι ι ι Unit where
  A := (-1 : ℝ) • 1
  B := 1
  H := 1
  K := (-(1 / S)) • 1
  M := (S ^ 2) • 1
  hM := PosDef.one.smul (by positivity)
  κ := fun _ => 0
  even := by simp
  Y := Y
  hY := hY
  hold := (isUnit_iff_isUnit_det _).1 (IsUnit.of_mul_eq_one _ (flip_inv ι hS))
  all := can_hold ((isUnit_iff_isUnit_det _).1 (IsUnit.of_mul_eq_one _ (flip_inv ι hS))) fun z => ⟨z, (2 : ℝ) • z, by
    rw [smul_mulVec, one_mulVec, one_mulVec, ← add_smul]; norm_num, by rw [one_mulVec]⟩

variable {ι} {S : ℝ} {hS : 1 < S} {Y : ℝ} {hY : 0 < Y}

/-- What of `v` it rests at. -/
noncomputable def bit (S : ℝ) : ℝ := 1 / (2 * S - 1) ^ 2
/-- What is left of a place after an act. -/
noncomputable def back (S : ℝ) : ℝ := -(1 - 1 / S)

lemma back_one (hS : 1 < S) : 1 - back S = (2 * S - 1) / S := by
  have h0 : S ≠ 0 := by linarith
  rw [back]; field_simp; ring

lemma flip_Leq : (flip ι S hS Y hY).L = back S • 1 := flip_L ι S
lemma flip_G : (flip ι S hS Y hY).G = ((1 - back S) * bit S) • 1 := by
  have hM : (flip ι S hS Y hY).M⁻¹ = (1 / S ^ 2) • 1 := by
    refine inv_eq_right_inv ?_
    change (S ^ 2) • (1 : Matrix ι ι ℝ) * _ = 1
    have : S ≠ 0 := by linarith
    rw [smul_mul_smul_comm, Matrix.one_mul, show S ^ 2 * (1 / S ^ 2) = 1 by field_simp, one_smul]
  have hL : (1 - (flip ι S hS Y hY).L)⁻¹ = (S / (2 * S - 1)) • 1 := inv_eq_right_inv (flip_inv ι hS)
  rw [Slow.G, hM, ← transpose_nonsing_inv, hL]
  change _ * ((1 : Matrix ι ι ℝ)ᵀ * (_ * (1 : Matrix ι ι ℝ)ᵀ)) = _
  have h : 2 * S - 1 ≠ 0 := by linarith
  have h0 : S ≠ 0 := by linarith
  rw [transpose_one, Matrix.one_mul, Matrix.mul_one, transpose_smul, transpose_one, smul_mul_smul_comm, Matrix.one_mul, back_one hS, bit]
  congr 1; generalize 2 * S - 1 = d at h; field_simp

lemma flip_E : (flip ι S hS Y hY).E = bit S • 1 := by
  rw [Slow.E, flip_G]; change _ * ((S ^ 2) • (1 : Matrix ι ι ℝ)) * _ = _
  have h : 2 * S - 1 ≠ 0 := by linarith
  have h0 : S ≠ 0 := by linarith
  rw [transpose_smul, transpose_one, smul_mul_smul_comm, smul_mul_smul_comm, Matrix.one_mul, Matrix.one_mul, back_one hS, bit]
  congr 1; generalize 2 * S - 1 = d at h; field_simp

lemma flip_settled : Settled (flipP ι S) ((S - 1) • 1) (flip ι S hS Y hY) := by
  have h0 : S ≠ 0 := by linarith
  have q : (flipP ι S).Q + (S - 1) • 1 = S • 1 := by
    change (1 : Matrix ι ι ℝ) + _ = _; nth_rw 1 [← one_smul ℝ (1 : Matrix ι ι ℝ)]; rw [← add_smul]; congr 1; ring
  have hM : (flip ι S hS Y hY).M⁻¹ = (1 / S ^ 2) • 1 := by
    refine inv_eq_right_inv ?_
    change (S ^ 2) • (1 : Matrix ι ι ℝ) * _ = 1
    rw [smul_mul_smul_comm, Matrix.one_mul, show S ^ 2 * (1 / S ^ 2) = 1 by field_simp, one_smul]
  refine ⟨by simp, rfl, rfl, ?_, ?_, ?_⟩
  · rw [q]; change (S ^ 2) • (1 : Matrix ι ι ℝ) = (S * (S - 1)) • 1 + 1ᵀ * S • 1 * 1
    rw [transpose_one, Matrix.one_mul, Matrix.mul_one, ← add_smul]; congr 1; ring
  · rw [hM, q]; change (-(1 / S)) • (1 : Matrix ι ι ℝ) = _ * (1ᵀ * S • 1 * (-1 : ℝ) • 1)
    rw [transpose_one, Matrix.one_mul, smul_mul_smul_comm, smul_mul_smul_comm, Matrix.one_mul, Matrix.one_mul]; congr 1; field_simp
  · rw [q]; change _ = ((-1 : ℝ) • (1 : Matrix ι ι ℝ))ᵀ * S • 1 * (-1 : ℝ) • 1 - ((-1 : ℝ) • (1 : Matrix ι ι ℝ))ᵀ * S • 1 * 1 * (-(1 / S)) • 1
    rw [transpose_smul, transpose_one, Matrix.mul_one, smul_mul_smul_comm, smul_mul_smul_comm, smul_mul_smul_comm, Matrix.one_mul, Matrix.one_mul, ← sub_smul]; congr 1; field_simp

/-- It charges each place, so all of `near_best_all` holds of it. -/
theorem flip_roofed : ∃ b top cap, Roofed (flip ι S hS Y hY) (flipP ι S) ((S - 1) • 1) (flipP ι S).Q 1 b top cap ∧ Modest top ∧ Modest cap :=
  roofed_all flip_settled PosDef.one (PosSemidef.one.smul (mul_nonneg (by linarith) (by linarith))) (PosSemidef.one.smul (by linarith))

lemma flip_rest (w : ι → ℝ) : (flip ι S hS Y hY).rest w = bit S • w := by
  have h := (flip ι S hS Y hY).rest_paid w
  rw [flip_E] at h
  change (1 : Matrix ι ι ℝ) *ᵥ _ = _ at h
  rwa [one_mulVec, smul_mulVec, one_mulVec] at h

lemma flip_act (w x : ι → ℝ) : (flip ι S hS Y hY).act w x = ((1 - back S) * bit S) • w + (1 / S) • x := by
  rw [Slow.act, flip_G]; change _ - ((-(1 / S)) • (1 : Matrix ι ι ℝ)) *ᵥ x = _
  rw [smul_mulVec, smul_mulVec, one_mulVec, one_mulVec, neg_smul, sub_neg_eq_add]

lemma flip_lacks (w x a : ι → ℝ) : (flip ι S hS Y hY).lacks w x a = S ^ 2 / 2 * ∑ j, (a j - ((1 - back S) * bit S * w j + 1 / S * x j)) ^ 2 := by
  rw [Slow.lacks, flip_act]; change _ ⬝ᵥ (S ^ 2 • (1 : Matrix ι ι ℝ)) *ᵥ _ / 2 = _
  rw [smul_mulVec, one_mulVec, dotProduct_smul, dotProduct, smul_eq_mul, mul_div_right_comm]
  congr 1; exact sum_congr rfl fun j _ => (sq _).symm

/-! What a held stray may yet tell of one line, `i` acts of it left, at `z` off the best place, going to `X` off it. -/

noncomputable def yet (S : ℝ) (i : ℕ) (X z : ℝ) : ℝ :=
  if i = 0 then 8 * S * z ^ 2 else 2 * i * X ^ 2 + 2 * S * (z - X) ^ 2 + 16 * S * (X ^ 2 + (back S ^ 2) ^ i * (z - X) ^ 2)

lemma yet_nn (hS : 1 < S) (i X z) : 0 ≤ yet S i X z := by unfold yet; split_ifs <;> positivity

lemma back_sq (hS : 1 < S) : back S ^ 2 ≤ 1 ∧ (2 + 2 * S) * back S ^ 2 ≤ 2 * S := by
  have h0 : 0 < S := by linarith
  have e : back S ^ 2 = (S - 1) ^ 2 / S ^ 2 := by rw [back]; field_simp
  rw [e]; constructor
  · rw [div_le_one (by positivity)]; nlinarith
  · rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith [mul_pos h0 h0]

/-- Within a stretch what is told was laid by at its start. -/
lemma yet_step (hS : 1 < S) (i : ℕ) (X z : ℝ) : (back S * z + (1 - back S) * X) ^ 2 + yet S i X (back S * z + (1 - back S) * X) ≤ yet S (i + 1) X z := by
  obtain ⟨b1, b2⟩ := back_sq hS
  set ℓ := back S
  set u := z - X with hu
  have e : ℓ * z + (1 - ℓ) * X = X + ℓ * u := by rw [hu]; ring
  have sq : (X + ℓ * u) ^ 2 ≤ 2 * X ^ 2 + 2 * (ℓ ^ 2 * u ^ 2) := by nlinarith [sq_nonneg (X - ℓ * u)]
  have u0 := sq_nonneg u
  have m1 := mul_le_mul_of_nonneg_right b1 u0
  have m2 := mul_le_mul_of_nonneg_right b2 u0
  rw [e, yet, yet, ite_eq_right (Nat.succ_ne_zero i), ← hu]
  rcases Nat.eq_zero_or_pos i with h | h
  · subst h; simp only [ite_true]; push_cast
    have := mul_le_mul_of_nonneg_left sq (by linarith : (0 : ℝ) ≤ 8 * S)
    have : u ^ 2 ≤ S * u ^ 2 := le_mul_of_one_le_left u0 hS.le
    linarith
  · rw [ite_eq_right h.ne', show X + ℓ * u - X = ℓ * u by ring, mul_pow ℓ u, pow_succ (ℓ ^ 2) i]; push_cast
    linarith

/-- And a stretch pays for what it lays by, with what the last place may tell, if it is `2 S` acts long. -/
lemma yet_start (hS : 1 < S) {r : ℕ} (hr : 2 * S ≤ r + 1) (X z : ℝ) : (back S * z + (1 - back S) * X) ^ 2 + yet S r X (back S * z + (1 - back S) * X) ≤ yet S 0 X z + 14 * (r + 1) * X ^ 2 := by
  have h0 : 0 < S := by linarith
  refine (yet_step hS r X z).trans ?_
  have small : (back S ^ 2) ^ (r + 1) ≤ 1 / 8 := by
    have e1 : |back S| ≤ Real.exp (-(1 / S)) := by
      rw [back, abs_neg, abs_of_nonneg (by rw [sub_nonneg, div_le_one h0]; exact hS.le)]
      have := Real.add_one_le_exp (-(1 / S)); linarith
    calc (back S ^ 2) ^ (r + 1) = |back S| ^ (2 * (r + 1)) := by rw [← sq_abs, ← pow_mul]
      _ ≤ Real.exp (-(1 / S)) ^ (2 * (r + 1)) := pow_le_pow_left₀ (abs_nonneg _) e1 _
      _ = Real.exp (-(2 * (r + 1) / S)) := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
      _ ≤ Real.exp (-(3 * Real.log 2)) := Real.exp_le_exp.2 (by
        have h1 : 4 ≤ 2 * (r + 1 : ℝ) / S := by rw [le_div_iff₀ h0]; linarith
        have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num); linarith)
      _ = _ := by rw [Real.exp_neg, ← Real.log_rpow (by norm_num), Real.exp_log (by positivity)]; norm_num
  rw [yet, yet, ite_eq_right (Nat.succ_ne_zero r)]; simp only [ite_true]; push_cast
  set u2 := (z - X) ^ 2 with hu
  have u0 : 0 ≤ u2 := sq_nonneg _
  have h1 : u2 ≤ 2 * z ^ 2 + 2 * X ^ 2 := by rw [hu]; nlinarith [sq_nonneg (z + X)]
  have h2 := mul_le_mul_of_nonneg_right small u0
  have h3 := mul_le_mul_of_nonneg_left h2 (by linarith : (0 : ℝ) ≤ 16 * S)
  have h4 := mul_le_mul_of_nonneg_left h1 (by linarith : (0 : ℝ) ≤ 4 * S)
  have h5 := mul_le_mul_of_nonneg_right hr (sq_nonneg X)
  linarith

end Flip

/-! ### Holding there -/

section Hold
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {S : ℝ} {hS : 1 < S} {Y : ℝ} {hY : 0 < Y} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {τ : ℕ → St ι → Λ → ι → ℝ} {r : ℕ}

lemma bit_pos (hS : 1 < S) : 0 < bit S := by have : 0 < 2 * S - 1 := by linarith
                                             unfold bit; positivity

lemma flip_drive (z e : ι → ℝ) (j : ι) : drive (flip ι S hS Y hY) z e j = back S * z j + e j := by
  rw [drive, flip_Leq]; change ((back S • (1 : Matrix ι ι ℝ)) *ᵥ z + (1 : Matrix ι ι ℝ) *ᵥ e) j = _
  rw [smul_mulVec, one_mulVec, one_mulVec]; rfl

/-- What the held stray may yet tell, and what is owed for it. -/
noncomputable def laid (S : ℝ) (R : Own ι ι) (w z : ι → ℝ) : ℝ := (bit S)⁻¹ * ∑ j, yet S R.2.2.1 (bit S * (R.2.1 j - w j)) (z j)
noncomputable def owed (S : ℝ) (R : Own ι ι) (w : ι → ℝ) : ℝ := (bit S)⁻¹ * (14 * R.2.2.1 * ∑ j, (bit S * (R.2.1 j - w j)) ^ 2)

lemma owed_modest (R : Own ι ι) (hS : 1 < S) : Modest (owed S R) := by
  have hf : Flat fun w : ι → ℝ => bit S • (R.2.1 - w) := ⟨(-bit S) • 1, bit S • R.2.1, fun w => by rw [smul_mulVec, one_mulVec]; module⟩
  have h := ((modest_dot hf hf).mul (c := 14 * R.2.2.1) (by positivity)).mul (inv_nonneg.2 (bit_pos hS).le)
  have e : owed S R = fun w => (bit S)⁻¹ * (14 * R.2.2.1 * ((bit S • (R.2.1 - w)) ⬝ᵥ (bit S • (R.2.1 - w)))) := by
    funext w; rw [owed, dotProduct]; congr 2; exact sum_congr rfl fun j _ => by simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul]; ring
  rw [e]; exact h

/-- **Any agent that holds what it takes for `2 S` acts or more loses `√N` there at a rate no body slows**: `(m - 1) Y √(N / 14) / 2`, whatever `S` is. Coins, one price, or any other. -/
theorem hold_least (hS : 1 < S) (hτ : ∀ t l, Measurable fun h => τ t h l) (hr : 2 * S ≤ r + 1) (h₀ : St ι) (q₀ x₀ : ι → ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ M : ℕ,
    ENNReal.ofReal ((Fintype.card ι - 1) * (Y * √((M * (r + 1) : ℕ) / 14))) ≤ 2 * (∫⁻ w, bel h₀ w * lostR (flip ι S hS Y hY) (ownNext (flip ι S hS Y hY) τ r) (ownAct (flip ι S hS Y hY) τ) (M * (r + 1)) 0 x₀ w (h₀, q₀, 0, 0, x₀)) + ENNReal.ofReal C := by
  set D := flip ι S hS Y hY with hD
  have K := own_keeps (D := D) (r := r) hτ
  have b0 := bit_pos hS
  have hP : Missed D D.E⁻¹ (Fintype.card ι) := missed_still fun _ => rfl
  have hE := hP.eye
  obtain ⟨ge, hg⟩ := D.eye.rows
  have hg' : ∀ C : Matrix ι ι ℝ, (D.E * C).trace = ∑ i, ge i ⬝ᵥ C *ᵥ ge i := fun C => by rw [← hg, eye_E]
  set P := D.E⁻¹ with hPd
  have hp := fun w : ι → ℝ => rest_proj hE (D.E *ᵥ w)
  have sP := fun w : ι → ℝ => rest_symm hP.symm (D.E *ᵥ w)
  have Einv : P = (bit S)⁻¹ • 1 := by
    rw [hPd, hD, flip_E]; exact inv_eq_right_inv (by rw [smul_mul_smul_comm, Matrix.one_mul, mul_inv_cancel₀ b0.ne', one_smul])
  have sees : ∀ w z, ∑ i, (rest P (D.E *ᵥ w) *ᵥ ge i ⬝ᵥ z) ^ 2 ≤ (bit S)⁻¹ * ∑ j, z j ^ 2 := fun w z => by
    have h1 : z ⬝ᵥ P *ᵥ z = (bit S)⁻¹ * ∑ j, z j ^ 2 := by rw [Einv, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, dotProduct]; congr 1; exact sum_congr rfl fun j _ => (sq _).symm
    rw [← h1, ask_tells hg (hp w) (sP w), rest_vec, dotProduct_sub, dotProduct_smul, smul_eq_mul, dotProduct_comm z (P *ᵥ (D.E *ᵥ w))]
    have := mul_nonneg (inv_nonneg.2 (dark_nn hE (D.E *ᵥ w))) (mul_self_nonneg ((P *ᵥ (D.E *ᵥ w)) ⬝ᵥ z))
    linarith
  have mr : Measurable fun w => x₀ - D.rest w := ((flat_const x₀).sub (flat_rest D)).meas
  -- where a held stray leads, and what it costs
  have lead : ∀ (q w x z : ι → ℝ) j, drive D z (D.act q x - D.act w x) j = back S * z j + (1 - back S) * (bit S * (q j - w j)) := fun q w x z j => by
    rw [hD, flip_drive, flip_act, flip_act]; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have cost : ∀ q w x : ι → ℝ, 28 * D.lacks w x (D.act q x) = (bit S)⁻¹ * (14 * ∑ j, (bit S * (q j - w j)) ^ 2) := fun q w x => by
    rw [D.lacks_eq, hD, flip_E, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, dotProduct]
    have : ∑ j, (bit S * (q j - w j)) ^ 2 = bit S ^ 2 * ∑ j, (q - w) j * (q - w) j := by rw [mul_sum]; exact sum_congr rfl fun j _ => by simp only [Pi.sub_apply]; ring
    rw [this]; field_simp; ring
  set V : ℝ≥0∞ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (laid S (h₀, q₀, 0, 0, x₀) w (x₀ - D.rest w)) with hV
  have V_fin : V ≠ ⊤ := by
    have hy := (flat_const x₀).sub (flat_rest D)
    have h := ((modest_dot hy hy).mul (c := 8 * S) (by linarith)).mul (inv_nonneg.2 b0.le)
    have e : (fun w => laid S (h₀, q₀, 0, 0, x₀) w (x₀ - D.rest w)) = fun w => (bit S)⁻¹ * (8 * S * ((x₀ - D.rest w) ⬝ᵥ (x₀ - D.rest w))) := by
      funext w; simp only [laid, yet, ite_true]; rw [dotProduct, ← mul_sum]; congr 2; exact sum_congr rfl fun j _ => sq _
    rw [hV]; simp only [show ∀ w, laid S (h₀, q₀, 0, 0, x₀) w (x₀ - D.rest w) = _ from fun w => congrFun e w]; exact modest_mean h h₀
  refine ⟨Y ^ 2 / 28 * |(D.E⁻¹ * (spr h₀)⁻¹).trace| + 1 / 28 * V.toReal, by positivity, fun M => ?_⟩
  set N := M * (r + 1) with hN
  rcases Nat.eq_zero_or_pos N with h0 | hNp
  · rw [h0]; simp
  have nn : (0 : ℝ) < N := by exact_mod_cast hNp
  set a : ℝ := Y * √(N / 14) / N with ha
  have a0 : 0 ≤ a := by positivity
  have aN : N * a = Y * √(N / 14) := by rw [ha]; field_simp
  have a2 : N * a ^ 2 = Y ^ 2 / 14 := by rw [ha, div_pow, mul_pow, Real.sq_sqrt (by positivity)]; field_simp
  have key := floor_path (G := fun n _ (R : Own ι ι) x => (∃ m, n = m * (r + 1) + R.2.2.1) ∧ R.2.2.2.2 = x) (V := laid S) (Q := owed S) (ρ := 28) (q := fun t => if t < N then a else 0) (C := 1 / 28) K hg' (v := fun i w => rest P (D.E *ᵥ w) *ᵥ ge i) (fun i => by have := rest_meas (D := D.eye) P (ge i); simpa only [eye_E] using this)
    (fun i w => by rw [← move (sP w), rest_best hE, dotProduct_zero]) (fun i w j o => by rw [← move (sP w), rest_deaf hP, dotProduct_zero]) (fun _ _ z => mul_nonneg (inv_nonneg.2 b0.le) (sum_nonneg fun j _ => yet_nn hS _ _ _)) (fun _ _ => mul_nonneg (inv_nonneg.2 b0.le) (by positivity))
    (fun R {ζ} hζ => by
      have mj : ∀ j, Measurable fun w => ζ w j := fun j => (measurable_pi_apply j).comp hζ
      refine (Finset.measurable_sum _ fun j _ => ?_).const_mul _
      have mw : Measurable fun w : ι → ℝ => bit S * (R.2.1 j - w j) := ((measurable_pi_apply j).const_sub _).const_mul _
      have mz := mj j
      unfold yet; split_ifs
      · exact (mz.pow_const 2).const_mul _
      · exact (((mw.pow_const 2).const_mul _).add (((mz.sub mw).pow_const 2).const_mul _)).add (((mw.pow_const 2).add (((mz.sub mw).pow_const 2).const_mul _)).const_mul _))
    (fun R => (owed_modest R hS).1) (fun R h => modest_mean (owed_modest R hS) h) (fun _ _ _ _ => ⟨rfl, rfl⟩) (by norm_num)
    (fun _ R _ w z ⟨⟨m, hm⟩, _⟩ => by
      have : R.2.2.1 = 0 := by omega
      have e : owed S R w = 0 := by rw [owed, this]; simp
      rw [e]; exact mul_nonneg (inv_nonneg.2 b0.le) (sum_nonneg fun j _ => yet_nn hS _ _ _))
    (fun n _ R _ l _ _ ⟨⟨m, hm⟩, _⟩ => ⟨by
      by_cases h : R.2.2.1 = 0
      · obtain ⟨m', rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by rcases m with _ | m <;> simp_all⟩
        refine ⟨m', ?_⟩; simp only [ownNext, h, ite_true]; rw [h] at hm; ring_nf at hm ⊢; omega
      · refine ⟨m, ?_⟩; simp only [ownNext, h, ite_false]; omega, rfl⟩)
    (fun n t R x l o w z hG => by
      obtain ⟨-, hx⟩ := hG
      have hH : ∀ y : ι → ℝ, D.H *ᵥ y = y := fun y => one_mulVec y
      have eA : ownAct D τ t R l = D.act (holds τ R l) x := by rw [ownAct, hx]
      rw [eA, hH]
      set p := holds τ R l with hpdef
      have h1 := sees w (drive D z (D.act p x - D.act w x))
      refine (add_le_add (add_le_add h1 le_rfl) le_rfl).trans ?_
      rw [cost p w x]
      set X : ι → ℝ := fun j => bit S * (p j - w j) with hX
      have hz : ∀ j, drive D z (D.act p x - D.act w x) j = back S * z j + (1 - back S) * X j := lead p w x z
      have la : ∀ y, laid S (ownNext D τ r R l (come D x (D.act p x) o) 0) w y = (bit S)⁻¹ * ∑ j, yet S (if R.2.2.1 = 0 then r else R.2.2.1 - 1) (X j) (y j) := fun y => rfl
      have ow : owed S (ownNext D τ r R l (come D x (D.act p x) o) 0) w = (bit S)⁻¹ * (14 * (if R.2.2.1 = 0 then r else R.2.2.1 - 1 : ℕ) * ∑ j, X j ^ 2) := rfl
      rw [la, ow]
      simp only [hz]
      by_cases h : R.2.2.1 = 0
      · have o0 : owed S R w = 0 := by rw [owed, h]; simp
        have l0 : laid S R w z = (bit S)⁻¹ * ∑ j, yet S 0 (X j) (z j) := by rw [laid, h]; simp only [yet, ite_true]
        rw [o0, l0, ite_eq_left h, add_zero, ← mul_add, ← mul_add, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.2 b0.le)
        have := sum_le_sum fun j (_ : j ∈ univ) => yet_start hS hr (X j) (z j)
        rw [sum_add_distrib, sum_add_distrib, ← mul_sum] at this
        linarith
      · obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h
        have hq : p = R.2.1 := by rw [hpdef, holds, ite_eq_right h]
        have o1 : owed S R w = (bit S)⁻¹ * (14 * (i + 1 : ℕ) * ∑ j, X j ^ 2) := by rw [owed, hi, ← hq]
        have l1 : laid S R w z = (bit S)⁻¹ * ∑ j, yet S (i + 1) (X j) (z j) := by rw [laid, hi, ← hq]
        rw [o1, l1, ite_eq_right h, hi, Nat.succ_sub_one, ← mul_add, ← mul_add, ← mul_add, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.2 b0.le)
        have := sum_le_sum fun j (_ : j ∈ univ) => yet_step hS i (X j) (z j)
        rw [sum_add_distrib] at this
        push_cast; linarith)
    (fun t => by split_ifs <;> positivity) (by positivity) (fun t n => by
      calc ∑ i ∈ range n, (if t + 1 + i < N then a else 0) ^ 2 = ∑ i ∈ (range n).filter (fun i => t + 1 + i < N), a ^ 2 := by rw [sum_filter]; exact sum_congr rfl fun i _ => by split_ifs <;> simp
        _ ≤ ∑ i ∈ range N, a ^ 2 := sum_le_sum_of_subset_of_nonneg (fun i hi => by simp only [mem_filter, mem_range] at hi ⊢; omega) fun _ _ _ => sq_nonneg _
        _ = N * a ^ 2 := by simp
        _ = _ := by rw [a2]; change _ = 2 * Y ^ 2 * _; ring) N 0 (h₀, q₀, 0, 0, x₀) x₀ mr (fun i w j => by simp) ⟨⟨M, by simp [hN]⟩, rfl⟩
  have e2 : ∑ i ∈ range N, (if 0 + i < N then a else 0) = N * a := by
    rw [sum_congr rfl fun i hi => ite_eq_left (by simpa using mem_range.1 hi)]; simp
  have e3 : ∑ i ∈ range N, (if 0 + i < N then a else 0) ^ 2 = N * a ^ 2 := by
    rw [sum_congr rfl fun i hi => by rw [ite_eq_left (by simpa using mem_range.1 hi)]]; simp
  simp only [e2, e3, aN, a2] at key
  rw [show (1 : ℝ) + 1 / 28 * 28 = 2 by norm_num] at key
  have low : ENNReal.ofReal (Fintype.card ι - 1) ≤ ∫⁻ w, bel h₀ w * ENNReal.ofReal (∑ i, ge i ⬝ᵥ rest P (D.E *ᵥ w) *ᵥ ge i) := by
    calc _ = ∫⁻ w, ENNReal.ofReal (Fintype.card ι - 1) * bel h₀ w := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
      _ ≤ _ := lintegral_mono fun w => by
        rw [mul_comm]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
        rw [← hg]; exact rest_many hE _
  have high : ∫⁻ w, bel h₀ w * ENNReal.ofReal (∑ i, (rest P (D.E *ᵥ w) *ᵥ ge i) ⬝ᵥ (spr h₀)⁻¹ *ᵥ (rest P (D.E *ᵥ w) *ᵥ ge i)) ≤ ENNReal.ofReal |(D.E⁻¹ * (spr h₀)⁻¹).trace| := by
    calc _ ≤ ∫⁻ w, ENNReal.ofReal |(D.E⁻¹ * (spr h₀)⁻¹).trace| * bel h₀ w := lintegral_mono fun w => by
          rw [mul_comm (ENNReal.ofReal _)]; refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
          rw [ask_cost hg (hp w) (sP w)]; exact (ask_low (D := D.eye) (hp w) (sP w) (spr_pos _).inv).trans (le_abs_self _)
      _ = _ := by rw [lintegral_const_mul _ (bel_meas _), bel_one, mul_one]
  have aa : 0 ≤ Y * √(N / 14) := by positivity
  calc _ = ENNReal.ofReal (Y * √(N / 14)) * ENNReal.ofReal (Fintype.card ι - 1) := by rw [← ENNReal.ofReal_mul aa]; congr 1; ring
    _ ≤ _ := (mul_le_mul_right low _).trans le_self_add
    _ ≤ _ := key
    _ ≤ _ := by
      rw [add_assoc]
      refine add_le_add (le_of_eq (by norm_num)) ?_
      rw [ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 28), ENNReal.ofReal_toReal V_fin, ENNReal.ofReal_mul (by positivity : 0 ≤ Y ^ 2 / 28)]
      refine add_le_add ((mul_le_mul_right high _).trans (le_of_eq ?_)) le_rfl
      congr 2; ring
end Hold

/-! ### Swinging there -/

section Wave
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {S : ℝ} {hS : 1 < S} {Y : ℝ} {hY : 0 < Y}

/-- How far two are apart. -/
def apart (m w : ι → ℝ) : ℝ := ∑ j, (m j - w j) ^ 2
lemma apart_nn (m w : ι → ℝ) : 0 ≤ apart m w := sum_nonneg fun _ _ => sq_nonneg _
lemma apart_meas (m : ι → ℝ) : Measurable fun w => ENNReal.ofReal (apart m w) :=
  (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).const_sub _).pow_const 2).ennreal_ofReal

/-- What is not known, all told, is how far the mean is off. -/
lemma apart_mean (h : St ι) : ∫⁻ w, bel h w * ENNReal.ofReal (apart h.1 w) = ENNReal.ofReal (spr h).trace := by
  have e := mean_sq h (fun i : ι => Pi.single i (1 : ℝ)) h.1 (r := 1) (c := 0) zero_le_one le_rfl
  simp only [single_one_dotProduct, sub_self, zero_add, one_mul, mulVec_single_one, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at e
  rw [trace]
  refine Eq.trans (lintegral_congr fun w => ?_) e
  congr 2; exact sum_congr rfl fun j _ => by ring

/-- To know so much of every direction leaves so little unknown. -/
lemma known_trace {C : Matrix ι ι ℝ} (hC : C.PosDef) {κ : ℝ} (hκ : 0 < κ) (h : ∀ v : ι → ℝ, κ * ∑ j, v j ^ 2 ≤ v ⬝ᵥ C⁻¹ *ᵥ v) : C.trace ≤ Fintype.card ι / κ := by
  have one : ∀ i, C i i ≤ 1 / κ := fun i => by
    set y : ι → ℝ := Pi.single i 1 with hy
    have h1 := h (C *ᵥ y)
    have h2 : (C *ᵥ y) ⬝ᵥ C⁻¹ *ᵥ (C *ᵥ y) = y ⬝ᵥ C *ᵥ y := by rw [mulVec_mulVec _ C⁻¹, nonsing_inv_mul _ hC.det_pos.ne'.isUnit, one_mulVec, dotProduct_comm]
    have h3 : y ⬝ᵥ C *ᵥ y = C i i := by simp [hy]
    have h4 : (C i i) ^ 2 ≤ ∑ j, (C *ᵥ y) j ^ 2 := by
      have : (C *ᵥ y) i = C i i := by simp [hy]
      rw [← this]; exact single_le_sum (f := fun j => (C *ᵥ y) j ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)
    rw [h2, h3] at h1
    have h5 : κ * C i i ^ 2 ≤ C i i := (mul_le_mul_of_nonneg_left h4 hκ.le).trans h1
    have h6 : 0 < C i i := hC.diag_pos
    rw [le_div_iff₀ hκ]; nlinarith
  calc _ ≤ ∑ _i : ι, 1 / κ := sum_le_sum fun i _ => one i
    _ = _ := by simp [div_eq_mul_inv]

/-- The record of who swings: the belief, the mean it leans on, the acts done, the place. -/
abbrev Swing (ι : Type*) [Fintype ι] [DecidableEq ι] := St ι × (ι → ℝ) × ℕ × (ι → ℝ)

/-- The mean it leans on, taken anew every other act. -/
def leans (R : Swing ι) : ι → ℝ := if R.2.2.1 % 2 = 0 then R.1.1 else R.2.1
/-- Where it means to be, off the place it takes for best: `-U` and then `U`. -/
def swings (U : ℕ → ι → ℝ) (n : ℕ) : ι → ℝ := if n % 2 = 0 then -U (n / 2 + 1) else U (n / 2 + 1)
/-- **To stray by swinging**: it goes to the place it takes for best, and as much to the one side of it as to the other the act before. -/
noncomputable def swingAct (S : ℝ) (U : ℕ → ι → ℝ) (_ : ℕ) (R : Swing ι) (_ : Unit) : ι → ℝ := R.2.2.2 + (bit S • leans R + swings U R.2.2.1)
noncomputable def swingNext (D : Slow ι ι ι Unit) (R : Swing ι) (_ : Unit) (x : ι → ℝ) (y : ℝ) : Swing ι := (D.eye.nx R.1 (D.H *ᵥ x) y, leans R, R.2.2.1 + 1, x)

lemma swing_keeps (D : Slow ι ι ι Unit) (U : ℕ → ι → ℝ) : Keeps D (swingNext D) Prod.fst (swingAct S U) := by
  have ml : Measurable (leans (ι := ι)) := by
    unfold leans
    exact Measurable.ite (measurable_snd.snd.fst (Set.to_countable {n : ℕ | n % 2 = 0}).measurableSet) measurable_fst.fst measurable_snd.fst
  refine ⟨fun l => ?_, fun t l => ?_, fun _ _ _ _ => rfl⟩
  · have mR : Measurable fun p : Swing ι × (ι → ℝ) × ℝ => p.1 := measurable_fst
    have hx : Measurable fun p : Swing ι × (ι → ℝ) × ℝ => p.2.1 := measurable_snd.fst
    exact (write_meas mR.fst (meas_mulVec measurable_const hx) measurable_snd.snd).prodMk ((ml.comp mR).prodMk ((mR.snd.snd.fst.add_const 1).prodMk hx))
  · have : Measurable fun n : ℕ => swings U n := measurable_of_countable _
    exact measurable_snd.snd.snd.add ((ml.const_smul (bit S)).add (this.comp measurable_snd.snd.fst))

lemma mid_unit (F : Unit → ℝ≥0∞) : mid F = F () := by simp [mid]

lemma bel_same (h : St ι) (c : ℝ≥0∞) : c = ∫⁻ w, bel h w * c := by rw [lintegral_mul_const _ (bel_meas h), bel_one, one_mul]

/-- One act, where all that is loved to know after it is how far one mean is off. -/
lemma act_most {R : Type*} [MeasurableSpace R] {D : Slow ι ι ι Unit} {nx : R → Unit → (ι → ℝ) → ℝ → R} {b' : R → St ι} {σ : ℕ → R → Unit → ι → ℝ} (K : Keeps D nx b' σ) (n t : ℕ) (x : ι → ℝ) (r : R) (m : ι → ℝ) {c G : ℝ≥0∞} (hc : c ≠ ∞)
    (later : ∀ y, ∫⁻ w, bel (b' (nx r () (come D x (σ t r ()) ()) y)) w * lostR D nx σ n (t + 1) (come D x (σ t r ()) ()) w (nx r () (come D x (σ t r ()) ()) y) ≤ c * (∫⁻ w, bel (b' (nx r () (come D x (σ t r ()) ()) y)) w * ENNReal.ofReal (apart m w)) + G) :
    ∫⁻ w, bel (b' r) w * lostR D nx σ (n + 1) t x w r ≤ (∫⁻ w, bel (b' r) w * ENNReal.ofReal (D.lacks w x (σ t r ()))) + (c * (∫⁻ w, bel (b' r) w * ENNReal.ofReal (apart m w)) + G) := by
  rw [lostR_mean K, mid_unit, mid_unit]
  refine add_le_add le_rfl ?_
  set z := D.H *ᵥ come D x (σ t r ()) () with hz
  have mp : Measurable fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ (b' r).1) (Belief.spread (D.Y ^ 2) (spr (b' r)) z) y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
  have e1 := stays (D := D.eye) (apart_meas m) (b' r) z
  have e2 := stays (D := D.eye) (R := fun _ => 1) measurable_const (b' r) z
  simp only [mul_one, bel_one] at e2
  have eY : D.eye.Y = D.Y := rfl
  rw [eY] at e1 e2
  refine (lintegral_mono fun y => mul_le_mul_right (later y) _).trans (le_of_eq ?_)
  simp only [K.goes, mul_add, mul_left_comm _ c]
  rw [lintegral_add_right _ (mp.mul_const _), lintegral_mul_const _ mp, e2, one_mul]
  congr 1
  rw [← e1, ← lintegral_const_mul' _ _ hc]

variable {U : ℕ → ι → ℝ}

lemma flip_come (x a : ι → ℝ) : come (flip ι S hS Y hY) x a () = a - x := by
  change ((-1 : ℝ) • (1 : Matrix ι ι ℝ)) *ᵥ x + (1 : Matrix ι ι ℝ) *ᵥ a + 0 = _
  rw [smul_mulVec, one_mulVec, one_mulVec]; module

lemma bit_le (hS : 1 < S) : S ^ 2 * bit S ^ 2 ≤ bit S ∧ S ^ 2 * ((1 - back S) * bit S) ^ 2 = bit S := by
  have b0 := bit_pos hS
  have h : 0 < 2 * S - 1 := by linarith
  have h0 : S ≠ 0 := by linarith
  constructor
  · have : S ^ 2 * bit S ≤ 1 := by rw [bit, mul_one_div, div_le_one (by positivity)]; nlinarith
    nlinarith
  · rw [back_one hS, bit]; have h2 := h.ne'; generalize 2 * S - 1 = d at h2; field_simp

/-- The first act of two: a new mean, and to the other side. -/
lemma swing_one (w m₀ m u u' : ι → ℝ) : (flip ι S hS Y hY).lacks w (bit S • m₀ + u) ((bit S • m₀ + u) + (bit S • m + -u')) ≤ 3 / 2 * bit S * apart m₀ w + (3 / 2 * bit S * apart m w + 3 / 2 * S ^ 2 * ∑ j, (u' j - (1 - 1 / S) * u j) ^ 2) := by
  rw [flip_lacks, apart, apart, mul_sum, mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun j _ => ?_
  obtain ⟨h1, -⟩ := bit_le hS
  have h0 : 0 < S := by linarith
  have c1 : (1 - 1 / S) ^ 2 ≤ 1 := by
    have : 0 ≤ 1 - 1 / S := by rw [sub_nonneg, div_le_one h0]; exact hS.le
    have : 1 - 1 / S ≤ 1 := by have : 0 < 1 / S := by positivity
                               linarith
    nlinarith
  set A := (1 - 1 / S) * (m₀ j - w j)
  set B := m j - w j
  set C := u' j - (1 - 1 / S) * u j with hC
  have e : ((bit S • m₀ + u) + (bit S • m + -u')) j - ((1 - back S) * bit S * w j + 1 / S * (bit S • m₀ + u) j) = bit S * A + bit S * B - C := by
    simp only [Pi.add_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul, back]; ring
  rw [e]
  have t : (bit S * A + bit S * B - C) ^ 2 ≤ 3 * (bit S ^ 2 * A ^ 2 + bit S ^ 2 * B ^ 2 + C ^ 2) := by
    nlinarith [sq_nonneg (bit S * A - bit S * B), sq_nonneg (bit S * A + C), sq_nonneg (bit S * B + C)]
  have a1 : A ^ 2 ≤ (m₀ j - w j) ^ 2 := by rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg _) c1
  have a2 := mul_le_mul h1 a1 (sq_nonneg _) (bit_pos hS).le
  have a3 := mul_le_mul_of_nonneg_right h1 (sq_nonneg B)
  have t2 := mul_le_mul_of_nonneg_left t (by positivity : 0 ≤ S ^ 2 / 2)
  linarith

/-- The second: back over, which costs what the place itself is charged. -/
lemma swing_two (w m u' : ι → ℝ) : (flip ι S hS Y hY).lacks w (bit S • m + -u') ((bit S • m + -u') + (bit S • m + u')) ≤ bit S * apart m w + ∑ j, u' j ^ 2 := by
  rw [flip_lacks, apart, mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun j _ => ?_
  obtain ⟨-, h1⟩ := bit_le hS
  have h0 : 0 < S := by linarith
  have e : ((bit S • m + -u') + (bit S • m + u')) j - ((1 - back S) * bit S * w j + 1 / S * (bit S • m + -u') j) = (1 - back S) * bit S * (m j - w j) + u' j / S := by
    simp only [Pi.add_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul, back]; ring
  rw [e]
  have e2 : S ^ 2 * (u' j / S) ^ 2 = u' j ^ 2 := by field_simp
  have t : ((1 - back S) * bit S * (m j - w j) + u' j / S) ^ 2 ≤ 2 * (((1 - back S) * bit S) ^ 2 * (m j - w j) ^ 2 + (u' j / S) ^ 2) := by
    nlinarith [sq_nonneg ((1 - back S) * bit S * (m j - w j) - u' j / S)]
  have t2 := mul_le_mul_of_nonneg_left t (by positivity : 0 ≤ S ^ 2 / 2)
  calc _ ≤ _ := t2
    _ = S ^ 2 * ((1 - back S) * bit S) ^ 2 * (m j - w j) ^ 2 + S ^ 2 * (u' j / S) ^ 2 := by ring
    _ = _ := by rw [h1, e2]

/-- What is surely known after `p` swings, whatever was seen and whatever was taken for best. -/
def Known (Y κ : ℝ) (U : ℕ → ι → ℝ) (p : ℕ) (h : St ι) : Prop := ∀ v : ι → ℝ, κ * ∑ j, v j ^ 2 + ∑ q ∈ range p, 2 * (v ⬝ᵥ U (q + 1)) ^ 2 / Y ^ 2 ≤ v ⬝ᵥ (spr h)⁻¹ *ᵥ v

lemma known_on {κ : ℝ} {p : ℕ} {h : St ι} (H : Known Y κ U p h) (z : ι → ℝ) (y y' : ℝ) :
    Known Y κ U (p + 1) ((flip ι S hS Y hY).eye.nx ((flip ι S hS Y hY).eye.nx h (z + -U (p + 1)) y) (z + U (p + 1)) y') := fun v => by
  have e : (flip ι S hS Y hY).eye.Y = Y := rfl
  rw [known_step, known_step, e, sum_range_succ, dotProduct_add, dotProduct_add, dotProduct_neg]
  have := H v
  have hv : 0 < Y ^ 2 := by positivity
  have t : 2 * (v ⬝ᵥ U (p + 1)) ^ 2 / Y ^ 2 ≤ (v ⬝ᵥ z + -(v ⬝ᵥ U (p + 1))) ^ 2 / Y ^ 2 + (v ⬝ᵥ z + v ⬝ᵥ U (p + 1)) ^ 2 / Y ^ 2 := by
    rw [← add_div, div_le_div_iff_of_pos_right hv]; nlinarith [sq_nonneg (v ⬝ᵥ z)]
  linarith

/-- The price of the `p`-th swing, with `γ` what is unknown at its start. -/
noncomputable def swingCost (S : ℝ) (U : ℕ → ι → ℝ) (γ : ℕ → ℝ) (p : ℕ) : ℝ := 3 / 2 * S ^ 2 * ∑ j, (U (p + 1) j - (1 - 1 / S) * U p j) ^ 2 + ∑ j, U (p + 1) j ^ 2 + 4 * bit S * γ p

/-- **What swinging loses**, for any swings. -/
theorem swing_from {κ : ℝ} {γ : ℕ → ℝ} (g0 : ∀ p, 0 ≤ γ p) (hγ : ∀ p (h : St ι), Known Y κ U p h → (spr h).trace ≤ γ p) (n) : ∀ p t (h : St ι) (m₀ : ι → ℝ), Known Y κ U p h →
    ∫⁻ w, bel h w * lostR (flip ι S hS Y hY) (swingNext (flip ι S hS Y hY)) (swingAct S U) (2 * n) t (bit S • m₀ + U p) w (h, m₀, 2 * p, bit S • m₀ + U p) ≤
      ENNReal.ofReal (3 / 2 * bit S) * (∫⁻ w, bel h w * ENNReal.ofReal (apart m₀ w)) + ENNReal.ofReal (∑ q ∈ range n, swingCost S U γ (p + q)) := by
  set D := flip ι S hS Y hY with hD
  have K := swing_keeps (S := S) D U
  have b0 := bit_pos hS
  induction n with
  | zero => intro p t h m₀ _; simp [lostR]
  | succ n ih =>
    intro p t h m₀ H
    have H1 : ∀ v : ι → ℝ, D.H *ᵥ v = v := fun v => one_mulVec v
    set x := bit S • m₀ + U p with hx
    set R : Swing ι := (h, m₀, 2 * p, x) with hR
    set m := h.1 with hm
    have l1 : leans R = m := by simp [leans, hR, hm]
    have s1 : swings U (2 * p) = -U (p + 1) := by simp [swings]
    have s2 : swings U (2 * p + 1) = U (p + 1) := by
      have : (2 * p + 1) / 2 = p := by omega
      simp [swings, Nat.add_mod, this]
    set x₁ := bit S • m + -U (p + 1) with hx₁
    set x₂ := bit S • m + U (p + 1) with hx₂
    have a1 : swingAct S U t R () = x + x₁ := by rw [swingAct, l1]; simp only [hR, s1, hx₁]
    have c1 : come D x (swingAct S U t R ()) () = x₁ := by rw [a1, flip_come]; abel
    have n1 : ∀ y, swingNext D R () x₁ y = (D.eye.nx h x₁ y, m, 2 * p + 1, x₁) := fun y => by rw [swingNext, l1, H1]
    have a2 : ∀ y, swingAct S U (t + 1) (swingNext D R () x₁ y) () = x₁ + x₂ := fun y => by
      have : leans (swingNext D R () x₁ y) = m := by rw [n1]; simp [leans, Nat.add_mod]
      rw [swingAct, this, n1]; simp only [s2, hx₂]
    have c2 : ∀ y, come D x₁ (swingAct S U (t + 1) (swingNext D R () x₁ y) ()) () = x₂ := fun y => by rw [a2, flip_come]; abel
    have n2 : ∀ y y', swingNext D (swingNext D R () x₁ y) () x₂ y' = (D.eye.nx (D.eye.nx h x₁ y) x₂ y', m, 2 * (p + 1), x₂) := fun y y' => by
      have : leans (swingNext D R () x₁ y) = m := by rw [n1]; simp [leans, Nat.add_mod]
      rw [swingNext, this, H1, n1]; rfl
    set G' := ∑ q ∈ range n, swingCost S U γ (p + 1 + q) with hG'
    have q0 : ∀ q, 0 ≤ swingCost S U γ q := fun q => by have := g0 q; unfold swingCost; positivity
    have G0 : 0 ≤ G' := sum_nonneg fun q _ => q0 _
    set V := ∑ j, U (p + 1) j ^ 2 with hV
    have V0 : 0 ≤ V := sum_nonneg fun _ _ => sq_nonneg _
    have second : ∀ y, ∫⁻ w, bel (swingNext D R () x₁ y).1 w * lostR D (swingNext D) (swingAct S U) (2 * n + 1) (t + 1) x₁ w (swingNext D R () x₁ y) ≤
        ENNReal.ofReal (5 / 2 * bit S) * (∫⁻ w, bel (swingNext D R () x₁ y).1 w * ENNReal.ofReal (apart m w)) + ENNReal.ofReal (V + G') := fun y => by
      have A := act_most K (2 * n) (t + 1) x₁ (swingNext D R () x₁ y) m (c := ENNReal.ofReal (3 / 2 * bit S)) (G := ENNReal.ofReal G') ENNReal.ofReal_ne_top (fun y' => by
        rw [c2, n2]; exact ih (p + 1) (t + 1 + 1) _ m (by exact known_on (hS := hS) (hY := hY) H (bit S • m) y y'))
      refine A.trans ?_
      have B : ∫⁻ w, bel (swingNext D R () x₁ y).1 w * ENNReal.ofReal (D.lacks w x₁ (swingAct S U (t + 1) (swingNext D R () x₁ y) ())) ≤
          ENNReal.ofReal (bit S) * (∫⁻ w, bel (swingNext D R () x₁ y).1 w * ENNReal.ofReal (apart m w)) + ENNReal.ofReal V := by
        rw [a2, bel_mul _ _ (apart_meas m), bel_same (swingNext D R () x₁ y).1 (ENNReal.ofReal V), bel_add _ ((apart_meas m).const_mul _)]
        refine lintegral_mono fun w => mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul b0.le, ← ENNReal.ofReal_add (mul_nonneg b0.le (apart_nn _ _)) V0]
        exact ENNReal.ofReal_le_ofReal (swing_two w m _)
      refine (add_le_add_left B _).trans (le_of_eq ?_)
      rw [show 5 / 2 * bit S = bit S + 3 / 2 * bit S by ring, ENNReal.ofReal_add b0.le (by positivity), ENNReal.ofReal_add V0 G0]
      ring
    have A := act_most K (2 * n + 1) t x R m (c := ENNReal.ofReal (5 / 2 * bit S)) (G := ENNReal.ofReal (V + G')) ENNReal.ofReal_ne_top (fun y => by
      rw [c1]; exact second y)
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring]
    refine A.trans ?_
    set Q := 3 / 2 * S ^ 2 * ∑ j, (U (p + 1) j - (1 - 1 / S) * U p j) ^ 2 with hQ
    have Q0 : 0 ≤ Q := by positivity
    have B : ∫⁻ w, bel R.1 w * ENNReal.ofReal (D.lacks w x (swingAct S U t R ())) ≤
        ENNReal.ofReal (3 / 2 * bit S) * (∫⁻ w, bel h w * ENNReal.ofReal (apart m₀ w)) + (ENNReal.ofReal (3 / 2 * bit S) * (∫⁻ w, bel h w * ENNReal.ofReal (apart m w)) + ENNReal.ofReal Q) := by
      rw [a1, bel_mul _ _ (apart_meas m), bel_mul _ _ (apart_meas m₀), bel_same h (ENNReal.ofReal Q), bel_add _ ((apart_meas m).const_mul _), bel_add _ ((apart_meas m₀).const_mul _)]
      refine lintegral_mono fun w => mul_le_mul_right ?_ _
      rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (mul_nonneg (by positivity) (apart_nn _ _)) Q0,
        ← ENNReal.ofReal_add (mul_nonneg (by positivity) (apart_nn _ _)) (add_nonneg (mul_nonneg (by positivity) (apart_nn _ _)) Q0)]
      exact ENNReal.ofReal_le_ofReal (swing_one w m₀ m (U p) (U (p + 1)))
    refine (add_le_add_left B _).trans ?_
    have T : ∫⁻ w, bel h w * ENNReal.ofReal (apart m w) ≤ ENNReal.ofReal (γ p) := by rw [hm, apart_mean]; exact ENNReal.ofReal_le_ofReal (hγ p h H)
    rw [add_assoc]
    refine add_le_add le_rfl ?_
    have e : ∑ q ∈ range (n + 1), swingCost S U γ (p + q) = 3 / 2 * bit S * γ p + Q + (5 / 2 * bit S * γ p + (V + G')) := by
      have u : ∑ q ∈ range n, swingCost S U γ (p + (q + 1)) = G' := sum_congr rfl fun q _ => by rw [show p + (q + 1) = p + 1 + q by ring]
      rw [sum_range_succ', u, add_zero, swingCost]; ring
    have gp := g0 p
    have i1 : 0 ≤ 3 / 2 * bit S * γ p := by positivity
    have i2 : 0 ≤ 5 / 2 * bit S * γ p := by positivity
    rw [e, ENNReal.ofReal_add (add_nonneg i1 Q0) (add_nonneg i2 (add_nonneg V0 G0)), ENNReal.ofReal_add i1 Q0, ENNReal.ofReal_add i2 (add_nonneg V0 G0),
      ENNReal.ofReal_mul (p := 3 / 2 * bit S) (by positivity), ENNReal.ofReal_mul (p := 5 / 2 * bit S) (by positivity)]
    exact add_le_add (add_le_add (mul_le_mul_right T _) le_rfl) (add_le_add (mul_le_mul_right T _) le_rfl)
end Wave

/-! ### A spree of swings -/

section Mono
variable {s u k O L R : Type*} [Fintype s] [DecidableEq s] [Fintype u] [DecidableEq u] [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L]
variable {D : Slow s u k O} {nx : R → L → (s → ℝ) → ℝ → R} {σ : ℕ → R → L → u → ℝ}
lemma lost_next (n) : ∀ t x w r, lostR D nx σ n t x w r ≤ lostR D nx σ (n + 1) t x w r := by
  induction n with
  | zero => intro t x w r; exact zero_le
  | succ n ih =>
    intro t x w r
    rw [lostR, lostR]
    exact mid_mono fun l => add_le_add le_rfl (mid_mono fun o => lintegral_mono fun y => mul_le_mul_right (ih _ _ _ _) _)
lemma lost_mono {n n' : ℕ} (h : n ≤ n') (t x w r) : lostR D nx σ n t x w r ≤ lostR D nx σ n' t x w r := by
  induction h with
  | refl => exact le_rfl
  | step _ ih => exact ih.trans (lost_next _ _ _ _ _)
end Mono

lemma big (c : ℝ) : ∃ N₀ : ℕ, ∀ N : ℕ, N₀ ≤ N → c ≤ √(N : ℝ) := by
  obtain ⟨N₀, h⟩ := exists_nat_ge (c ^ 2)
  exact ⟨N₀, fun N hN => Real.le_sqrt_of_sq_le (h.trans (by exact_mod_cast hN))⟩

section Plan
variable {S Y : ℝ} {hS : 1 < S} {hY : 0 < Y}

/-- Swings of one size, `P` along the one line, `P` along the other, then none. -/
def spree (P : ℕ) (a : ℝ) (x₀ : Fin 2 → ℝ) (p : ℕ) : Fin 2 → ℝ := if p = 0 then x₀ else if p ≤ P then ![a, 0] else if p ≤ 2 * P then ![0, a] else 0

lemma spree_known {κ a : ℝ} {P : ℕ} {x₀ : Fin 2 → ℝ} {p : ℕ} {h : St (Fin 2)} (hp : 2 * P ≤ p) (H : Known Y κ (spree P a x₀) p h) (v : Fin 2 → ℝ) : (κ + 2 * (P * a ^ 2) / Y ^ 2) * ∑ j, v j ^ 2 ≤ v ⬝ᵥ (spr h)⁻¹ *ᵥ v := by
  refine le_trans ?_ (H v)
  have m := sum_le_sum_of_subset_of_nonneg (range_mono hp) (f := fun q => 2 * (v ⬝ᵥ spree P a x₀ (q + 1)) ^ 2 / Y ^ 2) fun q _ _ => by positivity
  rw [two_mul P, sum_range_add] at m
  have e1 : ∑ q ∈ range P, 2 * (v ⬝ᵥ spree P a x₀ (q + 1)) ^ 2 / Y ^ 2 = P * (2 * (v 0 * a) ^ 2 / Y ^ 2) := by
    refine (sum_congr rfl (g := fun _ => 2 * (v 0 * a) ^ 2 / Y ^ 2) fun q hq => ?_).trans (by rw [sum_const, card_range, nsmul_eq_mul])
    have := mem_range.1 hq
    simp [spree, this, dotProduct, Fin.sum_univ_two]
  have e2 : ∑ q ∈ range P, 2 * (v ⬝ᵥ spree P a x₀ (P + q + 1)) ^ 2 / Y ^ 2 = P * (2 * (v 1 * a) ^ 2 / Y ^ 2) := by
    refine (sum_congr rfl (g := fun _ => 2 * (v 1 * a) ^ 2 / Y ^ 2) fun q hq => ?_).trans (by rw [sum_const, card_range, nsmul_eq_mul])
    have := mem_range.1 hq
    have h1 : ¬ P + q + 1 ≤ P := by omega
    have h2 : P + q + 1 ≤ 2 * P := by omega
    simp [spree, h1, h2, dotProduct, Fin.sum_univ_two]
  rw [e1, e2] at m
  rw [Fin.sum_univ_two] at *
  have : (κ + 2 * (P * a ^ 2) / Y ^ 2) * (v 0 ^ 2 + v 1 ^ 2) = κ * (v 0 ^ 2 + v 1 ^ 2) + (P * (2 * (v 0 * a) ^ 2 / Y ^ 2) + P * (2 * (v 1 * a) ^ 2 / Y ^ 2)) := by ring
  rw [this]; linarith

lemma jump_le (hS : 1 < S) (u u' : Fin 2 → ℝ) : 3 / 2 * S ^ 2 * ∑ j, (u' j - (1 - 1 / S) * u j) ^ 2 ≤ 3 * S ^ 2 * ∑ j, (u' j - u j) ^ 2 + 3 * ∑ j, u j ^ 2 := by
  rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun j _ => ?_
  have h0 : S ≠ 0 := by linarith
  have e : u' j - (1 - 1 / S) * u j = (u' j - u j) + u j / S := by ring
  have e2 : S ^ 2 * (u j / S) ^ 2 = u j ^ 2 := by field_simp
  have t : ((u' j - u j) + u j / S) ^ 2 ≤ 2 * ((u' j - u j) ^ 2 + (u j / S) ^ 2) := by nlinarith [sq_nonneg ((u' j - u j) - u j / S)]
  rw [e]
  have := mul_le_mul_of_nonneg_left t (by positivity : 0 ≤ 3 / 2 * S ^ 2)
  calc _ ≤ _ := this
    _ = 3 * S ^ 2 * (u' j - u j) ^ 2 + 3 * (S ^ 2 * (u j / S) ^ 2) := by ring
    _ = _ := by rw [e2]

/-- What one swing of the spree costs beside what is unknown. -/
lemma spree_cost (hS : 1 < S) {P : ℕ} (hP : 0 < P) (a : ℝ) (x₀ : Fin 2 → ℝ) (p : ℕ) :
    3 / 2 * S ^ 2 * ∑ j, (spree P a x₀ (p + 1) j - (1 - 1 / S) * spree P a x₀ p j) ^ 2 + ∑ j, spree P a x₀ (p + 1) j ^ 2 ≤
      (if p = 0 then 6 * S ^ 2 * a ^ 2 + 9 * S ^ 2 * ∑ j, x₀ j ^ 2 else 0) + (if p = P then 6 * S ^ 2 * a ^ 2 else 0) + (if p = 2 * P then 6 * S ^ 2 * a ^ 2 else 0) + (if p < 2 * P then 4 * a ^ 2 else 0) := by
  have J := jump_le hS (spree P a x₀ p) (spree P a x₀ (p + 1))
  have S1 : 1 ≤ S ^ 2 := by nlinarith
  have sa : a ^ 2 ≤ S ^ 2 * a ^ 2 := le_mul_of_one_le_left (sq_nonneg _) S1
  have Sa : 0 ≤ S ^ 2 * a ^ 2 := by positivity
  simp only [Fin.sum_univ_two] at J ⊢
  rcases Nat.eq_zero_or_pos p with h | h
  · subst h
    have e0 : spree P a x₀ 0 = x₀ := by simp [spree]
    have e1 : spree P a x₀ (0 + 1) = ![a, 0] := by simp [spree, Nat.succ_le_of_lt hP]
    rw [e0, e1] at J ⊢
    have o0 : ¬ 0 = 2 * P := by omega
    have o1 : 0 < 2 * P := by omega
    simp only [cons_val_zero, cons_val_one, hP.ne, o0, o1, ite_true, ite_false] at J ⊢
    have b1 : (a - x₀ 0) ^ 2 ≤ 2 * a ^ 2 + 2 * x₀ 0 ^ 2 := by nlinarith [sq_nonneg (a + x₀ 0)]
    have b2 := mul_le_mul_of_nonneg_left b1 (by positivity : 0 ≤ 3 * S ^ 2)
    have b3 : x₀ 0 ^ 2 + x₀ 1 ^ 2 ≤ S ^ 2 * (x₀ 0 ^ 2 + x₀ 1 ^ 2) := le_mul_of_one_le_left (by positivity) S1
    have b4 : 0 ≤ S ^ 2 * x₀ 1 ^ 2 := by positivity
    nlinarith
  have h0 : p ≠ 0 := h.ne'
  rcases lt_trichotomy p P with h1 | h1 | h1
  · have e0 : spree P a x₀ p = ![a, 0] := by simp [spree, h0, h1.le]
    have e1 : spree P a x₀ (p + 1) = ![a, 0] := by simp [spree, Nat.succ_le_of_lt h1]
    rw [e0, e1] at J ⊢
    have o0 : ¬ p = 2 * P := by omega
    have o1 : p < 2 * P := by omega
    simp only [cons_val_zero, cons_val_one, h0, h1.ne, o0, o1, ite_true, ite_false] at J ⊢
    nlinarith
  · subst h1
    have e0 : spree p a x₀ p = ![a, 0] := by simp [spree, h0]
    have o0 : p + 1 ≤ 2 * p := by omega
    have e1 : spree p a x₀ (p + 1) = ![0, a] := by simp [spree, o0]
    rw [e0, e1] at J ⊢
    have o0 : ¬ p = 2 * p := by omega
    have o1 : p < 2 * p := by omega
    simp only [cons_val_zero, cons_val_one, h0, o0, o1, ite_true, ite_false] at J ⊢
    nlinarith
  rcases lt_trichotomy p (2 * P) with h2 | h2 | h2
  · have e0 : spree P a x₀ p = ![0, a] := by simp [spree, h0, h1.not_ge, h2.le]
    have o0 : ¬ p + 1 ≤ P := by omega
    have e1 : spree P a x₀ (p + 1) = ![0, a] := by simp [spree, o0, Nat.succ_le_of_lt h2]
    rw [e0, e1] at J ⊢
    simp only [cons_val_zero, cons_val_one, h0, h1.ne', h2.ne, h2, ite_true, ite_false] at J ⊢
    nlinarith
  · subst h2
    have e0 : spree P a x₀ (2 * P) = ![0, a] := by simp [spree, h0, h1.not_ge]
    have o0 : ¬ 2 * P + 1 ≤ P := by omega
    have o1 : ¬ 2 * P + 1 ≤ 2 * P := by omega
    have e1 : spree P a x₀ (2 * P + 1) = 0 := by simp [spree, o0, o1]
    rw [e0, e1] at J ⊢
    simp only [cons_val_zero, cons_val_one, Pi.zero_apply, h0, h1.ne', lt_irrefl, ite_true, ite_false] at J ⊢
    nlinarith
  · have e0 : spree P a x₀ p = 0 := by simp [spree, h0, h1.not_ge, h2.not_ge]
    have o0 : ¬ p + 1 ≤ P := by omega
    have o1 : ¬ p + 1 ≤ 2 * P := by omega
    have e1 : spree P a x₀ (p + 1) = 0 := by simp [spree, o0, o1]
    rw [e0, e1]
    simp [h0, h1.ne', h2.ne', h2.not_gt]

/-- **What a spree of swings loses**: `13 Y √(bit S n)` over `2 n` acts and a sum that hangs on the body, the prior and the start; and `bit S = 1 / (2 S - 1)²`. -/
theorem swings_most (hS : 1 < S) (h₀ : St (Fin 2)) (x₀ : Fin 2 → ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, ∃ U : ℕ → Fin 2 → ℝ,
    ∫⁻ w, bel h₀ w * lostR (flip (Fin 2) S hS Y hY) (swingNext (flip (Fin 2) S hS Y hY)) (swingAct S U) (2 * n) 0 x₀ w (h₀, 0, 0, x₀) ≤ ENNReal.ofReal (13 * (Y * √(bit S * n)) + C) := by
  have b0 := bit_pos hS
  obtain ⟨c, c0, hc⟩ := held_by (spr_pos h₀).inv (fun i : Fin 2 => Pi.single i (1 : ℝ))
  simp only [single_one_dotProduct] at hc
  obtain ⟨P, hP⟩ := exists_nat_ge (18 * S ^ 2)
  have P1 : (0 : ℝ) < P := lt_of_lt_of_le (by positivity) hP
  have P0 : 0 < P := by exact_mod_cast P1
  set T₀ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (apart (0 : Fin 2 → ℝ) w) with hT₀
  have eT : T₀ = ENNReal.ofReal T₀.toReal := by
    refine (ENNReal.ofReal_toReal ?_).symm
    refine modest_mean ⟨(Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).const_sub _).pow_const 2), 0, 1, le_rfl, zero_le_one, fun w => ?_⟩ h₀
    simp
  set A := 9 * S ^ 2 * ∑ j, x₀ j ^ 2 with hA
  have A0 : 0 ≤ A := by positivity
  refine ⟨3 / 2 * bit S * T₀.toReal + (A + 16 * bit S * P * c), by positivity, fun n => ?_⟩
  rcases Nat.eq_zero_or_pos n with h | hn
  · subst h; exact ⟨0, by simp [lostR]⟩
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  set q := Y * √(bit S * n) with hq
  have q0 : 0 < q := by positivity
  have q2 : q ^ 2 = Y ^ 2 * (bit S * n) := by rw [hq, mul_pow, Real.sq_sqrt (by positivity)]
  set a := √(q / P) with ha
  have a2 : a ^ 2 = q / P := Real.sq_sqrt (by positivity)
  have Pa : P * a ^ 2 = q := by rw [a2]; field_simp
  set γ : ℕ → ℝ := fun p => if p < 2 * P then 2 * c else Y ^ 2 / q with hγ
  have g0 : ∀ p, 0 ≤ γ p := fun p => by simp only [hγ]; split_ifs <;> positivity
  have hk : ∀ p (h : St (Fin 2)), Known Y (1 / c) (spree P a x₀) p h → (spr h).trace ≤ γ p := fun p h H => by
    simp only [hγ]; split_ifs with hp
    · refine (known_trace (spr_pos h) (κ := 1 / c) (by positivity) fun v => (le_add_of_nonneg_right (sum_nonneg fun q _ => by positivity)).trans (H v)).trans (le_of_eq ?_)
      simp
    · refine (known_trace (spr_pos h) (κ := 1 / c + 2 * (P * a ^ 2) / Y ^ 2) (by positivity) (spree_known (not_lt.1 hp) H)).trans ?_
      rw [Pa, Fintype.card_fin, div_le_div_iff₀ (by positivity) q0]
      have : Y ^ 2 * (1 / c + 2 * q / Y ^ 2) = Y ^ 2 / c + 2 * q := by field_simp
      rw [this]; push_cast; have : 0 < Y ^ 2 / c := by positivity
      linarith
  have start : Known Y (1 / c) (spree P a x₀) 0 h₀ := fun v => by
    rw [range_zero, sum_empty, add_zero, one_div, inv_mul_le_iff₀ c0]; exact hc v
  refine ⟨spree P a x₀, ?_⟩
  have W := swing_from (hS := hS) (hY := hY) g0 hk n 0 0 h₀ 0 start
  have ex : bit S • (0 : Fin 2 → ℝ) + spree P a x₀ 0 = x₀ := by simp [spree]
  rw [ex] at W
  refine W.trans ?_
  rw [← hT₀, eT, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (sum_nonneg fun p _ => by have := g0 (0 + p); unfold swingCost; positivity), ENNReal.toReal_ofReal ENNReal.toReal_nonneg]
  refine ENNReal.ofReal_le_ofReal ?_
  have one : ∀ (i : ℕ) (b : ℝ), 0 ≤ b → ∑ p ∈ range n, (if p = i then b else 0) ≤ b := fun i b hb => by
    rw [sum_ite_eq']; split_ifs <;> linarith
  have many : ∀ b : ℝ, 0 ≤ b → ∑ p ∈ range n, (if p < 2 * P then b else 0) ≤ 2 * P * b := fun b hb => by
    rw [← sum_filter, sum_const, nsmul_eq_mul]
    refine mul_le_mul_of_nonneg_right ?_ hb
    have : ((range n).filter (· < 2 * P)).card ≤ 2 * P := by
      calc _ ≤ (range (2 * P)).card := card_le_card fun p hp => mem_range.2 (mem_filter.1 hp).2
        _ = _ := card_range _
    exact_mod_cast this
  have cost : ∀ p, swingCost S (spree P a x₀) γ (0 + p) ≤ (if p = 0 then 6 * S ^ 2 * a ^ 2 + A else 0) + (if p = P then 6 * S ^ 2 * a ^ 2 else 0) + (if p = 2 * P then 6 * S ^ 2 * a ^ 2 else 0) + (if p < 2 * P then 4 * a ^ 2 else 0) + (if p < 2 * P then 8 * bit S * c else 0) + 4 * bit S * (Y ^ 2 / q) := fun p => by
    rw [zero_add, swingCost]
    have h1 := spree_cost hS P0 a x₀ p
    have h2 : 4 * bit S * γ p ≤ (if p < 2 * P then 8 * bit S * c else 0) + 4 * bit S * (Y ^ 2 / q) := by
      simp only [hγ]; split_ifs
      · have : 0 ≤ 4 * bit S * (Y ^ 2 / q) := by positivity
        linarith
      · linarith
    linarith
  have tot := sum_le_sum fun p (_ : p ∈ range n) => cost p
  simp only [sum_add_distrib] at tot
  rw [sum_const, card_range, nsmul_eq_mul] at tot
  have t1 := one 0 (6 * S ^ 2 * a ^ 2 + A) (by positivity)
  have t2 := one P (6 * S ^ 2 * a ^ 2) (by positivity)
  have t3 := one (2 * P) (6 * S ^ 2 * a ^ 2) (by positivity)
  have t4 := many (4 * a ^ 2) (by positivity)
  have t5 := many (8 * bit S * c) (by positivity)
  have t6 : (n : ℝ) * (4 * bit S * (Y ^ 2 / q)) = 4 * q := by
    have : (n : ℝ) * (4 * bit S * (Y ^ 2 / q)) = 4 * (Y ^ 2 * (bit S * n)) / q := by ring
    rw [this, ← q2]; field_simp
  have t7 : 18 * S ^ 2 * a ^ 2 ≤ q := by rw [← Pa]; exact mul_le_mul_of_nonneg_right hP (sq_nonneg _)
  nlinarith
end Plan

/-! ### The one beside the other -/

section Beat
variable {S Y b : ℝ} {hS : 1 < S} {hY : 0 < Y} {r : ℕ} {Λ : Type*} [Fintype Λ] [Nonempty Λ] {τ : ℕ → St (Fin 2) → Λ → Fin 2 → ℝ} {top cap : (Fin 2 → ℝ) → ℝ}

/-- **No factor holds for all bodies where the stray is held.** `2 S` acts or more, whatever is held: in real pay it falls behind the settled rule told `v` by `Y √N / 20`, whatever `S` is. One who swings from side to side of the best place falls behind by `10 Y √N / (2 S - 1)`. So there the one is `(2 S - 1) / 200` times as far off as the other. `N` is known to the one who swings. -/
theorem swings_beat (H : Roofed (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) (flipP (Fin 2) S).Q 1 b top cap) (mt : Modest top) (mc : Modest cap) (hτ : ∀ t l, Measurable fun h => τ t h l) (hr : 2 * S ≤ r + 1) (h₀ : St (Fin 2)) (q₀ x₀ : Fin 2 → ℝ) :
    ∃ N₀ : ℕ, ∀ N : ℕ, N₀ ≤ N → ∃ U : ℕ → Fin 2 → ℝ,
      ∫⁻ w, bel h₀ w * below (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) top (swingNext (flip (Fin 2) S hS Y hY)) (swingAct S U) N 0 x₀ w (h₀, 0, 0, x₀) ≤
        N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) w)) + ENNReal.ofReal (10 * (Y * √N) / (2 * S - 1)) ∧
      N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) w)) + ENNReal.ofReal ((2 * S - 1) / 200 * (10 * (Y * √N) / (2 * S - 1))) ≤
        ∫⁻ w, bel h₀ w * below (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) top (ownNext (flip (Fin 2) S hS Y hY) τ r) (ownAct (flip (Fin 2) S hS Y hY) τ) N 0 x₀ w (h₀, q₀, 0, 0, x₀) := by
  set D := flip (Fin 2) S hS Y hY with hD
  have d0 : 0 < 2 * S - 1 := by linarith
  set Ē := ∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D (flipP (Fin 2) S) ((S - 1) • 1) w)
  -- who swings
  obtain ⟨C₁, C₁0, up⟩ := swings_most (Y := Y) (hY := hY) hS h₀ x₀
  have fin1 := modest_mean (first_modest (D := D) (Z := (S - 1) • 1) mc x₀) h₀
  set T₁ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (cap w - D.worth ((S - 1) • 1) w x₀)
  have e1 : T₁ = ENNReal.ofReal T₁.toReal := (ENNReal.ofReal_toReal fin1).symm
  have T₁0 : 0 ≤ T₁.toReal := ENNReal.toReal_nonneg
  -- who holds
  have K := own_keeps (D := D) (r := r) hτ
  obtain ⟨C₂, C₂0, lo⟩ := hold_least (hY := hY) hS hτ hr h₀ q₀ x₀
  obtain ⟨J, hJ⟩ := exists_pow_lt_of_lt_one (by norm_num : (0 : ℝ) < 1 / 2) H.charged.st1
  have fin2 := modest_mean (((off_modest (D := D) (Z := (S - 1) • 1) (W := (flipP (Fin 2) S).Q) x₀).add (slack_modest (D := D) (Z := (S - 1) • 1) (W := (flipP (Fin 2) S).Q) mc)).add (modest_const (brings D ((S - 1) • 1) (flipP (Fin 2) S).Q * (b / 1)))) h₀
  set T₂ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (off D ((S - 1) • 1) (flipP (Fin 2) S).Q w x₀ + slack D ((S - 1) • 1) (flipP (Fin 2) S).Q cap w + brings D ((S - 1) • 1) (flipP (Fin 2) S).Q * (b / 1)) with hT₂
  have e2 : T₂ = ENNReal.ofReal T₂.toReal := (ENNReal.ofReal_toReal fin2).symm
  have T₂0 : 0 ≤ T₂.toReal := ENNReal.toReal_nonneg
  obtain ⟨N₁, big₁⟩ := big ((2 * S - 1) * (T₁.toReal + C₁) * 10 / Y)
  obtain ⟨N₂, big₂⟩ := big (80 * (T₂.toReal + C₂ / 4) / Y)
  refine ⟨max (max N₁ N₂) (10 * (J + r) + 100), fun N hN => ?_⟩
  have n1 : N₁ ≤ N := (le_max_left _ _).trans ((le_max_left _ _).trans hN)
  have n2 : N₂ ≤ N := (le_max_right _ _).trans ((le_max_left _ _).trans hN)
  have n3 : 10 * (J + r) + 100 ≤ N := (le_max_right _ _).trans hN
  have b1 := big₁ N n1
  have b2 := big₂ N n2
  rw [div_le_iff₀ hY] at b1 b2
  have n100 : (100 : ℝ) ≤ N := by exact_mod_cast (Nat.le_add_left _ _).trans n3
  obtain ⟨U, hU⟩ := up ((N + 1) / 2)
  refine ⟨U, ?_, ?_⟩
  · have A := below_most (b' := Prod.fst) (nx := swingNext D) (σ := swingAct S U) H mt mc N x₀ (h₀, 0, 0, x₀)
    refine A.trans ?_
    rw [add_assoc]
    refine add_le_add le_rfl ?_
    have L : ∫⁻ w, bel h₀ w * lostR D (swingNext D) (swingAct S U) N 0 x₀ w (h₀, 0, 0, x₀) ≤ ENNReal.ofReal (13 * (Y * √(bit S * ((N + 1) / 2 : ℕ))) + C₁) :=
      (lintegral_mono fun w => mul_le_mul_right (lost_mono (by omega) _ _ _ _) _).trans hU
    refine (add_le_add (le_of_eq e1) L).trans ?_
    rw [← ENNReal.ofReal_add T₁0 (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have s1 : √(bit S * ((N + 1) / 2 : ℕ)) ≤ 3 / 4 * √N / (2 * S - 1) := by
      refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
      have h1 : (((N + 1) / 2 : ℕ) : ℝ) ≤ (N + 1) / 2 := by exact_mod_cast Nat.cast_div_le (m := N + 1) (n := 2) (α := ℝ)
      rw [bit, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), one_div, inv_mul_eq_div]
      exact div_le_div_of_nonneg_right (by linarith) (by positivity)
    have s2 : T₁.toReal + C₁ ≤ 1 / 10 * (Y * √N) / (2 * S - 1) := by rw [le_div_iff₀ d0]; linarith
    have s3 := mul_le_mul_of_nonneg_left s1 (by positivity : 0 ≤ 13 * Y)
    have s4 : 13 * Y * (3 / 4 * √N / (2 * S - 1)) = 39 / 4 * (Y * √N) / (2 * S - 1) := by ring
    have s5 : 10 * (Y * √N) / (2 * S - 1) = 39 / 4 * (Y * √N) / (2 * S - 1) + 1 / 10 * (Y * √N) / (2 * S - 1) + 3 / 20 * (Y * √N) / (2 * S - 1) := by ring
    have s6 : 0 ≤ 3 / 20 * (Y * √N) / (2 * S - 1) := by positivity
    linarith
  · obtain ⟨n, hn⟩ : ∃ n, N = J + n := ⟨N - J, by omega⟩
    have A := below_least H mt mc K J n x₀ (h₀, q₀, 0, 0, x₀)
    have B := lo (n / (r + 1))
    set L := ∫⁻ w, bel h₀ w * lostR D (ownNext D τ r) (ownAct D τ) n 0 x₀ w (h₀, q₀, 0, 0, x₀) with hL
    have B1 := B.trans (add_le_add (mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (lost_mono (Nat.div_mul_le_self n (r + 1)) _ _ _ _) _) 2) le_rfl)
    change _ ≤ 2 * L + _ at B1
    have e3 : (2 * S - 1) / 200 * (10 * (Y * √N) / (2 * S - 1)) = Y * √N / 20 := by have := d0.ne'; field_simp; norm_num
    rw [e3]
    have near : (N : ℝ) * (9 / 10) ≤ (n / (r + 1) * (r + 1) : ℕ) := by
      have := Nat.div_add_mod n (r + 1); have h2 : n % (r + 1) < r + 1 := Nat.mod_lt n (Nat.succ_pos r)
      have h3 : 9 * N ≤ 10 * (n / (r + 1) * (r + 1)) := by rw [mul_comm (r + 1)] at this; omega
      have h4 : (9 : ℝ) * N ≤ 10 * ((n / (r + 1) * (r + 1) : ℕ) : ℝ) := by exact_mod_cast h3
      linarith
    have s1 : √N / 4 ≤ √((n / (r + 1) * (r + 1) : ℕ) / 14) := by
      refine Real.le_sqrt_of_sq_le ?_
      rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]; linarith
    have s2 := mul_le_mul_of_nonneg_left s1 hY.le
    have key : ENNReal.ofReal (Y * √N / 20) + T₂ ≤ ENNReal.ofReal (1 - (1 - 1 / b) ^ J) * L := by
      have h1 : ENNReal.ofReal (Y * √N / 20 + T₂.toReal) + ENNReal.ofReal (C₂ / 4) ≤ ENNReal.ofReal (1 / 4) * (2 * L) + ENNReal.ofReal (C₂ / 4) := by
        have h2 : ENNReal.ofReal (C₂ / 4) = ENNReal.ofReal (1 / 4) * ENNReal.ofReal C₂ := by rw [← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), h2, ← mul_add]
        refine le_trans ?_ (mul_le_mul_right B1 _)
        rw [← ENNReal.ofReal_mul (by norm_num)]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [Fintype.card_fin]; push_cast at s2 ⊢
        linarith
      have h3 := (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h1
      rw [ENNReal.ofReal_add (by positivity) T₂0, ← e2] at h3
      refine h3.trans ?_
      rw [← mul_assoc]
      refine mul_le_mul_left ?_ L
      rw [show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp, ← ENNReal.ofReal_mul (by norm_num)]
      exact ENNReal.ofReal_le_ofReal (by linarith)
    have F := (add_le_add_right key (N * Ē))
    rw [← add_assoc] at F
    rw [hn] at F ⊢
    exact (ENNReal.add_le_add_iff_right fin2).1 (F.trans A)
end Beat

/-! ### One slow number -/

/-- **How long to hold in a slow body.** One number that keeps `l` of itself an act; `n` acts, longer than `(1 + l) / (1 - l)`. The weights nearest to even that forget the start, `1 - λ l^j` in proportion, cost `n / (n - (1 + l) / (1 - l))` times what even ones would, or less: a factor `3` at `3 / (1 - l)` acts, `1 + η` at `(1 + 1 / η)` times `(1 + l) / (1 - l)`. -/
theorem slow_hold {l : ℝ} (h0 : 0 < l) (h1 : l < 1) {n : ℕ} (hn : (1 + l) / (1 - l) < n) :
    ∃ c : ℕ → ℝ, Fades (1 : Matrix Unit Unit ℝ) (l • 1) n c ∧ n * ∑ j ∈ range n, c j ^ 2 ≤ n / (n - (1 + l) / (1 - l)) := by
  have d : 0 < 1 - l := by linarith
  have n0 : (0 : ℝ) < n := lt_trans (by positivity) hn
  have n1 : 0 < n := by exact_mod_cast n0
  set A := ∑ j ∈ range n, l ^ j with hA
  set B := ∑ j ∈ range n, (l ^ j) ^ 2 with hB
  have B0 : 0 < B := sum_pos (fun j _ => by positivity) ⟨0, mem_range.2 n1⟩
  have pn : 0 < l ^ n := by positivity
  have pn1 : l ^ n < 1 := pow_lt_one₀ h0.le h1 n1.ne'
  have a1 : (1 - l) * A = 1 - l ^ n := by rw [hA, mul_comm]; have := geom_sum_mul l n; linarith
  have a2 : (1 - l) * (1 + l) * B = (1 - l ^ n) * (1 + l ^ n) := by
    have := geom_sum_mul (l ^ 2) n
    have e : B = ∑ j ∈ range n, (l ^ 2) ^ j := sum_congr rfl fun j _ => by rw [← pow_mul, ← pow_mul, mul_comm]
    rw [← e, ← pow_mul, mul_comm 2 n, pow_mul] at this; linear_combination -this
  have q : A ^ 2 / B ≤ (1 + l) / (1 - l) := by
    rw [div_le_div_iff₀ B0 d]
    have h2 : (1 - l) * (A ^ 2 * (1 - l)) ≤ (1 - l) * ((1 + l) * B) := by
      calc _ = ((1 - l) * A) ^ 2 := by ring
        _ = (1 - l ^ n) * (1 - l ^ n) := by rw [a1]; ring
        _ ≤ (1 - l ^ n) * (1 + l ^ n) := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
        _ = _ := by rw [← a2]; ring
    exact le_of_mul_le_mul_left h2 d
  set T := n - A ^ 2 / B with hT
  have T0 : 0 < T := by linarith
  have s1 : ∑ j ∈ range n, (1 - A / B * l ^ j) = T := by
    rw [sum_sub_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul, mul_one, hT]; ring
  have s2 : ∑ j ∈ range n, (1 - A / B * l ^ j) * l ^ j = 0 := by
    have : ∀ j, (1 - A / B * l ^ j) * l ^ j = l ^ j - A / B * (l ^ j) ^ 2 := fun j => by ring
    simp only [this]; rw [sum_sub_distrib, ← mul_sum, ← hA, ← hB]; field_simp; ring
  have s3 : ∑ j ∈ range n, (1 - A / B * l ^ j) ^ 2 = T := by
    have : ∀ j, (1 - A / B * l ^ j) ^ 2 = (1 - A / B * l ^ j) - A / B * ((1 - A / B * l ^ j) * l ^ j) := fun j => by ring
    simp only [this]; rw [sum_sub_distrib, ← mul_sum, s1, s2]; ring
  refine ⟨fun j => T⁻¹ * (1 - A / B * l ^ j), ⟨by rw [← mul_sum, s1, inv_mul_cancel₀ T0.ne'], ?_⟩, ?_⟩
  · have e : ∑ j ∈ range n, (T⁻¹ * (1 - A / B * l ^ j)) • (l • (1 : Matrix Unit Unit ℝ)) ^ (j + 1) = (T⁻¹ * l * ∑ j ∈ range n, (1 - A / B * l ^ j) * l ^ j) • 1 := by
      rw [mul_sum, sum_smul]
      refine sum_congr rfl fun j _ => ?_
      rw [smul_pow, one_pow, smul_smul]; congr 1; ring
    rw [e, s2]; simp
  · have e : ∑ j ∈ range n, (T⁻¹ * (1 - A / B * l ^ j)) ^ 2 = T⁻¹ := by
      simp only [mul_pow]; rw [← mul_sum, s3]; field_simp
    rw [e, ← div_eq_mul_inv]
    exact div_le_div_of_nonneg_left n0.le (by linarith) (by linarith)

/-! ### No agent does better -/

section Least
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {S : ℝ} {hS : 1 < S} {Y : ℝ} {hY : 0 < Y}

/-- **What strays may tell there for their price: `(2 S - 1)²`**, and to swing is what tells that much. A held one tells `1`. -/
theorem flip_stores : Stores (flip ι S hS Y hY) (flip ι S hS Y hY).E⁻¹ (((2 * S - 1) ^ 2 * (S - 1)) • 1) ((2 * S - 1) ^ 2) where
  psd := PosDef.one.smul (mul_pos (pow_pos (by linarith) 2) (by linarith))
  pos := pow_pos (by linarith) 2
  hears := fun z e => by
    have h0 : 0 < S := by linarith
    have d0 : 0 < 2 * S - 1 := by linarith
    have hE : (flip ι S hS Y hY).E⁻¹ = ((2 * S - 1) ^ 2) • 1 := by
      refine inv_eq_right_inv ?_
      rw [flip_E, smul_mul_smul_comm, Matrix.one_mul, bit, one_div_mul_cancel (pow_pos d0 2).ne', one_smul]
    rw [hE]
    change ((1 : Matrix ι ι ℝ) *ᵥ _) ⬝ᵥ _ *ᵥ ((1 : Matrix ι ι ℝ) *ᵥ _) + _ ≤ _ + _ * (_ ⬝ᵥ (S ^ 2 • (1 : Matrix ι ι ℝ)) *ᵥ _)
    simp only [smul_mulVec, one_mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, flip_drive]
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_le_sum fun j _ => ?_
    have k : z j * ((2 * S - 1) ^ 2 * (S - 1) * z j) + (2 * S - 1) ^ 2 * (e j * (S ^ 2 * e j)) - ((back S * z j + e j) * ((2 * S - 1) ^ 2 * (back S * z j + e j)) + (back S * z j + e j) * ((2 * S - 1) ^ 2 * (S - 1) * (back S * z j + e j))) = (2 * S - 1) ^ 2 * ((S - 1) / S * (S * e j + z j) ^ 2) := by
      rw [back]; generalize (2 * S - 1) ^ 2 = d; field_simp; ring
    have : 0 ≤ (2 * S - 1) ^ 2 * ((S - 1) / S * (S * e j + z j) ^ 2) := mul_nonneg (by positivity) (mul_nonneg (div_nonneg (by linarith) h0.le) (sq_nonneg _))
    linarith

/-- **And no agent does better than the one who swings, but for a factor `25` that `S` isn't in**: any acts, lots and record, two lines, in real pay. -/
theorem swings_near {b : ℝ} {top cap : (Fin 2 → ℝ) → ℝ} (H : Roofed (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) (flipP (Fin 2) S).Q 1 b top cap) (mt : Modest top) (mc : Modest cap) (h₀ : St (Fin 2)) (x₀ : Fin 2 → ℝ) :
    ∃ N₀ : ℕ, ∀ {L R : Type*} [Fintype L] [Nonempty L] [MeasurableSpace R] {nx : R → L → (Fin 2 → ℝ) → ℝ → R} {b' : R → St (Fin 2)} {σ : ℕ → R → L → Fin 2 → ℝ} (_ : Keeps (flip (Fin 2) S hS Y hY) nx b' σ) (r₀ : R) (_ : b' r₀ = h₀) (N : ℕ), N₀ ≤ N →
      N * (∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) ((S - 1) • 1) w)) + ENNReal.ofReal (1 / 25 * (10 * (Y * √N) / (2 * S - 1))) ≤
        ∫⁻ w, bel h₀ w * below (flip (Fin 2) S hS Y hY) (flipP (Fin 2) S) top nx σ N 0 x₀ w r₀ := by
  set D := flip (Fin 2) S hS Y hY with hD
  have d0 : 0 < 2 * S - 1 := by linarith
  obtain ⟨J, hJ⟩ := exists_pow_lt_of_lt_one (by norm_num : (0 : ℝ) < 1 / 10) H.charged.st1
  have fin2 := modest_mean (((off_modest (D := D) (Z := (S - 1) • 1) (W := (flipP (Fin 2) S).Q) x₀).add (slack_modest (D := D) (Z := (S - 1) • 1) (W := (flipP (Fin 2) S).Q) mc)).add (modest_const (brings D ((S - 1) • 1) (flipP (Fin 2) S).Q * (b / 1)))) h₀
  set T₂ := ∫⁻ w, bel h₀ w * ENNReal.ofReal (off D ((S - 1) • 1) (flipP (Fin 2) S).Q w x₀ + slack D ((S - 1) • 1) (flipP (Fin 2) S).Q cap w + brings D ((S - 1) • 1) (flipP (Fin 2) S).Q * (b / 1)) with hT₂
  have e2 : T₂ = ENNReal.ofReal T₂.toReal := (ENNReal.ofReal_toReal fin2).symm
  have T₂0 : 0 ≤ T₂.toReal := ENNReal.toReal_nonneg
  set C₂ := max ((D.Y ^ 2 * (D.E⁻¹ * (spr h₀)⁻¹).trace + far D (((2 * S - 1) ^ 2 * (S - 1)) • 1) h₀ x₀) / (2 * (2 * S - 1) ^ 2)) 0 with hC₂
  have C₂0 : 0 ≤ C₂ := le_max_right _ _
  obtain ⟨N₂, big₂⟩ := big ((2 * S - 1) * (T₂.toReal + C₂ * (9 / 20)) * 100 / Y)
  refine ⟨max N₂ (10 * J), fun {L R _ _ _ nx b' σ} K r₀ hr N hN => ?_⟩
  have n2 : N₂ ≤ N := (le_max_left _ _).trans hN
  have n3 : 10 * J ≤ N := (le_max_right _ _).trans hN
  have b2 := big₂ N n2
  rw [div_le_iff₀ hY] at b2
  obtain ⟨n, hn⟩ : ∃ n, N = J + n := ⟨N - J, by omega⟩
  have A := below_least H mt mc K J n x₀ r₀
  have B := floor_slow K (missed_still (D := D) fun _ => rfl) flip_stores n r₀ x₀
  rw [hr] at A B
  set Ē := ∫⁻ w, bel h₀ w * ENNReal.ofReal (top w - gains D (flipP (Fin 2) S) ((S - 1) • 1) w)
  set Q := ∫⁻ w, bel h₀ w * lostR D nx σ n 0 x₀ w r₀ with hQ
  have B1 := B.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal (le_max_left _ 0)))
  rw [← hC₂] at B1
  have near : (N : ℝ) * (9 / 10) ≤ n := by
    have h3 : 9 * N ≤ 10 * n := by omega
    have h4 : (9 : ℝ) * N ≤ 10 * (n : ℝ) := by exact_mod_cast h3
    linarith
  have s1 : 47 / 50 * √N / (2 * S - 1) ≤ √(n / (2 * S - 1) ^ 2) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
    exact div_le_div_of_nonneg_right (by linarith) (by positivity)
  have s2 := mul_le_mul_of_nonneg_left s1 hY.le
  have s3 : T₂.toReal + C₂ * (9 / 20) ≤ 1 / 100 * (Y * √N) / (2 * S - 1) := by rw [le_div_iff₀ d0]; linarith
  have key : ENNReal.ofReal (1 / 25 * (10 * (Y * √N) / (2 * S - 1))) + T₂ ≤ ENNReal.ofReal (1 - (1 - 1 / b) ^ J) * Q := by
    have h1 : ENNReal.ofReal (1 / 25 * (10 * (Y * √N) / (2 * S - 1)) + T₂.toReal) + ENNReal.ofReal (C₂ * (9 / 20)) ≤ ENNReal.ofReal (9 / 20) * (2 * Q) + ENNReal.ofReal (C₂ * (9 / 20)) := by
      have h2 : ENNReal.ofReal (C₂ * (9 / 20)) = ENNReal.ofReal (9 / 20) * ENNReal.ofReal C₂ := by rw [← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring
      rw [← ENNReal.ofReal_add (by positivity) (by positivity), h2, ← mul_add]
      refine le_trans ?_ (mul_le_mul_right B1 _)
      rw [← ENNReal.ofReal_mul (by norm_num)]
      refine ENNReal.ofReal_le_ofReal ?_
      have eY : D.Y = Y := rfl
      rw [Fintype.card_fin, eY]
      have s4 : Y * (47 / 50 * √N / (2 * S - 1)) = 47 / 50 * (Y * √N / (2 * S - 1)) := by ring
      have s5 : 1 / 25 * (10 * (Y * √N) / (2 * S - 1)) = 2 / 5 * (Y * √N / (2 * S - 1)) := by ring
      have s6 : 1 / 100 * (Y * √N) / (2 * S - 1) = 1 / 100 * (Y * √N / (2 * S - 1)) := by ring
      have s7 : 0 ≤ Y * √N / (2 * S - 1) := by positivity
      push_cast at s2 ⊢
      linarith
    have h3 := (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h1
    rw [ENNReal.ofReal_add (by positivity) T₂0, ← e2] at h3
    refine h3.trans ?_
    rw [← mul_assoc]
    refine mul_le_mul_left ?_ Q
    rw [show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp, ← ENNReal.ofReal_mul (by norm_num)]
    exact ENNReal.ofReal_le_ofReal (by linarith)
  have F := (add_le_add_right key (N * Ē))
  rw [← add_assoc] at F
  rw [hn] at F ⊢
  exact (ENNReal.add_le_add_iff_right fin2).1 (F.trans A)
end Least

end DelayedConstant
end Bamdp

#print axioms Bamdp.DelayedConstant.fair_tight
#print axioms Bamdp.DelayedConstant.owes_dark
#print axioms Bamdp.DelayedConstant.every_body
#print axioms Bamdp.DelayedConstant.loses_dark
#print axioms Bamdp.DelayedConstant.missed_any
#print axioms Bamdp.DelayedConstant.long_hold
#print axioms Bamdp.DelayedConstant.slow_hold
#print axioms Bamdp.DelayedConstant.floor_slow
#print axioms Bamdp.DelayedConstant.stores_charged
#print axioms Bamdp.DelayedConstant.stores_rest
#print axioms Bamdp.DelayedConstant.lost_own
#print axioms Bamdp.DelayedConstant.real_most
#print axioms Bamdp.DelayedConstant.real_least
#print axioms Bamdp.DelayedConstant.near_best
#print axioms Bamdp.DelayedConstant.roofed_all
#print axioms Bamdp.DelayedConstant.near_best_all
#print axioms Bamdp.DelayedConstant.cart_near
#print axioms Bamdp.DelayedConstant.flip_roofed
#print axioms Bamdp.DelayedConstant.hold_least
#print axioms Bamdp.DelayedConstant.swing_from
#print axioms Bamdp.DelayedConstant.swings_most
#print axioms Bamdp.DelayedConstant.swings_beat
#print axioms Bamdp.DelayedConstant.flip_stores
#print axioms Bamdp.DelayedConstant.swings_near
