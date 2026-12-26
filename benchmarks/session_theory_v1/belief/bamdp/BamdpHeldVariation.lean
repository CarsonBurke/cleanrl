import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# What pays only together has to be tried together

A memory is worth having only if something is given for the news, the news is kept, and it is used. Each of these alone is a loss or nothing. Can such a habit come out of return alone, with no bonus?

An agent has an old and a new way to act and write at each of its decisions, and `gain S` is what it earns more than the old one if it goes the new way at just the decisions in `S`. Nothing else is asked of the agent, its memory or the world.

* `apart_gain`: a coin for EACH decision, new with chance `t i`. If the news costs `c` at the decision `a`, and pays `g` only if all the rest is new too, and no change without the news gains anything (`rest`; if one alone pays more than `c` there is no trap), then the mean gain is at most `t a * ((g + c) * ∏ others t - c)`.
* `apart_trap`: so with one chance `t` for all of `n + 1` decisions the gain is below zero as long as `t ^ n < c / (g + c)`. So no small variation of this kind pays, and that grows to all `t < 1` as `n` does (`trap_grows`). It is of the gain and not of its slope: near the old way the slope points back too (by hand), but further out in this range it can lead on (`leaves` in the reading).
* `held_gain`: ONE coin, held from the cost to the use. The mean gain is `t * g`, for every `t`, whatever is lost in between. No trap.
* `key_exact`: the bound of `apart_gain` is met, by a key that is bought, kept and used.

So return alone is enough for the direction, if what varies is whole ways of acting and writing, held for as long as the news takes to pay. How long that is belongs to the world and not to this file.

`t` and the coin are means of the proof, not parts for an agent: no rate of noise and no time to hold it is meant to be set. What varies can be the memory itself. Then it lasts just as long as the agent's own writes leave it, and those answer to the return like all else. That this comes out well is not shown.

## Limits

* A comparison of two GIVEN ways. How the new one is found isn't said, nor how likely a draw is to be a good one: `held_gain` has the factor `t`, and `t` may be tiny.
* Means, not samples: nothing on how many lives it takes to see `t * g`.
* The coins of `apart_gain` don't see each other. A memory that records its own coin is `held_gain`.
* Not new in kind, from memory and not looked up: no small news is worth its price (Radner and Stiglitz); noise in the parameters in place of the acts; what is linear in a law has no local best but the best.
-/

open Finset
namespace Bamdp
namespace HeldVariation

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The chance that just the decisions in `S` go the new way. -/
def chance (t : ι → ℝ) (S : Finset ι) : ℝ := (∏ i ∈ S, t i) * ∏ i ∈ univ \ S, (1 - t i)

/-- What is earned more in the mean, with a coin for each decision. -/
def apart (t : ι → ℝ) (gain : Finset ι → ℝ) : ℝ := ∑ S ∈ univ.powerset, chance t S * gain S

/-- The same with one coin, held. -/
def held (t : ℝ) (gain : Finset ι → ℝ) : ℝ := t * gain univ + (1 - t) * gain ∅

omit [DecidableEq ι] in
lemma chance_nonneg [DecidableEq ι] {t : ι → ℝ} (h0 : ∀ i, 0 ≤ t i) (h1 : ∀ i, t i ≤ 1) (S : Finset ι) : 0 ≤ chance t S :=
  mul_nonneg (prod_nonneg fun i _ => h0 i) (prod_nonneg fun i _ => sub_nonneg.2 (h1 i))

/-- The decision `a` goes the new way with chance `t a`, whatever the others do. -/
lemma chance_at (t : ι → ℝ) (a : ι) : ∑ S ∈ univ.powerset, chance t S * (if a ∈ S then 1 else 0) = t a := by
  have h := prod_add t (fun i => if i = a then 0 else 1 - t i) univ
  have l : ∏ i, (t i + if i = a then 0 else 1 - t i) = t a := by
    rw [prod_eq_single a (fun i _ hi => by simp [hi]) (fun h => absurd (mem_univ a) h)]; simp
  rw [l] at h
  rw [h]
  refine sum_congr rfl fun S _ => ?_
  by_cases ha : a ∈ S
  · rw [ite_eq_left ha, mul_one, chance]
    congr 1
    refine prod_congr rfl fun i hi => ?_
    have : i ≠ a := fun e => (mem_sdiff.1 hi).2 (e ▸ ha)
    simp [this]
  · rw [ite_eq_right ha, mul_zero, prod_eq_zero (i := a) (s := univ \ S) (by simp [ha]) (by simp), mul_zero]

/-- What is lost at `a`, and won if all is new. -/
def key (a : ι) (c g : ℝ) (S : Finset ι) : ℝ := (if S = univ then g + c else 0) - c * (if a ∈ S then 1 else 0)

/-- **The key**: bought at `a` for `c`, of use only if all else is new too. -/
theorem key_exact (t : ι → ℝ) (a : ι) (c g : ℝ) : apart t (key a c g) = t a * ((g + c) * ∏ i ∈ univ.erase a, t i - c) := by
  have h1 : ∑ S ∈ univ.powerset, chance t S * (if S = univ then g + c else 0) = (∏ i, t i) * (g + c) := by
    rw [sum_eq_single univ (fun S _ hS => by simp [hS]) (fun h => absurd (mem_powerset.2 (subset_refl _)) h)]
    simp [chance]
  have h2 : ∑ S ∈ univ.powerset, chance t S * (c * (if a ∈ S then 1 else 0)) = c * t a := by
    rw [← chance_at t a, mul_sum]; exact sum_congr rfl fun S _ => by ring
  unfold apart key
  simp only [mul_sub, sum_sub_distrib]
  rw [h1, h2, ← mul_prod_erase univ t (mem_univ a)]; ring

/-- **A coin for each decision.** -/
theorem apart_gain {t : ι → ℝ} (h0 : ∀ i, 0 ≤ t i) (h1 : ∀ i, t i ≤ 1) {gain : Finset ι → ℝ} {a : ι} {c g : ℝ} (all : gain univ ≤ g) (cost : ∀ S, S ≠ univ → a ∈ S → gain S ≤ -c) (rest : ∀ S, a ∉ S → gain S ≤ 0) :
    apart t gain ≤ t a * ((g + c) * ∏ i ∈ univ.erase a, t i - c) := by
  rw [← key_exact]
  refine sum_le_sum fun S _ => mul_le_mul_of_nonneg_left ?_ (chance_nonneg h0 h1 S)
  unfold key
  by_cases hS : S = univ
  · subst hS; simpa using all
  · by_cases ha : a ∈ S
    · simpa [hS, ha] using cost S hS ha
    · simpa [hS, ha] using rest S ha

/-- **The trap.** `n + 1` decisions have to change together. -/
theorem apart_trap {n : ℕ} (hn : Fintype.card ι = n + 1) {t : ℝ} (t0 : 0 < t) (t1 : t ≤ 1) {gain : Finset ι → ℝ} {a : ι} {c g : ℝ} (pos : 0 < g + c) (small : t ^ n < c / (g + c))
    (all : gain univ ≤ g) (cost : ∀ S, S ≠ univ → a ∈ S → gain S ≤ -c) (rest : ∀ S, a ∉ S → gain S ≤ 0) : apart (fun _ => t) gain < 0 := by
  refine (apart_gain (fun _ => t0.le) (fun _ => t1) all cost rest).trans_lt (mul_neg_of_pos_of_neg t0 ?_)
  rw [prod_const, card_erase_of_mem (mem_univ a), card_univ, hn, Nat.add_sub_cancel]
  rw [lt_div_iff₀ pos] at small; linarith

/-- With enough decisions between, any chance short of one is in the trap. -/
theorem trap_grows {t c g : ℝ} (t0 : 0 ≤ t) (t1 : t < 1) (c0 : 0 < c) (g0 : 0 < g) : ∃ n₀, ∀ n ≥ n₀, t ^ n < c / (g + c) := by
  obtain ⟨n₀, h⟩ := exists_pow_lt_of_lt_one (show 0 < c / (g + c) by positivity) t1
  exact ⟨n₀, fun n hn => (pow_le_pow_of_le_one t0 t1.le hn).trans_lt h⟩

omit [DecidableEq ι] in
/-- **One coin, held.** Every chance gains, whatever the parts lose alone. -/
theorem held_gain {t : ℝ} {gain : Finset ι → ℝ} (old : gain ∅ = 0) : held t gain = t * gain univ := by simp [held, old]

/-- Side by side, at the same chance: apart it loses, held it gains. -/
theorem held_not_apart {n : ℕ} (hn : Fintype.card ι = n + 1) {t : ℝ} (t0 : 0 < t) (t1 : t ≤ 1) {gain : Finset ι → ℝ} {a : ι} {c g : ℝ} (g0 : 0 < g) (c0 : 0 < c) (small : t ^ n < c / (g + c))
    (old : gain ∅ = 0) (all : gain univ = g) (cost : ∀ S, S ≠ univ → a ∈ S → gain S ≤ -c) (rest : ∀ S, a ∉ S → gain S ≤ 0) : apart (fun _ => t) gain < 0 ∧ 0 < held t gain :=
  ⟨apart_trap hn t0 t1 (by positivity) small all.le cost rest, by rw [held_gain old, all]; positivity⟩

end HeldVariation
end Bamdp
#print axioms Bamdp.HeldVariation.key_exact
#print axioms Bamdp.HeldVariation.apart_gain
#print axioms Bamdp.HeldVariation.trap_grows
#print axioms Bamdp.HeldVariation.held_not_apart
