import BamdpActorReads

/-!
# Spread that IS doubt: at most about twice the least any spreads lose, however long the life, if one draw tells little

`BamdpNoisySlope.in_step` keeps looking alive if steps in log spread shrink as what is shown. As a rule set by hand that is a patch. It comes out by itself if the agent's spread is its doubt about the best act, that is if it draws its acts from what it believes the best act to be. How much does such an agent lose?

The worth of an act falls off as the square of how far it is from the best one. An act drawn with spread `u` (its variance) about the mean belief tells `κ u` of where the best is, `κ = (bend / noise)²`. A turn loses `u` for departing and one over how sure it is for not knowing (`lost`, in units of half the bend).

* `own_sure`: the agent with spread one over how sure it is. `root`: its sureness goes as the root of `p² + 2 κ n`.
* `any`: what ANY spreads lose, set for that length of life or not, is at least what the sureness they end at asks for.
* `twice`: so the agent's own loss, less a share `κ / (2 p²)` of it, is at most twice that of any spreads, at EVERY length of life. `κ / p²` is how much the first draw tells beside what was known: at 1 the factor is 4, from 2 on it says nothing.
* `many`: the same in any number of ways at once, each with its own price, start and pace.

**Why.** Spread buys sureness for good and is paid once; not knowing is paid each turn. An agent that pays as much for the one as it is losing by the other can't be far out on either, and needn't know how long it will live.

**Reading.** A yardstick, not the agent. Drawing acts from belief is itself a rule put in by hand: the return doesn't ask for it, and it never asks whether looking pays. What it shows is that no size of spread, floor, bonus, horizon or step rule is needed to come within about twice of any set spreads, so an agent that goes by its return over its life has that much to be held to. Spread falls in ratio just as fast as evidence comes. This is Thompson's rule, and the root of the time is well known; the factor against any spreads at every length is what is shown here.

In numbers a real agent of this kind (one act, bend and level known, exact belief on a grid, 3000 lives) lost 6.3, 11.1, 19.0 by 30, 100, 300 turns. The best of seven set spreads for each length, picked in hindsight, lost 6.3, 11.6, 20.1; no spread, 14.6, 39.0, 82.7. Here the first draw tells as much as was known, so the proof promises only a factor of 4. A little less was lost by the reader's fair tosses of half that spread (5.5, 10.0, 17.4).

## Limits

* Beside spreads set ahead, not beside the best agent that plans by its whole belief.
* What a turn tells is put at its mean, `κ u`, and what an error in the mean tells is left out, for both. The bend is known and is a square. Where looking pays only past a step, or after long practice, drawing from belief has NO fixed factor (`drawn_unbounded` in THEORY.md) and did over twice as badly as the rule by price there.
* The ways are to come apart: `many` has no spread that turns. By the reader, by hand: it holds for those too where the return itself is what tells, and fails without limit where something else tells and is priced otherwise, as states in a body may.
* One place, one act. In a body each place has its own best act, what is learned at one bears on others, and a mean belief over them has to be learned. Whose belief, and held how, isn't said here.
-/

namespace Bamdp
namespace SpreadIsDoubt

open Finset

/-- How sure one is of the best act after `n` turns with spreads `u`: a turn tells `κ u`. -/
noncomputable def sure (p κ : ℝ) (u : ℕ → ℝ) (n : ℕ) : ℝ := p + κ * ∑ i ∈ range n, u i

/-- What is lost: by departing, and by not knowing. -/
noncomputable def lost (p κ : ℝ) (u : ℕ → ℝ) (n : ℕ) : ℝ := ∑ i ∈ range n, (u i + (sure p κ u i)⁻¹)

/-- How sure the agent gets whose spread is its doubt. -/
noncomputable def own (p κ : ℝ) : ℕ → ℝ
  | 0 => p
  | n + 1 => own p κ n + κ * (own p κ n)⁻¹

variable {p κ : ℝ}

theorem own_ge (p0 : 0 < p) (κ0 : 0 ≤ κ) : ∀ n, p ≤ own p κ n
  | 0 => le_rfl
  | n + 1 => by
    have h := own_ge p0 κ0 n
    have : 0 ≤ κ * (own p κ n)⁻¹ := mul_nonneg κ0 (inv_nonneg.2 (p0.le.trans h))
    unfold own; linarith

/-- It is such an agent: its spread is one over how sure it is. -/
theorem own_sure : ∀ n, sure p κ (fun i => (own p κ i)⁻¹) n = own p κ n
  | 0 => by simp [sure, own]
  | n + 1 => by
    have h := own_sure n
    unfold sure at h ⊢
    rw [sum_range_succ, mul_add, ← add_assoc, h, own]

/-- How sure it gets goes as the root of the time. -/
theorem root (p0 : 0 < p) (κ0 : 0 ≤ κ) : ∀ n : ℕ, own p κ n ^ 2 ≤ p ^ 2 + 2 * κ * n + κ / p * (own p κ n - p) ∧ p ^ 2 + 2 * κ * n ≤ own p κ n ^ 2
  | 0 => by simp [own]
  | n + 1 => by
    obtain ⟨h1, h2⟩ := root p0 κ0 n
    have g := own_ge p0 κ0 n
    have q : 0 < own p κ n := p0.trans_le g
    set P := own p κ n with hP
    have e : own p κ (n + 1) = P + κ * P⁻¹ := rfl
    have e2 : (P + κ * P⁻¹) ^ 2 = P ^ 2 + 2 * κ + κ * P⁻¹ * (κ * P⁻¹) := by field_simp; ring
    have i : κ * P⁻¹ ≤ κ / p := by rw [div_eq_mul_inv]; exact mul_le_mul_of_nonneg_left (inv_anti₀ p0 g) κ0
    have i0 : 0 ≤ κ * P⁻¹ := by positivity
    have m := mul_le_mul_of_nonneg_right i i0
    rw [e, e2]; push_cast
    constructor
    · linarith
    · nlinarith [mul_nonneg i0 i0]

/-- What any spreads lose, by how sure they end. -/
theorem any (p0 : 0 < p) (κ0 : 0 ≤ κ) {u : ℕ → ℝ} (u0 : ∀ i, 0 ≤ u i) (n : ℕ) : sure p κ u n - p + κ * n / sure p κ u n ≤ κ * lost p κ u n := by
  have mono : ∀ i ∈ range n, sure p κ u i ≤ sure p κ u n := fun i hi => by
    unfold sure
    have := mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg (range_mono (mem_range.1 hi).le) fun j _ _ => u0 j) κ0
    linarith
  have pos : ∀ i, 0 < sure p κ u i := fun i => by
    have := mul_nonneg κ0 (sum_nonneg fun j (_ : j ∈ range i) => u0 j)
    unfold sure; linarith
  have h := sum_le_sum fun i hi => inv_anti₀ (pos i) (mono i hi)
  rw [sum_const, card_range, nsmul_eq_mul] at h
  have h' := mul_le_mul_of_nonneg_left h κ0
  unfold lost
  rw [sum_add_distrib, mul_add]
  have e : sure p κ u n - p = κ * ∑ i ∈ range n, u i := by unfold sure; ring
  rw [e, mul_div_assoc, div_eq_mul_inv]
  linarith

/-- **At most about twice what any spreads would lose, however long the life.** -/
theorem twice (p0 : 0 < p) (κ0 : 0 < κ) {u : ℕ → ℝ} (u0 : ∀ i, 0 ≤ u i) (n : ℕ) :
    (1 - κ / (2 * p ^ 2)) * lost p κ (fun i => (own p κ i)⁻¹) n ≤ 2 * lost p κ u n := by
  have mine : κ * lost p κ (fun i => (own p κ i)⁻¹) n = 2 * (own p κ n - p) := by
    have h := own_sure (p := p) (κ := κ) n
    unfold lost
    simp only [own_sure]
    unfold sure at h
    rw [sum_add_distrib, mul_add]; linarith
  have g := own_ge p0 κ0.le n
  obtain ⟨r1, -⟩ := root p0 κ0.le n
  have a := any p0 κ0.le u0 n
  have s : p ≤ sure p κ u n := by
    have := mul_nonneg κ0.le (sum_nonneg fun j (_ : j ∈ range n) => u0 j)
    unfold sure; linarith
  set Q := own p κ n
  set P := sure p κ u n
  have P0 : 0 < P := p0.trans_le s
  have key : (1 - κ / (2 * p ^ 2)) * (Q - p) ≤ P - p + κ * n / P := by
    set e := κ / p with he
    have e0 : 0 ≤ e := by positivity
    have ee : κ / (2 * p ^ 2) = e / (2 * p) := by rw [he]; field_simp
    have t : (Q - p) * (Q + p - e) / 2 ≤ κ * n := by linarith
    have t' : (Q - p) * (Q + p - e) / 2 / P ≤ κ * n / P := by gcongr
    refine le_trans ?_ (add_le_add le_rfl t')
    rw [ee, ← sub_nonneg]
    have : P - p + (Q - p) * (Q + p - e) / 2 / P - (1 - e / (2 * p)) * (Q - p) = ((P - Q) ^ 2 + (P ^ 2 - p ^ 2) + e / p * (Q - p) * (P - p)) / (2 * P) := by field_simp; ring
    rw [this]
    have h1 : 0 ≤ P ^ 2 - p ^ 2 := by nlinarith
    have h2 : 0 ≤ e / p * (Q - p) * (P - p) := mul_nonneg (mul_nonneg (by positivity) (by linarith)) (by linarith)
    positivity
  have : κ * ((1 - κ / (2 * p ^ 2)) * lost p κ (fun i => (own p κ i)⁻¹) n) ≤ κ * (2 * lost p κ u n) := by
    calc κ * ((1 - κ / (2 * p ^ 2)) * lost p κ (fun i => (own p κ i)⁻¹) n) = 2 * ((1 - κ / (2 * p ^ 2)) * (Q - p)) := by rw [mul_left_comm, mine]; ring
      _ ≤ _ := by linarith
  exact le_of_mul_le_mul_left this κ0

/-- **In any number of ways at once**, each with its own price `h`, start and pace of learning. -/
theorem many {K : Type*} [Fintype K] {h p κ : K → ℝ} (h0 : ∀ k, 0 ≤ h k) (p0 : ∀ k, 0 < p k) (κ0 : ∀ k, 0 < κ k) {e : ℝ} (first : ∀ k, κ k / (p k) ^ 2 ≤ e) {u : K → ℕ → ℝ} (u0 : ∀ k i, 0 ≤ u k i) (n : ℕ) :
    (1 - e / 2) * ∑ k, h k * lost (p k) (κ k) (fun i => (own (p k) (κ k) i)⁻¹) n ≤ 2 * ∑ k, h k * lost (p k) (κ k) (u k) n := by
  rw [mul_sum, mul_sum]
  refine sum_le_sum fun k _ => ?_
  have L0 : 0 ≤ lost (p k) (κ k) (fun i => (own (p k) (κ k) i)⁻¹) n := sum_nonneg fun i _ => by
    have := (p0 k).trans_le (own_ge (p0 k) (κ0 k).le i)
    rw [own_sure]; positivity
  have t := twice (p0 k) (κ0 k) (u0 k) n
  have e1 : κ k / (2 * p k ^ 2) = κ k / p k ^ 2 / 2 := by ring
  rw [e1] at t
  have := mul_le_mul_of_nonneg_right (show 1 - e / 2 ≤ 1 - κ k / p k ^ 2 / 2 by linarith [first k]) L0
  have := mul_le_mul_of_nonneg_left (this.trans t) (h0 k)
  linarith

end SpreadIsDoubt
end Bamdp
#print axioms Bamdp.SpreadIsDoubt.own_sure
#print axioms Bamdp.SpreadIsDoubt.root
#print axioms Bamdp.SpreadIsDoubt.any
#print axioms Bamdp.SpreadIsDoubt.twice
#print axioms Bamdp.SpreadIsDoubt.many
