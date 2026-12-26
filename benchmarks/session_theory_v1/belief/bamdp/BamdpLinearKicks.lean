import BamdpLinearEpisodes
import BamdpByDoneChance
import BamdpOneLine
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.MeasureTheory.Integral.Marginal
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# Linear bodies with kicks, one episode at a time

The linear episodes of `LinearEpisodes`, now with kicks: a course `o` falls by a known chance, finitely many courses, and the paid place `l` is `c l o + Z l o a`. The chance doesn't hang on the list `a`; the kicks are seen. `v` is hidden, all else is known. No draws, no imagined worlds, no blocks. All losses are in the mean over the belief at the start.

**In short.** The agent (`Least`) lives the list that has the least of what it gives away by the mean and `m + 1` times what isn't known after it, in the mean over the courses, `m` the episodes done. What it lives needs only be near that least, and tell what the very least would (`Told`); whoever has just the least is such an agent (`least_exact`). It isn't told how long it lives.
* In every linear body with any kicks it loses at most a constant times `√N`, and no agent loses less than a constant times `log N`, if the acts sway at all what is paid (`between`; the first with its number, `any_kicks`).
* In bodies whose paid places all go one way in the mean (`Alike`; kicked chains, `chain_alike`) its order is the best there is, and is set by the number of directions the kicks miss: none, `log N`; one, `N^(1/4)`; two or more, `√N` (`orders`). So there is one factor `K` with: for every `N ≥ 1` it loses at most `K` times what ANY agent loses in the same `N` episodes (`near_any`, `one_agent`). `K` doesn't hang on `N`; it hangs on the body, the noise and the belief at the start, and no size is claimed for it.
* The same if agent and rivals may answer the kicks within the episode (`answers`, `kicked_chain`).

**1. The agent, within a root** (`step`, `any_kicks`). If much isn't known, some stray along a bend, on one side or the other, tells enough for its cost. Beside kicks the crossed part is bounded by what the kicks tell and the stray's own square, so it needs no pattern of strays over a block. The agent need not have the very least: it may miss it by a quarter of what isn't known, but then what it lives has to tell as much as `Told` asks, which the very least does by itself. To be near the least doesn't give that (`near_not_told` in the review). Such an agent, measurable, exists for all lengths at once (`there_is`).

**2. By what the best list shows** (`by_shown`). Let `g w ≤ 1` be such that the best list for `w` tells at least `g w` along every direction, in the mean over the courses (`Tells`). Then the agent loses at most a constant times
`s₀ + Σ_{n ≤ N} E [bulk(w)² / (√n + n g(w))]`,
`bulk` a square in `w`. The agent isn't told `g`. Where kicks teach everywhere, `g` is a constant and that is a log; where nothing teaches, a root.
* What is used: from one record to the next the doubt falls by some `δ`; either the doubt is small by `δ`, or what is lived is near the best list and shows about what that shows. The `(m + 1) δ` fold up to what isn't known, and the last term is convex, so its value at the mean is no more than its mean over the worlds.

**3. From below** (`by_probe`, `floor_root`, `floor_log`). For any agent in any linear body: for each world a test, and how much the best list tells along it. A test that the best list doesn't see gives a root; the bends themselves always give a log.

**4. Bodies that go one way** (`Alike`). Place and speed both paid along the way isn't one (`walk_not_alike` in the review). In the world `w` the best list has the place `l` at `ς l • Q w` and a kick with mean nought, `Q` what the acts reach. The best list tells along `Q w`, the kicks along all they don't miss (`shows_is`).
* None missed: all is told for nothing.
* One missed, `e`: it is told but for worlds with `e·Q w` near nought. That strip has a chance like its width, and `N^(-1/4)` is the width that isn't told in `N` episodes: `√N · N^(-1/4)`.
* Two missed: in every world one of them lies across `Q w`, and must be paid for.
* With no kicks at all everything is missed: one key gives `N^(1/4)`, more give the root.

**5. The chain** (`chain`). `S` acts, `B` any that reaches every direction, places `Σ_s R l s • B (u s)` and a kick with mean nought, cost `Σ_s Σ_t T s t (u s · G u t) / 2`. A walk with a scalar speed has this form; costs on the places have it too if they weigh the directions as the acts do (`Bᵀ Q B` a multiple of `G`); that is by hand.

**6. Kicks of any size.** There are finitely many courses, so a kick may be as large as one likes; none is asked to be small. The numbers grow with them (`kickSize`).

**7. Answers to the kicks** (`answered`, `answers`). With known moves a kick is seen, and a rival may answer it by its next acts. That is again a linear episode, on a longer list: a number for each act and each story of kicks seen by then. So the bounds of 1, 2 and 3 hold as they stand, with agent and rivals both free to answer. If the acts do the same in each course, a body that goes one way stays one, with the same `Q`, `a`, `ς`; only the kicks change, by what the best answers do to them, and not at all if costs don't hang on kicks. In any world the best is then a list with one settled rule of answers on top, the same rule for all `w`.

What it does not say.
* Whether the agent is within a factor free of `N` in EVERY linear body with kicks. The reading has the factor for every body of linear moves from nought with kicks of mean nought whose acts reach every direction, with any square costs (`one_moves` in `review/untilwrong/UntilWrongLinearKicks.lean`). Shown here: between a log and a root, and the bound of 2 against the floors of 3. Without kicks, with blocks and with a log, it is `Linear.near_any` of `LinearEpisodes`.
* No numbers for use: `by_shown` has a fourth power of the sizes, and `K` comes from lemmas that only say there is one.
* An agent held to one list per episode against rivals that answer kicks: not treated. Both answer, or neither.
* Nobody answers, within an episode, the pay it reads there.
* `v` alone is hidden: not the moves, nor the chance of the kicks. The chance in the pay is normal and of known size.
* Kicks with infinitely many courses.
* Not how the least is computed.
* `Alike` asks that nothing comes in the mean but by the acts: a start off nought, or kicks with a mean, aren't in it. `any_kicks`, `between`, `by_shown` and the floors of 3 don't ask it.
* No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace LinearKicks

section Part2
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone LinearEpisodes
local notation "sure" => PricedEpisodes.doubt

/-! ### Forms -/

section Forms
variable {k ι : Type*} [Fintype k] [DecidableEq k] [Fintype ι] {G : ι → k → ℝ} {A P D T : Matrix k k ℝ}

open scoped MatrixOrder in
/-- A second moment is one of `|α|` strays. -/
lemma as_strays {α : Type*} [Fintype α] [DecidableEq α] {T : Matrix α α ℝ} (hT : T.PosSemidef) : ∃ e : α → α → ℝ, T = ∑ i, vecMulVec (e i) (e i) := by
  obtain ⟨C, hC⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 hT.nonneg
  refine ⟨C, ?_⟩
  rw [hC, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
  ext i j; simp only [Matrix.sum_apply, vecMulVec_apply, Matrix.mul_apply, transpose_apply]

/-- Cauchy, by what is known. -/
lemma cross_le (hP : P.PosDef) (e y : k → ℝ) : (e ⬝ᵥ y) ^ 2 ≤ (e ⬝ᵥ P⁻¹ *ᵥ e) * (y ⬝ᵥ P *ᵥ y) := by
  by_cases h0 : y = 0
  · simp [h0]
  have p := hP.dotProduct_mulVec_pos h0; rw [star_trivial] at p
  have h := inv_form_ge hP e ((e ⬝ᵥ y / (y ⬝ᵥ P *ᵥ y)) • y)
  simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul] at h
  have e1 : 2 * (e ⬝ᵥ y / (y ⬝ᵥ P *ᵥ y) * (e ⬝ᵥ y)) - e ⬝ᵥ y / (y ⬝ᵥ P *ᵥ y) * (e ⬝ᵥ y / (y ⬝ᵥ P *ᵥ y) * (y ⬝ᵥ P *ᵥ y)) = (e ⬝ᵥ y) ^ 2 / (y ⬝ᵥ P *ᵥ y) := by field_simp; ring
  rwa [e1, div_le_iff₀ p] at h

/-- The share of a telling `T` in what is known, over all directions. -/
noncomputable def share (P T : Matrix k k ℝ) : ℝ := (P⁻¹ * T).trace

lemma share_sum {I : Type*} (s : Finset I) (T : I → Matrix k k ℝ) : share P (∑ i ∈ s, T i) = ∑ i ∈ s, share P (T i) := by simp only [share, Matrix.mul_sum, trace_sum]
lemma share_one (e : k → ℝ) : share P (vecMulVec e e) = e ⬝ᵥ P⁻¹ *ᵥ e := by rw [share, trace_mul_comm, trace_form]

lemma share_nn (hP : P.PosDef) (hT : T.PosSemidef) : 0 ≤ share P T := by
  obtain ⟨e, rfl⟩ := as_strays hT
  rw [share_sum]; exact sum_nonneg fun i _ => by rw [share_one]; exact form_nonneg hP.inv _

lemma share_ge (hP : P.PosDef) (hT : T.PosSemidef) : Under T (share P T • P) := fun y => by
  obtain ⟨e, rfl⟩ := as_strays hT
  rw [share_sum, smul_mulVec, dotProduct_smul, smul_eq_mul, Finset.sum_mul, sum_mulVec, dotProduct_sum]
  exact sum_le_sum fun i _ => by rw [share_one, form_vec]; exact cross_le hP _ _

end Forms

section Told
variable {k ι α O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [Fintype α] [DecidableEq α] [Fintype O] {L : ℕ} {Y : ℝ} {E : Linear k α O}

lemma told_form (u : α → ℝ) (o : O) (y : k → ℝ) : y ⬝ᵥ (E.body L).told Y L u o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, ((E.body L).key l u o ⬝ᵥ y) ^ 2 := form_sum _ _ _ _

/-- What strays with the second moment `T` cost by themselves. -/
noncomputable def costs (Q T : Matrix α α ℝ) : ℝ := 1 / 2 * (Q * T).trace
variable {Q : Matrix α α ℝ}
lemma costs_one (d : α → ℝ) : costs Q (vecMulVec d d) = 1 / 2 * (d ⬝ᵥ Q *ᵥ d) := by rw [costs, trace_mul_comm, trace_form]

lemma loss_more (v : k → ℝ) (u d : α → ℝ) : E.peak L v - (E.body L).pay v (u + d) = (E.peak L v - (E.body L).pay v u) + (u - E.best L v) ⬝ᵥ E.H *ᵥ d + costs E.H (vecMulVec d d) := by
  rw [E.loses_square, E.loses_square, costs_one]
  have e : u + d - E.best L v = (u - E.best L v) + d := by abel
  rw [e]
  simp only [mulVec_add, add_dotProduct, dotProduct_add, form_swap E.pos.1 d (u - E.best L v)]; ring
end Told
end Part2

section Part4
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone LinearEpisodes
open ByDoneChance (then_known left_open count_done left_less left_nn)
local notation "sure" => PricedEpisodes.doubt

/-! ### What the best by the price can't be better by, to second order -/

section Second
variable {k : Type*} [Fintype k] [DecidableEq k] {P N X G D C P₀ : Matrix k k ℝ}

lemma expand (hP : P.PosDef) (hN : N.PosDef) (h : N = P + X) (g : k → ℝ) :
    g ⬝ᵥ N⁻¹ *ᵥ g = g ⬝ᵥ P⁻¹ *ᵥ g - (P⁻¹ *ᵥ g) ⬝ᵥ X *ᵥ (P⁻¹ *ᵥ g) + (X *ᵥ (P⁻¹ *ᵥ g)) ⬝ᵥ N⁻¹ *ᵥ (X *ᵥ (P⁻¹ *ᵥ g)) := by
  set x := P⁻¹ *ᵥ g with hx
  set v := N⁻¹ *ᵥ (X *ᵥ x) with hv
  have h1 : N⁻¹ *ᵥ g = x - v := by
    have h2 : N *ᵥ (x - v) = g := by
      rw [mulVec_sub, hv, (undo hN _).1, h, add_mulVec, hx, (undo hP _).1]; abel
    rw [← h2, (undo hN _).2]
  have h3 : g ⬝ᵥ v = (x - v) ⬝ᵥ X *ᵥ x := by rw [hv, form_swap hN.inv.1, h1, dotProduct_comm]
  rw [h1, dotProduct_sub, h3, sub_dotProduct, dotProduct_comm v]; ring

/-- **What a stray crosses, in one course**: `G` what the way tells, `r` its size and `Λ` that of the stray, beside what was known; `x` stands for what is still asked after. Of the stray's own telling a share `1 / 3 (1 + r)` is left, but for what the way tells anyhow. -/
lemma crossed_le (n : ℕ) (z e : ℕ → k → ℝ) {c r Λ : ℝ} (hc : 0 ≤ c) (hr : 0 ≤ r) (hΛ : 0 ≤ Λ) (hP₀ : P₀.PosDef) (hP : P.PosDef)
    (hG : ∀ y, y ⬝ᵥ P *ᵥ y = y ⬝ᵥ P₀ *ᵥ y + c * ∑ l ∈ range n, (z l ⬝ᵥ y) ^ 2) (r1 : ∀ y, c * ∑ l ∈ range n, (z l ⬝ᵥ y) ^ 2 ≤ r * (y ⬝ᵥ P₀ *ᵥ y)) (l1 : ∀ y, c * ∑ l ∈ range n, (e l ⬝ᵥ y) ^ 2 ≤ Λ * (y ⬝ᵥ P₀ *ᵥ y))
    (x q : k → ℝ) (hq : ∀ y, q ⬝ᵥ y = c * ∑ l ∈ range n, ((z l ⬝ᵥ y) * (e l ⬝ᵥ x) + (e l ⬝ᵥ y) * (z l ⬝ᵥ x))) :
    c * ∑ l ∈ range n, (e l ⬝ᵥ x) ^ 2 ≤ 3 * (1 + r) * (c * ∑ l ∈ range n, (e l ⬝ᵥ x) ^ 2 - q ⬝ᵥ P⁻¹ *ᵥ q + 2 * Λ * (c * ∑ l ∈ range n, (z l ⬝ᵥ x) ^ 2)) := by
  set y := P⁻¹ *ᵥ q with hy
  have h1 := inv_form_eq hP q
  rw [← hy, hG, hq] at h1
  set Q := y ⬝ᵥ P₀ *ᵥ y with hQ
  have Q0 : 0 ≤ Q := form_nonneg hP₀ y
  set A := c * ∑ l ∈ range n, (e l ⬝ᵥ y) * (z l ⬝ᵥ x) with hA
  set V := c * ∑ l ∈ range n, (z l ⬝ᵥ x) ^ 2 with hV
  set S := c * ∑ l ∈ range n, (e l ⬝ᵥ y) ^ 2 with hS
  have V0 : 0 ≤ V := mul_nonneg hc (sum_nonneg fun _ _ => sq_nonneg _)
  have a1 : 2 * A ≤ 2 * Λ * V + Q / 2 := by
    have c1 : A ^ 2 ≤ S * V := by
      have := sum_mul_sq_le_sq_mul_sq (range n) (fun l => e l ⬝ᵥ y) (fun l => z l ⬝ᵥ x)
      have h2 := mul_le_mul_of_nonneg_left this (sq_nonneg c)
      rw [hA, hS, hV]; refine le_trans (le_of_eq (by ring)) (h2.trans (le_of_eq (by ring)))
    have c2 := mul_le_mul_of_nonneg_right (l1 y) V0
    have c3 : (2 * A) ^ 2 ≤ (2 * Λ * V + Q / 2) ^ 2 := by nlinarith [sq_nonneg (2 * Λ * V - Q / 2)]
    exact (abs_le_of_sq_le_sq' c3 (by positivity)).2
  have r2 := r1 y
  set ρ := (1 + r)⁻¹ with hρ
  have ρ0 : 0 < ρ := by positivity
  have ρ1 : ρ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
  have e1 : (1 + r) * ρ = 1 := mul_inv_cancel₀ (by positivity)
  set F := c * ∑ l ∈ range n, (z l ⬝ᵥ y) ^ 2 with hF
  set T := c * ∑ l ∈ range n, (e l ⬝ᵥ x) ^ 2 with hT
  have r3 : ρ * F ≤ Q := by
    have := mul_le_mul_of_nonneg_left (show F ≤ (1 + r) * Q by linarith) ρ0.le
    refine this.trans (le_of_eq ?_); rw [← mul_assoc, mul_comm ρ, e1, one_mul]
  have a2 : 2 * (c * ∑ l ∈ range n, (z l ⬝ᵥ y) * (e l ⬝ᵥ x)) ≤ (1 + ρ / 2) * F + (1 - ρ / 3) * T := by
    have h2 : ∑ l ∈ range n, 2 * ((z l ⬝ᵥ y) * (e l ⬝ᵥ x)) ≤ ∑ l ∈ range n, ((1 + ρ / 2) * (z l ⬝ᵥ y) ^ 2 + (1 - ρ / 3) * (e l ⬝ᵥ x) ^ 2) := sum_le_sum fun l _ => by
      set w := z l ⬝ᵥ y
      set d := e l ⬝ᵥ x
      have k1 : 0 ≤ ((1 + ρ / 2) * w - d) ^ 2 + (ρ / 6 * (1 - ρ)) * d ^ 2 := by have : 0 ≤ 1 - ρ := by linarith
                                                                                positivity
      have k2 : (1 + ρ / 2) * ((1 + ρ / 2) * w ^ 2 + (1 - ρ / 3) * d ^ 2 - 2 * (w * d)) = ((1 + ρ / 2) * w - d) ^ 2 + (ρ / 6 * (1 - ρ)) * d ^ 2 := by ring
      have k3 : 0 ≤ (1 + ρ / 2) * w ^ 2 + (1 - ρ / 3) * d ^ 2 - 2 * (w * d) := by
        rw [← k2] at k1; exact nonneg_of_mul_nonneg_right k1 (by positivity)
      linarith
    have h3 := mul_le_mul_of_nonneg_left h2 hc
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at h3
    rw [hF, hT]; linarith
  have e2 : c * ∑ l ∈ range n, ((z l ⬝ᵥ y) * (e l ⬝ᵥ x) + (e l ⬝ᵥ y) * (z l ⬝ᵥ x)) = c * ∑ l ∈ range n, (z l ⬝ᵥ y) * (e l ⬝ᵥ x) + A := by rw [sum_add_distrib, mul_add]
  have h6 := hq y
  rw [e2] at h1 h6
  have h4 : ρ / 3 * T ≤ T - q ⬝ᵥ y + 2 * Λ * V := by linarith
  have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 3 * (1 + r))
  refine le_trans (le_of_eq ?_) h5
  rw [show 3 * (1 + r) * (ρ / 3 * T) = ((1 + r) * ρ) * T by ring, e1, one_mul]

/-- The same beside what was known BEFORE the way: `x₀` stands for what was asked after then. -/
lemma before_after (n : ℕ) (z e : ℕ → k → ℝ) {c r Λ : ℝ} (hc : 0 ≤ c) (hr : 0 ≤ r) (hΛ : 0 ≤ Λ) (hP₀ : P₀.PosDef) (hP : P.PosDef) (hGp : G.PosSemidef) (e0 : P = P₀ + G)
    (hG : ∀ y, y ⬝ᵥ G *ᵥ y = c * ∑ l ∈ range n, (z l ⬝ᵥ y) ^ 2) (r1 : ∀ y, c * ∑ l ∈ range n, (z l ⬝ᵥ y) ^ 2 ≤ r * (y ⬝ᵥ P₀ *ᵥ y)) (hDp : D.PosSemidef) (hD : ∀ y, y ⬝ᵥ D *ᵥ y = c * ∑ l ∈ range n, (e l ⬝ᵥ y) ^ 2) (l1 : ∀ y, c * ∑ l ∈ range n, (e l ⬝ᵥ y) ^ 2 ≤ Λ * (y ⬝ᵥ P₀ *ᵥ y))
    (hC : ∀ x y, (C *ᵥ x) ⬝ᵥ y = c * ∑ l ∈ range n, ((z l ⬝ᵥ y) * (e l ⬝ᵥ x) + (e l ⬝ᵥ y) * (z l ⬝ᵥ x))) (g : k → ℝ) :
    (P₀⁻¹ *ᵥ g) ⬝ᵥ D *ᵥ (P₀⁻¹ *ᵥ g) ≤ 6 * (1 + r) * ((P⁻¹ *ᵥ g) ⬝ᵥ D *ᵥ (P⁻¹ *ᵥ g) - (C *ᵥ (P⁻¹ *ᵥ g)) ⬝ᵥ P⁻¹ *ᵥ (C *ᵥ (P⁻¹ *ᵥ g))) + 14 * (1 + r) * Λ * (g ⬝ᵥ P₀⁻¹ *ᵥ g - g ⬝ᵥ P⁻¹ *ᵥ g) := by
  set x := P⁻¹ *ᵥ g with hx
  set v := P₀⁻¹ *ᵥ (G *ᵥ x) with hv
  have h0 : P₀⁻¹ *ᵥ g = x + v := by
    have h2 : P₀ *ᵥ (x + v) = g := by rw [mulVec_add, hv, (undo hP₀ _).1, ← add_mulVec, ← e0, hx, (undo hP _).1]
    rw [← h2, (undo hP₀ _).2]
  have h1 : g ⬝ᵥ P₀⁻¹ *ᵥ g = g ⬝ᵥ x + (x ⬝ᵥ G *ᵥ x + (G *ᵥ x) ⬝ᵥ v) := by
    have : g ⬝ᵥ v = (x + v) ⬝ᵥ G *ᵥ x := by rw [hv, form_swap hP₀.inv.1, h0, dotProduct_comm]
    rw [h0, dotProduct_add, this, add_dotProduct, dotProduct_comm v]
  have v0 : 0 ≤ (G *ᵥ x) ⬝ᵥ v := form_nonneg hP₀.inv _
  have g0 := psd_form hGp x
  have vv : v ⬝ᵥ P₀ *ᵥ v = (G *ᵥ x) ⬝ᵥ v := by rw [hv, (undo hP₀ _).1, dotProduct_comm]
  have h2 : v ⬝ᵥ D *ᵥ v ≤ Λ * ((G *ᵥ x) ⬝ᵥ v) := by rw [hD, ← vv]; exact l1 v
  have h3 : (x + v) ⬝ᵥ D *ᵥ (x + v) ≤ 2 * (x ⬝ᵥ D *ᵥ x) + 2 * (v ⬝ᵥ D *ᵥ v) := by
    have := psd_form hDp (x - v)
    simp only [mulVec_sub, mulVec_add, dotProduct_sub, dotProduct_add, sub_dotProduct, add_dotProduct] at this ⊢
    linarith
  have h4 := crossed_le n z e hc hr hΛ hP₀ hP (fun y => by rw [e0, add_mulVec, dotProduct_add, hG]) r1 l1 x (C *ᵥ x) (hC x)
  rw [← hD, ← hG] at h4
  rw [h1, h0, add_sub_cancel_left]
  have h5 : 0 ≤ Λ * ((G *ᵥ x) ⬝ᵥ v) := mul_nonneg hΛ v0
  have h6 : 0 ≤ Λ * (x ⬝ᵥ G *ᵥ x) := mul_nonneg hΛ g0
  have h7 := mul_nonneg hr h5
  have h8 := mul_nonneg hr h6
  nlinarith
end Second

/-! ### One episode, best by the price -/

section One
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L : ℕ} {Y : ℝ} (E : Linear k α O) {M : Mind k H Y}

/-- What a stray `d` tells by itself, in the course `o`. -/
noncomputable def lone (Y : ℝ) (L : ℕ) (d : α → ℝ) (o : O) : Matrix k k ℝ := ∑ l ∈ range L, (Y ^ 2)⁻¹ • vecMulVec (E.Z l o *ᵥ d) (E.Z l o *ᵥ d)

variable {E}
lemma lone_psd (d o) : (lone E Y L d o).PosSemidef := sum_psd _ _ (by positivity)
lemma lone_form (d : α → ℝ) (o) (y : k → ℝ) : y ⬝ᵥ lone E Y L d o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, ((E.Z l o *ᵥ d) ⬝ᵥ y) ^ 2 := form_sum _ _ _ _

lemma crossed_form (u d : α → ℝ) (o) (x y : k → ℝ) : (E.crossed Y L u d o *ᵥ x) ⬝ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, (((E.body L).key l u o ⬝ᵥ y) * ((E.Z l o *ᵥ d) ⬝ᵥ x) + ((E.Z l o *ᵥ d) ⬝ᵥ y) * ((E.body L).key l u o ⬝ᵥ x)) := by
  simp only [Linear.crossed, sum_mulVec, sum_dotProduct, smul_mulVec, smul_dotProduct, add_mulVec, add_dotProduct, vecMulVec_mulVec, smul_eq_mul, mul_sum, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]

/-- **To second order.** If no list is better by the price (`n` the weight of what isn't known after), no stray `d` tells more, after all it crosses, than it costs. -/
lemma second (u d : α → ℝ) (h : H) {n : ℝ} (v : k → ℝ) (hu : ∀ u', E.peak L v - (E.body L).pay v u + n * left_open (E.body L) M (E.bend L) h u ≤ E.peak L v - (E.body L).pay v u' + n * left_open (E.body L) M (E.bend L) h u') :
    n * ∑ o, E.p o * (1 / 2 * ∑ i, ((((M.C h)⁻¹ + (E.body L).told Y L u o)⁻¹ *ᵥ E.bend L i) ⬝ᵥ lone E Y L d o *ᵥ (((M.C h)⁻¹ + (E.body L).told Y L u o)⁻¹ *ᵥ E.bend L i) -
      (E.crossed Y L u d o *ᵥ (((M.C h)⁻¹ + (E.body L).told Y L u o)⁻¹ *ᵥ E.bend L i)) ⬝ᵥ ((M.C h)⁻¹ + (E.body L).told Y L u o)⁻¹ *ᵥ (E.crossed Y L u d o *ᵥ (((M.C h)⁻¹ + (E.body L).told Y L u o)⁻¹ *ᵥ E.bend L i)))) ≤ 1 / 2 * (d ⬝ᵥ E.H *ᵥ d) := by
  set P : O → Matrix k k ℝ := fun o => (M.C h)⁻¹ + (E.body L).told Y L u o with hP
  set N : ℝ → O → Matrix k k ℝ := fun s o => (M.C h)⁻¹ + (E.body L).told Y L (u + s • d) o with hN
  have pP : ∀ o, (P o).PosDef := fun o => (M.pos h).inv.add_posSemidef (told_psd _ _ _ _)
  have pN : ∀ s o, (N s o).PosDef := fun s o => (M.pos h).inv.add_posSemidef (told_psd _ _ _ _)
  set C := fun o => E.crossed Y L u d o with hC
  set D := fun o => lone E Y L d o with hD
  set x := fun o i => (P o)⁻¹ *ᵥ E.bend L i with hx
  have eN : ∀ s o, N s o = P o + s • (C o + s • D o) := fun s o => by
    simp only [hN, hP, hC, hD]; rw [E.told_stray, smul_add, smul_smul, ← sq, add_assoc, add_assoc]; rfl
  set q : ℝ → O → α → ℝ := fun s o i => ((C o + s • D o) *ᵥ x o i) ⬝ᵥ (N s o)⁻¹ *ᵥ ((C o + s • D o) *ᵥ x o i) with hq
  have e1 : ∀ s o i, E.bend L i ⬝ᵥ (N s o)⁻¹ *ᵥ E.bend L i = E.bend L i ⬝ᵥ (P o)⁻¹ *ᵥ E.bend L i - (s * (x o i ⬝ᵥ C o *ᵥ x o i) + s ^ 2 * (x o i ⬝ᵥ D o *ᵥ x o i)) + s ^ 2 * q s o i := fun s o i => by
    rw [expand (pP o) (pN s o) (eN s o)]
    simp only [hq, hx, smul_mulVec, add_mulVec, mulVec_smul, dotProduct_smul, smul_dotProduct, dotProduct_add, smul_eq_mul]; ring
  have lo : ∀ s, left_open (E.body L) M (E.bend L) h (u + s • d) = ∑ o, E.p o * (1 / 2 * ∑ i, E.bend L i ⬝ᵥ (N s o)⁻¹ *ᵥ E.bend L i) := fun s => rfl
  have lo0 : left_open (E.body L) M (E.bend L) h u = ∑ o, E.p o * (1 / 2 * ∑ i, E.bend L i ⬝ᵥ (P o)⁻¹ *ᵥ E.bend L i) := rfl
  set Φ : ℝ → ℝ := fun s => d ⬝ᵥ E.H *ᵥ d + n * ∑ o, E.p o * (1 / 2 * ∑ i, (q s o i + q (-s) o i - 2 * (x o i ⬝ᵥ D o *ᵥ x o i))) with hΦ
  have pos : ∀ s, s ≠ 0 → 0 ≤ Φ s := fun s hs => by
    have h1 := hu (u + s • d)
    have h2 := hu (u + (-s) • d)
    have c1 : ∀ s : ℝ, costs E.H (vecMulVec (s • d) (s • d)) = s ^ 2 * (1 / 2 * (d ⬝ᵥ E.H *ᵥ d)) := fun s => by
      rw [costs_one]; simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
    rw [loss_more, c1, lo, lo0] at h1 h2
    have h3 : 0 ≤ s ^ 2 * Φ s := by
      have e2 : s ^ 2 * Φ s = s ^ 2 * (d ⬝ᵥ E.H *ᵥ d) + n * (∑ o, E.p o * (1 / 2 * ∑ i, E.bend L i ⬝ᵥ (N s o)⁻¹ *ᵥ E.bend L i) + ∑ o, E.p o * (1 / 2 * ∑ i, E.bend L i ⬝ᵥ (N (-s) o)⁻¹ *ᵥ E.bend L i) - 2 * ∑ o, E.p o * (1 / 2 * ∑ i, E.bend L i ⬝ᵥ (P o)⁻¹ *ᵥ E.bend L i)) := by
        simp only [hΦ, mul_add]
        rw [mul_left_comm (s ^ 2) n]
        congr 2
        simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
        refine Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun i _ => ?_
        rw [e1, e1]; ring
      rw [e2]
      simp only [mulVec_smul, dotProduct_smul, smul_eq_mul] at h1 h2
      nlinarith
    exact nonneg_of_mul_nonneg_right h3 (by positivity)
  have cont : Continuous Φ := by
    have cN : ∀ o, Continuous fun s => N s o := fun o => by
      simp only [eN]
      exact continuous_const.add (continuous_id.smul (continuous_const.add (continuous_id.smul continuous_const)))
    have cq : ∀ o i, Continuous fun s => q s o i := fun o i => by
      have c1 : Continuous fun s : ℝ => (C o + s • D o) *ᵥ x o i := (continuous_const.add (continuous_id.smul continuous_const)).matrix_mulVec continuous_const
      exact c1.dotProduct ((Linear.inv_cont (cN o) fun s => pN s o).matrix_mulVec c1)
    refine continuous_const.add (continuous_const.mul (continuous_finsetSum _ fun o _ => continuous_const.mul (continuous_const.mul (continuous_finsetSum _ fun i _ => ?_))))
    exact ((cq o i).add ((cq o i).comp continuous_neg)).sub continuous_const
  have z : 0 ≤ Φ 0 := by
    have h1 : Filter.Tendsto Φ (nhdsWithin 0 {0}ᶜ) (nhds (Φ 0)) := (cont.tendsto 0).mono_left nhdsWithin_le_nhds
    exact ge_of_tendsto h1 (Filter.eventually_of_mem self_mem_nhdsWithin fun s hs => pos s hs)
  have e3 : Φ 0 = d ⬝ᵥ E.H *ᵥ d - 2 * (n * ∑ o, E.p o * (1 / 2 * ∑ i, (x o i ⬝ᵥ D o *ᵥ x o i - (C o *ᵥ x o i) ⬝ᵥ (P o)⁻¹ *ᵥ (C o *ᵥ x o i)))) := by
    have e4 : ∀ o i, q 0 o i = (C o *ᵥ x o i) ⬝ᵥ (P o)⁻¹ *ᵥ (C o *ᵥ x o i) := fun o i => by
      have : N 0 o = P o := by rw [eN]; simp
      simp only [hq, this, zero_smul, add_zero]
    simp only [hΦ, neg_zero, e4]
    rw [mul_left_comm 2 n, sub_eq_add_neg, ← mul_neg]
    congr 2
    rw [mul_sum, ← sum_neg_distrib]
    refine Finset.sum_congr rfl fun o _ => ?_
    simp only [mul_sum, ← sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e3] at z
  change n * ∑ o, E.p o * (1 / 2 * ∑ i, (x o i ⬝ᵥ D o *ᵥ x o i - (C o *ᵥ x o i) ⬝ᵥ (P o)⁻¹ *ᵥ (C o *ᵥ x o i))) ≤ _
  linarith
end One
end Part4

section Part5
/-! ### What an episode can tell, and what a stray costs -/

open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone LinearEpisodes
open ByDoneChance (then_known left_open count_done left_less left_nn)
local notation "sure" => PricedEpisodes.doubt

section Size
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L : ℕ} {Y : ℝ} (E : Linear k α O) {M : Mind k H Y} {C C₀ P₀ : Matrix k k ℝ}

/-- What the drift and the kicks can tell in an episode, over all courses, against the belief `C`. -/
noncomputable def kickSize (Y : ℝ) (L : ℕ) (C : Matrix k k ℝ) : ℝ := 2 * ((Y ^ 2)⁻¹ * ∑ o, ∑ l ∈ range L, E.c l o ⬝ᵥ C *ᵥ E.c l o)
/-- What acts of cost one can tell, over all courses, against the belief `C`. -/
noncomputable def actSize (Y : ℝ) (L : ℕ) (C : Matrix k k ℝ) : ℝ := 2 * ((Y ^ 2)⁻¹ * ∑ o, ∑ l ∈ range L, ∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ C *ᵥ (E.Z l o *ᵥ E.root i))
/-- What the best list for `v` costs, twice. -/
noncomputable def bestCost (L : ℕ) (v : k → ℝ) : ℝ := E.best L v ⬝ᵥ E.H *ᵥ E.best L v

lemma sq_card {ι : Type*} {s : Finset ι} {f : ι → ℝ} : (∑ i ∈ s, f i) ^ 2 ≤ #s * ∑ i ∈ s, f i ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq s (fun _ => (1 : ℝ)) f
  simpa using h

variable {E}
lemma kick_nn (hC : C.PosSemidef) : 0 ≤ kickSize E Y L C := mul_nonneg zero_le_two (mul_nonneg (by positivity) (sum_nonneg fun _ _ => sum_nonneg fun _ _ => psd_form hC _))
lemma act_nn (hC : C.PosSemidef) : 0 ≤ actSize E Y L C := mul_nonneg zero_le_two (mul_nonneg (by positivity) (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => psd_form hC _))
lemma kick_mono (h : Under C C₀) : kickSize E Y L C ≤ kickSize E Y L C₀ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (sum_le_sum fun _ _ => sum_le_sum fun _ _ => h _) (by positivity)) zero_le_two
lemma act_mono (h : Under C C₀) : actSize E Y L C ≤ actSize E Y L C₀ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (sum_le_sum fun _ _ => sum_le_sum fun _ _ => sum_le_sum fun _ _ => h _) (by positivity)) zero_le_two
lemma best_nn (v) : 0 ≤ bestCost E L v := form_nonneg E.pos _

lemma root_sum : E.H⁻¹ = ∑ i, vecMulVec (E.root i) (E.root i) := by
  rw [E.root_is]; ext i j; simp only [Matrix.sum_apply, vecMulVec_apply, Matrix.mul_apply, transpose_apply]

lemma root_one (i) : E.root i ⬝ᵥ E.H *ᵥ E.root i = 1 := by
  have h1 : E.rootᵀ * (E.root * E.H) = 1 := by rw [← Matrix.mul_assoc, ← E.root_is, nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).1 E.pos.isUnit)]
  have h2 : E.root * E.H * E.rootᵀ = 1 := mul_eq_one_comm.1 h1
  have h3 := congrFun (congrFun h2 i) i
  rw [Matrix.one_apply_eq] at h3
  rw [← h3, Matrix.mul_assoc, Matrix.mul_apply, dotProduct]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Matrix.mul_apply]; rfl

lemma form_acts (hC : C.PosSemidef) (Z : Matrix k α ℝ) (u : α → ℝ) : (Z *ᵥ u) ⬝ᵥ C *ᵥ (Z *ᵥ u) ≤ (∑ i, (Z *ᵥ E.root i) ⬝ᵥ C *ᵥ (Z *ᵥ E.root i)) * (u ⬝ᵥ E.H *ᵥ u) := by
  have hT : (Zᵀ * C * Z).PosSemidef := by have := hC.conjTranspose_mul_mul_same Z; rwa [conjTranspose_eq_transpose_of_trivial] at this
  have h := share_ge E.pos hT u
  have e : share E.H (Zᵀ * C * Z) = ∑ i, (Z *ᵥ E.root i) ⬝ᵥ C *ᵥ (Z *ᵥ E.root i) := by
    rw [share, root_sum, Finset.sum_mul, trace_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [trace_form, Moves.carried]
  rwa [e, smul_mulVec, dotProduct_smul, smul_eq_mul, Moves.carried] at h

lemma seen_le (hC : C.PosDef) (hP : Under C⁻¹ P₀) (z y : k → ℝ) : (z ⬝ᵥ y) ^ 2 ≤ (z ⬝ᵥ C *ᵥ z) * (y ⬝ᵥ P₀ *ᵥ y) := by
  have h := cross_le hC.inv z y
  rw [Matrix.nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit)] at h
  exact h.trans (mul_le_mul_of_nonneg_left (hP y) (form_nonneg hC z))

lemma way_size (hC : C.PosDef) (hP₀ : P₀.PosDef) (hP : Under C⁻¹ P₀) (u : α → ℝ) (o) (y : k → ℝ) :
    (Y ^ 2)⁻¹ * ∑ l ∈ range L, ((E.body L).key l u o ⬝ᵥ y) ^ 2 ≤ (kickSize E Y L C + actSize E Y L C * (u ⬝ᵥ E.H *ᵥ u)) * (y ⬝ᵥ P₀ *ᵥ y) := by
  have q0 := form_nonneg hP₀ y
  have u0 := form_nonneg E.pos u
  have h1 : ∀ l, ((E.body L).key l u o ⬝ᵥ y) ^ 2 ≤ (2 * (E.c l o ⬝ᵥ C *ᵥ E.c l o) + 2 * ((∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ C *ᵥ (E.Z l o *ᵥ E.root i)) * (u ⬝ᵥ E.H *ᵥ u))) * (y ⬝ᵥ P₀ *ᵥ y) := fun l => by
    refine (seen_le hC hP _ y).trans (mul_le_mul_of_nonneg_right ?_ q0)
    have h2 := form_nonneg hC (E.c l o - E.Z l o *ᵥ u)
    have h3 := form_acts (E := E) hC.posSemidef (E.Z l o) u
    have e : (E.body L).key l u o = E.c l o + E.Z l o *ᵥ u := rfl
    rw [e]
    simp only [mulVec_sub, mulVec_add, dotProduct_sub, dotProduct_add, sub_dotProduct, add_dotProduct] at h2 ⊢
    linarith
  have h2 := sum_le_sum fun l (_ : l ∈ range L) => h1 l
  rw [← Finset.sum_mul, sum_add_distrib, ← mul_sum, ← mul_sum, ← Finset.sum_mul] at h2
  have a1 := single_le_sum (f := fun o => ∑ l ∈ range L, E.c l o ⬝ᵥ C *ᵥ E.c l o) (fun _ _ => sum_nonneg fun _ _ => form_nonneg hC _) (mem_univ o)
  have a2 := single_le_sum (f := fun o => ∑ l ∈ range L, ∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ C *ᵥ (E.Z l o *ᵥ E.root i)) (fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => form_nonneg hC _) (mem_univ o)
  have a3 := mul_le_mul_of_nonneg_right a2 u0
  have h3 : _ ≤ _ := h2.trans (mul_le_mul_of_nonneg_right (add_le_add (mul_le_mul_of_nonneg_left a1 zero_le_two) (mul_le_mul_of_nonneg_left a3 zero_le_two)) q0)
  refine (mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ (Y ^ 2)⁻¹)).trans (le_of_eq ?_)
  rw [kickSize, actSize]; ring

lemma stray_size (hC : C.PosDef) (hP₀ : P₀.PosDef) (hP : Under C⁻¹ P₀) (i) (o) (y : k → ℝ) :
    (Y ^ 2)⁻¹ * ∑ l ∈ range L, ((E.Z l o *ᵥ E.root i) ⬝ᵥ y) ^ 2 ≤ actSize E Y L C / 2 * (y ⬝ᵥ P₀ *ᵥ y) := by
  have q0 := form_nonneg hP₀ y
  have h2 := sum_le_sum fun l (_ : l ∈ range L) => (seen_le hC hP (E.Z l o *ᵥ E.root i) y).trans (mul_le_mul_of_nonneg_right (single_le_sum (f := fun i => (E.Z l o *ᵥ E.root i) ⬝ᵥ C *ᵥ (E.Z l o *ᵥ E.root i)) (fun _ _ => form_nonneg hC _) (mem_univ i)) q0)
  rw [← Finset.sum_mul] at h2
  have a2 := single_le_sum (f := fun o => ∑ l ∈ range L, ∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ C *ᵥ (E.Z l o *ᵥ E.root i)) (fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => form_nonneg hC _) (mem_univ o)
  refine (mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_right a2 q0)) (by positivity : 0 ≤ (Y ^ 2)⁻¹)).trans (le_of_eq ?_)
  rw [actSize]; ring

lemma bend_root (i) : E.bend L i = E.slope L *ᵥ E.root i := by
  ext j; simp only [Linear.bend, Matrix.mul_apply, transpose_apply, mulVec, dotProduct]; exact Finset.sum_congr rfl fun a _ => mul_comm _ _

/-- What the pay bends along, unit strays tell of, in the mean over the courses. -/
lemma bend_lone (hY : 0 < Y) (y : k → ℝ) : ∑ i, (E.bend L i ⬝ᵥ y) ^ 2 ≤ L * Y ^ 2 * ∑ i, ∑ o, E.p o * (y ⬝ᵥ lone E Y L (E.root i) o *ᵥ y) := by
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  set a : O → ℝ := fun o => ∑ l ∈ range L, (E.Z l o *ᵥ E.root i) ⬝ᵥ y with ha
  have e1 : E.bend L i ⬝ᵥ y = ∑ o, E.p o * a o := by
    rw [bend_root, Linear.slope]
    simp only [sum_mulVec, smul_mulVec, sum_dotProduct, smul_dotProduct, smul_eq_mul, ha]
  have h1 : (∑ o, E.p o * a o) ^ 2 ≤ ∑ o, E.p o * a o ^ 2 := by
    set m := ∑ o, E.p o * a o with hm
    have h2 : 0 ≤ ∑ o, E.p o * (a o - m) ^ 2 := sum_nonneg fun o _ => mul_nonneg (E.nn o) (sq_nonneg _)
    have h3 : ∑ o, E.p o * (a o - m) ^ 2 = ∑ o, E.p o * a o ^ 2 - 2 * m * ∑ o, E.p o * a o + m ^ 2 * ∑ o, E.p o := by
      rw [mul_sum, mul_sum (s := univ) (f := E.p), ← sum_sub_distrib, ← sum_add_distrib]; exact Finset.sum_congr rfl fun o _ => by ring
    rw [h3, E.one, ← hm] at h2; linarith
  rw [e1]
  refine h1.trans ?_
  rw [mul_sum]
  refine sum_le_sum fun o _ => ?_
  have h2 : a o ^ 2 ≤ L * ∑ l ∈ range L, ((E.Z l o *ᵥ E.root i) ⬝ᵥ y) ^ 2 := by simpa using sq_card (s := range L) (f := fun l => (E.Z l o *ᵥ E.root i) ⬝ᵥ y)
  have h3 := mul_le_mul_of_nonneg_left h2 (E.nn o)
  rw [lone_form]
  refine h3.trans (le_of_eq ?_)
  field_simp

/-- **One step of the best by the price**, `n` the weight of what isn't known after it. What isn't known before is no more than the root of `1 / n`, and what the episode takes off it. -/
theorem step (hY : 0 < Y) (h : H) {n : ℝ} (hn : 0 < n) {u : α → ℝ} (hu : ∀ u', E.peak L (M.mean h) - (E.body L).pay (M.mean h) u + n * left_open (E.body L) M (E.bend L) h u ≤ E.peak L (M.mean h) - (E.body L).pay (M.mean h) u' + n * left_open (E.body L) M (E.bend L) h u') :
    sure (E.bend L) (M.C h)⁻¹ ≤ Fintype.card α * Y * √(L / 8) * ((4 + kickSize E Y L (M.C h) + 2 * actSize E Y L (M.C h) * bestCost E L (M.mean h)) / √n + 11 * actSize E Y L (M.C h) * (√n * (sure (E.bend L) (M.C h)⁻¹ - left_open (E.body L) M (E.bend L) h u))) := by
  set P₀ := (M.C h)⁻¹ with hP₀d
  have hP₀ : P₀.PosDef := (M.pos h).inv
  set s := sure (E.bend L) P₀ with hs
  set δ := s - left_open (E.body L) M (E.bend L) h u with hδ
  have δ0 : 0 ≤ δ := sub_nonneg.2 (left_less h u)
  have s0 : 0 ≤ s := PricedEpisodes.doubt_nonneg hP₀
  set R₀ := kickSize E Y L (M.C h)
  set R₁ := actSize E Y L (M.C h) with hR₁
  have r0 : 0 ≤ R₀ := kick_nn (M.pos h).posSemidef
  have r1 : 0 ≤ R₁ := act_nn (M.pos h).posSemidef
  have un : Under (M.C h)⁻¹ P₀ := fun _ => le_rfl
  set q := u ⬝ᵥ E.H *ᵥ u with hq
  have q0 : 0 ≤ q := form_nonneg E.pos u
  set r := R₀ + R₁ * q with hr
  have rn : 0 ≤ r := by positivity
  set Po : O → Matrix k k ℝ := fun o => P₀ + (E.body L).told Y L u o with hPo
  have pP : ∀ o, (Po o).PosDef := fun o => hP₀.add_posSemidef (told_psd _ _ _ _)
  -- all strays of the size one
  have per : ∀ i, ∑ o, E.p o * (1 / 2 * ∑ j, (P₀⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ (P₀⁻¹ *ᵥ E.bend L j)) ≤ (1 + r) * (3 / n + 7 * R₁ * δ) := fun i => by
    have h1 := second (E := E) (M := M) (L := L) u (E.root i) h (n := n) (M.mean h) hu
    rw [root_one] at h1
    set Q : O → α → ℝ := fun o j => ((Po o)⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ ((Po o)⁻¹ *ᵥ E.bend L j) - (E.crossed Y L u (E.root i) o *ᵥ ((Po o)⁻¹ *ᵥ E.bend L j)) ⬝ᵥ (Po o)⁻¹ *ᵥ (E.crossed Y L u (E.root i) o *ᵥ ((Po o)⁻¹ *ᵥ E.bend L j)) with hQ
    have h1' : n * ∑ o, E.p o * (1 / 2 * ∑ j, Q o j) ≤ 1 / 2 * 1 := h1
    have h2 : ∀ o j, (P₀⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ (P₀⁻¹ *ᵥ E.bend L j) ≤ 6 * (1 + r) * Q o j + 14 * (1 + r) * (R₁ / 2) * (E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j - E.bend L j ⬝ᵥ (Po o)⁻¹ *ᵥ E.bend L j) := fun o j =>
      before_after L (fun l => (E.body L).key l u o) (fun l => E.Z l o *ᵥ E.root i) (by positivity) rn (by positivity) hP₀ (pP o) (told_psd _ _ _ _) rfl (told_form u o) (way_size (M.pos h) hP₀ un u o) (lone_psd _ _) (lone_form _ _) (stray_size (M.pos h) hP₀ un i o) (crossed_form u _ o) _
    have h3 : ∑ o, E.p o * (1 / 2 * ∑ j, (P₀⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ (P₀⁻¹ *ᵥ E.bend L j)) ≤ 6 * (1 + r) * ∑ o, E.p o * (1 / 2 * ∑ j, Q o j) + 14 * (1 + r) * (R₁ / 2) * δ := by
      have e : δ = ∑ o, E.p o * (1 / 2 * ∑ j, (E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j - E.bend L j ⬝ᵥ (Po o)⁻¹ *ᵥ E.bend L j)) := by
        have e1 : s = ∑ o, E.p o * s := by rw [← Finset.sum_mul, E.one, one_mul]
        rw [hδ, e1, left_open, ← sum_sub_distrib]
        refine Finset.sum_congr rfl fun o _ => ?_
        rw [sum_sub_distrib, mul_sub, mul_sub]; rfl
      rw [e, mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (sum_le_sum fun j (_ : j ∈ univ) => h2 o j) (by norm_num : (0 : ℝ) ≤ 1 / 2)) (E.nn o)
      refine this.trans (le_of_eq ?_)
      rw [sum_add_distrib, ← mul_sum, ← mul_sum]; ring
    have h4 : ∑ o, E.p o * (1 / 2 * ∑ j, Q o j) ≤ 1 / 2 / n := by rw [le_div_iff₀ hn]; linarith
    have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 6 * (1 + r))
    refine h3.trans ((add_le_add h5 le_rfl).trans (le_of_eq (by ring)))
  have sq : s ^ 2 ≤ (Fintype.card α * Y * √(L / 8)) ^ 2 * (4 * ((1 + r) * (3 / n + 7 * R₁ * δ))) := by
    have h1 : (∑ j, E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j) ^ 2 ≤ Fintype.card α * ∑ j, (E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j) ^ 2 := by simpa using sq_card (s := (univ : Finset α)) (f := fun j => E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j)
    have h2 : ∀ j, (E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j) ^ 2 ≤ L * Y ^ 2 * ∑ i, ∑ o, E.p o * ((P₀⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ (P₀⁻¹ *ᵥ E.bend L j)) := fun j =>
      (single_le_sum (f := fun i => (E.bend L i ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)).trans (bend_lone hY _)
    have h3 := sum_le_sum fun j (_ : j ∈ univ) => h2 j
    rw [← mul_sum] at h3
    have h4 : ∑ j, ∑ i, ∑ o, E.p o * ((P₀⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ (P₀⁻¹ *ᵥ E.bend L j)) = 2 * ∑ i, ∑ o, E.p o * (1 / 2 * ∑ j, (P₀⁻¹ *ᵥ E.bend L j) ⬝ᵥ lone E Y L (E.root i) o *ᵥ (P₀⁻¹ *ᵥ E.bend L j)) := by
      rw [sum_comm, mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [sum_comm, mul_sum]
      refine Finset.sum_congr rfl fun o _ => ?_
      rw [← mul_sum]; ring
    have h5 := sum_le_sum fun i (_ : i ∈ univ) => per i
    rw [sum_const, card_univ, nsmul_eq_mul] at h5
    have c0 : (0 : ℝ) ≤ Fintype.card α := Nat.cast_nonneg _
    have h6 : ∑ j, (E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j) ^ 2 ≤ L * Y ^ 2 * (2 * (Fintype.card α * ((1 + r) * (3 / n + 7 * R₁ * δ)))) := by
      refine h3.trans (mul_le_mul_of_nonneg_left ?_ (by positivity)); rw [h4]; exact mul_le_mul_of_nonneg_left h5 zero_le_two
    have h7 := mul_le_mul_of_nonneg_left h6 c0
    have e1 : s = 1 / 2 * ∑ j, E.bend L j ⬝ᵥ P₀⁻¹ *ᵥ E.bend L j := rfl
    rw [e1, mul_pow, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
    refine (mul_le_mul_of_nonneg_left (h1.trans h7) (by positivity : (0 : ℝ) ≤ (1 / 2) ^ 2)).trans (le_of_eq (by ring))
  -- how far the list is from the best by the mean
  set b := bestCost E L (M.mean h) with hb
  have b0 : 0 ≤ b := best_nn _
  have q1 : q ≤ 2 * b + 4 * (n * δ) := by
    have h1 := hu (E.best L (M.mean h))
    have h2 := mul_le_mul_of_nonneg_left (left_less (B := E.body L) (M := M) (g := E.bend L) h (E.best L (M.mean h))) hn.le
    have h3 := E.loses_square (L := L) (M.mean h) u
    have h4 : E.peak L (M.mean h) - (E.body L).pay (M.mean h) (E.best L (M.mean h)) = 0 := sub_self _
    have h5 := form_nonneg E.pos ((u - E.best L (M.mean h)) - E.best L (M.mean h))
    have e : u = (u - E.best L (M.mean h)) + E.best L (M.mean h) := by abel
    have h6 : q = ((u - E.best L (M.mean h)) + E.best L (M.mean h)) ⬝ᵥ E.H *ᵥ ((u - E.best L (M.mean h)) + E.best L (M.mean h)) := by rw [← e]
    rw [h6, hb, bestCost]
    generalize u - E.best L (M.mean h) = d at h3 h5 ⊢
    simp only [mulVec_sub, mulVec_add, dotProduct_sub, dotProduct_add, sub_dotProduct, add_dotProduct] at h5 ⊢
    have h7 : n * δ = n * s - n * left_open (E.body L) M (E.bend L) h u := by rw [hδ]; ring
    rw [h7]; linarith
  set A := 1 + R₀ + 2 * R₁ * b + 4 * R₁ * (n * δ) with hA
  set B := 3 + 7 * R₁ * (n * δ) with hB
  have nδ : 0 ≤ n * δ := by positivity
  have A1 : 1 + r ≤ A := by have := mul_le_mul_of_nonneg_left q1 r1; rw [hr, hA]; linarith
  have A0 : 0 ≤ A := by linarith
  have B0 : 0 ≤ B := by positivity
  have rn0 : 0 < √n := Real.sqrt_pos.2 hn
  have rn2 : √n ^ 2 = n := Real.sq_sqrt hn.le
  have h1 : 4 * ((1 + r) * (3 / n + 7 * R₁ * δ)) ≤ ((A + B) / √n) ^ 2 := by
    have e : 3 / n + 7 * R₁ * δ = B / n := by rw [hB]; field_simp
    rw [e, div_pow, rn2, ← mul_div_assoc, ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ hn.le
    nlinarith [sq_nonneg (A - B), mul_le_mul_of_nonneg_right A1 B0]
  set W := (Fintype.card α : ℝ) * Y * √(L / 8) with hW
  have W0 : 0 ≤ W := by positivity
  have h2 : s ^ 2 ≤ (W * ((A + B) / √n)) ^ 2 := by rw [mul_pow]; exact sq.trans (mul_le_mul_of_nonneg_left h1 (sq_nonneg _))
  have h3 := (abs_le_of_sq_le_sq' h2 (by positivity)).2
  refine h3.trans (le_of_eq ?_)
  have e : (A + B) / √n = (4 + R₀ + 2 * R₁ * b) / √n + 11 * R₁ * (√n * δ) := by
    rw [div_add' _ _ _ rn0.ne']; congr 1
    rw [show 11 * R₁ * (√n * δ) * √n = 11 * R₁ * (√n ^ 2 * δ) by ring, rn2, hA, hB]; ring
  rw [e]
end Size
end Part5

section Part6
/-! ### The agent -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
local notation "sure" => PricedEpisodes.doubt

section Life
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y} {C₀ : Matrix k k ℝ} {act : ℕ → H → α → ℝ}

/-- The size that acts, their pay and the noise give the bound. -/
noncomputable def size (α : Type*) [Fintype α] (Y : ℝ) (L : ℕ) : ℝ := Fintype.card α * Y * √(L / 8)

/-- What `step` says of a list `u` lived at `h` after `m` episodes, with a quarter to spare. -/
def Told (E : Linear k α O) (M : Mind k H Y) (L : ℕ) (m : ℕ) (h : H) (u : α → ℝ) : Prop :=
  sure (E.bend L) (M.C h)⁻¹ ≤ size α Y L * ((4 + kickSize E Y L (M.C h) + 2 * actSize E Y L (M.C h) * bestCost E L (M.mean h)) / √(m + 1 : ℝ) + 11 * actSize E Y L (M.C h) * (√(m + 1 : ℝ) * (sure (E.bend L) (M.C h)⁻¹ - left_open (E.body L) M (E.bend L) h u))) + sure (E.bend L) (M.C h)⁻¹ / 4

/-- **The agent**: after `m` episodes it lives a list that has, but for a quarter of what isn't known, the least of what it gives away by the mean and `m + 1` times what isn't known after it, in the mean over the courses. -/
def Least (E : Linear k α O) (M : Mind k H Y) (L : ℕ) (act : ℕ → H → α → ℝ) : Prop :=
  ∀ m h, (∀ u, count_done (E.body L) M (E.peak L) (E.bend L) m h (act m h) ≤ count_done (E.body L) M (E.peak L) (E.bend L) m h u + sure (E.bend L) (M.C h)⁻¹ / 4) ∧ Told E M L m h (act m h)

/-- Whoever has just the least is such an agent. -/
theorem least_exact (hY : 0 < Y) (h1 : ∀ m h u, count_done (E.body L) M (E.peak L) (E.bend L) m h (act m h) ≤ count_done (E.body L) M (E.peak L) (E.bend L) m h u) : Least E M L act := fun m h => by
  have s0 : 0 ≤ sure (E.bend L) (M.C h)⁻¹ := sure_nn h
  refine ⟨fun u => (h1 m h u).trans (by linarith), ?_⟩
  have := step (E := E) (M := M) (L := L) hY h (n := (m + 1 : ℝ)) (by positivity) (u := act m h) (h1 m h)
  rw [Told, size]; linarith

lemma size_nn (hY : 0 < Y) : 0 ≤ size α Y L := by unfold size; positivity

/-- What a record has beside the falls to come. -/
noncomputable def due (E : Linear k α O) (Y : ℝ) (L : ℕ) (C₀ : Matrix k k ℝ) (v : k → ℝ) : ℝ := size α Y L * (4 + kickSize E Y L C₀ + 2 * actSize E Y L C₀ * bestCost E L v)

lemma due_nn (hY : 0 < Y) (hC : C₀.PosSemidef) (v) : 0 ≤ due E Y L C₀ v := by
  have := kick_nn (E := E) (Y := Y) (L := L) hC
  have := act_nn (E := E) (Y := Y) (L := L) hC
  have := best_nn (E := E) (L := L) v
  have := size_nn (α := α) (L := L) hY
  unfold due; positivity

lemma best_cost (E : Linear k α O) (L : ℕ) (v : k → ℝ) : bestCost E L v = ∑ i, (E.bend L i ⬝ᵥ v - (E.root *ᵥ E.q) i) ^ 2 := by
  have e1 : bestCost E L v = ((E.slope L)ᵀ *ᵥ v - E.q) ⬝ᵥ E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ v - E.q) := by
    rw [bestCost, E.best_is, dotProduct_comm]; rfl
  rw [e1, E.root_is, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, mulVec_sub, mulVec_mulVec]
  exact Finset.sum_congr rfl fun i _ => by rw [sq]; rfl

lemma narrow (hY : 0 < Y) {u o} {h h' : H} (g : Goes (E.body L) M u o L h h') (hC : Under (M.C h) C₀) : Under (M.C h') C₀ := fun y => by
  have e := goes_told _ M hY _ _ _ _ _ g
  have h1 : Under (M.C h)⁻¹ (M.C h')⁻¹ := fun y => by
    rw [e, add_mulVec, dotProduct_add]
    have := psd_form (told_psd (Y := Y) (E.body L) L u o) y; linarith
  have h2 := inv_under (M.pos h).inv (M.pos h').inv h1 y
  rw [nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h').isUnit)] at h2
  exact h2.trans (hC y)

/-- A potential, life by life: what is lost of it at an episode in the mean pays for the episode. -/
lemma by_potential (hY : 0 < Y) {f g : ℕ → (k → ℝ) → H → ℝ≥0∞} {σ : ℕ → H → α → ℝ} {Φ : ℕ → H → ℝ} (h0 : ∀ m h, 0 ≤ Φ m h)
    (Ψ : ℕ → Matrix k k ℝ → ℝ) (hΨ : ∀ m h, Φ m h = Ψ m (M.C h)⁻¹) (N)
    (h1 : ∀ n < N, ∀ w h, Under (M.C h) C₀ → f n w h + ENNReal.ofReal (∑ o, (E.body L).p (σ n h) o * Ψ n (then_known (E.body L) M h (σ n h) o)) ≤ g n w h + ENNReal.ofReal (Φ (n + 1) h)) :
    ∀ n ≤ N, ∀ w h, Under (M.C h) C₀ → count (E.body L) M f σ n w h ≤ count (E.body L) M g σ n w h + ENNReal.ofReal (Φ n h) := by
  intro n
  induction n with
  | zero => intro _ w h _; simp [count]
  | succ n ih =>
    intro hN w h hC
    simp only [count]
    set u := σ n h with hu
    have a1 : ∀ o, (E.body L).tell M (count (E.body L) M f σ n) u o L w h ≤ (E.body L).tell M (count (E.body L) M g σ n) u o L w h + ENNReal.ofReal (Ψ n (then_known (E.body L) M h u o)) := fun o => by
      have := tell_goes (E.body L) M u o L (f := count (E.body L) M f σ n) (g := fun w h' => count (E.body L) M g σ n w h' + ENNReal.ofReal (Ψ n (then_known (E.body L) M h u o))) w h fun h' g' => by
        have := ih (by omega) w h' (narrow hY g' hC)
        rwa [hΨ, goes_told (E.body L) M hY _ _ _ _ _ g'] at this
      rwa [(E.body L).tell_add M hY (fun _ => ENNReal.ofReal (Ψ n (then_known (E.body L) M h u o)))] at this
    have nn : ∀ o, 0 ≤ Ψ n (then_known (E.body L) M h u o) := fun o => by
      obtain ⟨h', g'⟩ := goes_some (E.body L) M u o L h
      have := h0 n h'
      rwa [hΨ, goes_told (E.body L) M hY _ _ _ _ _ g'] at this
    have a2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_right (a1 o) (ENNReal.ofReal ((E.body L).p u o))
    simp only [mul_add, sum_add_distrib, ← ENNReal.ofReal_mul ((E.body L).nn u _)] at a2
    rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg ((E.body L).nn u o) (nn o)] at a2
    have a3 := h1 n (by omega) w h hC
    calc _ ≤ _ := add_le_add le_rfl a2
      _ = (f n w h + ENNReal.ofReal (∑ o, (E.body L).p u o * Ψ n (then_known (E.body L) M h u o))) + ∑ o, ENNReal.ofReal ((E.body L).p u o) * (E.body L).tell M (count (E.body L) M g σ n) u o L w h := by ring
      _ ≤ _ := (add_le_add a3 le_rfl).trans (le_of_eq (by ring))

lemma mean_scale (c : ℝ) (h u) : ∑ o, (E.body L).p u o * (c * sure (E.bend L) (then_known (E.body L) M h u o)) = c * left_open (E.body L) M (E.bend L) h u := by
  rw [left_open, mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring

lemma dues_meas (g : ℕ → ℝ) : ∀ m : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (due E Y L C₀ (M.mean p.2) / √(g m)) := by
  intro m
  have : Measurable fun h : H => due E Y L C₀ (M.mean h) := by
    unfold due; simp only [best_cost]
    exact ((((Finset.measurable_sum _ fun i _ => ((meas_dot measurable_const M.mmean).sub_const _).pow_const 2).const_mul _).const_add _).const_mul _)
  exact ((this.div_const _).ennreal_ofReal).comp measurable_snd

lemma sure_meas : Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure (E.bend L) (M.C p.2)⁻¹) := (doubt_meas.comp measurable_snd).ennreal_ofReal

/-- What isn't known, over the life. -/
lemma life_unknown (hY : 0 < Y) (hC₀ : C₀.PosSemidef) (hl : Least E M L act) (w) (h : H) (hC : Under (M.C h) C₀) :
    count (E.body L) M (fun _ _ h => ENNReal.ofReal (3 / 4 * sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h ≤
      count (E.body L) M (fun n _ h => ENNReal.ofReal (due E Y L C₀ (M.mean h) / √((N - n : ℕ) : ℝ))) (run act N) N w h + ENNReal.ofReal (11 * actSize E Y L C₀ * size α Y L * √(N : ℝ) * sure (E.bend L) (M.C h)⁻¹) := by
  have r1 := act_nn (E := E) (Y := Y) (L := L) hC₀
  have r0 := kick_nn (E := E) (Y := Y) (L := L) hC₀
  have z0 := size_nn (α := α) (L := L) hY
  set K := 11 * actSize E Y L C₀ * size α Y L * √(N : ℝ) with hK
  have K0 : 0 ≤ K := by positivity
  refine by_potential hY (Φ := fun _ h => K * sure (E.bend L) (M.C h)⁻¹) (fun _ h => mul_nonneg K0 (sure_nn h)) (fun _ P => K * sure (E.bend L) P) (fun _ _ => rfl) N (fun n hn w h hC => ?_) N le_rfl w h hC
  rw [mean_scale]
  set u := run act N n h with hu
  have s0 : 0 ≤ sure (E.bend L) (M.C h)⁻¹ := sure_nn h
  have l0 := left_nn (B := E.body L) (M := M) (g := E.bend L) h u
  have l1 := left_less (B := E.body L) (M := M) (g := E.bend L) h u
  have d0 := due_nn (E := E) (L := L) hY hC₀ (M.mean h)
  rw [← ENNReal.ofReal_add (by positivity) (mul_nonneg K0 l0), ← ENNReal.ofReal_add (div_nonneg d0 (Real.sqrt_nonneg _)) (mul_nonneg K0 s0)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h1 := (hl (N - 1 - n) h).2
  have e : ((N - 1 - n : ℕ) : ℝ) + 1 = (N - n : ℕ) := by exact_mod_cast (by omega : N - 1 - n + 1 = N - n)
  rw [Told, e, show act (N - 1 - n) h = u from rfl] at h1
  have pn : (0 : ℝ) < (N - n : ℕ) := by exact_mod_cast (by omega : 0 < N - n)
  have rt0 := Real.sqrt_pos.2 pn
  have rt : √((N - n : ℕ) : ℝ) ≤ √(N : ℝ) := Real.sqrt_le_sqrt (by exact_mod_cast Nat.sub_le N n)
  set δ := sure (E.bend L) (M.C h)⁻¹ - left_open (E.body L) M (E.bend L) h u with hδ
  have δ0 : 0 ≤ δ := sub_nonneg.2 l1
  have m0 := kick_mono (E := E) (Y := Y) (L := L) hC
  have m1 := act_mono (E := E) (Y := Y) (L := L) hC
  have b0 := best_nn (E := E) (L := L) (M.mean h)
  have h2 : size α Y L * ((4 + kickSize E Y L (M.C h) + 2 * actSize E Y L (M.C h) * bestCost E L (M.mean h)) / √((N - n : ℕ) : ℝ)) ≤ due E Y L C₀ (M.mean h) / √((N - n : ℕ) : ℝ) := by
    rw [← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ rt0.le
    unfold due
    gcongr
  have h3 : size α Y L * (11 * actSize E Y L (M.C h) * (√((N - n : ℕ) : ℝ) * δ)) ≤ K * δ := by
    have : size α Y L * (11 * actSize E Y L (M.C h) * (√((N - n : ℕ) : ℝ) * δ)) ≤ size α Y L * (11 * actSize E Y L C₀ * (√(N : ℝ) * δ)) := by
      have := act_nn (E := E) (Y := Y) (L := L) (M.pos h).posSemidef
      gcongr
    refine this.trans (le_of_eq (by rw [hK]; ring))
  rw [mul_add] at h1
  have h4 : K * δ = K * sure (E.bend L) (M.C h)⁻¹ - K * left_open (E.body L) M (E.bend L) h u := by rw [hδ]; ring
  linarith

/-- What its asking costs, over the life. -/
lemma life_given (hY : 0 < Y) (hl : Least E M L act) (w) (h : H) :
    count (E.body L) M (fun m _ h => ENNReal.ofReal (E.peak L (M.mean h) - (E.body L).pay (M.mean h) (run act N m h))) (run act N) N w h ≤
      count (E.body L) M (fun _ _ h => ENNReal.ofReal (5 / 4) * ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h := by
  have key := by_potential (E := E) (L := L) (M := M) (C₀ := M.C h) hY (f := fun m _ h => ENNReal.ofReal (E.peak L (M.mean h) - (E.body L).pay (M.mean h) (run act N m h))) (g := fun _ _ h => ENNReal.ofReal (5 / 4) * ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (σ := run act N)
    (Φ := fun n h => (N - n : ℕ) * sure (E.bend L) (M.C h)⁻¹) (fun _ h => mul_nonneg (Nat.cast_nonneg _) (sure_nn h)) (fun n P => (N - n : ℕ) * sure (E.bend L) P) (fun _ _ => rfl) N (fun n hn w h _ => ?_) N le_rfl w h (fun _ => le_rfl)
  · simpa using key
  rw [mean_scale]
  set u := run act N n h with hu
  have s0 : 0 ≤ sure (E.bend L) (M.C h)⁻¹ := sure_nn h
  have l0 := left_nn (B := E.body L) (M := M) (g := E.bend L) h u
  rw [← ENNReal.ofReal_add (sub_nonneg.2 (E.bends.up _ _)) (by positivity), ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h1 := (hl (N - 1 - n) h).1 (E.best L (M.mean h))
  have h2 := left_less (B := E.body L) (M := M) (g := E.bend L) h (E.best L (M.mean h))
  have e : ((N - 1 - n : ℕ) : ℝ) + 1 = (N - n : ℕ) := by exact_mod_cast (by omega : N - 1 - n + 1 = N - n)
  have e2 : ((N - n : ℕ) : ℝ) = (N - (n + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - n = N - (n + 1) + 1)
  have e' : act (N - 1 - n) h = u := rfl
  have e3 : E.peak L (M.mean h) - (E.body L).pay (M.mean h) (E.best L (M.mean h)) = 0 := sub_self _
  rw [e', count_done, count_done, e, e3, zero_add] at h1
  have h3 := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) (N - n))
  rw [e2] at h1 h3 ⊢
  linarith
end Life
end Part6

section Part7
/-! ### Any kicks, any linear body: within a root -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
local notation "sure" => PricedEpisodes.doubt

section Life
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y} {C₀ : Matrix k k ℝ} {act : ℕ → H → α → ℝ}

lemma tell_world (hY : 0 < Y) (φ : (k → ℝ) → ℝ≥0∞) (u o l) : ∀ w (h : H), (E.body L).tell M (fun w _ => φ w) u o l w h = φ w := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih => intro w h; simp only [Body.tell, ih, nrm]; exact nrm_times (by positivity) _ _

lemma count_world (hY : 0 < Y) (φ : ℕ → (k → ℝ) → ℝ≥0∞) (σ : ℕ → H → α → ℝ) (n) : count (E.body L) M (fun m w _ => φ m w) σ n = fun w _ => ∑ m ∈ range n, φ m w := by
  induction n with
  | zero => funext w h; simp [count]
  | succ n ih =>
    funext w h
    simp only [count, ih, tell_world hY (fun w => ∑ m ∈ range n, φ m w), ← sum_mul, chances, one_mul]
    rw [sum_range_succ, add_comm]

lemma due_split (v : k → ℝ) : due E Y L C₀ v = size α Y L * (4 + kickSize E Y L C₀) + 2 * actSize E Y L C₀ * size α Y L * bestCost E L v := by unfold due; ring

lemma sure_is (h : H) : 2 * sure (E.bend L) (M.C h)⁻¹ = ∑ i, E.bend L i ⬝ᵥ M.C h *ᵥ E.bend L i := by
  rw [PricedEpisodes.doubt, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)]; ring

/-- What the best list costs in the mean over the worlds. -/
lemma due_mean (hY : 0 < Y) (hC₀ : C₀.PosSemidef) (h : H) : ∫⁻ w, M.bel h w * ENNReal.ofReal (due E Y L C₀ w) = ENNReal.ofReal (due E Y L C₀ (M.mean h) + 4 * actSize E Y L C₀ * size α Y L * sure (E.bend L) (M.C h)⁻¹) := by
  have r1 := act_nn (E := E) (Y := Y) (L := L) hC₀
  have r0 := kick_nn (E := E) (Y := Y) (L := L) hC₀
  have z0 := size_nn (α := α) (L := L) hY
  set K := 2 * actSize E Y L C₀ * size α Y L with hK
  have K0 : 0 ≤ K := by positivity
  set A := size α Y L * (4 + kickSize E Y L C₀) with hA
  have A0 : 0 ≤ A := by positivity
  have b := M.bel_meas h
  have m1 : ∀ i, Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((E.bend L i ⬝ᵥ w - (E.root *ᵥ E.q) i) ^ 2) := fun i => b.mul (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
  have e : ∀ w, M.bel h w * ENNReal.ofReal (due E Y L C₀ w) = M.bel h w * ENNReal.ofReal A + ENNReal.ofReal K * ∑ i, M.bel h w * ENNReal.ofReal ((E.bend L i ⬝ᵥ w - (E.root *ᵥ E.q) i) ^ 2) := fun w => by
    rw [due_split, ENNReal.ofReal_add A0 (mul_nonneg K0 (best_nn _)), ENNReal.ofReal_mul K0, best_cost, ENNReal.ofReal_sum_of_nonneg fun _ _ => sq_nonneg _, ← mul_sum]; ring
  simp only [e]
  rw [lintegral_add_left (b.mul_const _), lintegral_mul_const _ b, M.bel_one, one_mul, lintegral_const_mul _ (Finset.measurable_sum _ fun i _ => m1 i), lintegral_finsetSum _ fun i _ => m1 i]
  simp only [M.square hY h]
  have sn : ∀ i ∈ univ, 0 ≤ (E.bend L i ⬝ᵥ M.mean h - (E.root *ᵥ E.q) i) ^ 2 + E.bend L i ⬝ᵥ M.C h *ᵥ E.bend L i := fun i _ => add_nonneg (sq_nonneg _) (form_nonneg (M.pos h) _)
  rw [← ENNReal.ofReal_sum_of_nonneg sn, ← ENNReal.ofReal_mul K0, ← ENNReal.ofReal_add A0 (mul_nonneg K0 (sum_nonneg sn)), sum_add_distrib, ← best_cost, ← sure_is, due_split]
  congr 1; rw [hK]; ring

lemma roots_up (N : ℕ) : ∑ n ∈ range N, 1 / √((N - n : ℕ) : ℝ) ≤ 2 * √(N : ℝ) := by
  have h1 : ∀ N : ℕ, ∑ n ∈ range N, 1 / √((n + 1 : ℕ) : ℝ) ≤ 2 * √(N : ℝ) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have p1 : (0 : ℝ) < √((N + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
      have p0 := Real.sqrt_nonneg (N : ℝ)
      have q1 : √((N + 1 : ℕ) : ℝ) ^ 2 = N + 1 := by rw [Real.sq_sqrt (by positivity)]; push_cast; ring
      have q0 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt (by positivity)
      have h2 : 1 / √((N + 1 : ℕ) : ℝ) ≤ 2 * √((N + 1 : ℕ) : ℝ) - 2 * √(N : ℝ) := by
        rw [div_le_iff₀ p1]; nlinarith [sq_nonneg (√((N + 1 : ℕ) : ℝ) - √(N : ℝ))]
      linarith
  refine le_trans (le_of_eq ?_) (h1 N)
  rw [← sum_range_reflect]
  refine Finset.sum_congr rfl fun n hn => ?_
  have := mem_range.1 hn
  rw [show N - (N - 1 - n) = n + 1 by omega]

/-- The number in the bound, from the start alone. -/
noncomputable def body (E : Linear k α O) (M : Mind k H Y) (L : ℕ) (h : H) : ℝ :=
  8 + 2 * kickSize E Y L (M.C h) + actSize E Y L (M.C h) * (4 * bestCost E L (M.mean h) + 19 * sure (E.bend L) (M.C h)⁻¹)

/-- **One episode at a time, any linear body, any kicks**: it loses at most `3 · size · body · √N`, whatever `N`, which it isn't told. -/
theorem any_kicks (hY : 0 < Y) (ha : ∀ n, Measurable (act n)) (hl : Least E M L act) (N : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (3 * (size α Y L * body E M L h) * √(N : ℝ)) := by
  have hC₀ := (M.pos h).posSemidef
  have r1 := act_nn (E := E) (Y := Y) (L := L) hC₀
  have r0 := kick_nn (E := E) (Y := Y) (L := L) hC₀
  have z0 := size_nn (α := α) (L := L) hY
  have s0 : 0 ≤ sure (E.bend L) (M.C h)⁻¹ := sure_nn h
  have b0 := best_nn (E := E) (L := L) (M.mean h)
  have hσ : ∀ n, Measurable (run act N n) := fun n => ha _
  have b := M.bel_meas h
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  set U := unknown (E.body L) M (E.bend L) (run act N) N h with hU
  set s := sure (E.bend L) (M.C h)⁻¹ with hs
  have m3 : Measurable fun w => M.bel h w * count (E.body L) M (fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h := b.mul ((count_meas (E.body L) M (f := fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (fun _ => sure_meas) hσ N).comp mh)
  -- what isn't known
  have u1 : ENNReal.ofReal (3 / 4) * U ≤ ENNReal.ofReal ((due E Y L (M.C h) (M.mean h) + 4 * actSize E Y L (M.C h) * size α Y L * s) * (2 * √(N : ℝ))) + ENNReal.ofReal (11 * actSize E Y L (M.C h) * size α Y L * √(N : ℝ) * s) := by
    have md := dues_meas (E := E) (M := M) (L := L) (C₀ := M.C h) fun n => ((N - n : ℕ) : ℝ)
    have m2 : Measurable fun w => M.bel h w * count (E.body L) M (fun n _ h' => ENNReal.ofReal (due E Y L (M.C h) (M.mean h') / √((N - n : ℕ) : ℝ))) (run act N) N w h := b.mul <| (count_meas (E.body L) M (f := fun n _ h' => ENNReal.ofReal (due E Y L (M.C h) (M.mean h') / √((N - n : ℕ) : ℝ))) md hσ N).comp mh
    have h1 := lintegral_mono (μ := volume) fun w => mul_le_mul_right (life_unknown (N := N) hY hC₀ hl w h fun _ => le_rfl) (M.bel h w)
    simp only [mul_add] at h1
    rw [lintegral_add_left m2, lintegral_mul_const _ b, M.bel_one, one_mul] at h1
    have e1 : ∫⁻ w, M.bel h w * count (E.body L) M (fun _ _ h => ENNReal.ofReal (3 / 4 * sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h = ENNReal.ofReal (3 / 4) * U := by
      simp only [ENNReal.ofReal_mul (show (0 : ℝ) ≤ 3 / 4 by norm_num)]
      rw [count_mul (E.body L) M (f := fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (fun _ => sure_meas) hσ, hU, unknown, ← lintegral_const_mul _ m3]
      exact lintegral_congr fun w => mul_left_comm _ _ _
    rw [e1] at h1
    refine h1.trans (add_le_add ?_ le_rfl)
    have mw : Measurable fun w : k → ℝ => ENNReal.ofReal (due E Y L (M.C h) w) := by
      unfold due; simp only [best_cost]
      exact ((((Finset.measurable_sum _ fun i _ => ((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).const_mul _).const_add _).const_mul _).ennreal_ofReal
    have mbw : ∀ h', Measurable fun w => M.bel h' w * ENNReal.ofReal (due E Y L (M.C h) w) := fun h => (M.bel_meas _).mul mw
    have h2 := count_le (E.body L) M hY (f := fun n _ h' => ENNReal.ofReal (due E Y L (M.C h) (M.mean h') / √((N - n : ℕ) : ℝ))) md (g := fun n w _ => ENNReal.ofReal (1 / √((N - n : ℕ) : ℝ)) * ENNReal.ofReal (due E Y L (M.C h) w)) (fun n => (mw.const_mul _).comp measurable_fst) hσ (fun n h' => ?_) N h
    · refine h2.trans ?_
      rw [count_world (E := E) (L := L) (M := M) hY (fun n w => ENNReal.ofReal (1 / √((N - n : ℕ) : ℝ)) * ENNReal.ofReal (due E Y L (M.C h) w))]
      have e2 : ∀ w, M.bel h w * ∑ n ∈ range N, ENNReal.ofReal (1 / √((N - n : ℕ) : ℝ)) * ENNReal.ofReal (due E Y L (M.C h) w) = ENNReal.ofReal (∑ n ∈ range N, 1 / √((N - n : ℕ) : ℝ)) * (M.bel h w * ENNReal.ofReal (due E Y L (M.C h) w)) := fun w => by
        rw [← sum_mul, ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]; ring
      simp only [e2]
      rw [lintegral_const_mul _ (mbw h), due_mean hY hC₀, ← ENNReal.ofReal_mul (sum_nonneg fun _ _ => by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have d0 := due_nn (E := E) (L := L) hY hC₀ (M.mean h)
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left (roots_up N) (by positivity)
    · have d0 := due_nn (E := E) (L := L) hY hC₀ (M.mean h')
      have e3 : ∀ w, M.bel h' w * (ENNReal.ofReal (1 / √((N - n : ℕ) : ℝ)) * ENNReal.ofReal (due E Y L (M.C h) w)) = ENNReal.ofReal (1 / √((N - n : ℕ) : ℝ)) * (M.bel h' w * ENNReal.ofReal (due E Y L (M.C h) w)) := fun w => mul_left_comm _ _ _
      simp only [e3]
      rw [lintegral_const_mul _ (mbw h'), due_mean hY hC₀, lintegral_mul_const _ (M.bel_meas h'), M.bel_one, one_mul, ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have s1 : 0 ≤ sure (E.bend L) (M.C h')⁻¹ := sure_nn h'
      rw [div_eq_mul_one_div, mul_comm]
      exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (by positivity)) (by positivity)
  -- what is given
  have g1 : given (E.body L) M (E.peak L) (run act N) N h ≤ ENNReal.ofReal (5 / 4) * U := by
    have h1 := lintegral_mono (μ := volume) fun w => mul_le_mul_right (life_given (N := N) hY hl w h) (M.bel h w)
    refine h1.trans (le_of_eq ?_)
    rw [count_mul (E.body L) M (f := fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (fun _ => sure_meas) hσ, hU, unknown, ← lintegral_const_mul _ m3]
    exact lintegral_congr fun w => mul_left_comm _ _ _
  have v1 := lose_split (M := M) (N := N) (E.bends (L := L)) hY hσ h
  have v2 : ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal 3 * (ENNReal.ofReal (3 / 4) * U) := by
    refine v1.trans ((add_le_add g1 le_rfl).trans (le_of_eq ?_))
    rw [← add_mul, ← mul_assoc, ← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_mul (by norm_num)]; norm_num
  have d0 := due_nn (E := E) (L := L) hY hC₀ (M.mean h)
  refine v2.trans ((mul_le_mul_right u1 _).trans (le_of_eq ?_))
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by norm_num)]
  congr 1
  unfold due body; ring
end Life

/-! ### There is such an agent -/
section There
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y}

lemma left_cont (h : H) : Continuous fun u => left_open (E.body L) M (E.bend L) h u := by
  unfold left_open
  refine continuous_finsetSum _ fun o _ => continuous_const.mul ?_
  have c1 : Continuous fun u => then_known (E.body L) M h u o := by
    show Continuous fun u => (M.C h)⁻¹ + ∑ l ∈ range L, (Y ^ 2)⁻¹ • vecMulVec ((E.body L).key l u o) ((E.body L).key l u o)
    refine Continuous.add continuous_const (continuous_finsetSum (range L) (f := fun l u => (Y ^ 2)⁻¹ • vecMulVec ((E.body L).key l u o) ((E.body L).key l u o)) fun l _ => ?_)
    have ck : Continuous fun u : α → ℝ => (E.body L).key l u o := continuous_const.add (continuous_const.matrix_mulVec continuous_id)
    refine continuous_matrix fun p q => ?_
    simp only [Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
    exact continuous_const.mul (((continuous_apply p).comp ck).mul ((continuous_apply q).comp ck))
  have c2 : Continuous fun u => (then_known (E.body L) M h u o)⁻¹ := Linear.inv_cont c1 fun u => known_pos h u o
  exact continuous_const.mul (continuous_finsetSum _ fun i _ => continuous_const.dotProduct (c2.matrix_mulVec continuous_const))

lemma count_cont (m : ℕ) (h : H) : Continuous fun u => count_done (E.body L) M (E.peak L) (E.bend L) m h u := by
  have c0 : Continuous fun u => (E.body L).pay (M.mean h) u := by
    simp only [Linear.pay_is]
    exact (continuous_const.add (continuous_const.dotProduct continuous_id)).sub (continuous_const.mul (continuous_id.dotProduct (continuous_const.matrix_mulVec continuous_id)))
  exact (continuous_const.sub c0).add (continuous_const.mul (left_cont h))

/-- The price has a least. -/
lemma has_least (m : ℕ) (h : H) : ∃ u, ∀ u', count_done (E.body L) M (E.peak L) (E.bend L) m h u ≤ count_done (E.body L) M (E.peak L) (E.bend L) m h u' := by
  set b := E.best L (M.mean h) with hb
  set J := fun u => count_done (E.body L) M (E.peak L) (E.bend L) m h u with hJ
  obtain ⟨c, c0, hc⟩ : ∃ c : ℝ, 0 < c ∧ ∀ x : α → ℝ, c * (x ⬝ᵥ x) ≤ x ⬝ᵥ E.H *ᵥ x := by
    rcases isEmpty_or_nonempty α with i | i
    · exact ⟨1, one_pos, fun x => by simp [dotProduct]⟩
    · refine ⟨1 / (E.H⁻¹).trace, one_div_pos.2 E.pos.inv.trace_pos, fun x => ?_⟩
      have := least_known E.pos.inv E.pos.inv.trace_pos x
      rwa [nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 E.pos.isUnit)] at this
  have J0 : 0 ≤ J b := add_nonneg (sub_nonneg.2 (E.bends.up _ _)) (mul_nonneg (by positivity) (left_nn h b))
  set R := √(2 * J b / c)
  obtain ⟨u, _, hu⟩ := (isCompact_closedBall b R).exists_isMinOn ⟨b, Metric.mem_closedBall_self (Real.sqrt_nonneg _)⟩ (count_cont (E := E) (M := M) (L := L) m h).continuousOn
  refine ⟨u, fun u' => ?_⟩
  by_cases hin : u' ∈ Metric.closedBall b R
  · exact hu hin
  · refine (hu (Metric.mem_closedBall_self (Real.sqrt_nonneg _))).trans ?_
    have h1 : R < ‖u' - b‖ := by rw [← dist_eq_norm]; exact not_le.1 fun h => hin (Metric.mem_closedBall.2 h)
    have h2 : ‖u' - b‖ ^ 2 ≤ (u' - b) ⬝ᵥ (u' - b) := by
      generalize u' - b = x
      have h3 : ‖x‖ ≤ √(x ⬝ᵥ x) := (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i => by
        rw [Real.norm_eq_abs]
        refine Real.abs_le_sqrt ?_
        simp only [dotProduct, ← sq]
        exact single_le_sum (f := fun i => x i ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)
      calc ‖x‖ ^ 2 ≤ √(x ⬝ᵥ x) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h3 2
        _ = _ := Real.sq_sqrt (self_nonneg' _)
    have h4 : 2 * J b / c ≤ ‖u' - b‖ ^ 2 := by
      rw [← Real.sq_sqrt (by positivity : 0 ≤ 2 * J b / c)]; exact pow_le_pow_left₀ (Real.sqrt_nonneg _) h1.le 2
    have h5 := (div_le_iff₀ c0).1 (h4.trans h2)
    have h6 := hc (u' - b)
    have h7 := E.loses_square (L := L) (M.mean h) u'
    have h8 : 0 ≤ ((m : ℝ) + 1) * left_open (E.body L) M (E.bend L) h u' := mul_nonneg (by positivity) (left_nn h u')
    change J b ≤ (E.peak L (M.mean h) - (E.body L).pay (M.mean h) u') + ((m : ℝ) + 1) * left_open (E.body L) M (E.bend L) h u'
    rw [h7, ← hb]; linarith

lemma left_meas (u : α → ℝ) : Measurable fun h => left_open (E.body L) M (E.bend L) h u := by
  have m1 : ∀ o, Measurable fun h => (then_known (E.body L) M h u o)⁻¹ := fun o => meas_inv (meas_matrix fun i j => (meas_entry (meas_inv M.mC) i j).add_const _)
  have m2 : ∀ o, Measurable fun h => sure (E.bend L) (then_known (E.body L) M h u o) := fun o => (Finset.measurable_sum _ fun l _ => meas_dot measurable_const (meas_mulVec (m1 o) measurable_const)).const_mul _
  exact Finset.measurable_sum _ fun o _ => (m2 o).const_mul _

lemma count_meas_at (m : ℕ) (u : α → ℝ) : Measurable fun h => count_done (E.body L) M (E.peak L) (E.bend L) m h u :=
  ((E.bends.mtop.comp M.mmean).sub ((meas_dot measurable_const M.mmean).sub measurable_const)).add ((left_meas u).const_mul _)

/-- **There is such an agent**, that can be measured, one for all lengths. -/
theorem there_is (E : Linear k α O) (L : ℕ) (M : Mind k H Y) (hY : 0 < Y) {i : α} (hi : E.bend L i ≠ 0) : ∃ act : ℕ → H → α → ℝ, (∀ m, Measurable (act m)) ∧ Least E M L act := by
  have : Nonempty k := by by_contra hk; exact hi (funext fun j => (hk ⟨j⟩).elim)
  have s0 : ∀ h, 0 < sure (E.bend L) (M.C h)⁻¹ := fun h => by
    refine mul_pos (by norm_num) (sum_pos' (fun i _ => form_nonneg (M.pos h).inv.inv _) ⟨i, mem_univ _, ?_⟩)
    have := (M.pos h).inv.inv.dotProduct_mulVec_pos hi; rwa [star_trivial] at this
  set a := TopologicalSpace.denseSeq (α → ℝ)
  set J := fun m h u => count_done (E.body L) M (E.peak L) (E.bend L) m h u with hJ
  set W := fun (m : ℕ) (h : H) (u : α → ℝ) => size α Y L * ((4 + kickSize E Y L (M.C h) + 2 * actSize E Y L (M.C h) * bestCost E L (M.mean h)) / √(m + 1 : ℝ) + 11 * actSize E Y L (M.C h) * (√(m + 1 : ℝ) * (sure (E.bend L) (M.C h)⁻¹ - left_open (E.body L) M (E.bend L) h u))) + sure (E.bend L) (M.C h)⁻¹ / 4 with hW
  have nn : ∀ m h u, 0 ≤ J m h u := fun m h u => add_nonneg (sub_nonneg.2 (E.bends.up _ _)) (mul_nonneg (by positivity) (left_nn h u))
  have ex : ∀ m h, ∃ i, ENNReal.ofReal (J m h (a i)) ≤ (⨅ i, ENNReal.ofReal (J m h (a i))) + ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹ / 4) ∧ sure (E.bend L) (M.C h)⁻¹ ≤ W m h (a i) := fun m h => by
    obtain ⟨u, hu⟩ := has_least (E := E) (M := M) (L := L) m h
    have h1 := step (E := E) (M := M) (L := L) hY h (n := (m + 1 : ℝ)) (by positivity) (u := u) hu
    have cW : Continuous fun u => W m h u := (continuous_const.mul (continuous_const.add (continuous_const.mul (continuous_const.mul (continuous_const.sub (left_cont h)))))).add continuous_const
    have o1 := (isOpen_Iio (a := J m h u + sure (E.bend L) (M.C h)⁻¹ / 4)).preimage (count_cont (E := E) (M := M) (L := L) m h)
    have o2 := (isOpen_Ioi (a := sure (E.bend L) (M.C h)⁻¹)).preimage cW
    obtain ⟨i, hi1, hi2⟩ := (TopologicalSpace.denseRange_denseSeq (α → ℝ)).exists_mem_open (o1.inter o2) ⟨u, by
      show J m h u < J m h u + sure (E.bend L) (M.C h)⁻¹ / 4
      have := s0 h; linarith, by
      show sure (E.bend L) (M.C h)⁻¹ < W m h u
      have := s0 h; simp only [hW, size]; linarith⟩
    refine ⟨i, ?_, le_of_lt hi2⟩
    have hi1 : J m h (a i) < J m h u + sure (E.bend L) (M.C h)⁻¹ / 4 := hi1
    refine (ENNReal.ofReal_le_ofReal hi1.le).trans ?_
    rw [ENNReal.ofReal_add (nn _ _ _) (by have := s0 h; positivity)]
    exact add_le_add (le_iInf fun i' => ENNReal.ofReal_le_ofReal (hu _)) le_rfl
  have ms : Measurable fun h => sure (E.bend L) (M.C h)⁻¹ := doubt_meas
  have ml := left_meas (E := E) (M := M) (L := L)
  have mW : ∀ m u, Measurable fun h => W m h u := fun m u => by
    have qf : ∀ x : k → ℝ, Measurable fun h => x ⬝ᵥ M.C h *ᵥ x := fun x => meas_dot measurable_const (meas_mulVec M.mC measurable_const)
    have k1 : Measurable fun h => kickSize E Y L (M.C h) := ((Finset.measurable_sum _ fun o _ => Finset.measurable_sum _ fun l _ => qf _).const_mul _).const_mul _
    have k2 : Measurable fun h => actSize E Y L (M.C h) := ((Finset.measurable_sum _ fun o _ => Finset.measurable_sum _ fun l _ => Finset.measurable_sum _ fun i _ => qf _).const_mul _).const_mul _
    have k3 : Measurable fun h => bestCost E L (M.mean h) := by
      simp only [best_cost]; exact Finset.measurable_sum _ fun i _ => ((meas_dot measurable_const M.mmean).sub_const _).pow_const 2
    exact (((((k1.const_add _).add ((k2.const_mul _).mul k3)).div_const _).add ((k2.const_mul _).mul ((ms.sub (ml u)).const_mul _))).const_mul _).add (ms.div_const _)
  classical
  refine ⟨fun m h => a (Nat.find (ex m h)), fun m => ?_, fun m h => ⟨fun u => ?_, (Nat.find_spec (ex m h)).2⟩⟩
  · exact measurable_from_nat.comp (measurable_find (ex m) fun i => (measurableSet_le (count_meas_at m _).ennreal_ofReal ((Measurable.iInf fun i' => (count_meas_at m _).ennreal_ofReal).add (ms.div_const _).ennreal_ofReal)).inter (measurableSet_le ms (mW m _)))
  · refine le_of_forall_pos_le_add fun ε hε => ?_
    obtain ⟨i, hi⟩ := (TopologicalSpace.denseRange_denseSeq (α → ℝ)).exists_mem_open ((isOpen_Iio (a := J m h u + ε)).preimage (count_cont (E := E) (M := M) (L := L) m h)) ⟨u, by
      show J m h u < J m h u + ε
      linarith⟩
    have hi' : J m h (a i) < J m h u + ε := hi
    have h1 := (Nat.find_spec (ex m h)).1.trans (add_le_add (iInf_le _ i) le_rfl)
    have s1 := s0 h
    rw [← ENNReal.ofReal_add (nn _ _ _) (by positivity), ENNReal.ofReal_le_ofReal_iff (add_nonneg (nn _ _ _) (by positivity))] at h1
    show J m h _ ≤ J m h u + _ + ε
    linarith
end There
end Part7

section Part8
/-! ### What the best list shows -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
local notation "sure" => PricedEpisodes.doubt

/-- The arithmetic. -/
lemma weigh {c n s δ A g : ℝ} (hc : 1 ≤ c) (hn : 1 ≤ n) (hδ : 0 ≤ δ) (hA : 1 ≤ A) (hg : 0 ≤ g)
    (h1 : s ≤ c * (A / √n + √n * δ)) (h2 : g ≤ c * (n * δ + s) ∨ g * s ^ 2 ≤ c * (A + n * δ) * δ) :
    s ≤ 1 / 4 * (n * δ) + 16 * c ^ 4 * δ + 16 * c ^ 4 * (A ^ 2 / (√n + n * g)) := by
  set ρ := √n with hρ
  have r1 : 1 ≤ ρ := Real.one_le_sqrt.2 hn
  have r0 : 0 < ρ := by linarith
  have e : n = ρ ^ 2 := (Real.sq_sqrt (by linarith)).symm
  rw [e] at h2 ⊢
  have c2 : c ≤ c ^ 4 := le_self_pow₀ hc (by norm_num)
  have c3 : c ^ 2 ≤ c ^ 4 := pow_le_pow_right₀ hc (by norm_num)
  have c4 : c ^ 3 ≤ c ^ 4 := pow_le_pow_right₀ hc (by norm_num)
  have c0 : 0 < c := by linarith
  have a1 : A ≤ A ^ 2 := le_self_pow₀ hA (by norm_num)
  have y1 : c * (ρ * δ) ≤ 1 / 8 * (ρ ^ 2 * δ) + 2 * c ^ 2 * δ := by nlinarith [mul_nonneg hδ (sq_nonneg (ρ - 4 * c))]
  rcases le_or_gt (ρ * g) 1 with hk | hk
  · have h3 : A / (2 * ρ) ≤ A ^ 2 / (ρ + ρ ^ 2 * g) := by
      refine div_le_div₀ (by positivity) a1 (by positivity) ?_
      nlinarith
    have h4 : c * (A / ρ) = 2 * c * (A / (2 * ρ)) := by field_simp
    have h5 : 2 * c * (A / (2 * ρ)) ≤ 16 * c ^ 4 * (A ^ 2 / (ρ + ρ ^ 2 * g)) := mul_le_mul (by linarith) h3 (by positivity) (by positivity)
    have h6 := mul_le_mul_of_nonneg_right c3 hδ
    nlinarith [mul_nonneg (sq_nonneg ρ) hδ]
  have g0 : 0 < g := by by_contra h; have : g = 0 := le_antisymm (not_lt.1 h) hg; rw [this] at hk; linarith
  set X := A ^ 2 / (ρ ^ 2 * g) with hX
  have X0 : 0 < X := by positivity
  have h3 : 8 * c ^ 4 * X ≤ 16 * c ^ 4 * (A ^ 2 / (ρ + ρ ^ 2 * g)) := by
    have : X / 2 ≤ A ^ 2 / (ρ + ρ ^ 2 * g) := by
      rw [hX, div_div]
      refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
      nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ 16 * c ^ 4)]
  refine le_trans ?_ (add_le_add le_rfl h3)
  have d1 := mul_le_mul_of_nonneg_right c3 hδ
  have hXe : X * (ρ ^ 2 * g) = A ^ 2 := by rw [hX]; field_simp
  rcases h2 with h2 | h2
  · have h4 : c * (A / ρ) ≤ 1 / 8 * (ρ ^ 2 * δ) + 8 * c ^ 4 * X := by
      have p1 : g ≤ 2 * c ^ 2 * (ρ ^ 2 * δ + A / ρ) := by
        have q1 : ρ * δ ≤ ρ ^ 2 * δ := mul_le_mul_of_nonneg_right (le_self_pow₀ r1 (by norm_num)) hδ
        have q2 : s ≤ c * (A / ρ + ρ ^ 2 * δ) := h1.trans (mul_le_mul_of_nonneg_left (by linarith) c0.le)
        have q3 : 0 ≤ A / ρ := by positivity
        have q4 : 0 ≤ ρ ^ 2 * δ := by positivity
        have q5 := mul_le_mul_of_nonneg_left q2 c0.le
        have q6 : c ≤ c ^ 2 := le_self_pow₀ hc (by norm_num)
        have q7 := mul_le_mul_of_nonneg_right q6 q4
        have q8 : 0 ≤ c ^ 2 * (A / ρ) := by positivity
        have e1 : c * (c * (A / ρ + ρ ^ 2 * δ)) = c ^ 2 * (A / ρ) + c ^ 2 * (ρ ^ 2 * δ) := by ring
        rw [e1] at q5; linarith
      set a := A / ρ with ha
      have a0 : 0 < a := by positivity
      have e2 : X * g = a ^ 2 := by rw [hX, ha]; field_simp
      rcases le_total (ρ ^ 2 * δ) a with q | q
      · have : a ≤ 4 * c ^ 2 * X := by
          have : X * g ≤ X * (4 * c ^ 2 * a) := mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg c]) X0.le
          rw [e2] at this
          exact le_of_mul_le_mul_right (by linarith : a * a ≤ 4 * c ^ 2 * X * a) a0
        have h5 := mul_le_mul_of_nonneg_left this c0.le
        have h6 := mul_le_mul_of_nonneg_right c4 X0.le
        have : 0 ≤ ρ ^ 2 * δ := by positivity
        nlinarith
      · set d := ρ ^ 2 * δ with hd
        have d0 : 0 < d := lt_of_lt_of_le a0 q
        have h5 : a ^ 2 ≤ 4 * c ^ 2 * d * X := by
          rw [← e2]
          have := mul_le_mul_of_nonneg_left (show g ≤ 4 * c ^ 2 * d by nlinarith [sq_nonneg c]) X0.le
          linarith
        have h6 : (c * a) ^ 2 ≤ (1 / 8 * d + 8 * c ^ 4 * X) ^ 2 := by
          have := mul_le_mul_of_nonneg_left h5 (sq_nonneg c)
          have e3 : c ^ 2 * (4 * c ^ 2 * d * X) = 4 * (1 / 8 * d) * (8 * c ^ 4 * X) := by ring
          rw [e3] at this
          nlinarith [sq_nonneg (1 / 8 * d - 8 * c ^ 4 * X)]
        exact (abs_le_of_sq_le_sq' h6 (by positivity)).2
    have h5 : s ≤ c * (A / ρ) + c * (ρ * δ) := by rw [← mul_add]; exact h1
    nlinarith
  · refine (abs_le_of_sq_le_sq' (a := s) ?_ (by positivity)).2
    set d := ρ ^ 2 * δ with hd
    have d0 : 0 ≤ d := by positivity
    -- compare after times g
    refine le_of_mul_le_mul_left (h2.trans ?_) g0
    have k1 : c * A * δ ≤ g * (2 * (1 / 4 * d) * (8 * c ^ 4 * X)) := by
      have : g * (2 * (1 / 4 * d) * (8 * c ^ 4 * X)) = 4 * c ^ 4 * δ * A ^ 2 := by rw [← hXe, hd]; ring
      rw [this]
      have := mul_le_mul_of_nonneg_right (mul_le_mul c2 a1 (by positivity) (by positivity)) hδ
      have p : 0 ≤ c ^ 4 * A ^ 2 * δ := by positivity
      linarith
    have k2 : c * d * δ ≤ g * ((1 / 4 * d) ^ 2 + 2 * (1 / 4 * d) * (16 * c ^ 4 * δ)) := by
      have m1 : 1 ≤ g * ρ := by linarith
      have m2 : c * d * δ ≤ 1 / ρ * ((1 / 4 * d) ^ 2 + 2 * (1 / 4 * d) * (16 * c ^ 4 * δ)) := by
        rw [one_div, inv_mul_eq_div, le_div_iff₀ r0]
        have e4 : (1 / 4 * d) ^ 2 + 2 * (1 / 4 * d) * (16 * c ^ 4 * δ) = d * δ * (1 / 16 * ρ ^ 2 + 8 * c ^ 4) := by rw [hd]; ring
        rw [e4]
        have : c * ρ ≤ 1 / 16 * ρ ^ 2 + 8 * c ^ 4 := by nlinarith [sq_nonneg (ρ - 8 * c)]
        have := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ d * δ)
        linarith
      refine m2.trans (mul_le_mul_of_nonneg_right ?_ (by positivity))
      rw [div_le_iff₀ r0]; linarith
    have k3 : 0 ≤ g * ((16 * c ^ 4 * δ) ^ 2 + (8 * c ^ 4 * X) ^ 2 + 2 * (16 * c ^ 4 * δ) * (8 * c ^ 4 * X)) := by positivity
    nlinarith

section Teach
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y} {C₀ : Matrix k k ℝ} {act : ℕ → H → α → ℝ}

/-- What telling takes off the doubt. -/
lemma drop_ge {P T : Matrix k k ℝ} {r : ℝ} (hP : P.PosDef) (hT : T.PosSemidef) (hr : ∀ y, y ⬝ᵥ T *ᵥ y ≤ r * (y ⬝ᵥ P *ᵥ y)) (r0 : 0 ≤ r) (b : k → ℝ) :
    (P⁻¹ *ᵥ b) ⬝ᵥ T *ᵥ (P⁻¹ *ᵥ b) ≤ (2 + r) * (b ⬝ᵥ P⁻¹ *ᵥ b - b ⬝ᵥ (P + T)⁻¹ *ᵥ b) := by
  have hPT := hP.add_posSemidef hT
  set y := P⁻¹ *ᵥ b with hy
  set x := (P + T)⁻¹ *ᵥ b with hx
  set e := y - x with he
  have b1 : P *ᵥ y = b := (undo hP b).1
  have b2 : P *ᵥ x + T *ᵥ x = b := by rw [← add_mulVec]; exact (undo hPT b).1
  have e1 : P *ᵥ e = T *ᵥ x := by rw [he, mulVec_sub, b1, ← b2]; abel
  have ye : y = x + e := by rw [he]; abel
  have D : b ⬝ᵥ y - b ⬝ᵥ x = e ⬝ᵥ P *ᵥ e + x ⬝ᵥ T *ᵥ x := by
    rw [← dotProduct_sub, ← he, ← b1, ye, mulVec_add, add_dotProduct, dotProduct_comm (P *ᵥ e) e, dotProduct_comm (P *ᵥ x) e, form_swap hP.1 e x, e1]; ring
  have h1 := hr e
  have p1 := form_nonneg hP e
  have p2 := psd_form hT x
  have p3 := psd_form hT e
  have T1 : y ⬝ᵥ T *ᵥ y = x ⬝ᵥ T *ᵥ x + 2 * (e ⬝ᵥ P *ᵥ e) + e ⬝ᵥ T *ᵥ e := by
    have s1 : x ⬝ᵥ T *ᵥ e = e ⬝ᵥ T *ᵥ x := form_swap hT.1 x e
    rw [ye, mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, s1, e1]; ring
  rw [D, T1]
  nlinarith [mul_nonneg r0 p2]

/-- What the list `u` tells along `y`, in the mean over the courses. -/
noncomputable def shows (E : Linear k α O) (Y : ℝ) (L : ℕ) (u : α → ℝ) (y : k → ℝ) : ℝ := ∑ o, E.p o * (y ⬝ᵥ (E.body L).told Y L u o *ᵥ y)

lemma shows_nn (u y) : 0 ≤ shows E Y L u y := sum_nonneg fun o _ => mul_nonneg (E.nn o) (psd_form (told_psd _ _ _ _) _)

/-- How much more a unit of cost can tell. -/
noncomputable def reach (E : Linear k α O) (Y : ℝ) (L : ℕ) : ℝ := (Y ^ 2)⁻¹ * ∑ o, ∑ l ∈ range L, ∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ (E.Z l o *ᵥ E.root i)

lemma reach_nn : 0 ≤ reach E Y L := mul_nonneg (by positivity) (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => self_nonneg' _)

lemma shows_near (u v : α → ℝ) (y : k → ℝ) : shows E Y L v y ≤ 2 * shows E Y L u y + 2 * reach E Y L * (y ⬝ᵥ y) * ((v - u) ⬝ᵥ E.H *ᵥ (v - u)) := by
  have y0 := self_nonneg' y
  have q0 := form_nonneg E.pos (v - u)
  have h1 : ∀ o l, ((E.body L).key l v o ⬝ᵥ y) ^ 2 ≤ 2 * ((E.body L).key l u o ⬝ᵥ y) ^ 2 + 2 * ((y ⬝ᵥ y) * (∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ (E.Z l o *ᵥ E.root i)) * ((v - u) ⬝ᵥ E.H *ᵥ (v - u))) := fun o l => by
    have e : (E.body L).key l v o = (E.body L).key l u o + E.Z l o *ᵥ (v - u) := by rw [← E.key_sub l v u o]; abel
    have h2 : (E.Z l o *ᵥ (v - u) ⬝ᵥ y) ^ 2 ≤ (∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ (E.Z l o *ᵥ E.root i)) * ((v - u) ⬝ᵥ E.H *ᵥ (v - u)) * (y ⬝ᵥ y) := by
      have a1 := form_acts (E := E) (C := (1 : Matrix k k ℝ)) PosSemidef.one (E.Z l o) (v - u)
      simp only [one_mulVec] at a1
      have a2 : (E.Z l o *ᵥ (v - u) ⬝ᵥ y) ^ 2 ≤ (E.Z l o *ᵥ (v - u) ⬝ᵥ E.Z l o *ᵥ (v - u)) * (y ⬝ᵥ y) := by
        have := Finset.sum_mul_sq_le_sq_mul_sq univ (E.Z l o *ᵥ (v - u)) y
        simpa only [dotProduct, sq] using this
      exact a2.trans (mul_le_mul_of_nonneg_right a1 y0)
    rw [e, add_dotProduct]
    nlinarith [sq_nonneg ((E.body L).key l u o ⬝ᵥ y - E.Z l o *ᵥ (v - u) ⬝ᵥ y)]
  have h2 : ∀ o, y ⬝ᵥ (E.body L).told Y L v o *ᵥ y ≤ 2 * (y ⬝ᵥ (E.body L).told Y L u o *ᵥ y) + 2 * reach E Y L * (y ⬝ᵥ y) * ((v - u) ⬝ᵥ E.H *ᵥ (v - u)) := fun o => by
    have f : ∀ u, y ⬝ᵥ (E.body L).told Y L u o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, ((E.body L).key l u o ⬝ᵥ y) ^ 2 := fun u => told_form u o y
    rw [f, f]
    have h3 := sum_le_sum fun l (_ : l ∈ range L) => h1 o l
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← sum_mul, ← mul_sum] at h3
    have h4 := single_le_sum (f := fun o => ∑ l ∈ range L, ∑ i, (E.Z l o *ᵥ E.root i) ⬝ᵥ (E.Z l o *ᵥ E.root i)) (fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => self_nonneg' _) (mem_univ o)
    have h5 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h4 y0) q0
    have h6 := mul_le_mul_of_nonneg_left (h3.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left h5 zero_le_two))) (by positivity : 0 ≤ (Y ^ 2)⁻¹)
    refine h6.trans (le_of_eq ?_)
    rw [reach]; ring
  have h3 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h2 o) (E.nn o)
  refine h3.trans (le_of_eq ?_)
  simp only [mul_add, sum_add_distrib, ← sum_mul, E.one, one_mul]
  rw [shows, mul_sum]; congr 1; exact Finset.sum_congr rfl fun o _ => by ring
end Teach
end Part8

section Part9
/-! ### One record -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
local notation "sure" => PricedEpisodes.doubt

section Master
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y S₀ : ℝ} {E : Linear k α O} {M : Mind k H Y} {C₀ : Matrix k k ℝ} {act : ℕ → H → α → ℝ} {g : (k → ℝ) → ℝ}

/-- How large the acts for `v` are. -/
noncomputable def bulk (E : Linear k α O) (Y : ℝ) (L : ℕ) (C₀ : Matrix k k ℝ) (v : k → ℝ) : ℝ := 4 + kickSize E Y L C₀ + 2 * actSize E Y L C₀ * bestCost E L v

/-- What the best list for `w` tells, at least, whichever way one looks. -/
structure Tells (E : Linear k α O) (Y : ℝ) (L : ℕ) (g : (k → ℝ) → ℝ) : Prop where
  meas : Measurable g
  nn : ∀ w, 0 ≤ g w
  one : ∀ w, g w ≤ 1
  tells : ∀ w y, g w * (y ⬝ᵥ y) ≤ shows E Y L (E.best L w) y

/-- `g` in the mean at a record. -/
noncomputable def meanTells (M : Mind k H Y) (g : (k → ℝ) → ℝ) (h : H) : ℝ := (∫⁻ w, M.bel h w * ENNReal.ofReal (g w)).toReal

lemma mean_fin (T : Tells E Y L g) (h : H) : ∫⁻ w, M.bel h w * ENNReal.ofReal (g w) ≠ ⊤ := by
  refine ((lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (T.one w)) (M.bel h w)).trans_lt ?_).ne
  rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one]; simp

/-- The number of the body and the start. -/
noncomputable def big (E : Linear k α O) (Y : ℝ) (L : ℕ) (C₀ : Matrix k k ℝ) (S₀ : ℝ) : ℝ :=
  1 + 2 * size α Y L + 22 * (actSize E Y L C₀ * size α Y L) + 10 * reach E Y L + 2 * (∑ i, E.bend L i ⬝ᵥ E.bend L i) * (1 + actSize E Y L C₀ * (4 + S₀))

lemma bulk_one (hC₀ : C₀.PosSemidef) (v) : 4 ≤ bulk E Y L C₀ v := by
  have := mul_nonneg (act_nn (E := E) (Y := Y) (L := L) hC₀) (best_nn (E := E) (L := L) v)
  have := kick_nn (E := E) (Y := Y) (L := L) hC₀
  unfold bulk; nlinarith

set_option maxHeartbeats 1000000 in
/-- **At any record**: what isn't known is paid by what the episode takes off it, and by what the best list for the world shows. -/
lemma record (hY : 0 < Y) (hC₀ : C₀.PosSemidef) (hl : Least E M L act) (T : Tells E Y L g) (m : ℕ) (h : H) (hC : Under (M.C h) C₀) (hS : sure (E.bend L) (M.C h)⁻¹ ≤ S₀) :
    sure (E.bend L) (M.C h)⁻¹ ≤ 1 / 4 * ((m + 1 : ℝ) * (sure (E.bend L) (M.C h)⁻¹ - left_open (E.body L) M (E.bend L) h (act m h))) + 16 * big E Y L C₀ S₀ ^ 4 * (sure (E.bend L) (M.C h)⁻¹ - left_open (E.body L) M (E.bend L) h (act m h)) + 16 * big E Y L C₀ S₀ ^ 4 * (bulk E Y L C₀ (M.mean h) ^ 2 / (√(m + 1 : ℝ) + (m + 1 : ℝ) * meanTells M g h)) := by
  set u := act m h with hu
  set P₀ := (M.C h)⁻¹ with hP₀d
  have hP₀ : P₀.PosDef := (M.pos h).inv
  set s := sure (E.bend L) P₀ with hs
  set δ := s - left_open (E.body L) M (E.bend L) h u with hδ
  set n : ℝ := m + 1 with hn
  have n1 : 1 ≤ n := by rw [hn]; linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]
  have δ0 : 0 ≤ δ := sub_nonneg.2 (left_less h u)
  have s0 : 0 ≤ s := sure_nn h
  have S0 : 0 ≤ S₀ := s0.trans hS
  have r1 := act_nn (E := E) (Y := Y) (L := L) hC₀
  have r1' := act_nn (E := E) (Y := Y) (L := L) (M.pos h).posSemidef
  have r0' := kick_nn (E := E) (Y := Y) (L := L) (M.pos h).posSemidef
  have m0 := kick_mono (E := E) (Y := Y) (L := L) hC
  have m1 := act_mono (E := E) (Y := Y) (L := L) hC
  have z0 := size_nn (α := α) (L := L) hY
  have t0 := reach_nn (E := E) (Y := Y) (L := L)
  have b0 := best_nn (E := E) (L := L) (M.mean h)
  set A := bulk E Y L C₀ (M.mean h) with hA
  have A4 : 4 ≤ A := bulk_one hC₀ _
  set R₁ := actSize E Y L C₀
  set B := ∑ i, E.bend L i ⬝ᵥ E.bend L i with hB
  have B0 : 0 ≤ B := sum_nonneg fun _ _ => self_nonneg' _
  set c := big E Y L C₀ S₀ with hc
  have p1 : 0 ≤ R₁ * size α Y L := by positivity
  have p2 : 0 ≤ 2 * B * (1 + R₁ * (4 + S₀)) := by positivity
  have ce : c = 1 + 2 * size α Y L + 22 * (R₁ * size α Y L) + 10 * reach E Y L + 2 * B * (1 + R₁ * (4 + S₀)) := rfl
  have c1 : 1 ≤ c := by rw [ce]; linarith
  have rn0 : 0 < √n := Real.sqrt_pos.2 (by linarith)
  -- what the list costs
  have loss : E.peak L (M.mean h) - (E.body L).pay (M.mean h) u ≤ n * δ + s / 4 := by
    have h1 := (hl m h).1 (E.best L (M.mean h))
    have h2 := mul_le_mul_of_nonneg_left (left_less (B := E.body L) (M := M) (g := E.bend L) h (E.best L (M.mean h))) (by linarith : 0 ≤ n)
    have h4 : E.peak L (M.mean h) - (E.body L).pay (M.mean h) (E.best L (M.mean h)) = 0 := sub_self _
    rw [count_done, count_done, h4, zero_add, ← hu, ← hn] at h1
    have : n * δ = n * s - n * left_open (E.body L) M (E.bend L) h u := by rw [hδ]; ring
    rw [this]; linarith
  have l0 : 0 ≤ E.peak L (M.mean h) - (E.body L).pay (M.mean h) u := sub_nonneg.2 (E.bends.up _ _)
  refine weigh c1 n1 δ0 (by linarith) ENNReal.toReal_nonneg ?_ ?_
  · -- the asking
    have h1 := (hl m h).2
    rw [Told, ← hu, ← hn] at h1
    have h2 : (4 + kickSize E Y L (M.C h) + 2 * actSize E Y L (M.C h) * bestCost E L (M.mean h)) / √n ≤ A / √n := by
      refine div_le_div_of_nonneg_right ?_ rn0.le; rw [hA, bulk]; gcongr
    have h3 : 11 * actSize E Y L (M.C h) * (√n * δ) ≤ 11 * R₁ * (√n * δ) := by gcongr
    have h4 := mul_le_mul_of_nonneg_left (add_le_add h2 h3) z0
    have h5 : 0 ≤ size α Y L * (A / √n) := by positivity
    have h6 : 0 ≤ R₁ * size α Y L * (√n * δ) := by positivity
    have h7 : (2 * size α Y L) * (A / √n) ≤ c * (A / √n) := mul_le_mul_of_nonneg_right (by rw [ce]; linarith) (by positivity)
    have h8 : (22 * (R₁ * size α Y L)) * (√n * δ) ≤ c * (√n * δ) := mul_le_mul_of_nonneg_right (by rw [ce]; linarith) (by positivity)
    have e : size α Y L * (A / √n + 11 * R₁ * (√n * δ)) = size α Y L * (A / √n) + 11 * (R₁ * size α Y L * (√n * δ)) := by ring
    rw [e] at h4
    rw [mul_add]
    linarith
  · -- the telling
    set y : α → k → ℝ := fun i => P₀⁻¹ *ᵥ E.bend L i with hy
    set T2 := ∑ i, y i ⬝ᵥ y i with hT2
    have T0 : 0 ≤ T2 := sum_nonneg fun _ _ => self_nonneg' _
    set G := ∑ i, shows E Y L u (y i) with hG
    set q := u ⬝ᵥ E.H *ᵥ u with hq
    have q0 : 0 ≤ q := form_nonneg E.pos u
    set r := kickSize E Y L (M.C h) + actSize E Y L (M.C h) * q with hr
    have rn : 0 ≤ r := by positivity
    have G1 : G ≤ 2 * (2 + r) * δ := by
      have h1 : ∀ i o, y i ⬝ᵥ (E.body L).told Y L u o *ᵥ y i ≤ (2 + r) * (E.bend L i ⬝ᵥ P₀⁻¹ *ᵥ E.bend L i - E.bend L i ⬝ᵥ (P₀ + (E.body L).told Y L u o)⁻¹ *ᵥ E.bend L i) := fun i o =>
        drop_ge hP₀ (told_psd _ _ _ _) (fun y => by rw [told_form]; exact way_size (M.pos h) hP₀ (fun _ => le_rfl) u o y) rn _
      have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (sum_le_sum fun i (_ : i ∈ univ) => h1 i o) (E.nn o)
      have e1 : G = ∑ o, E.p o * ∑ i, y i ⬝ᵥ (E.body L).told Y L u o *ᵥ y i := by
        rw [hG]; simp only [shows]; rw [sum_comm]; simp only [mul_sum]
      rw [e1]
      refine h2.trans (le_of_eq ?_)
      have e2 : δ = ∑ o, E.p o * (1 / 2 * ∑ i, (E.bend L i ⬝ᵥ P₀⁻¹ *ᵥ E.bend L i - E.bend L i ⬝ᵥ (P₀ + (E.body L).told Y L u o)⁻¹ *ᵥ E.bend L i)) := by
        have e1 : s = ∑ o, E.p o * s := by rw [← Finset.sum_mul, E.one, one_mul]
        rw [hδ, e1, left_open, ← sum_sub_distrib]
        refine Finset.sum_congr rfl fun o _ => ?_
        rw [sum_sub_distrib, mul_sub, mul_sub]; rfl
      rw [e2, mul_sum]
      refine Finset.sum_congr rfl fun o _ => ?_
      rw [← mul_sum]; ring
    have r2 : 2 + r ≤ (1 + R₁ * (4 + S₀)) * (A + n * δ) := by
      have h3 := E.loses_square (L := L) (M.mean h) u
      have h5 := form_nonneg E.pos ((u - E.best L (M.mean h)) - E.best L (M.mean h))
      have h6 : q = ((u - E.best L (M.mean h)) + E.best L (M.mean h)) ⬝ᵥ E.H *ᵥ ((u - E.best L (M.mean h)) + E.best L (M.mean h)) := by rw [sub_add_cancel]
      have h7 : q ≤ 2 * bestCost E L (M.mean h) + 4 * (n * δ) + s := by
        rw [h6, bestCost]
        generalize u - E.best L (M.mean h) = d at h3 h5 ⊢
        simp only [mulVec_sub, mulVec_add, dotProduct_sub, dotProduct_add, sub_dotProduct, add_dotProduct] at h5 ⊢
        linarith
      have h8 : actSize E Y L (M.C h) * q ≤ R₁ * (2 * bestCost E L (M.mean h) + 4 * (n * δ) + S₀) := mul_le_mul m1 (by linarith) q0 r1
      have nδ : 0 ≤ n * δ := by positivity
      have e : A = 4 + kickSize E Y L C₀ + 2 * R₁ * bestCost E L (M.mean h) := rfl
      have h9 : R₁ * S₀ * 1 ≤ R₁ * S₀ * A := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      have h10 : 0 ≤ R₁ * A := by positivity
      have h11 : 0 ≤ R₁ * S₀ * (n * δ) := by positivity
      rw [hr]
      nlinarith
    have J : meanTells M g h * T2 ≤ 2 * G + 4 * reach E Y L * T2 * (n * δ + 5 / 4 * s) := by
      have h1 : ∀ w, g w * T2 ≤ 2 * G + 4 * reach E Y L * T2 * (E.peak L w - (E.body L).pay w u) := fun w => by
        have h2 := sum_le_sum fun i (_ : i ∈ univ) => (T.tells w (y i)).trans (shows_near u (E.best L w) (y i))
        rw [← mul_sum, sum_add_distrib, ← mul_sum, ← sum_mul, ← mul_sum] at h2
        have h3 := E.loses_square (L := L) w u
        have h4 : (E.best L w - u) ⬝ᵥ E.H *ᵥ (E.best L w - u) = (u - E.best L w) ⬝ᵥ E.H *ᵥ (u - E.best L w) := by
          rw [← neg_sub u, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg]
        rw [h4] at h2
        rw [h3]; refine h2.trans (le_of_eq (by ring))
      have G0 : 0 ≤ G := sum_nonneg fun _ _ => shows_nn _ _
      have b := M.bel_meas h
      have h2 := lintegral_mono (μ := volume) fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (h1 w)) (M.bel h w)
      have mt : Measurable fun w => M.bel h w * ENNReal.ofReal (g w) := b.mul T.meas.ennreal_ofReal
      have mp : Measurable fun w => M.bel h w * ENNReal.ofReal (E.peak L w - (E.body L).pay w u) := b.mul (loss_at E.bends u)
      have e1 : ∀ w, M.bel h w * ENNReal.ofReal (g w * T2) = (M.bel h w * ENNReal.ofReal (g w)) * ENNReal.ofReal T2 := fun w => by rw [ENNReal.ofReal_mul (T.nn w), mul_assoc]
      have e2 : ∀ w, M.bel h w * ENNReal.ofReal (2 * G + 4 * reach E Y L * T2 * (E.peak L w - (E.body L).pay w u)) = M.bel h w * ENNReal.ofReal (2 * G) + ENNReal.ofReal (4 * reach E Y L * T2) * (M.bel h w * ENNReal.ofReal (E.peak L w - (E.body L).pay w u)) := fun w => by
        rw [ENNReal.ofReal_add (by positivity) (mul_nonneg (by positivity) (sub_nonneg.2 (E.bends.up _ _))), ENNReal.ofReal_mul (p := 4 * reach E Y L * T2) (by positivity)]; ring
      simp only [e1, e2] at h2
      rw [lintegral_mul_const _ mt, lintegral_add_left (b.mul_const _), lintegral_mul_const _ b, M.bel_one, one_mul, lintegral_const_mul _ mp] at h2
      have h3 := lacks_up (M := M) (E.bends (L := L)) hY h u
      rw [one_mul] at h3
      have h4 := h2.trans (add_le_add le_rfl (mul_le_mul_right h3 _))
      rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (mul_nonneg (by positivity) (add_nonneg l0 s0)), ← ENNReal.ofReal_toReal (mean_fin T h), ← ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_le_ofReal_iff (add_nonneg (by positivity) (mul_nonneg (by positivity) (add_nonneg l0 s0)))] at h4
      refine h4.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left ?_ (by positivity)))
      linarith
    have cs : 4 * s ^ 2 ≤ B * T2 := by
      have h1 : (∑ i, E.bend L i ⬝ᵥ y i) ^ 2 ≤ B * T2 := by
        have := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset (α × k)) (fun p => E.bend L p.1 p.2) (fun p => y p.1 p.2)
        simp only [Fintype.sum_prod_type] at this
        simpa only [hB, hT2, dotProduct, sq] using this
      have e : s = 1 / 2 * ∑ i, E.bend L i ⬝ᵥ y i := rfl
      rw [e]; linarith
    set γ := meanTells M g h with hγ
    have γ0 : 0 ≤ γ := ENNReal.toReal_nonneg
    have nδ : 0 ≤ n * δ := by positivity
    by_cases hk : γ ≤ 8 * reach E Y L * (n * δ + 5 / 4 * s)
    · left
      refine hk.trans ?_
      have h1 : 10 * reach E Y L * (n * δ + s) ≤ c * (n * δ + s) := mul_le_mul_of_nonneg_right (by rw [ce]; linarith) (by positivity)
      have h2 : 0 ≤ reach E Y L * (n * δ) := by positivity
      nlinarith
    · right
      have hk := not_le.1 hk
      have h1 : γ * T2 ≤ 8 * (2 + r) * δ := by
        have := mul_le_mul_of_nonneg_right hk.le T0
        nlinarith
      have h2 := mul_le_mul_of_nonneg_left cs γ0
      have h3 := mul_le_mul_of_nonneg_left h1 B0
      have h4 : γ * s ^ 2 ≤ 2 * B * (2 + r) * δ := by nlinarith
      have h5 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left r2 (by positivity : 0 ≤ 2 * B)) δ0
      have h6 : 2 * B * (1 + R₁ * (4 + S₀)) * ((A + n * δ) * δ) ≤ c * ((A + n * δ) * δ) := mul_le_mul_of_nonneg_right (by rw [ce]; linarith) (by positivity)
      refine h4.trans (h5.trans (le_trans (le_of_eq (by ring)) (h6.trans (le_of_eq (by ring)))))
end Master
end Part9

section Part10
/-! ### By what the best list shows -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
local notation "sure" => PricedEpisodes.doubt

section Master
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y S₀ : ℝ} {E : Linear k α O} {M : Mind k H Y} {C₀ : Matrix k k ℝ} {act : ℕ → H → α → ℝ} {g : (k → ℝ) → ℝ}

/-- What an episode may cost in the world `w`, when `n` have been lived with it. -/
noncomputable def toll (E : Linear k α O) (Y : ℝ) (L : ℕ) (C₀ : Matrix k k ℝ) (g : (k → ℝ) → ℝ) (n : ℝ) (w : k → ℝ) : ℝ := bulk E Y L C₀ w ^ 2 / (√n + n * g w)

lemma bulk_meas : Measurable (bulk E Y L C₀) := by
  unfold bulk; simp only [best_cost]
  exact ((Finset.measurable_sum _ fun i _ => ((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).const_mul _).const_add _

lemma toll_meas (T : Tells E Y L g) (n : ℝ) : Measurable (toll E Y L C₀ g n) := (bulk_meas.pow_const 2).div ((T.meas.const_mul _).const_add _)

lemma bulk_mean (hY : 0 < Y) (hC₀ : C₀.PosSemidef) (h : H) : ENNReal.ofReal (bulk E Y L C₀ (M.mean h)) ≤ ∫⁻ w, M.bel h w * ENNReal.ofReal (bulk E Y L C₀ w) := by
  have r1 := act_nn (E := E) (Y := Y) (L := L) hC₀
  have r0 := kick_nn (E := E) (Y := Y) (L := L) hC₀
  set K := 2 * actSize E Y L C₀ with hK
  have K0 : 0 ≤ K := by positivity
  set A := 4 + kickSize E Y L C₀ with hA
  have A0 : 0 ≤ A := by positivity
  have b := M.bel_meas h
  have m1 : ∀ i, Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((E.bend L i ⬝ᵥ w - (E.root *ᵥ E.q) i) ^ 2) := fun i => b.mul (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
  have e : ∀ w, M.bel h w * ENNReal.ofReal (bulk E Y L C₀ w) = M.bel h w * ENNReal.ofReal A + ENNReal.ofReal K * ∑ i, M.bel h w * ENNReal.ofReal ((E.bend L i ⬝ᵥ w - (E.root *ᵥ E.q) i) ^ 2) := fun w => by
    rw [bulk, ENNReal.ofReal_add A0 (mul_nonneg K0 (best_nn _)), ENNReal.ofReal_mul K0, best_cost, ENNReal.ofReal_sum_of_nonneg fun _ _ => sq_nonneg _, ← mul_sum]; ring
  simp only [e]
  rw [lintegral_add_left (b.mul_const _), lintegral_mul_const _ b, M.bel_one, one_mul, lintegral_const_mul _ (Finset.measurable_sum _ fun i _ => m1 i), lintegral_finsetSum _ fun i _ => m1 i]
  simp only [M.square hY h]
  have sn : ∀ i ∈ univ, 0 ≤ (E.bend L i ⬝ᵥ M.mean h - (E.root *ᵥ E.q) i) ^ 2 + E.bend L i ⬝ᵥ M.C h *ᵥ E.bend L i := fun i _ => add_nonneg (sq_nonneg _) (form_nonneg (M.pos h) _)
  rw [← ENNReal.ofReal_sum_of_nonneg sn, ← ENNReal.ofReal_mul K0, ← ENNReal.ofReal_add A0 (mul_nonneg K0 (sum_nonneg sn))]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [bulk, best_cost]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => le_add_of_nonneg_right (form_nonneg (M.pos h) _)) K0)

/-- The toll by the mean is no more than the mean toll: a square over what is linear is convex in the two together. -/
lemma toll_mean (hY : 0 < Y) (hC₀ : C₀.PosSemidef) (T : Tells E Y L g) {n : ℝ} (hn : 0 < n) (h : H) :
    ENNReal.ofReal (bulk E Y L C₀ (M.mean h) ^ 2 / (√n + n * meanTells M g h)) ≤ ∫⁻ w, M.bel h w * ENNReal.ofReal (toll E Y L C₀ g n w) := by
  have b := M.bel_meas h
  have rn := Real.sqrt_pos.2 hn
  set γ := meanTells M g h with hγ
  have γ0 : 0 ≤ γ := ENNReal.toReal_nonneg
  set D := √n + n * γ with hD
  have D0 : 0 < D := by positivity
  set a := bulk E Y L C₀ (M.mean h) with ha
  have a0 : 0 ≤ a := by have := bulk_one (E := E) (Y := Y) (L := L) hC₀ (M.mean h); linarith
  set lam := a / D with hlam
  have l0 : 0 ≤ lam := by positivity
  have pt : ∀ w, 2 * lam * bulk E Y L C₀ w ≤ toll E Y L C₀ g n w + lam ^ 2 * (√n + n * g w) := fun w => by
    have d0 : 0 < √n + n * g w := by have := T.nn w; positivity
    set d := √n + n * g w
    set x := bulk E Y L C₀ w with hx
    have : toll E Y L C₀ g n w = x ^ 2 / d := rfl
    rw [this]
    have e : x ^ 2 / d + lam ^ 2 * d - 2 * lam * x = (x - lam * d) ^ 2 / d := by field_simp; ring
    have : 0 ≤ (x - lam * d) ^ 2 / d := by positivity
    linarith
  have t0 : ∀ w, 0 ≤ toll E Y L C₀ g n w := fun w => by have := T.nn w; unfold toll; positivity
  have h1 := lintegral_mono (μ := volume) fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (pt w)) (M.bel h w)
  have mt : Measurable fun w => M.bel h w * ENNReal.ofReal (toll E Y L C₀ g n w) := b.mul (toll_meas T n).ennreal_ofReal
  have mg : Measurable fun w => M.bel h w * ENNReal.ofReal (g w) := b.mul T.meas.ennreal_ofReal
  have mb : Measurable fun w => M.bel h w * ENNReal.ofReal (bulk E Y L C₀ w) := b.mul bulk_meas.ennreal_ofReal
  have e1 : ∀ w, M.bel h w * ENNReal.ofReal (2 * lam * bulk E Y L C₀ w) = ENNReal.ofReal (2 * lam) * (M.bel h w * ENNReal.ofReal (bulk E Y L C₀ w)) := fun w => by
    rw [ENNReal.ofReal_mul (by positivity)]; exact mul_left_comm _ _ _
  have e2 : ∀ w, M.bel h w * ENNReal.ofReal (toll E Y L C₀ g n w + lam ^ 2 * (√n + n * g w)) = M.bel h w * ENNReal.ofReal (toll E Y L C₀ g n w) + (M.bel h w * ENNReal.ofReal (lam ^ 2 * √n) + ENNReal.ofReal (lam ^ 2 * n) * (M.bel h w * ENNReal.ofReal (g w))) := fun w => by
    have := T.nn w
    rw [ENNReal.ofReal_add (t0 w) (by positivity), show lam ^ 2 * (√n + n * g w) = lam ^ 2 * √n + lam ^ 2 * n * g w by ring, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_mul (p := lam ^ 2 * n) (by positivity)]; ring
  simp only [e1, e2] at h1
  rw [lintegral_const_mul _ mb, lintegral_add_left mt, lintegral_add_left (b.mul_const _), lintegral_mul_const _ b, M.bel_one, one_mul, lintegral_const_mul _ mg, ← ENNReal.ofReal_toReal (mean_fin T h)] at h1
  have h2 := (mul_le_mul_right (bulk_mean (E := E) (L := L) hY hC₀ h) (ENNReal.ofReal (2 * lam))).trans h1
  rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)] at h2
  have e3 : 2 * lam * a = a ^ 2 / D + (lam ^ 2 * √n + lam ^ 2 * n * γ) := by
    have : lam ^ 2 * √n + lam ^ 2 * n * γ = lam ^ 2 * D := by rw [hD]; ring
    rw [this, hlam]; field_simp; ring
  rw [← ha] at h2
  change ENNReal.ofReal (2 * lam * a) ≤ _ + ENNReal.ofReal (lam ^ 2 * √n + lam ^ 2 * n * γ) at h2
  rw [e3, ENNReal.ofReal_add (by positivity) (by positivity)] at h2
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h2

lemma tells_meas (T : Tells E Y L g) : Measurable (meanTells M g) := (OneLine.mean_meas M (F := fun w _ => ENNReal.ofReal (g w)) (T.meas.ennreal_ofReal.comp measurable_fst)).ennreal_toReal

/-- What isn't known, over the life, by what the best lists show. -/
lemma life_shown (hY : 0 < Y) (hC₀ : C₀.PosSemidef) (hl : Least E M L act) (T : Tells E Y L g) (hS : ∀ C : Matrix k k ℝ, C.PosDef → Under C C₀ → sure (E.bend L) C⁻¹ ≤ S₀) (w) (h : H) (hC : Under (M.C h) C₀) :
    count (E.body L) M (fun _ _ h => ENNReal.ofReal (3 / 4 * sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h ≤
      count (E.body L) M (fun n _ h => ENNReal.ofReal (16 * big E Y L C₀ S₀ ^ 4) * ENNReal.ofReal (bulk E Y L C₀ (M.mean h) ^ 2 / (√((N - n : ℕ) : ℝ) + ((N - n : ℕ) : ℝ) * meanTells M g h))) (run act N) N w h + ENNReal.ofReal (16 * big E Y L C₀ S₀ ^ 4 * sure (E.bend L) (M.C h)⁻¹) := by
  set K := 16 * big E Y L C₀ S₀ ^ 4 with hK
  have K0 : 0 ≤ K := by positivity
  have key := by_potential (E := E) (L := L) (M := M) (C₀ := C₀) hY (f := fun _ _ h => ENNReal.ofReal (3 / 4 * sure (E.bend L) (M.C h)⁻¹)) (g := fun n _ h => ENNReal.ofReal K * ENNReal.ofReal (bulk E Y L C₀ (M.mean h) ^ 2 / (√((N - n : ℕ) : ℝ) + ((N - n : ℕ) : ℝ) * meanTells M g h))) (σ := run act N)
    (Φ := fun n h => (1 / 4 * (N - n : ℕ) + K) * sure (E.bend L) (M.C h)⁻¹) (fun _ h => mul_nonneg (by positivity) (sure_nn h)) (fun n P => (1 / 4 * (N - n : ℕ) + K) * sure (E.bend L) P) (fun _ _ => rfl) N (fun n hn w h hC => ?_) N le_rfl w h hC
  · simpa using key
  rw [mean_scale]
  have h1 := record hY hC₀ hl T (N - 1 - n) h hC (hS _ (M.pos h) hC)
  have e : ((N - 1 - n : ℕ) : ℝ) + 1 = (N - n : ℕ) := by exact_mod_cast (by omega : N - 1 - n + 1 = N - n)
  have e2 : ((N - n : ℕ) : ℝ) = (N - (n + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - n = N - (n + 1) + 1)
  rw [show act (N - 1 - n) h = run act N n h from rfl, e, ← hK] at h1
  set u := run act N n h with hu
  have s0 : 0 ≤ sure (E.bend L) (M.C h)⁻¹ := sure_nn h
  have l0 := left_nn (B := E.body L) (M := M) (g := E.bend L) h u
  have x0 : 0 ≤ bulk E Y L C₀ (M.mean h) ^ 2 / (√((N - n : ℕ) : ℝ) + ((N - n : ℕ) : ℝ) * meanTells M g h) := by
    have : 0 ≤ meanTells M g h := ENNReal.toReal_nonneg
    positivity
  rw [← ENNReal.ofReal_mul K0, ← ENNReal.ofReal_add (by positivity) (mul_nonneg (by positivity) l0), ← ENNReal.ofReal_add (mul_nonneg K0 x0) (mul_nonneg (by positivity) s0)]
  refine ENNReal.ofReal_le_ofReal ?_
  generalize bulk E Y L C₀ (M.mean h) ^ 2 / (√((N - n : ℕ) : ℝ) + ((N - n : ℕ) : ℝ) * meanTells M g h) = X at h1 x0 ⊢
  rw [e2] at h1 ⊢
  linarith

/-- **The order, by what the best lists show.** Any linear body, any kicks, any `g` with `g(w) |y|²` no more than what the best list for `w` tells along `y`. The agent isn't told `g`. -/
theorem by_shown (hY : 0 < Y) (ha : ∀ n, Measurable (act n)) (hl : Least E M L act) (T : Tells E Y L g) (N : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (48 * big E Y L (M.C h) (sure (E.bend L) (M.C h)⁻¹) ^ 4) * (ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹) + ∑ n ∈ range N, ∫⁻ w, M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g (n + 1) w)) := by
  have hC₀ := (M.pos h).posSemidef
  have hσ : ∀ n, Measurable (run act N n) := fun n => ha _
  have b := M.bel_meas h
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  set U := unknown (E.body L) M (E.bend L) (run act N) N h with hU
  set s := sure (E.bend L) (M.C h)⁻¹ with hs
  have s0 : 0 ≤ s := sure_nn h
  set K := 16 * big E Y L (M.C h) s ^ 4 with hK
  have K0 : 0 ≤ K := by positivity
  have hS : ∀ C : Matrix k k ℝ, C.PosDef → Under C (M.C h) → sure (E.bend L) C⁻¹ ≤ s := fun C hC hu => by
    rw [hs, PricedEpisodes.doubt, PricedEpisodes.doubt, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit)]
    exact mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => hu _) (by norm_num)
  have m3 : Measurable fun w => M.bel h w * count (E.body L) M (fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h := b.mul ((count_meas (E.body L) M (f := fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (fun _ => sure_meas) hσ N).comp mh)
  set f : ℕ → (k → ℝ) → H → ℝ≥0∞ := fun n _ h' => ENNReal.ofReal K * ENNReal.ofReal (bulk E Y L (M.C h) (M.mean h') ^ 2 / (√((N - n : ℕ) : ℝ) + ((N - n : ℕ) : ℝ) * meanTells M g h')) with hf
  have mf : ∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2 := fun n =>
    (((((bulk_meas.comp M.mmean).pow_const 2).div (((tells_meas T).const_mul _).const_add _)).ennreal_ofReal.const_mul _).comp measurable_snd)
  set φ : ℕ → (k → ℝ) → ℝ≥0∞ := fun n w => ENNReal.ofReal K * ENNReal.ofReal (toll E Y L (M.C h) g ((N - n : ℕ) : ℝ) w) with hφ
  have mφ : ∀ n, Measurable (φ n) := fun n => (toll_meas T _).ennreal_ofReal.const_mul _
  have u1 : ENNReal.ofReal (3 / 4) * U ≤ ENNReal.ofReal K * (∑ n ∈ range N, ∫⁻ w, M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g (n + 1) w)) + ENNReal.ofReal (K * s) := by
    have h1 := lintegral_mono (μ := volume) fun w => mul_le_mul_right (life_shown (N := N) hY hC₀ hl T hS w h fun _ => le_rfl) (M.bel h w)
    simp only [mul_add] at h1
    have m2 : Measurable fun w => M.bel h w * count (E.body L) M f (run act N) N w h := b.mul ((count_meas (E.body L) M mf hσ N).comp mh)
    rw [lintegral_add_left m2, lintegral_mul_const _ b, M.bel_one, one_mul] at h1
    have e1 : ∫⁻ w, M.bel h w * count (E.body L) M (fun _ _ h => ENNReal.ofReal (3 / 4 * sure (E.bend L) (M.C h)⁻¹)) (run act N) N w h = ENNReal.ofReal (3 / 4) * U := by
      simp only [ENNReal.ofReal_mul (show (0 : ℝ) ≤ 3 / 4 by norm_num)]
      rw [count_mul (E.body L) M (f := fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (fun _ => sure_meas) hσ, hU, unknown, ← lintegral_const_mul _ m3]
      exact lintegral_congr fun w => mul_left_comm _ _ _
    rw [e1] at h1
    refine h1.trans (add_le_add ?_ le_rfl)
    -- episodes that have no turn left don't count
    have h2 := count_le (E.body L) M hY (f := fun n w h' => if n < N then f n w h' else 0) (g := fun n w _ => φ n w) (fun n => by split_ifs; exacts [mf n, measurable_const]) (fun n => (mφ n).comp measurable_fst) hσ (fun n h' => ?_) N h
    · have e3 : count (E.body L) M f (run act N) N = count (E.body L) M (fun n w h' => if n < N then f n w h' else 0) (run act N) N := by
        have : ∀ n ≤ N, count (E.body L) M f (run act N) n = count (E.body L) M (fun n w h' => if n < N then f n w h' else 0) (run act N) n := fun n => by
          induction n with
          | zero => exact fun _ => rfl
          | succ n ih => intro hn; funext w h'; simp only [count, ih (by omega)]; rw [ite_eq_left (by omega : n < N)]
        exact this N le_rfl
      rw [e3]
      refine h2.trans ?_
      rw [count_world (E := E) (L := L) (M := M) hY φ]
      simp only [mul_sum]
      have mm : ∀ n, Measurable fun w => M.bel h w * φ n w := fun n => b.mul (mφ n)
      rw [lintegral_finsetSum _ fun n _ => mm n, ← sum_range_reflect]
      refine sum_le_sum fun n hn => ?_
      have := mem_range.1 hn
      have e4 : ((N - (N - 1 - n) : ℕ) : ℝ) = n + 1 := by exact_mod_cast (by omega : N - (N - 1 - n) = n + 1)
      simp only [hφ, e4, mul_left_comm (M.bel h _)]
      have mt : Measurable fun w => M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g ((n : ℝ) + 1) w) := b.mul (toll_meas T _).ennreal_ofReal
      rw [lintegral_const_mul _ mt]
    · split_ifs with hn
      · have mt : Measurable fun w => M.bel h' w * ENNReal.ofReal (toll E Y L (M.C h) g ((N - n : ℕ) : ℝ) w) := (M.bel_meas h').mul (toll_meas T _).ennreal_ofReal
        simp only [hf, hφ, mul_left_comm (M.bel h' _)]
        rw [lintegral_const_mul _ ((M.bel_meas h').mul_const _), lintegral_const_mul _ mt, lintegral_mul_const _ (M.bel_meas h'), M.bel_one, one_mul]
        exact mul_le_mul_right (toll_mean hY hC₀ T (by exact_mod_cast (by omega : 0 < N - n)) h') _
      · simp
  have g1 : given (E.body L) M (E.peak L) (run act N) N h ≤ ENNReal.ofReal (5 / 4) * U := by
    have h1 := lintegral_mono (μ := volume) fun w => mul_le_mul_right (life_given (N := N) hY hl w h) (M.bel h w)
    refine h1.trans (le_of_eq ?_)
    rw [count_mul (E.body L) M (f := fun _ _ h => ENNReal.ofReal (sure (E.bend L) (M.C h)⁻¹)) (fun _ => sure_meas) hσ, hU, unknown, ← lintegral_const_mul _ m3]
    exact lintegral_congr fun w => mul_left_comm _ _ _
  have v1 := lose_split (M := M) (N := N) (E.bends (L := L)) hY hσ h
  have v2 : ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal 3 * (ENNReal.ofReal (3 / 4) * U) := by
    refine v1.trans ((add_le_add g1 le_rfl).trans (le_of_eq ?_))
    rw [← add_mul, ← mul_assoc, ← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_mul (by norm_num)]; norm_num
  refine v2.trans ((mul_le_mul_right u1 _).trans (le_of_eq ?_))
  rw [show 48 * big E Y L (M.C h) s ^ 4 = 3 * K by rw [hK]; ring, ENNReal.ofReal_mul (p := 3) (by norm_num), ENNReal.ofReal_mul (p := K) K0]; ring
end Master
end Part10

section Part11
/-! ### No agent does better than a test lets it -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
open ByDoneChance (then_known left_open count_done left_less left_nn known_pos)
local notation "sure" => PricedEpisodes.doubt

section Floor
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y} {σ : ℕ → H → α → ℝ}

/-- What the test `z` bends by. -/
noncomputable def stake (E : Linear k α O) (L : ℕ) (z : α → k → ℝ) : ℝ := ∑ i, E.bend L i ⬝ᵥ z i
/-- What `P` knows along the test. -/
noncomputable def along (P : Matrix k k ℝ) (z : α → k → ℝ) : ℝ := ∑ i, z i ⬝ᵥ P *ᵥ z i
/-- What the best list for `w` tells along the test. -/
noncomputable def given_by (E : Linear k α O) (Y : ℝ) (L : ℕ) (w : k → ℝ) (z : α → k → ℝ) : ℝ := ∑ i, shows E Y L (E.best L w) (z i)

lemma stake_le {P : Matrix k k ℝ} (hP : P.PosDef) (z : α → k → ℝ) (t : ℝ) : t * stake E L z - 1 / 2 * t ^ 2 * along P z ≤ sure (E.bend L) P := by
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => inv_form_ge hP (E.bend L i) (t • z i)
  simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul] at h1
  rw [sum_sub_distrib] at h1
  have e1 : ∑ i, 2 * (t * (E.bend L i ⬝ᵥ z i)) = 2 * (t * stake E L z) := by rw [stake, mul_sum, mul_sum]
  have e2 : ∑ i, t * (t * (z i ⬝ᵥ P *ᵥ z i)) = t ^ 2 * along P z := by rw [along, mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e1, e2] at h1
  rw [PricedEpisodes.doubt]; linarith

/-- **A test, in one world**, any agent: `t m` how hard is asked when `m` episodes are left. -/
lemma probed (hY : 0 < Y) (w : k → ℝ) (z : α → k → ℝ) (t : ℕ → ℝ) (ht : (∑ m ∈ range N, t m ^ 2) * (2 * reach E Y L * ∑ i, z i ⬝ᵥ z i) ≤ 1) (n) (hn : n ≤ N) : ∀ h : H,
    ENNReal.ofReal (∑ m ∈ range n, (t m * stake E L z - 1 / 2 * t m ^ 2 * (along (M.C h)⁻¹ z + 2 * (n - 1 - m : ℕ) * given_by E Y L w z))) ≤ count (E.body L) M (owes (E.body L) M (E.peak L) (E.bend L) 1 σ) σ n w h := by
  induction n with
  | zero => intro h; simp
  | succ n ih =>
    intro h
    set u := σ n h with hu
    set X : O → ℝ := fun o => ∑ m ∈ range n, (t m * stake E L z - 1 / 2 * t m ^ 2 * (along ((M.C h)⁻¹ + (E.body L).told Y L u o) z + 2 * (n - 1 - m : ℕ) * given_by E Y L w z)) with hX
    have P0 := (M.pos h).inv
    have l0 : 0 ≤ 1 * (E.peak L w - (E.body L).pay w u) + sure (E.bend L) (M.C h)⁻¹ := add_nonneg (mul_nonneg zero_le_one (sub_nonneg.2 (E.bends.up _ _))) (sure_nn h)
    have h1 : ∀ o, ENNReal.ofReal (X o) ≤ (E.body L).tell M (count (E.body L) M (owes (E.body L) M (E.peak L) (E.bend L) 1 σ) σ n) u o L w h := fun o => by
      rw [← tell_same (E.body L) M hY u o (ENNReal.ofReal (X o)) L w h]
      refine tell_goes (E.body L) M u o L w h fun h' g' => ?_
      have := ih (by omega) h'
      rwa [goes_told (E.body L) M hY _ _ _ _ _ g'] at this
    have h2 : ENNReal.ofReal (∑ o, E.p o * X o) ≤ ∑ o, ENNReal.ofReal ((E.body L).p u o) * (E.body L).tell M (count (E.body L) M (owes (E.body L) M (E.peak L) (E.bend L) 1 σ) σ n) u o L w h := by
      refine (Finset.le_sum_of_subadditive ENNReal.ofReal ENNReal.ofReal_zero.le (fun _ _ => ENNReal.ofReal_add_le) _ _).trans (sum_le_sum fun o _ => ?_)
      rw [ENNReal.ofReal_mul (E.nn o)]
      exact mul_le_mul_right (h1 o) _
    simp only [count]
    refine le_trans ?_ (add_le_add (le_refl (owes (E.body L) M (E.peak L) (E.bend L) 1 σ n w h)) h2)
    rw [owes, ← hu]
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
    -- the mean over the courses
    set γ := given_by E Y L w z with hγ
    set q := (E.best L w - u) ⬝ᵥ E.H *ᵥ (E.best L w - u) with hq
    set S := ∑ i, z i ⬝ᵥ z i with hS
    have q0 : 0 ≤ q := form_nonneg E.pos _
    have S0 : 0 ≤ S := sum_nonneg fun _ _ => self_nonneg' _
    have r0 := reach_nn (E := E) (Y := Y) (L := L)
    have h3 : ∑ i, shows E Y L u (z i) ≤ 2 * γ + 2 * reach E Y L * S * q := by
      have := sum_le_sum fun i (_ : i ∈ univ) => shows_near (E := E) (Y := Y) (L := L) (E.best L w) u (z i)
      rw [sum_add_distrib, ← mul_sum, ← sum_mul, ← mul_sum] at this
      have e : (u - E.best L w) ⬝ᵥ E.H *ᵥ (u - E.best L w) = q := by rw [hq, ← neg_sub u, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg]
      rwa [e] at this
    have h4 : E.peak L w - (E.body L).pay w u = 1 / 2 * q := by
      rw [E.loses_square, hq, ← neg_sub u, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg]
    have e1 : ∑ o, E.p o * X o = ∑ m ∈ range n, (t m * stake E L z - 1 / 2 * t m ^ 2 * (along (M.C h)⁻¹ z + ∑ i, shows E Y L u (z i) + 2 * (n - 1 - m : ℕ) * γ)) := by
      have a1 : ∀ o, along ((M.C h)⁻¹ + (E.body L).told Y L u o) z = along (M.C h)⁻¹ z + ∑ i, z i ⬝ᵥ (E.body L).told Y L u o *ᵥ z i := fun o => by simp only [along, add_mulVec, dotProduct_add, sum_add_distrib]
      have a2 : ∑ i, shows E Y L u (z i) = ∑ o, E.p o * ∑ i, z i ⬝ᵥ (E.body L).told Y L u o *ᵥ z i := by simp only [shows]; rw [sum_comm]; simp only [mul_sum]
      simp only [hX, a1, mul_sum]
      rw [sum_comm]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [a2]
      generalize along (M.C h)⁻¹ z = a
      have a3 : ∀ o, E.p o * (t m * stake E L z - 1 / 2 * t m ^ 2 * (a + ∑ i, z i ⬝ᵥ (E.body L).told Y L u o *ᵥ z i + 2 * (n - 1 - m : ℕ) * γ)) = E.p o * (t m * stake E L z - 1 / 2 * t m ^ 2 * (a + 2 * (n - 1 - m : ℕ) * γ)) - 1 / 2 * t m ^ 2 * (E.p o * ∑ i, z i ⬝ᵥ (E.body L).told Y L u o *ᵥ z i) := fun o => by ring
      simp only [a3]
      rw [sum_sub_distrib, ← sum_mul, E.one, ← mul_sum]; ring
    rw [e1, sum_range_succ]
    have h5 := stake_le (E := E) (L := L) P0 z (t n)
    have h6 : ∀ m ∈ range n, t m * stake E L z - 1 / 2 * t m ^ 2 * (along (M.C h)⁻¹ z + 2 * (n + 1 - 1 - m : ℕ) * γ) ≤ (t m * stake E L z - 1 / 2 * t m ^ 2 * (along (M.C h)⁻¹ z + ∑ i, shows E Y L u (z i) + 2 * (n - 1 - m : ℕ) * γ)) + t m ^ 2 * (reach E Y L * S * q) := fun m hm => by
      have e : ((n + 1 - 1 - m : ℕ) : ℝ) = (n - 1 - m : ℕ) + 1 := by have := mem_range.1 hm; exact_mod_cast (by omega : n + 1 - 1 - m = n - 1 - m + 1)
      rw [e]
      have := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ 1 / 2 * t m ^ 2)
      linarith
    have h7 := sum_le_sum h6
    rw [sum_add_distrib, ← sum_mul] at h7
    have h8 : ((n + 1 - 1 - n : ℕ) : ℝ) = 0 := by simp
    have h9 : ∑ m ∈ range n, t m ^ 2 ≤ ∑ m ∈ range N, t m ^ 2 := sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (by omega)) fun _ _ _ => sq_nonneg _
    have h10 := mul_le_mul_of_nonneg_right h9 (by positivity : 0 ≤ reach E Y L * S * q)
    have h11 := mul_le_mul_of_nonneg_right ht (by positivity : 0 ≤ 1 / 2 * q)
    rw [h8, h4]
    linarith

/-- **What any agent loses at least**, in any linear body with any kicks: a test for each world. -/
theorem by_probe (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) (z : (k → ℝ) → α → k → ℝ) (t : (k → ℝ) → ℕ → ℝ) (ht : ∀ w, (∑ m ∈ range N, t w m ^ 2) * (2 * reach E Y L * ∑ i, z w i ⬝ᵥ z w i) ≤ 1) (h : H) :
    ∫⁻ w, M.bel h w * ENNReal.ofReal (∑ m ∈ range N, (t w m * stake E L (z w) - 1 / 2 * t w m ^ 2 * (along (M.C h)⁻¹ (z w) + 2 * (N - 1 - m : ℕ) * given_by E Y L w (z w)))) ≤ 2 * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  have h1 := (lintegral_mono (μ := volume) fun w => mul_le_mul_right (probed (M := M) (σ := σ) hY w (z w) (t w) (ht w) N le_rfl h) (M.bel h w)).trans (owes_all (E.bends (L := L)) hY zero_le_one hσ N h)
  rwa [show ENNReal.ofReal (1 + 1) = 2 by norm_num] at h1

lemma given_nn (w z) : 0 ≤ given_by E Y L w z := sum_nonneg fun _ _ => shows_nn _ _
lemma along_nn {P : Matrix k k ℝ} (hP : P.PosDef) (z : α → k → ℝ) : 0 ≤ along P z := sum_nonneg fun _ _ => form_nonneg hP _

/-- **The root.** In the worlds `Ω` there is a test of which the best list tells no more than `G / √N`. -/
theorem floor_root (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) (hN : 0 < N) (h : H) (z : (k → ℝ) → α → k → ℝ) {Ω : Set (k → ℝ)} (hΩ : MeasurableSet Ω) {β A G Z : ℝ} (hβ : 0 < β) (hA : 0 ≤ A) (hG : 0 ≤ G) (hZ : 0 ≤ Z)
    (h1 : ∀ w ∈ Ω, β ≤ stake E L (z w)) (h2 : ∀ w ∈ Ω, along (M.C h)⁻¹ (z w) ≤ A) (h3 : ∀ w ∈ Ω, √(N : ℝ) * given_by E Y L w (z w) ≤ G) (h4 : ∀ w ∈ Ω, 2 * reach E Y L * ∑ i, z w i ⬝ᵥ z w i ≤ Z) :
    ENNReal.ofReal (β ^ 2 / (4 * (β ^ 2 + Z + A + 2 * G)) * √(N : ℝ)) * ∫⁻ w in Ω, M.bel h w ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  classical
  set Dn := β ^ 2 + Z + A + 2 * G with hDn
  have D0 : 0 < Dn := by positivity
  have n1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have rn : 1 ≤ √(N : ℝ) := Real.one_le_sqrt.2 n1
  have r0 : 0 < √(N : ℝ) := by linarith
  have r2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt (by linarith)
  set τ := β / Dn with hτ
  have t0 : 0 < τ := by positivity
  set t : (k → ℝ) → ℕ → ℝ := fun w _ => if w ∈ Ω then τ / √(N : ℝ) else 0 with ht
  have hsum : N * (τ / √(N : ℝ)) ^ 2 = τ ^ 2 := by rw [div_pow, r2]; field_simp
  have key := by_probe (M := M) (E := E) (L := L) (N := N) hY hσ z t (fun w => ?_) h
  · have low : ∀ w, Ω.indicator (fun w => ENNReal.ofReal (β ^ 2 / (2 * Dn) * √(N : ℝ)) * M.bel h w) w ≤ M.bel h w * ENNReal.ofReal (∑ m ∈ range N, (t w m * stake E L (z w) - 1 / 2 * t w m ^ 2 * (along (M.C h)⁻¹ (z w) + 2 * (N - 1 - m : ℕ) * given_by E Y L w (z w)))) := fun w => by
      by_cases hw : w ∈ Ω
      · rw [Set.indicator_of_mem hw, mul_comm]
        refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
        simp only [ht, hw, ite_true]
        have g0 := given_nn (E := E) (Y := Y) (L := L) w (z w)
        have a1 : ∀ m ∈ range N, τ / √(N : ℝ) * β - 1 / 2 * (τ / √(N : ℝ)) ^ 2 * (A + 2 * (√(N : ℝ) * G)) ≤ τ / √(N : ℝ) * stake E L (z w) - 1 / 2 * (τ / √(N : ℝ)) ^ 2 * (along (M.C h)⁻¹ (z w) + 2 * (N - 1 - m : ℕ) * given_by E Y L w (z w)) := fun m _ => by
          have b1 : ((N - 1 - m : ℕ) : ℝ) ≤ √(N : ℝ) * √(N : ℝ) := by rw [← sq, r2]; exact_mod_cast (by omega : N - 1 - m ≤ N)
          have b2 := mul_le_mul_of_nonneg_right b1 g0
          have b3 := mul_le_mul_of_nonneg_left (h3 w hw) r0.le
          have b4 := mul_le_mul_of_nonneg_left (h1 w hw) (by positivity : 0 ≤ τ / √(N : ℝ))
          have b5 : along (M.C h)⁻¹ (z w) + 2 * (N - 1 - m : ℕ) * given_by E Y L w (z w) ≤ A + 2 * (√(N : ℝ) * G) := by have := h2 w hw; linarith
          have b6 := mul_le_mul_of_nonneg_left b5 (by positivity : 0 ≤ 1 / 2 * (τ / √(N : ℝ)) ^ 2)
          linarith
        have a2 := card_nsmul_le_sum _ _ _ a1
        rw [card_range, nsmul_eq_mul] at a2
        refine le_trans ?_ a2
        have e1 : (N : ℝ) * (τ / √(N : ℝ) * β - 1 / 2 * (τ / √(N : ℝ)) ^ 2 * (A + 2 * (√(N : ℝ) * G))) = √(N : ℝ) * (τ * β) - 1 / 2 * τ ^ 2 * (A + 2 * (√(N : ℝ) * G)) := by
          have : (N : ℝ) * (τ / √(N : ℝ) * β) = √(N : ℝ) * (τ * β) := by nth_rewrite 1 [← r2]; field_simp
          rw [mul_sub, this, ← hsum]; ring
        rw [e1]
        have e2 : τ * Dn = β := by rw [hτ]; field_simp
        have e3 : β ^ 2 / (2 * Dn) = 1 / 2 * (τ * β) := by rw [hτ]; field_simp
        have c1 : A ≤ √(N : ℝ) * A := le_mul_of_one_le_left hA rn
        have c2 : τ * (A + 2 * G) ≤ β := by rw [← e2]; exact mul_le_mul_of_nonneg_left (by rw [hDn]; nlinarith [sq_nonneg β]) t0.le
        have c3 := mul_le_mul_of_nonneg_left c1 (by positivity : 0 ≤ 1 / 2 * τ ^ 2)
        have c4 := mul_le_mul_of_nonneg_left c2 (by positivity : 0 ≤ 1 / 2 * τ * √(N : ℝ))
        rw [e3]; linarith
      · rw [Set.indicator_of_notMem hw]; exact zero_le
    have h5 := (lintegral_mono (μ := volume) low).trans key
    rw [lintegral_indicator hΩ, lintegral_const_mul _ (M.bel_meas h)] at h5
    have h6 := mul_le_mul_right h5 (ENNReal.ofReal (1 / 2))
    rw [← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (by norm_num), show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by norm_num), show (1 / 2 : ℝ) * 2 = 1 by norm_num, ENNReal.ofReal_one, one_mul] at h6
    refine le_trans (le_of_eq ?_) h6
    congr 2; field_simp; ring
  · by_cases hw : w ∈ Ω
    · simp only [ht, hw, ite_true]
      rw [sum_const, card_range, nsmul_eq_mul, hsum]
      have c1 := mul_le_mul_of_nonneg_left (h4 w hw) (sq_nonneg τ)
      have c2 : τ ^ 2 * Z ≤ 1 := by
        rw [hτ, div_pow, div_mul_eq_mul_div, div_le_one (by positivity)]
        have : β ^ 2 ≤ Dn := by rw [hDn]; linarith
        have : Z ≤ Dn := by rw [hDn]; nlinarith [sq_nonneg β]
        rw [sq Dn]; exact mul_le_mul (by assumption) this hZ D0.le
      linarith
    · simp [ht, hw]

/-- **Any agent, any linear body, any kicks: at least a log.** `H_N` is `1 + 1/2 + … + 1/N`. -/
theorem floor_log (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) (h : H) :
    ENNReal.ofReal (∑ m ∈ range N, 1 / (m + 1 : ℝ)) * ∫⁻ w, M.bel h w * ENNReal.ofReal (stake E L (E.bend L) ^ 2 / (4 * (1 + stake E L (E.bend L) ^ 2 + 4 * (reach E Y L * stake E L (E.bend L)) + along (M.C h)⁻¹ (E.bend L) + 2 * given_by E Y L w (E.bend L)))) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  set β := stake E L (E.bend L) with hβ
  have β0 : 0 ≤ β := sum_nonneg fun _ _ => self_nonneg' _
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  have a0 := along_nn (M.pos h).inv (E.bend L)
  set A := along (M.C h)⁻¹ (E.bend L)
  set Dn : (k → ℝ) → ℝ := fun w => 1 + β ^ 2 + 4 * (reach E Y L * β) + A + 2 * given_by E Y L w (E.bend L) with hDn
  have g0 : ∀ w, 0 ≤ given_by E Y L w (E.bend L) := fun w => given_nn _ _
  have D0 : ∀ w, 0 < Dn w := fun w => by have := g0 w; simp only [hDn]; positivity
  have sq2 : ∀ N : ℕ, ∑ m ∈ range N, (1 / ((m + 1 : ℕ) : ℝ)) ^ 2 ≤ 2 - 1 / (N : ℝ) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      rcases Nat.eq_zero_or_pos N with rfl | hN
      · norm_num
      · have n0 : (0 : ℝ) < N := by exact_mod_cast hN
        have : (1 / ((N + 1 : ℕ) : ℝ)) ^ 2 ≤ 1 / (N : ℝ) - 1 / ((N + 1 : ℕ) : ℝ) := by
          push_cast
          rw [div_pow, one_pow, div_sub_div _ _ n0.ne' (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith
        linarith
  have flip : ∀ f : ℝ → ℝ, ∑ m ∈ range N, f ((N - m : ℕ) : ℝ) = ∑ m ∈ range N, f ((m + 1 : ℕ) : ℝ) := fun f => by
    rw [← sum_range_reflect]
    refine Finset.sum_congr rfl fun n hn => ?_
    have := mem_range.1 hn
    rw [show N - (N - 1 - n) = n + 1 by omega]
  have key := by_probe (M := M) (E := E) (L := L) (N := N) hY hσ (fun _ => E.bend L) (fun w m => β / Dn w * (1 / ((N - m : ℕ) : ℝ))) (fun w => ?_) h
  · have low : ∀ w, M.bel h w * (ENNReal.ofReal (2 * ∑ m ∈ range N, 1 / (m + 1 : ℝ)) * ENNReal.ofReal (β ^ 2 / (4 * Dn w))) ≤ M.bel h w * ENNReal.ofReal (∑ m ∈ range N, (β / Dn w * (1 / ((N - m : ℕ) : ℝ)) * stake E L (E.bend L) - 1 / 2 * (β / Dn w * (1 / ((N - m : ℕ) : ℝ))) ^ 2 * (along (M.C h)⁻¹ (E.bend L) + 2 * (N - 1 - m : ℕ) * given_by E Y L w (E.bend L)))) := fun w => by
      refine mul_le_mul_right ?_ _
      rw [← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have D1 := D0 w
      have g1 := g0 w
      set τ := β / Dn w with hτ
      have t0 : 0 ≤ τ := by positivity
      have e2 : τ * Dn w = β := by rw [hτ]; field_simp
      have e3 : β ^ 2 / (4 * Dn w) = 1 / 4 * (τ * β) := by rw [hτ]; field_simp
      have c2 : τ * (A + 2 * given_by E Y L w (E.bend L)) ≤ β := by rw [← e2]; exact mul_le_mul_of_nonneg_left (by simp only [hDn]; nlinarith [sq_nonneg β, mul_nonneg r0 β0]) t0
      have e4 : 2 * ∑ m ∈ range N, 1 / (m + 1 : ℝ) = 2 * ∑ m ∈ range N, 1 / ((N - m : ℕ) : ℝ) := by
        rw [flip fun x => 1 / x]; simp
      rw [e4, e3, mul_sum, sum_mul]
      refine sum_le_sum fun m hm => ?_
      have hm := mem_range.1 hm
      have p1 : (1 : ℝ) ≤ ((N - m : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ N - m)
      have e5 : ((N - 1 - m : ℕ) : ℝ) ≤ ((N - m : ℕ) : ℝ) := by exact_mod_cast (by omega : N - 1 - m ≤ N - m)
      set x := 1 / ((N - m : ℕ) : ℝ) with hx
      have x0 : 0 < x := by positivity
      have x1 : x ≤ 1 := by rw [hx, div_le_one (by linarith)]; exact p1
      have x2 : x * ((N - m : ℕ) : ℝ) = 1 := by rw [hx]; field_simp
      have b1 : x * (A + 2 * (N - 1 - m : ℕ) * given_by E Y L w (E.bend L)) ≤ A + 2 * given_by E Y L w (E.bend L) := by
        have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left e5 x0.le) g1
        rw [x2] at this
        have := mul_le_mul_of_nonneg_right x1 a0
        linarith
      have b2 := mul_le_mul_of_nonneg_left (b1) (by positivity : 0 ≤ 1 / 2 * τ ^ 2 * x)
      have b3 := mul_le_mul_of_nonneg_left c2 (by positivity : 0 ≤ 1 / 2 * τ * x)
      rw [← hβ]
      linarith
    have h5 := (lintegral_mono (μ := volume) low).trans key
    have mD : Measurable fun w => ENNReal.ofReal (β ^ 2 / (4 * Dn w)) := by
      have mb : Measurable fun w => E.best L w := meas_mulVec measurable_const ((meas_mulVec measurable_const measurable_id).sub measurable_const)
      have mg : Measurable fun w => given_by E Y L w (E.bend L) := by
        unfold given_by shows
        refine Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun o _ => ?_
        simp only [told_form]
        refine ((Finset.measurable_sum _ fun l _ => ?_).const_mul _).const_mul _
        have mk : Measurable fun w => (E.body L).key l (E.best L w) o := measurable_const.add (meas_mulVec measurable_const mb)
        exact (meas_dot mk measurable_const).pow_const 2
      exact (measurable_const.div (((mg.const_mul _).const_add _).const_mul _)).ennreal_ofReal
    have mm : Measurable fun w => M.bel h w * ENNReal.ofReal (β ^ 2 / (4 * Dn w)) := (M.bel_meas h).mul mD
    simp only [mul_left_comm (M.bel h _)] at h5
    rw [lintegral_const_mul _ mm, ENNReal.ofReal_mul (by norm_num), show ENNReal.ofReal 2 = 2 by norm_num, mul_assoc] at h5
    exact (ENNReal.mul_le_mul_iff_right (by norm_num) (by norm_num)).1 h5
  · have D1 := D0 w
    simp only [mul_pow]
    rw [← mul_sum, flip fun x => (1 / x) ^ 2]
    have h1 := sq2 N
    have h2 : ∑ m ∈ range N, (1 / ((m + 1 : ℕ) : ℝ)) ^ 2 ≤ 2 := h1.trans (sub_le_self _ (by positivity))
    change (β / Dn w) ^ 2 * _ * (2 * reach E Y L * β) ≤ 1
    have h3 : (β / Dn w) ^ 2 * (4 * (reach E Y L * β)) ≤ 1 := by
      have g1 := g0 w
      have p0 : 0 ≤ reach E Y L * β := by positivity
      rw [div_pow, div_mul_eq_mul_div, div_le_one (by positivity), sq (Dn w)]
      exact mul_le_mul (by simp only [hDn]; linarith) (by simp only [hDn]; nlinarith [sq_nonneg β]) (by positivity) D1.le
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (β / Dn w) ^ 2 * (2 * (reach E Y L * β)))
    linarith
end Floor
end Part11

section Part12
/-! ### Strips -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes

section Strip
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- What is no more along one axis, wherever one stands, is no more at all. -/
lemma by_axis (j : k) {F G : (k → ℝ) → ℝ≥0∞} (hF : Measurable F) (hG : Measurable G) (h : ∀ x, ∫⁻ t, F (Function.update x j t) ≤ ∫⁻ t, G (Function.update x j t)) : ∫⁻ w, F w ≤ ∫⁻ w, G w := by
  have h1 := lintegral_eq_lmarginal_univ (μ := fun _ : k => (volume : Measure ℝ)) (f := F) (0 : k → ℝ)
  have h2 := lintegral_eq_lmarginal_univ (μ := fun _ : k => (volume : Measure ℝ)) (f := G) (0 : k → ℝ)
  rw [lmarginal_erase' _ hF (mem_univ j)] at h1
  rw [lmarginal_erase' _ hG (mem_univ j)] at h2
  exact h1.le.trans ((lmarginal_mono h _).trans h2.ge)

lemma up_dot (f x : k → ℝ) (j : k) (t : ℝ) : f ⬝ᵥ Function.update x j t = f j * t + ∑ i ∈ univ.erase j, f i * x i := by
  rw [dotProduct, ← add_sum_erase _ _ (mem_univ j), Function.update_self]
  congr 1
  exact Finset.sum_congr rfl fun i hi => by rw [Function.update_of_ne (ne_of_mem_erase hi)]

lemma up_self (x : k → ℝ) (j : k) (t : ℝ) : Function.update x j t ⬝ᵥ Function.update x j t = t ^ 2 + ∑ i ∈ univ.erase j, x i ^ 2 := by
  rw [dotProduct, ← add_sum_erase _ _ (mem_univ j), Function.update_self, sq]
  congr 1
  exact Finset.sum_congr rfl fun i hi => by rw [Function.update_of_ne (ne_of_mem_erase hi), sq]

/-- A normal weight round nought. -/
noncomputable def bell (lam : ℝ) (w : k → ℝ) : ℝ := Real.exp (-lam * (w ⬝ᵥ w))

lemma bell_meas (lam : ℝ) : Measurable (bell lam : (k → ℝ) → ℝ) := ((meas_dot measurable_id measurable_id).const_mul _).exp

lemma bell_fin {lam : ℝ} (hl : 0 < lam) : ∫⁻ w : k → ℝ, ENNReal.ofReal (bell lam w) < ⊤ := by
  have hP : ((1 / (2 * lam)) • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul (by positivity)
  obtain ⟨h1, _⟩ := Belief.normalVec_integral hP (0 : k → ℝ)
  set c := (√(2 * Real.pi) ^ Fintype.card k * √((1 / (2 * lam)) • (1 : Matrix k k ℝ)).det)⁻¹ with hc
  have c0 : 0 < c := by have := hP.det_pos; positivity
  have e : ∀ w : k → ℝ, bell lam w = c⁻¹ * Belief.normalVec ((1 / (2 * lam)) • (1 : Matrix k k ℝ)) 0 w := fun w => by
    have hi : ((1 / (2 * lam)) • (1 : Matrix k k ℝ))⁻¹ = (2 * lam) • (1 : Matrix k k ℝ) := by
      refine Matrix.inv_eq_right_inv ?_
      rw [smul_mul_smul_comm, Matrix.one_mul, show 1 / (2 * lam) * (2 * lam) = 1 by field_simp, one_smul]
    rw [Belief.normalVec, ← hc, Belief.energy, hi, sub_zero, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, bell, ← mul_assoc, inv_mul_cancel₀ c0.ne', one_mul]
    congr 1; ring
  simp only [e]
  exact (h1.const_mul _).lintegral_lt_top

lemma line_int {b : ℝ} (hb : b ≠ 0) (d : ℝ) : ∫⁻ t : ℝ, ENNReal.ofReal ((1 + (b * t + d) ^ 2)⁻¹) = ENNReal.ofReal (Real.pi / |b|) := by
  have i1 : Integrable fun t : ℝ => (1 + (b * t + d) ^ 2)⁻¹ := (integrable_inv_one_add_sq.comp_add_right d).comp_mul_left' hb
  rw [← ofReal_integral_eq_lintegral_ofReal i1 (Filter.Eventually.of_forall fun t => by positivity)]
  congr 1
  rw [Measure.integral_comp_mul_left (fun x => (1 + (x + d) ^ 2)⁻¹) b, integral_add_right_eq_self (fun x : ℝ => (1 + x ^ 2)⁻¹) d, integral_univ_inv_one_add_sq, smul_eq_mul, abs_inv]
  field_simp

/-- `n` to the three quarters. -/
noncomputable def threeq (n : ℝ) : ℝ := √n * √√n

/-- A strip about `f · w = 0`, weighed. -/
lemma strip_up {f : k → ℝ} (hf : f ≠ 0) {lam : ℝ} (hl : 0 < lam) : ∃ J : ℝ, 0 < J ∧ ∀ n : ℝ, 0 < n → ∫⁻ w : k → ℝ, ENNReal.ofReal (bell lam w / (√n + n * (f ⬝ᵥ w) ^ 2)) ≤ ENNReal.ofReal (J / threeq n) := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hf
  have fj : 0 < |f j| := abs_pos.2 hj
  set I := (∫⁻ w : k → ℝ, ENNReal.ofReal (bell lam w)).toReal with hI
  have I0 : 0 ≤ I := ENNReal.toReal_nonneg
  have pi0 := Real.pi_pos
  refine ⟨Real.pi * Real.exp lam / |f j| * (I + 1), by positivity, fun n hn => ?_⟩
  have rn := Real.sqrt_pos.2 hn
  have rrn := Real.sqrt_pos.2 rn
  set K := Real.pi * Real.exp lam / |f j| / threeq n with hK
  have t0 : 0 < threeq n := mul_pos rn rrn
  have K0 : 0 ≤ K := by positivity
  have mf : Measurable fun w : k → ℝ => ENNReal.ofReal (bell lam w / (√n + n * (f ⬝ᵥ w) ^ 2)) := ((bell_meas lam).div ((((meas_dot measurable_const measurable_id).pow_const 2).const_mul _).const_add _)).ennreal_ofReal
  have h1 := by_axis j mf ((bell_meas lam).ennreal_ofReal.const_mul (ENNReal.ofReal K)) fun x => ?_
  · refine h1.trans ?_
    rw [lintegral_const_mul _ (bell_meas lam).ennreal_ofReal, ← ENNReal.ofReal_toReal (bell_fin hl).ne, ← ENNReal.ofReal_mul K0]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [← hI, hK]
    have : Real.pi * Real.exp lam / |f j| * (I + 1) / threeq n = Real.pi * Real.exp lam / |f j| / threeq n * (I + 1) := by ring
    rw [this]; exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  · set c := ∑ i ∈ univ.erase j, f i * x i
    set R := ∑ i ∈ univ.erase j, x i ^ 2 with hR
    have ex : ∀ t : ℝ, bell lam (Function.update x j t) = Real.exp (-lam * R) * Real.exp (-lam * t ^ 2) := fun t => by rw [bell, up_self, ← Real.exp_add]; congr 1; ring
    have a1 : ∀ t : ℝ, ENNReal.ofReal (bell lam (Function.update x j t) / (√n + n * (f ⬝ᵥ Function.update x j t) ^ 2)) ≤ ENNReal.ofReal (Real.exp (-lam * R) / √n) * ENNReal.ofReal ((1 + (√√n * f j * t + √√n * c) ^ 2)⁻¹) := fun t => by
      rw [← ENNReal.ofReal_mul (by positivity), up_dot, ex]
      refine ENNReal.ofReal_le_ofReal ?_
      have e : √n + n * (f j * t + c) ^ 2 = √n * (1 + (√√n * f j * t + √√n * c) ^ 2) := by
        have e1 : √√n ^ 2 = √n := Real.sq_sqrt rn.le
        have e2 : √n ^ 2 = n := Real.sq_sqrt hn.le
        have : (√√n * f j * t + √√n * c) ^ 2 = √√n ^ 2 * (f j * t + c) ^ 2 := by ring
        rw [this, e1]; nth_rewrite 2 [← e2]; ring
      rw [e, div_mul_eq_div_div, div_eq_mul_inv _ (1 + _)]
      refine mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right ?_ rn.le) (by positivity)
      exact mul_le_of_le_one_right (Real.exp_pos _).le (Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg t]))
    refine (lintegral_mono a1).trans ?_
    have m1 : Measurable fun t : ℝ => ENNReal.ofReal ((1 + (√√n * f j * t + √√n * c) ^ 2)⁻¹) := by fun_prop
    rw [lintegral_const_mul _ m1, line_int (mul_ne_zero rrn.ne' hj), ← ENNReal.ofReal_mul (by positivity)]
    -- a normal weighs something
    have a2 : ENNReal.ofReal (Real.exp (-lam * R) * Real.exp (-lam)) ≤ ∫⁻ t : ℝ, ENNReal.ofReal (bell lam (Function.update x j t)) := by
      have : ∫⁻ t in Set.Icc (0 : ℝ) 1, ENNReal.ofReal (Real.exp (-lam * R) * Real.exp (-lam)) = ENNReal.ofReal (Real.exp (-lam * R) * Real.exp (-lam)) := by simp
      rw [← this]
      refine le_trans (setLIntegral_mono' measurableSet_Icc fun t ht => ?_) (setLIntegral_le_lintegral _ _)
      rw [ex]
      refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le)
      have : t ^ 2 ≤ 1 := pow_le_one₀ ht.1 ht.2
      nlinarith
    have m2 : Measurable fun t : ℝ => ENNReal.ofReal (bell lam (Function.update x j t)) := by simp only [ex]; fun_prop
    rw [lintegral_const_mul _ m2]
    refine le_trans ?_ (mul_le_mul_right a2 _)
    rw [← ENNReal.ofReal_mul K0]
    refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
    rw [hK, threeq, abs_mul, abs_of_pos rrn, Real.exp_neg lam]
    have := Real.exp_pos lam
    field_simp

/-- A strip holds its share of a box. -/
lemma strip_low {f : k → ℝ} (hf : f ≠ 0) : ∃ c R : ℝ, 0 < c ∧ 0 < R ∧ ∀ ρ : ℝ, 0 ≤ ρ → ρ ≤ 1 → ENNReal.ofReal (c * ρ) ≤ volume {w : k → ℝ | |f ⬝ᵥ w| ≤ ρ ∧ ∀ i, |w i| ≤ R} := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hf
  have fj : 0 < |f j| := abs_pos.2 hj
  set F := ∑ i ∈ univ.erase j, |f i| with hF
  have F0 : 0 ≤ F := sum_nonneg fun _ _ => abs_nonneg _
  set R := (F + 1) / |f j| + 1 with hR
  have R1 : 1 ≤ R := by have : 0 ≤ (F + 1) / |f j| := by positivity
                        linarith
  refine ⟨1 / |f j|, R, by positivity, by linarith, fun ρ h0 h1 => ?_⟩
  set S := {w : k → ℝ | |f ⬝ᵥ w| ≤ ρ ∧ ∀ i, |w i| ≤ R}
  set Q := {w : k → ℝ | ∀ i, |w i| ≤ 1}
  have mS : MeasurableSet S := by
    have m1 : Measurable fun w : k → ℝ => |f ⬝ᵥ w| := continuous_abs.measurable.comp (meas_dot measurable_const measurable_id)
    have e : S = {w | |f ⬝ᵥ w| ≤ ρ} ∩ ⋂ i, {w | |w i| ≤ R} := by ext w; simp [S]
    rw [e]
    exact (measurableSet_le m1 measurable_const).inter (MeasurableSet.iInter fun i => measurableSet_le (continuous_abs.measurable.comp (measurable_pi_apply i)) measurable_const)
  have mQ : MeasurableSet Q := by
    have e : Q = ⋂ i, {w | |w i| ≤ 1} := by ext w; simp [Q]
    rw [e]; exact MeasurableSet.iInter fun i => measurableSet_le (continuous_abs.measurable.comp (measurable_pi_apply i)) measurable_const
  have h2 := by_axis j (F := Q.indicator fun _ => ENNReal.ofReal (1 / |f j| * ρ)) (G := S.indicator fun _ => 1) (measurable_const.indicator mQ) (measurable_const.indicator mS) fun x => ?_
  · rw [lintegral_indicator_const mQ, lintegral_indicator_const mS, one_mul] at h2
    refine le_trans ?_ h2
    have hQ : Q = Set.Icc (fun _ => -1) (fun _ => 1) := by ext w; simp [Q, Set.mem_Icc, Pi.le_def, abs_le, forall_and]
    have : 1 ≤ volume Q := by
      rw [hQ, Real.volume_Icc_pi]
      refine Finset.one_le_prod fun i _ => ?_
      rw [show (1 : ℝ) - -1 = 2 by norm_num]; norm_num
    calc _ = ENNReal.ofReal (1 / |f j| * ρ) * 1 := (mul_one _).symm
      _ ≤ _ := mul_le_mul_right this _
  · by_cases hx : ∀ i ∈ univ.erase j, |x i| ≤ 1
    · set c := ∑ i ∈ univ.erase j, f i * x i with hc
      have hcF : |c| ≤ F := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => by rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (hx i hi))
      have a1 : ∫⁻ t : ℝ, Q.indicator (fun _ => ENNReal.ofReal (1 / |f j| * ρ)) (Function.update x j t) ≤ ENNReal.ofReal (2 * (1 / |f j| * ρ)) := by
        calc _ ≤ ∫⁻ t : ℝ, (Set.Icc (-1 : ℝ) 1).indicator (fun _ => ENNReal.ofReal (1 / |f j| * ρ)) t := lintegral_mono fun t => by
              by_cases ht : Function.update x j t ∈ Q
              · have := ht j
                rw [Function.update_self] at this
                rw [Set.indicator_of_mem ht, Set.indicator_of_mem (abs_le.1 this)]
              · rw [Set.indicator_of_notMem ht]; exact zero_le
          _ = _ := by rw [lintegral_indicator_const measurableSet_Icc, Real.volume_Icc, ← ENNReal.ofReal_mul (by positivity)]; congr 1; ring
      refine a1.trans ?_
      calc _ = volume (Metric.closedBall (-c / f j) (1 / |f j| * ρ)) := by rw [Real.volume_closedBall]
        _ = ∫⁻ t : ℝ, (Metric.closedBall (-c / f j) (1 / |f j| * ρ)).indicator (fun _ => 1) t := by rw [lintegral_indicator_const measurableSet_closedBall, one_mul]
        _ ≤ _ := lintegral_mono fun t => by
          by_cases ht : t ∈ Metric.closedBall (-c / f j) (1 / |f j| * ρ)
          · have hs : Function.update x j t ∈ S := by
              rw [Metric.mem_closedBall, Real.dist_eq] at ht
              have e : f j * t + c = f j * (t - -c / f j) := by have : f j ≠ 0 := hj
                                                                field_simp; ring
              have h3 : |f j * t + c| ≤ ρ := by
                rw [e, abs_mul]
                have := mul_le_mul_of_nonneg_left ht fj.le
                rwa [← mul_assoc, mul_one_div_cancel fj.ne', one_mul] at this
              refine ⟨by rw [up_dot]; exact h3, fun i => ?_⟩
              by_cases hi : i = j
              · subst hi
                rw [Function.update_self]
                have h4 : |f i| * |t| ≤ F + 1 := by
                  rw [← abs_mul]
                  have := abs_sub (f i * t + c) c
                  rw [add_sub_cancel_right] at this; linarith
                have : |t| ≤ (F + 1) / |f i| := by rw [le_div_iff₀ fj]; linarith
                rw [hR]; linarith
              · rw [Function.update_of_ne hi]; exact (hx i (mem_erase.2 ⟨hi, mem_univ _⟩)).trans R1
            rw [Set.indicator_of_mem ht, Set.indicator_of_mem hs]
          · rw [Set.indicator_of_notMem ht]; exact zero_le
    · push Not at hx
      obtain ⟨i, hi, h3⟩ := hx
      have : ∀ t : ℝ, Q.indicator (fun _ => ENNReal.ofReal (1 / |f j| * ρ)) (Function.update x j t) = 0 := fun t => by
        refine Set.indicator_of_notMem (fun h => ?_) _
        have := h i
        rw [Function.update_of_ne (ne_of_mem_erase hi)] at this; linarith
      simp only [this, lintegral_zero]; exact zero_le
end Strip
end Part12

section Part13
/-! ### Tails of the belief -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
local notation "sure" => PricedEpisodes.doubt

section Tail
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y} {C₀ : Matrix k k ℝ}

lemma dot_sq (x y : k → ℝ) : (x ⬝ᵥ y) ^ 2 ≤ (x ⬝ᵥ x) * (y ⬝ᵥ y) := by
  have := Finset.sum_mul_sq_le_sq_mul_sq univ x y
  simpa only [dotProduct, sq] using this

lemma mul_size (Q : Matrix k k ℝ) (w : k → ℝ) : (Q *ᵥ w) ⬝ᵥ (Q *ᵥ w) ≤ (∑ i, Q i ⬝ᵥ Q i) * (w ⬝ᵥ w) := by
  rw [Finset.sum_mul]
  exact sum_le_sum fun i _ => by rw [← sq]; exact dot_sq (Q i) w

lemma bulk_size (hC₀ : C₀.PosSemidef) : ∃ b : ℝ, 0 < b ∧ ∀ w, bulk E Y L C₀ w ≤ b * (1 + w ⬝ᵥ w) := by
  have r1 := act_nn (E := E) (Y := Y) (L := L) hC₀
  have r0 := kick_nn (E := E) (Y := Y) (L := L) hC₀
  set B := ∑ i, E.bend L i ⬝ᵥ E.bend L i with hB
  set Q := ∑ i, (E.root *ᵥ E.q) i ^ 2 with hQ
  have B0 : 0 ≤ B := sum_nonneg fun _ _ => self_nonneg' _
  have Q0 : 0 ≤ Q := sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨4 + kickSize E Y L C₀ + 2 * actSize E Y L C₀ * (2 * B + 2 * Q), by positivity, fun w => ?_⟩
  have w0 := self_nonneg' w
  have h1 : bestCost E L w ≤ 2 * B * (w ⬝ᵥ w) + 2 * Q := by
    rw [best_cost, hB, hQ, mul_sum, mul_sum, sum_mul, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    have := dot_sq (E.bend L i) w
    nlinarith [sq_nonneg (E.bend L i ⬝ᵥ w + (E.root *ᵥ E.q) i)]
  have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * actSize E Y L C₀)
  have h3 : 0 ≤ 2 * actSize E Y L C₀ * (2 * B) := by positivity
  have h4 : 0 ≤ 2 * actSize E Y L C₀ * (2 * Q) * (w ⬝ᵥ w) := by positivity
  have h5 : 0 ≤ (4 + kickSize E Y L C₀) * (w ⬝ᵥ w) := by positivity
  rw [bulk]; linarith

lemma cube_exp {x ε : ℝ} (hx : 0 ≤ x) (hε : 0 < ε) (h1 : ε ≤ 1) : (1 + x) ^ 3 ≤ (ε ^ 3)⁻¹ * Real.exp (3 * ε * x) := by
  have h2 : 1 + x ≤ ε⁻¹ * Real.exp (ε * x) := by
    rw [inv_mul_eq_div, le_div_iff₀ hε]
    have := Real.add_one_le_exp (ε * x)
    nlinarith
  refine (pow_le_pow_left₀ (by linarith) h2 3).trans (le_of_eq ?_)
  rw [mul_pow, inv_pow, ← Real.exp_natCast_mul]; congr 2; push_cast; ring

/-- The belief at the start, times what grows with the world, still falls off. -/
lemma thin_tail [Nonempty k] (hC₀ : C₀.PosSemidef) (h : H) (Q : Matrix k k ℝ) : ∃ C lam : ℝ, 0 < C ∧ 0 < lam ∧ ∀ w, M.bel h w * ENNReal.ofReal (bulk E Y L C₀ w ^ 2 * (1 + (Q *ᵥ w) ⬝ᵥ (Q *ᵥ w))) ≤ ENNReal.ofReal (C * bell lam w) := by
  obtain ⟨b, b0, hb⟩ := bulk_size (E := E) (Y := Y) (L := L) hC₀
  set F := ∑ i, Q i ⬝ᵥ Q i
  have F0 : 0 ≤ F := sum_nonneg fun _ _ => self_nonneg' _
  have t0 : 0 < (M.C h).trace := (M.pos h).trace_pos
  set μ := 1 / (M.C h).trace with hμ
  have μ0 : 0 < μ := by positivity
  set c := (√(2 * Real.pi) ^ Fintype.card k * √(M.C h).det)⁻¹ with hc
  have c0 : 0 < c := by have := (M.pos h).det_pos; positivity
  set m := M.mean h
  set ε := min 1 (μ / 24) with hε
  have ε0 : 0 < ε := lt_min one_pos (by positivity)
  have ε1 : 3 * ε ≤ μ / 8 := by have := min_le_right 1 (μ / 24); linarith
  refine ⟨c * Real.exp (1 / 2 * μ * (m ⬝ᵥ m)) * (b ^ 2 * (1 + F) * (ε ^ 3)⁻¹), μ / 8, by positivity, by positivity, fun w => ?_⟩
  have w0 := self_nonneg' w
  have x0 : 0 ≤ b * (1 + w ⬝ᵥ w) := by positivity
  have p1 : bulk E Y L C₀ w ^ 2 * (1 + (Q *ᵥ w) ⬝ᵥ (Q *ᵥ w)) ≤ b ^ 2 * (1 + F) * (1 + w ⬝ᵥ w) ^ 3 := by
    have u0 : 0 ≤ bulk E Y L C₀ w := by have := bulk_one (E := E) (Y := Y) (L := L) hC₀ w; linarith
    have u1 := pow_le_pow_left₀ u0 (hb w) 2
    have u2 : 1 + (Q *ᵥ w) ⬝ᵥ (Q *ᵥ w) ≤ (1 + F) * (1 + w ⬝ᵥ w) := by have := mul_size Q w; nlinarith
    refine (mul_le_mul u1 u2 (add_nonneg zero_le_one (self_nonneg' _)) (sq_nonneg _)).trans (le_of_eq (by ring))
  have p2 := cube_exp w0 ε0 (min_le_left _ _)
  have p3 : Belief.normalVec (M.C h) m w ≤ c * (Real.exp (1 / 2 * μ * (m ⬝ᵥ m)) * Real.exp (-(μ / 4) * (w ⬝ᵥ w))) := by
    rw [Belief.normalVec, ← hc, ← Real.exp_add]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) c0.le
    have h1 := least_known (M.pos h) t0 (w - m)
    have h2 : 1 / 2 * (w ⬝ᵥ w) - m ⬝ᵥ m ≤ (w - m) ⬝ᵥ (w - m) := by
      have := self_nonneg' (w - m - m)
      simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm m w] at this ⊢; linarith
    have h3 := mul_le_mul_of_nonneg_left h2 μ0.le
    rw [Belief.energy]; linarith
  rw [Mind.bel, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have p4 : (1 + w ⬝ᵥ w) ^ 3 ≤ (ε ^ 3)⁻¹ * Real.exp (μ / 8 * (w ⬝ᵥ w)) := p2.trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_right ε1 w0)) (by positivity))
  have p5 := mul_le_mul p3 (p1.trans (mul_le_mul_of_nonneg_left p4 (by positivity))) (mul_nonneg (sq_nonneg _) (add_nonneg zero_le_one (self_nonneg' _))) (by positivity)
  refine p5.trans (le_of_eq ?_)
  have e : Real.exp (-(μ / 4) * (w ⬝ᵥ w)) * Real.exp (μ / 8 * (w ⬝ᵥ w)) = bell (μ / 8) w := by rw [bell, ← Real.exp_add]; congr 1; ring
  rw [← e]; ring

/-- In a box the belief has a least. -/
lemma low_box (h : H) (R : ℝ) : ∃ c : ℝ, 0 < c ∧ ∀ w : k → ℝ, (∀ i, |w i| ≤ R) → ENNReal.ofReal c ≤ M.bel h w := by
  set c := (√(2 * Real.pi) ^ Fintype.card k * √(M.C h).det)⁻¹ with hc
  have c0 : 0 < c := by have := (M.pos h).det_pos; positivity
  set T := (M.C h)⁻¹.trace
  set m := M.mean h
  refine ⟨c * Real.exp (-(T * (2 * (∑ _i : k, R ^ 2) + 2 * (m ⬝ᵥ m))) / 2), by positivity, fun w hw => ?_⟩
  rw [Mind.bel]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [Belief.normalVec, ← hc]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) c0.le
  have h1 := form_le_trace (M.pos h).inv (w - m)
  have h2 : (w - m) ⬝ᵥ (w - m) ≤ 2 * (w ⬝ᵥ w) + 2 * (m ⬝ᵥ m) := by
    have := self_nonneg' (w + m)
    simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm m w] at this ⊢; linarith
  have h3 : w ⬝ᵥ w ≤ ∑ _i : k, R ^ 2 := sum_le_sum fun i _ => by rw [← sq]; exact sq_le_sq' (abs_le.1 (hw i)).1 (abs_le.1 (hw i)).2
  have T0 : 0 ≤ T := (M.pos h).inv.posSemidef.trace_nonneg
  have h4 := mul_le_mul_of_nonneg_left (h2.trans (by linarith : _ ≤ 2 * (∑ _i : k, R ^ 2) + 2 * (m ⬝ᵥ m))) T0
  rw [Belief.energy]; linarith

lemma quarters (N : ℕ) : ∑ n ∈ range N, 1 / threeq (n + 1) ≤ 4 * √√(N : ℝ) := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [sum_range_succ]
    push_cast
    set r := √√((N : ℝ) + 1) with hr
    set s := √√(N : ℝ) with hs
    have n0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
    have s0 : 0 ≤ s := Real.sqrt_nonneg _
    have r0 : 0 < r := Real.sqrt_pos.2 (Real.sqrt_pos.2 (by linarith))
    have sr : s ≤ r := Real.sqrt_le_sqrt (Real.sqrt_le_sqrt (by linarith))
    have r2 : r ^ 2 = √((N : ℝ) + 1) := Real.sq_sqrt (Real.sqrt_nonneg _)
    have s2 : s ^ 2 = √(N : ℝ) := Real.sq_sqrt (Real.sqrt_nonneg _)
    have r4 : r ^ 4 = N + 1 := by rw [show r ^ 4 = (r ^ 2) ^ 2 by ring, r2, Real.sq_sqrt (by linarith)]
    have s4 : s ^ 4 = N := by rw [show s ^ 4 = (s ^ 2) ^ 2 by ring, s2, Real.sq_sqrt n0]
    have e : threeq ((N : ℝ) + 1) = r ^ 3 := by rw [threeq, ← hr, ← r2]; ring
    have h1 : 1 / r ^ 3 ≤ 4 * (r - s) := by
      rw [div_le_iff₀ (by positivity)]
      have a1 : s ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ s0 sr 2
      have a2 : s ^ 3 ≤ r ^ 3 := pow_le_pow_left₀ s0 sr 3
      have a3 : r ^ 2 * s ≤ r ^ 2 * r := mul_le_mul_of_nonneg_left sr (by positivity)
      have a4 : r * s ^ 2 ≤ r * r ^ 2 := mul_le_mul_of_nonneg_left a1 r0.le
      have a5 : 1 = (r - s) * (r ^ 3 + r ^ 2 * s + r * s ^ 2 + s ^ 3) := by linear_combination s4 - r4
      have a6 := mul_le_mul_of_nonneg_left (by linarith : r ^ 3 + r ^ 2 * s + r * s ^ 2 + s ^ 3 ≤ 4 * r ^ 3) (sub_nonneg.2 sr)
      linarith
    rw [e]; linarith
end Tail
end Part13

section Part14
/-! ### Bodies whose paid places go one way -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
local notation "sure" => PricedEpisodes.doubt

section Alike
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y}

/-- **Bodies whose paid places all go the same way.** In the world `w` the best list has the place `l` at `ς l • Q w` and a kick `κ l o` with mean nought, and `Q` is, but for a number, what the acts can reach (`D = a Q`). -/
structure Alike (E : Linear k α O) (L : ℕ) where
  Q : Matrix k k ℝ
  pos : Q.PosDef
  a : ℝ
  a_pos : 0 < a
  bends : ∀ y, ∑ i, (E.bend L i ⬝ᵥ y) ^ 2 = a * (y ⬝ᵥ Q *ᵥ y)
  ς : ℕ → ℝ
  κ : ℕ → O → k → ℝ
  key : ∀ l ∈ range L, ∀ o w, (E.body L).key l (E.best L w) o = ς l • Q *ᵥ w + κ l o
  calm : ∀ l ∈ range L, ∑ o, E.p o • κ l o = 0
  some : ∃ l ∈ range L, ς l ≠ 0

namespace Alike
variable (A : Alike E L)

/-- What the kicks show, in the mean. -/
noncomputable def kicks : Matrix k k ℝ := ∑ l ∈ range L, ∑ o, E.p o • vecMulVec (A.κ l o) (A.κ l o)
noncomputable def pull : ℝ := ∑ l ∈ range L, A.ς l ^ 2

/-- The directions the kicks miss. -/
noncomputable def missed : Submodule ℝ (k → ℝ) := LinearMap.ker A.kicks.mulVecLin

lemma pull_pos : 0 < A.pull := by
  obtain ⟨l, hl, h⟩ := A.some
  exact sum_pos' (fun _ _ => sq_nonneg _) ⟨l, hl, by positivity⟩

lemma kicks_form (y : k → ℝ) : y ⬝ᵥ A.kicks *ᵥ y = ∑ l ∈ range L, ∑ o, E.p o * (A.κ l o ⬝ᵥ y) ^ 2 := by
  rw [kicks, sum_mulVec, dotProduct_sum]
  refine sum_congr rfl fun l _ => ?_
  rw [sum_mulVec, dotProduct_sum]
  refine sum_congr rfl fun o _ => ?_
  rw [smul_mulVec, dotProduct_smul, smul_eq_mul, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, dotProduct_comm y, sq]

lemma kicks_psd : A.kicks.PosSemidef := by
  refine posSemidef_sum _ fun l _ => posSemidef_sum _ fun o _ => PosSemidef.smul ?_ (E.nn o)
  have := posSemidef_vecMulVec_self_star (A.κ l o); rwa [star_trivial] at this

/-- A direction is missed if no kick that can fall has a part along it. -/
lemma missed_iff (y : k → ℝ) : y ∈ A.missed ↔ ∀ l ∈ range L, ∀ o, E.p o * (A.κ l o ⬝ᵥ y) = 0 := by
  rw [missed, LinearMap.mem_ker, mulVecLin_apply]
  constructor
  · intro h l hl o
    have h0 : y ⬝ᵥ A.kicks *ᵥ y = 0 := by rw [h, dotProduct_zero]
    rw [kicks_form] at h0
    have n1 : ∀ l ∈ range L, ∀ o ∈ univ, 0 ≤ E.p o * (A.κ l o ⬝ᵥ y) ^ 2 := fun l _ o _ => mul_nonneg (E.nn o) (sq_nonneg _)
    have h1 := (sum_eq_zero_iff_of_nonneg (n1 l hl)).1 ((sum_eq_zero_iff_of_nonneg fun l hl => sum_nonneg (n1 l hl)).1 h0 l hl) o (mem_univ o)
    rcases mul_eq_zero.1 h1 with h2 | h2
    · rw [h2, zero_mul]
    · rw [pow_eq_zero_iff two_ne_zero |>.1 h2, mul_zero]
  · intro h
    rw [kicks, sum_mulVec]
    refine sum_eq_zero fun l hl => ?_
    rw [sum_mulVec]
    refine sum_eq_zero fun o _ => ?_
    rw [smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, smul_smul, h l hl o, zero_smul]

/-- What the best list for `w` tells along `y`. -/
lemma shows_is (w y : k → ℝ) : shows E Y L (E.best L w) y = (Y ^ 2)⁻¹ * (A.pull * (y ⬝ᵥ A.Q *ᵥ w) ^ 2 + y ⬝ᵥ A.kicks *ᵥ y) := by
  have e : ∀ o, y ⬝ᵥ (E.body L).told Y L (E.best L w) o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, (A.ς l * (y ⬝ᵥ A.Q *ᵥ w) + A.κ l o ⬝ᵥ y) ^ 2 := fun o => by
    rw [Body.told, sum_mulVec, dotProduct_sum, mul_sum]
    refine sum_congr rfl fun l hl => ?_
    rw [A.key l hl, smul_mulVec, dotProduct_smul, smul_eq_mul, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, dotProduct_comm y (_ + _), add_dotProduct, smul_dotProduct, smul_eq_mul, dotProduct_comm (A.Q *ᵥ w) y]; ring
  simp only [shows, e]
  set x := y ⬝ᵥ A.Q *ᵥ w
  have e2 : ∑ o, E.p o * ((Y ^ 2)⁻¹ * ∑ l ∈ range L, (A.ς l * x + A.κ l o ⬝ᵥ y) ^ 2) = (Y ^ 2)⁻¹ * ∑ l ∈ range L, ∑ o, E.p o * (A.ς l * x + A.κ l o ⬝ᵥ y) ^ 2 := by
    rw [sum_comm, mul_sum]; refine sum_congr rfl fun o _ => ?_
    rw [← mul_sum]; ring
  rw [e2, kicks_form, pull, sum_mul, ← sum_add_distrib]
  congr 1
  refine sum_congr rfl fun l hl => ?_
  have h0 : ∑ o, E.p o * (A.κ l o ⬝ᵥ y) = 0 := by
    have := congrArg (· ⬝ᵥ y) (A.calm l hl)
    simpa only [sum_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct] using this
  calc _ = (A.ς l * x) ^ 2 * ∑ o, E.p o + 2 * (A.ς l * x) * ∑ o, E.p o * (A.κ l o ⬝ᵥ y) + ∑ o, E.p o * (A.κ l o ⬝ᵥ y) ^ 2 := by
        rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
    _ = _ := by rw [E.one, h0]; ring

/-- The kicks miss nothing: they tell everywhere. -/
lemma miss_none [Nonempty k] (hm : Module.finrank ℝ A.missed = 0) : ∃ lam : ℝ, 0 < lam ∧ ∀ y, lam * (y ⬝ᵥ y) ≤ y ⬝ᵥ A.kicks *ᵥ y := by
  have hb : A.missed = ⊥ := Submodule.finrank_eq_zero.1 hm
  have hp : A.kicks.PosDef := by
    refine PosDef.of_dotProduct_mulVec_pos A.kicks_psd.1 fun y hy => ?_
    rw [star_trivial]
    refine lt_of_le_of_ne (psd_form A.kicks_psd y) fun h0 => hy ?_
    have : y ∈ A.missed := by
      rw [missed, LinearMap.mem_ker, mulVecLin_apply]
      have := A.kicks_psd.dotProduct_mulVec_zero_iff.1 (by rw [star_trivial]; exact h0.symm); exact this
    rwa [hb, Submodule.mem_bot] at this
  have t0 := hp.inv.trace_pos
  refine ⟨1 / A.kicks⁻¹.trace, by positivity, fun y => ?_⟩
  have := least_known hp.inv t0 y
  rwa [nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hp.isUnit)] at this

lemma unit_of {V : Submodule ℝ (k → ℝ)} {x : k → ℝ} (hx : x ∈ V) (h0 : x ≠ 0) : ∃ e ∈ V, e ⬝ᵥ e = 1 ∧ ∃ r : ℝ, r ≠ 0 ∧ e = r • x := by
  have p : 0 < x ⬝ᵥ x := lt_of_le_of_ne (self_nonneg' x) fun h => h0 (dotProduct_self_eq_zero.1 h.symm)
  have s0 : 0 < √(x ⬝ᵥ x) := Real.sqrt_pos.2 p
  refine ⟨(√(x ⬝ᵥ x))⁻¹ • x, V.smul_mem _ hx, ?_, _, inv_ne_zero s0.ne', rfl⟩
  rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← mul_inv, Real.mul_self_sqrt p.le, inv_mul_cancel₀ p.ne']

/-- The kicks miss one direction: they tell all that is across it. -/
lemma miss_one (hm : Module.finrank ℝ A.missed = 1) : ∃ (e : k → ℝ) (lam : ℝ), 0 < lam ∧ e ⬝ᵥ e = 1 ∧ A.kicks *ᵥ e = 0 ∧ ∀ y, lam * (y ⬝ᵥ y - (e ⬝ᵥ y) ^ 2) ≤ y ⬝ᵥ A.kicks *ᵥ y := by
  obtain ⟨⟨x, hx⟩, x0, hs⟩ := finrank_eq_one_iff'.1 hm
  obtain ⟨e, he, e1, r, r0, rfl⟩ := unit_of hx fun h => x0 (Subtype.ext h)
  set e := r • x with hee
  have k0 : A.kicks *ᵥ e = 0 := by rwa [missed, LinearMap.mem_ker, mulVecLin_apply] at he
  have psd2 : (vecMulVec e e).PosSemidef := by have := posSemidef_vecMulVec_self_star e; rwa [star_trivial] at this
  have f2 : ∀ y, y ⬝ᵥ (A.kicks + vecMulVec e e) *ᵥ y = y ⬝ᵥ A.kicks *ᵥ y + (e ⬝ᵥ y) ^ 2 := fun y => by
    rw [add_mulVec, dotProduct_add, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, dotProduct_comm y e, sq]
  have hp : (A.kicks + vecMulVec e e).PosDef := by
    refine PosDef.of_dotProduct_mulVec_pos (A.kicks_psd.1.add psd2.1) fun y hy => ?_
    rw [star_trivial, f2]
    have p1 := psd_form A.kicks_psd y
    refine lt_of_le_of_ne (add_nonneg p1 (sq_nonneg _)) fun h0 => hy ?_
    have q1 : y ⬝ᵥ A.kicks *ᵥ y = 0 := by nlinarith [sq_nonneg (e ⬝ᵥ y)]
    have q2 : e ⬝ᵥ y = 0 := by have : (e ⬝ᵥ y) ^ 2 = 0 := by linarith
                               exact pow_eq_zero_iff two_ne_zero |>.1 this
    have : y ∈ A.missed := by
      rw [missed, LinearMap.mem_ker, mulVecLin_apply]
      exact A.kicks_psd.dotProduct_mulVec_zero_iff.1 (by rw [star_trivial]; exact q1)
    obtain ⟨c, hc⟩ := hs ⟨y, this⟩
    have hc' : c • x = y := congrArg Subtype.val hc
    rw [← hc', hee, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul] at q2
    have xx : x ⬝ᵥ x ≠ 0 := fun h => x0 (Subtype.ext (dotProduct_self_eq_zero.1 h))
    have : c = 0 := by rcases mul_eq_zero.1 q2 with h | h
                       · exact absurd h r0
                       · exact (mul_eq_zero.1 h).resolve_right xx
    rw [← hc', this, zero_smul]
  have : Nonempty k := by by_contra hk; rw [not_nonempty_iff] at hk; simp [dotProduct] at e1
  have t0 := hp.inv.trace_pos
  refine ⟨e, 1 / (A.kicks + vecMulVec e e)⁻¹.trace, by positivity, e1, k0, fun y => ?_⟩
  have h1 := least_known hp.inv t0 (y - (e ⬝ᵥ y) • e)
  rw [nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hp.isUnit), f2] at h1
  have e2 : (y - (e ⬝ᵥ y) • e) ⬝ᵥ (y - (e ⬝ᵥ y) • e) = y ⬝ᵥ y - (e ⬝ᵥ y) ^ 2 := by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, e1, dotProduct_comm y e]; ring
  have e3 : e ⬝ᵥ (y - (e ⬝ᵥ y) • e) = 0 := by simp only [dotProduct_sub, dotProduct_smul, smul_eq_mul, e1]; ring
  have e4 : (y - (e ⬝ᵥ y) • e) ⬝ᵥ A.kicks *ᵥ (y - (e ⬝ᵥ y) • e) = y ⬝ᵥ A.kicks *ᵥ y := by
    have sw : e ⬝ᵥ A.kicks *ᵥ y = 0 := by rw [form_swap A.kicks_psd.1 e y, k0, dotProduct_zero]
    rw [mulVec_sub, mulVec_smul, k0, smul_zero, sub_zero, sub_dotProduct, smul_dotProduct, sw, smul_zero, sub_zero]
  rwa [e2, e3, e4, zero_pow two_ne_zero, add_zero] at h1

/-- The kicks miss two directions: one of them the best place doesn't tell either. -/
lemma miss_two (hm : 2 ≤ Module.finrank ℝ A.missed) (x : k → ℝ) : ∃ e : k → ℝ, e ⬝ᵥ e = 1 ∧ A.kicks *ᵥ e = 0 ∧ e ⬝ᵥ x = 0 := by
  set φ : A.missed →ₗ[ℝ] ℝ := (LinearMap.toSpanSingleton ℝ ℝ 1 ∘ₗ (∑ i, x i • LinearMap.proj i)) ∘ₗ A.missed.subtype with hφ
  have hk : LinearMap.ker φ ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by rw [Module.finrank_self]; omega)
  obtain ⟨⟨y, hy⟩, h1, h2⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hk
  obtain ⟨e, he, e1, r, _, rfl⟩ := unit_of hy fun h => h2 (Subtype.ext h)
  refine ⟨_, e1, by rwa [missed, LinearMap.mem_ker, mulVecLin_apply] at he, ?_⟩
  have h3 : ∑ i, x i * y i = 0 := by
    have := LinearMap.mem_ker.1 h1
    simpa [hφ, LinearMap.sum_apply] using this
  rw [smul_dotProduct, dotProduct_comm]; change r • ∑ i, x i * y i = 0; rw [h3, smul_zero]
end Alike
end Alike
end Part14

section Part15
/-! ### The order, for the agent and for any -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes
open ByDone hiding count_done then_known
local notation "sure" => PricedEpisodes.doubt

section Orders
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y : ℝ} {E : Linear k α O} {M : Mind k H Y}

/-- `1 + 1/2 + … + 1/N`. -/
noncomputable def harm (N : ℕ) : ℝ := ∑ n ∈ range N, 1 / (n + 1 : ℝ)

lemma harm_one (hN : 0 < N) : 1 ≤ harm N := by
  have := single_le_sum (f := fun n : ℕ => 1 / (n + 1 : ℝ)) (fun n _ => by positivity) (mem_range.2 hN)
  simpa [harm] using this

/-- `log (N + 1) ≤ 1 + 1/2 + … + 1/N`. -/
lemma log_le_harm (N : ℕ) : Real.log (N + 1) ≤ harm N := by
  induction N with
  | zero => simp [harm]
  | succ N ih =>
    have n0 : (0 : ℝ) < N + 1 := by positivity
    have u := Real.log_le_sub_one_of_pos (show 0 < (N + 1 + 1 : ℝ) / (N + 1) by positivity)
    rw [Real.log_div (by positivity) n0.ne', add_div, div_self n0.ne'] at u
    rw [harm, sum_range_succ, ← harm]; push_cast; linarith

/-- `1 + 1/2 + … + 1/N ≤ 1 + log N`. -/
lemma harm_le_log (hN : 0 < N) : harm N ≤ 1 + Real.log N := by
  induction N, hN using Nat.le_induction with
  | base => simp [harm]
  | succ N h1 ih =>
    have n0 : (0 : ℝ) < N := by exact_mod_cast h1
    have n1 : (0 : ℝ) < N + 1 := by positivity
    have w := Real.log_le_sub_one_of_pos (show 0 < (N : ℝ) / (N + 1) by positivity)
    rw [Real.log_div n0.ne' n1.ne'] at w
    have e : (N : ℝ) / (N + 1) = 1 - 1 / (N + 1) := by field_simp; ring
    rw [harm, sum_range_succ, ← harm]; push_cast; linarith

/-- How much is lost for good, by the number of directions the kicks miss. -/
noncomputable def order (m N : ℕ) : ℝ := if m = 0 then harm N else if m = 1 then √√(N : ℝ) else √(N : ℝ)

lemma order_one (m : ℕ) (hN : 0 < N) : 1 ≤ order m N := by
  have n1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  unfold order; split_ifs
  · exact harm_one hN
  · exact Real.one_le_sqrt.2 (Real.one_le_sqrt.2 n1)
  · exact Real.one_le_sqrt.2 n1

lemma real_below {x : ℝ≥0∞} (hx : x ≠ 0) : ∃ c : ℝ, 0 < c ∧ ENNReal.ofReal c ≤ x := by
  obtain ⟨r, r0, h⟩ := ENNReal.lt_iff_exists_nnreal_btwn.1 (pos_iff_ne_zero.2 hx)
  exact ⟨r, by exact_mod_cast r0, by rw [ENNReal.ofReal_coe_nnreal]; exact h.le⟩

/-- What is above nought in every world is above nought in the mean. -/
lemma mean_pos (h : H) {F : (k → ℝ) → ℝ} (hF : Measurable F) (h0 : ∀ w, 0 < F w) : ∫⁻ w, M.bel h w * ENNReal.ofReal (F w) ≠ 0 := by
  intro h1
  have mm : Measurable fun w => M.bel h w * ENNReal.ofReal (F w) := (M.bel_meas h).mul hF.ennreal_ofReal
  rw [lintegral_eq_zero_iff mm] at h1
  have h2 : ∫⁻ w, M.bel h w = 0 := by
    rw [lintegral_eq_zero_iff (M.bel_meas h)]
    filter_upwards [h1] with w hw
    exact (mul_eq_zero.1 hw).resolve_right (ENNReal.ofReal_pos.2 (h0 w)).ne'
  rw [M.bel_one] at h2; exact one_ne_zero h2

/-- Any agent in any linear body whose acts change what is paid. -/
lemma floor_some {i : α} (hi : E.bend L i ≠ 0) (hY : 0 < Y) (h : H) : ∃ c : ℝ, 0 < c ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
    ENNReal.ofReal (c * harm N) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  have β0 : 0 < stake E L (E.bend L) := sum_pos' (fun _ _ => self_nonneg' _) ⟨i, mem_univ _, lt_of_le_of_ne (self_nonneg' _) fun h => hi (dotProduct_self_eq_zero.1 h.symm)⟩
  have a0 := along_nn (M.pos h).inv (E.bend L)
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  have mg : Measurable fun w => given_by E Y L w (E.bend L) := by
    simp only [given_by, shows, told_form]
    have m1 : Measurable fun w : k → ℝ => E.best L w := by
      have : Continuous fun w : k → ℝ => E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ w - E.q) := by fun_prop
      exact this.measurable
    have m2 : ∀ l o, Measurable fun w : k → ℝ => (E.body L).key l (E.best L w) o := fun l o => ((E.body L).mkey l o).comp m1
    exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun o _ => ((Finset.measurable_sum _ fun l _ => (meas_dot (m2 l o) measurable_const).pow_const 2).const_mul _).const_mul _
  obtain ⟨c, c0, hc⟩ := real_below (mean_pos (M := M) h (F := fun w => stake E L (E.bend L) ^ 2 / (4 * (1 + stake E L (E.bend L) ^ 2 + 4 * (reach E Y L * stake E L (E.bend L)) + along (M.C h)⁻¹ (E.bend L) + 2 * given_by E Y L w (E.bend L)))) (measurable_const.div (((mg.const_mul _).const_add _).const_mul _)) fun w => by
    have := given_nn (E := E) (Y := Y) (L := L) w (E.bend L); positivity)
  refine ⟨c, c0, fun N hN σ hσ => le_trans ?_ (floor_log (M := M) (N := N) hY hσ h)⟩
  have H1 := harm_one hN
  rw [mul_comm, ENNReal.ofReal_mul (by linarith)]
  exact mul_le_mul' le_rfl hc

/-- What the root bound says of one start. -/
lemma upper_some (hY : 0 < Y) (h : H) : ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act →
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (C * √(N : ℝ)) := by
  have b0 : 0 ≤ 3 * (size α Y L * body E M L h) := by
    have := size_nn (α := α) (L := L) hY
    have r1 := act_nn (E := E) (Y := Y) (L := L) (M.pos h).posSemidef
    have r0 := kick_nn (E := E) (Y := Y) (L := L) (M.pos h).posSemidef
    have s0 : 0 ≤ sure (E.bend L) (M.C h)⁻¹ := sure_nn h
    have b0 := best_nn (E := E) (L := L) (M.mean h)
    unfold body; positivity
  exact ⟨3 * (size α Y L * body E M L h) + 1, by linarith, fun N _ act ha hl => (any_kicks hY ha hl N h).trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (by linarith) (Real.sqrt_nonneg _)))⟩

/-- **Every linear body, any kicks**: the agent within a root, no agent under a log. -/
theorem between {i : α} (hi : E.bend L i ≠ 0) (hY : 0 < Y) (h : H) : ∃ c C : ℝ, 0 < c ∧ 0 < C ∧ ∀ N : ℕ, 0 < N →
    (∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act → ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (C * √(N : ℝ)))
    ∧ ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) → ENNReal.ofReal (c * harm N) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  obtain ⟨c, c0, hc⟩ := floor_some (M := M) hi hY h
  obtain ⟨C, C0, hC⟩ := upper_some (E := E) (L := L) (M := M) hY h
  exact ⟨c, C, c0, C0, fun N hN => ⟨hC N hN, hc N hN⟩⟩

namespace Alike
variable (A : Alike E L)

lemma unit_mean {e : k → ℝ} (e1 : e ⬝ᵥ e = 1) : 0 < A.a * (e ⬝ᵥ A.Q *ᵥ e) := by
  have h : e ≠ 0 := fun h => by rw [h, zero_dotProduct] at e1; exact zero_ne_one e1
  have := A.pos.dotProduct_mulVec_pos h; rw [star_trivial] at this
  exact mul_pos A.a_pos this

include A in
lemma some_bend [Nonempty k] : ∃ i, E.bend L i ≠ 0 := by
  by_contra! hn
  have x1 : (Pi.single (Classical.arbitrary k) (1 : ℝ) : k → ℝ) ⬝ᵥ Pi.single (Classical.arbitrary k) (1 : ℝ) = 1 := by simp
  have := A.unit_mean x1
  rw [← A.bends] at this
  simp [hn] at this

/-! #### From above -/

lemma upper_none [Nonempty k] (hY : 0 < Y) (hm : Module.finrank ℝ A.missed = 0) (h : H) : ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act →
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (C * harm N) := by
  obtain ⟨lam, l0, hl⟩ := A.miss_none hm
  have y0 : 0 < (Y ^ 2)⁻¹ := by positivity
  set g := min 1 ((Y ^ 2)⁻¹ * lam) with hg
  have g0 : 0 < g := lt_min one_pos (by positivity)
  have T : Tells E Y L fun _ => g := ⟨measurable_const, fun _ => g0.le, fun _ => min_le_left _ _, fun w y => by
    rw [A.shows_is]
    have h1 := mul_le_mul_of_nonneg_right (min_le_right 1 ((Y ^ 2)⁻¹ * lam)) (self_nonneg' y)
    have h2 := mul_le_mul_of_nonneg_left (hl y) y0.le
    have h3 : 0 ≤ (Y ^ 2)⁻¹ * (A.pull * (y ⬝ᵥ A.Q *ᵥ w) ^ 2) := by have := A.pull_pos; positivity
    rw [mul_add]; linarith⟩
  have hC₀ := (M.pos h).posSemidef
  obtain ⟨C, lb, C0, lb0, hb⟩ := thin_tail (E := E) (Y := Y) (L := L) (M := M) hC₀ h A.Q
  set I := (∫⁻ w : k → ℝ, ENNReal.ofReal (bell lb w)).toReal with hI
  have I0 : 0 ≤ I := ENNReal.toReal_nonneg
  set s := sure (E.bend L) (M.C h)⁻¹ with hs
  have s0 : 0 ≤ s := sure_nn h
  set K := 48 * big E Y L (M.C h) s ^ 4 with hK
  have K0 : 0 ≤ K := by positivity
  have each : ∀ n : ℕ, ∫⁻ w, M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) (fun _ => g) (n + 1) w) ≤ ENNReal.ofReal (C * I / g * (1 / (n + 1 : ℝ))) := fun n => by
    have n0 : (0 : ℝ) < n + 1 := by positivity
    have q0 : 0 ≤ C / g * (1 / (n + 1 : ℝ)) := by positivity
    calc _ ≤ ∫⁻ w, ENNReal.ofReal (C / g * (1 / (n + 1 : ℝ))) * ENNReal.ofReal (bell lb w) := lintegral_mono fun w => by
          have t1 : toll E Y L (M.C h) (fun _ => g) (n + 1) w ≤ bulk E Y L (M.C h) w ^ 2 * (1 + (A.Q *ᵥ w) ⬝ᵥ (A.Q *ᵥ w)) * (1 / g * (1 / (n + 1 : ℝ))) := by
            have x1 := self_nonneg' (A.Q *ᵥ w)
            calc _ ≤ bulk E Y L (M.C h) w ^ 2 / ((n + 1) * g) := div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (le_add_of_nonneg_left (Real.sqrt_nonneg _))
              _ = bulk E Y L (M.C h) w ^ 2 * (1 / g * (1 / (n + 1 : ℝ))) := by field_simp
              _ ≤ _ := mul_le_mul_of_nonneg_right (le_mul_of_one_le_right (sq_nonneg _) (by linarith)) (by positivity)
          have p1 : 0 ≤ 1 / g * (1 / (n + 1 : ℝ)) := by positivity
          calc _ ≤ M.bel h w * ENNReal.ofReal (bulk E Y L (M.C h) w ^ 2 * (1 + (A.Q *ᵥ w) ⬝ᵥ (A.Q *ᵥ w))) * ENNReal.ofReal (1 / g * (1 / (n + 1 : ℝ))) := by
                rw [mul_assoc, ← ENNReal.ofReal_mul' p1]; gcongr
            _ ≤ ENNReal.ofReal (C * bell lb w) * ENNReal.ofReal (1 / g * (1 / (n + 1 : ℝ))) := by gcongr; exact hb w
            _ = _ := by rw [← ENNReal.ofReal_mul' p1, ← ENNReal.ofReal_mul q0]; congr 1; ring
      _ = ENNReal.ofReal (C / g * (1 / (n + 1 : ℝ))) * ENNReal.ofReal I := by
          rw [lintegral_const_mul _ (bell_meas lb).ennreal_ofReal, hI, ENNReal.ofReal_toReal (bell_fin lb0).ne]
      _ = _ := by rw [← ENNReal.ofReal_mul q0]; congr 1; ring
  refine ⟨K * (s + C * I / g) + 1, by positivity, fun N hN act ha hl' => (by_shown hY ha hl' T N h).trans ?_⟩
  have H1 := harm_one hN
  have q1 : 0 ≤ C * I / g := by positivity
  calc _ ≤ ENNReal.ofReal K * (ENNReal.ofReal s + ∑ n ∈ range N, ENNReal.ofReal (C * I / g * (1 / (n + 1 : ℝ)))) := by gcongr with n _; exact each n
    _ = ENNReal.ofReal (K * (s + C * I / g * harm N)) := by
        rw [← ENNReal.ofReal_sum_of_nonneg fun n _ => by positivity, ← ENNReal.ofReal_add s0 (sum_nonneg fun n _ => by positivity), ← ENNReal.ofReal_mul K0, ← mul_sum]; rfl
    _ ≤ _ := ENNReal.ofReal_le_ofReal (by
        have := mul_le_mul_of_nonneg_left H1 (mul_nonneg K0 s0)
        nlinarith)

lemma upper_one (hY : 0 < Y) (hm : Module.finrank ℝ A.missed = 1) (h : H) : ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act →
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (C * √√(N : ℝ)) := by
  obtain ⟨e, lam, l0, e1, ke, hl⟩ := A.miss_one hm
  have : Nonempty k := by by_contra hk; rw [not_nonempty_iff] at hk; simp [dotProduct] at e1
  have y0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have S0 := A.pull_pos
  set f := A.Q *ᵥ e with hf
  have fw : ∀ w, e ⬝ᵥ A.Q *ᵥ w = f ⬝ᵥ w := fun w => by rw [form_swap A.pos.1 e w, dotProduct_comm]
  have f0 : f ≠ 0 := fun h0 => by have := A.unit_mean e1; rw [← hf, h0, dotProduct_zero, mul_zero] at this; exact lt_irrefl _ this
  set c := min 1 (min ((Y ^ 2)⁻¹ * A.pull / 2) ((Y ^ 2)⁻¹ * lam / 3)) with hc
  have c0 : 0 < c := lt_min one_pos (lt_min (by positivity) (by positivity))
  have c1 : c ≤ 1 := min_le_left _ _
  have c2 : c ≤ (Y ^ 2)⁻¹ * A.pull / 2 := (min_le_right _ _).trans (min_le_left _ _)
  have c3 : c ≤ (Y ^ 2)⁻¹ * lam / 3 := (min_le_right _ _).trans (min_le_right _ _)
  set X := fun w : k → ℝ => 1 + (A.Q *ᵥ w) ⬝ᵥ (A.Q *ᵥ w) with hX
  have X1 : ∀ w, 1 ≤ X w := fun w => le_add_of_nonneg_right (self_nonneg' _)
  have fX : ∀ w, (f ⬝ᵥ w) ^ 2 ≤ X w := fun w => by
    have := dot_sq e (A.Q *ᵥ w); rw [e1, one_mul, fw] at this; simp only [hX]; linarith
  have mX : Measurable X := by
    have m1 : Measurable fun w : k → ℝ => A.Q *ᵥ w := (Continuous.matrix_mulVec continuous_const continuous_id).measurable
    exact (meas_dot m1 m1).const_add _
  set g := fun w : k → ℝ => c * ((f ⬝ᵥ w) ^ 2 / X w) with hg
  have T : Tells E Y L g := ⟨(((meas_dot measurable_const measurable_id).pow_const 2).div mX).const_mul _, fun w => mul_nonneg c0.le (div_nonneg (sq_nonneg _) (by linarith [X1 w])), fun w => by
      have : (f ⬝ᵥ w) ^ 2 / X w ≤ 1 := (div_le_one (by linarith [X1 w])).2 (fX w)
      have p : 0 ≤ (f ⬝ᵥ w) ^ 2 / X w := div_nonneg (sq_nonneg _) (by linarith [X1 w])
      simp only [hg]; nlinarith, fun w y => by
      have x1 := X1 w
      set x := A.Q *ᵥ w with hx
      set b := e ⬝ᵥ y with hb
      set y' := y - b • e with hy'
      have ey : e ⬝ᵥ y' = 0 := by rw [hy', dotProduct_sub, dotProduct_smul, e1, smul_eq_mul, mul_one, sub_self]
      have yy : y' ⬝ᵥ y' = y ⬝ᵥ y - b ^ 2 := by
        have h1 : y' ⬝ᵥ y' = y ⬝ᵥ y' - b * (e ⬝ᵥ y') := by conv_lhs => rw [hy', sub_dotProduct, smul_dotProduct, smul_eq_mul]
        rw [h1, ey, hy', dotProduct_sub, dotProduct_smul, smul_eq_mul, dotProduct_comm y e]; ring
      have yx : y ⬝ᵥ x = b * (f ⬝ᵥ w) + y' ⬝ᵥ x := by rw [hy', sub_dotProduct, smul_dotProduct, smul_eq_mul, hx, fw]; ring
      have d := dot_sq y' x
      have n0 := self_nonneg' y'
      have xx := self_nonneg' x
      have Xe : X w = 1 + x ⬝ᵥ x := rfl
      have main : (f ⬝ᵥ w) ^ 2 / X w * (y ⬝ᵥ y) ≤ 2 * (y ⬝ᵥ x) ^ 2 + 3 * (y' ⬝ᵥ y') := by
        rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
        have r1 : (f ⬝ᵥ w) ^ 2 * b ^ 2 ≤ 2 * (y ⬝ᵥ x) ^ 2 + 2 * (y' ⬝ᵥ x) ^ 2 := by
          have : b * (f ⬝ᵥ w) = y ⬝ᵥ x - y' ⬝ᵥ x := by linarith
          rw [← mul_pow, mul_comm, this]; nlinarith [sq_nonneg (y ⬝ᵥ x + y' ⬝ᵥ x)]
        have r2 := mul_le_mul_of_nonneg_right (fX w) n0
        have r3 : y ⬝ᵥ y = b ^ 2 + y' ⬝ᵥ y' := by linarith
        have r4 : 0 ≤ (y ⬝ᵥ x) ^ 2 * (x ⬝ᵥ x) := by positivity
        rw [r3]; rw [Xe] at r2 ⊢; nlinarith
      rw [A.shows_is]
      have h1 := hl y
      rw [← yy] at h1
      calc g w * (y ⬝ᵥ y) = c * ((f ⬝ᵥ w) ^ 2 / X w * (y ⬝ᵥ y)) := by simp only [hg]; ring
        _ ≤ c * (2 * (y ⬝ᵥ x) ^ 2 + 3 * (y' ⬝ᵥ y')) := mul_le_mul_of_nonneg_left main c0.le
        _ = c * (2 * (y ⬝ᵥ x) ^ 2) + c * (3 * (y' ⬝ᵥ y')) := by ring
        _ ≤ (Y ^ 2)⁻¹ * A.pull / 2 * (2 * (y ⬝ᵥ x) ^ 2) + (Y ^ 2)⁻¹ * lam / 3 * (3 * (y' ⬝ᵥ y')) := add_le_add (mul_le_mul_of_nonneg_right c2 (by positivity)) (mul_le_mul_of_nonneg_right c3 (by positivity))
        _ = (Y ^ 2)⁻¹ * (A.pull * (y ⬝ᵥ x) ^ 2 + lam * (y' ⬝ᵥ y')) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) y0.le⟩
  have hC₀ := (M.pos h).posSemidef
  obtain ⟨C, lb, C0, lb0, hb⟩ := thin_tail (E := E) (Y := Y) (L := L) (M := M) hC₀ h A.Q
  obtain ⟨J, J0, hJ⟩ := strip_up f0 lb0
  set s := sure (E.bend L) (M.C h)⁻¹ with hs
  have s0 : 0 ≤ s := sure_nn h
  set K := 48 * big E Y L (M.C h) s ^ 4 with hK
  have K0 : 0 ≤ K := by positivity
  have each : ∀ n : ℕ, ∫⁻ w, M.bel h w * ENNReal.ofReal (toll E Y L (M.C h) g (n + 1) w) ≤ ENNReal.ofReal (C * J / c * (1 / threeq (n + 1 : ℝ))) := fun n => by
    have n0 : (0 : ℝ) < n + 1 := by positivity
    have rn : 0 < √(n + 1 : ℝ) := Real.sqrt_pos.2 n0
    have t0 : 0 < threeq (n + 1 : ℝ) := mul_pos rn (Real.sqrt_pos.2 rn)
    have q0 : 0 ≤ C / c := by positivity
    calc _ ≤ ∫⁻ w, ENNReal.ofReal (C / c) * ENNReal.ofReal (bell lb w / (√(n + 1 : ℝ) + (n + 1) * (f ⬝ᵥ w) ^ 2)) := lintegral_mono fun w => by
          set D := √(n + 1 : ℝ) + (n + 1) * (f ⬝ᵥ w) ^ 2 with hD
          have D0 : 0 < D := by positivity
          have x1 := X1 w
          have x0 : 0 < X w := by linarith
          have t1 : toll E Y L (M.C h) g (n + 1) w ≤ bulk E Y L (M.C h) w ^ 2 * X w * (1 / (c * D)) := by
            have h1 : c * D / X w ≤ √(n + 1 : ℝ) + (n + 1) * g w := by
              have : c * D / X w = √(n + 1 : ℝ) * (c / X w) + (n + 1) * g w := by simp only [hD, hg]; ring
              rw [this]
              have : c / X w ≤ 1 := (div_le_one x0).2 (by linarith)
              nlinarith
            calc _ ≤ bulk E Y L (M.C h) w ^ 2 / (c * D / X w) := div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) h1
              _ = _ := by field_simp
          have p1 : 0 ≤ 1 / (c * D) := by positivity
          calc _ ≤ M.bel h w * ENNReal.ofReal (bulk E Y L (M.C h) w ^ 2 * X w) * ENNReal.ofReal (1 / (c * D)) := by
                rw [mul_assoc, ← ENNReal.ofReal_mul' p1]; gcongr
            _ ≤ ENNReal.ofReal (C * bell lb w) * ENNReal.ofReal (1 / (c * D)) := by gcongr; exact hb w
            _ = _ := by rw [← ENNReal.ofReal_mul' p1, ← ENNReal.ofReal_mul q0]; congr 1; field_simp
      _ = ENNReal.ofReal (C / c) * ∫⁻ w, ENNReal.ofReal (bell lb w / (√(n + 1 : ℝ) + (n + 1) * (f ⬝ᵥ w) ^ 2)) := by
          refine lintegral_const_mul _ (Measurable.ennreal_ofReal ?_)
          exact (bell_meas lb).div (((meas_dot measurable_const measurable_id).pow_const 2).const_mul _ |>.const_add _)
      _ ≤ ENNReal.ofReal (C / c) * ENNReal.ofReal (J / threeq (n + 1 : ℝ)) := by gcongr; exact hJ _ n0
      _ = _ := by rw [← ENNReal.ofReal_mul q0]; congr 1; ring
  have t0 : ∀ n : ℕ, 0 < threeq (n + 1 : ℝ) := fun n => by
    have rn : 0 < √(n + 1 : ℝ) := Real.sqrt_pos.2 (by positivity)
    exact mul_pos rn (Real.sqrt_pos.2 rn)
  refine ⟨K * (s + C * J / c * 4) + 1, by positivity, fun N hN act ha hl' => (by_shown hY ha hl' T N h).trans ?_⟩
  have H1 : 1 ≤ √√(N : ℝ) := Real.one_le_sqrt.2 (Real.one_le_sqrt.2 (by exact_mod_cast hN))
  have q1 : 0 ≤ C * J / c := by positivity
  have q2 : ∀ n ∈ range N, 0 ≤ C * J / c * (1 / threeq (n + 1 : ℝ)) := fun n _ => by have := t0 n; positivity
  calc _ ≤ ENNReal.ofReal K * (ENNReal.ofReal s + ∑ n ∈ range N, ENNReal.ofReal (C * J / c * (1 / threeq (n + 1 : ℝ)))) := by gcongr with n _; exact each n
    _ = ENNReal.ofReal (K * (s + C * J / c * ∑ n ∈ range N, 1 / threeq (n + 1 : ℝ))) := by
        rw [← ENNReal.ofReal_sum_of_nonneg q2, ← ENNReal.ofReal_add s0 (sum_nonneg q2), ← ENNReal.ofReal_mul K0, ← mul_sum]
    _ ≤ _ := ENNReal.ofReal_le_ofReal (by
        have h1 := mul_le_mul_of_nonneg_left H1 (mul_nonneg K0 s0)
        have h2 := mul_le_mul_of_nonneg_left (quarters N) (mul_nonneg K0 q1)
        nlinarith)

/-! #### From below -/

/-- The test along one direction. -/
lemma one_way {e : k → ℝ} (e1 : e ⬝ᵥ e = 1) (P : Matrix k k ℝ) (w : k → ℝ) :
    stake E L (fun i => (E.bend L i ⬝ᵥ e) • e) = A.a * (e ⬝ᵥ A.Q *ᵥ e) ∧ along P (fun i => (E.bend L i ⬝ᵥ e) • e) = A.a * (e ⬝ᵥ A.Q *ᵥ e) * (e ⬝ᵥ P *ᵥ e)
    ∧ ∑ i, ((E.bend L i ⬝ᵥ e) • e) ⬝ᵥ ((E.bend L i ⬝ᵥ e) • e) = A.a * (e ⬝ᵥ A.Q *ᵥ e) ∧ given_by E Y L w (fun i => (E.bend L i ⬝ᵥ e) • e) = A.a * (e ⬝ᵥ A.Q *ᵥ e) * shows E Y L (E.best L w) e := by
  rw [← A.bends]
  refine ⟨sum_congr rfl fun i _ => ?_, ?_, sum_congr rfl fun i _ => ?_, ?_⟩
  · rw [dotProduct_smul, smul_eq_mul, sq]
  · rw [along, sum_mul]; refine sum_congr rfl fun i _ => ?_
    rw [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]; ring
  · rw [dotProduct_smul, smul_dotProduct, e1, smul_eq_mul, smul_eq_mul]; ring
  · rw [given_by, sum_mul]; refine sum_congr rfl fun i _ => ?_
    simp only [A.shows_is, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring

lemma floor_two (hY : 0 < Y) (hm : 2 ≤ Module.finrank ℝ A.missed) (h : H) : ∃ c : ℝ, 0 < c ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
    ENNReal.ofReal (c * √(N : ℝ)) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  choose e e1 ke ex using fun w => A.miss_two hm (A.Q *ᵥ w)
  have : Nonempty k := by by_contra hk; rw [not_nonempty_iff] at hk; have := e1 0; simp [dotProduct] at this
  have t1 := A.pos.trace_pos
  have t2 := A.pos.inv.trace_pos
  have t3 := (M.pos h).inv.trace_pos
  have a0 := A.a_pos
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  set β := A.a * (1 / A.Q⁻¹.trace) with hβ
  have β0 : 0 < β := by positivity
  have lo : ∀ w, β ≤ A.a * (e w ⬝ᵥ A.Q *ᵥ e w) := fun w => by
    have := least_known A.pos.inv t2 (e w)
    rw [nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 A.pos.isUnit), e1, mul_one] at this
    exact mul_le_mul_of_nonneg_left this a0.le
  have hi : ∀ w, A.a * (e w ⬝ᵥ A.Q *ᵥ e w) ≤ A.a * A.Q.trace := fun w => by
    have := form_le_trace A.pos (e w); rw [e1, mul_one] at this
    exact mul_le_mul_of_nonneg_left this a0.le
  have hP : ∀ w, e w ⬝ᵥ (M.C h)⁻¹ *ᵥ e w ≤ (M.C h)⁻¹.trace := fun w => by have := form_le_trace (M.pos h).inv (e w); rwa [e1, mul_one] at this
  refine ⟨β ^ 2 / (4 * (β ^ 2 + 2 * reach E Y L * (A.a * A.Q.trace) + A.a * A.Q.trace * (M.C h)⁻¹.trace + 2 * 0)), by positivity, fun N hN σ hσ => ?_⟩
  have key := floor_root (M := M) (E := E) (L := L) hY hσ hN h (fun w i => (E.bend L i ⬝ᵥ e w) • e w) (Ω := Set.univ) MeasurableSet.univ (β := β) (A := A.a * A.Q.trace * (M.C h)⁻¹.trace) (G := 0) (Z := 2 * reach E Y L * (A.a * A.Q.trace)) β0 (by positivity) le_rfl (by positivity)
    (fun w _ => by rw [(A.one_way (Y := Y) (e1 w) 1 w).1]; exact lo w)
    (fun w _ => by rw [(A.one_way (Y := Y) (e1 w) _ w).2.1]; exact mul_le_mul (hi w) (hP w) (form_nonneg (M.pos h).inv _) (by positivity))
    (fun w _ => by rw [(A.one_way (Y := Y) (e1 w) 1 w).2.2.2, A.shows_is, ke, ex, dotProduct_zero]; simp)
    (fun w _ => by rw [(A.one_way (Y := Y) (e1 w) 1 w).2.2.1]; exact mul_le_mul_of_nonneg_left (hi w) (by positivity))
  rwa [Measure.restrict_univ, M.bel_one, mul_one] at key

lemma floor_one (hY : 0 < Y) (hm : Module.finrank ℝ A.missed = 1) (h : H) : ∃ c : ℝ, 0 < c ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
    ENNReal.ofReal (c * √√(N : ℝ)) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  obtain ⟨e, lam, l0, e1, ke, hl⟩ := A.miss_one hm
  have : Nonempty k := by by_contra hk; rw [not_nonempty_iff] at hk; simp [dotProduct] at e1
  have S0 := A.pull_pos
  have y0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have r0 := reach_nn (E := E) (Y := Y) (L := L)
  set f := A.Q *ᵥ e with hf
  have fw : ∀ w, e ⬝ᵥ A.Q *ᵥ w = f ⬝ᵥ w := fun w => by rw [form_swap A.pos.1 e w, dotProduct_comm]
  set β := A.a * (e ⬝ᵥ f) with hβ
  have β0 : 0 < β := A.unit_mean e1
  have f0 : f ≠ 0 := fun h0 => by rw [hβ, h0, dotProduct_zero, mul_zero] at β0; exact lt_irrefl _ β0
  have p0 := form_nonneg (M.pos h).inv e
  obtain ⟨c, R, c0, R0, hs⟩ := strip_low f0
  obtain ⟨b, b0, hb⟩ := low_box (M := M) h R
  set T := β ^ 2 / (4 * (β ^ 2 + 2 * reach E Y L * β + β * (e ⬝ᵥ (M.C h)⁻¹ *ᵥ e) + 2 * (β * ((Y ^ 2)⁻¹ * A.pull)))) with hT
  have T0 : 0 < T := by positivity
  refine ⟨T * (b * c), by positivity, fun N hN σ hσ => ?_⟩
  have n1 : (1 : ℝ) ≤ N := by exact_mod_cast Nat.one_le_iff_ne_zero.2 hN.ne'
  have q1 : 1 ≤ √√(N : ℝ) := Real.one_le_sqrt.2 (Real.one_le_sqrt.2 n1)
  have q2 : √√(N : ℝ) ^ 2 = √(N : ℝ) := Real.sq_sqrt (Real.sqrt_nonneg _)
  set q := √√(N : ℝ) with hq
  have qp : 0 < q := by linarith
  have mf : Measurable fun w : k → ℝ => |f ⬝ᵥ w| := continuous_abs.measurable.comp (meas_dot measurable_const measurable_id)
  have mΩ : MeasurableSet {w : k → ℝ | |f ⬝ᵥ w| ≤ 1 / q} := measurableSet_le mf measurable_const
  have key := floor_root (M := M) (E := E) (L := L) hY hσ hN h (fun _ i => (E.bend L i ⬝ᵥ e) • e) (Ω := {w : k → ℝ | |f ⬝ᵥ w| ≤ 1 / q}) mΩ (β := β) (A := β * (e ⬝ᵥ (M.C h)⁻¹ *ᵥ e)) (G := β * ((Y ^ 2)⁻¹ * A.pull)) (Z := 2 * reach E Y L * β) β0 (by positivity) (by positivity) (by positivity)
    (fun w _ => by rw [(A.one_way (Y := Y) e1 1 w).1])
    (fun w _ => by rw [(A.one_way (Y := Y) e1 _ w).2.1])
    (fun w hw => by
      rw [(A.one_way (Y := Y) e1 1 w).2.2.2, A.shows_is, ke, dotProduct_zero, add_zero, fw w, ← hβ, ← q2]
      have h1 : (f ⬝ᵥ w) ^ 2 ≤ (1 / q) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hw 2
      have h2 : q ^ 2 * (f ⬝ᵥ w) ^ 2 ≤ 1 := by
        have := mul_le_mul_of_nonneg_left h1 (sq_nonneg q)
        rwa [← mul_pow q (1 / q), mul_one_div_cancel qp.ne', one_pow] at this
      have := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ β * ((Y ^ 2)⁻¹ * A.pull))
      linarith)
    (fun w _ => by rw [(A.one_way (Y := Y) e1 1 w).2.2.1])
  refine le_trans ?_ key
  have in_box : ENNReal.ofReal (b * (c * (1 / q))) ≤ ∫⁻ w in {w : k → ℝ | |f ⬝ᵥ w| ≤ 1 / q}, M.bel h w := by
    set B := {w : k → ℝ | |f ⬝ᵥ w| ≤ 1 / q ∧ ∀ i, |w i| ≤ R} with hB
    have mB : MeasurableSet B := by
      have : B = {w : k → ℝ | |f ⬝ᵥ w| ≤ 1 / q} ∩ ⋂ i, {w | |w i| ≤ R} := by ext w; simp [hB]
      rw [this]
      exact mΩ.inter (MeasurableSet.iInter fun i => measurableSet_le (continuous_abs.measurable.comp (measurable_pi_apply i)) measurable_const)
    calc _ = ENNReal.ofReal b * ENNReal.ofReal (c * (1 / q)) := ENNReal.ofReal_mul b0.le
      _ ≤ ENNReal.ofReal b * volume B := by gcongr; exact hs _ (by positivity) ((div_le_one qp).2 q1)
      _ = ∫⁻ _ in B, ENNReal.ofReal b := by rw [lintegral_const, Measure.restrict_apply_univ]
      _ ≤ ∫⁻ w in B, M.bel h w := setLIntegral_mono' mB fun w hw => hb w hw.2
      _ ≤ _ := lintegral_mono_set fun w hw => hw.1
  calc _ = ENNReal.ofReal (T * √(N : ℝ)) * ENNReal.ofReal (b * (c * (1 / q))) := by
        rw [← ENNReal.ofReal_mul (by positivity)]; congr 1; rw [← q2]; field_simp
    _ ≤ _ := by gcongr

/-- **The order, for the agent and for any.** -/
theorem orders [Nonempty k] (hY : 0 < Y) (h : H) : ∃ c C : ℝ, 0 < c ∧ 0 < C ∧ ∀ N : ℕ, 0 < N →
    (∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act → ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal (C * order (Module.finrank ℝ A.missed) N))
    ∧ ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) → ENNReal.ofReal (c * order (Module.finrank ℝ A.missed) N) ≤ ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  rcases Nat.lt_or_ge (Module.finrank ℝ A.missed) 2 with hm | hm
  · rcases Nat.lt_or_ge (Module.finrank ℝ A.missed) 1 with h0 | h1
    · have h0 : Module.finrank ℝ A.missed = 0 := by omega
      obtain ⟨C, C0, hC⟩ := A.upper_none (M := M) hY h0 h
      obtain ⟨i, hi⟩ := A.some_bend
      obtain ⟨c, c0, hc⟩ := floor_some (M := M) hi hY h
      exact ⟨c, C, c0, C0, fun N hN => by simp only [h0, order, ite_true]; exact ⟨hC N hN, hc N hN⟩⟩
    · have h1 : Module.finrank ℝ A.missed = 1 := by omega
      obtain ⟨C, C0, hC⟩ := A.upper_one (M := M) hY h1 h
      obtain ⟨c, c0, hc⟩ := A.floor_one (M := M) hY h1 h
      exact ⟨c, C, c0, C0, fun N hN => by simp only [h1, order, one_ne_zero, ite_false, ite_true]; exact ⟨hC N hN, hc N hN⟩⟩
  · obtain ⟨c, c0, hc⟩ := A.floor_two (M := M) hY hm h
    obtain ⟨C, C0, hC⟩ := upper_some (E := E) (L := L) (M := M) hY h
    refine ⟨c, C, c0, C0, fun N hN => ?_⟩
    simp only [order, show Module.finrank ℝ A.missed ≠ 0 by omega, show Module.finrank ℝ A.missed ≠ 1 by omega, ite_false]
    exact ⟨hC N hN, hc N hN⟩

include A in
/-- **Within one factor of any agent, however long the life.** -/
theorem near_any [Nonempty k] (hY : 0 < Y) (h : H) : ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) → Least E M L act → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  obtain ⟨c, C, c0, C0, hcC⟩ := A.orders (M := M) hY h
  refine ⟨C / c, by positivity, fun N hN act ha hl σ hσ => ((hcC N hN).1 act ha hl).trans ?_⟩
  refine le_trans (le_of_eq ?_) (mul_le_mul' le_rfl ((hcC N hN).2 σ hσ))
  rw [← ENNReal.ofReal_mul (by positivity)]; congr 1; field_simp
end Alike
end Orders
end Part15

section Part16
/-! ### A kicked chain -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes

section Chain
variable {k ι O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [DecidableEq ι] [Fintype O] {S L : ℕ}

/-- **A kicked chain.** `S` acts, each a list `u s`; the paid place `l` is `Σ_s R l s • B (u s)` and a kick `κ l o`; the episode costs `Σ_s Σ_t T s t (u s · G u t) / 2`. -/
noncomputable def chain (p : O → ℝ) (nn : ∀ o, 0 ≤ p o) (one : ∑ o, p o = 1) (B : Matrix k ι ℝ) (R : ℕ → Fin S → ℝ) (κ : ℕ → O → k → ℝ) {T : Matrix (Fin S) (Fin S) ℝ} (hT : T.PosDef) {G : Matrix ι ι ℝ} (hG : G.PosDef) :
    Linear k (Fin S × ι) O where
  p := p
  nn := nn
  one := one
  c := κ
  Z l _ := of fun i a => R l a.1 * B i a.2
  H := kroneckerMap (· * ·) T G
  pos := hT.kronecker hG
  q := 0
  f := 0

variable {p : O → ℝ} {nn : ∀ o, 0 ≤ p o} {one : ∑ o, p o = 1} {B : Matrix k ι ℝ} {R : ℕ → Fin S → ℝ} {κ : ℕ → O → k → ℝ} {T : Matrix (Fin S) (Fin S) ℝ} {hT : T.PosDef} {G : Matrix ι ι ℝ} {hG : G.PosDef}

/-- How much all paid places gain by the act `s`. -/
def gain (R : ℕ → Fin S → ℝ) (L : ℕ) (s : Fin S) : ℝ := ∑ l ∈ range L, R l s

lemma chain_slope (w : k → ℝ) : ((chain p nn one B R κ hT hG).slope L)ᵀ *ᵥ w = fun a => gain R L a.1 * (Bᵀ *ᵥ w) a.2 := by
  have e : (chain p nn one B R κ hT hG).slope L = of fun i a => gain R L a.1 * B i a.2 := by
    ext i a
    simp only [Linear.slope, chain, Matrix.sum_apply, Matrix.smul_apply, of_apply, smul_eq_mul]
    rw [← sum_mul, one, one_mul, gain, sum_mul]
  rw [e]; ext a
  simp only [mulVec, dotProduct, transpose_apply, of_apply, mul_sum]
  exact sum_congr rfl fun i _ => by ring

lemma kron_vec (P : Matrix (Fin S) (Fin S) ℝ) (Q : Matrix ι ι ℝ) (x : Fin S → ℝ) (y : ι → ℝ) : kroneckerMap (· * ·) P Q *ᵥ (fun a => x a.1 * y a.2) = fun a => (P *ᵥ x) a.1 * (Q *ᵥ y) a.2 := by
  ext a
  simp only [mulVec, dotProduct, kroneckerMap_apply]
  rw [Fintype.sum_prod_type, sum_mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

lemma kron_dot (x x' : Fin S → ℝ) (y y' : ι → ℝ) : (fun a : Fin S × ι => x a.1 * y a.2) ⬝ᵥ (fun a => x' a.1 * y' a.2) = (x ⬝ᵥ x') * (y ⬝ᵥ y') := by
  simp only [dotProduct]
  rw [Fintype.sum_prod_type, sum_mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

/-- The chain is such a body, if its acts reach every direction, some act is worth something, and the kicks have mean nought. -/
noncomputable def chain_alike (hB : (B * G⁻¹ * Bᵀ).PosDef) (hR : gain R L ≠ 0) (calm : ∀ l ∈ range L, ∑ o, p o • κ l o = 0) : Alike (chain p nn one B R κ hT hG) L where
  Q := B * G⁻¹ * Bᵀ
  pos := hB
  a := gain R L ⬝ᵥ T⁻¹ *ᵥ gain R L
  a_pos := by have := hT.inv.dotProduct_mulVec_pos hR; rwa [star_trivial] at this
  bends y := by
    rw [Linear.bend_sq, chain_slope]
    have : (chain p nn one B R κ hT hG).H⁻¹ = kroneckerMap (· * ·) T⁻¹ G⁻¹ := inv_kronecker T G
    rw [this, kron_vec, kron_dot, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec y B, ← mulVec_transpose]
  ς l := R l ⬝ᵥ T⁻¹ *ᵥ gain R L
  κ := κ
  key l hl o w := by
    have : (chain p nn one B R κ hT hG).H⁻¹ = kroneckerMap (· * ·) T⁻¹ G⁻¹ := inv_kronecker T G
    have b : (chain p nn one B R κ hT hG).best L w = fun a => (T⁻¹ *ᵥ gain R L) a.1 * (G⁻¹ *ᵥ (Bᵀ *ᵥ w)) a.2 := by
      rw [Linear.best, this, show (chain p nn one B R κ hT hG).q = 0 from rfl, sub_zero, chain_slope, kron_vec]
    change κ l o + (of fun i (a : Fin S × ι) => R l a.1 * B i a.2) *ᵥ _ = _
    rw [b, add_comm]; congr 1; ext i
    rw [← mulVec_mulVec, ← mulVec_mulVec, Pi.smul_apply, smul_eq_mul]
    exact kron_dot (R l) _ (B i) _
  calm := calm
  some := by
    by_contra! h
    have a0 := hT.inv.dotProduct_mulVec_pos hR
    rw [star_trivial] at a0
    have e : gain R L ⬝ᵥ T⁻¹ *ᵥ gain R L = ∑ l ∈ range L, R l ⬝ᵥ T⁻¹ *ᵥ gain R L := by
      rw [← sum_dotProduct]; congr 1; ext s; rw [Finset.sum_apply]; rfl
    rw [e, sum_eq_zero h] at a0; exact lt_irrefl _ a0
end Chain
end Part16

section Part17
/-! ### Answers to the kicks -/

open Gaussian PricedEpisodes KeepLiving LeastPlan LinearEpisodes

section Answer
variable {k α β O : Type*} [Fintype k] [DecidableEq k] [Fintype α] [DecidableEq α] [Fintype β] [DecidableEq β] [Fintype O] {L : ℕ}

/-- The numbers of the long list that are lived in the course `o`. -/
def pick (at_ : O → α → β) (o : O) : Matrix α β ℝ := of fun a b => if at_ o a = b then 1 else 0
/-- The long list that answers nothing. -/
def flat (base : β → α) : Matrix β α ℝ := of fun b a => if base b = a then 1 else 0

lemma pick_vec (at_ : O → α → β) (o : O) (u : β → ℝ) : pick at_ o *ᵥ u = fun a => u (at_ o a) := by
  ext a; simp [pick, mulVec, dotProduct]

lemma flat_vec (base : β → α) (u : α → ℝ) : flat base *ᵥ u = fun b => u (base b) := by
  ext a; simp [flat, mulVec, dotProduct]

lemma pick_flat {at_ : O → α → β} {base : β → α} (hb : ∀ o a, base (at_ o a) = a) (o : O) (u : α → ℝ) : pick at_ o *ᵥ (flat base *ᵥ u) = u := by
  rw [flat_vec, pick_vec]; simp only [hb]

/-- **Answers to the kicks.** For each act there is now a number for each story of kicks that can have been seen by then: in the course `o` the number `a` of the short list is `u (at_ o a)`. The costs may hang on the kicks too (`g o`: what they lay on the acts). -/
noncomputable def answered (E : Linear k α O) (at_ : O → α → β) (hat : ∀ b, ∃ o a, 0 < E.p o ∧ at_ o a = b) (g : O → α → ℝ) : Linear k β O where
  p := E.p
  nn := E.nn
  one := E.one
  c := E.c
  Z l o := E.Z l o * pick at_ o
  H := ∑ o, E.p o • ((pick at_ o)ᵀ * E.H * pick at_ o)
  pos := by
    have t1 : (E.H)ᵀ = E.H := by have := E.pos.1; rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
    have f : ∀ u : β → ℝ, u ⬝ᵥ (∑ o, E.p o • ((pick at_ o)ᵀ * E.H * pick at_ o)) *ᵥ u = ∑ o, E.p o * ((pick at_ o *ᵥ u) ⬝ᵥ E.H *ᵥ (pick at_ o *ᵥ u)) := fun u => by
      rw [sum_mulVec, dotProduct_sum]
      refine sum_congr rfl fun o _ => ?_
      rw [smul_mulVec, dotProduct_smul, smul_eq_mul, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
    refine PosDef.of_dotProduct_mulVec_pos ?_ fun u hu => ?_
    · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_sum]
      refine sum_congr rfl fun o _ => ?_
      rw [transpose_smul, transpose_mul, transpose_mul, transpose_transpose, t1, Matrix.mul_assoc]
    · rw [star_trivial, f]
      obtain ⟨b, hb⟩ := Function.ne_iff.1 hu
      obtain ⟨o, a, po, e⟩ := hat b
      refine sum_pos' (fun o _ => mul_nonneg (E.nn o) (form_nonneg E.pos _)) ⟨o, mem_univ _, mul_pos po ?_⟩
      have := E.pos.dotProduct_mulVec_pos (x := pick at_ o *ᵥ u) fun h0 => hb (by have := congrFun h0 a; rw [pick_vec] at this; change u (at_ o a) = 0 at this; rwa [e] at this)
      rwa [star_trivial] at this
  q := ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.q + g o))
  f := E.f

variable {E : Linear k α O} {at_ : O → α → β} {hat : ∀ b, ∃ o a, 0 < E.p o ∧ at_ o a = b} {g : O → α → ℝ}

/-- An episode costs the mean over the courses of what the list lived there costs. -/
lemma answered_fare (u : β → ℝ) : ((answered E at_ hat g).body L).fare u = ∑ o, E.p o * ((E.body L).fare (fun a => u (at_ o a)) + g o ⬝ᵥ fun a => u (at_ o a)) := by
  simp only [← pick_vec]
  change 1 / 2 * (u ⬝ᵥ (∑ o, E.p o • ((pick at_ o)ᵀ * E.H * pick at_ o)) *ᵥ u) + (∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.q + g o))) ⬝ᵥ u + E.f = ∑ o, E.p o * (1 / 2 * ((pick at_ o *ᵥ u) ⬝ᵥ E.H *ᵥ (pick at_ o *ᵥ u)) + E.q ⬝ᵥ (pick at_ o *ᵥ u) + E.f + g o ⬝ᵥ (pick at_ o *ᵥ u))
  have e1 : u ⬝ᵥ (∑ o, E.p o • ((pick at_ o)ᵀ * E.H * pick at_ o)) *ᵥ u = ∑ o, E.p o * ((pick at_ o *ᵥ u) ⬝ᵥ E.H *ᵥ (pick at_ o *ᵥ u)) := by
    rw [sum_mulVec, dotProduct_sum]
    refine sum_congr rfl fun o _ => ?_
    rw [smul_mulVec, dotProduct_smul, smul_eq_mul, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  have e2 : (∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.q + g o))) ⬝ᵥ u = ∑ o, E.p o * (E.q ⬝ᵥ (pick at_ o *ᵥ u) + g o ⬝ᵥ (pick at_ o *ᵥ u)) := by
    rw [sum_dotProduct]
    refine sum_congr rfl fun o _ => ?_
    rw [smul_dotProduct, smul_eq_mul, mulVec_transpose, ← dotProduct_mulVec, add_dotProduct]
  have e3 : E.f = ∑ o, E.p o * E.f := by rw [← sum_mul, E.one, one_mul]
  rw [e1, e2]; conv_lhs => rw [e3]
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun o _ => by ring

/-- The places met are those of the list lived in that course. -/
lemma answered_key (l : ℕ) (u : β → ℝ) (o : O) : ((answered E at_ hat g).body L).key l u o = (E.body L).key l (fun a => u (at_ o a)) o := by
  rw [← pick_vec]
  change E.c l o + (E.Z l o * pick at_ o) *ᵥ u = E.c l o + E.Z l o *ᵥ _
  rw [mulVec_mulVec]

/-- **Who may answer the kicks lives a body of the same kind**, if what the acts do doesn't hang on the kicks. Only the kicks change: `κ` with what the best answers do to them. -/
theorem answers (A : Alike E L) {base : β → α} (hb : ∀ o a, base (at_ o a) = a) (hZ : ∀ l ∈ range L, ∀ o o', E.Z l o = E.Z l o') (hg : ∑ o, E.p o • g o = 0) :
    ∃ A' : Alike (answered E at_ hat g) L, A'.Q = A.Q ∧ A'.a = A.a ∧ A'.ς = A.ς ∧ (g = 0 → A'.κ = A.κ) := by
  set F := answered E at_ hat g with hF
  have hu := (Matrix.isUnit_iff_isUnit_det _).1 F.pos.isUnit
  have hu0 := (Matrix.isUnit_iff_isUnit_det _).1 E.pos.isUnit
  have FH : ∀ u, F.H *ᵥ u = ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.H *ᵥ (pick at_ o *ᵥ u))) := fun u => by
    change (∑ o, E.p o • ((pick at_ o)ᵀ * E.H * pick at_ o)) *ᵥ u = _
    rw [sum_mulVec]; refine sum_congr rfl fun o _ => ?_
    rw [smul_mulVec, ← mulVec_mulVec, ← mulVec_mulVec]
  have Eslope : ∀ o, E.slope L = ∑ l ∈ range L, E.Z l o := fun o => by
    have : ∀ o', ∑ l ∈ range L, E.Z l o' = ∑ l ∈ range L, E.Z l o := fun o' => sum_congr rfl fun l hl => hZ l hl _ _
    simp only [Linear.slope, this]; rw [← Finset.sum_smul, E.one, one_smul]
  have Fslope : ∀ w, (F.slope L)ᵀ *ᵥ w = ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ ((E.slope L)ᵀ *ᵥ w)) := fun w => by
    have : F.slope L = ∑ o, E.p o • (E.slope L * pick at_ o) := by
      refine sum_congr rfl fun o _ => ?_
      rw [Eslope o, Matrix.sum_mul]; rfl
    rw [this, transpose_sum, sum_mulVec]; refine sum_congr rfl fun o _ => ?_
    rw [transpose_smul, smul_mulVec, transpose_mul, mulVec_mulVec]
  have flat_H : ∀ x, F.H *ᵥ (flat base *ᵥ x) = ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.H *ᵥ x)) := fun x => by rw [FH]; simp only [pick_flat hb]
  set r := -(F.H⁻¹ *ᵥ ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ g o)) with hr
  have best : ∀ w, F.best L w = flat base *ᵥ E.best L w + r := fun w => by
    have h1 : F.H *ᵥ (flat base *ᵥ E.best L w + r) = (F.slope L)ᵀ *ᵥ w - F.q := by
      rw [mulVec_add, flat_H, hr, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec, Fslope, Linear.best, mulVec_mulVec, mul_nonsing_inv _ hu0, one_mulVec]
      change _ = _ - ∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ (E.q + g o))
      simp only [mulVec_sub, mulVec_add, smul_sub, smul_add, sum_sub_distrib, sum_add_distrib]; abel
    rw [Linear.best, ← h1, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have flat_pick : ∀ (o : O) (x : α → ℝ), (flat base)ᵀ *ᵥ ((pick at_ o)ᵀ *ᵥ x) = x := fun o x => by
    have h1 : pick at_ o * flat base = 1 := by
      refine Matrix.ext fun a a' => ?_
      calc (pick at_ o * flat base) a a' = (pick at_ o *ᵥ fun b => flat base b a') a := rfl
        _ = (1 : Matrix α α ℝ) a a' := by rw [pick_vec]; exact congrArg (fun x => if x = a' then (1 : ℝ) else 0) (hb o a)
    rw [mulVec_mulVec, ← transpose_mul, h1, transpose_one, one_mulVec]
  have r_mean : ∑ o, E.p o • (pick at_ o *ᵥ r) = 0 := by
    have h1 : F.H *ᵥ r = -∑ o, E.p o • ((pick at_ o)ᵀ *ᵥ g o) := by rw [hr, mulVec_neg, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
    have h2 := congrArg ((flat base)ᵀ *ᵥ ·) h1
    simp only [FH, mulVec_neg, mulVec_sum, mulVec_smul, flat_pick, hg, neg_zero] at h2
    have h3 : E.H *ᵥ ∑ o, E.p o • (pick at_ o *ᵥ r) = 0 := by rw [mulVec_sum]; simpa only [mulVec_smul] using h2
    have h4 := congrArg (E.H⁻¹ *ᵥ ·) h3
    simpa only [mulVec_mulVec, nonsing_inv_mul _ hu0, one_mulVec, mulVec_zero] using h4
  refine ⟨{ Q := A.Q, pos := A.pos, a := A.a, a_pos := A.a_pos, bends := fun y => ?_, ς := A.ς, κ := fun l o => A.κ l o + E.Z l o *ᵥ (pick at_ o *ᵥ r), key := fun l hl o w => ?_, calm := fun l hl => ?_, some := A.some }, rfl, rfl, rfl, fun g0 => ?_⟩
  · rw [← A.bends, Linear.bend_sq, Linear.bend_sq]
    have h1 : F.H⁻¹ *ᵥ ((F.slope L)ᵀ *ᵥ y) = flat base *ᵥ (E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ y)) := by
      have : F.H *ᵥ (flat base *ᵥ (E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ y))) = (F.slope L)ᵀ *ᵥ y := by
        rw [flat_H, Fslope, mulVec_mulVec _ E.H, mul_nonsing_inv _ hu0, one_mulVec]
      rw [← this, mulVec_mulVec _ F.H⁻¹, nonsing_inv_mul _ hu, one_mulVec]
    rw [h1, Fslope, sum_dotProduct]
    have : ∀ o, (E.p o • ((pick at_ o)ᵀ *ᵥ ((E.slope L)ᵀ *ᵥ y))) ⬝ᵥ flat base *ᵥ (E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ y)) = E.p o * (((E.slope L)ᵀ *ᵥ y) ⬝ᵥ E.H⁻¹ *ᵥ ((E.slope L)ᵀ *ᵥ y)) := fun o => by
      rw [smul_dotProduct, smul_eq_mul, mulVec_transpose, ← dotProduct_mulVec, pick_flat hb]
    simp only [this]; rw [← sum_mul, E.one, one_mul]
  · have h1 := A.key l hl o w
    change E.c l o + (E.Z l o * pick at_ o) *ᵥ F.best L w = _
    change E.c l o + E.Z l o *ᵥ E.best L w = _ at h1
    rw [best, ← mulVec_mulVec, mulVec_add, mulVec_add, pick_flat hb, ← add_assoc, h1, add_assoc]
  · change ∑ o, E.p o • (A.κ l o + E.Z l o *ᵥ (pick at_ o *ᵥ r)) = 0
    simp only [smul_add, sum_add_distrib]
    rw [A.calm l hl, zero_add]
    by_cases hO : Nonempty O
    · obtain ⟨o₀⟩ := hO
      have : ∀ o, E.p o • E.Z l o *ᵥ (pick at_ o *ᵥ r) = E.Z l o₀ *ᵥ (E.p o • (pick at_ o *ᵥ r)) := fun o => by rw [mulVec_smul, hZ l hl o o₀]
      simp only [this]; rw [← mulVec_sum, r_mean, mulVec_zero]
    · rw [not_nonempty_iff] at hO; simp
  · have r0 : r = 0 := by rw [hr, g0]; simp
    ext l o i; simp [r0]
end Answer

section One
open ByDone hiding count_done then_known
variable {k α O H : Type*} [Fintype k] [DecidableEq k] [Nonempty k] [Fintype α] [DecidableEq α] [Fintype O] [MeasurableSpace H] {L : ℕ} {Y : ℝ} {E : Linear k α O}

/-- **One agent for all lives.** It isn't told how long it lives. -/
theorem one_agent (A : Alike E L) (M : Mind k H Y) (hY : 0 < Y) : ∃ act : ℕ → H → α → ℝ, (∀ n, Measurable (act n)) ∧ Least E M L act ∧ ∀ h, ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → α → ℝ, (∀ n, Measurable (σ n)) →
    ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (E.body L).lose M (E.peak L) σ N w h := by
  obtain ⟨i, hi⟩ := A.some_bend
  obtain ⟨act, ha, hl⟩ := there_is E L M hY hi
  refine ⟨act, ha, hl, fun h => ?_⟩
  obtain ⟨K, K0, hK⟩ := A.near_any (M := M) hY h
  exact ⟨K, K0, fun N hN σ hσ => hK N hN act ha hl σ hσ⟩

/-- A kicked chain in which agent and rivals answer the kicks: act `s` may hang on what is seen by then (`seen s o`). -/
theorem kicked_chain {ι : Type*} [Fintype ι] [DecidableEq ι] {S : ℕ} {W : Fin S → Type*} [∀ s, Fintype (W s)] [∀ s, DecidableEq (W s)] (seen : ∀ s, O → W s)
    {p : O → ℝ} {nn : ∀ o, 0 ≤ p o} {one : ∑ o, p o = 1} {B : Matrix k ι ℝ} {R : ℕ → Fin S → ℝ} {κ : ℕ → O → k → ℝ} {T : Matrix (Fin S) (Fin S) ℝ} {hT : T.PosDef} {G : Matrix ι ι ℝ} {hG : G.PosDef} {g : O → Fin S × ι → ℝ}
    (hB : (B * G⁻¹ * Bᵀ).PosDef) (hR : gain R L ≠ 0) (calm : ∀ l ∈ range L, ∑ o, p o • κ l o = 0) (hg : ∑ o, p o • g o = 0) (met : ∀ s (x : W s), ∃ o, 0 < p o ∧ seen s o = x)
    (M : Mind k H Y) (hY : 0 < Y) :
    ∃ hat, ∃ act : ℕ → H → (Σ s, W s) × ι → ℝ, (∀ n, Measurable (act n)) ∧ ∀ h, ∃ K : ℝ, 0 < K ∧ ∀ N : ℕ, 0 < N → ∀ σ : ℕ → H → (Σ s, W s) × ι → ℝ, (∀ n, Measurable (σ n)) →
      let F := answered (chain p nn one B R κ hT hG) (fun o a => ((⟨a.1, seen a.1 o⟩ : Σ s, W s), a.2)) hat g
      ∫⁻ w, M.bel h w * (F.body L).lose M (F.peak L) (run act N) N w h ≤ ENNReal.ofReal K * ∫⁻ w, M.bel h w * (F.body L).lose M (F.peak L) σ N w h := by
  have hat : ∀ b : (Σ s, W s) × ι, ∃ (o : O) (a : Fin S × ι), 0 < (chain p nn one B R κ hT hG).p o ∧ ((⟨a.1, seen a.1 o⟩ : Σ s, W s), a.2) = b := fun ⟨⟨s, x⟩, j⟩ => by
    obtain ⟨o, po, e⟩ := met s x
    exact ⟨o, (s, j), po, by simp [e]⟩
  obtain ⟨A', _⟩ := answers (hat := hat) (g := g) (chain_alike hB hR calm) (base := fun b => (b.1.1, b.2)) (fun _ _ => rfl) (fun _ _ _ _ => rfl) hg
  obtain ⟨act, ha, _, h⟩ := one_agent A' M hY
  exact ⟨hat, act, ha, h⟩
end One
end Part17

end LinearKicks
end Bamdp

#print axioms Bamdp.LinearKicks.any_kicks
#print axioms Bamdp.LinearKicks.between
#print axioms Bamdp.LinearKicks.by_shown
#print axioms Bamdp.LinearKicks.by_probe
#print axioms Bamdp.LinearKicks.floor_log
#print axioms Bamdp.LinearKicks.there_is
#print axioms Bamdp.LinearKicks.Alike.orders
#print axioms Bamdp.LinearKicks.Alike.near_any
#print axioms Bamdp.LinearKicks.chain_alike
#print axioms Bamdp.LinearKicks.answers
#print axioms Bamdp.LinearKicks.one_agent
#print axioms Bamdp.LinearKicks.kicked_chain
