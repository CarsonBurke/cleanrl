import BamdpOnRecord

/-!
# The equation over the history, asked of one life: checks by an independent reader

* `any_policy`: without a discount and before the end of life is seen, claims exist that fulfil `claim(h, a) = pay + claim(h', best act at h')` exactly, at every history, act and outcome, in every body, with whatever policy one likes as the best one. So a small error in that equation is no evidence for the claims or for the acts.
* `end_pins`: what makes it one solution is the end, where the claim is 0. One life sees that only when it is over.
* `loop_pins`: with the place of the body alone in the claim the pays round a loop have to add to 0 or no claim fits. Histories have no loops.
* `truth_costs`: right claims don't have the least squared error over links whose outcome teaches something. The least error halves what the lesson is claimed to be worth, and a third act is then taken wrongly.
* `left_out`: what is left out if both sides are read from one memory.
-/

namespace Bamdp
namespace HistoryChecks
open Finset

section Any
variable {A O : Type*} [Fintype A] [Nonempty A] [DecidableEq A]

/-- All paid so far, and 1 for each act that wasn't `g`'s. -/
def sofar (g : List (A × O × ℝ) → A) : List (A × O × ℝ) → ℝ
  | [] => 0
  | (a, _, r) :: h => sofar g h + r + if a = g h then 0 else 1

/-- Any `g`, any outcome `o`, any pay `r`. -/
theorem any_policy (g : List (A × O × ℝ) → A) : ∃ claim : List (A × O × ℝ) → A → ℝ,
    (∀ h a o r, claim h a = r + univ.sup' univ_nonempty (claim ((a, o, r) :: h))) ∧ ∀ h a, a ≠ g h → claim h a < claim h (g h) := by
  let claim : List (A × O × ℝ) → A → ℝ := fun h a => -sofar g h - if a = g h then 0 else 1
  have top : ∀ h, univ.sup' univ_nonempty (claim h) = -sofar g h := fun h => by
    refine le_antisymm (sup'_le univ_nonempty _ fun a _ => ?_) ?_
    · simp only [claim]; split_ifs <;> linarith
    · refine le_trans (le_of_eq ?_) (le_sup' (claim h) (mem_univ (g h))); simp [claim]
  refine ⟨claim, fun h a o r => ?_, fun h a ha => ?_⟩
  · rw [top]; simp only [claim, sofar]; ring
  · simp [claim, ha]

/-- `q` the chance of what comes, `r` its pay, `n` acts left. -/
theorem end_pins [Fintype O] (q r : List (A × O × ℝ) → A → O → ℝ) (c d : ℕ → List (A × O × ℝ) → A → ℝ) (hc0 : ∀ h a, c 0 h a = 0) (hd0 : ∀ h a, d 0 h a = 0)
    (hc : ∀ n h a, c (n + 1) h a = ∑ o, q h a o * (r h a o + univ.sup' univ_nonempty (c n ((a, o, r h a o) :: h))))
    (hd : ∀ n h a, d (n + 1) h a = ∑ o, q h a o * (r h a o + univ.sup' univ_nonempty (d n ((a, o, r h a o) :: h)))) : c = d := by
  funext n
  induction n with
  | zero => funext h a; rw [hc0, hd0]
  | succ n ih => funext h a; rw [hc, hd, ih]
end Any

/-- A claim of the place alone, along links that end where they began. -/
theorem loop_pins {S : Type*} (claim : S → ℝ) (s : ℕ → S) (r : ℕ → ℝ) (n : ℕ) (link : ∀ t < n, claim (s t) - claim (s (t + 1)) = r t) (back : s n = s 0) : ∑ t ∈ range n, r t = 0 := by
  rw [← sum_congr rfl fun t ht => link t (mem_range.1 ht), sum_range_sub', back, sub_self]

/-- An act pays 0 and shows, one time in two, that the next pays 1, else that it pays 0. `q` its claim, `v1`, `v0` those after it. The end is given here, else 0 error is reached by `any_policy`. -/
theorem truth_costs :
    let miss : ℝ → ℝ → ℝ → ℝ := fun q v1 v0 => ((q - v1) ^ 2 + (q - v0) ^ 2) / 2 + ((v1 - 1) ^ 2 + (v0 - 0) ^ 2) / 2
    miss (1 / 2) 1 0 = 1 / 4 ∧ miss (1 / 2) (3 / 4) (1 / 4) = 1 / 8 ∧ (∀ q v1 v0, 1 / 8 ≤ miss q v1 v0) ∧ ((3 / 4 : ℝ) < 4 / 5 ∧ (4 / 5 : ℝ) < 1) := by
  refine ⟨by norm_num, by norm_num, fun q v1 v0 => ?_, by norm_num⟩
  nlinarith [sq_nonneg (v1 - (q + 1) / 2), sq_nonneg (v0 - q / 2), sq_nonneg (q - 1 / 2)]

/-- `m t` is a memory as it was at `t`, `x t` place, act and acts left. First sum: each side read from its own moment. Second: both sides from the moment before the act. They part by what each act changed in the claims of the place it led to. -/
theorem left_out {X M : Type*} (claim : M → X → ℝ) (m : ℕ → M) (x : ℕ → X) (n : ℕ) :
    ∑ t ∈ range n, (claim (m t) (x t) - claim (m (t + 1)) (x (t + 1))) = ∑ t ∈ range n, (claim (m t) (x t) - claim (m t) (x (t + 1))) - ∑ t ∈ range n, (claim (m (t + 1)) (x (t + 1)) - claim (m t) (x (t + 1))) := by
  rw [← sum_sub_distrib]; exact sum_congr rfl fun t _ => by ring
end HistoryChecks
end Bamdp

#print axioms Bamdp.HistoryChecks.any_policy
#print axioms Bamdp.HistoryChecks.end_pins
#print axioms Bamdp.HistoryChecks.loop_pins
#print axioms Bamdp.HistoryChecks.truth_costs
#print axioms Bamdp.HistoryChecks.left_out
