import SelfBootstrapRegret
import RateCostClosure

/-!
# A line observed on a single life, with no fitted terminal claim

The episodes in the Bayes model reset independently given the fixed world.
One behavior may itself be a program learning on every turn of an episode. The
state of the continuation includes any memory it writes for later episodes.
Let rᵢ denote the actual pay of episode i, numbering from zero. For any fixed
prefix k and n further uses, the label

    r₀ + ... + r_{k-1} + n r_k

has mean at most W(k+n). It measures following this learner until k and
reusing the program then held. Reuse means the same starting memory and
program for each fresh episode, with fresh randomization and no later write
carried between repetitions. It is a feasible comparison, not a reset of
the actual learner's memory. No such repetition is needed to form the label.

The inequality is for the expectation of a specified comparison. It is not
a bound for the maximum of noisy labels. A terminal pay innovation of
conditional variance s² contributes n² s² to conditional label variance.
The learner may subsequently earn less than the rate it could have frozen.
-/

open Finset RateCostClosure

namespace SelfBootstrapRegret.EpisodicBayesModel
noncomputable section

variable {Ω X O S : Type*} [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- A supplied learner on arbitrary states. B is the observer's conditional
    belief given the full history. It need not be stored by the learner.
    Include history itself in S if necessary. The pay need only match in
    conditional mean. No independence between the outcome and pay is assumed. -/
structure Follows (T : Write S O) (B : S → Belief Ω) (run : S → X) : Prop where
  law : ∀ s o, T.prob s o = M.obsProb (B s) (run s) o
  mean : ∀ s, T.b s = M.meanPay (B s) (run s)
  update : ∀ s o, 0 < T.prob s o → B (T.next s o) = M.post (B s) (run s) o

variable {M} {T : Write S O} {B : S → Belief Ω} {run : S → X}

theorem Follows.hold_le (h : M.Follows T B run) (n : ℕ) (s : S) :
    (n : ℝ) * T.b s ≤ M.W n (B s) := by
  rw [h.mean]
  have h1 := M.learningValue_nonneg n (B s)
  unfold G at h1
  exact (mul_le_mul_of_nonneg_left (M.meanPay_le_greedyPay (B s) (run s))
    (Nat.cast_nonneg n)).trans (sub_nonneg.mp h1)

/-- One-step domination for a supplied rule and a lower continuation. -/
theorem Follows.backup_le (h : M.Follows T B run) (n : ℕ) (s : S) (f : S → ℝ)
    (hf : ∀ t, f t ≤ M.W n (B t)) :
    T.b s + T.P f s ≤ M.W (n+1) (B s) := by
  refine le_trans ?_ (M.W_succ_ge n (B s) (run s))
  rw [h.mean, T.P_apply]
  apply add_le_add_right
  refine sum_le_sum fun o _ => ?_
  rw [← h.law s o]
  rcases (T.nonneg s o).eq_or_lt with hz | hp
  · simp [← hz]
  · rw [← h.update s o hp]
    exact mul_le_mul_of_nonneg_left (hf _) hp.le

/-- The expected value of the label computed on a single lived prefix.
    At k=0 this is just n times the coming episode's conditional mean. -/
theorem Follows.lived_line (h : M.Follows T B run) (k n : ℕ) (s : S) :
    T.paid k s + (n : ℝ) * T.ahead T.b k s ≤ M.W (k+n) (B s) := by
  induction k generalizing s with
  | zero => simpa only [Write.paid, Write.ahead, Pi.zero_apply, zero_add]
      using h.hold_le n s
  | succ k ih =>
    have he := h.backup_le (k+n) s (T.paid k + (n : ℝ) • T.ahead T.b k) ih
    rw [map_add, map_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, ← add_assoc] at he
    rw [Nat.succ_add, Write.paid, Pi.add_apply, Write.ahead]
    exact he

/-- The learner's own next-episode mean can replace the greedy claim to
    give a lower line. Its rate need not improve with practice. -/
theorem Follows.next_rate (h : M.Follows T B run) (k n : ℕ) (s : S) :
    ((k : ℝ) + n) * T.rate T.b k s - T.cost T.b k s ≤ M.W (k+n) (B s) := by
  rw [T.line_value]
  exact h.lived_line k n s

/-- A delay chosen using the information available *before* the next episode.
    Stop means to price the present episode program for all remaining uses. -/
def stopped (T : Write S O) (stop : ℕ → S → Bool) : ℕ → S → ℝ
  | 0 => 0
  | n+1 => fun s =>
      if stop (n+1) s then ((n+1 : ℕ) : ℝ) * T.b s
      else T.b s + T.P (stopped T stop n) s

theorem Follows.stopped_line (h : M.Follows T B run) (stop : ℕ → S → Bool)
    (n : ℕ) (s : S) : stopped T stop n s ≤ M.W n (B s) := by
  induction n generalizing s with
  | zero => exact le_rfl
  | succ n ih =>
    simp only [stopped]
    split
    · exact h.hold_le _ _
    · exact h.backup_le _ _ _ ih

/-- Realized labels use only the pay tape, with k<L. At k=L the multiplier
    vanishes, so no further row is needed. -/
def prefixLabel (r : ℕ → ℝ) (L k : ℕ) :=
  (∑ i ∈ range k, r i) + ((L:ℝ) - k) * r k

theorem prefix_increment (r : ℕ → ℝ) (L k : ℕ) :
    prefixLabel r L (k+1) - prefixLabel r L k =
      ((L:ℝ) - k - 1) * (r (k+1) - r k) := by
  simp only [prefixLabel, sum_range_succ, Nat.cast_add, Nat.cast_one]
  ring

theorem last_label (r : ℕ → ℝ) (L : ℕ) :
    prefixLabel r (L+1) L = ∑ i ∈ range (L+1), r i := by
  simp only [prefixLabel, sum_range_succ, Nat.cast_add, Nat.cast_one]
  ring

/-- Even two independent, fair, mean-zero pays falsify selecting the best
    realized line: at life length two, max(2r₀, r₀+r₁) averages 1/2. -/
theorem retrospective_selection :
    let best := fun x y : ℝ => max (2*x) (x+y)
    (best 1 1 + best 1 (-1) + best (-1) 1 + best (-1) (-1)) / 4 = 1/2 := by
  norm_num

#print axioms Follows.lived_line
#print axioms Follows.next_rate
#print axioms Follows.stopped_line
#print axioms prefix_increment
#print axioms retrospective_selection

end
end SelfBootstrapRegret.EpisodicBayesModel
