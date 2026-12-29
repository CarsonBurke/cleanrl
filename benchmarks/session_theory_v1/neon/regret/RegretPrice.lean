import ExecutedBill
import ValueOfObservation

/-!
# The charge determined by the original objective

The reading costs no time when we compare the two memories at the same
remaining horizon k. Its value is the expected fall of Bayes regret at k.
There is a separate cost for going from k+1 episodes to k episodes.

For any policy the expected sum of these two nonnegative terms is exactly
the initial Bayes regret. The third nonnegative term, the shortfall of
the issued action under the true objective, sums to the execution loss.
These identities never ask a learner to act on a proof budget.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
noncomputable section
open SelectionNews

variable {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    (M : EpisodicBayesModel Ω X O)

/-- Expected value of the observation at a fixed number of future uses. -/
def saving (k : ℕ) (b : Belief Ω) (x : X) : ℝ :=
  M.bayesRegret k b - M.after (M.bayesRegret k) b x

/-- Change in regret due solely to the number of episodes left. -/
def clock (k : ℕ) (b : Belief Ω) : ℝ :=
  M.bayesRegret (k+1) b - M.bayesRegret k b

/-- Against the best first choice with the same continuation. -/
def gap (k : ℕ) (b : Belief Ω) (x : X) : ℝ :=
  M.G (k+1) b - M.Qhat M.G k b x

theorem saving_nonneg (k : ℕ) (b : Belief Ω) (x : X) :
    0 ≤ saving M k b x := sub_nonneg.mpr (M.after_bayesRegret_le k b x)

theorem clock_nonneg (k : ℕ) (b : Belief Ω) : 0 ≤ clock M k b :=
  sub_nonneg.mpr (M.bayesRegret_mono b (Nat.le_succ k))

theorem gap_nonneg (k : ℕ) (b : Belief Ω) (x : X) : 0 ≤ gap M k b x := by
  rw [gap, ← M.T_boot_exact]
  exact sub_nonneg.mpr (M.Qhat_le_T_boot M.G k b x)

theorem saving_eq (k : ℕ) (b : Belief Ω) (x : X) :
    saving M k b x = M.after (M.W k) b x - M.W k b := by
  simp only [saving, bayesRegret, after, mul_sub, sum_sub_distrib,
    mul_left_comm (M.obsProb b x _) (k:ℝ), ← mul_sum, M.bestWorldPay_martingale]
  ring

/-- The write changes both what is best now and the gain of further learning. -/
theorem saving_yield (k : ℕ) (b : Belief Ω) (x : X) :
    saving M k b x = (k:ℝ) * M.expLearnYield b x + M.after (M.G k) b x - M.G k b := by
  rw [saving_eq, M.expLearnYield_eq]
  simp only [G, after, mul_sub, sum_sub_distrib,
    mul_left_comm (M.obsProb b x _) (k:ℝ), ← mul_sum]
  ring

theorem score_eq (k : ℕ) (b : Belief Ω) (x : X) :
    M.meanPay b x + saving M k b x = M.Qhat M.G k b x + (M.greedyPay b - M.G k b) := by
  rw [saving_yield, Qhat, adv]
  ring

/-- Exact shortfall identity. All three summands are nonnegative. -/
theorem regret_three (k : ℕ) (b : Belief Ω) (x : X) :
    M.bestWorldPay b - M.meanPay b x = saving M k b x + clock M k b + gap M k b x := by
  have h : clock M k b = M.bestWorldPay b - M.greedyPay b - M.G (k+1) b + M.G k b := by
    unfold clock bayesRegret G
    push_cast
    ring
  rw [gap, h]
  linarith only [score_eq M k b x]

/-- Along any executed course the two budget terms add up exactly,
    independent of how much the agent actually learns. -/
theorem price_sum (π : Policy Ω X) :
    ∀ (L : ℕ) (b : Belief Ω),
      M.polSum π (fun k c => saving M k c (π k c) + clock M k c) (fun _ => 0) L b =
        M.bayesRegret L b
  | 0, b => by simp [polSum, M.bayesRegret_zero]
  | L+1, b => by
    rw [polSum, show M.polSum π (fun k c => saving M k c (π k c) + clock M k c)
        (fun _ => 0) L = M.bayesRegret L from funext (price_sum π L)]
    rw [saving, clock]
    ring

theorem saving_sum_le (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.polSum π (fun k c => saving M k c (π k c)) (fun _ => 0) L b ≤ M.bayesRegret L b := by
  rw [← price_sum M π]
  exact M.polSum_mono π (fun k c => le_add_of_nonneg_right (clock_nonneg M k c))
    (fun _ => le_rfl) L b

/-- Only the shortfall of the actual choices changes the cumulative total. -/
theorem gap_sum (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.polSum π (fun k c => gap M k c (π k c)) (fun _ => 0) L b =
      M.W L b - M.V_pol π L b := by
  have ht := regret_sum M π L b
  simp_rw [fun k c => regret_three M k c (π k c)] at ht
  rw [sum_add, price_sum, M.regret_pol_eq] at ht
  exact (add_left_cancel ht).symm

/-- The signed term can be negative even at a perfectly optimal choice.
    It compares that choice to the comparator's *marginal* frequencies. -/
theorem extra_eq (f : Ω → X) (k : ℕ) (b : Belief Ω) (y : X) :
    extra M f (saving M k) b y = gap M k b y - ∑ x, chance f b x * gap M k b x := by
  simp only [extra, fun x => score_eq M k b x]
  rw [contrast_level]
  simp only [contrast, gap, mul_sub, sum_sub_distrib, ← sum_mul, chance_sum, one_mul]
  ring

variable {M} {R : X → O → ℝ} {f : Ω → X}

theorem residual_saving (hr : Reveals M R) (hf : Told M f) (k : ℕ) (b : Belief Ω) :
    residual M f R (saving M k) b =
      clock M k b + ∑ x, chance f b x * gap M k b x := by
  obtain ⟨y⟩ := (inferInstance : Nonempty X)
  linarith only [split_choice hr hf (saving M k) b y, regret_three M k b y,
    extra_eq M f k b y]

theorem residual_saving_nonneg (hr : Reveals M R) (hf : Told M f) (k : ℕ) (b : Belief Ω) :
    0 ≤ residual M f R (saving M k) b := by
  rw [residual_saving hr hf]
  exact add_nonneg (clock_nonneg M k b) (sum_nonneg fun x _ =>
    mul_nonneg (chance_nonneg f b x) (gap_nonneg M k b x))

theorem gap_of_exact {π₀ : Policy Ω X} (h₀ : M.IsGreedyFor M.G π₀)
    (k : ℕ) (b : Belief Ω) : gap M k b (π₀ k b) = 0 := by
  rw [gap, h₀ k b, M.T_boot_exact, sub_self]

theorem extra_of_exact (f : Ω → X) {π₀ : Policy Ω X} (h₀ : M.IsGreedyFor M.G π₀)
    (k : ℕ) (b : Belief Ω) : extra M f (saving M k) b (π₀ k b) ≤ 0 := by
  rw [extra_eq, gap_of_exact h₀]
  exact sub_nonpos.mpr (sum_nonneg fun x _ =>
    mul_nonneg (chance_nonneg f b x) (gap_nonneg M k b x))

/-- Center on the exact policy at the *same beliefs the learner reached*.
    The comparator frequencies cancel completely. -/
theorem centered_sum (f : Ω → X) (π : Policy Ω X)
    {π₀ : Policy Ω X} (h₀ : M.IsGreedyFor M.G π₀) (L : ℕ) (b : Belief Ω) :
    M.polSum π (fun k c =>
      extra M f (saving M k) c (π k c) - extra M f (saving M k) c (π₀ k c))
      (fun _ => 0) L b = M.W L b - M.V_pol π L b := by
  simp only [extra_eq, gap_of_exact h₀, sub_sub_sub_cancel_right, sub_zero]
  exact gap_sum M π L b

#print axioms saving_yield
#print axioms saving_nonneg
#print axioms regret_three
#print axioms price_sum
#print axioms saving_sum_le
#print axioms residual_saving_nonneg
#print axioms centered_sum

end
end SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
