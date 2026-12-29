import CreditSharing

/-!
# A free observation cannot lower the best expected value

At every prior and horizon, the value has a supporting linear function
of the world probabilities. Its coefficients are the statewise pay of
one fixed conditional plan. Averaging the support over a posterior leaves
its value unchanged, while the optimum can only do better. The observation
is free in the sense that it consumes none of the remaining L episodes.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  (M : EpisodicBayesModel Ω X O)

/-- Bayes' rule in unnormalized form, valid also at impossible observations. -/
private lemma weighted_post (b : Belief Ω) (x : X) (o : O) (ω : Ω) :
    M.obsProb b x o * (M.post b x o).p ω = b.p ω * M.lik ω x o := by
  by_cases h : M.obsProb b x o = 0
  · rw [h, zero_mul]
    exact ((sum_eq_zero_iff_of_nonneg fun w _ =>
      mul_nonneg (b.nonneg w) (M.lik_nonneg w x o)).mp h ω (mem_univ ω)).symm
  · simp only [post, h, ↓reduceDIte, mul_div_cancel₀ _ h]

/-- Exchange the observation and world sums for observation-dependent pay. -/
private lemma weighted_pay (b : Belief Ω) (x : X) (z : O → Ω → ℝ) :
    (∑ o, M.obsProb b x o * ∑ ω, (M.post b x o).p ω * z o ω) =
      ∑ ω, b.p ω * ∑ o, M.lik ω x o * z o ω := by
  simp only [mul_sum, ← mul_assoc, M.weighted_post]
  rw [sum_comm]

/-- One linear functional agrees with W at b and lies below W at every prior. -/
theorem W_support (L : ℕ) (b : Belief Ω) :
    ∃ z : Ω → ℝ, (∑ ω, b.p ω * z ω) = M.W L b ∧
      ∀ c : Belief Ω, (∑ ω, c.p ω * z ω) ≤ M.W L c := by
  induction L generalizing b with
  | zero => exact ⟨fun _ => 0, by simp [W_zero], by simp [W_zero]⟩
  | succ L ih =>
    obtain ⟨y, hy⟩ := M.exists_optAct L b
    choose z hz hle using fun o => ih (M.post b y o)
    refine ⟨fun ω => M.pay ω y + ∑ o, M.lik ω y o * z o ω, ?_, ?_⟩
    · simp only [mul_add, sum_add_distrib, ← M.weighted_pay b y z, hz]
      exact hy
    · intro c
      simp only [mul_add, sum_add_distrib, ← M.weighted_pay c y z]
      refine le_trans (add_le_add le_rfl ?_) (M.W_succ_ge L c y)
      exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hle o _) (M.obsProb_nonneg c y o)

/-- The observation changes the prior, with all L episodes still available. -/
theorem W_le_after_W (L : ℕ) (b : Belief Ω) (x : X) :
    M.W L b ≤ M.after (M.W L) b x := by
  obtain ⟨z, hz, hle⟩ := M.W_support L b
  calc
    _ = ∑ o, M.obsProb b x o * ∑ ω, (M.post b x o).p ω * z ω := by
      rw [M.weighted_pay b x (fun _ => z)]
      simpa only [← sum_mul, M.lik_sum, one_mul] using hz.symm
    _ ≤ _ := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hle _) (M.obsProb_nonneg b x o)

/-- Relative to the same informed comparator, expected regret cannot increase. -/
theorem after_bayesRegret_le (L : ℕ) (b : Belief Ω) (x : X) :
    M.after (M.bayesRegret L) b x ≤ M.bayesRegret L b := by
  simp only [after, bayesRegret, mul_sub, sum_sub_distrib,
    mul_left_comm (M.obsProb b x _) (L : ℝ), ← mul_sum, M.bestWorldPay_martingale]
  exact sub_le_sub_left (M.W_le_after_W L b x) _

#print axioms W_support
#print axioms W_le_after_W
#print axioms after_bayesRegret_le

end SelfBootstrapRegret.EpisodicBayesModel
