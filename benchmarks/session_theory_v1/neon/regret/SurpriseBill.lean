import CreditSharing
import OnlyContrasts

/-!
# Regret is at most what the body can still surprise with

Astra's inequality.  `U b` is a budget in units of pay.  Suppose that for every way `x` and every body `ν` still possible, what
`x` would earn in `ν` beyond what is expected of it is paid by the mean fall of `U` when `x` is lived, but for `ε`:

  `pay ν x - meanPay b x ≤ ε + (U b - after U b x)`.

Then the best learner's regret over `L` episodes is at most `U b + L * ε`.  Nothing is assumed of noise, sureness, counts, or a
relation between places: these are ways to supply such a `U`.  With `ε = 0` regret does not grow with life at all.
`bill_of_level`: a level common to all ways in a body, however unknown, may be taken off first.

A bound on a value; no rule for choosing a way.  Whether a real body has a small `U` is not shown.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- What a way earns in a possible body beyond what is expected of it is paid by the mean fall of `U`, but for `ε`. -/
def Billed (ε : ℝ) (U : Belief Ω → ℝ) : Prop :=
  ∀ b ν x, 0 < b.p ν → M.pay ν x - M.meanPay b x ≤ ε + (U b - M.after U b x)

/-- **Regret is at most the budget of surprise, plus what is left unpaid each episode.** -/
theorem regret_le_bill {ε : ℝ} {U : Belief Ω → ℝ} (hU : ∀ b, 0 ≤ U b) (h : M.Billed ε U) :
    ∀ (L : ℕ) (b : Belief Ω), M.bayesRegret L b ≤ U b + L * ε
  | 0, b => by simpa [bayesRegret_zero] using hU b
  | L + 1, b => by
      have key : ∀ ν, b.p ν * univ.sup' univ_nonempty (fun x => M.pay ν x) ≤
          b.p ν * (M.W (L + 1) b - L * M.bestWorldPay b + U b + (L + 1) * ε) := fun ν => by
        rcases (b.nonneg ν).eq_or_lt with h0 | hν
        · simp [← h0]
        refine mul_le_mul_of_nonneg_left (sup'_le _ _ fun x _ => ?_) hν.le
        have hrec : ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o) ≤ M.after U b x + L * ε := by
          calc _ ≤ ∑ o, M.obsProb b x o * (U (M.post b x o) + L * ε) :=
                sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (regret_le_bill hU h L _) (M.obsProb_nonneg b x o)
            _ = _ := by simp_rw [mul_add, sum_add_distrib, ← sum_mul, M.obsProb_sum_one, one_mul]; rfl
        have hs := M.regret_step L b x
        have hb := h b ν x hν
        simp only [bayesRegret] at hs hrec
        push_cast at hs
        linarith
      have hsum := sum_le_sum fun ν (_ : ν ∈ univ) => key ν
      rw [← sum_mul, b.sum_one, one_mul] at hsum
      simp only [bayesRegret, bestWorldPay] at hsum ⊢
      push_cast
      linarith

lemma levelled_bestWorldPay (h : Ω → ℝ) (b : Belief Ω) :
    (M.levelled h).bestWorldPay b = M.bestWorldPay b + level h b := by
  simp only [bestWorldPay, levelled, level, ← sum_add_distrib]
  refine sum_congr rfl fun ω _ => ?_
  rw [← mul_add]
  exact congrArg _ (sup'_add_const (fun x => M.pay ω x) (h ω))

lemma levelled_regret (h : Ω → ℝ) (L : ℕ) (b : Belief Ω) :
    (M.levelled h).bayesRegret L b = M.bayesRegret L b := by
  simp only [bayesRegret, levelled_W, levelled_bestWorldPay]
  ring

/-- The body's own level `c ν` may be taken off every way first: only contrasts need be billed. -/
theorem bill_of_level {ε : ℝ} {U : Belief Ω → ℝ} (hU : ∀ b, 0 ≤ U b) (c : Ω → ℝ)
    (h : ∀ b ν x, 0 < b.p ν →
      (M.pay ν x - c ν) - ∑ ω, b.p ω * (M.pay ω x - c ω) ≤ ε + (U b - M.after U b x)) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ U b + L * ε := by
  rw [← M.levelled_regret fun ω => -c ω]
  exact (M.levelled fun ω => -c ω).regret_le_bill hU (fun b ν x hν => h b ν x hν) L b

end EpisodicBayesModel
end SelfBootstrapRegret
#print axioms SelfBootstrapRegret.EpisodicBayesModel.regret_le_bill
#print axioms SelfBootstrapRegret.EpisodicBayesModel.bill_of_level
