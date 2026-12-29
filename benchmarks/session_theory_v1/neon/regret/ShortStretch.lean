import HorizonFreeLines

/-!
# What a short stretch of learning guarantees over a long life

A learner that only ever learns for `k` episodes, then holds its greedy rule, against the best learner for all `L`.
Nothing is assumed of how learning carries from place to place: beliefs are exact and starts are fresh each episode.

1. `short_stretch_pay`: some stretch within `k` earns at least `(L / k) * W k` over a life of `L >= k`; what it does better is
   exactly `(L / k - 1) * cost`.
2. `short_stretch_regret`: so its regret, against knowing the world, is at most `(L / k) * R* k`, hence at most
   `(L / k)` times the regret of the best learner for the whole life.
3. `loss_eq_left_to_learn`: when the first `k` episodes are chosen for the life's own length `L`, the loss is exactly the
   mean worth of the learning still left at the end, `G (L - k)`.
4. `short_optimal_can_be_no_better`: the factor cannot be lowered for *every* `k`-optimal stretch.  In `barrierModel` with
   `k = 3`, holding and trying once are both `3`-optimal.  Holding meets the bound with equality at every `L`; trying once
   never loses more than `3 / 2`.  The stretch should be priced at the life's length, not at its own.

Not shown: how a learner finds a good stretch, or anything for beliefs that are not exact.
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

/-- Any stretch that is best for a life of `k`, read at `L`. -/
theorem line_of_short_optimal (c : Course X O) (k L : ℕ) (hk : 1 ≤ k) (b : Belief Ω)
    (hc : (k : ℝ) * M.rate c b - M.cost c b = M.W k b) :
    (L : ℝ) * M.rate c b - M.cost c b = (L / k : ℝ) * M.W k b + (L / k - 1 : ℝ) * M.cost c b := by
  have : (k : ℝ) ≠ 0 := by positivity
  rw [← hc]
  field_simp
  ring

/-- **A short stretch carries to every longer life.** -/
theorem short_stretch_pay (k L : ℕ) (hk : 1 ≤ k) (hL : k ≤ L) (b : Belief Ω) :
    ∃ c : Course X O, c.Within k ∧ (L / k : ℝ) * M.W k b ≤ (L : ℝ) * M.rate c b - M.cost c b := by
  obtain ⟨c, hin, hc⟩ := M.exists_line_eq_W k b
  refine ⟨c, hin, ?_⟩
  rw [M.line_of_short_optimal c k L hk b hc]
  have hk0 : (0 : ℝ) < k := by exact_mod_cast hk
  have h1 : (1 : ℝ) ≤ L / k := by rw [le_div_iff₀ hk0]; exact_mod_cast (by omega : 1 * k ≤ L)
  nlinarith [M.cost_nonneg c b, mul_nonneg (sub_nonneg.mpr h1) (M.cost_nonneg c b)]

/-- Regret of a stretch, then its greedy rule held, over a life of `L`, against knowing the world. -/
noncomputable def courseRegret (c : Course X O) (L : ℕ) (b : Belief Ω) : ℝ :=
  L * M.bestWorldPay b - (L * M.rate c b - M.cost c b)

/-- One more episode earns at most what knowing the world would. -/
lemma W_succ_le : ∀ (L : ℕ) (b : Belief Ω), M.W (L + 1) b ≤ M.W L b + M.bestWorldPay b
  | 0, b => by
      have h := M.bayesRegret_nonneg 1 b
      simp only [bayesRegret, Nat.cast_one, one_mul] at h
      simp only [W_zero]
      linarith
  | L + 1, b => by
      obtain ⟨x, hx⟩ := M.exists_optAct (L + 1) b
      rw [← hx]
      have h : ∑ o, M.obsProb b x o * M.W (L + 1) (M.post b x o) ≤
          ∑ o, M.obsProb b x o * (M.W L (M.post b x o) + M.bestWorldPay (M.post b x o)) := by
        gcongr with o
        · exact M.obsProb_nonneg b x o
        · exact W_succ_le L _
      simp_rw [mul_add, sum_add_distrib, M.bestWorldPay_martingale] at h
      linarith [M.W_succ_ge L b x]

theorem bayesRegret_mono (b : Belief Ω) : Monotone fun L => M.bayesRegret L b :=
  monotone_nat_of_le_succ fun L => by
    have := M.W_succ_le L b
    simp only [bayesRegret]
    push_cast
    linarith

/-- **Regret an episode of the best learner for `k` bounds what a stretch of `k` suffers over any longer life.** -/
theorem short_stretch_regret (k L : ℕ) (hk : 1 ≤ k) (hL : k ≤ L) (b : Belief Ω) :
    ∃ c : Course X O, c.Within k ∧ M.courseRegret c L b ≤ (L / k : ℝ) * M.bayesRegret k b ∧
      M.courseRegret c L b ≤ (L / k : ℝ) * M.bayesRegret L b := by
  obtain ⟨c, hin, hc⟩ := M.short_stretch_pay k L hk hL b
  have hk0 : (k : ℝ) ≠ 0 := by positivity
  have h : M.courseRegret c L b ≤ (L / k : ℝ) * M.bayesRegret k b := by
    have e : (L / k : ℝ) * M.bayesRegret k b = L * M.bestWorldPay b - (L / k : ℝ) * M.W k b := by
      simp only [bayesRegret]
      field_simp
    rw [e]
    simp only [courseRegret]
    linarith
  exact ⟨c, hin, h, h.trans (mul_le_mul_of_nonneg_left (M.bayesRegret_mono b hL) (by positivity))⟩

/-- Mean, over what a stretch of `k` sees, of the worth of the learning still left when it ends. -/
noncomputable def leftToLearn : Course X O → ℕ → Belief Ω → ℝ
  | .stop, L, b => M.G L b
  | .go _ _, 0, _ => 0
  | .go x next, L + 1, b => ∑ o, M.obsProb b x o * leftToLearn (next o) L (M.post b x o)

/-- **The loss of learning for only `k` episodes is what is left to learn after them.** -/
theorem loss_eq_left_to_learn : ∀ (k L : ℕ) (b : Belief Ω),
    ∃ c : Course X O, c.Within k ∧ M.W (k + L) b - ((k + L : ℕ) * M.rate c b - M.cost c b) = M.leftToLearn c (k + L) b
  | 0, L, b => ⟨.stop, trivial, by simp [rate, cost, leftToLearn, G]⟩
  | k + 1, L, b => by
      obtain ⟨x, hx⟩ := M.exists_optAct (k + L) b
      choose next hin heq using fun o => loss_eq_left_to_learn k L (M.post b x o)
      refine ⟨.go x next, hin, ?_⟩
      rw [show k + 1 + L = (k + L) + 1 by omega, M.line_go, ← hx]
      simp only [leftToLearn]
      simp_rw [← heq, mul_sub, sum_sub_distrib]
      ring

end EpisodicBayesModel

section Barrier
open EpisodicBayesModel

private lemma barrier_greedy : barrierModel.greedyPay fairPrior = 0 := by
  have h3 := barrierModel.meanPay_le_greedyPay fairPrior false
  have h4 : barrierModel.meanPay fairPrior false = 0 := by simp [meanPay, barrierModel, fairPrior]
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x <;> norm_num [meanPay, barrierModel, fairPrior]
  · linarith

/-- Two stretches, both best for a life of three.  Holding meets the bound of `short_stretch_regret` with equality at every
length; trying once does not pay more than `3 / 2` in all. -/
theorem short_optimal_can_be_no_better (L : ℕ) :
    (3 * barrierModel.rate .stop fairPrior - barrierModel.cost .stop fairPrior = barrierModel.W 3 fairPrior) ∧
    (3 * barrierModel.rate tryOnce fairPrior - barrierModel.cost tryOnce fairPrior = barrierModel.W 3 fairPrior) ∧
    barrierModel.courseRegret .stop L fairPrior = (L / 3 : ℝ) * barrierModel.bayesRegret 3 fairPrior ∧
    barrierModel.courseRegret tryOnce L fairPrior = 3 / 2 := by
  have hW : barrierModel.W 3 fairPrior = 0 := by
    have h := activation_horizon_barrier.1 3 le_rfl
    simpa [G, barrier_greedy] using h
  have hJ : barrierModel.bestWorldPay fairPrior = 1 / 2 := by
    simp [bestWorldPay, fairPrior]
    norm_num [barrierModel]
  refine ⟨by simp [rate, cost, barrier_greedy, hW], by rw [tryOnce_line.1, tryOnce_line.2, hW]; norm_num, ?_, ?_⟩
  · simp only [courseRegret, bayesRegret, rate, cost, barrier_greedy, hW, hJ]
    push_cast
    ring
  · simp only [courseRegret, tryOnce_line.1, tryOnce_line.2, hJ]
    ring

end Barrier
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.short_stretch_regret
#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_eq_left_to_learn
#print axioms SelfBootstrapRegret.short_optimal_can_be_no_better
