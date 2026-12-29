import TwoLooks

/-!
# Exact forecasts of one's own continuation can miss the value of a second try

At every belief the learner maximizes immediate expected pay. At the fair
prior it holds. After either first sign it would hold again, even though
two good signs would make it try. For every comparison length, its own
continuation therefore assigns the first try value −2 and holding value 0.
Its accumulated first-choice gaps vanish, while regret strictly exceeds
the scaled short Bayes regret for every L ≥ j ≥ 21.
-/

open Finset
namespace SelfBootstrapRegret.TwoLooks
open EpisodicBayesModel
noncomputable section

/-- The actual policy uses the current belief, at every clock. -/
def myopic : Policy Bool Bool := fun _ b => body.greedyAct b

lemma try_fair : body.meanPay fairPrior true = -2 := by
  rw [pay_try]
  norm_num [fairPrior]

lemma try_once_negative (o : Bool) : body.meanPay (once o) true < 0 := by
  rw [pay_try, once_p, once_p]
  cases o <;> norm_num

private lemma holds_of_negative (k : ℕ) (b : Belief Bool) (h : body.meanPay b true < 0) :
    myopic k b = false := by
  by_contra hn
  have he : body.meanPay b (myopic k b) = body.greedyPay b := body.meanPay_greedyAct b
  rw [Bool.eq_true_of_not_eq_false hn] at he
  exact h.not_ge (he.symm ▸ greedy_nonneg b)

theorem holds_fair (k : ℕ) : myopic k fairPrior = false :=
  holds_of_negative k _ (by rw [try_fair]; norm_num)

theorem holds_once (k : ℕ) (o : Bool) : myopic k (once o) = false :=
  holds_of_negative k _ (try_once_negative o)

/-- Two favorable signs would reverse the myopic choice. -/
theorem tries_after_two (k : ℕ) : myopic k (body.post (once true) true true) = true := by
  let b := body.post (once true) true true
  have hn : body.obsProb (once true) true true ≠ 0 := by
    rw [obs_try, once_p, once_p]
    norm_num
  have hp : body.meanPay b true = 2/5 := by
    rw [pay_try, post_try _ _ _ hn, post_try _ _ _ hn, obs_try, once_p, once_p]
    norm_num
  have h : body.meanPay b true ≤ body.meanPay b (myopic k b) := by
    rw [myopic, body.meanPay_greedyAct]
    exact body.meanPay_le_greedyPay b true
  change myopic k b = true
  cases he : myopic k b with
  | true => rfl
  | false => rw [he, pay_hold, hp] at h; norm_num at h

private lemma value_of_hold (b : Belief Bool) (h : ∀ k, myopic k b = false) (L : ℕ) :
    body.V_pol myopic L b = 0 := by
  induction L with
  | zero => rfl
  | succ k ih => rw [V_pol, h, pay_hold, after_hold, ih, zero_add]

theorem value_fair (L : ℕ) : body.V_pol myopic L fairPrior = 0 :=
  value_of_hold _ holds_fair L

theorem value_once (L : ℕ) (o : Bool) : body.V_pol myopic L (once o) = 0 :=
  value_of_hold _ (fun k => holds_once k o) L

/-- The first action is supplied. The learner then continues for k more episodes. -/
def ownQ (k : ℕ) (b : Belief Bool) (x : Bool) :=
  body.meanPay b x + body.after (body.V_pol myopic k) b x

theorem ownQ_hold (k : ℕ) : ownQ k fairPrior false = 0 := by
  rw [ownQ, pay_hold, after_hold, value_fair, zero_add]

theorem ownQ_try (k : ℕ) : ownQ k fairPrior true = -2 := by
  rw [ownQ, try_fair, after, Fintype.sum_bool, value_once k true, value_once k false]
  ring

/-- First-choice shortfall with the same myopic continuation after each alternative. -/
def ownGap (k : ℕ) (b : Belief Bool) :=
  univ.sup' univ_nonempty (ownQ k b) - ownQ k b (myopic k b)

theorem ownGap_fair (k : ℕ) : ownGap k fairPrior = 0 := by
  rw [ownGap, holds_fair, ownQ_hold, sub_zero]
  refine le_antisymm (sup'_le _ _ fun x _ => ?_) ?_
  · cases x
    · exact (ownQ_hold k).le
    · rw [ownQ_try]; norm_num
  · rw [← ownQ_hold k]
    exact le_sup' _ (mem_univ false)

/-- Compare over the shorter of j and the remaining life. Holding leaves
the fair belief unchanged, so every gap on the learner's path vanishes. -/
theorem ownGap_sum (j L : ℕ) :
    body.polSum myopic (fun k b => ownGap (min (j-1) k) b) (fun _ => 0) L fairPrior = 0 := by
  induction L with
  | zero => rfl
  | succ k ih => rw [polSum, holds_fair, after_hold, ownGap_fair, ih, zero_add]

theorem excess_eq (j L : ℕ) (hj : 0 < j) :
    body.regret_pol myopic L fairPrior - (L : ℝ) / j * body.bayesRegret j fairPrior =
      (L : ℝ) / j * body.W j fairPrior := by
  rw [regret_pol, value_fair, bayesRegret]
  have hj' : (j : ℝ) ≠ 0 := by positivity
  field_simp
  ring

private lemma two_try_lower (j : ℕ) (hj : 2 ≤ j) :
    ((j : ℝ) - 2) / 8 - 9/4 ≤ body.W j fairPrior := by
  have h := body.W_succ_ge (j - 2 + 1) fairPrior true
  rw [Fintype.sum_bool, obs_fair, obs_fair, try_fair, Nat.add_assoc, Nat.sub_add_cancel hj] at h
  have hp := W_once (j - 2)
  rw [Nat.cast_sub hj, Nat.cast_ofNat] at hp
  linarith only [h, hp, W_nonneg (j - 2 + 1) (once false)]

theorem excess_lower (j L : ℕ) (hj : 21 ≤ j) (hL : j ≤ L) :
    0 < (L : ℝ) / j * (((j : ℝ) - 2) / 8 - 9/4) ∧
    (L : ℝ) / j * (((j : ℝ) - 2) / 8 - 9/4) ≤
      body.regret_pol myopic L fairPrior - (L : ℝ) / j * body.bayesRegret j fairPrior := by
  have hj' : (21 : ℝ) ≤ j := by exact_mod_cast hj
  have hj0 : 0 < j := by omega
  have hL0 := hj0.trans_le hL
  have hs : 0 < (L : ℝ) / j := by positivity
  rw [excess_eq j L hj0]
  exact ⟨mul_pos hs (by linarith),
    mul_le_mul_of_nonneg_left (two_try_lower j (by omega)) hs.le⟩

/-- The short-to-long bound fails if its gaps are replaced by the exact
first-choice shortfalls against the learner's own continuations. -/
theorem own_continuation_fails (j L : ℕ) (hj : 21 ≤ j) (hL : j ≤ L) :
    (L : ℝ) / j * body.bayesRegret j fairPrior +
      body.polSum myopic (fun k b => ownGap (min (j-1) k) b) (fun _ => 0) L fairPrior <
    body.regret_pol myopic L fairPrior := by
  rw [ownGap_sum, add_zero]
  obtain ⟨hp, he⟩ := excess_lower j L hj hL
  exact sub_pos.mp (hp.trans_le he)

end

#print axioms tries_after_two
#print axioms value_fair
#print axioms value_once
#print axioms ownQ_hold
#print axioms ownQ_try
#print axioms ownGap_fair
#print axioms ownGap_sum
#print axioms excess_eq
#print axioms excess_lower
#print axioms own_continuation_fails

end SelfBootstrapRegret.TwoLooks
