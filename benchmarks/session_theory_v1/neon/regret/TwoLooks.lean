import BootstrappedLearnerError

/-!
# The end of life is not enough to hold claims to the truth

One way pays `0`. The other pays `1` or `-5`, evenly likely, and each try shows which only three
times in four. One good try does not make it worth taking; two do. Claim that learning is never
worth anything. The claim is right at the end of life, and the learner that acts on it sees no
inconsistency in the life it leads, yet it never tries, and loses at least `L/8 - 9/4`.

`1` and `-5` are means. Let the pay seen be `4` after a favourable sign and `-8` after the other:
the means and the odds are as written, and the pay tells no more than the sign (Astra).

`Qhat` already credits what one try is worth to every later episode, so this is not the
failure of a learner that looks at present pay alone.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret
namespace TwoLooks

open EpisodicBayesModel

noncomputable def body : EpisodicBayesModel Bool Bool Bool where
  pay ω x := if x then (if ω then 1 else -5) else 0
  lik ω x o := if x then (if o = ω then 3 / 4 else 1 / 4) else (if o = false then 1 else 0)
  lik_nonneg ω x o := by split_ifs <;> norm_num
  lik_sum ω x := by cases x <;> cases ω <;> norm_num

lemma obs_hold (b : Belief Bool) (o : Bool) :
    body.obsProb b false o = if o = false then 1 else 0 := by
  have h := b.sum_one
  cases o <;> simp_all [obsProb, body]

lemma post_hold (b : Belief Bool) : body.post b false false = b := by
  have h : body.obsProb b false false = 1 := by simp [obs_hold]
  unfold post
  rw [dite_eq_right (by rw [h]; norm_num)]
  cases b
  simp only [h, div_one]
  simp [body]

lemma after_hold (f : Belief Bool → ℝ) (b : Belief Bool) : body.after f b false = f b := by
  simp [after, obs_hold, post_hold]

lemma pay_hold (b : Belief Bool) : body.meanPay b false = 0 := by simp [meanPay, body]

lemma pay_try (b : Belief Bool) : body.meanPay b true = b.p true - 5 * b.p false := by
  simp [meanPay, body]; ring

lemma greedy_nonneg (b : Belief Bool) : 0 ≤ body.greedyPay b := by
  simpa [pay_hold] using body.meanPay_le_greedyPay b false

lemma greedy_eq_zero {b : Belief Bool} (h : b.p true ≤ 5 * b.p false) :
    body.greedyPay b = 0 := by
  refine le_antisymm (sup'_le univ_nonempty _ fun x _ => ?_) (greedy_nonneg b)
  cases x
  · exact (pay_hold b).le
  · show body.meanPay b true ≤ 0
    rw [pay_try]; linarith

lemma obs_try (b : Belief Bool) (o : Bool) :
    body.obsProb b true o = if o then 3 / 4 * b.p true + 1 / 4 * b.p false
      else 1 / 4 * b.p true + 3 / 4 * b.p false := by
  cases o <;> simp [obsProb, body] <;> ring

lemma post_try (b : Belief Bool) (o ω : Bool) (h : body.obsProb b true o ≠ 0) :
    (body.post b true o).p ω = b.p ω * (if o = ω then 3 / 4 else 1 / 4) / body.obsProb b true o := by
  unfold post
  rw [dite_eq_right h]
  simp [body]

noncomputable abbrev once (o : Bool) : Belief Bool := body.post fairPrior true o

lemma obs_fair (o : Bool) : body.obsProb fairPrior true o = 1 / 2 := by
  rw [obs_try]; cases o <;> norm_num [fairPrior]

lemma once_p (o ω : Bool) : (once o).p ω = if o = ω then 3 / 4 else 1 / 4 := by
  rw [once, post_try _ _ _ (by rw [obs_fair]; norm_num), obs_fair]
  split_ifs <;> norm_num [fairPrior]

lemma greedy_fair : body.greedyPay fairPrior = 0 := greedy_eq_zero (by norm_num [fairPrior])

lemma greedy_once (o : Bool) : body.greedyPay (once o) = 0 :=
  greedy_eq_zero (by rw [once_p, once_p]; cases o <;> norm_num)

/-! ### The learner whose claims are all zero -/

def none : ℕ → Belief Bool → ℝ := fun _ _ => 0

lemma Q_hold (L : ℕ) : body.Qhat none L fairPrior false = 0 := by
  have : body.expLearnYield fairPrior false = 0 := by
    rw [body.expLearnYield_eq, Fintype.sum_bool]; simp [obs_hold, post_hold]
  simp [Qhat, this, after_hold, none, adv, pay_hold, greedy_fair]

lemma Q_try (L : ℕ) : body.Qhat none L fairPrior true = -2 := by
  have : body.expLearnYield fairPrior true = 0 := by
    have h := greedy_once
    rw [body.expLearnYield_eq, Fintype.sum_bool]
    simp only [once] at h
    simp [h, greedy_fair]
  have h2 : body.after (none L) fairPrior true = 0 := by simp [after, none]
  rw [Qhat, this, h2, adv, pay_try, greedy_fair]
  norm_num [fairPrior]

lemma T_fair (L : ℕ) : body.T_boot none L fairPrior = 0 := by
  refine le_antisymm (sup'_le univ_nonempty _ fun x _ => ?_)
    (by simpa [Q_hold] using body.Qhat_le_T_boot none L fairPrior false)
  cases x
  · exact (Q_hold L).le
  · show body.Qhat none L fairPrior true ≤ 0
    rw [Q_try]; norm_num

lemma holds {π : Policy Bool Bool} (hπ : body.IsGreedyFor none π) (L : ℕ) :
    π L fairPrior = false := by
  by_contra h
  have h1 := hπ L fairPrior
  rw [Bool.eq_true_of_not_eq_false h, Q_try, T_fair] at h1
  norm_num at h1

/-- No inconsistency is met along the life the learner leads. -/
theorem faultless_on_path {π : Policy Bool Bool} (hπ : body.IsGreedyFor none π)
    (f : ℝ → ℝ) (hf : f 0 = 0) :
    ∀ L, body.polSum π (fun k b => f (body.T_boot none k b - none (k + 1) b))
      (fun _ => 0) L fairPrior = 0
  | 0 => rfl
  | L + 1 => by
      simp only [polSum, holds hπ, after_hold, T_fair]
      rw [faultless_on_path hπ f hf L]
      simp [none, hf]

lemma earns_nothing {π : Policy Bool Bool} (hπ : body.IsGreedyFor none π) :
    ∀ L, body.V_pol π L fairPrior = 0
  | 0 => rfl
  | L + 1 => by
      simp only [V_pol, holds hπ, after_hold, pay_hold]
      rw [earns_nothing hπ L]; ring

/-! ### Trying twice -/

lemma W_nonneg : ∀ (L : ℕ) (b : Belief Bool), 0 ≤ body.W L b
  | 0, _ => le_rfl
  | L + 1, b => by
      have h := body.W_succ_ge L b false
      have h2 : ∑ o, body.obsProb b false o * body.W L (body.post b false o) = body.W L b :=
        after_hold (body.W L) b
      rw [h2, pay_hold] at h
      linarith [W_nonneg L b]

lemma W_ge_take (b : Belief Bool) : ∀ L : ℕ, (L : ℝ) * body.meanPay b true ≤ body.W L b := by
  intro L
  have h1 := body.learningValue_nonneg L b
  unfold G at h1
  have h2 := mul_le_mul_of_nonneg_left (body.meanPay_le_greedyPay b true) (Nat.cast_nonneg (α := ℝ) L)
  linarith

lemma W_once (L : ℕ) : -(1 / 2) + (L : ℝ) / 4 ≤ body.W (L + 1) (once true) := by
  have ho : body.obsProb (once true) true true = 5 / 8 := by
    rw [obs_try, once_p, once_p]; norm_num
  have h := body.W_succ_ge L (once true) true
  have hp : body.meanPay (once true) true = -(1 / 2) := by
    rw [pay_try, once_p, once_p]; norm_num
  have h2 : body.meanPay (body.post (once true) true true) true = 2 / 5 := by
    have hne : body.obsProb (once true) true true ≠ 0 := by rw [ho]; norm_num
    rw [pay_try, post_try (once true) true true hne, post_try (once true) true false hne,
      ho, once_p, once_p]
    norm_num
  have h3 := W_ge_take (body.post (once true) true true) L
  have h4 := mul_nonneg (body.obsProb_nonneg (once true) true false)
    (W_nonneg L (body.post (once true) true false))
  rw [Fintype.sum_bool, ho, hp] at h
  rw [h2] at h3
  linarith

/-- **The claims are right at the end and faultless on the learner's path, and the loss grows
with the length of life.** -/
theorem loses_linearly {π : Policy Bool Bool} (hπ : body.IsGreedyFor none π) (L : ℕ) :
    (L : ℝ) / 8 - 9 / 4 ≤ body.W (L + 2) fairPrior - body.V_pol π (L + 2) fairPrior := by
  have h := body.W_succ_ge (L + 1) fairPrior true
  have hp : body.meanPay fairPrior true = -2 := by rw [pay_try]; norm_num [fairPrior]
  rw [Fintype.sum_bool, obs_fair, obs_fair, hp] at h
  have h1 := W_once L
  have h2 := W_nonneg (L + 1) (body.post fairPrior true false)
  rw [earns_nothing hπ]
  linarith

end TwoLooks
end SelfBootstrapRegret
