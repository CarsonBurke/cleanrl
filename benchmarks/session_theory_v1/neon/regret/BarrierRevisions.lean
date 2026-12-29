import ChangingClaims
import ShortStretch

/-!
# A fresh repair can move the whole discrepancy into later revisions

At the prior of barrierModel the learner waits. A fresh head at each episode
fits the current prediction exactly to the next reading at the old weights.
The next write lowers that very reading. The observed option of trying is
therefore postponed for the whole life.
-/

open Finset SelfBootstrapRegret SelfBootstrapRegret.EpisodicBayesModel

namespace BarrierRevisions
noncomputable section

local notation "b₀" => fairPrior

/-- The most the learner could gain if it knew the body after just one choice. -/
def free (h : ℕ) (b : Belief Bool) := ((h - 1 : ℕ) : ℝ) * barrierModel.evpi b

lemma safe_mean (b : Belief Bool) : barrierModel.meanPay b false = 0 := by
  simp [meanPay, barrierModel]

lemma reveal_mean (b : Belief Bool) : barrierModel.meanPay b true = 4 * b.p true - 3 := by
  have h := b.sum_one
  rw [Fintype.sum_bool] at h
  simp [meanPay, barrierModel]
  linarith

lemma greedy (b : Belief Bool) : barrierModel.greedyPay b = max 0 (4 * b.p true - 3) := by
  rw [← reveal_mean, ← safe_mean b]
  refine le_antisymm (sup'_le _ _ fun x _ => ?_)
    (max_le (barrierModel.meanPay_le_greedyPay b _) (barrierModel.meanPay_le_greedyPay b _))
  cases x
  · exact le_max_left _ _
  · exact le_max_right _ _

lemma told (b : Belief Bool) : barrierModel.bestWorldPay b = b.p true := by
  have hm (f : Bool → ℝ) : univ.sup' univ_nonempty f = max (f false) (f true) := by
    refine le_antisymm (sup'_le _ _ fun x _ => ?_)
      (max_le (le_sup' f (mem_univ false)) (le_sup' f (mem_univ true)))
    cases x
    · exact le_max_left _ _
    · exact le_max_right _ _
  simp only [bestWorldPay, Fintype.sum_bool, hm]
  norm_num [barrierModel]

lemma fair_rate : barrierModel.greedyPay b₀ = 0 := by norm_num [greedy, fairPrior]
lemma fair_gain : barrierModel.evpi b₀ = 1/2 := by rw [evpi, fair_rate, told, sub_zero]; rfl

lemma no_value_told (i : Bool) : barrierModel.evpi (pointBelief i) = 0 := by
  cases i <;> norm_num [evpi, told, greedy, pointBelief]

lemma safe_obs (b : Belief Bool) : barrierModel.obsProb b false false = 1 := by
  simpa [obsProb, barrierModel] using b.sum_one

lemma safe_post (b : Belief Bool) : barrierModel.post b false false = b := by
  ext i
  rw [post, dite_eq_right (by rw [safe_obs]; norm_num)]
  simp only [safe_obs]
  simp [barrierModel]

lemma safe_after (b : Belief Bool) (f : Belief Bool → ℝ) : barrierModel.after f b false = f b := by
  have hz : barrierModel.obsProb b false true = 0 := by simp [obsProb, barrierModel]
  rw [after, Fintype.sum_bool, safe_obs, hz, safe_post, zero_mul, one_mul, zero_add]

lemma reveal_after (b : Belief Bool) (f : Belief Bool → ℝ) :
    barrierModel.after f b true = b.p true * f (pointBelief true) + b.p false * f (pointBelief false) := by
  have ho (o : Bool) : barrierModel.obsProb b true o = b.p o := by cases o <;> simp [obsProb, barrierModel]
  have term (o : Bool) :
      barrierModel.obsProb b true o * f (barrierModel.post b true o) = b.p o * f (pointBelief o) := by
    rw [ho]
    by_cases hz : b.p o = 0
    · simp [hz]
    have hp : barrierModel.post b true o = pointBelief o := by
      ext i
      rw [post, dite_eq_right (by rwa [ho])]
      simp only [ho]
      by_cases hi : i = o
      · subst i
        simp [barrierModel, hz, pointBelief]
      · simp [barrierModel, pointBelief, hi, Ne.symm hi]
    rw [hp]
  rw [after, Fintype.sum_bool, term, term]

lemma safe_score (F : ℕ → Belief Bool → ℝ) (k : ℕ) :
    barrierModel.Qhat F k b₀ false = F k b₀ := by
  have hy : barrierModel.expLearnYield b₀ false = barrierModel.after barrierModel.greedyPay b₀ false - barrierModel.greedyPay b₀ :=
    barrierModel.expLearnYield_eq _ _
  rw [Qhat, adv, safe_mean, hy, safe_after, safe_after, fair_rate]
  ring

lemma reveal_score (F : ℕ → Belief Bool → ℝ) (k : ℕ) (hf : ∀ i, F k (pointBelief i) = 0) :
    barrierModel.Qhat F k b₀ true = -1 + (k : ℝ)/2 := by
  have hy : barrierModel.expLearnYield b₀ true = 1/2 := activation_horizon_barrier.2.2
  rw [Qhat, adv, reveal_mean, fair_rate, hy, reveal_after, hf, hf]
  change (4 * (1/2 : ℝ) - 3 - 0) + _ + _ = _
  ring

/-- These bounds hold on the whole belief simplex, even outside the reachable beliefs. -/
theorem move_bounded (h : ℕ) (b : Belief Bool) :
    0 ≤ free h b - barrierModel.G h b ∧ free h b - barrierModel.G h b ≤ 3 := by
  cases h with
  | zero => simp [free, barrierModel.G_zero]
  | succ k =>
      have hm : barrierModel.bayesRegret 1 b ≤ barrierModel.bayesRegret (k+1) b :=
        barrierModel.bayesRegret_mono b (by omega)
      rw [bayesRegret, bayesRegret, barrierModel.W_one] at hm
      have ht := barrierModel.W_succ_ge k b true
      have lower : barrierModel.after (fun c => (k : ℝ) * barrierModel.greedyPay c) b true ≤
          barrierModel.after (barrierModel.W k) b true :=
        barrierModel.after_mono (fun c => sub_nonneg.mp (barrierModel.learningValue_nonneg k c)) _ _
      have ha : barrierModel.after (fun c => (k : ℝ) * barrierModel.greedyPay c) b true =
          (k : ℝ) * barrierModel.bestWorldPay b := by
        rw [reveal_after, greedy, greedy, told]
        norm_num [pointBelief]
        ring
      rw [ha, after] at lower
      rw [reveal_mean] at ht
      have cap : barrierModel.greedyPay b - (4 * b.p true - 3) ≤ 3 := by
        rw [greedy]
        have hp := b.nonneg true
        rcases le_total 0 (4*b.p true-3) with h | h
        · rw [max_eq_right h]; linarith
        · rw [max_eq_left h]; linarith
      rw [free, evpi, G, Nat.add_sub_cancel, Nat.cast_succ]
      push_cast at hm
      constructor <;> linarith

/-- Greedy choice on this two-action body, keeping safe on ties. -/
def pick (F : ℕ → Belief Bool → ℝ) (k : ℕ) (b : Belief Bool) : Bool :=
  decide (barrierModel.Qhat F k b false < barrierModel.Qhat F k b true)

lemma pick_greedy (F : ℕ → Belief Bool → ℝ) : barrierModel.IsGreedyFor F (pick F) := by
  intro k b
  refine le_antisymm (barrierModel.Qhat_le_T_boot _ _ _ _) (sup'_le _ _ fun x _ => ?_)
  unfold pick
  by_cases h : barrierModel.Qhat F k b false < barrierModel.Qhat F k b true
  · rw [decide_eq_true h]; cases x
    · exact h.le
    · exact le_rfl
  · rw [decide_eq_false h]; cases x
    · exact le_rfl
    · exact le_of_not_gt h

lemma pick_safe (F : ℕ → Belief Bool → ℝ) (k : ℕ) (hf : ∀ i, F k (pointBelief i) = 0)
    (hfree : F k b₀ = free k b₀) : pick F k b₀ = false := by
  rw [pick, safe_score, reveal_score _ _ hf, hfree, free, fair_gain]
  apply decide_eq_false
  cases k <;> push_cast <;> simp
  linarith

lemma free_wait (k : ℕ) : pick free k b₀ = false :=
  pick_safe free k (by simp [free, no_value_told]) rfl

/-- Repair each head once, as the clock reaches it. Earlier repairs are kept.
At the prior, this sets the new head exactly to its own greedy backup. -/
def repaired (w j : ℕ) (b : Belief Bool) : ℝ :=
  if w ≤ j then ((j - 2 : ℕ) : ℝ) * barrierModel.evpi b else free j b

/-- Passing from clock k+1 to k changes no other head, even off course. -/
lemma keeps_other_heads (k j : ℕ) (b : Belief Bool) (hne : j ≠ k) :
    repaired k j b = repaired (k+1) j b := by
  unfold repaired
  split_ifs <;> first | rfl | omega

/-- On the observed safe self-loop the new head is exactly a one-row backup at the
new length using the same row. The true and claimed greedy rate here are both zero. -/
lemma backup_same_safe_row (j : ℕ) :
    repaired (j+1) (j+1) b₀ = barrierModel.meanPay b₀ false +
      repaired (j+2) j (barrierModel.post b₀ false false) := by
  rw [safe_mean, safe_post, zero_add]
  simp [repaired, free, Nat.succ_sub_succ_eq_sub]

def learner : ClaimProcess Bool Bool Bool ℕ where
  claim := repaired
  choose w := pick (repaired w)
  write _ k _ _ _ := k

lemma anchor (w : ℕ) (b : Belief Bool) : learner.claim w 0 b = 0 := by
  simp [learner, repaired, free]

lemma waits (k : ℕ) : learner.choose (k+1) k b₀ = false := by
  apply pick_safe
  · simp [repaired, no_value_told, free]
  · simp [repaired]

open ClaimProcess

/-- At every reached clock the current prediction has zero Bellman defect. -/
theorem mended (k : ℕ) :
    learner.claim (k+1) (k+1) b₀ = barrierModel.T_boot (learner.claim (k+1)) k b₀ ∧
    learner.before barrierModel k b₀ (k+1) = 0 := by
  have hg : barrierModel.Qhat (learner.claim (k+1)) k b₀ (learner.choose (k+1) k b₀) =
      barrierModel.T_boot (learner.claim (k+1)) k b₀ := pick_greedy _ _ _
  rw [← hg, before, waits, safe_score]
  simp [learner, repaired, free, Nat.succ_sub_succ_eq_sub]

lemma written_at_wait (k : ℕ) (f : Belief Bool → ℕ → ℝ) :
    learner.written barrierModel k b₀ (k+1) false f = f b₀ k :=
  safe_after b₀ (fun c => f c k)

/-- With at least two later episodes the next write removes half a unit. -/
theorem revision_price (j : ℕ) :
    learner.change barrierModel (j+2) b₀ (j+3) = -(1/2) := by
  rw [change, revision, waits, written_at_wait]
  simp [learner, repaired, free, fair_gain]
  ring

lemma sum_at_wait (f : ℕ → Belief Bool → ℕ → ℝ) (k : ℕ) :
    learner.tally barrierModel f (k+1) b₀ (k+1) =
      f k b₀ (k+1) + learner.tally barrierModel f k b₀ k := by
  rw [tally, waits, written_at_wait]

theorem before_zero (h : ℕ) :
    learner.tally barrierModel (learner.before barrierModel) h b₀ h = 0 := by
  induction h with
  | zero => rfl
  | succ k ih => rw [sum_at_wait, (mended k).2, ih, add_zero]

lemma no_pay (h : ℕ) : learner.earned barrierModel h b₀ h = 0 := by
  unfold earned
  induction h with
  | zero => rfl
  | succ k ih => rw [sum_at_wait, waits, safe_mean, ih, add_zero]

/-- All the discrepancy between claim and earnings is paid in the revisions.
For L = n + 3 the actual loss against the best learner is n/2. -/
theorem refit_loss (n : ℕ) :
    learner.tally barrierModel (learner.before barrierModel) (n+3) b₀ (n+3) = 0 ∧
    learner.tally barrierModel (learner.change barrierModel) (n+3) b₀ (n+3) =
        -((n : ℝ) + 1)/2 ∧
    barrierModel.W (n+3) b₀ - learner.earned barrierModel (n+3) b₀ (n+3) = n / (2 : ℝ) := by
  have hi := learner.claim_sub_earned barrierModel anchor (n+3) b₀ (n+3)
  rw [before_zero, no_pay, total, fair_rate] at hi
  have hc : learner.claim (n+3) (n+3) b₀ = ((n : ℝ) + 1)/2 := by
    simp [learner, repaired, fair_gain]
    ring
  rw [hc] at hi
  refine ⟨before_zero _, by linarith, ?_⟩
  rw [no_pay, sub_zero]
  have hj : barrierModel.G (n+3) b₀ = barrierModel.W (n+3) b₀ := by simp [G, fair_rate]
  rw [← hj]
  cases n with
  | zero => rw [activation_horizon_barrier.1 _ (by decide)]; norm_num
  | succ n =>
      rw [(activation_horizon_barrier.2.1 _ (by omega)).1]
      push_cast
      ring

#print axioms move_bounded
#print axioms pick_greedy
#print axioms keeps_other_heads
#print axioms backup_same_safe_row
#print axioms mended
#print axioms revision_price
#print axioms refit_loss
end
end BarrierRevisions
