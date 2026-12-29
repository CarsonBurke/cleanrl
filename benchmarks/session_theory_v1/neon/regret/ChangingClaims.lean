import BootstrappedLearnerError

/-!
# Changing claims on the executed course

A weight state can remember the whole history. The score at choice time sees the
posterior of the outcome but keeps the old weights. The correction compares two
readings at *that same posterior*. The proof allows an arbitrary causal write
and also covers choices made by a different rule from the one scored.
-/

open Finset

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O S : Type*} [Fintype Ω]

/-- Each row has a claim in force at choice time, an action and a write after observation.
The counter k counts episodes left after this choice. -/
structure ClaimProcess (Ω X O S : Type*) [Fintype Ω] where
  claim : S → ℕ → Belief Ω → ℝ
  choose : S → Policy Ω X
  write : S → ℕ → Belief Ω → X → O → S

namespace ClaimProcess

variable (A : ClaimProcess Ω X O S)
  [Fintype X] [Fintype O] [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  (M : EpisodicBayesModel Ω X O)

noncomputable section

/-- Total claim, in units of ordinary pay. -/
def total (h : ℕ) (b : Belief Ω) (w : S) : ℝ :=
  h * M.greedyPay b + A.claim w h b

/-- Read f at the posterior and weights resulting from one and the same observation. -/
def written (k : ℕ) (b : Belief Ω) (w : S) (x : X) (f : Belief Ω → S → ℝ) : ℝ :=
  ∑ o, M.obsProb b x o * f (M.post b x o) (A.write w k b x o)

lemma written_sub (k : ℕ) (b : Belief Ω) (w : S) (x : X) (f g : Belief Ω → S → ℝ) :
    A.written M k b w x (fun c u => f c u - g c u) =
      A.written M k b w x f - A.written M k b w x g := by
  simp only [written, mul_sub, sum_sub_distrib]

/-- Actual expected cumulative charge over the executed course. -/
def tally (charge : ℕ → Belief Ω → S → ℝ) : ℕ → Belief Ω → S → ℝ
  | 0, _, _ => 0
  | k + 1, b, w => charge k b w +
      A.written M k b w (A.choose w k b) (tally charge k)

def earned := A.tally M fun k b w => M.meanPay b (A.choose w k b)

/-- The revision can be recorded after the write by re-reading the same successor. -/
def revision (k : ℕ) (b : Belief Ω) (w : S) (x : X) : ℝ :=
  A.written M k b w x fun c u => A.claim u k c - A.claim w k c

def postQ (k : ℕ) (b : Belief Ω) (w : S) (x : X) : ℝ :=
  M.meanPay b x + A.written M k b w x (A.total M k)

lemma preQ_eq (k : ℕ) (b : Belief Ω) (w : S) (x : X) :
    M.meanPay b x + M.after (fun c => A.total M k c w) b x =
      ((k : ℝ) + 1) * M.greedyPay b + M.Qhat (A.claim w) k b x := by
  rw [Qhat, adv, M.expLearnYield_eq]
  simp only [after, total, mul_add, sum_add_distrib]
  have h : ∑ o, M.obsProb b x o * ((k : ℝ) * M.greedyPay (M.post b x o)) =
      (k : ℝ) * ∑ o, M.obsProb b x o * M.greedyPay (M.post b x o) := by
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by ring
  rw [h]
  ring

/-- The contrast of expected revisions is already present in the post-write Q. -/
theorem postQ_eq (k : ℕ) (b : Belief Ω) (w : S) (x : X) :
    A.postQ M k b w x =
      ((k : ℝ) + 1) * M.greedyPay b + M.Qhat (A.claim w) k b x + A.revision M k b w x := by
  rw [← A.preQ_eq M k b w x, postQ, add_assoc, revision]
  congr 1
  unfold after written
  rw [← sum_add_distrib]
  refine sum_congr rfl fun o _ => ?_
  rw [← mul_add]
  unfold total
  ring

/-- Positive for an overpromise. No premise of greediness is needed here. -/
def before (k : ℕ) (b : Belief Ω) (w : S) : ℝ :=
  A.claim w (k + 1) b - M.Qhat (A.claim w) k b (A.choose w k b)

def change (k : ℕ) (b : Belief Ω) (w : S) : ℝ :=
  A.revision M k b w (A.choose w k b)

lemma before_greedy (k : ℕ) (b : Belief Ω) (w : S)
    (hg : M.Qhat (A.claim w) k b (A.choose w k b) = M.T_boot (A.claim w) k b) :
    A.before M k b w = A.claim w (k + 1) b - M.T_boot (A.claim w) k b := by
  rw [before, hg]

lemma corrected (k : ℕ) (b : Belief Ω) (w : S) :
    A.before M k b w - A.change M k b w =
      A.total M (k+1) b w - A.postQ M k b w (A.choose w k b) := by
  rw [A.postQ_eq, total, before, change, Nat.cast_succ]
  ring

/-- All read-before-write errors less all changes equal the overclaim about this learner. -/
theorem claim_sub_earned (hz : ∀ w b, A.claim w 0 b = 0) :
    ∀ h b w, A.total M h b w - A.earned M h b w =
      A.tally M (A.before M) h b w - A.tally M (A.change M) h b w
  | 0, b, w => by simp [total, hz, earned, tally]
  | k+1, b, w => by
      have ih : (fun c u => A.total M k c u - A.earned M k c u) =
          (fun c u => A.tally M (A.before M) k c u - A.tally M (A.change M) k c u) :=
        funext fun c => funext fun u => claim_sub_earned hz k c u
      have ht := congrArg (A.written M k b w (A.choose w k b)) ih
      rw [A.written_sub, A.written_sub] at ht
      have hc := A.corrected M k b w
      rw [postQ] at hc
      unfold earned at ht ⊢
      rw [tally, tally, tally]
      linarith

/-- The part that the lived row cannot grade is the shortfall of the initial claim. -/
theorem loss_eq (hz : ∀ w b, A.claim w 0 b = 0) (h : ℕ) (b : Belief Ω) (w : S) :
    M.W h b - A.earned M h b w =
      (M.G h b - A.claim w h b) + A.tally M (A.before M) h b w -
        A.tally M (A.change M) h b w := by
  have e := A.claim_sub_earned M hz h b w
  rw [total] at e
  rw [G]
  linarith

/-- Evaluate the initial shortfall with the *initial* weights along the Bayes course.
No assumption about the learner's training on that other course is needed. -/
theorem initial_shortfall (hz : ∀ w b, A.claim w 0 b = 0)
    {σ : Policy Ω X} (hσ : M.IsGreedyFor M.G σ) (w : S) :
    ∀ h b, M.G h b - A.claim w h b =
      M.polSum σ (fun k c => M.Qhat (A.claim w) k c (σ k c) - A.claim w (k+1) c)
        (fun _ => 0) h b
  | 0, b => by simp [M.G_zero, hz, polSum]
  | k+1, b => by
      have ih : (fun c => M.G k c - A.claim w k c) =
          M.polSum σ (fun j c => M.Qhat (A.claim w) j c (σ j c) - A.claim w (j+1) c)
            (fun _ => 0) k :=
        funext (initial_shortfall hz hσ w k)
      rw [polSum, ← ih, ← M.Qhat_sub_Qhat, hσ k b, M.T_boot_exact]
      ring

/-- Require an equality at each decision of positive probability, explicitly including
the weights. This predicate imposes no condition beyond the decision horizon. -/
def onSupport (P : ℕ → Belief Ω → S → Prop) : ℕ → Belief Ω → S → Prop
  | 0, _, _ => True
  | k+1, b, w => P k b w ∧ ∀ o, M.obsProb b (A.choose w k b) o ≠ 0 →
      onSupport P k (M.post b (A.choose w k b) o) (A.write w k b (A.choose w k b) o)

/-- Once the causal write is defined, post-write calibration on the support fixes the
return of the executed learner, even when two histories with the same belief train differently. -/
theorem earned_of_consistent (hz : ∀ w b, A.claim w 0 b = 0) :
    ∀ h b w, A.onSupport M
      (fun k c u => A.total M (k+1) c u = A.postQ M k c u (A.choose u k c)) h b w →
      A.total M h b w = A.earned M h b w
  | 0, b, w, _ => by simp [total, hz, earned, tally]
  | k+1, b, w, hs => by
      rw [onSupport] at hs
      rw [hs.1, postQ, earned, tally]
      congr 1
      unfold written
      refine sum_congr rfl fun o _ => ?_
      by_cases he : M.obsProb b (A.choose w k b) o = 0
      · rw [he, zero_mul, zero_mul]
      · exact congrArg (M.obsProb b (A.choose w k b) o * ·)
          (earned_of_consistent hz k _ _ (hs.2 o he))

/-- There is a stronger sufficient condition for optimality. Require the post-write
claim to dominate the return of every action, recursively on the support of all
actions. This premise goes beyond observations of just the chosen course. -/
def dominates : ℕ → Belief Ω → S → Prop
  | 0, _, _ => True
  | k+1, b, w => ∀ x, A.postQ M k b w x ≤ A.total M (k+1) b w ∧
      ∀ o, M.obsProb b x o ≠ 0 →
        dominates k (M.post b x o) (A.write w k b x o)

theorem upper_of_dominates (hz : ∀ w b, A.claim w 0 b = 0) :
    ∀ h b w, A.dominates M h b w → M.W h b ≤ A.total M h b w
  | 0, b, w, _ => by simp [W, total, hz]
  | k+1, b, w, hd => by
      rw [dominates] at hd
      obtain ⟨x, hx⟩ := M.exists_optAct k b
      rw [← hx]
      refine le_trans (add_le_add le_rfl ?_) (hd x).1
      refine sum_le_sum fun o _ => ?_
      by_cases he : M.obsProb b x o = 0
      · rw [he, zero_mul, zero_mul]
      · exact mul_le_mul_of_nonneg_left (upper_of_dominates hz k _ _ ((hd x).2 o he))
          (M.obsProb_nonneg b x o)

theorem earned_le : ∀ h b w, A.earned M h b w ≤ M.W h b
  | 0, _, _ => le_rfl
  | k+1, b, w => by
      rw [earned, tally]
      refine le_trans (add_le_add le_rfl ?_) (M.W_succ_ge k b (A.choose w k b))
      exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (earned_le k _ _)
        (M.obsProb_nonneg _ _ _)

theorem optimal_of_dominates (hz : ∀ w b, A.claim w 0 b = 0) (h : ℕ) (b : Belief Ω) (w : S)
    (hs : A.onSupport M
      (fun k c u => A.total M (k+1) c u = A.postQ M k c u (A.choose u k c)) h b w)
    (hd : A.dominates M h b w) :
    A.earned M h b w = M.W h b := by
  have hu := A.upper_of_dominates M hz h b w hd
  rw [A.earned_of_consistent M hz h b w hs] at hu
  exact le_antisymm (A.earned_le M h b w) hu

end

end ClaimProcess
end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess.postQ_eq
#print axioms SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess.loss_eq
#print axioms SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess.initial_shortfall
#print axioms SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess.earned_of_consistent
#print axioms SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess.optimal_of_dominates
