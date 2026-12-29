import ShortActionRegret

/-!
# Replacing best continuation by the learner's own behavior

The first clock on a prefix is the number of episodes being graded. The
second clock is the remaining life of the program. Grading a shorter prefix
does not change how the learner acts or writes on it.

The difference in the action gaps is exactly a contrast of future losses,
net of the deficit assigned to a competing action by the learner's own
continuation. This correction has either sign and vanishes at length one.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess

noncomputable section
open ChoiceBill

variable {Ω X O S : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  (A : ClaimProcess Ω X O S) (M : EpisodicBayesModel Ω X O)

/-- The first n episodes of the program with h remaining. -/
def prefixPay : ℕ → ℕ → Belief Ω → S → ℝ
  | 0, _, _, _ => 0
  | _ + 1, 0, _, _ => 0
  | n + 1, k + 1, b, w => M.meanPay b (A.choose w k b) +
      A.written M k b w (A.choose w k b) (prefixPay n k)

lemma whole_prefix : ∀ k, A.prefixPay M k k = A.earned M k
  | 0 => rfl
  | k+1 => by
    funext b w
    rw [prefixPay, whole_prefix k]
    rfl

lemma prefix_le_best : ∀ (n k : ℕ), n ≤ k → ∀ b w, A.prefixPay M n k b w ≤ M.W n b
  | 0, _, _, _, _ => le_rfl
  | n+1, 0, h, _, _ => by omega
  | n+1, k+1, h, b, w => by
      rw [prefixPay]
      refine le_trans (add_le_add le_rfl ?_) (M.W_succ_ge n b (A.choose w k b))
      exact A.written_mono M (f := A.prefixPay M n k) (g := fun c _ => M.W n c)
        (prefix_le_best n k (by omega)) k b w _

/-- Value under an externally specified first action, followed by the learner. -/
def ownScore (j k : ℕ) (b : Belief Ω) (w : S) (x : X) :=
  M.meanPay b x + A.written M k b w x (A.prefixPay M (min (j-1) k) k)

/-- Expected remaining shortfall following that action, at its actual written state. -/
def futureLoss (j k : ℕ) (b : Belief Ω) (w : S) (x : X) :=
  A.written M k b w x fun c u =>
    M.W (min (j-1) k) c - A.prefixPay M (min (j-1) k) k c u

lemma futureLoss_nonneg (j k : ℕ) (b : Belief Ω) (w : S) (x : X) :
    0 ≤ A.futureLoss M j k b w x :=
  sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg _ _ o)
    (sub_nonneg.mpr <| A.prefix_le_best M _ _ (min_le_right _ _) _ _)

theorem own_add_future (j k : ℕ) (b : Belief Ω) (w : S) (x : X) :
    A.ownScore M j k b w x + A.futureLoss M j k b w x =
      M.meanPay b x + M.after (M.W (min (j-1) k)) b x := by
  rw [ownScore, futureLoss, written_sub]
  have he : A.written M k b w x (fun c _ => M.W (min (j-1) k) c) =
      M.after (M.W (min (j-1) k)) b x := rfl
  rw [he]
  ring

/-- How far x trails the best first choice under the *own* continuation. -/
def trails (j k : ℕ) (b : Belief Ω) (w : S) (x : X) :=
  univ.sup' univ_nonempty (A.ownScore M j k b w) - A.ownScore M j k b w x

def ownGap (j k : ℕ) (b : Belief Ω) (w : S) :=
  A.trails M j k b w (A.choose w k b)

def missing (j k : ℕ) (b : Belief Ω) (w : S) :=
  univ.sup' univ_nonempty fun x =>
    A.futureLoss M j k b w x - A.futureLoss M j k b w (A.choose w k b) -
      A.trails M j k b w x

lemma gap_pay (n : ℕ) (b : Belief Ω) (x : X) :
    gap M n b x = M.W (n+1) b - (M.meanPay b x + M.after (M.W n) b x) := by
  have h := regret_three M n b x
  simp only [saving, clock, bayesRegret, after, mul_sub, sum_sub_distrib,
    mul_left_comm (M.obsProb b x _) (n : ℝ), ← mul_sum, M.bestWorldPay_martingale,
    Nat.cast_succ] at h
  unfold after
  linarith

/-- Which part remains after measuring every single deviation and the learner's
own continuation? A competing branch has to overcome both its initial deficit
and the continuation loss already incurred on the chosen branch. -/
theorem shortGap_eq_own_add_missing (j k : ℕ) (b : Belief Ω) (w : S) :
    A.shortGap M j k b w = A.ownGap M j k b w + A.missing M j k b w := by
  let n := min (j-1) k
  let a := A.choose w k b
  let diff := fun x => A.futureLoss M j k b w x - A.futureLoss M j k b w a -
    A.trails M j k b w x
  have compare (x : X) :
      A.ownGap M j k b w + diff x =
      M.meanPay b x + M.after (M.W n) b x -
        (M.meanPay b a + M.after (M.W n) b a) := by
    rw [← A.own_add_future M j k b w x, ← A.own_add_future M j k b w a]
    unfold diff ownGap trails
    dsimp only [a]
    ring
  rw [shortGap, gap_pay, ← sub_eq_iff_eq_add']
  change M.W (n+1) b - (M.meanPay b a + M.after (M.W n) b a) - A.ownGap M j k b w =
    univ.sup' univ_nonempty diff
  apply le_antisymm
  · obtain ⟨x, hx⟩ := M.exists_optAct n b
    change M.meanPay b x + M.after (M.W n) b x = _ at hx
    refine le_trans ?_ (le_sup' (f := diff) (mem_univ x))
    linarith only [compare x, hx]
  · refine sup'_le _ _ fun x _ => ?_
    have hx : M.meanPay b x + M.after (M.W n) b x ≤ M.W (n+1) b := M.W_succ_ge n b x
    linarith only [compare x, hx]

/-- An exact and pointwise necessary condition for an allowance c. -/
theorem shortGap_le_iff (j k : ℕ) (b : Belief Ω) (w : S) (c : ℝ) :
    A.shortGap M j k b w ≤ A.ownGap M j k b w + c ↔
    ∀ x, A.futureLoss M j k b w x - A.futureLoss M j k b w (A.choose w k b) ≤
      A.trails M j k b w x + c := by
  rw [A.shortGap_eq_own_add_missing, add_le_add_iff_left, missing, sup'_le_iff]
  simp only [mem_univ, true_implies, sub_le_iff_le_add']

lemma missing_one (k : ℕ) (b : Belief Ω) (w : S) : A.missing M 1 k b w = 0 := by
  have h0 (x : X) : A.futureLoss M 1 k b w x = 0 := by
    simp [futureLoss, written, prefixPay, W]
  simp_rw [missing, h0]
  simp only [sub_zero, zero_sub, trails, neg_sub]
  refine le_antisymm (sup'_le _ _ fun x _ => sub_nonpos.mpr
    (le_sup' (f := A.ownScore M 1 k b w) (mem_univ x))) ?_
  obtain ⟨x, hx, he⟩ := exists_mem_eq_sup' univ_nonempty (A.ownScore M 1 k b w)
  refine le_trans ?_ (le_sup' (f := fun y =>
    A.ownScore M 1 k b w y - univ.sup' univ_nonempty (A.ownScore M 1 k b w)) hx)
  rw [he, sub_self]

theorem own_regret_eq {j : ℕ} (hj : 1 ≤ j) (L : ℕ) (b : Belief Ω) (w : S) :
    A.regret M L b w =
      allowance M j L b + A.tally M (A.ownGap M j) L b w +
        A.tally M (A.missing M j) L b w - A.tally M (A.deduction M j) L b w := by
  have he := funext fun k => funext fun c => funext fun u =>
    A.shortGap_eq_own_add_missing M j k c u
  rw [A.short_regret_eq M hj, he, A.tally_add, add_assoc]

#print axioms shortGap_eq_own_add_missing
#print axioms shortGap_le_iff
#print axioms missing_one
#print axioms own_regret_eq

end
end SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess
