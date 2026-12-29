import OwnContinuation

/-!
# What a comparison after refitting actually measures

Both programs start from the same information b. A new program may behave
differently even after the first action is supplied to both. The first
choice and that change of continuation can be separated exactly.

Here an action can be an entire episode program. The observation must
include everything each writer uses after that episode. An offline refit
may use the history already held at b and no new evidence. The results
apply to both programs under the same conditional law. A realized
difference in two plays need not satisfy the same inequalities.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess
noncomputable section

variable {Ω X O S T : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  (A : ClaimProcess Ω X O S) (B : ClaimProcess Ω X O T) (M : EpisodicBayesModel Ω X O)

/-- Follow the same first action with two different writes and continuations. -/
def carry (j k : ℕ) (b : Belief Ω) (w : S) (u : T) (x : X) :=
  ∑ o, M.obsProb b x o *
    (B.prefixPay M (min j k) k (M.post b x o) (B.write u k b x o) -
     A.prefixPay M (min j k) k (M.post b x o) (A.write w k b x o))

lemma carry_eq (j k : ℕ) (b : Belief Ω) (w : S) (u : T) (x : X) :
    A.carry B M j k b w u x =
      B.ownScore M (j+1) k b u x - A.ownScore M (j+1) k b w x := by
  simp only [carry, ownScore, Nat.add_sub_cancel, written, mul_sub, sum_sub_distrib]
  ring

/-- Carry is the change in the loss of continuation given x. -/
lemma carry_eq_losses (j k : ℕ) (b : Belief Ω) (w : S) (u : T) (x : X) :
    A.carry B M j k b w u x =
      A.futureLoss M (j+1) k b w x - B.futureLoss M (j+1) k b u x := by
  rw [A.carry_eq]
  linarith only [A.own_add_future M (j+1) k b w x, B.own_add_future M (j+1) k b u x]

lemma follows_first (j k : ℕ) (b : Belief Ω) (w : S) :
    A.prefixPay M (min j k + 1) (k+1) b w =
      A.ownScore M (j+1) k b w (A.choose w k b) := by
  rw [prefixPay, ownScore, Nat.add_sub_cancel]

/-- The first term is the learner's own first-choice gap, the second the
part missed by the substitute, and the third the change in continuation. -/
theorem refit_eq (j k : ℕ) (b : Belief Ω) (w : S) (u : T) :
    B.prefixPay M (min j k + 1) (k+1) b u - A.prefixPay M (min j k + 1) (k+1) b w =
      A.ownGap M (j+1) k b w - A.trails M (j+1) k b w (B.choose u k b) +
        A.carry B M j k b w u (B.choose u k b) := by
  rw [A.follows_first M j, B.follows_first M j, A.carry_eq]
  unfold ownGap trails
  ring

/-- Issuing just x and handing its observations to the original writer
lower-bounds the own gap for every tested length. -/
theorem substitution_le (j k : ℕ) (b : Belief Ω) (w : S) (x : X) :
    max 0 (A.ownScore M (j+1) k b w x - A.prefixPay M (min j k + 1) (k+1) b w) ≤
      A.ownGap M (j+1) k b w := by
  rw [A.follows_first M j, ownGap, trails]
  exact max_le (sub_nonneg.mpr (le_sup' _ (mem_univ _)))
    (sub_le_sub (le_sup' _ (mem_univ x)) le_rfl)

/-- No later write can affect the grade of the very first episode. -/
theorem one_refit_le (k : ℕ) (b : Belief Ω) (w : S) (u : T) :
    max 0 (B.prefixPay M 1 (k+1) b u - A.prefixPay M 1 (k+1) b w) ≤
      A.ownGap M 1 k b w := by
  have h := A.substitution_le M 0 k b w (B.choose u k b)
  simpa [prefixPay, ownScore, written] using h

/-- With both programs retained, a genuine gain still certifies a lower
bound on the total shortfall over the tested stretch. -/
theorem refit_le_total (j k : ℕ) (h : j ≤ k) (b : Belief Ω) (w : S) (u : T) :
    max 0 (B.prefixPay M j k b u - A.prefixPay M j k b w) ≤
      M.W j b - A.prefixPay M j k b w :=
  max_le (sub_nonneg.mpr (A.prefix_le_best M j k h b w))
    (sub_le_sub (B.prefix_le_best M j k h b u) le_rfl)

namespace RefitExample

/-- Fully known pay in [0,1], one place, no information in the observation. -/
def known : EpisodicBayesModel Unit Bool Unit where
  pay _ x := if x then 1 else 0
  lik _ _ _ := 1
  lik_nonneg _ _ _ := zero_le_one
  lik_sum _ _ := by simp

def certain : Belief Unit where
  p _ := 1
  nonneg _ := zero_le_one
  sum_one := by simp

/-- Two weight bits, specifying today's choice and all later ones. -/
def program : ClaimProcess Unit Bool Unit (Bool × Bool) where
  claim _ _ _ := 0
  choose w _ _ := w.1
  write w _ _ _ _ := (w.2, w.2)

lemma pay (x : Bool) : known.meanPay certain x = if x then 1 else 0 := by
  simp [meanPay, known, certain]

lemma next (x : Bool) : known.post certain x () = certain := by
  have he : known.obsProb certain x () = 1 := by simp [obsProb, known, certain]
  ext i
  rw [post, dite_eq_right (by rw [he]; norm_num)]
  simp only [he]
  simp [known, certain]

lemma reads (k : ℕ) (w : Bool × Bool) (x : Bool) (f : Belief Unit → Bool × Bool → ℝ) :
    program.written known k certain w x f = f certain (w.2, w.2) := by
  have he : known.obsProb certain x () = 1 := by simp [obsProb, known, certain]
  simp [written, next, he]
  rfl

lemma stationary (k : ℕ) (y : Bool) :
    program.prefixPay known k k certain (y,y) = (k : ℝ) * (if y then 1 else 0) := by
  induction k with
  | zero => simp [prefixPay]
  | succ k ih =>
    rw [prefixPay, reads, pay]
    change (if y then (1 : ℝ) else 0) + program.prefixPay known k k certain (y,y) = _
    rw [ih, Nat.cast_succ]
    ring

lemma first (k : ℕ) (y x : Bool) :
    program.ownScore known (k+1) k certain (true,y) x =
      (if x then 1 else 0) + (k : ℝ) * (if y then 1 else 0) := by
  rw [ownScore, reads, pay, Nat.add_sub_cancel, min_self, stationary]

/-- The first action is optimal in both copies. Keeping the refit can
nevertheless change pay by the whole range of the remaining life. -/
theorem full_difference (k : ℕ) (y : Bool) :
    program.ownGap known (k+1) k certain (true,y) = 0 ∧
    program.prefixPay known (k+1) (k+1) certain (true, !y) -
      program.prefixPay known (k+1) (k+1) certain (true,y) =
        if y then -(k : ℝ) else k := by
  have h (z : Bool) : program.prefixPay known (k+1) (k+1) certain (true,z) =
      1 + (k : ℝ) * (if z then 1 else 0) := by
    have ht := program.follows_first known k k certain (true,z)
    rw [min_self, first] at ht
    exact ht
  constructor
  · rw [ownGap, trails, sub_eq_zero]
    refine le_antisymm (sup'_le _ _ fun x _ => ?_) (le_sup' _ (mem_univ _))
    rw [first, first]
    cases x <;> simp [program]
  · rw [h, h]
    cases y <;> simp

end RefitExample

#print axioms carry_eq_losses
#print axioms refit_eq
#print axioms substitution_le
#print axioms one_refit_le
#print axioms refit_le_total
#print axioms RefitExample.full_difference

end
end SelfBootstrapRegret.EpisodicBayesModel.ClaimProcess
