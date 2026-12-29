import HorizonFreeLines
import RateCostTransfer

/-!
# Moving-memory forecasts for the Bayes course lines

This connects the generic closure theorem to the finite Bayes model. A running
state is the remaining supplied course and the belief after the actual writes.
After stopping, the rate is held, so one can compare two courses at the same
depth even when the number of actual writes is random and observation-dependent.
A depth is only a proof device. The line can be read at any life length.
-/

open Finset
open RateCostClosure
set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret.EpisodicBayesModel
noncomputable section

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

def current (s : Course X O × Belief Ω) : X :=
  match s.1 with
  | .stop => M.greedyAct s.2
  | .go x _ => x

def written (s : Course X O × Belief Ω) (o : O) : Course X O × Belief Ω :=
  match s.1 with
  | .stop => s
  | .go x next => (next o, M.post s.2 x o)

/-- Only the conditional expectation of the current pay enters the two heads.
    A realized pay with that mean gives the same expected targets. -/
def courseWrite : Write (Course X O × Belief Ω) O where
  prob s := M.obsProb s.2 (M.current s)
  nonneg s := M.obsProb_nonneg s.2 (M.current s)
  total s := M.obsProb_sum_one s.2 (M.current s)
  next := M.written
  pay s _ := M.meanPay s.2 (M.current s)

def claim (s : Course X O × Belief Ω) := M.greedyPay s.2

lemma stopped_pair (k : ℕ) (b : Belief Ω) :
    M.courseWrite.rate M.claim k (.stop,b) = M.greedyPay b ∧
    M.courseWrite.cost M.claim k (.stop,b) = 0 := by
  induction k with
  | zero => simp [claim]
  | succ k ih =>
    have h := M.courseWrite.row_targets M.claim k (.stop,b)
    change (_, _) = (∑ o, M.obsProb b (M.greedyAct b) o *
      M.courseWrite.rate M.claim k (.stop,b),
      ∑ o, M.obsProb b (M.greedyAct b) o *
        (M.courseWrite.cost M.claim k (.stop,b) +
         M.courseWrite.rate M.claim k (.stop,b) - M.meanPay b (M.greedyAct b))) at h
    rw [ih.1, ih.2, M.meanPay_greedyAct, ← sum_mul, ← sum_mul, M.obsProb_sum_one] at h
    simpa only [one_mul, zero_add, sub_self, Prod.mk.injEq] using h

/-- Equality for observation-dependent stopping, with no product-of-means
    approximation for time spent and rate achieved. -/
theorem course_pair (k : ℕ) (p : Course X O) (b : Belief Ω) (h : p.Within k) :
    M.courseWrite.rate M.claim k (p,b) = M.rate p b ∧
    M.courseWrite.cost M.claim k (p,b) = M.cost p b := by
  induction k generalizing p b with
  | zero =>
    cases p with
    | stop => exact M.stopped_pair 0 b
    | go x next => exact False.elim h
  | succ k ih =>
    cases p with
    | stop => exact M.stopped_pair (k+1) b
    | go x next =>
      have hp := M.courseWrite.row_targets M.claim k (.go x next,b)
      change (_, _) =
        (∑ o, M.obsProb b x o * M.courseWrite.rate M.claim k (next o,M.post b x o),
         ∑ o, M.obsProb b x o *
           (M.courseWrite.cost M.claim k (next o,M.post b x o) +
            M.courseWrite.rate M.claim k (next o,M.post b x o) - M.meanPay b x)) at hp
      have hj := fun o => ih (next o) (M.post b x o) (h o)
      rw [Prod.mk.injEq] at hp
      constructor
      · rw [hp.1, rate]
        exact sum_congr rfl fun o _ => by rw [(hj o).1]
      · rw [hp.2, cost]
        simp only [mul_sub, sum_sub_distrib, ← Finset.sum_mul, M.obsProb_sum_one, one_mul]
        congr 1
        exact sum_congr rfl fun o _ => by rw [(hj o).1, (hj o).2]

/-- The actual Bayes comparison is a line in the two predictions. -/
theorem course_line (τ : Course X O × Belief Ω → ℝ)
    (k : ℕ) (p : Course X O) (b : Belief Ω) (h : p.Within k) (L : ℝ) :
    M.courseWrite.line τ M.claim k L (p,b) =
      (L * (M.rate p b - M.greedyPay b) - M.cost p b) / τ (p,b) := by
  obtain ⟨hr, hc⟩ := M.course_pair k p b h
  rw [Write.line, Write.gain, Write.debt, hr, hc]
  change L * ((M.rate p b - M.greedyPay b) / _) - _ = _
  ring

theorem line_lower_bound (τ : Course X O × Belief Ω → ℝ)
    (hτ : ∀ s, 0 < τ s) (k : ℕ) (p : Course X O) (b : Belief Ω)
    (h : p.Within k) (L : ℕ) :
    M.courseWrite.line τ M.claim k L (p,b) ≤ M.G L b / τ (p,b) := by
  rw [M.course_line τ k p b h]
  exact div_le_div_of_nonneg_right (M.learningValue_ge_line p L b) (hτ _).le

/-- The same feature can transfer across distinct courses and starting
    beliefs, provided the law of the actual writes gives the closure in
    RateCostTransfer.symmetry_iff. A common normalizer is not required. -/
theorem transfer_courses {Z : Type*} (z : Course X O × Belief Ω → Z)
    (τ : Course X O × Belief Ω → ℝ)
    (hs : M.courseWrite.shares z τ M.claim)
    (k : ℕ) (p q : Course X O) (b d : Belief Ω)
    (hp : p.Within k) (hq : q.Within k) (he : z (p,b) = z (q,d)) (L : ℝ) :
    (L * (M.rate p b - M.greedyPay b) - M.cost p b) / τ (p,b) =
      (L * (M.rate q d - M.greedyPay d) - M.cost q d) / τ (q,d) := by
  rw [← M.course_line τ k p b hp, ← M.course_line τ k q d hq]
  obtain ⟨hr, hc⟩ := hs (p,b) (q,d) he k
  rw [Write.line, Write.line, hr, hc]

#print axioms course_pair
#print axioms line_lower_bound
#print axioms transfer_courses

end
end SelfBootstrapRegret.EpisodicBayesModel
