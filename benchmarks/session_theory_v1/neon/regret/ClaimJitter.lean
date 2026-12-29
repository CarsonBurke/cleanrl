import HorizonFreeLines

/-!
# What the noise of a claim can cost

`HorizonFreeLines` rewards learning by the change of a claimed rate times the turns left.  Two facts on the noise this lets in.

1. **The split is only a way of writing.**  With the critic written `(turns left) * claim + G`, its one-turn error does not
   depend on the claim at all.  So `G` taught beside a claim learns nothing that a critic of the whole pay left would not;
   which claim is chosen decides only how hard the rest is to learn.
2. **Honest claims have a budget.**  Along any course of learning the claimed final rate of a true belief moves so that
   its squared moves sum, in the mean, to at most `K ^ 2 - rate ^ 2`, `K` bounding an episode's mean pay, however long the
   course.  With `L` turns left at most, the squared noise it lets in is under `L ^ 2` times that for the whole course,
   not for each turn.  Claims that move more, in the mean, are not a true belief's.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret

/-- One-turn error of a critic `V` of the pay left. -/
def tdError (pay V : ℕ → ℝ) (t : ℕ) : ℝ := pay t + V (t + 1) - V t

/-- One-turn error of `G` under the shaped reward. -/
def shapedError (L : ℕ) (pay claim g : ℕ → ℝ) (t : ℕ) : ℝ := shaped L pay claim t + g (t + 1) - g t

/-- The claim drops out of the error. -/
theorem shapedError_eq (L : ℕ) (pay claim g : ℕ → ℝ) (t : ℕ) :
    shapedError L pay claim g t = tdError pay (fun s => ((L : ℝ) - s) * claim s + g s) t := by
  simp only [shapedError, shaped, tdError]
  push_cast
  ring

namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- Mean sum of squared moves of the claimed final rate along a course. -/
noncomputable def jitter : Course X O → Belief Ω → ℝ
  | .stop, _ => 0
  | .go x next, b => ∑ o, M.obsProb b x o *
      ((M.rate (next o) (M.post b x o) - M.rate (.go x next) b) ^ 2 + jitter (next o) (M.post b x o))

/-- The same with each move weighted by the turns left after it, `L` at the start. -/
noncomputable def weightedJitter : ℕ → Course X O → Belief Ω → ℝ
  | _, .stop, _ => 0
  | L, .go x next, b => ∑ o, M.obsProb b x o *
      ((((L - 1 : ℕ) : ℝ) * (M.rate (next o) (M.post b x o) - M.rate (.go x next) b)) ^ 2 +
        weightedJitter (L - 1) (next o) (M.post b x o))

/-- **Honest claims have a budget**, and it does not grow with the length of the course. -/
theorem jitter_le {K : ℝ} (hK : ∀ b, M.greedyPay b ^ 2 ≤ K ^ 2) :
    ∀ (c : Course X O) (b : Belief Ω), M.jitter c b ≤ K ^ 2 - M.rate c b ^ 2
  | .stop, b => by simp only [jitter, rate]; linarith [hK b]
  | .go x next, b => by
      have hr : ∑ o, M.obsProb b x o * M.rate (next o) (M.post b x o) = M.rate (.go x next) b := rfl
      calc M.jitter (.go x next) b
          ≤ ∑ o, M.obsProb b x o * ((M.rate (next o) (M.post b x o) - M.rate (.go x next) b) ^ 2 +
              (K ^ 2 - M.rate (next o) (M.post b x o) ^ 2)) := by
            simp only [jitter]
            gcongr with o
            · exact M.obsProb_nonneg b x o
            · exact jitter_le hK (next o) (M.post b x o)
        _ = ∑ o, (M.obsProb b x o * (K ^ 2 + M.rate (.go x next) b ^ 2) -
              M.obsProb b x o * M.rate (next o) (M.post b x o) * (2 * M.rate (.go x next) b)) :=
            sum_congr rfl fun o _ => by ring
        _ = K ^ 2 - M.rate (.go x next) b ^ 2 := by
            rw [sum_sub_distrib, ← sum_mul, ← sum_mul, M.obsProb_sum_one, hr]
            ring

lemma jitter_nonneg : ∀ (c : Course X O) (b : Belief Ω), 0 ≤ M.jitter c b
  | .stop, _ => le_refl _
  | .go x next, b => sum_nonneg fun o _ =>
      mul_nonneg (M.obsProb_nonneg b x o) (add_nonneg (sq_nonneg _) (jitter_nonneg (next o) (M.post b x o)))

theorem weightedJitter_le : ∀ (c : Course X O) (L : ℕ) (b : Belief Ω),
    M.weightedJitter L c b ≤ (L : ℝ) ^ 2 * M.jitter c b
  | .stop, L, b => by simp [weightedJitter, jitter]
  | .go x next, L, b => by
      simp only [weightedJitter, jitter]
      rw [mul_sum]
      refine sum_le_sum fun o _ => ?_
      have hj := weightedJitter_le (next o) (L - 1) (M.post b x o)
      have hL : (((L - 1 : ℕ) : ℝ)) ^ 2 ≤ (L : ℝ) ^ 2 := by
        gcongr
        exact Nat.sub_le L 1
      have h0 : 0 ≤ M.jitter (next o) (M.post b x o) := M.jitter_nonneg _ _
      have hsq := sq_nonneg (M.rate (next o) (M.post b x o) - M.rate (.go x next) b)
      rw [mul_left_comm]
      refine mul_le_mul_of_nonneg_left ?_ (M.obsProb_nonneg b x o)
      rw [mul_pow, mul_add]
      exact add_le_add (mul_le_mul_of_nonneg_right hL hsq) (hj.trans (mul_le_mul_of_nonneg_right hL h0))

/-- The turns-left factor is paid once for a life, not once a turn. -/
theorem weightedJitter_budget {K : ℝ} (hK : ∀ b, M.greedyPay b ^ 2 ≤ K ^ 2) (c : Course X O) (L : ℕ) (b : Belief Ω) :
    M.weightedJitter L c b ≤ (L : ℝ) ^ 2 * (K ^ 2 - M.rate c b ^ 2) :=
  (M.weightedJitter_le c L b).trans (mul_le_mul_of_nonneg_left (M.jitter_le hK c b) (sq_nonneg _))

end EpisodicBayesModel

end SelfBootstrapRegret
