import ChoiceBill
import BootstrappedLearnerError

/-!
# The bill along the course actually executed

Use the same policy, executed pay, and expectation of a sum as
BootstrappedLearnerError.lean. In particular every term after the
first is read at the posterior along the learner's own course.

Only the sum of the three charges is regret. For general auxiliary
budgets the middle term can be negative, even when the claims are
exact and the proof budget is tight in every belief.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
noncomputable section

open SelectionNews

variable {Ω X O : Type*}
    [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    {M : EpisodicBayesModel Ω X O} {R : X → O → ℝ} {f : Ω → X}

variable (M) (π : Policy Ω X)

/-- Linearity of the given executed-policy sum with zero terminal value. -/
theorem sum_add (s t : ℕ → Belief Ω → ℝ) :
    ∀ (L : ℕ) (b : Belief Ω),
      M.polSum π (fun k b' => s k b' + t k b') (fun _ => 0) L b =
        M.polSum π s (fun _ => 0) L b + M.polSum π t (fun _ => 0) L b
  | 0, b => by simp [polSum]
  | L+1, b => by
    simp only [polSum]
    have hf : M.polSum π (fun k b' => s k b' + t k b') (fun _ => 0) L =
        fun c => M.polSum π s (fun _ => 0) L c + M.polSum π t (fun _ => 0) L c :=
      funext (sum_add s t L)
    rw [hf, M.after_add]
    ring

theorem regret_step_eq (L : ℕ) (b : Belief Ω) :
    M.regret_pol π (L+1) b = M.bestWorldPay b - M.meanPay b (π L b) +
        M.after (M.regret_pol π L) b (π L b) := by
  have he : M.after (M.regret_pol π L) b (π L b) =
      (L:ℝ) * M.bestWorldPay b - M.after (M.V_pol π L) b (π L b) := by
    simp only [after, regret_pol, mul_sub, sum_sub_distrib,
      mul_left_comm (M.obsProb b (π L b) _) (L:ℝ), ← mul_sum, M.bestWorldPay_martingale]
  rw [he, regret_pol, V_pol]
  push_cast
  ring

theorem regret_sum :
    ∀ (L : ℕ) (b : Belief Ω),
      M.regret_pol π L b =
        M.polSum π (fun k c => M.bestWorldPay c - M.meanPay c (π k c)) (fun _ => 0) L b
  | 0, b => by simp [regret_pol, V_pol, polSum]
  | L+1, b => by
    rw [regret_step_eq, polSum]
    exact congrArg (fun a => _ + M.after a b (π L b)) (funext (regret_sum L))

/-- A bound on charges against a potential which may depend on turns left.
    Both the change of belief and the change of the clock are accounted for. -/
theorem budget_sum (c : ℕ → Belief Ω → ℝ) (U : ℕ → Belief Ω → ℝ)
    (hU : ∀ b, 0 ≤ U 0 b)
    (hw : ∀ k b, c k b ≤ U (k+1) b - M.after (U k) b (π k b)) :
    ∀ (L : ℕ) (b : Belief Ω), M.polSum π c (fun _ => 0) L b ≤ U L b
  | 0, b => hU b
  | L+1, b => by
    rw [polSum]
    have hs := M.after_mono (budget_sum c U hU hw L) b (π L b)
    linarith only [hs, hw L b]

variable {M}

/-- The three terms on exactly the same sequence of beliefs and times.
    The charges can change with the time left. -/
theorem split_executed (hr : Reveals M R) (hf : Told M f)
    (w : ℕ → Belief Ω → X → ℝ) (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b =
      M.polSum π (fun k c => w k c (π k c)) (fun _ => 0) L b +
      M.polSum π (fun k c => residual M f R (w k) c) (fun _ => 0) L b +
      M.polSum π (fun k c => extra M f (w k) c (π k c)) (fun _ => 0) L b := by
  rw [regret_sum, ← sum_add, ← sum_add]
  exact congrArg (fun s => M.polSum π s (fun _ => 0) L b)
    (funext fun k => funext fun c => split_choice hr hf (w k) c (π k c))

/-- A fixed proof budget gives the Bayes bound plus the signed excess
    accumulated by the actual learner. -/
theorem executed_bound (hr : Reveals M R) (hf : Told M f)
    {w : Belief Ω → X → ℝ} {U : Belief Ω → ℝ}
    (hU : ∀ c, 0 ≤ U c) (hw : Funded M U w) {ε : ℝ}
    (he : ∀ c, residual M f R w c ≤ ε) (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b ≤ U b + L * ε +
      M.polSum π (fun k c => extra M f w c (π k c)) (fun _ => 0) L b := by
  rw [split_executed π hr hf (fun _ => w)]
  have hp := budget_sum M π (fun k c => w c (π k c)) (fun _ => U) hU
    (fun k c => hw c (π k c)) L b
  have hg := M.polSum_le_bound π (f := fun _ c => residual M f R w c)
    (t := fun _ => 0) (c := fun _ => ε) (c₀ := 0)
    L (fun _ _ c => he c) (fun _ => le_rfl) b
  simp only [sum_const, card_range, nsmul_eq_mul, zero_add] at hg
  exact add_le_add_left (add_le_add hp hg) _

/-- Any bound on execution error may be substituted. Discarding the
    signed residual would require a separate nonnegativity premise. -/
theorem extra_bound (hr : Reveals M R) (hf : Told M f)
    {w : ℕ → Belief Ω → X → ℝ} (hw : ∀ k c x, 0 ≤ w k c x)
    (L : ℕ) (b : Belief Ω) {loss : ℝ} (hl : M.W L b - M.V_pol π L b ≤ loss) :
    M.polSum π (fun k c => extra M f (w k) c (π k c)) (fun _ => 0) L b ≤
      M.bayesRegret L b + loss -
      M.polSum π (fun k c => residual M f R (w k) c) (fun _ => 0) L b := by
  have hp := M.polSum_mono π (f₁ := fun _ _ => 0) (f₂ := fun k c => w k c (π k c))
    (t₁ := fun _ => 0) (t₂ := fun _ => 0) (fun k c => hw k c (π k c)) (fun _ => le_rfl) L b
  rw [M.polSum_zero] at hp
  linarith only [M.regret_pol_eq π L b, split_executed π hr hf w L b, hp, hl]

#print axioms split_executed
#print axioms executed_bound
#print axioms extra_bound

end
end SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
