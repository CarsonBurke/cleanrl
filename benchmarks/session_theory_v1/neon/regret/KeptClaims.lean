import SubsolutionExecution

/-!
# Claims a life bears out

For a learner that acts on its own claims, whether the claims promise too much is a matter of its
own path alone: no premise on ways not taken is needed. Whether they promise too little is not.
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

/-- Loss of the learner = what its claim falls short of `G` + its lived slack. -/
theorem loss_eq_short_add_slack (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b = (M.G L b - Ghat L b) +
      M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (fun _ => 0) L b := by
  have h := M.hatG_sub_G_pol_eq Ghat π hπ L b
  rw [show Ghat 0 = fun _ => 0 from funext h0] at h
  rw [← h, ← M.G_sub_G_pol_eq π L b]; ring

/-- If the claims promise no more than the next step bears out at the situations the learner
itself can meet, it earns at least what it claims. -/
theorem kept_of_lived (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X) (hπ : M.IsGreedyFor Ghat π)
    (h0 : ∀ b, Ghat 0 b = 0) :
    ∀ (L : ℕ) (b : Belief Ω),
      (∀ s ∈ M.Lived π L b, Ghat (s.1 + 1) s.2 ≤ M.T_boot Ghat s.1 s.2) →
      Ghat L b ≤ M.G_pol π L b
  | 0, b, _ => by rw [h0 b, M.G_pol_zero]
  | L + 1, b, h => by
      have h1 := h (L, b) (by simp [Lived])
      rw [M.G_pol_succ]
      refine h1.trans ?_
      rw [← hπ L b]
      unfold Qhat
      have h2 : M.after (Ghat L) b (π L b) ≤ M.after (M.G_pol π L) b (π L b) := by
        refine sum_le_sum fun o _ => ?_
        by_cases ho : M.obsProb b (π L b) o = 0
        · simp [ho]
        · refine mul_le_mul_of_nonneg_left (kept_of_lived Ghat π hπ h0 L _ fun s hs => h s ?_)
            (M.obsProb_nonneg _ _ _)
          exact Or.inr (Set.mem_biUnion
            (show o ∈ {o : O | M.obsProb b (π L b) o ≠ 0} from ho) hs)
      linarith

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_eq_short_add_slack
#print axioms SelfBootstrapRegret.EpisodicBayesModel.kept_of_lived
