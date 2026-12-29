import LivedSpan

/-!
# What evidence gathered under old claims says of a learner that has moved

The learner had claims `G₁`, whose inconsistency was `θ (φ k b)`. It moves to claims `G₂` and acts
on those. Read everything by the OLD claims. Then against any course `σ`, exactly,

  pay of `σ` - pay of the new learner
    = `θ` (summed features of `σ` less those of the new learner)
      - what `σ` gives up by the old claims + what the new learner gives up by the old claims,

and the last part is met only where the new choice differs from the old. There it is at most the
move of the claims after the new way less that after the old way.
-/

open scoped BigOperators
open Finset

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
  {V : Type*} [AddCommGroup V] [Module ℝ V]

variable (M : EpisodicBayesModel Ω X O)

/-- Any two courses, read by any claims. Neither need follow the claims. -/
theorem courses_gap_eq (G₁ : ℕ → Belief Ω → ℝ) (ρ σ : Policy Ω X)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, G₁ 0 b = 0)
    (hslack : ∀ k b, M.T_boot G₁ k b - G₁ (k + 1) b = θ (φ k b)) (L : ℕ) (b : Belief Ω) :
    M.V_pol σ L b - M.V_pol ρ L b =
      θ (M.featSum σ φ L b - M.featSum ρ φ L b) - M.forgone G₁ σ L b + M.forgone G₁ ρ L b := by
  have h1 := M.claim_sub_course G₁ σ φ θ h0 hslack L b
  have h2 := M.claim_sub_course G₁ ρ φ θ h0 hslack L b
  unfold G_pol at h1 h2
  rw [map_sub]; linarith

/-- How far the claims move after way `x`. -/
noncomputable def moved (G₁ G₂ : ℕ → Belief Ω → ℝ) (k : ℕ) (b : Belief Ω) (x : X) : ℝ :=
  M.after (fun b' => G₂ k b' - G₁ k b') b x

lemma margin_le_moved (G₁ G₂ : ℕ → Belief Ω → ℝ) {π ρ : Policy Ω X}
    (hπ : M.IsGreedyFor G₁ π) (hρ : M.IsGreedyFor G₂ ρ) (k : ℕ) (b : Belief Ω) :
    M.T_boot G₁ k b - M.Qhat G₁ k b (ρ k b) ≤
      M.moved G₁ G₂ k b (ρ k b) - M.moved G₁ G₂ k b (π k b) := by
  have h1 := M.Qhat_le_T_boot G₂ k b (π k b)
  rw [← hρ k b] at h1
  have h2 := M.Qhat_sub_Qhat G₂ G₁ k b (ρ k b)
  have h3 := M.Qhat_sub_Qhat G₂ G₁ k b (π k b)
  rw [← hπ k b]
  unfold moved
  linarith

/-- The new learner gives up, by the old claims, at most the move of the claims between the two
choices, summed over its own course. Where the choice has not changed the term is nought. -/
theorem forgone_le_moved (G₁ G₂ : ℕ → Belief Ω → ℝ) {π ρ : Policy Ω X}
    (hπ : M.IsGreedyFor G₁ π) (hρ : M.IsGreedyFor G₂ ρ) (L : ℕ) (b : Belief Ω) :
    M.forgone G₁ ρ L b ≤
      M.polSum ρ (fun k b' => if ρ k b' = π k b' then 0 else
        M.moved G₁ G₂ k b' (ρ k b') - M.moved G₁ G₂ k b' (π k b')) (fun _ => 0) L b := by
  refine M.polSum_mono ρ (fun k b' => ?_) (fun _ => le_rfl) L b
  split_ifs with h
  · rw [h, hπ k b', sub_self]
  · exact M.margin_le_moved G₁ G₂ hπ hρ k b'

/-- **Loss of the learner that has moved, on evidence gathered before it moved.** If the old
claims are consistent on a set `S` of rows whose span holds the summed features of `σ` and of the
new course, the new learner falls short of `σ` by at most the claims' move at changed choices. -/
theorem moved_loss_le (G₁ G₂ : ℕ → Belief Ω → ℝ) {π ρ : Policy Ω X} (σ : Policy Ω X)
    (hπ : M.IsGreedyFor G₁ π) (hρ : M.IsGreedyFor G₂ ρ)
    (φ : ℕ → Belief Ω → V) (θ : V →ₗ[ℝ] ℝ) (h0 : ∀ b, G₁ 0 b = 0)
    (hslack : ∀ k b, M.T_boot G₁ k b - G₁ (k + 1) b = θ (φ k b)) (L : ℕ) (b : Belief Ω)
    (S : Set V) (hS : ∀ v ∈ S, θ v = 0)
    (hspan : M.featSum σ φ L b - M.featSum ρ φ L b ∈ Submodule.span ℝ S) :
    M.V_pol σ L b - M.V_pol ρ L b ≤
      M.polSum ρ (fun k b' => if ρ k b' = π k b' then 0 else
        M.moved G₁ G₂ k b' (ρ k b') - M.moved G₁ G₂ k b' (π k b')) (fun _ => 0) L b := by
  rw [M.courses_gap_eq G₁ ρ σ φ θ h0 hslack L b, unseen_zero_of_mem hspan θ hS]
  linarith [M.forgone_nonneg G₁ σ L b, M.forgone_le_moved G₁ G₂ hπ hρ L b]

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_loss_le
