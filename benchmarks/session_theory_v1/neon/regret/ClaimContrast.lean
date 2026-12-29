import RegretPrice

/-!
# Error between the continuation claims of two choices

Only the *difference* of the expected claim errors after the learner's
write affects a comparison. The term due to using some other proof
budget is separate. With the true regret price it disappears.

Along the executed course the difference of errors at the true and claimed
choices pays for two nonnegative terms, the loss against Bayes and the
learner's own margin for its choice over the true one. A common level
of claim error cancels at every step. This is a theorem about claims.
The true continuation on a course never taken need not be observable.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
noncomputable section

variable {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    (M : EpisodicBayesModel Ω X O)

/-- Positive when the remaining gain of learning is underclaimed. -/
def errorAfter (Ghat : ℕ → Belief Ω → ℝ) (k : ℕ) (b : Belief Ω) (x : X) : ℝ :=
  M.after (fun c => M.G k c - Ghat k c) b x

theorem errorAfter_eq (Ghat : ℕ → Belief Ω → ℝ) (k : ℕ) (b : Belief Ω) (x : X) :
    errorAfter M Ghat k b x = M.Qhat M.G k b x - M.Qhat Ghat k b x :=
  (M.Qhat_sub_Qhat M.G Ghat k b x).symm

/-- Exactly where a generic proof charge differs from a claim error. -/
theorem extra_split (f : Ω → X) (Ghat : ℕ → Belief Ω → ℝ)
    (w : Belief Ω → X → ℝ) (k : ℕ) (b : Belief Ω) (y : X) :
    extra M f w b y =
      contrast f b y (errorAfter M Ghat k b) +
      contrast f b y (fun x => w b x - saving M k b x) +
      contrast f b y (M.Qhat Ghat k b) := by
  have he : (fun x => M.meanPay b x + w b x) =
      fun x => errorAfter M Ghat k b x + (w b x - saving M k b x) +
        M.Qhat Ghat k b x + (M.greedyPay b - M.G k b) := by
    funext x
    rw [errorAfter_eq]
    linarith only [score_eq M k b x]
  rw [extra, he, contrast_level, contrast_add, contrast_add]

/-- Equivalence at the current choice only. The margin in the claim must
    cover the excess underclaim of each alternative relative to this one. -/
theorem exact_iff (Ghat : ℕ → Belief Ω → ℝ) (k : ℕ) (b : Belief Ω) (y : X) :
    gap M k b y = 0 ↔ ∀ x,
      errorAfter M Ghat k b x - errorAfter M Ghat k b y ≤
        M.Qhat Ghat k b y - M.Qhat Ghat k b x := by
  simp only [errorAfter_eq]
  constructor
  · intro h x
    have hx := M.Qhat_le_T_boot M.G k b x
    rw [M.T_boot_exact] at hx
    unfold gap at h
    linarith
  · intro h
    have hh : M.T_boot M.G k b ≤ M.Qhat M.G k b y :=
      sup'_le _ _ fun x _ => by linarith only [h x]
    rw [M.T_boot_exact] at hh
    exact le_antisymm (sub_nonpos.mpr hh) (gap_nonneg M k b y)

variable {M} {Ghat : ℕ → Belief Ω → ℝ} {π π₀ : Policy Ω X}

theorem extra_le_claim (f : Ω → X) (hπ : M.IsGreedyFor Ghat π)
    (w : Belief Ω → X → ℝ) (k : ℕ) (b : Belief Ω) :
    extra M f w b (π k b) ≤
      contrast f b (π k b) (errorAfter M Ghat k b) +
      contrast f b (π k b) (fun x => w b x - saving M k b x) := by
  rw [extra_split M f Ghat w k]
  apply add_le_of_nonpos_right
  apply contrast_nonpos
  intro x
  rw [hπ k b]
  exact M.Qhat_le_T_boot Ghat k b x

theorem extra_saving_le (f : Ω → X) (hπ : M.IsGreedyFor Ghat π)
    (k : ℕ) (b : Belief Ω) :
    extra M f (saving M k) b (π k b) ≤ contrast f b (π k b) (errorAfter M Ghat k b) := by
  simpa [contrast] using extra_le_claim f hπ (saving M k) k b

theorem claim_gap_eq (Ghat : ℕ → Belief Ω → ℝ) (h₀ : M.IsGreedyFor M.G π₀)
    (k : ℕ) (b : Belief Ω) (y : X) :
    gap M k b y + (M.Qhat Ghat k b y - M.Qhat Ghat k b (π₀ k b)) =
      errorAfter M Ghat k b (π₀ k b) - errorAfter M Ghat k b y := by
  rw [errorAfter_eq, errorAfter_eq, h₀ k b, M.T_boot_exact, gap]
  ring

/-- Exact acquisition of the loss and the claimed margin from the same
    error contrast. Both choices in the comparison use the beliefs that
    π actually reached. The continuation at the other choice is latent. -/
theorem claim_sum_eq (π : Policy Ω X) (Ghat : ℕ → Belief Ω → ℝ)
    (h₀ : M.IsGreedyFor M.G π₀) (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b +
      M.polSum π (fun k c => M.Qhat Ghat k c (π k c) - M.Qhat Ghat k c (π₀ k c))
        (fun _ => 0) L b =
      M.polSum π (fun k c =>
        errorAfter M Ghat k c (π₀ k c) - errorAfter M Ghat k c (π k c)) (fun _ => 0) L b := by
  rw [← gap_sum M π, ← sum_add]
  exact congrArg (fun s => M.polSum π s (fun _ => 0) L b)
    (funext fun k => funext fun c => claim_gap_eq Ghat h₀ k c (π k c))

/-- A bound without the auxiliary prices, weights, or absolute levels. -/
theorem loss_le_claim_contrast (hπ : M.IsGreedyFor Ghat π)
    (h₀ : M.IsGreedyFor M.G π₀) (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      M.polSum π (fun k c =>
        errorAfter M Ghat k c (π₀ k c) - errorAfter M Ghat k c (π k c)) (fun _ => 0) L b := by
  rw [← claim_sum_eq π Ghat h₀]
  apply le_add_of_nonneg_right
  conv_lhs => rw [← M.polSum_zero π L b]
  refine M.polSum_mono π ?_ (fun _ => le_rfl) L b
  intro k c
  rw [hπ k c]
  exact sub_nonneg.mpr (M.Qhat_le_T_boot Ghat k c _)

/-- At a single belief, all centered choice gaps have their correct
    magnitude exactly when the auxiliary price differs from the Bayes
    price by a common level across choices. -/
theorem all_gaps_iff (M : EpisodicBayesModel Ω X O) (f : Ω → X)
    (w : Belief Ω → X → ℝ) (k : ℕ) (b : Belief Ω) (ref : X) :
    (∀ y, extra M f w b y - extra M f w b ref = gap M k b y - gap M k b ref) ↔
      ∃ a : ℝ, ∀ y, w b y = saving M k b y + a := by
  simp only [extra, contrast, gap]
  constructor
  · intro h
    refine ⟨w b ref - saving M k b ref, fun y => ?_⟩
    linarith only [h y, score_eq M k b y, score_eq M k b ref]
  · rintro ⟨a, h⟩ y
    linarith only [h y, h ref, score_eq M k b y, score_eq M k b ref]

/-- An alternative budget gives the same comparisons iff the expected
    future error of that budget is independent of today's choice.
    The error can vary with the posterior. -/
theorem budget_gap_iff (M : EpisodicBayesModel Ω X O) (f : Ω → X)
    (U : Belief Ω → ℝ) (k : ℕ) (b : Belief Ω) (ref : X) :
    let w := fun c x => U c - M.after U c x
    (∀ y, extra M f w b y - extra M f w b ref = gap M k b y - gap M k b ref) ↔
      ∀ y, M.after (fun c => U c - M.bayesRegret k c) b y =
           M.after (fun c => U c - M.bayesRegret k c) b ref := by
  dsimp only
  rw [all_gaps_iff]
  simp only [M.after_sub, saving]
  constructor
  · rintro ⟨a, h⟩ y
    linarith only [h y, h ref]
  · intro h
    refine ⟨U b - M.bayesRegret k b -
      (M.after U b ref - M.after (M.bayesRegret k) b ref), fun y => ?_⟩
    linarith only [h y]

#print axioms exact_iff
#print axioms extra_le_claim
#print axioms extra_saving_le
#print axioms claim_sum_eq
#print axioms loss_le_claim_contrast
#print axioms all_gaps_iff
#print axioms budget_gap_iff

end
end SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
