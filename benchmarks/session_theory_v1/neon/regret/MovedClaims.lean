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

/-! ## What the old path can price up to its first change -/

/-- The expected payment at the *first* different decision, read along the old course.
There is no payment when the two courses agree through the end. -/
noncomputable def firstChange (π ρ : Policy Ω X) (price : ℕ → Belief Ω → ℝ) :
    ℕ → Belief Ω → ℝ
  | 0, _ => 0
  | k+1, b => if ρ k b = π k b then M.after (firstChange π ρ price k) b (π k b)
      else price k b

lemma firstChange_mono (π ρ : Policy Ω X) {f g : ℕ → Belief Ω → ℝ}
    (h : ∀ k b, ρ k b ≠ π k b → f k b ≤ g k b) :
    ∀ L b, M.firstChange π ρ f L b ≤ M.firstChange π ρ g L b
  | 0, _ => le_rfl
  | k+1, b => by
      rw [firstChange, firstChange]
      split_ifs with he
      · exact M.after_mono (firstChange_mono π ρ h k) b _
      · exact h k b he

/-- A bound on the remaining bill at the first different choice bounds the full bill.
The prefix has identical actions and identical posterior transitions. -/
lemma polSum_le_firstChange (π ρ : Policy Ω X) (f price : ℕ → Belief Ω → ℝ)
    (hag : ∀ k b, ρ k b = π k b → f k b = 0)
    (hdiff : ∀ k b, ρ k b ≠ π k b →
      f k b + M.after (M.polSum ρ f (fun _ => 0) k) b (ρ k b) ≤ price k b) :
    ∀ L b, M.polSum ρ f (fun _ => 0) L b ≤ M.firstChange π ρ price L b
  | 0, _ => le_rfl
  | k+1, b => by
      rw [polSum, firstChange]
      split_ifs with he
      · rw [hag k b he, zero_add, he]
        exact M.after_mono (polSum_le_firstChange π ρ f price hag hdiff k) b _
      · exact hdiff k b he

/-- Charge the change in expected successor claim between the two decisions. -/
noncomputable def moveGap (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X)
    (k : ℕ) (b : Belief Ω) : ℝ :=
  M.moved G₁ G₂ k b (ρ k b) - M.moved G₁ G₂ k b (π k b)

lemma moveGap_eq (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X) :
    M.moveGap G₁ G₂ π ρ = fun k b => if ρ k b = π k b then 0 else
      M.moved G₁ G₂ k b (ρ k b) - M.moved G₁ G₂ k b (π k b) := by
  funext k b
  unfold moveGap
  split_ifs with he
  · rw [he, sub_self]
  · rfl

/-- The movement bound includes both margins at the same belief. It can be strictly
larger than the old margin given up. -/
theorem moveGap_split (G₁ G₂ : ℕ → Belief Ω → ℝ) {π ρ : Policy Ω X}
    (hπ : M.IsGreedyFor G₁ π) (hρ : M.IsGreedyFor G₂ ρ) (k : ℕ) (b : Belief Ω) :
    M.moveGap G₁ G₂ π ρ k b =
      (M.T_boot G₁ k b - M.Qhat G₁ k b (ρ k b)) +
      (M.T_boot G₂ k b - M.Qhat G₂ k b (π k b)) := by
  rw [moveGap, moved, moved, ← M.Qhat_sub_Qhat, ← M.Qhat_sub_Qhat, ← hπ k b, ← hρ k b]
  ring

/-- The oscillation bound is a premise on the two functions. No attained extremum or
finite set of beliefs is required. -/
lemma moveGap_le_osc (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X) (ℓ : ℕ → ℝ)
    (hosc : ∀ k b c, (G₂ k b - G₁ k b) - (G₂ k c - G₁ k c) ≤ ℓ k)
    (k : ℕ) (b : Belief Ω) : M.moveGap G₁ G₂ π ρ k b ≤ ℓ k := by
  let d := fun c => G₂ k c - G₁ k c
  have hr (c : Belief Ω) : d c ≤ ℓ k + M.after d b (π k b) := by
    have hi : d c - ℓ k ≤ M.after d b (π k b) := by
      rw [← M.after_const (d c - ℓ k) b (π k b)]
      exact M.after_mono (fun a => by dsimp [d]; linarith [hosc k c a]) _ _
    linarith
  have h := M.after_mono hr b (ρ k b)
  rw [M.after_const] at h
  change M.after d b (ρ k b) - M.after d b (π k b) ≤ ℓ k
  linarith

/-- **First change bound.** Only the first charge is evaluated at an old-course belief.
Even that charge can be replaced by ℓ k if the one-step expectations are unavailable. -/
theorem moved_le_first_change (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X) (ℓ : ℕ → ℝ)
    (hosc : ∀ k b c, (G₂ k b - G₁ k b) - (G₂ k c - G₁ k c) ≤ ℓ k)
    (L : ℕ) (b : Belief Ω) :
    M.polSum ρ (M.moveGap G₁ G₂ π ρ) (fun _ => 0) L b ≤
      M.firstChange π ρ (fun k c => M.moveGap G₁ G₂ π ρ k c + ∑ j ∈ range k, ℓ j) L b := by
  refine M.polSum_le_firstChange π ρ _ _ (fun k c he => by rw [moveGap, he, sub_self])
    (fun k c _ => ?_) L b
  apply add_le_add le_rfl
  have ht := M.polSum_le_bound ρ (c := ℓ) (c₀ := 0) (t := fun _ => 0) k
    (fun j _ => M.moveGap_le_osc G₁ G₂ π ρ ℓ hosc j) (fun _ => le_rfl)
  have h := M.after_mono ht c (ρ k c)
  rwa [M.after_const, zero_add] at h

/-- This form uses only the first differing choice and bounds on the two sets of weights. -/
theorem forgone_le_first_osc (G₁ G₂ : ℕ → Belief Ω → ℝ) {π ρ : Policy Ω X}
    (hπ : M.IsGreedyFor G₁ π) (hρ : M.IsGreedyFor G₂ ρ) (ℓ : ℕ → ℝ)
    (hosc : ∀ k b c, (G₂ k b - G₁ k b) - (G₂ k c - G₁ k c) ≤ ℓ k)
    (L : ℕ) (b : Belief Ω) :
    M.forgone G₁ ρ L b ≤ M.firstChange π ρ (fun k _ => ∑ j ∈ range (k+1), ℓ j) L b := by
  have hf := M.forgone_le_moved G₁ G₂ hπ hρ L b
  rw [← M.moveGap_eq] at hf
  refine (hf.trans (M.moved_le_first_change G₁ G₂ π ρ ℓ hosc L b)).trans
    (M.firstChange_mono π ρ (fun k c _ => ?_) L b)
  rw [sum_range_succ, add_comm]
  exact add_le_add le_rfl (M.moveGap_le_osc G₁ G₂ π ρ ℓ hosc k c)

/-- Against the old policy itself the first change also gives an exact decomposition
in ordinary pay. No linear sharing premise is needed here. -/
theorem pay_gap_first_change (π ρ : Policy Ω X) :
    ∀ L b, M.V_pol π L b - M.V_pol ρ L b =
      M.firstChange π ρ (fun k c => M.V_pol π (k+1) c - M.V_pol ρ (k+1) c) L b
  | 0, b => by simp [firstChange, V_pol_zero]
  | k+1, b => by
      rw [firstChange]
      split_ifs with he
      · have ih : (fun c => M.V_pol π k c - M.V_pol ρ k c) =
            M.firstChange π ρ (fun j c => M.V_pol π (j+1) c - M.V_pol ρ (j+1) c) k :=
          funext (pay_gap_first_change π ρ k)
        rw [V_pol, V_pol, he, ← ih, M.after_sub]
        ring
      · rfl

lemma pay_range (π : Policy Ω X) (lo hi : ℝ)
    (hr : ∀ b x, M.meanPay b x ∈ Set.Icc lo hi) :
    ∀ (k : ℕ) b, M.V_pol π k b ∈ Set.Icc ((k : ℝ)*lo) ((k : ℝ)*hi)
  | 0, b => by simp [V_pol_zero]
  | k+1, b => by
      have hl := M.after_mono (fun c => (pay_range π lo hi hr k c).1) b (π k b)
      have hu := M.after_mono (fun c => (pay_range π lo hi hr k c).2) b (π k b)
      rw [M.after_const] at hl hu
      rw [V_pol, Nat.cast_succ]
      obtain ⟨h₁, h₂⟩ := hr b (π k b)
      constructor <;> linarith

theorem pay_gap_le_first_range (π ρ : Policy Ω X) (lo hi : ℝ)
    (hr : ∀ b x, M.meanPay b x ∈ Set.Icc lo hi) (L : ℕ) (b : Belief Ω) :
    M.V_pol π L b - M.V_pol ρ L b ≤
      M.firstChange π ρ (fun k _ => ((k+1 : ℕ) : ℝ) * (hi-lo)) L b := by
  rw [M.pay_gap_first_change]
  refine M.firstChange_mono π ρ (fun k c _ => ?_) L b
  rw [mul_sub]
  exact sub_le_sub (M.pay_range π lo hi hr (k+1) c).2 (M.pay_range ρ lo hi hr (k+1) c).1

/-! ## Exact telescoping and a sufficient condition for paying only once -/

/-- The change in forecast now less its expected change at the successor of the OLD choice. -/
noncomputable def moveDrift (G₁ G₂ : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (k : ℕ) (b : Belief Ω) : ℝ :=
  (G₂ (k+1) b - G₁ (k+1) b) - M.moved G₁ G₂ k b (π k b)

theorem moveGap_telescope (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X)
    (hz : ∀ c, G₂ 0 c = G₁ 0 c) :
    ∀ L b, M.polSum ρ (M.moveGap G₁ G₂ π ρ) (fun _ => 0) L b =
      M.polSum ρ (M.moveDrift G₁ G₂ π) (fun _ => 0) L b - (G₂ L b - G₁ L b)
  | 0, b => by simp [polSum, hz]
  | k+1, b => by
      have ih := funext (moveGap_telescope G₁ G₂ π ρ hz k)
      rw [polSum, polSum, ih, M.after_sub, moveGap, moveDrift]
      unfold moved
      ring

/-- The full movement charge is the difference between the two courses' expected sums
of the same old-choice drift. The starts and terminal anchors agree. -/
theorem moved_eq_drift_gap (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X)
    (hz : ∀ c, G₂ 0 c = G₁ 0 c) (L : ℕ) (b : Belief Ω) :
    M.polSum ρ (M.moveGap G₁ G₂ π ρ) (fun _ => 0) L b =
      M.polSum ρ (M.moveDrift G₁ G₂ π) (fun _ => 0) L b -
      M.polSum π (M.moveDrift G₁ G₂ π) (fun _ => 0) L b := by
  have he := M.moveGap_telescope G₁ G₂ π π hz L b
  have hzero : M.moveGap G₁ G₂ π π = fun _ _ => 0 := by funext k c; simp [moveGap]
  rw [hzero, M.polSum_zero] at he
  rw [M.moveGap_telescope _ _ _ _ hz]
  linarith

/-- Charge a single upper envelope at the first difference, plus only the *excess*
of old-choice drift over its increments. This can improve the oscillation bound when
the drift is small. The drift premise includes all beliefs reached after the change. -/
theorem moved_le_first_envelope (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X)
    (hz : ∀ c, G₂ 0 c = G₁ 0 c) (u ε : ℕ → ℝ) (hu : u 0 = 0)
    (hd : ∀ k c, M.moveDrift G₁ G₂ π k c ≤ u (k+1) - u k + ε k) (L : ℕ) (b : Belief Ω) :
    M.polSum ρ (M.moveGap G₁ G₂ π ρ) (fun _ => 0) L b ≤
      M.firstChange π ρ (fun k c =>
        u k - M.moved G₁ G₂ k c (π k c) + ∑ j ∈ range k, ε j) L b := by
  have hsum (k : ℕ) (c : Belief Ω) :
      M.polSum ρ (M.moveDrift G₁ G₂ π) (fun _ => 0) k c ≤
        u k + ∑ j ∈ range k, ε j := by
    have h := M.polSum_le_bound ρ (c := fun j => u (j+1) - u j + ε j)
      (c₀ := 0) (t := fun _ => 0) k (fun j _ => hd j) (fun _ => le_rfl) c
    rwa [zero_add, sum_add_distrib, sum_range_sub u, hu, sub_zero] at h
  refine M.polSum_le_firstChange π ρ _ _ (fun k c he => by rw [moveGap, he, sub_self])
    (fun k c _ => ?_) L b
  have hf := funext (M.moveGap_telescope G₁ G₂ π ρ hz k)
  rw [hf, M.after_sub, moveGap]
  have hs := M.after_mono (hsum k) c (ρ k c)
  rw [M.after_const] at hs
  unfold moved
  linarith

/-- One oscillation suffices when the move factors into a nondecreasing length scale
and a bounded function that is a submartingale under the old choices. -/
theorem moved_le_one_osc (G₁ G₂ : ℕ → Belief Ω → ℝ) (π ρ : Policy Ω X)
    (a : ℕ → ℝ) (f : Belief Ω → ℝ) (lo hi : ℝ) (ha : Monotone a) (hz : a 0 = 0)
    (hmove : ∀ j c, G₂ j c - G₁ j c = a j * f c)
    (hf : ∀ c, f c ∈ Set.Icc lo hi)
    (hsub : ∀ j c, f c ≤ M.after f c (π j c)) (L : ℕ) (b : Belief Ω) :
    M.polSum ρ (M.moveGap G₁ G₂ π ρ) (fun _ => 0) L b ≤
      M.firstChange π ρ (fun k _ => a k * (hi-lo)) L b := by
  have hpos (j : ℕ) : 0 ≤ a j := hz ▸ ha (Nat.zero_le j)
  have h0 (c : Belief Ω) : G₂ 0 c = G₁ 0 c := by
    apply sub_eq_zero.mp
    rw [hmove, hz, zero_mul]
  have hmul (j : ℕ) (c : Belief Ω) :
      M.moved G₁ G₂ j c (π j c) = a j * M.after f c (π j c) := by
    unfold moved after
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by simp only [hmove]; ring
  have hd (j : ℕ) (c : Belief Ω) :
      M.moveDrift G₁ G₂ π j c ≤ a (j+1) * hi - a j * hi + 0 := by
    rw [moveDrift, hmove, hmul]
    have h₁ := mul_le_mul_of_nonneg_left (hsub j c) (hpos j)
    have h₂ := mul_le_mul_of_nonneg_left (hf c).2 (sub_nonneg.mpr (ha (Nat.le_succ j)))
    linarith
  refine (M.moved_le_first_envelope G₁ G₂ π ρ h0 (fun j => a j * hi) (fun _ => 0)
      (by rw [hz, zero_mul]) hd L b).trans (M.firstChange_mono π ρ (fun k c _ => ?_) L b)
  rw [hmul, sum_const_zero, add_zero, mul_sub]
  exact sub_le_sub le_rfl (mul_le_mul_of_nonneg_left ((hf c).1.trans (hsub k c)) (hpos k))

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_loss_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.moveGap_split
#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_le_first_change
#print axioms SelfBootstrapRegret.EpisodicBayesModel.forgone_le_first_osc
#print axioms SelfBootstrapRegret.EpisodicBayesModel.pay_gap_le_first_range
#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_eq_drift_gap
#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_le_first_envelope
#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_le_one_osc
