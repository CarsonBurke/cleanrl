import RankGeometry
import SureRows
import SurpriseBill

/-!
# Finite regret budgets for an approximately linear body

Each episode reveals a sequence of blocks K together with replies y. For
every world in which that transcript has positive probability, y is within
η of K θ. The record may depend on the replies. For a stopping-time argument,
the current K must be known before its own reply. The geometric result
needs no such extra assumption.

A block is wide if two possible replies before reading it are more than
w apart. Only an episode containing a wide block may cost the full B. At
most m−1 such episodes can occur. What close replies cost in *pay*, ε,
is a separate premise on the continuation, including the learner's writes.

The volume certificate is a proof about the value of the Bayes learner.
It prescribes no change to the learner.
-/

namespace SelfBootstrapRegret.EpisodicBayesModel.RobustRows
noncomputable section

open Matrix Finset RobustVolume

variable {D J : Type} [Fintype D] [Fintype J]
    {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    {M : EpisodicBayesModel Ω X O} {C : Scale D}

structure Row (J D : Type) where
  K : Matrix J D ℝ
  y : J → ℝ

structure Record (M : EpisodicBayesModel Ω X O) (C : Scale D) (J : Type) [Fintype J] where
  θ : Ω → D → ℝ
  radius : ∀ ω, sqLen (θ ω) ≤ C.R^2
  rows : X → O → List (Row J D)
  unit : ∀ x o r, r ∈ rows x o → (r.Kᵀ * r.K).trace ≤ 1
  compatible : ∀ ω x o, 0 < M.lik ω x o → ∀ r, r ∈ rows x o →
    Close C.η (r.K *ᵥ θ ω) r.y

namespace Record
variable (T : Record M C J)

/-- This predicate uses K and the support at the start of the episode.
    It is predictable whenever K is known before its own reply. -/
def Narrow (b : Belief Ω) (K : Matrix J D ℝ) : Prop :=
  ∀ ω ν, 0 < b.p ω → 0 < b.p ν → ∀ u v : J → ℝ,
    Close C.η u (K *ᵥ T.θ ω) → Close C.η v (K *ᵥ T.θ ν) → Close C.width u v

def WideEpisode (b : Belief Ω) (x : X) (o : O) : Prop :=
  ∃ r ∈ T.rows x o, ¬ T.Narrow b r.K

open Classical in
def mark (b : Belief Ω) (x : X) (o : O) : ℝ :=
  if T.WideEpisode b x o then 1 else 0

variable [DecidableEq D]

/-- The possible certificate heights at this support. A mathematical
    potential lets us apply the general regret theorem on beliefs alone. -/
def heights (b : Belief Ω) : Set ℕ :=
  {n | ∃ A, C.Valid T.θ (fun ω => 0 < b.p ω) A n}

def height (b : Belief Ω) : ℕ := sSup (T.heights b)

theorem heights_bdd (b : Belief Ω) : BddAbove (T.heights b) :=
  ⟨C.m, fun _ ⟨_, h⟩ => h.small.le⟩

theorem witness (b : Belief Ω) :
    ∃ A, C.Valid T.θ (fun ω => 0 < b.p ω) A (T.height b) :=
  Nat.sSup_mem (s := T.heights b)
    ⟨0, _, C.start _ _ T.radius⟩ (T.heights_bdd b)

theorem height_lt (b : Belief Ω) : T.height b < C.m := by
  obtain ⟨_, h⟩ := T.witness b
  exact h.small

theorem height_mono (b' b : Belief Ω) (hs : SureRows.Refines b' b) :
    T.height b ≤ T.height b' := by
  obtain ⟨A, h⟩ := T.witness b
  exact le_csSup (T.heights_bdd b') ⟨A, h.restrict hs⟩

variable [Nonempty D] [DecidableEq J]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

/-- Whichever transcript is observed, one wide block anywhere on it
    increases the height by at least one. -/
theorem height_step (b : Belief Ω) (x : X) (o : O) (ho : 0 < M.obsProb b x o)
    (hwide : T.WideEpisode b x o) :
    T.height b + 1 ≤ T.height (M.post b x o) := by
  obtain ⟨r, hr, hw⟩ := hwide
  obtain ⟨A, h⟩ := T.witness b
  have hv : C.v < (r.K * A⁻¹ * r.Kᵀ).trace := by
    by_contra! hle
    apply hw
    intro ω ν hω hν u v hu hv
    exact C.response_bound hu (h.narrow r.K hle ω ν hω hν) hv
  apply le_csSup (T.heights_bdd (M.post b x o))
  refine ⟨_, h.extend (SureRows.posterior_refines M b x o)
    r.K r.y (T.unit x o r hr) hv ?_⟩
  intro ω hω
  exact T.compatible ω x o (SureRows.posterior_support b x o ho ω hω).2 r hr

/-- An expected comparison at the current belief. B pays for one suffix,
    starting at the first wide response. The residual ε can be a bound
    on the *mean* of the preceding terms. -/
def Transfer (B ε : ℝ) : Prop :=
  ∀ b ν x, 0 < b.p ν → M.pay ν x - M.meanPay b x ≤
    ε + ∑ o, M.obsProb b x o * (B * T.mark b x o)

def budget (B : ℝ) (b : Belief Ω) : ℝ := B * ((C.m : ℝ) - 1 - T.height b)

variable {B ε : ℝ}

omit [Nonempty D] [DecidableEq J]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O] in
theorem budget_nonneg (hB : 0 ≤ B) (b : Belief Ω) : 0 ≤ T.budget B b := by
  apply mul_nonneg hB
  have hn : (T.height b : ℝ) + 1 ≤ C.m := by exact_mod_cast T.height_lt b
  linarith

theorem budget_step (hB : 0 ≤ B) (b : Belief Ω) (x : X) (o : O)
    (ho : 0 < M.obsProb b x o) :
    B * T.mark b x o ≤ T.budget B b - T.budget B (M.post b x o) := by
  unfold budget
  rw [← mul_sub]
  apply mul_le_mul_of_nonneg_left _ hB
  unfold mark
  split
  · next hw =>
    have hh : (T.height b : ℝ) + 1 ≤ T.height (M.post b x o) := by
      exact_mod_cast T.height_step b x o ho hw
    linarith
  · have hh : (T.height b : ℝ) ≤ T.height (M.post b x o) := by
      exact_mod_cast T.height_mono _ _ (SureRows.posterior_refines M b x o)
    linarith

theorem billed (hB : 0 ≤ B) (ht : T.Transfer B ε) : M.Billed ε (T.budget B) := by
  intro b ν x hν
  refine (ht b ν x hν).trans (add_le_add_right ?_ _)
  calc
    _ ≤ ∑ o, M.obsProb b x o * (T.budget B b - T.budget B (M.post b x o)) := by
      refine sum_le_sum fun o _ => ?_
      rcases (M.obsProb_nonneg b x o).eq_or_lt with hz | hp
      · simp [← hz]
      exact mul_le_mul_of_nonneg_left (T.budget_step hB b x o hp) hp.le
    _ = _ := by
      simp only [mul_sub, sum_sub_distrib, ← sum_mul, M.obsProb_sum_one, one_mul, after]

/-- The number of large surprises is bounded by dimension and resolution.
    No new read or exploration decision is part of the learner. -/
theorem robust_rank (hB : 0 ≤ B) (ht : T.Transfer B ε) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ B * ((C.m : ℝ) - 1) + L * ε := by
  refine (M.regret_le_bill (T.budget_nonneg hB) (T.billed hB ht) L b).trans ?_
  exact add_le_add_left (mul_le_mul_of_nonneg_left (sub_le_self _ (by positivity)) hB) _

omit [DecidableEq D] [Nonempty D] [DecidableEq J] in
/-- For a signed prefix, centering is under the original law at the start
    of the episode. No conditioning on the event of no mark is allowed. -/
theorem transfer_of_prefix
    (total : X → O → ℝ)
    (hpay : ∀ b x, ∑ o, M.obsProb b x o * total x o = M.meanPay b x)
    (hpre : ∀ b ν x, 0 < b.p ν → ∃ prefixCost : O → ℝ,
      (∑ o, M.obsProb b x o * prefixCost o) ≤ ε ∧
      ∀ o, 0 < M.obsProb b x o →
        M.pay ν x - total x o ≤ prefixCost o + B * T.mark b x o) :
    T.Transfer B ε := by
  intro b ν x hν
  obtain ⟨g, hg, hp⟩ := hpre b ν x hν
  have hstep (o : O) : M.obsProb b x o * (M.pay ν x - total x o) ≤
      M.obsProb b x o * (g o + B * T.mark b x o) := by
    rcases (M.obsProb_nonneg b x o).eq_or_lt with hz | h
    · simp [← hz]
    exact mul_le_mul_of_nonneg_left (hp o h) h.le
  have hh := sum_le_sum (s := univ) (fun o _ => hstep o)
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, M.obsProb_sum_one, one_mul, hpay,
    mul_add, sum_add_distrib] at hh
  exact hh.trans (add_le_add_left hg _)

omit [DecidableEq D] [Nonempty D] [DecidableEq J] in
/-- The pathwise special case. The continuity premise compares a possible
    world's replies to the *actual* replies at the keys on the actual walk. -/
theorem transfer_of_close (hε : 0 ≤ ε)
    (total : X → O → ℝ)
    (hpay : ∀ b x, ∑ o, M.obsProb b x o * total x o = M.meanPay b x)
    (hB : ∀ ν ω x o, 0 < M.lik ω x o → M.pay ν x - total x o ≤ B)
    (hclose : ∀ ν ω x o, 0 < M.lik ω x o →
      (∀ r ∈ T.rows x o, ∀ u : J → ℝ, Close C.η u (r.K *ᵥ T.θ ν) →
        Close C.width u r.y) → M.pay ν x - total x o ≤ ε) :
    T.Transfer B ε := by
  refine T.transfer_of_prefix total hpay ?_
  intro b ν x hν
  refine ⟨fun _ => ε, by rw [← sum_mul, M.obsProb_sum_one, one_mul], ?_⟩
  intro o ho
  obtain ⟨ω, hω⟩ := SureRows.live (M.post b x o)
  obtain ⟨hw, hl⟩ := SureRows.posterior_support b x o ho ω hω
  unfold mark
  split
  · rw [mul_one]
    exact (hB ν ω x o hl).trans (le_add_of_nonneg_left hε)
  · next hn =>
    rw [mul_zero, add_zero]
    apply hclose ν ω x o hl
    intro r hr u hu
    have hg : T.Narrow b r.K := by
      by_contra h
      exact hn ⟨r, hr, h⟩
    exact hg ν ω hν hw u r.y hu (T.compatible ω x o hl r hr).symm

#print axioms height_step
#print axioms robust_rank
#print axioms transfer_of_prefix
#print axioms transfer_of_close

end Record
end
end SelfBootstrapRegret.EpisodicBayesModel.RobustRows
