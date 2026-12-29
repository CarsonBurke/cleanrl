import KeptClaims
import LegendreRegretDual

/-!
# Generalizing Claims From Lived Rows: What Shared Structure Forces an Unlived Rise

`KeptClaims` (`loss_eq_short_add_slack`, `kept_of_lived`) shows that the open error of a learner
acting greedily on its own anchored claims is one-sided: overclaiming always shows up on `Lived π`,
while underclaiming never does. This file characterizes when universal structural laws of true `W`
and `G` force a rise lived at one length, scale, belief, or noise level to raise a critic's claim
at an unlived one — and proves the exact sharp obstruction for each law.

## Main Results

1. **One-Sided Forcing Principle (`exists_lived_overclaim_of_lt_claim`,
   `false_transfer_surfaces_on_lived`):**
   For any anchored claim `Ghat` and greedy policy `π`, any lower bound `c ≤ Ghat L b` forces a
   static dichotomy: either `c ≤ G_pol π L b` (the executed learner actually earns the generalized
   gain), or a strict overclaim `T_boot Ghat s.1 s.2 < Ghat (s.1 + 1) s.2` surfaces on `Lived π L b`
   (with summed lived slack `≥ c - G_pol π L b`). In particular, **false positive transfer**
   (`G L b < c ≤ Ghat L b`) can never hide: it always surfaces on `Lived π L b`.

   *Dynamical caveat:* Surfacing lived slack `T_boot Ghat < Ghat` on a stuck policy `π` is a static
   inconsistency of holding *kept + structural constraint + short rise + stuck* simultaneously; it
   does **not** by itself guarantee that updating `Ghat` wakes `π` up, because unconstrained TD
   regression on `Lived π` can resolve the conflict by pulling `Ghat L b` *down* toward `0` rather
   than lifting the unvisited exploratory continuation.

2. **Length-Index Generalization (Short-to-Long Convexity & Its Barrier):**
   - `convex_length_forces_rise`: Any discrete-convex critic `Ghat` in horizon `L` extrapolates
     every lived short rise `Ghat k₂ b > Ghat k₁ b` (`k₁ < k₂`) linearly to all unlived `L ≥ k₂`:
     `Ghat k₂ b + ((L - k₂) / (k₂ - k₁)) * (Ghat k₂ b - Ghat k₁ b) ≤ Ghat L b`.
   - `length_extrapolation_forces_execution_or_slack`: Combined with `KeptClaims`, holding
     length-convexity, a short rise at `b`, and keptness on `Lived π L b` simultaneously rules out
     staying stuck at long `L` (either `π` earns the extrapolated gain or lived slack surfaces).
   - **Sharp Obstruction (`length_convexity_silent_under_barrier`):** On `barrierModel` at
     `fairPrior`, `Ghat ≡ 0` is anchored, monotone, discrete-convex in `L`, and equals true
     `G k fairPrior` at every `k ≤ 3`, yet stays `0` at every `L ≥ 4` (losing `(L - 3) / 2`).
     Length convexity propagates an *activated* short rise and cannot cross an unactivated barrier.

3. **Affine Contrast-Scale & Level Symmetry (`scaledLevelled c h`):**
   - For `pay' ω x = c * pay ω x + h ω` (`0 < c`, same `lik`): exact `W' L b = c * W L b + L * E_b[h]`,
     exact degree-1 homogeneity `G' L b = c * G L b` (`scaledLevelled_G`), and exact dual
     perspective scaling `phiCont' b (c * y) = ofReal c * phiCont b y` (`scaledLevelled_phiCont`).
   - `scale_symmetry_forces_execution_or_slack`: Enforcing `Ghat₂ L b = c * Ghat₁ L b` (`0 < c`)
     transfers any certified lived rise on `M₁` into execution or lived slack in `M₂`, and false
     transfer (`M₂.G L b < c * Ghat₁ L b`, e.g. into an uninformative target) surfaces strictly on
     `M₂.Lived π₂ L b`.
   - **Sharp Obstruction (`scale_preserves_activation_horizon`):** `G' L b = 0 ↔ G L b = 0` —
     rescaling pay transfers rises across pay magnitudes at the same horizon without ever
     shortening an activation barrier.

4. **Belief-Space Geometry (`W_convex_in_belief`, `bayesRegret_concave_in_belief`,
   `G_convex_on_greedy_cell`, Extrapolation vs Interpolation, and Blackwell Monotonicity):**
   - `W_convex_in_belief`: For EVERY `EpisodicBayesModel` and `L : ℕ`, `W L ·` is globally convex
     on `Belief Ω`, `bayesRegret L ·` is globally concave (`bayesRegret_concave_in_belief`), and
     `G L ·` is convex on every shared-greedy-action cell (`G_convex_on_greedy_cell`).
   - **Extrapolation forces a rise (`belief_extrapolation_forces_execution_or_slack`):** If `b₁` is
     a strict mixture `(1 - λ) b₀ + λ b₂` (`0 < λ < 1`) where `Ghat L` is convex across
     `(b₀, b₁, b₂)`, then at the unlived ray point `b₂`,
     `Ghat L b₀ + (1 / λ) * (Ghat L b₁ - Ghat L b₀) ≤ Ghat L b₂` (strictly exceeding `Ghat L b₀`
     whenever `Ghat L b₁ > Ghat L b₀`, forcing execution or lived slack on `Lived π L b₂`).
   - **Sharp Obstruction — Interpolation fails even under joint `(L, b)` convexity
     (`belief_convexity_silent_on_interpolation`):** On `barrierModel`, the full anchored critic
     `Ghat L b = (L - 1) * max 0 (3 * b.p true - 3 / 2)` is monotone and discrete-convex in `L`
     for every `b`, globally convex in `b` for every `L`, and matches true `barrierModel.G L`
     EXACTLY at BOTH `pointBelief false` (`p = 0`, `0`) and `b₃₄` (`p = 3/4`, `(3/4)(L - 1)`) for
     **every** `L : ℕ`, yet stays `0` at the interior mixture `fairPrior` (`p = 1/2`) for every
     `L : ℕ` where true `G L fairPrior = (L - 3) / 2` (`L ≥ 4`).
   - **Blackwell Monotonicity (`W_le_of_garbling`, `G_le_of_garbling`):** Derived directly from
     `W_convex_in_belief` — if `M₁`'s observations are any Markov garbling of `M₂`'s (same `pay`),
     then `M₁.W L b ≤ M₂.W L b` and `M₁.G L b ≤ M₂.G L b` at every `L` and `b`.

## Unifying Limitation (Cold-Start Zero Symmetry)

All four structural laws above are **zero-preserving (homogeneous) positive propagators**: the
identically zero critic `Ghat ≡ 0` satisfies all four simultaneously — anchored (`Ghat 0 = Ghat 1 = 0`),
monotone and discrete-convex in `L`, degree-1 scale-homogeneous (`0 = c * 0`), globally convex in
`b`, Blackwell-monotone across channels, and zero-slack on every stuck policy's `Lived π`.
Therefore, **no combination of these symmetries alone can ever seed the first nonzero rise out of
a cold-start zero record**; they can only propagate and amplify an already-activated positive rise
from an easier regime into an unlived harder one. Breaking a pure cold-start barrier requires
either visiting/backing up an informative continuation or an inhomogeneous lower bound.
-/

open scoped BigOperators ENNReal
open Finset

set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-! ## Section 1: One-Sided Forcing & Self-Correction of False Transfer -/

/-- Exact shortfall below any lower bound `c ≤ Ghat L b` is covered by lived slack. -/
theorem claim_shortfall_le_lived_slack (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (L : ℕ) (b : Belief Ω)
    {c : ℝ} (hc : c ≤ Ghat L b) :
    c - M.G_pol π L b ≤
      M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (fun _ => 0) L b := by
  have h := M.hatG_sub_G_pol_eq Ghat π hπ L b
  rw [show Ghat 0 = fun _ => 0 from funext h0] at h
  linarith

/-- Contrapositive of `KeptClaims.kept_of_lived`: failing to achieve a claim forces a strict
    overclaim at some situation the learner itself can meet. -/
theorem exists_lived_overclaim_of_lt_claim (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (L : ℕ) (b : Belief Ω)
    (hlt : M.G_pol π L b < Ghat L b) :
    ∃ s ∈ M.Lived π L b, M.T_boot Ghat s.1 s.2 < Ghat (s.1 + 1) s.2 := by
  by_contra h
  push Not at h
  have hkept := M.kept_of_lived Ghat π hπ h0 L b h
  linarith

/-- **One-Sided Forcing Dichotomy:** any generalized claim `c ≤ Ghat L b` forces either real
    executed gain `c ≤ G_pol π L b` or a strict overclaim on `Lived π L b`. -/
theorem claim_forces_execution_or_lived_slack (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (L : ℕ) (b : Belief Ω)
    {c : ℝ} (hc : c ≤ Ghat L b) :
    c ≤ M.G_pol π L b ∨
      ∃ s ∈ M.Lived π L b, M.T_boot Ghat s.1 s.2 < Ghat (s.1 + 1) s.2 := by
  by_cases hge : c ≤ M.G_pol π L b
  · exact Or.inl hge
  · push Not at hge
    exact Or.inr (M.exists_lived_overclaim_of_lt_claim Ghat π hπ h0 L b (lt_of_lt_of_le hge hc))

/-- **False Positive Transfer Cannot Hide:** if a generalized claim exceeds true `G L b`, then
    every greedy policy MUST suffer summed lived slack `≥ Ghat L b - G L b > 0` and hit a strict
    overclaim on its own lived path. -/
theorem false_transfer_surfaces_on_lived (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (L : ℕ) (b : Belief Ω)
    (hover : M.G L b < Ghat L b) :
    (Ghat L b - M.G L b ≤
      M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (fun _ => 0) L b) ∧
    (∃ s ∈ M.Lived π L b, M.T_boot Ghat s.1 s.2 < Ghat (s.1 + 1) s.2) := by
  have hle := M.G_pol_le_G π L b
  have hslack := M.claim_shortfall_le_lived_slack Ghat π hπ h0 L b le_rfl
  exact ⟨by linarith, M.exists_lived_overclaim_of_lt_claim Ghat π hπ h0 L b (lt_of_le_of_lt hle hover)⟩

/-! ## Section 2: Length-Index Generalization (Short-to-Long Convexity & Barrier) -/

/-- Discrete convexity of a sequence `f : ℕ → ℝ` (non-decreasing forward differences). -/
def DiscreteConvex (f : ℕ → ℝ) : Prop :=
  ∀ k : ℕ, f (k + 1) - f k ≤ f (k + 2) - f (k + 1)

private lemma discreteConvex_inc_mono {f : ℕ → ℝ} (hconv : DiscreteConvex f) :
    ∀ {a b : ℕ}, a ≤ b → f (a + 1) - f a ≤ f (b + 1) - f b := by
  intro a b hab
  induction b, hab using Nat.le_induction with
  | base => exact le_rfl
  | succ k _ ih => exact ih.trans (hconv k)

private lemma sum_forward_diffs (f : ℕ → ℝ) (a n : ℕ) :
    ∑ i ∈ range n, (f (a + i + 1) - f (a + i)) = f (a + n) - f a := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [sum_range_succ, ih, show a + (n + 1) = a + n + 1 by omega]
      ring

/-- **Theorem 2A (Discrete-Convex Secant Extrapolation in Length `L`):**
    Any discrete-convex sequence `f` extrapolates every secant rise on `k₁ < k₂` linearly to
    every unlived longer horizon `L ≥ k₂`:
      `f k₂ + ((L - k₂) / (k₂ - k₁)) * (f k₂ - f k₁) ≤ f L`. -/
theorem convex_length_forces_rise {f : ℕ → ℝ} (hconv : DiscreteConvex f)
    {k₁ k₂ L : ℕ} (hk : k₁ < k₂) (hL : k₂ ≤ L) :
    f k₂ + (((L : ℝ) - (k₂ : ℝ)) / ((k₂ : ℝ) - (k₁ : ℝ))) * (f k₂ - f k₁) ≤ f L := by
  set d₁ : ℕ := k₂ - k₁
  set d₂ : ℕ := L - k₂
  have hd₁_pos : 0 < d₁ := by omega
  have hd₁_real : (0 : ℝ) < (d₁ : ℝ) := Nat.cast_pos.mpr hd₁_pos
  have hk₂_eq : k₁ + d₁ = k₂ := by omega
  have hL_eq : k₂ + d₂ = L := by omega
  -- Every increment in `[k₁, k₂)` is `≤ f k₂ - f (k₂ - 1)`, and every increment in `[k₂, L)` is `≥ f k₂ - f (k₂ - 1)`.
  set s : ℝ := f k₂ - f (k₂ - 1)
  have h_below : f k₂ - f k₁ ≤ (d₁ : ℝ) * s := by
    have hsum := sum_forward_diffs f k₁ d₁
    rw [hk₂_eq] at hsum
    rw [← hsum]
    calc
      ∑ i ∈ range d₁, (f (k₁ + i + 1) - f (k₁ + i))
          ≤ ∑ _i ∈ range d₁, s := by
            refine sum_le_sum fun i hi => ?_
            have hi' : i < d₁ := mem_range.mp hi
            have hle : k₁ + i ≤ k₂ - 1 := by omega
            have hinc := discreteConvex_inc_mono hconv hle
            have hsub : k₂ - 1 + 1 = k₂ := by omega
            rwa [hsub] at hinc
      _ = (d₁ : ℝ) * s := by simp
  have h_above : (d₂ : ℝ) * s ≤ f L - f k₂ := by
    have hsum := sum_forward_diffs f k₂ d₂
    rw [hL_eq] at hsum
    rw [← hsum]
    calc
      (d₂ : ℝ) * s = ∑ _i ∈ range d₂, s := by simp
      _ ≤ ∑ i ∈ range d₂, (f (k₂ + i + 1) - f (k₂ + i)) := by
            refine sum_le_sum fun i _ => ?_
            have hle : k₂ - 1 ≤ k₂ + i := by omega
            have hinc := discreteConvex_inc_mono hconv hle
            have hsub : k₂ - 1 + 1 = k₂ := by omega
            rwa [hsub] at hinc
  have hcast1 : (d₁ : ℝ) = (k₂ : ℝ) - (k₁ : ℝ) := by
    have h1 : (k₁ : ℝ) + (d₁ : ℝ) = (k₂ : ℝ) := by exact_mod_cast hk₂_eq
    linarith
  have hcast2 : (d₂ : ℝ) = (L : ℝ) - (k₂ : ℝ) := by
    have h2 : (k₂ : ℝ) + (d₂ : ℝ) = (L : ℝ) := by exact_mod_cast hL_eq
    linarith
  have hdiv : (f k₂ - f k₁) / (d₁ : ℝ) ≤ s := (div_le_iff₀ hd₁_real).mpr (by linarith)
  have hmul : (d₂ : ℝ) * ((f k₂ - f k₁) / (d₁ : ℝ)) ≤ (d₂ : ℝ) * s :=
    mul_le_mul_of_nonneg_left hdiv (Nat.cast_nonneg d₂)
  rw [← hcast1, ← hcast2]
  have hrearr : (d₂ : ℝ) / (d₁ : ℝ) * (f k₂ - f k₁) = (d₂ : ℝ) * ((f k₂ - f k₁) / (d₁ : ℝ)) := by
    ring
  linarith

/-- True `M.G · b` is always discrete-convex in horizon `L`. -/
theorem G_discreteConvex (b : Belief Ω) : DiscreteConvex (fun L => M.G L b) := by
  intro k
  have h := M.learningValue_convex_in_horizon k b
  linarith

/-- **Theorem 2B (Short-to-Long Forcing via `KeptClaims`):**
    If an anchored critic `Ghat` is discrete-convex in `L` at belief `b` and records a short rise
    on `k₁ < k₂`, then at ANY unlived longer horizon `L ≥ k₂`, every greedy policy `π` either
    actually earns at least the linearly extrapolated rise or surfaces strict lived slack on `Lived π`. -/
theorem length_extrapolation_forces_execution_or_slack (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (b : Belief Ω)
    (hconv : DiscreteConvex (fun k => Ghat k b)) {k₁ k₂ L : ℕ} (hk : k₁ < k₂) (hL : k₂ ≤ L) :
    let extrap := Ghat k₂ b + (((L : ℝ) - (k₂ : ℝ)) / ((k₂ : ℝ) - (k₁ : ℝ))) * (Ghat k₂ b - Ghat k₁ b)
    (extrap - M.G_pol π L b ≤
      M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (fun _ => 0) L b) ∧
    (extrap ≤ M.G_pol π L b ∨
      ∃ s ∈ M.Lived π L b, M.T_boot Ghat s.1 s.2 < Ghat (s.1 + 1) s.2) := by
  have hc := convex_length_forces_rise hconv hk hL
  exact ⟨M.claim_shortfall_le_lived_slack Ghat π hπ h0 L b hc,
    M.claim_forces_execution_or_lived_slack Ghat π hπ h0 L b hc⟩

/-- **Sharp Obstruction 2C (Length Convexity Alone Cannot Break an Unactivated Barrier):**
    On `barrierModel` at `fairPrior`, `Ghat ≡ 0` is anchored (`Ghat 0 = Ghat 1 = 0`), monotone,
    discrete-convex in `L`, and matches true `G k fairPrior` identically for all `k ≤ 3`, yet
    forces `0` at every `L ≥ 4` where true `G L fairPrior = (L - 3) / 2 > 0`. -/
theorem length_convexity_silent_under_barrier :
    let Ghat : ℕ → Belief Bool → ℝ := fun _ _ => 0
    (∀ b, Ghat 0 b = 0 ∧ Ghat 1 b = 0) ∧
    (∀ b k₁ k₂, k₁ ≤ k₂ → Ghat k₁ b ≤ Ghat k₂ b) ∧
    (∀ b, DiscreteConvex (fun k => Ghat k b)) ∧
    (∀ k ≤ 3, Ghat k fairPrior = barrierModel.G k fairPrior) ∧
    (∀ L ≥ 4, Ghat L fairPrior = 0 ∧ barrierModel.G L fairPrior = ((L : ℝ) - 3) / 2) := by
  refine ⟨fun _ => ⟨rfl, rfl⟩, fun _ _ _ _ => le_rfl, fun _ _ => by norm_num, ?_, ?_⟩
  · intro k hk
    exact (activation_horizon_barrier.1 k hk).symm
  · intro L hL
    exact ⟨rfl, (activation_horizon_barrier.2.1 L hL).1⟩

/-! ## Section 3: Affine Contrast-Scale & Level Symmetry (`scaledLevelled`) -/

/-- Rescale pay by `c > 0` and shift by any unknown act-independent world level `h : Ω → ℝ`,
    keeping the observation kernel `lik` fixed. -/
def scaledLevelled (c : ℝ) (h : Ω → ℝ) : EpisodicBayesModel Ω X O where
  pay ω x := c * M.pay ω x + h ω
  lik := M.lik
  lik_nonneg := M.lik_nonneg
  lik_sum := M.lik_sum

lemma scaledLevelled_obsProb (c : ℝ) (h : Ω → ℝ) (b : Belief Ω) (x : X) (o : O) :
    (M.scaledLevelled c h).obsProb b x o = M.obsProb b x o := rfl

lemma scaledLevelled_post (c : ℝ) (h : Ω → ℝ) (b : Belief Ω) (x : X) (o : O) :
    (M.scaledLevelled c h).post b x o = M.post b x o := rfl

lemma scaledLevelled_meanPay (c : ℝ) (h : Ω → ℝ) (b : Belief Ω) (x : X) :
    (M.scaledLevelled c h).meanPay b x = c * M.meanPay b x + ∑ ω, b.p ω * h ω := by
  unfold meanPay scaledLevelled
  simp_rw [mul_add, sum_add_distrib, mul_sum]
  congr 1
  exact sum_congr rfl fun ω _ => by ring

lemma scaledLevelled_greedyPay {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) (b : Belief Ω) :
    (M.scaledLevelled c h).greedyPay b = c * M.greedyPay b + ∑ ω, b.p ω * h ω := by
  unfold greedyPay
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    rw [M.scaledLevelled_meanPay]
    have hle := le_sup' (f := fun x' => M.meanPay b x') (mem_univ x)
    nlinarith
  · obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty (fun x' => M.meanPay b x')
    have hle := le_sup' (f := fun x' => (M.scaledLevelled c h).meanPay b x') (mem_univ x)
    rw [M.scaledLevelled_meanPay] at hle
    change c * (univ.sup' univ_nonempty fun x' => M.meanPay b x') + ∑ ω, b.p ω * h ω ≤ _
    rw [hx]
    linarith

private lemma world_expectation_martingale (h : Ω → ℝ) (b : Belief Ω) (x : X) :
    ∑ o, M.obsProb b x o * ∑ ω, (M.post b x o).p ω * h ω = ∑ ω, b.p ω * h ω := by
  have hterm : ∀ o, M.obsProb b x o * ∑ ω, (M.post b x o).p ω * h ω =
      ∑ ω, b.p ω * M.lik ω x o * h ω := by
    intro o
    by_cases ho : M.obsProb b x o = 0
    · rw [ho, zero_mul]
      symm
      refine sum_eq_zero fun ω _ => ?_
      have h0 : b.p ω * M.lik ω x o = 0 := by
        have hsum_nonneg : ∀ ω' ∈ univ, 0 ≤ b.p ω' * M.lik ω' x o :=
          fun ω' _ => mul_nonneg (b.nonneg ω') (M.lik_nonneg ω' x o)
        exact (sum_eq_zero_iff_of_nonneg hsum_nonneg).mp ho ω (mem_univ ω)
      rw [h0, zero_mul]
    · rw [mul_sum]
      refine sum_congr rfl fun ω _ => ?_
      simp only [post, ho, ↓reduceDIte]
      field_simp [ho]
  simp_rw [hterm]
  rw [sum_comm]
  refine sum_congr rfl fun ω _ => ?_
  calc
    ∑ o, b.p ω * M.lik ω x o * h ω = (b.p ω * h ω) * ∑ o, M.lik ω x o := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
    _ = b.p ω * h ω := by rw [M.lik_sum ω x, mul_one]

/-- Exact affine equivariance of optimal value `W` under `pay ↦ c * pay + h(ω)` (`0 < c`). -/
theorem scaledLevelled_W {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) :
    ∀ (L : ℕ) (b : Belief Ω),
      (M.scaledLevelled c h).W L b = c * M.W L b + (L : ℝ) * ∑ ω, b.p ω * h ω
  | 0, b => by simp [W_zero]
  | L + 1, b => by
      have hstep : ∀ x : X,
          (M.scaledLevelled c h).meanPay b x +
            ∑ o, (M.scaledLevelled c h).obsProb b x o *
              (M.scaledLevelled c h).W L ((M.scaledLevelled c h).post b x o) =
          c * (M.meanPay b x + ∑ o, M.obsProb b x o * M.W L (M.post b x o)) +
            ((L + 1 : ℕ) : ℝ) * ∑ ω, b.p ω * h ω := fun x => by
        rw [M.scaledLevelled_meanPay]
        simp_rw [scaledLevelled_obsProb, scaledLevelled_post, scaledLevelled_W hc h L,
          mul_add, sum_add_distrib]
        have h1 : ∑ o, M.obsProb b x o * (c * M.W L (M.post b x o)) =
            c * ∑ o, M.obsProb b x o * M.W L (M.post b x o) := by
          rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
        have h2 : ∑ o, M.obsProb b x o * ((L : ℝ) * ∑ ω, (M.post b x o).p ω * h ω) =
            (L : ℝ) * ∑ ω, b.p ω * h ω := by
          rw [← M.world_expectation_martingale h b x, mul_sum]
          exact sum_congr rfl fun o _ => by ring
        rw [h1, h2]
        push_cast; ring
      apply le_antisymm
      · obtain ⟨x, hx⟩ := (M.scaledLevelled c h).exists_optAct L b
        rw [← hx, hstep x]
        have hle := M.W_succ_ge L b x
        nlinarith
      · obtain ⟨x, hx⟩ := M.exists_optAct L b
        have hge := (M.scaledLevelled c h).W_succ_ge L b x
        rw [hstep x, hx] at hge
        exact hge

/-- **Theorem 3A (Exact Contrast-Scale Homogeneity & Level Invariance of `G`):**
    Under `pay ↦ c * pay + h(ω)` (`0 < c`), `G' L b = c * G L b`. -/
theorem scaledLevelled_G {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) (L : ℕ) (b : Belief Ω) :
    (M.scaledLevelled c h).G L b = c * M.G L b := by
  unfold G
  rw [M.scaledLevelled_W hc h L b, M.scaledLevelled_greedyPay hc h b]
  ring

private lemma scaledLevelled_rate {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) :
    ∀ (course : Course X O) (b : Belief Ω),
      (M.scaledLevelled c h).rate course b = c * M.rate course b + ∑ ω, b.p ω * h ω
  | .stop, b => M.scaledLevelled_greedyPay hc h b
  | .go x next, b => by
      simp only [rate, scaledLevelled_obsProb, scaledLevelled_post]
      simp_rw [scaledLevelled_rate hc h (next _), mul_add, sum_add_distrib]
      have h1 : ∑ o, M.obsProb b x o * (c * M.rate (next o) (M.post b x o)) =
          c * ∑ o, M.obsProb b x o * M.rate (next o) (M.post b x o) := by
        rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
      rw [h1, M.world_expectation_martingale h b x]

private lemma scaledLevelled_cost {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) :
    ∀ (course : Course X O) (b : Belief Ω),
      (M.scaledLevelled c h).cost course b = c * M.cost course b
  | .stop, _ => by unfold cost; ring
  | .go x next, b => by
      simp only [cost, scaledLevelled_obsProb, scaledLevelled_post, M.scaledLevelled_meanPay]
      have hcost : ∀ o, (M.scaledLevelled c h).cost (next o) (M.post b x o) =
          c * M.cost (next o) (M.post b x o) := fun o => scaledLevelled_cost hc h (next o) _
      have hrate : ∀ o, (M.scaledLevelled c h).rate (next o) (M.post b x o) =
          c * M.rate (next o) (M.post b x o) + ∑ ω, (M.post b x o).p ω * h ω :=
        fun o => M.scaledLevelled_rate hc h (next o) _
      simp_rw [hcost, hrate]
      have h1 : ∑ o, M.obsProb b x o *
          (c * M.cost (next o) (M.post b x o) +
            (c * M.rate (next o) (M.post b x o) + ∑ ω, (M.post b x o).p ω * h ω)) =
          c * ∑ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + M.rate (next o) (M.post b x o)) +
            ∑ ω, b.p ω * h ω := by
        rw [← M.world_expectation_martingale h b x, mul_sum, ← sum_add_distrib]
        exact sum_congr rfl fun o _ => by ring
      rw [h1]
      ring

private lemma scaledLevelled_G_cont {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) {t : ℝ} (ht : 0 ≤ t)
    (b : Belief Ω) :
    (M.scaledLevelled c h).G_cont t b = c * M.G_cont t b := by
  have hline : ∀ course : Course X O,
      (M.scaledLevelled c h).courseLine t b course = c * M.courseLine t b course := fun course => by
    unfold courseLine rateGain
    rw [M.scaledLevelled_rate hc h course b, M.scaledLevelled_greedyPay hc h b,
      M.scaledLevelled_cost hc h course b]
    ring
  apply le_antisymm
  · refine csSup_le ⟨0, .stop, (M.scaledLevelled c h).courseLine_stop t b⟩ ?_
    rintro _ ⟨course, rfl⟩
    rw [hline course]
    exact mul_le_mul_of_nonneg_left (M.courseLine_le_G_cont ht b course) hc.le
  · have hdiv : M.G_cont t b ≤ (M.scaledLevelled c h).G_cont t b / c := by
      refine csSup_le ⟨0, .stop, M.courseLine_stop t b⟩ ?_
      rintro _ ⟨course, rfl⟩
      rw [le_div_iff₀ hc]
      have hle := (M.scaledLevelled c h).courseLine_le_G_cont ht b course
      rw [hline course] at hle
      linarith
    have hmul := (le_div_iff₀ hc).mp hdiv
    linarith

/-- Exact perspective scaling of the horizon-free dual `Φ_cont` under `pay ↦ c * pay + h(ω)` (`0 < c`). -/
theorem scaledLevelled_phiCont {c : ℝ} (hc : 0 < c) (h : Ω → ℝ) (b : Belief Ω) (y : ℝ) :
    (M.scaledLevelled c h).phiCont b (c * y) = ENNReal.ofReal c * M.phiCont b y := by
  unfold phiCont
  rw [ENNReal.mul_iSup]
  refine iSup_congr fun t => ?_
  rw [M.scaledLevelled_G_cont hc h t.2 b, ← ENNReal.ofReal_mul hc.le]
  congr 1
  ring

/-- **Theorem 3B (Scale Symmetry Forcing & Self-Correction of False Scale Transfer):**
    Suppose source claims `Ghat₁` are anchored and kept on a source learner `π₁`'s lived path in `M`
    (so `Ghat₁ L b ≤ M.G_pol π₁ L b ≤ M.G L b`), and target claims `Ghat₂` in an unlived model `M₂`
    enforce contrast-scale transfer `Ghat₂ L b = c * Ghat₁ L b` (`0 < c`). Then:
    1. Every greedy policy `π₂` for `Ghat₂` in `M₂` either earns at least `c * Ghat₁ L b` or hits
       strict lived slack on `M₂.Lived π₂ L b` (with `c * Ghat₁ L b ≤ c * M.G_pol π₁ L b`).
    2. If the transfer is false (`M₂.G L b < c * Ghat₁ L b`), it MUST surface on `M₂.Lived π₂ L b`. -/
theorem scale_symmetry_forces_execution_or_slack {O₂ : Type*} [Fintype O₂] [Nonempty O₂] [DecidableEq O₂]
    (M₂ : EpisodicBayesModel Ω X O₂) (Ghat₁ Ghat₂ : ℕ → Belief Ω → ℝ)
    (π₁ π₂ : Policy Ω X)
    (hπ₁ : M.IsGreedyFor Ghat₁ π₁) (h0₁ : ∀ b, Ghat₁ 0 b = 0)
    (hπ₂ : M₂.IsGreedyFor Ghat₂ π₂) (h0₂ : ∀ b, Ghat₂ 0 b = 0)
    {c : ℝ} (hc : 0 < c) {L : ℕ} {b : Belief Ω}
    (hkept₁ : ∀ s ∈ M.Lived π₁ L b, Ghat₁ (s.1 + 1) s.2 ≤ M.T_boot Ghat₁ s.1 s.2)
    (hscale : Ghat₂ L b = c * Ghat₁ L b) :
    (c * Ghat₁ L b ≤ c * M.G_pol π₁ L b) ∧
    (c * Ghat₁ L b ≤ M₂.G_pol π₂ L b ∨
      ∃ s ∈ M₂.Lived π₂ L b, M₂.T_boot Ghat₂ s.1 s.2 < Ghat₂ (s.1 + 1) s.2) ∧
    (M₂.G L b < c * Ghat₁ L b →
      ∃ s ∈ M₂.Lived π₂ L b, M₂.T_boot Ghat₂ s.1 s.2 < Ghat₂ (s.1 + 1) s.2) := by
  have hcert₁ := M.kept_of_lived Ghat₁ π₁ hπ₁ h0₁ L b hkept₁
  refine ⟨mul_le_mul_of_nonneg_left hcert₁ hc.le,
    M₂.claim_forces_execution_or_lived_slack Ghat₂ π₂ hπ₂ h0₂ L b hscale.ge, fun hfalse => ?_⟩
  exact (M₂.false_transfer_surfaces_on_lived Ghat₂ π₂ hπ₂ h0₂ L b (by linarith)).2

/-- **Sharp Obstruction 3C (Pay Scaling Preserves Activation Horizon):**
    Rescaling pay by any `c > 0` leaves the zero-set of `G` completely unchanged, so scaling
    transfers rises across pay magnitudes at the same horizon without ever shortening a barrier. -/
theorem scale_preserves_activation_horizon {c : ℝ} (hc : 0 < c) (h : Ω → ℝ)
    (L : ℕ) (b : Belief Ω) :
    (M.scaledLevelled c h).G L b = 0 ↔ M.G L b = 0 := by
  rw [M.scaledLevelled_G hc h L b]
  simp [hc.ne']

/-! ## Section 4: Belief-Space Geometry, Extrapolation vs Interpolation & Blackwell Monotonicity -/

/-- Convex mixture of two beliefs `α * b₁ + β * b₂`. -/
def mixBelief {α β : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1)
    (b₁ b₂ : Belief Ω) : Belief Ω where
  p ω := α * b₁.p ω + β * b₂.p ω
  nonneg ω := add_nonneg (mul_nonneg hα (b₁.nonneg ω)) (mul_nonneg hβ (b₂.nonneg ω))
  sum_one := by
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, b₁.sum_one, b₂.sum_one]
    linarith

/-- **Theorem 4A (Global Convexity of Optimal Value `W L ·` in Belief `b`):**
    For EVERY `EpisodicBayesModel` and every horizon `L : ℕ`, `W L` is convex on `Belief Ω`. -/
theorem W_convex_in_belief {α β : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) :
    ∀ (L : ℕ) (b₁ b₂ : Belief Ω),
      M.W L (mixBelief hα hβ hαβ b₁ b₂) ≤ α * M.W L b₁ + β * M.W L b₂
  | 0, _, _ => by simp [W_zero]
  | L + 1, b₁, b₂ => by
      let b := mixBelief hα hβ hαβ b₁ b₂
      obtain ⟨x, hx⟩ := M.exists_optAct L b
      rw [← hx]
      have hmean : M.meanPay b x = α * M.meanPay b₁ x + β * M.meanPay b₂ x := by
        unfold meanPay
        simp only [b, mixBelief, add_mul, sum_add_distrib, mul_sum]
        congr 1 <;> exact sum_congr rfl fun ω _ => by ring
      have hobs : ∀ o : O, M.obsProb b x o = α * M.obsProb b₁ x o + β * M.obsProb b₂ x o := fun o => by
        unfold obsProb
        simp only [b, mixBelief, add_mul, sum_add_distrib, mul_sum]
        congr 1 <;> exact sum_congr rfl fun ω _ => by ring
      have hfut_o : ∀ o : O,
          M.obsProb b x o * M.W L (M.post b x o) ≤
            α * (M.obsProb b₁ x o * M.W L (M.post b₁ x o)) +
            β * (M.obsProb b₂ x o * M.W L (M.post b₂ x o)) := by
        intro o
        rcases (M.obsProb_nonneg b x o).eq_or_lt with h0 | hpos
        · have h1 : α * M.obsProb b₁ x o = 0 := by
            have ha := mul_nonneg hα (M.obsProb_nonneg b₁ x o)
            have hb := mul_nonneg hβ (M.obsProb_nonneg b₂ x o)
            linarith [hobs o]
          have h2 : β * M.obsProb b₂ x o = 0 := by
            have ha := mul_nonneg hα (M.obsProb_nonneg b₁ x o)
            have hb := mul_nonneg hβ (M.obsProb_nonneg b₂ x o)
            linarith [hobs o]
          rw [← h0, zero_mul, ← mul_assoc, h1, zero_mul, ← mul_assoc, h2, zero_mul, add_zero]
        · set w₁ : ℝ := α * M.obsProb b₁ x o / M.obsProb b x o
          set w₂ : ℝ := β * M.obsProb b₂ x o / M.obsProb b x o
          have hw₁ : 0 ≤ w₁ := div_nonneg (mul_nonneg hα (M.obsProb_nonneg b₁ x o)) hpos.le
          have hw₂ : 0 ≤ w₂ := div_nonneg (mul_nonneg hβ (M.obsProb_nonneg b₂ x o)) hpos.le
          have hw12 : w₁ + w₂ = 1 := by
            dsimp only [w₁, w₂]
            rw [← add_div, ← hobs o, div_self hpos.ne']
          have hpost_eq : M.post b x o =
              mixBelief hw₁ hw₂ hw12 (M.post b₁ x o) (M.post b₂ x o) := by
            ext ω
            simp only [mixBelief, w₁, w₂]
            have hterm1 : α * M.obsProb b₁ x o / M.obsProb b x o * (M.post b₁ x o).p ω =
                α * b₁.p ω * M.lik ω x o / M.obsProb b x o := by
              by_cases ho1 : M.obsProb b₁ x o = 0
              · have h0' : b₁.p ω * M.lik ω x o = 0 := by
                  have hnn : ∀ ω' ∈ univ, 0 ≤ b₁.p ω' * M.lik ω' x o :=
                    fun ω' _ => mul_nonneg (b₁.nonneg ω') (M.lik_nonneg ω' x o)
                  exact (sum_eq_zero_iff_of_nonneg hnn).mp ho1 ω (mem_univ ω)
                rw [ho1, mul_zero, zero_div, zero_mul, mul_assoc, h0', mul_zero, zero_div]
              · simp only [post, ho1, ↓reduceDIte]
                field_simp [ho1, hpos.ne']
            have hterm2 : β * M.obsProb b₂ x o / M.obsProb b x o * (M.post b₂ x o).p ω =
                β * b₂.p ω * M.lik ω x o / M.obsProb b x o := by
              by_cases ho2 : M.obsProb b₂ x o = 0
              · have h0' : b₂.p ω * M.lik ω x o = 0 := by
                  have hnn : ∀ ω' ∈ univ, 0 ≤ b₂.p ω' * M.lik ω' x o :=
                    fun ω' _ => mul_nonneg (b₂.nonneg ω') (M.lik_nonneg ω' x o)
                  exact (sum_eq_zero_iff_of_nonneg hnn).mp ho2 ω (mem_univ ω)
                rw [ho2, mul_zero, zero_div, zero_mul, mul_assoc, h0', mul_zero, zero_div]
              · simp only [post, ho2, ↓reduceDIte]
                field_simp [ho2, hpos.ne']
            rw [hterm1, hterm2, ← add_div]
            simp only [post, hpos.ne', ↓reduceDIte]
            dsimp only [b, mixBelief]
            congr 1; ring
          have hih := W_convex_in_belief hw₁ hw₂ hw12 L (M.post b₁ x o) (M.post b₂ x o)
          rw [← hpost_eq] at hih
          have hmul := mul_le_mul_of_nonneg_left hih hpos.le
          have hlhs : M.obsProb b x o * (w₁ * M.W L (M.post b₁ x o) + w₂ * M.W L (M.post b₂ x o)) =
              α * (M.obsProb b₁ x o * M.W L (M.post b₁ x o)) +
              β * (M.obsProb b₂ x o * M.W L (M.post b₂ x o)) := by
            dsimp only [w₁, w₂]
            field_simp [hpos.ne']
          linarith
      have hfut : ∑ o, M.obsProb b x o * M.W L (M.post b x o) ≤
          α * ∑ o, M.obsProb b₁ x o * M.W L (M.post b₁ x o) +
          β * ∑ o, M.obsProb b₂ x o * M.W L (M.post b₂ x o) := by
        calc
          ∑ o, M.obsProb b x o * M.W L (M.post b x o)
              ≤ ∑ o, (α * (M.obsProb b₁ x o * M.W L (M.post b₁ x o)) +
                  β * (M.obsProb b₂ x o * M.W L (M.post b₂ x o))) :=
                sum_le_sum fun o _ => hfut_o o
          _ = α * ∑ o, M.obsProb b₁ x o * M.W L (M.post b₁ x o) +
              β * ∑ o, M.obsProb b₂ x o * M.W L (M.post b₂ x o) := by
                rw [sum_add_distrib, ← mul_sum, ← mul_sum]
      have hW1 := M.W_succ_ge L b₁ x
      have hW2 := M.W_succ_ge L b₂ x
      nlinarith

/-- **Corollary 4B (Global Concavity of `bayesRegret L ·` in Belief `b`):** -/
theorem bayesRegret_concave_in_belief {α β : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1)
    (L : ℕ) (b₁ b₂ : Belief Ω) :
    α * M.bayesRegret L b₁ + β * M.bayesRegret L b₂ ≤
      M.bayesRegret L (mixBelief hα hβ hαβ b₁ b₂) := by
  have hbw : M.bestWorldPay (mixBelief hα hβ hαβ b₁ b₂) =
      α * M.bestWorldPay b₁ + β * M.bestWorldPay b₂ := by
    unfold bestWorldPay
    simp only [mixBelief, add_mul, sum_add_distrib, mul_sum]
    congr 1 <;> exact sum_congr rfl fun ω _ => by ring
  have hW := M.W_convex_in_belief hα hβ hαβ L b₁ b₂
  unfold bayesRegret
  rw [hbw]
  nlinarith

/-- **Corollary 4C (`G L ·` is Convex on Every Shared-Greedy-Action Cell):**
    Whenever `b₁` and `b₂` share a greedy action `x`, `mixBelief` also has greedy action `x` and
    `G L (mixBelief b₁ b₂) ≤ α * G L b₁ + β * G L b₂`. -/
theorem G_convex_on_greedy_cell {α β : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1)
    (L : ℕ) {b₁ b₂ : Belief Ω} {x : X}
    (hx₁ : M.greedyPay b₁ = M.meanPay b₁ x) (hx₂ : M.greedyPay b₂ = M.meanPay b₂ x) :
    M.G L (mixBelief hα hβ hαβ b₁ b₂) ≤ α * M.G L b₁ + β * M.G L b₂ := by
  have hgp_mix : M.greedyPay (mixBelief hα hβ hαβ b₁ b₂) =
      α * M.greedyPay b₁ + β * M.greedyPay b₂ := by
    have hmean : ∀ x', M.meanPay (mixBelief hα hβ hαβ b₁ b₂) x' =
        α * M.meanPay b₁ x' + β * M.meanPay b₂ x' := fun x' => by
      unfold meanPay; simp only [mixBelief, add_mul, sum_add_distrib, mul_sum]
      congr 1 <;> exact sum_congr rfl fun ω _ => by ring
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x' _ => ?_
      change M.meanPay (mixBelief hα hβ hαβ b₁ b₂) x' ≤ _
      rw [hmean x']
      have h1 := M.meanPay_le_greedyPay b₁ x'
      have h2 := M.meanPay_le_greedyPay b₂ x'
      nlinarith
    · rw [hx₁, hx₂, ← hmean x]
      exact M.meanPay_le_greedyPay _ x
  have hW := M.W_convex_in_belief hα hβ hαβ L b₁ b₂
  unfold G
  rw [hgp_mix]
  nlinarith

/-- **Theorem 4D (Belief-Convex Extrapolation Forces Execution or Lived Slack):**
    If `b₁ = (1 - λ) b₀ + λ b₂` (`0 < λ < 1`) and `Ghat L` satisfies convexity across `(b₀, b₁, b₂)`,
    then at the unlived ray point `b₂`,
      `Ghat L b₀ + (1 / λ) * (Ghat L b₁ - Ghat L b₀) ≤ Ghat L b₂`
    (which strictly exceeds `Ghat L b₀` whenever `Ghat L b₁ > Ghat L b₀`), forcing either executed
    gain or strict lived slack on `Lived π L b₂`. -/
theorem belief_extrapolation_forces_execution_or_slack (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (h0 : ∀ b, Ghat 0 b = 0) (L : ℕ)
    {lam : ℝ} (hlam0 : 0 < lam) (hlam1 : lam < 1) {b₀ b₂ : Belief Ω}
    (hconv : Ghat L (mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂) ≤
      (1 - lam) * Ghat L b₀ + lam * Ghat L b₂) :
    let b₁ := mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂
    let extrap := Ghat L b₀ + (1 / lam) * (Ghat L b₁ - Ghat L b₀)
    (extrap ≤ Ghat L b₂) ∧
    (extrap ≤ M.G_pol π L b₂ ∨
      ∃ s ∈ M.Lived π L b₂, M.T_boot Ghat s.1 s.2 < Ghat (s.1 + 1) s.2) := by
  have hc : Ghat L b₀ + (1 / lam) *
      (Ghat L (mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂) - Ghat L b₀) ≤
      Ghat L b₂ := by
    have hmul : lam * (Ghat L b₂ - Ghat L b₀) ≥
        Ghat L (mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂) - Ghat L b₀ := by
      linarith
    have hdiv : (Ghat L (mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂) -
        Ghat L b₀) / lam ≤ Ghat L b₂ - Ghat L b₀ := (div_le_iff₀ hlam0).mpr (by linarith)
    have heq : (1 / lam) *
        (Ghat L (mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂) - Ghat L b₀) =
        (Ghat L (mixBelief (by linarith : 0 ≤ 1 - lam) hlam0.le (by ring) b₀ b₂) - Ghat L b₀) / lam := by
      ring
    linarith
  exact ⟨hc, M.claim_forces_execution_or_lived_slack Ghat π hπ h0 L b₂ hc⟩

/-- **Sharp Obstruction 4E (Joint `(L, b)` Convexity Fails on Interpolation — `barrierModel`, All `L`):**
    The full critic `Ghat L b = (L - 1) * max 0 (3 * b.p true - 3 / 2)` is anchored (`Ghat 0 = Ghat 1 = 0`),
    monotone and discrete-convex in `L` for every `b`, globally convex in `b` for every `L`, and
    matches true `barrierModel.G L` EXACTLY at BOTH `pointBelief false` (`p = 0`, `0`) and `b₃₄`
    (`p = 3/4`, `(3/4) * (L - 1)`) for **every** horizon `L : ℕ` — yet assigns `0` at the interior
    mixture `fairPrior` (`p = 1/2 = (1/3) * 0 + (2/3) * (3/4)`) for **every** `L : ℕ`, where true
    `barrierModel.G L fairPrior = (L - 3) / 2 > 0` for all `L ≥ 4`. -/
theorem belief_convexity_silent_on_interpolation :
    let b₃₄ : Belief Bool :=
      { p := fun ω => if ω then 3 / 4 else 1 / 4
        nonneg := fun ω => by cases ω <;> norm_num
        sum_one := by rw [Fintype.sum_bool]; norm_num }
    let Ghat : ℕ → Belief Bool → ℝ := fun L b => ((L - 1 : ℕ) : ℝ) * max 0 (3 * b.p true - 3 / 2)
    (∀ b, Ghat 0 b = 0 ∧ Ghat 1 b = 0) ∧
    (∀ b k₁ k₂, k₁ ≤ k₂ → Ghat k₁ b ≤ Ghat k₂ b) ∧
    (∀ b, DiscreteConvex (fun k => Ghat k b)) ∧
    (∀ (L : ℕ) (α β : ℝ) (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) (b₁ b₂ : Belief Bool),
      Ghat L (mixBelief hα hβ hαβ b₁ b₂) ≤ α * Ghat L b₁ + β * Ghat L b₂) ∧
    (fairPrior = mixBelief (by norm_num : (0 : ℝ) ≤ 1 / 3) (by norm_num : (0 : ℝ) ≤ 2 / 3)
      (by norm_num) (pointBelief false) b₃₄) ∧
    (∀ L : ℕ, Ghat L (pointBelief false) = barrierModel.G L (pointBelief false) ∧
      barrierModel.G L (pointBelief false) = 0) ∧
    (∀ L : ℕ, Ghat L b₃₄ = barrierModel.G L b₃₄ ∧
      barrierModel.G L b₃₄ = ((L - 1 : ℕ) : ℝ) * (3 / 4)) ∧
    (∀ L : ℕ, Ghat L fairPrior = 0) ∧
    (∀ L ≥ 4, barrierModel.G L fairPrior = ((L : ℝ) - 3) / 2) := by
  let b₃₄ : Belief Bool :=
    { p := fun ω => if ω then 3 / 4 else 1 / 4
      nonneg := fun ω => by cases ω <;> norm_num
      sum_one := by rw [Fintype.sum_bool]; norm_num }
  let Ghat : ℕ → Belief Bool → ℝ := fun L b => ((L - 1 : ℕ) : ℝ) * max 0 (3 * b.p true - 3 / 2)
  have hgp_pf : barrierModel.greedyPay (pointBelief false) = 0 := by
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      cases x <;> simp [meanPay, barrierModel, pointBelief]
    · have h0 : barrierModel.meanPay (pointBelief false) false = 0 := by
        simp [meanPay, barrierModel, pointBelief]
      rw [← h0]; exact barrierModel.meanPay_le_greedyPay _ false
  have hbw_pf : barrierModel.bestWorldPay (pointBelief false) = 0 := by
    unfold bestWorldPay; simp [pointBelief, barrierModel]
  have hG_pf : ∀ L : ℕ, barrierModel.G L (pointBelief false) = 0 := fun L => by
    apply le_antisymm _ (barrierModel.learningValue_nonneg L _)
    have hreg := barrierModel.bayesRegret_nonneg L (pointBelief false)
    unfold bayesRegret at hreg
    unfold G
    rw [hbw_pf] at hreg
    rw [hgp_pf]
    linarith
  have hgp_pt : barrierModel.greedyPay (pointBelief true) = 1 := by
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      cases x <;> simp [meanPay, barrierModel, pointBelief]
    · have h1 : barrierModel.meanPay (pointBelief true) true = 1 := by
        simp [meanPay, barrierModel, pointBelief]
      rw [← h1]; exact barrierModel.meanPay_le_greedyPay _ true
  have hbw_pt : barrierModel.bestWorldPay (pointBelief true) = 1 := by
    unfold bestWorldPay; simp [pointBelief, barrierModel]
  have hW_pt : ∀ L : ℕ, barrierModel.W L (pointBelief true) = (L : ℝ) := fun L => by
    apply le_antisymm
    · have hreg := barrierModel.bayesRegret_nonneg L (pointBelief true)
      unfold bayesRegret at hreg; rw [hbw_pt, mul_one] at hreg; linarith
    · have hG := barrierModel.learningValue_nonneg L (pointBelief true)
      unfold G at hG; rw [hgp_pt, mul_one] at hG; linarith
  have hW_pf : ∀ L : ℕ, barrierModel.W L (pointBelief false) = 0 := fun L => by
    apply le_antisymm
    · have hreg := barrierModel.bayesRegret_nonneg L (pointBelief false)
      unfold bayesRegret at hreg; rw [hbw_pf, mul_zero] at hreg; linarith
    · have hG := barrierModel.learningValue_nonneg L (pointBelief false)
      unfold G at hG; rw [hgp_pf, mul_zero] at hG; linarith
  have hgp_34 : barrierModel.greedyPay b₃₄ = 0 := by
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      cases x
      · simp [meanPay, barrierModel, b₃₄]
      · simp [meanPay, barrierModel, b₃₄]; norm_num
    · have h0 : barrierModel.meanPay b₃₄ false = 0 := by simp [meanPay, barrierModel, b₃₄]
      rw [← h0]; exact barrierModel.meanPay_le_greedyPay _ false
  have hbw_34 : barrierModel.bestWorldPay b₃₄ = 3 / 4 := by
    unfold bestWorldPay
    have hsup_t : (univ.sup' univ_nonempty fun x : Bool => barrierModel.pay true x) = 1 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [barrierModel]
      · have h1 : barrierModel.pay true true = 1 := rfl
        rw [← h1]; exact le_sup' (f := fun x : Bool => barrierModel.pay true x) (mem_univ true)
    have hsup_f : (univ.sup' univ_nonempty fun x : Bool => barrierModel.pay false x) = 0 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [barrierModel]
      · have h0 : barrierModel.pay false false = 0 := rfl
        rw [← h0]; exact le_sup' (f := fun x : Bool => barrierModel.pay false x) (mem_univ false)
    rw [Fintype.sum_bool, hsup_t, hsup_f]; simp [b₃₄]
  have hG_34 : ∀ L : ℕ, barrierModel.G L b₃₄ = ((L - 1 : ℕ) : ℝ) * (3 / 4) := by
    intro L
    cases L with
    | zero => simp [G, W_zero]
    | succ k =>
        have hobs_t : barrierModel.obsProb b₃₄ true true = 3 / 4 := by
          simp [obsProb, barrierModel, b₃₄]
        have hobs_f : barrierModel.obsProb b₃₄ true false = 1 / 4 := by
          simp [obsProb, barrierModel, b₃₄]
        have hpost_t : barrierModel.post b₃₄ true true = pointBelief true := by
          ext ω; simp only [post, hobs_t, show (3 / 4 : ℝ) ≠ 0 by norm_num, ↓reduceDIte]
          cases ω <;> simp [barrierModel, b₃₄, pointBelief]
        have hpost_f : barrierModel.post b₃₄ true false = pointBelief false := by
          ext ω; simp only [post, hobs_f, show (1 / 4 : ℝ) ≠ 0 by norm_num, ↓reduceDIte]
          cases ω <;> simp [barrierModel, b₃₄, pointBelief]
        have hge : (k : ℝ) * (3 / 4) ≤ barrierModel.W (k + 1) b₃₄ := by
          have h1 := barrierModel.W_succ_ge k b₃₄ true
          have hm : barrierModel.meanPay b₃₄ true = 0 := by
            simp [meanPay, barrierModel, b₃₄]; norm_num
          rw [hm, zero_add, Fintype.sum_bool, hobs_t, hobs_f, hpost_t, hpost_f,
            hW_pt k, hW_pf k] at h1
          linarith
        have hle : barrierModel.W (k + 1) b₃₄ ≤ (k : ℝ) * (3 / 4) := by
          obtain ⟨x, hx⟩ := barrierModel.exists_optAct k b₃₄
          rw [← hx]
          cases x
          · have hobs0_f : barrierModel.obsProb b₃₄ false false = 1 := by
              simp [obsProb, barrierModel, b₃₄]; norm_num
            have hobs0_t : barrierModel.obsProb b₃₄ false true = 0 := by
              simp [obsProb, barrierModel, b₃₄]
            have hpost0 : barrierModel.post b₃₄ false false = b₃₄ := by
              ext ω; simp only [post, hobs0_f, one_ne_zero, ↓reduceDIte]
              cases ω <;> simp [barrierModel, b₃₄]
            have hm0 : barrierModel.meanPay b₃₄ false = 0 := by simp [meanPay, barrierModel, b₃₄]
            rw [hm0, zero_add, Fintype.sum_bool, hobs0_t, hobs0_f, zero_mul, zero_add, one_mul, hpost0]
            have hreg := barrierModel.bayesRegret_nonneg k b₃₄
            unfold bayesRegret at hreg; rw [hbw_34] at hreg; linarith
          · have hm : barrierModel.meanPay b₃₄ true = 0 := by
              simp [meanPay, barrierModel, b₃₄]; norm_num
            rw [hm, zero_add, Fintype.sum_bool, hobs_t, hobs_f, hpost_t, hpost_f,
              hW_pt k, hW_pf k]
            linarith
        unfold G
        rw [hgp_34, mul_zero, sub_zero]
        simp only [Nat.add_sub_cancel]
        linarith
  refine ⟨fun b => by simp, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b k₁ k₂ hle
    dsimp only [Ghat]
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (Nat.sub_le_sub_right hle 1)) (le_max_left _ _)
  · intro b k
    dsimp only [Ghat]
    have hinc : (((k + 1 - 1 : ℕ) : ℝ) - ((k - 1 : ℕ) : ℝ)) ≤
        (((k + 2 - 1 : ℕ) : ℝ) - ((k + 1 - 1 : ℕ) : ℝ)) := by
      cases k with
      | zero => simp
      | succ n => simp; norm_num
    have hnn : 0 ≤ max (0 : ℝ) (3 * b.p true - 3 / 2) := le_max_left _ _
    nlinarith
  · intro L α β hα hβ hαβ b₁ b₂
    dsimp only [Ghat, mixBelief]
    have hLnn : (0 : ℝ) ≤ ((L - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
    have hmax_conv : max (0 : ℝ) (3 * (α * b₁.p true + β * b₂.p true) - 3 / 2) ≤
        α * max (0 : ℝ) (3 * b₁.p true - 3 / 2) + β * max (0 : ℝ) (3 * b₂.p true - 3 / 2) := by
      refine max_le (add_nonneg (mul_nonneg hα (le_max_left _ _)) (mul_nonneg hβ (le_max_left _ _))) ?_
      have h1 : 3 * b₁.p true - 3 / 2 ≤ max (0 : ℝ) (3 * b₁.p true - 3 / 2) := le_max_right _ _
      have h2 : 3 * b₂.p true - 3 / 2 ≤ max (0 : ℝ) (3 * b₂.p true - 3 / 2) := le_max_right _ _
      have hlin : 3 * (α * b₁.p true + β * b₂.p true) - 3 / 2 =
          α * (3 * b₁.p true - 3 / 2) + β * (3 * b₂.p true - 3 / 2) := by
        calc
          3 * (α * b₁.p true + β * b₂.p true) - 3 / 2
              = 3 * (α * b₁.p true + β * b₂.p true) - (α + β) * (3 / 2) := by rw [hαβ, one_mul]
          _ = α * (3 * b₁.p true - 3 / 2) + β * (3 * b₂.p true - 3 / 2) := by ring
      rw [hlin]; nlinarith
    have hmul := mul_le_mul_of_nonneg_left hmax_conv hLnn
    linarith
  · ext ω; cases ω <;> simp [fairPrior, mixBelief, pointBelief] <;> norm_num
  · intro L; refine ⟨?_, hG_pf L⟩
    rw [hG_pf L]; simp [pointBelief]; norm_num
  · intro L; refine ⟨?_, hG_34 L⟩
    rw [hG_34 L]; dsimp only [Ghat, b₃₄]; norm_num
  · intro L; dsimp only [Ghat]; simp [fairPrior]; norm_num
  · intro L hL; exact (activation_horizon_barrier.2.1 L hL).1

/-- Multi-term convex combination of beliefs `∑ i ∈ s, w i * bs i`. -/
def finsetMixBelief {ι : Type*} [DecidableEq ι] (s : Finset ι) (w : ι → ℝ) (bs : ι → Belief Ω)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hsum : ∑ i ∈ s, w i = 1) : Belief Ω where
  p ω := ∑ i ∈ s, w i * (bs i).p ω
  nonneg ω := sum_nonneg fun i hi => mul_nonneg (hw i hi) ((bs i).nonneg ω)
  sum_one := by
    rw [sum_comm]
    calc
      ∑ i ∈ s, ∑ ω, w i * (bs i).p ω = ∑ i ∈ s, w i * ∑ ω, (bs i).p ω :=
        sum_congr rfl fun i _ => (mul_sum _ _ _).symm
      _ = ∑ i ∈ s, w i := sum_congr rfl fun i _ => by rw [(bs i).sum_one, mul_one]
      _ = 1 := hsum

/-- Finite Jensen inequality for `W L ·` from `W_convex_in_belief`. -/
theorem W_convex_finset {ι : Type*} [DecidableEq ι] (L : ℕ) :
    ∀ (s : Finset ι) (w : ι → ℝ) (bs : ι → Belief Ω)
      (hw : ∀ i ∈ s, 0 ≤ w i) (hsum : ∑ i ∈ s, w i = 1),
      M.W L (finsetMixBelief s w bs hw hsum) ≤ ∑ i ∈ s, w i * M.W L (bs i) := by
  intro s
  induction s using Finset.induction_on with
  | empty => intro w bs hw hsum; simp at hsum
  | insert a s ha ih =>
      intro w bs hw hsum
      rw [sum_insert ha] at hsum ⊢
      have hwa : 0 ≤ w a := hw a (mem_insert_self a s)
      set rem : ℝ := ∑ i ∈ s, w i
      have hrem_nn : 0 ≤ rem := sum_nonneg fun i hi => hw i (mem_insert_of_mem hi)
      rcases hrem_nn.eq_or_lt with h0 | hpos
      · have hwa1 : w a = 1 := by linarith
        have hws0 : ∀ i ∈ s, w i = 0 := fun i hi =>
          (sum_eq_zero_iff_of_nonneg fun j hj => hw j (mem_insert_of_mem hj)).mp h0.symm i hi
        have hbeq : finsetMixBelief (insert a s) w bs hw (by linarith) = bs a := by
          ext ω; simp only [finsetMixBelief, sum_insert ha, hwa1, one_mul]
          have hs0 : ∑ i ∈ s, w i * (bs i).p ω = 0 :=
            sum_eq_zero fun i hi => by rw [hws0 i hi, zero_mul]
          linarith
        have hr0 : ∑ i ∈ s, w i * M.W L (bs i) = 0 :=
          sum_eq_zero fun i hi => by rw [hws0 i hi, zero_mul]
        rw [hbeq, hwa1, one_mul, hr0, add_zero]
      · let w' : ι → ℝ := fun i => w i / rem
        have hw' : ∀ i ∈ s, 0 ≤ w' i := fun i hi => div_nonneg (hw i (mem_insert_of_mem hi)) hpos.le
        have hsum' : ∑ i ∈ s, w' i = 1 := by
          dsimp only [w']; rw [← sum_div, div_self hpos.ne']
        have hbeq : finsetMixBelief (insert a s) w bs hw (by linarith) =
            mixBelief hwa hpos.le hsum (bs a) (finsetMixBelief s w' bs hw' hsum') := by
          ext ω
          simp only [finsetMixBelief, mixBelief, sum_insert ha, w']
          congr 1
          rw [mul_sum]
          refine sum_congr rfl fun i _ => ?_
          field_simp [hpos.ne']
        rw [hbeq]
        have h1 := M.W_convex_in_belief hwa hpos.le hsum L (bs a)
          (finsetMixBelief s w' bs hw' hsum')
        have h2 := ih w' bs hw' hsum'
        have hscale : rem * ∑ i ∈ s, w' i * M.W L (bs i) = ∑ i ∈ s, w i * M.W L (bs i) := by
          rw [mul_sum]
          refine sum_congr rfl fun i _ => ?_
          dsimp only [w']; field_simp [hpos.ne']
        nlinarith

/-- **Theorem 4F (Blackwell Monotonicity of `W` and `G` Across All Horizons `L`):**
    If `M₁` and `M₂` share the same pay table and `M₁`'s observation kernel is any Markov garbling
    of `M₂`'s (`M₁.lik ω x o₁ = ∑ o₂, M₂.lik ω x o₂ * K o₂ o₁`), then `M₁.W L b ≤ M₂.W L b` and
    `M₁.G L b ≤ M₂.G L b` at every horizon `L` and every belief `b`. -/
theorem W_le_of_garbling {O₁ O₂ : Type*}
    [Fintype O₁] [Fintype O₂] [Nonempty O₁] [Nonempty O₂] [DecidableEq O₁] [DecidableEq O₂]
    (M₁ : EpisodicBayesModel Ω X O₁) (M₂ : EpisodicBayesModel Ω X O₂)
    (hpay : M₁.pay = M₂.pay)
    (K : O₂ → O₁ → ℝ) (hK_nn : ∀ o₂ o₁, 0 ≤ K o₂ o₁) (hK_sum : ∀ o₂, ∑ o₁, K o₂ o₁ = 1)
    (hgarb : ∀ ω x o₁, M₁.lik ω x o₁ = ∑ o₂, M₂.lik ω x o₂ * K o₂ o₁) :
    ∀ (L : ℕ) (b : Belief Ω), M₁.W L b ≤ M₂.W L b
  | 0, _ => by simp [W_zero]
  | L + 1, b => by
      obtain ⟨x, hx⟩ := M₁.exists_optAct L b
      rw [← hx]
      have hmean : M₁.meanPay b x = M₂.meanPay b x := by unfold meanPay; rw [hpay]
      have hobs1 : ∀ o₁, M₁.obsProb b x o₁ = ∑ o₂, M₂.obsProb b x o₂ * K o₂ o₁ := fun o₁ => by
        unfold obsProb
        simp_rw [hgarb, mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun o₂ _ => ?_
        rw [sum_mul]
        exact sum_congr rfl fun ω _ => by ring
      have hstep_o₁ : ∀ o₁ : O₁,
          M₁.obsProb b x o₁ * M₁.W L (M₁.post b x o₁) ≤
            ∑ o₂, M₂.obsProb b x o₂ * K o₂ o₁ * M₁.W L (M₂.post b x o₂) := by
        intro o₁
        rcases (M₁.obsProb_nonneg b x o₁).eq_or_lt with h0 | hpos
        · rw [← h0, zero_mul]
          have hall0 : ∀ o₂ ∈ univ, M₂.obsProb b x o₂ * K o₂ o₁ = 0 :=
            (sum_eq_zero_iff_of_nonneg fun o₂ _ =>
              mul_nonneg (M₂.obsProb_nonneg b x o₂) (hK_nn o₂ o₁)).mp (by rw [← hobs1 o₁, ← h0])
          exact le_of_eq (sum_eq_zero fun o₂ _ => by rw [hall0 o₂ (mem_univ o₂), zero_mul]).symm
        · let w : O₂ → ℝ := fun o₂ => M₂.obsProb b x o₂ * K o₂ o₁ / M₁.obsProb b x o₁
          have hw : ∀ o₂ ∈ univ, 0 ≤ w o₂ := fun o₂ _ =>
            div_nonneg (mul_nonneg (M₂.obsProb_nonneg b x o₂) (hK_nn o₂ o₁)) hpos.le
          have hsum : ∑ o₂ ∈ univ, w o₂ = 1 := by
            dsimp only [w]; rw [← sum_div, ← hobs1 o₁, div_self hpos.ne']
          have hpost_eq : M₁.post b x o₁ = finsetMixBelief univ w (fun o₂ => M₂.post b x o₂) hw hsum := by
            ext ω
            simp only [finsetMixBelief, w]
            have hterm : ∀ o₂ : O₂,
                M₂.obsProb b x o₂ * K o₂ o₁ / M₁.obsProb b x o₁ * (M₂.post b x o₂).p ω =
                b.p ω * M₂.lik ω x o₂ * K o₂ o₁ / M₁.obsProb b x o₁ := fun o₂ => by
              by_cases ho2 : M₂.obsProb b x o₂ = 0
              · have h0' : b.p ω * M₂.lik ω x o₂ = 0 := by
                  have hnn : ∀ ω' ∈ univ, 0 ≤ b.p ω' * M₂.lik ω' x o₂ :=
                    fun ω' _ => mul_nonneg (b.nonneg ω') (M₂.lik_nonneg ω' x o₂)
                  exact (sum_eq_zero_iff_of_nonneg hnn).mp ho2 ω (mem_univ ω)
                rw [ho2, zero_mul, zero_div, zero_mul, h0', zero_mul, zero_div]
              · simp only [post, ho2, ↓reduceDIte]
                field_simp [ho2, hpos.ne']
            simp_rw [hterm]
            rw [← sum_div]
            simp only [post, hpos.ne', ↓reduceDIte]
            rw [hgarb ω x o₁, mul_sum]
            congr 1
            exact sum_congr rfl fun o₂ _ => by ring
          have hj := M₁.W_convex_finset L univ w (fun o₂ => M₂.post b x o₂) hw hsum
          rw [← hpost_eq] at hj
          have hmul := mul_le_mul_of_nonneg_left hj hpos.le
          refine hmul.trans (le_of_eq ?_)
          rw [mul_sum]
          refine sum_congr rfl fun o₂ _ => ?_
          dsimp only [w]; field_simp [hpos.ne']
      have hfut : ∑ o₁, M₁.obsProb b x o₁ * M₁.W L (M₁.post b x o₁) ≤
          ∑ o₂, M₂.obsProb b x o₂ * M₂.W L (M₂.post b x o₂) := by
        calc
          ∑ o₁, M₁.obsProb b x o₁ * M₁.W L (M₁.post b x o₁)
              ≤ ∑ o₁, ∑ o₂, M₂.obsProb b x o₂ * K o₂ o₁ * M₁.W L (M₂.post b x o₂) :=
                sum_le_sum fun o₁ _ => hstep_o₁ o₁
          _ = ∑ o₂, M₂.obsProb b x o₂ * M₁.W L (M₂.post b x o₂) := by
                rw [sum_comm]
                refine sum_congr rfl fun o₂ _ => ?_
                calc
                  ∑ o₁, M₂.obsProb b x o₂ * K o₂ o₁ * M₁.W L (M₂.post b x o₂)
                      = (M₂.obsProb b x o₂ * M₁.W L (M₂.post b x o₂)) * ∑ o₁, K o₂ o₁ := by
                        rw [mul_sum]; exact sum_congr rfl fun o₁ _ => by ring
                  _ = M₂.obsProb b x o₂ * M₁.W L (M₂.post b x o₂) := by rw [hK_sum o₂, mul_one]
          _ ≤ ∑ o₂, M₂.obsProb b x o₂ * M₂.W L (M₂.post b x o₂) :=
                sum_le_sum fun o₂ _ =>
                  mul_le_mul_of_nonneg_left (W_le_of_garbling M₁ M₂ hpay K hK_nn hK_sum hgarb L _)
                    (M₂.obsProb_nonneg b x o₂)
      have hW2 := M₂.W_succ_ge L b x
      linarith

/-- Corollary: Blackwell garbling lowers `G L b` at every horizon `L` and belief `b`. -/
theorem G_le_of_garbling {O₁ O₂ : Type*}
    [Fintype O₁] [Fintype O₂] [Nonempty O₁] [Nonempty O₂] [DecidableEq O₁] [DecidableEq O₂]
    (M₁ : EpisodicBayesModel Ω X O₁) (M₂ : EpisodicBayesModel Ω X O₂)
    (hpay : M₁.pay = M₂.pay)
    (K : O₂ → O₁ → ℝ) (hK_nn : ∀ o₂ o₁, 0 ≤ K o₂ o₁) (hK_sum : ∀ o₂, ∑ o₁, K o₂ o₁ = 1)
    (hgarb : ∀ ω x o₁, M₁.lik ω x o₁ = ∑ o₂, M₂.lik ω x o₂ * K o₂ o₁)
    (L : ℕ) (b : Belief Ω) :
    M₁.G L b ≤ M₂.G L b := by
  have hgp : M₁.greedyPay b = M₂.greedyPay b := by unfold greedyPay meanPay; rw [hpay]
  unfold G
  rw [hgp]
  linarith [W_le_of_garbling M₁ M₂ hpay K hK_nn hK_sum hgarb L b]

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.claim_forces_execution_or_lived_slack
#print axioms SelfBootstrapRegret.EpisodicBayesModel.false_transfer_surfaces_on_lived
#print axioms SelfBootstrapRegret.EpisodicBayesModel.convex_length_forces_rise
#print axioms SelfBootstrapRegret.EpisodicBayesModel.length_extrapolation_forces_execution_or_slack
#print axioms SelfBootstrapRegret.EpisodicBayesModel.length_convexity_silent_under_barrier
#print axioms SelfBootstrapRegret.EpisodicBayesModel.scaledLevelled_G
#print axioms SelfBootstrapRegret.EpisodicBayesModel.scaledLevelled_phiCont
#print axioms SelfBootstrapRegret.EpisodicBayesModel.scale_symmetry_forces_execution_or_slack
#print axioms SelfBootstrapRegret.EpisodicBayesModel.scale_preserves_activation_horizon
#print axioms SelfBootstrapRegret.EpisodicBayesModel.W_convex_in_belief
#print axioms SelfBootstrapRegret.EpisodicBayesModel.bayesRegret_concave_in_belief
#print axioms SelfBootstrapRegret.EpisodicBayesModel.G_convex_on_greedy_cell
#print axioms SelfBootstrapRegret.EpisodicBayesModel.belief_extrapolation_forces_execution_or_slack
#print axioms SelfBootstrapRegret.EpisodicBayesModel.belief_convexity_silent_on_interpolation
#print axioms SelfBootstrapRegret.EpisodicBayesModel.W_le_of_garbling
#print axioms SelfBootstrapRegret.EpisodicBayesModel.G_le_of_garbling
