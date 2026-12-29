import BootstrappedLearnerError
import RegretBudgetDual
import ShortStretch
import TwoLooks
import MovedClaims

/-!
# Anchored Sub-Solution Execution, Receding-Horizon Bootstrapping & Budget-to-Policy Compilation

Complements `BootstrappedLearnerError` (which analyzed super-solutions `T_boot Ghat ≤ Ghat` and
showed they can procrastinate linearly) and `RegretBudgetDual` / `CreditSharing` / `SurpriseBill`
(which bounded the optimal Bayes regret `bayesRegret`, not an executed greedy policy).

## Main Results

1. **Primal Sub-Solution Execution (`IsSubsolution`, `G_pol_ge_of_sub`, `G_pol_succ_ge_T_boot_of_sub`,
   `regret_pol_le_of_sub`):**
   Any claim `Ghat` anchored at end-of-life (`Ghat 0 = 0`) and backed by at least one real
   continuation (`Ghat (k + 1) ≤ T_boot Ghat k`) guarantees that EVERY greedy policy `π` for `Ghat`
   satisfies `Ghat L b ≤ G_pol π L b` (and `T_boot Ghat L b ≤ G_pol π (L + 1) b` — 1-step Bellman
   improvement) with zero procrastination and no unseen-path or linear-span assumption.
   Moreover, sub-solutions are closed under pointwise `max` (`isSubsolution_max`) and monotone
   Bellman backup (`isSubsolution_backup`), and any horizon-free dual super-solution
   `T_dual Φ̂ ≤ Φ̂` (`Φ̂ b 0 = 0`, bounded conjugate) induces an anchored primal sub-solution
   (`dual_supersolution_gives_sub`, exact mirror of `BootstrappedLearnerError.dual_subsolution_gives_super`).

2. **Receding-Horizon `k`-Step Self-Bootstrapping (`G_iter`, `receding_horizon_regret_le`):**
   Iterating `T_boot` `k` times from `0` gives an anchored sub-solution `G_iter k ≤ G`. Acting
   greedily on `Qhat (G_iter k)` performs one further backup (depth `k + 1` in total, hence exact
   Bayes optimality at `L = k + 1` and the trivial `L * evpi` bound at `k = 0`). Executing ANY
   greedy policy `π` for `G_iter k` (receding horizon — never stopping learning, pricing `k`
   backups at remaining horizon `L`) achieves executed regret
     `regret_pol π L b ≤ (L / (k + 1)) * bayesRegret (k + 1) b ≤ (L / (k + 1)) * bayesRegret L b`
   for all `L ≥ k + 1`, turning `ShortStretch`'s existence bound into an executed greedy policy.

3. **Depth-2 Wake-Up Witness on `TwoLooks.body` (`twoLooks_one_backup_wakes_up`):**
   On `TwoLooks.body` where `G_iter 0 = TwoLooks.none = 0` stays stuck forever and loses at least
   `L/8 - 9/4`, just ONE backup `G_iter 1 = T_boot 0` strictly wakes up every greedy policy at
   `fairPrior` for every `L ≥ 19` (remaining horizon `L + 2 ≥ 21`, `π (L + 1) fairPrior = true`)
   and achieves executed return `L/8 - 9/4 ≤ V_pol π (L + 2) fairPrior` for every `L : ℕ`
   (trivial `≤ 0` for `L ≤ 18`, strictly positive with linear slope `1/8` for `L ≥ 19`).

4. **Universal Budget-to-Policy Compiler (`G_of_budget`, `executed_regret_le_of_oneStepBudget`):**
   Every solution `U` of `OneStepBudget` (`RegretBudgetDual`) induces an anchored sub-solution
   `G_of_budget U L b = L * evpi b - min (L * evpi b) (inf_{ε ≥ 0} (U b ε + L * ε))`.
   Every deterministic greedy policy `π` for `G_of_budget U` (using the ONE objective `Qhat`, no
   auxiliary Thompson mixtures or added bonuses) achieves the exact same executed regret bound:
     `ofReal (regret_pol π L b) ≤ U b ε + ofReal (L * ε)`.
   - Specializing to `SurpriseBill.Billed ε₀ U₀`: `G_of_budget (U_of_billed ε₀ U₀)` equals the
     explicit closed form `G_billed ε₀ U₀ L b = max 0 (L * evpi b - (U₀ b + L * ε₀))`
     (`G_of_budget_billed_eq`), and deterministic greedy execution achieves
     `regret_pol π L b ≤ U₀ b + L * ε₀` (`executed_regret_le_of_billed`, without assuming `0 ≤ ε₀`).
   - Specializing to `CreditSharing.Priced Γ I`: `G_of_budget (U_shrinking Γ I)` equals the explicit
     closed form `G_priced Γ I L b = max 0 (L * evpi b - √(Γ * L * I b))` (`G_of_budget_shrinking_eq`),
     and deterministic greedy execution achieves `regret_pol π L b ≤ √(Γ * L * I b)`
     (`executed_regret_le_of_priced`).

5. **Counterexample to Bounding `MovedClaims` from the Old Course's Rows (`moved_small_on_lived_loses_arbitrarily`):**
   Even when the old claims `G₁ = G` are exact everywhere (`θ = 0`, so every coverage/span premise
   holds vacuously), for any `δ > 0` and any `C > 0` there is a 2-world 3-action model and a
   horizon-4 move `G₂` satisfying `G₂ 0 = G₂ 1 = 0`, monotonicity, AND discrete convexity in `k`
   with `G₂ k b = G₁ k b = 0` on `Lived π 4 fairPrior`, `|G₂ k (post b x o) - G₁ k (post b x o)| ≤ δ`,
   and `|moved G₁ G₂ k b x| ≤ δ / 2` across all 1-step neighbors under every action, yet every
   greedy policy `ρ` for `G₂` loses `C / 2` (and `forgone G₁ ρ 4 fairPrior = C / 2`), unbounded
   by anything observable on the old course.

*Scope limits (honest accounting):*
- **Exact belief updates & Bayesian information-worth selection:** By `Qhat_sub_evpi`, greedy
  action in `G_of_budget U` / `G_priced Γ I` is algebraically
  `argmin_x [instRegret b x + after (min (L * evpi) √(Γ * L * I)) b x]`, which relies on exact
  one-step posterior expectations `after`, exact `evpi (post b x o)`, and a universally valid
  `OneStepBudget U` / `(Γ, I)`.
- **Universal sub-solution premise:** `IsSubsolution` (`Ghat (k + 1) ≤ T_boot Ghat k`) is still a
  universal inequality across all `(k, b)` (dual to `T_boot Ghat ≤ Ghat` in `BootstrappedLearnerError`);
  off-path overestimation from function approximation re-opens failure (as Theorem 5 illustrates).
- **Lookahead depth of `G_iter k`:** Exact `G_iter k` performs `k` belief-tree backups (depth `k + 1`
  with greedy `Qhat`), so clearing a depth-`d` barrier requires `k = d - 1` backups.
Thus these theorems close the value-bound vs executed-policy gap inside exact belief models, not
model-free continuous-control approximation.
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

/-! ## Section 1: Primal Sub-Solution Execution & Closure -/

/-- Monotonicity of `Qhat` in the continuation claim. -/
lemma Qhat_mono {G₁ G₂ : ℕ → Belief Ω → ℝ} {k : ℕ}
    (h : ∀ b', G₁ k b' ≤ G₂ k b') (b : Belief Ω) (x : X) :
    M.Qhat G₁ k b x ≤ M.Qhat G₂ k b x := by
  unfold Qhat
  linarith [M.after_mono h b x]

/-- Monotonicity of `T_boot` in the continuation claim. -/
lemma T_boot_mono {G₁ G₂ : ℕ → Belief Ω → ℝ} {k : ℕ}
    (h : ∀ b', G₁ k b' ≤ G₂ k b') (b : Belief Ω) :
    M.T_boot G₁ k b ≤ M.T_boot G₂ k b := by
  unfold T_boot
  refine sup'_le univ_nonempty _ fun x _ => ?_
  exact (M.Qhat_mono h b x).trans (le_sup' (f := fun x' => M.Qhat G₂ k b x') (mem_univ x))

/-- An anchored Bellman **sub-solution**: exact at end of life (`Ghat 0 = 0`), and every claimed
    learning value is backed by at least one realizable action (`Ghat (k + 1) ≤ T_boot Ghat k`). -/
def IsSubsolution (Ghat : ℕ → Belief Ω → ℝ) : Prop :=
  (∀ b, Ghat 0 b = 0) ∧ (∀ k b, Ghat (k + 1) b ≤ M.T_boot Ghat k b)

/-- **Theorem 1A (Sub-Solution Execution — Zero Procrastination):**
    Every greedy policy `π` for an anchored sub-solution `Ghat` achieves at least `Ghat` everywhere
    with no unseen-path or feature-span assumption. -/
theorem G_pol_ge_of_sub {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat)
    {π : Policy Ω X} (hπ : M.IsGreedyFor Ghat π) :
    ∀ (L : ℕ) (b : Belief Ω), Ghat L b ≤ M.G_pol π L b
  | 0, b => by rw [hsub.1 b, M.G_pol_zero]
  | L + 1, b => by
      rw [M.G_pol_succ]
      calc
        Ghat (L + 1) b ≤ M.T_boot Ghat L b := hsub.2 L b
        _ = M.Qhat Ghat L b (π L b) := (hπ L b).symm
        _ ≤ M.Qhat (M.G_pol π) L b (π L b) := M.Qhat_mono (G_pol_ge_of_sub hsub hπ L) b (π L b)

/-- **One-step Bellman improvement:** at every positive horizon `L + 1`, the executed policy achieves
    at least the backed-up value `T_boot Ghat L b ≥ Ghat (L + 1) b`. -/
theorem G_pol_succ_ge_T_boot_of_sub {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat)
    {π : Policy Ω X} (hπ : M.IsGreedyFor Ghat π) (L : ℕ) (b : Belief Ω) :
    M.T_boot Ghat L b ≤ M.G_pol π (L + 1) b := by
  rw [M.G_pol_succ, ← hπ L b]
  exact M.Qhat_mono (M.G_pol_ge_of_sub hsub hπ L) b (π L b)

/-- Every anchored sub-solution is a valid lower bound on true `G`. -/
theorem G_ge_of_sub {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat)
    (L : ℕ) (b : Belief Ω) : Ghat L b ≤ M.G L b := by
  obtain ⟨π, hπ⟩ := M.exists_greedyPolicy Ghat
  exact (M.G_pol_ge_of_sub hsub hπ L b).trans (M.G_pol_le_G π L b)

/-- Executed return floor for a greedy policy in an anchored sub-solution. -/
theorem V_pol_ge_of_sub {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat)
    {π : Policy Ω X} (hπ : M.IsGreedyFor Ghat π) (L : ℕ) (b : Belief Ω) :
    (L : ℝ) * M.greedyPay b + Ghat L b ≤ M.V_pol π L b := by
  have h := M.G_pol_ge_of_sub hsub hπ L b
  unfold G_pol at h
  linarith

/-- Executed regret ceiling for a greedy policy in an anchored sub-solution. -/
theorem regret_pol_le_of_sub {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat)
    {π : Policy Ω X} (hπ : M.IsGreedyFor Ghat π) (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b ≤ (L : ℝ) * M.evpi b - Ghat L b := by
  have h := M.V_pol_ge_of_sub hsub hπ L b
  unfold regret_pol evpi
  linarith

/-- Executed regret ceiling with 1-step Bellman improvement `T_boot Ghat`. -/
theorem regret_pol_succ_le_of_sub {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat)
    {π : Policy Ω X} (hπ : M.IsGreedyFor Ghat π) (L : ℕ) (b : Belief Ω) :
    M.regret_pol π (L + 1) b ≤ ((L + 1 : ℕ) : ℝ) * M.evpi b - M.T_boot Ghat L b := by
  have h := M.G_pol_succ_ge_T_boot_of_sub hsub hπ L b
  unfold G_pol at h
  unfold regret_pol evpi
  linarith

/-- **Theorem 1B (Pointwise-Max Closure):** combining any two anchored sub-solutions by pointwise
    `max` yields a tighter anchored sub-solution (`max G₁ G₂ ≥ G₁, G₂`) with zero interference. -/
theorem isSubsolution_max {G₁ G₂ : ℕ → Belief Ω → ℝ}
    (h₁ : M.IsSubsolution G₁) (h₂ : M.IsSubsolution G₂) :
    M.IsSubsolution (fun k b => max (G₁ k b) (G₂ k b)) := by
  refine ⟨fun b => by simp [h₁.1 b, h₂.1 b], fun k b => ?_⟩
  refine max_le ?_ ?_
  · exact (h₁.2 k b).trans (M.T_boot_mono (fun b' => le_max_left _ _) b)
  · exact (h₂.2 k b).trans (M.T_boot_mono (fun b' => le_max_right _ _) b)

/-- One-step anchored Bellman backup of any claim `Ghat`. -/
noncomputable def backup (Ghat : ℕ → Belief Ω → ℝ) : ℕ → Belief Ω → ℝ
  | 0, _ => 0
  | k + 1, b => M.T_boot Ghat k b

/-- **Monotone Self-Improvement:** backing up any anchored sub-solution once produces an anchored
    sub-solution `M.backup Ghat ≥ Ghat`. -/
theorem isSubsolution_backup {Ghat : ℕ → Belief Ω → ℝ} (hsub : M.IsSubsolution Ghat) :
    (∀ k b, Ghat k b ≤ M.backup Ghat k b) ∧ M.IsSubsolution (M.backup Ghat) := by
  have hle : ∀ k b, Ghat k b ≤ M.backup Ghat k b := fun k b => by
    cases k with
    | zero => simp [backup, hsub.1 b]
    | succ k => exact hsub.2 k b
  refine ⟨hle, fun _ => rfl, fun k b => ?_⟩
  exact M.T_boot_mono (hle k) b

/-- **Theorem 1C (Horizon-Free Dual Super-Solution → Primal Sub-Solution Bridge):**
    Exact mirror of `BootstrappedLearnerError.dual_subsolution_gives_super`: any horizon-free dual
    super-solution `T_dual Φ̂ ≤ Φ̂` anchored by `Φ̂ b 0 = 0` (with bounded conjugate sets) induces an
    anchored primal sub-solution `IsSubsolution (Ghat_of_dual Φ̂)`, so every greedy policy in
    `Ghat_of_dual Φ̂` achieves `G_pol π L b ≥ Ghat_of_dual Φ̂ L b` without procrastination. -/
theorem dual_supersolution_gives_sub (PhiHat : Belief Ω → ℝ → ℝ≥0∞)
    (h0 : ∀ b, PhiHat b 0 = 0)
    (hsuper : ∀ b y, M.T_dual PhiHat b y ≤ PhiHat b y)
    (hbdd : ∀ k b, BddAbove {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b y ≠ ⊤ ∧
      r = (k : ℝ) * y - (PhiHat b y).toReal}) :
    M.IsSubsolution (Ghat_of_dual PhiHat) := by
  have hne : ∀ (k : ℕ) (b' : Belief Ω),
      {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b' y ≠ ⊤ ∧
        r = (k : ℝ) * y - (PhiHat b' y).toReal}.Nonempty :=
    fun k b' => ⟨0, 0, le_rfl, by simp [h0 b'], by simp [h0 b']⟩
  have hnn : ∀ (k : ℕ) (b' : Belief Ω), 0 ≤ Ghat_of_dual PhiHat k b' := fun k b' =>
    le_csSup (hbdd k b') ⟨0, le_rfl, by simp [h0 b'], by simp [h0 b']⟩
  have hle_Ghat : ∀ (k : ℕ) (b' : Belief Ω) (y : ℝ), PhiHat b' y ≠ ⊤ →
      (k : ℝ) * y - (PhiHat b' y).toReal ≤ Ghat_of_dual PhiHat k b' := by
    intro k b' y hfin
    by_cases hy : 0 ≤ y
    · exact le_csSup (hbdd k b') ⟨y, hy, hfin, rfl⟩
    · push Not at hy
      have h1 : (k : ℝ) * y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg k) hy.le
      have h2 : 0 ≤ (PhiHat b' y).toReal := ENNReal.toReal_nonneg
      linarith [hnn k b']
  refine ⟨fun b => ?_, fun L b => ?_⟩
  · apply le_antisymm _ (hnn 0 b)
    refine csSup_le (hne 0 b) ?_
    rintro _ ⟨y, _, _, rfl⟩
    simp only [Nat.cast_zero, zero_mul, zero_sub]
    linarith [ENNReal.toReal_nonneg (a := PhiHat b y)]
  · refine csSup_le (hne (L + 1) b) ?_
    rintro _ ⟨y, hy_nn, hfin, rfl⟩
    refine le_of_forall_pos_le_add fun δ hδ => ?_
    have hTfin : M.T_dual PhiHat b y ≠ ⊤ := ne_top_of_le_ne_top hfin (hsuper b y)
    have hlt : M.T_dual PhiHat b y < PhiHat b y + ENNReal.ofReal (δ / 2) :=
      (hsuper b y).trans_lt (ENNReal.lt_add_right hfin (by simp [ENNReal.ofReal_eq_zero, not_le.mpr (half_pos hδ)]))
    unfold T_dual at hlt
    obtain ⟨μ, hlt⟩ := iInf_lt_iff.mp hlt
    obtain ⟨yx, hlt⟩ := iInf_lt_iff.mp hlt
    obtain ⟨hμ, hlt⟩ := iInf_lt_iff.mp hlt
    obtain ⟨hsum, hlt⟩ := iInf_lt_iff.mp hlt
    obtain ⟨hy_eq, hμ_lt⟩ := iInf_lt_iff.mp hlt
    have hsum_ne : (∑ x, ENNReal.ofReal (μ x) * M.psiAct PhiHat b x (yx x)) ≠ ⊤ :=
      ne_top_of_lt hμ_lt
    have hpsi_fin : ∀ x, 0 < μ x → M.psiAct PhiHat b x (yx x) ≠ ⊤ := by
      intro x hx
      rw [ENNReal.sum_ne_top] at hsum_ne
      have hmul := hsum_ne x (mem_univ x)
      have hμne : ENNReal.ofReal (μ x) ≠ 0 := by simp [ENNReal.ofReal_eq_zero, not_le.mpr hx]
      intro hxt
      exact hmul (by rw [hxt, ENNReal.mul_top hμne])
    have hex_yo : ∀ x : X, ∃ yo : O → ℝ,
        (∑ o, M.obsProb b x o * yo o = yx x - M.expLearnYield b x) ∧
        (0 < μ x →
          (∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo o)) ≤
            (⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo' o)) +
              ENNReal.ofReal (δ / 2)) := by
      intro x
      by_cases hx : 0 < μ x
      · set infVal :=
          ⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo' o)
        have hinf_ne : infVal ≠ ⊤ := by
          have hp := hpsi_fin x hx
          unfold psiAct at hp
          exact (ENNReal.add_ne_top.mp hp).2
        have hlt_o : infVal < infVal + ENNReal.ofReal (δ / 2) :=
          ENNReal.lt_add_right hinf_ne (by simp [ENNReal.ofReal_eq_zero, not_le.mpr (half_pos hδ)])
        obtain ⟨yo, hyo_lt⟩ := iInf_lt_iff.mp hlt_o
        obtain ⟨hyo_eq, hyo_le⟩ := iInf_lt_iff.mp hyo_lt
        exact ⟨yo, hyo_eq, fun _ => hyo_le.le⟩
      · refine ⟨fun _ => yx x - M.expLearnYield b x, ?_, fun h => (hx h).elim⟩
        rw [← sum_mul, M.obsProb_sum_one, one_mul]
    choose yo hyo_eq hyo_bound using hex_yo
    have htotal :
        ∑ x, ENNReal.ofReal (μ x) * (ENNReal.ofReal (-M.adv b x + max (yx x) 0) +
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo x o)) ≤
        PhiHat b y + ENNReal.ofReal δ := by
      have h1 :
          ∑ x, ENNReal.ofReal (μ x) * (ENNReal.ofReal (-M.adv b x + max (yx x) 0) +
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo x o)) ≤
          (∑ x, ENNReal.ofReal (μ x) * M.psiAct PhiHat b x (yx x)) + ENNReal.ofReal (δ / 2) := by
        have hhalf : ENNReal.ofReal (δ / 2) = ∑ x, ENNReal.ofReal (μ x) * ENNReal.ofReal (δ / 2) := by
          rw [← sum_mul, ← ENNReal.ofReal_sum_of_nonneg (fun x _ => hμ x), hsum, ENNReal.ofReal_one, one_mul]
        rw [hhalf, ← sum_add_distrib]
        refine sum_le_sum fun x _ => ?_
        rw [← mul_add]
        rcases (hμ x).eq_or_lt with h0 | hx
        · simp [← h0]
        · refine mul_le_mul_of_nonneg_left ?_ zero_le
          unfold psiAct
          rw [add_assoc]
          exact add_le_add le_rfl (hyo_bound x hx)
      have h2 : (∑ x, ENNReal.ofReal (μ x) * M.psiAct PhiHat b x (yx x)) + ENNReal.ofReal (δ / 2) ≤
          PhiHat b y + ENNReal.ofReal δ := by
        have hadd : PhiHat b y + ENNReal.ofReal δ =
            (PhiHat b y + ENNReal.ofReal (δ / 2)) + ENNReal.ofReal (δ / 2) := by
          rw [add_assoc, ← ENNReal.ofReal_add (half_pos hδ).le (half_pos hδ).le]
          congr 2; ring
        rw [hadd]
        exact add_le_add hμ_lt.le le_rfl
      exact h1.trans h2
    have hrhs_ne : PhiHat b y + ENNReal.ofReal δ ≠ ⊤ :=
      ENNReal.add_ne_top.mpr ⟨hfin, ENNReal.ofReal_ne_top⟩
    have hlhs_ne : (∑ x, ENNReal.ofReal (μ x) * (ENNReal.ofReal (-M.adv b x + max (yx x) 0) +
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo x o))) ≠ ⊤ :=
      ne_top_of_le_ne_top hrhs_ne htotal
    have hphi_xo_fin : ∀ x o, 0 < μ x → 0 < M.obsProb b x o →
        PhiHat (M.post b x o) (yo x o) ≠ ⊤ := by
      intro x o hx ho
      rw [ENNReal.sum_ne_top] at hlhs_ne
      have hterm := hlhs_ne x (mem_univ x)
      have hμne : ENNReal.ofReal (μ x) ≠ 0 := by simp [ENNReal.ofReal_eq_zero, not_le.mpr hx]
      have hsum_o : (∑ o', ENNReal.ofReal (M.obsProb b x o') * PhiHat (M.post b x o') (yo x o')) ≠ ⊤ := by
        intro htop
        exact hterm (by rw [htop, add_top, ENNReal.mul_top hμne])
      rw [ENNReal.sum_ne_top] at hsum_o
      have hmul := hsum_o o (mem_univ o)
      have hone : ENNReal.ofReal (M.obsProb b x o) ≠ 0 := by
        simp [ENNReal.ofReal_eq_zero, not_le.mpr ho]
      intro htop
      exact hmul (by rw [htop, ENNReal.mul_top hone])
    have htr := ENNReal.toReal_mono hrhs_ne htotal
    rw [ENNReal.toReal_add hfin ENNReal.ofReal_ne_top, ENNReal.toReal_ofReal hδ.le,
      ENNReal.toReal_sum fun x _ => (ENNReal.sum_ne_top.mp hlhs_ne) x (mem_univ x)] at htr
    have htr_lhs :
        ∑ x, μ x * ((-M.adv b x + max (yx x) 0) +
          ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo x o)).toReal) ≤
        (PhiHat b y).toReal + δ := by
      refine (le_of_eq ?_).trans htr
      refine sum_congr rfl fun x _ => ?_
      rcases (hμ x).eq_or_lt with h0 | hx
      · simp [← h0]
      · have hterm_ne := (ENNReal.sum_ne_top.mp hlhs_ne) x (mem_univ x)
        have hμne : ENNReal.ofReal (μ x) ≠ 0 := by simp [ENNReal.ofReal_eq_zero, not_le.mpr hx]
        have hsum_o_ne :
            (∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo x o)) ≠ ⊤ := by
          intro htop; exact hterm_ne (by rw [htop, add_top, ENNReal.mul_top hμne])
        rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (hμ x),
          ENNReal.toReal_add ENNReal.ofReal_ne_top hsum_o_ne,
          ENNReal.toReal_ofReal (by linarith [M.adv_nonpos b x, le_max_right (yx x) (0 : ℝ)]),
          ENNReal.toReal_sum fun o _ => (ENNReal.sum_ne_top.mp hsum_o_ne) o (mem_univ o)]
        congr 1; congr 1
        refine sum_congr rfl fun o _ => ?_
        rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (M.obsProb_nonneg b x o)]
    -- Lower-bound `T_boot (Ghat_of_dual PhiHat) L b` by the `μ`-mixture of `Qhat`
    have hT_ge : ∑ x, μ x * M.Qhat (Ghat_of_dual PhiHat) L b x ≤
        M.T_boot (Ghat_of_dual PhiHat) L b := by
      calc
        ∑ x, μ x * M.Qhat (Ghat_of_dual PhiHat) L b x
            ≤ ∑ x, μ x * M.T_boot (Ghat_of_dual PhiHat) L b :=
              sum_le_sum fun x _ => mul_le_mul_of_nonneg_left
                (M.Qhat_le_T_boot (Ghat_of_dual PhiHat) L b x) (hμ x)
        _ = M.T_boot (Ghat_of_dual PhiHat) L b := by rw [← sum_mul, hsum, one_mul]
    have hQ_ge :
        ∑ x, μ x * (M.adv b x + (L : ℝ) * M.expLearnYield b x +
          ∑ o, M.obsProb b x o * ((L : ℝ) * yo x o - (PhiHat (M.post b x o) (yo x o)).toReal)) ≤
        ∑ x, μ x * M.Qhat (Ghat_of_dual PhiHat) L b x := by
      refine sum_le_sum fun x _ => ?_
      rcases (hμ x).eq_or_lt with h0 | hx
      · simp [← h0]
      · refine mul_le_mul_of_nonneg_left ?_ hx.le
        unfold Qhat after
        have hsum_le : ∑ o, M.obsProb b x o * ((L : ℝ) * yo x o - (PhiHat (M.post b x o) (yo x o)).toReal) ≤
            ∑ o, M.obsProb b x o * Ghat_of_dual PhiHat L (M.post b x o) := by
          refine sum_le_sum fun o _ => ?_
          rcases (M.obsProb_nonneg b x o).eq_or_lt with ho0 | ho
          · simp [← ho0]
          · exact mul_le_mul_of_nonneg_left
              (hle_Ghat L (M.post b x o) (yo x o) (hphi_xo_fin x o hx ho)) ho.le
        linarith
    have halg :
        ∑ x, μ x * (M.adv b x + (L : ℝ) * M.expLearnYield b x +
          ∑ o, M.obsProb b x o * ((L : ℝ) * yo x o - (PhiHat (M.post b x o) (yo x o)).toReal)) =
        ((L + 1 : ℕ) : ℝ) * y -
          ∑ x, μ x * ((-M.adv b x + yx x) +
            ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo x o)).toReal) := by
      have hterm : ∀ x,
          M.adv b x + (L : ℝ) * M.expLearnYield b x +
            ∑ o, M.obsProb b x o * ((L : ℝ) * yo x o - (PhiHat (M.post b x o) (yo x o)).toReal) =
          ((L + 1 : ℕ) : ℝ) * yx x -
            ((-M.adv b x + yx x) + ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo x o)).toReal) := by
        intro x
        have hsp : ∑ o, M.obsProb b x o * ((L : ℝ) * yo x o - (PhiHat (M.post b x o) (yo x o)).toReal) =
            (L : ℝ) * (∑ o, M.obsProb b x o * yo x o) -
              ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo x o)).toReal := by
          simp_rw [mul_sub, sum_sub_distrib, mul_sum]
          congr 1
          exact sum_congr rfl fun o _ => by ring
        rw [hsp, hyo_eq x]
        push_cast; ring
      simp_rw [hterm, mul_sub, sum_sub_distrib]
      congr 1
      rw [← hy_eq, mul_sum]
      exact sum_congr rfl fun x _ => by ring
    have hyx_le :
        ∑ x, μ x * ((-M.adv b x + yx x) +
          ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo x o)).toReal) ≤
        ∑ x, μ x * ((-M.adv b x + max (yx x) 0) +
          ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo x o)).toReal) :=
      sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (by linarith [le_max_left (yx x) (0 : ℝ)]) (hμ x)
    linarith

/-! ## Section 2: Receding-Horizon `k`-Step Self-Bootstrapping (`G_iter`) -/

/-- `k`-step iterated Bellman backup from `0`: values all courses of at most `k` learning steps,
    priced at any remaining horizon `L`. -/
noncomputable def G_iter : ℕ → ℕ → Belief Ω → ℝ
  | 0, _, _ => 0
  | k + 1, L, b => M.backup (G_iter k) L b

lemma G_iter_zero_len (k : ℕ) (b : Belief Ω) : M.G_iter k 0 b = 0 := by
  cases k <;> rfl

lemma G_iter_succ_succ (k L : ℕ) (b : Belief Ω) :
    M.G_iter (k + 1) (L + 1) b = M.T_boot (M.G_iter k) L b := rfl

lemma G_iter_nonneg : ∀ (k L : ℕ) (b : Belief Ω), 0 ≤ M.G_iter k L b
  | 0, _, _ => le_rfl
  | k + 1, 0, _ => le_rfl
  | k + 1, L + 1, b => by
      rw [M.G_iter_succ_succ]
      have hg : 0 ≤ M.Qhat (M.G_iter k) L b (M.greedyAct b) := by
        unfold Qhat adv
        rw [M.meanPay_greedyAct, sub_self, zero_add]
        have h1 : 0 ≤ (L : ℝ) * M.expLearnYield b (M.greedyAct b) :=
          mul_nonneg (Nat.cast_nonneg L) (M.expLearnYield_nonneg b (M.greedyAct b))
        have h2 : 0 ≤ M.after (M.G_iter k L) b (M.greedyAct b) :=
          sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b _ o) (G_iter_nonneg k L _)
        linarith
      exact hg.trans (M.Qhat_le_T_boot (M.G_iter k) L b (M.greedyAct b))

lemma G_iter_le_succ : ∀ (k L : ℕ) (b : Belief Ω), M.G_iter k L b ≤ M.G_iter (k + 1) L b
  | 0, L, b => M.G_iter_nonneg 1 L b
  | k + 1, 0, _ => le_rfl
  | k + 1, L + 1, b => by
      rw [M.G_iter_succ_succ, M.G_iter_succ_succ]
      exact M.T_boot_mono (G_iter_le_succ k L) b

theorem isSubsolution_G_iter (k : ℕ) : M.IsSubsolution (M.G_iter k) :=
  ⟨M.G_iter_zero_len k, fun L b => M.G_iter_le_succ k (L + 1) b⟩

/-- Every `k`-step learning course's horizon-free line lies below `G_iter k` at EVERY `L : ℕ`. -/
theorem courseLine_le_G_iter :
    ∀ (k : ℕ) (c : Course X O), c.Within k → ∀ (L : ℕ) (b : Belief Ω),
      (L : ℝ) * (M.rate c b - M.greedyPay b) - M.cost c b ≤ M.G_iter k L b
  | 0, .stop, _, L, b => by simp [rate, cost, G_iter]
  | 0, .go _ _, hc, _, _ => False.elim hc
  | k + 1, .stop, _, L, b => by
      simp only [rate, cost, sub_self, mul_zero]
      exact M.G_iter_nonneg (k + 1) L b
  | k + 1, .go x next, hc, 0, b => by
      simp only [Nat.cast_zero, zero_mul, zero_sub, G_iter_zero_len]
      linarith [M.cost_nonneg (.go x next) b]
  | k + 1, .go x next, hc, L + 1, b => by
      rw [M.G_iter_succ_succ]
      refine le_trans ?_ (M.Qhat_le_T_boot (M.G_iter k) L b x)
      have hgo := M.line_go x next b L
      have hstep : ((L + 1 : ℕ) : ℝ) * (M.rate (.go x next) b - M.greedyPay b) -
          M.cost (.go x next) b =
          M.adv b x + (L : ℝ) * M.expLearnYield b x +
            ∑ o, M.obsProb b x o *
              ((L : ℝ) * (M.rate (next o) (M.post b x o) - M.greedyPay (M.post b x o)) -
                M.cost (next o) (M.post b x o)) := by
        rw [M.expLearnYield_eq]
        unfold adv
        have hsum : ∑ o, M.obsProb b x o *
            ((L : ℝ) * (M.rate (next o) (M.post b x o) - M.greedyPay (M.post b x o)) -
              M.cost (next o) (M.post b x o)) =
            (∑ o, M.obsProb b x o * ((L : ℝ) * M.rate (next o) (M.post b x o) -
              M.cost (next o) (M.post b x o))) -
            (L : ℝ) * ∑ o, M.obsProb b x o * M.greedyPay (M.post b x o) := by
          rw [mul_sum, ← sum_sub_distrib]
          exact sum_congr rfl fun o _ => by ring
        rw [hsum]
        have hcast : ((L + 1 : ℕ) : ℝ) * M.rate (.go x next) b - M.cost (.go x next) b =
            M.meanPay b x + ∑ o, M.obsProb b x o *
              ((L : ℝ) * M.rate (next o) (M.post b x o) - M.cost (next o) (M.post b x o)) := hgo
        push_cast at hcast ⊢
        linarith
      rw [hstep]
      unfold Qhat after
      have hsum_le : ∑ o, M.obsProb b x o *
          ((L : ℝ) * (M.rate (next o) (M.post b x o) - M.greedyPay (M.post b x o)) -
            M.cost (next o) (M.post b x o)) ≤
          ∑ o, M.obsProb b x o * M.G_iter k L (M.post b x o) :=
        sum_le_sum fun o _ =>
          mul_le_mul_of_nonneg_left (courseLine_le_G_iter k (next o) (hc o) L (M.post b x o))
            (M.obsProb_nonneg b x o)
      linarith

/-- **Theorem 2 (Receding-Horizon `k`-Step Short-to-Long Execution):**
    `G_iter k` performs `k` backups of `T_boot` from `0`, and acting greedily on `Qhat (G_iter k)`
    adds one further backup (depth `k + 1` in total, hence exact Bayes optimality at `L = k + 1`
    and the trivial `L * evpi` bound at `k = 0`). Executing ANY greedy policy `π` for `G_iter k`
    receding-horizon achieves the exact `ShortStretch` regret bound for all `L ≥ k + 1`. -/
theorem receding_horizon_regret_le (k : ℕ) {π : Policy Ω X} (hπ : M.IsGreedyFor (M.G_iter k) π)
    (L : ℕ) (hL : k + 1 ≤ L) (b : Belief Ω) :
    M.regret_pol π L b ≤ ((L : ℝ) / ((k + 1 : ℕ) : ℝ)) * M.bayesRegret (k + 1) b ∧
    M.regret_pol π L b ≤ ((L : ℝ) / ((k + 1 : ℕ) : ℝ)) * M.bayesRegret L b := by
  obtain ⟨L', rfl⟩ : ∃ L', L = L' + 1 := ⟨L - 1, by omega⟩
  have h1 := M.regret_pol_succ_le_of_sub (M.isSubsolution_G_iter k) hπ L' b
  rw [← M.G_iter_succ_succ] at h1
  obtain ⟨c, hc, hrk, hrL⟩ := M.short_stretch_regret (k + 1) (L' + 1) (by omega) hL b
  have hline := M.courseLine_le_G_iter (k + 1) c hc (L' + 1) b
  have hcr : ((L' + 1 : ℕ) : ℝ) * M.evpi b - M.G_iter (k + 1) (L' + 1) b ≤
      M.courseRegret c (L' + 1) b := by
    unfold evpi courseRegret
    linarith
  exact ⟨(h1.trans hcr).trans hrk, (h1.trans hcr).trans hrL⟩

/-! ## Section 3: Concrete Depth-2 Wake-Up Witness on `TwoLooks.body` -/

section TwoLooksWakeUp

/-- On `TwoLooks.body`, where `G_iter 0 = TwoLooks.none = 0` gets stuck forever and loses at least
    `L/8 - 9/4`, just **ONE** backup `G_iter 1 = T_boot 0` guarantees executed return at least
    `L/8 - 9/4` for every `L : ℕ` (trivial `≤ 0` for `L ≤ 18`, strictly positive with linear slope
    `1/8` for `L ≥ 19`), and strictly forces `π (L + 1) fairPrior = true` for all `L ≥ 19`
    (remaining horizon `L + 2 ≥ 21`). -/
theorem twoLooks_one_backup_wakes_up {π : Policy Bool Bool}
    (hπ : TwoLooks.body.IsGreedyFor (TwoLooks.body.G_iter 1) π) :
    (∀ L : ℕ, (L : ℝ) / 8 - 9 / 4 ≤ TwoLooks.body.V_pol π (L + 2) fairPrior) ∧
    (∀ L : ℕ, 19 ≤ L → π (L + 1) fairPrior = true) := by
  have hG1_once : ∀ L : ℕ, -(1 / 2 : ℝ) + (L : ℝ) / 4 ≤
      TwoLooks.body.G_iter 1 (L + 1) (TwoLooks.once true) := by
    intro L
    rw [TwoLooks.body.G_iter_succ_succ]
    refine le_trans ?_ (TwoLooks.body.Qhat_le_T_boot (TwoLooks.body.G_iter 0) L
      (TwoLooks.once true) true)
    have ho : TwoLooks.body.obsProb (TwoLooks.once true) true true = 5 / 8 := by
      rw [TwoLooks.obs_try, TwoLooks.once_p, TwoLooks.once_p]; norm_num
    have hp : TwoLooks.body.meanPay (TwoLooks.once true) true = -(1 / 2) := by
      rw [TwoLooks.pay_try, TwoLooks.once_p, TwoLooks.once_p]; norm_num
    have hp2 : TwoLooks.body.meanPay
        (TwoLooks.body.post (TwoLooks.once true) true true) true = 2 / 5 := by
      have hne : TwoLooks.body.obsProb (TwoLooks.once true) true true ≠ 0 := by rw [ho]; norm_num
      rw [TwoLooks.pay_try, TwoLooks.post_try _ true true hne, TwoLooks.post_try _ true false hne,
        ho, TwoLooks.once_p, TwoLooks.once_p]
      norm_num
    have hgp2 : (2 / 5 : ℝ) ≤
        TwoLooks.body.greedyPay (TwoLooks.body.post (TwoLooks.once true) true true) := by
      rw [← hp2]
      exact TwoLooks.body.meanPay_le_greedyPay _ true
    have hyield : (1 / 4 : ℝ) ≤ TwoLooks.body.expLearnYield (TwoLooks.once true) true := by
      rw [TwoLooks.body.expLearnYield_eq, Fintype.sum_bool, ho, TwoLooks.greedy_once true]
      have hnn := mul_nonneg (TwoLooks.body.obsProb_nonneg (TwoLooks.once true) true false)
        (TwoLooks.greedy_nonneg (TwoLooks.body.post (TwoLooks.once true) true false))
      linarith
    have haft0 : TwoLooks.body.after (TwoLooks.body.G_iter 0 L) (TwoLooks.once true) true = 0 := by
      simp [after, G_iter]
    have hadv : TwoLooks.body.adv (TwoLooks.once true) true = -(1 / 2) := by
      unfold adv; rw [hp, TwoLooks.greedy_once true]; ring
    unfold Qhat
    rw [hadv, haft0]
    have hLnn : (0 : ℝ) ≤ L := Nat.cast_nonneg L
    nlinarith
  have hQ_true : ∀ L : ℕ, (L : ℝ) / 8 - 9 / 4 ≤
      TwoLooks.body.Qhat (TwoLooks.body.G_iter 1) (L + 1) fairPrior true := by
    intro L
    have hyield : TwoLooks.body.expLearnYield fairPrior true = 0 := by
      rw [TwoLooks.body.expLearnYield_eq, Fintype.sum_bool]
      have h1 := TwoLooks.greedy_once true
      have h2 := TwoLooks.greedy_once false
      simp only [TwoLooks.once] at h1 h2
      simp [h1, h2, TwoLooks.greedy_fair]
    have hadv : TwoLooks.body.adv fairPrior true = -2 := by
      unfold adv; rw [TwoLooks.pay_try, TwoLooks.greedy_fair]; norm_num [fairPrior]
    have haft : (1 / 2 : ℝ) * (-(1 / 2 : ℝ) + (L : ℝ) / 4) ≤
        TwoLooks.body.after (TwoLooks.body.G_iter 1 (L + 1)) fairPrior true := by
      unfold after
      rw [Fintype.sum_bool, TwoLooks.obs_fair true, TwoLooks.obs_fair false]
      have h1 := hG1_once L
      have h2 := TwoLooks.body.G_iter_nonneg 1 (L + 1) (TwoLooks.body.post fairPrior true false)
      change (1 / 2 : ℝ) * (-(1 / 2 : ℝ) + (L : ℝ) / 4) ≤
        (1 / 2 : ℝ) * TwoLooks.body.G_iter 1 (L + 1) (TwoLooks.once true) +
        (1 / 2 : ℝ) * TwoLooks.body.G_iter 1 (L + 1) (TwoLooks.body.post fairPrior true false)
      linarith
    unfold Qhat
    rw [hadv, hyield]
    linarith
  have hG1_fair : ∀ L : ℕ, TwoLooks.body.G_iter 1 (L + 1) fairPrior = 0 := fun L => by
    rw [TwoLooks.body.G_iter_succ_succ]
    exact TwoLooks.T_fair L
  have hQ_false : ∀ L : ℕ,
      TwoLooks.body.Qhat (TwoLooks.body.G_iter 1) (L + 1) fairPrior false = 0 := fun L => by
    have hyield : TwoLooks.body.expLearnYield fairPrior false = 0 := by
      rw [TwoLooks.body.expLearnYield_eq, Fintype.sum_bool]
      simp [TwoLooks.obs_hold, TwoLooks.post_hold]
    unfold Qhat adv
    rw [TwoLooks.pay_hold, TwoLooks.greedy_fair, hyield, TwoLooks.after_hold, hG1_fair L]
    ring
  refine ⟨fun L => ?_, fun L hL => ?_⟩
  · have hsub := TwoLooks.body.G_pol_succ_ge_T_boot_of_sub
      (TwoLooks.body.isSubsolution_G_iter 1) hπ (L + 1) fairPrior
    unfold G_pol at hsub
    rw [TwoLooks.greedy_fair, mul_zero, sub_zero] at hsub
    have hq := TwoLooks.body.Qhat_le_T_boot (TwoLooks.body.G_iter 1) (L + 1) fairPrior true
    linarith [hQ_true L]
  · by_contra hne
    have hf : π (L + 1) fairPrior = false := Bool.eq_false_iff.mpr hne
    have hgreed := hπ (L + 1) fairPrior
    rw [hf, hQ_false L] at hgreed
    have hq := TwoLooks.body.Qhat_le_T_boot (TwoLooks.body.G_iter 1) (L + 1) fairPrior true
    have hL' : (19 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
    linarith [hQ_true L]

end TwoLooksWakeUp

/-! ## Section 4: Universal Budget-to-Policy Compiler (`OneStepBudget` → Executed Greedy Policy) -/

/-- Exact identity relating `Qhat` on `L * evpi - R` to instantaneous regret + future regret `R`. -/
lemma Qhat_sub_evpi (R : ℕ → Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) (x : X) :
    M.Qhat (fun k c => (k : ℝ) * M.evpi c - R k c) L b x =
      ((L + 1 : ℕ) : ℝ) * M.evpi b - (M.instRegret b x + M.after (R L) b x) := by
  unfold Qhat after
  have hsum : ∑ o, M.obsProb b x o * ((L : ℝ) * M.evpi (M.post b x o) - R L (M.post b x o)) =
      (L : ℝ) * (∑ o, M.obsProb b x o * M.evpi (M.post b x o)) -
        ∑ o, M.obsProb b x o * R L (M.post b x o) := by
    simp_rw [mul_sub, sum_sub_distrib]
    congr 1
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by ring
  rw [hsum, M.evpi_after_eq b x, M.instRegret_eq_evpi_sub_adv b x]
  push_cast
  ring

/-- Primal regret-ceiling conjugate induced by any `U : Belief Ω → ℝ → ℝ≥0∞`, capped at `L * evpi`. -/
noncomputable def R_of_budget (U : Belief Ω → ℝ → ℝ≥0∞) (L : ℕ) (b : Belief Ω) : ℝ :=
  (min (ENNReal.ofReal ((L : ℝ) * M.evpi b))
    (⨅ (ε : ℝ) (_ : 0 ≤ ε), U b ε + ENNReal.ofReal ((L : ℝ) * ε))).toReal

/-- Primal learning-value lower bound `G_of_budget U L b = L * evpi b - R_of_budget U L b`. -/
noncomputable def G_of_budget (U : Belief Ω → ℝ → ℝ≥0∞) (L : ℕ) (b : Belief Ω) : ℝ :=
  (L : ℝ) * M.evpi b - M.R_of_budget U L b

lemma R_of_budget_nonneg (U : Belief Ω → ℝ → ℝ≥0∞) (L : ℕ) (b : Belief Ω) :
    0 ≤ M.R_of_budget U L b := ENNReal.toReal_nonneg

lemma R_of_budget_le_evpi (U : Belief Ω → ℝ → ℝ≥0∞) (L : ℕ) (b : Belief Ω) :
    M.R_of_budget U L b ≤ (L : ℝ) * M.evpi b := by
  unfold R_of_budget
  have hle : min (ENNReal.ofReal ((L : ℝ) * M.evpi b))
      (⨅ (ε : ℝ) (_ : 0 ≤ ε), U b ε + ENNReal.ofReal ((L : ℝ) * ε)) ≤
      ENNReal.ofReal ((L : ℝ) * M.evpi b) := min_le_left _ _
  have htr := ENNReal.toReal_mono ENNReal.ofReal_ne_top hle
  rwa [ENNReal.toReal_ofReal (mul_nonneg (Nat.cast_nonneg L) (M.evpi_nonneg b))] at htr

lemma ofReal_R_of_budget_le (U : Belief Ω → ℝ → ℝ≥0∞) (L : ℕ) (b : Belief Ω)
    {ε : ℝ} (hε : 0 ≤ ε) :
    ENNReal.ofReal (M.R_of_budget U L b) ≤ U b ε + ENNReal.ofReal ((L : ℝ) * ε) := by
  unfold R_of_budget
  have hne : min (ENNReal.ofReal ((L : ℝ) * M.evpi b))
      (⨅ (ε' : ℝ) (_ : 0 ≤ ε'), U b ε' + ENNReal.ofReal ((L : ℝ) * ε')) ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.ofReal_ne_top (min_le_left _ _)
  rw [ENNReal.ofReal_toReal hne]
  exact (min_le_right _ _).trans (iInf_le_of_le ε (iInf_le_of_le hε le_rfl))

lemma G_of_budget_zero (U : Belief Ω → ℝ → ℝ≥0∞) (b : Belief Ω) :
    M.G_of_budget U 0 b = 0 := by
  unfold G_of_budget R_of_budget
  simp

private lemma ofReal_sum_le_sub {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    ENNReal.ofReal (∑ i ∈ s, f i) ≤ ∑ i ∈ s, ENNReal.ofReal (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      exact ENNReal.ofReal_add_le.trans (add_le_add le_rfl ih)

/-- **Theorem 4A (Every `OneStepBudget` Compiles to an Anchored Primal Sub-Solution):** -/
theorem isSubsolution_G_of_budget {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U) :
    M.IsSubsolution (M.G_of_budget U) := by
  refine ⟨M.G_of_budget_zero U, fun L b => ?_⟩
  let f : X → ℝ := fun x => M.instRegret b x + M.after (M.R_of_budget U L) b x
  obtain ⟨xstar, _, hxstar⟩ := exists_mem_eq_inf' univ_nonempty f
  set m : ℝ := univ.inf' univ_nonempty f
  have hm_nn : 0 ≤ m := by
    rw [hxstar]
    exact add_nonneg (M.instRegret_nonneg b xstar)
      (sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b xstar o) (M.R_of_budget_nonneg U L _))
  have hm_le_evpi : ENNReal.ofReal m ≤ ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * M.evpi b) := by
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : m ≤ f (M.greedyAct b) := inf'_le f (mem_univ (M.greedyAct b))
    have h2 : M.after (M.R_of_budget U L) b (M.greedyAct b) ≤ (L : ℝ) * M.evpi b := by
      have hmono := M.after_mono (M.R_of_budget_le_evpi U L) b (M.greedyAct b)
      have hev : M.after (fun c => (L : ℝ) * M.evpi c) b (M.greedyAct b) =
          (L : ℝ) * (M.evpi b - M.expLearnYield b (M.greedyAct b)) := by
        unfold after
        rw [← M.evpi_after_eq b (M.greedyAct b), mul_sum]
        exact sum_congr rfl fun o _ => by ring
      rw [hev] at hmono
      have hnn := mul_nonneg (Nat.cast_nonneg L) (M.expLearnYield_nonneg b (M.greedyAct b))
      linarith
    have hinst := M.instRegret_greedyAct b
    dsimp only [f] at h1
    push_cast
    linarith
  have hm_le_inf : ENNReal.ofReal m ≤
      ⨅ (ε : ℝ) (_ : 0 ≤ ε), U b ε + ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * ε) := by
    refine le_iInf fun ε => le_iInf fun hε => ?_
    have hstep : ENNReal.ofReal m ≤ M.stepBudgetInf U b ε + ENNReal.ofReal ((L : ℝ) * ε) := by
      unfold stepBudgetInf
      rw [ENNReal.iInf_add]
      refine le_iInf fun q => ?_; rw [ENNReal.iInf_add]
      refine le_iInf fun ε' => ?_; rw [ENNReal.iInf_add]
      refine le_iInf fun hq => ?_; rw [ENNReal.iInf_add]
      refine le_iInf fun hq1 => ?_; rw [ENNReal.iInf_add]
      refine le_iInf fun hε' => ?_; rw [ENNReal.iInf_add]
      refine le_iInf fun hcons => ?_
      have hmix : m ≤ (∑ x, q x * M.instRegret b x) +
          ∑ x, q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o) := by
        calc
          m = (∑ x, q x) * m := by rw [hq1, one_mul]
          _ = ∑ x, q x * m := sum_mul _ _ _
          _ ≤ ∑ x, q x * f x :=
                sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (inf'_le f (mem_univ x)) (hq x)
          _ = (∑ x, q x * M.instRegret b x) +
                ∑ x, q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o) := by
                simp only [f, after, mul_add, sum_add_distrib]
      have hfut :
          ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o)) ≤
            (∑ x, ENNReal.ofReal (q x) *
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
            ENNReal.ofReal ((L : ℝ) * ε) := by
        have h1 :
            ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o)) ≤
            ∑ x, ENNReal.ofReal (q x) *
              ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                ENNReal.ofReal (M.R_of_budget U L (M.post b x o)) := by
          calc
            _ ≤ ∑ x, ENNReal.ofReal (q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o)) :=
                  ofReal_sum_le_sub univ _
            _ = ∑ x, ENNReal.ofReal (q x) *
                  ENNReal.ofReal (∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o)) :=
                  sum_congr rfl fun x _ => ENNReal.ofReal_mul (hq x)
            _ ≤ ∑ x, ENNReal.ofReal (q x) *
                  ∑ o, ENNReal.ofReal (M.obsProb b x o * M.R_of_budget U L (M.post b x o)) := by
                  gcongr with x; exact ofReal_sum_le_sub univ _
            _ = ∑ x, ENNReal.ofReal (q x) *
                  ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                    ENNReal.ofReal (M.R_of_budget U L (M.post b x o)) := by
                  refine sum_congr rfl fun x _ => ?_
                  congr 1
                  exact sum_congr rfl fun o _ => ENNReal.ofReal_mul (M.obsProb_nonneg b x o)
        have h2 :
            ∑ x, ENNReal.ofReal (q x) *
              ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                ENNReal.ofReal (M.R_of_budget U L (M.post b x o)) ≤
            (∑ x, ENNReal.ofReal (q x) *
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
            (∑ x, ENNReal.ofReal (q x) *
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal ((L : ℝ) * ε' x o)) := by
          rw [← sum_add_distrib]
          refine sum_le_sum fun x _ => ?_
          rw [← mul_add, ← sum_add_distrib]
          gcongr with o
          rw [← mul_add]
          gcongr
          exact M.ofReal_R_of_budget_le U L (M.post b x o) (hε' x o)
        have h3 :
            ∑ x, ENNReal.ofReal (q x) *
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal ((L : ℝ) * ε' x o) =
            ENNReal.ofReal ((L : ℝ) * ε) := by
          have hinner : ∀ x,
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal ((L : ℝ) * ε' x o) =
              ENNReal.ofReal (∑ o, M.obsProb b x o * ((L : ℝ) * ε' x o)) := fun x => by
            rw [ENNReal.ofReal_sum_of_nonneg fun o _ =>
              mul_nonneg (M.obsProb_nonneg b x o) (mul_nonneg (Nat.cast_nonneg L) (hε' x o))]
            exact sum_congr rfl fun o _ => (ENNReal.ofReal_mul (M.obsProb_nonneg b x o)).symm
          simp_rw [hinner]
          have houter :
              ∑ x, ENNReal.ofReal (q x) *
                ENNReal.ofReal (∑ o, M.obsProb b x o * ((L : ℝ) * ε' x o)) =
              ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * ((L : ℝ) * ε' x o)) := by
            rw [ENNReal.ofReal_sum_of_nonneg fun x _ =>
              mul_nonneg (hq x) (sum_nonneg fun o _ =>
                mul_nonneg (M.obsProb_nonneg b x o) (mul_nonneg (Nat.cast_nonneg L) (hε' x o)))]
            exact sum_congr rfl fun x _ => (ENNReal.ofReal_mul (hq x)).symm
          rw [houter]
          congr 1
          have hL : ∑ x, q x * ∑ o, M.obsProb b x o * ((L : ℝ) * ε' x o) =
              (L : ℝ) * (∑ x, q x * ∑ o, M.obsProb b x o * ε' x o) := by
            rw [mul_sum]
            refine sum_congr rfl fun x _ => ?_
            rw [mul_sum, mul_sum, mul_sum]
            exact sum_congr rfl fun o _ => by ring
          rw [hL, hcons]
        exact h1.trans (h2.trans (by rw [h3]))
      calc
        ENNReal.ofReal m
            ≤ ENNReal.ofReal ((∑ x, q x * M.instRegret b x) +
                ∑ x, q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o)) :=
              ENNReal.ofReal_le_ofReal hmix
        _ ≤ ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
              ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.R_of_budget U L (M.post b x o)) :=
              ENNReal.ofReal_add_le
        _ ≤ (ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
              ∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
              ENNReal.ofReal ((L : ℝ) * ε) := by
              rw [add_assoc]
              exact add_le_add le_rfl hfut
    calc
      ENNReal.ofReal m ≤ M.stepBudgetInf U b ε + ENNReal.ofReal ((L : ℝ) * ε) := hstep
      _ ≤ (U b ε + ENNReal.ofReal ε) + ENNReal.ofReal ((L : ℝ) * ε) :=
            add_le_add (hU b ε hε) le_rfl
      _ = U b ε + (ENNReal.ofReal ε + ENNReal.ofReal ((L : ℝ) * ε)) := add_assoc _ _ _
      _ = U b ε + ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * ε) := by
            rw [← ENNReal.ofReal_add hε (mul_nonneg (Nat.cast_nonneg L) hε)]
            congr 2; push_cast; ring
  have hm_le_R : m ≤ M.R_of_budget U (L + 1) b := by
    have hmin : ENNReal.ofReal m ≤ min (ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * M.evpi b))
        (⨅ (ε : ℝ) (_ : 0 ≤ ε), U b ε + ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * ε)) :=
      le_min hm_le_evpi hm_le_inf
    have hne : min (ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * M.evpi b))
        (⨅ (ε : ℝ) (_ : 0 ≤ ε), U b ε + ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * ε)) ≠ ⊤ :=
      ne_top_of_le_ne_top ENNReal.ofReal_ne_top (min_le_left _ _)
    have htr := ENNReal.toReal_mono hne hmin
    rwa [ENNReal.toReal_ofReal hm_nn] at htr
  have hQ_eq : M.Qhat (M.G_of_budget U) L b xstar =
      ((L + 1 : ℕ) : ℝ) * M.evpi b - m := by
    have h1 := M.Qhat_sub_evpi (M.R_of_budget U) L b xstar
    change M.Qhat (M.G_of_budget U) L b xstar =
      ((L + 1 : ℕ) : ℝ) * M.evpi b - f xstar at h1
    rw [h1, ← hxstar]
  calc
    M.G_of_budget U (L + 1) b = ((L + 1 : ℕ) : ℝ) * M.evpi b - M.R_of_budget U (L + 1) b := rfl
    _ ≤ ((L + 1 : ℕ) : ℝ) * M.evpi b - m := by linarith
    _ = M.Qhat (M.G_of_budget U) L b xstar := hQ_eq.symm
    _ ≤ M.T_boot (M.G_of_budget U) L b := M.Qhat_le_T_boot (M.G_of_budget U) L b xstar

/-- **Theorem 4B (Universal Budget-to-Policy Execution Theorem):**
    For ANY `OneStepBudget U`, ANY deterministic greedy policy `π` in `G_of_budget U` achieves
    the exact same regret bound `ofReal (regret_pol π L b) ≤ U b ε + ofReal (L * ε)` at every
    `L, b, ε ≥ 0` — turning value-only proof budgets into executed greedy learners. -/
theorem executed_regret_le_of_oneStepBudget {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U)
    {π : Policy Ω X} (hπ : M.IsGreedyFor (M.G_of_budget U) π)
    (L : ℕ) (b : Belief Ω) {ε : ℝ} (hε : 0 ≤ ε) :
    ENNReal.ofReal (M.regret_pol π L b) ≤ U b ε + ENNReal.ofReal ((L : ℝ) * ε) := by
  have h1 := M.regret_pol_le_of_sub (M.isSubsolution_G_of_budget hU) hπ L b
  have h2 : M.regret_pol π L b ≤ M.R_of_budget U L b := by
    unfold G_of_budget at h1; linarith
  exact (ENNReal.ofReal_le_ofReal h2).trans (M.ofReal_R_of_budget_le U L b hε)

/-- Any `Billed ε₀ U₀` hypothesis automatically implies `0 ≤ ε₀` (by evaluating at a Dirac belief). -/
lemma billed_eps_nonneg {ε₀ : ℝ} {U₀ : Belief Ω → ℝ} (h : M.Billed ε₀ U₀) : 0 ≤ ε₀ := by
  obtain ⟨ω₀⟩ := (inferInstance : Nonempty Ω)
  obtain ⟨x₀⟩ := (inferInstance : Nonempty X)
  let δb : Belief Ω :=
    { p := fun ω => if ω = ω₀ then 1 else 0
      nonneg := fun ω => by split_ifs <;> norm_num
      sum_one := by simp }
  have hmean : M.meanPay δb x₀ = M.pay ω₀ x₀ := by
    unfold meanPay; simp [δb]
  have hobs : ∀ o, M.obsProb δb x₀ o = M.lik ω₀ x₀ o := fun o => by
    unfold obsProb; simp [δb]
  have hpost_eq : ∀ o, M.obsProb δb x₀ o ≠ 0 → M.post δb x₀ o = δb := fun o ho => by
    ext ω
    simp only [post, ho, ↓reduceDIte, δb]
    by_cases hω : ω = ω₀
    · subst hω
      simp only [↓reduceIte, one_mul]
      rw [hobs o]
      exact div_self (by rwa [← hobs o])
    · simp [hω]
  have haft : M.after U₀ δb x₀ = U₀ δb := by
    unfold after
    have hterm : ∀ o, M.obsProb δb x₀ o * U₀ (M.post δb x₀ o) = M.obsProb δb x₀ o * U₀ δb := fun o => by
      by_cases ho : M.obsProb δb x₀ o = 0
      · simp [ho]
      · rw [hpost_eq o ho]
    simp_rw [hterm, ← sum_mul, M.obsProb_sum_one, one_mul]
  have hb := h δb ω₀ x₀ (by simp [δb])
  linarith

/-- Explicit closed-form sub-solution induced by `SurpriseBill.Billed ε₀ U₀`:
    `G_billed ε₀ U₀ L b = max 0 (L * evpi b - (U₀ b + L * ε₀))`. -/
noncomputable def G_billed (ε₀ : ℝ) (U₀ : Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) : ℝ :=
  max 0 ((L : ℝ) * M.evpi b - (U₀ b + (L : ℝ) * ε₀))

/-- Exact closed-form evaluation `G_of_budget (U_of_billed ε₀ U₀) = G_billed ε₀ U₀`. -/
theorem G_of_budget_billed_eq {ε₀ : ℝ} {U₀ : Belief Ω → ℝ}
    (hε₀ : 0 ≤ ε₀) (hU₀ : ∀ b, 0 ≤ U₀ b) (L : ℕ) (b : Belief Ω) :
    M.G_of_budget (U_of_billed ε₀ U₀) L b = M.G_billed ε₀ U₀ L b := by
  have hinf : (⨅ (ε : ℝ) (_ : 0 ≤ ε), U_of_billed ε₀ U₀ b ε + ENNReal.ofReal ((L : ℝ) * ε)) =
      ENNReal.ofReal (U₀ b + (L : ℝ) * ε₀) := by
    apply le_antisymm
    · refine iInf_le_of_le ε₀ (iInf_le_of_le hε₀ ?_)
      simp only [U_of_billed, le_rfl, ↓reduceIte]
      rw [ENNReal.ofReal_add (hU₀ b) (mul_nonneg (Nat.cast_nonneg L) hε₀)]
    · refine le_iInf fun ε => le_iInf fun hε => ?_
      unfold U_of_billed
      split_ifs with hle
      · rw [ENNReal.ofReal_add (hU₀ b) (mul_nonneg (Nat.cast_nonneg L) hε₀)]
        gcongr
      · rw [top_add]; exact le_top
  unfold G_of_budget R_of_budget G_billed
  rw [hinf]
  rcases le_total ((L : ℝ) * M.evpi b) (U₀ b + (L : ℝ) * ε₀) with hle | hle
  · rw [min_eq_left (ENNReal.ofReal_le_ofReal hle),
      ENNReal.toReal_ofReal (mul_nonneg (Nat.cast_nonneg L) (M.evpi_nonneg b)),
      sub_self, max_eq_left (by linarith)]
  · rw [min_eq_right (ENNReal.ofReal_le_ofReal hle),
      ENNReal.toReal_ofReal (add_nonneg (hU₀ b) (mul_nonneg (Nat.cast_nonneg L) hε₀)),
      max_eq_right (by linarith)]

/-- **Corollary 4C (Deterministic Greedy Execution of `SurpriseBill.Billed` — Item 17):**
    Any `Billed ε₀ U₀` potential yields an explicit closed-form anchored sub-solution
    `G_billed ε₀ U₀ L b = max 0 (L * evpi b - (U₀ b + L * ε₀))` whose deterministic greedy
    policy `π` achieves `regret_pol π L b ≤ U₀ b + L * ε₀` at every `L` and `b`
    (with `0 ≤ ε₀` derived automatically from `Billed`). -/
theorem executed_regret_le_of_billed {ε₀ : ℝ} {U₀ : Belief Ω → ℝ}
    (hU₀ : ∀ b, 0 ≤ U₀ b) (h : M.Billed ε₀ U₀)
    {π : Policy Ω X} (hπ : M.IsGreedyFor (M.G_billed ε₀ U₀) π)
    (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b ≤ U₀ b + (L : ℝ) * ε₀ := by
  have hε₀ : 0 ≤ ε₀ := M.billed_eps_nonneg h
  have heq : M.G_of_budget (U_of_billed ε₀ U₀) = M.G_billed ε₀ U₀ :=
    funext fun k => funext fun c => M.G_of_budget_billed_eq hε₀ hU₀ k c
  have hsub : M.IsSubsolution (M.G_billed ε₀ U₀) := by
    rw [← heq]; exact M.isSubsolution_G_of_budget (M.oneStepBudget_of_billed hU₀ h)
  have hreg := M.regret_pol_le_of_sub hsub hπ L b
  unfold G_billed at hreg
  have hge : (L : ℝ) * M.evpi b - (U₀ b + (L : ℝ) * ε₀) ≤
      max 0 ((L : ℝ) * M.evpi b - (U₀ b + (L : ℝ) * ε₀)) := le_max_right _ _
  linarith

/-- Explicit closed-form sub-solution induced by `CreditSharing.Priced Γ I`:
    `G_priced Γ I L b = max 0 (L * evpi b - √(Γ * L * I b))`. -/
noncomputable def G_priced (Γ : ℝ) (I : Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) : ℝ :=
  max 0 ((L : ℝ) * M.evpi b - Real.sqrt (Γ * (L : ℝ) * I b))

/-- Exact closed-form evaluation of `G_of_budget (U_shrinking Γ I) = G_priced Γ I`. -/
theorem G_of_budget_shrinking_eq {Γ : ℝ} {I : Belief Ω → ℝ}
    (hΓ : 0 ≤ Γ) (hI : ∀ b, 0 ≤ I b) (L : ℕ) (b : Belief Ω) :
    M.G_of_budget (U_shrinking Γ I) L b = M.G_priced Γ I L b := by
  have hinf : (⨅ (ε : ℝ) (_ : 0 ≤ ε), U_shrinking Γ I b ε + ENNReal.ofReal ((L : ℝ) * ε)) =
      ENNReal.ofReal (Real.sqrt (Γ * (L : ℝ) * I b)) := by
    apply le_antisymm
    · rcases eq_or_lt_of_le (Nat.zero_le L) with rfl | hL
      · simp only [Nat.cast_zero, mul_zero, zero_mul, Real.sqrt_zero, ENNReal.ofReal_zero, add_zero]
        refine ENNReal.le_of_forall_pos_le_add fun δ hδ _ => ?_
        rw [zero_add]
        have hδpos : (0 : ℝ) < (δ : ℝ) := by exact_mod_cast hδ
        set ε : ℝ := (Γ * I b + 1) / (4 * (δ : ℝ))
        have hε : 0 < ε := div_pos (by nlinarith [mul_nonneg hΓ (hI b)]) (by positivity)
        refine iInf_le_of_le ε (iInf_le_of_le hε.le ?_)
        simp only [U_shrinking, hε, ↓reduceIte]
        have hle : Γ * I b / (4 * ε) ≤ (δ : ℝ) := by
          rw [div_le_iff₀ (by positivity)]
          have hmul : 4 * ε = (Γ * I b + 1) / (δ : ℝ) := by
            unfold ε; field_simp [hδpos.ne']
          rw [hmul, mul_div_cancel₀ _ hδpos.ne']
          linarith
        exact (ENNReal.ofReal_le_ofReal hle).trans (by simp)
      · have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr hL
        rcases eq_or_lt_of_le (mul_nonneg hΓ (hI b)) with h0 | hpos
        · have hzero : Γ * (L : ℝ) * I b = 0 := by
            have : Γ * (L : ℝ) * I b = (L : ℝ) * (Γ * I b) := by ring
            rw [this, ← h0, mul_zero]
          rw [hzero, Real.sqrt_zero, ENNReal.ofReal_zero]
          refine ENNReal.le_of_forall_pos_le_add fun δ hδ _ => ?_
          rw [zero_add]
          have hδpos : (0 : ℝ) < (δ : ℝ) := by exact_mod_cast hδ
          set ε : ℝ := (δ : ℝ) / (2 * (L : ℝ))
          have hε : 0 < ε := div_pos hδpos (by positivity)
          refine iInf_le_of_le ε (iInf_le_of_le hε.le ?_)
          simp only [U_shrinking, hε, ↓reduceIte, ← h0, zero_div, ENNReal.ofReal_zero, zero_add]
          have hle : (L : ℝ) * ε ≤ (δ : ℝ) := by
            unfold ε; field_simp [hLpos.ne']; linarith
          exact (ENNReal.ofReal_le_ofReal hle).trans (by simp)
        · set ε : ℝ := Real.sqrt (Γ * I b / (4 * (L : ℝ)))
          have hε : 0 < ε := Real.sqrt_pos.mpr (div_pos hpos (by positivity))
          refine iInf_le_of_le ε (iInf_le_of_le hε.le ?_)
          simp only [U_shrinking, hε, ↓reduceIte]
          rw [← ENNReal.ofReal_add (div_nonneg hpos.le (by positivity)) (by positivity)]
          refine ENNReal.ofReal_le_ofReal ?_
          have hε_sq : ε ^ 2 = Γ * I b / (4 * (L : ℝ)) :=
            Real.sq_sqrt (div_nonneg hpos.le (by positivity))
          have h4 : 4 * (L : ℝ) * ε ^ 2 = Γ * I b := by
            rw [hε_sq]; field_simp [hLpos.ne']
          have hterm1 : Γ * I b / (4 * ε) = (L : ℝ) * ε := by
            rw [div_eq_iff (by positivity)]; nlinarith
          have h2 : 2 * ((L : ℝ) * ε) = Real.sqrt (Γ * (L : ℝ) * I b) := by
            apply (sq_eq_sq₀ (by positivity) (Real.sqrt_nonneg _)).mp
            have hprod_nn : 0 ≤ Γ * (L : ℝ) * I b := by
              have : Γ * (L : ℝ) * I b = (L : ℝ) * (Γ * I b) := by ring
              rw [this]; exact mul_nonneg hLpos.le hpos.le
            rw [Real.sq_sqrt hprod_nn]
            nlinarith
          linarith
    · refine le_iInf fun ε => le_iInf fun hε => ?_
      unfold U_shrinking
      split_ifs with hpos
      · rw [← ENNReal.ofReal_add (div_nonneg (mul_nonneg hΓ (hI b)) (by positivity))
          (mul_nonneg (Nat.cast_nonneg L) hpos.le)]
        refine ENNReal.ofReal_le_ofReal ?_
        have h1 : 0 ≤ (Real.sqrt (Γ * I b / (4 * ε)) - Real.sqrt ((L : ℝ) * ε)) ^ 2 := sq_nonneg _
        have hsq1 : Real.sqrt (Γ * I b / (4 * ε)) ^ 2 = Γ * I b / (4 * ε) :=
          Real.sq_sqrt (div_nonneg (mul_nonneg hΓ (hI b)) (by positivity))
        have hsq2 : Real.sqrt ((L : ℝ) * ε) ^ 2 = (L : ℝ) * ε :=
          Real.sq_sqrt (mul_nonneg (Nat.cast_nonneg L) hpos.le)
        have hprod_nn : 0 ≤ Γ * (L : ℝ) * I b := by
          have : Γ * (L : ℝ) * I b = (L : ℝ) * (Γ * I b) := by ring
          rw [this]; exact mul_nonneg (Nat.cast_nonneg L) (mul_nonneg hΓ (hI b))
        have hprod : Real.sqrt (Γ * I b / (4 * ε)) * Real.sqrt ((L : ℝ) * ε) =
            Real.sqrt (Γ * (L : ℝ) * I b) / 2 := by
          rw [← Real.sqrt_mul (div_nonneg (mul_nonneg hΓ (hI b)) (by positivity))]
          have heq : (Γ * I b / (4 * ε)) * ((L : ℝ) * ε) = (Γ * (L : ℝ) * I b) / 4 := by
            field_simp [hpos.ne']
          rw [heq, Real.sqrt_div hprod_nn, show Real.sqrt 4 = 2 by norm_num]
        nlinarith
      · rw [top_add]; exact le_top
  unfold G_of_budget R_of_budget G_priced
  rw [hinf]
  rcases le_total ((L : ℝ) * M.evpi b) (Real.sqrt (Γ * (L : ℝ) * I b)) with hle | hle
  · rw [min_eq_left (ENNReal.ofReal_le_ofReal hle),
      ENNReal.toReal_ofReal (mul_nonneg (Nat.cast_nonneg L) (M.evpi_nonneg b)),
      sub_self, max_eq_left (by linarith)]
  · rw [min_eq_right (ENNReal.ofReal_le_ofReal hle),
      ENNReal.toReal_ofReal (Real.sqrt_nonneg _), max_eq_right (by linarith)]

/-- **Corollary 4D (Deterministic Greedy Execution of `CreditSharing.Priced` — Item 14):**
    Any shrinking-odds potential `M.Priced Γ I` yields an explicit closed-form anchored sub-solution
    `G_priced Γ I L b = max 0 (L * evpi b - √(Γ * L * I b))` whose deterministic greedy policy `π`
    achieves executed regret `regret_pol π L b ≤ √(Γ * L * I b)` at every `L` and `b`. -/
theorem executed_regret_le_of_priced {Γ : ℝ} {I : Belief Ω → ℝ}
    (hΓ : 0 ≤ Γ) (hI : ∀ b, 0 ≤ I b) (h : M.Priced Γ I)
    {π : Policy Ω X} (hπ : M.IsGreedyFor (M.G_priced Γ I) π)
    (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b ≤ Real.sqrt (Γ * (L : ℝ) * I b) := by
  have heq : M.G_of_budget (U_shrinking Γ I) = M.G_priced Γ I :=
    funext fun k => funext fun c => M.G_of_budget_shrinking_eq hΓ hI k c
  have hsub : M.IsSubsolution (M.G_priced Γ I) := by
    rw [← heq]; exact M.isSubsolution_G_of_budget (M.oneStepBudget_of_priced hΓ hI h)
  have hreg := M.regret_pol_le_of_sub hsub hπ L b
  unfold G_priced at hreg
  have hge : (L : ℝ) * M.evpi b - Real.sqrt (Γ * (L : ℝ) * I b) ≤
      max 0 ((L : ℝ) * M.evpi b - Real.sqrt (Γ * (L : ℝ) * I b)) := le_max_right _ _
  linarith

/-! ## Section 5: Counterexample to Bounding `MovedClaims` from the Old Course's Rows -/

section MovedCounterexample

/-- Two-world, three-action model parameterized by burn cost `C > 0`:
    - `0` (`stay`): pay `0`, no observation (`lik = 1_{o=false}`).
    - `1` (`step`): pay `0`, `3/4`-accurate observation (`fairPrior ↦ p ∈ {3/4, 1/4}`).
    - `2` (`burn`): pay `-C`, `7/8`-accurate observation (`fairPrior ↦ p ∈ {7/8, 1/8}`,
      `once true (p=3/4) ↦ p = 21/22 > 9/10` with prob `11/16`). -/
noncomputable def burnBody (C : ℝ) : EpisodicBayesModel Bool (Fin 3) Bool where
  pay _ x := if x = 2 then -C else 0
  lik ω x o :=
    if x = 0 then (if o = false then 1 else 0)
    else if x = 1 then (if o = ω then 3 / 4 else 1 / 4)
    else (if o = ω then 7 / 8 else 1 / 8)
  lik_nonneg ω x o := by fin_cases x <;> split_ifs <;> norm_num
  lik_sum ω x := by fin_cases x <;> cases ω <;> simp <;> norm_num

private lemma burn_pay_le_zero {C : ℝ} (hC : 0 < C) (ω : Bool) (x : Fin 3) :
    (burnBody C).pay ω x ≤ 0 := by
  fin_cases x
  · simp [burnBody]
  · simp [burnBody]
  · simp [burnBody]; linarith

private lemma burn_meanPay_zero (C : ℝ) (b : Belief Bool) :
    (burnBody C).meanPay b 0 = 0 := by simp [meanPay, burnBody]

private lemma burn_meanPay_one (C : ℝ) (b : Belief Bool) :
    (burnBody C).meanPay b 1 = 0 := by simp [meanPay, burnBody]

private lemma burn_meanPay_two (C : ℝ) (b : Belief Bool) :
    (burnBody C).meanPay b 2 = -C := by
  have h1 : b.p true + b.p false = 1 := by simpa [Fintype.sum_bool] using b.sum_one
  simp [meanPay, burnBody]
  calc
    -(b.p false * C) + -(b.p true * C) = -(b.p true + b.p false) * C := by ring
    _ = -C := by rw [h1]; ring

private lemma burn_greedyPay {C : ℝ} (hC : 0 < C) (b : Belief Bool) :
    (burnBody C).greedyPay b = 0 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    fin_cases x
    · exact (burn_meanPay_zero C b).le
    · exact (burn_meanPay_one C b).le
    · show (burnBody C).meanPay b 2 ≤ 0; rw [burn_meanPay_two]; linarith
  · rw [← burn_meanPay_zero C b]; exact (burnBody C).meanPay_le_greedyPay b 0

private lemma burn_bestWorldPay {C : ℝ} (hC : 0 < C) (b : Belief Bool) :
    (burnBody C).bestWorldPay b = 0 := by
  unfold bestWorldPay
  have hsup : ∀ ω : Bool,
      (univ.sup' univ_nonempty fun x : Fin 3 => (burnBody C).pay ω x) = 0 := fun ω => by
    apply le_antisymm
    · exact sup'_le univ_nonempty _ fun x _ => burn_pay_le_zero hC ω x
    · have h0 : (burnBody C).pay ω 0 = 0 := by simp [burnBody]
      rw [← h0]; exact le_sup' (f := fun x : Fin 3 => (burnBody C).pay ω x) (mem_univ 0)
  simp [hsup]

private lemma burn_G_zero {C : ℝ} (hC : 0 < C) (k : ℕ) (b : Belief Bool) :
    (burnBody C).G k b = 0 := by
  apply le_antisymm _ ((burnBody C).learningValue_nonneg k b)
  have hreg := (burnBody C).bayesRegret_nonneg k b
  unfold bayesRegret at hreg
  unfold G
  rw [burn_bestWorldPay hC b] at hreg
  rw [burn_greedyPay hC b]
  linarith

private lemma burn_expLearnYield_zero {C : ℝ} (hC : 0 < C) (b : Belief Bool) (x : Fin 3) :
    (burnBody C).expLearnYield b x = 0 := by
  rw [(burnBody C).expLearnYield_eq]
  simp [burn_greedyPay hC]

private lemma burn_obs_zero (C : ℝ) (b : Belief Bool) (o : Bool) :
    (burnBody C).obsProb b 0 o = if o = false then 1 else 0 := by
  have h1 : b.p true + b.p false = 1 := by simpa [Fintype.sum_bool] using b.sum_one
  cases o <;> simp [obsProb, burnBody, h1]

private lemma burn_post_zero (C : ℝ) (b : Belief Bool) :
    (burnBody C).post b 0 false = b := by
  have h : (burnBody C).obsProb b 0 false = 1 := by simp [burn_obs_zero]
  unfold post
  rw [dite_eq_right (by rw [h]; norm_num)]
  cases b
  simp only [h, div_one]
  simp [burnBody]

private lemma burn_after_zero (C : ℝ) (f : Belief Bool → ℝ) (b : Belief Bool) :
    (burnBody C).after f b 0 = f b := by
  simp [after, burn_obs_zero, burn_post_zero]

private lemma burn_obs_one (C : ℝ) (b : Belief Bool) (o : Bool) :
    (burnBody C).obsProb b 1 o =
      if o then (3 / 4) * b.p true + (1 / 4) * b.p false
      else (1 / 4) * b.p true + (3 / 4) * b.p false := by
  cases o <;> simp [obsProb, burnBody] <;> ring

private lemma burn_obs_two (C : ℝ) (b : Belief Bool) (o : Bool) :
    (burnBody C).obsProb b 2 o =
      if o then (7 / 8) * b.p true + (1 / 8) * b.p false
      else (1 / 8) * b.p true + (7 / 8) * b.p false := by
  cases o <;> simp [obsProb, burnBody] <;> ring

private lemma burn_post_p_true_one (C : ℝ) (b : Belief Bool) (o : Bool)
    (h : (burnBody C).obsProb b 1 o ≠ 0) :
    ((burnBody C).post b 1 o).p true =
      b.p true * (if o then 3 / 4 else 1 / 4) / (burnBody C).obsProb b 1 o := by
  unfold post; rw [dite_eq_right h]; cases o <;> simp [burnBody]

private lemma burn_post_p_true_two (C : ℝ) (b : Belief Bool) (o : Bool)
    (h : (burnBody C).obsProb b 2 o ≠ 0) :
    ((burnBody C).post b 2 o).p true =
      b.p true * (if o then 7 / 8 else 1 / 8) / (burnBody C).obsProb b 2 o := by
  unfold post; rw [dite_eq_right h]; cases o <;> simp [burnBody]

/-- **Theorem 5 (Counterexample to Bounding `MovedClaims` from the Old Course's Rows):**
    Even when `G₁ = G` is exact everywhere (`T_boot G₁ - G₁ = 0`, so every coverage/span premise
    of `MovedClaims` holds vacuously with `θ = 0`), for ANY `δ > 0` and ANY `C > 0` there is a
    horizon-4 perturbation `G₂` satisfying ALL structural properties of true `G`:
    - `G₂ 0 b = 0` and `G₂ 1 b = 0` everywhere,
    - monotone non-decreasing AND discrete-convex in horizon `k` at every belief `b`,
    - `G₂ k b = G₁ k b = 0` on the old policy `π`'s entire lived course `Lived π 4 fairPrior`, and
      on every 1-step neighbor `post b x o` under EVERY action `x : Fin 3`,
      `|G₂ k (post b x o) - G₁ k (post b x o)| ≤ δ` and `|moved G₁ G₂ k b x| ≤ δ / 2`,
    - YET every greedy policy `ρ` for `G₂` suffers `V_pol π 4 fairPrior - V_pol ρ 4 fairPrior = C / 2`
      and `forgone G₁ ρ 4 fairPrior = C / 2` — completely unbounded by anything on the old course. -/
theorem moved_small_on_lived_loses_arbitrarily {δ C : ℝ} (hδ : 0 < δ) (hC : 0 < C) :
    let M := burnBody C
    let G₁ : ℕ → Belief Bool → ℝ := M.G
    let π : Policy Bool (Fin 3) := fun _ _ => 0
    ∃ G₂ : ℕ → Belief Bool → ℝ,
      (∀ b, G₂ 0 b = 0 ∧ G₂ 1 b = 0) ∧
      (∀ b k₁ k₂, k₁ ≤ k₂ → G₂ k₁ b ≤ G₂ k₂ b) ∧
      (∀ b k, G₂ (k + 1) b - G₂ k b ≤ G₂ (k + 2) b - G₂ (k + 1) b) ∧
      (∀ k b, M.T_boot G₁ k b - G₁ (k + 1) b = 0) ∧
      M.IsGreedyFor G₁ π ∧
      (∀ k b x o, (k, b) ∈ M.Lived π 4 fairPrior →
        G₂ k b = 0 ∧
        |G₂ k (M.post b x o) - G₁ k (M.post b x o)| ≤ δ ∧
        |M.moved G₁ G₂ k b x| ≤ δ / 2) ∧
      (∀ ρ : Policy Bool (Fin 3), M.IsGreedyFor G₂ ρ →
        M.V_pol π 4 fairPrior - M.V_pol ρ 4 fairPrior = C / 2 ∧
        M.forgone G₁ ρ 4 fairPrior = C / 2) := by
  intro M G₁ π
  let G₂ : ℕ → Belief Bool → ℝ := fun k b =>
    if (9 / 10 : ℝ) < b.p true then ((k - 1 : ℕ) : ℝ) * (2 * C + 2)
    else if b.p true = 3 / 4 then ((k - 2 : ℕ) : ℝ) * δ
    else 0
  have hG1_eq : ∀ k b, G₁ k b = 0 := fun k b => burn_G_zero hC k b
  have hQ1 : ∀ k b x, M.Qhat G₁ k b x = if x = 2 then -C else 0 := fun k b x => by
    unfold Qhat adv
    rw [burn_greedyPay hC b, burn_expLearnYield_zero hC b x]
    have haft : M.after (G₁ k) b x = 0 := by simp [after, hG1_eq]
    rw [haft]
    fin_cases x
    · change (burnBody C).meanPay b 0 - 0 + (k : ℝ) * 0 + 0 = _; rw [burn_meanPay_zero]; simp
    · change (burnBody C).meanPay b 1 - 0 + (k : ℝ) * 0 + 0 = _; rw [burn_meanPay_one]; simp
    · change (burnBody C).meanPay b 2 - 0 + (k : ℝ) * 0 + 0 = _; rw [burn_meanPay_two]; simp
  have hT1 : ∀ k b, M.T_boot G₁ k b = 0 := fun k b => by
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      rw [hQ1]; split_ifs <;> linarith
    · have h0 := M.Qhat_le_T_boot G₁ k b 0
      rw [hQ1] at h0; simpa using h0
  have hπ_greed : M.IsGreedyFor G₁ π := fun k b => by
    simp [π, hQ1, hT1]
  have hlived_all : ∀ n k b, (k, b) ∈ M.Lived π n fairPrior → k < n ∧ b = fairPrior := by
    intro n
    induction n with
    | zero => intro k b h; simp [Lived] at h
    | succ n ih =>
        intro k b hmem
        simp only [Lived, Set.mem_union, Set.mem_singleton_iff, Set.mem_iUnion,
          Set.mem_ofPred_eq] at hmem
        rcases hmem with h1 | ⟨o1, ho1, hmem1⟩
        · exact ⟨by rw [(Prod.mk.inj h1).1]; omega, (Prod.mk.inj h1).2⟩
        · have ho1f : o1 = false := by
            by_contra hne
            dsimp only [M, π] at ho1
            rw [burn_obs_zero] at ho1
            simp [hne] at ho1
          have hpost : M.post fairPrior (π n fairPrior) o1 = fairPrior := by
            rw [ho1f]; exact burn_post_zero C fairPrior
          rw [hpost] at hmem1
          obtain ⟨hk, hb⟩ := ih k b hmem1
          exact ⟨by omega, hb⟩
  have hlived_fair : ∀ k b, (k, b) ∈ M.Lived π 4 fairPrior → k < 4 ∧ b = fairPrior := hlived_all 4
  -- Exact 1-step posteriors from `fairPrior`
  have hobs1_fair : ∀ o : Bool, M.obsProb fairPrior 1 o = 1 / 2 := fun o => by
    dsimp only [M]; rw [burn_obs_one]; cases o <;> norm_num [fairPrior]
  have hobs2_fair : ∀ o : Bool, M.obsProb fairPrior 2 o = 1 / 2 := fun o => by
    dsimp only [M]; rw [burn_obs_two]; cases o <;> norm_num [fairPrior]
  have hp1_fair : ∀ o : Bool, (M.post fairPrior 1 o).p true = if o then 3 / 4 else 1 / 4 := fun o => by
    dsimp only [M]; rw [burn_post_p_true_one C fairPrior o (by simpa [M] using (by rw [hobs1_fair]; norm_num : M.obsProb fairPrior 1 o ≠ 0))]
    have h1 := hobs1_fair o; dsimp only [M] at h1; rw [h1]
    cases o <;> norm_num [fairPrior]
  have hp2_fair : ∀ o : Bool, (M.post fairPrior 2 o).p true = if o then 7 / 8 else 1 / 8 := fun o => by
    dsimp only [M]; rw [burn_post_p_true_two C fairPrior o (by simpa [M] using (by rw [hobs2_fair]; norm_num : M.obsProb fairPrior 2 o ≠ 0))]
    have h2 := hobs2_fair o; dsimp only [M] at h2; rw [h2]
    cases o <;> norm_num [fairPrior]
  have hpost0_fair : ∀ o : Bool, M.post fairPrior 0 o = fairPrior := fun o => by
    dsimp only [M]
    cases o
    · exact burn_post_zero C fairPrior
    · have h0 : (burnBody C).obsProb fairPrior 0 true = 0 := by simp [burn_obs_zero]
      simp [post, h0]
  have hG2_fair_step : ∀ (k : ℕ) (x : Fin 3) (o : Bool),
      G₂ k (M.post fairPrior x o) = if x = 1 ∧ o = true then ((k - 2 : ℕ) : ℝ) * δ else 0 := fun k x o => by
    dsimp only [G₂]
    fin_cases x
    · change (if (9 / 10 : ℝ) < (M.post fairPrior 0 o).p true then _ else
        if (M.post fairPrior 0 o).p true = 3 / 4 then _ else 0) = _
      rw [hpost0_fair]; norm_num [fairPrior]
    · change (if (9 / 10 : ℝ) < (M.post fairPrior 1 o).p true then _ else
        if (M.post fairPrior 1 o).p true = 3 / 4 then _ else 0) = _
      rw [hp1_fair]; cases o <;> norm_num
    · change (if (9 / 10 : ℝ) < (M.post fairPrior 2 o).p true then _ else
        if (M.post fairPrior 2 o).p true = 3 / 4 then _ else 0) = _
      rw [hp2_fair]; cases o <;> norm_num
  have hmoved_fair : ∀ (k : ℕ) (x : Fin 3),
      M.moved G₁ G₂ k fairPrior x = if x = 1 then ((k - 2 : ℕ) : ℝ) * (δ / 2) else 0 := fun k x => by
    unfold moved after
    simp_rw [hG1_eq, sub_zero, hG2_fair_step]
    fin_cases x
    · simp
    · change ∑ o : Bool, M.obsProb fairPrior 1 o *
          (if (1 : Fin 3) = 1 ∧ o = true then ((k - 2 : ℕ) : ℝ) * δ else 0) =
        if (1 : Fin 3) = 1 then ((k - 2 : ℕ) : ℝ) * (δ / 2) else 0
      rw [Fintype.sum_bool, hobs1_fair true]; simp; ring
    · simp
  refine ⟨G₂, ?_, ?_, ?_, fun k b => by rw [hT1, hG1_eq, sub_self], hπ_greed, ?_, ?_⟩
  · -- `G₂ 0 b = 0 ∧ G₂ 1 b = 0` everywhere
    intro b; simp [G₂]
  · -- Monotone in `k` at every belief `b`
    intro b k₁ k₂ hle
    dsimp only [G₂]
    split_ifs
    · exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (Nat.sub_le_sub_right hle 1)) (by linarith)
    · exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (Nat.sub_le_sub_right hle 2)) hδ.le
    · exact le_rfl
  · -- Discrete-convex in `k` at every belief `b`
    intro b k
    dsimp only [G₂]
    split_ifs
    · have hinc : (((k + 1 - 1 : ℕ) : ℝ) - ((k - 1 : ℕ) : ℝ)) ≤
          (((k + 2 - 1 : ℕ) : ℝ) - ((k + 1 - 1 : ℕ) : ℝ)) := by
        cases k with
        | zero => simp
        | succ n => simp; norm_num
      nlinarith
    · have hinc : (((k + 1 - 2 : ℕ) : ℝ) - ((k - 2 : ℕ) : ℝ)) ≤
          (((k + 2 - 2 : ℕ) : ℝ) - ((k + 1 - 2 : ℕ) : ℝ)) := by
        cases k with
        | zero => simp
        | succ k' => cases k' <;> simp
      nlinarith
    · norm_num
  · -- Zero on `Lived π 4 fairPrior`, `≤ δ` on all 1-step neighbors, `|moved| ≤ δ / 2`
    intro k b x o hmem
    obtain ⟨hk, hb⟩ := hlived_fair k b hmem
    subst hb
    have hkm2 : ((k - 2 : ℕ) : ℝ) ≤ 1 := by
      have : k - 2 ≤ 1 := by omega
      exact_mod_cast this
    have hkm2_nn : (0 : ℝ) ≤ ((k - 2 : ℕ) : ℝ) := Nat.cast_nonneg _
    refine ⟨by simp [G₂, fairPrior]; norm_num, ?_, ?_⟩
    · rw [hG1_eq, sub_zero, hG2_fair_step]
      split_ifs
      · rw [abs_of_nonneg (mul_nonneg hkm2_nn hδ.le)]; nlinarith
      · simp [hδ.le]
    · rw [hmoved_fair]
      split_ifs
      · rw [abs_of_nonneg (mul_nonneg hkm2_nn (half_pos hδ).le)]; nlinarith
      · simp [(half_pos hδ).le]
  · -- Executed policy `ρ` loses `C / 2` and `forgone G₁ ρ 4 fairPrior = C / 2`
    intro ρ hρ
    -- Step 1 (`k = 3`, `fairPrior`): `ρ 3 fairPrior = 1`
    have hQ3_fair : ∀ x : Fin 3, M.Qhat G₂ 3 fairPrior x =
        if x = 1 then δ / 2 else if x = 2 then -C else 0 := fun x => by
      have hsub := M.Qhat_sub_Qhat G₂ G₁ 3 fairPrior x
      have hmv := hmoved_fair 3 x
      unfold moved at hmv
      rw [hQ1] at hsub
      fin_cases x <;> simp at hmv hsub ⊢ <;> linarith
    have hT3_fair : M.T_boot G₂ 3 fairPrior = δ / 2 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        rw [hQ3_fair]; split_ifs <;> linarith
      · have h1 := M.Qhat_le_T_boot G₂ 3 fairPrior 1
        rw [hQ3_fair] at h1; simpa using h1
    have hρ3 : ρ 3 fairPrior = 1 := by
      have hgr := hρ 3 fairPrior
      rw [hQ3_fair, hT3_fair] at hgr
      generalize ha : ρ 3 fairPrior = a at hgr ⊢
      fin_cases a
      · simp at hgr; linarith
      · rfl
      · simp at hgr; linarith
    -- Step 2 (`k = 2`, `b_t = post fairPrior 1 true`, `p = 3/4`): `ρ 2 b_t = 2`
    let b_t : Belief Bool := M.post fairPrior 1 true
    let b_f : Belief Bool := M.post fairPrior 1 false
    have hbt_t : b_t.p true = 3 / 4 := by simpa [b_t] using hp1_fair true
    have hbt_f : b_t.p false = 1 / 4 := by
      have hsum := b_t.sum_one; rw [Fintype.sum_bool, hbt_t] at hsum; linarith
    have hbf_t : b_f.p true = 1 / 4 := by simpa [b_f] using hp1_fair false
    have hbf_f : b_f.p false = 3 / 4 := by
      have hsum := b_f.sum_one; rw [Fintype.sum_bool, hbf_t] at hsum; linarith
    have hQ2_bt_0 : M.Qhat G₂ 2 b_t 0 = 0 := by
      have hsub := M.Qhat_sub_Qhat G₂ G₁ 2 b_t 0
      rw [hQ1] at hsub
      simp only [show (0 : Fin 3) ≠ 2 by decide, ↓reduceIte, sub_zero] at hsub
      have haft : M.after (fun c => G₂ 2 c - G₁ 2 c) b_t 0 = 0 := by
        dsimp only [M]
        rw [burn_after_zero, hG1_eq, sub_zero]
        simp only [G₂, hbt_t, Nat.sub_self, Nat.cast_zero, zero_mul]
        norm_num
      linarith
    have hQ2_bt_1 : M.Qhat G₂ 2 b_t 1 = 0 := by
      have hsub := M.Qhat_sub_Qhat G₂ G₁ 2 b_t 1
      rw [hQ1] at hsub
      simp only [show (1 : Fin 3) ≠ 2 by decide, ↓reduceIte, sub_zero] at hsub
      have ho_t : M.obsProb b_t 1 true = 5 / 8 := by dsimp only [M]; rw [burn_obs_one, hbt_t, hbt_f]; norm_num
      have ho_f : M.obsProb b_t 1 false = 3 / 8 := by dsimp only [M]; rw [burn_obs_one, hbt_t, hbt_f]; norm_num
      have hp_t : (M.post b_t 1 true).p true = 9 / 10 := by
        dsimp only [M] at ho_t ⊢
        rw [burn_post_p_true_one C b_t true (by rw [ho_t]; norm_num), hbt_t, ho_t]; norm_num
      have hp_f : (M.post b_t 1 false).p true = 1 / 2 := by
        dsimp only [M] at ho_f ⊢
        rw [burn_post_p_true_one C b_t false (by rw [ho_f]; norm_num), hbt_t, ho_f]; norm_num
      have haft : M.after (fun c => G₂ 2 c - G₁ 2 c) b_t 1 = 0 := by
        unfold after
        rw [Fintype.sum_bool]
        simp only [hG1_eq, sub_zero, G₂, hp_t, hp_f, Nat.sub_self, Nat.cast_zero, zero_mul]
        norm_num
      linarith
    have hQ2_bt_2 : M.Qhat G₂ 2 b_t 2 = (3 / 8 : ℝ) * C + 11 / 8 := by
      have hsub := M.Qhat_sub_Qhat G₂ G₁ 2 b_t 2
      rw [hQ1] at hsub
      simp only [↓reduceIte] at hsub
      have ho_t : M.obsProb b_t 2 true = 11 / 16 := by dsimp only [M]; rw [burn_obs_two, hbt_t, hbt_f]; norm_num
      have ho_f : M.obsProb b_t 2 false = 5 / 16 := by dsimp only [M]; rw [burn_obs_two, hbt_t, hbt_f]; norm_num
      have hp_t : (M.post b_t 2 true).p true = 21 / 22 := by
        dsimp only [M] at ho_t ⊢
        rw [burn_post_p_true_two C b_t true (by rw [ho_t]; norm_num), hbt_t, ho_t]; norm_num
      have hp_f : (M.post b_t 2 false).p true = 3 / 10 := by
        dsimp only [M] at ho_f ⊢
        rw [burn_post_p_true_two C b_t false (by rw [ho_f]; norm_num), hbt_t, ho_f]; norm_num
      have haft : M.after (fun c => G₂ 2 c - G₁ 2 c) b_t 2 = (11 / 16 : ℝ) * (2 * C + 2) := by
        unfold after
        rw [Fintype.sum_bool, ho_t, ho_f]
        simp only [hG1_eq, sub_zero, G₂, hp_t, hp_f]
        have hgt1 : (9 / 10 : ℝ) < 21 / 22 := by norm_num
        have hngt2 : ¬((9 / 10 : ℝ) < 3 / 10) := by norm_num
        have hneq2 : (3 / 10 : ℝ) ≠ 3 / 4 := by norm_num
        simp only [hgt1, hngt2, hneq2, ↓reduceIte]
        ring
      linarith
    have hρ2_bt : ρ 2 b_t = 2 := by
      have hgr := hρ 2 b_t
      have h2le := M.Qhat_le_T_boot G₂ 2 b_t 2
      generalize ha : ρ 2 b_t = a at hgr ⊢
      fin_cases a
      · change M.Qhat G₂ 2 b_t 0 = M.T_boot G₂ 2 b_t at hgr
        rw [hQ2_bt_0] at hgr; linarith
      · change M.Qhat G₂ 2 b_t 1 = M.T_boot G₂ 2 b_t at hgr
        rw [hQ2_bt_1] at hgr; linarith
      · rfl
    -- At `k = 2`, `b_f` (`p = 1/4`): every 1-step posterior has `p ≤ 7/10 ≤ 9/10`, so `ρ 2 b_f ≠ 2`
    have hQ2_bf_0 : M.Qhat G₂ 2 b_f 0 = 0 := by
      have hsub := M.Qhat_sub_Qhat G₂ G₁ 2 b_f 0
      rw [hQ1] at hsub
      simp only [show (0 : Fin 3) ≠ 2 by decide, ↓reduceIte, sub_zero] at hsub
      have haft : M.after (fun c => G₂ 2 c - G₁ 2 c) b_f 0 = 0 := by
        dsimp only [M]
        rw [burn_after_zero, hG1_eq, sub_zero]
        simp only [G₂, hbf_t, Nat.sub_self, Nat.cast_zero, zero_mul]
        norm_num
      linarith
    have hQ2_bf_2 : M.Qhat G₂ 2 b_f 2 = -C := by
      have hsub := M.Qhat_sub_Qhat G₂ G₁ 2 b_f 2
      rw [hQ1] at hsub
      simp only [↓reduceIte] at hsub
      have ho_t : M.obsProb b_f 2 true = 5 / 16 := by dsimp only [M]; rw [burn_obs_two, hbf_t, hbf_f]; norm_num
      have ho_f : M.obsProb b_f 2 false = 11 / 16 := by dsimp only [M]; rw [burn_obs_two, hbf_t, hbf_f]; norm_num
      have hp_t : (M.post b_f 2 true).p true = 7 / 10 := by
        dsimp only [M] at ho_t ⊢
        rw [burn_post_p_true_two C b_f true (by rw [ho_t]; norm_num), hbf_t, ho_t]; norm_num
      have hp_f : (M.post b_f 2 false).p true = 1 / 22 := by
        dsimp only [M] at ho_f ⊢
        rw [burn_post_p_true_two C b_f false (by rw [ho_f]; norm_num), hbf_t, ho_f]; norm_num
      have haft : M.after (fun c => G₂ 2 c - G₁ 2 c) b_f 2 = 0 := by
        unfold after
        rw [Fintype.sum_bool]
        simp only [hG1_eq, sub_zero, G₂, hp_t, hp_f, Nat.sub_self, Nat.cast_zero, zero_mul]
        norm_num
      linarith
    have hρ2_bf_ne2 : ρ 2 b_f ≠ 2 := by
      intro h2
      have hgr := hρ 2 b_f
      have h0le := M.Qhat_le_T_boot G₂ 2 b_f 0
      rw [h2, hQ2_bf_2] at hgr
      linarith
    -- Steps 3 & 4 (`k = 1` and `k = 0`, any `b`): `G₂ 1 = G₂ 0 = 0`, so `ρ k b ≠ 2` (earns `0`)
    have hρ_le1_ne2 : ∀ k ≤ 1, ∀ b : Belief Bool, ρ k b ≠ 2 := fun k hk b h2 => by
      have hgr := hρ k b
      have h0le := M.Qhat_le_T_boot G₂ k b 0
      have hG2_k : ∀ c, G₂ k c = 0 := fun c => by
        dsimp only [G₂]
        have h1 : k - 1 = 0 := by omega
        have h2' : k - 2 = 0 := by omega
        simp [h1, h2']
      have hq : ∀ x, M.Qhat G₂ k b x = if x = 2 then -C else 0 := fun x => by
        have hsub := M.Qhat_sub_Qhat G₂ G₁ k b x
        have haft : M.after (fun c => G₂ k c - G₁ k c) b x = 0 := by
          simp [after, hG2_k, hG1_eq]
        rw [hQ1] at hsub
        linarith
      rw [h2, hq 2] at hgr
      simp only [↓reduceIte] at hgr
      rw [hq 0] at h0le
      simp at h0le
      linarith
    have hV_ρ_1 : ∀ b : Belief Bool, M.V_pol ρ 1 b = 0 := fun b => by
      simp only [V_pol, after, mul_zero, sum_const_zero, add_zero]
      have hne := hρ_le1_ne2 0 (by omega) b
      generalize ha : ρ 0 b = a at hne ⊢
      fin_cases a
      · exact burn_meanPay_zero C b
      · exact burn_meanPay_one C b
      · exact absurd rfl hne
    have hV_ρ_2 : ∀ b : Belief Bool, M.V_pol ρ 2 b = 0 := fun b => by
      rw [V_pol]
      simp only [after, hV_ρ_1, mul_zero, sum_const_zero, add_zero]
      have hne := hρ_le1_ne2 1 le_rfl b
      generalize ha : ρ 1 b = a at hne ⊢
      fin_cases a
      · exact burn_meanPay_zero C b
      · exact burn_meanPay_one C b
      · exact absurd rfl hne
    have hV_π : M.V_pol π 4 fairPrior = 0 := by
      dsimp only [M, π]
      simp [V_pol, burn_meanPay_zero, burn_after_zero]
    have hV_ρ : M.V_pol ρ 4 fairPrior = -(C / 2) := by
      have hbf_pay : M.meanPay b_f (ρ 2 b_f) = 0 := by
        have hne := hρ2_bf_ne2
        generalize ha : ρ 2 b_f = a at hne ⊢
        fin_cases a
        · exact burn_meanPay_zero C b_f
        · exact burn_meanPay_one C b_f
        · exact absurd rfl hne
      simp only [V_pol]
      rw [hρ3, burn_meanPay_one, zero_add]
      unfold after
      rw [Fintype.sum_bool, hobs1_fair true, hobs1_fair false]
      change (1 / 2 : ℝ) * (M.meanPay b_t (ρ 2 b_t) +
          ∑ o, M.obsProb b_t (ρ 2 b_t) o * M.V_pol ρ 2 (M.post b_t (ρ 2 b_t) o)) +
        (1 / 2 : ℝ) * (M.meanPay b_f (ρ 2 b_f) +
          ∑ o, M.obsProb b_f (ρ 2 b_f) o * M.V_pol ρ 2 (M.post b_f (ρ 2 b_f) o)) = -(C / 2)
      simp_rw [hV_ρ_2, mul_zero, sum_const_zero, add_zero]
      rw [hρ2_bt, burn_meanPay_two, hbf_pay]
      ring
    have hforgone : M.forgone G₁ ρ 4 fairPrior = C / 2 := by
      have hgap := M.courses_gap_eq G₁ ρ π (fun _ _ => (0 : ℝ)) (0 : ℝ →ₗ[ℝ] ℝ)
        (fun b => hG1_eq 0 b) (fun k b => by rw [hT1, hG1_eq, sub_self]; simp) 4 fairPrior
      have hfπ : M.forgone G₁ π 4 fairPrior = 0 := by
        unfold forgone
        have hzero : (fun k b' => M.T_boot G₁ k b' - M.Qhat G₁ k b' (π k b')) = fun _ _ => 0 := by
          funext k b'; rw [hπ_greed k b', sub_self]
        rw [hzero, M.polSum_zero]
      simp only [LinearMap.zero_apply, zero_sub, hfπ, neg_zero] at hgap
      linarith
    exact ⟨by linarith, hforgone⟩

end MovedCounterexample

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.G_pol_ge_of_sub
#print axioms SelfBootstrapRegret.EpisodicBayesModel.G_pol_succ_ge_T_boot_of_sub
#print axioms SelfBootstrapRegret.EpisodicBayesModel.isSubsolution_max
#print axioms SelfBootstrapRegret.EpisodicBayesModel.isSubsolution_backup
#print axioms SelfBootstrapRegret.EpisodicBayesModel.dual_supersolution_gives_sub
#print axioms SelfBootstrapRegret.EpisodicBayesModel.receding_horizon_regret_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.twoLooks_one_backup_wakes_up
#print axioms SelfBootstrapRegret.EpisodicBayesModel.isSubsolution_G_of_budget
#print axioms SelfBootstrapRegret.EpisodicBayesModel.executed_regret_le_of_oneStepBudget
#print axioms SelfBootstrapRegret.EpisodicBayesModel.G_of_budget_billed_eq
#print axioms SelfBootstrapRegret.EpisodicBayesModel.executed_regret_le_of_billed
#print axioms SelfBootstrapRegret.EpisodicBayesModel.G_of_budget_shrinking_eq
#print axioms SelfBootstrapRegret.EpisodicBayesModel.executed_regret_le_of_priced
#print axioms SelfBootstrapRegret.EpisodicBayesModel.moved_small_on_lived_loses_arbitrarily
