import LegendreRegretDual
import CreditSharing

/-!
# Loss of an Actual Bootstrapped Learner Under Claim Error

Every bound proved earlier in this line (`SelfBootstrapRegret`, `HorizonFreeLines`,
`LegendreRegretDual`, `ShortStretch`, `CreditSharing`, `SurpriseBill`, `RobustRows`) bounds the
**Bayes-optimal** learner `W L b` / `bayesRegret L b`. This file analyzes the **actual executed
learner** `π̂` that runs the exact self-bootstrapping objective of `SelfBootstrapRegret` Theorem 1
with an approximate learning-value critic `Ĝ : ℕ → Belief Ω → ℝ` (no bonus, no threshold, no
hand-set horizon):

  `Q̂(L + 1, b, x) = adv(b, x) + L * expLearnYield(b, x) + after (Ĝ L) b x`,
  `T_boot Ĝ L b = sup_x Q̂(L + 1, b, x)`,
  `π̂ L b ∈ argmax_x Q̂(L + 1, b, x)`.

## Main Results

1. **Exact Executed-Policy Bellman-Slack + Terminal-Anchor Identity (`hatG_sub_G_pol_eq`):**
   For ANY `Ĝ` and ANY greedy policy `π` for `Ĝ`, at every horizon `L : ℕ` and belief `b`:
     `Ĝ L b - G_pol π L b = polSum π (fun k b' => Ĝ (k+1) b' - T_boot Ĝ k b') (Ĝ 0) b`.
   This is an exact algebraic identity with the terminal claim `Ĝ 0` kept explicit.
   *Caveat on observability:* `Ĝ (k+1) b' - T_boot Ĝ k b'` is the **belief-expectation** slack under
   the model (`after`), NOT a single-sample TD error; squaring one lived reply adds the reply's
   own variance (the double-sampling fault).

2. **Two-Sided Bellman-Defect Bound (`loss_le_bellman_defect`, `loss_le_uniform_bellman_err`):**
   For any `Ĝ`, greedy `π`, and Bayes-optimal `π*`,
     `W L b - V_pol π L b = G L b - G_pol π L b`
   is bounded by the `π*`-path sum of underestimation defect `T_boot Ĝ - Ĝ` (plus `-Ĝ 0`) plus the
   `π`-path sum of overestimation slack `Ĝ - T_boot Ĝ` (plus `Ĝ 0`).

3. **Bellman Super-Solution Corollary (`loss_le_on_path_of_super`) & Horizon-Free Dual Bridge (`dual_subsolution_gives_super`):**
   If `∀ k b', T_boot Ĝ k b' ≤ Ĝ (k+1) b'` and `∀ b', 0 ≤ Ĝ 0 b'`, then `G L b ≤ Ĝ L b` everywhere,
   so the optimal-path term drops out and `W L b - V_pol π L b` is bounded by the `π`-path sum of
   `Ĝ - T_boot Ĝ` plus `Ĝ 0`. Moreover, any horizon-free dual sub-solution `Φ̂ ≤ T_dual Φ̂`
   (anchored by `Φ̂ b 0 = 0`, with bounded conjugate at `(L + 1, b)`) automatically generates such a
   primal super-solution `Ĝ_Φ` with `Ĝ_Φ 0 = 0` at every horizon simultaneously.
   *Caveat:* `T_boot Ĝ ≤ Ĝ` (and `Φ̂ ≤ T_dual Φ̂`) is a universal claim about EVERY act at EVERY
   belief — it is not observable from one lived life, any more than the optimal-path defect it
   removes. The gain is making the unobservable requirement one-sided (claims never too low), not
   removing it.

4. **One-Sided Value-Error Bound (`loss_le_value_err`) & Horizon-Free Dual Bound (`loss_le_dual_err`):**
   - If `-η_over k ≤ G k b' - Ĝ k b' ≤ η_under k` for all `k < L` and all `b'`, then
     `W L b - V_pol π L b ≤ ∑ k ∈ range L, (η_under k + η_over k)`.
     When `Ĝ 0 = 0`, the `k = 0` term vanishes and `Ĝ L` at the top horizon does not enter.
   - If a horizon-free dual `Φ̂` approximates `Φ_cont` up to rate shift `Δ_R ≥ 0` and cost error
     `Δ_C ≥ 0`, its conjugate `Ĝ_Φ` automatically satisfies `Ĝ_Φ 0 b = 0` and
     `|Ĝ_Φ k b - G k b| ≤ k * Δ_R + Δ_C`, giving the **upper bound**
     `W L b - V_pol π L b ≤ (L - 1) * L * Δ_R + 2 * (L - 1) * Δ_C` (upper bound only; for a fixed
     model, loss is always bounded by `O(L)` pay range).

5. **Two Concrete `barrierModel` Witnesses (Why Linear Loss and the End Anchor Are Tight):**
   - *Anchored Procrastination Witness (`barrierModel_procrastination_anchored`):*
     With `Ĝ 0 = 0` and a constant `+1` overestimate at `fairPrior` for `k ≥ 1` (`|Ĝ - G| ≤ 1`
     everywhere), every greedy policy chooses `stay` (`false`) at EVERY horizon `L ≥ 1` and suffers
     exact linear loss `(L - 3) / 2` for all `L ≥ 4` (its on-path Bellman slack is nonzero: `1`
     at `k = 0` [horizon 1] and `1/2` at every `k ≥ 3` [horizon `≥ 4`], summing to `1 + (L - 3) / 2`).
   - *Unanchored Zero-Residual Witness (`barrierModel_unanchored_zero_residual`):*
     For any `N ≥ 4` and constant `c ≥ (N - 3) / 2`, setting `Ĝ k fairPrior = c` for ALL `k ≥ 0`
     (including `k = 0`!) and `0` elsewhere gives **identically zero interior Bellman residual**
     `T_boot Ĝ k fairPrior - Ĝ (k+1) fairPrior = 0` at every `k < N`. Staying (`false`) is greedy
     on all `k < N` (and for strict `c > (N - 3) / 2`, EVERY greedy policy MUST stay on all
     `k < N`; at `c = (N - 3) / 2`, `false` and `true` tie at `k = N - 1`), yet staying loses exact
     `(N - 3) / 2`. Lesson for bootstrapping: **the end of life (`Ĝ 0 = 0`) is the anchor that
     must be exact; interior self-consistency alone cannot prevent arbitrary procrastination.**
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

/-! ## Section 1: Bootstrapped Operator, Policies, and Exact Recursion -/

/-- Approximate self-bootstrapping action-value at horizon `L + 1` using claim `Ghat L`. -/
noncomputable def Qhat (Ghat : ℕ → Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) (x : X) : ℝ :=
  M.adv b x + (L : ℝ) * M.expLearnYield b x + M.after (Ghat L) b x

/-- One-step self-bootstrapping Bellman operator at horizon `L + 1`. -/
noncomputable def T_boot (Ghat : ℕ → Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) : ℝ :=
  univ.sup' univ_nonempty fun x => M.Qhat Ghat L b x

lemma Qhat_le_T_boot (Ghat : ℕ → Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) (x : X) :
    M.Qhat Ghat L b x ≤ M.T_boot Ghat L b :=
  le_sup' (f := fun y => M.Qhat Ghat L b y) (mem_univ x)

lemma Qhat_exact_eq (L : ℕ) (b : Belief Ω) (x : X) :
    M.Qhat M.G L b x =
      M.adv b x + ∑ o, M.obsProb b x o * (M.learnReward L b (M.post b x o) + M.G L (M.post b x o)) := by
  unfold Qhat expLearnYield after learnReward
  simp_rw [mul_add, sum_add_distrib, mul_sum]
  have h1 : ∀ o : O, (L : ℝ) * (M.obsProb b x o * M.learnYield b (M.post b x o)) =
      M.obsProb b x o * ((L : ℝ) * M.learnYield b (M.post b x o)) := fun o => by ring
  simp_rw [h1]
  ring

lemma T_boot_exact (L : ℕ) (b : Belief Ω) : M.T_boot M.G L b = M.G (L + 1) b := by
  rw [M.learningValue_bellman L b]
  unfold T_boot
  congr 1
  funext x
  exact M.Qhat_exact_eq L b x

lemma Qhat_sub_Qhat (G₁ G₂ : ℕ → Belief Ω → ℝ) (L : ℕ) (b : Belief Ω) (x : X) :
    M.Qhat G₁ L b x - M.Qhat G₂ L b x = M.after (fun b' => G₁ L b' - G₂ L b') b x := by
  unfold Qhat after
  simp_rw [mul_sub, sum_sub_distrib]
  ring

lemma after_add (f g : Belief Ω → ℝ) (b : Belief Ω) (x : X) :
    M.after (fun b' => f b' + g b') b x = M.after f b x + M.after g b x := by
  unfold after
  simp_rw [mul_add, sum_add_distrib]

lemma after_sub (f g : Belief Ω → ℝ) (b : Belief Ω) (x : X) :
    M.after (fun b' => f b' - g b') b x = M.after f b x - M.after g b x := by
  unfold after
  simp_rw [mul_sub, sum_sub_distrib]

lemma after_const (c : ℝ) (b : Belief Ω) (x : X) :
    M.after (fun _ => c) b x = c := by
  unfold after
  rw [← sum_mul, M.obsProb_sum_one, one_mul]

lemma after_mono {f g : Belief Ω → ℝ} (h : ∀ b', f b' ≤ g b') (b : Belief Ω) (x : X) :
    M.after f b x ≤ M.after g b x :=
  sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (h _) (M.obsProb_nonneg b x o)

/-- A horizon-indexed belief-state policy: `π L b` is executed when `L + 1` episodes remain. -/
abbrev Policy (Ω X : Type*) [Fintype Ω] := ℕ → Belief Ω → X

/-- Policy `π` acts greedily on the self-bootstrapping objective built from claim `Ghat`. -/
def IsGreedyFor (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X) : Prop :=
  ∀ L b, M.Qhat Ghat L b (π L b) = M.T_boot Ghat L b

lemma exists_greedyPolicy (Ghat : ℕ → Belief Ω → ℝ) :
    ∃ π : Policy Ω X, M.IsGreedyFor Ghat π := by
  have hex : ∀ (L : ℕ) (b : Belief Ω), ∃ x : X, M.Qhat Ghat L b x = M.T_boot Ghat L b := by
    intro L b
    obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty (fun y => M.Qhat Ghat L b y)
    exact ⟨x, hx.symm⟩
  exact ⟨fun L b => Classical.choose (hex L b), fun L b => Classical.choose_spec (hex L b)⟩

/-- Actual Bayes expected pay earned over `L` episodes by executing policy `π`. -/
noncomputable def V_pol (π : Policy Ω X) : ℕ → Belief Ω → ℝ
  | 0, _ => 0
  | L + 1, b => M.meanPay b (π L b) + M.after (V_pol π L) b (π L b)

/-- Actual learning gain `G_pol π L b = V_pol π L b - L * greedyPay b` of executing `π`. -/
noncomputable def G_pol (π : Policy Ω X) (L : ℕ) (b : Belief Ω) : ℝ :=
  M.V_pol π L b - (L : ℝ) * M.greedyPay b

/-- Actual Bayes regret `L * bestWorldPay b - V_pol π L b` of executing `π`. -/
noncomputable def regret_pol (π : Policy Ω X) (L : ℕ) (b : Belief Ω) : ℝ :=
  (L : ℝ) * M.bestWorldPay b - M.V_pol π L b

lemma V_pol_zero (π : Policy Ω X) (b : Belief Ω) : M.V_pol π 0 b = 0 := rfl

lemma G_pol_zero (π : Policy Ω X) (b : Belief Ω) : M.G_pol π 0 b = 0 := by
  simp [G_pol, V_pol]

lemma G_sub_G_pol_eq (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.G L b - M.G_pol π L b = M.W L b - M.V_pol π L b := by
  unfold G G_pol; ring

lemma regret_pol_eq (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b = M.bayesRegret L b + (M.W L b - M.V_pol π L b) := by
  unfold regret_pol bayesRegret; ring

/-- Exact self-bootstrapping recursion satisfied by ANY policy `π`. -/
lemma G_pol_succ (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.G_pol π (L + 1) b =
      M.adv b (π L b) + (L : ℝ) * M.expLearnYield b (π L b) + M.after (M.G_pol π L) b (π L b) := by
  have h1 : M.after (M.G_pol π L) b (π L b) =
      M.after (M.V_pol π L) b (π L b) - (L : ℝ) * (M.greedyPay b + M.expLearnYield b (π L b)) := by
    rw [M.expLearnYield_eq]
    unfold after G_pol
    simp_rw [mul_sub, sum_sub_distrib]
    have hmul : ∑ o, M.obsProb b (π L b) o * ((L : ℝ) * M.greedyPay (M.post b (π L b) o)) =
        (L : ℝ) * ∑ o, M.obsProb b (π L b) o * M.greedyPay (M.post b (π L b) o) := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
    rw [hmul]
    ring
  rw [h1]
  unfold G_pol V_pol adv
  push_cast
  ring

lemma V_pol_le_W (π : Policy Ω X) : ∀ (L : ℕ) (b : Belief Ω), M.V_pol π L b ≤ M.W L b
  | 0, _ => le_rfl
  | L + 1, b => by
      simp only [V_pol]
      calc
        M.meanPay b (π L b) + M.after (M.V_pol π L) b (π L b)
            ≤ M.meanPay b (π L b) + M.after (M.W L) b (π L b) :=
              add_le_add le_rfl (M.after_mono (V_pol_le_W π L) b (π L b))
        _ ≤ M.W (L + 1) b := M.W_succ_ge L b (π L b)

lemma G_pol_le_G (π : Policy Ω X) (L : ℕ) (b : Belief Ω) : M.G_pol π L b ≤ M.G L b := by
  have h := M.V_pol_le_W π L b
  unfold G_pol G; linarith

lemma bayesRegret_le_regret_pol (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ M.regret_pol π L b := by
  rw [M.regret_pol_eq]
  linarith [M.V_pol_le_W π L b]

/-- Expected sum along policy `π` of step quantity `f k (b_{L-1-k})` (for `k = 0..L-1`,
    corresponding to horizons `k+1 = 1..L`) plus terminal term `term (b_L)`. -/
noncomputable def polSum (π : Policy Ω X) (f : ℕ → Belief Ω → ℝ) (term : Belief Ω → ℝ) :
    ℕ → Belief Ω → ℝ
  | 0, b => term b
  | L + 1, b => f L b + M.after (polSum π f term L) b (π L b)

lemma polSum_mono (π : Policy Ω X) {f₁ f₂ : ℕ → Belief Ω → ℝ} {t₁ t₂ : Belief Ω → ℝ}
    (hf : ∀ k b', f₁ k b' ≤ f₂ k b') (ht : ∀ b', t₁ b' ≤ t₂ b') :
    ∀ (L : ℕ) (b : Belief Ω), M.polSum π f₁ t₁ L b ≤ M.polSum π f₂ t₂ L b
  | 0, b => ht b
  | L + 1, b =>
      add_le_add (hf L b) (M.after_mono (polSum_mono π hf ht L) b (π L b))

lemma polSum_le_bound (π : Policy Ω X) {f : ℕ → Belief Ω → ℝ} {t : Belief Ω → ℝ}
    {c : ℕ → ℝ} {c₀ : ℝ} :
    ∀ (L : ℕ), (∀ k < L, ∀ b', f k b' ≤ c k) → (∀ b', t b' ≤ c₀) →
      ∀ b, M.polSum π f t L b ≤ c₀ + ∑ k ∈ range L, c k
  | 0, _, ht, b => by simpa [polSum] using ht b
  | L + 1, hf, ht, b => by
      simp only [polSum, sum_range_succ]
      have h1 : M.after (M.polSum π f t L) b (π L b) ≤ c₀ + ∑ k ∈ range L, c k := by
        calc
          M.after (M.polSum π f t L) b (π L b)
              ≤ M.after (fun _ => c₀ + ∑ k ∈ range L, c k) b (π L b) :=
                M.after_mono (polSum_le_bound π L (fun k hk => hf k (Nat.lt_succ_of_lt hk)) ht) b (π L b)
          _ = c₀ + ∑ k ∈ range L, c k := M.after_const _ b (π L b)
      linarith [hf L (Nat.lt_succ_self L) b]

lemma polSum_zero (π : Policy Ω X) :
    ∀ (L : ℕ) (b : Belief Ω), M.polSum π (fun _ _ => 0) (fun _ => 0) L b = 0
  | 0, _ => rfl
  | L + 1, b => by
      simp only [polSum, zero_add]
      rw [show M.polSum π (fun _ _ => 0) (fun _ => 0) L = fun _ => 0 from
        funext (polSum_zero π L)]
      exact M.after_const 0 b (π L b)

/-! ## Section 2: Exact Executed-Policy Identity & Two-Sided Bellman-Defect Bounds -/

/-- **Theorem 1 (Exact Executed-Policy Bellman-Slack + Terminal-Anchor Identity):**
    For ANY claim function `Ghat` and ANY greedy policy `π` for `Ghat`,
      `Ghat L b - G_pol π L b = polSum π (fun k b' => Ghat (k+1) b' - T_boot Ghat k b') (Ghat 0) b`.
    Notice `Ghat (k+1) b' - T_boot Ghat k b'` is the belief-expectation slack under `M.after`
    (not a single-sample residual, whose square would include observation variance). -/
theorem hatG_sub_G_pol_eq (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X) (hπ : M.IsGreedyFor Ghat π) :
    ∀ (L : ℕ) (b : Belief Ω),
      Ghat L b - M.G_pol π L b =
        M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (Ghat 0) L b
  | 0, b => by simp [G_pol_zero, polSum]
  | L + 1, b => by
      have hT : M.T_boot Ghat L b - M.G_pol π (L + 1) b =
          M.after (fun b' => Ghat L b' - M.G_pol π L b') b (π L b) := by
        rw [← hπ L b, M.G_pol_succ π L b]
        unfold Qhat
        rw [M.after_sub]
        ring
      have ih : (fun b' => Ghat L b' - M.G_pol π L b') =
          M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (Ghat 0) L :=
        funext (hatG_sub_G_pol_eq Ghat π hπ L)
      simp only [polSum]
      rw [← ih, ← hT]
      ring

/-- **Theorem 2 (Optimal-Path Underestimation Bound):**
    For any claim function `Ghat` and any Bayes-optimal policy `π*` (`IsGreedyFor M.G π*`),
      `G L b - Ghat L b ≤ polSum π* (fun k b' => T_boot Ghat k b' - Ghat (k+1) b') (-Ghat 0) L b`. -/
theorem G_sub_hatG_le (Ghat : ℕ → Belief Ω → ℝ) (πstar : Policy Ω X)
    (hstar : M.IsGreedyFor M.G πstar) :
    ∀ (L : ℕ) (b : Belief Ω),
      M.G L b - Ghat L b ≤
        M.polSum πstar (fun k b' => M.T_boot Ghat k b' - Ghat (k + 1) b') (fun b' => -Ghat 0 b') L b
  | 0, b => by simp [G_zero, polSum]
  | L + 1, b => by
      have hG : M.G (L + 1) b = M.Qhat M.G L b (πstar L b) := by
        rw [← M.T_boot_exact L b, hstar L b]
      have hstep : M.G (L + 1) b - M.T_boot Ghat L b ≤
          M.after (fun b' => M.G L b' - Ghat L b') b (πstar L b) := by
        rw [hG, ← M.Qhat_sub_Qhat M.G Ghat L b (πstar L b)]
        linarith [M.Qhat_le_T_boot Ghat L b (πstar L b)]
      have hrec : M.after (fun b' => M.G L b' - Ghat L b') b (πstar L b) ≤
          M.after (M.polSum πstar (fun k b' => M.T_boot Ghat k b' - Ghat (k + 1) b')
            (fun b' => -Ghat 0 b') L) b (πstar L b) :=
        M.after_mono (G_sub_hatG_le Ghat πstar hstar L) b (πstar L b)
      simp only [polSum]
      linarith

/-- **Theorem 3 (Two-Sided Bellman-Defect Loss Bound for the Executed Learner):**
    Splits total suboptimality `W L b - V_pol π L b` into the `π*`-path underestimation defect
    plus the exact `π`-path overestimation slack (with terminal terms explicit). -/
theorem loss_le_bellman_defect (Ghat : ℕ → Belief Ω → ℝ) (π πstar : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) (hstar : M.IsGreedyFor M.G πstar)
    (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      M.polSum πstar (fun k b' => M.T_boot Ghat k b' - Ghat (k + 1) b') (fun b' => -Ghat 0 b') L b +
      M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (Ghat 0) L b := by
  rw [← M.G_sub_G_pol_eq π L b]
  have h1 := M.G_sub_hatG_le Ghat πstar hstar L b
  have h2 := M.hatG_sub_G_pol_eq Ghat π hπ L b
  linarith

/-- Uniform Bellman-residual corollary: if `|T_boot Ghat k b' - Ghat (k+1) b'| ≤ ρ k` for all
    `k < L` and `|Ghat 0 b'| ≤ η₀`, then `W L b - V_pol π L b ≤ 2 * η₀ + 2 * ∑ k ∈ range L, ρ k`. -/
theorem loss_le_uniform_bellman_err (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) {ρ : ℕ → ℝ} {η₀ : ℝ} (L : ℕ)
    (hρ : ∀ k < L, ∀ b', |M.T_boot Ghat k b' - Ghat (k + 1) b'| ≤ ρ k)
    (h0 : ∀ b', |Ghat 0 b'| ≤ η₀) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤ 2 * η₀ + 2 * ∑ k ∈ range L, ρ k := by
  obtain ⟨πstar, hstar⟩ := M.exists_greedyPolicy M.G
  have hmain := M.loss_le_bellman_defect Ghat π πstar hπ hstar L b
  have h1 : M.polSum πstar (fun k b' => M.T_boot Ghat k b' - Ghat (k + 1) b') (fun b' => -Ghat 0 b') L b ≤
      η₀ + ∑ k ∈ range L, ρ k :=
    M.polSum_le_bound πstar L
      (fun k hk b' => (le_abs_self _).trans (hρ k hk b'))
      (fun b' => (neg_le_abs _).trans (h0 b')) b
  have h2 : M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (Ghat 0) L b ≤
      η₀ + ∑ k ∈ range L, ρ k :=
    M.polSum_le_bound π L
      (fun k hk b' => by
        have hab := hρ k hk b'
        rw [abs_sub_comm] at hab
        exact (le_abs_self _).trans hab)
      (fun b' => (le_abs_self _).trans (h0 b')) b
  linarith

/-- **Theorem 4 (Bellman Super-Solution Corollary — One-Sided Optimistic Claims):**
    If `∀ k b', T_boot Ghat k b' ≤ Ghat (k + 1) b'` and `∀ b', 0 ≤ Ghat 0 b'`, then `G L b ≤ Ghat L b`
    everywhere, so the optimal-path term vanishes and the executed learner's suboptimality is
    bounded by its own belief-expectation on-path Bellman slack plus terminal anchor `Ghat 0`.
    Note: `T_boot Ghat ≤ Ghat` is a universal premise over EVERY act at EVERY belief, not observable
    from one lived life; the gain is turning the unobservable requirement one-sided. -/
theorem G_le_of_super (Ghat : ℕ → Belief Ω → ℝ)
    (hsuper : ∀ k b', M.T_boot Ghat k b' ≤ Ghat (k + 1) b')
    (h0 : ∀ b', 0 ≤ Ghat 0 b') :
    ∀ (L : ℕ) (b : Belief Ω), M.G L b ≤ Ghat L b
  | 0, b => by simpa [G_zero] using h0 b
  | L + 1, b => by
      rw [← M.T_boot_exact L b]
      refine (sup'_le univ_nonempty _ fun x _ => ?_).trans (hsuper L b)
      have hq : M.Qhat M.G L b x ≤ M.Qhat Ghat L b x := by
        unfold Qhat
        linarith [M.after_mono (G_le_of_super Ghat hsuper h0 L) b x]
      exact hq.trans (M.Qhat_le_T_boot Ghat L b x)

theorem loss_le_on_path_of_super (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π)
    (hsuper : ∀ k b', M.T_boot Ghat k b' ≤ Ghat (k + 1) b')
    (h0 : ∀ b', 0 ≤ Ghat 0 b') (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (Ghat 0) L b := by
  rw [← M.G_sub_G_pol_eq π L b]
  have hle := M.G_le_of_super Ghat hsuper h0 L b
  have heq := M.hatG_sub_G_pol_eq Ghat π hπ L b
  linarith

theorem regret_pol_le_of_super (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π)
    (hsuper : ∀ k b', M.T_boot Ghat k b' ≤ Ghat (k + 1) b')
    (h0 : ∀ b', 0 ≤ Ghat 0 b') (L : ℕ) (b : Belief Ω) :
    M.regret_pol π L b ≤
      M.bayesRegret L b +
        M.polSum π (fun k b' => Ghat (k + 1) b' - M.T_boot Ghat k b') (Ghat 0) L b := by
  rw [M.regret_pol_eq]
  linarith [M.loss_le_on_path_of_super Ghat π hπ hsuper h0 L b]

/-- Sanity check: exact `G` gives zero executed-policy loss (`V_pol π L b = W L b`). -/
theorem loss_zero_of_exact (π : Policy Ω X) (hπ : M.IsGreedyFor M.G π)
    (L : ℕ) (b : Belief Ω) : M.V_pol π L b = M.W L b := by
  apply le_antisymm (M.V_pol_le_W π L b)
  have hle := M.loss_le_on_path_of_super M.G π hπ
    (fun k b' => le_of_eq (M.T_boot_exact k b')) (fun b' => by simp [G_zero]) L b
  have hzero : M.polSum π (fun k b' => M.G (k + 1) b' - M.T_boot M.G k b') (M.G 0) L b = 0 := by
    have hf : (fun k b' => M.G (k + 1) b' - M.T_boot M.G k b') = fun _ _ => 0 := by
      funext k b'; rw [M.T_boot_exact k b', sub_self]
    have ht : M.G 0 = fun _ => 0 := funext fun b' => M.G_zero b'
    rw [hf, ht]
    exact M.polSum_zero π L b
  rw [hzero] at hle
  linarith

/-! ## Section 3: One-Sided Value-Error Bound & Horizon-Free Dual Error Upper Bound -/

/-- **Theorem 5 (One-Sided Value-Error Bound at Every Horizon):**
    If `-η_over k ≤ G k b' - Ghat k b' ≤ η_under k` for all `k < L` and all `b'`, then
      `W L b - V_pol π L b ≤ ∑ k ∈ range L, (η_under k + η_over k)`.
    Notice that `Ghat L` at the top horizon does not enter the hypothesis at all, and when
    `Ghat 0 = 0`, the `k = 0` term vanishes (`η_under 0 = η_over 0 = 0`). -/
theorem loss_le_value_err (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (hπ : M.IsGreedyFor Ghat π) {η_under η_over : ℕ → ℝ} :
    ∀ (L : ℕ),
      (∀ k < L, ∀ b', M.G k b' - Ghat k b' ≤ η_under k) →
      (∀ k < L, ∀ b', Ghat k b' - M.G k b' ≤ η_over k) →
      ∀ (b : Belief Ω), M.W L b - M.V_pol π L b ≤ ∑ k ∈ range L, (η_under k + η_over k)
  | 0, _, _, b => by simp [W, V_pol]
  | L + 1, hunder, hover, b => by
      obtain ⟨πstar, hstar⟩ := M.exists_greedyPolicy M.G
      have hG : M.G (L + 1) b = M.Qhat M.G L b (πstar L b) := by
        rw [← M.T_boot_exact L b, hstar L b]
      have hgap : M.Qhat M.G L b (πstar L b) - M.Qhat M.G L b (π L b) ≤
          η_under L + η_over L := by
        have hopt : M.Qhat Ghat L b (πstar L b) ≤ M.Qhat Ghat L b (π L b) := by
          rw [hπ L b]; exact M.Qhat_le_T_boot Ghat L b (πstar L b)
        have h1 : M.Qhat M.G L b (πstar L b) - M.Qhat Ghat L b (πstar L b) ≤ η_under L := by
          rw [M.Qhat_sub_Qhat]
          exact (M.after_mono (hunder L (Nat.lt_succ_self L)) b (πstar L b)).trans
            (le_of_eq (M.after_const _ _ _))
        have h2 : M.Qhat Ghat L b (π L b) - M.Qhat M.G L b (π L b) ≤ η_over L := by
          rw [M.Qhat_sub_Qhat]
          exact (M.after_mono (hover L (Nat.lt_succ_self L)) b (π L b)).trans
            (le_of_eq (M.after_const _ _ _))
        linarith
      have hstep : M.G (L + 1) b - M.G_pol π (L + 1) b =
          (M.Qhat M.G L b (πstar L b) - M.Qhat M.G L b (π L b)) +
            M.after (fun b' => M.G L b' - M.G_pol π L b') b (π L b) := by
        rw [hG, M.G_pol_succ π L b]
        unfold Qhat
        rw [M.after_sub]
        ring
      have ih : M.after (fun b' => M.G L b' - M.G_pol π L b') b (π L b) ≤
          ∑ k ∈ range L, (η_under k + η_over k) := by
        have hsub : ∀ b', M.G L b' - M.G_pol π L b' ≤ ∑ k ∈ range L, (η_under k + η_over k) := by
          intro b'
          rw [M.G_sub_G_pol_eq]
          exact loss_le_value_err Ghat π hπ L
            (fun k hk => hunder k (Nat.lt_succ_of_lt hk))
            (fun k hk => hover k (Nat.lt_succ_of_lt hk)) b'
        exact (M.after_mono hsub b (π L b)).trans (le_of_eq (M.after_const _ _ _))
      rw [← M.G_sub_G_pol_eq, hstep, sum_range_succ]
      linarith

/-- Conjugate learning value `Ĝ_Φ(L, b) = sup_{y ≥ 0, Φ̂(b, y) < ⊤} (L * y - Φ̂(b, y))`
    induced by any horizon-free dual approximation `Φ̂ : Belief Ω → ℝ → ℝ≥0∞`. -/
noncomputable def Ghat_of_dual (PhiHat : Belief Ω → ℝ → ℝ≥0∞) (L : ℕ) (b : Belief Ω) : ℝ :=
  sSup {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b y ≠ ⊤ ∧ r = (L : ℝ) * y - (PhiHat b y).toReal}

lemma phiCont_eq_top_of_gt_evpi (b : Belief Ω) {z : ℝ} (hz : M.evpi b < z) :
    M.phiCont b z = ⊤ := by
  by_contra hne
  have hd : 0 < z - M.evpi b := sub_pos.mpr hz
  set t : ℝ := ((M.phiCont b z).toReal + 1) / (z - M.evpi b)
  have ht : 0 ≤ t := div_nonneg (by positivity) hd.le
  have hle := M.ofReal_le_phiCont ht b z
  have hG : M.G_cont t b ≤ t * M.evpi b := M.G_cont_le_evpi ht b
  have htr : t * z - M.G_cont t b ≤ (M.phiCont b z).toReal := by
    have h1 := ENNReal.toReal_mono hne hle
    have hnn : 0 ≤ t * z - M.G_cont t b := by
      have : t * (z - M.evpi b) = (M.phiCont b z).toReal + 1 := div_mul_cancel₀ _ hd.ne'
      nlinarith
    rwa [ENNReal.toReal_ofReal hnn] at h1
  have hmul : t * (z - M.evpi b) = (M.phiCont b z).toReal + 1 := div_mul_cancel₀ _ hd.ne'
  nlinarith

lemma Ghat_of_dual_zero (PhiHat : Belief Ω → ℝ → ℝ≥0∞) (h0 : ∀ b, PhiHat b 0 = 0)
    (b : Belief Ω) : Ghat_of_dual PhiHat 0 b = 0 := by
  unfold Ghat_of_dual
  apply le_antisymm
  · refine csSup_le ⟨0, 0, le_rfl, by simp [h0 b], by simp [h0 b]⟩ ?_
    rintro _ ⟨y, _, _, rfl⟩
    simp only [Nat.cast_zero, zero_mul, zero_sub, neg_nonpos]
    exact ENNReal.toReal_nonneg
  · refine le_csSup ⟨0, ?_⟩ ⟨0, le_rfl, by simp [h0 b], by simp [h0 b]⟩
    rintro _ ⟨y, _, _, rfl⟩
    simp only [Nat.cast_zero, zero_mul, zero_sub, neg_nonpos]
    exact ENNReal.toReal_nonneg

/-- **Theorem 6A (Horizon-Free Dual Error → Primal Value Error Sandwich):**
    If `Φ̂` approximates `Φ_cont` up to rate shift `Δ_R ≥ 0` and additive cost error `Δ_C ≥ 0`,
    then `|Ĝ_Φ(k, b) - G(k, b)| ≤ k * Δ_R + Δ_C` for every `k : ℕ` (and `= 0` at `k = 0`). -/
theorem Ghat_of_dual_err (PhiHat : Belief Ω → ℝ → ℝ≥0∞) {Δ_R Δ_C : ℝ}
    (_hR : 0 ≤ Δ_R) (hC : 0 ≤ Δ_C)
    (h0 : ∀ b, PhiHat b 0 = 0)
    (hlo : ∀ b y, M.phiCont b (y - Δ_R) ≤ PhiHat b y + ENNReal.ofReal Δ_C)
    (hhi : ∀ b y, PhiHat b y ≤ M.phiCont b (y + Δ_R) + ENNReal.ofReal Δ_C)
    (k : ℕ) (b : Belief Ω) :
    M.G k b - Ghat_of_dual PhiHat k b ≤ (k : ℝ) * Δ_R + Δ_C ∧
    Ghat_of_dual PhiHat k b - M.G k b ≤ (k : ℝ) * Δ_R + Δ_C := by
  have hnonempty : {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b y ≠ ⊤ ∧
      r = (k : ℝ) * y - (PhiHat b y).toReal}.Nonempty :=
    ⟨0, 0, le_rfl, by simp [h0 b], by simp [h0 b]⟩
  have hpoint_ub : ∀ r ∈ {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b y ≠ ⊤ ∧
      r = (k : ℝ) * y - (PhiHat b y).toReal}, r ≤ M.G k b + (k : ℝ) * Δ_R + Δ_C := by
    rintro _ ⟨y, _, hfin, rfl⟩
    have hsum_ne : PhiHat b y + ENNReal.ofReal Δ_C ≠ ⊤ :=
      ENNReal.add_ne_top.mpr ⟨hfin, ENNReal.ofReal_ne_top⟩
    have hphi_ne : M.phiCont b (y - Δ_R) ≠ ⊤ := ne_top_of_le_ne_top hsum_ne (hlo b y)
    have hphi_le : (M.phiCont b (y - Δ_R)).toReal ≤ (PhiHat b y).toReal + Δ_C := by
      have h1 := ENNReal.toReal_mono hsum_ne (hlo b y)
      rwa [ENNReal.toReal_add hfin ENNReal.ofReal_ne_top, ENNReal.toReal_ofReal hC] at h1
    have hfy : (k : ℝ) * (y - Δ_R) - M.G k b ≤ (M.phiCont b (y - Δ_R)).toReal := by
      have hle := M.ofReal_le_phiCont (Nat.cast_nonneg k) b (y - Δ_R)
      rw [M.G_cont_nat k b] at hle
      by_cases hnn : 0 ≤ (k : ℝ) * (y - Δ_R) - M.G k b
      · have h1 := ENNReal.toReal_mono hphi_ne hle
        rwa [ENNReal.toReal_ofReal hnn] at h1
      · linarith [ENNReal.toReal_nonneg (a := M.phiCont b (y - Δ_R))]
    linarith
  have hbdd : BddAbove {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b y ≠ ⊤ ∧
      r = (k : ℝ) * y - (PhiHat b y).toReal} := ⟨M.G k b + (k : ℝ) * Δ_R + Δ_C, hpoint_ub⟩
  have hub : Ghat_of_dual PhiHat k b - M.G k b ≤ (k : ℝ) * Δ_R + Δ_C := by
    have h := csSup_le hnonempty hpoint_ub
    unfold Ghat_of_dual; linarith
  have hlb : M.G k b - Ghat_of_dual PhiHat k b ≤ (k : ℝ) * Δ_R + Δ_C := by
    obtain ⟨yopt, hyopt_nn, hopt_fin, hopt_eq⟩ := M.biconjugate_nat_exact k b
    by_cases hy : Δ_R ≤ yopt
    · set y : ℝ := yopt - Δ_R
      have hy_nn : 0 ≤ y := sub_nonneg.mpr hy
      have hy_add : y + Δ_R = yopt := sub_add_cancel yopt Δ_R
      have hhi_y := hhi b y
      rw [hy_add] at hhi_y
      have hsum_ne : M.phiCont b yopt + ENNReal.ofReal Δ_C ≠ ⊤ :=
        ENNReal.add_ne_top.mpr ⟨hopt_fin, ENNReal.ofReal_ne_top⟩
      have hfin_y : PhiHat b y ≠ ⊤ := ne_top_of_le_ne_top hsum_ne hhi_y
      have hto : (PhiHat b y).toReal ≤ (M.phiCont b yopt).toReal + Δ_C := by
        have h1 := ENNReal.toReal_mono hsum_ne hhi_y
        rwa [ENNReal.toReal_add hopt_fin ENNReal.ofReal_ne_top, ENNReal.toReal_ofReal hC] at h1
      have hmem : (k : ℝ) * y - (PhiHat b y).toReal ≤ Ghat_of_dual PhiHat k b :=
        le_csSup hbdd ⟨y, hy_nn, hfin_y, rfl⟩
      have hy_eq : (k : ℝ) * y = (k : ℝ) * yopt - (k : ℝ) * Δ_R := by dsimp only [y]; ring
      linarith
    · push Not at hy
      have hge0 : 0 ≤ Ghat_of_dual PhiHat k b :=
        le_csSup hbdd ⟨0, le_rfl, by simp [h0 b], by simp [h0 b]⟩
      have hk_mul : (k : ℝ) * yopt ≤ (k : ℝ) * Δ_R :=
        mul_le_mul_of_nonneg_left hy.le (Nat.cast_nonneg k)
      have hphi_nn : 0 ≤ (M.phiCont b yopt).toReal := ENNReal.toReal_nonneg
      linarith
  exact ⟨hlb, hub⟩

/-- **Theorem 6B (Upper Bound on Executed-Learner Loss from Horizon-Free Dual Error):**
    Substituting Theorem 6A into Theorem 5 (using `Ghat_of_dual PhiHat 0 b = 0` at `k = 0`) gives
      `W L b - V_pol π L b ≤ (L - 1) * L * Δ_R + 2 * (L - 1) * Δ_C`.
    This is an upper bound only (in any fixed model with bounded pay, loss is always `O(L)`). -/
theorem loss_le_dual_err (PhiHat : Belief Ω → ℝ → ℝ≥0∞) (π : Policy Ω X)
    (hπ : M.IsGreedyFor (Ghat_of_dual PhiHat) π) {Δ_R Δ_C : ℝ}
    (hR : 0 ≤ Δ_R) (hC : 0 ≤ Δ_C)
    (h0 : ∀ b, PhiHat b 0 = 0)
    (hlo : ∀ b y, M.phiCont b (y - Δ_R) ≤ PhiHat b y + ENNReal.ofReal Δ_C)
    (hhi : ∀ b y, PhiHat b y ≤ M.phiCont b (y + Δ_R) + ENNReal.ofReal Δ_C)
    (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      ((L - 1 : ℕ) : ℝ) * (L : ℝ) * Δ_R + 2 * ((L - 1 : ℕ) : ℝ) * Δ_C := by
  let η : ℕ → ℝ := fun k => if k = 0 then 0 else (k : ℝ) * Δ_R + Δ_C
  have hunder : ∀ k < L, ∀ b', M.G k b' - Ghat_of_dual PhiHat k b' ≤ η k := by
    intro k _ b'
    by_cases hk : k = 0
    · subst hk; simp [η, M.G_zero, Ghat_of_dual_zero PhiHat h0 b']
    · simpa [η, hk] using (M.Ghat_of_dual_err PhiHat hR hC h0 hlo hhi k b').1
  have hover : ∀ k < L, ∀ b', Ghat_of_dual PhiHat k b' - M.G k b' ≤ η k := by
    intro k _ b'
    by_cases hk : k = 0
    · subst hk; simp [η, M.G_zero, Ghat_of_dual_zero PhiHat h0 b']
    · simpa [η, hk] using (M.Ghat_of_dual_err PhiHat hR hC h0 hlo hhi k b').2
  have hmain := M.loss_le_value_err (Ghat_of_dual PhiHat) π hπ L hunder hover b
  refine hmain.trans (le_of_eq ?_)
  cases L with
  | zero => simp [η]
  | succ m =>
      have hsum_nat : ∀ n : ℕ, ∑ k ∈ range (n + 1), (η k + η k) =
          (n : ℝ) * ((n + 1 : ℕ) : ℝ) * Δ_R + 2 * (n : ℝ) * Δ_C := by
        intro n
        induction n with
        | zero => simp [η]
        | succ n ih =>
            rw [sum_range_succ, ih]
            simp only [η, Nat.succ_ne_zero, ↓reduceIte]
            push_cast
            ring
      simpa using hsum_nat m

/-- **Theorem 7 (Horizon-Free Dual Sub-Solution → Primal Super-Solution Bridge):**
    Any horizon-free dual sub-solution `Φ̂ ≤ T_dual Φ̂` (anchored by `Φ̂ b 0 = 0` and with bounded
    conjugate set at `(L + 1, b)`) automatically generates a primal Bellman super-solution
    `T_boot (Ghat_of_dual Φ̂) L b ≤ Ghat_of_dual Φ̂ (L + 1) b`, with exact terminal anchor
    `Ghat_of_dual Φ̂ 0 b = 0`. Thus Theorem 4 applies directly to any policy acting greedily on
    `Ghat_of_dual Φ̂`.
    Caveat: `Φ̂ ≤ T_dual Φ̂` is a universal one-sided premise across all beliefs and actions. -/
theorem dual_subsolution_gives_super (PhiHat : Belief Ω → ℝ → ℝ≥0∞)
    (h0 : ∀ b, PhiHat b 0 = 0)
    (hsub : ∀ b y, PhiHat b y ≤ M.T_dual PhiHat b y)
    (L : ℕ) (b : Belief Ω)
    (hbdd : BddAbove {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b y ≠ ⊤ ∧
      r = ((L + 1 : ℕ) : ℝ) * y - (PhiHat b y).toReal}) :
    M.T_boot (Ghat_of_dual PhiHat) L b ≤ Ghat_of_dual PhiHat (L + 1) b := by
  have hne : ∀ (k : ℕ) (b' : Belief Ω),
      {r : ℝ | ∃ y : ℝ, 0 ≤ y ∧ PhiHat b' y ≠ ⊤ ∧
        r = (k : ℝ) * y - (PhiHat b' y).toReal}.Nonempty :=
    fun k b' => ⟨0, 0, le_rfl, by simp [h0 b'], by simp [h0 b']⟩
  refine sup'_le univ_nonempty _ fun x _ => ?_
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have hex_o : ∀ o : O, ∃ yo : ℝ, 0 ≤ yo ∧ PhiHat (M.post b x o) yo ≠ ⊤ ∧
      Ghat_of_dual PhiHat L (M.post b x o) - ε <
        (L : ℝ) * yo - (PhiHat (M.post b x o) yo).toReal := by
    intro o
    have hlt : Ghat_of_dual PhiHat L (M.post b x o) - ε <
        Ghat_of_dual PhiHat L (M.post b x o) := by linarith
    obtain ⟨r, ⟨yo, hyo_nn, hfin, rfl⟩, hr⟩ :=
      exists_lt_of_lt_csSup (hne L (M.post b x o)) hlt
    exact ⟨yo, hyo_nn, hfin, hr⟩
  choose yo hyo_nn hyo_fin hyo_gt using hex_o
  set y : ℝ := M.expLearnYield b x + ∑ o, M.obsProb b x o * yo o
  have hy_nn : 0 ≤ y := add_nonneg (M.expLearnYield_nonneg b x)
    (sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (hyo_nn o))
  have hyo_sum : ∑ o, M.obsProb b x o * yo o = y - M.expLearnYield b x := by
    dsimp only [y]; ring
  have hphi_le_psi : PhiHat b y ≤ M.psiAct PhiHat b x y :=
    (hsub b y).trans (M.psiAct_le_T_dual PhiHat b x y)
  have hpsi_le : M.psiAct PhiHat b x y ≤
      ENNReal.ofReal (-M.adv b x + y) +
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo o) := by
    unfold psiAct
    rw [max_eq_left hy_nn]
    gcongr
    exact iInf_le_of_le yo (iInf_le_of_le hyo_sum le_rfl)
  have hsum_ne_top : (∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo o)) ≠ ⊤ := by
    rw [ENNReal.sum_ne_top]
    intro o _
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (hyo_fin o)
  have hrhs_ne_top : ENNReal.ofReal (-M.adv b x + y) +
      ∑ o, ENNReal.ofReal (M.obsProb b x o) * PhiHat (M.post b x o) (yo o) ≠ ⊤ :=
    ENNReal.add_ne_top.mpr ⟨ENNReal.ofReal_ne_top, hsum_ne_top⟩
  have hphi_fin : PhiHat b y ≠ ⊤ := ne_top_of_le_ne_top hrhs_ne_top (hphi_le_psi.trans hpsi_le)
  have hstep_nn : 0 ≤ -M.adv b x + y := by linarith [M.adv_nonpos b x, hy_nn]
  have hto : (PhiHat b y).toReal ≤
      (-M.adv b x + y) + ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo o)).toReal := by
    have h1 := ENNReal.toReal_mono hrhs_ne_top (hphi_le_psi.trans hpsi_le)
    rw [ENNReal.toReal_add ENNReal.ofReal_ne_top hsum_ne_top,
      ENNReal.toReal_ofReal hstep_nn,
      ENNReal.toReal_sum fun o _ => ENNReal.mul_ne_top ENNReal.ofReal_ne_top (hyo_fin o)] at h1
    refine h1.trans (le_of_eq ?_)
    congr 1
    refine sum_congr rfl fun o _ => ?_
    rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (M.obsProb_nonneg b x o)]
  have hmem : ((L + 1 : ℕ) : ℝ) * y - (PhiHat b y).toReal ≤ Ghat_of_dual PhiHat (L + 1) b :=
    le_csSup hbdd ⟨y, hy_nn, hphi_fin, rfl⟩
  have hafter : M.after (Ghat_of_dual PhiHat L) b x - ε ≤
      ∑ o, M.obsProb b x o * ((L : ℝ) * yo o - (PhiHat (M.post b x o) (yo o)).toReal) := by
    have hsub_sum : M.after (Ghat_of_dual PhiHat L) b x - ε =
        ∑ o, M.obsProb b x o * (Ghat_of_dual PhiHat L (M.post b x o) - ε) := by
      unfold after
      simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, M.obsProb_sum_one, one_mul]
    rw [hsub_sum]
    exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hyo_gt o).le (M.obsProb_nonneg b x o)
  have halg : M.adv b x + (L : ℝ) * M.expLearnYield b x +
      ∑ o, M.obsProb b x o * ((L : ℝ) * yo o - (PhiHat (M.post b x o) (yo o)).toReal) =
      ((L + 1 : ℕ) : ℝ) * y -
        ((-M.adv b x + y) + ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo o)).toReal) := by
    have hsplit : ∑ o, M.obsProb b x o * ((L : ℝ) * yo o - (PhiHat (M.post b x o) (yo o)).toReal) =
        (L : ℝ) * (∑ o, M.obsProb b x o * yo o) -
          ∑ o, M.obsProb b x o * (PhiHat (M.post b x o) (yo o)).toReal := by
      simp_rw [mul_sub, sum_sub_distrib, mul_sum]
      congr 1
      exact sum_congr rfl fun o _ => by ring
    rw [hsplit, hyo_sum]
    push_cast
    ring
  unfold Qhat
  linarith

/-! ## Section 4: Concrete `barrierModel` Witnesses (Procrastination & End Anchor) -/

section BarrierWitnesses
open Classical

private lemma bm_obsProb_fair_false (o : Bool) :
    barrierModel.obsProb fairPrior false o = if o = false then 1 else 0 := by
  cases o <;> simp [obsProb, barrierModel, fairPrior]

private lemma bm_obsProb_fair_true (o : Bool) :
    barrierModel.obsProb fairPrior true o = (1 / 2 : ℝ) := by
  cases o <;> simp [obsProb, barrierModel, fairPrior]

private lemma bm_post_fair_false_false :
    barrierModel.post fairPrior false false = fairPrior := by
  have h1 : barrierModel.obsProb fairPrior false false = 1 := by simp [bm_obsProb_fair_false]
  ext ω
  simp only [post, h1, one_ne_zero, ↓reduceDIte]
  simp [barrierModel]

private lemma bm_post_fair_true (o : Bool) :
    barrierModel.post fairPrior true o = pointBelief o := by
  have h1 : barrierModel.obsProb fairPrior true o = (1 / 2 : ℝ) := bm_obsProb_fair_true o
  have hne : barrierModel.obsProb fairPrior true o ≠ 0 := by rw [h1]; norm_num
  ext ω; simp only [post, hne, ↓reduceDIte]; rw [h1]
  cases o <;> cases ω <;> simp [barrierModel, fairPrior, pointBelief]

private lemma bm_meanPay_fair_false : barrierModel.meanPay fairPrior false = 0 := by
  simp [meanPay, barrierModel, fairPrior]

private lemma bm_meanPay_fair_true : barrierModel.meanPay fairPrior true = -1 := by
  simp [meanPay, barrierModel, fairPrior]; norm_num

private lemma bm_greedyPay_fair : barrierModel.greedyPay fairPrior = 0 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x
    · rw [bm_meanPay_fair_false]
    · rw [bm_meanPay_fair_true]; norm_num
  · rw [← bm_meanPay_fair_false]
    exact barrierModel.meanPay_le_greedyPay fairPrior false

private lemma bm_expLearnYield_fair_false :
    barrierModel.expLearnYield fairPrior false = 0 := by
  rw [barrierModel.expLearnYield_eq, Fintype.sum_bool]
  simp [bm_obsProb_fair_false, bm_post_fair_false_false]

private lemma bm_expLearnYield_fair_true :
    barrierModel.expLearnYield fairPrior true = 1 / 2 := by
  have h := activation_horizon_barrier.2.2
  simpa [expLearnYield] using h

private lemma bm_point_ne_fair (o : Bool) : pointBelief o ≠ fairPrior := by
  intro h
  have h0 : (pointBelief o).p true = fairPrior.p true := congrArg (fun b => b.p true) h
  cases o <;> simp [pointBelief, fairPrior] at h0

private lemma bm_G_point (o : Bool) (L : ℕ) : barrierModel.G L (pointBelief o) = 0 := by
  apply le_antisymm _ (barrierModel.learningValue_nonneg L (pointBelief o))
  have hev : barrierModel.evpi (pointBelief o) = 0 := by
    unfold evpi bestWorldPay
    cases o
    · have hgp : barrierModel.greedyPay (pointBelief false) = 0 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_
          cases x <;> simp [meanPay, barrierModel, pointBelief]
        · calc (0 : ℝ) = barrierModel.meanPay (pointBelief false) false := by
                simp [meanPay, barrierModel, pointBelief]
            _ ≤ _ := barrierModel.meanPay_le_greedyPay _ false
      have hbw : (univ.sup' univ_nonempty fun x : Bool => barrierModel.pay false x) = 0 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> simp [barrierModel]
        · exact le_sup' (f := fun x : Bool => barrierModel.pay false x) (mem_univ false)
      rw [Fintype.sum_bool, hgp, hbw]; simp [pointBelief]
    · have hgp : barrierModel.greedyPay (pointBelief true) = 1 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_
          cases x <;> simp [meanPay, barrierModel, pointBelief]
        · calc (1 : ℝ) = barrierModel.meanPay (pointBelief true) true := by
                simp [meanPay, barrierModel, pointBelief]
            _ ≤ _ := barrierModel.meanPay_le_greedyPay _ true
      have hbw : (univ.sup' univ_nonempty fun x : Bool => barrierModel.pay true x) = 1 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> simp [barrierModel]
        · exact le_sup' (f := fun x : Bool => barrierModel.pay true x) (mem_univ true)
      rw [Fintype.sum_bool, hgp, hbw]; simp [pointBelief]
  have hle := barrierModel.G_cont_le_evpi (Nat.cast_nonneg L) (pointBelief o)
  rw [barrierModel.G_cont_nat, hev, mul_zero] at hle
  exact hle

/-- Helper: any policy choosing `false` at `fairPrior` for every `k < L` earns `V_pol = 0`. -/
private lemma bm_V_pol_stay (π : Policy Bool Bool) :
    ∀ L : ℕ, (∀ k < L, π k fairPrior = false) → barrierModel.V_pol π L fairPrior = 0
  | 0, _ => rfl
  | L + 1, hstay => by
      have hL : π L fairPrior = false := hstay L (Nat.lt_succ_self L)
      have hprev : barrierModel.V_pol π L fairPrior = 0 :=
        bm_V_pol_stay π L fun k hk => hstay k (Nat.lt_succ_of_lt hk)
      simp only [V_pol, hL, bm_meanPay_fair_false, zero_add, after, Fintype.sum_bool,
        bm_obsProb_fair_false, bm_post_fair_false_false, hprev]
      norm_num

/-- **Witness 1 (Anchored Procrastination — Tightness of Linear-in-`L` Value-Error Loss):**
    Define `Ghat_anchor` with exact terminal anchor `Ghat_anchor 0 _ = 0` and a constant `+1`
    overestimate on `fairPrior` for `k ≥ 1` (agreeing with `G` everywhere else). Then:
    (1) `|Ghat_anchor k b - G k b| ≤ 1` for EVERY `k` and EVERY `b` (and `= 0` at `k = 0`);
    (2) Every greedy policy for `Ghat_anchor` MUST choose `false` (stay) at `fairPrior` at EVERY
        horizon `L ≥ 0` (strictly beating `true` by at least `+1/2`);
    (3) For EVERY `L ≥ 4`, `W L fairPrior - V_pol π L fairPrior = (L - 3) / 2` (exact linear loss);
    (4) Its on-path belief-expectation Bellman slack is NONZERO (`1` at `k = 0` [horizon 1],
        `1/2` at `k ≥ 3` [horizon `≥ 4`]), summing to `1 + (L - 3) / 2 = Ghat_anchor L fairPrior - G_pol π L fairPrior`. -/
noncomputable def Ghat_anchor (k : ℕ) (b : Belief Bool) : ℝ :=
  if k = 0 then 0 else if b = fairPrior then barrierModel.G k fairPrior + 1 else barrierModel.G k b

theorem barrierModel_procrastination_anchored :
    (∀ k b, |Ghat_anchor k b - barrierModel.G k b| ≤ 1) ∧
    (∀ b, Ghat_anchor 0 b = 0) ∧
    (∀ π : Policy Bool Bool, barrierModel.IsGreedyFor Ghat_anchor π →
      (∀ L, π L fairPrior = false) ∧
      (∀ L ≥ 4,
        barrierModel.W L fairPrior - barrierModel.V_pol π L fairPrior = ((L : ℝ) - 3) / 2 ∧
        barrierModel.polSum π (fun k b' => Ghat_anchor (k + 1) b' - barrierModel.T_boot Ghat_anchor k b')
          (Ghat_anchor 0) L fairPrior = ((L : ℝ) - 1) / 2)) := by
  have herr : ∀ k b, |Ghat_anchor k b - barrierModel.G k b| ≤ 1 := by
    intro k b
    unfold Ghat_anchor
    split_ifs with hk hf
    · subst hk; simp [barrierModel.G_zero]
    · subst hf; norm_num
    · simp
  have h0 : ∀ b, Ghat_anchor 0 b = 0 := fun b => by simp [Ghat_anchor]
  have hQ_false : ∀ L : ℕ, barrierModel.Qhat Ghat_anchor L fairPrior false = Ghat_anchor L fairPrior := by
    intro L
    unfold Qhat adv after
    rw [bm_meanPay_fair_false, bm_greedyPay_fair, bm_expLearnYield_fair_false, Fintype.sum_bool]
    simp [bm_obsProb_fair_false, bm_post_fair_false_false]
  have hQ_true : ∀ L : ℕ, barrierModel.Qhat Ghat_anchor L fairPrior true = -1 + (L : ℝ) / 2 := by
    intro L
    have ha : barrierModel.after (Ghat_anchor L) fairPrior true = 0 := by
      unfold after
      rw [Fintype.sum_bool]
      have hp : ∀ o : Bool, Ghat_anchor L (pointBelief o) = 0 := by
        intro o
        unfold Ghat_anchor
        split_ifs with hk hf
        · rfl
        · exact (bm_point_ne_fair o hf).elim
        · exact bm_G_point o L
      simp [bm_obsProb_fair_true, bm_post_fair_true, hp]
    unfold Qhat adv
    rw [bm_meanPay_fair_true, bm_greedyPay_fair, bm_expLearnYield_fair_true, ha]
    ring
  have hstrict : ∀ L : ℕ,
      barrierModel.Qhat Ghat_anchor L fairPrior true <
        barrierModel.Qhat Ghat_anchor L fairPrior false := by
    intro L
    rw [hQ_false L, hQ_true L]
    rcases L with _ | _ | _ | _ | k
    · simp [Ghat_anchor]
    · simp [Ghat_anchor, activation_horizon_barrier.1 1 (by omega)]; norm_num
    · simp [Ghat_anchor, activation_horizon_barrier.1 2 (by omega)]
    · simp [Ghat_anchor, activation_horizon_barrier.1 3 (by omega)]; norm_num
    · have hge := (activation_horizon_barrier.2.1 (k + 4) (by omega)).1
      simp only [Ghat_anchor, Nat.succ_ne_zero, ↓reduceIte, hge]
      push_cast
      linarith
  refine ⟨herr, h0, fun π hπ => ?_⟩
  have hstay : ∀ L, π L fairPrior = false := by
    intro L
    cases hx : π L fairPrior
    · rfl
    · have hge : barrierModel.Qhat Ghat_anchor L fairPrior false ≤
          barrierModel.Qhat Ghat_anchor L fairPrior true := by
        have h1 := barrierModel.Qhat_le_T_boot Ghat_anchor L fairPrior false
        rw [← hπ L fairPrior, hx] at h1
        exact h1
      linarith [hstrict L]
  refine ⟨hstay, fun L hL => ?_⟩
  have hV : barrierModel.V_pol π L fairPrior = 0 := bm_V_pol_stay π L fun k _ => hstay k
  have hG : barrierModel.G L fairPrior = ((L : ℝ) - 3) / 2 := (activation_horizon_barrier.2.1 L hL).1
  have hW : barrierModel.W L fairPrior = ((L : ℝ) - 3) / 2 := by
    have := hG; unfold G at this; rw [bm_greedyPay_fair, mul_zero, sub_zero] at this; exact this
  have hGpol : barrierModel.G_pol π L fairPrior = 0 := by
    unfold G_pol; rw [hV, bm_greedyPay_fair, mul_zero, sub_zero]
  have hslack := barrierModel.hatG_sub_G_pol_eq Ghat_anchor π hπ L fairPrior
  have hL0 : L ≠ 0 := by omega
  have hGL : Ghat_anchor L fairPrior = ((L : ℝ) - 1) / 2 := by
    simp only [Ghat_anchor, hL0, ↓reduceIte, hG]; ring
  constructor
  · rw [hW, hV, sub_zero]
  · rw [← hslack, hGL, hGpol, sub_zero]

/-- **Witness 2 (Unanchored Terminal Claim With Identically Zero Interior Bellman Residual):**
    For any `N ≥ 4` and constant `c ≥ (N - 3) / 2`, define `Ghat_const k b = c` on `fairPrior`
    (for ALL `k ≥ 0`, including `k = 0`) and `0` elsewhere. Then:
    (1) At EVERY interior step `k < N`, the Bellman residual at `fairPrior` is IDENTICALLY ZERO:
        `T_boot Ghat_const k fairPrior = Ghat_const (k + 1) fairPrior = c`;
    (2) There exists a greedy policy `π` for `Ghat_const` on all `k < N` that stays at `fairPrior`
        for all `N` episodes (and for `c > (N - 3) / 2`, EVERY greedy policy MUST stay);
    (3) Yet at horizon `N`, `W N fairPrior - V_pol π N fairPrior = (N - 3) / 2`, with 100% of the
        gap `Ghat_const N - G_pol π N = c` coming from the unanchored terminal term `Ghat_const 0 = c`.
    Taking `c = (N - 3) / 2` even makes `Ghat_const N fairPrior = G N fairPrior` exact at the start! -/
noncomputable def Ghat_const (c : ℝ) (_k : ℕ) (b : Belief Bool) : ℝ :=
  if b = fairPrior then c else 0

theorem barrierModel_unanchored_zero_residual {N : ℕ} (hN : 4 ≤ N) {c : ℝ}
    (hc : ((N : ℝ) - 3) / 2 ≤ c) :
    (∀ k < N, barrierModel.T_boot (Ghat_const c) k fairPrior = Ghat_const c (k + 1) fairPrior) ∧
    ((((N : ℝ) - 3) / 2 < c) →
      ∀ π : Policy Bool Bool,
        (∀ k < N, barrierModel.Qhat (Ghat_const c) k fairPrior (π k fairPrior) =
          barrierModel.T_boot (Ghat_const c) k fairPrior) →
        ∀ k < N, π k fairPrior = false) ∧
    (∀ π : Policy Bool Bool, (∀ k < N, π k fairPrior = false) →
      (∀ k < N, barrierModel.Qhat (Ghat_const c) k fairPrior (π k fairPrior) =
        barrierModel.T_boot (Ghat_const c) k fairPrior) ∧
      barrierModel.W N fairPrior - barrierModel.V_pol π N fairPrior = ((N : ℝ) - 3) / 2 ∧
      barrierModel.polSum π
        (fun k b' => Ghat_const c (k + 1) b' - barrierModel.T_boot (Ghat_const c) k b')
        (fun _ => 0) N fairPrior = 0 ∧
      barrierModel.polSum π
        (fun k b' => Ghat_const c (k + 1) b' - barrierModel.T_boot (Ghat_const c) k b')
        (Ghat_const c 0) N fairPrior = c) := by
  have hQ_false : ∀ k : ℕ, barrierModel.Qhat (Ghat_const c) k fairPrior false = c := by
    intro k
    unfold Qhat adv after
    rw [bm_meanPay_fair_false, bm_greedyPay_fair, bm_expLearnYield_fair_false, Fintype.sum_bool]
    simp [bm_obsProb_fair_false, bm_post_fair_false_false, Ghat_const]
  have hQ_true : ∀ k : ℕ, barrierModel.Qhat (Ghat_const c) k fairPrior true = -1 + (k : ℝ) / 2 := by
    intro k
    have ha : barrierModel.after (Ghat_const c k) fairPrior true = 0 := by
      unfold after
      rw [Fintype.sum_bool]
      simp [bm_obsProb_fair_true, bm_post_fair_true, Ghat_const, bm_point_ne_fair]
    unfold Qhat adv
    rw [bm_meanPay_fair_true, bm_greedyPay_fair, bm_expLearnYield_fair_true, ha]
    ring
  have hT_eq : ∀ k < N, barrierModel.T_boot (Ghat_const c) k fairPrior = c := by
    intro k hk
    have hk_le : (k : ℝ) ≤ (N : ℝ) - 1 := by
      have : k + 1 ≤ N := hk
      have : (k : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast this
      linarith
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      cases x
      · rw [hQ_false k]
      · rw [hQ_true k]; linarith
    · have hge := barrierModel.Qhat_le_T_boot (Ghat_const c) k fairPrior false
      linarith [hQ_false k]
  have hres0 : ∀ k < N, barrierModel.T_boot (Ghat_const c) k fairPrior = Ghat_const c (k + 1) fairPrior := by
    intro k hk
    rw [hT_eq k hk]
    simp [Ghat_const]
  have hstrict_stay : (((N : ℝ) - 3) / 2 < c) →
      ∀ π : Policy Bool Bool,
        (∀ k < N, barrierModel.Qhat (Ghat_const c) k fairPrior (π k fairPrior) =
          barrierModel.T_boot (Ghat_const c) k fairPrior) →
        ∀ k < N, π k fairPrior = false := by
    intro hlt π hgr k hk
    have hk_le : (k : ℝ) ≤ (N : ℝ) - 1 := by
      have : k + 1 ≤ N := hk
      have : (k : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast this
      linarith
    cases hx : π k fairPrior
    · rfl
    · have heq := hgr k hk
      rw [hx, hQ_true k, hT_eq k hk] at heq
      linarith
  refine ⟨hres0, hstrict_stay, fun π hstay => ?_⟩
  have hgreedy : ∀ k < N, barrierModel.Qhat (Ghat_const c) k fairPrior (π k fairPrior) =
      barrierModel.T_boot (Ghat_const c) k fairPrior := by
    intro k hk
    rw [hstay k hk, hQ_false k, hT_eq k hk]
  have hV : barrierModel.V_pol π N fairPrior = 0 := bm_V_pol_stay π N hstay
  have hW : barrierModel.W N fairPrior = ((N : ℝ) - 3) / 2 := by
    have hG := (activation_horizon_barrier.2.1 N hN).1
    unfold G at hG; rw [bm_greedyPay_fair, mul_zero, sub_zero] at hG; exact hG
  have hps : ∀ (term : Belief Bool → ℝ) (m : ℕ), m ≤ N →
      barrierModel.polSum π
        (fun k b' => Ghat_const c (k + 1) b' - barrierModel.T_boot (Ghat_const c) k b')
        term m fairPrior = term fairPrior := by
    intro term m
    induction m with
    | zero => intro _; rfl
    | succ m ih =>
        intro hm
        have hm_lt : m < N := hm
        have hstep0 : Ghat_const c (m + 1) fairPrior - barrierModel.T_boot (Ghat_const c) m fairPrior = 0 := by
          rw [hres0 m hm_lt, sub_self]
        simp only [polSum, hstep0, zero_add, hstay m hm_lt, after, Fintype.sum_bool,
          bm_obsProb_fair_false, bm_post_fair_false_false]
        have hih := ih (Nat.le_of_lt hm_lt)
        rw [hih]
        norm_num
  refine ⟨hgreedy, by rw [hW, hV, sub_zero], hps (fun _ => 0) N le_rfl, ?_⟩
  rw [hps (Ghat_const c 0) N le_rfl]
  simp [Ghat_const]

end BarrierWitnesses

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.hatG_sub_G_pol_eq
#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_le_bellman_defect
#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_le_uniform_bellman_err
#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_le_on_path_of_super
#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_le_value_err
#print axioms SelfBootstrapRegret.EpisodicBayesModel.loss_le_dual_err
#print axioms SelfBootstrapRegret.EpisodicBayesModel.dual_subsolution_gives_super
#print axioms SelfBootstrapRegret.EpisodicBayesModel.barrierModel_procrastination_anchored
#print axioms SelfBootstrapRegret.EpisodicBayesModel.barrierModel_unanchored_zero_residual
