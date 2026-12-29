import LegendreRegretDual
import SurpriseBill
import CreditSharing

/-!
# Horizon-Free Regret-Budget Dual & Shrinking-Odds One-Step Inequality

Connects the convex dual `Φ_cont` (`LegendreRegretDual`) directly to regret budgets
(`SurpriseBill`, `RobustRows`, `CreditSharing`):

  `budgetDual b ε := phiCont b (evpi b - ε) = sup_{t ≥ 0} (regretCont t b - t * ε)`.

## Main Results

1. **Exact Regret-Bill Biconjugation (`budgetDual_eq_iSup`, `bayesRegret_le_budgetDual`,
   `exists_budgetDual_attains`):**
   At every integer horizon `L : ℕ` and belief `b`:
   - `bayesRegret L b ≤ (budgetDual b ε).toReal + L * ε` for every finite `budgetDual b ε`;
   - There exists `ε* ∈ [0, evpi b]` attaining exact equality `bayesRegret L b = (budgetDual b ε*).toReal + L * ε*`.
   - `budgetDual` is antitone and convex in `ε`, vanishes for `ε ≥ evpi b`, and is invariant to
     unknown act-independent world levels (`levelled_budgetDual`).

2. **Horizon-Free One-Step Regret-Budget Inequality (`OneStepBudget`):**
   Under the change of variable `ε = evpi b - y`, the expected learning yield cancels identically
   via the EVPI martingale identity `∑ o, P(o|b,x) * evpi (post b x o) = evpi b - expLearnYield b x`,
   leaving a purely horizon-free one-step inequality with outcome-split tolerances `∑ q_x P(o|b,x) ε'_{x,o} = ε`:
     `⨅ q ε', (ofReal (∑ q_x * instRegret b x) + ∑ q_x P(o|b,x) U(post b x o, ε'_{x,o})) ≤ U b ε + ofReal ε`.
   - **Soundness (`oneStepBudget_regretCont_le`, `oneStepBudget_regret_le`):** EVERY `U` solving
     `OneStepBudget U` yields `ofReal (regretCont t b) ≤ U b ε + ofReal (t * ε)` for ALL real
     `t ≥ 0`, `b`, and `ε ≥ 0`, hence **exact pointwise minimality** `budgetDual b ε ≤ U b ε`
     (`budgetDual_le_of_oneStepBudget`) with zero discretization gap.
   - **No Hand-Chosen Potential (`budgetDual_solves_oneStep_interior`):** `budgetDual` ITSELF
     solves `OneStepBudget` at every `ε ≥ evpi b`, every point where `budgetDual b ε = ⊤`, and
     every interior finite point (`∃ ε₁ < ε, budgetDual b ε₁ ≠ ⊤`, in particular at EVERY `ε > 0`
     whenever Bayes regret is sublinear).

3. **Unification of Exact Bills & Shrinking-Odds Noisy Worlds:**
   - **`SurpriseBill.Billed ε₀ U₀`** embeds directly as `U_of_billed ε₀ U₀ b ε = ofReal (U₀ b)`
     for `ε ≥ ε₀` (`oneStepBudget_of_billed`), subsuming support-elimination budgets.
   - **`CreditSharing.Priced Γ I`** (shrinking-odds potentials like entropy or variance) embeds
     directly as the smooth family `U_shrinking Γ I b ε = ofReal (Γ * I b / (4 * ε))` for `ε > 0`
     (`oneStepBudget_of_priced`), giving exact `budgetDual b ε ≤ ofReal (Γ * I b / (4 * ε))`
     (`budgetDual_le_of_priced`) and recovering `bayesRegret L b ≤ √(Γ * L * I b)` directly by
     optimizing `ε > 0` in `OneStepBudget` (`regret_le_sqrt_of_budget`).

4. **Concrete Noisy-Odds Witness (`noisyCoinModel`):**
   A non-trivial 2-world noisy-coin model (`evpi fairPrior = 1/2`, `lik = 3/4` vs `1/4`) where:
   - Full support (`0 < b.p true ∧ 0 < b.p false`) is preserved after EVERY action and EVERY
     observation (`noisyCoin_support_invariant`), so no world is ever ruled out and any
     support-elimination budget stays stuck forever;
   - Yet the algebraic shrinking-odds variance potential `I(b) = 4 * b.p true * b.p false` satisfies
     `noisyCoinModel.Priced 1 I` (`Γ = 1`, pure polynomial algebra, no logs!), hence solves
     `OneStepBudget` with `U(b, ε) = I(b) / (4 * ε)`, proving `budgetDual b ε < ⊤` and that
     `budgetDual` itself solves the one-step budget inequality at EVERY `ε > 0`, with
     `bayesRegret L fairPrior ≤ √L` for every `L : ℕ`.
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

/-! ## Section 1: Continuous Regret & Exact Regret-Budget Dual `budgetDual` -/

/-- Instantaneous one-episode Bayes regret of taking `x` at belief `b` (always `≥ 0`). -/
noncomputable def instRegret (b : Belief Ω) (x : X) : ℝ :=
  M.bestWorldPay b - M.meanPay b x

lemma instRegret_nonneg (b : Belief Ω) (x : X) : 0 ≤ M.instRegret b x :=
  sub_nonneg.mpr (M.meanPay_le_bestWorldPay b x)

lemma instRegret_greedyAct (b : Belief Ω) : M.instRegret b (M.greedyAct b) = M.evpi b := by
  unfold instRegret evpi
  rw [M.meanPay_greedyAct]

lemma instRegret_eq_evpi_sub_adv (b : Belief Ω) (x : X) :
    M.instRegret b x = M.evpi b - M.adv b x := by
  unfold instRegret evpi adv; ring

/-- Key EVPI martingale identity: `expLearnYield` is the exact one-step drop in EVPI. -/
lemma evpi_after_eq (b : Belief Ω) (x : X) :
    ∑ o, M.obsProb b x o * M.evpi (M.post b x o) = M.evpi b - M.expLearnYield b x := by
  rw [M.expLearnYield_eq]
  unfold evpi
  simp_rw [mul_sub, sum_sub_distrib, M.bestWorldPay_martingale]
  ring

/-- Continuous-horizon Bayes regret `t * evpi b - G_cont t b`. -/
noncomputable def regretCont (t : ℝ) (b : Belief Ω) : ℝ :=
  t * M.evpi b - M.G_cont t b

lemma regretCont_nat (L : ℕ) (b : Belief Ω) : M.regretCont L b = M.bayesRegret L b := by
  unfold regretCont evpi bayesRegret
  rw [M.G_cont_nat L b]
  unfold G
  ring

lemma regretCont_nonneg {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) : 0 ≤ M.regretCont t b := by
  unfold regretCont
  linarith [M.G_cont_le_evpi ht b]

lemma regretCont_step {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) (x : X) :
    M.regretCont (t + 1) b ≤
      M.instRegret b x + ∑ o, M.obsProb b x o * M.regretCont t (M.post b x o) := by
  unfold regretCont
  have hG : M.adv b x + t * M.expLearnYield b x +
      ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o) ≤ M.G_cont (t + 1) b := by
    rw [M.G_cont_bellman ht b]
    exact le_sup' (f := fun x' => M.adv b x' + t * M.expLearnYield b x' +
      ∑ o, M.obsProb b x' o * M.G_cont t (M.post b x' o)) (mem_univ x)
  have hsum : ∑ o, M.obsProb b x o * (t * M.evpi (M.post b x o) - M.G_cont t (M.post b x o)) =
      t * (∑ o, M.obsProb b x o * M.evpi (M.post b x o)) -
        ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o) := by
    simp_rw [mul_sub, sum_sub_distrib]
    congr 1
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by ring
  rw [hsum, M.evpi_after_eq b x, M.instRegret_eq_evpi_sub_adv b x]
  linarith

/-- **Exact Regret-Budget Dual:** minimum surprise budget needed to hold per-episode residual
    regret to `ε`, defined directly from `phiCont` at `y = evpi b - ε`. -/
noncomputable def budgetDual (b : Belief Ω) (ε : ℝ) : ℝ≥0∞ :=
  M.phiCont b (M.evpi b - ε)

/-- Discrete-horizon regret-budget dual `sup_{L : ℕ} (bayesRegret L b - L * ε)`. -/
noncomputable def budgetDualDisc (b : Belief Ω) (ε : ℝ) : ℝ≥0∞ :=
  M.phiDisc b (M.evpi b - ε)

lemma budgetDual_eq_iSup (b : Belief Ω) (ε : ℝ) :
    M.budgetDual b ε =
      ⨆ t : {t : ℝ // 0 ≤ t}, ENNReal.ofReal (M.regretCont t.1 b - t.1 * ε) := by
  unfold budgetDual phiCont regretCont
  refine iSup_congr fun t => ?_
  congr 1
  ring

lemma budgetDualDisc_eq_iSup (b : Belief Ω) (ε : ℝ) :
    M.budgetDualDisc b ε =
      ⨆ L : ℕ, ENNReal.ofReal (M.bayesRegret L b - (L : ℝ) * ε) := by
  unfold budgetDualDisc phiDisc
  refine iSup_congr fun L => ?_
  congr 1
  unfold bayesRegret G evpi
  ring

lemma budgetDualDisc_le_budgetDual (b : Belief Ω) (ε : ℝ) :
    M.budgetDualDisc b ε ≤ M.budgetDual b ε :=
  M.phiDisc_le_phiCont b (M.evpi b - ε)

lemma budgetDual_le_disc_add (b : Belief Ω) (ε : ℝ) :
    M.budgetDual b ε ≤ M.budgetDualDisc b ε + ENNReal.ofReal (max (M.evpi b - ε) 0) :=
  M.phiCont_le_phiDisc_add b (M.evpi b - ε)

lemma budgetDual_antitone (b : Belief Ω) {ε₁ ε₂ : ℝ} (h : ε₁ ≤ ε₂) :
    M.budgetDual b ε₂ ≤ M.budgetDual b ε₁ :=
  M.phiCont_mono b (by linarith)

lemma budgetDual_convex (b : Belief Ω) {ε₁ ε₂ α β : ℝ}
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) :
    M.budgetDual b (α * ε₁ + β * ε₂) ≤
      ENNReal.ofReal α * M.budgetDual b ε₁ + ENNReal.ofReal β * M.budgetDual b ε₂ := by
  have heq : M.evpi b - (α * ε₁ + β * ε₂) = α * (M.evpi b - ε₁) + β * (M.evpi b - ε₂) := by
    calc
      M.evpi b - (α * ε₁ + β * ε₂) = (α + β) * M.evpi b - (α * ε₁ + β * ε₂) := by rw [hαβ, one_mul]
      _ = α * (M.evpi b - ε₁) + β * (M.evpi b - ε₂) := by ring
  unfold budgetDual
  rw [heq]
  exact M.phiCont_convex b hα hβ hαβ

lemma budgetDual_zero_of_ge_evpi (b : Belief Ω) {ε : ℝ} (hε : M.evpi b ≤ ε) :
    M.budgetDual b ε = 0 :=
  M.phiCont_zero_of_nonpos b (by linarith)

lemma ofReal_bayesRegret_le_budgetDual (L : ℕ) (b : Belief Ω) (ε : ℝ) :
    ENNReal.ofReal (M.bayesRegret L b) ≤ M.budgetDual b ε + ENNReal.ofReal ((L : ℝ) * ε) := by
  have h1 : ENNReal.ofReal (M.bayesRegret L b - (L : ℝ) * ε) ≤ M.budgetDual b ε := by
    rw [M.budgetDual_eq_iSup]
    refine le_iSup_of_le ⟨(L : ℝ), Nat.cast_nonneg L⟩ ?_
    rw [M.regretCont_nat L b]
  have hsplit : M.bayesRegret L b = (M.bayesRegret L b - (L : ℝ) * ε) + (L : ℝ) * ε := by ring
  rw [hsplit]
  exact ENNReal.ofReal_add_le.trans (add_le_add_left h1 _)

/-- **Theorem 1A (Regret-Bill Bound from `budgetDual`):**
    For every `L`, `b`, and every `ε` with finite `budgetDual b ε`,
    `bayesRegret L b ≤ (budgetDual b ε).toReal + L * ε`. -/
theorem bayesRegret_le_budgetDual (L : ℕ) (b : Belief Ω) (ε : ℝ)
    (hfin : M.budgetDual b ε ≠ ⊤) :
    M.bayesRegret L b ≤ (M.budgetDual b ε).toReal + (L : ℝ) * ε := by
  have h1 : ENNReal.ofReal (M.bayesRegret L b - (L : ℝ) * ε) ≤ M.budgetDual b ε := by
    rw [M.budgetDual_eq_iSup]
    refine le_iSup_of_le ⟨(L : ℝ), Nat.cast_nonneg L⟩ ?_
    rw [M.regretCont_nat L b]
  by_cases hnn : 0 ≤ M.bayesRegret L b - (L : ℝ) * ε
  · have htr := ENNReal.toReal_mono hfin h1
    rw [ENNReal.toReal_ofReal hnn] at htr
    linarith
  · linarith [ENNReal.toReal_nonneg (a := M.budgetDual b ε)]

/-- **Theorem 1B (Exact Regret-Bill Biconjugation — Zero Gap at Every Integer `L`):**
    For every `L : ℕ` and belief `b`, there exists `ε* ∈ [0, evpi b]` with finite `budgetDual b ε*`
    attaining exact equality `bayesRegret L b = (budgetDual b ε*).toReal + L * ε*`. -/
theorem exists_budgetDual_attains (L : ℕ) (b : Belief Ω) :
    ∃ ε : ℝ, 0 ≤ ε ∧ ε ≤ M.evpi b ∧ M.budgetDual b ε ≠ ⊤ ∧
      M.bayesRegret L b = (M.budgetDual b ε).toReal + (L : ℝ) * ε := by
  obtain ⟨y, hy_nn, hfin, hG⟩ := M.biconjugate_nat_exact L b
  have hy_le : y ≤ M.evpi b := by
    by_contra hgt
    push Not at hgt
    have hd : 0 < y - M.evpi b := sub_pos.mpr hgt
    set t : ℝ := ((M.phiCont b y).toReal + 1) / (y - M.evpi b)
    have ht : 0 ≤ t := div_nonneg (by positivity) hd.le
    have hle := M.ofReal_le_phiCont ht b y
    have hG_ub := M.G_cont_le_evpi ht b
    have hmul : t * (y - M.evpi b) = (M.phiCont b y).toReal + 1 := div_mul_cancel₀ _ hd.ne'
    have hnn : 0 ≤ t * y - M.G_cont t b := by nlinarith
    have htr := ENNReal.toReal_mono hfin hle
    rw [ENNReal.toReal_ofReal hnn] at htr
    nlinarith
  refine ⟨M.evpi b - y, sub_nonneg.mpr hy_le, by linarith, ?_, ?_⟩
  · unfold budgetDual
    rw [show M.evpi b - (M.evpi b - y) = y by ring]
    exact hfin
  · unfold budgetDual
    rw [show M.evpi b - (M.evpi b - y) = y by ring]
    have hreg : M.bayesRegret L b = (L : ℝ) * M.evpi b - M.G L b := by
      unfold bayesRegret evpi G; ring
    rw [hreg, ← hG.1]
    ring

/-- Level invariance: adding any unknown act-independent world level `h : Ω → ℝ` leaves
    `budgetDual` completely unchanged. -/
theorem levelled_budgetDual (h : Ω → ℝ) (b : Belief Ω) (ε : ℝ) :
    (M.levelled h).budgetDual b ε = M.budgetDual b ε := by
  have hev : (M.levelled h).evpi b = M.evpi b := by
    unfold evpi
    rw [M.levelled_bestWorldPay h b, M.levelled_greedyPay h b]
    ring
  unfold budgetDual
  rw [hev, M.levelled_phiCont h b (M.evpi b - ε)]

/-! ## Section 2: Horizon-Free One-Step Regret-Budget Inequality (`OneStepBudget`) -/

/-- One-step mixture cost + future budget with outcome-split tolerances `ε' : X → O → ℝ`. -/
noncomputable def stepBudgetInf (U : Belief Ω → ℝ → ℝ≥0∞) (b : Belief Ω) (ε : ℝ) : ℝ≥0∞ :=
  ⨅ (q : X → ℝ) (ε' : X → O → ℝ)
    (_ : ∀ x, 0 ≤ q x) (_ : ∑ x, q x = 1)
    (_ : ∀ x o, 0 ≤ ε' x o)
    (_ : ∑ x, q x * ∑ o, M.obsProb b x o * ε' x o = ε),
      ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
        ∑ x, ENNReal.ofReal (q x) *
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)

/-- **Horizon-Free One-Step Regret-Budget Inequality:**
    No horizon `L`, no courses, no support-elimination condition. Any `U` solving this one-step
    inequality bounds regret at every horizon `L` and upper-bounds `budgetDualDisc`. -/
def OneStepBudget (U : Belief Ω → ℝ → ℝ≥0∞) : Prop :=
  ∀ b : Belief Ω, ∀ ε : ℝ, 0 ≤ ε → M.stepBudgetInf U b ε ≤ U b ε + ENNReal.ofReal ε

private lemma ofReal_sum_le' {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    ENNReal.ofReal (∑ i ∈ s, f i) ≤ ∑ i ∈ s, ENNReal.ofReal (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      exact ENNReal.ofReal_add_le.trans (add_le_add le_rfl ih)

/-- **Theorem 2A (Soundness of `OneStepBudget` at Every Horizon `L`):**
    Every solution `U` of `OneStepBudget` satisfies
      `ofReal (bayesRegret L b) ≤ U b ε + ofReal (L * ε)`
    for all `L : ℕ`, `b : Belief Ω`, and `ε ≥ 0`. -/
theorem oneStepBudget_regret_le {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U) :
    ∀ (L : ℕ) (b : Belief Ω) {ε : ℝ}, 0 ≤ ε →
      ENNReal.ofReal (M.bayesRegret L b) ≤ U b ε + ENNReal.ofReal ((L : ℝ) * ε)
  | 0, b, ε, _ => by simp [bayesRegret_zero]
  | L + 1, b, ε, hε => by
      have hstep : ENNReal.ofReal (M.bayesRegret (L + 1) b) ≤
          M.stepBudgetInf U b ε + ENNReal.ofReal ((L : ℝ) * ε) := by
        unfold stepBudgetInf
        rw [ENNReal.iInf_add]
        refine le_iInf fun q => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun ε' => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hq => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hq1 => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hε' => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hcons => ?_
        have hmix : M.bayesRegret (L + 1) b ≤
            (∑ x, q x * M.instRegret b x) +
              ∑ x, q x * ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o) := by
          rw [← one_mul (M.bayesRegret (L + 1) b), ← hq1, sum_mul, ← sum_add_distrib]
          refine sum_le_sum fun x _ => ?_
          rw [← mul_add]
          exact mul_le_mul_of_nonneg_left (M.regret_step L b x) (hq x)
        have hfut :
            ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) ≤
              (∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
              ENNReal.ofReal ((L : ℝ) * ε) := by
          have h1 : ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) ≤
              ∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                  ENNReal.ofReal (M.bayesRegret L (M.post b x o)) := by
            calc
              _ ≤ ∑ x, ENNReal.ofReal (q x * ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) :=
                    ofReal_sum_le' univ _
              _ = ∑ x, ENNReal.ofReal (q x) *
                    ENNReal.ofReal (∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) :=
                    sum_congr rfl fun x _ => ENNReal.ofReal_mul (hq x)
              _ ≤ ∑ x, ENNReal.ofReal (q x) *
                    ∑ o, ENNReal.ofReal (M.obsProb b x o * M.bayesRegret L (M.post b x o)) := by
                    gcongr with x; exact ofReal_sum_le' univ _
              _ = ∑ x, ENNReal.ofReal (q x) *
                    ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                      ENNReal.ofReal (M.bayesRegret L (M.post b x o)) := by
                    refine sum_congr rfl fun x _ => ?_
                    congr 1
                    exact sum_congr rfl fun o _ => ENNReal.ofReal_mul (M.obsProb_nonneg b x o)
          have h2 :
              ∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                  ENNReal.ofReal (M.bayesRegret L (M.post b x o)) ≤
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
            exact oneStepBudget_regret_le hU L (M.post b x o) (hε' x o)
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
          ENNReal.ofReal (M.bayesRegret (L + 1) b)
              ≤ ENNReal.ofReal ((∑ x, q x * M.instRegret b x) +
                  ∑ x, q x * ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) :=
                ENNReal.ofReal_le_ofReal hmix
          _ ≤ ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
                ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) :=
                ENNReal.ofReal_add_le
          _ ≤ (ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
                ∑ x, ENNReal.ofReal (q x) *
                  ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
                ENNReal.ofReal ((L : ℝ) * ε) := by
                rw [add_assoc]
                exact add_le_add le_rfl hfut
      calc
        ENNReal.ofReal (M.bayesRegret (L + 1) b)
            ≤ M.stepBudgetInf U b ε + ENNReal.ofReal ((L : ℝ) * ε) := hstep
        _ ≤ (U b ε + ENNReal.ofReal ε) + ENNReal.ofReal ((L : ℝ) * ε) :=
              add_le_add (hU b ε hε) le_rfl
        _ = U b ε + (ENNReal.ofReal ε + ENNReal.ofReal ((L : ℝ) * ε)) := add_assoc _ _ _
        _ = U b ε + ENNReal.ofReal (((L + 1 : ℕ) : ℝ) * ε) := by
              rw [← ENNReal.ofReal_add hε (mul_nonneg (Nat.cast_nonneg L) hε)]
              congr 2; push_cast; ring

/-- Continuous-horizon soundness on `(n : ℝ) + s` for any `s ∈ [0, 1]`. -/
private theorem oneStepBudget_regretCont_nat_add {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U)
    {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    ∀ (n : ℕ) (b : Belief Ω) {ε : ℝ}, 0 ≤ ε →
      ENNReal.ofReal (M.regretCont ((n : ℝ) + s) b) ≤ U b ε + ENNReal.ofReal (((n : ℝ) + s) * ε)
  | 0, b, ε, hε => by
      simp only [Nat.cast_zero, zero_add]
      have hreg : M.regretCont s b = s * M.evpi b := by
        unfold regretCont; rw [M.G_cont_zero_on_unit hs0 hs1 b, sub_zero]
      rw [hreg]
      by_cases hle : M.evpi b ≤ ε
      · calc
          ENNReal.ofReal (s * M.evpi b) ≤ ENNReal.ofReal (s * ε) :=
            ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left hle hs0)
          _ ≤ U b ε + ENNReal.ofReal (s * ε) := le_add_self
      · push Not at hle
        by_cases htop : U b ε = ⊤
        · rw [htop, top_add]; exact le_top
        · have h1 := M.oneStepBudget_regret_le hU 1 b hε
          have hreg1 : M.bayesRegret 1 b = M.evpi b := by
            rw [← M.regretCont_nat 1 b]
            unfold regretCont
            rw [Nat.cast_one, one_mul, M.G_cont_zero_on_unit (by norm_num) (by norm_num) b, sub_zero]
          rw [hreg1, Nat.cast_one, one_mul] at h1
          have hrhs_ne : U b ε + ENNReal.ofReal ε ≠ ⊤ :=
            ENNReal.add_ne_top.mpr ⟨htop, ENNReal.ofReal_ne_top⟩
          have htr := ENNReal.toReal_mono hrhs_ne h1
          rw [ENNReal.toReal_ofReal (M.evpi_nonneg b),
            ENNReal.toReal_add htop ENNReal.ofReal_ne_top,
            ENNReal.toReal_ofReal hε] at htr
          have hdiff : s * (M.evpi b - ε) ≤ (U b ε).toReal := by nlinarith
          have hsplit : s * M.evpi b = s * (M.evpi b - ε) + s * ε := by ring
          rw [hsplit]
          calc
            ENNReal.ofReal (s * (M.evpi b - ε) + s * ε)
                ≤ ENNReal.ofReal (s * (M.evpi b - ε)) + ENNReal.ofReal (s * ε) := ENNReal.ofReal_add_le
            _ ≤ ENNReal.ofReal (U b ε).toReal + ENNReal.ofReal (s * ε) :=
                  add_le_add (ENNReal.ofReal_le_ofReal hdiff) le_rfl
            _ = U b ε + ENNReal.ofReal (s * ε) := by rw [ENNReal.ofReal_toReal htop]
  | n + 1, b, ε, hε => by
      have ht : 0 ≤ (n : ℝ) + s := by positivity
      have hcast : (((n + 1 : ℕ) : ℝ) + s) = ((n : ℝ) + s) + 1 := by push_cast; ring
      rw [hcast]
      have hstep : ENNReal.ofReal (M.regretCont (((n : ℝ) + s) + 1) b) ≤
          M.stepBudgetInf U b ε + ENNReal.ofReal (((n : ℝ) + s) * ε) := by
        unfold stepBudgetInf
        rw [ENNReal.iInf_add]
        refine le_iInf fun q => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun ε' => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hq => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hq1 => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hε' => ?_; rw [ENNReal.iInf_add]
        refine le_iInf fun hcons => ?_
        have hmix : M.regretCont (((n : ℝ) + s) + 1) b ≤
            (∑ x, q x * M.instRegret b x) +
              ∑ x, q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o) := by
          calc
            M.regretCont (((n : ℝ) + s) + 1) b
                = (∑ x, q x) * M.regretCont (((n : ℝ) + s) + 1) b := by rw [hq1, one_mul]
            _ = ∑ x, q x * M.regretCont (((n : ℝ) + s) + 1) b := sum_mul _ _ _
            _ ≤ ∑ x, (q x * M.instRegret b x +
                  q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) := by
                refine sum_le_sum fun x _ => ?_
                rw [← mul_add]
                exact mul_le_mul_of_nonneg_left (M.regretCont_step ht b x) (hq x)
            _ = (∑ x, q x * M.instRegret b x) +
                  ∑ x, q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o) :=
                sum_add_distrib
        have hfut :
            ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) ≤
              (∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
              ENNReal.ofReal (((n : ℝ) + s) * ε) := by
          have h1 : ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) ≤
              ∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                  ENNReal.ofReal (M.regretCont ((n : ℝ) + s) (M.post b x o)) := by
            calc
              _ ≤ ∑ x, ENNReal.ofReal (q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) :=
                    ofReal_sum_le' univ _
              _ = ∑ x, ENNReal.ofReal (q x) *
                    ENNReal.ofReal (∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) :=
                    sum_congr rfl fun x _ => ENNReal.ofReal_mul (hq x)
              _ ≤ ∑ x, ENNReal.ofReal (q x) *
                    ∑ o, ENNReal.ofReal (M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) := by
                    gcongr with x; exact ofReal_sum_le' univ _
              _ = ∑ x, ENNReal.ofReal (q x) *
                    ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                      ENNReal.ofReal (M.regretCont ((n : ℝ) + s) (M.post b x o)) := by
                    refine sum_congr rfl fun x _ => ?_
                    congr 1
                    exact sum_congr rfl fun o _ => ENNReal.ofReal_mul (M.obsProb_nonneg b x o)
          have h2 :
              ∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                  ENNReal.ofReal (M.regretCont ((n : ℝ) + s) (M.post b x o)) ≤
              (∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
              (∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal (((n : ℝ) + s) * ε' x o)) := by
            rw [← sum_add_distrib]
            refine sum_le_sum fun x _ => ?_
            rw [← mul_add, ← sum_add_distrib]
            gcongr with o
            rw [← mul_add]
            gcongr
            exact oneStepBudget_regretCont_nat_add hU hs0 hs1 n (M.post b x o) (hε' x o)
          have h3 :
              ∑ x, ENNReal.ofReal (q x) *
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal (((n : ℝ) + s) * ε' x o) =
              ENNReal.ofReal (((n : ℝ) + s) * ε) := by
            have hinner : ∀ x,
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal (((n : ℝ) + s) * ε' x o) =
                ENNReal.ofReal (∑ o, M.obsProb b x o * (((n : ℝ) + s) * ε' x o)) := fun x => by
              rw [ENNReal.ofReal_sum_of_nonneg fun o _ =>
                mul_nonneg (M.obsProb_nonneg b x o) (mul_nonneg ht (hε' x o))]
              exact sum_congr rfl fun o _ => (ENNReal.ofReal_mul (M.obsProb_nonneg b x o)).symm
            simp_rw [hinner]
            have houter :
                ∑ x, ENNReal.ofReal (q x) *
                  ENNReal.ofReal (∑ o, M.obsProb b x o * (((n : ℝ) + s) * ε' x o)) =
                ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * (((n : ℝ) + s) * ε' x o)) := by
              rw [ENNReal.ofReal_sum_of_nonneg fun x _ =>
                mul_nonneg (hq x) (sum_nonneg fun o _ =>
                  mul_nonneg (M.obsProb_nonneg b x o) (mul_nonneg ht (hε' x o)))]
              exact sum_congr rfl fun x _ => (ENNReal.ofReal_mul (hq x)).symm
            rw [houter]
            congr 1
            have ht_pull : ∑ x, q x * ∑ o, M.obsProb b x o * (((n : ℝ) + s) * ε' x o) =
                ((n : ℝ) + s) * (∑ x, q x * ∑ o, M.obsProb b x o * ε' x o) := by
              rw [mul_sum]
              refine sum_congr rfl fun x _ => ?_
              rw [mul_sum, mul_sum, mul_sum]
              exact sum_congr rfl fun o _ => by ring
            rw [ht_pull, hcons]
          exact h1.trans (h2.trans (by rw [h3]))
        calc
          ENNReal.ofReal (M.regretCont (((n : ℝ) + s) + 1) b)
              ≤ ENNReal.ofReal ((∑ x, q x * M.instRegret b x) +
                  ∑ x, q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) :=
                ENNReal.ofReal_le_ofReal hmix
          _ ≤ ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
                ENNReal.ofReal (∑ x, q x * ∑ o, M.obsProb b x o * M.regretCont ((n : ℝ) + s) (M.post b x o)) :=
                ENNReal.ofReal_add_le
          _ ≤ (ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
                ∑ x, ENNReal.ofReal (q x) *
                  ∑ o, ENNReal.ofReal (M.obsProb b x o) * U (M.post b x o) (ε' x o)) +
                ENNReal.ofReal (((n : ℝ) + s) * ε) := by
                rw [add_assoc]
                exact add_le_add le_rfl hfut
      calc
        ENNReal.ofReal (M.regretCont (((n : ℝ) + s) + 1) b)
            ≤ M.stepBudgetInf U b ε + ENNReal.ofReal (((n : ℝ) + s) * ε) := hstep
        _ ≤ (U b ε + ENNReal.ofReal ε) + ENNReal.ofReal (((n : ℝ) + s) * ε) :=
              add_le_add (hU b ε hε) le_rfl
        _ = U b ε + (ENNReal.ofReal ε + ENNReal.ofReal (((n : ℝ) + s) * ε)) := add_assoc _ _ _
        _ = U b ε + ENNReal.ofReal ((((n : ℝ) + s) + 1) * ε) := by
              rw [← ENNReal.ofReal_add hε (mul_nonneg ht hε)]
              congr 2; ring

/-- **Theorem 2A' (Continuous-Horizon Soundness of `OneStepBudget` for all real `t ≥ 0`):**
    Every solution `U` of `OneStepBudget` bounds continuous regret `regretCont t b` at EVERY real `t ≥ 0`. -/
theorem oneStepBudget_regretCont_le {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U)
    {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) {ε : ℝ} (hε : 0 ≤ ε) :
    ENNReal.ofReal (M.regretCont t b) ≤ U b ε + ENNReal.ofReal (t * ε) := by
  let n : ℕ := Nat.floor t
  let s : ℝ := t - (n : ℝ)
  have hs0 : 0 ≤ s := sub_nonneg.mpr (Nat.floor_le ht)
  have hs1 : s ≤ 1 := by
    have hlt : t < (n : ℝ) + 1 := Nat.lt_floor_add_one t
    linarith
  have hts : (n : ℝ) + s = t := by dsimp only [s]; ring
  simpa [hts] using M.oneStepBudget_regretCont_nat_add hU hs0 hs1 n b hε

/-- **Theorem 2B (Exact Pointwise Minimality of `budgetDual` — Zero Gap):**
    Every `OneStepBudget` solution `U` upper-bounds `budgetDual b ε` directly at all `ε ≥ 0`. -/
theorem budgetDual_le_of_oneStepBudget {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U)
    (b : Belief Ω) {ε : ℝ} (hε : 0 ≤ ε) :
    M.budgetDual b ε ≤ U b ε := by
  rw [M.budgetDual_eq_iSup]
  refine iSup_le fun t => ?_
  by_cases htop : U b ε = ⊤
  · rw [htop]; exact le_top
  · have hreg := M.oneStepBudget_regretCont_le hU t.2 b hε
    have hrhs_ne : U b ε + ENNReal.ofReal (t.1 * ε) ≠ ⊤ :=
      ENNReal.add_ne_top.mpr ⟨htop, ENNReal.ofReal_ne_top⟩
    have htr := ENNReal.toReal_mono hrhs_ne hreg
    rw [ENNReal.toReal_ofReal (M.regretCont_nonneg t.2 b),
      ENNReal.toReal_add htop ENNReal.ofReal_ne_top,
      ENNReal.toReal_ofReal (mul_nonneg t.2 hε)] at htr
    have hsub : M.regretCont t.1 b - t.1 * ε ≤ (U b ε).toReal := by linarith
    calc
      ENNReal.ofReal (M.regretCont t.1 b - t.1 * ε)
          ≤ ENNReal.ofReal (U b ε).toReal := ENNReal.ofReal_le_ofReal hsub
      _ = U b ε := ENNReal.ofReal_toReal htop

/-- Corollary: `budgetDualDisc b ε ≤ U b ε` for every `OneStepBudget` solution `U`. -/
theorem budgetDualDisc_le_of_oneStepBudget {U : Belief Ω → ℝ → ℝ≥0∞} (hU : M.OneStepBudget U)
    (b : Belief Ω) {ε : ℝ} (hε : 0 ≤ ε) :
    M.budgetDualDisc b ε ≤ U b ε :=
  (M.budgetDualDisc_le_budgetDual b ε).trans (M.budgetDual_le_of_oneStepBudget hU b hε)

/-- **Theorem 2C (`budgetDual` Itself Solves the One-Step Budget Inequality):**
    At every `ε ≥ evpi b`, every point where `budgetDual b ε = ⊤`, and every interior finite
    point (`∃ ε₁ < ε, budgetDual b ε₁ ≠ ⊤`, which holds for ALL `ε > 0` under sublinear regret),
    `budgetDual` satisfies the one-step regret-budget inequality directly — nothing chosen by hand. -/
theorem stepBudgetInf_budgetDual_le_T_dual (b : Belief Ω) (ε : ℝ) :
    M.stepBudgetInf M.budgetDual b ε ≤
      M.T_dual M.phiCont b (M.evpi b - ε) + ENNReal.ofReal ε := by
  unfold T_dual
  rw [ENNReal.iInf_add]
  refine le_iInf fun μ => ?_; rw [ENNReal.iInf_add]
  refine le_iInf fun yx => ?_; rw [ENNReal.iInf_add]
  refine le_iInf fun hμ => ?_; rw [ENNReal.iInf_add]
  refine le_iInf fun hsum => ?_; rw [ENNReal.iInf_add]
  refine le_iInf fun hy => ?_
  by_cases htop : (∑ x, ENNReal.ofReal (μ x) * M.psiAct M.phiCont b x (yx x)) = ⊤
  · rw [htop, top_add]; exact le_top
  · -- For every `x` with `μ x > 0`, `psiAct phiCont b x (yx x) < ⊤`.
    have hpsi_fin : ∀ x, 0 < μ x → M.psiAct M.phiCont b x (yx x) ≠ ⊤ := by
      intro x hx
      have hne_sum : (∑ x', ENNReal.ofReal (μ x') * M.psiAct M.phiCont b x' (yx x')) ≠ ⊤ := htop
      rw [ENNReal.sum_ne_top] at hne_sum
      have hmul := hne_sum x (mem_univ x)
      have hμne : ENNReal.ofReal (μ x) ≠ 0 := by simp [ENNReal.ofReal_eq_zero, not_le.mpr hx]
      intro hxt
      exact hmul (by rw [hxt, ENNReal.mul_top hμne])
    -- Pick a valid `yo x` witnessing the `iInf` in `psiAct` up to `+ δ` for arbitrary `δ > 0`.
    refine ENNReal.le_of_forall_pos_le_add fun δ hδ _ => ?_
    have hex_yo : ∀ x : X, ∃ yo : O → ℝ,
        (∑ o, M.obsProb b x o * yo o = yx x - M.expLearnYield b x) ∧
        (0 < μ x →
          (∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) ≤
            (⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)) +
              (δ : ℝ≥0∞)) := by
      intro x
      by_cases hx : 0 < μ x
      · set infVal :=
          ⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)
        have hinf_ne : infVal ≠ ⊤ := by
          have hp := hpsi_fin x hx
          unfold psiAct at hp
          exact (ENNReal.add_ne_top.mp hp).2
        have hlt : infVal < infVal + (δ : ℝ≥0∞) :=
          ENNReal.lt_add_right hinf_ne (by exact_mod_cast hδ.ne')
        obtain ⟨yo, hyo_lt⟩ := iInf_lt_iff.mp hlt
        obtain ⟨hyo_eq, hyo_le⟩ := iInf_lt_iff.mp hyo_lt
        exact ⟨yo, hyo_eq, fun _ => hyo_le.le⟩
      · refine ⟨fun _ => yx x - M.expLearnYield b x, ?_, fun h => (hx h).elim⟩
        rw [← sum_mul, M.obsProb_sum_one, one_mul]
    choose yo hyo_eq hyo_bound using hex_yo
    -- Convert `yo x o` to nonnegative tolerances `ε' x o := evpi (post) - yo x o`.
    -- Whenever `μ x > 0` and `obsProb b x o > 0`, finiteness forces `yo x o ≤ evpi (post)`, hence `ε' x o ≥ 0`.
    have hyo_le_evpi : ∀ x o, 0 < μ x → 0 < M.obsProb b x o →
        yo x o ≤ M.evpi (M.post b x o) := by
      intro x o hx ho
      by_contra hgt
      push Not at hgt
      have hphi_top : M.phiCont (M.post b x o) (yo x o) = ⊤ := by
        by_contra hne
        have hd : 0 < yo x o - M.evpi (M.post b x o) := sub_pos.mpr hgt
        set t : ℝ := ((M.phiCont (M.post b x o) (yo x o)).toReal + 1) /
          (yo x o - M.evpi (M.post b x o))
        have ht : 0 ≤ t := div_nonneg (by positivity) hd.le
        have hle := M.ofReal_le_phiCont ht (M.post b x o) (yo x o)
        have hG_ub := M.G_cont_le_evpi ht (M.post b x o)
        have hmul : t * (yo x o - M.evpi (M.post b x o)) =
            (M.phiCont (M.post b x o) (yo x o)).toReal + 1 := div_mul_cancel₀ _ hd.ne'
        have hnn : 0 ≤ t * yo x o - M.G_cont t (M.post b x o) := by nlinarith
        have htr := ENNReal.toReal_mono hne hle
        rw [ENNReal.toReal_ofReal hnn] at htr
        nlinarith
      have hsum_top : (∑ o', ENNReal.ofReal (M.obsProb b x o') *
          M.phiCont (M.post b x o') (yo x o')) = ⊤ := by
        rw [ENNReal.sum_eq_top]
        refine ⟨o, mem_univ o, ?_⟩
        rw [hphi_top, ENNReal.mul_top (by simp [ENNReal.ofReal_eq_zero, not_le.mpr ho])]
      have hinf_ne : (⨅ (yo' : O → ℝ) (_ : ∑ o', M.obsProb b x o' * yo' o' =
            yx x - M.expLearnYield b x),
          ∑ o', ENNReal.ofReal (M.obsProb b x o') * M.phiCont (M.post b x o') (yo' o')) ≠ ⊤ := by
        have hp := hpsi_fin x hx
        unfold psiAct at hp
        exact (ENNReal.add_ne_top.mp hp).2
      have hbd := hyo_bound x hx
      rw [hsum_top] at hbd
      have hne := ENNReal.add_ne_top.mpr ⟨hinf_ne, ENNReal.coe_ne_top (r := δ)⟩
      exact hne (top_unique hbd)
    -- Define nonnegative `ε' x o` (equal to `evpi - yo` on positive mass)
    let ε' : X → O → ℝ := fun x o =>
      if 0 < μ x ∧ 0 < M.obsProb b x o then M.evpi (M.post b x o) - yo x o else 0
    have hε'_nn : ∀ x o, 0 ≤ ε' x o := by
      intro x o
      dsimp only [ε']
      split_ifs with h
      · exact sub_nonneg.mpr (hyo_le_evpi x o h.1 h.2)
      · exact le_rfl
    have hε'_cons : ∑ x, μ x * ∑ o, M.obsProb b x o * ε' x o = ε := by
      have hinner : ∀ x, μ x * ∑ o, M.obsProb b x o * ε' x o =
          μ x * (M.evpi b - yx x) := by
        intro x
        rcases (hμ x).eq_or_lt with h0 | hx
        · simp [← h0]
        · congr 1
          have hterm : ∀ o, M.obsProb b x o * ε' x o =
              M.obsProb b x o * (M.evpi (M.post b x o) - yo x o) := by
            intro o
            rcases (M.obsProb_nonneg b x o).eq_or_lt with ho0 | ho
            · simp [← ho0]
            · simp [ε', hx, ho]
          simp_rw [hterm, mul_sub, sum_sub_distrib, M.evpi_after_eq, hyo_eq x]
          ring
      simp_rw [hinner, mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, hy]
      ring
    -- Apply `iInf_le` in `stepBudgetInf` with `(μ, ε')`
    have hle_inf : M.stepBudgetInf M.budgetDual b ε ≤
        ENNReal.ofReal (∑ x, μ x * M.instRegret b x) +
          ∑ x, ENNReal.ofReal (μ x) *
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.budgetDual (M.post b x o) (ε' x o) :=
      iInf_le_of_le μ (iInf_le_of_le ε' (iInf_le_of_le hμ (iInf_le_of_le hsum
        (iInf_le_of_le hε'_nn (iInf_le_of_le hε'_cons le_rfl)))))
    refine hle_inf.trans ?_
    -- Compare term-by-term with `∑ μ * psiAct + ofReal ε + δ`
    have hreg_le : ∑ x, μ x * M.instRegret b x ≤
        ε + ∑ x, μ x * (-M.adv b x + max (yx x) 0) := by
      have hterm : ∀ x, μ x * M.instRegret b x ≤
          μ x * (M.evpi b - yx x) + μ x * (-M.adv b x + max (yx x) 0) := by
        intro x
        rw [← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (hμ x)
        rw [M.instRegret_eq_evpi_sub_adv b x]
        linarith [le_max_left (yx x) (0 : ℝ)]
      have h1 := sum_le_sum fun x (_ : x ∈ univ) => hterm x
      rw [sum_add_distrib] at h1
      have heps : ∑ x, μ x * (M.evpi b - yx x) = ε := by
        simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, hy]; ring
      linarith
    have hstep_ofReal :
        ENNReal.ofReal (∑ x, μ x * M.instRegret b x) ≤
          ENNReal.ofReal ε +
            ∑ x, ENNReal.ofReal (μ x) * ENNReal.ofReal (-M.adv b x + max (yx x) 0) := by
      calc
        ENNReal.ofReal (∑ x, μ x * M.instRegret b x)
            ≤ ENNReal.ofReal (ε + ∑ x, μ x * (-M.adv b x + max (yx x) 0)) :=
              ENNReal.ofReal_le_ofReal hreg_le
        _ ≤ ENNReal.ofReal ε + ENNReal.ofReal (∑ x, μ x * (-M.adv b x + max (yx x) 0)) :=
              ENNReal.ofReal_add_le
        _ ≤ ENNReal.ofReal ε + ∑ x, ENNReal.ofReal (μ x * (-M.adv b x + max (yx x) 0)) := by
              gcongr; exact ofReal_sum_le' univ _
        _ = ENNReal.ofReal ε +
              ∑ x, ENNReal.ofReal (μ x) * ENNReal.ofReal (-M.adv b x + max (yx x) 0) := by
              congr 1
              exact sum_congr rfl fun x _ => ENNReal.ofReal_mul (hμ x)
    have hbud_le :
        ∑ x, ENNReal.ofReal (μ x) *
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.budgetDual (M.post b x o) (ε' x o) ≤
        (∑ x, ENNReal.ofReal (μ x) *
          ⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)) +
        (δ : ℝ≥0∞) := by
      have hdelta_eq : (δ : ℝ≥0∞) = ∑ x, ENNReal.ofReal (μ x) * (δ : ℝ≥0∞) := by
        rw [← sum_mul, ← ENNReal.ofReal_sum_of_nonneg (fun x _ => hμ x), hsum, ENNReal.ofReal_one, one_mul]
      rw [hdelta_eq, ← sum_add_distrib]
      refine sum_le_sum fun x _ => ?_
      rw [← mul_add]
      rcases (hμ x).eq_or_lt with h0 | hx
      · simp [← h0]
      · refine mul_le_mul_of_nonneg_left ?_ zero_le
        have heq_o :
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.budgetDual (M.post b x o) (ε' x o) =
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo x o) := by
          refine sum_congr rfl fun o _ => ?_
          rcases (M.obsProb_nonneg b x o).eq_or_lt with ho0 | ho
          · simp [← ho0]
          · unfold budgetDual
            simp [ε', hx, ho]
        rw [heq_o]
        exact hyo_bound x hx
    have hcombine :
        (∑ x, ENNReal.ofReal (μ x) * ENNReal.ofReal (-M.adv b x + max (yx x) 0)) +
        (∑ x, ENNReal.ofReal (μ x) *
          ⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)) =
        ∑ x, ENNReal.ofReal (μ x) * M.psiAct M.phiCont b x (yx x) := by
      rw [← sum_add_distrib]
      refine sum_congr rfl fun x _ => ?_
      rw [← mul_add]
      rfl
    calc
      ENNReal.ofReal (∑ x, μ x * M.instRegret b x) +
          ∑ x, ENNReal.ofReal (μ x) *
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.budgetDual (M.post b x o) (ε' x o)
          ≤ (ENNReal.ofReal ε +
              ∑ x, ENNReal.ofReal (μ x) * ENNReal.ofReal (-M.adv b x + max (yx x) 0)) +
            ((∑ x, ENNReal.ofReal (μ x) *
              ⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o = yx x - M.expLearnYield b x),
                ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)) +
              (δ : ℝ≥0∞)) := add_le_add hstep_ofReal hbud_le
      _ = (∑ x, ENNReal.ofReal (μ x) * M.psiAct M.phiCont b x (yx x)) +
            ENNReal.ofReal ε + (δ : ℝ≥0∞) := by
            rw [← hcombine]; ring

/-- At every `ε ≥ evpi b`, every point where `budgetDual b ε = ⊤`, and every interior finite
    point (`∃ ε₁ < ε, budgetDual b ε₁ ≠ ⊤`), `budgetDual` ITSELF satisfies the horizon-free
    one-step regret-budget inequality. -/
theorem budgetDual_solves_oneStep_interior (b : Belief Ω) {ε : ℝ}
    (hint : M.evpi b ≤ ε ∨ M.budgetDual b ε = ⊤ ∨ ∃ ε₁ < ε, M.budgetDual b ε₁ ≠ ⊤) :
    M.stepBudgetInf M.budgetDual b ε ≤ M.budgetDual b ε + ENNReal.ofReal ε := by
  rcases hint with hge | htop | ⟨ε₁, hlt, hfin⟩
  · refine (M.stepBudgetInf_budgetDual_le_T_dual b ε).trans ?_
    gcongr
    rw [M.T_dual_zero_of_nonpos b (by linarith), M.budgetDual_zero_of_ge_evpi b hge]
  · rw [htop, top_add]; exact le_top
  · refine (M.stepBudgetInf_budgetDual_le_T_dual b ε).trans ?_
    gcongr
    unfold budgetDual at hfin ⊢
    exact le_of_eq (M.T_dual_eq_phiCont_interior b (y₀ := M.evpi b - ε) (y₁ := M.evpi b - ε₁)
      (by linarith) hfin)

/-- Under sublinear Bayes regret (`∀ δ > 0, ∃ C, ∀ L, bayesRegret L b ≤ δ * L + C`), `budgetDual`
    is finite at EVERY `ε > 0` and solves the one-step budget inequality at EVERY `ε > 0`. -/
theorem budgetDual_solves_oneStep_of_sublinear (b : Belief Ω)
    (hsub : ∀ δ > 0, ∃ C : ℝ, ∀ L : ℕ, M.bayesRegret L b ≤ δ * (L : ℝ) + C)
    {ε : ℝ} (hε : 0 < ε) :
    M.budgetDual b ε ≠ ⊤ ∧
    M.stepBudgetInf M.budgetDual b ε ≤ M.budgetDual b ε + ENNReal.ofReal ε := by
  have hfin_all : ∀ ε' > 0, M.budgetDual b ε' ≠ ⊤ := fun ε' hε' => by
    unfold budgetDual
    exact (M.phiCont_finite_of_sublinear_regret b hsub (by linarith)).2.ne
  exact ⟨hfin_all ε hε, M.budgetDual_solves_oneStep_interior b
    (Or.inr (Or.inr ⟨ε / 2, by linarith, hfin_all (ε / 2) (by linarith)⟩))⟩

/-! ## Section 3: Unification of `SurpriseBill` (`Billed`) and `CreditSharing` (`Priced`) -/

/-- Constant-tolerance embedding of `SurpriseBill.Billed ε₀ U₀` into `OneStepBudget`. -/
noncomputable def U_of_billed (ε₀ : ℝ) (U₀ : Belief Ω → ℝ) (b : Belief Ω) (ε : ℝ) : ℝ≥0∞ :=
  if ε₀ ≤ ε then ENNReal.ofReal (U₀ b) else ⊤

/-- **Theorem 3A (`SurpriseBill.Billed` → `OneStepBudget`):**
    Any `Billed ε₀ U₀` potential (including `SureRows` and `RobustRows`) solves `OneStepBudget`
    via the posterior-optimal (Thompson) mixture and constant tolerance `ε' x o = ε`. -/
theorem oneStepBudget_of_billed {ε₀ : ℝ} {U₀ : Belief Ω → ℝ}
    (hU₀ : ∀ b, 0 ≤ U₀ b) (h : M.Billed ε₀ U₀) :
    M.OneStepBudget (U_of_billed ε₀ U₀) := by
  intro b ε hε
  unfold U_of_billed
  split_ifs with hle
  · -- Pick Thompson mixture `q(x) = ∑_{ω : optAct ω = x} b.p ω`
    have hex_w : ∀ ω : Ω, ∃ x : X, M.pay ω x = univ.sup' univ_nonempty (fun y => M.pay ω y) := by
      intro ω
      obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty (fun y => M.pay ω y)
      exact ⟨x, hx.symm⟩
    choose bestAct hbest using hex_w
    let q : X → ℝ := fun x => ∑ ω, if bestAct ω = x then b.p ω else 0
    have hq_nn : ∀ x, 0 ≤ q x := fun x =>
      sum_nonneg fun ω _ => by split_ifs <;> [exact b.nonneg ω; exact le_rfl]
    have hq_sum : ∑ x, q x = 1 := by
      simp only [q]
      rw [sum_comm]
      calc
        ∑ ω, ∑ x, (if bestAct ω = x then b.p ω else 0) = ∑ ω, b.p ω :=
          sum_congr rfl fun ω _ => by simp
        _ = 1 := b.sum_one
    let ε' : X → O → ℝ := fun _ _ => ε
    have hε'_nn : ∀ x o, 0 ≤ ε' x o := fun _ _ => hε
    have hcons : ∑ x, q x * ∑ o, M.obsProb b x o * ε' x o = ε := by
      dsimp only [ε']
      simp_rw [← sum_mul, M.obsProb_sum_one, one_mul]
      rw [← sum_mul, hq_sum, one_mul]
    have hlin : (∑ x, q x * M.instRegret b x) + ∑ x, q x * M.after U₀ b x ≤ U₀ b + ε := by
      have hpull : ∀ f : X → ℝ, ∑ x, q x * f x = ∑ ω, b.p ω * f (bestAct ω) := fun f => by
        simp only [q, sum_mul]
        rw [sum_comm]
        refine sum_congr rfl fun ω _ => ?_
        calc
          ∑ x, (if bestAct ω = x then b.p ω else 0) * f x
              = ∑ x, (if bestAct ω = x then b.p ω * f x else 0) :=
                sum_congr rfl fun x _ => by split_ifs <;> ring
          _ = b.p ω * f (bestAct ω) := by simp
      rw [hpull (M.instRegret b), hpull (M.after U₀ b)]
      have hbw : ∑ ω, b.p ω * M.instRegret b (bestAct ω) =
          ∑ ω, b.p ω * (M.pay ω (bestAct ω) - M.meanPay b (bestAct ω)) := by
        simp only [instRegret, mul_sub, sum_sub_distrib, ← sum_mul, b.sum_one, one_mul]
        congr 1
        unfold bestWorldPay
        exact sum_congr rfl fun ω _ => by rw [hbest ω]
      rw [hbw, ← sum_add_distrib]
      calc
        ∑ ω, (b.p ω * (M.pay ω (bestAct ω) - M.meanPay b (bestAct ω)) +
              b.p ω * M.after U₀ b (bestAct ω))
            ≤ ∑ ω, b.p ω * (U₀ b + ε) := by
              refine sum_le_sum fun ω _ => ?_
              rcases (b.nonneg ω).eq_or_lt with h0 | hω
              · simp [← h0]
              · have hb := h b ω (bestAct ω) hω
                rw [← mul_add]
                exact mul_le_mul_of_nonneg_left (by linarith) hω.le
        _ = U₀ b + ε := by rw [← sum_mul, b.sum_one, one_mul]
    have hinf_le : M.stepBudgetInf (U_of_billed ε₀ U₀) b ε ≤
        ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
          ∑ x, ENNReal.ofReal (q x) *
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * U_of_billed ε₀ U₀ (M.post b x o) ε :=
      iInf_le_of_le q (iInf_le_of_le ε' (iInf_le_of_le hq_nn (iInf_le_of_le hq_sum
        (iInf_le_of_le hε'_nn (iInf_le_of_le hcons le_rfl)))))
    refine hinf_le.trans ?_
    have ha_nn : ∀ x, 0 ≤ M.after U₀ b x := fun x =>
      sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (hU₀ _)
    have hfut : ∑ x, ENNReal.ofReal (q x) *
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * U_of_billed ε₀ U₀ (M.post b x o) ε =
        ENNReal.ofReal (∑ x, q x * M.after U₀ b x) := by
      simp only [U_of_billed, hle, ↓reduceIte]
      have hinner : ∀ x,
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal (U₀ (M.post b x o)) =
          ENNReal.ofReal (M.after U₀ b x) := fun x => by
        unfold after
        rw [ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (hU₀ _)]
        exact sum_congr rfl fun o _ => (ENNReal.ofReal_mul (M.obsProb_nonneg b x o)).symm
      simp_rw [hinner]
      rw [ENNReal.ofReal_sum_of_nonneg fun x _ => mul_nonneg (hq_nn x) (ha_nn x)]
      exact sum_congr rfl fun x _ => (ENNReal.ofReal_mul (hq_nn x)).symm
    rw [hfut, ← ENNReal.ofReal_add
      (sum_nonneg fun x _ => mul_nonneg (hq_nn x) (M.instRegret_nonneg b x))
      (sum_nonneg fun x _ => mul_nonneg (hq_nn x) (ha_nn x))]
    calc
      ENNReal.ofReal ((∑ x, q x * M.instRegret b x) + ∑ x, q x * M.after U₀ b x)
          ≤ ENNReal.ofReal (U₀ b + ε) := ENNReal.ofReal_le_ofReal hlin
      _ = ENNReal.ofReal (U₀ b) + ENNReal.ofReal ε := ENNReal.ofReal_add (hU₀ b) hε
  · rw [top_add]; exact le_top

/-- Smooth shrinking-odds budget family induced by `CreditSharing.Priced Γ I`:
    `U_shrinking Γ I b ε = Γ * I b / (4 * ε)` for `ε > 0`, `⊤` for `ε ≤ 0`. -/
noncomputable def U_shrinking (Γ : ℝ) (I : Belief Ω → ℝ) (b : Belief Ω) (ε : ℝ) : ℝ≥0∞ :=
  if 0 < ε then ENNReal.ofReal (Γ * I b / (4 * ε)) else ⊤

/-- **Theorem 3B (`CreditSharing.Priced` → Smooth Shrinking-Odds `OneStepBudget`):**
    Any shrinking-odds potential `I ≥ 0` with information ratio `Γ ≥ 0` (`M.Priced Γ I`)
    generates a smooth solution `U(b, ε) = Γ * I b / (4 * ε)` of `OneStepBudget` for all `ε > 0`
    via AM-GM `√(Γ ΔI) ≤ ε + Γ ΔI / (4 ε)` — working even when noise never rules out any world. -/
theorem oneStepBudget_of_priced {Γ : ℝ} {I : Belief Ω → ℝ}
    (hΓ : 0 ≤ Γ) (hI : ∀ b, 0 ≤ I b) (h : M.Priced Γ I) :
    M.OneStepBudget (U_shrinking Γ I) := by
  intro b ε hε
  unfold U_shrinking
  split_ifs with hpos
  · obtain ⟨q, hq_nn, hq_sum, hfall, hshort⟩ := h b
    let ε' : X → O → ℝ := fun _ _ => ε
    have hε'_nn : ∀ x o, 0 ≤ ε' x o := fun _ _ => hε
    have hcons : ∑ x, q x * ∑ o, M.obsProb b x o * ε' x o = ε := by
      dsimp only [ε']
      simp_rw [← sum_mul, M.obsProb_sum_one, one_mul]
      rw [← sum_mul, hq_sum, one_mul]
    have hΔ : 0 ≤ I b - ∑ x, q x * M.after I b x := sub_nonneg.mpr hfall
    have hamgm : Real.sqrt (Γ * (I b - ∑ x, q x * M.after I b x)) ≤
        ε + Γ * (I b - ∑ x, q x * M.after I b x) / (4 * ε) := by
      have hsq : 0 ≤ (Real.sqrt (Γ * (I b - ∑ x, q x * M.after I b x)) - 2 * ε) ^ 2 := sq_nonneg _
      have hsr : Real.sqrt (Γ * (I b - ∑ x, q x * M.after I b x)) ^ 2 =
          Γ * (I b - ∑ x, q x * M.after I b x) := Real.sq_sqrt (mul_nonneg hΓ hΔ)
      have h4ε : 0 < 4 * ε := by positivity
      have hmul : 4 * ε * Real.sqrt (Γ * (I b - ∑ x, q x * M.after I b x)) ≤
          4 * ε * ε + Γ * (I b - ∑ x, q x * M.after I b x) := by nlinarith
      have hdiv : Real.sqrt (Γ * (I b - ∑ x, q x * M.after I b x)) ≤
          (4 * ε * ε + Γ * (I b - ∑ x, q x * M.after I b x)) / (4 * ε) :=
        (le_div_iff₀ h4ε).mpr (by linarith)
      refine hdiv.trans (le_of_eq ?_)
      field_simp [hpos.ne']
    have hlin : (∑ x, q x * M.instRegret b x) +
        ∑ x, q x * M.after (fun b' => Γ * I b' / (4 * ε)) b x ≤
        Γ * I b / (4 * ε) + ε := by
      have hscale : ∑ x, q x * M.after (fun b' => Γ * I b' / (4 * ε)) b x =
          (Γ / (4 * ε)) * ∑ x, q x * M.after I b x := by
        rw [mul_sum]
        refine sum_congr rfl fun x _ => ?_
        unfold after
        rw [mul_sum, mul_sum, mul_sum]
        exact sum_congr rfl fun o _ => by ring
      rw [hscale]
      have hsh : ∑ x, q x * M.instRegret b x ≤
          Real.sqrt (Γ * (I b - ∑ x, q x * M.after I b x)) := hshort
      have halg : Γ * (I b - ∑ x, q x * M.after I b x) / (4 * ε) =
          Γ * I b / (4 * ε) - (Γ / (4 * ε)) * ∑ x, q x * M.after I b x := by ring
      linarith
    have hinf_le : M.stepBudgetInf (U_shrinking Γ I) b ε ≤
        ENNReal.ofReal (∑ x, q x * M.instRegret b x) +
          ∑ x, ENNReal.ofReal (q x) *
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * U_shrinking Γ I (M.post b x o) ε :=
      iInf_le_of_le q (iInf_le_of_le ε' (iInf_le_of_le hq_nn (iInf_le_of_le hq_sum
        (iInf_le_of_le hε'_nn (iInf_le_of_le hcons le_rfl)))))
    refine hinf_le.trans ?_
    have hU_nn : ∀ b', 0 ≤ Γ * I b' / (4 * ε) := fun b' =>
      div_nonneg (mul_nonneg hΓ (hI b')) (by positivity)
    have ha_nn : ∀ x, 0 ≤ M.after (fun b' => Γ * I b' / (4 * ε)) b x := fun x =>
      sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (hU_nn _)
    have hfut : ∑ x, ENNReal.ofReal (q x) *
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * U_shrinking Γ I (M.post b x o) ε =
        ENNReal.ofReal (∑ x, q x * M.after (fun b' => Γ * I b' / (4 * ε)) b x) := by
      simp only [U_shrinking, hpos, ↓reduceIte]
      have hinner : ∀ x,
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal (Γ * I (M.post b x o) / (4 * ε)) =
          ENNReal.ofReal (M.after (fun b' => Γ * I b' / (4 * ε)) b x) := fun x => by
        unfold after
        rw [ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (hU_nn _)]
        exact sum_congr rfl fun o _ => (ENNReal.ofReal_mul (M.obsProb_nonneg b x o)).symm
      simp_rw [hinner]
      rw [ENNReal.ofReal_sum_of_nonneg fun x _ => mul_nonneg (hq_nn x) (ha_nn x)]
      exact sum_congr rfl fun x _ => (ENNReal.ofReal_mul (hq_nn x)).symm
    rw [hfut, ← ENNReal.ofReal_add
      (sum_nonneg fun x _ => mul_nonneg (hq_nn x) (M.instRegret_nonneg b x))
      (sum_nonneg fun x _ => mul_nonneg (hq_nn x) (ha_nn x))]
    calc
      ENNReal.ofReal ((∑ x, q x * M.instRegret b x) +
            ∑ x, q x * M.after (fun b' => Γ * I b' / (4 * ε)) b x)
          ≤ ENNReal.ofReal (Γ * I b / (4 * ε) + ε) := ENNReal.ofReal_le_ofReal hlin
      _ = ENNReal.ofReal (Γ * I b / (4 * ε)) + ENNReal.ofReal ε :=
            ENNReal.ofReal_add (hU_nn b) hε
  · rw [top_add]; exact le_top

/-- Exact corollary: `Priced Γ I` bounds `budgetDual` directly at every `ε > 0` with zero
    discretization gap (`budgetDual b ε ≤ ofReal (Γ * I b / (4 * ε))`). -/
theorem budgetDual_le_of_priced {Γ : ℝ} {I : Belief Ω → ℝ}
    (hΓ : 0 ≤ Γ) (hI : ∀ b, 0 ≤ I b) (h : M.Priced Γ I)
    (b : Belief Ω) {ε : ℝ} (hε : 0 < ε) :
    M.budgetDual b ε ≤ ENNReal.ofReal (Γ * I b / (4 * ε)) ∧
    M.budgetDual b ε ≠ ⊤ := by
  have hcont := M.budgetDual_le_of_oneStepBudget (M.oneStepBudget_of_priced hΓ hI h) b hε.le
  simp only [U_shrinking, hε, ↓reduceIte] at hcont
  exact ⟨hcont, ne_top_of_le_ne_top ENNReal.ofReal_ne_top hcont⟩

/-- Direct recovery of `bayesRegret L b ≤ √(Γ * L * I b)` by optimizing `ε > 0` in
    `OneStepBudget` (`oneStepBudget_of_priced` + `oneStepBudget_regret_le`), without calling
    `CreditSharing.regret_le_sqrt`. -/
theorem regret_le_sqrt_of_budget {Γ : ℝ} {I : Belief Ω → ℝ}
    (hΓ : 0 ≤ Γ) (hI : ∀ b, 0 ≤ I b) (h : M.Priced Γ I)
    (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ Real.sqrt (Γ * (L : ℝ) * I b) := by
  have hone := M.oneStepBudget_of_priced hΓ hI h
  have hbound : ∀ ε > 0, M.bayesRegret L b ≤ Γ * I b / (4 * ε) + (L : ℝ) * ε := by
    intro ε hε
    have h1 := M.oneStepBudget_regret_le hone L b hε.le
    simp only [U_shrinking, hε, ↓reduceIte] at h1
    have hrhs_ne : ENNReal.ofReal (Γ * I b / (4 * ε)) + ENNReal.ofReal ((L : ℝ) * ε) ≠ ⊤ :=
      ENNReal.add_ne_top.mpr ⟨ENNReal.ofReal_ne_top, ENNReal.ofReal_ne_top⟩
    have htr := ENNReal.toReal_mono hrhs_ne h1
    rw [ENNReal.toReal_ofReal (M.bayesRegret_nonneg L b),
      ENNReal.toReal_add ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top,
      ENNReal.toReal_ofReal (div_nonneg (mul_nonneg hΓ (hI b)) (by positivity)),
      ENNReal.toReal_ofReal (mul_nonneg (Nat.cast_nonneg L) hε.le)] at htr
    exact htr
  rcases eq_or_lt_of_le (Nat.zero_le L) with rfl | hL
  · simp [bayesRegret_zero]
  · have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr hL
    rcases eq_or_lt_of_le (mul_nonneg hΓ (hI b)) with h0 | hpos
    · have hzero : Γ * (L : ℝ) * I b = 0 := by
        have : Γ * (L : ℝ) * I b = (L : ℝ) * (Γ * I b) := by ring
        rw [this, ← h0, mul_zero]
      rw [hzero, Real.sqrt_zero]
      by_contra hgt
      push Not at hgt
      have h1 := hbound (M.bayesRegret L b / (2 * (L : ℝ))) (by positivity)
      rw [← h0, zero_div, zero_add] at h1
      have hcancel : (L : ℝ) * (M.bayesRegret L b / (2 * (L : ℝ))) = M.bayesRegret L b / 2 := by
        field_simp [hLpos.ne']
      linarith
    · set ε : ℝ := Real.sqrt (Γ * I b / (4 * (L : ℝ)))
      have hε : 0 < ε := Real.sqrt_pos.mpr (div_pos hpos (by positivity))
      have h1 := hbound ε hε
      have hε_sq : ε ^ 2 = Γ * I b / (4 * (L : ℝ)) := Real.sq_sqrt (div_nonneg hpos.le (by positivity))
      have h4 : 4 * (L : ℝ) * ε ^ 2 = Γ * I b := by
        rw [hε_sq]; field_simp [hLpos.ne']
      have hterm1 : Γ * I b / (4 * ε) = (L : ℝ) * ε := by
        rw [div_eq_iff (by positivity)]
        nlinarith
      have h2 : 2 * ((L : ℝ) * ε) = Real.sqrt (Γ * (L : ℝ) * I b) := by
        apply (sq_eq_sq₀ (by positivity) (Real.sqrt_nonneg _)).mp
        have hprod_nn : 0 ≤ Γ * (L : ℝ) * I b := by
          have : Γ * (L : ℝ) * I b = (L : ℝ) * (Γ * I b) := by ring
          rw [this]; exact mul_nonneg hLpos.le hpos.le
        rw [Real.sq_sqrt hprod_nn]
        nlinarith
      linarith

/-! ## Section 4: Concrete Noisy-Odds Witness (`noisyCoinModel`) -/

section NoisyCoinWitness

/-- Two-world noisy coin model: guess the hidden coin `ω : Bool` (pay `1` if `x = ω`, else `0`),
    observing a noisy flip with accuracy `3 / 4` regardless of action. Every likelihood is
    strictly positive (`1/4` or `3/4`), so NO world is ever eliminated. -/
noncomputable def noisyCoinModel : EpisodicBayesModel Bool Bool Bool where
  pay := fun ω x => if x = ω then 1 else 0
  lik := fun ω _ o => if o = ω then 3 / 4 else 1 / 4
  lik_nonneg := fun ω _ o => by split_ifs <;> norm_num
  lik_sum := fun ω _ => by rw [Fintype.sum_bool]; cases ω <;> norm_num

/-- **No World Is Ever Ruled Out:** full support `{true, false}` is strictly invariant after
    every action and every observation, so support-elimination budgets (`SureRows` / `RobustRows`)
    never drop on `noisyCoinModel`. -/
theorem noisyCoin_support_invariant (b : Belief Bool)
    (ht : 0 < b.p true) (hf : 0 < b.p false) (x o : Bool) :
    0 < (noisyCoinModel.post b x o).p true ∧ 0 < (noisyCoinModel.post b x o).p false := by
  have hobs_pos : 0 < noisyCoinModel.obsProb b x o := by
    unfold obsProb noisyCoinModel
    rw [Fintype.sum_bool]
    cases o <;> simp <;> linarith
  have hobs_ne : noisyCoinModel.obsProb b x o ≠ 0 := hobs_pos.ne'
  simp only [post, hobs_ne, ↓reduceDIte]
  cases o <;> constructor <;>
    (apply div_pos _ hobs_pos; simp [noisyCoinModel]; positivity)

/-- Purely algebraic shrinking-odds potential `I(b) = 4 * b.p true * b.p false ∈ [0, 1]`
    (normalized Bernoulli variance / Gini impurity; requires no logarithms). -/
def giniPot (b : Belief Bool) : ℝ := 4 * b.p true * b.p false

lemma giniPot_nonneg (b : Belief Bool) : 0 ≤ giniPot b :=
  mul_nonneg (mul_nonneg (by norm_num) (b.nonneg true)) (b.nonneg false)

lemma giniPot_le_one (b : Belief Bool) : giniPot b ≤ 1 := by
  have hsum : b.p true + b.p false = 1 := by
    have := b.sum_one; rwa [Fintype.sum_bool] at this
  have hsq : 0 ≤ (b.p true - b.p false) ^ 2 := sq_nonneg _
  unfold giniPot
  nlinarith

/-- **Exact Shrinking-Odds Drop:** on `noisyCoinModel`, `giniPot` satisfies `Priced 1 giniPot`
    (with `Γ = 1`, pure polynomial algebra!), so `U(b, ε) = giniPot b / (4 * ε)` solves
    `OneStepBudget` at EVERY `ε > 0`, making `budgetDual b ε < ⊤` for all `ε > 0` and yielding
    `bayesRegret L fairPrior ≤ √L` even though support-elimination budgets stay stuck forever. -/
theorem noisyCoin_priced : noisyCoinModel.Priced 1 giniPot := by
  intro b
  set p := b.p true
  set q := b.p false
  have hp : 0 ≤ p := b.nonneg true
  have hq : 0 ≤ q := b.nonneg false
  have hpq : p + q = 1 := by
    have := b.sum_one; rwa [Fintype.sum_bool] at this
  have hobs_t : noisyCoinModel.obsProb b (noisyCoinModel.greedyAct b) true = (3 * p + q) / 4 := by
    unfold obsProb noisyCoinModel; rw [Fintype.sum_bool]; simp; ring
  have hobs_f : noisyCoinModel.obsProb b (noisyCoinModel.greedyAct b) false = (p + 3 * q) / 4 := by
    unfold obsProb noisyCoinModel; rw [Fintype.sum_bool]; simp; ring
  have hpt_pos : 0 < (3 * p + q) / 4 := by linarith
  have hpf_pos : 0 < (p + 3 * q) / 4 := by linarith
  have hprod : ((3 * p + q) / 4) * ((p + 3 * q) / 4) = (3 + 4 * p * q) / 16 := by
    have h1 : (p + q) ^ 2 = 1 := by rw [hpq]; norm_num
    nlinarith
  have hafter : noisyCoinModel.after giniPot b (noisyCoinModel.greedyAct b) =
      3 * giniPot b / (3 + giniPot b) := by
    unfold after
    rw [Fintype.sum_bool, hobs_t, hobs_f]
    have hne_t : noisyCoinModel.obsProb b (noisyCoinModel.greedyAct b) true ≠ 0 := by
      rw [hobs_t]; exact hpt_pos.ne'
    have hne_f : noisyCoinModel.obsProb b (noisyCoinModel.greedyAct b) false ≠ 0 := by
      rw [hobs_f]; exact hpf_pos.ne'
    have hgt : giniPot (noisyCoinModel.post b (noisyCoinModel.greedyAct b) true) =
        (3 / 4 : ℝ) * p * q / (((3 * p + q) / 4) ^ 2) := by
      unfold giniPot
      simp only [post, hobs_t, hpt_pos.ne', ↓reduceDIte]
      have hl1 : noisyCoinModel.lik true (noisyCoinModel.greedyAct b) true = 3 / 4 := by
        simp [noisyCoinModel]
      have hl2 : noisyCoinModel.lik false (noisyCoinModel.greedyAct b) true = 1 / 4 := by
        simp [noisyCoinModel]
      rw [hl1, hl2]
      change 4 * (p * (3 / 4) / ((3 * p + q) / 4)) * (q * (1 / 4) / ((3 * p + q) / 4)) = _
      field_simp [hpt_pos.ne']
    have hgf : giniPot (noisyCoinModel.post b (noisyCoinModel.greedyAct b) false) =
        (3 / 4 : ℝ) * p * q / (((p + 3 * q) / 4) ^ 2) := by
      unfold giniPot
      simp only [post, hobs_f, hpf_pos.ne', ↓reduceDIte]
      have hl1 : noisyCoinModel.lik true (noisyCoinModel.greedyAct b) false = 1 / 4 := by
        simp [noisyCoinModel]
      have hl2 : noisyCoinModel.lik false (noisyCoinModel.greedyAct b) false = 3 / 4 := by
        simp [noisyCoinModel]
      rw [hl1, hl2]
      change 4 * (p * (1 / 4) / ((p + 3 * q) / 4)) * (q * (3 / 4) / ((p + 3 * q) / 4)) = _
      field_simp [hpf_pos.ne']
    rw [hgt, hgf]
    have h3g : 0 < 3 + 4 * p * q := by
      have : 0 ≤ 4 * p * q := mul_nonneg (mul_nonneg (by norm_num) hp) hq
      linarith
    have h3pq : 3 * p + q ≠ 0 := by linarith
    have hp3q : p + 3 * q ≠ 0 := by linarith
    change ((3 * p + q) / 4) * ((3 / 4) * p * q / ((3 * p + q) / 4) ^ 2) +
        ((p + 3 * q) / 4) * ((3 / 4) * p * q / ((p + 3 * q) / 4) ^ 2) =
        3 * (4 * p * q) / (3 + 4 * p * q)
    have h16 : (3 * p + q) * (p + 3 * q) = 3 + 4 * p * q := by linarith [hprod]
    field_simp [h3pq, hp3q, h3g.ne']
    have h4' : p + 3 * q + (3 * p + q) = 4 := by linarith
    calc
      p * q * (p + 3 * q + (3 * p + q)) * (3 + p * q * 4)
          = p * q * 4 * ((3 * p + q) * (p + 3 * q)) := by rw [h4', show 3 + p * q * 4 = 3 + 4 * p * q by ring, ← h16]
      _ = p * q * (3 * p + q) * 4 * (p + 3 * q) := by ring
  have hfall : noisyCoinModel.after giniPot b (noisyCoinModel.greedyAct b) ≤ giniPot b := by
    rw [hafter]
    have h3g : 0 < 3 + giniPot b := by linarith [giniPot_nonneg b]
    rw [div_le_iff₀ h3g]
    nlinarith [giniPot_nonneg b]
  have hdrop : (giniPot b) ^ 2 / 4 ≤
      giniPot b - noisyCoinModel.after giniPot b (noisyCoinModel.greedyAct b) := by
    rw [hafter]
    have h3g : 0 < 3 + giniPot b := by linarith [giniPot_nonneg b]
    have hle1 := giniPot_le_one b
    have hdiff : giniPot b - 3 * giniPot b / (3 + giniPot b) =
        (giniPot b) ^ 2 / (3 + giniPot b) := by
      field_simp [h3g.ne']; ring
    rw [hdiff]
    exact div_le_div_of_nonneg_left (sq_nonneg _) h3g (by linarith)
  have hbw : noisyCoinModel.bestWorldPay b = 1 := by
    unfold bestWorldPay
    have hsup : ∀ ω : Bool, (univ.sup' univ_nonempty fun x : Bool => noisyCoinModel.pay ω x) = 1 := by
      intro ω
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        cases ω <;> cases x <;> simp [noisyCoinModel]
      · have h1 : noisyCoinModel.pay ω ω = 1 := by simp [noisyCoinModel]
        rw [← h1]
        exact le_sup' (f := fun x : Bool => noisyCoinModel.pay ω x) (mem_univ ω)
    simp_rw [hsup, mul_one, b.sum_one]
  have hgp : max p q ≤ noisyCoinModel.greedyPay b := by
    refine max_le ?_ ?_
    · calc p = noisyCoinModel.meanPay b true := by
              unfold meanPay noisyCoinModel; rw [Fintype.sum_bool]; simp [p]
        _ ≤ noisyCoinModel.greedyPay b := noisyCoinModel.meanPay_le_greedyPay b true
    · calc q = noisyCoinModel.meanPay b false := by
              unfold meanPay noisyCoinModel; rw [Fintype.sum_bool]; simp [q]
        _ ≤ noisyCoinModel.greedyPay b := noisyCoinModel.meanPay_le_greedyPay b false
  have hshort_le : noisyCoinModel.bestWorldPay b -
      noisyCoinModel.meanPay b (noisyCoinModel.greedyAct b) ≤ giniPot b / 2 := by
    rw [noisyCoinModel.meanPay_greedyAct, hbw]
    have hmax_ge : (1 / 2 : ℝ) ≤ max p q := by
      rcases le_total p q with hle | hle
      · rw [max_eq_right hle]; linarith
      · rw [max_eq_left hle]; linarith
    have hmin_eq : 1 - max p q = min p q := by
      rcases le_total p q with hle | hle
      · rw [max_eq_right hle, min_eq_left hle]; linarith
      · rw [max_eq_left hle, min_eq_right hle]; linarith
    have hprod_pq : min p q * max p q = p * q := by
      rcases le_total p q with hle | hle
      · rw [min_eq_left hle, max_eq_right hle]
      · rw [min_eq_right hle, max_eq_left hle]; ring
    have hmin_le : min p q ≤ 2 * p * q := by nlinarith [le_min hp hq]
    unfold giniPot
    linarith
  -- Witness deterministic mixture on `greedyAct b`
  let mix : Bool → ℝ := fun x => if x = noisyCoinModel.greedyAct b then 1 else 0
  refine ⟨mix, fun x => by dsimp only [mix]; split_ifs <;> norm_num, ?_, ?_, ?_⟩
  · simp [mix]
  · simpa [mix] using hfall
  · simp only [mix, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true, one_mul]
    have hsqrt : giniPot b / 2 ≤
        Real.sqrt (giniPot b - noisyCoinModel.after giniPot b (noisyCoinModel.greedyAct b)) := by
      apply Real.le_sqrt_of_sq_le
      calc
        (giniPot b / 2) ^ 2 = (giniPot b) ^ 2 / 4 := by ring
        _ ≤ _ := hdrop
    exact hshort_le.trans hsqrt

lemma noisyCoin_evpi_fair : noisyCoinModel.evpi fairPrior = 1 / 2 := by
  have hbw : noisyCoinModel.bestWorldPay fairPrior = 1 := by
    unfold bestWorldPay
    have hsup : ∀ ω : Bool,
        (univ.sup' univ_nonempty fun x : Bool => noisyCoinModel.pay ω x) = 1 := by
      intro ω
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        cases ω <;> cases x <;> simp [noisyCoinModel]
      · have h1 : noisyCoinModel.pay ω ω = 1 := by simp [noisyCoinModel]
        rw [← h1]
        exact le_sup' (f := fun x : Bool => noisyCoinModel.pay ω x) (mem_univ ω)
    simp_rw [hsup, mul_one, fairPrior.sum_one]
  have hgp : noisyCoinModel.greedyPay fairPrior = 1 / 2 := by
    unfold greedyPay
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      cases x <;> simp [meanPay, noisyCoinModel, fairPrior]
    · have h1 : noisyCoinModel.meanPay fairPrior true = 1 / 2 := by
        simp [meanPay, noisyCoinModel, fairPrior]
      rw [← h1]
      exact le_sup' (f := fun x : Bool => noisyCoinModel.meanPay fairPrior x) (mem_univ true)
  unfold evpi
  rw [hbw, hgp]
  norm_num

/-- **Full Concrete Witness Theorem on `noisyCoinModel`:**
    Even though `noisyCoinModel` is non-trivial (`evpi fairPrior = 1 / 2 > 0`) and NO world is
    ever eliminated (`noisyCoin_support_invariant`), `U_shrinking 1 giniPot` solves `OneStepBudget`,
    so for every `ε > 0` we have `budgetDual b ε < ⊤` AND `budgetDual` solves the one-step budget
    inequality at every `ε > 0`, and for every `L : ℕ`, `bayesRegret L fairPrior ≤ √L`. -/
theorem noisyCoin_shrinking_odds_witness :
    noisyCoinModel.evpi fairPrior = 1 / 2 ∧
    (∀ b : Belief Bool, 0 < b.p true → 0 < b.p false → ∀ x o,
      0 < (noisyCoinModel.post b x o).p true ∧ 0 < (noisyCoinModel.post b x o).p false) ∧
    noisyCoinModel.OneStepBudget (U_shrinking 1 giniPot) ∧
    (∀ (b : Belief Bool) {ε : ℝ}, 0 < ε →
      noisyCoinModel.budgetDual b ε ≠ ⊤ ∧
      noisyCoinModel.stepBudgetInf noisyCoinModel.budgetDual b ε ≤
        noisyCoinModel.budgetDual b ε + ENNReal.ofReal ε) ∧
    (∀ L : ℕ, noisyCoinModel.bayesRegret L fairPrior ≤ Real.sqrt L) := by
  have hone := noisyCoinModel.oneStepBudget_of_priced (by norm_num) giniPot_nonneg noisyCoin_priced
  have hreg_all : ∀ (b : Belief Bool) (L : ℕ),
      noisyCoinModel.bayesRegret L b ≤ Real.sqrt (L * giniPot b) := fun b L => by
    have h := noisyCoinModel.regret_le_sqrt_of_budget (by norm_num) giniPot_nonneg noisyCoin_priced L b
    simpa [one_mul] using h
  refine ⟨noisyCoin_evpi_fair, noisyCoin_support_invariant, hone, ?_, ?_⟩
  · intro b ε hε
    have hsub : ∀ δ > 0, ∃ C : ℝ, ∀ L : ℕ, noisyCoinModel.bayesRegret L b ≤ δ * (L : ℝ) + C := by
      intro δ hδ
      refine ⟨giniPot b / (4 * δ), fun L => ?_⟩
      refine (hreg_all b L).trans ?_
      have hnn : 0 ≤ (L : ℝ) * giniPot b := mul_nonneg (Nat.cast_nonneg L) (giniPot_nonneg b)
      have h1 : 0 ≤ (Real.sqrt (δ * (L : ℝ)) - Real.sqrt (giniPot b / (4 * δ))) ^ 2 := sq_nonneg _
      have hprod : Real.sqrt (δ * (L : ℝ)) * Real.sqrt (giniPot b / (4 * δ)) =
          Real.sqrt ((L : ℝ) * giniPot b) / 2 := by
        rw [← Real.sqrt_mul (by positivity)]
        have heq : δ * (L : ℝ) * (giniPot b / (4 * δ)) = ((L : ℝ) * giniPot b) / 4 := by
          field_simp [hδ.ne']
        rw [heq, Real.sqrt_div hnn, show Real.sqrt 4 = 2 by norm_num]
      have hsq1 : Real.sqrt (δ * (L : ℝ)) ^ 2 = δ * (L : ℝ) := Real.sq_sqrt (by positivity)
      have hsq2 : Real.sqrt (giniPot b / (4 * δ)) ^ 2 = giniPot b / (4 * δ) :=
        Real.sq_sqrt (div_nonneg (giniPot_nonneg b) (by positivity))
      nlinarith
    exact noisyCoinModel.budgetDual_solves_oneStep_of_sublinear b hsub hε
  · intro L
    have hg : giniPot fairPrior = 1 := by simp [giniPot, fairPrior]; norm_num
    have h := hreg_all fairPrior L
    rwa [hg, mul_one] at h

end NoisyCoinWitness

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.bayesRegret_le_budgetDual
#print axioms SelfBootstrapRegret.EpisodicBayesModel.exists_budgetDual_attains
#print axioms SelfBootstrapRegret.EpisodicBayesModel.levelled_budgetDual
#print axioms SelfBootstrapRegret.EpisodicBayesModel.oneStepBudget_regret_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.oneStepBudget_regretCont_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.budgetDual_le_of_oneStepBudget
#print axioms SelfBootstrapRegret.EpisodicBayesModel.budgetDual_solves_oneStep_interior
#print axioms SelfBootstrapRegret.EpisodicBayesModel.budgetDual_solves_oneStep_of_sublinear
#print axioms SelfBootstrapRegret.EpisodicBayesModel.oneStepBudget_of_billed
#print axioms SelfBootstrapRegret.EpisodicBayesModel.oneStepBudget_of_priced
#print axioms SelfBootstrapRegret.EpisodicBayesModel.budgetDual_le_of_priced
#print axioms SelfBootstrapRegret.EpisodicBayesModel.regret_le_sqrt_of_budget
#print axioms SelfBootstrapRegret.EpisodicBayesModel.noisyCoin_shrinking_odds_witness
