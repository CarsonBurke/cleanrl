import KeptClaims
import TwoLooks

/-!
# Contrast-Preserving Memory Compression & Objective-Forced `κ`

Addresses the core memory-representation questions after `KeptClaims` (item 26) and item 28
(`Q(s, κ, a, h) ← r + Q(s′, κ′, a′, h − 1)`):

## Main Results

1. **Canonical Level-Invariant Centered Value (`W_ctr`, `Q_ctr`):**
   Subtracting the act-averaged baseline `meanActPay b = (1/|X|) ∑_x meanPay b x` (an exact
   martingale under every action) defines `W_ctr L b = W L b - L * meanActPay b` and
   `Q_ctr L b x = payContrast b x + after (W_ctr L) b x` with:
   - exact Bellman closure `W_ctr (L + 1) b = max_x Q_ctr L b x` (`W_ctr_succ`),
   - exact preservation of all action contrasts and gaps (`Q_ctr_sub_eq`, `W_sub_V_pol_eq_ctr_gap`),
   - exact invariance to ANY unknown act-independent world level `h : Ω → ℝ` (`levelled_W_ctr`,
     `levelled_Q_ctr`),
   - exact contrast form of learning yield (`expLearnYield_eq_adv_sub_after`).

2. **Part (a) — Compression Loss Bound in Contrasts (`W_ctr_fiber_spread_le`,
   `Q_ctr_fiber_spread_le`, `V_K_sub_W_ctr_le`, `V_K_sub_V_ctr_le`,
   `compressed_bellman_loss_le`, `compressed_policy_loss_pathwise`):**
   For ANY finite compression `κ : Belief Ω → K` with within-fiber **pay-contrast** spread `ε_c`
   (completely invariant to common pay levels `h(ω)`!) and next-`κ` pushforward TV spread `ε_P`,
   and pay-contrast radius `D_c`:
   - **Tight factor-1 fiber spread:**
     `|W_ctr L b₁ - W_ctr L b₂| ≤ L * ε_c + (L * (L - 1) / 2) * D_c * ε_P` whenever `κ b₁ = κ b₂`,
     `|Q_ctr L b₁ x - Q_ctr L b₂ x| ≤ (L + 1) * ε_c + ((L + 1) * L / 2) * D_c * ε_P`.
   - **Oracle-free compressed Bellman MDP (`V_K`, `Q_K`, `compressed_bellman_loss_le`):**
     Solving the compressed Bellman recursion purely on `K` using representative pay contrasts and
     pushforward transitions `pushProb` (no `Q_ctr` oracle!) satisfies
       `|V_K κ L (κ b) - W_ctr L b| ≤ L * ε_c + (L * (L - 1) / 2) * D_c * ε_P`,
       `|V_K κ L (κ b) - V_ctr π L b| ≤ L * ε_c + (L * (L - 1) / 2) * D_c * ε_P`,
     and yields an explicit `κ`-factored greedy policy `π_K` with simulation-lemma-order executed loss
       `W L b - V_pol π_K L b ≤ 2 * L * ε_c + L * (L - 1) * D_c * ε_P`
     (`O(L ε_c + L² D_c ε_P)` upper bound), vanishing identically when `ε_c = ε_P = 0`
     (`contrast_bisim_zero_loss`, even when merged beliefs have arbitrarily different raw pay levels!).
   - **Pathwise bound (`compressed_policy_loss_pathwise`, `compressed_policy_loss_le`):**
     For any policy greedy in the fiber-midpoint `Q_mid κ`, executed loss is bounded pathwise by
     the expected sum of per-fiber `Q_ctr` oscillations along `π`'s own lived trajectory (giving
     a looser `O(L² ε_c + L³ D_c ε_P)` uniform bound when worst-case spread is substituted, but
     tighter whenever large fiber spreads sit off `π`'s lived path).
   - **Why pay needs only act-contrasts (`ε_c`), while next-`κ` needs the per-act law (`ε_P`):**
     An act-independent world level `h(ω)` shifts `meanPay b x` by an exact Bayes martingale
     `level h b`, which cancels identically at every ancestor and never enters action contrasts.
     By contrast, `W_ctr` is NOT a martingale (it is convex in `b` and depends on future learning):
     an act-independent shift in `pushProb(·|b, x)` preserves same-step transition contrasts
     `P_κ(·|b, x) - P_κ(·|b, y)` yet changes `W_ctr(L + 1, b)` itself, corrupting parent actions
     that steer between `b₁` and `b₂`.

3. **Part (b) — Objective-Forced Coarsest `κ`: Global Uniqueness vs Lived-Row Collapse:**
   - **Globally (`coarsest_global_kappa`, `coarsest_global_merges_level_worlds`):** Across all
     beliefs and actions, the objective uniquely forces a well-defined coarsest `Q_ctr`-representable
     (`Q*`-irrelevance) compression `kappaStar` (`b₁ ≈ b₂ ↔ ∀ k x, Q_ctr k b₁ x = Q_ctr k b₂ x`).
     Every compression on which `Q_ctr` is well-defined — in particular every contrast-bisimulation
     (`ε_c = ε_P = 0`, which additionally closes the 1-step Markov transition law `P(κ' | κ, a)`) —
     refines `kappaStar`, an exact optimal policy factors through `kappaStar`, and `kappaStar` is
     strictly coarser than `Belief Ω`, collapsing all act-independent level worlds to a single point.
   - **On lived rows alone — concrete constant collapse (`lived_coarsest_collapses_to_constant`):**
     On `TwoLooks.body`, the 1-point constant compression `κ_triv : Belief Bool → Unit` supports
     an anchored `Ghat = 0` that is Bellman-consistent on every lived row (with constant lived pay
     and constant lived `κ → κ'`), yet loses at least `L / 8 - 9 / 4`.
   - **On lived rows alone — universal unlived-collapse theorem
     (`lived_consistency_never_separates_unlived`):** For EVERY model `M`, EVERY policy `π`, and
     EVERY nonnegative anchored claim `Ghat` factoring through `κ` that is Bellman-consistent on
     `Lived π L b₀`, collapsing EVERY unlived belief into a single point `none` (and zeroing `Ghat`
     there) preserves BOTH greedy choices AND exact Bellman consistency `T_boot Ghat_coll = Ghat_coll`
     at every single lived situation `(k, b) ∈ Lived π L b₀`, and admits a globally greedy policy
     `π'` for `Ghat_coll` with identical `Lived` set and executed value `V_pol`. Thus lived-row
     consistency alone can never force `κ` to separate unlived beliefs.
-/

open scoped BigOperators
open Finset Classical

set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-! ## Section 1: Canonical Level-Invariant Centered Value (`W_ctr`, `Q_ctr`) -/

/-- Uniform action-averaged expected pay at belief `b` (canonical baseline, no reference action chosen). -/
noncomputable def meanActPay (b : Belief Ω) : ℝ :=
  (∑ x : X, M.meanPay b x) / (Fintype.card X : ℝ)

/-- Canonical pay contrast of action `x` at belief `b`: `meanPay b x - meanActPay b`. -/
noncomputable def payContrast (b : Belief Ω) (x : X) : ℝ :=
  M.meanPay b x - M.meanActPay b

private lemma card_X_pos : (0 : ℝ) < (Fintype.card X : ℝ) :=
  Nat.cast_pos.mpr Fintype.card_pos

/-- Exact Bayes martingale property of `meanPay · x₀` for any fixed action `x₀`. -/
lemma meanPay_martingale (x₀ : X) (b : Belief Ω) (x : X) :
    M.after (fun b' => M.meanPay b' x₀) b x = M.meanPay b x₀ := by
  unfold after meanPay
  have hterm : ∀ o, M.obsProb b x o * ∑ ω, (M.post b x o).p ω * M.pay ω x₀ =
      ∑ ω, b.p ω * M.lik ω x o * M.pay ω x₀ := by
    intro o
    by_cases ho : M.obsProb b x o = 0
    · rw [ho, zero_mul]
      symm
      refine sum_eq_zero fun ω _ => ?_
      have h0 : b.p ω * M.lik ω x o = 0 :=
        (sum_eq_zero_iff_of_nonneg fun ω' _ =>
          mul_nonneg (b.nonneg ω') (M.lik_nonneg ω' x o)).mp ho ω (mem_univ ω)
      rw [h0, zero_mul]
    · rw [mul_sum]
      refine sum_congr rfl fun ω _ => ?_
      simp only [post, ho, ↓reduceDIte]
      field_simp [ho]
  simp_rw [hterm]
  rw [sum_comm]
  refine sum_congr rfl fun ω _ => ?_
  calc
    ∑ o, b.p ω * M.lik ω x o * M.pay ω x₀ = (b.p ω * M.pay ω x₀) * ∑ o, M.lik ω x o := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
    _ = b.p ω * M.pay ω x₀ := by rw [M.lik_sum ω x, mul_one]

/-- Exact Bayes martingale property of `meanActPay` under every action `x`. -/
lemma meanActPay_martingale (b : Belief Ω) (x : X) :
    M.after M.meanActPay b x = M.meanActPay b := by
  unfold after meanActPay
  have hpull : ∑ o, M.obsProb b x o * ((∑ x' : X, M.meanPay (M.post b x o) x') / (Fintype.card X : ℝ)) =
      (∑ x' : X, M.after (fun b' => M.meanPay b' x') b x) / (Fintype.card X : ℝ) := by
    rw [sum_div]
    simp_rw [mul_div_assoc', ← sum_div]
    congr 1
    simp_rw [mul_sum]
    rw [sum_comm]
    rfl
  rw [hpull]
  congr 1
  exact sum_congr rfl fun x' _ => M.meanPay_martingale x' b x

/-- Exact pure-contrast expression for `expLearnYield`: for ANY reference action `x₀`,
    `expLearnYield b x = adv b x₀ - after (adv · x₀) b x`. -/
theorem expLearnYield_eq_adv_sub_after (x₀ : X) (b : Belief Ω) (x : X) :
    M.expLearnYield b x = M.adv b x₀ - M.after (fun b' => M.adv b' x₀) b x := by
  rw [M.expLearnYield_eq]
  unfold adv after
  simp_rw [mul_sub, sum_sub_distrib]
  have hm := M.meanPay_martingale x₀ b x
  unfold after at hm
  linarith

/-- Centered optimal value `W_ctr L b = W L b - L * meanActPay b`. -/
noncomputable def W_ctr (L : ℕ) (b : Belief Ω) : ℝ :=
  M.W L b - (L : ℝ) * M.meanActPay b

/-- Centered Q-function `Q_ctr L b x = payContrast b x + after (W_ctr L) b x`. -/
noncomputable def Q_ctr (L : ℕ) (b : Belief Ω) (x : X) : ℝ :=
  M.payContrast b x + M.after (M.W_ctr L) b x

lemma W_ctr_zero (b : Belief Ω) : M.W_ctr 0 b = 0 := by simp [W_ctr, W_zero]

lemma Q_ctr_eq_sub_baseline (L : ℕ) (b : Belief Ω) (x : X) :
    M.Q_ctr L b x = (M.meanPay b x + M.after (M.W L) b x) - ((L + 1 : ℕ) : ℝ) * M.meanActPay b := by
  unfold Q_ctr payContrast W_ctr after
  simp_rw [mul_sub, sum_sub_distrib]
  have hm : ∑ o, M.obsProb b x o * ((L : ℝ) * M.meanActPay (M.post b x o)) =
      (L : ℝ) * M.meanActPay b := by
    rw [← M.meanActPay_martingale b x]
    unfold after
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by ring
  rw [hm]
  push_cast
  ring

/-- `Q_ctr` preserves every action contrast identically against full `W` (and `G`). -/
theorem Q_ctr_sub_eq (L : ℕ) (b : Belief Ω) (x y : X) :
    M.Q_ctr L b x - M.Q_ctr L b y =
      (M.meanPay b x + M.after (M.W L) b x) - (M.meanPay b y + M.after (M.W L) b y) := by
  rw [M.Q_ctr_eq_sub_baseline, M.Q_ctr_eq_sub_baseline]
  ring

/-- Exact Bellman recursion for `W_ctr`: `W_ctr (L + 1) b = max_x Q_ctr L b x`. -/
theorem W_ctr_succ (L : ℕ) (b : Belief Ω) :
    M.W_ctr (L + 1) b = univ.sup' univ_nonempty fun x => M.Q_ctr L b x := by
  apply le_antisymm
  · obtain ⟨x, hx⟩ := M.exists_optAct L b
    have hq : M.W_ctr (L + 1) b = M.Q_ctr L b x := by
      rw [M.Q_ctr_eq_sub_baseline]; unfold after; rw [hx]; rfl
    rw [hq]
    exact le_sup' (f := fun x' => M.Q_ctr L b x') (mem_univ x)
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    rw [M.Q_ctr_eq_sub_baseline]
    unfold W_ctr
    have hle := M.W_succ_ge L b x
    unfold after
    linarith

lemma Q_ctr_le_W_ctr_succ (L : ℕ) (b : Belief Ω) (x : X) :
    M.Q_ctr L b x ≤ M.W_ctr (L + 1) b := by
  rw [M.W_ctr_succ]
  exact le_sup' (f := fun x' => M.Q_ctr L b x') (mem_univ x)

/-- `W_ctr L b` is always nonnegative (since greedy pay dominates the average action pay). -/
lemma W_ctr_nonneg (L : ℕ) (b : Belief Ω) : 0 ≤ M.W_ctr L b := by
  have havg : M.meanActPay b ≤ M.greedyPay b := by
    unfold meanActPay
    rw [div_le_iff₀ (card_X_pos (X := X))]
    calc
      ∑ x : X, M.meanPay b x ≤ ∑ _x : X, M.greedyPay b :=
        sum_le_sum fun x _ => M.meanPay_le_greedyPay b x
      _ = M.greedyPay b * (Fintype.card X : ℝ) := by simp [mul_comm]
  have hG := M.learningValue_nonneg L b
  unfold G at hG
  unfold W_ctr
  have hL : (0 : ℝ) ≤ L := Nat.cast_nonneg L
  nlinarith

/-- If pay contrasts are bounded above by `D_c ≥ 0`, then `W_ctr L b ≤ L * D_c`. -/
lemma W_ctr_le_mul {D_c : ℝ} (hD : ∀ b x, M.payContrast b x ≤ D_c) :
    ∀ (L : ℕ) (b : Belief Ω), M.W_ctr L b ≤ (L : ℝ) * D_c
  | 0, b => by simp [W_ctr_zero]
  | L + 1, b => by
      rw [M.W_ctr_succ]
      refine sup'_le univ_nonempty _ fun x _ => ?_
      unfold Q_ctr after
      have h1 := hD b x
      have h2 : ∑ o, M.obsProb b x o * M.W_ctr L (M.post b x o) ≤ (L : ℝ) * D_c := by
        calc
          ∑ o, M.obsProb b x o * M.W_ctr L (M.post b x o)
              ≤ ∑ o, M.obsProb b x o * ((L : ℝ) * D_c) :=
                sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (W_ctr_le_mul hD L _) (M.obsProb_nonneg b x o)
          _ = (L : ℝ) * D_c := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
      push_cast
      linarith

/-- Exact level invariance of `payContrast`, `W_ctr`, and `Q_ctr` under any unknown act-independent
    world level `h : Ω → ℝ`. -/
theorem levelled_payContrast (h : Ω → ℝ) (b : Belief Ω) (x : X) :
    (M.levelled h).payContrast b x = M.payContrast b x := by
  have hm : ∀ x', (M.levelled h).meanPay b x' = M.meanPay b x' + ∑ ω, b.p ω * h ω := fun x' => by
    unfold meanPay levelled; simp_rw [mul_add, sum_add_distrib]
  have havg : (M.levelled h).meanActPay b = M.meanActPay b + ∑ ω, b.p ω * h ω := by
    unfold meanActPay
    simp_rw [hm, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, add_div]
    congr 1
    exact mul_div_cancel_left₀ _ (card_X_pos (X := X)).ne'
  unfold payContrast
  rw [hm x, havg]
  ring

theorem levelled_W_ctr (h : Ω → ℝ) (L : ℕ) (b : Belief Ω) :
    (M.levelled h).W_ctr L b = M.W_ctr L b := by
  have hm : ∀ x', (M.levelled h).meanPay b x' = M.meanPay b x' + ∑ ω, b.p ω * h ω := fun x' => by
    unfold meanPay levelled; simp_rw [mul_add, sum_add_distrib]
  have havg : (M.levelled h).meanActPay b = M.meanActPay b + ∑ ω, b.p ω * h ω := by
    unfold meanActPay
    simp_rw [hm, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, add_div]
    congr 1
    exact mul_div_cancel_left₀ _ (card_X_pos (X := X)).ne'
  unfold W_ctr
  rw [M.levelled_W h L b, havg]
  unfold level
  ring

theorem levelled_Q_ctr (h : Ω → ℝ) (L : ℕ) (b : Belief Ω) (x : X) :
    (M.levelled h).Q_ctr L b x = M.Q_ctr L b x := by
  unfold Q_ctr after
  rw [M.levelled_payContrast h b x]
  simp_rw [M.levelled_W_ctr h L]
  rfl

/-- Centered executed policy value `V_ctr π L b = V_pol π L b - L * meanActPay b`. -/
noncomputable def V_ctr (π : Policy Ω X) (L : ℕ) (b : Belief Ω) : ℝ :=
  M.V_pol π L b - (L : ℝ) * M.meanActPay b

lemma V_ctr_zero (π : Policy Ω X) (b : Belief Ω) : M.V_ctr π 0 b = 0 := by
  simp [V_ctr, V_pol]

lemma V_ctr_succ (π : Policy Ω X) (L : ℕ) (b : Belief Ω) :
    M.V_ctr π (L + 1) b = M.payContrast b (π L b) + M.after (M.V_ctr π L) b (π L b) := by
  unfold V_ctr payContrast
  rw [V_pol]
  unfold after
  simp_rw [mul_sub, sum_sub_distrib]
  have hm : ∑ o, M.obsProb b (π L b) o * ((L : ℝ) * M.meanActPay (M.post b (π L b) o)) =
      (L : ℝ) * M.meanActPay b := by
    rw [← M.meanActPay_martingale b (π L b)]
    unfold after
    rw [mul_sum]
    exact sum_congr rfl fun o _ => by ring
  rw [hm]
  push_cast
  ring

private lemma exists_payContrast_nonneg (b : Belief Ω) : ∃ x : X, 0 ≤ M.payContrast b x := by
  obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty (fun a => M.meanPay b a)
  refine ⟨x, ?_⟩
  unfold payContrast meanActPay
  rw [sub_nonneg, div_le_iff₀ (card_X_pos (X := X))]
  calc
    ∑ a : X, M.meanPay b a ≤ ∑ _a : X, M.meanPay b x :=
      sum_le_sum fun a _ => by rw [← hx]; exact le_sup' (f := fun a' => M.meanPay b a') (mem_univ a)
    _ = M.meanPay b x * (Fintype.card X : ℝ) := by simp [mul_comm]

/-- Exact telescoping of policy loss into centered 1-step gaps `W_ctr (k + 1) - Q_ctr k (π k)`. -/
theorem W_sub_V_pol_eq_ctr_gap (π : Policy Ω X) :
    ∀ (L : ℕ) (b : Belief Ω),
      M.W L b - M.V_pol π L b =
        M.polSum π (fun k b' => M.W_ctr (k + 1) b' - M.Q_ctr k b' (π k b')) (fun _ => 0) L b
  | 0, b => by simp [W_zero, V_pol, polSum]
  | L + 1, b => by
      rw [V_pol, polSum]
      have hgap : M.W_ctr (L + 1) b - M.Q_ctr L b (π L b) =
          M.W (L + 1) b - (M.meanPay b (π L b) + M.after (M.W L) b (π L b)) := by
        rw [M.Q_ctr_eq_sub_baseline]; unfold W_ctr; ring
      have hih : M.polSum π (fun k b' => M.W_ctr (k + 1) b' - M.Q_ctr k b' (π k b'))
          (fun _ => 0) L = fun c => M.W L c - M.V_pol π L c :=
        funext fun c => (W_sub_V_pol_eq_ctr_gap π L c).symm
      rw [hgap, hih, M.after_sub]
      ring

/-! ## Section 2: Part (a) — Compression Loss Bound in Contrasts (`κ : Belief Ω → K`) -/

section FiniteCompression

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- Pushforward transition law on compressed memory `K` under action `x` at belief `b`. -/
noncomputable def pushProb (κ : Belief Ω → K) (b : Belief Ω) (x : X) (z : K) : ℝ :=
  ∑ o : O, if κ (M.post b x o) = z then M.obsProb b x o else 0

lemma pushProb_nonneg (κ : Belief Ω → K) (b : Belief Ω) (x : X) (z : K) :
    0 ≤ M.pushProb κ b x z :=
  sum_nonneg fun o _ => by split_ifs <;> [exact M.obsProb_nonneg b x o; exact le_rfl]

lemma pushProb_sum_one (κ : Belief Ω → K) (b : Belief Ω) (x : X) :
    ∑ z : K, M.pushProb κ b x z = 1 := by
  unfold pushProb
  rw [sum_comm]
  calc
    ∑ o : O, ∑ z : K, (if κ (M.post b x o) = z then M.obsProb b x o else 0)
        = ∑ o : O, M.obsProb b x o := sum_congr rfl fun o _ => by simp
    _ = 1 := M.obsProb_sum_one b x

lemma after_comp_eq_pushProb (κ : Belief Ω → K) (f : K → ℝ) (b : Belief Ω) (x : X) :
    M.after (fun b' => f (κ b')) b x = ∑ z : K, M.pushProb κ b x z * f z := by
  unfold after pushProb
  simp_rw [sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun o _ => ?_
  calc
    M.obsProb b x o * f (κ (M.post b x o))
        = ∑ z : K, if κ (M.post b x o) = z then M.obsProb b x o * f z else 0 := by simp
    _ = ∑ z : K, (if κ (M.post b x o) = z then M.obsProb b x o else 0) * f z :=
        sum_congr rfl fun z _ => by split_ifs <;> ring

/-- Total-variation distance between pushforward next-`κ` distributions of two beliefs under `x`. -/
noncomputable def pushTV (κ : Belief Ω → K) (b₁ b₂ : Belief Ω) (x : X) : ℝ :=
  (1 / 2 : ℝ) * ∑ z : K, |M.pushProb κ b₁ x z - M.pushProb κ b₂ x z|

lemma pushTV_nonneg (κ : Belief Ω → K) (b₁ b₂ : Belief Ω) (x : X) :
    0 ≤ M.pushTV κ b₁ b₂ x :=
  mul_nonneg (by norm_num) (sum_nonneg fun z _ => abs_nonneg _)

/-- Exact TV–span coupling lemma: for probability laws `p, q` and `0 ≤ f ≤ B`,
    `|∑ p f - ∑ q f| ≤ TV(p, q) * B` (with zero extra factor of 2). -/
private lemma abs_sum_sub_mul_le_tv_bound (p q f : K → ℝ) {B : ℝ}
    (hp : ∑ z : K, p z = 1) (hq : ∑ z : K, q z = 1) (hf : ∀ z, 0 ≤ f z ∧ f z ≤ B) :
    |∑ z : K, p z * f z - ∑ z : K, q z * f z| ≤ ((1 / 2 : ℝ) * ∑ z : K, |p z - q z|) * B := by
  have hshift : ∑ z : K, p z * f z - ∑ z : K, q z * f z =
      ∑ z : K, (p z - q z) * (f z - B / 2) := by
    have hconst : ∑ z : K, (p z - q z) * (B / 2) = 0 := by
      rw [← sum_mul, sum_sub_distrib, hp, hq, sub_self, zero_mul]
    rw [← sum_sub_distrib]
    have h1 : ∑ z : K, (p z * f z - q z * f z) = ∑ z : K, (p z - q z) * f z :=
      sum_congr rfl fun z _ => by ring
    have h2 : ∑ z : K, (p z - q z) * (f z - B / 2) =
        ∑ z : K, (p z - q z) * f z - ∑ z : K, (p z - q z) * (B / 2) := by
      simp_rw [mul_sub, sum_sub_distrib]
    linarith
  rw [hshift]
  calc
    |∑ z : K, (p z - q z) * (f z - B / 2)|
        ≤ ∑ z : K, |(p z - q z) * (f z - B / 2)| := abs_sum_le_sum_abs _ _
    _ = ∑ z : K, |p z - q z| * |f z - B / 2| := sum_congr rfl fun z _ => abs_mul _ _
    _ ≤ ∑ z : K, |p z - q z| * (B / 2) := by
          refine sum_le_sum fun z _ => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
          rw [abs_le]
          exact ⟨by linarith [(hf z).1], by linarith [(hf z).2]⟩
    _ = ((1 / 2 : ℝ) * ∑ z : K, |p z - q z|) * B := by rw [← sum_mul]; ring

/-- Midpoint of a function `f : Belief Ω → ℝ` over a fiber `κ⁻¹(z)` (or `0` if empty). -/
noncomputable def fiberMid (κ : Belief Ω → K) (f : Belief Ω → ℝ) (z : K) : ℝ :=
  if ∃ b, κ b = z then
    (sSup {r : ℝ | ∃ b, κ b = z ∧ r = f b} + sInf {r : ℝ | ∃ b, κ b = z ∧ r = f b}) / 2
  else 0

/-- Oscillation `sup - inf` of `f` over fiber `κ⁻¹(z)` (or `0` if empty). -/
noncomputable def fiberOsc (κ : Belief Ω → K) (f : Belief Ω → ℝ) (z : K) : ℝ :=
  if ∃ b, κ b = z then
    sSup {r : ℝ | ∃ b, κ b = z ∧ r = f b} - sInf {r : ℝ | ∃ b, κ b = z ∧ r = f b}
  else 0

private lemma fiber_bdd_of_osc (κ : Belief Ω → K) (f : Belief Ω → ℝ) (z : K) {δ : ℝ}
    (hosc : ∀ b₁ b₂, κ b₁ = z → κ b₂ = z → |f b₁ - f b₂| ≤ δ)
    (hne : ∃ b, κ b = z) :
    let S := {r : ℝ | ∃ b, κ b = z ∧ r = f b}
    S.Nonempty ∧ BddAbove S ∧ BddBelow S ∧
    sSup S - sInf S ≤ δ ∧
    (∀ b, κ b = z → |f b - fiberMid κ f z| ≤ (sSup S - sInf S) / 2) := by
  obtain ⟨b₀, hb₀⟩ := hne
  let S := {r : ℝ | ∃ b, κ b = z ∧ r = f b}
  have hS_ne : S.Nonempty := ⟨f b₀, b₀, hb₀, rfl⟩
  have hS_above : BddAbove S := ⟨f b₀ + δ, by
    rintro _ ⟨b, hb, rfl⟩
    have := (abs_le.mp (hosc b b₀ hb hb₀)).2; linarith⟩
  have hS_below : BddBelow S := ⟨f b₀ - δ, by
    rintro _ ⟨b, hb, rfl⟩
    have := (abs_le.mp (hosc b b₀ hb hb₀)).1; linarith⟩
  have hdiff : sSup S - sInf S ≤ δ := by
    have hinf_ge : sSup S - δ ≤ sInf S := by
      refine le_csInf hS_ne ?_
      rintro _ ⟨b₂, hb₂, rfl⟩
      have hsup_le : sSup S ≤ f b₂ + δ := by
        refine csSup_le hS_ne ?_
        rintro _ ⟨b₁, hb₁, rfl⟩
        have := (abs_le.mp (hosc b₁ b₂ hb₁ hb₂)).2; linarith
      linarith
    linarith
  refine ⟨hS_ne, hS_above, hS_below, hdiff, fun b hb => ?_⟩
  have hle_sup : f b ≤ sSup S := le_csSup hS_above ⟨b, hb, rfl⟩
  have hge_inf : sInf S ≤ f b := csInf_le hS_below ⟨b, hb, rfl⟩
  have hmid : fiberMid κ f z = (sSup S + sInf S) / 2 := by
    simp only [fiberMid, show ∃ b', κ b' = z from ⟨b₀, hb₀⟩, ↓reduceIte, S]
  rw [hmid, abs_le]
  exact ⟨by linarith, by linarith⟩

private lemma fiberMid_bounds (κ : Belief Ω → K) (f : Belief Ω → ℝ) (z : K) {B : ℝ}
    (hB : 0 ≤ B) (hf : ∀ b, 0 ≤ f b ∧ f b ≤ B) :
    0 ≤ fiberMid κ f z ∧ fiberMid κ f z ≤ B := by
  unfold fiberMid
  split_ifs with hne
  · obtain ⟨b₀, hb₀⟩ := hne
    let S := {r : ℝ | ∃ b, κ b = z ∧ r = f b}
    have hS_ne : S.Nonempty := ⟨f b₀, b₀, hb₀, rfl⟩
    have hS_above : BddAbove S := ⟨B, by rintro _ ⟨b, _, rfl⟩; exact (hf b).2⟩
    have hS_below : BddBelow S := ⟨0, by rintro _ ⟨b, _, rfl⟩; exact (hf b).1⟩
    have hsup_le : sSup S ≤ B := csSup_le hS_ne (by rintro _ ⟨b, _, rfl⟩; exact (hf b).2)
    have hsup_ge : 0 ≤ sSup S := (hf b₀).1.trans (le_csSup hS_above ⟨b₀, hb₀, rfl⟩)
    have hinf_ge : 0 ≤ sInf S := le_csInf hS_ne (by rintro _ ⟨b, _, rfl⟩; exact (hf b).1)
    have hinf_le : sInf S ≤ B := (csInf_le hS_below ⟨b₀, hb₀, rfl⟩).trans (hf b₀).2
    exact ⟨by linarith, by linarith⟩
  · exact ⟨le_rfl, hB⟩

/-- **Theorem 2A (Contrast-Compression Spread of `W_ctr` and `Q_ctr`):**
    If beliefs merged by `κ` agree on pay contrasts within `ε_c` (common pay levels ignored!) and
    on next-`κ` transition laws within TV `ε_P`, with pay-contrast radius `D_c`, then across every
    fiber `κ b₁ = κ b₂`:
    - `|W_ctr L b₁ - W_ctr L b₂| ≤ L * ε_c + (L * (L - 1) / 2) * D_c * ε_P`,
    - `|Q_ctr L b₁ x - Q_ctr L b₂ x| ≤ (L + 1) * ε_c + ((L + 1) * L / 2) * D_c * ε_P`. -/
theorem W_ctr_fiber_spread_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P) :
    ∀ (L : ℕ) (b₁ b₂ : Belief Ω), κ b₁ = κ b₂ →
      |M.W_ctr L b₁ - M.W_ctr L b₂| ≤
        (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
  | 0, b₁, b₂, _ => by simp [W_ctr_zero]
  | L + 1, b₁, b₂, hκ => by
      set Δ : ℝ := (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
      have hih_osc : ∀ b'₁ b'₂, κ b'₁ = κ b'₂ → |M.W_ctr L b'₁ - M.W_ctr L b'₂| ≤ Δ :=
        fun b'₁ b'₂ h => W_ctr_fiber_spread_le κ hD_nn hD hεc hεP L b'₁ b'₂ h
      have hΔ_nn : 0 ≤ Δ := (abs_nonneg _).trans (hih_osc b₁ b₁ rfl)
      have hQ_bound : ∀ x : X, |M.Q_ctr L b₁ x - M.Q_ctr L b₂ x| ≤
          ε_c + Δ + (L : ℝ) * D_c * ε_P := by
        intro x
        let fmid : K → ℝ := fiberMid κ (M.W_ctr L)
        have hmid_err : ∀ b', |M.W_ctr L b' - fmid (κ b')| ≤ Δ / 2 := fun b' => by
          have hb := fiber_bdd_of_osc κ (M.W_ctr L) (κ b')
            (fun u v hu hv => hih_osc u v (hu.trans hv.symm)) ⟨b', rfl⟩
          exact (hb.2.2.2.2 b' rfl).trans (by linarith [hb.2.2.2.1])
        have hmid_bd : ∀ z, 0 ≤ fmid z ∧ fmid z ≤ (L : ℝ) * D_c := fun z =>
          fiberMid_bounds κ (M.W_ctr L) z (mul_nonneg (Nat.cast_nonneg L) hD_nn)
            (fun b' => ⟨M.W_ctr_nonneg L b', M.W_ctr_le_mul hD L b'⟩)
        have hafter_err : ∀ b, |M.after (M.W_ctr L) b x - M.after (fun b' => fmid (κ b')) b x| ≤ Δ / 2 := by
          intro b
          unfold after
          rw [← sum_sub_distrib]
          calc
            |∑ o, (M.obsProb b x o * M.W_ctr L (M.post b x o) -
                M.obsProb b x o * fmid (κ (M.post b x o)))|
                ≤ ∑ o, |M.obsProb b x o * (M.W_ctr L (M.post b x o) - fmid (κ (M.post b x o)))| := by
                  have heq : ∑ o, (M.obsProb b x o * M.W_ctr L (M.post b x o) -
                      M.obsProb b x o * fmid (κ (M.post b x o))) =
                      ∑ o, M.obsProb b x o * (M.W_ctr L (M.post b x o) - fmid (κ (M.post b x o))) :=
                    sum_congr rfl fun o _ => by ring
                  rw [heq]; exact abs_sum_le_sum_abs _ _
            _ = ∑ o, M.obsProb b x o * |M.W_ctr L (M.post b x o) - fmid (κ (M.post b x o))| :=
                  sum_congr rfl fun o _ => by rw [abs_mul, abs_of_nonneg (M.obsProb_nonneg b x o)]
            _ ≤ ∑ o, M.obsProb b x o * (Δ / 2) :=
                  sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hmid_err _) (M.obsProb_nonneg b x o)
            _ = Δ / 2 := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
        have htv : |M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x| ≤
            (L : ℝ) * D_c * ε_P := by
          rw [M.after_comp_eq_pushProb κ fmid b₁ x, M.after_comp_eq_pushProb κ fmid b₂ x]
          have h1 := abs_sum_sub_mul_le_tv_bound (M.pushProb κ b₁ x) (M.pushProb κ b₂ x) fmid
            (M.pushProb_sum_one κ b₁ x) (M.pushProb_sum_one κ b₂ x) hmid_bd
          have h2 : M.pushTV κ b₁ b₂ x ≤ ε_P := hεP b₁ b₂ x hκ
          unfold pushTV at h2
          have hLD : 0 ≤ (L : ℝ) * D_c := mul_nonneg (Nat.cast_nonneg L) hD_nn
          nlinarith
        have hpay := hεc b₁ b₂ x hκ
        have h1 := hafter_err b₁
        have h2 := hafter_err b₂
        have hsplit : M.Q_ctr L b₁ x - M.Q_ctr L b₂ x =
            (M.payContrast b₁ x - M.payContrast b₂ x) +
            (M.after (M.W_ctr L) b₁ x - M.after (fun b' => fmid (κ b')) b₁ x) +
            (M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x) -
            (M.after (M.W_ctr L) b₂ x - M.after (fun b' => fmid (κ b')) b₂ x) := by
          unfold Q_ctr; ring
        rw [hsplit]
        have htri : ∀ a b c d : ℝ, |a + b + c - d| ≤ |a| + |b| + |c| + |d| := fun a b c d => by
          calc
            |a + b + c - d| ≤ |a + b + c| + |d| := abs_sub _ _
            _ ≤ (|a + b| + |c|) + |d| := add_le_add (abs_add_le _ _) le_rfl
            _ ≤ ((|a| + |b|) + |c|) + |d| := add_le_add (add_le_add (abs_add_le _ _) le_rfl) le_rfl
            _ = |a| + |b| + |c| + |d| := by ring
        linarith [htri (M.payContrast b₁ x - M.payContrast b₂ x)
          (M.after (M.W_ctr L) b₁ x - M.after (fun b' => fmid (κ b')) b₁ x)
          (M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x)
          (M.after (M.W_ctr L) b₂ x - M.after (fun b' => fmid (κ b')) b₂ x)]
      -- Combine via `|max_x f x - max_x g x| ≤ max_x |f x - g x|`
      have hmax : |M.W_ctr (L + 1) b₁ - M.W_ctr (L + 1) b₂| ≤ ε_c + Δ + (L : ℝ) * D_c * ε_P := by
        rw [M.W_ctr_succ, M.W_ctr_succ, abs_le]
        constructor
        · have hle : (univ.sup' univ_nonempty fun x => M.Q_ctr L b₂ x) ≤
              (univ.sup' univ_nonempty fun x => M.Q_ctr L b₁ x) + (ε_c + Δ + (L : ℝ) * D_c * ε_P) := by
            refine sup'_le univ_nonempty _ fun x _ => ?_
            have hx := (abs_le.mp (hQ_bound x)).1
            have hsup := le_sup' (f := fun x' => M.Q_ctr L b₁ x') (mem_univ x)
            linarith
          linarith
        · have hle : (univ.sup' univ_nonempty fun x => M.Q_ctr L b₁ x) ≤
              (univ.sup' univ_nonempty fun x => M.Q_ctr L b₂ x) + (ε_c + Δ + (L : ℝ) * D_c * ε_P) := by
            refine sup'_le univ_nonempty _ fun x _ => ?_
            have hx := (abs_le.mp (hQ_bound x)).2
            have hsup := le_sup' (f := fun x' => M.Q_ctr L b₂ x') (mem_univ x)
            linarith
          linarith
      have hcomb : (((L + 1) * (L + 1 - 1) : ℕ) : ℝ) / 2 =
          (((L * (L - 1) : ℕ) : ℝ) / 2) + (L : ℝ) := by
        cases L with
        | zero => simp
        | succ n =>
            simp only [Nat.add_sub_cancel]
            push_cast
            ring
      refine hmax.trans (le_of_eq ?_)
      rw [hcomb]
      dsimp only [Δ]
      push_cast
      ring

/-- Companion fiber spread for `Q_ctr L b x`. -/
theorem Q_ctr_fiber_spread_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P)
    (L : ℕ) (b₁ b₂ : Belief Ω) (x : X) (hκ : κ b₁ = κ b₂) :
    |M.Q_ctr L b₁ x - M.Q_ctr L b₂ x| ≤
      ((L + 1 : ℕ) : ℝ) * ε_c + ((((L + 1) * L : ℕ) : ℝ) / 2) * D_c * ε_P := by
  set Δ : ℝ := (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
  have hih_osc : ∀ b'₁ b'₂, κ b'₁ = κ b'₂ → |M.W_ctr L b'₁ - M.W_ctr L b'₂| ≤ Δ :=
    fun b'₁ b'₂ h => M.W_ctr_fiber_spread_le κ hD_nn hD hεc hεP L b'₁ b'₂ h
  let fmid : K → ℝ := fiberMid κ (M.W_ctr L)
  have hmid_err : ∀ b', |M.W_ctr L b' - fmid (κ b')| ≤ Δ / 2 := fun b' => by
    have hb := fiber_bdd_of_osc κ (M.W_ctr L) (κ b')
      (fun u v hu hv => hih_osc u v (hu.trans hv.symm)) ⟨b', rfl⟩
    exact (hb.2.2.2.2 b' rfl).trans (by linarith [hb.2.2.2.1])
  have hmid_bd : ∀ z, 0 ≤ fmid z ∧ fmid z ≤ (L : ℝ) * D_c := fun z =>
    fiberMid_bounds κ (M.W_ctr L) z (mul_nonneg (Nat.cast_nonneg L) hD_nn)
      (fun b' => ⟨M.W_ctr_nonneg L b', M.W_ctr_le_mul hD L b'⟩)
  have hafter_err : ∀ b, |M.after (M.W_ctr L) b x - M.after (fun b' => fmid (κ b')) b x| ≤ Δ / 2 := by
    intro b
    unfold after
    rw [← sum_sub_distrib]
    calc
      |∑ o, (M.obsProb b x o * M.W_ctr L (M.post b x o) -
          M.obsProb b x o * fmid (κ (M.post b x o)))|
          ≤ ∑ o, |M.obsProb b x o * (M.W_ctr L (M.post b x o) - fmid (κ (M.post b x o)))| := by
            have heq : ∑ o, (M.obsProb b x o * M.W_ctr L (M.post b x o) -
                M.obsProb b x o * fmid (κ (M.post b x o))) =
                ∑ o, M.obsProb b x o * (M.W_ctr L (M.post b x o) - fmid (κ (M.post b x o))) :=
              sum_congr rfl fun o _ => by ring
            rw [heq]; exact abs_sum_le_sum_abs _ _
      _ = ∑ o, M.obsProb b x o * |M.W_ctr L (M.post b x o) - fmid (κ (M.post b x o))| :=
            sum_congr rfl fun o _ => by rw [abs_mul, abs_of_nonneg (M.obsProb_nonneg b x o)]
      _ ≤ ∑ o, M.obsProb b x o * (Δ / 2) :=
            sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hmid_err _) (M.obsProb_nonneg b x o)
      _ = Δ / 2 := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
  have htv : |M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x| ≤
      (L : ℝ) * D_c * ε_P := by
    rw [M.after_comp_eq_pushProb κ fmid b₁ x, M.after_comp_eq_pushProb κ fmid b₂ x]
    have h1 := abs_sum_sub_mul_le_tv_bound (M.pushProb κ b₁ x) (M.pushProb κ b₂ x) fmid
      (M.pushProb_sum_one κ b₁ x) (M.pushProb_sum_one κ b₂ x) hmid_bd
    have h2 : M.pushTV κ b₁ b₂ x ≤ ε_P := hεP b₁ b₂ x hκ
    unfold pushTV at h2
    have hLD : 0 ≤ (L : ℝ) * D_c := mul_nonneg (Nat.cast_nonneg L) hD_nn
    nlinarith
  have hpay := hεc b₁ b₂ x hκ
  have h1 := hafter_err b₁
  have h2 := hafter_err b₂
  have hsplit : M.Q_ctr L b₁ x - M.Q_ctr L b₂ x =
      (M.payContrast b₁ x - M.payContrast b₂ x) +
      (M.after (M.W_ctr L) b₁ x - M.after (fun b' => fmid (κ b')) b₁ x) +
      (M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x) -
      (M.after (M.W_ctr L) b₂ x - M.after (fun b' => fmid (κ b')) b₂ x) := by
    unfold Q_ctr; ring
  have htri : ∀ a b c d : ℝ, |a + b + c - d| ≤ |a| + |b| + |c| + |d| := fun a b c d => by
    calc
      |a + b + c - d| ≤ |a + b + c| + |d| := abs_sub _ _
      _ ≤ (|a + b| + |c|) + |d| := add_le_add (abs_add_le _ _) le_rfl
      _ ≤ ((|a| + |b|) + |c|) + |d| := add_le_add (add_le_add (abs_add_le _ _) le_rfl) le_rfl
      _ = |a| + |b| + |c| + |d| := by ring
  have hcomb : ((((L + 1) * L : ℕ) : ℝ) / 2) =
      (((L * (L - 1) : ℕ) : ℝ) / 2) + (L : ℝ) := by
    cases L with
    | zero => simp
    | succ n =>
        simp only [Nat.add_sub_cancel]
        push_cast
        ring
  rw [hsplit]
  have hbound : |M.payContrast b₁ x - M.payContrast b₂ x +
      (M.after (M.W_ctr L) b₁ x - M.after (fun b' => fmid (κ b')) b₁ x) +
      (M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x) -
      (M.after (M.W_ctr L) b₂ x - M.after (fun b' => fmid (κ b')) b₂ x)| ≤
      ε_c + Δ + (L : ℝ) * D_c * ε_P := by
    linarith [htri (M.payContrast b₁ x - M.payContrast b₂ x)
      (M.after (M.W_ctr L) b₁ x - M.after (fun b' => fmid (κ b')) b₁ x)
      (M.after (fun b' => fmid (κ b')) b₁ x - M.after (fun b' => fmid (κ b')) b₂ x)
      (M.after (M.W_ctr L) b₂ x - M.after (fun b' => fmid (κ b')) b₂ x)]
  refine hbound.trans (le_of_eq ?_)
  rw [hcomb]
  dsimp only [Δ]
  push_cast
  ring

/-- Arbitrary representative belief in fiber `κ⁻¹(z)` (or a fixed point belief if empty). -/
noncomputable def fiberRep (κ : Belief Ω → K) (z : K) : Belief Ω :=
  if h : ∃ b, κ b = z then Classical.choose h
  else
    let ω₀ : Ω := Classical.arbitrary Ω
    ⟨fun ω => if ω = ω₀ then 1 else 0, fun ω => by split_ifs <;> norm_num, by simp⟩

lemma kappa_fiberRep (κ : Belief Ω → K) (b : Belief Ω) :
    κ (fiberRep κ (κ b)) = κ b := by
  have hex : ∃ c, κ c = κ b := ⟨b, rfl⟩
  simp only [fiberRep, hex, ↓reduceDIte]
  exact Classical.choose_spec hex

/-- **Oracle-free compressed Bellman value `V_K` solved purely on `K`**, using only representative
    pay contrasts and pushforward next-`κ` distributions (no access to true `W_ctr` or `Q_ctr`). -/
noncomputable def V_K (κ : Belief Ω → K) : ℕ → K → ℝ
  | 0, _ => 0
  | L + 1, z => univ.sup' univ_nonempty fun x =>
      M.payContrast (fiberRep κ z) x +
        ∑ z' : K, M.pushProb κ (fiberRep κ z) x z' * V_K κ L z'

/-- Oracle-free compressed Bellman Q-table `Q_K` on `K × X`. -/
noncomputable def Q_K (κ : Belief Ω → K) (L : ℕ) (z : K) (x : X) : ℝ :=
  M.payContrast (fiberRep κ z) x +
    ∑ z' : K, M.pushProb κ (fiberRep κ z) x z' * M.V_K κ L z'

lemma V_K_zero (κ : Belief Ω → K) (z : K) : M.V_K κ 0 z = 0 := rfl

lemma V_K_succ (κ : Belief Ω → K) (L : ℕ) (z : K) :
    M.V_K κ (L + 1) z = univ.sup' univ_nonempty fun x => M.Q_K κ L z x := rfl

lemma V_K_bounds (κ : Belief Ω → K) {D_c : ℝ}
    (hD : ∀ b x, M.payContrast b x ≤ D_c) :
    ∀ (L : ℕ) (z : K), 0 ≤ M.V_K κ L z ∧ M.V_K κ L z ≤ (L : ℝ) * D_c
  | 0, z => by simp [V_K_zero]
  | L + 1, z => by
      rw [M.V_K_succ]
      constructor
      · obtain ⟨x₀, hx₀⟩ := M.exists_payContrast_nonneg (fiberRep κ z)
        have hsum_nn : 0 ≤ ∑ z' : K, M.pushProb κ (fiberRep κ z) x₀ z' * M.V_K κ L z' :=
          sum_nonneg fun z' _ => mul_nonneg (M.pushProb_nonneg κ _ x₀ z') (V_K_bounds κ hD L z').1
        have hle : 0 ≤ M.Q_K κ L z x₀ := by unfold Q_K; linarith
        exact hle.trans (le_sup' (f := fun x => M.Q_K κ L z x) (mem_univ x₀))
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        unfold Q_K
        have h1 := hD (fiberRep κ z) x
        have h2 : ∑ z' : K, M.pushProb κ (fiberRep κ z) x z' * M.V_K κ L z' ≤ (L : ℝ) * D_c := by
          calc
            ∑ z' : K, M.pushProb κ (fiberRep κ z) x z' * M.V_K κ L z'
                ≤ ∑ z' : K, M.pushProb κ (fiberRep κ z) x z' * ((L : ℝ) * D_c) :=
                  sum_le_sum fun z' _ => mul_le_mul_of_nonneg_left (V_K_bounds κ hD L z').2
                    (M.pushProb_nonneg κ _ x z')
            _ = (L : ℝ) * D_c := by rw [← sum_mul, M.pushProb_sum_one, one_mul]
        push_cast
        linarith

private lemma Q_K_sub_step_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P)
    (L : ℕ) (b : Belief Ω) (x : X) :
    |M.Q_K κ L (κ b) x - (M.payContrast b x + M.after (fun b' => M.V_K κ L (κ b')) b x)| ≤
      ε_c + (L : ℝ) * D_c * ε_P := by
  have hκr : κ (fiberRep κ (κ b)) = κ b := kappa_fiberRep κ b
  rw [M.after_comp_eq_pushProb κ (M.V_K κ L) b x]
  unfold Q_K
  have hsplit : M.payContrast (fiberRep κ (κ b)) x +
        (∑ z' : K, M.pushProb κ (fiberRep κ (κ b)) x z' * M.V_K κ L z') -
        (M.payContrast b x + ∑ z' : K, M.pushProb κ b x z' * M.V_K κ L z') =
      (M.payContrast (fiberRep κ (κ b)) x - M.payContrast b x) +
      (∑ z' : K, M.pushProb κ (fiberRep κ (κ b)) x z' * M.V_K κ L z' -
       ∑ z' : K, M.pushProb κ b x z' * M.V_K κ L z') := by ring
  rw [hsplit]
  have h1 : |M.payContrast (fiberRep κ (κ b)) x - M.payContrast b x| ≤ ε_c :=
    hεc (fiberRep κ (κ b)) b x hκr
  have h2 : |∑ z' : K, M.pushProb κ (fiberRep κ (κ b)) x z' * M.V_K κ L z' -
      ∑ z' : K, M.pushProb κ b x z' * M.V_K κ L z'| ≤ (L : ℝ) * D_c * ε_P := by
    have htv := abs_sum_sub_mul_le_tv_bound
      (M.pushProb κ (fiberRep κ (κ b)) x) (M.pushProb κ b x) (M.V_K κ L)
      (M.pushProb_sum_one κ _ x) (M.pushProb_sum_one κ b x) (M.V_K_bounds κ hD L)
    have hP : M.pushTV κ (fiberRep κ (κ b)) b x ≤ ε_P := hεP (fiberRep κ (κ b)) b x hκr
    unfold pushTV at hP
    have hLD : 0 ≤ (L : ℝ) * D_c := mul_nonneg (Nat.cast_nonneg L) hD_nn
    nlinarith
  exact (abs_add_le _ _).trans (add_le_add h1 h2)

/-- Existence of a `κ`-factored policy greedy in the oracle-free compressed Bellman Q-table `Q_K`. -/
theorem exists_compressed_bellman_greedy (κ : Belief Ω → K) :
    ∃ π : Policy Ω X,
      (∀ k b₁ b₂, κ b₁ = κ b₂ → π k b₁ = π k b₂) ∧
      (∀ k b x, M.Q_K κ k (κ b) x ≤ M.Q_K κ k (κ b) (π k b)) := by
  have hex : ∀ (k : ℕ) (z : K), ∃ a : X, ∀ x : X, M.Q_K κ k z x ≤ M.Q_K κ k z a := by
    intro k z
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty (fun x => M.Q_K κ k z x)
    refine ⟨a, fun x => ?_⟩
    rw [← ha]
    exact le_sup' (f := fun x' => M.Q_K κ k z x') (mem_univ x)
  choose act hact using hex
  refine ⟨fun k b => act k (κ b), fun k b₁ b₂ h => by dsimp only; rw [h], fun k b x => hact k (κ b) x⟩

/-- **Theorem 2B (Compressed Bellman Value Error):**
    The oracle-free compressed Bellman value `V_K` approximates true centered optimal value `W_ctr`
    within `L * ε_c + (L * (L - 1) / 2) * D_c * ε_P` everywhere. -/
theorem V_K_sub_W_ctr_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P) :
    ∀ (L : ℕ) (b : Belief Ω),
      |M.V_K κ L (κ b) - M.W_ctr L b| ≤
        (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
  | 0, b => by simp [V_K_zero, W_ctr_zero]
  | L + 1, b => by
      set Δ : ℝ := (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
      have hih : ∀ b', |M.V_K κ L (κ b') - M.W_ctr L b'| ≤ Δ :=
        fun b' => V_K_sub_W_ctr_le κ hD_nn hD hεc hεP L b'
      have hQ : ∀ x : X, |M.Q_K κ L (κ b) x - M.Q_ctr L b x| ≤ ε_c + (L : ℝ) * D_c * ε_P + Δ := by
        intro x
        have hsplit : M.Q_K κ L (κ b) x - M.Q_ctr L b x =
            (M.Q_K κ L (κ b) x - (M.payContrast b x + M.after (fun b' => M.V_K κ L (κ b')) b x)) +
            M.after (fun b' => M.V_K κ L (κ b') - M.W_ctr L b') b x := by
          unfold Q_ctr; rw [M.after_sub]; ring
        rw [hsplit]
        have h1 := M.Q_K_sub_step_le κ hD_nn hD hεc hεP L b x
        have h2 : |M.after (fun b' => M.V_K κ L (κ b') - M.W_ctr L b') b x| ≤ Δ := by
          unfold after
          calc
            |∑ o, M.obsProb b x o * (M.V_K κ L (κ (M.post b x o)) - M.W_ctr L (M.post b x o))|
                ≤ ∑ o, |M.obsProb b x o * (M.V_K κ L (κ (M.post b x o)) - M.W_ctr L (M.post b x o))| :=
                  abs_sum_le_sum_abs _ _
            _ = ∑ o, M.obsProb b x o * |M.V_K κ L (κ (M.post b x o)) - M.W_ctr L (M.post b x o)| :=
                  sum_congr rfl fun o _ => by rw [abs_mul, abs_of_nonneg (M.obsProb_nonneg b x o)]
            _ ≤ ∑ o, M.obsProb b x o * Δ :=
                  sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hih _) (M.obsProb_nonneg b x o)
            _ = Δ := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
        exact (abs_add_le _ _).trans (add_le_add h1 h2)
      have hmax : |M.V_K κ (L + 1) (κ b) - M.W_ctr (L + 1) b| ≤ ε_c + (L : ℝ) * D_c * ε_P + Δ := by
        rw [M.V_K_succ, M.W_ctr_succ, abs_le]
        constructor
        · have hle : (univ.sup' univ_nonempty fun x => M.Q_ctr L b x) ≤
              (univ.sup' univ_nonempty fun x => M.Q_K κ L (κ b) x) + (ε_c + (L : ℝ) * D_c * ε_P + Δ) := by
            refine sup'_le univ_nonempty _ fun x _ => ?_
            have hx := (abs_le.mp (hQ x)).1
            have hsup := le_sup' (f := fun x' => M.Q_K κ L (κ b) x') (mem_univ x)
            linarith
          linarith
        · have hle : (univ.sup' univ_nonempty fun x => M.Q_K κ L (κ b) x) ≤
              (univ.sup' univ_nonempty fun x => M.Q_ctr L b x) + (ε_c + (L : ℝ) * D_c * ε_P + Δ) := by
            refine sup'_le univ_nonempty _ fun x _ => ?_
            have hx := (abs_le.mp (hQ x)).2
            have hsup := le_sup' (f := fun x' => M.Q_ctr L b x') (mem_univ x)
            linarith
          linarith
      have hcomb : (((L + 1) * (L + 1 - 1) : ℕ) : ℝ) / 2 =
          (((L * (L - 1) : ℕ) : ℝ) / 2) + (L : ℝ) := by
        cases L with
        | zero => simp
        | succ n => simp only [Nat.add_sub_cancel]; push_cast; ring
      refine hmax.trans (le_of_eq ?_)
      rw [hcomb]
      dsimp only [Δ]
      push_cast
      ring

/-- **Theorem 2C (Compressed Bellman Policy-Evaluation Error):**
    For ANY policy `π` greedy in `Q_K κ`, `V_K` approximates `π`'s true centered executed value
    `V_ctr π` within `L * ε_c + (L * (L - 1) / 2) * D_c * ε_P` everywhere. -/
theorem V_K_sub_V_ctr_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P)
    {π : Policy Ω X} (hπ : ∀ k b x, M.Q_K κ k (κ b) x ≤ M.Q_K κ k (κ b) (π k b)) :
    ∀ (L : ℕ) (b : Belief Ω),
      |M.V_K κ L (κ b) - M.V_ctr π L b| ≤
        (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
  | 0, b => by simp [V_K_zero, V_ctr_zero]
  | L + 1, b => by
      set Δ : ℝ := (L : ℝ) * ε_c + (((L * (L - 1) : ℕ) : ℝ) / 2) * D_c * ε_P
      have hih : ∀ b', |M.V_K κ L (κ b') - M.V_ctr π L b'| ≤ Δ :=
        fun b' => V_K_sub_V_ctr_le κ hD_nn hD hεc hεP hπ L b'
      have hVK_eq : M.V_K κ (L + 1) (κ b) = M.Q_K κ L (κ b) (π L b) := by
        rw [M.V_K_succ]
        exact le_antisymm (sup'_le univ_nonempty _ fun x _ => hπ L b x)
          (le_sup' (f := fun x => M.Q_K κ L (κ b) x) (mem_univ (π L b)))
      have hsplit : M.V_K κ (L + 1) (κ b) - M.V_ctr π (L + 1) b =
          (M.Q_K κ L (κ b) (π L b) -
            (M.payContrast b (π L b) + M.after (fun b' => M.V_K κ L (κ b')) b (π L b))) +
          M.after (fun b' => M.V_K κ L (κ b') - M.V_ctr π L b') b (π L b) := by
        rw [hVK_eq, M.V_ctr_succ, M.after_sub]; ring
      have h1 := M.Q_K_sub_step_le κ hD_nn hD hεc hεP L b (π L b)
      have h2 : |M.after (fun b' => M.V_K κ L (κ b') - M.V_ctr π L b') b (π L b)| ≤ Δ := by
        unfold after
        calc
          |∑ o, M.obsProb b (π L b) o * (M.V_K κ L (κ (M.post b (π L b) o)) - M.V_ctr π L (M.post b (π L b) o))|
              ≤ ∑ o, |M.obsProb b (π L b) o * (M.V_K κ L (κ (M.post b (π L b) o)) - M.V_ctr π L (M.post b (π L b) o))| :=
                abs_sum_le_sum_abs _ _
          _ = ∑ o, M.obsProb b (π L b) o * |M.V_K κ L (κ (M.post b (π L b) o)) - M.V_ctr π L (M.post b (π L b) o)| :=
                sum_congr rfl fun o _ => by rw [abs_mul, abs_of_nonneg (M.obsProb_nonneg b (π L b) o)]
          _ ≤ ∑ o, M.obsProb b (π L b) o * Δ :=
                sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hih _) (M.obsProb_nonneg b (π L b) o)
          _ = Δ := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
      have hcomb : (((L + 1) * (L + 1 - 1) : ℕ) : ℝ) / 2 =
          (((L * (L - 1) : ℕ) : ℝ) / 2) + (L : ℝ) := by
        cases L with
        | zero => simp
        | succ n => simp only [Nat.add_sub_cancel]; push_cast; ring
      rw [hsplit]
      refine ((abs_add_le _ _).trans (add_le_add h1 h2)).trans (le_of_eq ?_)
      rw [hcomb]
      dsimp only [Δ]
      push_cast
      ring

/-- **Theorem 2D (Simulation-Lemma-Order Oracle-Free Contrast-Compression Loss Bound):**
    For ANY policy `π` greedy in the oracle-free compressed Bellman table `Q_K κ`,
      `W L b - V_pol π L b ≤ 2 * L * ε_c + L * (L - 1) * D_c * ε_P`.
    This improves on the worst-case midpoint bound by a full factor of `L` (`O(L ε_c + L² D_c ε_P)`
    vs `O(L² ε_c + L³ D_c ε_P)`), requires NO `Q_ctr` oracle, and is completely invariant to
    act-independent world pay levels `h(ω)`. -/
theorem compressed_bellman_loss_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P)
    {π : Policy Ω X} (hπ : ∀ k b x, M.Q_K κ k (κ b) x ≤ M.Q_K κ k (κ b) (π k b))
    (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      2 * (L : ℝ) * ε_c + ((L * (L - 1) : ℕ) : ℝ) * D_c * ε_P := by
  have h1 := (abs_le.mp (M.V_K_sub_W_ctr_le κ hD_nn hD hεc hεP L b)).1
  have h2 := (abs_le.mp (M.V_K_sub_V_ctr_le κ hD_nn hD hεc hεP hπ L b)).2
  have hdiff : M.W L b - M.V_pol π L b = M.W_ctr L b - M.V_ctr π L b := by
    unfold W_ctr V_ctr; ring
  linarith

/-- Midpoint compressed Q-table `Q_mid κ k z x` over fiber `κ⁻¹(z)`. -/
noncomputable def Q_mid (κ : Belief Ω → K) (k : ℕ) (z : K) (x : X) : ℝ :=
  fiberMid κ (fun b => M.Q_ctr k b x) z

/-- Existence of a policy factoring purely through `κ` (`π k b = act k (κ b)`) that is greedy in
    `Q_mid κ`. -/
theorem exists_compressed_greedy (κ : Belief Ω → K) :
    ∃ π : Policy Ω X,
      (∀ k b₁ b₂, κ b₁ = κ b₂ → π k b₁ = π k b₂) ∧
      (∀ k b x, M.Q_mid κ k (κ b) x ≤ M.Q_mid κ k (κ b) (π k b)) := by
  have hex : ∀ (k : ℕ) (z : K), ∃ a : X, ∀ x : X, M.Q_mid κ k z x ≤ M.Q_mid κ k z a := by
    intro k z
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty (fun x => M.Q_mid κ k z x)
    refine ⟨a, fun x => ?_⟩
    rw [← ha]
    exact le_sup' (f := fun x' => M.Q_mid κ k z x') (mem_univ x)
  choose act hact using hex
  refine ⟨fun k b => act k (κ b), fun k b₁ b₂ h => by dsimp only; rw [h], fun k b x => hact k (κ b) x⟩

/-- **Theorem 2E (Pathwise Contrast-Compression Loss Bound):**
    For ANY policy `π` greedy in the compressed midpoint Q-table `Q_mid κ`, the total executed
    loss over `L` episodes is bounded pathwise by the expected sum of per-fiber `Q_ctr` spreads
    along `π`'s own lived trajectory (tighter than uniform bounds when large fiber spreads sit
    off `π`'s path). -/
theorem compressed_policy_loss_pathwise (κ : Belief Ω → K) {π : Policy Ω X}
    (hπ : ∀ k b x, M.Q_mid κ k (κ b) x ≤ M.Q_mid κ k (κ b) (π k b)) (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      M.polSum π (fun k b' =>
        univ.sup' univ_nonempty fun x => fiberOsc κ (fun c => M.Q_ctr k c x) (κ b'))
        (fun _ => 0) L b := by
  rw [M.W_sub_V_pol_eq_ctr_gap π L b]
  refine M.polSum_mono π (fun k b' => ?_) (fun _ => le_rfl) L b
  -- Bound `W_ctr (k + 1) b' - Q_ctr k b' (π k b')` by `(osc(x*) + osc(π)) / 2 ≤ max_x osc(x)`
  have hQ_bdd : ∀ x : X, ∃ B : ℝ, ∀ b₁ b₂, κ b₁ = κ b' → κ b₂ = κ b' →
      |M.Q_ctr k b₁ x - M.Q_ctr k b₂ x| ≤ B := fun x => by
    let B₀ : ℝ := univ.sup' univ_nonempty fun ω => univ.sup' univ_nonempty fun a => |M.pay ω a|
    have hpc : ∀ c a, |M.payContrast c a| ≤ 2 * B₀ := fun c a => by
      have hm : ∀ a', |M.meanPay c a'| ≤ B₀ := fun a' => by
        unfold meanPay
        calc
          |∑ ω, c.p ω * M.pay ω a'| ≤ ∑ ω, |c.p ω * M.pay ω a'| := abs_sum_le_sum_abs _ _
          _ = ∑ ω, c.p ω * |M.pay ω a'| :=
                sum_congr rfl fun ω _ => by rw [abs_mul, abs_of_nonneg (c.nonneg ω)]
          _ ≤ ∑ ω, c.p ω * B₀ := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left
                ((le_sup' (f := fun a'' => |M.pay ω a''|) (mem_univ a')).trans
                  (le_sup' (f := fun ω' => univ.sup' univ_nonempty fun a'' => |M.pay ω' a''|) (mem_univ ω)))
                (c.nonneg ω)
          _ = B₀ := by rw [← sum_mul, c.sum_one, one_mul]
      have havg : |M.meanActPay c| ≤ B₀ := by
        unfold meanActPay
        rw [abs_div, abs_of_pos (card_X_pos (X := X)), div_le_iff₀ (card_X_pos (X := X))]
        calc
          |∑ a', M.meanPay c a'| ≤ ∑ a', |M.meanPay c a'| := abs_sum_le_sum_abs _ _
          _ ≤ ∑ _a' : X, B₀ := sum_le_sum fun a' _ => hm a'
          _ = B₀ * (Fintype.card X : ℝ) := by simp [mul_comm]
      unfold payContrast
      calc |M.meanPay c a - M.meanActPay c| ≤ |M.meanPay c a| + |M.meanActPay c| := abs_sub _ _
        _ ≤ 2 * B₀ := by linarith [hm a, havg]
    have hD : ∀ c a, M.payContrast c a ≤ 2 * B₀ := fun c a => (abs_le.mp (hpc c a)).2
    have hW_bd : ∀ c, 0 ≤ M.W_ctr k c ∧ M.W_ctr k c ≤ (k : ℝ) * (2 * B₀) := fun c =>
      ⟨M.W_ctr_nonneg k c, M.W_ctr_le_mul hD k c⟩
    have hQ_bd : ∀ c, |M.Q_ctr k c x| ≤ 2 * B₀ + (k : ℝ) * (2 * B₀) := fun c => by
      unfold Q_ctr after
      have haft : |∑ o, M.obsProb c x o * M.W_ctr k (M.post c x o)| ≤ (k : ℝ) * (2 * B₀) := by
        rw [abs_of_nonneg (sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg c x o) (hW_bd _).1)]
        calc
          ∑ o, M.obsProb c x o * M.W_ctr k (M.post c x o)
              ≤ ∑ o, M.obsProb c x o * ((k : ℝ) * (2 * B₀)) :=
                sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (hW_bd _).2 (M.obsProb_nonneg c x o)
          _ = (k : ℝ) * (2 * B₀) := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
      calc
        |M.payContrast c x + ∑ o, M.obsProb c x o * M.W_ctr k (M.post c x o)|
            ≤ |M.payContrast c x| + |∑ o, M.obsProb c x o * M.W_ctr k (M.post c x o)| := abs_add_le _ _
        _ ≤ 2 * B₀ + (k : ℝ) * (2 * B₀) := add_le_add (hpc c x) haft
    exact ⟨2 * (2 * B₀ + (k : ℝ) * (2 * B₀)), fun b₁ b₂ _ _ => by
      calc |M.Q_ctr k b₁ x - M.Q_ctr k b₂ x| ≤ |M.Q_ctr k b₁ x| + |M.Q_ctr k b₂ x| := abs_sub _ _
        _ ≤ _ := by linarith [hQ_bd b₁, hQ_bd b₂]⟩
  have herr : ∀ x : X, |M.Q_ctr k b' x - M.Q_mid κ k (κ b') x| ≤
      fiberOsc κ (fun c => M.Q_ctr k c x) (κ b') / 2 := fun x => by
    obtain ⟨B, hB⟩ := hQ_bdd x
    have hb := fiber_bdd_of_osc κ (fun c => M.Q_ctr k c x) (κ b') hB ⟨b', rfl⟩
    have hosc_eq : fiberOsc κ (fun c => M.Q_ctr k c x) (κ b') =
        sSup {r : ℝ | ∃ c, κ c = κ b' ∧ r = M.Q_ctr k c x} -
        sInf {r : ℝ | ∃ c, κ c = κ b' ∧ r = M.Q_ctr k c x} := by
      simp only [fiberOsc, show ∃ c, κ c = κ b' from ⟨b', rfl⟩, ↓reduceIte]
    rw [hosc_eq]
    exact hb.2.2.2.2 b' rfl
  rw [M.W_ctr_succ]
  obtain ⟨xstar, _, hxstar⟩ := exists_mem_eq_sup' univ_nonempty (fun x => M.Q_ctr k b' x)
  rw [hxstar]
  have h1 := (abs_le.mp (herr xstar)).2
  have h2 := (abs_le.mp (herr (π k b'))).1
  have hg := hπ k b' xstar
  have ho1 := le_sup' (f := fun x => fiberOsc κ (fun c => M.Q_ctr k c x) (κ b')) (mem_univ xstar)
  have ho2 := le_sup' (f := fun x => fiberOsc κ (fun c => M.Q_ctr k c x) (κ b')) (mem_univ (π k b'))
  linarith

/-- **Theorem 2F (Uniform Midpoint Bound):**
    Substituting `Q_ctr_fiber_spread_le` into `compressed_policy_loss_pathwise` gives the uniform
    midpoint bound (an `O(L² ε_c + L³ D_c ε_P)` companion to the tighter `O(L ε_c + L² D_c ε_P)`
    oracle-free `compressed_bellman_loss_le`). -/
theorem compressed_policy_loss_le (κ : Belief Ω → K) {ε_c ε_P D_c : ℝ}
    (hD_nn : 0 ≤ D_c) (hD : ∀ b x, M.payContrast b x ≤ D_c)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → |M.payContrast b₁ x - M.payContrast b₂ x| ≤ ε_c)
    (hεP : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.pushTV κ b₁ b₂ x ≤ ε_P)
    {π : Policy Ω X} (hπ : ∀ k b x, M.Q_mid κ k (κ b) x ≤ M.Q_mid κ k (κ b) (π k b))
    (L : ℕ) (b : Belief Ω) :
    M.W L b - M.V_pol π L b ≤
      ∑ k ∈ range L, (((k + 1 : ℕ) : ℝ) * ε_c + ((((k + 1) * k : ℕ) : ℝ) / 2) * D_c * ε_P) := by
  refine (M.compressed_policy_loss_pathwise κ hπ L b).trans ?_
  have hosc_le : ∀ (k : ℕ) (b' : Belief Ω),
      (univ.sup' univ_nonempty fun x => fiberOsc κ (fun c => M.Q_ctr k c x) (κ b')) ≤
        ((k + 1 : ℕ) : ℝ) * ε_c + ((((k + 1) * k : ℕ) : ℝ) / 2) * D_c * ε_P := fun k b' => by
    refine sup'_le univ_nonempty _ fun x _ => ?_
    have hb := fiber_bdd_of_osc κ (fun c => M.Q_ctr k c x) (κ b')
      (fun b₁ b₂ h1 h2 => M.Q_ctr_fiber_spread_le κ hD_nn hD hεc hεP k b₁ b₂ x (h1.trans h2.symm))
      ⟨b', rfl⟩
    simp only [fiberOsc, show ∃ c, κ c = κ b' from ⟨b', rfl⟩, ↓reduceIte]
    exact hb.2.2.2.1
  have hbd := M.polSum_le_bound π
    (f := fun k b' => univ.sup' univ_nonempty fun x => fiberOsc κ (fun c => M.Q_ctr k c x) (κ b'))
    (t := fun _ => 0)
    (c := fun k => ((k + 1 : ℕ) : ℝ) * ε_c + ((((k + 1) * k : ℕ) : ℝ) / 2) * D_c * ε_P)
    (c₀ := 0) L (fun k _ b' => hosc_le k b') (fun _ => le_rfl) b
  simpa using hbd

/-- **Corollary 2G (Exact Contrast-Bisimulation Has Zero Loss):**
    When `κ` preserves pay contrasts (`ε_c = 0`) and next-`κ` distributions (`ε_P = 0`), any
    `κ`-factored policy greedy in the oracle-free compressed Bellman table `Q_K κ` achieves exact
    Bayes-optimal value `V_pol π L b = W L b` at every `L, b` — even when merged beliefs differ
    arbitrarily in raw pay level. -/
theorem contrast_bisim_zero_loss (κ : Belief Ω → K)
    (hεc : ∀ b₁ b₂ x, κ b₁ = κ b₂ → M.payContrast b₁ x = M.payContrast b₂ x)
    (hεP : ∀ b₁ b₂ x z, κ b₁ = κ b₂ → M.pushProb κ b₁ x z = M.pushProb κ b₂ x z) :
    ∃ π : Policy Ω X,
      (∀ k b₁ b₂, κ b₁ = κ b₂ → π k b₁ = π k b₂) ∧
      (∀ L b, M.V_pol π L b = M.W L b) := by
  obtain ⟨π, hfact, hgreed⟩ := M.exists_compressed_bellman_greedy κ
  refine ⟨π, hfact, fun L b => ?_⟩
  let B₀ : ℝ := univ.sup' univ_nonempty fun ω => univ.sup' univ_nonempty fun a => |M.pay ω a|
  have hB₀_nn : 0 ≤ B₀ := by
    obtain ⟨ω₀⟩ := (inferInstance : Nonempty Ω)
    obtain ⟨a₀⟩ := (inferInstance : Nonempty X)
    exact (abs_nonneg (M.pay ω₀ a₀)).trans
      ((le_sup' (f := fun a => |M.pay ω₀ a|) (mem_univ a₀)).trans
        (le_sup' (f := fun ω => univ.sup' univ_nonempty fun a => |M.pay ω a|) (mem_univ ω₀)))
  have hD : ∀ c a, M.payContrast c a ≤ 2 * B₀ := fun c a => by
    have hm : ∀ a', |M.meanPay c a'| ≤ B₀ := fun a' => by
      unfold meanPay
      calc
        |∑ ω, c.p ω * M.pay ω a'| ≤ ∑ ω, |c.p ω * M.pay ω a'| := abs_sum_le_sum_abs _ _
        _ = ∑ ω, c.p ω * |M.pay ω a'| :=
              sum_congr rfl fun ω _ => by rw [abs_mul, abs_of_nonneg (c.nonneg ω)]
        _ ≤ ∑ ω, c.p ω * B₀ := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left
              ((le_sup' (f := fun a'' => |M.pay ω a''|) (mem_univ a')).trans
                (le_sup' (f := fun ω' => univ.sup' univ_nonempty fun a'' => |M.pay ω' a''|) (mem_univ ω)))
              (c.nonneg ω)
        _ = B₀ := by rw [← sum_mul, c.sum_one, one_mul]
    have havg : |M.meanActPay c| ≤ B₀ := by
      unfold meanActPay
      rw [abs_div, abs_of_pos (card_X_pos (X := X)), div_le_iff₀ (card_X_pos (X := X))]
      calc
        |∑ a', M.meanPay c a'| ≤ ∑ a', |M.meanPay c a'| := abs_sum_le_sum_abs _ _
        _ ≤ ∑ _a' : X, B₀ := sum_le_sum fun a' _ => hm a'
        _ = B₀ * (Fintype.card X : ℝ) := by simp [mul_comm]
    unfold payContrast
    have h1 := (abs_le.mp (hm a)).2
    have h2 := (abs_le.mp havg).1
    linarith
  have hloss := M.compressed_bellman_loss_le κ (ε_c := 0) (ε_P := 0) (D_c := 2 * B₀)
    (by linarith) hD
    (fun b₁ b₂ x h => by rw [hεc b₁ b₂ x h, sub_self, abs_zero])
    (fun b₁ b₂ x h => by unfold pushTV; simp [hεP b₁ b₂ x _ h])
    hgreed L b
  simp only [mul_zero, add_zero] at hloss
  linarith [M.V_pol_le_W π L b]

end FiniteCompression

/-! ## Section 3: Part (b) — Objective-Forced Coarsest `κ`: Global Uniqueness vs Lived-Row Collapse -/

/-- Exact `Q_ctr`-equivalence on `Belief Ω`: two beliefs agree on all centered Q-values across all
    horizons and actions. -/
def qCtrSetoid : Setoid (Belief Ω) where
  r b₁ b₂ := ∀ k x, M.Q_ctr k b₁ x = M.Q_ctr k b₂ x
  iseqv :=
    ⟨fun _ _ _ => rfl,
     fun h k x => (h k x).symm,
     fun h₁ h₂ k x => (h₁ k x).trans (h₂ k x)⟩

/-- Canonical global coarsest compression forced by the objective (`Q_ctr`-quotient). -/
def kappaStar : Belief Ω → Quotient M.qCtrSetoid := Quotient.mk M.qCtrSetoid

/-- **Theorem 3A (Global Coarsest `Q_ctr`-Representable `kappaStar` Exists & Is Unique):**
    1. `Q_ctr` factors through `kappaStar` (and an exact Bayes-optimal policy factors through it).
    2. **Universal coarsest property (`Q*`-irrelevance quotient):** ANY compression `κ : Belief Ω → K`
       through which `Q_ctr` factors (`κ b₁ = κ b₂ → ∀ k x, Q_ctr k b₁ x = Q_ctr k b₂ x`) — in
       particular every exact contrast-bisimulation (`ε_c = ε_P = 0`, which is in general strictly
       finer because it also closes the 1-step Markov transition law `P(κ' | κ, a)`) — refines
       `kappaStar`. -/
theorem coarsest_global_kappa :
    (∃ q : ℕ → Quotient M.qCtrSetoid → X → ℝ, ∀ k b x, M.Q_ctr k b x = q k (M.kappaStar b) x) ∧
    (∃ π : Policy Ω X,
      (∀ k b₁ b₂, M.kappaStar b₁ = M.kappaStar b₂ → π k b₁ = π k b₂) ∧
      (∀ L b, M.V_pol π L b = M.W L b)) ∧
    (∀ {K : Type*} (κ : Belief Ω → K),
      (∀ b₁ b₂, κ b₁ = κ b₂ → ∀ k x, M.Q_ctr k b₁ x = M.Q_ctr k b₂ x) →
      ∀ b₁ b₂, κ b₁ = κ b₂ → M.kappaStar b₁ = M.kappaStar b₂) := by
  let q : ℕ → Quotient M.qCtrSetoid → X → ℝ := fun k z x =>
    Quotient.liftOn z (fun b => M.Q_ctr k b x) (fun _ _ h => h k x)
  have hq : ∀ k b x, M.Q_ctr k b x = q k (M.kappaStar b) x := fun _ _ _ => rfl
  have hex_act : ∀ (k : ℕ) (z : Quotient M.qCtrSetoid), ∃ a : X, ∀ x : X, q k z x ≤ q k z a := by
    intro k z
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty (fun x => q k z x)
    refine ⟨a, fun x => ?_⟩
    rw [← ha]; exact le_sup' (f := fun x' => q k z x') (mem_univ x)
  choose act hact using hex_act
  let π : Policy Ω X := fun k b => act k (M.kappaStar b)
  have hopt : ∀ L b, M.V_pol π L b = M.W L b := fun L b => by
    have hgap := M.W_sub_V_pol_eq_ctr_gap π L b
    have hzero : (fun k b' => M.W_ctr (k + 1) b' - M.Q_ctr k b' (π k b')) = fun _ _ => 0 := by
      funext k b'
      rw [M.W_ctr_succ]
      apply sub_eq_zero.mpr
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        rw [hq k b' x, hq k b' (π k b')]
        exact hact k (M.kappaStar b') x
      · exact le_sup' (f := fun x => M.Q_ctr k b' x) (mem_univ (π k b'))
    rw [hzero, M.polSum_zero] at hgap
    linarith
  refine ⟨⟨q, hq⟩, ⟨π, fun k b₁ b₂ h => by dsimp only [π]; rw [h], hopt⟩, ?_⟩
  intro K κ hfac b₁ b₂ hκ
  exact Quotient.sound (hfac b₁ b₂ hκ)

/-- Pure level-only 2-world model: world `true` pays `1` on every action, world `false` pays `0`. -/
def levelOnlyModel : EpisodicBayesModel Bool Bool Bool where
  pay ω _ := if ω then 1 else 0
  lik ω x o := if x then (if o = ω then 1 else 0) else (if o = false then 1 else 0)
  lik_nonneg _ x _ := by cases x <;> split_ifs <;> norm_num
  lik_sum ω x := by cases x <;> cases ω <;> simp

/-- `kappaStar` is strictly coarser than `Belief Ω`: on `levelOnlyModel`, it collapses the entire
    belief simplex into a single point (dropping act-independent world levels completely). -/
theorem coarsest_global_merges_level_worlds (b₁ b₂ : Belief Bool) :
    levelOnlyModel.kappaStar b₁ = levelOnlyModel.kappaStar b₂ := by
  have hpc : ∀ b x, levelOnlyModel.payContrast b x = 0 := fun b x => by
    have hm : ∀ x', levelOnlyModel.meanPay b x' = b.p true := fun x' => by
      unfold meanPay levelOnlyModel; simp
    have havg : levelOnlyModel.meanActPay b = b.p true := by
      unfold meanActPay; simp [hm]
    unfold payContrast; rw [hm x, havg, sub_self]
  have hW : ∀ L b, levelOnlyModel.W_ctr L b = 0 := fun L b => by
    apply le_antisymm (levelOnlyModel.W_ctr_le_mul (D_c := 0) (fun c a => (hpc c a).le) L b |>.trans (by simp))
      (levelOnlyModel.W_ctr_nonneg L b)
  apply Quotient.sound
  intro k x
  unfold Q_ctr after
  simp [hpc, hW]

/-- **Theorem 3B (Lived-Row Coarsest `κ` Collapses to a Constant on `TwoLooks.body`):**
    The 1-point constant compression `κ_triv : Belief Bool → Unit` supports anchored `Ghat = 0`
    such that for EVERY globally greedy policy `π` (`TwoLooks.body.IsGreedyFor Ghat π`),
    - `Ghat` factors globally through `κ_triv`,
    - on EVERY lived row `s ∈ TwoLooks.body.Lived π (L + 2) fairPrior`, `s.2 = fairPrior`,
      `π s.1 s.2 = false` (constant!), and `T_boot Ghat s.1 s.2 = Ghat (s.1 + 1) s.2 = 0`
      (exact Bellman consistency with constant lived pay `0` and constant lived `κ → κ'`),
    - YET `TwoLooks.body.W (L + 2) fairPrior - TwoLooks.body.V_pol π (L + 2) fairPrior ≥ L / 8 - 9 / 4`. -/
theorem lived_coarsest_collapses_to_constant :
    let κ_triv : Belief Bool → Unit := fun _ => ()
    let Ghat : ℕ → Belief Bool → ℝ := fun _ _ => 0
    (∀ k b₁ b₂, κ_triv b₁ = κ_triv b₂ → Ghat k b₁ = Ghat k b₂) ∧
    (∀ b, Ghat 0 b = 0) ∧
    (∀ π : Policy Bool Bool, TwoLooks.body.IsGreedyFor Ghat π →
      (∀ L s, s ∈ TwoLooks.body.Lived π (L + 2) fairPrior →
        s.2 = fairPrior ∧ π s.1 s.2 = false ∧
        TwoLooks.body.T_boot Ghat s.1 s.2 = Ghat (s.1 + 1) s.2) ∧
      (∀ L : ℕ, (L : ℝ) / 8 - 9 / 4 ≤
        TwoLooks.body.W (L + 2) fairPrior - TwoLooks.body.V_pol π (L + 2) fairPrior)) := by
  refine ⟨fun _ _ _ _ => rfl, fun _ => rfl, fun π hπ => ?_⟩
  have hlived_fair : ∀ n s, s ∈ TwoLooks.body.Lived π n fairPrior → s.2 = fairPrior := by
    intro n
    induction n with
    | zero => intro s h; simp [Lived] at h
    | succ n ih =>
        intro s hmem
        simp only [Lived, Set.mem_union, Set.mem_singleton_iff, Set.mem_iUnion,
          Set.mem_ofPred_eq] at hmem
        rcases hmem with rfl | ⟨o, ho, hsub⟩
        · rfl
        · have hhold : π n fairPrior = false := TwoLooks.holds hπ n
          rw [hhold] at ho hsub
          have hof : o = false := by
            by_contra hne; rw [TwoLooks.obs_hold] at ho; simp [hne] at ho
          rw [hof, TwoLooks.post_hold] at hsub
          exact ih s hsub
  refine ⟨fun L s hs => ?_, fun L => TwoLooks.loses_linearly hπ L⟩
  have hb : s.2 = fairPrior := hlived_fair (L + 2) s hs
  refine ⟨hb, ?_, ?_⟩
  · rw [hb]; exact TwoLooks.holds hπ s.1
  · rw [hb]; exact TwoLooks.T_fair s.1

private lemma lived_step_mem (π : Policy Ω X) :
    ∀ (L : ℕ) (b₀ : Belief Ω) (k : ℕ) (b : Belief Ω) (o : O),
      (k + 1, b) ∈ M.Lived π L b₀ →
      M.obsProb b (π (k + 1) b) o ≠ 0 →
      (k, M.post b (π (k + 1) b) o) ∈ M.Lived π L b₀
  | 0, _, _, _, _, hmem, _ => by simp [Lived] at hmem
  | L + 1, b₀, k, b, o, hmem, ho => by
      simp only [Lived, Set.mem_union, Set.mem_singleton_iff, Set.mem_iUnion,
        Set.mem_ofPred_eq] at hmem ⊢
      rcases hmem with heq | ⟨o', ho', hsub⟩
      · obtain ⟨hk, hb⟩ := Prod.mk.inj heq
        subst hk; subst hb
        refine Or.inr ⟨o, ho, ?_⟩
        simp [Lived]
      · exact Or.inr ⟨o', ho', lived_step_mem π L (M.post b₀ (π L b₀) o') k b o hsub ho⟩

private lemma lived_and_V_pol_eq_of_agree {π π' : Policy Ω X} :
    ∀ (L : ℕ) (b : Belief Ω),
      (∀ s ∈ M.Lived π L b, π' s.1 s.2 = π s.1 s.2) →
      M.Lived π' L b = M.Lived π L b ∧ M.V_pol π' L b = M.V_pol π L b
  | 0, b, _ => by simp [Lived, V_pol]
  | L + 1, b, hagree => by
      have htop : π' L b = π L b :=
        hagree (L, b) (by simp [Lived])
      have hsub : ∀ o, M.obsProb b (π L b) o ≠ 0 →
          M.Lived π' L (M.post b (π L b) o) = M.Lived π L (M.post b (π L b) o) ∧
          M.V_pol π' L (M.post b (π L b) o) = M.V_pol π L (M.post b (π L b) o) := by
        intro o ho
        refine lived_and_V_pol_eq_of_agree L (M.post b (π L b) o) fun s hs => hagree s ?_
        simp only [Lived, Set.mem_union, Set.mem_singleton_iff, Set.mem_iUnion, Set.mem_ofPred_eq]
        exact Or.inr ⟨o, ho, hs⟩
      constructor
      · simp only [Lived, htop]
        congr 1
        ext s
        simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
        exact exists_congr fun o => exists_congr fun ho => by rw [(hsub o ho).1]
      · rw [V_pol, V_pol, htop]
        congr 1
        unfold after
        refine sum_congr rfl fun o _ => ?_
        by_cases ho : M.obsProb b (π L b) o = 0
        · simp [ho]
        · rw [(hsub o ho).2]

/-- **Theorem 3C (Universal Collapse on Unlived Beliefs):**
    For EVERY model `M`, EVERY horizon `L` and start `b₀`, EVERY nonnegative anchored claim `Ghat`
    factoring through ANY compression `κ : Belief Ω → K` that is Bellman-consistent on `Lived π L b₀`,
    collapsing ALL unlived beliefs into a SINGLE point `none` (and setting `Ghat_coll = 0` there)
    preserves BOTH greedy choices AND exact Bellman consistency `T_boot Ghat_coll = Ghat_coll` at
    every single lived situation `(k, b) ∈ Lived π L b₀`, AND admits a **globally** greedy policy
    `π'` for `Ghat_coll` with identical `Lived` set and executed value `V_pol`.
    Hence no lived-row consistency objective can ever force `κ` to separate unlived beliefs. -/
theorem lived_consistency_never_separates_unlived {K : Type*} (κ : Belief Ω → K)
    (Ghat : ℕ → Belief Ω → ℝ) (π : Policy Ω X)
    (h0 : ∀ b, Ghat 0 b = 0)
    (hnn : ∀ k b, 0 ≤ Ghat k b)
    (hπ : M.IsGreedyFor Ghat π)
    (L : ℕ) (b₀ : Belief Ω)
    (hcons : ∀ s ∈ M.Lived π L b₀, M.T_boot Ghat s.1 s.2 = Ghat (s.1 + 1) s.2) :
    let livedB : Belief Ω → Prop := fun b => ∃ k, (k, b) ∈ M.Lived π L b₀
    let κ_coll : Belief Ω → Option K := fun b => if livedB b then some (κ b) else none
    let Ghat_coll : ℕ → Belief Ω → ℝ := fun k b => if livedB b then Ghat k b else 0
    (∀ b, ¬ livedB b → κ_coll b = none) ∧
    (∀ b, Ghat_coll 0 b = 0) ∧
    (∀ k b₁ b₂, (∀ c₁ c₂, κ c₁ = κ c₂ → Ghat k c₁ = Ghat k c₂) →
      κ_coll b₁ = κ_coll b₂ → Ghat_coll k b₁ = Ghat_coll k b₂) ∧
    (∀ s ∈ M.Lived π L b₀,
      M.Qhat Ghat_coll s.1 s.2 (π s.1 s.2) = M.T_boot Ghat_coll s.1 s.2 ∧
      M.T_boot Ghat_coll s.1 s.2 = Ghat_coll (s.1 + 1) s.2) ∧
    (∃ π' : Policy Ω X,
      M.IsGreedyFor Ghat_coll π' ∧
      M.Lived π' L b₀ = M.Lived π L b₀ ∧
      M.V_pol π' L b₀ = M.V_pol π L b₀ ∧
      ∀ s ∈ M.Lived π' L b₀, M.T_boot Ghat_coll s.1 s.2 = Ghat_coll (s.1 + 1) s.2) := by
  intro livedB κ_coll Ghat_coll
  have hle : ∀ k b, Ghat_coll k b ≤ Ghat k b := fun k b => by
    dsimp only [Ghat_coll]; split_ifs
    · exact le_rfl
    · exact hnn k b
  have hlived_ok : ∀ s ∈ M.Lived π L b₀,
      M.Qhat Ghat_coll s.1 s.2 (π s.1 s.2) = M.T_boot Ghat_coll s.1 s.2 ∧
      M.T_boot Ghat_coll s.1 s.2 = Ghat_coll (s.1 + 1) s.2 := by
    intro ⟨k, b⟩ hmem
    have hlb : livedB b := ⟨k, hmem⟩
    have hQ_eq : M.Qhat Ghat_coll k b (π k b) = M.Qhat Ghat k b (π k b) := by
      unfold Qhat after
      congr 1
      refine sum_congr rfl fun o _ => ?_
      by_cases ho : M.obsProb b (π k b) o = 0
      · simp [ho]
      · cases k with
        | zero =>
            dsimp only [Ghat_coll]
            split_ifs <;> simp [h0]
        | succ k' =>
            have hnext : (k', M.post b (π (k' + 1) b) o) ∈ M.Lived π L b₀ :=
              M.lived_step_mem π L b₀ k' b o hmem ho
            have hlb' : livedB (M.post b (π (k' + 1) b) o) := ⟨k', hnext⟩
            simp [Ghat_coll, hlb']
    have hT_le : M.T_boot Ghat_coll k b ≤ M.Qhat Ghat_coll k b (π k b) := by
      rw [hQ_eq, hπ k b]
      exact M.T_boot_mono (hle k) b
    have hT_ge : M.Qhat Ghat_coll k b (π k b) ≤ M.T_boot Ghat_coll k b :=
      M.Qhat_le_T_boot Ghat_coll k b (π k b)
    have hT_eq : M.T_boot Ghat_coll k b = M.Qhat Ghat_coll k b (π k b) := le_antisymm hT_le hT_ge
    refine ⟨hT_eq.symm, ?_⟩
    rw [hT_eq, hQ_eq, hπ k b, hcons (k, b) hmem]
    simp [Ghat_coll, hlb]
  -- Extend `π` off `Lived π L b₀` to a globally greedy policy `π'` for `Ghat_coll`
  have hex_glob : ∀ (k : ℕ) (b : Belief Ω), ∃ a : X, M.Qhat Ghat_coll k b a = M.T_boot Ghat_coll k b := by
    intro k b
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty (fun x => M.Qhat Ghat_coll k b x)
    exact ⟨a, ha.symm⟩
  choose π_glob hπ_glob using hex_glob
  let π' : Policy Ω X := fun k b => if (k, b) ∈ M.Lived π L b₀ then π k b else π_glob k b
  have hπ'_greedy : M.IsGreedyFor Ghat_coll π' := by
    intro k b
    dsimp only [π']
    split_ifs with hmem
    · exact (hlived_ok (k, b) hmem).1
    · exact hπ_glob k b
  have hπ'_eq := M.lived_and_V_pol_eq_of_agree (π := π) (π' := π') L b₀
    (fun s hs => by dsimp only [π']; simp [hs])
  refine ⟨fun b hb => by simp [κ_coll, hb],
    fun b => by dsimp only [Ghat_coll]; split_ifs <;> [exact h0 b; rfl], ?_, hlived_ok,
    ⟨π', hπ'_greedy, hπ'_eq.1, hπ'_eq.2, fun s hs => by
      rw [hπ'_eq.1] at hs; exact (hlived_ok s hs).2⟩⟩
  intro k b₁ b₂ hfac hκ
  dsimp only [κ_coll] at hκ
  dsimp only [Ghat_coll]
  by_cases h1 : livedB b₁ <;> by_cases h2 : livedB b₂ <;> simp [h1, h2] at hκ ⊢
  exact hfac b₁ b₂ hκ

end EpisodicBayesModel
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.EpisodicBayesModel.expLearnYield_eq_adv_sub_after
#print axioms SelfBootstrapRegret.EpisodicBayesModel.levelled_W_ctr
#print axioms SelfBootstrapRegret.EpisodicBayesModel.levelled_Q_ctr
#print axioms SelfBootstrapRegret.EpisodicBayesModel.W_ctr_fiber_spread_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.Q_ctr_fiber_spread_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.V_K_sub_W_ctr_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.V_K_sub_V_ctr_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.compressed_bellman_loss_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.compressed_policy_loss_pathwise
#print axioms SelfBootstrapRegret.EpisodicBayesModel.compressed_policy_loss_le
#print axioms SelfBootstrapRegret.EpisodicBayesModel.contrast_bisim_zero_loss
#print axioms SelfBootstrapRegret.EpisodicBayesModel.coarsest_global_kappa
#print axioms SelfBootstrapRegret.EpisodicBayesModel.coarsest_global_merges_level_worlds
#print axioms SelfBootstrapRegret.EpisodicBayesModel.lived_coarsest_collapses_to_constant
#print axioms SelfBootstrapRegret.EpisodicBayesModel.lived_consistency_never_separates_unlived
