import HorizonFreeLines
import OnlyContrasts

/-!
# Horizon-Free Legendre-Fenchel Duality for Cumulative Regret (`G_cont` and `Φ`)

Built on `SelfBootstrapRegret` and `HorizonFreeLines`.

1. **Continuous-Horizon Course Envelope (`G_cont`):**
   For real horizon `t ≥ 0`, define `G_cont t b := sup_c (t * (rate c b - greedyPay b) - cost c b)`
   over all learning courses `c : Course X O`.
   - Agrees identically with discrete `G L b` at every integer `L : ℕ` (`G_cont_nat`).
   - Vanishes identically on `t ∈ [0, 1]` (`G_cont_zero_on_unit`), is convex on `[0, ∞)`
     (`G_cont_convex`), and satisfies the exact continuous-horizon Bellman equation for ALL real
     `t ≥ 0` (`G_cont_bellman`).

2. **Horizon-Free Cost-of-Gain Dual (`Φ_cont` and `Φ_disc`):**
   Define `phiCont b y := sup_{t ≥ 0} (t * y - G_cont t b) ∈ ℝ≥0∞` (minimum cost to buy permanent
   rate gain `y`) and discrete `phiDisc b y := sup_{L : ℕ} (L * y - G L b)`.
   - Exact sandwich: `phiDisc b y ≤ phiCont b y ≤ phiDisc b y + max y 0`.
   - Every course `c` achieving rate gain `≥ y` upper-bounds `phiCont b y ≤ cost c b`.
   - Exact biconjugation at every integer horizon `L : ℕ` with ZERO error (`biconjugate_nat_exact`):
     `G L b = max_{y ≥ 0} (L * y - phiCont b y)`, attained at the optimal course's rate gain `y*`.
   - Marginal optimality (`marginal_optimality_iff`): `y*` is optimal at remaining horizon `t` iff
     `t` is a subgradient of `phiCont b` at `y*` (`∂Φ/∂y = t`).

3. **Finiteness Under Sublinear Regret vs Uninformative Domain Boundary:**
   - Whenever Bayes regret is sublinear (`∀ ε > 0, ∃ B, ∀ L, R*(L, b) ≤ ε * L + B`), `phiCont b y < ⊤`
     for EVERY `y < EVPI(b)` (`phiCont_finite_of_sublinear_regret`), even when asymptotic total
     regret `C* = lim R*(L, b) = +∞` diverges; for `R*(L, b) ≤ C √L`, we get the explicit bound
     `phiDisc b y ≤ C² / (4 * (EVPI(b) - y))` (`phiCont_finite_of_sqrt_regret`).
   - When observations are uninformative (`lik` independent of `ω`), `phiCont b y = ⊤` for all
     `y > 0` even if `EVPI(b) > 0` (`uninformative_phiCont_top`), proving that the attainable
     asymptotic learning rate `g_∞(b)` (not raw `EVPI(b)`) is the exact domain boundary.

4. **Horizon-Free Dual Bellman Equation (`T_dual`):**
   No horizon `L` and no menu of courses appear in `T_dual` (boundary condition `Ψ b y = 0` for
   `y ≤ 0` pins the zero-cost stopping normalization and excludes additive shifts `Ψ + c`).
   - `phiCont b y ≤ T_dual phiCont b y` everywhere (`phiCont_le_T_dual`).
   - `T_dual phiCont b y = phiCont b y` at every interior finite point (`T_dual_eq_phiCont_interior`,
     under the primitive hypothesis `phiCont b y₁ ≠ ⊤`) and everywhere outside the finite domain
     (`T_dual_eq_phiCont_of_top`), and after 1-D lsc closure identically at ALL `y : ℝ`
     (`lsc_T_dual_eq_phiCont`).

5. **Concrete Witnesses (`barrierModel` and `halfCrossingModel`):**
   - On `barrierModel`, `phiCont fairPrior y = 3 * y` for `y ∈ [0, 1/2]` (slope `3` = exact
     activation horizon) and `⊤` for `y > 1/2`.
   - On `halfCrossingModel` (`pay true false = -5/2`, crossing at `t* = 2.5`),
     `phiDisc fairPrior (1/4) = 1/2 < 5/8 = phiCont fairPrior (1/4)` (exact equalities for both),
     certifying the strict fractional-crossing gap between discrete `phiDisc` and continuous dual
     fixed point `phiCont`.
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

/-! ## Section 1: Continuous-Horizon Learning Value `G_cont` -/

/-- Expected value of perfect information: gap between clairvoyant pay and myopic greedy pay. -/
noncomputable def evpi (b : Belief Ω) : ℝ := M.bestWorldPay b - M.greedyPay b

lemma greedyPay_le_bestWorldPay (b : Belief Ω) : M.greedyPay b ≤ M.bestWorldPay b := by
  rw [← M.meanPay_greedyAct b]
  exact M.meanPay_le_bestWorldPay b (M.greedyAct b)

lemma evpi_nonneg (b : Belief Ω) : 0 ≤ M.evpi b := by
  unfold evpi
  linarith [M.greedyPay_le_bestWorldPay b]

lemma rate_le_bestWorldPay : ∀ (c : Course X O) (b : Belief Ω), M.rate c b ≤ M.bestWorldPay b
  | .stop, b => M.greedyPay_le_bestWorldPay b
  | .go x next, b => by
      simp only [rate]
      calc
        ∑ o, M.obsProb b x o * M.rate (next o) (M.post b x o)
            ≤ ∑ o, M.obsProb b x o * M.bestWorldPay (M.post b x o) := by
              gcongr with o
              · exact M.obsProb_nonneg b x o
              · exact rate_le_bestWorldPay (next o) (M.post b x o)
        _ = M.bestWorldPay b := M.bestWorldPay_martingale b x

/-- Permanent rate gain of a learning course over holding the present greedy rule. -/
noncomputable def rateGain (c : Course X O) (b : Belief Ω) : ℝ :=
  M.rate c b - M.greedyPay b

lemma rateGain_nonneg (c : Course X O) (b : Belief Ω) : 0 ≤ M.rateGain c b := by
  unfold rateGain
  linarith [M.greedyPay_le_rate c b]

lemma rateGain_le_evpi (c : Course X O) (b : Belief Ω) : M.rateGain c b ≤ M.evpi b := by
  unfold rateGain evpi
  linarith [M.rate_le_bestWorldPay c b]

/-- Expected one-step learning yield of taking action `x` at belief `b`. -/
noncomputable def expLearnYield (b : Belief Ω) (x : X) : ℝ :=
  ∑ o, M.obsProb b x o * M.learnYield b (M.post b x o)

lemma expLearnYield_eq (b : Belief Ω) (x : X) :
    M.expLearnYield b x =
      (∑ o, M.obsProb b x o * M.greedyPay (M.post b x o)) - M.greedyPay b := by
  unfold expLearnYield learnYield
  simp_rw [mul_sub, sum_sub_distrib, M.posterior_martingale_pay, M.meanPay_greedyAct]

lemma expLearnYield_nonneg (b : Belief Ω) (x : X) : 0 ≤ M.expLearnYield b x :=
  sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (M.learnYield_nonneg b _)

/-- Value of a course's learning line `t * ΔR - cost` at real horizon `t`. -/
noncomputable def courseLine (t : ℝ) (b : Belief Ω) (c : Course X O) : ℝ :=
  t * M.rateGain c b - M.cost c b

lemma courseLine_stop (t : ℝ) (b : Belief Ω) : M.courseLine t b .stop = 0 := by
  simp [courseLine, rateGain, rate, cost]

lemma courseLine_le_evpi {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) (c : Course X O) :
    M.courseLine t b c ≤ t * M.evpi b := by
  unfold courseLine
  have h1 := mul_le_mul_of_nonneg_left (M.rateGain_le_evpi c b) ht
  have h2 := M.cost_nonneg c b
  linarith

lemma courseLine_bddAbove {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) :
    BddAbove (Set.range (M.courseLine t b)) :=
  ⟨t * M.evpi b, by rintro _ ⟨c, rfl⟩; exact M.courseLine_le_evpi ht b c⟩

/-- **Continuous-horizon learning value:** global upper envelope of all horizon-free `(rateGain, cost)` lines. -/
noncomputable def G_cont (t : ℝ) (b : Belief Ω) : ℝ :=
  sSup (Set.range (M.courseLine t b))

lemma courseLine_le_G_cont {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) (c : Course X O) :
    M.courseLine t b c ≤ M.G_cont t b :=
  le_csSup (M.courseLine_bddAbove ht b) ⟨c, rfl⟩

lemma G_cont_nonneg {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) : 0 ≤ M.G_cont t b := by
  rw [← M.courseLine_stop t b]
  exact M.courseLine_le_G_cont ht b .stop

lemma G_cont_le_evpi {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) : M.G_cont t b ≤ t * M.evpi b :=
  csSup_le ⟨0, .stop, M.courseLine_stop t b⟩ fun _ ⟨c, hc⟩ => hc ▸ M.courseLine_le_evpi ht b c

lemma G_cont_mono {t₁ t₂ : ℝ} (ht₁ : 0 ≤ t₁) (h12 : t₁ ≤ t₂) (b : Belief Ω) :
    M.G_cont t₁ b ≤ M.G_cont t₂ b := by
  have ht₂ : 0 ≤ t₂ := ht₁.trans h12
  refine csSup_le ⟨0, .stop, M.courseLine_stop t₁ b⟩ ?_
  rintro _ ⟨c, rfl⟩
  refine le_trans ?_ (M.courseLine_le_G_cont ht₂ b c)
  unfold courseLine
  have hrg := M.rateGain_nonneg c b
  nlinarith

/-- **Exact agreement at every integer horizon:** `G_cont L b = G L b` for all `L : ℕ`. -/
theorem G_cont_nat (L : ℕ) (b : Belief Ω) : M.G_cont (L : ℝ) b = M.G L b := by
  apply le_antisymm
  · refine csSup_le ⟨0, .stop, M.courseLine_stop L b⟩ ?_
    rintro _ ⟨c, rfl⟩
    exact M.learningValue_ge_line c L b
  · obtain ⟨c, hc⟩ := M.exists_line_eq_W L b
    have hline : M.courseLine (L : ℝ) b c = M.G L b := by
      unfold courseLine rateGain G
      linarith
    rw [← hline]
    exact M.courseLine_le_G_cont (Nat.cast_nonneg L) b c

/-- Real-horizon one-step decomposition of `courseLine (t + 1) b (.go x next)`. -/
lemma courseLine_go_real (t : ℝ) (b : Belief Ω) (x : X) (next : O → Course X O) :
    M.courseLine (t + 1) b (.go x next) =
      M.adv b x + t * M.expLearnYield b x +
        ∑ o, M.obsProb b x o * M.courseLine t (M.post b x o) (next o) := by
  unfold courseLine rateGain adv
  rw [M.expLearnYield_eq]
  simp only [rate, cost]
  have h1 :
      ∑ o, M.obsProb b x o *
          (t * (M.rate (next o) (M.post b x o) - M.greedyPay (M.post b x o)) -
            M.cost (next o) (M.post b x o)) =
      (t + 1) * (∑ o, M.obsProb b x o * M.rate (next o) (M.post b x o)) -
        t * (∑ o, M.obsProb b x o * M.greedyPay (M.post b x o)) -
        ∑ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + M.rate (next o) (M.post b x o)) := by
    simp only [mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun o _ => ?_
    ring
  rw [h1]
  ring

/-- `G_cont t b = 0` identically on `t ∈ [0, 1]`. -/
theorem G_cont_zero_on_unit {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (b : Belief Ω) :
    M.G_cont t b = 0 := by
  apply le_antisymm _ (M.G_cont_nonneg ht0 b)
  calc
    M.G_cont t b ≤ M.G_cont 1 b := M.G_cont_mono ht0 ht1 b
    _ = M.G 1 b := by simpa using M.G_cont_nat 1 b
    _ = 0 := M.G_one b

/-- Exact convexity of `G_cont` on all real `t ≥ 0`. -/
theorem G_cont_convex {t₁ t₂ α β : ℝ} (ht₁ : 0 ≤ t₁) (ht₂ : 0 ≤ t₂)
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) (b : Belief Ω) :
    M.G_cont (α * t₁ + β * t₂) b ≤ α * M.G_cont t₁ b + β * M.G_cont t₂ b := by
  have ht : 0 ≤ α * t₁ + β * t₂ := by positivity
  refine csSup_le ⟨0, .stop, M.courseLine_stop _ b⟩ ?_
  rintro _ ⟨c, rfl⟩
  have h1 := M.courseLine_le_G_cont ht₁ b c
  have h2 := M.courseLine_le_G_cont ht₂ b c
  have hid : M.courseLine (α * t₁ + β * t₂) b c =
      α * M.courseLine t₁ b c + β * M.courseLine t₂ b c := by
    unfold courseLine
    calc
      (α * t₁ + β * t₂) * M.rateGain c b - M.cost c b
          = (α * t₁ + β * t₂) * M.rateGain c b - (α + β) * M.cost c b := by rw [hαβ, one_mul]
      _ = α * (t₁ * M.rateGain c b - M.cost c b) + β * (t₂ * M.rateGain c b - M.cost c b) := by ring
  rw [hid]
  nlinarith

/-- **Exact Continuous-Horizon Bellman Equation for all real `t ≥ 0`:**
    `G_cont (t + 1) b = max_x [ adv b x + t * expLearnYield b x + E_{o|b,x}[ G_cont t b'_o ] ]`. -/
theorem G_cont_bellman {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) :
    M.G_cont (t + 1) b =
      univ.sup' univ_nonempty fun x =>
        M.adv b x + t * M.expLearnYield b x +
          ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o) := by
  set rhs := univ.sup' univ_nonempty fun x =>
    M.adv b x + t * M.expLearnYield b x +
      ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o)
  apply le_antisymm
  · refine csSup_le ⟨0, .stop, M.courseLine_stop _ b⟩ ?_
    rintro _ ⟨c, rfl⟩
    cases c with
    | stop =>
        rw [M.courseLine_stop]
        have hgx : 0 ≤ M.adv b (M.greedyAct b) + t * M.expLearnYield b (M.greedyAct b) +
            ∑ o, M.obsProb b (M.greedyAct b) o * M.G_cont t (M.post b (M.greedyAct b) o) := by
          have ha : M.adv b (M.greedyAct b) = 0 := by
            simp [adv, M.meanPay_greedyAct]
          have hy := mul_nonneg ht (M.expLearnYield_nonneg b (M.greedyAct b))
          have hg : 0 ≤ ∑ o, M.obsProb b (M.greedyAct b) o * M.G_cont t (M.post b (M.greedyAct b) o) :=
            sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b _ o) (M.G_cont_nonneg ht _)
          linarith
        exact hgx.trans (le_sup' (f := fun x => M.adv b x + t * M.expLearnYield b x +
          ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o)) (mem_univ (M.greedyAct b)))
    | go x next =>
        rw [M.courseLine_go_real]
        refine le_trans ?_ (le_sup' (f := fun x => M.adv b x + t * M.expLearnYield b x +
          ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o)) (mem_univ x))
        gcongr with o
        · exact M.obsProb_nonneg b x o
        · exact M.courseLine_le_G_cont ht (M.post b x o) (next o)
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have hex : ∀ o : O, ∃ c : Course X O,
        M.G_cont t (M.post b x o) - ε < M.courseLine t (M.post b x o) c := by
      intro o
      have hne : (Set.range (M.courseLine t (M.post b x o))).Nonempty :=
        ⟨0, .stop, M.courseLine_stop t _⟩
      obtain ⟨v, ⟨c, rfl⟩, hv⟩ := exists_lt_of_lt_csSup hne (by linarith : M.G_cont t (M.post b x o) - ε < M.G_cont t (M.post b x o))
      exact ⟨c, hv⟩
    choose next hnext using hex
    have hsum : ∑ o, M.obsProb b x o * M.G_cont t (M.post b x o) - ε ≤
        ∑ o, M.obsProb b x o * M.courseLine t (M.post b x o) (next o) := by
      have h1 : ∑ o, M.obsProb b x o * (M.G_cont t (M.post b x o) - ε) ≤
          ∑ o, M.obsProb b x o * M.courseLine t (M.post b x o) (next o) :=
        sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (le_of_lt (hnext o)) (M.obsProb_nonneg b x o)
      have h2 : ∑ o, M.obsProb b x o * (M.G_cont t (M.post b x o) - ε) =
          (∑ o, M.obsProb b x o * M.G_cont t (M.post b x o)) - ε := by
        simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, M.obsProb_sum_one, one_mul]
      linarith
    have hle : M.courseLine (t + 1) b (.go x next) ≤ M.G_cont (t + 1) b :=
      M.courseLine_le_G_cont (by linarith) b (.go x next)
    rw [M.courseLine_go_real] at hle
    linarith

/-! ## Section 2: Legendre-Fenchel Cost-of-Gain Duals `phiCont` and `phiDisc` -/

/-- **Continuous-horizon Legendre-Fenchel dual `Φ_cont(b, y)`:**
    minimum expected learning cost required to unlock permanent rate gain `y`. -/
noncomputable def phiCont (b : Belief Ω) (y : ℝ) : ℝ≥0∞ :=
  ⨆ t : {t : ℝ // 0 ≤ t}, ENNReal.ofReal (t.1 * y - M.G_cont t.1 b)

/-- Discrete-horizon Legendre-Fenchel dual `Φ_disc(b, y)` over integer horizons `L : ℕ`. -/
noncomputable def phiDisc (b : Belief Ω) (y : ℝ) : ℝ≥0∞ :=
  ⨆ L : ℕ, ENNReal.ofReal ((L : ℝ) * y - M.G L b)

lemma ofReal_le_phiCont {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) (y : ℝ) :
    ENNReal.ofReal (t * y - M.G_cont t b) ≤ M.phiCont b y :=
  le_iSup (fun s : {s : ℝ // 0 ≤ s} => ENNReal.ofReal (s.1 * y - M.G_cont s.1 b)) ⟨t, ht⟩

lemma ofReal_le_phiDisc (L : ℕ) (b : Belief Ω) (y : ℝ) :
    ENNReal.ofReal ((L : ℝ) * y - M.G L b) ≤ M.phiDisc b y :=
  le_iSup (fun n : ℕ => ENNReal.ofReal ((n : ℝ) * y - M.G n b)) L

private lemma ofReal_sum_le {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    ENNReal.ofReal (∑ i ∈ s, f i) ≤ ∑ i ∈ s, ENNReal.ofReal (f i) := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      exact ENNReal.ofReal_add_le.trans (add_le_add_right ih _)

theorem phiCont_zero_of_nonpos (b : Belief Ω) {y : ℝ} (hy : y ≤ 0) : M.phiCont b y = 0 := by
  refine le_antisymm ?_ zero_le
  refine iSup_le fun ⟨t, ht⟩ => ?_
  have h1 : t * y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ht hy
  have h2 : 0 ≤ M.G_cont t b := M.G_cont_nonneg ht b
  have h3 : t * y - M.G_cont t b ≤ 0 := by linarith
  simp [ENNReal.ofReal_eq_zero.mpr h3]

theorem phiDisc_zero_of_nonpos (b : Belief Ω) {y : ℝ} (hy : y ≤ 0) : M.phiDisc b y = 0 := by
  refine le_antisymm ?_ zero_le
  refine iSup_le fun L => ?_
  have h1 : (L : ℝ) * y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg L) hy
  have h2 : 0 ≤ M.G L b := M.learningValue_nonneg L b
  have h3 : (L : ℝ) * y - M.G L b ≤ 0 := by linarith
  simp [ENNReal.ofReal_eq_zero.mpr h3]

theorem phiCont_mono (b : Belief Ω) {y₁ y₂ : ℝ} (h12 : y₁ ≤ y₂) :
    M.phiCont b y₁ ≤ M.phiCont b y₂ := by
  refine iSup_le fun ⟨t, ht⟩ => ?_
  refine le_trans ?_ (M.ofReal_le_phiCont ht b y₂)
  exact ENNReal.ofReal_le_ofReal (by nlinarith)

theorem phiCont_convex (b : Belief Ω) {y₁ y₂ α β : ℝ}
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) :
    M.phiCont b (α * y₁ + β * y₂) ≤
      ENNReal.ofReal α * M.phiCont b y₁ + ENNReal.ofReal β * M.phiCont b y₂ := by
  refine iSup_le fun ⟨t, ht⟩ => ?_
  have hid : t * (α * y₁ + β * y₂) - M.G_cont t b =
      α * (t * y₁ - M.G_cont t b) + β * (t * y₂ - M.G_cont t b) := by
    calc
      t * (α * y₁ + β * y₂) - M.G_cont t b
          = t * (α * y₁ + β * y₂) - (α + β) * M.G_cont t b := by rw [hαβ, one_mul]
      _ = α * (t * y₁ - M.G_cont t b) + β * (t * y₂ - M.G_cont t b) := by ring
  rw [hid]
  calc
    ENNReal.ofReal (α * (t * y₁ - M.G_cont t b) + β * (t * y₂ - M.G_cont t b))
        ≤ ENNReal.ofReal (α * (t * y₁ - M.G_cont t b)) +
          ENNReal.ofReal (β * (t * y₂ - M.G_cont t b)) := ENNReal.ofReal_add_le
    _ = ENNReal.ofReal α * ENNReal.ofReal (t * y₁ - M.G_cont t b) +
          ENNReal.ofReal β * ENNReal.ofReal (t * y₂ - M.G_cont t b) := by
          rw [ENNReal.ofReal_mul hα, ENNReal.ofReal_mul hβ]
    _ ≤ ENNReal.ofReal α * M.phiCont b y₁ + ENNReal.ofReal β * M.phiCont b y₂ := by
          gcongr
          · exact M.ofReal_le_phiCont ht b y₁
          · exact M.ofReal_le_phiCont ht b y₂

/-- **Exact Discrete-Continuous Sandwich:** `phiDisc b y ≤ phiCont b y ≤ phiDisc b y + max y 0`. -/
theorem phiDisc_le_phiCont (b : Belief Ω) (y : ℝ) : M.phiDisc b y ≤ M.phiCont b y := by
  refine iSup_le fun L => ?_
  rw [← M.G_cont_nat L b]
  exact M.ofReal_le_phiCont (Nat.cast_nonneg L) b y

theorem phiCont_le_phiDisc_add (b : Belief Ω) (y : ℝ) :
    M.phiCont b y ≤ M.phiDisc b y + ENNReal.ofReal (max y 0) := by
  by_cases hy : y ≤ 0
  · rw [M.phiCont_zero_of_nonpos b hy]
    exact zero_le
  · push Not at hy
    refine iSup_le fun ⟨t, ht⟩ => ?_
    set L : ℕ := Nat.floor t
    have hLt : (L : ℝ) ≤ t := Nat.floor_le ht
    have htL1 : t ≤ (L : ℝ) + 1 := le_of_lt (Nat.lt_floor_add_one t)
    have hG : M.G L b ≤ M.G_cont t b := by
      rw [← M.G_cont_nat L b]
      exact M.G_cont_mono (Nat.cast_nonneg L) hLt b
    have hbound : t * y - M.G_cont t b ≤ ((L : ℝ) * y - M.G L b) + max y 0 := by
      rw [max_eq_left hy.le]
      nlinarith
    calc
      ENNReal.ofReal (t * y - M.G_cont t b)
          ≤ ENNReal.ofReal (((L : ℝ) * y - M.G L b) + max y 0) := ENNReal.ofReal_le_ofReal hbound
      _ ≤ ENNReal.ofReal ((L : ℝ) * y - M.G L b) + ENNReal.ofReal (max y 0) := ENNReal.ofReal_add_le
      _ ≤ M.phiDisc b y + ENNReal.ofReal (max y 0) := by gcongr; exact M.ofReal_le_phiDisc L b y

/-- **Every learning course `c` upper-bounds `phiCont` by its cost.** -/
theorem phiCont_le_course_cost (c : Course X O) (b : Belief Ω) {y : ℝ} (hy : y ≤ M.rateGain c b) :
    M.phiCont b y ≤ ENNReal.ofReal (M.cost c b) := by
  refine iSup_le fun ⟨t, ht⟩ => ?_
  have hline := M.courseLine_le_G_cont ht b c
  unfold courseLine at hline
  have hbound : t * y - M.G_cont t b ≤ M.cost c b := by nlinarith
  exact ENNReal.ofReal_le_ofReal hbound

/-! ## Section 3: Exact Biconjugation & Marginal Optimality (`∂Φ/∂y = L`) -/

/-- **Fenchel-Young inequality:** for any real horizon `t ≥ 0` and finite-cost target `y`,
    `t * y - Φ_cont(b, y) ≤ G_cont(t, b)`. -/
theorem fenchel_young_cont {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) (y : ℝ) (hfin : M.phiCont b y ≠ ⊤) :
    t * y - (M.phiCont b y).toReal ≤ M.G_cont t b := by
  have hle : ENNReal.ofReal (t * y - M.G_cont t b) ≤ M.phiCont b y := M.ofReal_le_phiCont ht b y
  have hreal : t * y - M.G_cont t b ≤ (M.phiCont b y).toReal := by
    by_cases hpos : 0 ≤ t * y - M.G_cont t b
    · have := ENNReal.toReal_mono hfin hle
      rwa [ENNReal.toReal_ofReal hpos] at this
    · linarith [ENNReal.toReal_nonneg (a := M.phiCont b y)]
  linarith

/-- **Exact Biconjugation at Every Integer Horizon (`ZERO` error):**
    For every `L : ℕ` and belief `b`, `G L b` is attained exactly by `L * y* - Φ_cont(b, y*)`
    at the optimal course's rate gain `y* ≥ 0`, with `Φ_cont(b, y*) = cost c* b < ⊤`. -/
theorem biconjugate_nat_exact (L : ℕ) (b : Belief Ω) :
    ∃ y : ℝ, 0 ≤ y ∧ M.phiCont b y ≠ ⊤ ∧
      (L : ℝ) * y - (M.phiCont b y).toReal = M.G L b ∧
      ∀ y' : ℝ, M.phiCont b y' ≠ ⊤ → (L : ℝ) * y' - (M.phiCont b y').toReal ≤ M.G L b := by
  obtain ⟨c, hc⟩ := M.exists_line_eq_W L b
  refine ⟨M.rateGain c b, M.rateGain_nonneg c b, ?_, ?_, ?_⟩
  · exact ne_top_of_le_ne_top ENNReal.ofReal_ne_top (M.phiCont_le_course_cost c b le_rfl)
  · have hcost_eq : M.phiCont b (M.rateGain c b) = ENNReal.ofReal (M.cost c b) := by
      apply le_antisymm (M.phiCont_le_course_cost c b le_rfl)
      have h1 : (L : ℝ) * M.rateGain c b - M.G_cont (L : ℝ) b = M.cost c b := by
        rw [M.G_cont_nat L b]
        unfold rateGain G
        linarith
      rw [← h1]
      exact M.ofReal_le_phiCont (Nat.cast_nonneg L) b (M.rateGain c b)
    rw [hcost_eq, ENNReal.toReal_ofReal (M.cost_nonneg c b)]
    unfold rateGain G
    linarith
  · intro y' hfin
    rw [← M.G_cont_nat L b]
    exact M.fenchel_young_cont (Nat.cast_nonneg L) b y' hfin

/-- **Marginal Optimality Law (`∂Φ/∂y = t`):**
    At remaining horizon `t ≥ 0`, a finite-cost target rate gain `y*` attains `G_cont t b`
    if and only if `t` is a subgradient of `phiCont b` at `y*`. -/
theorem marginal_optimality_iff {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) {y : ℝ}
    (hfin : M.phiCont b y ≠ ⊤) :
    t * y - (M.phiCont b y).toReal = M.G_cont t b ↔
      ∀ y' : ℝ, M.phiCont b y' ≠ ⊤ →
        (M.phiCont b y).toReal + t * (y' - y) ≤ (M.phiCont b y').toReal := by
  constructor
  · intro heq y' hfin'
    have hfy := M.fenchel_young_cont ht b y' hfin'
    linarith
  · intro hsub
    apply le_antisymm (M.fenchel_young_cont ht b y hfin)
    refine csSup_le ⟨0, .stop, M.courseLine_stop t b⟩ ?_
    rintro _ ⟨c, rfl⟩
    have hfin' : M.phiCont b (M.rateGain c b) ≠ ⊤ :=
      ne_top_of_le_ne_top ENNReal.ofReal_ne_top (M.phiCont_le_course_cost c b le_rfl)
    have hle_cost : (M.phiCont b (M.rateGain c b)).toReal ≤ M.cost c b := by
      have := ENNReal.toReal_mono ENNReal.ofReal_ne_top (M.phiCont_le_course_cost c b le_rfl)
      rwa [ENNReal.toReal_ofReal (M.cost_nonneg c b)] at this
    have hs := hsub (M.rateGain c b) hfin'
    unfold courseLine
    linarith

/-! ## Section 4: Finiteness Under Sublinear (`√L`) Regret vs Uninformative Domain Boundary -/

/-- Exact relation `G L b + bayesRegret L b = L * evpi b`. -/
lemma G_add_bayesRegret (L : ℕ) (b : Belief Ω) :
    M.G L b + M.bayesRegret L b = (L : ℝ) * M.evpi b := by
  unfold G bayesRegret evpi
  ring

/-- **General sublinear-regret finiteness:**
    Whenever Bayes regret grows sublinearly (`∀ ε > 0, ∃ B, ∀ L, R*(L, b) ≤ ε * L + B`),
    both `phiDisc b y` and `phiCont b y` are FINITE for EVERY `y < EVPI(b)`, even when
    asymptotic total regret `C* = lim R*(L, b) = +∞` diverges. -/
theorem phiCont_finite_of_sublinear_regret (b : Belief Ω) {y : ℝ}
    (hsub : ∀ ε : ℝ, 0 < ε → ∃ B : ℝ, ∀ L : ℕ, M.bayesRegret L b ≤ ε * (L : ℝ) + B)
    (hy : y < M.evpi b) :
    M.phiDisc b y < ⊤ ∧ M.phiCont b y < ⊤ := by
  have hδ : 0 < M.evpi b - y := sub_pos.mpr hy
  obtain ⟨B, hB⟩ := hsub (M.evpi b - y) hδ
  have hdisc : M.phiDisc b y ≤ ENNReal.ofReal B := by
    refine iSup_le fun L => ?_
    have hG := M.G_add_bayesRegret L b
    have hbound : (L : ℝ) * y - M.G L b ≤ B := by linarith [hB L]
    exact ENNReal.ofReal_le_ofReal hbound
  refine ⟨lt_of_le_of_lt hdisc ENNReal.ofReal_lt_top, ?_⟩
  calc
    M.phiCont b y ≤ M.phiDisc b y + ENNReal.ofReal (max y 0) := M.phiCont_le_phiDisc_add b y
    _ ≤ ENNReal.ofReal B + ENNReal.ofReal (max y 0) := by gcongr
    _ < ⊤ := ENNReal.add_lt_top.mpr ⟨ENNReal.ofReal_lt_top, ENNReal.ofReal_lt_top⟩

/-- **Explicit `√L`-regret bound:**
    If Bayes regret satisfies `R*(L, b) ≤ C √L`, then for EVERY `y < EVPI(b)`,
    both `phiDisc b y` and `phiCont b y` are FINITE, with explicit closed-form bound
    `phiDisc b y ≤ C² / (4 * (EVPI(b) - y))`. -/
theorem phiCont_finite_of_sqrt_regret (b : Belief Ω) {C y : ℝ}
    (hreg : ∀ L : ℕ, M.bayesRegret L b ≤ C * Real.sqrt (L : ℝ))
    (hy : y < M.evpi b) :
    M.phiDisc b y ≤ ENNReal.ofReal (C ^ 2 / (4 * (M.evpi b - y))) ∧
    M.phiCont b y < ⊤ := by
  set δ := M.evpi b - y
  have hδ : 0 < δ := sub_pos.mpr hy
  have hdisc : M.phiDisc b y ≤ ENNReal.ofReal (C ^ 2 / (4 * δ)) := by
    refine iSup_le fun L => ?_
    have hG : (L : ℝ) * y - M.G L b = M.bayesRegret L b - (L : ℝ) * δ := by
      have := M.G_add_bayesRegret L b
      dsimp only [δ]
      linarith
    have hsqrt : Real.sqrt (L : ℝ) ^ 2 = (L : ℝ) := Real.sq_sqrt (Nat.cast_nonneg L)
    have hquad : C * Real.sqrt (L : ℝ) - (L : ℝ) * δ ≤ C ^ 2 / (4 * δ) := by
      have hsq : 0 ≤ (2 * δ * Real.sqrt (L : ℝ) - C) ^ 2 := sq_nonneg _
      have h4δ : 0 < 4 * δ := by linarith
      rw [le_div_iff₀ h4δ]
      have hid : (C * Real.sqrt (L : ℝ) - Real.sqrt (L : ℝ) ^ 2 * δ) * (4 * δ) =
          C ^ 2 - (2 * δ * Real.sqrt (L : ℝ) - C) ^ 2 := by ring
      rw [hsqrt] at hid
      linarith
    have hbound : (L : ℝ) * y - M.G L b ≤ C ^ 2 / (4 * δ) := by linarith [hreg L]
    exact ENNReal.ofReal_le_ofReal hbound
  refine ⟨hdisc, ?_⟩
  calc
    M.phiCont b y ≤ M.phiDisc b y + ENNReal.ofReal (max y 0) := M.phiCont_le_phiDisc_add b y
    _ ≤ ENNReal.ofReal (C ^ 2 / (4 * δ)) + ENNReal.ofReal (max y 0) := by gcongr
    _ < ⊤ := ENNReal.add_lt_top.mpr ⟨ENNReal.ofReal_lt_top, ENNReal.ofReal_lt_top⟩

/-- **Uninformative-observation boundary (referee check):**
    If observation likelihoods do not depend on the world `ω`, then `G L b = 0` for all `L`,
    so `phiCont b y = ⊤` for ALL `y > 0` even if `evpi b > 0`. Thus the exact finiteness
    threshold is the attainable asymptotic learning rate `g_∞(b)`, not raw `evpi b`. -/
theorem uninformative_phiCont_top
    (huninf : ∀ ω₁ ω₂ x o, M.lik ω₁ x o = M.lik ω₂ x o)
    (b : Belief Ω) {y : ℝ} (hy : 0 < y) :
    M.phiCont b y = ⊤ := by
  have hpost : ∀ (b' : Belief Ω) (x : X) (o : O), M.post b' x o = b' := by
    intro b' x o
    by_cases h0 : M.obsProb b' x o = 0
    · simp [post, h0]
    · ext ω
      simp only [post, h0, ↓reduceDIte]
      have hobs : M.obsProb b' x o = M.lik ω x o := by
        unfold obsProb
        calc
          ∑ ω', b'.p ω' * M.lik ω' x o = ∑ ω', b'.p ω' * M.lik ω x o :=
            sum_congr rfl fun ω' _ => by rw [huninf ω' ω x o]
          _ = (∑ ω', b'.p ω') * M.lik ω x o := (sum_mul _ _ _).symm
          _ = M.lik ω x o := by rw [b'.sum_one, one_mul]
      rw [hobs] at h0 ⊢
      exact mul_div_cancel_right₀ (b'.p ω) h0
  have hG0 : ∀ L b', M.G L b' = 0 := by
    intro L
    induction L with
    | zero => intro b'; exact M.G_zero b'
    | succ L ih =>
        intro b'
        apply le_antisymm _ (M.learningValue_nonneg (L + 1) b')
        rw [M.learningValue_bellman]
        refine sup'_le univ_nonempty _ fun x _ => ?_
        have hsum0 : ∑ o, M.obsProb b' x o *
            (M.learnReward L b' (M.post b' x o) + M.G L (M.post b' x o)) = 0 := by
          refine sum_eq_zero fun o _ => ?_
          rw [hpost b' x o, ih b']
          simp [learnReward, learnYield, M.meanPay_greedyAct]
        rw [hsum0, add_zero]
        exact M.adv_nonpos b' x
  by_contra hne
  obtain ⟨L, hL⟩ := exists_nat_gt (((M.phiCont b y).toReal + 1) / y)
  have hLy : (M.phiCont b y).toReal + 1 < (L : ℝ) * y := (div_lt_iff₀ hy).mp hL
  have hle : ENNReal.ofReal ((L : ℝ) * y - M.G L b) ≤ M.phiCont b y := by
    rw [← M.G_cont_nat L b]
    exact M.ofReal_le_phiCont (Nat.cast_nonneg L) b y
  rw [hG0 L b, sub_zero] at hle
  have hreal := ENNReal.toReal_mono hne hle
  rw [ENNReal.toReal_ofReal (by positivity)] at hreal
  linarith

/-! ## Section 5: Horizon-Free Dual Bellman Operator `T_dual` (No `L`, No Menu of Courses) -/

/-- One-step action dual cost: taking `x` pays immediate shortfall `-adv b x + max y 0`,
    collects immediate permanent gain `expLearnYield b x`, and allocates remaining target
    `y - expLearnYield b x` across posterior outcomes `b'_o` by infimal convolution. -/
noncomputable def psiAct (Ψ : Belief Ω → ℝ → ℝ≥0∞) (b : Belief Ω) (x : X) (y : ℝ) : ℝ≥0∞ :=
  ENNReal.ofReal (-M.adv b x + max y 0) +
    ⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y - M.expLearnYield b x),
      ∑ o, ENNReal.ofReal (M.obsProb b x o) * Ψ (M.post b x o) (yo o)

/-- **Horizon-free dual Bellman operator `T_dual`:** lower convex envelope over finite action mixtures
    of `psiAct Ψ`. Neither horizon `L` nor any menu of courses appears anywhere.
    Note: `T_dual (Ψ + c) = T_dual Ψ + c`, so fixed-point uniqueness requires the boundary
    normalization `Ψ b y = 0` for `y ≤ 0` (which `phiCont` satisfies via `phiCont_zero_of_nonpos`). -/
noncomputable def T_dual (Ψ : Belief Ω → ℝ → ℝ≥0∞) (b : Belief Ω) (y : ℝ) : ℝ≥0∞ :=
  ⨅ (μ : X → ℝ) (yx : X → ℝ)
    (_ : ∀ x, 0 ≤ μ x) (_ : ∑ x, μ x = 1) (_ : ∑ x, μ x * yx x = y),
      ∑ x, ENNReal.ofReal (μ x) * M.psiAct Ψ b x (yx x)

/-- Weak duality for one action: `phiCont b y ≤ psiAct phiCont b x y` for all `x, y`. -/
theorem phiCont_le_psiAct (b : Belief Ω) (x : X) (y : ℝ) :
    M.phiCont b y ≤ M.psiAct M.phiCont b x y := by
  by_cases hy : y ≤ 0
  · rw [M.phiCont_zero_of_nonpos b hy]
    exact zero_le
  · push Not at hy
    unfold psiAct
    rw [ENNReal.add_iInf]
    refine le_iInf fun yo => ?_
    rw [ENNReal.add_iInf]
    refine le_iInf fun hyo => ?_
    refine iSup_le fun ⟨t, ht⟩ => ?_
    by_cases ht1 : t ≤ 1
    · rw [M.G_cont_zero_on_unit ht ht1 b, sub_zero]
      have h1 : t * y ≤ -M.adv b x + max y 0 := by
        rw [max_eq_left hy.le]
        have ha := M.adv_nonpos b x
        nlinarith
      exact (ENNReal.ofReal_le_ofReal h1).trans le_self_add
    · push Not at ht1
      set s : ℝ := t - 1
      have hs : 0 ≤ s := by linarith
      have ht_eq : t = s + 1 := by ring
      have hbell : M.adv b x + s * M.expLearnYield b x +
          ∑ o, M.obsProb b x o * M.G_cont s (M.post b x o) ≤ M.G_cont (s + 1) b := by
        rw [M.G_cont_bellman hs b]
        exact le_sup' (f := fun x' => M.adv b x' + s * M.expLearnYield b x' +
          ∑ o, M.obsProb b x' o * M.G_cont s (M.post b x' o)) (mem_univ x)
      have hbound : t * y - M.G_cont t b ≤
          (-M.adv b x + max y 0) +
            ∑ o, M.obsProb b x o * (s * yo o - M.G_cont s (M.post b x o)) := by
        rw [ht_eq, max_eq_left hy.le]
        have hsum : ∑ o, M.obsProb b x o * (s * yo o - M.G_cont s (M.post b x o)) =
            s * (y - M.expLearnYield b x) - ∑ o, M.obsProb b x o * M.G_cont s (M.post b x o) := by
          have hterm : ∀ o, M.obsProb b x o * (s * yo o - M.G_cont s (M.post b x o)) =
              s * (M.obsProb b x o * yo o) - M.obsProb b x o * M.G_cont s (M.post b x o) := fun o => by ring
          simp_rw [hterm, sum_sub_distrib, ← mul_sum, hyo]
        linarith
      calc
        ENNReal.ofReal (t * y - M.G_cont t b)
            ≤ ENNReal.ofReal ((-M.adv b x + max y 0) +
                ∑ o, M.obsProb b x o * (s * yo o - M.G_cont s (M.post b x o))) :=
              ENNReal.ofReal_le_ofReal hbound
        _ ≤ ENNReal.ofReal (-M.adv b x + max y 0) +
              ENNReal.ofReal (∑ o, M.obsProb b x o * (s * yo o - M.G_cont s (M.post b x o))) :=
              ENNReal.ofReal_add_le
        _ ≤ ENNReal.ofReal (-M.adv b x + max y 0) +
              ∑ o, ENNReal.ofReal (M.obsProb b x o * (s * yo o - M.G_cont s (M.post b x o))) := by
              gcongr; exact ofReal_sum_le univ _
        _ = ENNReal.ofReal (-M.adv b x + max y 0) +
              ∑ o, ENNReal.ofReal (M.obsProb b x o) *
                ENNReal.ofReal (s * yo o - M.G_cont s (M.post b x o)) := by
              congr 1
              exact sum_congr rfl fun o _ => ENNReal.ofReal_mul (M.obsProb_nonneg b x o)
        _ ≤ ENNReal.ofReal (-M.adv b x + max y 0) +
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o) := by
              gcongr with o
              exact M.ofReal_le_phiCont hs (M.post b x o) (yo o)

/-- Finite-mixture convexity of `phiCont b`. -/
lemma phiCont_convex_finset (b : Belief Ω) (μ yx : X → ℝ)
    (hμ : ∀ x, 0 ≤ μ x) (hsum : ∑ x, μ x = 1) :
    M.phiCont b (∑ x, μ x * yx x) ≤ ∑ x, ENNReal.ofReal (μ x) * M.phiCont b (yx x) := by
  refine iSup_le fun ⟨t, ht⟩ => ?_
  have hid : t * (∑ x, μ x * yx x) - M.G_cont t b =
      ∑ x, μ x * (t * yx x - M.G_cont t b) := by
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, mul_sum]
    congr 1
    exact sum_congr rfl fun x _ => by ring
  rw [hid]
  calc
    ENNReal.ofReal (∑ x, μ x * (t * yx x - M.G_cont t b))
        ≤ ∑ x, ENNReal.ofReal (μ x * (t * yx x - M.G_cont t b)) := ofReal_sum_le univ _
    _ = ∑ x, ENNReal.ofReal (μ x) * ENNReal.ofReal (t * yx x - M.G_cont t b) :=
        sum_congr rfl fun x _ => ENNReal.ofReal_mul (hμ x)
    _ ≤ ∑ x, ENNReal.ofReal (μ x) * M.phiCont b (yx x) := by
        gcongr with x
        exact M.ofReal_le_phiCont ht b (yx x)

/-- **Weak dual Bellman inequality:** `phiCont b y ≤ T_dual phiCont b y` for ALL `y : ℝ`. -/
theorem phiCont_le_T_dual (b : Belief Ω) (y : ℝ) :
    M.phiCont b y ≤ M.T_dual M.phiCont b y := by
  unfold T_dual
  refine le_iInf fun μ => le_iInf fun yx => le_iInf fun hμ => le_iInf fun hsum => le_iInf fun hy => ?_
  rw [← hy]
  calc
    M.phiCont b (∑ x, μ x * yx x)
        ≤ ∑ x, ENNReal.ofReal (μ x) * M.phiCont b (yx x) := M.phiCont_convex_finset b μ yx hμ hsum
    _ ≤ ∑ x, ENNReal.ofReal (μ x) * M.psiAct M.phiCont b x (yx x) := by
        gcongr with x
        exact M.phiCont_le_psiAct b x (yx x)

lemma psiAct_le_T_dual (Ψ : Belief Ω → ℝ → ℝ≥0∞) (b : Belief Ω) (x : X) (y : ℝ) :
    M.T_dual Ψ b y ≤ M.psiAct Ψ b x y := by
  unfold T_dual
  refine iInf_le_of_le (fun x' => if x' = x then 1 else 0) ?_
  refine iInf_le_of_le (fun _ => y) ?_
  refine iInf_le_of_le (fun x' => by dsimp only; split_ifs <;> norm_num) ?_
  refine iInf_le_of_le (by simp) ?_
  refine iInf_le_of_le (by simp) ?_
  have hsum : ∑ x' : X, ENNReal.ofReal (if x' = x then (1 : ℝ) else 0) * M.psiAct Ψ b x' y =
      M.psiAct Ψ b x y := by
    rw [Finset.sum_eq_single x]
    · simp
    · intro x' _ hne; simp [hne]
    · intro hx; exact (hx (mem_univ x)).elim
  exact le_of_eq hsum

/-- `T_dual phiCont b y = 0` for all `y ≤ 0` (via the greedy action `greedyAct b`). -/
lemma T_dual_zero_of_nonpos (b : Belief Ω) {y : ℝ} (hy : y ≤ 0) :
    M.T_dual M.phiCont b y = 0 := by
  refine le_antisymm ?_ zero_le
  refine (M.psiAct_le_T_dual M.phiCont b (M.greedyAct b) y).trans ?_
  unfold psiAct
  have hadv : M.adv b (M.greedyAct b) = 0 := by simp [adv, M.meanPay_greedyAct]
  have hmax : max y 0 = 0 := max_eq_right hy
  rw [hadv, hmax, neg_zero, add_zero, ENNReal.ofReal_zero, zero_add]
  set c_val : ℝ := y - M.expLearnYield b (M.greedyAct b)
  have hc_nonpos : c_val ≤ 0 := by
    have := M.expLearnYield_nonneg b (M.greedyAct b)
    dsimp only [c_val]; linarith
  refine iInf_le_of_le (fun _ => c_val) ?_
  refine iInf_le_of_le (by rw [← sum_mul, M.obsProb_sum_one, one_mul]) ?_
  simp [M.phiCont_zero_of_nonpos _ hc_nonpos]

/-- **Every learning course `c` upper-bounds `T_dual phiCont` at `rateGain c b` by `cost c b`.** -/
theorem T_dual_le_course_cost (c : Course X O) (b : Belief Ω) :
    M.T_dual M.phiCont b (M.rateGain c b) ≤ ENNReal.ofReal (M.cost c b) := by
  cases c with
  | stop =>
      have hrg : M.rateGain .stop b = 0 := by simp [rateGain, rate]
      rw [hrg, M.T_dual_zero_of_nonpos b le_rfl]
      exact zero_le
  | go x next =>
      refine (M.psiAct_le_T_dual M.phiCont b x (M.rateGain (.go x next) b)).trans ?_
      unfold psiAct
      set yo : O → ℝ := fun o => M.rateGain (next o) (M.post b x o)
      have hyo : ∑ o, M.obsProb b x o * yo o =
          M.rateGain (.go x next) b - M.expLearnYield b x := by
        dsimp only [yo]
        rw [M.expLearnYield_eq]
        unfold rateGain
        simp only [rate, mul_sub, sum_sub_distrib]
        ring
      have hinf_le : (⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o =
            M.rateGain (.go x next) b - M.expLearnYield b x),
            ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)) ≤
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o) :=
        iInf_le_of_le yo (iInf_le_of_le hyo le_rfl)
      have hrg_nonneg : 0 ≤ M.rateGain (.go x next) b := M.rateGain_nonneg _ b
      have h1 : ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o) ≤
          ENNReal.ofReal (∑ o, M.obsProb b x o * M.cost (next o) (M.post b x o)) := by
        calc
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)
              ≤ ∑ o, ENNReal.ofReal (M.obsProb b x o) * ENNReal.ofReal (M.cost (next o) (M.post b x o)) := by
                gcongr with o
                exact M.phiCont_le_course_cost (next o) (M.post b x o) le_rfl
          _ = ∑ o, ENNReal.ofReal (M.obsProb b x o * M.cost (next o) (M.post b x o)) :=
                sum_congr rfl fun o _ => (ENNReal.ofReal_mul (M.obsProb_nonneg b x o)).symm
          _ = ENNReal.ofReal (∑ o, M.obsProb b x o * M.cost (next o) (M.post b x o)) :=
                (ENNReal.ofReal_sum_of_nonneg fun o _ =>
                  mul_nonneg (M.obsProb_nonneg b x o) (M.cost_nonneg _ _)).symm
      have h2 : 0 ≤ -M.adv b x + M.rateGain (.go x next) b := by
        linarith [M.adv_nonpos b x, hrg_nonneg]
      have h3 : 0 ≤ ∑ o, M.obsProb b x o * M.cost (next o) (M.post b x o) :=
        sum_nonneg fun o _ => mul_nonneg (M.obsProb_nonneg b x o) (M.cost_nonneg _ _)
      have hcost_eq : (-M.adv b x + M.rateGain (.go x next) b) +
          ∑ o, M.obsProb b x o * M.cost (next o) (M.post b x o) = M.cost (.go x next) b := by
        unfold adv rateGain
        simp only [rate, cost, mul_add, sum_add_distrib]
        ring
      calc
        ENNReal.ofReal (-M.adv b x + max (M.rateGain (.go x next) b) 0) +
            ⨅ (yo' : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo' o =
              M.rateGain (.go x next) b - M.expLearnYield b x),
              ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo' o)
            ≤ ENNReal.ofReal (-M.adv b x + M.rateGain (.go x next) b) +
              ENNReal.ofReal (∑ o, M.obsProb b x o * M.cost (next o) (M.post b x o)) := by
              rw [max_eq_left hrg_nonneg]
              gcongr
              exact hinf_le.trans h1
        _ = ENNReal.ofReal ((-M.adv b x + M.rateGain (.go x next) b) +
              ∑ o, M.obsProb b x o * M.cost (next o) (M.post b x o)) :=
              (ENNReal.ofReal_add h2 h3).symm
        _ = ENNReal.ofReal (M.cost (.go x next) b) := by rw [hcost_eq]

/-- `psiAct phiCont` is monotone nondecreasing in `y`. -/
lemma psiAct_phiCont_mono (b : Belief Ω) (x : X) {y₁ y₂ : ℝ} (h12 : y₁ ≤ y₂) :
    M.psiAct M.phiCont b x y₁ ≤ M.psiAct M.phiCont b x y₂ := by
  unfold psiAct
  refine add_le_add (ENNReal.ofReal_le_ofReal (by linarith [max_le_max_right (0 : ℝ) h12])) ?_
  refine le_iInf fun yo₂ => le_iInf fun hyo₂ => ?_
  set yo₁ : O → ℝ := fun o => yo₂ o - (y₂ - y₁)
  have hyo₁ : ∑ o, M.obsProb b x o * yo₁ o = y₁ - M.expLearnYield b x := by
    dsimp only [yo₁]
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, M.obsProb_sum_one, one_mul, hyo₂]
    ring
  refine iInf_le_of_le yo₁ (iInf_le_of_le hyo₁ ?_)
  gcongr with o
  exact M.phiCont_mono (M.post b x o) (by dsimp only [yo₁]; linarith)

/-- `T_dual phiCont b` is monotone nondecreasing in `y`. -/
lemma T_dual_mono (b : Belief Ω) {y₁ y₂ : ℝ} (h12 : y₁ ≤ y₂) :
    M.T_dual M.phiCont b y₁ ≤ M.T_dual M.phiCont b y₂ := by
  unfold T_dual
  refine le_iInf fun μ => le_iInf fun yx => le_iInf fun hμ => le_iInf fun hsum => le_iInf fun hy => ?_
  set yx₁ : X → ℝ := fun x => yx x - (y₂ - y₁)
  have hy₁ : ∑ x, μ x * yx₁ x = y₁ := by
    dsimp only [yx₁]
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hsum, one_mul, hy]
    ring
  refine iInf_le_of_le μ (iInf_le_of_le yx₁ (iInf_le_of_le hμ (iInf_le_of_le hsum (iInf_le_of_le hy₁ ?_))))
  gcongr with x
  exact M.psiAct_phiCont_mono b x (by dsimp only [yx₁]; linarith)

private lemma mul_iInf_prop {a : ℝ} (ha : 0 < a) {P : Prop} (f : P → ℝ≥0∞) :
    ENNReal.ofReal a * (⨅ h : P, f h) = ⨅ h : P, ENNReal.ofReal a * f h := by
  by_cases hP : P
  · simp [hP]
  · have hne : ENNReal.ofReal a ≠ 0 := by
      simp [ENNReal.ofReal_eq_zero, not_le.mpr ha]
    simp [hP, ENNReal.mul_top hne]

/-- `psiAct phiCont b x` is convex in `y`. -/
lemma psiAct_phiCont_convex (b : Belief Ω) (x : X) {y₁ y₂ α β : ℝ}
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) :
    M.psiAct M.phiCont b x (α * y₁ + β * y₂) ≤
      ENNReal.ofReal α * M.psiAct M.phiCont b x y₁ +
        ENNReal.ofReal β * M.psiAct M.phiCont b x y₂ := by
  by_cases hα0 : α = 0
  · subst hα0
    have hβ1 : β = 1 := by linarith
    subst hβ1
    simp
  by_cases hβ0 : β = 0
  · subst hβ0
    have hα1 : α = 1 := by linarith
    subst hα1
    simp
  have hαpos : 0 < α := lt_of_le_of_ne hα (Ne.symm hα0)
  have hβpos : 0 < β := lt_of_le_of_ne hβ (Ne.symm hβ0)
  unfold psiAct
  rw [mul_add, mul_add]
  have hinf1 : ENNReal.ofReal α *
      (⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₁ - M.expLearnYield b x),
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) =
      ⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₁ - M.expLearnYield b x),
        ENNReal.ofReal α * ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o) := by
    rw [ENNReal.mul_iInf (fun h => absurd h ENNReal.ofReal_ne_top)]
    refine iInf_congr fun yo => ?_
    exact mul_iInf_prop hαpos _
  have hinf2 : ENNReal.ofReal β *
      (⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₂ - M.expLearnYield b x),
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) =
      ⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₂ - M.expLearnYield b x),
        ENNReal.ofReal β * ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o) := by
    rw [ENNReal.mul_iInf (fun h => absurd h ENNReal.ofReal_ne_top)]
    refine iInf_congr fun yo => ?_
    exact mul_iInf_prop hβpos _
  rw [hinf1, hinf2]
  have hlin : ENNReal.ofReal (-M.adv b x + max (α * y₁ + β * y₂) 0) ≤
      ENNReal.ofReal α * ENNReal.ofReal (-M.adv b x + max y₁ 0) +
        ENNReal.ofReal β * ENNReal.ofReal (-M.adv b x + max y₂ 0) := by
    rw [← ENNReal.ofReal_mul hα, ← ENNReal.ofReal_mul hβ]
    have h1 : 0 ≤ α * (-M.adv b x + max y₁ 0) :=
      mul_nonneg hα (by linarith [M.adv_nonpos b x, le_max_right y₁ 0])
    have h2 : 0 ≤ β * (-M.adv b x + max y₂ 0) :=
      mul_nonneg hβ (by linarith [M.adv_nonpos b x, le_max_right y₂ 0])
    rw [← ENNReal.ofReal_add h1 h2]
    refine ENNReal.ofReal_le_ofReal ?_
    have hmax : max (α * y₁ + β * y₂) 0 ≤ α * max y₁ 0 + β * max y₂ 0 := by
      refine max_le ?_ (by positivity)
      exact add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) hα)
        (mul_le_mul_of_nonneg_left (le_max_left _ _) hβ)
    calc
      -M.adv b x + max (α * y₁ + β * y₂) 0
          = (α + β) * (-M.adv b x) + max (α * y₁ + β * y₂) 0 := by rw [hαβ, one_mul]
      _ ≤ (α + β) * (-M.adv b x) + (α * max y₁ 0 + β * max y₂ 0) := by linarith
      _ = α * (-M.adv b x + max y₁ 0) + β * (-M.adv b x + max y₂ 0) := by ring
  have hconv :
      (⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = α * y₁ + β * y₂ - M.expLearnYield b x),
        ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) ≤
      (⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₁ - M.expLearnYield b x),
        ENNReal.ofReal α * ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) +
      (⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₂ - M.expLearnYield b x),
        ENNReal.ofReal β * ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) := by
    rw [ENNReal.iInf_add]
    refine le_iInf fun yo₁ => ?_
    rw [ENNReal.iInf_add]
    refine le_iInf fun hyo₁ => ?_
    rw [ENNReal.add_iInf]
    refine le_iInf fun yo₂ => ?_
    rw [ENNReal.add_iInf]
    refine le_iInf fun hyo₂ => ?_
    set yo : O → ℝ := fun o => α * yo₁ o + β * yo₂ o
    have hyo : ∑ o, M.obsProb b x o * yo o = α * y₁ + β * y₂ - M.expLearnYield b x := by
      dsimp only [yo]
      have hterm : ∀ o, M.obsProb b x o * (α * yo₁ o + β * yo₂ o) =
          α * (M.obsProb b x o * yo₁ o) + β * (M.obsProb b x o * yo₂ o) := fun o => by ring
      calc
        ∑ o, M.obsProb b x o * (α * yo₁ o + β * yo₂ o)
            = α * (∑ o, M.obsProb b x o * yo₁ o) + β * (∑ o, M.obsProb b x o * yo₂ o) := by
              simp_rw [hterm, sum_add_distrib, ← mul_sum]
        _ = α * (y₁ - M.expLearnYield b x) + β * (y₂ - M.expLearnYield b x) := by rw [hyo₁, hyo₂]
        _ = α * y₁ + β * y₂ - (α + β) * M.expLearnYield b x := by ring
        _ = α * y₁ + β * y₂ - M.expLearnYield b x := by rw [hαβ, one_mul]
    refine iInf_le_of_le yo (iInf_le_of_le hyo ?_)
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine sum_le_sum fun o _ => ?_
    calc
      ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (α * yo₁ o + β * yo₂ o)
          ≤ ENNReal.ofReal (M.obsProb b x o) *
              (ENNReal.ofReal α * M.phiCont (M.post b x o) (yo₁ o) +
                ENNReal.ofReal β * M.phiCont (M.post b x o) (yo₂ o)) := by
            gcongr
            exact M.phiCont_convex (M.post b x o) hα hβ hαβ
      _ = ENNReal.ofReal α * (ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo₁ o)) +
            ENNReal.ofReal β * (ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo₂ o)) := by
            rw [mul_add, mul_left_comm (ENNReal.ofReal (M.obsProb b x o)) (ENNReal.ofReal α),
              mul_left_comm (ENNReal.ofReal (M.obsProb b x o)) (ENNReal.ofReal β)]
  calc
    ENNReal.ofReal (-M.adv b x + max (α * y₁ + β * y₂) 0) +
        ⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = α * y₁ + β * y₂ - M.expLearnYield b x),
          ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)
        ≤ (ENNReal.ofReal α * ENNReal.ofReal (-M.adv b x + max y₁ 0) +
            ENNReal.ofReal β * ENNReal.ofReal (-M.adv b x + max y₂ 0)) +
          ((⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₁ - M.expLearnYield b x),
            ENNReal.ofReal α * ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o)) +
          (⨅ (yo : O → ℝ) (_ : ∑ o, M.obsProb b x o * yo o = y₂ - M.expLearnYield b x),
            ENNReal.ofReal β * ∑ o, ENNReal.ofReal (M.obsProb b x o) * M.phiCont (M.post b x o) (yo o))) :=
          add_le_add hlin hconv
    _ = _ := by ac_rfl

/-- `T_dual phiCont b` is convex in `y`. -/
theorem T_dual_convex (b : Belief Ω) {y₁ y₂ α β : ℝ}
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1) :
    M.T_dual M.phiCont b (α * y₁ + β * y₂) ≤
      ENNReal.ofReal α * M.T_dual M.phiCont b y₁ +
        ENNReal.ofReal β * M.T_dual M.phiCont b y₂ := by
  by_cases hα0 : α = 0
  · subst hα0
    have hβ1 : β = 1 := by linarith
    subst hβ1
    simp
  by_cases hβ0 : β = 0
  · subst hβ0
    have hα1 : α = 1 := by linarith
    subst hα1
    simp
  have hαpos : 0 < α := lt_of_le_of_ne hα (Ne.symm hα0)
  have hβpos : 0 < β := lt_of_le_of_ne hβ (Ne.symm hβ0)
  have hαne : ENNReal.ofReal α ≠ 0 := by simp [ENNReal.ofReal_eq_zero, not_le.mpr hαpos]
  have hβne : ENNReal.ofReal β ≠ 0 := by simp [ENNReal.ofReal_eq_zero, not_le.mpr hβpos]
  unfold T_dual
  have hpull : ∀ (f : (X → ℝ) → (X → ℝ) → ℝ≥0∞) (a y0 : ℝ), 0 < a →
      ENNReal.ofReal a *
        (⨅ (μ : X → ℝ) (yx : X → ℝ) (_ : ∀ x, 0 ≤ μ x) (_ : ∑ x, μ x = 1) (_ : ∑ x, μ x * yx x = y0), f μ yx) =
      ⨅ (μ : X → ℝ) (yx : X → ℝ) (_ : ∀ x, 0 ≤ μ x) (_ : ∑ x, μ x = 1) (_ : ∑ x, μ x * yx x = y0),
        ENNReal.ofReal a * f μ yx := by
    intro f a y0 ha
    rw [ENNReal.mul_iInf (fun h => absurd h ENNReal.ofReal_ne_top)]
    refine iInf_congr fun μ => ?_
    rw [ENNReal.mul_iInf (fun h => absurd h ENNReal.ofReal_ne_top)]
    refine iInf_congr fun yx => ?_
    rw [mul_iInf_prop ha]
    refine iInf_congr fun _ => ?_
    rw [mul_iInf_prop ha]
    refine iInf_congr fun _ => ?_
    exact mul_iInf_prop ha _
  rw [hpull _ α y₁ hαpos, hpull _ β y₂ hβpos]
  simp_rw [ENNReal.iInf_add, ENNReal.add_iInf]
  refine le_iInf fun μ₁ => le_iInf fun yx₁ => le_iInf fun hμ₁ => le_iInf fun hs₁ => le_iInf fun hy₁ =>
    le_iInf fun μ₂ => le_iInf fun yx₂ => le_iInf fun hμ₂ => le_iInf fun hs₂ => le_iInf fun hy₂ => ?_
  set μ : X → ℝ := fun x => α * μ₁ x + β * μ₂ x
  set yx : X → ℝ := fun x =>
    if μ x = 0 then 0 else (α * μ₁ x * yx₁ x + β * μ₂ x * yx₂ x) / μ x
  have hμ : ∀ x, 0 ≤ μ x := fun x => by dsimp only [μ]; exact add_nonneg (mul_nonneg hα (hμ₁ x)) (mul_nonneg hβ (hμ₂ x))
  have hs : ∑ x, μ x = 1 := by
    dsimp only [μ]
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hs₁, hs₂]
    linarith
  have hy : ∑ x, μ x * yx x = α * y₁ + β * y₂ := by
    have hterm : ∀ x, μ x * yx x = α * (μ₁ x * yx₁ x) + β * (μ₂ x * yx₂ x) := by
      intro x
      dsimp only [yx]
      split_ifs with h0
      · have hm1 : α * μ₁ x = 0 := by
          have := mul_nonneg hα (hμ₁ x); have := mul_nonneg hβ (hμ₂ x)
          dsimp only [μ] at h0; linarith
        have hm2 : β * μ₂ x = 0 := by
          have := mul_nonneg hα (hμ₁ x); have := mul_nonneg hβ (hμ₂ x)
          dsimp only [μ] at h0; linarith
        rw [h0, zero_mul, ← mul_assoc, hm1, zero_mul, ← mul_assoc, hm2, zero_mul, add_zero]
      · rw [mul_div_cancel₀ _ h0]; ring
    simp_rw [hterm, sum_add_distrib, ← mul_sum, hy₁, hy₂]
  refine iInf_le_of_le μ (iInf_le_of_le yx (iInf_le_of_le hμ (iInf_le_of_le hs (iInf_le_of_le hy ?_))))
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine sum_le_sum fun x _ => ?_
  by_cases h0 : μ x = 0
  · rw [h0, ENNReal.ofReal_zero, zero_mul]; exact zero_le
  · have hμpos : 0 < μ x := lt_of_le_of_ne (hμ x) (Ne.symm h0)
    set p₁ : ℝ := α * μ₁ x / μ x
    set p₂ : ℝ := β * μ₂ x / μ x
    have hp₁ : 0 ≤ p₁ := div_nonneg (mul_nonneg hα (hμ₁ x)) hμpos.le
    have hp₂ : 0 ≤ p₂ := div_nonneg (mul_nonneg hβ (hμ₂ x)) hμpos.le
    have hp12 : p₁ + p₂ = 1 := by
      dsimp only [p₁, p₂, μ]
      rw [← add_div, div_self h0]
    have hyx_eq : yx x = p₁ * yx₁ x + p₂ * yx₂ x := by
      dsimp only [yx, p₁, p₂]
      simp [h0]
      ring
    rw [hyx_eq]
    calc
      ENNReal.ofReal (μ x) * M.psiAct M.phiCont b x (p₁ * yx₁ x + p₂ * yx₂ x)
          ≤ ENNReal.ofReal (μ x) *
              (ENNReal.ofReal p₁ * M.psiAct M.phiCont b x (yx₁ x) +
                ENNReal.ofReal p₂ * M.psiAct M.phiCont b x (yx₂ x)) := by
            gcongr
            exact M.psiAct_phiCont_convex b x hp₁ hp₂ hp12
      _ = ENNReal.ofReal (μ x * p₁) * M.psiAct M.phiCont b x (yx₁ x) +
            ENNReal.ofReal (μ x * p₂) * M.psiAct M.phiCont b x (yx₂ x) := by
            rw [mul_add, ← mul_assoc, ← mul_assoc,
              ← ENNReal.ofReal_mul hμpos.le, ← ENNReal.ofReal_mul hμpos.le]
      _ = ENNReal.ofReal α * (ENNReal.ofReal (μ₁ x) * M.psiAct M.phiCont b x (yx₁ x)) +
            ENNReal.ofReal β * (ENNReal.ofReal (μ₂ x) * M.psiAct M.phiCont b x (yx₂ x)) := by
            have h1 : μ x * p₁ = α * μ₁ x := mul_div_cancel₀ _ h0
            have h2 : μ x * p₂ = β * μ₂ x := mul_div_cancel₀ _ h0
            rw [h1, h2, ENNReal.ofReal_mul hα, ENNReal.ofReal_mul hβ, mul_assoc, mul_assoc]

/-- Elementary 1-D convex subgradient lemma: if `f : ℝ → ℝ≥0∞` is monotone, convex, vanishes on
    `(-∞, 0]`, and `f y₁ < ⊤` for some `y₁ > y₀`, then `f` has a nonnegative supporting slope `t₀ ≥ 0`
    at `y₀` such that `t₀ * z - f z ≤ t₀ * y₀ - f y₀` for ALL `z : ℝ` with `f z < ⊤`. -/
private lemma exists_supporting_slope_1d {f : ℝ → ℝ≥0∞}
    (hmono : ∀ {a b}, a ≤ b → f a ≤ f b)
    (hconv : ∀ {a b α β : ℝ}, 0 ≤ α → 0 ≤ β → α + β = 1 →
      f (α * a + β * b) ≤ ENNReal.ofReal α * f a + ENNReal.ofReal β * f b)
    {y₀ y₁ : ℝ} (h01 : y₀ < y₁) (hfin1 : f y₁ ≠ ⊤) :
    ∃ t₀ : ℝ, 0 ≤ t₀ ∧ ∀ z : ℝ, f z ≠ ⊤ →
      t₀ * z - (f z).toReal ≤ t₀ * y₀ - (f y₀).toReal := by
  have hfin0 : f y₀ ≠ ⊤ := ne_top_of_le_ne_top hfin1 (hmono h01.le)
  have hslope_le : ∀ {a b c : ℝ}, a < b → b < c → f c ≠ ⊤ →
      ((f b).toReal - (f a).toReal) / (b - a) ≤ ((f c).toReal - (f b).toReal) / (c - b) := by
    intro a b c hab hbc hfc
    have hfa : f a ≠ ⊤ := ne_top_of_le_ne_top hfc (hmono (hab.trans hbc).le)
    have hfb : f b ≠ ⊤ := ne_top_of_le_ne_top hfc (hmono hbc.le)
    have hca : 0 < c - a := by linarith
    set α := (c - b) / (c - a)
    set β := (b - a) / (c - a)
    have hα : 0 ≤ α := div_nonneg (by linarith) hca.le
    have hβ : 0 ≤ β := div_nonneg (by linarith) hca.le
    have hαβ : α + β = 1 := by dsimp only [α, β]; field_simp; ring
    have hcomb : α * a + β * c = b := by dsimp only [α, β]; field_simp; ring
    have hcv := @hconv a c α β hα hβ hαβ
    rw [hcomb] at hcv
    have hne : ENNReal.ofReal α * f a + ENNReal.ofReal β * f c ≠ ⊤ :=
      ENNReal.add_ne_top.mpr ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfa,
        ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfc⟩
    have hreal := ENNReal.toReal_mono hne hcv
    rw [ENNReal.toReal_add (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfa)
        (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hfc),
      ENNReal.toReal_mul, ENNReal.toReal_mul,
      ENNReal.toReal_ofReal hα, ENNReal.toReal_ofReal hβ] at hreal
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    dsimp only [α, β] at hreal
    have hmul := mul_le_mul_of_nonneg_right hreal hca.le
    have hsimp : ((c - b) / (c - a) * (f a).toReal + (b - a) / (c - a) * (f c).toReal) * (c - a) =
        (c - b) * (f a).toReal + (b - a) * (f c).toReal := by field_simp
    rw [hsimp] at hmul
    nlinarith
  set S : Set ℝ := {q : ℝ | ∃ w : ℝ, y₀ < w ∧ f w ≠ ⊤ ∧ q = ((f w).toReal - (f y₀).toReal) / (w - y₀)}
  have hSne : S.Nonempty := ⟨((f y₁).toReal - (f y₀).toReal) / (y₁ - y₀), y₁, h01, hfin1, rfl⟩
  have hSbdd : BddBelow S := ⟨0, by
    rintro _ ⟨w, hw, hfw, rfl⟩
    exact div_nonneg (sub_nonneg.mpr (ENNReal.toReal_mono hfw (hmono hw.le))) (by linarith)⟩
  set t₀ : ℝ := sInf S
  have ht₀_nonneg : 0 ≤ t₀ := le_csInf hSne fun _ ⟨w, hw, hfw, hq⟩ =>
    hq ▸ div_nonneg (sub_nonneg.mpr (ENNReal.toReal_mono hfw (hmono hw.le))) (by linarith)
  refine ⟨t₀, ht₀_nonneg, fun z hfz => ?_⟩
  rcases lt_trichotomy z y₀ with hlt | rfl | hgt
  · have hqle : ((f y₀).toReal - (f z).toReal) / (y₀ - z) ≤ t₀ := by
      refine le_csInf hSne ?_
      rintro _ ⟨w, hw, hfw, rfl⟩
      exact hslope_le hlt hw hfw
    have hpos : 0 < y₀ - z := by linarith
    have := (div_le_iff₀ hpos).mp hqle
    nlinarith
  · linarith
  · have ht₀le : t₀ ≤ ((f z).toReal - (f y₀).toReal) / (z - y₀) :=
      csInf_le hSbdd ⟨z, hgt, hfz, rfl⟩
    have hpos : 0 < z - y₀ := by linarith
    have := (le_div_iff₀ hpos).mp ht₀le
    nlinarith

/-- If `phiCont b y₁ < ⊤` and `y₀ < y₁`, then some course attains rate gain `≥ y₀`,
    so `T_dual phiCont b y₀ < ⊤`. -/
lemma T_dual_ne_top_of_phiCont_lt {b : Belief Ω} {y₀ y₁ : ℝ}
    (h01 : y₀ < y₁) (hfin1 : M.phiCont b y₁ ≠ ⊤) :
    M.T_dual M.phiCont b y₀ ≠ ⊤ := by
  have hex : ∃ c : Course X O, y₀ ≤ M.rateGain c b := by
    by_contra hall
    push Not at hall
    have hG : ∀ t : ℝ, 0 ≤ t → M.G_cont t b ≤ t * y₀ := fun t ht =>
      csSup_le ⟨0, .stop, M.courseLine_stop t b⟩ fun _ ⟨c, hc⟩ => by
        rw [← hc]; unfold courseLine
        have h1 := mul_le_mul_of_nonneg_left (le_of_lt (hall c)) ht
        linarith [M.cost_nonneg c b]
    set t : ℝ := max 0 (((M.phiCont b y₁).toReal + 1) / (y₁ - y₀))
    have ht : 0 ≤ t := le_max_left _ _
    have hlt : (M.phiCont b y₁).toReal + 1 ≤ t * y₁ - M.G_cont t b := by
      have h1 := hG t ht
      have h2 : ((M.phiCont b y₁).toReal + 1) / (y₁ - y₀) ≤ t := le_max_right _ _
      have h3 : (M.phiCont b y₁).toReal + 1 ≤ t * (y₁ - y₀) := (div_le_iff₀ (by linarith)).mp h2
      linarith
    have hle := M.ofReal_le_phiCont ht b y₁
    have hreal := ENNReal.toReal_mono hfin1 hle
    rw [ENNReal.toReal_ofReal (by linarith [ENNReal.toReal_nonneg (a := M.phiCont b y₁)])] at hreal
    linarith
  obtain ⟨c, hc⟩ := hex
  exact ne_top_of_le_ne_top ENNReal.ofReal_ne_top
    ((M.T_dual_mono b hc).trans (M.T_dual_le_course_cost c b))

/-- **Exact Horizon-Free Dual Bellman Fixed Point (Interior):**
    For EVERY `y₀` in the interior of the finite domain (`∃ y₁ > y₀, phiCont b y₁ ≠ ⊤`),
    `T_dual phiCont b y₀ = phiCont b y₀` identically. -/
theorem T_dual_eq_phiCont_interior (b : Belief Ω) {y₀ y₁ : ℝ}
    (h01 : y₀ < y₁) (hfin1 : M.phiCont b y₁ ≠ ⊤) :
    M.T_dual M.phiCont b y₀ = M.phiCont b y₀ := by
  have hfin_mid : M.T_dual M.phiCont b ((y₀ + y₁) / 2) ≠ ⊤ :=
    M.T_dual_ne_top_of_phiCont_lt (by linarith : (y₀ + y₁) / 2 < y₁) hfin1
  apply le_antisymm _ (M.phiCont_le_T_dual b y₀)
  obtain ⟨t₀, ht₀, hsub⟩ := exists_supporting_slope_1d
    (fun h => M.T_dual_mono b h)
    (fun hα hβ hαβ => M.T_dual_convex b hα hβ hαβ)
    (by linarith : y₀ < (y₀ + y₁) / 2) hfin_mid
  have hfin0 : M.T_dual M.phiCont b y₀ ≠ ⊤ :=
    ne_top_of_le_ne_top hfin_mid (M.T_dual_mono b (by linarith))
  have hG : M.G_cont t₀ b ≤ t₀ * y₀ - (M.T_dual M.phiCont b y₀).toReal := by
    refine csSup_le ⟨0, .stop, M.courseLine_stop t₀ b⟩ ?_
    rintro _ ⟨c, rfl⟩
    have hfinc : M.T_dual M.phiCont b (M.rateGain c b) ≠ ⊤ :=
      ne_top_of_le_ne_top ENNReal.ofReal_ne_top (M.T_dual_le_course_cost c b)
    have hcost : (M.T_dual M.phiCont b (M.rateGain c b)).toReal ≤ M.cost c b := by
      have := ENNReal.toReal_mono ENNReal.ofReal_ne_top (M.T_dual_le_course_cost c b)
      rwa [ENNReal.toReal_ofReal (M.cost_nonneg c b)] at this
    have hs := hsub (M.rateGain c b) hfinc
    unfold courseLine
    linarith
  have hle : (M.T_dual M.phiCont b y₀).toReal ≤ t₀ * y₀ - M.G_cont t₀ b := by linarith
  calc
    M.T_dual M.phiCont b y₀ = ENNReal.ofReal (M.T_dual M.phiCont b y₀).toReal :=
      (ENNReal.ofReal_toReal hfin0).symm
    _ ≤ ENNReal.ofReal (t₀ * y₀ - M.G_cont t₀ b) := ENNReal.ofReal_le_ofReal hle
    _ ≤ M.phiCont b y₀ := M.ofReal_le_phiCont ht₀ b y₀

/-- Outside the finite domain, `T_dual phiCont b y = ⊤ = phiCont b y` automatically. -/
theorem T_dual_eq_phiCont_of_top (b : Belief Ω) {y : ℝ} (htop : M.phiCont b y = ⊤) :
    M.T_dual M.phiCont b y = M.phiCont b y := by
  rw [htop]
  exact top_unique (htop ▸ M.phiCont_le_T_dual b y)

/-- 1-D lower-semicontinuous closure (from the left, for monotone functions):
    `lsc f y := sup_{ε > 0} f (y - ε)`. -/
noncomputable def lscLeft (f : ℝ → ℝ≥0∞) (y : ℝ) : ℝ≥0∞ :=
  ⨆ ε : {ε : ℝ // 0 < ε}, f (y - ε.1)

/-- `phiCont b` is already left-continuous (`lscLeft (phiCont b) y = phiCont b y` for ALL `y : ℝ`). -/
lemma lscLeft_phiCont (b : Belief Ω) (y : ℝ) : lscLeft (M.phiCont b) y = M.phiCont b y := by
  apply le_antisymm
  · refine iSup_le fun ⟨ε, hε⟩ => M.phiCont_mono b (by linarith)
  · refine iSup_le fun ⟨t, ht⟩ => ?_
    by_cases h0 : t * y - M.G_cont t b ≤ 0
    · rw [ENNReal.ofReal_eq_zero.mpr h0]; exact zero_le
    · push Not at h0
      by_cases ht0 : t = 0
      · subst ht0; simp [M.G_cont_zero_on_unit le_rfl zero_le_one b] at h0
      · have htpos : 0 < t := lt_of_le_of_ne ht (Ne.symm ht0)
        refine ENNReal.le_of_forall_pos_le_add fun ε hε hfin => ?_
        -- Actually even simpler: directly compare via `ENNReal.ofReal_le_iff_le_toReal`!
        by_cases hltop : lscLeft (M.phiCont b) y = ⊤
        · rw [hltop]; exact le_top
        · have hle : ∀ δ : ℝ, 0 < δ → t * (y - δ) - M.G_cont t b ≤ (lscLeft (M.phiCont b) y).toReal := by
            intro δ hδ
            have h1 : ENNReal.ofReal (t * (y - δ) - M.G_cont t b) ≤ lscLeft (M.phiCont b) y :=
              (M.ofReal_le_phiCont ht b (y - δ)).trans
                (le_iSup (fun e : {e : ℝ // 0 < e} => M.phiCont b (y - e.1)) ⟨δ, hδ⟩)
            by_cases hp : 0 ≤ t * (y - δ) - M.G_cont t b
            · have := ENNReal.toReal_mono hltop h1
              rwa [ENNReal.toReal_ofReal hp] at this
            · linarith [ENNReal.toReal_nonneg (a := lscLeft (M.phiCont b) y)]
          have hlim : t * y - M.G_cont t b ≤ (lscLeft (M.phiCont b) y).toReal := by
            refine le_of_forall_pos_le_add fun η hη => ?_
            have h1 := hle (η / t) (div_pos hη htpos)
            have h2 : t * (y - η / t) = t * y - η := by field_simp
            linarith
          calc
            ENNReal.ofReal (t * y - M.G_cont t b)
                ≤ ENNReal.ofReal (lscLeft (M.phiCont b) y).toReal := ENNReal.ofReal_le_ofReal hlim
            _ = lscLeft (M.phiCont b) y := ENNReal.ofReal_toReal hltop
            _ ≤ lscLeft (M.phiCont b) y + (ε : ℝ≥0∞) := le_self_add

/-- **Exact Global Horizon-Free Dual Bellman Fixed Point (ALL `y : ℝ`, including boundary):**
    `lscLeft (T_dual phiCont b) y = phiCont b y` for EVERY `y : ℝ`. -/
theorem lsc_T_dual_eq_phiCont (b : Belief Ω) (y : ℝ) :
    lscLeft (M.T_dual M.phiCont b) y = M.phiCont b y := by
  apply le_antisymm
  · refine iSup_le fun ⟨ε, hε⟩ => ?_
    by_cases hp : M.phiCont b (y - ε / 2) = ⊤
    · calc
        M.T_dual M.phiCont b (y - ε) ≤ ⊤ := le_top
        _ = M.phiCont b (y - ε / 2) := hp.symm
        _ ≤ M.phiCont b y := M.phiCont_mono b (by linarith)
    · rw [M.T_dual_eq_phiCont_interior b (by linarith : y - ε < y - ε / 2) hp]
      exact M.phiCont_mono b (by linarith)
  · rw [← M.lscLeft_phiCont b y]
    exact iSup_mono fun ⟨ε, _⟩ => M.phiCont_le_T_dual b (y - ε)

/-- **Only contrasts matter for the dual (`OnlyContrasts.lean`):**
    adding any world-dependent act-invariant level `h ω` leaves `G_cont` and `phiCont` identically unchanged. -/
lemma levelled_rate (h : Ω → ℝ) : ∀ (c : Course X O) (b : Belief Ω),
    (M.levelled h).rate c b = M.rate c b + level h b
  | .stop, b => M.levelled_greedyPay h b
  | .go x next, b => by
      simp only [rate, levelled_obsProb, levelled_post, levelled_rate h, mul_add, sum_add_distrib]
      rw [M.level_martingale h b x]

lemma levelled_rateGain (h : Ω → ℝ) (c : Course X O) (b : Belief Ω) :
    (M.levelled h).rateGain c b = M.rateGain c b := by
  unfold rateGain
  rw [M.levelled_rate h c b, M.levelled_greedyPay h b]
  ring

lemma levelled_cost (h : Ω → ℝ) : ∀ (c : Course X O) (b : Belief Ω),
    (M.levelled h).cost c b = M.cost c b
  | .stop, _ => rfl
  | .go x next, b => by
      simp only [cost, levelled_obsProb, levelled_post, levelled_cost h, M.levelled_rate h,
        levelled_meanPay]
      have hm := M.level_martingale h b x
      have hsum : ∑ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + (M.rate (next o) (M.post b x o) + level h (M.post b x o))) =
          (∑ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + M.rate (next o) (M.post b x o))) + level h b := by
        have hterm : ∀ o, M.obsProb b x o * (M.cost (next o) (M.post b x o) + (M.rate (next o) (M.post b x o) + level h (M.post b x o))) =
            M.obsProb b x o * (M.cost (next o) (M.post b x o) + M.rate (next o) (M.post b x o)) +
            M.obsProb b x o * level h (M.post b x o) := fun o => by ring
        simp_rw [hterm, sum_add_distrib, hm]
      rw [hsum]
      ring

theorem levelled_G_cont (h : Ω → ℝ) (t : ℝ) (b : Belief Ω) :
    (M.levelled h).G_cont t b = M.G_cont t b := by
  unfold G_cont courseLine
  simp_rw [M.levelled_rateGain h, M.levelled_cost h]

theorem levelled_phiCont (h : Ω → ℝ) (b : Belief Ω) (y : ℝ) :
    (M.levelled h).phiCont b y = M.phiCont b y := by
  unfold phiCont
  simp_rw [M.levelled_G_cont h]

/-! ### Short-Stretch Restriction in the Dual (`Φ_k ≥ Φ`, `ShortStretch.lean`) -/

/-- Continuous-horizon learning value restricted to courses ending within `k` episodes. -/
noncomputable def G_cont_within (k : ℕ) (t : ℝ) (b : Belief Ω) : ℝ :=
  sSup (Set.range fun c : {c : Course X O // c.Within k} => M.courseLine t b c.1)

lemma courseLine_within_bddAbove (k : ℕ) {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) :
    BddAbove (Set.range fun c : {c : Course X O // c.Within k} => M.courseLine t b c.1) :=
  ⟨t * M.evpi b, by rintro _ ⟨⟨c, _⟩, rfl⟩; exact M.courseLine_le_evpi ht b c⟩

lemma G_cont_within_le_G_cont (k : ℕ) {t : ℝ} (ht : 0 ≤ t) (b : Belief Ω) :
    M.G_cont_within k t b ≤ M.G_cont t b := by
  refine csSup_le ⟨0, ⟨.stop, trivial⟩, M.courseLine_stop t b⟩ ?_
  rintro _ ⟨⟨c, _⟩, rfl⟩
  exact M.courseLine_le_G_cont ht b c

/-- Dual cost-of-gain curve when learning is restricted to stretches of length at most `k`. -/
noncomputable def phiCont_within (k : ℕ) (b : Belief Ω) (y : ℝ) : ℝ≥0∞ :=
  ⨆ t : {t : ℝ // 0 ≤ t}, ENNReal.ofReal (t.1 * y - M.G_cont_within k t.1 b)

/-- Restricting to `k`-episode stretches raises the dual cost curve: `Φ ≤ Φ_k`. -/
theorem phiCont_le_phiCont_within (k : ℕ) (b : Belief Ω) (y : ℝ) :
    M.phiCont b y ≤ M.phiCont_within k b y := by
  refine iSup_le fun ⟨t, ht⟩ => ?_
  refine le_trans ?_ (le_iSup (fun s : {s : ℝ // 0 ≤ s} =>
    ENNReal.ofReal (s.1 * y - M.G_cont_within k s.1 b)) ⟨t, ht⟩)
  exact ENNReal.ofReal_le_ofReal (by linarith [M.G_cont_within_le_G_cont k ht b])

/-- **Dual Short-Stretch Loss Bound (Horizon-Free Cost Gap):**
    At ANY horizon `L : ℕ`, if `y*` is the optimal target rate gain for `L` (`G L b = L * y* - Φ(y*)`)
    and `Φ_k(y*) < ⊤` (some `k`-stretch or mixture achieves rate gain `y*`), then the total loss of
    limiting learning to `k` episodes is bounded by the horizon-free dual cost gap
    `Φ_k(b, y*) - Φ(b, y*)` — independent of `L`! -/
theorem short_stretch_loss_le_phi_gap (k L : ℕ) (b : Belief Ω) {y : ℝ}
    (hopt : (L : ℝ) * y - (M.phiCont b y).toReal = M.G L b)
    (hfin_k : M.phiCont_within k b y ≠ ⊤) :
    M.G L b - M.G_cont_within k (L : ℝ) b ≤
      (M.phiCont_within k b y).toReal - (M.phiCont b y).toReal := by
  have hle : ENNReal.ofReal ((L : ℝ) * y - M.G_cont_within k (L : ℝ) b) ≤ M.phiCont_within k b y :=
    le_iSup (fun s : {s : ℝ // 0 ≤ s} => ENNReal.ofReal (s.1 * y - M.G_cont_within k s.1 b))
      ⟨(L : ℝ), Nat.cast_nonneg L⟩
  have hreal : (L : ℝ) * y - M.G_cont_within k (L : ℝ) b ≤ (M.phiCont_within k b y).toReal := by
    by_cases hpos : 0 ≤ (L : ℝ) * y - M.G_cont_within k (L : ℝ) b
    · have := ENNReal.toReal_mono hfin_k hle
      rwa [ENNReal.toReal_ofReal hpos] at this
    · linarith [ENNReal.toReal_nonneg (a := M.phiCont_within k b y)]
  linarith

end EpisodicBayesModel

/-! ## Section 6: Concrete Witnesses (`barrierModel` & `halfCrossingModel`) -/

section ConcreteWitnesses

open EpisodicBayesModel

/-- In `barrierModel`, `phiCont fairPrior y = 3 * y` for `y ∈ [0, 1/2]` (slope `3` = exact
    activation horizon) and `⊤` for `y > 1/2`. -/
theorem barrier_phiCont_on_interval {y : ℝ} (hy0 : 0 ≤ y) (hy1 : y ≤ 1 / 2) :
    barrierModel.phiCont fairPrior y = ENNReal.ofReal (3 * y) := by
  have hG3 : barrierModel.G_cont 3 fairPrior = 0 := by
    rw [show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, barrierModel.G_cont_nat 3 fairPrior]
    exact activation_horizon_barrier.1 3 (by omega)
  apply le_antisymm
  · have hstop : barrierModel.phiCont fairPrior 0 ≤ 0 := by
      rw [barrierModel.phiCont_zero_of_nonpos fairPrior le_rfl]
    have htry : barrierModel.phiCont fairPrior (1 / 2) ≤ ENNReal.ofReal (3 / 2) := by
      have hrg : barrierModel.rateGain tryOnce fairPrior = 1 / 2 := by
        unfold rateGain
        rw [tryOnce_line.1]
        have hgp : barrierModel.greedyPay fairPrior = 0 := by
          apply le_antisymm
          · refine sup'_le univ_nonempty _ fun x _ => ?_
            cases x <;> norm_num [meanPay, barrierModel, fairPrior]
          · calc (0 : ℝ) = barrierModel.meanPay fairPrior false := by simp [meanPay, barrierModel, fairPrior]
              _ ≤ barrierModel.greedyPay fairPrior := barrierModel.meanPay_le_greedyPay _ false
        linarith
      have hle := barrierModel.phiCont_le_course_cost tryOnce fairPrior (le_of_eq hrg.symm)
      rwa [tryOnce_line.2] at hle
    have hconv := barrierModel.phiCont_convex fairPrior (y₁ := 0) (y₂ := 1 / 2)
      (α := 1 - 2 * y) (β := 2 * y) (by linarith) (by linarith) (by ring)
    have hy_eq : (1 - 2 * y) * 0 + 2 * y * (1 / 2) = y := by ring
    rw [hy_eq] at hconv
    calc
      barrierModel.phiCont fairPrior y
          ≤ ENNReal.ofReal (1 - 2 * y) * barrierModel.phiCont fairPrior 0 +
              ENNReal.ofReal (2 * y) * barrierModel.phiCont fairPrior (1 / 2) := hconv
      _ ≤ ENNReal.ofReal (1 - 2 * y) * 0 + ENNReal.ofReal (2 * y) * ENNReal.ofReal (3 / 2) := by
            gcongr
      _ = ENNReal.ofReal (3 * y) := by
            rw [mul_zero, zero_add, ← ENNReal.ofReal_mul (by linarith)]
            congr 1; ring
  · have hle := barrierModel.ofReal_le_phiCont (by norm_num : (0 : ℝ) ≤ 3) fairPrior y
    rwa [hG3, sub_zero] at hle

theorem barrier_phiCont_top_of_gt {y : ℝ} (hy : 1 / 2 < y) :
    barrierModel.phiCont fairPrior y = ⊤ := by
  have hG_le : ∀ t : ℝ, 0 ≤ t → barrierModel.G_cont t fairPrior ≤ t / 2 := by
    intro t ht
    have hle := barrierModel.G_cont_le_evpi ht fairPrior
    have hevpi : barrierModel.evpi fairPrior = 1 / 2 := by
      unfold evpi bestWorldPay
      have hgp : barrierModel.greedyPay fairPrior = 0 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_
          cases x <;> norm_num [meanPay, barrierModel, fairPrior]
        · calc (0 : ℝ) = barrierModel.meanPay fairPrior false := by simp [meanPay, barrierModel, fairPrior]
            _ ≤ barrierModel.greedyPay fairPrior := barrierModel.meanPay_le_greedyPay _ false
      have hbwp : ∑ ω : Bool, fairPrior.p ω * (univ.sup' univ_nonempty fun x => barrierModel.pay ω x) = 1 / 2 := by
        rw [Fintype.sum_bool]
        have h1 : (univ.sup' univ_nonempty fun x : Bool => barrierModel.pay true x) = 1 := by
          apply le_antisymm
          · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [barrierModel]
          · exact le_sup' (f := fun x : Bool => barrierModel.pay true x) (mem_univ true)
        have h2 : (univ.sup' univ_nonempty fun x : Bool => barrierModel.pay false x) = 0 := by
          apply le_antisymm
          · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [barrierModel]
          · exact le_sup' (f := fun x : Bool => barrierModel.pay false x) (mem_univ false)
        rw [h1, h2]; norm_num [fairPrior]
      rw [hbwp, hgp]; norm_num
    rw [hevpi] at hle
    linarith
  by_contra hne
  set t : ℝ := max 0 (((barrierModel.phiCont fairPrior y).toReal + 1) / (y - 1 / 2))
  have ht : 0 ≤ t := le_max_left _ _
  have hlt : (barrierModel.phiCont fairPrior y).toReal + 1 ≤ t * y - barrierModel.G_cont t fairPrior := by
    have h1 := hG_le t ht
    have h2 : ((barrierModel.phiCont fairPrior y).toReal + 1) / (y - 1 / 2) ≤ t := le_max_right _ _
    have h3 : (barrierModel.phiCont fairPrior y).toReal + 1 ≤ t * (y - 1 / 2) := (div_le_iff₀ (by linarith)).mp h2
    linarith
  have hle := barrierModel.ofReal_le_phiCont ht fairPrior y
  have hreal := ENNReal.toReal_mono hne hle
  rw [ENNReal.toReal_ofReal (by linarith [ENNReal.toReal_nonneg (a := barrierModel.phiCont fairPrior y)])] at hreal
  linarith

/-- Referee's fractional-crossing model (`pay true false = -5/2`):
    safe and risky courses cross at non-integer horizon `t* = 2.5`. -/
noncomputable def halfCrossingModel : EpisodicBayesModel Bool Bool Bool where
  pay ω x :=
    match x, ω with
    | false, _ => 0
    | true, true => 1
    | true, false => -(5 / 2 : ℝ)
  lik ω x o :=
    match x with
    | false => if o = false then 1 else 0
    | true => if o = ω then 1 else 0
  lik_nonneg ω x o := by cases x <;> split_ifs <;> norm_num
  lik_sum ω x := by cases x <;> cases ω <;> simp

private lemma hc_meanPay_false : halfCrossingModel.meanPay fairPrior false = 0 := by
  simp [meanPay, halfCrossingModel, fairPrior]

private lemma hc_meanPay_true : halfCrossingModel.meanPay fairPrior true = -(3 / 4 : ℝ) := by
  simp [meanPay, halfCrossingModel, fairPrior]; norm_num

private lemma hc_greedyPay_fair : halfCrossingModel.greedyPay fairPrior = 0 := by
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x
    · rw [hc_meanPay_false]
    · rw [hc_meanPay_true]; norm_num
  · calc (0 : ℝ) = halfCrossingModel.meanPay fairPrior false := hc_meanPay_false.symm
      _ ≤ halfCrossingModel.greedyPay fairPrior := halfCrossingModel.meanPay_le_greedyPay _ false

private lemma hc_obsProb_false (o : Bool) :
    halfCrossingModel.obsProb fairPrior false o = if o = false then 1 else 0 := by
  cases o <;> simp [obsProb, halfCrossingModel, fairPrior]

private lemma hc_obsProb_true (o : Bool) :
    halfCrossingModel.obsProb fairPrior true o = 1 / 2 := by
  cases o <;> simp [obsProb, halfCrossingModel, fairPrior]

private lemma hc_post_false : halfCrossingModel.post fairPrior false false = fairPrior := by
  have h1 : halfCrossingModel.obsProb fairPrior false false = 1 := by simp [hc_obsProb_false]
  ext ω; simp only [post, h1, one_ne_zero, ↓reduceDIte]; simp [halfCrossingModel]

private lemma hc_post_true (o : Bool) : halfCrossingModel.post fairPrior true o = pointBelief o := by
  have h1 : halfCrossingModel.obsProb fairPrior true o = 1 / 2 := hc_obsProb_true o
  have hne : halfCrossingModel.obsProb fairPrior true o ≠ 0 := by rw [h1]; norm_num
  ext ω; simp only [post, hne, ↓reduceDIte]; rw [h1]
  cases o <;> cases ω <;> simp [halfCrossingModel, fairPrior, pointBelief]

private lemma hc_W_point_true : ∀ L : ℕ, halfCrossingModel.W L (pointBelief true) = (L : ℝ)
  | 0 => rfl
  | L + 1 => by
      have hpost : ∀ x o,
          halfCrossingModel.obsProb (pointBelief true) x o *
            halfCrossingModel.W L (halfCrossingModel.post (pointBelief true) x o) =
          halfCrossingModel.obsProb (pointBelief true) x o * (L : ℝ) := by
        intro x o
        by_cases h0 : halfCrossingModel.obsProb (pointBelief true) x o = 0
        · simp [h0]
        · have hp : halfCrossingModel.post (pointBelief true) x o = pointBelief true := by
            ext ω; simp only [post, h0, ↓reduceDIte]
            cases ω
            · simp [pointBelief]
            · have hden : halfCrossingModel.obsProb (pointBelief true) x o = halfCrossingModel.lik true x o := by
                simp [obsProb, pointBelief]
              rw [hden] at h0 ⊢; simp [pointBelief, div_self h0]
          rw [hp, hc_W_point_true L]
      simp only [W]
      simp_rw [hpost, ← sum_mul, halfCrossingModel.obsProb_sum_one, one_mul]
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        cases x
        · simp [meanPay, halfCrossingModel, pointBelief]
        · simp [meanPay, halfCrossingModel, pointBelief]; linarith
      · have htrue : halfCrossingModel.meanPay (pointBelief true) true + (L : ℝ) = ((L + 1 : ℕ) : ℝ) := by
          simp [meanPay, halfCrossingModel, pointBelief]; ring
        rw [← htrue]
        exact le_sup' (f := fun y => halfCrossingModel.meanPay (pointBelief true) y + (L : ℝ)) (mem_univ true)

private lemma hc_W_point_false : ∀ L : ℕ, halfCrossingModel.W L (pointBelief false) = 0
  | 0 => rfl
  | L + 1 => by
      have hpost : ∀ x o,
          halfCrossingModel.obsProb (pointBelief false) x o *
            halfCrossingModel.W L (halfCrossingModel.post (pointBelief false) x o) = 0 := by
        intro x o
        by_cases h0 : halfCrossingModel.obsProb (pointBelief false) x o = 0
        · simp [h0]
        · have hp : halfCrossingModel.post (pointBelief false) x o = pointBelief false := by
            ext ω; simp only [post, h0, ↓reduceDIte]
            cases ω
            · have hden : halfCrossingModel.obsProb (pointBelief false) x o = halfCrossingModel.lik false x o := by
                simp [obsProb, pointBelief]
              rw [hden] at h0 ⊢; simp [pointBelief, div_self h0]
            · simp [pointBelief]
          rw [hp, hc_W_point_false L, mul_zero]
      simp only [W]
      simp_rw [hpost, sum_const_zero, add_zero]
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_
        cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
      · have hf : halfCrossingModel.meanPay (pointBelief false) false = 0 := by
          simp [meanPay, halfCrossingModel, pointBelief]
        rw [← hf]
        exact le_sup' (f := fun y => halfCrossingModel.meanPay (pointBelief false) y) (mem_univ false)

private lemma hc_W_rec (L : ℕ) :
    halfCrossingModel.W (L + 1) fairPrior =
      max (halfCrossingModel.W L fairPrior) (-(3 / 4 : ℝ) + (L : ℝ) / 2) := by
  have hf : halfCrossingModel.meanPay fairPrior false +
      ∑ o, halfCrossingModel.obsProb fairPrior false o *
        halfCrossingModel.W L (halfCrossingModel.post fairPrior false o) =
      halfCrossingModel.W L fairPrior := by
    rw [hc_meanPay_false, zero_add, Fintype.sum_bool]
    simp [hc_obsProb_false, hc_post_false]
  have ht : halfCrossingModel.meanPay fairPrior true +
      ∑ o, halfCrossingModel.obsProb fairPrior true o *
        halfCrossingModel.W L (halfCrossingModel.post fairPrior true o) =
      -(3 / 4 : ℝ) + (L : ℝ) / 2 := by
    rw [hc_meanPay_true, Fintype.sum_bool]
    simp [hc_obsProb_true, hc_post_true, hc_W_point_true, hc_W_point_false]
    ring
  simp only [W]
  apply le_antisymm
  · refine sup'_le univ_nonempty _ fun x _ => ?_
    cases x
    · rw [hf]; exact le_max_left _ _
    · rw [ht]; exact le_max_right _ _
  · refine max_le ?_ ?_
    · rw [← hf]
      exact le_sup' (f := fun y => halfCrossingModel.meanPay fairPrior y +
        ∑ o, halfCrossingModel.obsProb fairPrior y o * halfCrossingModel.W L (halfCrossingModel.post fairPrior y o))
        (mem_univ false)
    · rw [← ht]
      exact le_sup' (f := fun y => halfCrossingModel.meanPay fairPrior y +
        ∑ o, halfCrossingModel.obsProb fairPrior y o * halfCrossingModel.W L (halfCrossingModel.post fairPrior y o))
        (mem_univ true)

private lemma hc_G_cont_half : halfCrossingModel.G_cont (5 / 2 : ℝ) fairPrior = 0 := by
  -- Use `G_cont_bellman` twice: `G_cont (5/2) = max (G_cont (3/2)) (-3/4 + (3/2)*(1/2)) = 0`!
  have hG_pt_true : ∀ t : ℝ, 0 ≤ t → halfCrossingModel.G_cont t (pointBelief true) = 0 := by
    intro t ht
    apply le_antisymm _ (halfCrossingModel.G_cont_nonneg ht _)
    have hev : halfCrossingModel.evpi (pointBelief true) = 0 := by
      unfold evpi bestWorldPay
      have hgp : halfCrossingModel.greedyPay (pointBelief true) = 1 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
        · calc (1 : ℝ) = halfCrossingModel.meanPay (pointBelief true) true := by simp [meanPay, halfCrossingModel, pointBelief]
            _ ≤ halfCrossingModel.greedyPay (pointBelief true) := halfCrossingModel.meanPay_le_greedyPay _ true
      have hb : ∑ ω : Bool, (pointBelief true).p ω * (univ.sup' univ_nonempty fun x => halfCrossingModel.pay ω x) = 1 := by
        rw [Fintype.sum_bool]
        have h1 : (univ.sup' univ_nonempty fun x : Bool => halfCrossingModel.pay true x) = 1 := by
          apply le_antisymm
          · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [halfCrossingModel]
          · exact le_sup' (f := fun x : Bool => halfCrossingModel.pay true x) (mem_univ true)
        rw [h1]; simp [pointBelief]
      rw [hb, hgp]; ring
    have hle := halfCrossingModel.G_cont_le_evpi ht (pointBelief true)
    rw [hev, mul_zero] at hle
    exact hle
  have hG_pt_false : ∀ t : ℝ, 0 ≤ t → halfCrossingModel.G_cont t (pointBelief false) = 0 := by
    intro t ht
    apply le_antisymm _ (halfCrossingModel.G_cont_nonneg ht _)
    have hev : halfCrossingModel.evpi (pointBelief false) = 0 := by
      unfold evpi bestWorldPay
      have hgp : halfCrossingModel.greedyPay (pointBelief false) = 0 := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
        · calc (0 : ℝ) = halfCrossingModel.meanPay (pointBelief false) false := by simp [meanPay, halfCrossingModel, pointBelief]
            _ ≤ halfCrossingModel.greedyPay (pointBelief false) := halfCrossingModel.meanPay_le_greedyPay _ false
      have hb : ∑ ω : Bool, (pointBelief false).p ω * (univ.sup' univ_nonempty fun x => halfCrossingModel.pay ω x) = 0 := by
        rw [Fintype.sum_bool]
        have h2 : (univ.sup' univ_nonempty fun x : Bool => halfCrossingModel.pay false x) = 0 := by
          apply le_antisymm
          · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [halfCrossingModel]
          · exact le_sup' (f := fun x : Bool => halfCrossingModel.pay false x) (mem_univ false)
        rw [h2]; simp [pointBelief]
      rw [hb, hgp]; ring
    have hle := halfCrossingModel.G_cont_le_evpi ht (pointBelief false)
    rw [hev, mul_zero] at hle
    exact hle
  have hy_false : halfCrossingModel.expLearnYield fairPrior false = 0 := by
    rw [halfCrossingModel.expLearnYield_eq, Fintype.sum_bool]
    simp [hc_obsProb_false, hc_post_false]
  have hy_true : halfCrossingModel.expLearnYield fairPrior true = 1 / 2 := by
    rw [halfCrossingModel.expLearnYield_eq, Fintype.sum_bool]
    have hgt : halfCrossingModel.greedyPay (pointBelief true) = 1 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
      · calc (1 : ℝ) = halfCrossingModel.meanPay (pointBelief true) true := by simp [meanPay, halfCrossingModel, pointBelief]
          _ ≤ halfCrossingModel.greedyPay (pointBelief true) := halfCrossingModel.meanPay_le_greedyPay _ true
    have hgf : halfCrossingModel.greedyPay (pointBelief false) = 0 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
      · calc (0 : ℝ) = halfCrossingModel.meanPay (pointBelief false) false := by simp [meanPay, halfCrossingModel, pointBelief]
          _ ≤ halfCrossingModel.greedyPay (pointBelief false) := halfCrossingModel.meanPay_le_greedyPay _ false
    simp [hc_obsProb_true, hc_post_true, hc_greedyPay_fair, hgt, hgf]
  have hrec : ∀ t : ℝ, 0 ≤ t →
      halfCrossingModel.G_cont (t + 1) fairPrior =
        max (halfCrossingModel.G_cont t fairPrior) (-(3 / 4 : ℝ) + t / 2) := by
    intro t ht
    rw [halfCrossingModel.G_cont_bellman ht fairPrior]
    have hf : halfCrossingModel.adv fairPrior false + t * halfCrossingModel.expLearnYield fairPrior false +
        ∑ o, halfCrossingModel.obsProb fairPrior false o *
          halfCrossingModel.G_cont t (halfCrossingModel.post fairPrior false o) =
        halfCrossingModel.G_cont t fairPrior := by
      rw [adv, hc_meanPay_false, hc_greedyPay_fair, hy_false, Fintype.sum_bool]
      simp [hc_obsProb_false, hc_post_false]
    have htr : halfCrossingModel.adv fairPrior true + t * halfCrossingModel.expLearnYield fairPrior true +
        ∑ o, halfCrossingModel.obsProb fairPrior true o *
          halfCrossingModel.G_cont t (halfCrossingModel.post fairPrior true o) =
        -(3 / 4 : ℝ) + t / 2 := by
      rw [adv, hc_meanPay_true, hc_greedyPay_fair, hy_true, Fintype.sum_bool]
      simp [hc_obsProb_true, hc_post_true, hG_pt_true t ht, hG_pt_false t ht]
      ring
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => ?_
      cases x
      · rw [hf]; exact le_max_left _ _
      · rw [htr]; exact le_max_right _ _
    · refine max_le ?_ ?_
      · rw [← hf]
        exact le_sup' (f := fun x => halfCrossingModel.adv fairPrior x + t * halfCrossingModel.expLearnYield fairPrior x +
          ∑ o, halfCrossingModel.obsProb fairPrior x o * halfCrossingModel.G_cont t (halfCrossingModel.post fairPrior x o))
          (mem_univ false)
      · rw [← htr]
        exact le_sup' (f := fun x => halfCrossingModel.adv fairPrior x + t * halfCrossingModel.expLearnYield fairPrior x +
          ∑ o, halfCrossingModel.obsProb fairPrior x o * halfCrossingModel.G_cont t (halfCrossingModel.post fairPrior x o))
          (mem_univ true)
  have h12 : halfCrossingModel.G_cont (1 / 2 : ℝ) fairPrior = 0 :=
    halfCrossingModel.G_cont_zero_on_unit (by norm_num) (by norm_num) fairPrior
  have h32 : halfCrossingModel.G_cont (3 / 2 : ℝ) fairPrior = 0 := by
    have h := hrec (1 / 2 : ℝ) (by norm_num)
    norm_num [h12] at h
    exact h
  have h52 := hrec (3 / 2 : ℝ) (by norm_num)
  norm_num [h32] at h52
  exact h52

/-- **Strict Fractional-Crossing Integrality Gap Witness (Exact Equalities):**
    In `halfCrossingModel`, `phiDisc fairPrior (1/4) = 1/2 < 5/8 = phiCont fairPrior (1/4)`. -/
theorem halfCrossing_strict_gap :
    halfCrossingModel.phiDisc fairPrior (1 / 4) = ENNReal.ofReal (1 / 2) ∧
    halfCrossingModel.phiCont fairPrior (1 / 4) = ENNReal.ofReal (5 / 8) ∧
    halfCrossingModel.phiDisc fairPrior (1 / 4) < halfCrossingModel.phiCont fairPrior (1 / 4) := by
  have hGeqW : ∀ L, halfCrossingModel.G L fairPrior = halfCrossingModel.W L fairPrior := by
    intro L; simp [G, hc_greedyPay_fair]
  have hW0 : halfCrossingModel.W 0 fairPrior = 0 := rfl
  have hW1 : halfCrossingModel.W 1 fairPrior = 0 := by rw [hc_W_rec 0, hW0]; norm_num
  have hW2 : halfCrossingModel.W 2 fairPrior = 0 := by rw [hc_W_rec 1, hW1]; norm_num
  have hWge3 : ∀ k : ℕ, halfCrossingModel.W (k + 3) fairPrior = (2 * ((k + 3 : ℕ) : ℝ) - 5) / 4 := by
    intro k
    induction k with
    | zero => rw [hc_W_rec 2, hW2]; norm_num
    | succ k ih =>
        rw [hc_W_rec (k + 3), ih]
        push_cast
        rw [max_eq_right] <;> linarith
  have hdisc : halfCrossingModel.phiDisc fairPrior (1 / 4) = ENNReal.ofReal (1 / 2) := by
    apply le_antisymm
    · refine iSup_le fun L => ?_
      rw [hGeqW]
      refine ENNReal.ofReal_le_ofReal ?_
      rcases L with _ | _ | _ | k
      · simp [hW0]
      · simp [hW1]; norm_num
      · simp [hW2]; norm_num
      · have := hWge3 k
        rw [show k + 3 = k + 1 + 1 + 1 from rfl] at this
        rw [this]
        push_cast
        linarith
    · have hle := halfCrossingModel.ofReal_le_phiDisc 2 fairPrior (1 / 4)
      rw [hGeqW, hW2] at hle
      norm_num at hle
      exact hle
  have hcont_ge : ENNReal.ofReal (5 / 8) ≤ halfCrossingModel.phiCont fairPrior (1 / 4) := by
    have hle := halfCrossingModel.ofReal_le_phiCont (by norm_num : (0 : ℝ) ≤ 5 / 2) fairPrior (1 / 4)
    rw [hc_G_cont_half] at hle
    norm_num at hle
    exact hle
  have hcont_le : halfCrossingModel.phiCont fairPrior (1 / 4) ≤ ENNReal.ofReal (5 / 8) := by
    have hgt : halfCrossingModel.greedyPay (pointBelief true) = 1 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
      · calc (1 : ℝ) = halfCrossingModel.meanPay (pointBelief true) true := by simp [meanPay, halfCrossingModel, pointBelief]
          _ ≤ halfCrossingModel.greedyPay (pointBelief true) := halfCrossingModel.meanPay_le_greedyPay _ true
    have hgf : halfCrossingModel.greedyPay (pointBelief false) = 0 := by
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => ?_; cases x <;> norm_num [meanPay, halfCrossingModel, pointBelief]
      · calc (0 : ℝ) = halfCrossingModel.meanPay (pointBelief false) false := by simp [meanPay, halfCrossingModel, pointBelief]
          _ ≤ halfCrossingModel.greedyPay (pointBelief false) := halfCrossingModel.meanPay_le_greedyPay _ false
    have hrate : halfCrossingModel.rate tryOnce fairPrior = 1 / 2 := by
      simp [tryOnce, rate, hc_obsProb_true, hc_post_true, hgt, hgf]
    have hcost : halfCrossingModel.cost tryOnce fairPrior = 5 / 4 := by
      simp only [tryOnce, cost, rate, hc_obsProb_true, hc_post_true, hgt, hgf, hc_meanPay_true, Fintype.sum_bool]
      norm_num
    have hrg : halfCrossingModel.rateGain tryOnce fairPrior = 1 / 2 := by
      unfold rateGain; rw [hrate, hc_greedyPay_fair]; norm_num
    have hstop : halfCrossingModel.phiCont fairPrior 0 ≤ 0 := by
      rw [halfCrossingModel.phiCont_zero_of_nonpos fairPrior le_rfl]
    have htry : halfCrossingModel.phiCont fairPrior (1 / 2) ≤ ENNReal.ofReal (5 / 4) := by
      have hle := halfCrossingModel.phiCont_le_course_cost tryOnce fairPrior (le_of_eq hrg.symm)
      rwa [hcost] at hle
    have hconv := halfCrossingModel.phiCont_convex fairPrior (y₁ := 0) (y₂ := 1 / 2)
      (α := 1 / 2) (β := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
    have hy_eq : (1 / 2 : ℝ) * 0 + (1 / 2) * (1 / 2) = 1 / 4 := by norm_num
    rw [hy_eq] at hconv
    calc
      halfCrossingModel.phiCont fairPrior (1 / 4)
          ≤ ENNReal.ofReal (1 / 2) * halfCrossingModel.phiCont fairPrior 0 +
              ENNReal.ofReal (1 / 2) * halfCrossingModel.phiCont fairPrior (1 / 2) := hconv
      _ ≤ ENNReal.ofReal (1 / 2) * 0 + ENNReal.ofReal (1 / 2) * ENNReal.ofReal (5 / 4) := by gcongr
      _ = ENNReal.ofReal (5 / 8) := by
            rw [mul_zero, zero_add, ← ENNReal.ofReal_mul (by norm_num)]
            congr 1; norm_num
  have hcont : halfCrossingModel.phiCont fairPrior (1 / 4) = ENNReal.ofReal (5 / 8) :=
    le_antisymm hcont_le hcont_ge
  refine ⟨hdisc, hcont, ?_⟩
  rw [hdisc, hcont]
  exact (ENNReal.ofReal_lt_ofReal_iff (by norm_num)).mpr (by norm_num)

end ConcreteWitnesses

end SelfBootstrapRegret
