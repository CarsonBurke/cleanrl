import AllLengths
import BootstrappedLearnerError

/-!
# Nonlinear Failure of All-Length Krylov Closure for `G_h`, `W_h`, and Policy Improvement

Directly tests whether `AllLengths.lean` (item 35: if `V_{n+1} ∈ span{V_0..V_n}` under a linear
fixed-rule recursion `V_{h+1} = r + P V_h`, then `S(n)` is `P`-closed and every longer `V_h` stays
in `S(n)`) extends to:
1. short-to-long learning (`G_h` and `W_h` over episodes with an untold body, where the next state
   holds the belief and `max` chooses the act), and
2. cross-policy generalization (from a held rule `π` to an improved rule `π'`).

## Main Results

1. **Exact Infinite Linear Dimension on `Belief Bool` (`barrier_W_eq_below`,
   `no_finite_krylov_closure_for_G_or_W`):**
   On `barrierModel` (2 worlds, 2 actions), for EVERY `h ≥ 1` and EVERY belief `b` with
   `b.p true ≤ 3/4`,
     `barrierModel.W h b = barrierModel.G h b = max 0 ((h + 3) * b.p true - 3)`.
   Evaluating at `p_n = 3 / (n + 3) ≤ 3/4` (`n ≥ 1`) gives `W j = G j = 0` for ALL `j ≤ n`, yet
   `W (n + 1) = G (n + 1) = 3 / (n + 3) > 0`. Hence:
   - for EVERY `n ≥ 1`, `barrierModel.G (n + 1) ∉ span{G_0..G_n}`,
   - for EVERY `n ≥ 0`, `barrierModel.W (n + 1) ∉ span{W_0..W_n}`.
   Each new length introduces a brand-new policy-switching kink `p_h = 3 / (h + 3)`, so
   `AllLengths.exists_length` fails completely on `Belief Bool` (no finite `n` ever closes `G_h`
   or `W_h`).

2. **Arbitrarily Long False Closure Breaks Under `max` (`premature_closure_breaks_under_max`):**
   Even on a **finite 3-point reachable belief space** `{fairPrior, point true, point false}` of
   `costBarrierModel K` (probe cost `-(2K + 3)`, activation horizon `2K + 3`), for EVERY `K : ℕ`:
   - `W_vec K (n + 1) ∈ span{W_vec K 0..n}` for EVERY `n` with `1 ≤ n ≤ 2K + 2` (exact Krylov
     stabilization holds for `2K + 2` consecutive lengths!),
   - `G_vec K (n + 1) ∈ span{G_vec K 0..n}` for EVERY `n ≤ 2K + 2` (`= {0}`),
   - the linear functional `l(v) = v 0` (`fairPrior` worth) vanishes for all `j ≤ 2K + 3`,
   - YET at `h = 2K + 4`, `l(W_vec K (2K + 4)) = l(G_vec K (2K + 4)) = 1/2 ≠ 0` and BOTH jump
     strictly outside `span{0..2K + 3}`! Thus `AllLengths.every_length` and
     `AllLengths.short_to_long` fail under `max` even in finite dimension 3.

3. **Fixed-Rule `AllLengths` Closure Does Not Cover an Improved Policy
   (`fixed_policy_closure_misses_improved`):**
   On `Fin 3 → ℚ`, a held rule `P_stay` achieves exact `AllLengths.closed` at `n = 1` with linear
   relation `l(v) = v 0 - v 1` vanishing at every length `h : ℕ`, yet an improved rule `P_better`
   breaks both `l` (`l(V_better 2) = 1 ≠ 0`) and `S_stay(1)` at length 2.

4. **What DOES Survive for an Untold Body (`fixed_belief_policy_allLengths`):**
   For a **fixed stationary** belief-dependent policy `π : Belief Ω → X` (no `max` over horizon),
   its belief-state value `V_stat π h` is literally `AllLengths.V (P_bel π) (r_bel π) h`, so
   `AllLengths.closed` and `AllLengths.short_to_long` apply verbatim to fixed-rule evaluation on
   beliefs (with `AllLengths.exists_length` additionally requiring a finite-dimensional span, e.g.,
   finitely many reachable beliefs) — and break the moment `max` enters the recursion (`W_h`, `G_h`).
-/

open scoped BigOperators
open Finset Submodule Classical

set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret
namespace NonlinearAllLengths

/-! ## Section 1: Infinite Linear Dimension of `G_h` and `W_h` on `Belief Bool` -/

/-- Construct a `Belief Bool` with probability `p ∈ [0, 1]` on `true`. -/
def beliefOfProb (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : Belief Bool where
  p b := if b then p else 1 - p
  nonneg b := by cases b <;> simp <;> linarith
  sum_one := by simp

/-- Parameterized barrier model with probe pay `+1` in world `true`, `-(2K + 3)` in world `false`,
    and safe pay `0`; `K = 0` is `barrierModel`. Activation horizon at `fairPrior` is `2K + 3`. -/
def costBarrierModel (K : ℕ) : EpisodicBayesModel Bool Bool Bool where
  pay ω x :=
    match x, ω with
    | false, _ => 0
    | true, true => 1
    | true, false => -((2 * (K : ℝ) + 3))
  lik ω x o :=
    match x with
    | false => if o = false then 1 else 0
    | true => if o = ω then 1 else 0
  lik_nonneg ω x o := by cases x <;> split_ifs <;> norm_num
  lik_sum ω x := by cases x <;> cases ω <;> simp

private lemma belief_p_false (b : Belief Bool) : b.p false = 1 - b.p true := by
  have h := b.sum_one; rw [Fintype.sum_bool] at h; linarith

lemma costBarrier_W_point_true (K : ℕ) :
    ∀ L : ℕ, (costBarrierModel K).W L (pointBelief true) = (L : ℝ)
  | 0 => by simp [EpisodicBayesModel.W_zero]
  | L + 1 => by
      apply le_antisymm
      · obtain ⟨x, hx⟩ := (costBarrierModel K).exists_optAct L (pointBelief true)
        rw [← hx]
        have hpost : ∀ o, (costBarrierModel K).obsProb (pointBelief true) x o ≠ 0 →
            (costBarrierModel K).post (pointBelief true) x o = pointBelief true := fun o ho => by
          ext ω; rw [EpisodicBayesModel.post]; simp only [ho, ↓reduceDIte]
          cases ω
          · simp [pointBelief]
          · have h1 : (costBarrierModel K).obsProb (pointBelief true) x o =
                (costBarrierModel K).lik true x o := by
              unfold EpisodicBayesModel.obsProb pointBelief; simp
            have hne : (costBarrierModel K).lik true x o ≠ 0 := h1 ▸ ho
            rw [h1]; simp [pointBelief, hne]
        have haft : ∑ o, (costBarrierModel K).obsProb (pointBelief true) x o *
            (costBarrierModel K).W L ((costBarrierModel K).post (pointBelief true) x o) = (L : ℝ) := by
          have hterm : ∀ o, (costBarrierModel K).obsProb (pointBelief true) x o *
              (costBarrierModel K).W L ((costBarrierModel K).post (pointBelief true) x o) =
              (costBarrierModel K).obsProb (pointBelief true) x o * (L : ℝ) := fun o => by
            by_cases ho : (costBarrierModel K).obsProb (pointBelief true) x o = 0
            · simp [ho]
            · rw [hpost o ho, costBarrier_W_point_true K L]
          simp_rw [hterm, ← sum_mul, (costBarrierModel K).obsProb_sum_one, one_mul]
        have hm : (costBarrierModel K).meanPay (pointBelief true) x ≤ 1 := by
          cases x <;> simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
        push_cast; linarith
      · have hge := (costBarrierModel K).W_succ_ge L (pointBelief true) true
        have hm : (costBarrierModel K).meanPay (pointBelief true) true = 1 := by
          simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
        have hobs : ∀ o, (costBarrierModel K).obsProb (pointBelief true) true o = if o = true then 1 else 0 :=
          fun o => by unfold EpisodicBayesModel.obsProb costBarrierModel pointBelief; cases o <;> simp
        have hp : (costBarrierModel K).post (pointBelief true) true true = pointBelief true := by
          ext ω
          have ho : (costBarrierModel K).obsProb (pointBelief true) true true = 1 := by simp [hobs]
          rw [EpisodicBayesModel.post]; simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
          cases ω <;> simp [costBarrierModel, pointBelief]
        have haft : ∑ o, (costBarrierModel K).obsProb (pointBelief true) true o *
            (costBarrierModel K).W L ((costBarrierModel K).post (pointBelief true) true o) = (L : ℝ) := by
          simp_rw [hobs]; simp [hp, costBarrier_W_point_true K L]
        push_cast; linarith

lemma costBarrier_W_point_false (K : ℕ) :
    ∀ L : ℕ, (costBarrierModel K).W L (pointBelief false) = 0
  | 0 => by simp [EpisodicBayesModel.W_zero]
  | L + 1 => by
      apply le_antisymm
      · obtain ⟨x, hx⟩ := (costBarrierModel K).exists_optAct L (pointBelief false)
        rw [← hx]
        have hpost : ∀ o, (costBarrierModel K).obsProb (pointBelief false) x o ≠ 0 →
            (costBarrierModel K).post (pointBelief false) x o = pointBelief false := fun o ho => by
          ext ω; rw [EpisodicBayesModel.post]; simp only [ho, ↓reduceDIte]
          cases ω
          · have h1 : (costBarrierModel K).obsProb (pointBelief false) x o =
                (costBarrierModel K).lik false x o := by
              unfold EpisodicBayesModel.obsProb pointBelief; simp
            have hne : (costBarrierModel K).lik false x o ≠ 0 := h1 ▸ ho
            rw [h1]; simp [pointBelief, hne]
          · simp [pointBelief]
        have haft : ∑ o, (costBarrierModel K).obsProb (pointBelief false) x o *
            (costBarrierModel K).W L ((costBarrierModel K).post (pointBelief false) x o) = 0 := by
          refine sum_eq_zero fun o _ => ?_
          by_cases ho : (costBarrierModel K).obsProb (pointBelief false) x o = 0
          · simp [ho]
          · rw [hpost o ho, costBarrier_W_point_false K L, mul_zero]
        have hm : (costBarrierModel K).meanPay (pointBelief false) x ≤ 0 := by
          cases x
          · simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
          · simp only [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief, Fintype.sum_bool,
              Bool.true_eq_false, ↓reduceIte, zero_mul, one_mul, zero_add]
            have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
            linarith
        linarith
      · have hge := (costBarrierModel K).W_succ_ge L (pointBelief false) false
        have hm : (costBarrierModel K).meanPay (pointBelief false) false = 0 := by
          simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
        have hobs : ∀ o, (costBarrierModel K).obsProb (pointBelief false) false o = if o = false then 1 else 0 :=
          fun o => by unfold EpisodicBayesModel.obsProb costBarrierModel pointBelief; cases o <;> simp
        have hp : (costBarrierModel K).post (pointBelief false) false false = pointBelief false := by
          ext ω
          have ho : (costBarrierModel K).obsProb (pointBelief false) false false = 1 := by simp [hobs]
          rw [EpisodicBayesModel.post]; simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
          cases ω <;> simp [costBarrierModel, pointBelief]
        have haft : ∑ o, (costBarrierModel K).obsProb (pointBelief false) false o *
            (costBarrierModel K).W L ((costBarrierModel K).post (pointBelief false) false o) = 0 := by
          simp_rw [hobs]; simp [hp, costBarrier_W_point_false K L]
        linarith

/-- Exact closed form of `(costBarrierModel K).W h b` and `.G h b` whenever `b` is below the
    myopic threshold `(2K + 4) * b.p true ≤ 2K + 3` and `1 ≤ h`. -/
theorem costBarrier_W_eq_below (K : ℕ) :
    ∀ (h : ℕ), 1 ≤ h → ∀ (b : Belief Bool),
      (2 * (K : ℝ) + 4) * b.p true ≤ 2 * (K : ℝ) + 3 →
      (costBarrierModel K).W h b =
        max 0 (((h : ℝ) + (2 * (K : ℝ) + 3)) * b.p true - (2 * (K : ℝ) + 3)) ∧
      (costBarrierModel K).G h b =
        max 0 (((h : ℝ) + (2 * (K : ℝ) + 3)) * b.p true - (2 * (K : ℝ) + 3)) := by
  intro h hh b hb
  let C : ℝ := 2 * (K : ℝ) + 3
  have hpf := belief_p_false b
  have hm_f : (costBarrierModel K).meanPay b false = 0 := by
    simp [EpisodicBayesModel.meanPay, costBarrierModel]
  have hm_t : (costBarrierModel K).meanPay b true = (C + 1) * b.p true - C := by
    unfold EpisodicBayesModel.meanPay costBarrierModel
    rw [Fintype.sum_bool]; simp [hpf, C]; ring
  have hgp : (costBarrierModel K).greedyPay b = 0 := by
    unfold EpisodicBayesModel.greedyPay
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => by
        cases x
        · linarith [hm_f]
        · have : (C + 1) * b.p true ≤ C := by dsimp only [C]; linarith
          linarith [hm_t]
    · have h0 := le_sup' (f := fun x => (costBarrierModel K).meanPay b x) (mem_univ false)
      linarith [hm_f]
  have hW : ∀ n : ℕ, 1 ≤ n →
      (costBarrierModel K).W n b = max 0 (((n : ℝ) + C) * b.p true - C) := by
    intro n hn
    induction n with
    | zero => omega
    | succ k ih =>
        cases k with
        | zero =>
            have h1 : (costBarrierModel K).W 1 b = (costBarrierModel K).greedyPay b := by
              apply le_antisymm
              · obtain ⟨x, hx⟩ := (costBarrierModel K).exists_optAct 0 b
                rw [← hx]
                simp only [EpisodicBayesModel.W_zero, mul_zero, sum_const_zero, add_zero]
                exact (costBarrierModel K).meanPay_le_greedyPay b x
              · obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty
                  (fun a => (costBarrierModel K).meanPay b a)
                unfold EpisodicBayesModel.greedyPay; rw [hx]
                have hge := (costBarrierModel K).W_succ_ge 0 b x
                simpa [EpisodicBayesModel.W_zero] using hge
            rw [h1, hgp]
            symm; exact max_eq_left (by dsimp only [C]; push_cast; linarith)
        | succ m =>
            have hobs_f : ∀ o, (costBarrierModel K).obsProb b false o = if o = false then 1 else 0 := fun o => by
              unfold EpisodicBayesModel.obsProb costBarrierModel
              have hs := b.sum_one; rw [Fintype.sum_bool] at hs
              cases o <;> simp [hs]
            have hpost_f : (costBarrierModel K).post b false false = b := by
              ext ω
              have ho : (costBarrierModel K).obsProb b false false = 1 := by simp [hobs_f]
              rw [EpisodicBayesModel.post]; simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
              simp [costBarrierModel]
            have hQ_f : (costBarrierModel K).meanPay b false +
                ∑ o, (costBarrierModel K).obsProb b false o *
                  (costBarrierModel K).W (m + 1) ((costBarrierModel K).post b false o) =
                (costBarrierModel K).W (m + 1) b := by
              simp_rw [hobs_f]; simp [hm_f, hpost_f]
            have hobs_t : ∀ o, (costBarrierModel K).obsProb b true o = b.p o := fun o => by
              unfold EpisodicBayesModel.obsProb costBarrierModel; cases o <;> simp
            have hQ_t : (costBarrierModel K).meanPay b true +
                ∑ o, (costBarrierModel K).obsProb b true o *
                  (costBarrierModel K).W (m + 1) ((costBarrierModel K).post b true o) =
                (((m + 2 : ℕ) : ℝ) + C) * b.p true - C := by
              have hterm : ∀ o, (costBarrierModel K).obsProb b true o *
                  (costBarrierModel K).W (m + 1) ((costBarrierModel K).post b true o) =
                  b.p o * (costBarrierModel K).W (m + 1) (pointBelief o) := fun o => by
                by_cases ho : b.p o = 0
                · rw [hobs_t o, ho, zero_mul, zero_mul]
                · have hne : (costBarrierModel K).obsProb b true o ≠ 0 := by rw [hobs_t o]; exact ho
                  have hp_eq : (costBarrierModel K).post b true o = pointBelief o := by
                    ext ω
                    rw [EpisodicBayesModel.post]; simp only [hne, ↓reduceDIte]
                    rw [hobs_t o]
                    cases o <;> cases ω <;> simp [costBarrierModel, pointBelief, ho]
                  rw [hobs_t o, hp_eq]
              simp_rw [hterm, Fintype.sum_bool, costBarrier_W_point_true, costBarrier_W_point_false, hm_t]
              push_cast; ring
            have hW_eq : (costBarrierModel K).W (m + 2) b =
                max ((costBarrierModel K).W (m + 1) b) ((((m + 2 : ℕ) : ℝ) + C) * b.p true - C) := by
              apply le_antisymm
              · obtain ⟨x, hx⟩ := (costBarrierModel K).exists_optAct (m + 1) b
                rw [← hx]
                cases x
                · rw [hQ_f]; exact le_max_left _ _
                · rw [hQ_t]; exact le_max_right _ _
              · refine max_le ?_ ?_
                · rw [← hQ_f]; exact (costBarrierModel K).W_succ_ge (m + 1) b false
                · rw [← hQ_t]; exact (costBarrierModel K).W_succ_ge (m + 1) b true
            rw [hW_eq, ih (by omega)]
            have hp_nn : 0 ≤ b.p true := b.nonneg true
            have hstep : (((m + 1 : ℕ) : ℝ) + C) * b.p true - C ≤
                (((m + 2 : ℕ) : ℝ) + C) * b.p true - C := by
              have hle : ((m + 1 : ℕ) : ℝ) + C ≤ ((m + 2 : ℕ) : ℝ) + C := by push_cast; linarith
              nlinarith
            rcases le_total 0 ((((m + 2 : ℕ) : ℝ) + C) * b.p true - C) with hle | hge
            · rw [max_eq_right hle, max_eq_right (max_le hle hstep)]
            · have h1_le : (((m + 1 : ℕ) : ℝ) + C) * b.p true - C ≤ 0 := by linarith
              rw [max_eq_left h1_le, max_eq_left hge]
  have h1 := hW h hh
  refine ⟨h1, ?_⟩
  unfold EpisodicBayesModel.G
  rw [h1, hgp, mul_zero, sub_zero]

lemma costBarrierModel_zero_eq_barrierModel : costBarrierModel 0 = barrierModel := by
  unfold costBarrierModel barrierModel
  congr 1
  funext ω x; cases x <;> cases ω <;> simp

/-- Exact closed form on `barrierModel` for `1 ≤ h` and `b.p true ≤ 3/4`. -/
theorem barrier_W_eq_below (h : ℕ) (hh : 1 ≤ h) (b : Belief Bool) (hb : b.p true ≤ 3 / 4) :
    barrierModel.W h b = max 0 (((h : ℝ) + 3) * b.p true - 3) ∧
    barrierModel.G h b = max 0 (((h : ℝ) + 3) * b.p true - 3) := by
  rw [← costBarrierModel_zero_eq_barrierModel]
  simpa using costBarrier_W_eq_below 0 h hh b (by push_cast; linarith)

/-- Helper: if a linear functional `l` vanishes on every element of a set `A`, it vanishes on
    `span ℝ A`. -/
private lemma eval_zero_of_mem_span {ι : Type*} {A : Set (ι → ℝ)} {f : ι → ℝ} (x : ι)
    (hA : ∀ g ∈ A, g x = 0) (hf : f ∈ Submodule.span ℝ A) : f x = 0 := by
  let l : (ι → ℝ) →ₗ[ℝ] ℝ := LinearMap.proj x
  have hsub : Submodule.span ℝ A ≤ LinearMap.ker l :=
    Submodule.span_le.mpr fun g hg => hA g hg
  exact hsub hf

/-- **Theorem 1 (No Finite Krylov Closure for `G_h` or `W_h` on `Belief Bool`):**
    On `barrierModel` (just 2 worlds, 2 actions):
    - for EVERY `n ≥ 1`, `barrierModel.G (n + 1) ∉ span{G_0, ..., G_n}`,
    - for EVERY `n ≥ 0`, `barrierModel.W (n + 1) ∉ span{W_0, ..., W_n}`.
    Each length `h` introduces a brand-new policy-switching kink `p_h = 3 / (h + 3)`, so
    `AllLengths.exists_length` fails completely on the belief simplex. -/
theorem no_finite_krylov_closure_for_G_or_W :
    (∀ n : ℕ, 1 ≤ n → barrierModel.G (n + 1) ∉ Submodule.span ℝ (barrierModel.G '' Set.Iic n)) ∧
    (∀ n : ℕ, barrierModel.W (n + 1) ∉ Submodule.span ℝ (barrierModel.W '' Set.Iic n)) := by
  have hpos_step : ∀ n : ℕ, 1 ≤ n →
      ∃ b : Belief Bool,
        (∀ j ≤ n, barrierModel.G j b = 0 ∧ barrierModel.W j b = 0) ∧
        0 < barrierModel.G (n + 1) b ∧ 0 < barrierModel.W (n + 1) b := by
    intro n hn
    have hn1 : (1 : ℝ) ≤ n := Nat.one_le_cast.mpr hn
    have hn3 : (0 : ℝ) < (n : ℝ) + 3 := by linarith
    let p_n : ℝ := 3 / ((n : ℝ) + 3)
    have hp0 : 0 ≤ p_n := by positivity
    have hp34 : p_n ≤ 3 / 4 := by
      dsimp only [p_n]
      rw [div_le_div_iff₀ hn3 (by norm_num : (0 : ℝ) < 4)]
      linarith
    let b_n : Belief Bool := beliefOfProb p_n hp0 (by linarith)
    have hbp : b_n.p true = p_n := by simp [b_n, beliefOfProb]
    refine ⟨b_n, ?_, ?_, ?_⟩
    · intro j hj
      cases j with
      | zero => simp [EpisodicBayesModel.G_zero, EpisodicBayesModel.W_zero]
      | succ k =>
          have hbw := barrier_W_eq_below (k + 1) (by omega) b_n (by rw [hbp]; exact hp34)
          have hle_n : ((k + 1 : ℕ) : ℝ) ≤ n := by exact_mod_cast hj
          have hle0 : (((k + 1 : ℕ) : ℝ) + 3) * p_n - 3 ≤ 0 := by
            dsimp only [p_n]
            have hmul : (((k + 1 : ℕ) : ℝ) + 3) * (3 / ((n : ℝ) + 3)) ≤
                ((n : ℝ) + 3) * (3 / ((n : ℝ) + 3)) :=
              mul_le_mul_of_nonneg_right (by linarith) (by positivity)
            have hcancel : ((n : ℝ) + 3) * (3 / ((n : ℝ) + 3)) = 3 := by field_simp [hn3.ne']
            linarith
          rw [hbw.2, hbw.1, hbp, max_eq_left hle0]
          exact ⟨rfl, rfl⟩
    · have hbw := barrier_W_eq_below (n + 1) (by omega) b_n (by rw [hbp]; exact hp34)
      rw [hbw.2, hbp]
      have hgt : (0 : ℝ) < (((n + 1 : ℕ) : ℝ) + 3) * p_n - 3 := by
        dsimp only [p_n]
        have heq : (((n + 1 : ℕ) : ℝ) + 3) * (3 / ((n : ℝ) + 3)) - 3 = 3 / ((n : ℝ) + 3) := by
          push_cast; field_simp [hn3.ne']; ring
        rw [heq]; positivity
      exact lt_max_of_lt_right hgt
    · have hbw := barrier_W_eq_below (n + 1) (by omega) b_n (by rw [hbp]; exact hp34)
      rw [hbw.1, hbp]
      have hgt : (0 : ℝ) < (((n + 1 : ℕ) : ℝ) + 3) * p_n - 3 := by
        dsimp only [p_n]
        have heq : (((n + 1 : ℕ) : ℝ) + 3) * (3 / ((n : ℝ) + 3)) - 3 = 3 / ((n : ℝ) + 3) := by
          push_cast; field_simp [hn3.ne']; ring
        rw [heq]; positivity
      exact lt_max_of_lt_right hgt
  refine ⟨fun n hn hmem => ?_, fun n hmem => ?_⟩
  · obtain ⟨b, hz, hGpos, _⟩ := hpos_step n hn
    have h0 : barrierModel.G (n + 1) b = 0 :=
      eval_zero_of_mem_span b (by rintro _ ⟨j, hj, rfl⟩; exact (hz j hj).1) hmem
    linarith
  · cases n with
    | zero =>
        have h0 : barrierModel.W 1 (pointBelief true) = 0 :=
          eval_zero_of_mem_span (pointBelief true) (by
            rintro _ ⟨j, hj, rfl⟩
            have hj0 : j = 0 := Nat.le_zero.mp hj
            subst hj0; simp [EpisodicBayesModel.W_zero]) hmem
        have h1 : barrierModel.W 1 (pointBelief true) = 1 := by
          rw [← costBarrierModel_zero_eq_barrierModel]
          simpa using costBarrier_W_point_true 0 1
        linarith
    | succ m =>
        obtain ⟨b, hz, _, hWpos⟩ := hpos_step (m + 1) (by omega)
        have h0 : barrierModel.W (m + 2) b = 0 :=
          eval_zero_of_mem_span b (by rintro _ ⟨j, hj, rfl⟩; exact (hz j hj).2) hmem
        linarith

/-! ## Section 2: Arbitrarily Long False Closure Breaks Under `max` on a Finite 3-Belief Space -/

/-- The 3 reachable beliefs of `costBarrierModel K` starting from `fairPrior`. -/
noncomputable def reachBelief : Fin 3 → Belief Bool
  | ⟨0, _⟩ => fairPrior
  | ⟨1, _⟩ => pointBelief true
  | ⟨2, _⟩ => pointBelief false

/-- Value vector `W_vec K h ∈ ℝ^3` on the 3 reachable beliefs of `costBarrierModel K`. -/
noncomputable def W_vec (K h : ℕ) : Fin 3 → ℝ :=
  fun i => (costBarrierModel K).W h (reachBelief i)

/-- Learning-value vector `G_vec K h ∈ ℝ^3` on the 3 reachable beliefs of `costBarrierModel K`. -/
noncomputable def G_vec (K h : ℕ) : Fin 3 → ℝ :=
  fun i => (costBarrierModel K).G h (reachBelief i)

lemma G_vec_point_zero (K h : ℕ) (ω₀ : Bool) :
    (costBarrierModel K).G h (pointBelief ω₀) = 0 := by
  unfold EpisodicBayesModel.G
  cases ω₀
  · have hgp : (costBarrierModel K).greedyPay (pointBelief false) = 0 := by
      unfold EpisodicBayesModel.greedyPay
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => by
          cases x
          · simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
          · simp only [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief, Fintype.sum_bool,
              Bool.true_eq_false, ↓reduceIte, zero_mul, one_mul, zero_add]
            have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
            linarith
      · have h0 := le_sup' (f := fun x => (costBarrierModel K).meanPay (pointBelief false) x) (mem_univ false)
        have hm : (costBarrierModel K).meanPay (pointBelief false) false = 0 := by
          simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
        linarith
    rw [costBarrier_W_point_false, hgp]; ring
  · have hgp : (costBarrierModel K).greedyPay (pointBelief true) = 1 := by
      unfold EpisodicBayesModel.greedyPay
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => by
          cases x <;> simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
      · have h1 := le_sup' (f := fun x => (costBarrierModel K).meanPay (pointBelief true) x) (mem_univ true)
        have hm : (costBarrierModel K).meanPay (pointBelief true) true = 1 := by
          simp [EpisodicBayesModel.meanPay, costBarrierModel, pointBelief]
        linarith
    rw [costBarrier_W_point_true, hgp]; ring

lemma costBarrier_fair_exact (K h : ℕ) (hh : 1 ≤ h) :
    (costBarrierModel K).W h fairPrior = max 0 (((h : ℝ) - (2 * (K : ℝ) + 3)) / 2) ∧
    (costBarrierModel K).G h fairPrior = max 0 (((h : ℝ) - (2 * (K : ℝ) + 3)) / 2) := by
  have hfair : fairPrior.p true = (1 / 2 : ℝ) := rfl
  have hthr : (2 * (K : ℝ) + 4) * fairPrior.p true ≤ 2 * (K : ℝ) + 3 := by
    rw [hfair]; have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K; linarith
  have hbw := costBarrier_W_eq_below K h hh fairPrior hthr
  have hrew : ((h : ℝ) + (2 * (K : ℝ) + 3)) * fairPrior.p true - (2 * (K : ℝ) + 3) =
      ((h : ℝ) - (2 * (K : ℝ) + 3)) / 2 := by rw [hfair]; ring
  rw [hrew] at hbw
  exact hbw

/-- **Theorem 2 (Arbitrarily Long False Closure Breaks Under `max` in Finite Dimension 3):**
    On the finite 3-point reachable belief space of `costBarrierModel K`, for EVERY `K : ℕ`:
    1. `W_vec K (n + 1) ∈ span{W_vec K 0..n}` for EVERY `1 ≤ n ≤ 2K + 2` (exact Krylov
       stabilization across `2K + 2` consecutive lengths!),
    2. `G_vec K (n + 1) ∈ span{G_vec K 0..n}` for EVERY `n ≤ 2K + 2` (`= {0}`),
    3. the linear functional `l(v) = v 0` (`fairPrior` worth) vanishes on BOTH `W_vec K j` and
       `G_vec K j` for all `j ≤ 2K + 3`,
    4. YET at `h = 2K + 4`, `W_vec K (2K + 4) 0 = G_vec K (2K + 4) 0 = 1/2 ≠ 0`, AND NEITHER
       `W_vec K (2K + 4)` NOR `G_vec K (2K + 4)` lies in `span{0..2K + 3}`!
    (On this finite 3-belief set, `W_vec K` and `G_vec K` do eventually become affine and close
    in dim ≤ 2 once `h > 2K + 3`; the failure here is arbitrarily long *premature* closure, in
    contrast to Theorem 1 on continuous `Belief Bool`, where `h*(p) → ∞` prevents closure at any
    finite `n`.) -/
theorem premature_closure_breaks_under_max (K : ℕ) :
    (∀ n : ℕ, 1 ≤ n → n ≤ 2 * K + 2 →
      W_vec K (n + 1) ∈ Submodule.span ℝ (W_vec K '' Set.Iic n)) ∧
    (∀ n : ℕ, n ≤ 2 * K + 2 →
      G_vec K (n + 1) ∈ Submodule.span ℝ (G_vec K '' Set.Iic n)) ∧
    (∀ j : ℕ, j ≤ 2 * K + 3 → W_vec K j 0 = 0 ∧ G_vec K j 0 = 0) ∧
    W_vec K (2 * K + 4) 0 = 1 / 2 ∧
    G_vec K (2 * K + 4) 0 = 1 / 2 ∧
    W_vec K (2 * K + 4) ∉ Submodule.span ℝ (W_vec K '' Set.Iic (2 * K + 3)) ∧
    G_vec K (2 * K + 4) ∉ Submodule.span ℝ (G_vec K '' Set.Iic (2 * K + 3)) := by
  have hzero_below : ∀ j : ℕ, j ≤ 2 * K + 3 → W_vec K j 0 = 0 ∧ G_vec K j 0 = 0 := by
    intro j hj
    cases j with
    | zero => simp [W_vec, G_vec, EpisodicBayesModel.W_zero, EpisodicBayesModel.G_zero]
    | succ m =>
        have hbf := costBarrier_fair_exact K (m + 1) (by omega)
        have hle : (((m + 1 : ℕ) : ℝ) - (2 * (K : ℝ) + 3)) / 2 ≤ 0 := by
          have hm : ((m + 1 : ℕ) : ℝ) ≤ 2 * (K : ℝ) + 3 := by exact_mod_cast hj
          linarith
        dsimp only [W_vec, G_vec, reachBelief]
        rw [hbf.1, hbf.2, max_eq_left hle]
        exact ⟨rfl, rfl⟩
  have hW_scale : ∀ j : ℕ, j ≤ 2 * K + 3 → W_vec K j = (j : ℝ) • W_vec K 1 := by
    intro j hj
    funext i
    fin_cases i
    · have h0 := (hzero_below j hj).1
      have h1 := (hzero_below 1 (by omega)).1
      simp only [Fin.zero_eta, Fin.isValue, Pi.smul_apply, smul_eq_mul]
      rw [h0, h1, mul_zero]
    · simp only [Fin.mk_one, Fin.isValue, W_vec, reachBelief, Pi.smul_apply, smul_eq_mul]
      rw [costBarrier_W_point_true K j, costBarrier_W_point_true K 1]; simp
    · simp only [Fin.reduceFinMk, W_vec, reachBelief, Pi.smul_apply, smul_eq_mul]
      rw [costBarrier_W_point_false K j, costBarrier_W_point_false K 1, mul_zero]
  have hG_zero_vec : ∀ j : ℕ, j ≤ 2 * K + 3 → G_vec K j = 0 := by
    intro j hj
    funext i
    fin_cases i
    · exact (hzero_below j hj).2
    · exact G_vec_point_zero K j true
    · exact G_vec_point_zero K j false
  have hjump : W_vec K (2 * K + 4) 0 = 1 / 2 ∧ G_vec K (2 * K + 4) 0 = 1 / 2 := by
    have hbf := costBarrier_fair_exact K (2 * K + 4) (by omega)
    have heq : (((2 * K + 4 : ℕ) : ℝ) - (2 * (K : ℝ) + 3)) / 2 = 1 / 2 := by push_cast; ring
    dsimp only [W_vec, G_vec, reachBelief]
    rw [hbf.1, hbf.2, heq, max_eq_right (by norm_num)]
    exact ⟨rfl, rfl⟩
  refine ⟨?_, ?_, hzero_below, hjump.1, hjump.2, ?_, ?_⟩
  · intro n hn1 hn2
    rw [hW_scale (n + 1) (by omega)]
    exact smul_mem _ _ (subset_span ⟨1, hn1, rfl⟩)
  · intro n hn
    rw [hG_zero_vec (n + 1) (by omega)]
    exact zero_mem _
  · intro hmem
    have h0 : W_vec K (2 * K + 4) 0 = 0 :=
      eval_zero_of_mem_span (0 : Fin 3) (by rintro _ ⟨j, hj, rfl⟩; exact (hzero_below j hj).1) hmem
    linarith [hjump.1]
  · intro hmem
    have h0 : G_vec K (2 * K + 4) 0 = 0 :=
      eval_zero_of_mem_span (0 : Fin 3) (by rintro _ ⟨j, hj, rfl⟩; exact (hzero_below j hj).2) hmem
    linarith [hjump.2]

/-! ## Section 3: Fixed-Rule `AllLengths` Closure Does Not Cover an Improved Policy -/

/-- **Theorem 3 (Fixed-Rule Closure Misses Policy Improvement):**
    On `Fin 3 → ℚ`, a held rule `P_stay` satisfies exact `AllLengths.closed` at `n = 1` with
    linear relation `l(v) = v 0 - v 1` vanishing on `V P_stay r h` for EVERY `h : ℕ`; yet an
    improved rule `P_better` (same reward `r`, moving state `0 → 2`) violates `l` (`= 1 ≠ 0`) and
    leaves `AllLengths.S P_stay r 1` at length `2`. -/
theorem fixed_policy_closure_misses_improved :
    let P_stay : (Fin 3 → ℚ) →ₗ[ℚ] (Fin 3 → ℚ) := LinearMap.id
    let P_better : (Fin 3 → ℚ) →ₗ[ℚ] (Fin 3 → ℚ) :=
      LinearMap.pi ![LinearMap.proj 2, LinearMap.proj 1, LinearMap.proj 2]
    let r : Fin 3 → ℚ := ![0, 0, 1]
    let l : (Fin 3 → ℚ) →ₗ[ℚ] ℚ :=
      (LinearMap.proj 0 : (Fin 3 → ℚ) →ₗ[ℚ] ℚ) - LinearMap.proj 1
    AllLengths.V P_stay r 2 ∈ AllLengths.S P_stay r 1 ∧
    (∀ h : ℕ, l (AllLengths.V P_stay r h) = 0) ∧
    l (AllLengths.V P_better r 2) = 1 ∧
    AllLengths.V P_better r 2 ∉ AllLengths.S P_stay r 1 := by
  dsimp only
  let P_stay : (Fin 3 → ℚ) →ₗ[ℚ] (Fin 3 → ℚ) := LinearMap.id
  let P_better : (Fin 3 → ℚ) →ₗ[ℚ] (Fin 3 → ℚ) :=
    LinearMap.pi ![LinearMap.proj 2, LinearMap.proj 1, LinearMap.proj 2]
  let r : Fin 3 → ℚ := ![0, 0, 1]
  let l : (Fin 3 → ℚ) →ₗ[ℚ] ℚ :=
    (LinearMap.proj 0 : (Fin 3 → ℚ) →ₗ[ℚ] ℚ) - LinearMap.proj 1
  have hV2 : AllLengths.V P_stay r 2 = (2 : ℚ) • AllLengths.V P_stay r 1 := by
    funext i; fin_cases i <;> norm_num [AllLengths.V, P_stay, r]
  have hc : AllLengths.V P_stay r 2 ∈ AllLengths.S P_stay r 1 := by
    rw [hV2]
    exact smul_mem _ _ (AllLengths.mem _ _ (by omega))
  have hl_all : ∀ h : ℕ, l (AllLengths.V P_stay r h) = 0 := by
    intro h
    exact AllLengths.short_to_long _ _ hc l (fun j hj => by
      interval_cases j <;> norm_num [AllLengths.V, P_stay, r, l]) h
  have hbet : l (AllLengths.V P_better r 2) = 1 := by
    simp only [AllLengths.V, l, LinearMap.sub_apply, LinearMap.proj_apply, Pi.add_apply,
      P_better, LinearMap.pi_apply, r]
    norm_num
  refine ⟨hc, hl_all, hbet, fun hmem => ?_⟩
  have hker : AllLengths.S P_stay r 1 ≤ LinearMap.ker l := by
    refine span_le.mpr ?_
    rintro _ ⟨j, _, rfl⟩
    exact hl_all j
  have h0 : l (AllLengths.V P_better r 2) = 0 := hker hmem
  linarith

/-! ## Section 4: What DOES Survive — Fixed Stationary Belief-State Policy Evaluation -/

section FixedBeliefPolicy

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

/-- Linear Bayes backup operator `P_bel M π` on belief functions `Belief Ω → ℝ` for a fixed
    stationary belief-state policy `π : Belief Ω → X`. -/
noncomputable def P_bel (M : EpisodicBayesModel Ω X O) (π : Belief Ω → X) :
    (Belief Ω → ℝ) →ₗ[ℝ] (Belief Ω → ℝ) where
  toFun f b := M.after f b (π b)
  map_add' f g := by
    funext b; unfold EpisodicBayesModel.after
    simp_rw [Pi.add_apply, mul_add, sum_add_distrib]
  map_smul' c f := by
    funext b; unfold EpisodicBayesModel.after
    simp_rw [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    rw [mul_sum]; exact sum_congr rfl fun o _ => by ring

/-- **Theorem 4 (Fixed Stationary Belief Policy Satisfies `AllLengths` Verbatim):**
    For a FIXED stationary belief-state policy `π : Belief Ω → X` (no `max` over horizon), its
    multi-episode value `M.V_pol (fun _ => π) h` equals `AllLengths.V (P_bel M π) r_π h`, so
    `AllLengths.closed` and `AllLengths.short_to_long` apply verbatim (with
    `AllLengths.exists_length` additionally requiring a finite-dimensional span, e.g., finitely
    many reachable beliefs) — and break the moment `max` enters the recursion (`W_h`, `G_h`,
    Theorems 1–2). -/
theorem fixed_belief_policy_allLengths (M : EpisodicBayesModel Ω X O) (π : Belief Ω → X) :
    ∀ h : ℕ, M.V_pol (fun _ => π) h =
      AllLengths.V (P_bel M π) (fun b => M.meanPay b (π b)) h
  | 0 => by funext b; rfl
  | h + 1 => by
      funext b
      rw [EpisodicBayesModel.V_pol, fixed_belief_policy_allLengths M π h]
      rfl

end FixedBeliefPolicy

end NonlinearAllLengths
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.NonlinearAllLengths.barrier_W_eq_below
#print axioms SelfBootstrapRegret.NonlinearAllLengths.no_finite_krylov_closure_for_G_or_W
#print axioms SelfBootstrapRegret.NonlinearAllLengths.premature_closure_breaks_under_max
#print axioms SelfBootstrapRegret.NonlinearAllLengths.fixed_policy_closure_misses_improved
#print axioms SelfBootstrapRegret.NonlinearAllLengths.fixed_belief_policy_allLengths
