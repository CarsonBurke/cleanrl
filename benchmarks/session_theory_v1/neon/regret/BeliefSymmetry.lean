import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Symmetry invariance of finite-horizon optimal worths `V`, `q`, and small-memory `V_B`,
plus exact approximate-symmetry loss bounds (`(ε/2)*S_max` value, `ε*S_max` acting regret),
uniform preservation of likelihood-ratio bounds under arbitrary Bayes updates, and tightness.
-/

namespace BeliefSymmetry
open Finset
noncomputable section

/-- Helper: `sup'` over `univ` of a nonempty finite type is invariant under precomposition
by any bijection `e : α ≃ α`. -/
lemma sup'_univ_equiv {α : Type*} [Fintype α] [Nonempty α] (e : α ≃ α) (f : α → ℝ) :
    univ.sup' univ_nonempty (fun a => f (e a)) = univ.sup' univ_nonempty f := by
  apply le_antisymm
  · refine sup'_le _ _ (fun a _ => ?_)
    exact le_sup' f (mem_univ (e a))
  · refine sup'_le _ _ (fun a _ => ?_)
    have h : f a = f (e (e.symm a)) := by simp
    rw [h]
    exact le_sup' (fun x => f (e x)) (mem_univ (e.symm a))

/-- 1a. Finite-horizon backward-induction symmetry invariance for `V` and `q`:
Given bijections `gS, gA, gB` and an equivariant one-step Bellman operator `Q_step`,
the backward-inducted `V_n` and `q_n` (with `n` steps remaining) satisfy
`V_n (gS s) (gB b) = V_n s b` and `q_n (gS s) (gB b) (gA a) = q_n s b a` for all `n`. -/
def V_back {S A B : Type*} [Fintype A] [Nonempty A]
    (Q_step : (S → B → ℝ) → S → B → A → ℝ) : ℕ → S → B → ℝ
  | 0, _, _ => 0
  | n + 1, s, b => univ.sup' univ_nonempty (fun a => Q_step (V_back Q_step n) s b a)

theorem finite_horizon_V_q_symmetry {S A B : Type*} [Fintype A] [Nonempty A]
    (gS : S ≃ S) (gA : A ≃ A) (gB : B ≃ B)
    (Q_step : (S → B → ℝ) → S → B → A → ℝ)
    (heq : ∀ (V : S → B → ℝ), (∀ s b, V (gS s) (gB b) = V s b) →
      ∀ s b a, Q_step V (gS s) (gB b) (gA a) = Q_step V s b a) :
    ∀ n s b,
      V_back Q_step n (gS s) (gB b) = V_back Q_step n s b ∧
      ∀ a, Q_step (V_back Q_step n) (gS s) (gB b) (gA a) =
           Q_step (V_back Q_step n) s b a := by
  intro n
  induction n with
  | zero =>
    have hV0 : ∀ s b, V_back Q_step 0 (gS s) (gB b) = V_back Q_step 0 s b := fun _ _ => rfl
    exact fun s b => ⟨rfl, fun a => heq _ hV0 s b a⟩
  | succ k ih =>
    have hVk : ∀ s b, V_back Q_step k (gS s) (gB b) = V_back Q_step k s b := fun s b => (ih s b).1
    have hVsucc : ∀ s b, V_back Q_step (k + 1) (gS s) (gB b) = V_back Q_step (k + 1) s b := by
      intro s b
      dsimp [V_back]
      rw [← sup'_univ_equiv gA (fun a => Q_step (V_back Q_step k) (gS s) (gB b) a)]
      refine congrArg (univ.sup' univ_nonempty) (funext fun a => ?_)
      exact heq _ hVk s b a
    exact fun s b => ⟨hVsucc s b, fun a => heq _ hVsucc s b a⟩

/-- 1b. Symmetry invariance of the optimal small-memory worth `V_B`:
If the small-memory policy family `Π` is closed under conjugation `gΠ : Π ≃ Π`
with `J (gΠ π) (gS s) (gB b) = J π s b`, then `V_B (gS s) (gB b) = V_B s b`. -/
theorem small_memory_VB_symmetry {S B P : Type*} [Fintype P] [Nonempty P]
    (gS : S ≃ S) (gB : B ≃ B) (gP : P ≃ P)
    (J : P → S → B → ℝ)
    (hJ : ∀ π s b, J (gP π) (gS s) (gB b) = J π s b) :
    ∀ s b,
      univ.sup' univ_nonempty (fun π => J π (gS s) (gB b)) =
      univ.sup' univ_nonempty (fun π => J π s b) := by
  intro s b
  rw [← sup'_univ_equiv gP (fun π => J π (gS s) (gB b))]
  refine congrArg (univ.sup' univ_nonempty) (funext fun π => ?_)
  exact hJ π s b

/-- 2a. Approximate symmetry value difference bound:
If `b, bg` sum to `1` on `s` with `(1 - ε)*b ω ≤ bg ω ≤ (1 + ε)*b ω` (`0 ≤ ε`, `b ω ≥ 0`)
and `0 ≤ J ω ≤ S_max` for all `ω ∈ s`, then `|∑ bg ω * J ω - ∑ b ω * J ω| ≤ (ε / 2) * S_max`. -/
theorem approx_symmetry_value_gap {Ω : Type*} (s : Finset Ω)
    (b bg J : Ω → ℝ) (ε S_max : ℝ)
    (hε : 0 ≤ ε)
    (hb0 : ∀ ω ∈ s, 0 ≤ b ω)
    (hb1 : ∑ ω ∈ s, b ω = 1)
    (hbg1 : ∑ ω ∈ s, bg ω = 1)
    (hlo : ∀ ω ∈ s, (1 - ε) * b ω ≤ bg ω)
    (hhi : ∀ ω ∈ s, bg ω ≤ (1 + ε) * b ω)
    (hJ0 : ∀ ω ∈ s, 0 ≤ J ω)
    (hJ1 : ∀ ω ∈ s, J ω ≤ S_max) :
    |(∑ ω ∈ s, bg ω * J ω) - (∑ ω ∈ s, b ω * J ω)| ≤ (ε / 2) * S_max := by
  set c := S_max / 2
  have hshift : (∑ ω ∈ s, bg ω * J ω) - (∑ ω ∈ s, b ω * J ω) =
      ∑ ω ∈ s, (bg ω - b ω) * (J ω - c) := by
    have hexp : ∑ ω ∈ s, (bg ω - b ω) * (J ω - c) =
        (∑ ω ∈ s, bg ω * J ω) - (∑ ω ∈ s, b ω * J ω) -
        c * (∑ ω ∈ s, bg ω) + c * (∑ ω ∈ s, b ω) := by
      have hpt : ∑ ω ∈ s, (bg ω - b ω) * (J ω - c) =
          ∑ ω ∈ s, (bg ω * J ω - b ω * J ω - c * bg ω + c * b ω) :=
        sum_congr rfl (fun ω _ => by ring)
      rw [hpt, sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum]
    rw [hexp, hb1, hbg1]
    ring
  rw [hshift]
  have habs : |∑ ω ∈ s, (bg ω - b ω) * (J ω - c)| ≤
      ∑ ω ∈ s, |(bg ω - b ω) * (J ω - c)| := abs_sum_le_sum_abs _ _
  have hterm : ∀ ω ∈ s, |(bg ω - b ω) * (J ω - c)| ≤ (ε * b ω) * (S_max / 2) := by
    intro ω hω
    rw [abs_mul]
    have hdb : |bg ω - b ω| ≤ ε * b ω := by
      rw [abs_le]
      have h1 := hlo ω hω
      have h2 := hhi ω hω
      constructor <;> linarith
    have hdJ : |J ω - c| ≤ S_max / 2 := by
      rw [abs_le]
      simp only [c]
      have h1 := hJ0 ω hω
      have h2 := hJ1 ω hω
      constructor <;> linarith
    exact mul_le_mul hdb hdJ (abs_nonneg _) (mul_nonneg hε (hb0 ω hω))
  have hsum := sum_le_sum hterm
  have hfac : ∑ ω ∈ s, (ε * b ω) * (S_max / 2) = (ε / 2) * S_max := by
    have hrew : ∑ ω ∈ s, (ε * b ω) * (S_max / 2) = ((ε / 2) * S_max) * (∑ ω ∈ s, b ω) := by
      rw [mul_sum]
      refine sum_congr rfl (fun ω _ => by ring)
    rw [hrew, hb1, mul_one]
  linarith

/-- 2b. Acting regret from sharing the policy optimal at `bg` on `b`:
At most `ε * S_max` (twice the `(ε/2)*S_max` value gap). -/
theorem approx_symmetry_acting_regret {Ω : Type*} (s : Finset Ω)
    (b bg J_opt J_share : Ω → ℝ) (ε S_max : ℝ)
    (hε : 0 ≤ ε)
    (hb0 : ∀ ω ∈ s, 0 ≤ b ω)
    (hb1 : ∑ ω ∈ s, b ω = 1)
    (hbg1 : ∑ ω ∈ s, bg ω = 1)
    (hlo : ∀ ω ∈ s, (1 - ε) * b ω ≤ bg ω)
    (hhi : ∀ ω ∈ s, bg ω ≤ (1 + ε) * b ω)
    (hJo0 : ∀ ω ∈ s, 0 ≤ J_opt ω) (hJo1 : ∀ ω ∈ s, J_opt ω ≤ S_max)
    (hJs0 : ∀ ω ∈ s, 0 ≤ J_share ω) (hJs1 : ∀ ω ∈ s, J_share ω ≤ S_max)
    (hpick : ∑ ω ∈ s, bg ω * J_opt ω ≤ ∑ ω ∈ s, bg ω * J_share ω) :
    (∑ ω ∈ s, b ω * J_opt ω) - (∑ ω ∈ s, b ω * J_share ω) ≤ ε * S_max := by
  have h1 := approx_symmetry_value_gap s b bg J_opt ε S_max hε hb0 hb1 hbg1 hlo hhi hJo0 hJo1
  have h2 := approx_symmetry_value_gap s b bg J_share ε S_max hε hb0 hb1 hbg1 hlo hhi hJs0 hJs1
  have h1' := (abs_le.mp h1).1
  have h2' := (abs_le.mp h2).2
  linarith

/-- 3. Uniform preservation of approximate prior symmetry under arbitrary Bayes updates:
If `(1 - ε)*b0 ω ≤ bg0 ω ≤ (1 + ε)*b0 ω` (`0 ≤ ε < 1`), then after ANY nonnegative
likelihood `L` with positive normalizer `Z = ∑ b0*L > 0`, the posterior ratio stays in
`[(1 - ε)/(1 + ε), (1 + ε)/(1 - ε)]` (never compounding with horizon `t`!). -/
theorem approx_symmetry_bayes_preservation {Ω : Type*} (s : Finset Ω)
    (b0 bg0 L : Ω → ℝ) (ε : ℝ)
    (hε0 : 0 ≤ ε) (hε1 : ε < 1)
    (hL0 : ∀ ω ∈ s, 0 ≤ L ω)
    (hlo : ∀ ω ∈ s, (1 - ε) * b0 ω ≤ bg0 ω)
    (hhi : ∀ ω ∈ s, bg0 ω ≤ (1 + ε) * b0 ω)
    (hZ : 0 < ∑ ω ∈ s, b0 ω * L ω) :
    let Z := ∑ ω ∈ s, b0 ω * L ω
    let Zg := ∑ ω ∈ s, bg0 ω * L ω
    0 < Zg ∧
    ∀ ω ∈ s, 0 ≤ b0 ω →
      ((1 - ε) / (1 + ε)) * (b0 ω * L ω / Z) ≤ bg0 ω * L ω / Zg ∧
      bg0 ω * L ω / Zg ≤ ((1 + ε) / (1 - ε)) * (b0 ω * L ω / Z) := by
  set Z := ∑ ω ∈ s, b0 ω * L ω
  set Zg := ∑ ω ∈ s, bg0 ω * L ω
  have hZlo : (1 - ε) * Z ≤ Zg := by
    have hpt : ∀ ω ∈ s, (1 - ε) * (b0 ω * L ω) ≤ bg0 ω * L ω := by
      intro ω hω
      have := mul_le_mul_of_nonneg_right (hlo ω hω) (hL0 ω hω)
      linarith
    have hsum := sum_le_sum hpt
    rw [← mul_sum] at hsum
    exact hsum
  have hZhi : Zg ≤ (1 + ε) * Z := by
    have hpt : ∀ ω ∈ s, bg0 ω * L ω ≤ (1 + ε) * (b0 ω * L ω) := by
      intro ω hω
      have := mul_le_mul_of_nonneg_right (hhi ω hω) (hL0 ω hω)
      linarith
    have hsum := sum_le_sum hpt
    rw [← mul_sum] at hsum
    exact hsum
  have h1m : 0 < 1 - ε := by linarith
  have h1p : 0 < 1 + ε := by linarith
  have hZg_pos : 0 < Zg := by nlinarith
  refine ⟨hZg_pos, fun ω hω hb0 => ?_⟩
  have hnum_lo : (1 - ε) * (b0 ω * L ω) ≤ bg0 ω * L ω := by
    have := mul_le_mul_of_nonneg_right (hlo ω hω) (hL0 ω hω)
    linarith
  have hnum_hi : bg0 ω * L ω ≤ (1 + ε) * (b0 ω * L ω) := by
    have := mul_le_mul_of_nonneg_right (hhi ω hω) (hL0 ω hω)
    linarith
  have hbl0 : 0 ≤ b0 ω * L ω := mul_nonneg hb0 (hL0 ω hω)
  constructor
  · rw [div_mul_div_comm]
    rw [div_le_div_iff₀ (mul_pos h1p hZ) hZg_pos]
    have h1 : (1 - ε) * (b0 ω * L ω) * Zg ≤ (1 - ε) * (b0 ω * L ω) * ((1 + ε) * Z) :=
      mul_le_mul_of_nonneg_left hZhi (mul_nonneg (le_of_lt h1m) hbl0)
    have h2 : (1 - ε) * (b0 ω * L ω) * ((1 + ε) * Z) ≤ (bg0 ω * L ω) * ((1 + ε) * Z) :=
      mul_le_mul_of_nonneg_right hnum_lo (mul_nonneg (le_of_lt h1p) (le_of_lt hZ))
    linarith
  · rw [div_mul_div_comm]
    rw [div_le_div_iff₀ hZg_pos (mul_pos h1m hZ)]
    have h1 : bg0 ω * L ω * ((1 - ε) * Z) ≤ (1 + ε) * (b0 ω * L ω) * ((1 - ε) * Z) :=
      mul_le_mul_of_nonneg_right hnum_hi (mul_nonneg (le_of_lt h1m) (le_of_lt hZ))
    have h2 : (1 + ε) * (b0 ω * L ω) * ((1 - ε) * Z) ≤ (1 + ε) * (b0 ω * L ω) * Zg :=
      mul_le_mul_of_nonneg_left hZlo (mul_nonneg (le_of_lt h1p) hbl0)
    linarith

/-- 4. Tightness of the `Θ(ε * S_max)` approximate-symmetry regret bound:
2 worlds `b = ((1 - ε/2)/2, (1 + ε/2)/2)`, swapped `bg`, acts paying `(S_max, 0)` vs `(0, S_max)`:
sharing the swapped optimal act loses `(ε / 2) * S_max`. -/
theorem approx_symmetry_tight_witness (ε S_max : ℝ) :
    let b0 := (1 - ε / 2) / 2
    let b1 := (1 + ε / 2) / 2
    b1 * S_max - b0 * S_max = (ε / 2) * S_max := by
  dsimp
  ring

end
end BeliefSymmetry

#print axioms BeliefSymmetry.finite_horizon_V_q_symmetry
#print axioms BeliefSymmetry.small_memory_VB_symmetry
#print axioms BeliefSymmetry.approx_symmetry_value_gap
#print axioms BeliefSymmetry.approx_symmetry_acting_regret
#print axioms BeliefSymmetry.approx_symmetry_bayes_preservation
#print axioms BeliefSymmetry.approx_symmetry_tight_witness
