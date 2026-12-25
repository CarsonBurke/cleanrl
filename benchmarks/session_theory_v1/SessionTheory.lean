import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
Theory of session-level RL in ONE fixed world.

A behavior is what one whole rollout does. `R x` is its expected return, fixed because the world is fixed.
A session is a sequence of behaviors. Any context-dependent policy induces a distribution over sessions,
so statements about all session distributions cover every use of memory.
The exact KL-regularised update is `new ∝ old * exp (η * G)`; normalisers are left out where they cancel.
-/

open Finset Real

namespace SessionTheory

variable {X : Type*}

/-- Unnormalised exact update of a two-rollout session distribution with session score `G`. -/
noncomputable def upd (η : ℝ) (G P : X → X → ℝ) (x y : X) : ℝ := P x y * exp (η * G x y)

/-- `P` treats its rollouts as independent: every cross ratio is one. -/
def Independent (P : X → X → ℝ) : Prop := ∀ a a' b b', P a b * P a' b' = P a b' * P a' b

/-- T1. With an additive score the update leaves every cross ratio unchanged:
dependence of one rollout on another is neither created nor destroyed. -/
theorem additive_preserves_cross_ratio (η : ℝ) (R S : X → ℝ) (P : X → X → ℝ) (a a' b b' : X) :
    let U := upd η (fun x y => R x + S y) P
    U a b * U a' b' * (P a b' * P a' b) = U a b' * U a' b * (P a b * P a' b') := by
  simp only [upd, mul_add, exp_add]
  ring

/-- T1'. Hence a policy that ignores earlier rollouts keeps ignoring them. -/
theorem additive_preserves_independence (η : ℝ) (R S : X → ℝ) (P : X → X → ℝ) (h : Independent P) :
    Independent (upd η (fun x y => R x + S y) P) := by
  intro a a' b b'
  simp only [upd, mul_add, exp_add]
  linear_combination (exp (η * R a) * exp (η * S b) * exp (η * R a') * exp (η * S b')) * h a a' b b'

/-- T2. Scoring a session by its best rollout does create dependence. -/
theorem max_creates_dependence :
    ∃ (R : Bool → ℝ) (P : Bool → Bool → ℝ), Independent P ∧
      ¬ Independent (upd 1 (fun x y => max (R x) (R y)) P) := by
  refine ⟨fun b => if b then 1 else 0, fun _ _ => 1, fun _ _ _ _ => rfl, fun h => ?_⟩
  have h1 := h false true false true
  simp [upd] at h1

/-- T3. In a fixed world no session strategy, with any use of memory, beats repeating the best behavior. -/
theorem memory_has_no_value_at_optimum {S : Type*} [Fintype S] {M : ℕ} (R : X → ℝ) (best : ℝ)
    (hbest : ∀ x, R x ≤ best) (w : S → ℝ) (hw : ∀ s, 0 ≤ w s) (hsum : ∑ s, w s = 1)
    (session : S → Fin M → X) :
    ∑ s, w s * ∑ j, R (session s j) ≤ M * best := by
  calc ∑ s, w s * ∑ j, R (session s j) ≤ ∑ s, w s * (M * best) := by
        refine sum_le_sum fun s _ => mul_le_mul_of_nonneg_left ?_ (hw s)
        calc ∑ j, R (session s j) ≤ ∑ _j : Fin M, best := sum_le_sum fun j _ => hbest _
          _ = M * best := by simp
    _ = M * best := by rw [← sum_mul, hsum, one_mul]

/-- T4. Under uncertainty information never hurts. `f a z` is the value of action `a` jointly with
evidence `z` (probability included), so the left side acts blind and the right side acts after seeing `z`. -/
theorem information_nonneg {A Z : Type*} [Fintype Z] [Fintype A] [Nonempty A] (f : A → Z → ℝ) :
    univ.sup' univ_nonempty (fun a => ∑ z, f a z) ≤
      ∑ z, univ.sup' univ_nonempty (fun a => f a z) := by
  refine sup'_le _ _ fun a _ => sum_le_sum fun z _ => ?_
  exact le_sup' (fun a => f a z) (mem_univ a)

/-- T5. If two worlds agree on everything tried so far, one estimate `x` serves both,
and is wrong by at least half the difference in one of them. -/
theorem untried_is_unidentifiable (x B : ℝ) : B / 2 ≤ max |x - 0| |x - B| := by
  rcases le_total (B / 2) x with h | h
  · exact le_max_of_le_left (by rw [sub_zero]; exact h.trans (le_abs_self x))
  · exact le_max_of_le_right (by rw [abs_sub_comm]; exact le_trans (by linarith) (le_abs_self _))

/-- T6. There is no valley between behaviors: a better one overtakes after
`log (old odds) / (η * gap)` exact updates, however bad anything in between is. -/
theorem no_valley (η pa pb Ra Rb K : ℝ) (ha : 0 < pa) (hb : 0 < pb) (hη : 0 < η) (hgap : Rb < Ra)
    (hK : log (pb / pa) / (η * (Ra - Rb)) ≤ K) :
    pb * exp (η * K * Rb) ≤ pa * exp (η * K * Ra) := by
  have hd : 0 < η * (Ra - Rb) := mul_pos hη (sub_pos.mpr hgap)
  rw [div_le_iff₀ hd, log_div hb.ne' ha.ne'] at hK
  calc pb * exp (η * K * Rb) = exp (log pb + η * K * Rb) := by rw [exp_add, exp_log hb]
    _ ≤ exp (log pa + η * K * Ra) := exp_le_exp.mpr (by nlinarith)
    _ = pa * exp (η * K * Ra) := by rw [exp_add, exp_log ha]

/-- T7. A behavior with zero probability is never recovered. -/
theorem zero_stays_zero (η : ℝ) (G P : X → X → ℝ) (x y : X) (h : P x y = 0) : upd η G P x y = 0 := by
  simp [upd, h]

/-- T8. The running example (18k for sure; an unknown flip worth 30k with chance 0.1, else 5k):
trying it first beats never trying it exactly when more than 9.75 rollouts remain. -/
theorem flip_break_even (M : ℝ) :
    18 * M < 0.1 * (30 * M) + 0.9 * (5 + 18 * (M - 1)) ↔ 9.75 < M := by
  constructor <;> intro h <;> linarith

end SessionTheory

#print axioms SessionTheory.additive_preserves_cross_ratio
#print axioms SessionTheory.additive_preserves_independence
#print axioms SessionTheory.max_creates_dependence
#print axioms SessionTheory.memory_has_no_value_at_optimum
#print axioms SessionTheory.information_nonneg
#print axioms SessionTheory.untried_is_unidentifiable
#print axioms SessionTheory.no_valley
#print axioms SessionTheory.zero_stays_zero
#print axioms SessionTheory.flip_break_even
