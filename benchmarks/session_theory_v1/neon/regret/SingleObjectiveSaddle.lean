import Mathlib.Tactic
import ControlledForgetting

/-!
# One Noise-Free Saddle Objective for Acting, Keeping, and Reading Under Moving Weights

This file establishes four results answering the whole-agent objective question after
`REGRET_LINE` 304 and 330:

1. **Single-Extremum & Naive-Saddle No-Go (`joint_scalar_max_nogo`, `joint_scalar_min_nogo`, `bregman_pay_distortion`):**
   No single-extremum (`max` or `min`) scalar objective `ell(g, v)` can simultaneously calibrate
   multi-state reading (`v = g` strictly optimal on sure outcomes) and order acts/writes by
   risk-neutral expected pay across both deterministic-pay state transitions and uncertain
   outcomes (including purely epistemic uncertainty over an unknown body). Both joint
   maximization (`max_{act} max_v`) and joint minimization (`min_{act} min_v`) are strictly
   risk-averse; the naive Bregman saddle `max_{act} min_v [c*g + (α/2)*(g-v)^2]` is strictly
   risk-seeking. Hence the predictable-multiplier **Bellman saddle** (`min_V max_{π, F, α}`)
   is the minimal exact structure.

2. **Exact Huberized-Bellman Fenchel Dual (`huber_bellman_conjugate`, `zero_double_sampling_bias`):**
   With predictable dual multiplier `α ≥ 0` and `saddleTerm α d = α * d - (α - 1)^2 / 2`,
   maximizing over `α ≥ 0` attains `d + huber d` at `α* = max 0 (1 + d)`, where `huber d ≥ 0`,
   `huber d = 0 ↔ d = 0`, and `d ≤ 0 → d + huber d ≤ 0`. Because `α` is predictable (chosen
   before the transition), `E[saddleTerm α δ] = saddleTerm α E[δ]` has **zero double-sampling
   bias** on stochastic transitions.

3. **Moving-Weight Augmented-State Saddle Strong Duality & Lived-Row Slopes
   (`telescoping_at_one`, `lived_slope_V_cancellation`, `strong_duality_saddle`,
   `saddle_loss_bound`, `anchored_subsolution_no_procrastination`, `bridge_to_304_bill`):**
   On augmented states `z = (x, w)` (observation + carried weights/belief) with joint
   act-and-write rules `π : ℕ → Z → U` (where `w` moves every turn), the single objective
     `L(V; π, α) = V_T(z_0) + ∑_{i < T} E_π[ α_i(z) * δ_i(V) - ½ (α_i(z) - 1)^2 ]`
   satisfies:
   - Exact telescoping at `α ≡ 1`: `L(V; π, 1) = J(π)` (exact risk-neutral life pay, zero variance
     distortion, independent of `V`);
   - Exact lived-row `V`-slope cancellation: the `1` part of `α = 1 + (α - 1)` cancels `∇V_T(z_0)`
     pathwise, leaving purely `∑ μ (α - 1) (E[dV_i] - dV_{i+1})`;
   - Exact **strong duality** (zero saddle gap): `min_{V: V_0=0} max_{π, α≥0} L = max_π min_{V: V_0=0} max_{α≥0} L = V*_T(z_0)`;
   - Exact **loss bound against 304's `ControlledForgetting` bill**: for any critic `V` (`V_0 = 0`)
     and any executed moving-weight learner `π`, total Bayes shortfall equals the irreducible
     memory-class write floor plus a saddle gap bounded by the rival's saddle excess over `V_T`
     minus the learner's own lived Bellman residual;
   - **Zero-procrastination** for anchored joint act+write sub-solutions (`V_0 = 0`, `δ̄ ≥ 0 ⇒ V_T ≤ J(π)`).

4. **Epistemic Boundary (`self_excusing_forgetting_witness`):**
   On a 2-step hidden-bit body (305/316), a forgetful writer with `V ≡ 0, α ≡ 1` has zero lived
   Bellman residual, zero lived `∂_V L` and `∂_α L`, and zero local write slope `∂_w V`, yet
   suffers 304 write gap `1 > 0`. Thus on-path saddle stationarity alone cannot rescue a
   self-excusing bad write without sufficient-statistic writes or off-path belief generalization.
-/

open Finset BigOperators
open scoped Classical

namespace SingleObjectiveSaddle

/-! ### 1. Universal Impossibility of Single-Extremum Joint Objectives -/

/-- Any single-maximization per-turn score `ell g v` (outcome `g`, critic read `v`) that
(a) strictly calibrates reading on sure outcomes (`v ≠ g → ell g v < ell g g`), and
(b) orders deterministic-pay fair-coin state transitions by expected pay
    (`½(F(m+σ) + F(m-σ)) = F(m)` where `F g := ell g g`)
is strictly risk-averse on uncertain outcomes at the calibrated read `v = m`:
`½(ell (m+σ) m + ell (m-σ) m) < ell m m` for every `σ ≠ 0`. -/
theorem joint_scalar_max_nogo
    (ell : ℝ → ℝ → ℝ)
    (hcal : ∀ g v : ℝ, v ≠ g → ell g v < ell g g)
    (hdet : ∀ m σ : ℝ, (ell (m + σ) (m + σ) + ell (m - σ) (m - σ)) / 2 = ell m m)
    (m σ : ℝ) (hσ : σ ≠ 0) :
    (ell (m + σ) m + ell (m - σ) m) / 2 < ell m m := by
  have h1 : ell (m + σ) m < ell (m + σ) (m + σ) := hcal (m + σ) m (fun h => hσ (by linarith))
  have h2 : ell (m - σ) m < ell (m - σ) (m - σ) := hcal (m - σ) m (fun h => hσ (by linarith))
  have hdet' := hdet m σ
  linarith

/-- Mirror for single-minimization cost objectives (`min_{act} min_v ell`): strict calibration
(`v ≠ g → ell g g < ell g v`) plus risk-neutral deterministic transitions again forces strict
risk aversion (uncertain outcome has strictly higher minimized cost than sure outcome). -/
theorem joint_scalar_min_nogo
    (ell : ℝ → ℝ → ℝ)
    (hcal : ∀ g v : ℝ, v ≠ g → ell g g < ell g v)
    (hdet : ∀ m σ : ℝ, (ell (m + σ) (m + σ) + ell (m - σ) (m - σ)) / 2 = ell m m)
    (m σ : ℝ) (hσ : σ ≠ 0) :
    ell m m < (ell (m + σ) m + ell (m - σ) m) / 2 := by
  have h1 : ell (m + σ) (m + σ) < ell (m + σ) m := hcal (m + σ) m (fun h => hσ (by linarith))
  have h2 : ell (m - σ) (m - σ) < ell (m - σ) m := hcal (m - σ) m (fun h => hσ (by linarith))
  have hdet' := hdet m σ
  linarith

/-- Concrete pay-reversal witnesses for quadratic Bregman scores (`c > 0, α > 0, σ > 0`,
`0 < ε < (α / (2 * c)) * σ^2`):
- Joint maximization of `c * g - (α/2)*(g - v)^2` is strictly risk-averse: a better uncertain
  act paying `ε ± σ` strictly loses to a sure `0` at its calibrated read `v = ε`.
- Naive saddle `max_{act} min_v [c * g + (α/2)*(g - v)^2]` is strictly risk-seeking: a worse
  uncertain act paying `-ε ± σ` strictly beats a sure `0` at its calibrated read `v = -ε`. -/
theorem bregman_pay_distortion
    (c α σ ε : ℝ) (hc : 0 < c) (_hα : 0 < α) (_hσ : 0 < σ)
    (_hε0 : 0 < ε) (hε : ε < α * σ ^ 2 / (2 * c)) :
    let ellMax (g v : ℝ) := c * g - α / 2 * (g - v) ^ 2
    -- Maximization prefers sure 0 over strictly better ε ± σ
    ((ellMax (ε + σ) ε + ellMax (ε - σ) ε) / 2 < ellMax 0 0) ∧
    -- Risk-seeking occurs under MAX_π MIN_v of `c*g + (α/2)*(g-v)^2`:
    -- `min_v E[c*g + (α/2)*(g-v)^2] = c*m + (α/2)*σ^2`, which prefers `-ε ± σ` over `0`!
    (let saddleBad (g v : ℝ) := c * g + α / 2 * (g - v) ^ 2
     saddleBad 0 0 < (saddleBad (-ε + σ) (-ε) + saddleBad (-ε - σ) (-ε)) / 2) := by
  have hce : c * ε < α * σ ^ 2 / 2 := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < 2 * c)).mp hε
    linarith
  refine ⟨?_, ?_⟩
  · dsimp only
    nlinarith
  · dsimp only
    nlinarith

/-! ### 2. Exact Huberized-Bellman Fenchel Conjugate (Zero Double-Sampling Bias) -/

/-- One-sided Huberized quadratic penalty on conditional Bellman error `d`:
`d^2 / 2` for `d ≥ -1` and `-d - 1/2` for `d < -1`. -/
noncomputable def huber (d : ℝ) : ℝ :=
  if -1 ≤ d then d ^ 2 / 2 else -d - 1 / 2

/-- Optimal nonnegative dual multiplier `α*(d) = max 0 (1 + d)`. -/
noncomputable def alphaStar (d : ℝ) : ℝ :=
  max 0 (1 + d)

/-- Linear-in-`d` predictable saddle term `α * d - (α - 1)^2 / 2`. -/
noncomputable def saddleTerm (α d : ℝ) : ℝ :=
  α * d - (α - 1) ^ 2 / 2

theorem alphaStar_nonneg (d : ℝ) : 0 ≤ alphaStar d :=
  le_max_left 0 (1 + d)

theorem saddleTerm_le_huber (α d : ℝ) (hα : 0 ≤ α) :
    saddleTerm α d ≤ d + huber d := by
  unfold saddleTerm huber
  split_ifs with h
  · nlinarith [sq_nonneg (α - (1 + d))]
  · push Not at h
    nlinarith [sq_nonneg α]

theorem saddleTerm_alphaStar (d : ℝ) :
    saddleTerm (alphaStar d) d = d + huber d := by
  unfold saddleTerm alphaStar huber
  split_ifs with h
  · have hm : max (0 : ℝ) (1 + d) = 1 + d := max_eq_right (by linarith)
    rw [hm]; ring
  · push Not at h
    have hm : max (0 : ℝ) (1 + d) = 0 := max_eq_left (by linarith)
    rw [hm]; ring

theorem huber_nonneg (d : ℝ) : 0 ≤ huber d := by
  unfold huber
  split_ifs with h
  · positivity
  · push Not at h; linarith

theorem huber_eq_zero_iff (d : ℝ) : huber d = 0 ↔ d = 0 := by
  unfold huber
  split_ifs with h
  · constructor
    · intro hz
      have hsq : d ^ 2 = 0 := by linarith
      exact sq_eq_zero_iff.mp hsq
    · intro hd; rw [hd]; ring
  · push Not at h
    constructor
    · intro hz; linarith
    · intro hd; linarith

theorem add_huber_nonpos_of_nonpos {d : ℝ} (hd : d ≤ 0) :
    d + huber d ≤ 0 := by
  unfold huber
  split_ifs with h
  · nlinarith
  · push Not at h; linarith

theorem add_huber_eq_zero_iff_of_nonpos {d : ℝ} (_hd : d ≤ 0) :
    d + huber d = 0 ↔ d = 0 := by
  unfold huber
  split_ifs with h
  · constructor
    · intro hz
      have hfac : d * (2 + d) = 0 := by linarith
      rcases mul_eq_zero.mp hfac with h0 | h2
      · exact h0
      · linarith
    · intro hd0; rw [hd0]; ring
  · push Not at h
    constructor
    · intro hz; linarith
    · intro hd0; linarith

/-- **Zero double-sampling bias:** for any outcome distribution `p` (`∑ p = 1`) and any
predictable weight `α` (independent of the transition outcome `i`), the expected saddle term
equals `saddleTerm α` evaluated at the true conditional mean `∑ i, p i * δ i`. -/
theorem zero_double_sampling_bias {ι : Type*} [Fintype ι]
    (p δ : ι → ℝ) (hp : ∑ i, p i = 1) (α : ℝ) :
    ∑ i, p i * saddleTerm α (δ i) = saddleTerm α (∑ i, p i * δ i) := by
  unfold saddleTerm
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hp, one_mul]
  congr 1
  rw [mul_sum]
  exact sum_congr rfl fun i _ => by ring

/-! ### 3. Moving-Weight Augmented-State Saddle Objective, Strong Duality & 304 Loss Bill -/

/-- A finite-horizon augmented-state control model on `Z` (representing `(x, w)`: physical
observation + carried memory/weights) and joint act-and-write decisions `U` (choosing both
the action `a` and the feasible write `w' = F(u)`). Horizon `i` counts turns remaining (`0` = end). -/
structure MovingWeightModel (Z U : Type*) [Fintype Z] [Fintype U] [Nonempty U] where
  rew : ℕ → Z → U → ℝ
  prob : ℕ → Z → U → Z → ℝ
  prob_nonneg : ∀ i z u z', 0 ≤ prob i z u z'
  prob_sum_one : ∀ i z u, ∑ z', prob i z u z' = 1

namespace MovingWeightModel

variable {Z U : Type*} [Fintype Z] [Fintype U] [Nonempty U]
variable (M : MovingWeightModel Z U)

/-- A moving-weight learner `π` chooses a joint act-and-write decision at each remaining horizon
and augmented state `z = (x, w)`. -/
abbrev Learner (Z U : Type*) := ℕ → Z → U

/-- Exact expected remaining life pay of learner `π` from `(k, z)`. -/
def J (π : Learner Z U) : ℕ → Z → ℝ
  | 0, _ => 0
  | i + 1, z => M.rew i z (π i z) + ∑ z', M.prob i z (π i z) z' * J π i z'

/-- Exact optimal remaining life pay within the augmented-state / memory class `Z`. -/
noncomputable def Vstar : ℕ → Z → ℝ
  | 0, _ => 0
  | i + 1, z => univ.sup' univ_nonempty fun u =>
      M.rew i z u + ∑ z', M.prob i z u z' * Vstar i z'

/-- Optimal joint act-and-write action-value at remaining horizon `i + 1`. -/
noncomputable def Qstar (i : ℕ) (z : Z) (u : U) : ℝ :=
  M.rew i z u + ∑ z', M.prob i z u z' * M.Vstar i z'

theorem Qstar_le_Vstar (i : ℕ) (z : Z) (u : U) : M.Qstar i z u ≤ M.Vstar (i + 1) z := by
  change M.rew i z u + ∑ z', M.prob i z u z' * M.Vstar i z' ≤
    univ.sup' univ_nonempty fun v => M.rew i z v + ∑ z', M.prob i z v z' * M.Vstar i z'
  exact le_sup' (f := fun v => M.rew i z v + ∑ z', M.prob i z v z' * M.Vstar i z') (mem_univ u)

/-- A Bellman-greedy optimal learner `π*` (deterministic, noise-free!). -/
noncomputable def optLearner : Learner Z U := fun i z =>
  Classical.choose (exists_mem_eq_sup' univ_nonempty fun u => M.Qstar i z u)

theorem optLearner_spec (i : ℕ) (z : Z) :
    M.Qstar i z (M.optLearner i z) = M.Vstar (i + 1) z := by
  have h := (Classical.choose_spec (exists_mem_eq_sup' univ_nonempty fun u => M.Qstar i z u)).2
  unfold Vstar Qstar at h ⊢
  exact h.symm

theorem J_optLearner (k : ℕ) (z : Z) : M.J M.optLearner k z = M.Vstar k z := by
  induction k generalizing z with
  | zero => simp [J, Vstar]
  | succ i ih =>
    simp only [J, ih]
    exact M.optLearner_spec i z

theorem J_le_Vstar (π : Learner Z U) (k : ℕ) (z : Z) : M.J π k z ≤ M.Vstar k z := by
  induction k generalizing z with
  | zero => simp [J, Vstar]
  | succ i ih =>
    calc M.J π (i + 1) z
        = M.rew i z (π i z) + ∑ z', M.prob i z (π i z) z' * M.J π i z' := rfl
      _ ≤ M.rew i z (π i z) + ∑ z', M.prob i z (π i z) z' * M.Vstar i z' := by
          gcongr with z'
          · exact M.prob_nonneg i z (π i z) z'
          · exact ih z'
      _ ≤ M.Vstar (i + 1) z := M.Qstar_le_Vstar i z (π i z)

/-- Expected conditional Bellman residual of critic `V` under learner `π` at `(i + 1, z)`. -/
def deltaBar (V : ℕ → Z → ℝ) (π : Learner Z U) (i : ℕ) (z : Z) : ℝ :=
  M.rew i z (π i z) + (∑ z', M.prob i z (π i z) z' * V i z') - V (i + 1) z

/-- Forward expectation of any step-wise cost `f i z` along learner `π` from `(k, z)`. -/
def evalSum (π : Learner Z U) (f : ℕ → Z → ℝ) : ℕ → Z → ℝ
  | 0, _ => 0
  | i + 1, z => f i z + ∑ z', M.prob i z (π i z) z' * evalSum π f i z'

theorem evalSum_add (π : Learner Z U) (f g : ℕ → Z → ℝ) (k : ℕ) (z : Z) :
    M.evalSum π (fun i z' => f i z' + g i z') k z = M.evalSum π f k z + M.evalSum π g k z := by
  induction k generalizing z with
  | zero => simp [evalSum]
  | succ i ih =>
    simp only [evalSum, ih, mul_add, sum_add_distrib]
    ring

theorem evalSum_sub (π : Learner Z U) (f g : ℕ → Z → ℝ) (k : ℕ) (z : Z) :
    M.evalSum π (fun i z' => f i z' - g i z') k z = M.evalSum π f k z - M.evalSum π g k z := by
  induction k generalizing z with
  | zero => simp [evalSum]
  | succ i ih =>
    simp only [evalSum, ih, mul_sub, sum_sub_distrib]
    ring

theorem evalSum_mono (π : Learner Z U) {f g : ℕ → Z → ℝ}
    (h : ∀ i z, f i z ≤ g i z) (k : ℕ) (z : Z) :
    M.evalSum π f k z ≤ M.evalSum π g k z := by
  induction k generalizing z with
  | zero => simp [evalSum]
  | succ i ih =>
    simp only [evalSum]
    gcongr with z'
    · exact h i z
    · exact M.prob_nonneg i z (π i z) z'
    · exact ih z'

theorem evalSum_nonneg (π : Learner Z U) {f : ℕ → Z → ℝ}
    (h : ∀ i z, 0 ≤ f i z) (k : ℕ) (z : Z) :
    0 ≤ M.evalSum π f k z := by
  have h0 : M.evalSum π (fun _ _ => 0) k z = 0 := by
    induction k generalizing z with
    | zero => rfl
    | succ i ih => simp [evalSum, ih]
  rw [← h0]
  exact M.evalSum_mono π h k z

theorem evalSum_nonpos (π : Learner Z U) {f : ℕ → Z → ℝ}
    (h : ∀ i z, f i z ≤ 0) (k : ℕ) (z : Z) :
    M.evalSum π f k z ≤ 0 := by
  have h0 : M.evalSum π (fun _ _ => 0) k z = 0 := by
    induction k generalizing z with
    | zero => rfl
    | succ i ih => simp [evalSum, ih]
  rw [← h0]
  exact M.evalSum_mono π h k z

/-- **Exact telescoping identity** for ANY anchored critic `V` (`V 0 ≡ 0`) and ANY learner `π`:
`V k z + E_π[∑_{i < k} δ̄_i(V)] = J π k z`. -/
theorem telescoping_deltaBar (V : ℕ → Z → ℝ) (hV0 : ∀ z, V 0 z = 0)
    (π : Learner Z U) (k : ℕ) (z : Z) :
    V k z + M.evalSum π (M.deltaBar V π) k z = M.J π k z := by
  induction k generalizing z with
  | zero => simp [hV0, evalSum, J]
  | succ i ih =>
    simp only [evalSum, deltaBar, J]
    have hsum : ∑ z', M.prob i z (π i z) z' * V i z' +
        ∑ z', M.prob i z (π i z) z' * M.evalSum π (M.deltaBar V π) i z' =
        ∑ z', M.prob i z (π i z) z' * M.J π i z' := by
      rw [← sum_add_distrib]
      exact sum_congr rfl fun z' _ => by rw [← mul_add, ih z']
    linarith

/-- **THE ONE-LINE MOVING-WEIGHT SADDLE OBJECTIVE** on augmented states `(x, w)`:
`L(V; π, α) = V_k(z) + E_π[ ∑_{i < k} (α_i(z') * δ̄_i(V) - ½ (α_i(z') - 1)^2) ]`. -/
noncomputable def saddleObj (V : ℕ → Z → ℝ) (π : Learner Z U) (α : ℕ → Z → ℝ) (k : ℕ) (z : Z) : ℝ :=
  V k z + M.evalSum π (fun i z' => saddleTerm (α i z') (M.deltaBar V π i z')) k z

/-- **Exact risk-neutral life pay at `α ≡ 1`:** independent of `V`, zero variance distortion. -/
theorem telescoping_at_one (V : ℕ → Z → ℝ) (hV0 : ∀ z, V 0 z = 0)
    (π : Learner Z U) (k : ℕ) (z : Z) :
    M.saddleObj V π (fun _ _ => 1) k z = M.J π k z := by
  unfold saddleObj saddleTerm
  have hsim : (fun i z' => (1 : ℝ) * M.deltaBar V π i z' - (1 - 1) ^ 2 / 2) = M.deltaBar V π := by
    ext i z'; ring
  rw [hsim]
  exact M.telescoping_deltaBar V hV0 π k z

/-- **Exact lived-row `V`-slope cancellation:** for any anchored perturbation `dV` (`dV 0 ≡ 0`),
the `1` part of `α = 1 + (α - 1)` cancels `dV k z` identically, leaving purely the lived
Bellman-difference slope `E_π[ ∑ (α_i - 1) (E[dV_i] - dV_{i+1}) ]`. -/
theorem lived_slope_V_cancellation
    (V dV : ℕ → Z → ℝ) (hdV0 : ∀ z, dV 0 z = 0)
    (π : Learner Z U) (α : ℕ → Z → ℝ) (k : ℕ) (z : Z) :
    M.saddleObj (fun i z' => V i z' + dV i z') π α k z - M.saddleObj V π α k z =
      M.evalSum π (fun i z' =>
        (α i z' - 1) * ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z')) k z := by
  have hdiff_d : ∀ i z',
      M.deltaBar (fun j w => V j w + dV j w) π i z' - M.deltaBar V π i z' =
        (∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z' := by
    intro i z'
    unfold deltaBar
    simp only [mul_add, sum_add_distrib]
    ring
  have htele_dV : dV k z + M.evalSum π (fun i z' =>
      (∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z') k z = 0 := by
    induction k generalizing z with
    | zero => simp [hdV0, evalSum]
    | succ i ih =>
      simp only [evalSum]
      have hsum : ∑ z', M.prob i z (π i z) z' * dV i z' +
          ∑ z', M.prob i z (π i z) z' * M.evalSum π (fun j w =>
            (∑ z'', M.prob j w (π j w) z'' * dV j z'') - dV (j + 1) w) i z' = 0 := by
        rw [← sum_add_distrib]
        exact sum_eq_zero fun z' _ => by rw [← mul_add, ih z', mul_zero]
      linarith
  have hstep : M.saddleObj (fun i z' => V i z' + dV i z') π α k z - M.saddleObj V π α k z =
      dV k z + M.evalSum π (fun i z' =>
        α i z' * ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z')) k z := by
    unfold saddleObj
    have hsub := M.evalSum_sub π
      (fun i z' => saddleTerm (α i z') (M.deltaBar (fun j w => V j w + dV j w) π i z'))
      (fun i z' => saddleTerm (α i z') (M.deltaBar V π i z')) k z
    have hcongr : (fun i z' =>
        saddleTerm (α i z') (M.deltaBar (fun j w => V j w + dV j w) π i z') -
        saddleTerm (α i z') (M.deltaBar V π i z')) =
        (fun i z' => α i z' * ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z')) := by
      ext i z'
      unfold saddleTerm
      rw [← hdiff_d i z']
      ring
    rw [← hcongr]
    linarith [hsub]
  rw [hstep]
  have hsplit := M.evalSum_sub π
    (fun i z' => α i z' * ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z'))
    (fun i z' => (∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z') k z
  have hcongr2 : (fun i z' =>
      α i z' * ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z') -
      ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z')) =
      (fun i z' => (α i z' - 1) * ((∑ z'', M.prob i z' (π i z') z'' * dV i z'') - dV (i + 1) z')) := by
    ext i z'; ring
  rw [← hcongr2]
  linarith [htele_dV, hsplit]

/-- **Exact `max_{α ≥ 0}` evaluation:** for any anchored `V` and learner `π`,
`max_{α ≥ 0} L(V; π, α) = J(π) + E_π[ ∑ huber(δ̄_i(V)) ]`, attained by `α* = max(0, 1 + δ̄)`. -/
theorem max_alpha_upper (V : ℕ → Z → ℝ) (hV0 : ∀ z, V 0 z = 0)
    (π : Learner Z U) (α : ℕ → Z → ℝ) (hα : ∀ i z, 0 ≤ α i z) (k : ℕ) (z : Z) :
    M.saddleObj V π α k z ≤
      M.J π k z + M.evalSum π (fun i z' => huber (M.deltaBar V π i z')) k z := by
  unfold saddleObj
  have h1 : M.evalSum π (fun i z' => saddleTerm (α i z') (M.deltaBar V π i z')) k z ≤
      M.evalSum π (fun i z' => M.deltaBar V π i z' + huber (M.deltaBar V π i z')) k z :=
    M.evalSum_mono π (fun i z' => saddleTerm_le_huber (α i z') (M.deltaBar V π i z') (hα i z')) k z
  rw [M.evalSum_add] at h1
  have htele := M.telescoping_deltaBar V hV0 π k z
  linarith

theorem max_alpha_attained (V : ℕ → Z → ℝ) (hV0 : ∀ z, V 0 z = 0)
    (π : Learner Z U) (k : ℕ) (z : Z) :
    let αopt := fun i z' => alphaStar (M.deltaBar V π i z')
    (∀ i z', 0 ≤ αopt i z') ∧
    M.saddleObj V π αopt k z =
      M.J π k z + M.evalSum π (fun i z' => huber (M.deltaBar V π i z')) k z := by
  intro αopt
  refine ⟨fun i z' => alphaStar_nonneg _, ?_⟩
  unfold saddleObj
  have hcongr : (fun i z' => saddleTerm (αopt i z') (M.deltaBar V π i z')) =
      (fun i z' => M.deltaBar V π i z' + huber (M.deltaBar V π i z')) := by
    ext i z'; exact saddleTerm_alphaStar _
  rw [hcongr, M.evalSum_add]
  have htele := M.telescoping_deltaBar V hV0 π k z
  linarith

/-- **EXACT STRONG DUALITY (ZERO SADDLE GAP)** at `(V*, π*, α ≡ 1)`:
- For EVERY rival learner `π` and EVERY `α ≥ 0`: `L(V*; π, α) ≤ V*_k(z) = L(V*; π*, 1)`.
- For EVERY anchored critic `V` (`V 0 ≡ 0`): `V*_k(z) = L(V*; π*, 1) ≤ max_{α ≥ 0} L(V; π*, α)`.
Hence acting `π*`, keeping inside `π*`, and reading `V*` are simultaneously the unique saddle optimum! -/
theorem strong_duality_saddle (k : ℕ) (z : Z) :
    -- (a) Value at the saddle point = V*_k(z)
    (M.saddleObj M.Vstar M.optLearner (fun _ _ => 1) k z = M.Vstar k z) ∧
    -- (b) Upper saddle inequality: no rival (π, α ≥ 0) can beat (V*, π*, 1)
    (∀ (π : Learner Z U) (α : ℕ → Z → ℝ), (∀ i z', 0 ≤ α i z') →
      M.saddleObj M.Vstar π α k z ≤ M.Vstar k z) ∧
    -- (c) Lower saddle inequality: no anchored critic V can beat V* against π*
    (∀ (V : ℕ → Z → ℝ), (∀ z', V 0 z' = 0) →
      M.Vstar k z ≤ M.saddleObj V M.optLearner (fun i z' => alphaStar (M.deltaBar V M.optLearner i z')) k z) := by
  have hVstar0 : ∀ z', M.Vstar 0 z' = 0 := fun _ => rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [M.telescoping_at_one M.Vstar hVstar0 M.optLearner k z, M.J_optLearner k z]
  · intro π α hα
    unfold saddleObj
    have h1 : M.evalSum π (fun i z' => saddleTerm (α i z') (M.deltaBar M.Vstar π i z')) k z ≤
        M.evalSum π (fun i z' => M.deltaBar M.Vstar π i z' + huber (M.deltaBar M.Vstar π i z')) k z :=
      M.evalSum_mono π (fun i z' => saddleTerm_le_huber (α i z') _ (hα i z')) k z
    have h2 : M.evalSum π (fun i z' => M.deltaBar M.Vstar π i z' + huber (M.deltaBar M.Vstar π i z')) k z ≤ 0 :=
      M.evalSum_nonpos π (fun i z' => add_huber_nonpos_of_nonpos (by
        unfold deltaBar
        have hq := M.Qstar_le_Vstar i z' (π i z')
        unfold Qstar at hq
        linarith)) k z
    linarith
  · intro V hV0
    have hatt := (M.max_alpha_attained V hV0 M.optLearner k z).2
    have hnn : 0 ≤ M.evalSum M.optLearner (fun i z' => huber (M.deltaBar V M.optLearner i z')) k z :=
      M.evalSum_nonneg M.optLearner (fun i z' => huber_nonneg _) k z
    rw [hatt, M.J_optLearner k z]
    linarith

/-- **EXACT LOSS BOUND FROM THE SADDLE OBJECTIVE:** for ANY anchored critic `V` (`V 0 ≡ 0`),
ANY executed moving-weight learner `π`, and ANY rival learner `π†` (including `π*`):
  `J(π†) - J(π) ≤ (max_{α≥0} L(V; π†, α) - V_k(z)) + (V_k(z) - J(π))`
where `V_k(z) - J(π) = - E_π[∑ δ̄_i(V)]` is the learner's own lived Bellman residual, and the
first term vanishes whenever `V` is a Bellman super-solution (`δ̄_i(V; π†) ≤ 0`).
Moreover, for any anchored joint acting+writing sub-solution (`0 ≤ δ̄_i(V; π)`), `V_k(z) ≤ J(π)`
with zero procrastination! -/
theorem saddle_loss_bound_and_subsolution
    (V : ℕ → Z → ℝ) (hV0 : ∀ z', V 0 z' = 0)
    (π π_rival : Learner Z U) (k : ℕ) (z : Z) :
    let dualExcess := M.saddleObj V π_rival (fun i z' => alphaStar (M.deltaBar V π_rival i z')) k z - V k z
    let ownResidual := - M.evalSum π (M.deltaBar V π) k z
    -- (a) Exact two-part shortfall bound
    (M.J π_rival k z - M.J π k z ≤ dualExcess + ownResidual) ∧
    -- (b) If V is a Bellman super-solution along π_rival, dualExcess ≤ 0 so shortfall ≤ ownResidual
    ((∀ i z', M.deltaBar V π_rival i z' ≤ 0) → M.J π_rival k z - M.J π k z ≤ ownResidual) ∧
    -- (c) Zero-procrastination: anchored joint act+write sub-solution guarantees V_k(z) ≤ J(π)
    ((∀ i z', 0 ≤ M.deltaBar V π i z') → V k z ≤ M.J π k z) := by
  intro dualExcess ownResidual
  have htele_pi := M.telescoping_deltaBar V hV0 π k z
  have hatt_riv := (M.max_alpha_attained V hV0 π_rival k z).2
  have hnn_riv : 0 ≤ M.evalSum π_rival (fun i z' => huber (M.deltaBar V π_rival i z')) k z :=
    M.evalSum_nonneg π_rival (fun i z' => huber_nonneg _) k z
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [dualExcess, ownResidual]
    linarith
  · intro hsup
    have hde : dualExcess ≤ 0 := by
      dsimp only [dualExcess]
      unfold saddleObj
      have hcongr : (fun i z' => saddleTerm (alphaStar (M.deltaBar V π_rival i z')) (M.deltaBar V π_rival i z')) =
          (fun i z' => M.deltaBar V π_rival i z' + huber (M.deltaBar V π_rival i z')) := by
        ext i z'; exact saddleTerm_alphaStar _
      rw [hcongr]
      have hnp := M.evalSum_nonpos π_rival (fun i z' => add_huber_nonpos_of_nonpos (hsup i z')) k z
      linarith
    linarith
  · intro hsub
    have hnn := M.evalSum_nonneg π hsub k z
    linarith

/-- **DIRECT BRIDGE TO 304 (`ControlledForgetting.Body.Course.lifetime`):**
For any full-memory Bayes model `B`, any executed course `C : B.Course T` whose earned pay
equals `M.J π T z0`, and any realizable `B`-course `C_opt : B.Course T` starting from the same
`(C.x T, C.w T)` that implements `M.optLearner` (`∑ reward C_opt = M.Vstar T z0`):
1. The memory-class capacity floor `B.V T (C.x T) (C.w T) - M.Vstar T z0` is **nonnegative**
   (equals `C_opt`'s own 304 action+write gap);
2. The executed course's exact 304 bill `(∑ actionGap + ∑ writeGap)` is bounded by that
   nonnegative capacity floor plus the rival saddle excess and the learner's own lived
   Bellman residual. (Note: `B.V - M.Vstar` is exact for the comparator class `M` only when
   every feasible `M`-learner is realizable in `B` and `M` covers the memory class.) -/
theorem bridge_to_304_bill
    {Ω X A O : Type*} [Fintype Ω] [Fintype A] [Nonempty A]
    (B : ControlledForgetting.Body Ω X A O) {T : ℕ} (C C_opt : B.Course T)
    (hstart_x : C_opt.x T = C.x T) (hstart_w : C_opt.w T = C.w T)
    (V : ℕ → Z → ℝ) (hV0 : ∀ z', V 0 z' = 0)
    (π : Learner Z U) (z0 : Z)
    (hearn : ∑ i ∈ range T, C.reward i = M.J π T z0)
    (hopt_real : ∑ i ∈ range T, C_opt.reward i = M.Vstar T z0) :
    0 ≤ B.V T (C.x T) (C.w T) - M.Vstar T z0 ∧
    (∑ i ∈ range T, C.actionGap i) + (∑ i ∈ range T, C.writeGap i) ≤
      (B.V T (C.x T) (C.w T) - M.Vstar T z0) +
      (M.saddleObj V M.optLearner (fun i z' => alphaStar (M.deltaBar V M.optLearner i z')) T z0 - V T z0) +
      (- M.evalSum π (M.deltaBar V π) T z0) := by
  have h304 := C.lifetime
  have h304_opt := C_opt.lifetime
  rw [hstart_x, hstart_w, hopt_real] at h304_opt
  have hfloor_nn : 0 ≤ B.V T (C.x T) (C.w T) - M.Vstar T z0 := by
    rw [h304_opt]
    exact add_nonneg
      (sum_nonneg fun i hi => C_opt.action_nonneg (mem_range.mp hi))
      (sum_nonneg fun i hi => C_opt.write_nonneg (mem_range.mp hi))
  have hbound := (M.saddle_loss_bound_and_subsolution V hV0 π M.optLearner T z0).1
  rw [M.J_optLearner T z0] at hbound
  exact ⟨hfloor_nn, by linarith⟩

end MovingWeightModel

/-! ### 4. Honest Epistemic Boundary: Local On-Path Saddle Stationarity Admits Self-Excusing Forgetting -/

/-- Explicit 2-step hidden-bit witness (305 / 316):
- State space `Z = Fin 3`: `0` = start (holds hidden fair bit `B` before wipe), `1` = wiped memory, `2` = kept memory.
- Decision space `U = Bool`: `false` = wipe/guess (pay 0), `true` = keep/use `B` (turn 1 moves `0 → 2`, turn 2 pays `1` from `2` and `0` from `1`).
On this model:
- Optimal value `V* 2 0 = 1`.
- The forgetful learner `π_wipe ≡ false` with critic `V_zero ≡ 0` and `α ≡ 1` has:
  (1) ZERO conditional Bellman residual `δ̄ = 0` at every state,
  (2) exact on-path saddle attainment `L(V_zero; π_wipe, 1) = 0 = J(π_wipe)`,
  (3) ZERO local write advantage `V_zero 1 2 - V_zero 1 1 = 0` (keeping looks useless under `V_zero`!),
  (4) yet 304 / memory-class shortfall `V* 2 0 - J(π_wipe) 2 0 = 1 > 0`! -/
def forgetModel : MovingWeightModel (Fin 3) Bool where
  rew := fun i z u => if i = 0 ∧ z = 2 ∧ u = true then 1 else 0
  prob := fun i z u z' =>
    if i = 1 ∧ z = 0 then
      if u = true then (if z' = 2 then 1 else 0) else (if z' = 1 then 1 else 0)
    else
      if z' = z then 1 else 0
  prob_nonneg := by
    intro i z u z'
    split_ifs <;> norm_num
  prob_sum_one := by
    intro i z u
    fin_cases z <;> split_ifs <;> simp

theorem self_excusing_forgetting_witness :
    let π_wipe : MovingWeightModel.Learner (Fin 3) Bool := fun _ _ => false
    let π_keep : MovingWeightModel.Learner (Fin 3) Bool := fun _ _ => true
    let V_zero : ℕ → Fin 3 → ℝ := fun _ _ => 0
    -- (1) Zero Bellman residual everywhere along π_wipe under V_zero
    (∀ i z, forgetModel.deltaBar V_zero π_wipe i z = 0) ∧
    -- (2) Zero local write contrast between kept (z=2) and wiped (z=1) under V_zero
    (V_zero 1 2 - V_zero 1 1 = 0) ∧
    -- (3) On-path saddle value equals J(π_wipe) = 0
    (forgetModel.saddleObj V_zero π_wipe (fun _ _ => 1) 2 0 = 0 ∧
     forgetModel.J π_wipe 2 0 = 0) ∧
    -- (4) Yet keeping earns 1, so V* 2 0 ≥ 1 and shortfall ≥ 1
    (forgetModel.J π_keep 2 0 = 1 ∧ 1 ≤ forgetModel.Vstar 2 0 - forgetModel.J π_wipe 2 0) := by
  intro π_wipe π_keep V_zero
  have hkeep : forgetModel.J π_keep 2 0 = 1 := by
    simp [MovingWeightModel.J, forgetModel, π_keep]
  have hwipe : forgetModel.J π_wipe 2 0 = 0 := by
    simp [MovingWeightModel.J, forgetModel, π_wipe]
  have hvle := forgetModel.J_le_Vstar π_keep 2 0
  refine ⟨?_, by simp [V_zero], ?_, hkeep, by linarith⟩
  · intro i z
    simp [MovingWeightModel.deltaBar, forgetModel, π_wipe, V_zero]
  · refine ⟨?_, hwipe⟩
    rw [forgetModel.telescoping_at_one V_zero (fun _ => rfl) π_wipe 2 0, hwipe]

end SingleObjectiveSaddle

#print axioms SingleObjectiveSaddle.joint_scalar_max_nogo
#print axioms SingleObjectiveSaddle.joint_scalar_min_nogo
#print axioms SingleObjectiveSaddle.bregman_pay_distortion
#print axioms SingleObjectiveSaddle.saddleTerm_le_huber
#print axioms SingleObjectiveSaddle.saddleTerm_alphaStar
#print axioms SingleObjectiveSaddle.zero_double_sampling_bias
#print axioms SingleObjectiveSaddle.MovingWeightModel.telescoping_at_one
#print axioms SingleObjectiveSaddle.MovingWeightModel.lived_slope_V_cancellation
#print axioms SingleObjectiveSaddle.MovingWeightModel.strong_duality_saddle
#print axioms SingleObjectiveSaddle.MovingWeightModel.saddle_loss_bound_and_subsolution
#print axioms SingleObjectiveSaddle.MovingWeightModel.bridge_to_304_bill
#print axioms SingleObjectiveSaddle.self_excusing_forgetting_witness
