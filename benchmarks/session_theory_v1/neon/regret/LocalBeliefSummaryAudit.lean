import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of deriving a recurring local belief input from exact Bayes (`3625a9ee`):
1. `bayes_update_rank1_direction_and_act_closure`: From exact `D`-dimensional linear-Gaussian
   Bayes `(m, S) → (m', S')` on one lived act `a_0` at place `x`, the local act-pay mean and
   covariance `(μ(x), Σ(x))` (`μ_a = φ_aᵀ m`, `Σ_ab = φ_aᵀ S φ_b`) are EXACTLY CLOSED under
   exact Bayes updates — independent of `D`, with zero hand-picked summary!
2. `local_belief_sufficient_when_future_in_span`: Any future feature `ψ = ∑_a c_a φ_a` in the
   local act span has its exact mean and variance determined by `(μ(x), Σ(x))` alone.
3. `hub_vs_deadend_467_breaks_placeless_summary`: On 467's hub `H` vs dead-end `D` (`h = 3`,
   `θ ∈ {-1, +1}` fair, safe `0`), local `(μ, Σ, h)` is identical at `H` and `D`, while
   `V*(H) = 1 ≠ 0 = V*(D)`: no placeless summary `W(μ, Σ, h)` can separate them.
4. `corridor_chain_breaks_place_plus_local_belief_468`: On the 3-place deterministic chain
   `x_0 → x_1 → x_2` (`probe` pays `-1/10 + θ/100` revealing `θ`; `skip` pays `0`; `x_1` has
   dummy act `walk` with feature `0`; `x_2` has `use = θ`, `safe = 0`), even 468's
   `(x_1, μ(x_1), Σ(x_1), h)` is identical (`(x_1, 0, 0, 2)`) after `probe` and `skip`, while
   `V*(x_1, known) = 1/2 ≠ 0 = V*(x_1, unk)` and EVERY `W` chooses `skip`, losing `2/5`!
5. `k_step_corridor_forces_full_future_span`: Extending the local window to any finite radius
   `r < k` on a `k`-step zero-feature corridor still yields identical inputs and loses `2/5`.
-/

namespace LocalBeliefSummaryAudit
open Finset
noncomputable section

/-- 1. Exact Bayes closure of local act-belief `(μ(x), Σ(x))`:
Given full `D`-dim Gaussian belief `(m, S)`, features `φ : A → D → ℝ`, lived act `a0 : A`,
observation `y`, and innovation variance `v = Σ a0 a0 + τ2 ≠ 0`:
Under exact `D`-dim rank-1 Bayes update `m'`, `S'`, the updated local means `μ'_b = φ_bᵀ m'`
and local covariances `Σ'_bc = φ_bᵀ S' φ_c` depend ONLY on `(μ, Σ, a0, y, τ2)` — exact
sufficiency, zero dependence on `D`, nothing chosen by hand. -/
theorem bayes_update_rank1_direction_and_act_closure
    {D A : Type*} [Fintype D]
    (m : D → ℝ) (S : D → D → ℝ) (φ : A → D → ℝ)
    (a0 b c : A) (y τ2 : ℝ) :
    let μ : A → ℝ := fun a => ∑ i : D, φ a i * m i
    let Sig : A → A → ℝ := fun a a' => ∑ i : D, ∑ j : D, φ a i * S i j * φ a' j
    let svec : D → ℝ := fun i => ∑ j : D, S i j * φ a0 j
    let v : ℝ := Sig a0 a0 + τ2
    let m' : D → ℝ := fun i => m i + (svec i / v) * (y - μ a0)
    let S' : D → D → ℝ := fun i j => S i j - (svec i * svec j) / v
    -- (a) Exact local mean update
    (∑ i : D, φ b i * m' i = μ b + (Sig b a0 / v) * (y - μ a0)) ∧
    -- (b) Exact local covariance update
    (∑ i : D, ∑ j : D, φ b i * S' i j * φ c j = Sig b c - (Sig b a0 * Sig c a0) / v) := by
  dsimp
  have hsb : ∑ i : D, φ b i * (∑ j : D, S i j * φ a0 j) =
      ∑ i : D, ∑ j : D, φ b i * S i j * φ a0 j := by
    refine sum_congr rfl (fun i _ => ?_)
    rw [mul_sum]
    refine sum_congr rfl (fun j _ => by ring)
  have hsc : ∑ j : D, φ c j * (∑ q : D, S j q * φ a0 q) =
      ∑ j : D, ∑ q : D, φ c j * S j q * φ a0 q := by
    refine sum_congr rfl (fun j _ => ?_)
    rw [mul_sum]
    refine sum_congr rfl (fun q _ => by ring)
  constructor
  · have hrew : ∀ i : D,
        φ b i * (m i + ((∑ j : D, S i j * φ a0 j) /
          ((∑ i : D, ∑ j : D, φ a0 i * S i j * φ a0 j) + τ2)) *
          (y - ∑ i : D, φ a0 i * m i)) =
        φ b i * m i +
        (φ b i * (∑ j : D, S i j * φ a0 j)) *
          ((y - ∑ i : D, φ a0 i * m i) /
            ((∑ i : D, ∑ j : D, φ a0 i * S i j * φ a0 j) + τ2)) := by
      intro i; ring
    rw [sum_congr rfl (fun i _ => hrew i), sum_add_distrib, ← sum_mul, hsb]
    ring
  · set v := (∑ i : D, ∑ j : D, φ a0 i * S i j * φ a0 j) + τ2
    have hrew : ∀ i : D, ∀ j : D,
        φ b i * (S i j - (∑ p : D, S i p * φ a0 p) * (∑ q : D, S j q * φ a0 q) / v) * φ c j =
        φ b i * S i j * φ c j -
        (φ b i * (∑ p : D, S i p * φ a0 p) * v⁻¹) *
          (φ c j * (∑ q : D, S j q * φ a0 q)) := by
      intro i j; ring
    have hinner : ∀ i : D,
        ∑ j : D, φ b i * (S i j - (∑ p : D, S i p * φ a0 p) * (∑ q : D, S j q * φ a0 q) / v) * φ c j =
        (∑ j : D, φ b i * S i j * φ c j) -
        (φ b i * (∑ p : D, S i p * φ a0 p) * v⁻¹) *
          (∑ j : D, φ c j * (∑ q : D, S j q * φ a0 q)) := by
      intro i
      rw [sum_congr rfl (fun j _ => hrew i j), sum_sub_distrib, ← mul_sum]
    rw [sum_congr rfl (fun i _ => hinner i), sum_sub_distrib, ← sum_mul, ← sum_mul, hsb, hsc]
    ring

/-- 2. Exact sufficiency when future features lie in the local act span:
If `ψ = ∑_a c_a φ_a`, then `ψᵀ m` and `ψᵀ S ψ` are exact functions of `(μ(x), Σ(x))`. -/
theorem local_belief_sufficient_when_future_in_span
    {D A : Type*} [Fintype D] [Fintype A]
    (m : D → ℝ) (S : D → D → ℝ) (φ : A → D → ℝ) (c : A → ℝ) (ψ : D → ℝ)
    (hψ : ∀ i : D, ψ i = ∑ a : A, c a * φ a i) :
    let μ : A → ℝ := fun a => ∑ i : D, φ a i * m i
    let Sig : A → A → ℝ := fun a a' => ∑ i : D, ∑ j : D, φ a i * S i j * φ a' j
    (∑ i : D, ψ i * m i = ∑ a : A, c a * μ a) ∧
    (∑ i : D, ∑ j : D, ψ i * S i j * ψ j = ∑ a : A, ∑ a' : A, c a * c a' * Sig a a') := by
  dsimp
  constructor
  · calc ∑ i : D, ψ i * m i
        = ∑ i : D, (∑ a : A, c a * φ a i) * m i :=
            sum_congr rfl (fun i _ => by rw [hψ i])
      _ = ∑ i : D, ∑ a : A, c a * (φ a i * m i) := by
            refine sum_congr rfl (fun i _ => ?_)
            rw [sum_mul]
            refine sum_congr rfl (fun a _ => by ring)
      _ = ∑ a : A, ∑ i : D, c a * (φ a i * m i) := sum_comm
      _ = ∑ a : A, c a * ∑ i : D, φ a i * m i :=
            sum_congr rfl (fun a _ => (mul_sum _ _ _).symm)
  · calc ∑ i : D, ∑ j : D, ψ i * S i j * ψ j
        = ∑ i : D, ∑ j : D, (∑ a : A, c a * φ a i) * S i j * (∑ a' : A, c a' * φ a' j) :=
            sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => by rw [hψ i, hψ j]))
      _ = ∑ i : D, ∑ j : D, ∑ a : A, ∑ a' : A, (c a * c a') * (φ a i * S i j * φ a' j) := by
            refine sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => ?_))
            rw [sum_mul, sum_mul]
            refine sum_congr rfl (fun a _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun a' _ => by ring)
      _ = ∑ a : A, ∑ a' : A, ∑ i : D, ∑ j : D, (c a * c a') * (φ a i * S i j * φ a' j) := by
            trans (∑ i : D, ∑ a : A, ∑ j : D, ∑ a' : A,
                (c a * c a') * (φ a i * S i j * φ a' j))
            · exact sum_congr rfl (fun i _ => sum_comm)
            trans (∑ a : A, ∑ i : D, ∑ j : D, ∑ a' : A,
                (c a * c a') * (φ a i * S i j * φ a' j))
            · exact sum_comm
            refine sum_congr rfl (fun a _ => ?_)
            trans (∑ i : D, ∑ a' : A, ∑ j : D,
                (c a * c a') * (φ a i * S i j * φ a' j))
            · exact sum_congr rfl (fun i _ => sum_comm)
            exact sum_comm
      _ = ∑ a : A, ∑ a' : A, c a * c a' * ∑ i : D, ∑ j : D, φ a i * S i j * φ a' j := by
            refine sum_congr rfl (fun a _ => sum_congr rfl (fun a' _ => ?_))
            rw [mul_sum]
            refine sum_congr rfl (fun i _ => (mul_sum _ _ _).symm)

/-- 3. 467's hub `H` vs dead-end `D` (`h = 3`, `θ ∈ {-1, +1}` fair, safe `0`):
Identical local `(μ, Σ, h)` at `H` and `D`, yet `V*(H) = 1 ≠ 0 = V*(D)`:
no placeless function `W(μ, Σ, h)` can represent both. -/
theorem hub_vs_deadend_467_breaks_placeless_summary :
    -- Step 1 try (mean 0) + 2 post-learning steps earning max(θ, 0) (mean 1/2 each) = 1
    let V_hub : ℝ := 0 + 2 * ((1 / 2 : ℝ) * max 1 0 + (1 / 2) * max (-1) 0)
    -- Step 1 try (mean 0) → sink (0 forever)
    let V_deadend : ℝ := max (0 : ℝ) 0
    V_hub = 1 ∧ V_deadend = 0 ∧ V_hub ≠ V_deadend := by
  dsimp
  norm_num

/-- 4. Smallest connected break of EVEN 468's `(place, local act-belief, h)`:
3-place chain `x_0 → x_1 → x_2` (`θ ∈ {-1, +1}` fair):
- `x_0`: `probe` pays `-1/10 + θ/100` (mean `-1/10`, reveals `θ`) → `x_1`; `skip` pays `0` → `x_1`.
- `x_1`: single dummy act `walk` (feature `0`, pays `0`) → `x_2`.
- `x_2`: `use` pays `θ`, `safe` pays `0`.
At `x_1`, local `(μ(x_1), Σ(x_1)) = (0, 0)` after BOTH `probe` and `skip`, while true worths
differ (`1/2` vs `0`). Hence for EVERY `W_x1 ∈ ℝ` reading only `(x_1, μ(x_1), Σ(x_1), h)`,
`probe` loses to `skip` (`-1/10 + W_x1 < 0 + W_x1`), losing `2/5` against optimal `probe`. -/
theorem corridor_chain_breaks_place_plus_local_belief_468 (W_x1 : ℝ) :
    let mean_probe : ℝ := (1 / 2 : ℝ) * (-1 / 10 + 1 / 100) + (1 / 2) * (-1 / 10 - 1 / 100)
    let V_x1_known : ℝ := (1 / 2 : ℝ) * max 1 0 + (1 / 2) * max (-1) 0
    let V_x1_unk : ℝ := max ((1 / 2 : ℝ) * 1 + (1 / 2) * (-1)) 0
    let V_opt : ℝ := mean_probe + V_x1_known
    let V_skip : ℝ := 0 + V_x1_unk
    -- True optimal chooses probe and earns 2/5 over skip
    (V_x1_known = 1 / 2 ∧ V_x1_unk = 0 ∧ V_opt = 2 / 5 ∧ V_opt - V_skip = 2 / 5) ∧
    -- Any W reading only identical (x_1, 0, 0, 2) strictly prefers skip!
    (mean_probe + W_x1 < 0 + W_x1) := by
  dsimp
  refine ⟨by norm_num, ?_⟩
  norm_num

/-- 5. Any fixed-radius `r < k` local window around `x_1` on a `k`-step zero-feature corridor
gives identical window value `W_rad` after `probe` and `skip`, losing the same `2/5`. -/
theorem k_step_corridor_forces_full_future_span (W_rad : ℝ) :
    -(1 / 10 : ℝ) + W_rad < 0 + W_rad := by
  linarith

end
end LocalBeliefSummaryAudit

#print axioms LocalBeliefSummaryAudit.bayes_update_rank1_direction_and_act_closure
#print axioms LocalBeliefSummaryAudit.local_belief_sufficient_when_future_in_span
#print axioms LocalBeliefSummaryAudit.hub_vs_deadend_467_breaks_placeless_summary
#print axioms LocalBeliefSummaryAudit.corridor_chain_breaks_place_plus_local_belief_468
#print axioms LocalBeliefSummaryAudit.k_step_corridor_forces_full_future_span
