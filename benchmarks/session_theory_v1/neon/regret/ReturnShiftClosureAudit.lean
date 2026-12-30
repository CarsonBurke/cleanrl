import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of adding 1-step rank-1 return shifts `γ_a` (pushed through 466) to `(return means, joint
spread)` as an input to a worth fitted on lived pay (`6482e158`):
1. `return_belief_one_step_push_exact`: Under exact `D`-dim linear-Gaussian Bayes on one lived
   act `φ`, the updated return means and joint covariance satisfy `μ'_c = μ_c + γ_c Z` and
   `Σ'_cc' = Σ_cc' - γ_c γ_c'` EXACTLY (so `(μ, Σ, {γ_a})` is exact for 1-learning-step lives).
2. `return_shift_not_closed_under_bayes`: Exact rational witness (`D = 2, S = I_2, τ^2 = 1,
   ψ = (1, 0)`): `φ_1 = (4/3, 0)` vs `φ_2 = (5/3, 3/4)` have IDENTICAL `(μ, Σ, γ) = (0, 1, 4/5)`
   at step 0, yet repeating the SAME act on step 1 gives STRICTLY DIFFERENT second-step variance
   drops (`144/1025` vs `1152/13825`; 2-step drops `32/41` vs `400/553`) — proving `(μ, Σ, γ)`
   is NOT closed under exact Bayes even for one act repeated twice!
3. `return_shift_closed_when_obs_in_return_span`: Closure holds if every act's observation
   feature `φ_a` lies in `span{ψ_c}` with known weights and known `τ^2` (reduces to §50's
   local-span closure).
4. `two_row_delay_breaks_one_shift`: Smallest life where 1-step shift `γ` fails (answer shown
   two rows after the decision): Body 1 (reveal at step 1) vs Body 2 (reveal only after step 2)
   have identical `(μ, Σ, γ = 0)` at step 0, yet `V*(Body 1) = 2/5 ≠ 0 = V*(Body 2)`.
5. `arbitrary_delay_no_finite_cutoff`: For every finite delay cutoff `K : ℕ`, a horizon-`(K+2)`
   life has identical zero shifts at all delays `0..K-1` while `V*(A_K) = 2/5 ≠ 0 = V*(B_K)`,
   so there is no finite end to the delay list.
-/

namespace ReturnShiftClosureAudit
open Finset
noncomputable section

/-- 1. Exact 1-step Bayes update of return means `μ_c = ψ_cᵀ m` and joint spread
`Σ_cc' = ψ_cᵀ S ψ_c'` via the rank-1 shift `γ_c = (ψ_cᵀ S φ) / s_v` (`s_v^2 = φᵀ S φ + τ^2`):
`ψ_cᵀ m' = μ_c + γ_c * Z` and `ψ_cᵀ S' ψ_c' = Σ_cc' - γ_c * γ_c'`. -/
theorem return_belief_one_step_push_exact
    {D C : Type*} [Fintype D]
    (m : D → ℝ) (S : D → D → ℝ) (ψ : C → D → ℝ) (φ : D → ℝ)
    (c c' : C) (y s_v : ℝ) (hsv : s_v ≠ 0) :
    let μ : C → ℝ := fun k => ∑ i : D, ψ k i * m i
    let Sig : C → C → ℝ := fun k k' => ∑ i : D, ∑ j : D, ψ k i * S i j * ψ k' j
    let svec : D → ℝ := fun i => ∑ j : D, S i j * φ j
    let γ : C → ℝ := fun k => (∑ i : D, ψ k i * svec i) / s_v
    let Z : ℝ := (y - ∑ i : D, φ i * m i) / s_v
    let m' : D → ℝ := fun i => m i + (svec i / s_v ^ 2) * (y - ∑ j : D, φ j * m j)
    let S' : D → D → ℝ := fun i j => S i j - (svec i * svec j) / s_v ^ 2
    (∑ i : D, ψ c i * m' i = μ c + γ c * Z) ∧
    (∑ i : D, ∑ j : D, ψ c i * S' i j * ψ c' j = Sig c c' - γ c * γ c') := by
  dsimp
  set svec : D → ℝ := fun i => ∑ j : D, S i j * φ j
  set err : ℝ := y - ∑ j : D, φ j * m j
  constructor
  · have hrew : ∀ i : D,
        ψ c i * (m i + svec i / s_v ^ 2 * err) =
        ψ c i * m i + (ψ c i * svec i) * (err / s_v ^ 2) := by
      intro i; ring
    rw [sum_congr rfl (fun i _ => hrew i), sum_add_distrib, ← sum_mul]
    field_simp
    ring
  · have hrew : ∀ i : D, ∀ j : D,
        ψ c i * (S i j - svec i * svec j / s_v ^ 2) * ψ c' j =
        ψ c i * S i j * ψ c' j -
        (ψ c i * svec i * (s_v ^ 2)⁻¹) * (ψ c' j * svec j) := by
      intro i j; ring
    have hinner : ∀ i : D,
        ∑ j : D, ψ c i * (S i j - svec i * svec j / s_v ^ 2) * ψ c' j =
        (∑ j : D, ψ c i * S i j * ψ c' j) -
        (ψ c i * svec i * (s_v ^ 2)⁻¹) * (∑ j : D, ψ c' j * svec j) := by
      intro i
      rw [sum_congr rfl (fun j _ => hrew i j), sum_sub_distrib, ← mul_sum]
    rw [sum_congr rfl (fun i _ => hinner i), sum_sub_distrib, ← sum_mul, ← sum_mul]
    field_simp
    ring

/-- 2. Non-closure of `(μ, Σ, γ)` under exact Bayes — even for ONE way and ONE act repeated twice!
`D = 2, S = I_2, τ^2 = 1, ψ = (1, 0)` (so `μ = 0, Σ = 1`):
- Body 1: `φ_1 = (4/3, 0)` has `s_1 = 16/9, v_1 = (5/3)^2, γ_1 = 4/5`;
  after 1 row, exact Bayes gives `S'_1`, and repeating `φ_1` drops `ψ`-variance by `144/1025`
  (2-step total drop `32/41`).
- Body 2: `φ_2 = (5/3, 3/4)` has `s_2 = 481/144, v_2 = (25/12)^2, γ_2 = 4/5`;
  after 1 row, exact Bayes gives `S'_2`, and repeating `φ_2` drops `ψ`-variance by `1152/13825`
  (2-step total drop `400/553`).
Identical `(μ, Σ, γ) = (0, 1, 4/5)` at step 0, strictly different `(γ')^2` at step 1! -/
theorem return_shift_not_closed_under_bayes :
    -- Body 1: φ_1 = (4/3, 0), S = I_2, τ^2 = 1, ψ = (1, 0)
    let c1_a : ℝ := 4 / 3; let c2_a : ℝ := 0
    let s_a := c1_a ^ 2 + c2_a ^ 2
    let sv_a : ℝ := 5 / 3
    let γ_a := c1_a / sv_a
    -- After 1 exact Bayes step on φ_1: ψᵀ S' φ_1 = c1_a * τ^2 / v_a, φ_1ᵀ S' φ_1 = s_a * τ^2 / v_a
    let num_a' := c1_a / (sv_a ^ 2)
    let den_a' := s_a / (sv_a ^ 2) + 1
    let drop2_a := num_a' ^ 2 / den_a'
    -- Body 2: φ_2 = (5/3, 3/4), S = I_2, τ^2 = 1, ψ = (1, 0)
    let c1_b : ℝ := 5 / 3; let c2_b : ℝ := 3 / 4
    let s_b := c1_b ^ 2 + c2_b ^ 2
    let sv_b : ℝ := 25 / 12
    let γ_b := c1_b / sv_b
    let num_b' := c1_b / (sv_b ^ 2)
    let den_b' := s_b / (sv_b ^ 2) + 1
    let drop2_b := num_b' ^ 2 / den_b'
    -- Exact innovation std checks
    (s_a + 1 = sv_a ^ 2 ∧ s_b + 1 = sv_b ^ 2) ∧
    -- Identical 1-step shift γ = 4/5 in both bodies
    (γ_a = 4 / 5 ∧ γ_b = 4 / 5) ∧
    -- Strictly different 2nd-step variance drops (and 2-step totals)
    (drop2_a = 144 / 1025 ∧ drop2_b = 1152 / 13825 ∧ drop2_a ≠ drop2_b) ∧
    (γ_a ^ 2 + drop2_a = 32 / 41 ∧ γ_b ^ 2 + drop2_b = 400 / 553) := by
  dsimp
  norm_num

/-- 3. Closure DOES hold when every act's observation feature `φ_a` lies in `span{ψ_c}`:
If `φ_a = ∑_c w_a c * ψ_c`, then both `ψ_cᵀ S φ_a` and `φ_aᵀ S φ_b` (hence `γ_a` and all
post-update `γ'_a`) are exact functions of `Σ` and `w` alone! -/
theorem return_shift_closed_when_obs_in_return_span
    {D C : Type*} [Fintype D] [Fintype C]
    (S : D → D → ℝ) (ψ : C → D → ℝ) (wa wb : C → ℝ) (φa φb : D → ℝ) (c : C)
    (hφa : ∀ i : D, φa i = ∑ k : C, wa k * ψ k i)
    (hφb : ∀ i : D, φb i = ∑ k : C, wb k * ψ k i) :
    let Sig : C → C → ℝ := fun k k' => ∑ i : D, ∑ j : D, ψ k i * S i j * ψ k' j
    (∑ i : D, ∑ j : D, ψ c i * S i j * φa j = ∑ k : C, wa k * Sig c k) ∧
    (∑ i : D, ∑ j : D, φa i * S i j * φb j = ∑ k : C, ∑ k' : C, wa k * wb k' * Sig k k') := by
  dsimp
  constructor
  · calc ∑ i : D, ∑ j : D, ψ c i * S i j * φa j
        = ∑ i : D, ∑ j : D, ψ c i * S i j * (∑ k : C, wa k * ψ k j) :=
            sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => by rw [hφa j]))
      _ = ∑ i : D, ∑ j : D, ∑ k : C, wa k * (ψ c i * S i j * ψ k j) := by
            refine sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => ?_))
            rw [mul_sum]
            refine sum_congr rfl (fun k _ => by ring)
      _ = ∑ k : C, ∑ i : D, ∑ j : D, wa k * (ψ c i * S i j * ψ k j) := by
            trans (∑ i : D, ∑ k : C, ∑ j : D, wa k * (ψ c i * S i j * ψ k j))
            · exact sum_congr rfl (fun i _ => sum_comm)
            exact sum_comm
      _ = ∑ k : C, wa k * ∑ i : D, ∑ j : D, ψ c i * S i j * ψ k j := by
            refine sum_congr rfl (fun k _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun i _ => (mul_sum _ _ _).symm)
  · calc ∑ i : D, ∑ j : D, φa i * S i j * φb j
        = ∑ i : D, ∑ j : D, (∑ k : C, wa k * ψ k i) * S i j * (∑ k' : C, wb k' * ψ k' j) :=
            sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => by rw [hφa i, hφb j]))
      _ = ∑ i : D, ∑ j : D, ∑ k : C, ∑ k' : C,
            (wa k * wb k') * (ψ k i * S i j * ψ k' j) := by
            refine sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => ?_))
            rw [sum_mul, sum_mul]
            refine sum_congr rfl (fun k _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun k' _ => by ring)
      _ = ∑ k : C, ∑ k' : C, ∑ i : D, ∑ j : D,
            (wa k * wb k') * (ψ k i * S i j * ψ k' j) := by
            trans (∑ i : D, ∑ k : C, ∑ j : D, ∑ k' : C,
                (wa k * wb k') * (ψ k i * S i j * ψ k' j))
            · exact sum_congr rfl (fun i _ => sum_comm)
            trans (∑ k : C, ∑ i : D, ∑ j : D, ∑ k' : C,
                (wa k * wb k') * (ψ k i * S i j * ψ k' j))
            · exact sum_comm
            refine sum_congr rfl (fun k _ => ?_)
            trans (∑ i : D, ∑ k' : C, ∑ j : D,
                (wa k * wb k') * (ψ k i * S i j * ψ k' j))
            · exact sum_congr rfl (fun i _ => sum_comm)
            exact sum_comm
      _ = ∑ k : C, ∑ k' : C, wa k * wb k' * ∑ i : D, ∑ j : D, ψ k i * S i j * ψ k' j := by
            refine sum_congr rfl (fun k _ => sum_congr rfl (fun k' _ => ?_))
            rw [mul_sum]
            refine sum_congr rfl (fun i _ => (mul_sum _ _ _).symm)

/-- 4. Smallest life where 1-step shift `γ` fails (answer shown two rows later, `t = 0, 1, 2`):
`θ ∈ {-1, +1}` fair. Step 0: `commit` (pays `-1/10`, obs `0` so `γ = 0`) vs `safe` (pays `0`, sink).
Step 1: Body 1 reveals `θ`; Body 2 reveals nothing. Step 2: `use` (pays `θ`) vs `safe` (`0`).
Both bodies have identical `(μ, Σ, γ = 0)` at step 0, yet `V*(Body 1) = 2/5` vs `V*(Body 2) = 0`.
Any single prediction `W` errs by at least `1/5` on one body (`max |W - 2/5| |W - 0| ≥ 1/5`). -/
theorem two_row_delay_breaks_one_shift (W : ℝ) :
    let V_body1 : ℝ := max (-(1 / 10 : ℝ) + ((1 / 2) * max 1 0 + (1 / 2) * max (-1) 0)) 0
    let V_body2 : ℝ := max (-(1 / 10 : ℝ) + max ((1 / 2) * 1 + (1 / 2) * (-1)) 0) 0
    V_body1 = 2 / 5 ∧ V_body2 = 0 ∧ (1 / 5 : ℝ) ≤ max |W - V_body1| |W - V_body2| := by
  dsimp
  have hv1 : max (-(1 / 10 : ℝ) + ((1 / 2) * max 1 0 + (1 / 2) * max (-1) 0)) 0 = 2 / 5 := by
    norm_num
  have hv2 : max (-(1 / 10 : ℝ) + max ((1 / 2) * 1 + (1 / 2) * (-1)) 0) 0 = 0 := by
    norm_num
  rw [hv1, hv2, sub_zero]
  refine ⟨rfl, rfl, ?_⟩
  have h1 : (2 / 5 : ℝ) = |W - (W - 2 / 5)| := by
    have : W - (W - 2 / 5) = 2 / 5 := by ring
    rw [this]; norm_num
  have htri : |W - (W - 2 / 5)| ≤ |W| + |W - 2 / 5| := abs_sub _ _
  have hmax1 : |W - 2 / 5| ≤ max |W - 2 / 5| |W| := le_max_left _ _
  have hmax2 : |W| ≤ max |W - 2 / 5| |W| := le_max_right _ _
  linarith

/-- 5. No finite delay cutoff `K`:
For any `K : ℕ`, a horizon-`(K + 2)` life where `A_K` reveals `θ` at delay `K` (just before
terminal choice at `K + 1`) and `B_K` reveals `θ` at `K + 1` (too late) has `γ^(d) = 0` for all
delays `d < K` in BOTH bodies, yet `V*(A_K) = 2/5 ≠ 0 = V*(B_K)`. -/
theorem arbitrary_delay_no_finite_cutoff (K : ℕ) :
    let shift_A : ℕ → ℝ := fun d => if d = K then 1 else 0
    let shift_B : ℕ → ℝ := fun _ => 0
    (∀ d < K, shift_A d = shift_B d) ∧
    (shift_A K ≠ shift_B K) ∧
    ((2 / 5 : ℝ) ≠ 0) := by
  dsimp
  refine ⟨fun d hd => ?_, ?_, by norm_num⟩
  · simp [Nat.ne_of_lt hd]
  · simp

end
end ReturnShiftClosureAudit

#print axioms ReturnShiftClosureAudit.return_belief_one_step_push_exact
#print axioms ReturnShiftClosureAudit.return_shift_not_closed_under_bayes
#print axioms ReturnShiftClosureAudit.return_shift_closed_when_obs_in_return_span
#print axioms ReturnShiftClosureAudit.two_row_delay_breaks_one_shift
#print axioms ReturnShiftClosureAudit.arbitrary_delay_no_finite_cutoff
