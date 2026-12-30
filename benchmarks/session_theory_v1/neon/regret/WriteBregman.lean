import Mathlib.Tactic

/-!
# Wishful-Thinking Break of `argmax_{w'} V*(w')` and Exact Bregman Write Gap

Formalizes Astra's counterexample breaking naive critic-maximization for memory writes
(`w' = argmax_{w'} V*(w')`) and proves the exact fixed-law pullback identity for any
finite-world Bayes-adaptive value function:

1. `wishful_thinking_break`: Hidden `B = ±1`, pay `a*B - a^2/2`, honest mean `b`.
   Even with exact Bayes `V*(w) = w^2/2`:
   - True fixed-law payoff is `J(b, w) = b*w - w^2/2`; at `w = b`, `∂_w J(b, b) = 0` while `∂_w V*(b) = b`.
   - At `b = 1/4` with codes `w ∈ {0, 1}`, `V*(1) > V*(0)` (`1/2 > 0`) while `J(1/4, 0) > J(1/4, 1)` (`0 > -1/4`).
   - Exact Bregman gap: `V*(b) - J(b, w) = (b - w)^2/2 = V*(b) - V*(w) - w*(b - w)`.

2. `bregman_write_gap_general`: For any finite world set `Ω`, nonempty finite continuation
   set `Π`, world-payoff vectors `q : Π → Ω → ℝ`, exact Bayes value `V*(b) = max_π ⟨b, q π⟩`,
   and optimal continuation `π_w` at belief `w`, the fixed-law payoff `J(b, w) = ⟨b, q (π_w)⟩`
   satisfies:
   - `q (π_w)` is an exact subgradient of `V*` at `w`;
   - `J(b, w) = V*(w) + ⟨q (π_w), b - w⟩` (exact fixed-law pullback);
   - `0 ≤ V*(b) - J(b, w) = V*(b) - V*(w) - ⟨q (π_w), b - w⟩` (exact Bregman divergence of `V*`).

Scope note: this linear pullback holds in belief coordinates `b` where `J(b, w)` is affine in `b`.
In arbitrary nonlinear weight coordinates `w`, forcing a write still requires the two-argument
fixed-law continuation `J(u, w)` (Astra's `NOTES_RULE.md`) or extra structure.
-/

open Finset BigOperators
open scoped Classical

namespace WriteBregman

/-! ### 1. Astra's Wishful-Thinking Counterexample -/

/-- Exact Bayes value on honest states `V*(w) = w^2 / 2` for `B = ±1`, pay `a*B - a^2/2`. -/
noncomputable def Vstar1D (w : ℝ) : ℝ := w ^ 2 / 2

/-- True fixed-law expected pay `J(b, w) = b*w - w^2 / 2` when physical mean is `b` and
forced write/act is `w`. -/
noncomputable def Jfixed1D (b w : ℝ) : ℝ := b * w - w ^ 2 / 2

theorem wishful_thinking_break (b w : ℝ) :
    -- (a) Exact derivatives: ∂_w J(b, w) = b - w (vanishes at w = b), while ∂_w V*(w) = w
    (HasDerivAt (fun x => Jfixed1D b x) (b - w) w ∧
     HasDerivAt (fun x => Vstar1D x) w w ∧
     b - b = 0) ∧
    -- (b) Discrete code reversal at b = 1/4, w ∈ {0, 1}: V* picks 1, J picks 0
    (Vstar1D 0 < Vstar1D 1 ∧ Jfixed1D (1 / 4) 1 < Jfixed1D (1 / 4) 0) ∧
    -- (c) Exact Bregman divergence identity: V*(b) - J(b, w) = (b - w)^2 / 2 = V*(b) - V*(w) - w*(b - w)
    (Vstar1D b - Jfixed1D b w = (b - w) ^ 2 / 2 ∧
     Jfixed1D b w = Vstar1D w + w * (b - w)) := by
  refine ⟨⟨?_, ?_, by ring⟩, ?_, ?_, ?_⟩
  · unfold Jfixed1D
    have h1 : HasDerivAt (fun x => b * x) (b * 1) w := (hasDerivAt_id w).const_mul b
    have h2 : HasDerivAt (fun x => x ^ 2 / 2) (2 * w ^ 1 / 2) w := ((hasDerivAt_pow 2 w).div_const 2)
    exact (h1.sub h2).congr_deriv (by ring)
  · unfold Vstar1D
    exact ((hasDerivAt_pow 2 w).div_const 2).congr_deriv (by ring)
  · unfold Vstar1D Jfixed1D; norm_num
  · unfold Vstar1D Jfixed1D; ring
  · unfold Vstar1D Jfixed1D; ring

/-! ### 2. General Exact Fixed-Law Bregman Write Gap -/

section GeneralBayes

variable {Ω C : Type*} [Fintype Ω] [Fintype C] [Nonempty C]

/-- Expected remaining pay of continuation `π` under belief vector `b`. -/
def payVec (q : C → Ω → ℝ) (b : Ω → ℝ) (π : C) : ℝ :=
  ∑ ω, b ω * q π ω

/-- Exact Bayes value `V*(b) = max_π ⟨b, q π⟩`. -/
noncomputable def Vstar (q : C → Ω → ℝ) (b : Ω → ℝ) : ℝ :=
  univ.sup' univ_nonempty fun π => payVec q b π

/-- Optimal continuation `π_w` chosen at honest belief `w`. -/
noncomputable def optCont (q : C → Ω → ℝ) (w : Ω → ℝ) : C :=
  Classical.choose (exists_mem_eq_sup' univ_nonempty fun π => payVec q w π)

theorem payVec_optCont (q : C → Ω → ℝ) (w : Ω → ℝ) :
    payVec q w (optCont q w) = Vstar q w :=
  ((Classical.choose_spec (exists_mem_eq_sup' univ_nonempty fun π => payVec q w π)).2).symm

/-- Fixed-law payoff `J(b, w) = ⟨b, q (π_w)⟩`: holds physical law `b` fixed while running `π_w`. -/
noncomputable def Jfixed (q : C → Ω → ℝ) (b w : Ω → ℝ) : ℝ :=
  payVec q b (optCont q w)

/-- **Exact fixed-law pullback & Bregman write gap:**
For EVERY belief `b` and forced write belief `w`:
1. `J(b, w) = V*(w) + ∑ ω, q (π_w) ω * (b ω - w ω)` (exact tangent pullback);
2. `q (π_w)` is an exact subgradient of `V*` at `w`;
3. `0 ≤ V*(b) - J(b, w) = V*(b) - V*(w) - ∑ ω, q (π_w) ω * (b ω - w ω)` (exact Bregman divergence of `V*`). -/
theorem bregman_write_gap_general (q : C → Ω → ℝ) (b w : Ω → ℝ) :
    let g := q (optCont q w)
    let tangent := Vstar q w + ∑ ω, g ω * (b ω - w ω)
    Jfixed q b w = tangent ∧
    tangent ≤ Vstar q b ∧
    0 ≤ Vstar q b - Jfixed q b w ∧
    Vstar q b - Jfixed q b w = Vstar q b - Vstar q w - ∑ ω, g ω * (b ω - w ω) := by
  intro g tangent
  have hpull : Jfixed q b w = tangent := by
    dsimp only [tangent, g, Jfixed]
    rw [← payVec_optCont q w]
    unfold payVec
    rw [← sum_add_distrib]
    exact sum_congr rfl fun ω _ => by ring
  have hle : Jfixed q b w ≤ Vstar q b := by
    unfold Jfixed Vstar
    exact le_sup' (f := fun π => payVec q b π) (mem_univ (optCont q w))
  refine ⟨hpull, by linarith, by linarith, ?_⟩
  dsimp only [tangent] at hpull
  linarith

end GeneralBayes

end WriteBregman

#print axioms WriteBregman.wishful_thinking_break
#print axioms WriteBregman.bregman_write_gap_general
