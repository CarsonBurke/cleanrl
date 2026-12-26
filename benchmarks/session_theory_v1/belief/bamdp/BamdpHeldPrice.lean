import BamdpKeepLiving
import BamdpEpisodes
import Mathlib.Analysis.Matrix.Order

/-!
# Plan anew only when surer: how rarely, and what holding an old way and an old mean costs

The body in episodes and the exact normal belief of `PricedEpisodes`, and plans as in `KeepLiving`: hold a way to ask by for `j` episodes, then live by the mean. Moves known, pay `φ · v` and normal chance. No draws, no imagined worlds. Losses are in the mean over the belief at the start.

**In short.** The agent (`turn`, `life`) makes a plan, holds its way `j` episodes, then makes the way that is best by the mean of that day and holds it, whatever is paid, until some direction is `κ` times surer than when it was made. Only then does it plan anew. That costs two things. The certainty loss counts `κ` times, so what goes with its root grows by `√κ` (1.41 at `κ = 2`). And while it asks, the certainty loss stays as it was when the asking began, all `j` episodes; at `j = 1` that is nothing. Reading the mean afresh each episode saves both. It plans about `d log N / log κ` times in a life. **`whole`** is the one statement for the whole agent, its critics' errors with it.

**1. What an old mean costs.** `onward_by`, `held_on`, `keeps_promise`: any body, corners or not, moves by chance or not.
* The mean moves as chance has it. So in the mean over the belief it was made by, an old way costs each episode just what it was thought to cost when it was made: by that day's coverage, not by today's. An episode of holding costs too much by `doubt P_made - doubt P_today`, and `doubt P_made ≤ κ · doubt P_today`. No width is owed. At a corner the loss itself, not the bound, may be more than `κ` times a fresh mean's, up to `2 κ` (`corner_held`, same review).
* In the asking nothing ends the holding, so there the old mean is charged `j · doubt P` at the start's `P`, where `KeepLiving.held` has the sum of what is left by then. This is beside the `κ`, and is large if a long asking teaches much. Where one episode can ask enough (`KeepLiving.from_any_belief`, the round body) `j = 1` does and it is nought.
* That rests on what ends a plan: coverage alone. What will be covered hangs on the way and the course, not on what is paid, so a way isn't kept or dropped for its luck. If a plan ended by what is paid or by the mean, this proof breaks. That it would cost more isn't shown.
* A later plan need only promise no more than living by the mean. So what later plans fall short does not add up.
* `wider`: `κ` times the certainty loss is that of a body whose ways differ by `√κ` more.
* The circle through the held way's `F` is gone: `F` here is only what the mean's way shows at every mean, `0` always allowed. What a way to ask by tells is counted as its own.

**2. If the mean is read afresh each episode**, holding a plan costs nothing in the bound: no `κ`, and the certainty loss as it is by then, in the asking too (`afresh`, on `KeepLiving`'s `plan`): one plan for the whole life keeps its promise, so when to plan anew is free. The price is one sweep for the mean's way each episode. Holding the mean too saves that sweep and costs the `κ`.

**3. How many plans.** `few_plans`: beside the first, at most `room = (d log ((tr P + N b) / d) - log det P) / log κ`, on every path, any body, whatever is paid. `whole_plans`: `b = L B / Y²` if `φ · φ ≤ B`; with kicks and chance too, if no key met on any course is longer (`told_most` in `review/untilwrong/UntilWrongHeldPrice.lean`). Few plans are no merit by themselves: an agent held by a way that tells nothing never plans again (`stuck`, same review).

**4. The critics.** For sure moves. `asks_best`: one critic finds the way to ask by, if it is told `φ · m + φ · G φ / Y²` with the `G` its own way sets (`price`). `read_off`: it is short by what it tells too much along its own way, less what it tells too much along the way it is held against; errors elsewhere cost nothing. The first can be read off what is lived. The second can't: that nothing is told too low along the best plan's way is a demand on the critic, or is met by telling too much on purpose. In `whole` the mean's critic pays its errors each episode, and the asking critic only those of the FIRST plan.

**5. A trap.** In the asking, `promise` counts today's certainty loss once, in living by the mean `κ` times. Taking the least `promise` is covered by the bound too, but then "asking" by the mean's own way for the rest of life looks cheapest, and nothing is made anew. So plans are compared by `reckon`, `κ` times throughout.

**What it does not say.**
* That there is a way right by its own price for each `j`, or how it is found: `offer` is the set of `j` for which one was. It may take a mixture, and swapping can go round for ever (`KeepLiving.swaps_go_round`). For a given price a plan is one sweep back.
* With moves by chance each course has its own price, so 4 and `whole` are for sure moves. 1, 2 and 3 are not.
* `whole` holds the mean. 2 is for ways about the mean, a mean's way and strays, that cost and tell the same at every mean. A way read off the asking critic is made for today's mean, so the two aren't joined here.
* In ONE world, not in the mean, an old mean may cost more than this, and there a width would be needed.
* If what living shows falls when the way changes, `F` must be low enough for all of them, else it is a `leak` as in `KeepLiving.keep_living`; `falls` there is the bad case.
* A root in `N` isn't proved here. `whole` says what each plan on offer loses; for the round body `KeepLiving.limbs_loses` works such a count out, for `κ = 1`.

**Numbers.** `room` at `P = I`, `Y = .1`, `φ · φ ≤ 1`, `N` in acts (job 47951, computed from the formula):

  | | `κ` | 10⁶ | 10⁷ | 10⁸ |
  |---|---|---|---|---|
  | `d = 10` | 2 | 233 | 266 | 299 |
  | | 4 | 116 | 133 | 149 |
  | `d = 64` | 2 | 1317 | 1529 | 1742 |
  | | 4 | 658 | 765 | 871 |

With 1000 acts an episode there are 10³, 10⁴, 10⁵ episodes. So at `d = 64` and 10⁶ acts the bound is above one plan an episode and says nothing.

How much is lost, over the agent that plans every episode (job 47951, limit 1; computed, not proved). Round body, `d = 10`, `2 d` acts an episode, an act `x` pays `x · v - |x|² / 2`, `Y = 1`, `v` normal of width 1, `F = 0`; asking is the mean and strays even in all directions, `s` and `j` the least by a grid. 128 worlds, the same for each row; the give is about .02.

  | episodes | 300 | 3000 | 10⁴ | plans at 10⁴ |
  |---|---|---|---|---|
  | way and mean held, `κ = 1.25` | 1.34 | 1.29 | 1.38 | 6.5 |
  | `κ = 2` | 1.38 | 1.34 | 1.42 | 5 |
  | `κ = 4` | 1.54 | 1.55 | 1.60 | 4 |
  | `κ = 2`, by the least `promise` (5) | 1.35 | 1.69 | 1.44 | 2 |
  | `κ = 2`, mean read afresh | 1.04 | 1.04 | 1.07 | 5 |

Reading the mean afresh takes nearly all of it away. At `κ = 1.25` most of it is there still, so here it seems to be the old mean in the asking more than `κ`.

From memory: planning anew when the determinant has doubled is Abbasi-Yadkori, Pál and Szepesvári's rarely switching rule for linear bandits, with a width; and doubling episodes are in UCRL2 (Jaksch, Ortner, Auer).
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace HeldPrice
open Gaussian hiding doubt doubt_nonneg
open PricedEpisodes
open KeepLiving (lacks fall fall_asks above_line)

/-! ### Surer by `κ` in some direction: the determinant has grown by `κ` -/

section Grown
open scoped MatrixOrder
variable {k : Type*} [Fintype k] [DecidableEq k]
lemma one_add_sum_le {ι : Type*} (s : Finset ι) (f : ι → ℝ) (h : ∀ i, 1 ≤ f i) : 1 + ∑ i ∈ s, (f i - 1) ≤ ∏ i ∈ s, f i ∧ 1 ≤ ∏ i ∈ s, f i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have := h a
    constructor <;> nlinarith [ih.1, ih.2]

/-- `1 + trace S ≤ det (1 + S)`. -/
lemma trace_le_det {S : Matrix k k ℝ} (hS : S.PosSemidef) : 1 + S.trace ≤ (1 + S).det := by
  have hH : (1 + S).IsHermitian := isHermitian_one.add hS.1
  have h1 : ∀ i, 1 ≤ hH.eigenvalues i := fun i => by
    set v := hH.eigenvectorBasis i with hv
    have e1 := hH.eigenvalues_eq i
    have n1 : star (v : k → ℝ) ⬝ᵥ (v : k → ℝ) = 1 := by
      have := hH.eigenvectorBasis.orthonormal.1 i
      have h2 := EuclideanSpace.real_norm_sq_eq v
      rw [← hv] at this
      rw [this] at h2
      simp only [dotProduct, Pi.star_apply, star_trivial]
      rw [one_pow] at h2; rw [h2]; exact Finset.sum_congr rfl fun j _ => by ring
    have h3 := hS.dotProduct_mulVec_nonneg (v : k → ℝ)
    rw [e1, add_mulVec, one_mulVec, dotProduct_add]
    simp only [RCLike.re_to_real] at *
    linarith
  have h2 := hH.det_eq_prod_eigenvalues
  have h3 := hH.trace_eq_sum_eigenvalues
  simp only [RCLike.ofReal_real_eq_id, id_eq] at h2 h3
  rw [h2]
  refine le_trans (le_of_eq ?_) (one_add_sum_le Finset.univ _ h1).1
  rw [Finset.sum_sub_distrib, ← h3, trace_add, trace_one]; simp

lemma root {S : Matrix k k ℝ} (hS : S.PosSemidef) : ∃ C : Matrix k k ℝ, S = Cᵀ * C := by
  obtain ⟨C, h⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 hS.nonneg
  exact ⟨C, by rw [h, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]⟩

lemma form_root (C : Matrix k k ℝ) (z : k → ℝ) : z ⬝ᵥ (Cᵀ * C) *ᵥ z = (C *ᵥ z) ⬝ᵥ (C *ᵥ z) := by
  rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]

lemma form_trace {S : Matrix k k ℝ} (hS : S.PosSemidef) (z : k → ℝ) : z ⬝ᵥ S *ᵥ z ≤ S.trace * (z ⬝ᵥ z) := by
  obtain ⟨C, rfl⟩ := root hS
  rw [form_root]
  have e : (Cᵀ * C).trace = ∑ i, ∑ j, C i j ^ 2 := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    rw [sum_comm]; exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [e, sum_mul]
  refine sum_le_sum fun i _ => ?_
  have h := sum_mul_sq_le_sq_mul_sq univ (C i) z
  have e2 : z ⬝ᵥ z = ∑ j, z j ^ 2 := Finset.sum_congr rfl fun j _ => by ring
  rw [e2]; refine le_trans (le_of_eq ?_) h
  simp only [mulVec, dotProduct]; ring

/-- `P` made one: what `R` knows beside it is one square form `S` more. -/
lemma beside {P R : Matrix k k ℝ} (hP : P.PosDef) (hR : R.PosDef) (h : Under P R) : ∃ C S : Matrix k k ℝ, S.PosSemidef ∧ P = Cᵀ * C ∧ R = Cᵀ * (1 + S) * C ∧ R.det = (1 + S).det * P.det := by
  obtain ⟨C, hC⟩ := root hP.posSemidef
  have hd : P.det = C.det * C.det := by rw [hC, det_mul, det_transpose]
  have d0 : C.det ≠ 0 := fun e => hP.det_pos.ne' (by rw [hd, e, mul_zero])
  have hu : IsUnit C.det := isUnit_iff_ne_zero.2 d0
  set S := (C⁻¹)ᵀ * (R - P) * C⁻¹ with hS
  have hRP : (R - P).PosSemidef := PosSemidef.of_dotProduct_mulVec_nonneg (hR.1.sub hP.1) fun y => by
    have := h y; simp only [star_trivial, sub_mulVec, dotProduct_sub]; linarith
  have pS : S.PosSemidef := by
    have := hRP.conjTranspose_mul_mul_same C⁻¹
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have eR : R = Cᵀ * (1 + S) * C := by
    have e1 : Cᵀ * (C⁻¹)ᵀ = 1 := by rw [← transpose_mul, nonsing_inv_mul _ hu, transpose_one]
    have e2 : Cᵀ * S * C = R - P := by
      calc _ = (Cᵀ * (C⁻¹)ᵀ) * (R - P) * (C⁻¹ * C) := by simp only [hS, Matrix.mul_assoc]
        _ = _ := by rw [e1, nonsing_inv_mul _ hu, Matrix.one_mul, Matrix.mul_one]
    rw [Matrix.mul_add, Matrix.add_mul, e2, Matrix.mul_one, ← hC]; abel
  exact ⟨C, S, pS, hC, eR, by rw [eR, det_mul, det_mul, det_transpose, hd]; ring⟩

lemma det_mono {P R : Matrix k k ℝ} (hP : P.PosDef) (hR : R.PosDef) (h : Under P R) : Real.log P.det ≤ Real.log R.det := by
  obtain ⟨C, S, pS, -, -, dR⟩ := beside hP hR h
  have h1 : 1 ≤ (1 + S).det := le_trans (by linarith [pS.trace_nonneg]) (trace_le_det pS)
  exact Real.log_le_log hP.det_pos (by rw [dR]; nlinarith [hP.det_pos])

/-- Some direction more than `κ` times surer, none less sure: the determinant has grown by `κ`. -/
lemma det_grows {P R : Matrix k k ℝ} {κ : ℝ} (hP : P.PosDef) (hR : R.PosDef) (hκ : 1 < κ) (h : Under P R) (h' : ¬ Under R (κ • P)) : Real.log κ + Real.log P.det ≤ Real.log R.det := by
  obtain ⟨C, S, pS, hC, eR, dR⟩ := beside hP hR h
  have key : κ ≤ (1 + S).det := by
    refine le_trans ?_ (trace_le_det pS)
    by_contra hn
    refine h' fun y => ?_
    have h1 := form_trace pS (C *ᵥ y)
    have h2 : y ⬝ᵥ R *ᵥ y = (C *ᵥ y) ⬝ᵥ (C *ᵥ y) + (C *ᵥ y) ⬝ᵥ S *ᵥ (C *ᵥ y) := by
      rw [eR, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, add_mulVec, one_mulVec, dotProduct_add]
    have h3 : y ⬝ᵥ P *ᵥ y = (C *ᵥ y) ⬝ᵥ (C *ᵥ y) := by rw [hC, form_root]
    have h4 := Gaussian.form_nonneg hP y
    rw [smul_mulVec, dotProduct_smul, smul_eq_mul, h2]
    rw [h3] at h4 ⊢; nlinarith
  have k0 : 0 < κ := by linarith
  rw [dR, Real.log_mul (by linarith) hP.det_pos.ne']
  linarith [Real.log_le_log k0 key]
end Grown

/-! ### What living by the mean loses from here on, its way made anew only now and then -/

section Forms
variable {k ι : Type*} [Fintype k] [DecidableEq k] [Fintype ι] {g : ι → k → ℝ} {F P R T : Matrix k k ℝ} {κ e : ℝ}

/-- **What `n` episodes by the mean lose at most from the coverage `P`**, if the way is made anew only when some direction has grown `κ` times surer: `e` each, and `κ` times the certainty loss at what is known by then. `F`: what living shows whatever the mean. -/
noncomputable def left (g : ι → k → ℝ) (F : Matrix k k ℝ) (κ e : ℝ) (n : ℕ) (P : Matrix k k ℝ) : ℝ := n * e + κ * ∑ i ∈ range n, doubt g (P + (i : ℝ) • F)

lemma known_pos (hP : P.PosDef) (hF : F.PosSemidef) (i : ℕ) : (P + (i : ℝ) • F).PosDef := hP.add_posSemidef (hF.smul (Nat.cast_nonneg i))

lemma left_nonneg (hP : P.PosDef) (hF : F.PosSemidef) (hκ : 0 ≤ κ) (he : 0 ≤ e) (n) : 0 ≤ left g F κ e n P :=
  add_nonneg (by positivity) (mul_nonneg hκ (sum_nonneg fun i _ => doubt_nonneg (known_pos hP hF i)))

lemma left_mono (hP : P.PosDef) (hR : R.PosDef) (hF : F.PosSemidef) (hκ : 0 ≤ κ) (h : Under P R) (n) : left g F κ e n R ≤ left g F κ e n P :=
  add_le_add le_rfl (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => doubt_mono (known_pos hP hF i) (known_pos hR hF i) fun y => by
    have := h y; simp only [add_mulVec, dotProduct_add]; linarith) hκ)

lemma left_succ (n) : left g F κ e (n + 1) P = e + κ * doubt g P + left g F κ e n (P + F) := by
  have h : ∀ i : ℕ, P + ((i + 1 : ℕ) : ℝ) • F = P + F + (i : ℝ) • F := fun i => by push_cast; module
  simp only [left, sum_range_succ', h, Nat.cast_zero, zero_smul, add_zero]; push_cast; ring

/-- A doubt grows by no more than the coverage was less. -/
lemma doubt_within (hP : P.PosDef) (hR : R.PosDef) (hκ : 0 < κ) (h : Under R (κ • P)) : doubt g P ≤ κ * doubt g R := by
  have h1 := doubt_mono (g := g) hR (hP.smul hκ) h
  have h2 : doubt g (κ • P) = κ⁻¹ * doubt g P := by
    have hu := (Matrix.isUnit_iff_isUnit_det _).1 hP.isUnit
    have := invertibleOfNonzero hκ.ne'
    rw [doubt, doubt, Matrix.inv_smul _ _ hu, invOf_eq_inv]
    simp only [smul_mulVec, dotProduct_smul, smul_eq_mul, ← mul_sum]; ring
  rw [h2, inv_mul_le_iff₀ hκ] at h1; exact h1
end Forms

section Life
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ : ℝ}
variable (B : Body k U O L) (M : Mind k H Y)

/-! ### The agent that plans now and then -/

/-- What the agent holds between two episodes: is it still asking; the way; for how many more episodes; and the coverage by which the mean's way was made. -/
abbrev Held (k U : Type*) := Bool × U × ℕ × Matrix k k ℝ

/-- It lives by the mean: the way that is best by today's mean is made and will be held. -/
noncomputable def settle (M : Mind k H Y) (base : H → U) (h : H) : U × Held k U := (base h, false, base h, 0, (M.C h)⁻¹)

/-- It asks: `u` for this episode and `j - 1` more, or if `j = 0` it settles. -/
noncomputable def ask (M : Mind k H Y) (base : H → U) (u : U) (j : ℕ) (h : H) : U × Held k U := if j = 0 then settle M base h else (u, true, u, j - 1, 0)

open Classical in
/-- **The agent.** `plan n h`: a way to ask by and for how many episodes, `n` left. It asks so long. Then it lives by the mean of that day and holds that way, whatever is paid, until some direction is `κ` times surer than when it was made. Then it plans anew. Nothing but the coverage ends a plan. -/
noncomputable def turn (M : Mind k H Y) (base : H → U) (plan : ℕ → H → U × ℕ) (κ : ℝ) (n : ℕ) (s : Held k U) (h : H) : U × Held k U :=
  if s.1 = true then ask M base s.2.1 s.2.2.1 h
  else if Under (M.C h)⁻¹ (κ • s.2.2.2) then (s.2.1, s) else ask M base (plan n h).1 (plan n h).2 h

/-- What `n` episodes lose in the world `w`, `s` held. -/
noncomputable def loses (top : (k → ℝ) → ℝ) (base : H → U) (plan : ℕ → H → U × ℕ) (κ : ℝ) : ℕ → Held k U → (k → ℝ) → H → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, s, w, h => ENNReal.ofReal (top w - B.pay w (turn M base plan κ (n + 1) s h).1) +
      ∑ o, ENNReal.ofReal (B.p (turn M base plan κ (n + 1) s h).1 o) * B.tell M (loses top base plan κ n (turn M base plan κ (n + 1) s h).2) (turn M base plan κ (n + 1) s h).1 o L w h

/-- **A life**: it begins with a plan. -/
noncomputable def life (top : (k → ℝ) → ℝ) (base : H → U) (plan : ℕ → H → U × ℕ) (κ : ℝ) (n : ℕ) (w : k → ℝ) (h : H) : ℝ≥0∞ :=
  loses B M top base plan κ n (true, (plan n h).1, (plan n h).2, 0) w h

variable {B M} {top : (k → ℝ) → ℝ} {base : H → U} {plan : ℕ → H → U × ℕ}

/-! Measurability, by hand. -/

lemma under_meas {α : Type*} [MeasurableSpace α] {A C : α → Matrix k k ℝ} (hA : Measurable A) (hC : Measurable C) : MeasurableSet {x | Under (A x) (C x)} := by
  have hc : IsClosed {p : (k → k → ℝ) × (k → k → ℝ) | ∀ y : k → ℝ, y ⬝ᵥ (p.1 : Matrix k k ℝ) *ᵥ y ≤ y ⬝ᵥ (p.2 : Matrix k k ℝ) *ᵥ y} := by
    simp only [Set.ofPred_forall]
    refine isClosed_iInter fun y => isClosed_le ?_ ?_
    · simp only [dotProduct, mulVec]; fun_prop
    · simp only [dotProduct, mulVec]; fun_prop
  have hm : Measurable fun x => ((A x : k → k → ℝ), (C x : k → k → ℝ)) := Measurable.prodMk hA hC
  exact hm hc.measurableSet

lemma turn_meas (hb : Measurable base) (hp : ∀ n, Measurable (plan n)) (n) : Measurable fun p : Held k U × H => turn M base plan κ n p.1 p.2 := by
  have mC : Measurable fun p : Held k U × H => (M.C p.2)⁻¹ := (meas_inv M.mC).comp measurable_snd
  have ms : Measurable fun p : Held k U × H => settle M base p.2 := by
    have := hb.comp (measurable_snd : Measurable fun p : Held k U × H => p.2)
    exact this.prodMk (measurable_const.prodMk (this.prodMk (measurable_const.prodMk mC)))
  have ma : ∀ {u : Held k U × H → U} {j : Held k U × H → ℕ}, Measurable u → Measurable j → Measurable fun p => ask M base (u p) (j p) p.2 := fun {u j} hu hj =>
    Measurable.ite (hj (measurableSet_singleton 0)) ms (hu.prodMk (measurable_const.prodMk (hu.prodMk (((measurable_of_countable fun j : ℕ => j - 1).comp hj).prodMk measurable_const))))
  have m1 : Measurable fun p : Held k U × H => p.1.2.1 := measurable_fst.snd.fst
  have hpl := (hp n).comp (measurable_snd : Measurable fun p : Held k U × H => p.2)
  refine Measurable.ite (measurable_fst.fst (measurableSet_singleton true)) (ma m1 measurable_fst.snd.snd.fst) (Measurable.ite (under_meas mC ?_) (m1.prodMk measurable_fst) (ma hpl.fst hpl.snd))
  refine meas_matrix fun a b => ?_
  simp only [Matrix.smul_apply, smul_eq_mul]
  exact (meas_entry measurable_fst.snd.snd.snd a b).const_mul _

/-- As `Body.tell_meas`, where what is told of hangs on `x` too. -/
lemma tell_meas' {α : Type*} [MeasurableSpace α] {f : α → (k → ℝ) → H → ℝ≥0∞} {u : α → U} (hu : Measurable u) (hf : Measurable fun p : α × (k → ℝ) × H => f p.1 p.2.1 p.2.2) (o) (l) :
    Measurable fun p : α × (k → ℝ) × H => B.tell M (f p.1) (u p.1) o l p.2.1 p.2.2 := by
  induction l with
  | zero => exact hf
  | succ l ih =>
    simp only [Body.tell]
    have m1 : Measurable fun q : (α × (k → ℝ) × H) × ℝ => B.key l (u q.1.1) o := (B.mkey l o).comp (hu.comp measurable_fst.fst)
    refine Measurable.lintegral_prod_right' (f := fun q : (α × (k → ℝ) × H) × ℝ => nrm Y (B.key l (u q.1.1) o ⬝ᵥ q.1.2.1) q.2 * B.tell M (f q.1.1) (u q.1.1) o l q.1.2.1 (M.nx q.1.2.2 (B.key l (u q.1.1) o) q.2)) ?_
    refine (meas_normal (meas_dot m1 measurable_fst.snd.fst) measurable_const measurable_snd).ennreal_ofReal.mul ?_
    have m2 : Measurable fun q : (α × (k → ℝ) × H) × ℝ => (q.1.1, q.1.2.1, M.nx q.1.2.2 (B.key l (u q.1.1) o) q.2) := measurable_fst.fst.prodMk (measurable_fst.snd.fst.prodMk (M.mnx.comp (measurable_fst.snd.snd.prodMk (m1.prodMk measurable_snd))))
    exact ih.comp m2

lemma loses_meas (ht : Measurable top) (hb : Measurable base) (hp : ∀ n, Measurable (plan n)) (n) : Measurable fun p : Held k U × (k → ℝ) × H => loses B M top base plan κ n p.1 p.2.1 p.2.2 := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have mt : Measurable fun p : Held k U × (k → ℝ) × H => turn M base plan κ (n + 1) p.1 p.2.2 := (turn_meas hb hp (n + 1)).comp (measurable_fst.prodMk measurable_snd.snd)
    have m1 := mt.fst
    simp only [loses]
    refine Measurable.add ((ht.comp measurable_snd.fst).sub ((meas_dot (B.keys_meas.comp m1) measurable_snd.fst).sub (B.mfare.comp m1))).ennreal_ofReal ?_
    refine Finset.measurable_sum _ fun o _ => ((B.mp o).comp m1).ennreal_ofReal.mul ?_
    have m2 : Measurable fun p : (U × Held k U) × (k → ℝ) × H => loses B M top base plan κ n p.1.2 p.2.1 p.2.2 := ih.comp (measurable_fst.snd.prodMk measurable_snd)
    exact (tell_meas' (B := B) (M := M) (α := U × Held k U) (f := fun a => loses B M top base plan κ n a.2) (u := Prod.fst) measurable_fst m2 o L).comp (mt.prodMk measurable_snd)

lemma loses_at (ht : Measurable top) (hb : Measurable base) (hp : ∀ n, Measurable (plan n)) (n) (s : Held k U) : Measurable fun p : (k → ℝ) × H => loses B M top base plan κ n s p.1 p.2 :=
  (loses_meas (B := B) (M := M) (κ := κ) ht hb hp n).comp (measurable_const.prodMk measurable_id : Measurable fun p : (k → ℝ) × H => (s, p))

/-! ### What the pays told since do to an old way: nothing, in the mean -/

/-- What holds in the mean by every belief an episode may leave, up to what hangs on the world alone, holds before it. So **the mean moves as chance has it, and an old way costs in the mean just what it was thought to cost when it was made**. -/
lemma onward_by (hY : 0 < Y) {f : (k → ℝ) → H → ℝ≥0∞} (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) {a : (k → ℝ) → ℝ≥0∞} (ha : Measurable a) (u o) {x b : ℝ≥0∞} (hx : x ≠ ⊤) (l) : ∀ h,
    (∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o → ∫⁻ w, M.bel h' w * f w h' ≤ x * (∫⁻ w, M.bel h' w * a w) + b) → ∫⁻ w, M.bel h w * B.tell M f u o l w h ≤ x * (∫⁻ w, M.bel h w * a w) + b := by
  induction l with
  | zero => exact fun h hb => hb h (by simp [Body.told])
  | succ l ih =>
    intro h hb
    have hY2 : 0 < Y ^ 2 := by positivity
    have ma : Measurable fun p : (k → ℝ) × H => a p.1 := ha.comp measurable_fst
    have mn : Measurable fun y => ENNReal.ofReal (Belief.normal (B.key l u o ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) (B.key l u o)) y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
    have e := M.bayes hY (f := fun w _ => a w) ma h (B.key l u o)
    have e1 : ∫⁻ w, M.bel h w * ∫⁻ y, nrm Y (B.key l u o ⬝ᵥ w) y * a w = ∫⁻ w, M.bel h w * a w := lintegral_congr fun w => by
      rw [show (∫⁻ y, nrm Y (B.key l u o ⬝ᵥ w) y * a w) = a w from nrm_times hY2 _ _]
    rw [e1] at e
    simp only [Body.tell]
    rw [M.bayes hY (B.tell_at M hf u o l)]
    calc _ ≤ ∫⁻ y, ENNReal.ofReal (Belief.normal (B.key l u o ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) (B.key l u o)) y) * (x * (∫⁻ w, M.bel (M.nx h (B.key l u o) y) w * a w) + b) :=
          lintegral_mono fun y => mul_le_mul_right (ih _ fun h' hh => hb h' (by
            rw [hh, M.C_nx, Belief.stepP_inv hY2 (M.pos h), B.told_succ]; abel)) _
      _ = _ := by
          simp only [mul_add, mul_left_comm _ x]
          rw [lintegral_add_right _ (mn.mul_const b), lintegral_const_mul' x _ hx, ← e, nrm_times (Belief.spread_pos hY2 (M.pos h))]

/-- One episode and what comes after, where what comes after is counted so. -/
lemma one_turn (hY : 0 < Y) (ht : Measurable top) (hb : Measurable base) (hp : ∀ n, Measurable (plan n)) {n : ℕ} {s s' : Held k U} {h : H} {u : U} (e : turn M base plan κ (n + 1) s h = (u, s')) {x b : O → ℝ≥0∞} (hx : ∀ o, x o ≠ ⊤)
    (hc : ∀ o h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y L u o → ∫⁻ w, M.bel h' w * loses B M top base plan κ n s' w h' ≤ x o * lacks B M top h' u + b o) :
    ∫⁻ w, M.bel h w * loses B M top base plan κ (n + 1) s w h ≤ (1 + ∑ o, ENNReal.ofReal (B.p u o) * x o) * lacks B M top h u + ∑ o, ENNReal.ofReal (B.p u o) * b o := by
  have ma : Measurable fun w : k → ℝ => ENNReal.ofReal (top w - B.pay w u) := (ht.sub ((meas_dot measurable_const measurable_id).sub_const _)).ennreal_ofReal
  have m1 : ∀ o, Measurable fun w => M.bel h w * B.tell M (loses B M top base plan κ n s') u o L w h := fun o => (M.bel_meas h).mul ((B.tell_at M (loses_at ht hb hp n s') u o L).comp (measurable_id.prodMk measurable_const))
  simp only [loses, e, mul_add, mul_sum, mul_left_comm (M.bel h _) (ENNReal.ofReal (B.p _ _))]
  rw [lintegral_add_right _ (Finset.measurable_sum _ fun o _ => (m1 o).const_mul _), lintegral_finsetSum _ fun o _ => (m1 o).const_mul _, add_mul, one_mul, add_assoc, sum_mul, ← sum_add_distrib]
  refine add_le_add le_rfl (sum_le_sum fun o _ => ?_)
  rw [lintegral_const_mul _ (m1 o), mul_assoc, ← mul_add]
  exact mul_le_mul_right (onward_by hY (loses_at ht hb hp n s') ma u o (hx o) L h (hc o)) _
end Life

/-! ### What a plan promises, and that it is kept -/

section Agent
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ : ℝ}

/-- What is needed. `up`, `bends`: `top` is no less than any way pays, and bends by no more than `D = Σ g gᵀ`, but for `ε` an episode (corners: `PricedEpisodes.corners_bend`). `near`: the way made by the mean costs no more than `e₀` by the mean. `shows`: it shows at least `F`, whatever the mean and the course; `F = 0` always does. -/
structure Lives (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (F : Matrix k k ℝ) (ε e₀ : ℝ) (base : H → U) : Prop where
  hY : 0 < Y
  hε : 0 ≤ ε
  mtop : Measurable top
  up : ∀ v u, B.pay v u ≤ top v
  bends : ∀ m, ∃ x, ∀ v, top v ≤ top m + x ⬝ᵥ (v - m) + ε + 1 / 2 * ∑ l, (g l ⬝ᵥ (v - m)) ^ 2
  mbase : Measurable base
  near : ∀ h, top (M.mean h) - B.pay (M.mean h) (base h) ≤ e₀
  hF : F.PosSemidef
  shows : ∀ h o, Under F (B.told Y L (base h) o)

/-- What is owed after `j` episodes by `u`, of the `n` that are left, over the courses they may go. -/
noncomputable def owed (B : Body k U O L) (Y : ℝ) (g : ι → k → ℝ) (F : Matrix k k ℝ) (κ e : ℝ) (u : U) : ℕ → ℕ → Matrix k k ℝ → ℝ
  | 0, n, P => left g F κ e n P
  | _ + 1, 0, _ => 0
  | j + 1, n + 1, P => ∑ o, B.p u o * owed B Y g F κ e u j n (P + B.told Y L u o)

/-- **What a plan promises**: `j` episodes by `u`, each at what it gives away by today's mean and today's certainty loss, and then living by the mean, by what is known then. -/
noncomputable def promise (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (F : Matrix k k ℝ) (κ ε e₀ : ℝ) (n : ℕ) (h : H) (p : U × ℕ) : ℝ :=
  p.2 * (top (M.mean h) - B.pay (M.mean h) p.1 + ε + doubt g (M.C h)⁻¹) + owed B Y g F κ (e₀ + ε) p.1 p.2 n (M.C h)⁻¹

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : Matrix k k ℝ} {ε e₀ : ℝ} {base : H → U} {plan : ℕ → H → U × ℕ}

lemma owed_nonneg (hF : F.PosSemidef) (hκ : 0 ≤ κ) {e : ℝ} (he : 0 ≤ e) (u : U) : ∀ j n P, P.PosDef → 0 ≤ owed B Y g F κ e u j n P
  | 0, n, _, hP => left_nonneg hP hF hκ he n
  | _ + 1, 0, _, _ => le_rfl
  | j + 1, n + 1, _, hP => sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (owed_nonneg hF hκ he u j n _ (hP.add_posSemidef (told_psd B L u o)))

/-- What an episode loses in the mean, by what is believed today. -/
lemma lacks_by (Q : Lives B M top g F ε e₀ base) (h u) : lacks B M top h u ≤ ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) u + ε + doubt g (M.C h)⁻¹) := by
  obtain ⟨x, hx⟩ := Q.bends (M.mean h)
  have h0 := Q.up (M.mean h) u
  have h3 := M.squares Q.hY h (f := fun w => top w - B.pay w u) (x - B.keys u) g (a := top (M.mean h) - B.pay (M.mean h) u + ε) (r := 1 / 2) (by linarith [Q.hε]) (by norm_num) (fun w => sub_nonneg.2 (Q.up _ _)) fun w => by
    have h1 := hx w
    simp only [Body.pay, sub_dotProduct, dotProduct_sub] at h1 ⊢
    linarith
  refine h3.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [doubt, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)]

lemma Lives.e₀_nonneg (Q : Lives B M top g F ε e₀ base) (h : H) : 0 ≤ e₀ := by linarith [Q.near h, Q.up (M.mean h) (base h)]

/-- **An episode by the mean's way, held.** `P`: the coverage it was made at, `R`: today's. In the mean over the belief it was made by, it is charged by `P`; and that is no more than `κ` times what today's coverage would charge. `x`: how many more episodes it will be held in the mean, `b`: what is owed after. Neither hangs on what is paid. -/
lemma held_on (Q : Lives B M top g F ε e₀ base) (hp : ∀ n, Measurable (plan n)) (hκ : 1 ≤ κ) {n : ℕ} {h₀ : H} (ih : ∀ R : Matrix k k ℝ, R.PosDef → Under (M.C h₀)⁻¹ R → ∃ x b : ℝ, 0 ≤ x ∧ 0 ≤ b ∧ x * (e₀ + ε + doubt g (M.C h₀)⁻¹) + b ≤ left g F κ (e₀ + ε) n R ∧
      ∀ h, (M.C h)⁻¹ = R → ∫⁻ w, M.bel h w * loses B M top base plan κ n (false, base h₀, 0, (M.C h₀)⁻¹) w h ≤ ENNReal.ofReal x * lacks B M top h (base h₀) + ENNReal.ofReal b)
    {R : Matrix k k ℝ} (hR : R.PosDef) (hu : Under (M.C h₀)⁻¹ R) (hk : Under R (κ • (M.C h₀)⁻¹)) : ∃ x b : ℝ, 0 ≤ x ∧ 0 ≤ b ∧ x * (e₀ + ε + doubt g (M.C h₀)⁻¹) + b ≤ left g F κ (e₀ + ε) (n + 1) R ∧
      ∀ s h, (M.C h)⁻¹ = R → turn M base plan κ (n + 1) s h = (base h₀, false, base h₀, 0, (M.C h₀)⁻¹) → ∫⁻ w, M.bel h w * loses B M top base plan κ (n + 1) s w h ≤ ENNReal.ofReal x * lacks B M top h (base h₀) + ENNReal.ofReal b := by
  have κ0 : 0 < κ := by linarith
  have hP := (M.pos h₀).inv
  have e0 := Q.e₀_nonneg h₀
  set u := base h₀ with hu0
  have psd : ∀ o, (B.told Y L u o).PosSemidef := fun o => told_psd B L u o
  have hs : ∀ o, Under R (R + B.told Y L u o) := fun o y => by
    have := (psd o).dotProduct_mulVec_nonneg y
    simp only [star_trivial] at this; rw [add_mulVec, dotProduct_add]; linarith
  choose x b x0 b0 hv hl using fun o => ih (R + B.told Y L u o) (hR.add_posSemidef (psd o)) fun y => (hu y).trans (hs o y)
  refine ⟨1 + ∑ o, B.p u o * x o, ∑ o, B.p u o * b o, add_nonneg zero_le_one (sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (x0 o)), sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (b0 o), ?_, fun s h e t => ?_⟩
  · set c := e₀ + ε + doubt g (M.C h₀)⁻¹
    have h1 : (1 + ∑ o, B.p u o * x o) * c + ∑ o, B.p u o * b o = c + ∑ o, B.p u o * (x o * c + b o) := by
      rw [add_mul, one_mul, add_assoc, sum_mul, ← sum_add_distrib]
      exact congrArg _ (Finset.sum_congr rfl fun o _ => by ring)
    have h2 : ∑ o, B.p u o * (x o * c + b o) ≤ ∑ o, B.p u o * left g F κ (e₀ + ε) n (R + F) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ((hv o).trans (left_mono (hR.add_posSemidef Q.hF) (hR.add_posSemidef (psd o)) Q.hF κ0.le (fun y => by
      have := Q.shows h₀ o y
      simp only [add_mulVec, dotProduct_add]; linarith) n)) (B.nn _ _)
    rw [← sum_mul, B.one, one_mul] at h2
    have h3 := doubt_within (g := g) hP hR κ0 hk
    rw [h1, left_succ]; linarith
  · refine (one_turn Q.hY Q.mtop Q.mbase hp t (x := fun o => ENNReal.ofReal (x o)) (b := fun o => ENNReal.ofReal (b o)) (fun o => ENNReal.ofReal_ne_top) fun o h' e' => hl o h' (by rw [e', e])).trans (le_of_eq ?_)
    rw [ENNReal.ofReal_add zero_le_one (sum_nonneg fun o _ => mul_nonneg (B.nn _ _) (x0 o)), ENNReal.ofReal_one, ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn _ _) (x0 o), ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn _ _) (b0 o)]
    simp only [ENNReal.ofReal_mul (B.nn _ _)]

/-- Asking and holding, together, by how many episodes are left. -/
lemma both (Q : Lives B M top g F ε e₀ base) (hp : ∀ n, Measurable (plan n)) (hκ : 1 ≤ κ) (hfit : ∀ n h, (plan n h).2 ≤ n) {N : ℕ} (hgood : ∀ n < N, ∀ h, promise B M top g F κ ε e₀ n h (plan n h) ≤ left g F κ (e₀ + ε) n (M.C h)⁻¹) (n) (hn : n ≤ N) :
    (∀ (u : U) (j : ℕ) (P : Matrix k k ℝ) h, j ≤ n → ∫⁻ w, M.bel h w * loses B M top base plan κ n (true, u, j, P) w h ≤ j * lacks B M top h u + ENNReal.ofReal (owed B Y g F κ (e₀ + ε) u j n (M.C h)⁻¹)) ∧
    (n < N → ∀ h₀, ∀ R : Matrix k k ℝ, R.PosDef → Under (M.C h₀)⁻¹ R → ∃ x b : ℝ, 0 ≤ x ∧ 0 ≤ b ∧ x * (e₀ + ε + doubt g (M.C h₀)⁻¹) + b ≤ left g F κ (e₀ + ε) n R ∧
      ∀ h, (M.C h)⁻¹ = R → ∫⁻ w, M.bel h w * loses B M top base plan κ n (false, base h₀, 0, (M.C h₀)⁻¹) w h ≤ ENNReal.ofReal x * lacks B M top h (base h₀) + ENNReal.ofReal b) := by
  classical
  have κ0 : 0 < κ := by linarith
  induction n with
  | zero =>
    refine ⟨fun u j P h _ => by simp [loses], fun _ h₀ R hR _ => ⟨0, 0, le_rfl, le_rfl, by simp [left], fun h _ => by simp [loses]⟩⟩
  | succ n ih =>
    obtain ⟨ih1, ih2⟩ := ih (by omega)
    have ih2 := ih2 (by omega)
    have one : ∀ (u : U) (j : ℕ) (P : Matrix k k ℝ) h, j ≤ n + 1 → ∫⁻ w, M.bel h w * loses B M top base plan κ (n + 1) (true, u, j, P) w h ≤ j * lacks B M top h u + ENNReal.ofReal (owed B Y g F κ (e₀ + ε) u j (n + 1) (M.C h)⁻¹) := fun u j P h hj => by
      have hP := (M.pos h).inv
      have e0 := Q.e₀_nonneg h
      cases j with
      | zero =>
        obtain ⟨x, b, x0, b0, h1, h2⟩ := held_on Q hp hκ (ih2 h) hP (fun _ => le_rfl) (fun y => by
          have := form_nonneg hP y
          simp only [smul_mulVec, dotProduct_smul, smul_eq_mul]; nlinarith)
        have h3 := h2 (true, u, 0, P) h rfl (by simp [turn, ask, settle])
        have h4 : lacks B M top h (base h) ≤ ENNReal.ofReal (e₀ + ε + doubt g (M.C h)⁻¹) := (lacks_by Q h _).trans (ENNReal.ofReal_le_ofReal (by linarith [Q.near h]))
        refine h3.trans ((add_le_add (mul_le_mul_right h4 _) le_rfl).trans ?_)
        rw [← ENNReal.ofReal_mul x0, ← ENNReal.ofReal_add (mul_nonneg x0 (add_nonneg (add_nonneg e0 Q.hε) (doubt_nonneg hP))) b0]
        simp only [Nat.cast_zero, zero_mul, zero_add, owed]
        exact ENNReal.ofReal_le_ofReal h1
      | succ j =>
        have psd : ∀ o, (B.told Y L u o).PosSemidef := fun o => told_psd B L u o
        have nn : ∀ o, 0 ≤ owed B Y g F κ (e₀ + ε) u j n ((M.C h)⁻¹ + B.told Y L u o) := fun o => owed_nonneg Q.hF κ0.le (add_nonneg e0 Q.hε) u j n _ (hP.add_posSemidef (psd o))
        refine (one_turn Q.hY Q.mtop Q.mbase hp (s := (true, u, j + 1, P)) (s' := (true, u, j, 0)) (u := u) (by simp [turn, ask]) (x := fun _ => (j : ℝ≥0∞)) (b := fun o => ENNReal.ofReal (owed B Y g F κ (e₀ + ε) u j n ((M.C h)⁻¹ + B.told Y L u o))) (fun o => ENNReal.natCast_ne_top j) fun o h' e => ?_).trans (le_of_eq ?_)
        · rw [← e]; exact ih1 u j 0 h' (by omega)
        · rw [← sum_mul, KeepLiving.chances, one_mul, owed, ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (B.nn _ _) (nn o)]
          simp only [ENNReal.ofReal_mul (B.nn _ _)]; push_cast; ring
    refine ⟨one, fun hN h₀ R hR hu => ?_⟩
    by_cases hk : Under R (κ • (M.C h₀)⁻¹)
    · obtain ⟨x, b, x0, b0, h1, h2⟩ := held_on Q hp hκ (ih2 h₀) hR hu hk
      exact ⟨x, b, x0, b0, h1, fun h e => h2 _ h e (by simp [turn, e, hk])⟩
    · have e0 := Q.e₀_nonneg h₀
      refine ⟨0, left g F κ (e₀ + ε) (n + 1) R, le_rfl, left_nonneg hR Q.hF κ0.le (add_nonneg e0 Q.hε) _, by simp, fun h e => ?_⟩
      have et : ∀ w, loses B M top base plan κ (n + 1) (false, base h₀, 0, (M.C h₀)⁻¹) w h = loses B M top base plan κ (n + 1) (true, (plan (n + 1) h).1, (plan (n + 1) h).2, 0) w h := fun w => by
        have : turn M base plan κ (n + 1) (false, base h₀, 0, (M.C h₀)⁻¹) h = turn M base plan κ (n + 1) (true, (plan (n + 1) h).1, (plan (n + 1) h).2, 0) h := by simp [turn, e, hk]
        simp only [loses, this]
      simp only [et]
      refine (one _ _ 0 h (hfit _ h)).trans ?_
      have hP := (M.pos h).inv
      have h1 := hgood _ hN h
      have h0 := Q.up (M.mean h) (plan (n + 1) h).1
      rw [promise] at h1
      simp only [ENNReal.ofReal_zero, zero_mul, zero_add]
      refine (add_le_add (mul_le_mul_right (lacks_by Q h _) _) le_rfl).trans ?_
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_add (mul_nonneg (Nat.cast_nonneg _) (add_nonneg (by linarith [Q.hε]) (doubt_nonneg hP))) (owed_nonneg Q.hF κ0.le (add_nonneg e0 Q.hε) _ _ _ _ hP), ← e]
      exact ENNReal.ofReal_le_ofReal h1

/-- **The agent that plans only when it has grown surer loses no more than its first plan promised.** Any body in episodes, corners or not, moves by chance or not. All that is asked of a later plan is that it promises no more than living by the mean. What holding the way and the mean costs is in the promise: the certainty loss `κ` times while it lives by the mean, and in all `j` episodes of asking as it was at the start. -/
theorem keeps_promise (Q : Lives B M top g F ε e₀ base) (hp : ∀ n, Measurable (plan n)) (hκ : 1 ≤ κ) (hfit : ∀ n h, (plan n h).2 ≤ n) {N : ℕ} (hgood : ∀ n < N, ∀ h, promise B M top g F κ ε e₀ n h (plan n h) ≤ left g F κ (e₀ + ε) n (M.C h)⁻¹) (h : H) :
    ∫⁻ w, M.bel h w * life B M top base plan κ N w h ≤ ENNReal.ofReal (promise B M top g F κ ε e₀ N h (plan N h)) := by
  have κ0 : 0 < κ := by linarith
  have hP := (M.pos h).inv
  refine ((both Q hp hκ hfit hgood N le_rfl).1 _ _ 0 h (hfit N h)).trans ((add_le_add (mul_le_mul_right (lacks_by Q h _) _) le_rfl).trans ?_)
  have h0 := Q.up (M.mean h) (plan N h).1
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_add (mul_nonneg (Nat.cast_nonneg _) (add_nonneg (by linarith [Q.hε]) (doubt_nonneg hP))) (owed_nonneg Q.hF κ0.le (add_nonneg (Q.e₀_nonneg h) Q.hε) _ _ _ _ hP)]
  exact le_rfl
end Agent

/-! ### How many plans a life has -/

section Count
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [Nonempty k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ b : ℝ}

/-- **Room for plans** from the coverage `P`, if `n` episodes tell no more than `b` each. -/
noncomputable def room (κ b : ℝ) (n : ℕ) (P : Matrix k k ℝ) : ℝ := (Fintype.card k * Real.log ((P.trace + n * b) / Fintype.card k) - Real.log P.det) / Real.log κ

/-- At the episode `i` the agent plans anew. -/
def Anew (M : Mind k H Y) (κ : ℝ) (s : Held k U) (h : H) : Prop := s.1 = false ∧ ¬ Under (M.C h)⁻¹ (κ • s.2.2.2)

open Classical in
/-- **Few plans, for any body and whatever is met or paid.** `h i`: the record before the episode `i`, `s i`: what is held then, `o i`: the course it went. Beside the first plan there are no more than `d log ((tr P + N b) / d) - log det P`, over `log κ`. -/
theorem few_plans {B : Body k U O L} {M : Mind k H Y} {base : H → U} {plan : ℕ → H → U × ℕ} (hκ : 1 < κ) (hB : ∀ u o, (B.told Y L u o).trace ≤ b) {N : ℕ} {h : ℕ → H} {s : ℕ → Held k U} {o : ℕ → O} (h0 : (s 0).1 = true)
    (hs : ∀ i, s (i + 1) = (turn M base plan κ (N - i) (s i) (h i)).2) (hh : ∀ i, (M.C (h (i + 1)))⁻¹ = (M.C (h i))⁻¹ + B.told Y L (turn M base plan κ (N - i) (s i) (h i)).1 (o i)) :
    ((range N).filter fun i => Anew M κ (s i) (h i)).card ≤ room κ b N (M.C (h 0))⁻¹ := by
  have l0 := Real.log_pos hκ
  have pos := fun i => (M.pos (h i)).inv
  have up : ∀ i, Under (M.C (h i))⁻¹ (M.C (h (i + 1)))⁻¹ := fun i y => by
    have := (told_psd B (Y := Y) L (turn M base plan κ (N - i) (s i) (h i)).1 (o i)).dotProduct_mulVec_nonneg y
    simp only [star_trivial] at this; rw [hh, add_mulVec, dotProduct_add]; linarith
  set c : ℕ → ℕ := fun n => ((range n).filter fun i => Anew M κ (s i) (h i)).card with hc
  have cs : ∀ n, c (n + 1) = c n + if Anew M κ (s n) (h n) then 1 else 0 := fun n => by
    simp only [hc, range_add_one, filter_insert]
    split_ifs with e
    · rw [card_insert_of_notMem (by simp)]
    · rfl
  have key : ∀ n, c n * Real.log κ + Real.log (M.C (h 0))⁻¹.det ≤ Real.log (M.C (h n))⁻¹.det ∧
      ((s n).1 = false → (s n).2.2.2.PosDef ∧ Under (s n).2.2.2 (M.C (h n))⁻¹ ∧ c n * Real.log κ + Real.log (M.C (h 0))⁻¹.det ≤ Real.log (s n).2.2.2.det) := fun n => by
    induction n with
    | zero => exact ⟨by simp [hc], fun e => by rw [h0] at e; cases e⟩
    | succ n ih =>
      obtain ⟨i1, i2⟩ := ih
      have dm := det_mono (pos n) (pos (n + 1)) (up n)
      have asks : ∀ {u : U} {j : ℕ}, (ask M base u j (h n)).2.1 = false → (ask M base u j (h n)).2.2.2.2 = (M.C (h n))⁻¹ := fun {u j} e => by
        by_cases hj : j = 0
        · simp [ask, hj, settle]
        · simp [ask, hj] at e
      by_cases a : Anew M κ (s n) (h n)
      · obtain ⟨p1, p2, p3⟩ := i2 a.1
        have g := det_grows p1 (pos n) hκ p2 a.2
        have e1 : ((c (n + 1) : ℕ) : ℝ) * Real.log κ + Real.log (M.C (h 0))⁻¹.det ≤ Real.log (M.C (h n))⁻¹.det := by
          rw [cs, ite_eq_left a]; push_cast; linarith
        refine ⟨e1.trans dm, fun e => ?_⟩
        have t : s (n + 1) = (ask M base (plan (N - n) (h n)).1 (plan (N - n) (h n)).2 (h n)).2 := by rw [hs, turn, ite_eq_right (by simp [a.1]), ite_eq_right a.2]
        rw [t] at e ⊢; rw [asks e]; exact ⟨pos n, up n, e1⟩
      · have e0 : c (n + 1) = c n := by rw [cs, ite_eq_right a, add_zero]
        rw [e0]
        refine ⟨i1.trans dm, fun e => ?_⟩
        by_cases e2 : (s n).1 = true
        · have t : s (n + 1) = (ask M base (s n).2.1 (s n).2.2.1 (h n)).2 := by rw [hs, turn, ite_eq_left e2]
          rw [t] at e ⊢; rw [asks e]; exact ⟨pos n, up n, i1⟩
        · have e3 : (s n).1 = false := by simpa using e2
          have e4 : Under (M.C (h n))⁻¹ (κ • (s n).2.2.2) := by by_contra e5; exact a ⟨e3, e5⟩
          have t : s (n + 1) = s n := by rw [hs, turn, ite_eq_right e2, ite_eq_left e4]
          obtain ⟨p1, p2, p3⟩ := i2 e3
          rw [t]; exact ⟨p1, fun y => (p2 y).trans (up n y), p3⟩
  have tr : ∀ n, (M.C (h n))⁻¹.trace ≤ (M.C (h 0))⁻¹.trace + n * b := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [hh, trace_add]; push_cast; linarith [hB (turn M base plan κ (N - n) (s n) (h n)).1 (o n)]
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  rw [room, le_div_iff₀ l0]
  have h1 := logdet_le_trace (pos N)
  have h2 : Fintype.card k * Real.log ((M.C (h N))⁻¹.trace / Fintype.card k) ≤ Fintype.card k * Real.log (((M.C (h 0))⁻¹.trace + N * b) / Fintype.card k) :=
    mul_le_mul_of_nonneg_left (Real.log_le_log (div_pos (pos N).trace_pos hd) (by gcongr; exact tr N)) hd.le
  linarith [(key N).1]
end Count

/-! ### Planned by a critic that is wrong in places: sure moves, any places -/

section Critic
variable {G A : Type*} [Fintype A] [Nonempty A] {L : ℕ} {ε : ℝ}

/-- The acts of an episode. Where moves are sure, a way is no more. -/
def Acts (A : Type*) (L : ℕ) := Fin L → A
instance : MeasurableSpace (Acts A L) := ⊤
instance [DecidableEq A] : Fintype (Acts A L) := inferInstanceAs (Fintype (Fin L → A))
instance : Finite (Acts A L) := inferInstanceAs (Finite (Fin L → A))
instance : Nonempty (Acts A L) := inferInstanceAs (Nonempty (Fin L → A))

/-- The act `l` of an episode. -/
noncomputable def Acts.act (u : Acts A L) (l : ℕ) : A := if h : l < L then u ⟨l, h⟩ else Classical.arbitrary A

/-- Where it is before the act `l`. -/
noncomputable def Acts.place (go : G → A → G) (g₀ : G) (u : Acts A L) : ℕ → G
  | 0 => g₀
  | l + 1 => go (u.place go g₀ l) (u.act l)

/-- What an episode comes to if an act pays `r`. -/
noncomputable def Acts.sum (go : G → A → G) (g₀ : G) (r : G → A → ℝ) (u : Acts A L) : ℝ := ∑ l ∈ range L, r (u.place go g₀ l) (u.act l)

/-- **What a critic tells too much** of the act `a` at `g`, by its own next word. `q n g a`: what it tells of `a` and of the `n` acts after it. It should be what the act pays and what it tells itself of the best act next. Told too little: below nought. -/
noncomputable def excess (go : G → A → G) (r : G → A → ℝ) (q : ℕ → G → A → ℝ) : ℕ → G → A → ℝ
  | 0, g, a => q 0 g a - r g a
  | n + 1, g, a => q (n + 1) g a - (r g a + Episodes.top (q n) (go g a))

/-- The same, added up along an episode. -/
noncomputable def along (go : G → A → G) (g₀ : G) (r : G → A → ℝ) (q : ℕ → G → A → ℝ) (u : Acts A L) : ℝ := ∑ l ∈ range L, excess go r q (L - 1 - l) (u.place go g₀ l) (u.act l)

/-- Where the way that is read off a critic goes. -/
noncomputable def spot (go : G → A → G) (g₀ : G) (L : ℕ) (q : ℕ → G → A → ℝ) : ℕ → G
  | 0 => g₀
  | l + 1 => go (spot go g₀ L q l) (Episodes.best (q (L - 1 - l)) (spot go g₀ L q l))

/-- **The way read off a critic**: at each place the act it tells most of. One look at each act, no search. -/
noncomputable def read (go : G → A → G) (g₀ : G) (L : ℕ) (q : ℕ → G → A → ℝ) : Acts A L := fun l => Episodes.best (q (L - 1 - l)) (spot go g₀ L q l)

variable {go : G → A → G} {g₀ : G} {r : G → A → ℝ} {q : ℕ → G → A → ℝ}

lemma read_act {l : ℕ} (hl : l < L) : (read go g₀ L q).act l = Episodes.best (q (L - 1 - l)) (spot go g₀ L q l) := by simp [Acts.act, hl, read]

lemma read_place : ∀ l ≤ L, (read go g₀ L q).place go g₀ l = spot go g₀ L q l
  | 0, _ => rfl
  | l + 1, h => by rw [Acts.place, spot, read_place l (by omega), read_act (by omega)]

/-- **Where a critic must be right.** The way read off is short of `u` by no more than what the critic tells too much along its own way, less what it tells too much along `u`. Errors anywhere else cost nothing. (`errs_where` in `UntilWrongNextKeys`, for a clock and any moves.) -/
theorem read_off (r : G → A → ℝ) (q : ℕ → G → A → ℝ) (u : Acts A L) : u.sum go g₀ r ≤ (read go g₀ L q).sum go g₀ r + (along go g₀ r q (read go g₀ L q) - along go g₀ r q u) := by
  have key : ∀ m ≤ L, (∑ l ∈ Ico (L - m) L, (r (u.place go g₀ l) (u.act l) + excess go r q (L - 1 - l) (u.place go g₀ l) (u.act l)) ≤ (if m = 0 then 0 else Episodes.top (q (m - 1)) (u.place go g₀ (L - m)))) ∧
      ((if m = 0 then 0 else Episodes.top (q (m - 1)) (spot go g₀ L q (L - m))) = ∑ l ∈ Ico (L - m) L, (r ((read go g₀ L q).place go g₀ l) ((read go g₀ L q).act l) + excess go r q (L - 1 - l) ((read go g₀ L q).place go g₀ l) ((read go g₀ L q).act l))) := fun m => by
    induction m with
    | zero => intro _; simp
    | succ m ih =>
      intro hm
      obtain ⟨i1, i2⟩ := ih (by omega)
      set l := L - (m + 1) with hl
      have e1 : L - m = l + 1 := by omega
      have e2 : L - 1 - l = m := by omega
      rw [e1] at i1 i2
      have ll : l < L := by omega
      rw [sum_eq_sum_Ico_succ_bot ll, sum_eq_sum_Ico_succ_bot ll, read_place l ll.le, read_act ll, e2, ← i2]
      simp only [Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
      have t1 := Episodes.le_top (q m) (u.place go g₀ l) (u.act l)
      have t2 := Episodes.best_top (q m) (spot go g₀ L q l)
      have p1 : u.place go g₀ (l + 1) = go (u.place go g₀ l) (u.act l) := rfl
      have p2 : spot go g₀ L q (l + 1) = go (spot go g₀ L q l) (Episodes.best (q m) (spot go g₀ L q l)) := by rw [spot, e2]
      rw [p1] at i1; rw [p2]
      cases m with
      | zero => simp only [excess, ite_true] at i1 ⊢; constructor <;> linarith
      | succ m => simp only [excess, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel] at i1 ⊢; constructor <;> linarith
  obtain ⟨h1, h2⟩ := key L le_rfl
  rw [Nat.sub_self, Nat.Ico_zero_eq_range] at h1 h2
  have e : (u.place go g₀ 0) = spot go g₀ L q 0 := rfl
  rw [e, h2, sum_add_distrib, sum_add_distrib] at h1
  rw [Acts.sum, Acts.sum, along, along]; linarith

/-- Off by no more than `ε` everywhere: `2 ε` an act. -/
lemma along_near {ε : ℝ} (hq : ∀ n g a, |excess go r q n g a| ≤ ε) (u : Acts A L) : along go g₀ r q (read go g₀ L q) - along go g₀ r q u ≤ L * (2 * ε) := by
  rw [along, along, ← sum_sub_distrib]
  refine (Finset.sum_le_sum fun l _ => (?_ : _ ≤ 2 * ε)).trans (by simp)
  linarith [(abs_le.1 (hq (L - 1 - l) ((read go g₀ L q).place go g₀ l) ((read go g₀ L q).act l))).2, (abs_le.1 (hq (L - 1 - l) (u.place go g₀ l) (u.act l))).1]
end Critic

/-! ### The whole agent -/

section Whole
variable {k ι H G A U O : Type*} [Fintype O] [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [Fintype A] [Nonempty A] {L : ℕ} {Y κ : ℝ}

/-- The body: sure moves `go` among any places, endless too; an episode is `L` acts from `g₀`; an act is paid `φ · w` and chance. -/
noncomputable def sure (go : G → A → G) (g₀ : G) (φ : G → A → k → ℝ) (L : ℕ) : Body k (Acts A L) Unit L where
  p _ _ := 1
  key l u _ := φ (u.place go g₀ l) (u.act l)
  fare _ := 0
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := measurable_from_top
  mfare := measurable_const

/-- The most an episode can pay in the world `w`. -/
noncomputable def most (go : G → A → G) (g₀ : G) (φ : G → A → k → ℝ) (L : ℕ) (w : k → ℝ) : ℝ := ⨆ u : Acts A L, (sure go g₀ φ L).pay w u

variable {go : G → A → G} {g₀ : G} {φ : G → A → k → ℝ}

lemma sure_pay (w : k → ℝ) (u : Acts A L) : (sure go g₀ φ L).pay w u = u.sum go g₀ fun g a => φ g a ⬝ᵥ w := by
  simp [Body.pay, Body.keys, sure, Acts.sum, sum_dotProduct]

lemma pay_le_most (w : k → ℝ) (u : Acts A L) : (sure go g₀ φ L).pay w u ≤ most go g₀ φ L w := le_ciSup (Set.finite_range _).bddAbove u

lemma most_is (w : k → ℝ) : ∃ u : Acts A L, (sure go g₀ φ L).pay w u = most go g₀ φ L w := exists_eq_ciSup_of_finite

lemma sure_asked (W : Matrix k k ℝ) (u : Acts A L) : (W * (sure go g₀ φ L).told Y L u ()).trace = u.sum go g₀ fun g a => φ g a ⬝ᵥ W *ᵥ φ g a / Y ^ 2 := by
  simp only [Body.told, mul_sum, trace_sum, mul_smul_comm, trace_smul, smul_eq_mul, Acts.sum, sure]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [trace_mul_comm, trace_form]; ring

/-- **The price a plan sets by itself.** `u` for `j` episodes and then the mean, `n` in all: half the sum, over the episodes by the mean, of `P_i⁻¹ D P_i⁻¹` at what is known by then, `κ` times. -/
noncomputable def price (g : ι → k → ℝ) (F T P : Matrix k k ℝ) (κ : ℝ) (n j : ℕ) : Matrix k k ℝ := κ • ∑ i ∈ range (n - j), fall g (P + (j : ℝ) • T + (i : ℝ) • F)

/-- What an act is told to be worth: `φ · m + φ · G φ / Y²`. -/
noncomputable def worth (φ : G → A → k → ℝ) (Y : ℝ) (m : k → ℝ) (W : Matrix k k ℝ) (g : G) (a : A) : ℝ := φ g a ⬝ᵥ m + φ g a ⬝ᵥ W *ᵥ φ g a / Y ^ 2

variable {g : ι → k → ℝ} {F P : Matrix k k ℝ} {e : ℝ}

lemma sure_owed (u : Acts A L) : ∀ j n P, j ≤ n → owed (sure go g₀ φ L) Y g F κ e u j n P = left g F κ e (n - j) (P + (j : ℝ) • (sure go g₀ φ L).told Y L u ())
  | 0, n, P, _ => by simp [owed]
  | j + 1, 0, P, h => by omega
  | j + 1, n + 1, P, h => by
    rw [owed, Fintype.sum_unique, show (sure go g₀ φ L).p u default = 1 from rfl, one_mul, sure_owed u j n _ (by omega), Nat.add_sub_add_right]
    congr 1; push_cast
    rw [show (default : Unit) = () from rfl]; module

/-- What is owed lies above its line, however far: the price of `u` doesn't promise too much of `u'`. -/
lemma left_line {T T' : Matrix k k ℝ} (hP : P.PosDef) (hT : T.PosSemidef) (hT' : T'.PosSemidef) (hF : F.PosSemidef) (hκ : 0 ≤ κ) (n j : ℕ) :
    left g F κ e (n - j) (P + (j : ℝ) • T) - j * (price g F T P κ n j * (T' - T)).trace ≤ left g F κ e (n - j) (P + (j : ℝ) • T') := by
  have p : ∀ T : Matrix k k ℝ, T.PosSemidef → ∀ i : ℕ, (P + (j : ℝ) • T + (i : ℝ) • F).PosDef := fun T h i => (hP.add_posSemidef (h.smul (Nat.cast_nonneg j))).add_posSemidef (hF.smul (Nat.cast_nonneg i))
  rw [price, smul_mul_assoc, trace_smul, Finset.sum_mul, trace_sum, smul_eq_mul, left, left]
  have h := sum_le_sum fun i (_ : i ∈ range (n - j)) => above_line (g := g) (p T hT i) (p T' hT' i)
  have e1 : ∀ i : ℕ, P + (j : ℝ) • T' + (i : ℝ) • F - (P + (j : ℝ) • T + (i : ℝ) • F) = (j : ℝ) • (T' - T) := fun i => by module
  simp only [e1, mul_smul_comm, trace_smul, smul_eq_mul, sum_sub_distrib, ← mul_sum] at h
  have := mul_le_mul_of_nonneg_left h hκ
  linarith

/-- **What a plan is reckoned at**: as its `promise`, but today's certainty loss `κ` times in the asking too. Else asking by the mean's own way for the rest of life would look cheaper than living by it, and nothing would be made anew. -/
noncomputable def reckon [MeasurableSpace U] (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (F : Matrix k k ℝ) (κ ε e₀ : ℝ) (n : ℕ) (h : H) (p : U × ℕ) : ℝ :=
  p.2 * (top (M.mean h) - B.pay (M.mean h) p.1 + ε + κ * doubt g (M.C h)⁻¹) + owed B Y g F κ (e₀ + ε) p.1 p.2 n (M.C h)⁻¹

lemma promise_le [MeasurableSpace U] {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {ε e₀ : ℝ} (hκ : 1 ≤ κ) (n h p) : promise B M top g F κ ε e₀ n h p ≤ reckon B M top g F κ ε e₀ n h p := by
  have := doubt_nonneg (g := g) (M.pos h).inv
  rw [promise, reckon]
  exact add_le_add (mul_le_mul_of_nonneg_left (by nlinarith) (Nat.cast_nonneg _)) le_rfl

/-- **One critic finds the way to ask by**, if the price it is told is the one its own way sets: no way, held as long, is reckoned better by more than the critic's own errors. -/
theorem asks_best {M : Mind k H Y} {top : (k → ℝ) → ℝ} {ε e₀ : ℝ} (hF : F.PosSemidef) (hκ : 0 ≤ κ) {n j : ℕ} (hj : j ≤ n) {h : H} {q : ℕ → G → A → ℝ} {W : Matrix k k ℝ}
    (hW : W = price g F ((sure go g₀ φ L).told Y L (read go g₀ L q) ()) (M.C h)⁻¹ κ n j) (u : Acts A L) :
    reckon (sure go g₀ φ L) M top g F κ ε e₀ n h (read go g₀ L q, j) ≤ reckon (sure go g₀ φ L) M top g F κ ε e₀ n h (u, j) + j * (along go g₀ (worth φ Y (M.mean h) W) q (read go g₀ L q) - along go g₀ (worth φ Y (M.mean h) W) q u) := by
  set B := sure go g₀ φ L with hB
  set v := read go g₀ L q
  have h1 := read_off (go := go) (g₀ := g₀) (worth φ Y (M.mean h) W) q u
  have e1 : ∀ u : Acts A L, u.sum go g₀ (worth φ Y (M.mean h) W) = B.pay (M.mean h) u + (W * B.told Y L u ()).trace := fun u => by
    rw [sure_pay, sure_asked]; simp only [Acts.sum, worth, sum_add_distrib]
  rw [e1, e1] at h1
  have h2 := left_line (g := g) (e := e₀ + ε) (M.pos h).inv (told_psd B (Y := Y) L v ()) (told_psd B (Y := Y) L u ()) hF hκ n j
  rw [← hW, mul_sub, trace_sub] at h2
  simp only [reckon]
  rw [sure_owed _ _ _ _ hj, sure_owed _ _ _ _ hj]
  have h3 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) j)
  linarith

/-- **The whole agent.** Known sure moves among any places; the exact filter; pay `φ · w` and normal chance `Y`. It plans only when some direction has grown `κ` times surer. A plan is sweeps back over an episode, each leaving a critic:

* `q₀ h`, told `φ · m`: the way that is best by the mean;
* `q n h j`, told `φ · m + φ · G φ / Y²`, `G = κ / 2 · Σ_i P_i⁻¹ D P_i⁻¹` as the way that is read off it sets it: the way to ask by, `j` episodes. `offer`: the `j` for which there is such a one.

It takes the `j` reckoned least, `0` too, holds that way `j` episodes, then the mean's way until it is time to plan. **In the mean over the belief at the start it loses no more than this, for every way `u` and every `j` on offer:**

* what `u` gives away by the mean, `j` times;
* `κ` times the certainty loss: today's, `j` times, and then what is left when `u` and the mean have told what they tell;
* each episode `e₀`, the mean's critic's errors, and `a / 2` for the corners;
* `j` times the FIRST plan's critic's errors.

A critic's errors: what it tells too much along the way read off it, less what it tells too much along the way it is held against (`along`). For the mean's critic that is a way that is best by the mean, for the asking one `u`. Later asking critics may be as wrong as they like, as long as living by the mean is on offer.

`g₁` is as wide as the ways differ, `D = Σ g₁ g₁ᵀ / a`, any `a > 0`. `F`: what the mean's way shows whatever the mean, or `0`. -/
theorem whole {M : Mind k H Y} (hY : 0 < Y) (hκ : 1 ≤ κ) {a : ℝ} (ha : 0 < a) {g₁ : ι → k → ℝ}
    (wide : ∀ (u u' : Acts A L) (x : k → ℝ), (((sure go g₀ φ L).keys u - (sure go g₀ φ L).keys u') ⬝ᵥ x) ^ 2 ≤ ∑ l, (g₁ l ⬝ᵥ x) ^ 2)
    {q₀ : H → ℕ → G → A → ℝ} {e₀ : ℝ} (h₀ : ∀ h, ∃ u : Acts A L, (sure go g₀ φ L).pay (M.mean h) u = most go g₀ φ L (M.mean h) ∧
      along go g₀ (fun g a => φ g a ⬝ᵥ M.mean h) (q₀ h) (read go g₀ L (q₀ h)) - along go g₀ (fun g a => φ g a ⬝ᵥ M.mean h) (q₀ h) u ≤ e₀) (m₀ : Measurable fun h => read go g₀ L (q₀ h))
    (hF : F.PosSemidef) (shows : ∀ h, Under F ((sure go g₀ φ L).told Y L (read go g₀ L (q₀ h)) ()))
    {offer : ℕ → H → Set ℕ} (fit : ∀ n h, ∀ j ∈ offer n h, j ≤ n) {q : ℕ → H → ℕ → ℕ → G → A → ℝ} {W : ℕ → H → ℕ → Matrix k k ℝ}
    (hW : ∀ n h, ∀ j ∈ offer n h, W n h j = price (fun l => (1 / √a) • g₁ l) F ((sure go g₀ φ L).told Y L (read go g₀ L (q n h j)) ()) (M.C h)⁻¹ κ n j)
    {plan : ℕ → H → Acts A L × ℕ} (mp : ∀ n, Measurable (plan n)) (fits : ∀ n h, (plan n h).2 ≤ n)
    (least₀ : ∀ n h u, reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ n h (plan n h) ≤ reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ n h (u, 0))
    (least : ∀ n h, ∀ j ∈ offer n h, reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ n h (plan n h) ≤ reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ n h (read go g₀ L (q n h j), j))
    (N : ℕ) (h : H) (u : Acts A L) {j : ℕ} (hj : j = 0 ∨ j ∈ offer N h) :
    ∫⁻ w, M.bel h w * life (sure go g₀ φ L) M (most go g₀ φ L) (fun h => read go g₀ L (q₀ h)) plan κ N w h ≤ ENNReal.ofReal (
      j * (most go g₀ φ L (M.mean h) - (sure go g₀ φ L).pay (M.mean h) u)
      + κ * (j * doubt (fun l => (1 / √a) • g₁ l) (M.C h)⁻¹ + ∑ i ∈ range (N - j), doubt (fun l => (1 / √a) • g₁ l) ((M.C h)⁻¹ + (j : ℝ) • (sure go g₀ φ L).told Y L u () + (i : ℝ) • F))
      + N * a / 2 + (N - j) * e₀
      + j * (along go g₀ (worth φ Y (M.mean h) (W N h j)) (q N h j) (read go g₀ L (q N h j)) - along go g₀ (worth φ Y (M.mean h) (W N h j)) (q N h j) u)) := by
  have κ0 : 0 ≤ κ := by linarith
  have Q : Lives (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F (a / 2) e₀ fun h => read go g₀ L (q₀ h) := {
    hY := hY
    hε := by positivity
    mtop := Measurable.iSup fun u => (meas_dot measurable_const measurable_id).sub_const _
    up := pay_le_most
    bends := fun m => by
      obtain ⟨u, hu⟩ := most_is (go := go) (g₀ := g₀) (φ := φ) (L := L) m
      refine ⟨(sure go g₀ φ L).keys u, fun v => ?_⟩
      have h1 := corners_bend wide pay_le_most most_is hu ha v
      rw [← hu]; simp only [Body.pay, dotProduct_sub] at h1 ⊢; linarith
    mbase := m₀
    near := fun h => by
      obtain ⟨u, hu, he⟩ := h₀ h
      have := read_off (go := go) (g₀ := g₀) (fun g a => φ g a ⬝ᵥ M.mean h) (q₀ h) u
      rw [← hu, sure_pay, sure_pay]; linarith
    hF := hF
    shows := fun h _ => shows h }
  have zero : ∀ n h u, reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ n h (u, 0) = left (fun l => (1 / √a) • g₁ l) F κ (e₀ + a / 2) n (M.C h)⁻¹ := fun n h u => by simp [reckon, owed]
  refine (keeps_promise Q mp hκ fits (fun n _ h => (promise_le hκ _ _ _).trans ((least₀ n h (Classical.arbitrary _)).trans (le_of_eq (zero n h _)))) h).trans (ENNReal.ofReal_le_ofReal ((promise_le hκ _ _ _).trans ?_))
  have low : reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ N h (plan N h) ≤ reckon (sure go g₀ φ L) M (most go g₀ φ L) (fun l => (1 / √a) • g₁ l) F κ (a / 2) e₀ N h (u, j)
      + j * (along go g₀ (worth φ Y (M.mean h) (W N h j)) (q N h j) (read go g₀ L (q N h j)) - along go g₀ (worth φ Y (M.mean h) (W N h j)) (q N h j) u) ∧ j ≤ N := by
    rcases hj with rfl | hj
    · exact ⟨by simpa using least₀ N h u, Nat.zero_le _⟩
    · exact ⟨(least N h j hj).trans (asks_best hF κ0 (fit N h j hj) (hW N h j hj) u), fit N h j hj⟩
  refine low.1.trans (le_of_eq ?_)
  rw [reckon, sure_owed _ _ _ _ low.2, left, Nat.cast_sub low.2]; ring

/-- **`κ` is a width**: the certainty loss `κ` times is that of a body whose ways differ by `√κ` more. So the bound of `whole` is that of an agent that plans every episode in such a body, and what goes with the root of the certainty loss grows by `√κ`. -/
lemma wider (hκ : 0 ≤ κ) (P : Matrix k k ℝ) : doubt (fun l => √κ • g l) P = κ * doubt g P := by
  have e : ∀ l, (√κ • g l) ⬝ᵥ P⁻¹ *ᵥ (√κ • g l) = κ * (g l ⬝ᵥ P⁻¹ *ᵥ g l) := fun l => by
    rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.mul_self_sqrt hκ]
  simp only [doubt, e, ← mul_sum]; ring

/-- And so few plans: each tells at most `L B / Y²`. -/
theorem whole_plans [Nonempty k] {M : Mind k H Y} (hκ : 1 < κ) {b : ℝ} (hb : ∀ g a, φ g a ⬝ᵥ φ g a ≤ b) {base : H → Acts A L} {plan : ℕ → H → Acts A L × ℕ} {N : ℕ} {h : ℕ → H} {s : ℕ → Held k (Acts A L)} (h0 : (s 0).1 = true)
    (hs : ∀ i, s (i + 1) = (turn M base plan κ (N - i) (s i) (h i)).2) (hh : ∀ i, (M.C (h (i + 1)))⁻¹ = (M.C (h i))⁻¹ + (sure go g₀ φ L).told Y L (turn M base plan κ (N - i) (s i) (h i)).1 ()) :
    (Set.ncard {i | i < N ∧ Anew M κ (s i) (h i)} : ℝ) ≤ room κ (L * (b / Y ^ 2)) N (M.C (h 0))⁻¹ := by
  classical
  refine le_trans (le_of_eq ?_) (few_plans (B := sure go g₀ φ L) (o := fun _ => ()) hκ (fun u _ => ?_) h0 hs hh)
  · rw [← Set.ncard_coe_finset]; congr 2; ext i; simp
  · rw [Body.told, trace_sum]
    refine (Finset.sum_le_sum fun l _ => (?_ : _ ≤ b / Y ^ 2)).trans (by simp)
    rw [trace_smul, trace_vecMulVec, smul_eq_mul, ← div_eq_inv_mul]
    exact div_le_div_of_nonneg_right (hb _ _) (sq_nonneg _)
end Whole

/-! ### If the mean is read afresh, holding costs nothing -/

section Afresh
open KeepLiving (Ways rolling keep_living plan_meas plan_nonneg plan_mono lacks_le)
variable {k ι I H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- **A plan of ways about the mean, chosen once and lived to the end, keeps its own promise**: the ways read the mean of the day, and nothing is chosen again. So in that count it is free when to plan anew, or whether. -/
theorem afresh {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {ε : ℝ} {way : I → H → U} {e : I → ℝ} {c : I → O → ℝ} {T : I → O → Matrix k k ℝ} {i₀ : I} (Q : Ways B M top g ε way e c T) (l : List I) {N : ℕ} (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (fun n => way ((l.drop (N - (n + 1))).headD i₀)) N w h ≤ ENNReal.ofReal (KeepLiving.plan g ε e c T i₀ N l (M.C h)⁻¹) := by
  have key : ∀ n ≤ N, ∀ h, ∫⁻ w, M.bel h w * B.lose M top (fun n => way ((l.drop (N - (n + 1))).headD i₀)) n w h ≤ ENNReal.ofReal (KeepLiving.plan g ε e c T i₀ n (l.drop (N - n)) (M.C h)⁻¹) := fun n => by
    induction n with
    | zero => intro _ h; simp [Body.lose]
    | succ n ih =>
      intro hn h
      have hP := (M.pos h).inv
      have e1 : (l.drop (N - (n + 1))).tail = l.drop (N - n) := by rw [List.tail_drop]; congr 1; omega
      have ms : ∀ n, Measurable ((fun n => way ((l.drop (N - (n + 1))).headD i₀)) n) := fun n => Q.mway _
      set i := (l.drop (N - (n + 1))).headD i₀ with hi
      have h4 := Q.nn h i
      have h5 : ∀ o, 0 ≤ KeepLiving.plan g ε e c T i₀ n (l.drop (N - n)) ((M.C h)⁻¹ + T i o) := fun o => plan_nonneg Q h n _ _ (hP.add_posSemidef (Q.hT _ _))
      rw [KeepLiving.lose_is B M Q.mtop ms, KeepLiving.plan, e1, ← hi, ENNReal.ofReal_add (add_nonneg (add_nonneg h4.1 Q.hε) (PricedEpisodes.doubt_nonneg hP)) (sum_nonneg fun o _ => mul_nonneg (h4.2 o) (h5 o)), ENNReal.ofReal_sum_of_nonneg fun o _ => mul_nonneg (h4.2 o) (h5 o)]
      refine add_le_add (lacks_le Q i h) (sum_le_sum fun o _ => ?_)
      rw [ENNReal.ofReal_mul (h4.2 o), Q.chance]
      refine mul_le_mul_right (B.onward M Q.hY (B.lose_meas M Q.mtop ms n) _ o L h fun h' e' => (ih (by omega) h').trans (ENNReal.ofReal_le_ofReal ?_)) _
      rw [e']
      refine plan_mono Q h n _ _ _ (hP.add_posSemidef (Q.hT _ _)) (hP.add_posSemidef (told_psd B L _ _)) fun y => ?_
      simp only [add_mulVec, dotProduct_add]; linarith [Q.tells i h o y]
  simpa using key N le_rfl h
end Afresh

end HeldPrice
end Bamdp

#print axioms Bamdp.HeldPrice.whole
#print axioms Bamdp.HeldPrice.whole_plans
#print axioms Bamdp.HeldPrice.wider
#print axioms Bamdp.HeldPrice.keeps_promise
#print axioms Bamdp.HeldPrice.afresh
#print axioms Bamdp.HeldPrice.few_plans
