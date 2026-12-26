import BamdpOneLine
import Mathlib.Probability.Moments.ComplexMGF
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# One fixed body, `N` growing: one ask isn't enough even in the long run

The body in episodes and the exact normal belief of `OneLine`: finitely many ways, each with its courses by known chance and a list of keys to a course. An act pays its key times the hidden `v`, with normal noise, and is told what it paid. Moves known, only `v` hidden, belief normal. No draws, no imagined worlds. Losses are in the mean over the belief at the start, against living the best way for `v` in each of `N` episodes. The body and the belief are FIXED FIRST, then `N` grows.

**In short.**
* THE BEST ORDER is never worse than `log² N`, in any such body, from any belief (`any_body`); in one plain body no agent does better (`best_order`).
* ONE ASK HAS A WORSE POWER. In that same plain body, to stay for nothing or go for `v`, it loses `N / log N`, from above and below (`one_ask_order`). No factor, no log and no power `a < 1` makes that good (`never_near`), and the same holds for any fixed depth of plan.
* FORESIGHT HAS TO GROW ABOUT AS FAST AS THE AGE. Planning at most `D` episodes ahead loses at least `c N / ((D + 1) log N)`, also if `D` is chosen by `N` (`short_sight`). Planning as many episodes ahead as it has lived loses at most `log³ N`, in every such body (`far_enough`).
* ONE ASK IS ENOUGH where every way tells of the difference between any two: at most `C (1 + log N)` (`every_way_tells`).

**1. The best order** (`Hopes`, `any_body`). The rival is a plain one: after `m` episodes, the way with the most of its mean pay and `√(2 log (m + 2))` widths of it. It isn't told `N`. A way that seems better than it is loses its gap `Δ` some `log N / Δ²` times, since EVERY WAY IS TOLD ITS OWN PAY; and `1 / Δ` in the mean over the belief is a log.
* So a difference that only a third way tells doesn't give a power of `N` here, for each of the two ways tells its own pay too. A body whose pay isn't told would be another matter; it isn't in this class.

**2. No agent does better in the plain body** (`two_worlds`, `no_agent`), though it be told `N`. The worlds `v` and `-v` are weighed against each other: to stay costs in one, to go in the other, and only going tells them apart. The two together cost `log (2 N v² / Y²) · Y² / (4 v)` or more, for every agent, by induction on the episodes left; summed over small `v`, `log² N`. The number is there: the density of the belief on small gains (`dense`) times `Y² / 16`.

**3. Why one ask fails** (`stays_far`, `frozen`, `stuck`, `short_sight`). It doesn't stop asking for ever: its weight `m + 1` grows. But one answer turns the choice with a chance that falls as `exp (-x² / 2)`, `x` how many widths of one answer the mean is under nought. So after `m` episodes it stays as soon as `x` is over `√(2 log m)` or so, and to stay tells nothing. In a world with small `v > 0` the sum of the answers gets that low with a chance about `exp (-2 v √log m)`: worlds of `v` up to `1 / √log N` are given up, they have a chance `1 / √log N` and lose `1 / √log N` an episode. With `D` more goes in sight the edge moves out only by a factor `√(D + 1)`.
* The upper side (`no_worse`) is the same count: `v⁺ exp (-2 v (sum + R))` stays the same in the mean whatever is done (`given_next`).

**4. Where one ask is right** (`Tells`, `every_way_tells`). `Tells B τ`: on any course of any way, the keys tell of every difference in pay, `τ` of an answer at the least. Then what isn't known falls as `1 / m` whatever is done, and one ask loses at most twice its sum. `sides` is such a body, `dare_mute`: the plain body isn't.
* So the split is what the ways tell THEMSELVES against what is needed to rank them: all told, a log for one ask; the way that stays mute, `log² N` for the best agent and `N / log N` for one ask.

**WHAT THE NUMBERS HANG ON.** All of `C`, `c`, `K`, `N₀` are free of `N` and of the agent, and of nothing else. They hang on the body, the noise and the belief at the start, and they are not bounded over bodies: `one_ask_fails` and `waits` still stand.
* `any_body`, `far_enough`: worse with more ways, with rarer courses (one over the least chance of a course), longer lists, more noise, and with the density of the belief where two ways tie. Nothing is claimed uniformly in any of these.
* `every_way_tells`: over the pairs of ways, one over (the width of their difference at the start, times the less of `τ / Y²` and one over that width squared).
* `short_sight`: `dense` times `share`, over `16 (1 / Y² + s²)`, `s` the sum of the answers so far. `share` holds `exp (-25 / 2)`: a true order, a useless size. Computed instead, 40000 worlds, belief and noise of width 1: one ask's loss over `N / log N` is .16, .09, .073, .070 at `N` = 10², 10⁴, 10⁶, 10⁸.
* The order in `N` says nothing on short lives: one ask may be the better one there.

What it does not say.
* `short_sight` is for agents that have the very LEAST of their line. Missing it by a part `e / (m + 1)`, or another weight, doesn't help (`no_share`, `no_weight`, review). Missing it by a fixed share isn't treated.
* Other bodies than the plain one: that one ask freezes wherever the best way tells nothing of a second one is a guess, as is `N / log N` as its worst order. By hand only: it loses `o(N)` in every body here, since a record on which no way's answer can turn the choice leaves nothing unknown.
* No agent under `log N` where two ways tie in some world the belief allows: by hand, by the same pair of worlds. In which bodies the best order is `log N`, and in which `log² N`, is shown for these two kinds only.
* Lists in which a way may be lived `j` times over, `j` doubling, look `2 m` far at the price of a single step; I expect that mends the plain body, up to logs. Not shown.
* INFINITELY MANY WAYS aren't covered: a sum over the ways enters 1, one over the pairs enters 4. Bends give `√N`, `N^(1/4)` or `log N`, with kicks and square costs (`LinearKicks`). Since a set of ways may hold a body like the plain one, no order for one ask can be had from compactness alone.
* Pay linear in `v`, answers normal with known noise, one belief held exactly. How the plans are computed isn't treated.
* Not new in kind. That `log² N` is the order for the mean over a smooth prior is Lai's (1987), here from memory: I have not read it for this. One ask is the knowledge gradient with the acts left, there (Frazier and Powell 2010; Ryzhov, Powell and Frazier 2012, as cited in `OneLine`). I have not found `N / log N` for it stated; I searched only briefly.
* `lin_law` is copied from `Polylog`, whose names clash with those of `OneLine`.
* No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLine
namespace AnyBody
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone
open ProbabilityTheory (gaussianReal gaussianPDFReal gaussianPDF)

/-! ### One number, seen through a belief -/

section One
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y : ℝ}

open ProbabilityTheory in
omit [MeasurableSpace H] in
/-- A linear pay `c ⬝ᵥ w` of Gaussian weights is Gaussian. -/
lemma lin_law {P : Matrix k k ℝ} (hP : P.PosDef) (μ c : k → ℝ) :
    (volume.withDensity fun w => ENNReal.ofReal (Belief.normalVec P μ w)).map (fun w => c ⬝ᵥ w) =
      gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal := by
  set ν : Measure (k → ℝ) := volume.withDensity fun w => ENNReal.ofReal (Belief.normalVec P μ w) with hν
  have hn := Belief.normalVec_integral hP μ
  have hm : Measurable (Belief.normalVec P μ) := (normalVec_cont P μ).measurable
  have : IsProbabilityMeasure ν := ⟨by
    rw [hν, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      ← ofReal_integral_eq_lintegral_ofReal hn.1 (Filter.Eventually.of_forall (normalVec_nonneg P μ)), hn.2, ENNReal.ofReal_one]⟩
  have hs := form_nonneg hP c
  have hX : Measurable fun w : k → ℝ => c ⬝ᵥ w := (by fun_prop : Continuous fun w : k → ℝ => c ⬝ᵥ w).measurable
  have conv : ∀ f : (k → ℝ) → ℝ, ∫ w, f w ∂ν = ∫ w, Belief.normalVec P μ w * f w := fun f => by
    rw [hν, integral_withDensity_eq_integral_toReal_smul hm.ennreal_ofReal (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    simp only [ENNReal.toReal_ofReal (normalVec_nonneg P μ _), smul_eq_mul]
  have hmgf : mgf (fun w => c ⬝ᵥ w) ν = mgf id (gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal) := by
    funext t
    rw [mgf_id_gaussianReal, mgf, conv, (tilt_integral hP μ c t).2, Real.coe_toNNReal _ hs]
    congr 1; ring
  have huniv : integrableExpSet (fun w => c ⬝ᵥ w) ν = Set.univ := by
    refine Set.eq_univ_of_forall fun t => ?_
    change Integrable _ ν
    rw [hν, integrable_withDensity_iff_integrable_smul' hm.ennreal_ofReal (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    simpa only [ENNReal.toReal_ofReal (normalVec_nonneg P μ _), smul_eq_mul] using (tilt_integral hP μ c t).1
  have h := Measure.ext_of_complexMGF_eq (μ := ν) (μ' := gaussianReal (c ⬝ᵥ μ) (c ⬝ᵥ P *ᵥ c).toNNReal) hX.aemeasurable
    aemeasurable_id (funext fun z => eqOn_complexMGF_of_mgf hmgf (by simp [huniv]))
  simpa using h

/-- What hangs on one number `x · v` only. -/
lemma by_number (M : Mind k H Y) (h : H) (x : k → ℝ) {g : ℝ → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ w, M.bel h w * g (x ⬝ᵥ w) = ∫⁻ t, g t ∂gaussianReal (x ⬝ᵥ M.mean h) (x ⬝ᵥ M.C h *ᵥ x).toNNReal := by
  have hX : Measurable fun w : k → ℝ => x ⬝ᵥ w := meas_dot measurable_const measurable_id
  rw [← lin_law (M.pos h), lintegral_map hg hX]
  exact (lintegral_withDensity_eq_lintegral_mul _ (M.bel_meas h) (hg.comp hX)).symm

lemma mean_exp (a θ : ℝ) (V : ℝ≥0) : ∫⁻ t, ENNReal.ofReal (Real.exp (θ * t)) ∂gaussianReal a V = ENNReal.ofReal (Real.exp (a * θ + V * θ ^ 2 / 2)) := by
  rw [← ofReal_integral_eq_lintegral_ofReal (ProbabilityTheory.integrable_exp_mul_gaussianReal θ) (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)]
  have := congrFun (ProbabilityTheory.mgf_id_gaussianReal (μ := a) (v := V)) θ
  simp only [ProbabilityTheory.mgf, id] at this
  rw [this]

/-- What is hoped above nought, where the mean is `a ≤ 0` and the width no more than `ρ`. -/
lemma above {a ρ : ℝ} {V : ℝ≥0} (ha : a ≤ 0) (hρ : 0 < ρ) (hV : (V : ℝ) ≤ ρ ^ 2) : ∫⁻ t, ENNReal.ofReal t ∂gaussianReal a V ≤ ENNReal.ofReal (2 * ρ * Real.exp (-(a ^ 2 / (2 * ρ ^ 2)))) := by
  set θ := (ρ - a) / ρ ^ 2 with hθ
  have θ0 : 0 < θ := by have : 0 < ρ - a := by linarith
                        positivity
  have h1 : ∀ t : ℝ, ENNReal.ofReal t ≤ ENNReal.ofReal (1 / θ) * ENNReal.ofReal (Real.exp (θ * t)) := fun t => by
    rw [← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have := Real.add_one_le_exp (θ * t)
    rw [one_div, inv_mul_eq_div, le_div_iff₀ θ0]; linarith
  calc _ ≤ ∫⁻ t, ENNReal.ofReal (1 / θ) * ENNReal.ofReal (Real.exp (θ * t)) ∂gaussianReal a V := lintegral_mono h1
    _ = ENNReal.ofReal (1 / θ * Real.exp (a * θ + V * θ ^ 2 / 2)) := by
      rw [lintegral_const_mul _ (by fun_prop), mean_exp, ← ENNReal.ofReal_mul (by positivity)]
    _ ≤ _ := by
      refine ENNReal.ofReal_le_ofReal ?_
      have e1 : 1 / θ ≤ ρ := by
        rw [one_div, inv_le_comm₀ θ0 hρ, hθ, le_div_iff₀ (by positivity)]
        have : ρ⁻¹ * ρ ^ 2 = ρ := by field_simp
        linarith
      have e2 : a * θ + V * θ ^ 2 / 2 ≤ 1 / 2 + -(a ^ 2 / (2 * ρ ^ 2)) := by
        have : a * θ + ρ ^ 2 * θ ^ 2 / 2 = 1 / 2 + -(a ^ 2 / (2 * ρ ^ 2)) := by rw [hθ]; field_simp; ring
        have : (V : ℝ) * θ ^ 2 ≤ ρ ^ 2 * θ ^ 2 := by gcongr
        linarith
      have e3 : Real.exp (1 / 2) ≤ 2 := by
        have h2 := Real.add_one_le_exp (-(1 / 2 : ℝ))
        have h3 : Real.exp (-(1 / 2)) * Real.exp (1 / 2) = 1 := by rw [← Real.exp_add]; simp
        nlinarith [Real.exp_pos (1 / 2)]
      calc _ ≤ ρ * (Real.exp (1 / 2) * Real.exp (-(a ^ 2 / (2 * ρ ^ 2)))) := by rw [← Real.exp_add]; gcongr
        _ ≤ ρ * (2 * Real.exp (-(a ^ 2 / (2 * ρ ^ 2)))) := by gcongr
        _ = _ := by ring

/-- What it is above `A` widths over its mean. -/
lemma beyond (V : ℝ≥0) {A : ℝ} (hA : 0 ≤ A) : ∫⁻ t, ENNReal.ofReal t ∂gaussianReal (-(A * √(V : ℝ))) V ≤ ENNReal.ofReal (2 * √(V : ℝ) * Real.exp (-(A ^ 2 / 2))) := by
  rcases eq_or_ne V 0 with rfl | hV
  · simp
  have v0 : (0 : ℝ) < V := lt_of_le_of_ne V.2 fun h => hV (NNReal.coe_eq_zero.1 h.symm)
  have s0 : 0 < √(V : ℝ) := Real.sqrt_pos.2 v0
  refine (above (by have := mul_nonneg hA s0.le; linarith) s0 (by rw [Real.sq_sqrt v0.le])).trans (le_of_eq ?_)
  congr 3; field_simp

/-- **One over the gap**, in the mean, where gaps under `1 / N` don't count: a log, with a number that hangs on the chance of a small gap. -/
lemma jar (a : ℝ) (V : ℝ≥0) : ∃ b : ℝ≥0, ∀ N : ℕ, 0 < N → ∫⁻ t, ENNReal.ofReal (if 1 / (N : ℝ) < t then 1 / t else 0) ∂gaussianReal a V ≤ ENNReal.ofReal (b * (1 + Real.log N)) := by
  rcases eq_or_ne V 0 with rfl | hV
  · refine ⟨(1 / a).toNNReal, fun N hN => ?_⟩
    have N0 : (0 : ℝ) < N := by exact_mod_cast hN
    have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
    rw [ProbabilityTheory.gaussianReal_zero_var, lintegral_dirac]
    refine ENNReal.ofReal_le_ofReal ?_
    split_ifs with h
    · have a0 : 0 < a := lt_trans (by positivity) h
      rw [Real.coe_toNNReal _ (by positivity)]
      exact le_mul_of_one_le_right (by positivity) (by linarith)
    · positivity
  · have v0 : (0 : ℝ) < V := lt_of_le_of_ne V.2 fun h => hV (NNReal.coe_eq_zero.1 h.symm)
    set b : ℝ := (√(2 * Real.pi * V))⁻¹ with hb
    have b0 : 0 < b := by positivity
    refine ⟨(1 + b).toNNReal, fun N hN => ?_⟩
    have N0 : (0 : ℝ) < N := by exact_mod_cast hN
    have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
    have l0 := Real.log_nonneg N1
    have n1 : 1 / (N : ℝ) ≤ 1 := by rw [div_le_one N0]; exact N1
    have n0 : 0 < 1 / (N : ℝ) := by positivity
    have pdf : ∀ t, gaussianPDF a V t ≤ ENNReal.ofReal b := fun t => by
      refine ENNReal.ofReal_le_ofReal ?_
      rw [ProbabilityTheory.gaussianPDFReal_def]
      refine mul_le_of_le_one_right b0.le (Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (t - a)]) (by positivity)))
    have two : ∀ t : ℝ, ENNReal.ofReal (if 1 / (N : ℝ) < t then 1 / t else 0) ≤ 1 + (Set.Ioc (1 / (N : ℝ)) 1).indicator (fun t => ENNReal.ofReal (1 / t)) t := fun t => by
      by_cases h : t ∈ Set.Ioc (1 / (N : ℝ)) 1
      · rw [Set.indicator_of_mem h]; simp only [h.1, ite_true]; exact le_add_self
      · rw [Set.indicator_of_notMem h, add_zero]
        split_ifs with h1
        · have : 1 < t := by by_contra h2; exact h ⟨h1, not_lt.1 h2⟩
          rw [← ENNReal.ofReal_one]; refine ENNReal.ofReal_le_ofReal ?_
          rw [div_le_one (by linarith)]; exact this.le
        · simp
    have mi : Measurable ((Set.Ioc (1 / (N : ℝ)) 1).indicator fun t => ENNReal.ofReal (1 / t)) := (by fun_prop : Measurable fun t : ℝ => ENNReal.ofReal (1 / t)).indicator measurableSet_Ioc
    have int : ∫⁻ t in Set.Ioc (1 / (N : ℝ)) 1, ENNReal.ofReal (1 / t) = ENNReal.ofReal (Real.log N) := by
      have i1 : IntervalIntegrable (fun t : ℝ => 1 / t) volume (1 / N) 1 := by
        refine intervalIntegral.intervalIntegrable_one_div (fun x hx => ?_) continuousOn_id
        rw [Set.uIcc_of_le n1] at hx; exact (lt_of_lt_of_le n0 hx.1).ne'
      rw [← ofReal_integral_eq_lintegral_ofReal ((intervalIntegrable_iff_integrableOn_Ioc_of_le n1).1 i1)]
      · rw [← intervalIntegral.integral_of_le n1, integral_one_div_of_pos n0 one_pos]; congr 2; field_simp
      · exact (ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun t ht => (one_div_pos.2 (n0.trans ht.1)).le)
    calc _ ≤ ∫⁻ t, (1 + (Set.Ioc (1 / (N : ℝ)) 1).indicator (fun t => ENNReal.ofReal (1 / t)) t) ∂gaussianReal a V := lintegral_mono two
      _ = 1 + ∫⁻ t, gaussianPDF a V t * (Set.Ioc (1 / (N : ℝ)) 1).indicator (fun t => ENNReal.ofReal (1 / t)) t := by
        rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, ProbabilityTheory.gaussianReal_of_var_ne_zero _ hV, lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) mi]; rfl
      _ ≤ 1 + ∫⁻ t, ENNReal.ofReal b * (Set.Ioc (1 / (N : ℝ)) 1).indicator (fun t => ENNReal.ofReal (1 / t)) t := by gcongr with t; exact pdf t
      _ = ENNReal.ofReal (1 + b * Real.log N) := by
        rw [lintegral_const_mul _ mi, lintegral_indicator measurableSet_Ioc, int, ← ENNReal.ofReal_mul b0.le, ENNReal.ofReal_add one_pos.le (by positivity), ENNReal.ofReal_one]
      _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [Real.coe_toNNReal _ (by positivity)]; nlinarith
end One

/-! ### What an episode tells of its own pay -/

section Own
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y)

/-- What a course pays, as a key. -/
def sums (u : U) (o : O) : k → ℝ := ∑ l ∈ range L, B.key l u o

/-- How wide what is believed of `x · v` is. -/
noncomputable def wid (h : H) (x : k → ℝ) : ℝ := √(x ⬝ᵥ M.C h *ᵥ x)

variable {B M}

lemma wid_sq (h : H) (x : k → ℝ) : wid M h x ^ 2 = x ⬝ᵥ M.C h *ᵥ x := Real.sq_sqrt (form_nonneg (M.pos h) x)

lemma wid_nn (h : H) (x : k → ℝ) : 0 ≤ wid M h x := Real.sqrt_nonneg _

lemma wid_meas (x : k → ℝ) : Measurable fun h => wid M h x := (meas_dot measurable_const (meas_mulVec M.mC measurable_const)).sqrt

/-- Some course that comes tells of a number at least as wide as the pay in the mean. -/
lemma some_course (h : H) (u : U) : ∃ o, 0 < B.p u o ∧ wid M h (B.keys u) ^ 2 ≤ wid M h (sums B u o) ^ 2 := by
  by_contra hh
  push Not at hh
  set C := M.C h
  set z := B.keys u with hz
  have h1 : ∑ o, B.p u o * ((sums B u o - z) ⬝ᵥ C *ᵥ (sums B u o - z)) = ∑ o, B.p u o * (sums B u o ⬝ᵥ C *ᵥ sums B u o) - z ⬝ᵥ C *ᵥ z := by
    have e : ∀ o, B.p u o * ((sums B u o - z) ⬝ᵥ C *ᵥ (sums B u o - z)) = B.p u o * (sums B u o ⬝ᵥ C *ᵥ sums B u o) - 2 * ((B.p u o • sums B u o) ⬝ᵥ C *ᵥ z) + B.p u o * (z ⬝ᵥ C *ᵥ z) := fun o => by
      rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, form_swap (M.pos h).1 z, smul_dotProduct, smul_eq_mul]; ring
    have e2 : ∑ o, (B.p u o • sums B u o) ⬝ᵥ C *ᵥ z = z ⬝ᵥ C *ᵥ z := by rw [← sum_dotProduct]; rfl
    simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, B.one, e2]; ring
  have h2 : 0 ≤ ∑ o, B.p u o * ((sums B u o - z) ⬝ᵥ C *ᵥ (sums B u o - z)) := sum_nonneg fun o _ => mul_nonneg (B.nn u o) (form_nonneg (M.pos h) _)
  have h3 : ∑ o, B.p u o * (sums B u o ⬝ᵥ C *ᵥ sums B u o) < ∑ o, B.p u o * (z ⬝ᵥ C *ᵥ z) := by
    obtain ⟨o, ho⟩ : ∃ o, 0 < B.p u o := by
      by_contra h; push Not at h
      have := sum_nonpos (s := univ) fun o _ => h o
      rw [B.one] at this; linarith
    refine sum_lt_sum (fun o _ => ?_) ⟨o, mem_univ _, ?_⟩
    · rcases (B.nn u o).eq_or_lt with e | p
      · rw [← e]; simp
      · have := hh o p; rw [wid_sq, wid_sq] at this; exact mul_le_mul_of_nonneg_left this.le p.le
    · have := hh o ho; rw [wid_sq, wid_sq] at this; exact mul_lt_mul_of_pos_left this ho
  rw [← sum_mul, B.one, one_mul] at h3
  linarith

/-- How much a course tells of what it pays: at least this. -/
noncomputable def least_told (L : ℕ) (Y : ℝ) : ℝ := ((L + 1) * Y ^ 2)⁻¹

lemma told_own (hY : 0 < Y) (u : U) (o : O) (y : k → ℝ) : least_told L Y * (sums B u o ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ B.told Y L u o *ᵥ y := by
  have e1 : y ⬝ᵥ B.told Y L u o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, (B.key l u o ⬝ᵥ y) ^ 2 := by
    rw [Body.told, sum_mulVec, dotProduct_sum, mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
    simp only [dotProduct_smul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    rw [dotProduct_comm y]; ring
  have e2 : (sums B u o ⬝ᵥ y) ^ 2 ≤ L * ∑ l ∈ range L, (B.key l u o ⬝ᵥ y) ^ 2 := by
    rw [sums, sum_dotProduct]
    simpa using Finset.sum_mul_sq_le_sq_mul_sq (range L) (fun _ => (1 : ℝ)) fun l => B.key l u o ⬝ᵥ y
  have s0 : 0 ≤ ∑ l ∈ range L, (B.key l u o ⬝ᵥ y) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  rw [e1, least_told, mul_inv, mul_comm ((L + 1 : ℝ)⁻¹), mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [inv_mul_le_iff₀ (by positivity)]; nlinarith

/-- **What is known of a number adds up**, by any telling that tells of it. -/
lemma known_up {P T : Matrix k k ℝ} {z : k → ℝ} {q : ℝ} (hP : P.PosDef) (hT : T.PosSemidef) (hz : z ≠ 0) (h : ∀ y : k → ℝ, q * (z ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ T *ᵥ y) :
    1 / (z ⬝ᵥ P⁻¹ *ᵥ z) + q ≤ 1 / (z ⬝ᵥ (P + T)⁻¹ *ᵥ z) := by
  have hB : (P + T).PosDef := hP.add_posSemidef hT
  have a0 : 0 < z ⬝ᵥ P⁻¹ *ᵥ z := by simpa using hP.inv.dotProduct_mulVec_pos hz
  have b0 : 0 < z ⬝ᵥ (P + T)⁻¹ *ᵥ z := by simpa using hB.inv.dotProduct_mulVec_pos hz
  set a := z ⬝ᵥ P⁻¹ *ᵥ z with ha
  set y := (P + T)⁻¹ *ᵥ z with hy
  set b := z ⬝ᵥ y with hb
  have e1 : y ⬝ᵥ (P + T) *ᵥ y = b := by rw [hy, (undo hB z).1, dotProduct_comm]
  rw [add_mulVec, dotProduct_add] at e1
  have e2 := inv_form_ge hP z ((a / b) • y)
  simp only [dotProduct_smul, smul_dotProduct, mulVec_smul, smul_eq_mul] at e2
  rw [← ha, ← hb] at e2
  have e3 : a / b * (a / b * (y ⬝ᵥ P *ᵥ y)) ≥ a := by
    have : a / b * b = a := by field_simp
    linarith
  have e4 : b ^ 2 / a ≤ y ⬝ᵥ P *ᵥ y := by
    rw [div_le_iff₀ a0]
    have : a / b * (a / b * (y ⬝ᵥ P *ᵥ y)) = a ^ 2 * (y ⬝ᵥ P *ᵥ y) / b ^ 2 := by field_simp
    rw [this, ge_iff_le, le_div_iff₀ (by positivity)] at e3
    nlinarith
  have e5 := h y
  have e6 : b ^ 2 * (1 / a + q) ≤ b := by
    have : b ^ 2 * (1 / a + q) = b ^ 2 / a + q * b ^ 2 := by ring
    rw [this]; linarith
  rw [le_div_iff₀ b0]
  nlinarith

lemma told_psd (u : U) (o : O) (l) : (B.told Y l u o).PosSemidef := by
  refine posSemidef_sum _ fun i _ => ?_
  have := posSemidef_vecMulVec_self_star (B.key i u o)
  exact (by simpa using this : (vecMulVec (B.key i u o) (B.key i u o)).PosSemidef).smul (by positivity)

lemma goes_C (hY : 0 < Y) {u : U} {o : O} {h h' : H} (g : Goes B M u o L h h') : M.C h' = ((M.C h)⁻¹ + B.told Y L u o)⁻¹ := by
  rw [← goes_told B M hY _ _ _ _ _ g, nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (M.pos h').isUnit)]

lemma goes_wid (hY : 0 < Y) {u : U} {o : O} {h h' : H} (g : Goes B M u o L h h') (x : k → ℝ) : wid M h' x ≤ wid M h x := by
  refine Real.sqrt_le_sqrt ?_
  rw [goes_C hY g]
  have := inv_under (M.pos h).inv ((M.pos h).inv.add_posSemidef (told_psd (B := B) (Y := Y) u o L)) (fun y => by
    rw [add_mulVec, dotProduct_add]
    have : 0 ≤ y ⬝ᵥ B.told Y L u o *ᵥ y := by simpa using (told_psd (B := B) (Y := Y) u o L).dotProduct_mulVec_nonneg y
    linarith) x
  rwa [nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)] at this

lemma goes_known (hY : 0 < Y) {u : U} {o : O} {h h' : H} (g : Goes B M u o L h h') {z : k → ℝ} (hz : z ≠ 0) {q : ℝ} (ht : ∀ y : k → ℝ, q * (z ⬝ᵥ y) ^ 2 ≤ y ⬝ᵥ B.told Y L u o *ᵥ y) :
    1 / wid M h z ^ 2 + q ≤ 1 / wid M h' z ^ 2 := by
  have := known_up (M.pos h).inv (told_psd (B := B) (Y := Y) u o L) hz ht
  rwa [nonsing_inv_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), ← goes_C hY g, ← wid_sq, ← wid_sq] at this
end Own

section Hoping
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- How many widths it hopes for after `m` episodes. -/
noncomputable def hope (m : ℕ) : ℝ := √(2 * Real.log ((m + 2 : ℕ) : ℝ))

/-- **The rival**: after `m` episodes the way with the most of its mean pay and `hope m` widths of it. It isn't told how long it lives. -/
def Hopes (act : ℕ → H → U) : Prop :=
  ∀ m h u, B.pay (M.mean h) u + hope m * wid M h (B.keys u) ≤ B.pay (M.mean h) (act m h) + hope m * wid M h (B.keys (act m h))

variable {B M top} {act : ℕ → H → U}

lemma hope_nn (m : ℕ) : 0 ≤ hope m := Real.sqrt_nonneg _

lemma hope_mono {m n : ℕ} (h : m ≤ n) : hope m ≤ hope n := by
  refine Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) ?_) (by norm_num))
  exact_mod_cast (by omega : m + 2 ≤ n + 2)

lemma hope_sq (m : ℕ) : hope m ^ 2 = 2 * Real.log ((m + 2 : ℕ) : ℝ) := by
  refine Real.sq_sqrt (mul_nonneg (by norm_num) (Real.log_nonneg ?_))
  push_cast; linarith [(Nat.cast_nonneg m : (0 : ℝ) ≤ m)]

lemma hope_exp (m : ℕ) : Real.exp (-(hope m ^ 2 / 2)) = ((m + 2 : ℕ) : ℝ)⁻¹ := by
  rw [hope_sq, show -(2 * Real.log ((m + 2 : ℕ) : ℝ) / 2) = -Real.log ((m + 2 : ℕ) : ℝ) by ring, Real.exp_neg, Real.exp_log (by positivity)]

lemma hopes_there [Finite U] [Nonempty U] (B : Body k U O L) (M : Mind k H Y) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Hopes B M act := by
  classical
  obtain ⟨a, sa⟩ := exists_surjective_nat U
  set f : ℕ → H → U → ℝ := fun m h u => B.pay (M.mean h) u + hope m * wid M h (B.keys u) with hf
  have mf : ∀ m u, Measurable fun h => f m h u := fun m u => ((meas_dot measurable_const M.mmean).sub_const _).add ((wid_meas _).const_mul _)
  have ex : ∀ m h, ∃ i, ∀ j, f m h (a j) ≤ f m h (a i) := fun m h => by
    obtain ⟨u, hu⟩ := Finite.exists_max (f m h)
    obtain ⟨i, rfl⟩ := sa u
    exact ⟨i, fun j => hu _⟩
  refine ⟨fun m h => a (Nat.find (ex m h)), fun m => measurable_from_nat.comp (measurable_find (ex m) fun i => ?_), fun m h u => ?_⟩
  · simp only [Set.ofPred_forall]
    exact MeasurableSet.iInter fun j => measurableSet_le (mf m _) (mf m _)
  · obtain ⟨j, rfl⟩ := sa u
    exact Nat.find_spec (ex m h) j

/-- How wide the pays are, all together. -/
noncomputable def wide [Fintype U] (B : Body k U O L) (M : Mind k H Y) (h : H) : ℝ := ∑ u, wid M h (B.keys u)

/-- **An episode's loss**: what it hoped wrongly, which is little, and else only gaps no more than `4 hope` widths of the way it lives. -/
lemma lacks_hoping [Fintype U] (hhat : ∀ v, ∃ u, B.pay v u = top v) (ht : Measurable top) (hl : Hopes B M act) {m n : ℕ} (hm : m ≤ n) (h : H) :
    lacks B M top h (act m h) ≤ ENNReal.ofReal (8 * wide B M h * ((m + 2 : ℕ) : ℝ)⁻¹) +
      ∫⁻ w, M.bel h w * ENNReal.ofReal (if top w - B.pay w (act m h) ≤ 4 * hope n * wid M h (B.keys (act m h)) then top w - B.pay w (act m h) else 0) := by
  set a := act m h with ha
  set A := hope m with hA
  have A0 : 0 ≤ A := hope_nn m
  set s : U → ℝ := fun u => wid M h (B.keys u) with hs
  have s0 : ∀ u, 0 ≤ s u := fun u => wid_nn h _
  set e : U → (k → ℝ) → ℝ := fun u w => B.keys u ⬝ᵥ w - B.keys u ⬝ᵥ M.mean h with he
  set X : (k → ℝ) → ℝ≥0∞ := fun w => ∑ u, (ENNReal.ofReal (e u w - A * s u) + ENNReal.ofReal (-(e u w) - A * s u)) with hX
  have me : ∀ u, Measurable (e u) := fun u => (meas_dot measurable_const measurable_id).sub_const _
  have m1 : ∀ u, Measurable fun w => M.bel h w * ENNReal.ofReal (e u w - A * s u) := fun u => (M.bel_meas h).mul ((me u).sub_const _).ennreal_ofReal
  have m2 : ∀ u, Measurable fun w => M.bel h w * ENNReal.ofReal (-(e u w) - A * s u) := fun u => (M.bel_meas h).mul ((me u).neg.sub_const _).ennreal_ofReal
  have mt : Measurable fun w => top w - B.pay w a := ht.sub ((meas_dot measurable_const measurable_id).sub_const _)
  have point : ∀ w, ENNReal.ofReal (top w - B.pay w a) ≤ 2 * X w + ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope n * s a then top w - B.pay w a else 0) := fun w => by
    split_ifs with hc
    · exact le_add_self
    rw [ENNReal.ofReal_zero, add_zero]
    obtain ⟨b, hb⟩ := hhat w
    have h1 := hl m h b
    rw [← ha, ← hA] at h1
    have h2 : top w - B.pay w a ≤ (e b w - A * s b) + (-(e a w) - A * s a) + 2 * (A * s a) := by
      rw [← hb]; simp only [he, hs, Body.pay] at h1 ⊢; linarith
    have h3 : A * s a ≤ hope n * s a := mul_le_mul_of_nonneg_right (hope_mono hm) (s0 a)
    have h4 : top w - B.pay w a ≤ 2 * ((e b w - A * s b) + (-(e a w) - A * s a)) := by push Not at hc; linarith
    calc _ ≤ ENNReal.ofReal (2 * ((e b w - A * s b) + (-(e a w) - A * s a))) := ENNReal.ofReal_le_ofReal h4
      _ ≤ 2 * (ENNReal.ofReal (e b w - A * s b) + ENNReal.ofReal (-(e a w) - A * s a)) := by
        rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]; gcongr; exact ENNReal.ofReal_add_le
      _ ≤ 2 * X w := by
        gcongr
        rw [hX]; simp only [sum_add_distrib]
        exact add_le_add (single_le_sum (f := fun u => ENNReal.ofReal (e u w - A * s u)) (fun _ _ => zero_le) (mem_univ b)) (single_le_sum (f := fun u => ENNReal.ofReal (-(e u w) - A * s u)) (fun _ _ => zero_le) (mem_univ a))
  have one : ∀ u, ∫⁻ w, M.bel h w * ENNReal.ofReal (e u w - A * s u) ≤ ENNReal.ofReal (2 * s u * ((m + 2 : ℕ) : ℝ)⁻¹) ∧ ∫⁻ w, M.bel h w * ENNReal.ofReal (-(e u w) - A * s u) ≤ ENNReal.ofReal (2 * s u * ((m + 2 : ℕ) : ℝ)⁻¹) := fun u => by
    set z := B.keys u with hz
    set V : ℝ≥0 := (z ⬝ᵥ M.C h *ᵥ z).toNNReal with hV
    have sV : √(V : ℝ) = s u := by rw [hV, Real.coe_toNNReal _ (form_nonneg (M.pos h) z)]; rfl
    have b1 := beyond V A0
    rw [sV, hA, hope_exp, ← hA] at b1
    constructor
    · have := by_number M h z (g := fun t => ENNReal.ofReal (t + (-(z ⬝ᵥ M.mean h) - A * s u))) (by fun_prop)
      rw [show (fun w => M.bel h w * ENNReal.ofReal (e u w - A * s u)) = fun w => M.bel h w * ENNReal.ofReal (z ⬝ᵥ w + (-(z ⬝ᵥ M.mean h) - A * s u)) from funext fun w => by congr 2; simp only [he]; ring, this]
      refine le_trans (le_of_eq ?_) b1
      rw [← lintegral_map (f := ENNReal.ofReal) (g := fun t => t + (-(z ⬝ᵥ M.mean h) - A * s u)) (by fun_prop) (by fun_prop), ProbabilityTheory.gaussianReal_map_add_const]
      congr 2; ring
    · have := by_number M h z (g := fun t => ENNReal.ofReal (z ⬝ᵥ M.mean h - A * s u - t)) (by fun_prop)
      rw [show (fun w => M.bel h w * ENNReal.ofReal (-(e u w) - A * s u)) = fun w => M.bel h w * ENNReal.ofReal (z ⬝ᵥ M.mean h - A * s u - z ⬝ᵥ w) from funext fun w => by congr 2; simp only [he]; ring, this]
      refine le_trans (le_of_eq ?_) b1
      rw [← lintegral_map (f := ENNReal.ofReal) (g := fun t => z ⬝ᵥ M.mean h - A * s u - t) (by fun_prop) (by fun_prop), ProbabilityTheory.gaussianReal_map_const_sub]
      congr 2; ring
  have mX : Measurable fun w => M.bel h w * (2 * X w) := (M.bel_meas h).mul ((Finset.measurable_sum _ fun u _ => ((me u).sub_const _).ennreal_ofReal.add ((me u).neg.sub_const _).ennreal_ofReal).const_mul _)
  calc _ ≤ ∫⁻ w, (M.bel h w * (2 * X w) + M.bel h w * ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope n * s a then top w - B.pay w a else 0)) := lintegral_mono fun w => by rw [← mul_add]; exact mul_le_mul_right (point w) _
    _ = (∫⁻ w, M.bel h w * (2 * X w)) + _ := lintegral_add_left mX _
    _ ≤ _ := by
      refine add_le_add ?_ le_rfl
      calc _ = 2 * ∑ u, ((∫⁻ w, M.bel h w * ENNReal.ofReal (e u w - A * s u)) + ∫⁻ w, M.bel h w * ENNReal.ofReal (-(e u w) - A * s u)) := by
            simp only [mul_left_comm _ (2 : ℝ≥0∞)]
            rw [lintegral_const_mul' _ _ ENNReal.ofNat_ne_top]
            congr 1
            have e3 : ∀ w, M.bel h w * X w = ∑ u, (M.bel h w * ENNReal.ofReal (e u w - A * s u) + M.bel h w * ENNReal.ofReal (-(e u w) - A * s u)) := fun w => by simp only [hX, mul_sum, mul_add]
            simp only [e3]
            have m12 : ∀ u, Measurable fun w => M.bel h w * ENNReal.ofReal (e u w - A * s u) + M.bel h w * ENNReal.ofReal (-(e u w) - A * s u) := fun u => (m1 u).add (m2 u)
            rw [lintegral_finsetSum _ fun u _ => m12 u]
            exact Finset.sum_congr rfl fun u _ => lintegral_add_left (m1 u) _
        _ ≤ 2 * ∑ u, ENNReal.ofReal (4 * s u * ((m + 2 : ℕ) : ℝ)⁻¹) := by
            gcongr with u
            refine (add_le_add (one u).1 (one u).2).trans (le_of_eq ?_)
            have := s0 u
            rw [← ENNReal.ofReal_add (by positivity) (by positivity)]; congr 1; ring
        _ = _ := by
            rw [← ENNReal.ofReal_sum_of_nonneg fun u _ => by have := s0 u; positivity, ← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num)]
            congr 1; rw [wide, ← sum_mul, ← mul_sum]; ring

/-! ### What is still to be told, in a world -/

variable (B M) in
/-- How often `u` may still be lived in the mean until it is known to `1 / K`. -/
noncomputable def still (u : U) (K : ℝ) (h : H) : ℝ≥0∞ := by
  classical exact ∑ o ∈ univ.filter fun o => 0 < B.p u o ∧ sums B u o ≠ 0, ENNReal.ofReal (1 / B.p u o * ((K + least_told L Y - 1 / wid M h (sums B u o) ^ 2) / least_told L Y))

lemma least_told_pos (hY : 0 < Y) : 0 < least_told L Y := by unfold least_told; positivity

lemma still_goes (hY : 0 < Y) {u u' : U} {o' : O} {K : ℝ} {h h' : H} (g : Goes B M u' o' L h h') : still B M u K h' ≤ still B M u K h := by
  classical
  have q0 := least_told_pos (L := L) hY
  unfold still
  refine sum_le_sum fun o ho => ENNReal.ofReal_le_ofReal ?_
  obtain ⟨-, p0, z0⟩ := mem_filter.1 ho
  have := goes_known hY g z0 (q := 0) fun y => by
    simpa using (told_psd (B := B) (Y := Y) u' o' L).dotProduct_mulVec_nonneg y
  exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (by linarith) q0.le) (by positivity)

lemma still_known (hY : 0 < Y) {u : U} {K : ℝ} (hK : 0 < K) {h : H} (hh : 1 ≤ K * wid M h (B.keys u) ^ 2) :
    ∃ o, 0 < B.p u o ∧ ∀ h', Goes B M u o L h h' → still B M u K h' + ENNReal.ofReal (1 / B.p u o) ≤ still B M u K h := by
  classical
  obtain ⟨o, p0, ho⟩ := some_course (B := B) (M := M) h u
  have q0 := least_told_pos (L := L) hY
  refine ⟨o, p0, fun h' g => ?_⟩
  have w1 : 1 ≤ K * wid M h (sums B u o) ^ 2 := hh.trans (by gcongr)
  have w0 : 0 < wid M h (sums B u o) ^ 2 := by
    rcases (sq_nonneg (wid M h (sums B u o))).eq_or_lt with e | p
    · rw [← e] at w1; simp at w1; linarith
    · exact p
  have z0 : sums B u o ≠ 0 := fun e => by rw [e, wid_sq] at w0; simp at w0
  have w2 : 1 / wid M h (sums B u o) ^ 2 ≤ K := by rw [div_le_iff₀ w0]; exact w1
  have mem : o ∈ univ.filter fun o => 0 < B.p u o ∧ sums B u o ≠ 0 := mem_filter.2 ⟨mem_univ _, p0, z0⟩
  unfold still
  rw [← add_sum_erase _ _ mem, ← add_sum_erase _ (fun o => ENNReal.ofReal (1 / B.p u o * ((K + least_told L Y - 1 / wid M h (sums B u o) ^ 2) / least_told L Y))) mem, add_right_comm]
  refine add_le_add ?_ (sum_le_sum fun o' ho' => ENNReal.ofReal_le_ofReal ?_)
  · set x := (K + least_told L Y - 1 / wid M h (sums B u o) ^ 2) / least_told L Y with hx
    have x1 : 1 ≤ x := by rw [hx, le_div_iff₀ q0]; linarith
    have x2 : (K + least_told L Y - 1 / wid M h' (sums B u o) ^ 2) / least_told L Y ≤ x - 1 := by
      have := goes_known hY g z0 (told_own hY u o)
      rw [hx, div_le_iff₀ q0, sub_mul, div_mul_cancel₀ _ q0.ne']; linarith
    calc _ ≤ ENNReal.ofReal (1 / B.p u o * (x - 1)) + ENNReal.ofReal (1 / B.p u o) := by gcongr
      _ = _ := by rw [← ENNReal.ofReal_add (mul_nonneg (by positivity) (by linarith)) (by positivity)]; congr 1; ring
  · obtain ⟨-, p1, z1⟩ := mem_filter.1 (mem_of_mem_erase ho')
    have := goes_known hY g z1 (q := 0) fun y => by
      simpa using (told_psd (B := B) (Y := Y) u o L).dotProduct_mulVec_nonneg y
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (by linarith) q0.le) (by positivity)

/-- So where it isn't known, an episode by `u` takes one off, in the mean over its courses. -/
lemma still_step (hY : 0 < Y) {u : U} {K : ℝ} (hK : 0 < K) {h : H} (hh : 1 ≤ K * wid M h (B.keys u) ^ 2) (w : k → ℝ) :
    1 + ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (fun _ h' => still B M u K h') u o L w h ≤ still B M u K h := by
  classical
  obtain ⟨o₀, p0, h0⟩ := still_known (B := B) (M := M) hY hK hh
  have e1 : (1 : ℝ≥0∞) = ∑ o, ENNReal.ofReal (B.p u o) * (if o = o₀ then ENNReal.ofReal (1 / B.p u o₀) else 0) := by
    simp only [mul_ite, mul_zero]
    rw [sum_ite_eq' univ o₀]; simp only [mem_univ, ite_true]
    rw [← ENNReal.ofReal_mul p0.le, mul_one_div_cancel p0.ne', ENNReal.ofReal_one]
  have e2 : ∀ o, B.tell M (fun _ h' => still B M u K h') u o L w h + (if o = o₀ then ENNReal.ofReal (1 / B.p u o₀) else 0) ≤ still B M u K h := fun o => by
    rw [← B.tell_add M hY (fun _ => if o = o₀ then ENNReal.ofReal (1 / B.p u o₀) else 0)]
    refine (tell_goes B M u o L (g := fun _ _ => still B M u K h) w h fun h' g => ?_).trans (tell_same B M hY u o _ L w h).le
    split_ifs with e
    · subst e; exact h0 h' g
    · rw [add_zero]; exact still_goes hY g
  conv_lhs => rw [e1]
  rw [← sum_add_distrib]
  calc _ ≤ ∑ o, ENNReal.ofReal (B.p u o) * still B M u K h := sum_le_sum fun o _ => by rw [← mul_add, add_comm]; exact mul_le_mul_right (e2 o) _
    _ = _ := by rw [← sum_mul, chances, one_mul]

variable (B M top) in
/-- What a life still loses by gaps, in the world `w`, with `n` episodes left of `N`: gaps under `1 / N` always, others until the way is known to the gap. -/
noncomputable def owed [Fintype U] (N n : ℕ) (w : k → ℝ) (h : H) : ℝ≥0∞ :=
  ∑ u, ENNReal.ofReal (top w - B.pay w u) * if top w - B.pay w u ≤ 1 / (N : ℝ) then (n : ℝ≥0∞) else still B M u (16 * hope N ^ 2 / (top w - B.pay w u) ^ 2) h

lemma hope_pos (n : ℕ) : 0 < hope n := by
  refine Real.sqrt_pos.2 (mul_pos (by norm_num) (Real.log_pos ?_))
  push_cast; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

lemma owed_step [Fintype U] (hY : 0 < Y) {N n : ℕ} (hN : 0 < N) (w : k → ℝ) (h : H) (a : U) :
    ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope N * wid M h (B.keys a) then top w - B.pay w a else 0) + ∑ o, ENNReal.ofReal (B.p a o) * B.tell M (fun w h => owed B M top N n w h) a o L w h ≤ owed B M top N (n + 1) w h := by
  classical
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set F : ℕ → U → H → ℝ≥0∞ := fun n u h => if top w - B.pay w u ≤ 1 / (N : ℝ) then (n : ℝ≥0∞) else still B M u (16 * hope N ^ 2 / (top w - B.pay w u) ^ 2) h with hF
  set D : U → ℝ≥0∞ := fun u => ENNReal.ofReal (top w - B.pay w u) with hD
  have Dt : ∀ u, D u ≠ ⊤ := fun u => ENNReal.ofReal_ne_top
  have e1 : ∀ n h, owed B M top N n w h = D a * F n a h + ∑ u ∈ univ.erase a, D u * F n u h := fun n h => (add_sum_erase _ (fun u => D u * F n u h) (mem_univ a)).symm
  have h1 : ∀ o h', Goes B M a o L h h' → ∑ u ∈ univ.erase a, D u * F n u h' ≤ ∑ u ∈ univ.erase a, D u * F (n + 1) u h := fun o h' g => by
    refine sum_le_sum fun u _ => mul_le_mul_right ?_ _
    simp only [hF]; split_ifs
    · exact_mod_cast Nat.le_succ n
    · exact still_goes hY g
  have h2 : ∀ o, B.tell M (fun w h => owed B M top N n w h) a o L w h ≤ D a * B.tell M (fun _ h => F n a h) a o L w h + ∑ u ∈ univ.erase a, D u * F (n + 1) u h := fun o => by
    rw [← tell_scale B M (Dt a), ← B.tell_add M hY fun _ => ∑ u ∈ univ.erase a, D u * F (n + 1) u h]
    exact tell_goes B M a o L w h fun h' g => by rw [e1]; exact add_le_add le_rfl (h1 o h' g)
  have h3 : ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope N * wid M h (B.keys a) then top w - B.pay w a else 0) + ∑ o, ENNReal.ofReal (B.p a o) * (D a * B.tell M (fun _ h => F n a h) a o L w h) ≤ D a * F (n + 1) a h := by
    simp only [mul_left_comm _ (D a)]
    rw [← mul_sum]
    by_cases c1 : top w - B.pay w a ≤ 1 / (N : ℝ)
    · have e : ∀ h, F n a h = n := fun h => by simp only [hF, c1, ite_true]
      simp only [tell_same B M hY, ← sum_mul, chances, one_mul, hF, c1, ite_true]
      calc _ ≤ D a + D a * n := by gcongr; split_ifs; exacts [le_rfl, by simp]
        _ = _ := by push_cast; ring
    · have g0 : 0 < top w - B.pay w a := lt_trans (by positivity) (not_le.1 c1)
      have e : ∀ n h, F n a h = still B M a (16 * hope N ^ 2 / (top w - B.pay w a) ^ 2) h := fun n h => by simp only [hF, c1, ite_false]
      simp only [e]
      split_ifs with c2
      · have h4 := still_step (B := B) (M := M) hY (u := a) (K := 16 * hope N ^ 2 / (top w - B.pay w a) ^ 2) (by have := hope_pos N; positivity) (h := h) (by
          rw [div_mul_eq_mul_div, one_le_div (by positivity)]
          calc _ ≤ (4 * hope N * wid M h (B.keys a)) ^ 2 := by gcongr
            _ = _ := by ring) w
        calc _ = D a * (1 + ∑ o, ENNReal.ofReal (B.p a o) * B.tell M (fun _ h' => still B M a (16 * hope N ^ 2 / (top w - B.pay w a) ^ 2) h') a o L w h) := by rw [mul_add, mul_one]
          _ ≤ _ := mul_le_mul_right h4 _
      · rw [ENNReal.ofReal_zero, zero_add]
        refine mul_le_mul_right ?_ _
        calc _ ≤ ∑ o, ENNReal.ofReal (B.p a o) * still B M a (16 * hope N ^ 2 / (top w - B.pay w a) ^ 2) h := sum_le_sum fun o _ => mul_le_mul_right ((tell_goes B M a o L (g := fun _ _ => still B M a (16 * hope N ^ 2 / (top w - B.pay w a) ^ 2) h) w h fun h' g => still_goes hY g).trans (tell_same B M hY a o _ L w h).le) _
          _ = _ := by rw [← sum_mul, chances, one_mul]
  calc _ ≤ _ + ∑ o, ENNReal.ofReal (B.p a o) * (D a * B.tell M (fun _ h => F n a h) a o L w h + ∑ u ∈ univ.erase a, D u * F (n + 1) u h) := by gcongr with o; exact h2 o
    _ = _ + ∑ u ∈ univ.erase a, D u * F (n + 1) u h := by simp only [mul_add]; rw [sum_add_distrib, ← sum_mul, chances, one_mul, ← add_assoc]
    _ ≤ _ := by rw [e1]; exact add_le_add h3 le_rfl

lemma owed_meas [Fintype U] (ht : Measurable top) (N n : ℕ) : Measurable fun p : (k → ℝ) × H => owed B M top N n p.1 p.2 := by
  classical
  have mg : ∀ u, Measurable fun p : (k → ℝ) × H => top p.1 - B.pay p.1 u := fun u => (ht.sub ((meas_dot measurable_const measurable_id).sub_const _)).comp measurable_fst
  have mw : ∀ x : k → ℝ, Measurable fun p : (k → ℝ) × H => wid M p.2 x := fun x => (wid_meas x).comp measurable_snd
  unfold owed still
  refine Finset.measurable_sum _ fun u _ => (mg u).ennreal_ofReal.mul (Measurable.ite (measurableSet_le (mg u) measurable_const) measurable_const (Finset.measurable_sum _ fun o _ => ?_))
  exact ((((((measurable_const.div ((mg u).pow_const 2)).add_const _).sub (measurable_const.div ((mw _).pow_const 2))).div_const _).const_mul _)).ennreal_ofReal

lemma wide_goes [Fintype U] (hY : 0 < Y) {u : U} {o : O} {h h' : H} (g : Goes B M u o L h h') : wide B M h' ≤ wide B M h := sum_le_sum fun _ _ => goes_wid hY g _

lemma wide_nn [Fintype U] (h : H) : 0 ≤ wide B M h := sum_nonneg fun _ _ => wid_nn h _

/-- The whole life, at a record. -/
lemma lost_hoping [Fintype U] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (ht : Measurable top) (hl : Hopes B M act) {N : ℕ} (hN : 0 < N) (n) : ∀ m, m + n ≤ N → ∀ h,
    lost B M top act n m h ≤ ENNReal.ofReal (8 * wide B M h) * ∑ j ∈ range n, ((m + j + 1 : ℕ) : ℝ≥0∞)⁻¹ + mean M (owed B M top N n) h := by
  induction n with
  | zero => intro m _ h; simp [lost]
  | succ n ih =>
    intro m hm h
    set a := act m h with ha
    have mo := owed_meas (B := B) (M := M) ht N n
    have ms : Measurable fun h => ENNReal.ofReal (8 * wide B M h) * ∑ j ∈ range n, ((m + 1 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ := ((Finset.measurable_sum _ fun u _ => wid_meas _).const_mul _).ennreal_ofReal.mul_const _
    have h1 := lacks_hoping (n := N) hhat ht hl (by omega : m ≤ N) h
    have h2 : next B M (lost B M top act n (m + 1)) h a ≤ ENNReal.ofReal (8 * wide B M h) * ∑ j ∈ range n, ((m + 1 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ + after B M (owed B M top N n) h a := by
      refine (next_mono B M (ih (m + 1) (by omega)) h a).trans ?_
      rw [next_add B M ms, next_mean B M hY mo]
      refine add_le_add ((next_goes B M (g := fun _ => ENNReal.ofReal (8 * wide B M h) * ∑ j ∈ range n, ((m + 1 + j + 1 : ℕ) : ℝ≥0∞)⁻¹) fun o h' g => ?_).trans (next_const B M hY _ h a).le) le_rfl
      gcongr; exact wide_goes hY g
    have m3 : Measurable fun w => M.bel h w * ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope N * wid M h (B.keys a) then top w - B.pay w a else 0) := by
      have mg : Measurable fun w => top w - B.pay w a := ht.sub ((meas_dot measurable_const measurable_id).sub_const _)
      exact (M.bel_meas h).mul (Measurable.ite (measurableSet_le mg measurable_const) mg measurable_const).ennreal_ofReal
    have m4 : ∀ o, Measurable fun w => M.bel h w * B.tell M (owed B M top N n) a o L w h := fun o => (M.bel_meas h).mul ((B.tell_at M mo a o L).comp (measurable_id.prodMk measurable_const))
    have h3 : (∫⁻ w, M.bel h w * ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope N * wid M h (B.keys a) then top w - B.pay w a else 0)) + after B M (owed B M top N n) h a ≤ mean M (owed B M top N (n + 1)) h := by
      have e : after B M (owed B M top N n) h a = ∫⁻ w, M.bel h w * ∑ o, ENNReal.ofReal (B.p a o) * B.tell M (owed B M top N n) a o L w h := by
        simp only [mul_sum, mul_left_comm (M.bel h _)]
        rw [lintegral_finsetSum _ fun o _ => (m4 o).const_mul _]
        exact Finset.sum_congr rfl fun o _ => (lintegral_const_mul _ (m4 o)).symm
      rw [e, ← lintegral_add_left m3]
      exact lintegral_mono fun w => by rw [← mul_add]; exact mul_le_mul_right (owed_step hY hN w h a) _
    have e4 : ENNReal.ofReal (8 * wide B M h * ((m + 2 : ℕ) : ℝ)⁻¹) ≤ ENNReal.ofReal (8 * wide B M h) * ((m + 0 + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
      rw [ENNReal.ofReal_mul (by have := wide_nn (B := B) (M := M) h; positivity)]
      gcongr
      rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]
      exact ENNReal.inv_le_inv.2 (by exact_mod_cast (by omega : m + 0 + 1 ≤ m + 2))
    rw [lost, sum_range_succ', mul_add]
    refine (add_le_add h1 h2).trans ?_
    calc _ = (ENNReal.ofReal (8 * wide B M h) * ∑ j ∈ range n, ((m + 1 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ + ENNReal.ofReal (8 * wide B M h * ((m + 2 : ℕ) : ℝ)⁻¹)) + ((∫⁻ w, M.bel h w * ENNReal.ofReal (if top w - B.pay w a ≤ 4 * hope N * wid M h (B.keys a) then top w - B.pay w a else 0)) + after B M (owed B M top N n) h a) := by ring
      _ ≤ _ := by
        refine add_le_add (add_le_add (le_of_eq ?_) e4) h3
        congr 1; exact Finset.sum_congr rfl fun j _ => by congr 2; ring
end Hoping

section AnyBody
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act : ℕ → H → U}

lemma pay_gap (w : k → ℝ) (u u' : U) : B.pay w u' - B.pay w u = (B.keys u' - B.keys u) ⬝ᵥ w - (B.fare u' - B.fare u) := by
  simp only [Body.pay, sub_dotProduct]; ring

/-- With finitely many ways what an episode loses is finite in the mean. -/
lemma lacks_finite [Finite U] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (h : H) (u : U) : lacks B M top h u ≠ ⊤ := by
  classical
  have := Fintype.ofFinite U
  have b := M.bel_meas h
  have mq : ∀ u', Measurable fun w : k → ℝ => ENNReal.ofReal (((B.keys u' - B.keys u) ⬝ᵥ w - (B.fare u' - B.fare u)) ^ 2) := fun u' => (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
  have h1 : lacks B M top h u ≤ ∑ u', ∫⁻ w, M.bel h w * (1 + ENNReal.ofReal (((B.keys u' - B.keys u) ⬝ᵥ w - (B.fare u' - B.fare u)) ^ 2)) := by
    have mm : ∀ u', Measurable fun w : k → ℝ => M.bel h w * (1 + ENNReal.ofReal (((B.keys u' - B.keys u) ⬝ᵥ w - (B.fare u' - B.fare u)) ^ 2)) := fun u' => b.mul ((mq u').const_add 1)
    rw [← lintegral_finsetSum _ fun u' _ => mm u']
    refine lintegral_mono fun w => ?_
    rw [← mul_sum]
    refine mul_le_mul_right ?_ _
    obtain ⟨u', hu⟩ := hhat w
    refine le_trans ?_ (single_le_sum (f := fun u' => 1 + ENNReal.ofReal (((B.keys u' - B.keys u) ⬝ᵥ w - (B.fare u' - B.fare u)) ^ 2)) (fun _ _ => zero_le) (mem_univ u'))
    rw [← hu, pay_gap, ← ENNReal.ofReal_one, ← ENNReal.ofReal_add one_pos.le (sq_nonneg _)]
    exact ENNReal.ofReal_le_ofReal (by nlinarith [sq_nonneg ((B.keys u' - B.keys u) ⬝ᵥ w - (B.fare u' - B.fare u) - 1)])
  refine ne_top_of_le_ne_top ?_ h1
  refine ENNReal.sum_ne_top.2 fun u' _ => ?_
  simp only [mul_add, mul_one]
  rw [lintegral_add_left b, M.bel_one, M.square hY]
  exact ENNReal.add_ne_top.2 ⟨ENNReal.one_ne_top, ENNReal.ofReal_ne_top⟩

/-- One over the gap between two ways, in the mean. -/
lemma jar_pay (h : H) (u u' : U) : ∃ b : ℝ≥0, ∀ N : ℕ, 0 < N → ∫⁻ w, M.bel h w * ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) ≤ ENNReal.ofReal (b * (1 + Real.log N)) := by
  set x := B.keys u' - B.keys u with hx
  set c := B.fare u' - B.fare u with hc
  obtain ⟨b, hb⟩ := jar (x ⬝ᵥ M.mean h - c) (x ⬝ᵥ M.C h *ᵥ x).toNNReal
  refine ⟨b, fun N hN => ?_⟩
  have mj : Measurable fun t : ℝ => ENNReal.ofReal (if 1 / (N : ℝ) < t then 1 / t else 0) := (Measurable.ite (measurableSet_lt measurable_const measurable_id) (by fun_prop) measurable_const).ennreal_ofReal
  have e := by_number M h x (g := fun t => ENNReal.ofReal (if 1 / (N : ℝ) < t - c then 1 / (t - c) else 0)) (mj.comp (measurable_id.sub_const c))
  simp only [pay_gap, ← hx, ← hc]
  rw [e, ← lintegral_map (f := fun t => ENNReal.ofReal (if 1 / (N : ℝ) < t then 1 / t else 0)) (g := fun t => t - c) mj (by fun_prop), ProbabilityTheory.gaussianReal_map_sub_const]
  exact hb N hN

/-- What a way's courses cost to be met, one over their chances. -/
noncomputable def rare (B : Body k U O L) (u : U) : ℝ≥0∞ := by
  classical exact ∑ o ∈ univ.filter fun o => 0 < B.p u o ∧ sums B u o ≠ 0, ENNReal.ofReal (1 / B.p u o)

lemma still_le (hY : 0 < Y) (u : U) (K : ℝ) (h : H) : still B M u K h ≤ rare B u * ENNReal.ofReal (K / least_told L Y + 1) := by
  classical
  have q0 := least_told_pos (L := L) hY
  unfold still rare
  rw [sum_mul]
  refine sum_le_sum fun o ho => ?_
  obtain ⟨-, p0, -⟩ := mem_filter.1 ho
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ (by positivity))
  rw [div_le_iff₀ q0, add_mul, div_mul_cancel₀ _ q0.ne', one_mul]
  have : 0 ≤ 1 / wid M h (sums B u o) ^ 2 := by positivity
  linarith

lemma owed_le [Fintype U] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) {N : ℕ} (hN : 0 < N) (w : k → ℝ) (h : H) :
    owed B M top N N w h ≤ ∑ u, (1 + rare B u * (ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) + ENNReal.ofReal (top w - B.pay w u))) := by
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have q0 := least_told_pos (L := L) hY
  refine sum_le_sum fun u _ => ?_
  set D := top w - B.pay w u with hD
  split_ifs with c
  · refine le_trans ?_ le_self_add
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul' N0.le, ← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal ?_
    rwa [le_div_iff₀ N0] at c
  · have D0 : 0 < D := lt_trans (by positivity) (not_le.1 c)
    refine le_trans ?_ le_add_self
    have h1 : ENNReal.ofReal (1 / D) ≤ ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) := by
      obtain ⟨u', hu⟩ := hhat w
      refine le_trans (le_of_eq ?_) (single_le_sum (f := fun u' => ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0)) (fun _ _ => zero_le) (mem_univ u'))
      simp only [hu, ← hD, not_le.1 c, ite_true]
    calc _ ≤ ENNReal.ofReal D * (rare B u * ENNReal.ofReal (16 * hope N ^ 2 / D ^ 2 / least_told L Y + 1)) := mul_le_mul_right (still_le hY u _ h) _
      _ = rare B u * (ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) * ENNReal.ofReal (1 / D) + ENNReal.ofReal D) := by
        rw [mul_left_comm, ← ENNReal.ofReal_mul D0.le, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) D0.le]
        congr 2; field_simp
      _ ≤ _ := by gcongr

/-- **Any body with finitely many ways, any belief**: the rival that hopes loses no more than a number times `log² N`. The number hangs on the body and the belief at the start. -/
theorem hoping [Finite U] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (ht : Measurable top) (hl : Hopes B M act) (h : H) :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → lost B M top act N 0 h ≤ C * ENNReal.ofReal ((1 + Real.log N) ^ 2) := by
  classical
  have := Fintype.ofFinite U
  have q0 := least_told_pos (L := L) hY
  choose b hb using fun p : U × U => jar_pay (B := B) (M := M) h p.1 p.2
  set K : ℝ≥0∞ := ENNReal.ofReal (8 * wide B M h) + ∑ u, (1 + rare B u * (ENNReal.ofReal (64 / least_told L Y) * ∑ u', (b (u, u') : ℝ≥0∞) + lacks B M top h u)) with hK
  have rt : ∀ u, rare B u ≠ ⊤ := fun u => ENNReal.sum_ne_top.2 fun _ _ => ENNReal.ofReal_ne_top
  have Kt : K ≠ ⊤ := by
    refine ENNReal.add_ne_top.2 ⟨ENNReal.ofReal_ne_top, ENNReal.sum_ne_top.2 fun u _ => ENNReal.add_ne_top.2 ⟨ENNReal.one_ne_top, ENNReal.mul_ne_top (rt u) (ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.sum_ne_top.2 fun _ _ => ENNReal.coe_ne_top), lacks_finite hY hhat h u⟩)⟩⟩
  refine ⟨K.toNNReal, fun N hN => ?_⟩
  rw [ENNReal.coe_toNNReal Kt]
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  set l := 1 + Real.log N with hl'
  have l1 : 1 ≤ l := by linarith
  have one2 : (1 : ℝ≥0∞) ≤ ENNReal.ofReal (l ^ 2) := by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (by nlinarith)
  have hop : hope N ^ 2 ≤ 4 * l := by
    rw [hope_sq]
    have h1 : Real.log ((N + 2 : ℕ) : ℝ) ≤ Real.log (3 * N) := Real.log_le_log (by positivity) (by exact_mod_cast (by omega : N + 2 ≤ 3 * N))
    have h2 : Real.log (3 * N) = Real.log 3 + Real.log N := Real.log_mul (by norm_num) (by exact_mod_cast hN.ne')
    have h3 : Real.log 3 ≤ 3 - 1 := Real.log_le_sub_one_of_pos (by norm_num)
    linarith
  have b0 := M.bel_meas h
  have mg : ∀ u u', Measurable fun w => ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) := fun u u' => by
    have m1 : Measurable fun w => B.pay w u' - B.pay w u := ((meas_dot measurable_const measurable_id).sub_const _).sub ((meas_dot measurable_const measurable_id).sub_const _)
    exact (Measurable.ite (measurableSet_lt measurable_const m1) (m1.const_div 1) measurable_const).ennreal_ofReal
  have start : mean M (owed B M top N N) h ≤ ∑ u, (1 + rare B u * (ENNReal.ofReal (64 / least_told L Y) * ∑ u', (b (u, u') : ℝ≥0∞) + lacks B M top h u)) * ENNReal.ofReal (l ^ 2) := by
    have ma : ∀ u, Measurable fun w => M.bel h w * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) := fun u => b0.mul (Finset.measurable_sum _ fun u' _ => mg u u')
    have mb : ∀ u, Measurable fun w => M.bel h w * ENNReal.ofReal (top w - B.pay w u) := fun u => b0.mul (loss_meas ht u)
    have mc : ∀ u, Measurable fun w => rare B u * (ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) * (M.bel h w * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0)) + M.bel h w * ENNReal.ofReal (top w - B.pay w u)) := fun u => (((ma u).const_mul _).add (mb u)).const_mul _
    calc _ ≤ ∫⁻ w, ∑ u, (M.bel h w + rare B u * (ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) * (M.bel h w * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0)) + M.bel h w * ENNReal.ofReal (top w - B.pay w u))) := lintegral_mono fun w => by
          refine (mul_le_mul_right (owed_le hY hhat hN w h) _).trans (le_of_eq ?_)
          rw [mul_sum]; exact Finset.sum_congr rfl fun u _ => by ring
      _ = ∑ u, (1 + rare B u * (ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) * (∫⁻ w, M.bel h w * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0)) + lacks B M top h u)) := by
          have md : ∀ u, Measurable fun w => M.bel h w + rare B u * (ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) * (M.bel h w * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0)) + M.bel h w * ENNReal.ofReal (top w - B.pay w u)) := fun u => b0.add (mc u)
          rw [lintegral_finsetSum _ fun u _ => md u]
          refine Finset.sum_congr rfl fun u _ => ?_
          rw [lintegral_add_left b0, M.bel_one, lintegral_const_mul' _ _ (rt u), lintegral_add_left ((ma u).const_mul _), lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]; rfl
      _ ≤ _ := by
          refine sum_le_sum fun u _ => ?_
          have h1 : ∫⁻ w, M.bel h w * ∑ u', ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) ≤ (∑ u', (b (u, u') : ℝ≥0∞)) * ENNReal.ofReal l := by
            simp only [mul_sum]
            have mm : ∀ u', Measurable fun w => M.bel h w * ENNReal.ofReal (if 1 / (N : ℝ) < B.pay w u' - B.pay w u then 1 / (B.pay w u' - B.pay w u) else 0) := fun u' => b0.mul (mg u u')
            rw [lintegral_finsetSum _ fun u' _ => mm u', sum_mul]
            exact sum_le_sum fun u' _ => (hb (u, u') N hN).trans (by rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_coe_nnreal])
          have h2 : ENNReal.ofReal (16 * hope N ^ 2 / least_told L Y) ≤ ENNReal.ofReal (64 / least_told L Y) * ENNReal.ofReal l := by
            rw [← ENNReal.ofReal_mul (by positivity)]
            refine ENNReal.ofReal_le_ofReal ?_
            rw [div_mul_eq_mul_div]; exact div_le_div_of_nonneg_right (by linarith) q0.le
          calc _ ≤ 1 + rare B u * (ENNReal.ofReal (64 / least_told L Y) * ENNReal.ofReal l * ((∑ u', (b (u, u') : ℝ≥0∞)) * ENNReal.ofReal l) + lacks B M top h u) := by gcongr
            _ = 1 * 1 + rare B u * (ENNReal.ofReal (64 / least_told L Y) * (∑ u', (b (u, u') : ℝ≥0∞)) * ENNReal.ofReal (l ^ 2) + lacks B M top h u * 1) := by
              rw [show ENNReal.ofReal (l ^ 2) = ENNReal.ofReal l * ENNReal.ofReal l by rw [← ENNReal.ofReal_mul (by linarith), sq]]; ring
            _ ≤ 1 * ENNReal.ofReal (l ^ 2) + rare B u * (ENNReal.ofReal (64 / least_told L Y) * (∑ u', (b (u, u') : ℝ≥0∞)) * ENNReal.ofReal (l ^ 2) + lacks B M top h u * ENNReal.ofReal (l ^ 2)) := by gcongr
            _ = _ := by ring
  have sums : ∑ j ∈ range N, ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ ≤ ENNReal.ofReal (l ^ 2) := (ones_up hN).trans (ENNReal.ofReal_le_ofReal (by nlinarith))
  calc _ ≤ _ := lost_hoping hY hhat ht hl hN N 0 (by omega) h
    _ ≤ ENNReal.ofReal (8 * wide B M h) * ENNReal.ofReal (l ^ 2) + (∑ u, (1 + rare B u * (ENNReal.ofReal (64 / least_told L Y) * ∑ u', (b (u, u') : ℝ≥0∞) + lacks B M top h u))) * ENNReal.ofReal (l ^ 2) := by
      rw [sum_mul]; exact add_le_add (mul_le_mul_right sums _) start
    _ = _ := by rw [hK, add_mul]

/-- **In every body with finitely many ways the best order is `log² N` or less**: there is one agent, not told how long it lives, that loses at every length `N` no more than a number times `(1 + log N)²`, from any belief. The number hangs on the body, the noise and the belief at the start, and on nothing else. -/
theorem any_body [Finite U] [Nonempty U] (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (ht : Measurable top) :
    ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ ∀ h, ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ C * ENNReal.ofReal ((1 + Real.log N) ^ 2) := by
  obtain ⟨act, ha, hl⟩ := hopes_there B M
  refine ⟨act, ha, fun h => ?_⟩
  obtain ⟨C, hC⟩ := hoping hY hhat ht hl h
  exact ⟨C, fun N hN => by rw [lost_is hY ht ha N N le_rfl, Nat.sub_self]; exact hC N hN⟩

/-- **And planning as far as it has lived does as well up to a log**, in every body with finitely many ways. -/
theorem far_enough [Finite U] [Nonempty U] (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (hl : Lives B M top (fun m => m) 0 act) (h : H) :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ C * ENNReal.ofReal ((1 + Real.log N) ^ 3) := by
  obtain ⟨σ, hσ, h1⟩ := any_body B M hY hhat ht
  obtain ⟨C, hC⟩ := h1 h
  refine ⟨8 * C, fun N hN => ?_⟩
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  refine (near_any hY ht (fun d X => ahead_meas ht ((cert_meas_of ht).const_mul _) d) ha hl hN (σ' := run σ N) (fun n => hσ _) h).trans ?_
  have r : ((rate 1 0 : ℝ≥0) : ℝ≥0∞) = 3 := by rw [rate]; norm_num
  have one : (1 : ℝ≥0∞) ≤ ENNReal.ofReal (1 + Real.log N) := by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (by linarith)
  rw [r]
  calc _ ≤ 2 * (ENNReal.ofReal (1 + Real.log N) + 3 * ENNReal.ofReal (1 + Real.log N)) * (C * ENNReal.ofReal ((1 + Real.log N) ^ 2)) := by gcongr; exact hC N hN
    _ = _ := by
      rw [show (1 + Real.log N) ^ 3 = (1 + Real.log N) * (1 + Real.log N) ^ 2 by ring, ENNReal.ofReal_mul (p := 1 + Real.log N) (by linarith)]; push_cast; ring
end AnyBody

section Slow
variable {H : Type*} [MeasurableSpace H] {Y : ℝ}

/-- What is known of the one number. -/
noncomputable def held (M : Mind Unit H Y) (h : H) : ℝ := (M.C h)⁻¹ () ()

/-- What is known times the mean: the sum of the answers, over the noise. -/
noncomputable def tally (M : Mind Unit H Y) (h : H) : ℝ := held M h * M.mean h ()

variable {M : Mind Unit H Y} {act : ℕ → H → Bool}

lemma held_pos (h : H) : 0 < held M h := (known_one h).1

lemma mean_is (h : H) : M.mean h () = tally M h / held M h := by rw [tally, mul_div_cancel_left₀ _ (held_pos h).ne']

lemma C_is (h : H) : M.C h () () = 1 / held M h := (known_one h).2

lemma held_go (hY : 0 < Y) (h : H) (y : ℝ) : held M (M.nx h (fun _ => 1) y) = held M h + (Y ^ 2)⁻¹ := by
  rw [held, M.C_nx, Belief.stepP_inv (by positivity) (M.pos h)]; simp [held, vecMulVec_apply]

lemma tally_go (hY : 0 < Y) (h : H) (y : ℝ) : tally M (M.nx h (fun _ => 1) y) = tally M h + y * (Y ^ 2)⁻¹ := by
  have := congrFun (info M hY h (fun _ => 1) y) ()
  simpa [tally, held, mulVec, dotProduct] using this

lemma same_held {h h' : H} (s : Same M h h') : held M h = held M h' := by rw [held, held, s.1]

lemma same_tally {h h' : H} (s : Same M h h') : tally M h = tally M h' := by rw [tally, tally, same_held s, s.2]

lemma held_meas : Measurable (held M) := meas_entry (meas_inv M.mC) () ()

lemma tally_meas : Measurable (tally M) := held_meas.mul ((measurable_pi_apply ()).comp M.mmean)

/-- **To go**, in the world `w`: the sum moves as a normal. -/
lemma tell_go (hY : 0 < Y) {g : ℝ → ℝ → ℝ≥0∞} (hg : ∀ p, Measurable fun t => g t p) (w : Unit → ℝ) (h : H) :
    dare.tell M (fun _ h => g (tally M h) (held M h)) true () 1 w h = ∫⁻ t, g t (held M h + (Y ^ 2)⁻¹) ∂gaussianReal (tally M h + w () * (Y ^ 2)⁻¹) (Y ^ 2)⁻¹.toNNReal := by
  have v0 : 0 < Y ^ 2 := by positivity
  have vn : (Y ^ 2).toNNReal ≠ 0 := (Real.toNNReal_pos.2 v0).ne'
  have ez : dare.key 0 true () = fun _ => 1 := by funext _; simp [dare]
  have e1 : (gaussianReal (w ()) (Y ^ 2).toNNReal).map (fun y => tally M h + y * (Y ^ 2)⁻¹) = gaussianReal (tally M h + w () * (Y ^ 2)⁻¹) (Y ^ 2)⁻¹.toNNReal := by
    rw [show (fun y => tally M h + y * (Y ^ 2)⁻¹) = (fun y => tally M h + y) ∘ (fun y => y * (Y ^ 2)⁻¹) from rfl, ← Measure.map_map (by fun_prop) (by fun_prop), ProbabilityTheory.gaussianReal_map_mul_const, ProbabilityTheory.gaussianReal_map_const_add]
    congr 1
    · ring
    · ext; push_cast; rw [Real.coe_toNNReal _ v0.le, Real.coe_toNNReal _ (by positivity)]; field_simp
  have mg : Measurable fun y => g (tally M h + y * (Y ^ 2)⁻¹) (held M h + (Y ^ 2)⁻¹) := (hg _).comp (by fun_prop)
  rw [← e1, lintegral_map (hg _) (by fun_prop), ProbabilityTheory.gaussianReal_of_var_ne_zero _ vn, lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) mg]
  simp only [Body.tell, ez]
  refine lintegral_congr fun y => ?_
  rw [Pi.mul_apply, tally_go hY, held_go hY, nrm, normal_eq _ v0, ProbabilityTheory.gaussianPDF]
  congr 3; simp [dotProduct]

lemma after_go (f : (Unit → ℝ) → H → ℝ≥0∞) (h : H) : after dare M f h true = ∫⁻ w, M.bel h w * dare.tell M f true () 1 w h := by
  rw [after]; simp [dare]

lemma by_one (h : H) {g : ℝ → ℝ≥0∞} (hg : Measurable g) : ∫⁻ w, M.bel h w * g (w ()) = ∫⁻ t, g t ∂gaussianReal (M.mean h ()) (1 / held M h).toNNReal := by
  have := by_number M h (fun _ => 1) hg
  have e : ∀ w : Unit → ℝ, (fun _ => 1 : Unit → ℝ) ⬝ᵥ w = w () := fun w => by simp [dotProduct]
  simp only [e] at this
  rw [this]; congr 2
  rw [← C_is]; simp [mulVec, dotProduct]

/-! ### The most that `d` answers can be worth -/

/-- A bound on what the best pay by the mean rises to with `d` more goes. -/
noncomputable def worth (q θ : ℝ) (d : ℕ) (s p : ℝ) : ℝ≥0∞ := ENNReal.ofReal (1 / θ * Real.exp (θ * (s / p) + θ ^ 2 * (1 / p - 1 / (p + d * q)) / 2))

lemma worth_at (q θ : ℝ) (d : ℕ) (p : ℝ) : Measurable fun s => worth q θ d s p := by unfold worth; fun_prop

lemma worth_meas (M : Mind Unit H Y) (q θ : ℝ) (d : ℕ) : Measurable fun h => worth q θ d (tally M h) (held M h) := by
  have m1 : Measurable (tally M) := tally_meas
  have m2 : Measurable (held M) := held_meas
  unfold worth; fun_prop

lemma worth_split {q θ : ℝ} (hθ : 0 < θ) (d : ℕ) (t p : ℝ) : worth q θ d t p = ENNReal.ofReal (1 / θ * Real.exp (θ ^ 2 * (1 / p - 1 / (p + d * q)) / 2)) * ENNReal.ofReal (Real.exp (θ / p * t)) := by
  rw [← ENNReal.ofReal_mul (by positivity), mul_assoc, ← Real.exp_add, worth]
  refine congrArg (fun x => ENNReal.ofReal (1 / θ * Real.exp x)) ?_
  ring

lemma worth_sum {q θ p : ℝ} (hq : 0 < q) (hp : 0 < p) (s : ℝ) (d : ℕ) :
    θ ^ 2 * (1 / (p + q) - 1 / (p + q + d * q)) / 2 + (s * (θ / (p + q)) + q * (θ / (p + q)) ^ 2 / 2) + (s / p * (θ * q / (p + q)) + 1 / p * (θ * q / (p + q)) ^ 2 / 2) = θ * (s / p) + θ ^ 2 * (1 / p - 1 / (p + (d + 1 : ℕ) * q)) / 2 := by
  push_cast
  rw [show p + ((d : ℝ) + 1) * q = p + q + d * q by ring]
  have h1 : p + q + d * q ≠ 0 := by positivity
  have h2 : p + q ≠ 0 := by positivity
  field_simp
  ring

lemma worth_go (hY : 0 < Y) {θ : ℝ} (hθ : 0 < θ) (d : ℕ) (h : H) : next dare M (fun h => worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) h true = worth (Y ^ 2)⁻¹ θ (d + 1) (tally M h) (held M h) := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have p0 : 0 < held M h := held_pos h
  have e1 : ∀ w : Unit → ℝ, dare.tell M (fun _ h => worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) true () 1 w h =
      ENNReal.ofReal (1 / θ * Real.exp (θ ^ 2 * (1 / (held M h + (Y ^ 2)⁻¹) - 1 / (held M h + (Y ^ 2)⁻¹ + d * (Y ^ 2)⁻¹)) / 2 + (tally M h * (θ / (held M h + (Y ^ 2)⁻¹)) + (Y ^ 2)⁻¹ * (θ / (held M h + (Y ^ 2)⁻¹)) ^ 2 / 2))) * ENNReal.ofReal (Real.exp (θ * (Y ^ 2)⁻¹ / (held M h + (Y ^ 2)⁻¹) * w ())) := fun w => by
    rw [tell_go hY (g := worth (Y ^ 2)⁻¹ θ d) fun p => worth_at _ θ d p]
    generalize (Y ^ 2)⁻¹ = q at q0 ⊢
    generalize held M h = p at p0 ⊢
    generalize tally M h = s
    simp only [worth_split hθ]
    rw [lintegral_const_mul _ (by fun_prop), mean_exp, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), mul_assoc, mul_assoc, ← Real.exp_add, ← Real.exp_add, Real.coe_toNNReal _ q0.le]
    refine congrArg (fun x => ENNReal.ofReal (1 / θ * Real.exp x)) ?_
    ring
  change after dare M _ h true = _
  rw [after_go]
  simp only [e1, mul_left_comm (M.bel h _)]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, by_one h (g := fun t => ENNReal.ofReal (Real.exp (θ * (Y ^ 2)⁻¹ / (held M h + (Y ^ 2)⁻¹) * t))) (by fun_prop), mean_exp, ← ENNReal.ofReal_mul (by positivity), mul_assoc, ← Real.exp_add, worth, Real.coe_toNNReal _ (by positivity), mean_is, worth_sum q0 p0]

lemma worth_mono {θ : ℝ} (hθ : 0 < θ) (d : ℕ) {s p : ℝ} (hp : 0 < p) : worth (Y ^ 2)⁻¹ θ d s p ≤ worth (Y ^ 2)⁻¹ θ (d + 1) s p := by
  unfold worth
  have : 0 ≤ (Y ^ 2)⁻¹ := by positivity
  have h1 : 1 / (p + (d + 1 : ℕ) * (Y ^ 2)⁻¹) ≤ 1 / (p + d * (Y ^ 2)⁻¹) := one_div_le_one_div_of_le (by positivity) (by push_cast; nlinarith)
  gcongr

lemma worth_ge {θ : ℝ} (hθ : 0 < θ) (d : ℕ) (h : H) : ENNReal.ofReal (better (M.mean h)) ≤ worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h) := by
  have p0 := held_pos (M := M) h
  have : 0 ≤ (Y ^ 2)⁻¹ := by positivity
  have h1 : 1 / (held M h + d * (Y ^ 2)⁻¹) ≤ 1 / held M h := one_div_le_one_div_of_le p0 (by nlinarith [(Nat.cast_nonneg d : (0 : ℝ) ≤ d)])
  refine ENNReal.ofReal_le_ofReal ?_
  rw [better, mean_is]
  refine max_le (by positivity) ?_
  have h2 := Real.add_one_le_exp (θ * (tally M h / held M h))
  calc _ = 1 / θ * (θ * (tally M h / held M h)) := by field_simp
    _ ≤ 1 / θ * Real.exp (θ * (tally M h / held M h)) := by gcongr; linarith
    _ ≤ _ := by
      gcongr
      have : 0 ≤ θ ^ 2 * (1 / held M h - 1 / (held M h + d * (Y ^ 2)⁻¹)) := mul_nonneg (sq_nonneg _) (by linarith)
      linarith

lemma lacks_stay (hY : 0 < Y) (h : H) : lacks dare M better h false = cert dare M better h + ENNReal.ofReal (better (M.mean h)) := by
  rw [lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h false]; simp [dare_pay]

/-- **No plan of `d` episodes wins more than that**: `d` episodes and `X` by the mean lose what staying for ever loses, less that worth for each. -/
lemma deep (hY : 0 < Y) {θ : ℝ} (hθ : 0 < θ) (X : ℕ) (d : ℕ) : ∀ h, ((d + X : ℕ) : ℝ≥0∞) * lacks dare M better h false ≤ ahead dare M better d X h + ((d + X : ℕ) : ℝ≥0∞) * worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h) := by
  induction d with
  | zero =>
    intro h
    rw [Nat.zero_add, ahead, ← mul_add, lacks_stay hY]
    exact mul_le_mul_right (add_le_add le_rfl (worth_ge hθ 0 h)) _
  | succ d ih =>
    intro h
    set W := worth (Y ^ 2)⁻¹ θ (d + 1) (tally M h) (held M h) with hW
    have mW : Measurable fun h => worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h) := worth_meas M _ θ d
    have mA : Measurable (ahead dare M better d X) := ahead_meas better_meas ((cert_meas_of better_meas).const_mul _) d
    rw [← tsub_le_iff_right, ahead]
    refine le_iInf fun u => ?_
    rw [tsub_le_iff_right]
    have h1 : lacks dare M better h false ≤ lacks dare M better h u + W := by
      rw [lacks_stay hY]; exact add_le_add (iInf_le _ u) (worth_ge hθ _ h)
    have h2 : next dare M (fun h => worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) h u ≤ W := by
      cases u
      · rw [next_stay M hY (c := worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) fun h' s => by rw [same_tally s, same_held s]]
        exact worth_mono hθ d (held_pos h)
      · exact (worth_go hY hθ d h).le
    have h3 : ((d + X : ℕ) : ℝ≥0∞) * lacks dare M better h false ≤ next dare M (ahead dare M better d X) h u + ((d + X : ℕ) : ℝ≥0∞) * W := by
      calc _ = next dare M (fun h => ((d + X : ℕ) : ℝ≥0∞) * lacks dare M better h false) h u := by rw [next_mul dare M (ENNReal.natCast_ne_top _), lacks_next hY better_meas]
        _ ≤ next dare M (fun h => ahead dare M better d X h + ((d + X : ℕ) : ℝ≥0∞) * worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) h u := next_mono dare M ih h u
        _ = next dare M (ahead dare M better d X) h u + ((d + X : ℕ) : ℝ≥0∞) * next dare M (fun h => worth (Y ^ 2)⁻¹ θ d (tally M h) (held M h)) h u := by rw [next_add dare M mA, next_mul dare M (ENNReal.natCast_ne_top _)]
        _ ≤ _ := by gcongr
    calc _ = lacks dare M better h false + ((d + X : ℕ) : ℝ≥0∞) * lacks dare M better h false := by push_cast; ring
      _ ≤ (lacks dare M better h u + W) + (next dare M (ahead dare M better d X) h u + ((d + X : ℕ) : ℝ≥0∞) * W) := add_le_add h1 h3
      _ = _ := by push_cast; ring

/-- **Where it stops for good.** The sum is low enough that no plan of its depth is worth its first go. -/
lemma frozen (hY : 0 < Y) {δ : ℕ → ℕ} (hl : Lives dare M better δ 0 act) {m : ℕ} {R l : ℝ} (hR : 0 < R) (hl1 : ((δ m + 1 : ℕ) : ℝ) * (Y ^ 2)⁻¹ * l ≤ R ^ 2) (hl2 : ((δ m + (m + 1) : ℕ) : ℝ) * Real.exp (-(l / 2)) < l)
    {h : H} (hs : tally M h ≤ -R) : act m h = false := by
  by_contra ha
  have ha : act m h = true := by simpa using ha
  set q := (Y ^ 2)⁻¹ with hq
  have q0 : 0 < q := by positivity
  set p := held M h with hp
  have p0 : 0 < p := held_pos h
  set s := tally M h with hs'
  set μ := M.mean h () with hμ
  have eμ : μ = s / p := mean_is h
  have μ0 : μ < 0 := by rw [eμ]; exact div_neg_of_neg_of_pos (by linarith) p0
  set j : ℝ := ((δ m + 1 : ℕ) : ℝ) with hj
  have j0 : 0 < j := by positivity
  set σ := 1 / p - 1 / (p + j * q) with hσ
  have eσ : σ = j * q / (p * (p + j * q)) := by rw [hσ]; field_simp; ring
  have σ0 : 0 < σ := by rw [eσ]; positivity
  set θ := -μ / σ with hθ
  have θ0 : 0 < θ := div_pos (by linarith) σ0
  set K : ℕ := δ m + (m + 1) with hK
  have h1 := hl m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul, ha] at h1
  have h2 : line dare M better (δ m) (m + 1 : ℕ) h true ≤ line dare M better (δ m) (m + 1 : ℕ) h false := h1.trans (iInf_le _ false)
  set A := lacks dare M better h false with hA
  have At : A ≠ ⊤ := lacks_finite hY dare_best h false
  have h3 : line dare M better (δ m) (m + 1 : ℕ) h false ≤ A + K * A := by
    rw [line, next_stay M hY fun h' k => (ahead_flat (δ m) _ h h' k).symm]
    refine add_le_add le_rfl ?_
    have := ahead_far (B := dare) (M := M) hY better_meas 0 (δ m) (X := ((m + 1 : ℕ) : ℝ≥0∞)) (ENNReal.natCast_ne_top _) h
    rw [Nat.zero_add, ahead] at this
    refine this.trans ?_
    rw [hK]; push_cast
    rw [add_comm ((m : ℝ≥0∞) + 1)]
    exact mul_le_mul_right (iInf_le _ false) _
  have h4 : lacks dare M better h true = A + ENNReal.ofReal (-μ) := by
    have b0 : better (M.mean h) = 0 := by rw [better, max_eq_left]; exact μ0.le
    rw [hA, lacks_stay hY, b0, lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h true, b0, dare_pay]
    simp [hμ]
  have mW : Measurable fun h => worth (Y ^ 2)⁻¹ θ (δ m) (tally M h) (held M h) := worth_meas M _ θ _
  have mA : Measurable (ahead dare M better (δ m) (m + 1 : ℕ)) := ahead_meas better_meas ((cert_meas_of better_meas).const_mul _) _
  have h5 : K * A ≤ next dare M (ahead dare M better (δ m) (m + 1 : ℕ)) h true + K * worth (Y ^ 2)⁻¹ θ (δ m + 1) s p := by
    calc _ = next dare M (fun h => (K : ℝ≥0∞) * lacks dare M better h false) h true := by rw [next_mul dare M (ENNReal.natCast_ne_top _), lacks_next hY better_meas]
      _ ≤ next dare M (fun h => ahead dare M better (δ m) (m + 1 : ℕ) h + K * worth (Y ^ 2)⁻¹ θ (δ m) (tally M h) (held M h)) h true := next_mono dare M (deep hY θ0 (m + 1) (δ m)) h true
      _ = _ := by rw [next_add dare M mA, next_mul dare M (ENNReal.natCast_ne_top _), worth_go hY θ0]
  have h6 : (A + K * A) + ENNReal.ofReal (-μ) ≤ (A + K * A) + K * worth (Y ^ 2)⁻¹ θ (δ m + 1) s p := by
    calc _ = lacks dare M better h true + K * A := by rw [h4]; ring
      _ ≤ lacks dare M better h true + (next dare M (ahead dare M better (δ m) (m + 1 : ℕ)) h true + K * worth (Y ^ 2)⁻¹ θ (δ m + 1) s p) := add_le_add le_rfl h5
      _ = line dare M better (δ m) (m + 1 : ℕ) h true + K * worth (Y ^ 2)⁻¹ θ (δ m + 1) s p := by rw [line, add_assoc]
      _ ≤ _ := add_le_add (h2.trans h3) le_rfl
  have h7 := (ENNReal.add_le_add_iff_left (ENNReal.add_ne_top.2 ⟨At, ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) At⟩)).1 h6
  have e8 : worth (Y ^ 2)⁻¹ θ (δ m + 1) s p = ENNReal.ofReal (σ / -μ * Real.exp (-(μ ^ 2 / σ / 2))) := by
    rw [worth, ← hq, ← hj, ← hσ, ← eμ]
    congr 2
    · rw [hθ, one_div_div]
    · rw [hθ]; congr 1; field_simp; ring
  have m0 : 0 < -μ := by linarith
  rw [e8, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_le_ofReal_iff (by positivity)] at h7
  set x := μ ^ 2 / σ with hx
  have x1 : l ≤ x := by
    have e : x = s ^ 2 * (p + j * q) / (p * (j * q)) := by rw [hx, eσ, eμ]; field_simp
    rw [e, le_div_iff₀ (by positivity)]
    have : R ^ 2 ≤ s ^ 2 := by nlinarith
    have h8 : j * q * l ≤ s ^ 2 := hl1.trans this
    nlinarith [mul_le_mul_of_nonneg_left h8 p0.le, mul_nonneg (sq_nonneg s) (mul_pos j0 q0).le]
  have h9 : x ≤ K * Real.exp (-(x / 2)) := by
    have : -μ * (-μ) / σ ≤ K * Real.exp (-(x / 2)) := by
      rw [div_le_iff₀ σ0]
      calc _ ≤ (K * (σ / -μ * Real.exp (-(x / 2)))) * -μ := mul_le_mul_of_nonneg_right h7 m0.le
        _ = _ := by have m1 : μ ≠ 0 := μ0.ne
                    field_simp
    rw [hx]; refine le_trans (le_of_eq ?_) this; ring
  have h10 : (K : ℝ) * Real.exp (-(x / 2)) ≤ K * Real.exp (-(l / 2)) := by gcongr
  linarith

/-! ### The chance to stop for good in a world where going pays -/

/-- The chance, in the world `v`, that the sum is at `-R` or below after `i` goes. -/
noncomputable def low (Y R : ℝ) (i : ℕ) (v s : ℝ) : ℝ≥0∞ := gaussianReal (s + i * (v * (Y ^ 2)⁻¹)) (i * (Y ^ 2)⁻¹).toNNReal (Set.Iic (-R))

lemma low_le (R : ℝ) (i : ℕ) (v s : ℝ) : low Y R i v s ≤ 1 := prob_le_one

/-- One where the sum is low enough. -/
noncomputable def under (R t : ℝ) : ℝ≥0∞ := (Set.Iic (-R)).indicator 1 t

lemma under_meas (R : ℝ) : Measurable (under R) := measurable_one.indicator measurableSet_Iic

lemma under_int (R : ℝ) (a : ℝ) (V : ℝ≥0) (s : ℝ) : ∫⁻ t, under R (s + t) ∂gaussianReal a V = gaussianReal (s + a) V (Set.Iic (-R)) := by
  rw [← lintegral_map (f := under R) (g := fun t => s + t) (under_meas R) (measurable_const_add s), ProbabilityTheory.gaussianReal_map_const_add, add_comm a s]
  exact lintegral_indicator_one measurableSet_Iic

lemma low_meas (R : ℝ) (i : ℕ) : Measurable fun q : ℝ × ℝ => low Y R i q.1 q.2 := by
  have e : ∀ q : ℝ × ℝ, low Y R i q.1 q.2 = ∫⁻ t, under R (q.2 + i * (q.1 * (Y ^ 2)⁻¹) + t) ∂gaussianReal 0 (i * (Y ^ 2)⁻¹).toNNReal := fun q => by
    rw [under_int, add_zero, low]
  simp only [e]
  have m : Measurable fun q : (ℝ × ℝ) × ℝ => q.1.2 + i * (q.1.1 * (Y ^ 2)⁻¹) + q.2 := by fun_prop
  exact Measurable.lintegral_prod_right' (f := fun q : (ℝ × ℝ) × ℝ => under R (q.1.2 + i * (q.1.1 * (Y ^ 2)⁻¹) + q.2)) ((under_meas R).comp m)

lemma low_eq (R : ℝ) (i : ℕ) (v s : ℝ) : low Y R i v s = gaussianReal (s + i * (v * (Y ^ 2)⁻¹)) (i * (Y ^ 2)⁻¹).toNNReal (Set.Iic (-R)) := rfl

lemma low_nought (R v s : ℝ) (h : ¬ s ≤ -R) : low Y R 0 v s = 0 := by
  simp [low, ProbabilityTheory.gaussianReal_zero_var, h]

attribute [irreducible] low

lemma low_at (R : ℝ) (i : ℕ) (v : ℝ) : Measurable fun s => low Y R i v s := by
  have m : Measurable fun s : ℝ => (v, s) := measurable_const.prodMk measurable_id
  exact (low_meas (Y := Y) R i).comp m

lemma low_go (hY : 0 < Y) (R : ℝ) (i : ℕ) (w : Unit → ℝ) (h : H) : dare.tell M (fun w h => low Y R i (w ()) (tally M h)) true () 1 w h = low Y R (i + 1) (w ()) (tally M h) := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have e0 : dare.tell M (fun w h => low Y R i (w ()) (tally M h)) true () 1 w h = dare.tell M (fun _ h => low Y R i (w ()) (tally M h)) true () 1 w h := by simp only [Body.tell]
  rw [e0, tell_go hY (g := fun s _ => low Y R i (w ()) s) fun _ => low_at R i _]
  have e1 : ∀ s, low Y R i (w ()) s = ∫⁻ t, under R (s + t) ∂gaussianReal (i * (w () * (Y ^ 2)⁻¹)) (i * (Y ^ 2)⁻¹).toNNReal := fun s => by rw [low_eq, under_int]
  simp only [e1]
  rw [← Measure.lintegral_conv (under_meas R), ProbabilityTheory.gaussianReal_conv_gaussianReal, low_eq, ← Real.toNNReal_add q0.le (by positivity),
    show (Y ^ 2)⁻¹ + i * (Y ^ 2)⁻¹ = ((i + 1 : ℕ) : ℝ) * (Y ^ 2)⁻¹ by push_cast; ring,
    show tally M h + w () * (Y ^ 2)⁻¹ + i * (w () * (Y ^ 2)⁻¹) = tally M h + ((i + 1 : ℕ) : ℝ) * (w () * (Y ^ 2)⁻¹) by push_cast; ring]
  exact lintegral_indicator_one measurableSet_Iic

lemma pays_low_meas (M : Mind Unit H Y) (R : ℝ) (i : ℕ) : Measurable fun q : (Unit → ℝ) × H => ENNReal.ofReal (q.1 ()) * low Y R i (q.1 ()) (tally M q.2) := by
  have m1 : Measurable fun q : (Unit → ℝ) × H => q.1 () := (measurable_pi_apply ()).comp measurable_fst
  have m2 : Measurable fun q : (Unit → ℝ) × H => tally M q.2 := tally_meas.comp measurable_snd
  exact m1.ennreal_ofReal.mul ((low_meas (Y := Y) R i).comp (m1.prodMk m2))

/-- **So it loses**: in every world the pay of going, in each episode after the first `i`, times that chance. -/
lemma stuck (hY : 0 < Y) (N : ℕ) {R : ℝ} (hf : ∀ m < N, ∀ h, tally M h ≤ -R → act m h = false) (n) : ∀ i m, m + n ≤ N → ∀ h,
    ((n - i : ℕ) : ℝ≥0∞) * mean M (fun w h => ENNReal.ofReal (w ()) * low Y R i (w ()) (tally M h)) h ≤ lost dare M better act n m h := by
  have mF := pays_low_meas M R
  have stay_is : ∀ h, lacks dare M better h false = ∫⁻ w, M.bel h w * ENNReal.ofReal (w ()) := fun h => lintegral_congr fun w => by
    congr 1; simp only [dare_pay, better]; simp [ENNReal.ofReal_max]
  induction n with
  | zero => intro i m _ h; simp
  | succ n ih =>
    intro i m hm h
    set F := fun i (w : Unit → ℝ) h => ENNReal.ofReal (w ()) * low Y R i (w ()) (tally M h) with hF
    have le_stay : ∀ i, mean M (F i) h ≤ lacks dare M better h false := fun i => by
      rw [stay_is]; exact lintegral_mono fun w => mul_le_mul_right (mul_le_of_le_one_right zero_le (low_le _ _ _ _)) _
    rw [lost]
    cases ha : act m h
    · have h1 : ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h ≤ next dare M (lost dare M better act n (m + 1)) h false := by
        rw [← next_stay M hY (f := fun h => ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h) (h := h) (c := ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h) fun h' s => by simp only [mean, hF, s.bel M, same_tally s]]
        exact next_mono dare M (ih i (m + 1) (by omega)) h false
      · calc _ ≤ ((1 + (n - i) : ℕ) : ℝ≥0∞) * mean M (F i) h := by gcongr; omega
          _ = mean M (F i) h + ((n - i : ℕ) : ℝ≥0∞) * mean M (F i) h := by push_cast; ring
          _ ≤ _ := add_le_add (le_stay i) h1
    · cases i with
      | zero =>
        have : ¬ tally M h ≤ -R := fun hs => by rw [hf m (by omega) h hs] at ha; exact Bool.false_ne_true ha
        have e : mean M (F 0) h = 0 := by
          have : ∀ w : Unit → ℝ, F 0 w h = 0 := fun w => by
            simp only [hF, low_nought R _ _ this, mul_zero]
          simp only [mean, this, mul_zero, lintegral_zero]
        rw [e, mul_zero]; exact zero_le
      | succ i =>
        have e1 : mean M (F (i + 1)) h = next dare M (mean M (F i)) h true := by
          rw [next_mean dare M hY (mF i), after_go]
          refine lintegral_congr fun w => ?_
          have : dare.tell M (F i) true () 1 w h = ENNReal.ofReal (w ()) * dare.tell M (fun w h => low Y R i (w ()) (tally M h)) true () 1 w h := by
            simp only [Body.tell, hF, mul_left_comm _ (ENNReal.ofReal (w ()))]
            exact lintegral_const_mul' _ _ ENNReal.ofReal_ne_top
          rw [this, low_go hY]
        rw [show n + 1 - (i + 1) = n - i by omega, e1, ← next_mul dare M (ENNReal.natCast_ne_top _)]
        exact (next_mono dare M (ih i (m + 1) (by omega)) h true).trans le_add_self
end Slow

section Short
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool}

/-- A normal has a piece of its chance in any stretch near its mean. -/
lemma piece {a V r x b : ℝ} (hV : 0 < V) (hb : 0 ≤ b) (h : ∀ t ∈ Set.Icc x (x + b), (t - a) ^ 2 ≤ r) : ENNReal.ofReal (b * ((√(2 * Real.pi * V))⁻¹ * Real.exp (-(r / (2 * V))))) ≤ gaussianReal a V.toNNReal (Set.Icc x (x + b)) := by
  have vn : V.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hV).ne'
  rw [ProbabilityTheory.gaussianReal_apply _ vn]
  calc _ = ∫⁻ _ in Set.Icc x (x + b), ENNReal.ofReal ((√(2 * Real.pi * V))⁻¹ * Real.exp (-(r / (2 * V)))) := by
        rw [setLIntegral_const, Real.volume_Icc, add_sub_cancel_left, ENNReal.ofReal_mul hb, mul_comm]
    _ ≤ _ := by
        refine setLIntegral_mono (ProbabilityTheory.measurable_gaussianPDF _ _) fun t ht => ENNReal.ofReal_le_ofReal ?_
        rw [ProbabilityTheory.gaussianPDFReal_def]
        simp only [Real.coe_toNNReal _ hV.le]
        gcongr
        rw [neg_div, neg_le_neg_iff]
        exact div_le_div_of_nonneg_right (h t ht) (by positivity)

/-- The share of lives that stop for good, at the least. -/
noncomputable def share : ℝ := (√(4 * Real.pi))⁻¹ * Real.exp (-(25 / 2))

lemma share_pos : 0 < share := by unfold share; positivity

lemma low_ge {R v s : ℝ} {i : ℕ} (hR : 0 < R) (hs : |s| ≤ R) (v0 : 0 ≤ v) (hv : v * R ≤ 1) (i1 : R ^ 2 ≤ i * (Y ^ 2)⁻¹) (i2 : i * (Y ^ 2)⁻¹ ≤ 2 * R ^ 2) : ENNReal.ofReal share ≤ low Y R i v s := by
  set V := i * (Y ^ 2)⁻¹ with hV
  have V0 : 0 < V := lt_of_lt_of_le (by positivity) i1
  obtain ⟨s1, s2⟩ := abs_le.1 hs
  have a1 : i * (v * (Y ^ 2)⁻¹) = v * V := by rw [hV]; ring
  have a2 : v * V ≤ 2 * R := by
    calc _ ≤ v * (2 * R ^ 2) := by gcongr
      _ = (v * R) * (2 * R) := by ring
      _ ≤ 1 * (2 * R) := by gcongr
      _ = _ := one_mul _
  have a3 : 0 ≤ v * V := by positivity
  have h1 := piece (a := s + v * V) (x := -2 * R) (b := R) (r := 25 * R ^ 2) V0 hR.le fun t ht => by
    obtain ⟨t1, t2⟩ := ht
    rw [show 25 * R ^ 2 = (5 * R) ^ 2 by ring]
    exact sq_le_sq' (by linarith) (by linarith)
  rw [low_eq, a1]
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (h1.trans (measure_mono fun t ht => by have := ht.2; simp only [Set.mem_Iic]; linarith))
  have e1 : √(4 * Real.pi * R ^ 2) = √(4 * Real.pi) * R := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hR.le]
  have h2 : √(2 * Real.pi * V) ≤ √(4 * Real.pi) * R := by
    rw [← e1]; refine Real.sqrt_le_sqrt ?_
    nlinarith [Real.pi_pos]
  have h3 : 25 * R ^ 2 / (2 * V) ≤ 25 / 2 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
  calc share = R * ((√(4 * Real.pi) * R)⁻¹ * Real.exp (-(25 / 2))) := by rw [share]; field_simp
    _ ≤ _ := by gcongr

/-- How dense the belief is on small gains, at the least. -/
noncomputable def dense (M : Mind Unit H Y) (h : H) : ℝ := (√(2 * Real.pi * (1 / held M h)))⁻¹ * Real.exp (-((|M.mean h ()| + Y) ^ 2 / (2 * (1 / held M h))))

lemma dense_pos (h : H) : 0 < dense M h := by have := held_pos (M := M) h; unfold dense; positivity

/-- Small gains, in the mean by the belief. -/
lemma small_gains (hY : 0 < Y) (h : H) {r : ℝ} (r0 : 0 ≤ r) (hr : r ≤ Y) : ENNReal.ofReal (dense M h * (r ^ 2 / 2)) ≤ ∫⁻ w, M.bel h w * (Set.Ioc 0 r).indicator (fun v => ENNReal.ofReal v) (w ()) := by
  have V0 : 0 < 1 / held M h := by have := held_pos (M := M) h; positivity
  have vn : (1 / held M h).toNNReal ≠ 0 := (Real.toNNReal_pos.2 V0).ne'
  have mi : Measurable ((Set.Ioc 0 r).indicator fun v : ℝ => ENNReal.ofReal v) := ENNReal.measurable_ofReal.indicator measurableSet_Ioc
  rw [by_one h mi, ProbabilityTheory.gaussianReal_of_var_ne_zero _ vn, lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) mi]
  have int : ∫⁻ v in Set.Ioc 0 r, ENNReal.ofReal v = ENNReal.ofReal (r ^ 2 / 2) := by
    rw [← ofReal_integral_eq_lintegral_ofReal (f := fun v : ℝ => v) ((intervalIntegrable_iff_integrableOn_Ioc_of_le r0).1 (continuous_id.intervalIntegrable 0 r))]
    · rw [← intervalIntegral.integral_of_le r0]; simp [integral_id]
    · exact (ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun t ht => ht.1.le)
  rw [ENNReal.ofReal_mul (dense_pos h).le, ← int, ← lintegral_indicator measurableSet_Ioc, ← lintegral_const_mul _ mi]
  refine lintegral_mono fun v => ?_
  rw [Pi.mul_apply]
  by_cases hv : v ∈ Set.Ioc 0 r
  · refine mul_le_mul_left ?_ _
    refine ENNReal.ofReal_le_ofReal ?_
    rw [ProbabilityTheory.gaussianPDFReal_def]
    simp only [Real.coe_toNNReal _ V0.le]
    rw [dense, neg_div]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg (div_le_div_of_nonneg_right ?_ (by positivity)))) (by positivity)
    refine sq_le_sq' ?_ ?_
    · have := le_abs_self (M.mean h ()); linarith [hv.1]
    · have := neg_abs_le (M.mean h ()); linarith [hv.2]
  · rw [Set.indicator_of_notMem hv, mul_zero, mul_zero]

/-- **Foresight of `D` episodes, whatever `D` and however long it lives**: in the stay-or-go body, from any belief and with any noise, an agent that plans `δ m ≤ D` episodes ahead loses at least a number times `N / ((D + 1) log N)`. The number hangs on the noise and the belief at the start only, not on `D`, `N` or the agent. -/
theorem short_sight (hY : 0 < Y) (h : H) : ∃ c > 0, ∃ K > 0, ∀ (D N : ℕ) (δ : ℕ → ℕ) (act : ℕ → H → Bool), 2 ≤ N → K * ((D + 1 : ℕ) * Real.log N) ≤ N → (∀ m < N, δ m ≤ D) → Lives dare M better δ 0 act →
    ENNReal.ofReal (c * (N / ((D + 1 : ℕ) * Real.log N))) ≤ lost dare M better act N 0 h := by
  set q := (Y ^ 2)⁻¹ with hq
  have q0 : 0 < q := by positivity
  set s := tally M h with hs
  have b0 := dense_pos (M := M) h
  have c0 := share_pos
  refine ⟨dense M h * share / (16 * (q + s ^ 2)), by positivity, 16 * (1 + s ^ 2 / q), by positivity, fun D N δ act hN2 hK hD hl => ?_⟩
  have N2 : (2 : ℝ) ≤ N := by exact_mod_cast hN2
  have N0 : (0 : ℝ) < N := by linarith
  have l0 : 1 / 2 ≤ Real.log N := by
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < 2 by norm_num)
    have h2 := Real.log_le_log (by norm_num) N2
    norm_num at h1; linarith
  set l := Real.log N with hl'
  have lp : 0 < l := by linarith
  set E : ℝ := ((D + 1 : ℕ) : ℝ) with hE
  have E1 : 1 ≤ E := by rw [hE]; exact_mod_cast Nat.le_add_left 1 D
  set R := √(E * (q + s ^ 2) * (4 * l)) with hR
  have R2 : R ^ 2 = E * (q + s ^ 2) * (4 * l) := Real.sq_sqrt (by positivity)
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have big : q + s ^ 2 ≤ R ^ 2 := by
    rw [R2]
    have : 1 ≤ E * (4 * l) := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this (show 0 ≤ q + s ^ 2 by positivity)]
  have Rq : q ≤ R ^ 2 := by nlinarith [sq_nonneg s]
  have sR : |s| ≤ R := abs_le_of_sq_le_sq (by linarith) R0.le
  have DN : D + 1 ≤ N := by
    have : E ≤ N := by
      refine le_trans ?_ hK
      have : 0 ≤ s ^ 2 / q := by positivity
      nlinarith [mul_pos (show 0 < E by linarith) lp, mul_nonneg this (mul_pos (show 0 < E by linarith) lp).le]
    rw [hE] at this
    exact_mod_cast this
  -- it stops
  have stop : ∀ m < N, ∀ h, tally M h ≤ -R → act m h = false := fun m hm h' hs' => by
    refine frozen hY hl (l := 4 * l) R0 ?_ ?_ hs'
    · rw [← hq, R2]
      have : ((δ m + 1 : ℕ) : ℝ) ≤ E := by rw [hE]; exact_mod_cast Nat.succ_le_succ (hD m hm)
      gcongr; nlinarith [sq_nonneg s]
    · have h1 : ((δ m + (m + 1) : ℕ) : ℝ) ≤ 2 * N := by
        have := hD m hm
        exact_mod_cast (by omega : δ m + (m + 1) ≤ 2 * N)
      have h2 : Real.exp (-(4 * l / 2)) = (N ^ 2 : ℝ)⁻¹ := by
        rw [Real.exp_neg, show 4 * l / 2 = (2 : ℕ) * l by push_cast; ring, Real.exp_natCast_mul, hl', Real.exp_log N0]
      rw [h2]
      calc _ ≤ 2 * (N : ℝ) * (N ^ 2 : ℝ)⁻¹ := by gcongr
        _ = 2 / N := by field_simp
        _ ≤ 1 := by rw [div_le_one N0]; exact N2
        _ < _ := by linarith
  -- how many goes it takes
  set i := ⌈R ^ 2 / q⌉₊ with hi
  have i1 : R ^ 2 ≤ i * q := by rw [← div_le_iff₀ q0]; exact Nat.le_ceil _
  have i2 : i * q ≤ R ^ 2 + q := by
    have := Nat.ceil_lt_add_one (show 0 ≤ R ^ 2 / q by positivity)
    calc _ ≤ (R ^ 2 / q + 1) * q := by gcongr
      _ = _ := by field_simp
  have i3 : (i : ℝ) ≤ N / 2 := by
    have h1 : i * q ≤ 2 * R ^ 2 := by linarith
    have h2 : (i : ℝ) ≤ 2 * R ^ 2 / q := by rw [le_div_iff₀ q0]; exact h1
    refine h2.trans ?_
    rw [R2]
    have : 2 * (E * (q + s ^ 2) * (4 * l)) / q = 16 * (1 + s ^ 2 / q) * (E * l) / 2 := by field_simp; ring
    rw [this]; linarith
  have i4 : i ≤ N := by have : (i : ℝ) ≤ N := by linarith
                        exact_mod_cast this
  have main := stuck hY N stop N i 0 (by omega) h
  refine le_trans ?_ main
  have r1 : 1 / R ≤ Y := by
    rw [div_le_iff₀ R0]
    have h1 : 1 ≤ (Y * R) ^ 2 := by
      have : Y ^ 2 * q = 1 := by rw [hq]; field_simp
      rw [mul_pow, ← this]; gcongr
    nlinarith [mul_pos hY R0]
  have gain : ENNReal.ofReal (dense M h * ((1 / R) ^ 2 / 2)) * ENNReal.ofReal share ≤ mean M (fun w h => ENNReal.ofReal (w ()) * low Y R i (w ()) (tally M h)) h := by
    refine (mul_le_mul_left (small_gains hY h (by positivity) r1) _).trans ?_
    rw [← lintegral_mul_const' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_mono fun w => ?_
    rw [mul_assoc]
    refine mul_le_mul_right ?_ _
    by_cases hw : w () ∈ Set.Ioc 0 (1 / R)
    · rw [Set.indicator_of_mem hw]
      exact mul_le_mul_right (low_ge R0 sR hw.1.le (by have := hw.2; rwa [le_div_iff₀ R0] at this) (by rw [← hq]; exact i1) (by rw [← hq]; linarith)) _
    · rw [Set.indicator_of_notMem hw, zero_mul]; exact zero_le
  refine le_trans ?_ (mul_le_mul_right gain _)
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), Nat.cast_sub i4]
  refine ENNReal.ofReal_le_ofReal ?_
  have h5 : (N : ℝ) / 2 ≤ N - i := by linarith
  calc _ = (N : ℝ) / 2 * (dense M h * ((1 / R) ^ 2 / 2) * share) := by rw [div_pow, R2]; field_simp; ring
    _ ≤ _ := by gcongr
end Short

section NoWorse
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool}

/-- To go, by the record alone. -/
lemma next_go (hY : 0 < Y) {g : ℝ → ℝ → ℝ≥0∞} (hg : Measurable fun q : ℝ × ℝ => g q.1 q.2) (h : H) :
    next dare M (fun h => g (tally M h) (held M h)) h true = ∫⁻ t, g t (held M h + (Y ^ 2)⁻¹) ∂gaussianReal (tally M h + M.mean h () * (Y ^ 2)⁻¹) ((Y ^ 2)⁻¹ + ((Y ^ 2)⁻¹) ^ 2 / held M h).toNNReal := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have p0 : 0 < held M h := held_pos h
  have g1 : ∀ p, Measurable fun t => g t p := fun p => hg.comp (measurable_id.prodMk measurable_const)
  change after dare M _ h true = _
  rw [after_go]
  simp only [tell_go hY g1]
  generalize (Y ^ 2)⁻¹ = q at q0 ⊢
  have e1 : ∀ v : ℝ, ∫⁻ t, g t (held M h + q) ∂gaussianReal (tally M h + v * q) q.toNNReal = ∫⁻ t, g (v * q + t) (held M h + q) ∂gaussianReal (tally M h) q.toNNReal := fun v => by
    rw [← lintegral_map (f := fun t => g t (held M h + q)) (g := fun t => v * q + t) (g1 _) (measurable_const_add _), ProbabilityTheory.gaussianReal_map_const_add]
  simp only [e1]
  have m1 : Measurable fun p : ℝ × ℝ => g (p.1 + p.2) (held M h + q) := (g1 _).comp (measurable_fst.add measurable_snd)
  have m2 : Measurable fun x : ℝ => ∫⁻ t, g (x + t) (held M h + q) ∂gaussianReal (tally M h) q.toNNReal := Measurable.lintegral_prod_right' (f := fun p : ℝ × ℝ => g (p.1 + p.2) (held M h + q)) m1
  rw [by_one h (g := fun v => ∫⁻ t, g (v * q + t) (held M h + q) ∂gaussianReal (tally M h) q.toNNReal) (m2.comp (measurable_id.mul_const q)),
    ← lintegral_map (f := fun x => ∫⁻ t, g (x + t) (held M h + q) ∂gaussianReal (tally M h) q.toNNReal) (g := fun v => v * q) m2 (measurable_mul_const q),
    ProbabilityTheory.gaussianReal_map_mul_const, ← Measure.lintegral_conv (g1 _), ProbabilityTheory.gaussianReal_conv_gaussianReal]
  refine congrArg₂ (fun m V => ∫⁻ t, g t (held M h + q) ∂gaussianReal m V) (by ring) ?_
  refine NNReal.eq ?_
  rw [NNReal.coe_add, NNReal.coe_mul, Real.coe_toNNReal _ (by positivity), Real.coe_toNNReal _ q0.le, Real.coe_toNNReal _ (by positivity)]
  change q ^ 2 * (1 / held M h) + q = _
  ring

/-- One go turns the choice at least so often. -/
lemma turns (hY : 0 < Y) (h : H) {σ : ℝ} (σ0 : 0 < σ) (hσ : σ ^ 2 = (Y ^ 2)⁻¹ / (held M h * (held M h + (Y ^ 2)⁻¹))) (μ0 : M.mean h () ≤ 0) :
    ENNReal.ofReal (σ * ((√(2 * Real.pi))⁻¹ * Real.exp (-((2 + -(M.mean h ()) / σ) ^ 2 / 2)))) ≤ next dare M (fun h => ENNReal.ofReal (better (M.mean h))) h true := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have p0 : 0 < held M h := held_pos h
  have e1 : (fun h => ENNReal.ofReal (better (M.mean h))) = fun h => (fun s p : ℝ => ENNReal.ofReal (max 0 (s / p))) (tally M h) (held M h) := funext fun h => by simp only [better, mean_is]
  rw [e1, next_go hY (g := fun s p : ℝ => ENNReal.ofReal (max 0 (s / p))) (by fun_prop)]
  have eT : tally M h = held M h * M.mean h () := rfl
  set μ := M.mean h () with hμ
  rw [eT]
  generalize (Y ^ 2)⁻¹ = q at q0 hσ ⊢
  generalize held M h = p at p0 hσ ⊢
  set b := σ * (p + q) with hb
  have b0 : 0 < b := by positivity
  have eV : q + q ^ 2 / p = b ^ 2 := by rw [hb, mul_pow, hσ]; field_simp
  have em : p * μ + μ * q = μ * (p + q) := by ring
  rw [eV, em]
  have h1 := piece (a := μ * (p + q)) (V := b ^ 2) (x := b) (b := b) (r := (2 + -μ / σ) ^ 2 * b ^ 2) (by positivity) b0.le fun t ht => by
    obtain ⟨t1, t2⟩ := ht
    rw [← mul_pow]
    have e : (2 + -μ / σ) * b = 2 * b - μ * (p + q) := by rw [hb]; field_simp; ring
    have : μ * (p + q) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg μ0 (by positivity)
    rw [e]; exact sq_le_sq' (by linarith) (by linarith)
  calc _ = ENNReal.ofReal σ * ENNReal.ofReal (b * ((√(2 * Real.pi * b ^ 2))⁻¹ * Real.exp (-((2 + -μ / σ) ^ 2 * b ^ 2 / (2 * b ^ 2))))) := by
        rw [← ENNReal.ofReal_mul σ0.le, Real.sqrt_mul (show 0 ≤ 2 * Real.pi by positivity) (b ^ 2), Real.sqrt_sq b0.le]
        congr 2
        rw [show (2 + -μ / σ) ^ 2 * b ^ 2 / (2 * b ^ 2) = (2 + -μ / σ) ^ 2 / 2 by field_simp]
        field_simp
    _ ≤ ENNReal.ofReal σ * gaussianReal (μ * (p + q)) (b ^ 2).toNNReal (Set.Icc b (b + b)) := mul_le_mul_right h1 _
    _ = ∫⁻ _ in Set.Icc b (b + b), ENNReal.ofReal σ ∂gaussianReal (μ * (p + q)) (b ^ 2).toNNReal := by rw [setLIntegral_const]
    _ ≤ ∫⁻ t in Set.Icc b (b + b), ENNReal.ofReal (max 0 (t / (p + q))) ∂gaussianReal (μ * (p + q)) (b ^ 2).toNNReal := by
        refine setLIntegral_mono (by fun_prop) fun t ht => ENNReal.ofReal_le_ofReal (le_max_of_le_right ?_)
        rw [le_div_iff₀ (by positivity)]; exact ht.1
    _ ≤ _ := setLIntegral_le_lintegral _ _

/-- **One ask doesn't stop too soon either**: where it stays after `m` episodes the mean is some `√log m` widths of an answer below nought. -/
lemma stays_far (hY : 0 < Y) (hl : Lives dare M better (fun _ => 0) 0 act) {m : ℕ} {h : H} (ha : act m h = false) :
    tally M h ≤ 0 ∧ Real.log (m + 1 : ℕ) ≤ (√(1 / (Y ^ 2)⁻¹ + 1 / held M h) * -(tally M h) + 4) ^ 2 := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have p0 : 0 < held M h := held_pos h
  have h1 := hl m h
  rw [ENNReal.coe_zero, zero_mul, add_zero, one_mul, ha] at h1
  have h2 : line dare M better 0 (m + 1 : ℕ) h false ≤ line dare M better 0 (m + 1 : ℕ) h true := h1.trans (iInf_le _ true)
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have Xt : X ≠ ⊤ := ENNReal.natCast_ne_top _
  have hc := cert_meas_of (B := dare) (M := M) better_meas
  have e1 : ∀ u, next dare M (ahead dare M better 0 X) h u = X * next dare M (cert dare M better) h u := fun u => next_mul dare M Xt h u
  have e2 : next dare M (cert dare M better) h false = cert dare M better h := next_stay M hY fun h' k => (cert_flat _ _ k).symm
  have lt := lacks_finite (M := M) hY dare_best h false
  have ct : cert dare M better h ≠ ⊤ := ne_top_of_le_ne_top lt (iInf_le _ false)
  rw [line, line, e1, e1, e2, lacks_stay hY, lacks_is (B := dare) (M := M) hY dare_up dare_best better_meas h true, dare_pay, add_assoc, add_assoc, ENNReal.add_le_add_iff_left ct] at h2
  simp only [ite_true] at h2
  have μ0 : M.mean h () ≤ 0 := by
    by_contra hp
    push Not at hp
    have b1 : better (M.mean h) = M.mean h () := max_eq_right hp.le
    rw [b1, sub_self, ENNReal.ofReal_zero, zero_add] at h2
    have h3 := h2.trans (mul_le_mul_right (cert_next hY better_meas h true) X)
    have h4 : ENNReal.ofReal (M.mean h ()) + X * cert dare M better h ≤ 0 + X * cert dare M better h := by rwa [zero_add]
    have h5 := (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top Xt ct)).1 h4
    exact absurd (ENNReal.ofReal_pos.2 hp) (not_lt.2 h5)
  have b0 : better (M.mean h) = 0 := max_eq_left μ0
  rw [b0, ENNReal.ofReal_zero, zero_add, zero_sub] at h2
  -- one go wins no more than it costs
  have e3 : next dare M (cert dare M better) h true + next dare M (fun h => ENNReal.ofReal (better (M.mean h))) h true = cert dare M better h := by
    rw [← next_add dare M hc, ← funext (lacks_stay (M := M) hY), lacks_next hY better_meas, lacks_stay hY, b0, ENNReal.ofReal_zero, add_zero]
  have nt : next dare M (cert dare M better) h true ≠ ⊤ := ne_top_of_le_ne_top ct (cert_next hY better_meas h true)
  rw [← e3, mul_add, add_comm (ENNReal.ofReal _), ENNReal.add_le_add_iff_left (ENNReal.mul_ne_top Xt nt)] at h2
  have T0 : tally M h ≤ 0 := mul_nonpos_of_nonneg_of_nonpos p0.le μ0
  refine ⟨T0, ?_⟩
  set v := (Y ^ 2)⁻¹ / (held M h * (held M h + (Y ^ 2)⁻¹)) with hv
  have v0 : 0 < v := by positivity
  have σ0 : 0 < √v := Real.sqrt_pos.2 v0
  have h3 := (mul_le_mul_right (turns hY h σ0 (Real.sq_sqrt v0.le) μ0) X).trans h2
  set y := -(M.mean h ()) / √v with hy
  have y0 : 0 ≤ y := div_nonneg (by linarith) σ0.le
  rw [hX, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_le_ofReal_iff (by linarith)] at h3
  have ey : √(1 / (Y ^ 2)⁻¹ + 1 / held M h) * -(tally M h) = y := by
    have e : 1 / (Y ^ 2)⁻¹ + 1 / held M h = v⁻¹ * (1 / held M h) ^ 2 := by rw [hv]; field_simp
    rw [e, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity), Real.sqrt_inv, hy, mean_is]; field_simp
  rw [ey]
  have h4 : ((m + 1 : ℕ) : ℝ) * ((√(2 * Real.pi))⁻¹ * Real.exp (-((2 + y) ^ 2 / 2))) ≤ y := by
    rw [hy, le_div_iff₀ σ0, ← hy]; refine le_trans (le_of_eq ?_) h3; ring
  have pi4 : √(2 * Real.pi) ≤ Real.exp 2 := by
    have h5 : √(2 * Real.pi) ≤ 3 := Real.sqrt_le_iff.2 ⟨by norm_num, by linarith [Real.pi_lt_d2]⟩
    have := Real.add_one_le_exp (2 : ℝ)
    linarith
  have h5 : ((m + 1 : ℕ) : ℝ) ≤ y * (Real.exp 2 * Real.exp ((2 + y) ^ 2 / 2)) := by
    have h6 : ((m + 1 : ℕ) : ℝ) = ((m + 1 : ℕ) : ℝ) * ((√(2 * Real.pi))⁻¹ * Real.exp (-((2 + y) ^ 2 / 2))) * (√(2 * Real.pi) * Real.exp ((2 + y) ^ 2 / 2)) := by
      rw [Real.exp_neg]; field_simp
    rw [h6]; gcongr
  have h7 : ((m + 1 : ℕ) : ℝ) ≤ Real.exp ((y + 4) ^ 2) := by
    refine h5.trans ?_
    calc _ ≤ Real.exp y * (Real.exp 2 * Real.exp ((2 + y) ^ 2 / 2)) := by gcongr; linarith [Real.add_one_le_exp y]
      _ = Real.exp (y + (2 + (2 + y) ^ 2 / 2)) := by rw [Real.exp_add, Real.exp_add]
      _ ≤ _ := Real.exp_le_exp.2 (by nlinarith)
  calc _ ≤ Real.log (Real.exp ((y + 4) ^ 2)) := Real.log_le_log (by positivity) h7
    _ = _ := Real.log_exp _

/-! ### How often a good world is given up -/

/-- In a world where going pays `v`, what it pays, weighed by how low the sum is. -/
noncomputable def given (R v s : ℝ) : ℝ≥0∞ := ENNReal.ofReal v * ENNReal.ofReal (Real.exp (-(2 * v) * (s + R)))

lemma given_meas (M : Mind Unit H Y) (R : ℝ) : Measurable fun p : (Unit → ℝ) × H => given R (p.1 ()) (tally M p.2) := by
  have m1 : Measurable fun q : (Unit → ℝ) × H => q.1 () := (measurable_pi_apply ()).comp measurable_fst
  have m2 : Measurable fun q : (Unit → ℝ) × H => tally M q.2 := tally_meas.comp measurable_snd
  unfold given; fun_prop

/-- It stays the same in the mean, whatever is done. -/
lemma given_next (hY : 0 < Y) (R : ℝ) (h : H) (u : Bool) : next dare M (mean M fun w h => given R (w ()) (tally M h)) h u = mean M (fun w h => given R (w ()) (tally M h)) h := by
  cases u
  · exact next_stay M hY fun h' s => by simp only [mean, s.bel M, same_tally s]
  · rw [next_mean dare M hY (given_meas M R), after_go]
    refine lintegral_congr fun w => congrArg _ ?_
    have e0 : dare.tell M (fun w h => given R (w ()) (tally M h)) true () 1 w h = dare.tell M (fun _ h => given R (w ()) (tally M h)) true () 1 w h := by simp only [Body.tell]
    have mg : Measurable fun s => given R (w ()) s := by unfold given; fun_prop
    rw [e0, tell_go hY (g := fun s _ => given R (w ()) s) fun _ => mg]
    have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
    generalize (Y ^ 2)⁻¹ = q at q0 ⊢
    have e1 : ∀ t : ℝ, given R (w ()) t = ENNReal.ofReal (w ()) * ENNReal.ofReal (Real.exp (-(2 * w ()) * R)) * ENNReal.ofReal (Real.exp (-(2 * w ()) * t)) := fun t => by
      rw [given, mul_assoc, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
      refine congrArg (fun x => ENNReal.ofReal (w ()) * ENNReal.ofReal (Real.exp x)) ?_
      ring
    simp only [e1]
    rw [lintegral_const_mul _ (by fun_prop), mean_exp, Real.coe_toNNReal _ q0.le]
    refine congrArg (fun x => ENNReal.ofReal (w ()) * ENNReal.ofReal (Real.exp (-(2 * w ()) * R)) * ENNReal.ofReal (Real.exp x)) ?_
    ring

lemma given_stay {R : ℝ} {h : H} (hs : tally M h ≤ -R) : cert dare M better h ≤ mean M (fun w h => given R (w ()) (tally M h)) h := by
  refine (iInf_le _ false).trans (lintegral_mono fun w => mul_le_mul_right ?_ _)
  have e : ENNReal.ofReal (better w - dare.pay w false) = ENNReal.ofReal (w ()) := by simp only [dare_pay, better]; simp [ENNReal.ofReal_max]
  rw [e]
  change ENNReal.ofReal (w ()) ≤ ENNReal.ofReal (w ()) * ENNReal.ofReal (Real.exp (-(2 * w ()) * (tally M h + R)))
  rcases le_total (w ()) 0 with hw | hw
  · rw [ENNReal.ofReal_of_nonpos hw]; exact zero_le
  · refine le_mul_of_one_le_right zero_le ?_
    rw [← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal (Real.one_le_exp ?_)
    nlinarith

/-- At the start it is as `1 / R²`: worlds good by `v` are given up with chance `exp (-2 v R)`. -/
lemma given_start (h : H) {R : ℝ} (hR : 0 < R) (hs : 2 * |tally M h| ≤ R) : mean M (fun w h => given R (w ()) (tally M h)) h ≤ ENNReal.ofReal (√(held M h) / R ^ 2) := by
  have p0 : 0 < held M h := held_pos h
  have V0 : 0 < 1 / held M h := by positivity
  have vn : (1 / held M h).toNNReal ≠ 0 := (Real.toNNReal_pos.2 V0).ne'
  have mg : Measurable fun v : ℝ => given R v (tally M h) := by unfold given; fun_prop
  rw [mean, by_one h (g := fun v => given R v (tally M h)) mg, ProbabilityTheory.gaussianReal_of_var_ne_zero _ vn, lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) mg]
  set b := √(held M h) with hb
  have b0 : 0 < b := Real.sqrt_pos.2 p0
  have pdf : ∀ t, gaussianPDF (M.mean h ()) (1 / held M h).toNNReal t ≤ ENNReal.ofReal b := fun t => by
    refine ENNReal.ofReal_le_ofReal ?_
    rw [ProbabilityTheory.gaussianPDFReal_def]
    simp only [Real.coe_toNNReal _ V0.le]
    refine (mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (t - M.mean h ())]) (by positivity)))).trans ?_
    rw [Real.sqrt_mul (by positivity), Real.sqrt_div zero_le_one, Real.sqrt_one, ← hb, mul_one_div, inv_div]
    refine div_le_self b0.le ?_
    rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three]
  have low : ∀ v, given R v (tally M h) ≤ (Set.Ioi 0).indicator (fun v => ENNReal.ofReal (v * Real.exp (-(R * v)))) v := fun v => by
    by_cases hv : v ∈ Set.Ioi (0 : ℝ)
    · rw [Set.indicator_of_mem hv, given, ← ENNReal.ofReal_mul (le_of_lt hv)]
      have v0 : 0 < v := hv
      refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) v0.le)
      have := neg_abs_le (tally M h)
      nlinarith
    · rw [given, ENNReal.ofReal_of_nonpos (not_lt.1 hv), zero_mul]; exact zero_le
  have mi : Measurable ((Set.Ioi 0).indicator fun v : ℝ => ENNReal.ofReal (v * Real.exp (-(R * v)))) := (by fun_prop : Measurable fun v : ℝ => ENNReal.ofReal (v * Real.exp (-(R * v)))).indicator measurableSet_Ioi
  have int : ∫⁻ v in Set.Ioi (0 : ℝ), ENNReal.ofReal (v * Real.exp (-(R * v))) = ENNReal.ofReal (1 / R ^ 2) := by
    have g1 := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 2) (r := R) (by norm_num) hR
    have e : ∀ v ∈ Set.Ioi (0 : ℝ), v ^ ((2 : ℝ) - 1) * Real.exp (-(R * v)) = v * Real.exp (-(R * v)) := fun v _ => by norm_num
    have g0 : Real.Gamma 2 = 1 := by
      have := Real.Gamma_nat_eq_factorial 1
      rwa [Nat.cast_one, one_add_one_eq_two, Nat.factorial_one, Nat.cast_one] at this
    rw [setIntegral_congr_fun measurableSet_Ioi e, g0, mul_one] at g1
    have g2 : (1 / R) ^ (2 : ℝ) = 1 / R ^ 2 := by rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]; field_simp
    rw [g2] at g1
    have int : IntegrableOn (fun v : ℝ => v * Real.exp (-(R * v))) (Set.Ioi 0) := by
      by_contra hn
      rw [integral_undef hn] at g1
      have : 0 < 1 / R ^ 2 := by positivity
      linarith
    rw [← g1, ofReal_integral_eq_lintegral_ofReal int]
    exact (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall fun v hv => mul_nonneg (le_of_lt hv) (Real.exp_pos _).le)
  calc _ ≤ ∫⁻ v, ENNReal.ofReal b * (Set.Ioi 0).indicator (fun v => ENNReal.ofReal (v * Real.exp (-(R * v)))) v := lintegral_mono fun v => mul_le_mul' (pdf v) (low v)
    _ = _ := by rw [lintegral_const_mul _ mi, lintegral_indicator measurableSet_Ioi, int, ← ENNReal.ofReal_mul b0.le]; congr 1; ring

/-! ### The whole life -/

/-- What isn't known, summed over goes: each makes it narrower. -/
noncomputable def roots (q : ℝ) (n : ℕ) (p : ℝ) : ℝ≥0∞ := ∑ i ∈ range n, ENNReal.ofReal (1 / √(p + i * q))

lemma roots_succ (q : ℝ) (n : ℕ) (p : ℝ) : roots q (n + 1) p = ENNReal.ofReal (1 / √p) + roots q n (p + q) := by
  rw [roots, sum_range_succ', add_comm]
  refine congrArg₂ _ (by simp) (Finset.sum_congr rfl fun i _ => ?_)
  rw [show p + ((i + 1 : ℕ) : ℝ) * q = p + q + i * q by push_cast; ring]

lemma roots_le {q p : ℝ} (hq : 0 < q) (hp : 0 < p) (n : ℕ) : roots q n p ≤ ENNReal.ofReal (2 / √(min p q) * √n) := by
  have m0 : 0 < min p q := lt_min hp hq
  induction n with
  | zero => simp [roots]
  | succ n ih =>
    have n0 : 0 < √((n + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
    have h1 : 1 / √(p + n * q) ≤ 1 / √(min p q) * (1 / √((n + 1 : ℕ) : ℝ)) := by
      rw [one_div_mul_one_div, ← Real.sqrt_mul m0.le]
      refine one_div_le_one_div_of_le (Real.sqrt_pos.2 (by positivity)) (Real.sqrt_le_sqrt ?_)
      push_cast
      nlinarith [min_le_left p q, mul_le_mul_of_nonneg_left (min_le_right p q) (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have h2 : 1 / √((n + 1 : ℕ) : ℝ) ≤ 2 * (√((n + 1 : ℕ) : ℝ) - √(n : ℝ)) := by
      have a1 := Real.sq_sqrt (Nat.cast_nonneg (n + 1) : (0 : ℝ) ≤ ((n + 1 : ℕ) : ℝ))
      have a2 := Real.sq_sqrt (Nat.cast_nonneg n : (0 : ℝ) ≤ (n : ℝ))
      rw [div_le_iff₀ n0]
      push_cast at a1 ⊢
      nlinarith [sq_nonneg (√((n : ℝ) + 1) - √(n : ℝ))]
    rw [roots, sum_range_succ]
    refine (add_le_add ih le_rfl).trans ?_
    rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    calc _ ≤ 2 / √(min p q) * √n + 1 / √(min p q) * (2 * (√((n + 1 : ℕ) : ℝ) - √(n : ℝ))) := by gcongr; exact h1.trans (by gcongr)
      _ = _ := by ring

/-- What isn't known at a record is no wider than the belief. -/
lemma cert_width (hY : 0 < Y) (h : H) : cert dare M better h ≤ ENNReal.ofReal (1 / √(held M h)) := by
  have p0 : 0 < held M h := held_pos h
  refine (iInf_le _ _).trans (near_mean hY h (s := 1 / √(held M h)) (by positivity) ?_)
  rw [C_is, div_pow, Real.sq_sqrt p0.le, one_pow]

/-- What isn't known, over a life of one ask: at each episode it stays, a share of the good worlds; at each it goes, a width that falls. -/
lemma dim_le (hY : 0 < Y) (hl : Lives dare M better (fun _ => 0) 0 act) {p₀ L₀ : ℝ} (hp : 0 < p₀) (hL : 64 ≤ L₀) (n) : ∀ m h, p₀ ≤ held M h →
    dim dare M better act n m h ≤ (∑ j ∈ range n, if L₀ ≤ Real.log (m + j + 1 : ℕ) then mean M (fun w h => given (√(Real.log (m + j + 1 : ℕ) / (4 * (1 / (Y ^ 2)⁻¹ + 1 / p₀)))) (w ()) (tally M h)) h else ENNReal.ofReal (1 / √p₀)) + roots (Y ^ 2)⁻¹ n (held M h) := by
  induction n with
  | zero => intro m h _; simp [dim]
  | succ n ih =>
    intro m h hh
    have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
    have hh0 : 0 < held M h := held_pos h
    set G : ℕ → H → ℝ≥0∞ := fun j h => if L₀ ≤ Real.log (j + 1 : ℕ) then mean M (fun w h => given (√(Real.log (j + 1 : ℕ) / (4 * (1 / (Y ^ 2)⁻¹ + 1 / p₀)))) (w ()) (tally M h)) h else ENNReal.ofReal (1 / √p₀) with hG
    have Gm : ∀ j, Measurable (G j) := fun j => by
      simp only [hG]; split_ifs
      · exact mean_meas M (given_meas M _)
      · exact measurable_const
    have Gn : ∀ j u, next dare M (G j) h u = G j h := fun j u => by
      simp only [hG]; split_ifs
      · exact given_next hY _ h u
      · exact next_const dare M hY _ h u
    have ih' : ∀ h, p₀ ≤ held M h → dim dare M better act n (m + 1) h ≤ (∑ j ∈ range n, G (m + 1 + j) h) + roots (Y ^ 2)⁻¹ n (held M h) := ih (m + 1)
    have e : (∑ j ∈ range (n + 1), G (m + j) h) = (∑ j ∈ range n, G (m + 1 + j) h) + G m h := by
      rw [sum_range_succ']; refine congrArg₂ _ (Finset.sum_congr rfl fun j _ => by rw [show m + (j + 1) = m + 1 + j by ring]) (by rw [add_zero])
    change _ ≤ (∑ j ∈ range (n + 1), G (m + j) h) + _
    have sm : Measurable fun h => ∑ j ∈ range n, G (m + 1 + j) h := Finset.measurable_sum _ fun j _ => Gm _
    have step : ∀ (u : Bool) (r : ℝ≥0∞), (∀ h', Goes dare M u () 1 h h' → roots (Y ^ 2)⁻¹ n (held M h') ≤ r) → next dare M (dim dare M better act n (m + 1)) h u ≤ (∑ j ∈ range n, G (m + 1 + j) h) + r := fun u r hr => by
      calc _ ≤ next dare M (fun h => (∑ j ∈ range n, G (m + 1 + j) h) + r) h u := next_goes dare M fun o h' g => by
            refine (ih' h' ?_).trans (add_le_add le_rfl (hr h' g))
            rw [held, told_go hY g, ← held]; split_ifs <;> linarith
        _ = _ := by rw [next_add dare M sm, next_const dare M hY, next_sum dare M _ (fun j => Gm _) hY]; simp only [Gn]
    rw [dim, e]
    cases ha : act m h
    · obtain ⟨T0, hT⟩ := stays_far hY hl ha
      have h1 : cert dare M better h ≤ G m h := by
        simp only [hG]; split_ifs with c
        · refine given_stay ?_
          set l := Real.log (m + 1 : ℕ) with hl'
          have l0 : 0 < l := by linarith
          set κ := 1 / (Y ^ 2)⁻¹ + 1 / p₀ with hκ
          have κ0 : 0 < κ := by positivity
          have κ1 : 1 / (Y ^ 2)⁻¹ + 1 / held M h ≤ κ := by rw [hκ]; gcongr
          have h2 : l ≤ (√κ * -(tally M h) + 4) ^ 2 := hT.trans (by
            have : 0 ≤ -(tally M h) := by linarith
            gcongr)
          have h3 : √l ≤ √κ * -(tally M h) + 4 := Real.sqrt_le_iff.2 ⟨by have : 0 ≤ -(tally M h) := by linarith
                                                                         positivity, h2⟩
          have h4 : 8 ≤ √l := Real.le_sqrt_of_sq_le (by norm_num; linarith)
          have h5 : √l / 2 ≤ √κ * -(tally M h) := by linarith
          rw [Real.sqrt_div l0.le, Real.sqrt_mul (by norm_num), show √(4 : ℝ) = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)]
          have h6 : √l / (2 * √κ) ≤ -(tally M h) := by
            have : 0 < √κ := Real.sqrt_pos.2 κ0
            rw [div_le_iff₀ (by positivity)]; linarith
          linarith
        · refine (cert_width hY h).trans (ENNReal.ofReal_le_ofReal ?_)
          exact one_div_le_one_div_of_le (Real.sqrt_pos.2 hp) (Real.sqrt_le_sqrt hh)
      have h2 := step false (roots (Y ^ 2)⁻¹ n (held M h)) fun h' g => by
        rw [held, told_go hY g, ← held]; simp
      calc _ ≤ G m h + ((∑ j ∈ range n, G (m + 1 + j) h) + roots (Y ^ 2)⁻¹ n (held M h)) := add_le_add h1 h2
        _ ≤ G m h + ((∑ j ∈ range n, G (m + 1 + j) h) + roots (Y ^ 2)⁻¹ (n + 1) (held M h)) := by
          gcongr; rw [roots, roots, sum_range_succ]; exact le_self_add
        _ = _ := by ring
    · have h2 := step true (roots (Y ^ 2)⁻¹ n (held M h + (Y ^ 2)⁻¹)) fun h' g => by
        rw [held, told_go hY g, ← held]; simp
      calc _ ≤ ENNReal.ofReal (1 / √(held M h)) + ((∑ j ∈ range n, G (m + 1 + j) h) + roots (Y ^ 2)⁻¹ n (held M h + (Y ^ 2)⁻¹)) := add_le_add (cert_width hY h) h2
        _ = (∑ j ∈ range n, G (m + 1 + j) h) + roots (Y ^ 2)⁻¹ (n + 1) (held M h) := by rw [roots_succ]; ring
        _ ≤ _ := by gcongr; exact le_self_add

/-- One over the log, summed. -/
lemma over_log {N : ℕ} (hN : 0 < N) : ∑ m ∈ range N, 1 / (1 + Real.log (m + 1 : ℕ)) ≤ 4 * (N / (1 + Real.log N)) ∧ √(N : ℝ) ≤ 2 * (N / (1 + Real.log N)) := by
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  have r0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 N0
  have rr : √(N : ℝ) * √(N : ℝ) = N := Real.mul_self_sqrt N0.le
  have h1 : √(N : ℝ) ≤ 2 * (N / (1 + Real.log N)) := by
    have h2 := Real.log_le_sub_one_of_pos r0
    rw [Real.log_sqrt N0.le] at h2
    rw [← mul_div_assoc, le_div_iff₀ (by linarith)]; nlinarith
  refine ⟨?_, h1⟩
  have h2 : ∀ m ∈ range N, 1 / (1 + Real.log (m + 1 : ℕ)) ≤ 2 / (1 + Real.log N) + if m ∈ range (Nat.sqrt N) then 1 else 0 := fun m hm => by
    have lm : 0 ≤ Real.log (m + 1 : ℕ) := Real.log_nonneg (by exact_mod_cast Nat.le_add_left 1 m)
    split_ifs with c
    · have : 1 / (1 + Real.log (m + 1 : ℕ)) ≤ 1 := by rw [div_le_one (by linarith)]; linarith
      have : 0 ≤ 2 / (1 + Real.log N) := by positivity
      linarith
    · rw [add_zero, div_le_div_iff₀ (by linarith) (by linarith)]
      have h3 : N ≤ (m + 1) ^ 2 := by
        by_contra h4
        exact c (mem_range.2 (Nat.le_sqrt'.2 (not_le.1 h4).le))
      have h4 : Real.log N ≤ 2 * Real.log (m + 1 : ℕ) := by
        have := Real.log_le_log N0 (show (N : ℝ) ≤ ((m + 1 : ℕ) : ℝ) ^ 2 by exact_mod_cast h3)
        rwa [Real.log_pow] at this
      linarith
  refine (sum_le_sum h2).trans ?_
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
  have h5 : ∑ m ∈ range N, (if m ∈ range (Nat.sqrt N) then (1 : ℝ) else 0) ≤ √(N : ℝ) := by
    rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
    have : #((range N).filter fun m => m ∈ range (Nat.sqrt N)) ≤ Nat.sqrt N := (card_le_card fun m hm => (mem_filter.1 hm).2).trans (card_range _).le
    refine (show _ ≤ ((Nat.sqrt N : ℕ) : ℝ) by exact_mod_cast this).trans ?_
    refine Real.le_sqrt_of_sq_le ?_
    exact_mod_cast Nat.sqrt_le' N
  calc _ ≤ (N : ℝ) * (2 / (1 + Real.log N)) + 2 * (N / (1 + Real.log N)) := by linarith
    _ = _ := by ring

/-- **And one ask loses no more than a number times `N / log N` there**, from any belief: so that is its order. -/
theorem no_worse (hY : 0 < Y) (h : H) : ∃ C : ℝ, ∀ act : ℕ → H → Bool, Lives dare M better (fun _ => 0) 0 act → ∀ N : ℕ, 0 < N → lost dare M better act N 0 h ≤ ENNReal.ofReal (C * (N / (1 + Real.log N))) := by
  have q0 : 0 < (Y ^ 2)⁻¹ := by positivity
  have p0 : 0 < held M h := held_pos h
  set κ := 1 / (Y ^ 2)⁻¹ + 1 / held M h with hκ
  have κ0 : 0 < κ := by positivity
  set L₀ := max 64 (16 * κ * (tally M h) ^ 2) with hL
  have L64 : 64 ≤ L₀ := le_max_left _ _
  set A := 1 / √(held M h) * (1 + L₀) + 2 * (√(held M h) * (4 * κ)) with hA
  have A0 : 0 < A := by positivity
  set D := 2 / √(min (held M h) (Y ^ 2)⁻¹) with hD
  have D0 : 0 ≤ D := by positivity
  refine ⟨2 * (4 * A + 2 * D), fun act hl N hN => ?_⟩
  have h1 := twice hY better_meas (cert_meas_of better_meas) hl N 0 h
  rw [Nat.cast_zero, zero_mul, zero_add] at h1
  have h2 := dim_le hY hl p0 L64 N 0 h le_rfl
  have h3 : ∀ m ∈ range N, (if L₀ ≤ Real.log (0 + m + 1 : ℕ) then mean M (fun w h' => given (√(Real.log (0 + m + 1 : ℕ) / (4 * (1 / (Y ^ 2)⁻¹ + 1 / held M h)))) (w ()) (tally M h')) h else ENNReal.ofReal (1 / √(held M h))) ≤ ENNReal.ofReal (A * (1 / (1 + Real.log (m + 1 : ℕ)))) := fun m _ => by
    rw [zero_add, ← hκ]
    set l := Real.log (m + 1 : ℕ) with hl'
    have l0 : 0 ≤ l := Real.log_nonneg (by exact_mod_cast Nat.le_add_left 1 m)
    split_ifs with c
    · have lp : 0 < l := by linarith
      have R0 : 0 < √(l / (4 * κ)) := Real.sqrt_pos.2 (by positivity)
      refine (given_start h R0 ?_).trans (ENNReal.ofReal_le_ofReal ?_)
      · refine Real.le_sqrt_of_sq_le ?_
        rw [mul_pow, sq_abs, le_div_iff₀ (by positivity)]
        have := (le_max_right 64 (16 * κ * (tally M h) ^ 2)).trans c
        linarith
      · rw [Real.sq_sqrt (by positivity), div_div_eq_mul_div, mul_one_div, div_le_div_iff₀ lp (by linarith)]
        have a1 : 0 ≤ 1 / √(held M h) * (1 + L₀) := by positivity
        have a2 : 0 ≤ √(held M h) * (4 * κ) := by positivity
        rw [hA]; nlinarith [mul_nonneg a1 l0, mul_nonneg a2 (show 0 ≤ l - 1 by linarith)]
    · refine ENNReal.ofReal_le_ofReal ?_
      rw [mul_one_div, le_div_iff₀ (by linarith), hA]
      have : 1 / √(held M h) * (1 + l) ≤ 1 / √(held M h) * (1 + L₀) := by push Not at c; gcongr
      have : 0 ≤ 2 * (√(held M h) * (4 * κ)) := by positivity
      linarith
  obtain ⟨s1, s2⟩ := over_log hN
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  have h4 : dim dare M better act N 0 h ≤ ENNReal.ofReal ((4 * A + 2 * D) * (N / (1 + Real.log N))) := by
    refine (h2.trans (add_le_add (sum_le_sum h3) (roots_le q0 p0 N))).trans ?_
    rw [← ENNReal.ofReal_sum_of_nonneg fun m _ => by
      have : 0 ≤ Real.log (m + 1 : ℕ) := Real.log_nonneg (by exact_mod_cast Nat.le_add_left 1 m)
      positivity, ← mul_sum, ← ENNReal.ofReal_add (mul_nonneg A0.le (sum_nonneg fun m _ => by
      have : 0 ≤ Real.log (m + 1 : ℕ) := Real.log_nonneg (by exact_mod_cast Nat.le_add_left 1 m)
      positivity)) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    calc _ ≤ A * (4 * (N / (1 + Real.log N))) + D * (2 * (N / (1 + Real.log N))) := by rw [← hD]; gcongr
      _ = _ := by ring
  refine h1.trans ((mul_le_mul_right h4 _).trans (le_of_eq ?_))
  rw [← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num), mul_assoc 2]
end NoWorse

section Free
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act : ℕ → H → U}

/-- **Every way tells of every difference**: whatever course an episode takes, its keys tell of the difference in pay of any two ways, at least `τ` of an answer about it. -/
def Tells (B : Body k U O L) (τ : ℝ) : Prop :=
  ∀ u o, 0 < B.p u o → ∀ a b (y : k → ℝ), τ * ((B.keys b - B.keys a) ⬝ᵥ y) ^ 2 ≤ ∑ l ∈ range L, (B.key l u o ⬝ᵥ y) ^ 2

lemma told_form (u : U) (o : O) (y : k → ℝ) : y ⬝ᵥ B.told Y L u o *ᵥ y = (Y ^ 2)⁻¹ * ∑ l ∈ range L, (B.key l u o ⬝ᵥ y) ^ 2 := by
  rw [Body.told, sum_mulVec, dotProduct_sum, mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
  simp only [dotProduct_smul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm y]; ring

/-- Only courses that may come count. -/
lemma next_met {f g : H → ℝ≥0∞} {h : H} {u : U} (hf : ∀ o h', 0 < B.p u o → Goes B M u o L h h' → f h' ≤ g h') : next B M f h u ≤ next B M g h u := by
  refine sum_le_sum fun o _ => ?_
  rcases (B.nn u o).eq_or_lt with e | p
  · rw [← e, ENNReal.ofReal_zero, zero_mul, zero_mul]
  · exact mul_le_mul_right (lintegral_mono fun w => mul_le_mul_right (tell_goes B M u o L w h fun h' g => hf o h' p g) _) _

/-- A bell of width `ρ`, on the worlds. -/
noncomputable def bell (ρ t : ℝ) : ℝ≥0∞ := ENNReal.ofReal (4 * ρ * Real.exp (-(t ^ 2 / (2 * ρ ^ 2))))

lemma bell_meas (ρ : ℝ) : Measurable (bell ρ) := by unfold bell; fun_prop

/-- What is hoped of a number whose mean is no more than nought is under the bell's mean. -/
lemma bell_over (hY : 0 < Y) (h : H) (x : k → ℝ) (c : ℝ) {ρ : ℝ} (hρ : 0 < ρ) (hw : wid M h x ≤ ρ) (ha : x ⬝ᵥ M.mean h - c ≤ 0) :
    ∫⁻ w, M.bel h w * ENNReal.ofReal (x ⬝ᵥ w - c) ≤ ∫⁻ w, M.bel h w * bell ρ (x ⬝ᵥ w - c) := by
  have b := M.bel_meas h
  have mx : Measurable fun w : k → ℝ => x ⬝ᵥ w := meas_dot measurable_const measurable_id
  have fn := form_nonneg (M.pos h) x
  have hv : x ⬝ᵥ M.C h *ᵥ x ≤ ρ ^ 2 := by rw [← wid_sq]; exact pow_le_pow_left₀ (wid_nn h x) hw 2
  set a := x ⬝ᵥ M.mean h - c with ha'
  set E := (a ^ 2 + x ⬝ᵥ M.C h *ᵥ x) / (2 * ρ ^ 2) with hE
  have E0 : 0 ≤ E := by positivity
  have h1 : ∫⁻ w, M.bel h w * ENNReal.ofReal (x ⬝ᵥ w - c) ≤ ENNReal.ofReal (2 * ρ * Real.exp (-(a ^ 2 / (2 * ρ ^ 2)))) := by
    have mg : Measurable fun t : ℝ => ENNReal.ofReal t := ENNReal.measurable_ofReal
    rw [by_number M h x (g := fun t => ENNReal.ofReal (t - c)) (mg.comp (measurable_id.sub_const c)),
      ← lintegral_map (f := fun t => ENNReal.ofReal t) (g := fun t => t - c) mg (by fun_prop), ProbabilityTheory.gaussianReal_map_sub_const]
    exact above ha hρ (by rw [Real.coe_toNNReal _ fn]; exact hv)
  have h2 : ENNReal.ofReal (4 * ρ * Real.exp (-E)) ≤ ∫⁻ w, M.bel h w * bell ρ (x ⬝ᵥ w - c) := by
    set K := 4 * ρ * Real.exp (-E) with hK
    have K0 : 0 < K := by positivity
    have sq := M.square hY h x c
    have mq : Measurable fun w : k → ℝ => ENNReal.ofReal ((x ⬝ᵥ w - c) ^ 2) := ((mx.sub_const c).pow_const 2).ennreal_ofReal
    have mb : Measurable fun w : k → ℝ => M.bel h w * bell ρ (x ⬝ᵥ w - c) := b.mul ((bell_meas ρ).comp (mx.sub_const c))
    have mr : Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - c) ^ 2) := b.mul mq
    have low : ∀ w, M.bel h w * ENNReal.ofReal (K * (1 + E)) ≤ M.bel h w * bell ρ (x ⬝ᵥ w - c) + ENNReal.ofReal (K / (2 * ρ ^ 2)) * (M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - c) ^ 2)) := fun w => by
      rw [mul_left_comm, ← mul_add]
      refine mul_le_mul_right ?_ _
      rw [bell, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      set T := (x ⬝ᵥ w - c) ^ 2 / (2 * ρ ^ 2) with hT
      have e1 := Real.add_one_le_exp (E - T)
      have e2 : Real.exp (-T) = Real.exp (-E) * Real.exp (E - T) := by rw [← Real.exp_add]; congr 1; ring
      have e3 : K / (2 * ρ ^ 2) * (x ⬝ᵥ w - c) ^ 2 = K * T := by rw [hT]; ring
      have e4 : 4 * ρ * Real.exp (-T) = K * Real.exp (E - T) := by rw [e2, hK]; ring
      rw [e3, e4]
      have := mul_le_mul_of_nonneg_left e1 K0.le
      linarith
    have h3 := lintegral_mono (μ := volume) low
    rw [bel_const, lintegral_add_left mb, lintegral_const_mul _ mr, sq, ← ENNReal.ofReal_mul (by positivity)] at h3
    have e5 : K / (2 * ρ ^ 2) * ((x ⬝ᵥ M.mean h - c) ^ 2 + x ⬝ᵥ M.C h *ᵥ x) = K * E := by rw [← ha', hE]; ring
    rw [e5, mul_add, mul_one, ENNReal.ofReal_add K0.le (by positivity)] at h3
    exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h3
  refine h1.trans (le_trans (ENNReal.ofReal_le_ofReal ?_) h2)
  have e1 : E ≤ a ^ 2 / (2 * ρ ^ 2) + 1 / 2 := by
    rw [hE, add_div]
    have : x ⬝ᵥ M.C h *ᵥ x / (2 * ρ ^ 2) ≤ 1 / 2 := by rw [div_le_iff₀ (by positivity)]; linarith
    linarith
  have e2 : 1 / 2 ≤ Real.exp (-(1 / 2)) := by linarith [Real.add_one_le_exp (-(1 / 2 : ℝ))]
  have e3 : Real.exp (-(a ^ 2 / (2 * ρ ^ 2))) * Real.exp (-(1 / 2)) ≤ Real.exp (-E) := by rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith)
  have e4 := mul_le_mul_of_nonneg_left e2 (Real.exp_pos (-(a ^ 2 / (2 * ρ ^ 2)))).le
  nlinarith

/-- Before anything is told the bell's mean is its area times the most chance of a tie. -/
lemma bell_start (h : H) {x : k → ℝ} (hx : x ≠ 0) (c : ℝ) {ρ : ℝ} (hρ : 0 < ρ) : ∫⁻ w, M.bel h w * bell ρ (x ⬝ᵥ w - c) ≤ ENNReal.ofReal (4 * ρ ^ 2 / wid M h x) := by
  have v0 : 0 < x ⬝ᵥ M.C h *ᵥ x := by simpa using (M.pos h).dotProduct_mulVec_pos hx
  have s0 : 0 < wid M h x := Real.sqrt_pos.2 v0
  have vn : (x ⬝ᵥ M.C h *ᵥ x).toNNReal ≠ 0 := (Real.toNNReal_pos.2 v0).ne'
  have rn : (ρ ^ 2).toNNReal ≠ 0 := (Real.toNNReal_pos.2 (by positivity)).ne'
  have mb : Measurable fun t : ℝ => bell ρ (t - c) := (bell_meas ρ).comp (measurable_id.sub_const c)
  have p0 : 0 < √(2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  rw [by_number M h x (g := fun t => bell ρ (t - c)) mb, ProbabilityTheory.gaussianReal_of_var_ne_zero _ vn, lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) mb]
  have low : ∀ t, gaussianPDF (x ⬝ᵥ M.mean h) (x ⬝ᵥ M.C h *ᵥ x).toNNReal t * bell ρ (t - c) ≤ ENNReal.ofReal (4 * ρ ^ 2 / wid M h x) * gaussianPDF c (ρ ^ 2).toNNReal t := fun t => by
    rw [gaussianPDF, gaussianPDF, bell, ProbabilityTheory.gaussianPDFReal_def, ProbabilityTheory.gaussianPDFReal_def]
    simp only [Real.coe_toNNReal _ v0.le, Real.coe_toNNReal _ (sq_nonneg ρ)]
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have e1 : Real.exp (-(t - x ⬝ᵥ M.mean h) ^ 2 / (2 * (x ⬝ᵥ M.C h *ᵥ x))) ≤ 1 := Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (t - x ⬝ᵥ M.mean h)]) (by positivity))
    have e2 : √(2 * Real.pi * (x ⬝ᵥ M.C h *ᵥ x)) = √(2 * Real.pi) * wid M h x := Real.sqrt_mul (by positivity) _
    have e3 : √(2 * Real.pi * ρ ^ 2) = √(2 * Real.pi) * ρ := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hρ.le]
    rw [e2, e3, show -(t - c) ^ 2 / (2 * ρ ^ 2) = -((t - c) ^ 2 / (2 * ρ ^ 2)) from neg_div _ _]
    set X := Real.exp (-((t - c) ^ 2 / (2 * ρ ^ 2)))
    calc _ ≤ (√(2 * Real.pi) * wid M h x)⁻¹ * 1 * (4 * ρ * X) := by gcongr
      _ = _ := by field_simp
  refine (lintegral_mono low).trans ?_
  rw [lintegral_const_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _), ProbabilityTheory.lintegral_gaussianPDF_eq_one _ rn, mul_one]

/-- How wide a number is after `m` episodes that each tell `q` of it, from `s`. -/
noncomputable def left (s q : ℝ) (m : ℕ) : ℝ := √(1 / (1 / s ^ 2 + m * q))

lemma left_sq {s q : ℝ} (hs : 0 < s) (hq : 0 < q) (m : ℕ) : left s q m ^ 2 = 1 / (1 / s ^ 2 + m * q) := Real.sq_sqrt (by positivity)
lemma left_pos {s q : ℝ} (hs : 0 < s) (hq : 0 < q) (m : ℕ) : 0 < left s q m := Real.sqrt_pos.2 (by positivity)

/-- The bells of all pairs of ways. -/
noncomputable def bells [Fintype U] (B : Body k U O L) (M : Mind k H Y) (h₀ : H) (q : ℝ) (m : ℕ) (w : k → ℝ) : ℝ≥0∞ := by
  classical exact ∑ a, ∑ b, if B.keys b - B.keys a = 0 then 0 else bell (left (wid M h₀ (B.keys b - B.keys a)) q m) ((B.keys b - B.keys a) ⬝ᵥ w - (B.fare b - B.fare a))

/-- So well is every difference known after `m` episodes. -/
def Known (B : Body k U O L) (M : Mind k H Y) (h₀ : H) (q : ℝ) (m : ℕ) (h : H) : Prop :=
  ∀ a b, B.keys b - B.keys a ≠ 0 → 1 / wid M h₀ (B.keys b - B.keys a) ^ 2 + m * q ≤ 1 / wid M h (B.keys b - B.keys a) ^ 2

lemma wid_pos (h : H) {x : k → ℝ} (hx : x ≠ 0) : 0 < wid M h x := Real.sqrt_pos.2 (by simpa using (M.pos h).dotProduct_mulVec_pos hx)

lemma bells_meas [Fintype U] (h₀ : H) (q : ℝ) (m : ℕ) : Measurable (bells B M h₀ q m) := by
  classical
  unfold bells
  refine Finset.measurable_sum _ fun a _ => Finset.measurable_sum _ fun b _ => ?_
  split_ifs
  · exact measurable_const
  · exact (bell_meas _).comp ((meas_dot measurable_const measurable_id).sub_const _)

/-- What isn't known is under the bells' mean, whatever has been told beyond that. -/
lemma cert_bells [Fintype U] [Nonempty U] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) {h₀ : H} {q : ℝ} (hq : 0 < q) {m : ℕ} {h : H} (hk : Known B M h₀ q m h) :
    cert B M top h ≤ ∫⁻ w, M.bel h w * bells B M h₀ q m w := by
  classical
  have b := M.bel_meas h
  obtain ⟨a, ha⟩ := Finite.exists_max fun u => B.pay (M.mean h) u
  have mx : ∀ x : k → ℝ, Measurable fun w : k → ℝ => x ⬝ᵥ w := fun x => meas_dot measurable_const measurable_id
  set F : U → (k → ℝ) → ℝ≥0∞ := fun b w => if B.keys b - B.keys a = 0 then 0 else bell (left (wid M h₀ (B.keys b - B.keys a)) q m) ((B.keys b - B.keys a) ⬝ᵥ w - (B.fare b - B.fare a)) with hF
  have mF : ∀ b, Measurable (F b) := fun b => by
    simp only [hF]; split_ifs
    · exact measurable_const
    · exact (bell_meas _).comp ((mx _).sub_const _)
  have mG : ∀ u, Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal (B.pay w u - B.pay w a) := fun u => by
    simp only [pay_gap]; exact b.mul ((mx _).sub_const _).ennreal_ofReal
  have mH : ∀ u, Measurable fun w : k → ℝ => M.bel h w * F u w := fun u => b.mul (mF u)
  calc _ ≤ lacks B M top h a := iInf_le _ a
    _ ≤ ∫⁻ w, ∑ u, M.bel h w * ENNReal.ofReal (B.pay w u - B.pay w a) := by
        refine lintegral_mono fun w => ?_
        obtain ⟨u, hu⟩ := hhat w
        rw [← hu]
        exact single_le_sum (f := fun u => M.bel h w * ENNReal.ofReal (B.pay w u - B.pay w a)) (fun _ _ => zero_le) (mem_univ u)
    _ = ∑ u, ∫⁻ w, M.bel h w * ENNReal.ofReal (B.pay w u - B.pay w a) := lintegral_finsetSum _ fun u _ => mG u
    _ ≤ ∑ u, ∫⁻ w, M.bel h w * F u w := by
        refine sum_le_sum fun u _ => ?_
        have h1 := pay_gap (B := B) (M.mean h) a u
        have h2 : (B.keys u - B.keys a) ⬝ᵥ M.mean h - (B.fare u - B.fare a) ≤ 0 := by rw [← h1]; linarith [ha u]
        simp only [pay_gap, hF]
        split_ifs with c
        · rw [c, zero_dotProduct] at h2
          simp only [c, zero_dotProduct, ENNReal.ofReal_of_nonpos h2, mul_zero, le_refl]
        · have s0 := wid_pos (M := M) h₀ c
          refine bell_over hY h _ _ (left_pos s0 hq m) ?_ h2
          have w0 := wid_pos (M := M) h c
          refine Real.le_sqrt_of_sq_le ?_
          rw [le_one_div (by positivity) (by positivity)]
          exact hk a u c
    _ = ∫⁻ w, ∑ u, M.bel h w * F u w := (lintegral_finsetSum _ fun u _ => mH u).symm
    _ ≤ _ := by
        refine lintegral_mono fun w => ?_
        rw [← mul_sum]
        refine mul_le_mul_right ?_ _
        unfold bells
        exact single_le_sum (f := fun a => ∑ b, if B.keys b - B.keys a = 0 then 0 else bell (left (wid M h₀ (B.keys b - B.keys a)) q m) ((B.keys b - B.keys a) ⬝ᵥ w - (B.fare b - B.fare a))) (fun _ _ => zero_le) (mem_univ a)

/-- Whatever is done, what isn't known over a life is under the bells. -/
lemma dim_bells [Fintype U] [Nonempty U] (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) {h₀ : H} {τ : ℝ} (hτ : 0 < τ) (ht : Tells B τ) (n) : ∀ m h, Known B M h₀ ((Y ^ 2)⁻¹ * τ) m h →
    dim B M top act n m h ≤ ∑ j ∈ range n, ∫⁻ w, M.bel h w * bells B M h₀ ((Y ^ 2)⁻¹ * τ) (m + j) w := by
  have q0 : 0 < (Y ^ 2)⁻¹ * τ := by positivity
  induction n with
  | zero => intro m h _; simp [dim]
  | succ n ih =>
    intro m h hk
    have Fm : ∀ j, Measurable fun p : (k → ℝ) × H => bells B M h₀ ((Y ^ 2)⁻¹ * τ) j p.1 := fun j => (bells_meas h₀ _ j).comp measurable_fst
    have Gn : ∀ j u, next B M (mean M fun w _ => bells B M h₀ ((Y ^ 2)⁻¹ * τ) j w) h u = mean M (fun w _ => bells B M h₀ ((Y ^ 2)⁻¹ * τ) j w) h := fun j u => by
      rw [next_mean B M hY (Fm j)]
      simp only [after, tell_world hY]
      rw [← sum_mul, chances, one_mul]; rfl
    rw [dim, sum_range_succ', add_comm]
    refine add_le_add ?_ (cert_bells hY hhat q0 hk)
    calc _ ≤ next B M (fun h => ∑ j ∈ range n, mean M (fun w _ => bells B M h₀ ((Y ^ 2)⁻¹ * τ) (m + 1 + j) w) h) h (act m h) := by
          refine next_met fun o h' p g => ih (m + 1) h' fun a b hd => ?_
          have h1 := goes_known hY g hd (q := (Y ^ 2)⁻¹ * τ) fun y => by
            rw [told_form, mul_assoc]; exact mul_le_mul_of_nonneg_left (ht _ o p a b y) (by positivity)
          have h2 := hk a b hd
          push_cast; linarith
      _ = _ := by
          rw [next_sum B M _ (fun j => mean_meas M (Fm _)) hY]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Gn, show m + 1 + j = m + (j + 1) by ring]; rfl

/-- **Where every way tells of every difference one ask is right up to a factor**: it loses no more than a number times `log N`, in any such body, from any belief. The number: over the pairs of ways, one over how wide their difference is believed at the start (the chance that they tie), over `τ`, how much an episode tells of it. -/
theorem every_way_tells [Finite U] [Nonempty U] (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (hhat : ∀ v, ∃ u, B.pay v u = top v) (htop : Measurable top) {τ : ℝ} (hτ : 0 < τ) (ht : Tells B τ) (h : H) :
    ∃ C : ℝ, ∀ act : ℕ → H → U, Lives B M top (fun _ => 0) 0 act → ∀ N : ℕ, 0 < N → lost B M top act N 0 h ≤ ENNReal.ofReal (C * (1 + Real.log N)) := by
  classical
  have := Fintype.ofFinite U
  set q := (Y ^ 2)⁻¹ * τ with hq
  have q0 : 0 < q := by positivity
  set s : U → U → ℝ := fun a b => wid M h (B.keys b - B.keys a) with hs
  set K : U → U → ℝ := fun a b => if B.keys b - B.keys a = 0 then 0 else 4 / (s a b * min (1 / s a b ^ 2) q) with hK
  have K0 : ∀ a b, 0 ≤ K a b := fun a b => by
    simp only [hK]; split_ifs with c
    · exact le_rfl
    · have := wid_pos (M := M) h c
      have : 0 < s a b := this
      positivity
  have S0 : 0 ≤ ∑ a, ∑ b, K a b := sum_nonneg fun a _ => sum_nonneg fun b _ => K0 a b
  refine ⟨2 * ∑ a, ∑ b, K a b, fun act hl N hN => ?_⟩
  have h1 := twice hY htop (cert_meas_of htop) hl N 0 h
  rw [Nat.cast_zero, zero_mul, zero_add] at h1
  have h2 := dim_bells (act := act) (top := top) (M := M) hY hhat hτ ht N 0 h (h₀ := h) fun a b _ => by simp
  have b := M.bel_meas h
  have h3 : ∀ j, ∫⁻ w, M.bel h w * bells B M h q (0 + j) w ≤ ENNReal.ofReal (∑ a, ∑ b, K a b) * ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ := fun j => by
    have mm : ∀ a b, Measurable fun w : k → ℝ => M.bel h w * (if B.keys b - B.keys a = 0 then 0 else bell (left (wid M h (B.keys b - B.keys a)) q (0 + j)) ((B.keys b - B.keys a) ⬝ᵥ w - (B.fare b - B.fare a))) := fun a b' => by
      split_ifs
      · exact b.mul measurable_const
      · exact b.mul ((bell_meas _).comp ((meas_dot measurable_const measurable_id).sub_const _))
    unfold bells
    simp only [mul_sum]
    rw [lintegral_finsetSum _ fun a _ => Finset.measurable_sum _ fun b _ => mm a b, ENNReal.ofReal_sum_of_nonneg fun a _ => sum_nonneg fun b _ => K0 a b, sum_mul]
    refine sum_le_sum fun a _ => ?_
    rw [lintegral_finsetSum _ fun b _ => mm a b, ENNReal.ofReal_sum_of_nonneg fun b _ => K0 a b, sum_mul]
    refine sum_le_sum fun b _ => ?_
    have ei : ((0 + j + 1 : ℕ) : ℝ≥0∞)⁻¹ = ENNReal.ofReal (1 / ((0 + j + 1 : ℕ) : ℝ)) := by
      rw [one_div, ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_natCast]
    rw [ei, ← ENNReal.ofReal_mul (K0 a b)]
    simp only [hK]
    split_ifs with c
    · simp
    · have s0 : 0 < s a b := wid_pos (M := M) h c
      refine (bell_start h c _ (left_pos s0 q0 _)).trans (ENNReal.ofReal_le_ofReal ?_)
      change 4 * left (s a b) q (0 + j) ^ 2 / s a b ≤ _
      rw [left_sq s0 q0]
      set μ := min (1 / s a b ^ 2) q with hμ
      have μ0 : 0 < μ := by positivity
      have h4 : μ * ((0 + j + 1 : ℕ) : ℝ) ≤ 1 / s a b ^ 2 + ((0 + j : ℕ) : ℝ) * q := by
        push_cast
        have := mul_le_mul_of_nonneg_left (min_le_right (1 / s a b ^ 2) q) (Nat.cast_nonneg j : (0 : ℝ) ≤ j)
        have := min_le_left (1 / s a b ^ 2) q
        linarith
      calc _ ≤ 4 * (1 / (μ * ((0 + j + 1 : ℕ) : ℝ))) / s a b := by gcongr
        _ = _ := by field_simp
  refine h1.trans ((mul_le_mul_right (h2.trans (sum_le_sum fun j _ => h3 j)) 2).trans ?_)
  rw [← mul_sum]
  refine (mul_le_mul_right (mul_le_mul_right (ones_up hN) _) 2).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_mul S0, ← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num), mul_assoc]
end Free

section Orders
variable {H : Type*} [MeasurableSpace H] {Y : ℝ}

/-- Any power under one, and any power of the log, fall behind `N`. -/
lemma behind {a : ℝ} (ha : a < 1) (A : ℝ) : ∃ N₀ : ℕ, 2 ≤ N₀ ∧ ∀ N : ℕ, N₀ ≤ N → A * ((1 + Real.log N) ^ 3 * (N : ℝ) ^ a) < N := by
  set ε := (1 - a) / 4 with hε
  have ε0 : 0 < ε := by rw [hε]; linarith
  set B := (|A| + 1) * (1 + 1 / ε) ^ 3 with hB
  have B0 : 0 < B := by positivity
  obtain ⟨N₁, h1⟩ := Filter.eventually_atTop.1 (((tendsto_rpow_atTop ε0).comp tendsto_natCast_atTop_atTop).eventually_gt_atTop B)
  refine ⟨max 2 N₁, le_max_left _ _, fun N hN => ?_⟩
  have h2 : B < (N : ℝ) ^ ε := h1 N ((le_max_right _ _).trans hN)
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast (by omega : 1 ≤ N)
  have N0 : (0 : ℝ) < N := by linarith
  have l0 := Real.log_nonneg N1
  have e1 : 1 + Real.log N ≤ (1 + 1 / ε) * (N : ℝ) ^ ε := by
    have h3 := Real.log_le_rpow_div N0.le ε0
    have h4 := Real.one_le_rpow N1 ε0.le
    have : (1 + 1 / ε) * (N : ℝ) ^ ε = (N : ℝ) ^ ε + (N : ℝ) ^ ε / ε := by ring
    linarith
  have e2 : (N : ℝ) = (N : ℝ) ^ ε * (((N : ℝ) ^ ε) ^ 3 * (N : ℝ) ^ a) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul N0.le, ← Real.rpow_add N0, ← Real.rpow_add N0]
    conv_lhs => rw [← Real.rpow_one (N : ℝ)]
    congr 1; rw [hε]; push_cast; ring
  have p1 : 0 < ((N : ℝ) ^ ε) ^ 3 * (N : ℝ) ^ a := by positivity
  calc _ ≤ (|A| + 1) * (((1 + 1 / ε) * (N : ℝ) ^ ε) ^ 3 * (N : ℝ) ^ a) := by
        have : A ≤ |A| + 1 := by linarith [le_abs_self A]
        gcongr
    _ = B * (((N : ℝ) ^ ε) ^ 3 * (N : ℝ) ^ a) := by rw [hB]; ring
    _ < (N : ℝ) ^ ε * (((N : ℝ) ^ ε) ^ 3 * (N : ℝ) ^ a) := mul_lt_mul_of_pos_right h2 p1
    _ = N := e2.symm

/-- What a life of `N` episodes loses in the mean, from the record `h`. -/
noncomputable def life (M : Mind Unit H Y) (act : ℕ → H → Bool) (N : ℕ) (h : H) : ℝ≥0∞ := ∫⁻ w, M.bel h w * dare.lose M better (run act N) N w h

lemma life_is {M : Mind Unit H Y} {act : ℕ → H → Bool} (hY : 0 < Y) (ha : ∀ m, Measurable (act m)) (N : ℕ) (h : H) : life M act N h = lost dare M better act N 0 h := by
  rw [life, lost_is hY better_meas ha N N le_rfl, Nat.sub_self]

/-- **The order of one ask, in one plain body**: to stay for nothing, or go for `v`, which is told as it goes. From any belief it loses `N / log N` of `N` episodes, up to two numbers. -/
theorem one_ask_order (hY : 0 < Y) (M : Mind Unit H Y) (h : H) : ∃ c > 0, ∃ C : ℝ, ∃ N₀ : ℕ, ∀ act : ℕ → H → Bool, (∀ m, Measurable (act m)) → Lives dare M better (fun _ => 0) 0 act → ∀ N : ℕ, N₀ ≤ N →
    ENNReal.ofReal (c * (N / Real.log N)) ≤ life M act N h ∧ life M act N h ≤ ENNReal.ofReal (C * (N / Real.log N)) := by
  obtain ⟨c, c0, K, K0, h1⟩ := short_sight (M := M) hY h
  obtain ⟨C, h2⟩ := no_worse (M := M) hY h
  obtain ⟨N₀, n2, h3⟩ := behind (a := 0) one_pos K
  refine ⟨c, c0, |C|, N₀, fun act ha hl N hN => ?_⟩
  have N2 : 2 ≤ N := n2.trans hN
  have N1 : (1 : ℝ) < N := by exact_mod_cast (by omega : 1 < N)
  have l0 := Real.log_pos N1
  rw [life_is hY ha]
  constructor
  · have h4 := h1 0 N (fun _ => 0) act N2 (by
      have h5 := h3 N hN
      rw [Real.rpow_zero, mul_one] at h5
      have h6 : Real.log N ≤ (1 + Real.log N) ^ 3 := by nlinarith [sq_nonneg (Real.log N), pow_pos l0 3, pow_pos l0 2]
      have := mul_le_mul_of_nonneg_left h6 K0.le
      push_cast; linarith) (fun _ _ => le_rfl) hl
    simpa using h4
  · refine (h2 act hl N (by omega)).trans (ENNReal.ofReal_le_ofReal ?_)
    calc _ ≤ |C| * (N / (1 + Real.log N)) := mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity)
      _ ≤ _ := by gcongr; linarith

/-- **No fixed foresight is near the best in the long run**, in that one body, from any belief: there is one agent, not told how long it lives, such that any that plans no more than `D` episodes ahead loses more than `K N^a` times as much, for every number `K` and power `a < 1`, once `N` is large. -/
theorem never_near (hY : 0 < Y) (M : Mind Unit H Y) (h : H) : ∃ σ : ℕ → H → Bool, (∀ m, Measurable (σ m)) ∧ ∀ (D : ℕ) (K a : ℝ), a < 1 → ∃ N₀ : ℕ, ∀ N : ℕ, N₀ ≤ N → ∀ (δ : ℕ → ℕ) (act : ℕ → H → Bool),
    (∀ m, δ m ≤ D) → (∀ m, Measurable (act m)) → Lives dare M better δ 0 act → ENNReal.ofReal (K * (N : ℝ) ^ a) * life M σ N h < life M act N h := by
  obtain ⟨σ, hσ, h0⟩ := any_body dare M hY dare_best better_meas
  obtain ⟨C, hC⟩ := h0 h
  obtain ⟨c, c0, K₀, K0, h1⟩ := short_sight (M := M) hY h
  refine ⟨σ, hσ, fun D K a ha => ?_⟩
  obtain ⟨N₁, n1, h2⟩ := behind (a := 0) one_pos (K₀ * (D + 1))
  obtain ⟨N₂, n2, h3⟩ := behind ha (|K| * C * (D + 1) / c)
  refine ⟨max N₁ N₂, fun N hN δ act hδ hm hl => ?_⟩
  have N2 : 2 ≤ N := n1.trans ((le_max_left _ _).trans hN)
  have N1 : (1 : ℝ) < N := by exact_mod_cast (by omega : 1 < N)
  have N0 : (0 : ℝ) < N := by linarith
  have l0 := Real.log_pos N1
  have D0 : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  have lo := h1 D N δ act N2 (by
    have h5 := h2 N ((le_max_left _ _).trans hN)
    rw [Real.rpow_zero, mul_one] at h5
    have h6 : Real.log N ≤ (1 + Real.log N) ^ 3 := by nlinarith [sq_nonneg (Real.log N), pow_pos l0 3, pow_pos l0 2]
    have := mul_le_mul_of_nonneg_left h6 (show 0 ≤ K₀ * (D + 1) by positivity)
    push_cast; linarith) (fun m _ => hδ m) hl
  rw [life_is hY hm]
  refine lt_of_lt_of_le ?_ lo
  calc _ ≤ ENNReal.ofReal (|K| * (N : ℝ) ^ a) * (C * ENNReal.ofReal ((1 + Real.log N) ^ 2)) := mul_le_mul' (ENNReal.ofReal_le_ofReal (by gcongr; exact le_abs_self K)) (hC N (by omega))
    _ = ENNReal.ofReal (|K| * (N : ℝ) ^ a * (C * (1 + Real.log N) ^ 2)) := by
      rw [← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_mul (NNReal.coe_nonneg C), ← ENNReal.ofReal_mul (by positivity)]
    _ < _ := by
      rw [ENNReal.ofReal_lt_ofReal_iff (by positivity)]
      have h4 := h3 N ((le_max_right _ _).trans hN)
      rw [← mul_div_assoc, lt_div_iff₀ (by positivity)]
      rw [div_mul_eq_mul_div, div_lt_iff₀ c0] at h4
      have h7 : (1 + Real.log N) ^ 2 * Real.log N ≤ (1 + Real.log N) ^ 3 := by nlinarith [sq_nonneg (1 + Real.log N)]
      calc _ = |K| * C * (D + 1) * (((1 + Real.log N) ^ 2 * Real.log N) * (N : ℝ) ^ a) := by push_cast; ring
        _ ≤ |K| * C * (D + 1) * ((1 + Real.log N) ^ 3 * (N : ℝ) ^ a) := by gcongr
        _ < N * c := h4
        _ = _ := mul_comm _ _

/-- They are not empty words: with a record that keeps the belief itself there is such a mind, and in it an agent of one ask. -/
theorem there_are (hY : 0 < Y) : ∃ act : ℕ → _ → Bool, (∀ m, Measurable (act m)) ∧ Lives dare (plain hY) better (fun _ => 0) 0 act :=
  there_is (B := dare) (M := plain hY) better_meas fun _ => 0
end Orders

section AnyAgent
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {σ : ℕ → H → Bool}

lemma line_int (m : ℝ) {V : ℝ≥0} (hV : V ≠ 0) (α β : ℝ) : Integrable (fun t => gaussianPDFReal m V t * (α + β * t)) ∧ ∫ t, gaussianPDFReal m V t * (α + β * t) = α + β * m := by
  have i0 : Integrable (fun t : ℝ => t) (gaussianReal m V) := (ProbabilityTheory.memLp_id_gaussianReal (μ := m) (v := V) 1).integrable (by simp)
  have i1 : Integrable (fun t : ℝ => α + β * t) (gaussianReal m V) := (integrable_const _).add (i0.const_mul _)
  constructor
  · rw [ProbabilityTheory.gaussianReal_of_var_ne_zero _ hV, integrable_withDensity_iff_integrable_smul' (ProbabilityTheory.measurable_gaussianPDF _ _) (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at i1
    refine i1.congr (Filter.Eventually.of_forall fun t => ?_)
    simp [gaussianPDF, ENNReal.toReal_ofReal (ProbabilityTheory.gaussianPDFReal_nonneg m V t)]
  · have := ProbabilityTheory.integral_gaussianReal_eq_integral_smul (μ := m) hV (f := fun t => α + β * t)
    simp only [smul_eq_mul] at this
    rw [← this, integral_add (integrable_const _) (i0.const_mul _), integral_const_mul, ProbabilityTheory.integral_id_gaussianReal]; simp

lemma pos_int {α : Type*} [MeasurableSpace α] {μ : Measure α} (f : α → ℝ) : ENNReal.ofReal (∫ t, f t ∂μ) ≤ ∫⁻ t, ENNReal.ofReal (f t) ∂μ := by
  by_cases hf : Integrable f μ
  · have h1 : ∫ t, f t ∂μ ≤ ∫ t, max (f t) 0 ∂μ := integral_mono hf hf.pos_part fun t => le_max_left _ _
    refine (ENNReal.ofReal_le_ofReal h1).trans ?_
    rw [ofReal_integral_eq_lintegral_ofReal hf.pos_part (Filter.Eventually.of_forall fun t => le_max_right _ _)]
    exact lintegral_mono fun t => by rw [ENNReal.ofReal_max, ENNReal.ofReal_zero, max_eq_left zero_le]
  · rw [integral_undef hf, ENNReal.ofReal_zero]; exact zero_le

/-- What must be lost yet in two worlds, `v` and `-v`, of weights `x` and `y`, after `s` stays and `g` goes. -/
noncomputable def due (v D N s g x y : ℝ) : ℝ := v / D * ((1 + Real.log (N * D)) * y + y * (Real.log x - Real.log y) - x) - v * (s * x + g * y)

lemma due_end {v D N s g x y : ℝ} (hv : 0 < v) (hD : 0 < D) (hN : 0 < N) (hx : 0 < x) (hy : 0 < y) (s0 : 0 ≤ s) (g0 : 0 ≤ g) (e : s + g = N) : due v D N s g x y ≤ 0 := by
  have A0 : 0 < N * D := by positivity
  have k1 : (1 + Real.log (N * D)) * y + y * (Real.log x - Real.log y) - x ≤ N * D * x := by
    have h1 := Real.log_le_sub_one_of_pos (show 0 < N * D * (x / y) by positivity)
    rw [Real.log_mul A0.ne' (by positivity), Real.log_div hx.ne' hy.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hy.le
    have h3 : y * (N * D * (x / y) - 1) = N * D * x - y := by field_simp
    rw [h3] at h2; nlinarith
  have k2 : (1 + Real.log (N * D)) * y + y * (Real.log x - Real.log y) - x ≤ N * D * y := by
    have h1 := Real.log_le_sub_one_of_pos A0
    have h2 := Real.log_le_sub_one_of_pos (show 0 < x / y by positivity)
    rw [Real.log_div hx.ne' hy.ne'] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hy.le
    have h4 : y * (x / y - 1) = x - y := by field_simp
    rw [h4] at h3
    have h5 := mul_le_mul_of_nonneg_left h1 hy.le
    nlinarith
  set T := (1 + Real.log (N * D)) * y + y * (Real.log x - Real.log y) - x with hT
  have k3 : T ≤ D * (s * x + g * y) := by
    rw [← e] at k1 k2
    have hs : 0 < s + g := by rw [e]; exact hN
    have h1 := mul_le_mul_of_nonneg_left k1 s0
    have h2 := mul_le_mul_of_nonneg_left k2 g0
    refine le_of_mul_le_mul_left ?_ hs
    calc _ = s * T + g * T := by ring
      _ ≤ _ := add_le_add h1 h2
      _ = _ := by ring
  rw [due]
  have : v / D * T ≤ v / D * (D * (s * x + g * y)) := mul_le_mul_of_nonneg_left k3 (by positivity)
  have e2 : v / D * (D * (s * x + g * y)) = v * (s * x + g * y) := by field_simp
  linarith

/-- **Whatever is done, one of two worlds costs**: weighed by how likely the record is in each. -/
lemma two_worlds (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) {v : ℝ} (hv : 0 < v) {N : ℝ} (hN : 0 < N) (n : ℕ) : ∀ (h : H) (s g x y : ℝ), 0 < x → 0 < y → 0 ≤ s → 0 ≤ g → s + g + n = N →
    ENNReal.ofReal (due v (2 * v ^ 2 / Y ^ 2) N s g x y) ≤ 2 * (ENNReal.ofReal x * dare.lose M better σ n (fun _ => v) h + ENNReal.ofReal y * dare.lose M better σ n (fun _ => -v) h) := by
  have v0 : 0 < Y ^ 2 := by positivity
  have vn : (Y ^ 2).toNNReal ≠ 0 := (Real.toNNReal_pos.2 v0).ne'
  set D := 2 * v ^ 2 / Y ^ 2 with hD
  have D0 : 0 < D := by positivity
  induction n with
  | zero =>
    intro h s g x y hx hy s0 g0 e
    rw [ENNReal.ofReal_of_nonpos (due_end hv D0 hN hx hy s0 g0 (by simpa using e))]; exact zero_le
  | succ n ih =>
    intro h s g x y hx hy s0 g0 e
    push_cast at e
    set z := dare.key 0 (σ n h) () with hz
    have ml : ∀ w : Unit → ℝ, Measurable fun t => dare.lose M better σ n w (M.nx h z t) := fun w =>
      (dare.lose_meas M better_meas hσ n).comp (measurable_const.prodMk (M.mnx.comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))))
    have el : ∀ w : Unit → ℝ, dare.lose M better σ (n + 1) w h = ENNReal.ofReal (better w - dare.pay w (σ n h)) + ∫⁻ t, ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ w) (Y ^ 2).toNNReal t) * dare.lose M better σ n w (M.nx h z t) := fun w => by
      rw [Body.lose]
      simp only [Body.tell, nrm, normal_eq _ v0]
      simp [dare, hz]
    have mp : ∀ c : ℝ, Measurable fun t => ENNReal.ofReal (gaussianPDFReal c (Y ^ 2).toNNReal t) := fun c => (ProbabilityTheory.measurable_gaussianPDFReal _ _).ennreal_ofReal
    have m1 : ∀ w : Unit → ℝ, Measurable fun t => ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ w) (Y ^ 2).toNNReal t) * dare.lose M better σ n w (M.nx h z t) := fun w => (mp _).mul (ml w)
    have pp : ∀ c t, 0 < gaussianPDFReal c (Y ^ 2).toNNReal t := fun c t => ProbabilityTheory.gaussianPDFReal_pos _ _ _ vn
    -- what is to come, as one mean
    have come : ∀ (F : ℝ → ℝ) (r : ℝ), ∫ t, F t = r →
        (∀ t, ENNReal.ofReal (F t) ≤ 2 * (ENNReal.ofReal (x * gaussianPDFReal (z ⬝ᵥ fun _ => v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => v) (M.nx h z t) + ENNReal.ofReal (y * gaussianPDFReal (z ⬝ᵥ fun _ => -v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => -v) (M.nx h z t))) →
        ENNReal.ofReal r ≤ 2 * (ENNReal.ofReal x * (∫⁻ t, ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ fun _ => v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => v) (M.nx h z t)) + ENNReal.ofReal y * ∫⁻ t, ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ fun _ => -v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => -v) (M.nx h z t)) := fun F r hr hF => by
      rw [← hr]
      refine (pos_int F).trans ((lintegral_mono hF).trans (le_of_eq ?_))
      simp only [ENNReal.ofReal_mul hx.le, ENNReal.ofReal_mul hy.le, mul_assoc]
      have m2 : Measurable fun t => ENNReal.ofReal x * (ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ fun _ => v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => v) (M.nx h z t)) := (m1 _).const_mul _
      have m3 : Measurable fun t => ENNReal.ofReal y * (ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ fun _ => -v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => -v) (M.nx h z t)) := (m1 _).const_mul _
      have m4 : Measurable fun t => ENNReal.ofReal x * (ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ fun _ => v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => v) (M.nx h z t)) + ENNReal.ofReal y * (ENNReal.ofReal (gaussianPDFReal (z ⬝ᵥ fun _ => -v) (Y ^ 2).toNNReal t) * dare.lose M better σ n (fun _ => -v) (M.nx h z t)) := m2.add m3
      rw [lintegral_const_mul _ m4, lintegral_add_left m2, lintegral_const_mul _ (m1 _), lintegral_const_mul _ (m1 _)]
    rw [el, el]
    cases hu : σ n h
    · -- it stays: the good world pays for it, and nothing is told
      have z0 : ∀ w : Unit → ℝ, z ⬝ᵥ w = 0 := fun w => by simp [hz, hu, dare, dotProduct]
      have p1 : better (fun _ => v) - dare.pay (fun _ => v) false = v := by simp [better, dare_pay, hv.le]
      have p2 : better (fun _ => -v) - dare.pay (fun _ => -v) false = 0 := by simp [better, dare_pay, hv.le]
      have k := come (fun t => gaussianPDFReal 0 (Y ^ 2).toNNReal t * (due v D N (s + 1) g x y + 0 * t)) (due v D N (s + 1) g x y) (by rw [(line_int 0 vn _ _).2]; ring) fun t => by
        have p := pp 0 t
        have := ih (M.nx h z t) (s + 1) g x y hx hy (by linarith) g0 (by linarith)
        rw [zero_mul, add_zero, z0, z0, ENNReal.ofReal_mul p.le, ENNReal.ofReal_mul hx.le, ENNReal.ofReal_mul hy.le]
        refine (mul_le_mul_right this _).trans (le_of_eq ?_)
        ring
      rw [p1, p2, ENNReal.ofReal_zero, zero_add]
      have e1 : due v D N s g x y = due v D N (s + 1) g x y + x * v := by unfold due; ring
      rw [e1]
      calc _ ≤ ENNReal.ofReal (due v D N (s + 1) g x y) + ENNReal.ofReal x * ENNReal.ofReal v := by rw [← ENNReal.ofReal_mul hx.le]; exact ENNReal.ofReal_add_le
        _ ≤ _ := add_le_add k (le_mul_of_one_le_left zero_le one_le_two)
        _ = _ := by ring
    · -- it goes: the bad world pays, and the two are told apart by `D`
      have z1 : ∀ w : Unit → ℝ, z ⬝ᵥ w = w () := fun w => by simp [hz, hu, dare, dotProduct]
      have p1 : better (fun _ => v) - dare.pay (fun _ => v) true = 0 := by simp [better, dare_pay, hv.le]
      have p2 : better (fun _ => -v) - dare.pay (fun _ => -v) true = v := by simp [better, dare_pay, hv.le]
      set P := fun t => gaussianPDFReal v (Y ^ 2).toNNReal t
      set Q := fun t => gaussianPDFReal (-v) (Y ^ 2).toNNReal t
      have lr : ∀ t, Real.log (x * P t) - Real.log (y * Q t) = Real.log x - Real.log y + 2 * v / Y ^ 2 * t := fun t => by
        have a1 := pp v t
        have a2 := pp (-v) t
        rw [Real.log_mul hx.ne' a1.ne', Real.log_mul hy.ne' a2.ne']
        simp only [ProbabilityTheory.gaussianPDFReal_def, Real.coe_toNNReal _ v0.le]
        have c0 : (√(2 * Real.pi * Y ^ 2))⁻¹ ≠ 0 := by positivity
        rw [Real.log_mul c0 (Real.exp_pos _).ne', Real.log_mul c0 (Real.exp_pos _).ne', Real.log_exp, Real.log_exp]
        field_simp; ring
      have ed : ∀ t, due v D N s (g + 1) (x * P t) (y * Q t) = Q t * ((v / D * ((1 + Real.log (N * D)) * y + y * (Real.log x - Real.log y)) - v * ((g + 1) * y)) + (v / D * (y * (2 * v / Y ^ 2))) * t) - P t * ((v / D * x + v * (s * x)) + 0 * t) := fun t => by
        rw [due, lr]; ring
      obtain ⟨i1, j1⟩ := line_int (-v) vn (v / D * ((1 + Real.log (N * D)) * y + y * (Real.log x - Real.log y)) - v * ((g + 1) * y)) (v / D * (y * (2 * v / Y ^ 2)))
      obtain ⟨i2, j2⟩ := line_int v vn (v / D * x + v * (s * x)) 0
      have k := come (fun t => due v D N s (g + 1) (x * P t) (y * Q t)) (due v D N s g x y - 2 * (y * v)) (by
        simp only [ed]
        rw [integral_sub i1 i2, j1, j2, due]
        have : v / D * (y * (2 * v / Y ^ 2)) * -v = -(v * y) := by rw [hD]; field_simp
        rw [this]; ring) fun t => by
          rw [z1, z1]
          exact ih (M.nx h z t) s (g + 1) (x * P t) (y * Q t) (mul_pos hx (pp _ _)) (mul_pos hy (pp _ _)) s0 (by linarith) (by linarith)
      rw [p1, p2, ENNReal.ofReal_zero, zero_add]
      calc ENNReal.ofReal (due v D N s g x y) = ENNReal.ofReal ((due v D N s g x y - 2 * (y * v)) + 2 * (y * v)) := by rw [sub_add_cancel]
        _ ≤ ENNReal.ofReal (due v D N s g x y - 2 * (y * v)) + 2 * (ENNReal.ofReal y * ENNReal.ofReal v) := by
          rw [← ENNReal.ofReal_mul hy.le, ← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num)]; exact ENNReal.ofReal_add_le
        _ ≤ _ := add_le_add k le_rfl
        _ = _ := by ring

/-- The log over a gain, summed over gains. -/
lemma log_over {r R : ℝ} (hr : 0 < r) (h : r ≤ R) : ∫⁻ v in Set.Ioc r R, ENNReal.ofReal (Real.log (v / r) / v) = ENNReal.ofReal (Real.log (R / r) ^ 2 / 2) := by
  have cont : ContinuousOn (fun v => Real.log (v / r) / v) (Set.uIcc r R) := by
    rw [Set.uIcc_of_le h]
    intro v hv
    have : 0 < v := hr.trans_le hv.1
    exact ((((continuousAt_id.div_const r).log (by simp; exact ⟨this.ne', hr.ne'⟩)).div continuousAt_id this.ne')).continuousWithinAt
  have ii := cont.intervalIntegrable (μ := volume)
  rw [← ofReal_integral_eq_lintegral_ofReal ((intervalIntegrable_iff_integrableOn_Ioc_of_le h).1 ii)]
  · rw [← intervalIntegral.integral_of_le h, intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun v => Real.log (v / r) ^ 2 / 2) (fun v hv => ?_) ii]
    · rw [div_self hr.ne', Real.log_one]; congr 1; ring
    · rw [Set.uIcc_of_le h] at hv
      have v0 : 0 < v := hr.trans_le hv.1
      have d := (((hasDerivAt_id v).div_const r).log (by simp; exact ⟨v0.ne', hr.ne'⟩)).pow 2 |>.div_const 2
      refine d.congr_deriv ?_
      simp; field_simp
  · refine (ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun v hv => ?_)
    have v0 : 0 < v := hr.trans hv.1
    exact div_nonneg (Real.log_nonneg (by rw [one_le_div hr]; exact hv.1.le)) v0.le

/-- **No agent does better than `log² N`**, in the plain body, from any belief, though it be told how long it lives. The number: how dense the belief is on small gains, times the noise, over sixteen. -/
theorem no_agent (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) (h : H) {N : ℕ} (hN : 0 < N) : ENNReal.ofReal (dense M h * Y ^ 2 / 16 * Real.log N ^ 2) ≤ ∫⁻ w, M.bel h w * dare.lose M better σ N w h := by
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have N0 : (0 : ℝ) < N := by linarith
  have V0 : 0 < 1 / held M h := by have := held_pos (M := M) h; positivity
  have vn : (1 / held M h).toNNReal ≠ 0 := (Real.toNNReal_pos.2 V0).ne'
  set F : ℝ → ℝ≥0∞ := fun t => dare.lose M better σ N (fun _ => t) h with hF
  have mF : Measurable F := (dare.lose_meas M better_meas hσ N).comp ((measurable_pi_iff.2 fun _ => measurable_id).prodMk measurable_const)
  have e1 : ∫⁻ w, M.bel h w * dare.lose M better σ N w h = ∫⁻ w, M.bel h w * F (w ()) := rfl
  rw [e1, by_one h mF, ProbabilityTheory.gaussianReal_of_var_ne_zero _ vn, lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) mF]
  set r := Y / √N with hr
  have s0 : 0 < √(N : ℝ) := Real.sqrt_pos.2 N0
  have r0 : 0 < r := by positivity
  have rY : r ≤ Y := div_le_self hY.le (Real.one_le_sqrt.2 N1)
  have b0 := dense_pos (M := M) h
  set I := (Set.Ioc r Y).indicator F with hI
  set J := (Set.Ioc r Y).indicator fun t => F (-t) with hJ
  have mI : Measurable I := mF.indicator measurableSet_Ioc
  have mJ : Measurable J := (mF.comp measurable_neg).indicator measurableSet_Ioc
  have dens : ∀ t, |t| ≤ Y → ENNReal.ofReal (dense M h) ≤ gaussianPDF (M.mean h ()) (1 / held M h).toNNReal t := fun t ht => by
    obtain ⟨t1, t2⟩ := abs_le.1 ht
    refine ENNReal.ofReal_le_ofReal ?_
    rw [ProbabilityTheory.gaussianPDFReal_def]
    simp only [Real.coe_toNNReal _ V0.le]
    rw [dense, neg_div]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg (div_le_div_of_nonneg_right ?_ (by positivity)))) (by positivity)
    have := le_abs_self (M.mean h ())
    have := neg_abs_le (M.mean h ())
    exact sq_le_sq' (by linarith) (by linarith)
  have low : ∀ t, ENNReal.ofReal (dense M h) * (I t + J (-t)) ≤ (gaussianPDF (M.mean h ()) (1 / held M h).toNNReal * F) t := fun t => by
    rw [Pi.mul_apply]
    by_cases h1 : t ∈ Set.Ioc r Y
    · have h2 : -t ∉ Set.Ioc r Y := fun h2 => by linarith [h1.1, h2.1]
      rw [hI, hJ, Set.indicator_of_mem h1, Set.indicator_of_notMem h2, add_zero]
      exact mul_le_mul_left (dens t (abs_le.2 ⟨by linarith [h1.1], h1.2⟩)) _
    · by_cases h2 : -t ∈ Set.Ioc r Y
      · rw [hI, hJ, Set.indicator_of_notMem h1, Set.indicator_of_mem h2, zero_add, neg_neg]
        exact mul_le_mul_left (dens t (abs_le.2 ⟨by linarith [h2.2], by linarith [h2.1]⟩)) _
      · rw [hI, hJ, Set.indicator_of_notMem h1, Set.indicator_of_notMem h2, add_zero, mul_zero]; exact zero_le
  have pair : ∀ v ∈ Set.Ioc r Y, ENNReal.ofReal (Y ^ 2 / 2) * ENNReal.ofReal (Real.log (v / r) / v) ≤ F v + F (-v) := fun v hv => by
    have v0 : 0 < v := r0.trans hv.1
    have k := two_worlds (M := M) (σ := σ) hY hσ v0 N0 N h 0 0 1 1 one_pos one_pos le_rfl le_rfl (by simp)
    rw [ENNReal.ofReal_one, one_mul, one_mul] at k
    have e2 : 2 * (Y ^ 2 / 2 * (Real.log (v / r) / v)) ≤ due v (2 * v ^ 2 / Y ^ 2) N 0 0 1 1 := by
      have e3 : (N : ℝ) * (2 * v ^ 2 / Y ^ 2) = 2 * (v / r) ^ 2 := by
        rw [hr]; field_simp; rw [Real.sq_sqrt N0.le]
      have e4 : due v (2 * v ^ 2 / Y ^ 2) N 0 0 1 1 = Y ^ 2 / (2 * v) * (Real.log 2 + 2 * Real.log (v / r)) := by
        rw [due, e3, Real.log_mul (by norm_num) (by positivity), Real.log_pow]; push_cast; field_simp; ring
      rw [e4]
      have : 0 ≤ Y ^ 2 / (2 * v) * Real.log 2 := mul_nonneg (by positivity) (Real.log_nonneg (by norm_num))
      have e5 : 2 * (Y ^ 2 / 2 * (Real.log (v / r) / v)) = Y ^ 2 / (2 * v) * (2 * Real.log (v / r)) := by field_simp
      rw [e5, mul_add]; linarith
    have k2 := (ENNReal.ofReal_le_ofReal e2).trans k
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat, ENNReal.ofReal_mul (by positivity)] at k2
    exact (ENNReal.mul_le_mul_iff_right two_ne_zero ENNReal.ofNat_ne_top).1 k2
  have mlog : Measurable fun v : ℝ => ENNReal.ofReal (Real.log (v / r) / v) := by fun_prop
  calc _ = ENNReal.ofReal (dense M h) * (ENNReal.ofReal (Y ^ 2 / 2) * ENNReal.ofReal (Real.log (Y / r) ^ 2 / 2)) := by
        have e6 : Real.log (Y / r) = Real.log N / 2 := by
          rw [hr, div_div_cancel₀ hY.ne', Real.log_sqrt N0.le]
        rw [e6, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul b0.le]; congr 1; ring
    _ = ENNReal.ofReal (dense M h) * ∫⁻ v in Set.Ioc r Y, ENNReal.ofReal (Y ^ 2 / 2) * ENNReal.ofReal (Real.log (v / r) / v) := by rw [lintegral_const_mul _ mlog, log_over r0 rY]
    _ ≤ ENNReal.ofReal (dense M h) * ∫⁻ v in Set.Ioc r Y, (F v + F (-v)) := mul_le_mul_right (setLIntegral_mono (mF.add (mF.comp measurable_neg)) pair) _
    _ = ENNReal.ofReal (dense M h) * ((∫⁻ t, I t) + ∫⁻ t, J (-t)) := by
        rw [lintegral_neg_eq_self J, lintegral_add_left mF, hI, hJ, lintegral_indicator measurableSet_Ioc, lintegral_indicator measurableSet_Ioc]
    _ = ∫⁻ t, ENNReal.ofReal (dense M h) * (I t + J (-t)) := by
        have ms : Measurable fun t => I t + J (-t) := mI.add (mJ.comp measurable_neg)
        rw [lintegral_const_mul _ ms, lintegral_add_left mI]
    _ ≤ _ := lintegral_mono low

/-- **So `log² N` is the best order there**: one agent, not told `N`, is within a number of it, and none is under it. -/
theorem best_order (hY : 0 < Y) (M : Mind Unit H Y) (h : H) : ∃ c > 0, ∃ C : ℝ≥0, (∃ act : ℕ → H → Bool, (∀ m, Measurable (act m)) ∧ ∀ N : ℕ, 0 < N → life M act N h ≤ C * ENNReal.ofReal ((1 + Real.log N) ^ 2)) ∧
    ∀ σ : ℕ → H → Bool, (∀ n, Measurable (σ n)) → ∀ N : ℕ, 0 < N → ENNReal.ofReal (c * Real.log N ^ 2) ≤ ∫⁻ w, M.bel h w * dare.lose M better σ N w h := by
  obtain ⟨act, ha, h1⟩ := any_body dare M hY dare_best better_meas
  obtain ⟨C, hC⟩ := h1 h
  exact ⟨dense M h * Y ^ 2 / 16, by have := dense_pos (M := M) h; positivity, C, ⟨act, ha, hC⟩, fun σ hσ N hN => no_agent hY hσ h hN⟩
end AnyAgent

section Sides
/-- Left or right: one pays `v`, the other `-v`, and either is told as it goes. -/
def sides : Body Unit Bool Unit 1 where
  p _ _ := 1
  key _ u _ _ := if u then 1 else -1
  fare _ := 0
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := measurable_of_countable _
  mfare := measurable_const

/-- There every way tells of the difference; -/
lemma sides_tell : Tells sides (1 / 4) := fun u o _ a b y => by
  cases u <;> cases a <;> cases b <;> simp [sides, Body.keys, dotProduct] <;> nlinarith [sq_nonneg (y ())]

/-- in the plain body to stay tells nothing. -/
lemma dare_mute {τ : ℝ} (hτ : 0 < τ) : ¬ Tells dare τ := fun h => by
  have := h false () (by simp [dare]) false true 1
  simp [dare, Body.keys, dotProduct] at this
  linarith
end Sides

end AnyBody
end OneLine
end Bamdp

#print axioms Bamdp.OneLine.AnyBody.hoping
#print axioms Bamdp.OneLine.AnyBody.any_body
#print axioms Bamdp.OneLine.AnyBody.far_enough
#print axioms Bamdp.OneLine.AnyBody.frozen
#print axioms Bamdp.OneLine.AnyBody.stuck
#print axioms Bamdp.OneLine.AnyBody.short_sight
#print axioms Bamdp.OneLine.AnyBody.no_worse
#print axioms Bamdp.OneLine.AnyBody.every_way_tells
#print axioms Bamdp.OneLine.AnyBody.one_ask_order
#print axioms Bamdp.OneLine.AnyBody.never_near
#print axioms Bamdp.OneLine.AnyBody.there_are
#print axioms Bamdp.OneLine.AnyBody.two_worlds
#print axioms Bamdp.OneLine.AnyBody.no_agent
#print axioms Bamdp.OneLine.AnyBody.best_order
#print axioms Bamdp.OneLine.AnyBody.sides_tell
#print axioms Bamdp.OneLine.AnyBody.dare_mute
