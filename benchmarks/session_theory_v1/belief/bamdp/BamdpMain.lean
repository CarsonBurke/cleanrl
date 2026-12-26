import BamdpWrongLaws
import BamdpLiftAll
import Mathlib.MeasureTheory.Integral.Layercake

/-!
# One theorem under the files on least price

`BamdpCommonLaw`, `BamdpGrain`, `BamdpShares`, `BamdpEvidence`, `BamdpWrongLaws`, `BamdpLift` and `BamdpLiftAll` are about one rule, each in a setting of its own. Here is one setting, one theorem (`main`), and what follows from it.

**Setting.** `Q` is any law of the whole world: unknowns in common, late starts, shares of good skills are all just `Q`. `P` is any other law, the truth. Best states are saved. In each episode every skill has a price by `Q` given all that was seen; the rule takes the least, and practises if the price is below what the skill has now.

## The core
1. `hope`: a price of `x` or more means that no plan pays below `x`. So by the belief, whatever plan one tries on the skill, what it would save against `x` over a life is at most `exp (T / N)` times what it loses.
2. `worth`: a price below `x` means that some plan pays. So what the rule practises passes a test of one practice by the belief (`Worth`).
3. `backed`: if the belief gives good outcomes at least one part in `c` of their true chance (`Backs`), then true savings are at most `c` times believed ones.

`main` is the sum over a life: an episode is practice, charged by 2, or it is not, and then it is above the best of the world by what 1 and 3 allow. For any number of episodes `n`,
loss ≤ over skills, what a plan loses that goes on wherever practice may still pay (never more than the building)
  + over good skills and episodes, `min a (exp (T / N) / N * c * what a plan loses on the skill by the belief)`
  + `a` for each episode in which nothing is asked of the belief, or in which that plan would have stopped.
The plans, `c` and the exceptions are picked by the reader of the theorem. The rule does not know them.

`misled` is the short form: over good skills `building * (1 + exp (T / N) C) + a N * P(the evidence ever misleads)`, over duds the telling. The factor `C` on the building is part of the price. A bound with the building alone is not what comes out.

## What follows
| here | is | `c` | exception |
|---|---|---|---|
| `from_grain` | `together`, and so `one_share` | chance of what was seen by `Q`, over `w` times that by `P` | none |
| `from_each_grain` | the bound of `grain`, for a belief that is a product | the same for one skill | none |
| `from_apart` | `told_apart`, the same statement | one over the believed weight of the good kind | the plan stops at odds `C` |
| `from_wrong` | `told_wrong`, the same statement | `1 + C / lo` | odds above `C` |
| `from_late` | `held`, and so `waits` | from `two_kinds` | none |
`c` may be large at times. In the first three its mean by the truth is what counts, and that is bounded because the mean of a likelihood ratio is 1 (`in_mean`).
`from_late` and `unsettled` need only the core and not `main`: they say which skill the rule does not settle on after given evidence, not what a life loses.
The section `Checks` proves the old statements from the new ones, but for `grain`: there each skill is priced by a belief of its own, and that the price by the product is the same number is not proved here.
The hypotheses can be met together: `from_apart` and `from_wrong` ask for what the old theorems ask for, and `coins` and `coins_late` meet that with coins in place of laws. Both go through `main`.

A lift that all episodes share: `main` holds for every `n` with one rule, so any weights on episodes that never rise come free (`lifted`, by `LiftAll.abel`). The rule must be fed losses without the lift.

## What does not follow
* Constant factors against the best agent (`kept_const`, `cliff`, `doubt_once`, and `lift_all` with its `4 (1 + e)`). `main` compares with the best of the world, who knows it. A factor against the best agent needs a lower bound on what that agent loses, and none is in here.
* Lower bounds and counterexamples (`no_better`, `no_shelter`, `must_pay`, `common_breaks`, `hope_breaks`). They are about other agents or other rules.
* `from_wrong` charges a good skill for its building times `C / lo`, where `from_apart` charges for telling. The sharper form needs that the believed good law gives the plan the true chance to run through. With a wrong law it need not.
* What late starts cost in a life. `from_each_grain` gives `L (1 + e / w)`, `w` the believed weight of the true course, start and share included. Nothing better is shown.

## The least a learner must have
1. For each skill a belief about its whole course, what each practice will lose and what it will reach, and not only about its present state; brought up to date with all that was seen, on any skill.
2. Some belief left in the truth: the true good outcomes keep a part of their chance. The theorem charges for how small it is, by a factor, and charges `a` an episode where it is nothing.
3. States that are saved, and whose loss, once seen, stays.
4. A bound `T` on the practices a skill needs, and the length `N` of the life.
5. The least price itself. `main` does not say how to compute it, nor what an error in it costs.
None of the other quantities (`a`, `c`, `C`, `lo`, the plans, the good set) has to be known.

## What is not covered
Success that is recognised with noise. Practice of one skill that changes another: here it may only tell about it. Choosing which saved state to go on from: a skill has one line of practice. Losses without a bound. Signals that are not countable. A learner whose belief is not one law `Q` conditioned on what was seen.

No simpler rule is claimed or excluded: with two known kinds, dropping a skill at a level of the likelihood ratio does as well.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Main
open Finset Price CommonLaw Grain Shares Evidence WrongLaws

section Core
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {Q P : Measure (∀ i, E i)}

/-! ### The core -/

/-- The best that skill `j` comes to in the world `ω`. -/
noncomputable def low (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (j : I) (ω : ∀ i, E i) : ℝ := Grain.low (A j) (best j) (T j) (ω j)

/-- After `H` one more practice of skill `j` may still pay by the belief `Q`: for some `x ≤ a`, it loses in the mean no more than `x` and what the skill's best would save against `x` in a life of `N` episodes. -/
def Worth (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (Q : Measure (∀ i, E i)) (N : ℕ) (a : ℝ) (j : I) (H : List ((I × Bool) × O)) : Prop :=
  ∃ x, 0 ≤ x ∧ x ≤ a ∧ x < best j (own j H) ∧ ∫ ω in fit A H, (A j).loss (own j H).length (ω j) ∂Q ≤ ∫ ω in fit A H, (x + N * max 0 (x - low A best T j ω)) ∂Q

/-- The plan `go` runs through on skill `j`, which comes to `z` or better. -/
def met (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (go : List O → Prop) (j : I) (z : ℝ) : Set (∀ i, E i) := {ω | on (A j) go (ω j) (T j) = 1 ∧ low A best T j ω ≤ z}

/-- After `H` the belief `Q` gives good outcomes of skill `j` at least one part in `c` of the chance they have by the true law `P`. -/
def Backs (A : ∀ i, Skill (E i) O B) (best : I → List O → ℝ) (T : I → ℕ) (P Q : Measure (∀ i, E i)) (go : List O → Prop) (j : I) (H : List ((I × Bool) × O)) (c : ℝ) : Prop :=
  ∀ z, P.real (fit A H ∩ met A best T go j z) ≤ c * (Q.real (fit A H ∩ met A best T go j z) / Q.real (fit A H)) * P.real (fit A H)

/-- What the plan `go` loses on skill `j`, by the belief as it stands after `H`. -/
noncomputable def owed (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (Q : Measure (∀ i, E i)) (go : List O → Prop) (j : I) (H : List ((I × Bool) × O)) : ℝ := (∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q) / Q.real (fit A H)

lemma low_nice (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {x : ℝ} (hx : 0 ≤ x) (j : I) : Nice fun ω : ∀ i, E i => max 0 (x - low A best T j ω) :=
  ⟨(Grain.low_nice (hS j) hx).1.comp (measurable_pi_apply j), (Grain.low_nice (hS j) hx).2.imp fun _ h _ => h _⟩

lemma saved_nice (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {x : ℝ} (hx : 0 ≤ x) (go : List O → Prop) (j : I) : Nice fun ω : ∀ i, E i => on (A j) go (ω j) (T j) * max 0 (x - low A best T j ω) :=
  nice_mul ⟨(on_nice (S := A j) (go := go) (T j)).1.comp (measurable_pi_apply j), (on_nice (S := A j) (go := go) (T j)).2.imp fun _ h _ => h _⟩ (low_nice hS hx j)

/-- **What a price has ruled out**, by the belief: priced at `x` or more, a skill saves against `x` in the mean, over a life, at most what a plan loses on it. This holds for every plan. -/
theorem hope [IsFiniteMeasure Q] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {N : ℕ} (hN : 0 < N) {j : I} {H : List ((I × Bool) × O)} {x : ℝ} (hx : 0 ≤ x) (hp : x ≤ news A Q (N / (N + 1)) best H j) (go : List O → Prop) :
    ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (x - low A best T j ω) ∂Q ≤ Real.exp (T j / N) / N * ∫ ω in fit A H, spend (A j) go (T j) 0 (ω j) ∂Q := by
  by_cases hz : Q (fit A H) = 0
  · rw [setIntegral_measure_zero _ hz, setIntegral_measure_zero _ hz, mul_zero]
  obtain ⟨-, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have h2 := plan_hope ((hS j).under _ (told_prob (A := A) (Q := Q) H j)) h0 h1 hB hx hp go
  simp only [Grain.low, on, spend, under_shown, under_at] at h2
  change ∫ e in (A j).at_ (own j H), on (A j) go e (T j) * max 0 (x - Grain.low (A j) (best j) (T j) e) ∂told A Q H j ≤ _ * ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂told A Q H j at h2
  rw [told_int hz j (nice_mul (on_nice _) (Grain.low_nice (hS j) hx)), told_int hz j (spend_nice _), mul_left_comm] at h2
  refine (le_of_mul_le_mul_left h2 (inv_pos.2 (ENNReal.toReal_pos hz (measure_ne_top _ _)))).trans (mul_le_mul_of_nonneg_right ?_ (integral_nonneg fun ω => spend_nonneg _ _))
  rw [le_div_iff₀ hN', mul_comm]; exact life_pow_le (T := T j) hN

/-- **What is practised is worth it**, by the belief. -/
theorem worth [IsFiniteMeasure Q] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {N : ℕ} (hN : 0 < N) {j : I} {H : List ((I × Bool) × O)} {a : ℝ} (ha : news A Q (N / (N + 1)) best H j ≤ a) (hp : news A Q (N / (N + 1)) best H j < best j (own j H)) : Worth A best T Q N a j H := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hNβ : (N : ℝ) / (N + 1) / (1 - N / (N + 1)) = N := by field_simp; ring
  have hx := (news_mem (A := A) (Q := Q) h0 h1 hB (fun i => (hS i).mem) H j).1
  refine ⟨_, hx, ha, hp, ?_⟩
  by_cases hz : Q (fit A H) = 0
  · rw [setIntegral_measure_zero _ hz, setIntegral_measure_zero _ hz]
  set x := news A Q (N / (N + 1)) best H j
  have h2 := asks ((hS j).under _ (told_prob (A := A) (Q := Q) H j)) h0 h1 hB hx hp le_rfl
  simp only [Grain.low, under_shown, under_at] at h2
  change ∫ e in (A j).at_ (own j H), (A j).loss (own j H).length e ∂told A Q H j ≤ ∫ e in (A j).at_ (own j H), (x + N / (N + 1) / (1 - N / (N + 1)) * max 0 (x - Grain.low (A j) (best j) (T j) e)) ∂told A Q H j at h2
  rw [hNβ, told_int hz j (loss_nice _), told_int hz j ((Nice.const x).add ((Grain.low_nice (hS j) hx).smul _))] at h2
  exact le_of_mul_le_mul_left h2 (inv_pos.2 (ENNReal.toReal_pos hz (measure_ne_top _ _)))

/-- **From the belief to the truth.** What a skill would save by the true law is at most `c` times what it would save by the belief. -/
theorem backed [IsFiniteMeasure Q] [IsFiniteMeasure P] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {go : List O → Prop} {j : I} {H : List ((I × Bool) × O)} {c x : ℝ} (hx : 0 ≤ x) (hb : Backs A best T P Q go j H c) :
    ∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (x - low A best T j ω) ∂P ≤ c * ((∫ ω in fit A H, on (A j) go (ω j) (T j) * max 0 (x - low A best T j ω) ∂Q) / Q.real (fit A H)) * P.real (fit A H) := by
  set f : (∀ i, E i) → ℝ := fun ω => on (A j) go (ω j) (T j) * max 0 (x - low A best T j ω) with hf
  have nf := saved_nice (A := A) hS hx go j
  have f0 : ∀ ω, 0 ≤ f ω := fun ω => mul_nonneg (on_mem _ _).1 (le_max_left _ _)
  have fx : ∀ ω, f ω ≤ x := fun ω => (mul_le_of_le_one_left (le_max_left _ _) (on_mem _ _).2).trans (max_le hx (by linarith [(Grain.low_mem (hS j) (ω j)).1, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl]))
  -- the mean of a saving is the area under its chances
  have area : ∀ μ : Measure (∀ i, E i), IsFiniteMeasure μ → IntegrableOn (fun z => μ.real (fit A H ∩ met A best T go j (x - z))) (Set.Ioc 0 x) ∧ ∫ ω in fit A H, f ω ∂μ = ∫ z in Set.Ioc 0 x, μ.real (fit A H ∩ met A best T go j (x - z)) := fun μ _ => by
    constructor
    · refine Measure.integrableOn_of_bounded (M := μ.real Set.univ) (by simp) ?_ (Filter.Eventually.of_forall fun z => ?_)
      · exact (Monotone.measurable (f := fun z => μ.real (fit A H ∩ met A best T go j z)) fun z z' h => measureReal_mono fun ω hω => ⟨hω.1, hω.2.1, le_trans hω.2.2 h⟩).comp (measurable_const.sub measurable_id) |>.aestronglyMeasurable
      · rw [Real.norm_of_nonneg measureReal_nonneg]; exact measureReal_mono (Set.subset_univ _)
    · rw [Integrable.integral_eq_integral_Ioc_meas_le (f := f) (M := x) nf.int.integrableOn (Filter.Eventually.of_forall f0) (Filter.Eventually.of_forall fx)]
      refine setIntegral_congr_fun measurableSet_Ioc fun z hz => ?_
      rw [measureReal_restrict_apply (measurableSet_le measurable_const nf.1), Set.inter_comm]
      congr 1; ext ω
      refine and_congr_right fun _ => ?_
      change z ≤ f ω ↔ on (A j) go (ω j) (T j) = 1 ∧ low A best T j ω ≤ x - z
      have h1 : on (A j) go (ω j) (T j) = 0 ∨ on (A j) go (ω j) (T j) = 1 := by rw [on, prod_ite_zero]; split_ifs <;> simp
      simp only [hf]
      rcases h1 with h1 | h1 <;> rw [h1]
      · simp [hz.1]
      · rw [one_mul, le_max_iff, le_sub_comm]; simp [hz.1.not_ge]
  obtain ⟨iP, eP⟩ := area P ‹_›
  obtain ⟨iQ, eQ⟩ := area Q ‹_›
  rw [eP, eQ, ← integral_div, ← integral_const_mul, ← integral_mul_const]
  exact integral_mono iP (((iQ.div_const _).const_mul _).mul_const _) fun z => hb (x - z)

end Core

/-! ### The theorem -/

section Life
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {Q P : Measure (∀ i, E i)}

lemma owed_mem [IsFiniteMeasure Q] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (go : List O → Prop) (j : I) (H : List ((I × Bool) × O)) : 0 ≤ owed A T Q go j H ∧ owed A T Q go j H ≤ L j := by
  have nE : Nice fun ω : ∀ i, E i => spend (A j) go (T j) 0 (ω j) := ⟨(spend_nice _).1.comp (measurable_pi_apply j), (spend_nice (S := A j) (go := go) (T := T j) 0).2.imp fun _ h _ => h _⟩
  refine ⟨div_nonneg (integral_nonneg fun ω => spend_nonneg _ _) measureReal_nonneg, div_le_of_le_mul₀ measureReal_nonneg ?_ ?_⟩
  · have := (A j).prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (A j).law
    exact (sum_nonneg fun k _ => (A j).loss_nonneg k e).trans ((hS j).cost e)
  · have := integral_mono (μ := Q.restrict (fit A H)) nE.int.integrableOn (Nice.const (L j)).int.integrableOn fun ω => spend_le (hS j) 0 (ω j)
    rwa [setIntegral_const, smul_eq_mul, mul_comm] at this

/-- What not yet practising skill `j` may cost in an episode after `H`: `e ^ (T / N) / N` times what a plan (`way`) loses on it by the belief, times the factor `c` by which the belief falls short of the truth; at most `a`, and `a` where the evidence misleads (`bad`). -/
noncomputable def wait (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (Q : Measure (∀ i, E i)) (N : ℕ) (a : ℝ) (way : I → List O → Prop) (c : I → List ((I × Bool) × O) → ℝ) (bad : I → Set (List ((I × Bool) × O))) (j : I) (H : List ((I × Bool) × O)) : ℝ :=
  if H ∈ bad j then a else min a (Real.exp (T j / N) / N * (c j H * owed A T Q (way j) j H))

lemma wait_nice [IsFiniteMeasure Q] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {a : ℝ} (ha : 0 ≤ a) (N : ℕ) (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) (bad : I → Set (List ((I × Bool) × O))) (r : List ((I × Bool) × O) → I × Bool) (j : I) (t : ℕ) :
    Nice fun ω : ∀ i, E i => wait A T Q N a way c bad j (hist (sees A) r ω t) := by
  refine Price.hist_nice (A := A) (σ := r) (F := fun H _ => wait A T Q N a way c bad j H) (C := a) t (fun _ => measurable_const) fun H _ => ?_
  have h1 : 0 ≤ Real.exp (T j / N) / N * (c j H * owed A T Q (way j) j H) := mul_nonneg (by positivity) (mul_nonneg (hc j H) (owed_mem hS _ j H).1)
  unfold wait
  split_ifs
  · rw [abs_of_nonneg ha]
  · rw [abs_of_nonneg (le_min ha h1)]; exact min_le_left _ _

/-- **One theorem for all of it.** The belief `Q` is any law of the whole world: unknowns in common, late starts, shares, all are in it. The truth `P` is any other. States are saved. In every episode the rule takes the skill of least price by the belief as it now stands, and practises it if the price is below what it has.
Skill `s` loses `a` or less from the start; `J` holds every skill that truly comes below `a`. In `n` episodes, `n` any number, the rule loses against the best of the world in every episode at most
* for each skill what a plan loses that goes on wherever one more practice may still pay by the belief (`go`; it is never more than `L i`, the building);
* for each skill of `J`, in each episode, `wait`: what a plan `way` loses on it by the belief, over a life, times the factor `c` by which the belief falls short of the truth on it at that time (`Backs`), and `a` where nothing is asked of the belief (`bad`);
* `a` in each episode if `way` does not run through.
The plans `go` and `way`, the factor and `bad` are for the reader to choose. The rule knows none of them. -/
theorem main [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) (n : ℕ) :
    behind A best P r n ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, ∑ j ∈ J, (∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) := by
  have : Nonempty I := ⟨s⟩
  obtain ⟨h0, h1, -⟩ := life_discount hN
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have ha : 0 ≤ a := (hbest s []).1.trans hs
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  set G := news A Q (N / (N + 1)) best with hG
  have hGm := news_mem (A := A) (Q := Q) h0 h1 hB hbest
  set x : List ((I × Bool) × O) → ℝ := fun H => G H (r H).1 with hx
  have hxa : ∀ H, 0 ≤ x H ∧ x H ≤ a := fun H => ⟨(hGm H _).1, (hr.least H s).trans ((hGm H s).2.trans (hsa _))⟩
  have cap : ∀ ω t i, (own i (hist (sees A) r ω t)).length ≤ T i := fun ω t => by
    induction t with
    | zero => exact fun i => Nat.zero_le _
    | succ t ih =>
      intro i
      rw [own_next]
      split_ifs with h2
      · rw [List.length_cons]
        by_contra h3
        have h4 := hr.practise (hist (sees A) r ω t) (by rw [h2])
        rw [h2] at h4
        exact absurd (done_price ((hS i).under _ _) h0 h1 hB (by have := ih i; dsimp only; omega)) (not_le.2 h4)
      · exact ih i
  have at_own : ∀ ω t i, ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := fun ω t i => by
    have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  -- what practice loses, skill by skill
  set Z : (∀ i, E i) → ℕ → ℝ := fun ω t => if (r (hist (sees A) r ω t)).2 then lost A best r ω t else 0 with hZ
  have paid : ∀ ω t, ∑ s ∈ range t, Z ω s = ∑ i, ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) := fun ω t => by
    induction t with
    | zero => exact (sum_eq_zero fun i _ => rfl).symm
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h2 : ∀ i, ∑ k ∈ range (own i (hist (sees A) r ω (t + 1))).length, (A i).loss k (ω i) = ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) + if i = (r (hist (sees A) r ω t)).1 then Z ω t else 0 := fun i => by
        rw [own_next]
        obtain ⟨j, d, hm⟩ : ∃ j d, r (hist (sees A) r ω t) = (j, d) := ⟨_, _, rfl⟩
        have hl : lost A best r ω t = cost A best (hist (sees A) r ω t) (j, d) ω := by rw [lost, hm]
        simp only [hZ, hl, cost, hm]
        by_cases hij : i = j
        · subst hij; cases d
          · simp
          · rw [ite_eq_left rfl, List.length_cons, sum_range_succ]; simp only [ite_true]
        · simp [hij, Ne.symm hij]
      rw [sum_congr rfl fun i _ => h2 i, sum_add_distrib, sum_ite_eq' univ, ite_eq_left (mem_univ _)]
  have paid_le : ∀ᵐ ω ∂P, ∑ t ∈ range n, Z ω t ≤ ∑ i, spend (A i) (go i) (T i) 0 (ω i) := by
    filter_upwards [ae_all_iff.2 hgo] with ω hω
    rw [paid]
    refine sum_le_sum fun i _ => ?_
    have h2 : ∀ t, ∀ k < (own i (hist (sees A) r ω t)).length, go i (shown (A i) (ω i) k) := fun t => by
      induction t with
      | zero => exact fun k hk => absurd hk (Nat.not_lt_zero k)
      | succ t ih =>
        intro k hk
        rw [own_next] at hk
        split_ifs at hk with h3
        · rw [List.length_cons] at hk
          rcases (Nat.lt_succ_iff.1 hk).lt_or_eq with h4 | h4
          · exact ih k h4
          · rw [h4, shown_at (at_own ω t i)]
            have h5 := hr.practise (hist (sees A) r ω t) (by rw [h3])
            have h6 := (hxa (hist (sees A) r ω t)).2
            simp only [hx, h3] at h5 h6
            exact hω i t (worth hB hS hN h6 h5)
        · exact ih k hk
    rw [spend, ← range_eq_Ico]
    refine le_trans (sum_le_sum fun k hk => ?_) (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω n i)) fun k _ _ => mul_nonneg ((A i).loss_nonneg k _) (on_mem _ _).1)
    rw [all_on fun l hl => h2 n l (by have := mem_range.1 hk; omega), mul_one]
  -- what is lost by not practising
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => max 0 (x (hist (sees A) r ω t) - low A best T j ω) with hD
  have nD : ∀ j t, Nice (D j · t) := fun j t => by
    refine Price.hist_nice (A := A) (σ := r) (F := fun H ω => max 0 (x H - low A best T j ω)) (C := a) t (fun H => (low_nice hS (hxa H).1 j).1) fun H ω => ?_
    rw [abs_of_nonneg (le_max_left _ _)]
    exact max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
  have D0 : ∀ j ω t, 0 ≤ D j ω t := fun j ω t => le_max_left _ _
  have each : ∀ᵐ ω ∂P, ∀ t, lost A best r ω t - floor A ω ≤ Z ω t + ∑ j ∈ J, D j ω t := by
    filter_upwards [ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 (hJ i)] with ω hω t
    have hsum : 0 ≤ ∑ j ∈ J, D j ω t := sum_nonneg fun j _ => D0 j ω t
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hZ, h2, ite_true]; linarith
    · have h3 := hr.live (hist (sees A) r ω t) (by simpa using h2)
      have h4 : lost A best r ω t = x (hist (sees A) r ω t) := by rw [hx]; dsimp only; rw [h3, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j ∈ J, D j ω t ≤ floor A ω := le_ciInf fun p => by
        rw [h4]
        have h9 : low A best T p.1 ω ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
        by_cases hp : p.1 ∈ J
        · have h6 : D p.1 ω t ≤ ∑ j ∈ J, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => D0 j ω t) hp
          have h8 : x (hist (sees A) r ω t) - low A best T p.1 ω ≤ D p.1 ω t := le_max_right _ _
          linarith
        · linarith [hω p.1 hp, (hxa (hist (sees A) r ω t)).2]
      have h6 : Z ω t = 0 := by simp only [hZ]; rw [ite_eq_right h2]
      rw [h6]; linarith
  have nO : ∀ j, Nice fun ω : ∀ i, E i => 1 - on (A j) (way j) (ω j) (T j) := fun j => (Nice.const 1).sub ⟨(on_nice (S := A j) (go := way j) (T j)).1.comp (measurable_pi_apply j), (on_nice (S := A j) (go := way j) (T j)).2.imp fun _ h _ => h _⟩
  have waits : ∀ j ∈ J, ∀ t, ∫ ω, D j ω t ∂P ≤ ∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P := fun j hj t => by
    have nW := wait_nice (A := A) (Q := Q) hS ha N way hc bad r j t
    have key := over_two (A := A) (σ := r) (Q := P) (Q' := P) t ((nW.add ((nO j).smul a)).sub (nD j t)) (Nice.const 0) fun ω0 => ?_
    · rw [integral_sub (nW.add ((nO j).smul a)).int (nD j t).int, integral_add nW.int ((nO j).smul a).int, integral_const_mul, integral_zero, add_zero] at key; linarith
    rw [integral_zero, add_zero]
    set H := hist (sees A) r ω0 t with hH
    have hcell : ∀ ω ∈ fit A H, hist (sees A) r ω t = H := fun ω hω => by
      have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
      exact this
    have hDa : ∀ ω, max 0 (x H - low A best T j ω) ≤ a := fun ω => max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2, show low A best T j ω = Grain.low (A j) (best j) (T j) (ω j) from rfl])
    have nS := saved_nice (A := A) hS (hxa H).1 (way j) j
    -- what the plan sees through, and `a` for the rest
    refine le_trans (b := ∫ ω in fit A H, (wait A T Q N a way c bad j H - on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω)) ∂P) ?_ ?_
    · rw [integral_sub (Nice.const _).int.integrableOn nS.int.integrableOn, setIntegral_const, smul_eq_mul, sub_nonneg]
      have hall : ∫ ω in fit A H, on (A j) (way j) (ω j) (T j) * max 0 (x H - low A best T j ω) ∂P ≤ P.real (fit A H) * a := by
        rw [← smul_eq_mul, ← setIntegral_const]
        exact integral_mono nS.int.integrableOn (Nice.const _).int.integrableOn fun ω => (mul_le_of_le_one_left (le_max_left _ _) (on_mem _ _).2).trans (hDa ω)
      unfold wait
      split_ifs with hbad
      · exact hall
      rw [mul_min_of_nonneg _ _ measureReal_nonneg]
      refine le_min hall ((backed hS (hxa H).1 (hb j hj H hbad)).trans ?_)
      rw [mul_comm _ (P.real _), mul_left_comm (Real.exp _ / _)]
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (hc j H)) measureReal_nonneg
      rw [owed, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right (hope hB hS hN (hxa H).1 (hr.least H j) _) measureReal_nonneg
    · refine setIntegral_mono_on ((Nice.const _).sub nS).int.integrableOn ((nW.add ((nO j).smul a)).sub (nD j t)).int.integrableOn (fit_meas H) fun ω hω => ?_
      simp only [hD]; rw [hcell ω hω]
      have h2 := on_mem (S := A j) (go := way j) (ω j) (T j)
      have h3 := mul_le_mul_of_nonneg_left (hDa ω) (sub_nonneg.2 h2.2)
      linarith
  have nE : ∀ i, Nice fun ω : ∀ i, E i => spend (A i) (go i) (T i) 0 (ω i) := fun i => ⟨(spend_nice _).1.comp (measurable_pi_apply i), (spend_nice (S := A i) (go := go i) (T := T i) 0).2.imp fun _ h _ => h _⟩
  have total : ∀ᵐ ω ∂P, ∑ t ∈ range n, (lost A best r ω t - floor A ω) ≤ ∑ i, spend (A i) (go i) (T i) 0 (ω i) + ∑ t ∈ range n, ∑ j ∈ J, D j ω t := by
    filter_upwards [each, paid_le] with ω h2 h3
    refine (sum_le_sum fun t _ => h2 t).trans ?_
    rw [sum_add_distrib]; exact add_le_add h3 le_rfl
  have nDs : ∀ t, Nice fun ω => ∑ j ∈ J, D j ω t := fun t => Nice.sum fun j _ => nD j t
  have h2 := integral_mono_ae (Nice.sum fun t _ => (lost_nice (A := A) hbest t).sub floor_nice).int ((Nice.sum fun i _ => nE i).add (Nice.sum fun t _ => nDs t)).int total
  rw [integral_finsetSum _ fun t _ => ((lost_nice (A := A) hbest t).sub floor_nice).int, integral_add (Nice.sum fun i _ => nE i).int (Nice.sum fun t _ => nDs t).int, integral_finsetSum _ fun i _ => (nE i).int, integral_finsetSum _ fun t _ => (nDs t).int] at h2
  refine h2.trans (add_le_add le_rfl (sum_le_sum fun t _ => ?_))
  rw [integral_finsetSum _ fun j _ => (nD j t).int]
  exact sum_le_sum fun j hj => waits j hj t

/-- The theorem for the plan that always goes on: it loses `L j` at most. -/
theorem whole [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (fun _ => True) j H (c j H)) (n : ℕ) :
    behind A best P r n ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, ∑ j ∈ J, ∫ ω, wait A T Q N a (fun _ _ => True) c bad j (hist (sees A) r ω t) ∂P := by
  refine (main hB hS hs hN hr hJ hgo (fun _ _ => True) hc hb n).trans (le_of_eq ?_)
  have h1 : ∀ j (ω : ∀ i, E i), 1 - on (A j) (fun _ => True) (ω j) (T j) = 0 := fun j ω => by rw [all_on fun _ _ => trivial, sub_self]
  simp only [h1, integral_zero, mul_zero, add_zero]

/-- For that plan it is enough to look at what the skill comes to. -/
lemma backs_all {j : I} {H : List ((I × Bool) × O)} {c : ℝ} (h : ∀ z, P.real (fit A H ∩ {ω | low A best T j ω ≤ z}) ≤ c * (Q.real (fit A H ∩ {ω | low A best T j ω ≤ z}) / Q.real (fit A H)) * P.real (fit A H)) : Backs A best T P Q (fun _ => True) j H c := fun z => by
  have h1 : met A best T (fun _ => True) j z = {ω | low A best T j ω ≤ z} := Set.ext fun ω => and_iff_right (all_on fun _ _ => trivial)
  rw [h1]; exact h z

/-- **A lift that all episodes share**, `g`, never rising: the same rule, which needs not know it. Practice is charged at the first weight, waiting at the weight of its episode. -/
theorem lifted {g u : ℕ → ℝ} {σ : List ((I × Bool) × O) → I × Bool} {p : ℝ} (hp : 0 ≤ p) (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) {n : ℕ} (h : ∀ k ≤ n, behind A best P σ k ≤ p + ∑ t ∈ range k, u t) :
    ∑ t ∈ range n, g t * ∫ ω, (lost A best σ ω t - floor A ω) ∂P ≤ g 0 * p + ∑ t ∈ range n, g t * u t := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using mul_nonneg (g0 0) hp
  have h1 := LiftAll.abel (l := fun t => ∫ ω, (lost A best σ ω t - floor A ω) ∂P) (e := fun t => (if t = 0 then p else 0) + u t) (c := 1) hg g0 (N := n) fun k hk => by
    rcases Nat.eq_zero_or_pos k with rfl | hk0
    · simp
    · rw [one_mul, sum_add_distrib, sum_ite_eq' (range k), ite_eq_left (mem_range.2 hk0)]; exact h k hk
  refine h1.trans (le_of_eq ?_)
  simp only [one_mul, mul_add, sum_add_distrib, mul_ite, mul_zero]
  rw [sum_ite_eq' (range n), ite_eq_left (mem_range.2 hn)]

end Life

/-! ### What follows: beliefs that keep a part of the truth -/

section Kept
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {Q P : Measure (∀ i, E i)}

lemma built (hS : ∀ i, Course (A i) (best i) (T i) (L i)) [IsProbabilityMeasure P] (go : I → List O → Prop) (i : I) : ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P ≤ L i := by
  have nE : Nice fun ω : ∀ i, E i => spend (A i) (go i) (T i) 0 (ω i) := ⟨(spend_nice _).1.comp (measurable_pi_apply i), (spend_nice (S := A i) (go := go i) (T := T i) 0).2.imp fun _ h _ => h _⟩
  have := integral_mono (μ := P) nE.int (Nice.const (L i)).int fun ω => spend_le (hS i) 0 (ω i)
  rwa [integral_const, probReal_univ, one_smul] at this

lemma L_nonneg (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (i : I) : 0 ≤ L i := by
  have := (A i).prob; obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (A i).law
  exact (sum_nonneg fun k _ => (A i).loss_nonneg k e).trans ((hS i).cost e)

lemma spent_nice (go : List O → Prop) (j : I) : Nice fun ω : ∀ i, E i => spend (A j) go (T j) 0 (ω j) :=
  ⟨(spend_nice _).1.comp (measurable_pi_apply j), (spend_nice (S := A j) (go := go) (T := T j) 0).2.imp fun _ h _ => h _⟩

/-- **Waiting in the mean.** Let what a plan loses on skill `j` by the belief, times the factor by which the belief falls short of the truth, be at most `u` times what it loses by the truth and `v` times what it loses by some third law `P' j`, each on what was seen. Then these are the means that waiting costs, whatever the length of the life: the mean of a surprise is 1. -/
theorem in_mean [IsFiniteMeasure Q] [IsProbabilityMeasure P] {P' : I → Measure (∀ i, E i)} [∀ j, IsProbabilityMeasure (P' j)] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) (hb : ∀ j ∈ J, ∀ H, Backs A best T P Q (way j) j H (c j H)) {u v : I → ℝ}
    (h : ∀ j ∈ J, ∀ H, P.real (fit A H) * (c j H * owed A T Q (way j) j H) ≤ u j * ∫ ω in fit A H, spend (A j) (way j) (T j) 0 (ω j) ∂P + v j * ∫ ω in fit A H, spend (A j) (way j) (T j) 0 (ω j) ∂P' j) :
    behind A best P r N ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P +
      ∑ j ∈ J, (Real.exp (T j / N) * (u j * ∫ ω, spend (A j) (way j) (T j) 0 (ω j) ∂P + v j * ∫ ω, spend (A j) (way j) (T j) 0 (ω j) ∂P' j) + a * N * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have ha : 0 ≤ a := (((hS s).mem []).1).trans hs
  refine (main (P := P) hB hS hs hN hr hJ hgo way (bad := fun _ => ∅) hc (fun j hj H _ => hb j hj H) N).trans (add_le_add le_rfl ?_)
  rw [sum_comm]
  refine sum_le_sum fun j hj => ?_
  set S := fun ω : ∀ i, E i => spend (A j) (way j) (T j) 0 (ω j) with hSd
  have nS : Nice S := spent_nice (way j) j
  have each : ∀ t ∈ range N, ∫ ω, wait A T Q N a way c (fun _ => ∅) j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P ≤ Real.exp (T j / N) / N * (u j * ∫ ω, S ω ∂P + v j * ∫ ω, S ω ∂P' j) + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P := fun t _ => by
    set κ := Real.exp (T j / N) / N with hκ
    have hκ0 : 0 ≤ κ := by positivity
    have nW := wait_nice (A := A) (Q := Q) hS ha N way hc (fun _ => ∅) r j t
    have key := over_two (A := A) (σ := r) (Q := P) (Q' := P' j) t ((nS.smul (κ * u j)).sub nW) (nS.smul (κ * v j)) fun ω0 => ?_
    · rw [integral_sub (nS.smul _).int nW.int, integral_const_mul, integral_const_mul] at key
      rw [mul_add]; linarith
    set H := hist (sees A) r ω0 t with hH
    rw [setIntegral_congr_fun (fit_meas H) (g := fun ω => κ * u j * S ω - wait A T Q N a way c (fun _ => ∅) j H) fun ω hω => by
      have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
      dsimp only; rw [show hist (sees A) r ω t = H from this], integral_sub (nS.smul _).int.integrableOn (Nice.const _).int.integrableOn, setIntegral_const, smul_eq_mul, integral_const_mul, integral_const_mul]
    have h1 : wait A T Q N a way c (fun _ => ∅) j H ≤ κ * (c j H * owed A T Q (way j) j H) := by
      rw [wait, ite_eq_right (Set.notMem_empty _)]; exact min_le_right _ _
    have h2 := mul_le_mul_of_nonneg_left h1 (measureReal_nonneg (μ := P) (s := fit A H))
    have h3 := mul_le_mul_of_nonneg_left (h j hj H) hκ0
    linarith
  refine (sum_le_sum each).trans (le_of_eq ?_)
  rw [sum_const, card_range, nsmul_eq_mul]; field_simp

/-- `together`, and with it `one_share`: a belief that keeps the part `w` of the true law of the world. `w = 1`: the truth is drawn from the belief. -/
theorem from_grain [IsProbabilityMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r) :
    behind A best P r N ≤ ∑ i, L i * (1 + Real.exp (T i / N) / w) := by
  have hle : ∀ s, w * P.real s ≤ Q.real s := fun s => by
    have := ENNReal.toReal_mono (measure_ne_top _ _) (hg s)
    rwa [_root_.smul_apply, smul_eq_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal hw.le] at this
  have key := in_mean (P := P) (P' := fun _ => Q) hB hS (s := (r []).1) le_rfl hN hr (J := univ) (fun i hi => absurd (mem_univ i) hi) (go := fun _ _ => True) (fun i => Filter.Eventually.of_forall fun _ _ _ => trivial) (fun _ _ => True)
    (c := fun _ H => Q.real (fit A H) / (w * P.real (fit A H))) (fun _ H => by positivity) (fun j _ H => backs_all fun z => ?_) (u := fun _ => 0) (v := fun _ => 1 / w) fun j _ H => ?_
  · refine key.trans ?_
    rw [← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    have h1 := built (P := P) hS (fun _ _ => True) i
    have h2 := mul_le_mul_of_nonneg_left (built (P := Q) hS (fun _ _ => True) i) (show 0 ≤ Real.exp (T i / N) * (1 / w) by positivity)
    have h0 : ∀ ω : ∀ i, E i, 1 - on (A i) (fun _ => True) (ω i) (T i) = 0 := fun ω => by rw [all_on fun _ _ => trivial, sub_self]
    simp only [h0, integral_zero, mul_zero, zero_mul, zero_add, add_zero]
    calc _ ≤ L i + Real.exp (T i / N) * (1 / w) * L i := by linarith
      _ = _ := by ring
  · rcases (measureReal_nonneg (μ := P) (s := fit A H)).eq_or_lt with h4 | h4
    · rw [← h4, mul_zero, h4]; exact measureReal_mono Set.inter_subset_left
    · have h5 := (mul_pos hw h4).trans_le (hle _)
      have h6 := hle (fit A H ∩ {ω | low A best T j ω ≤ z})
      rw [show Q.real (fit A H) / (w * P.real (fit A H)) * (Q.real (fit A H ∩ {ω | low A best T j ω ≤ z}) / Q.real (fit A H)) * P.real (fit A H) = Q.real (fit A H ∩ {ω | low A best T j ω ≤ z}) / w by field_simp, le_div_iff₀ hw]
      linarith
  · have h1 : 0 ≤ ∫ ω in fit A H, spend (A j) (fun _ => True) (T j) 0 (ω j) ∂Q := integral_nonneg fun ω => spend_nonneg _ _
    rw [zero_mul, zero_add, owed]
    rcases (measureReal_nonneg (μ := P) (s := fit A H)).eq_or_lt with h4 | h4
    · rw [← h4, zero_mul]; positivity
    · have h5 := (mul_pos hw h4).trans_le (hle _)
      exact le_of_eq (by field_simp)

lemma low_meas (j : I) (z : ℝ) : MeasurableSet {e | Grain.low (A j) (best j) (T j) e ≤ z} :=
  measurableSet_le (shown_meas (S := A j) (best j) (T j)) measurable_const

/-- The chance of what was seen and of something about skill `j`, for skills on their own. -/
lemma box_set {μ : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (μ i)] (H : List ((I × Bool) × O)) (j : I) {X : Set (E j)} (hX : MeasurableSet X) :
    (Measure.pi μ).real (fit A H ∩ {ω | ω j ∈ X}) = Evidence.rest A μ H j * (μ j).real ((A j).at_ (own j H) ∩ X) := by
  have hn : Nice (X.indicator fun _ => (1 : ℝ)) := ⟨measurable_const.indicator hX, 1, fun e => by by_cases h : e ∈ X <;> simp [h]⟩
  have h1 := box_int (A := A) μ H j hn
  rw [setIntegral_indicator hX, setIntegral_const, smul_eq_mul, mul_one] at h1
  rw [← h1, show (fun ω : ∀ i, E i => X.indicator (fun _ => (1 : ℝ)) (ω j)) = {ω | ω j ∈ X}.indicator fun _ => 1 from rfl, setIntegral_indicator (show MeasurableSet {ω : ∀ i, E i | ω j ∈ X} from hX.preimage (measurable_pi_apply j)), setIntegral_const, smul_eq_mul, mul_one]

lemma box_real {μ : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (μ i)] (H : List ((I × Bool) × O)) (j : I) (z : ℝ) :
    (Measure.pi μ).real (fit A H ∩ {ω | low A best T j ω ≤ z}) = Evidence.rest A μ H j * (μ j).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z}) :=
  box_set (A := A) H j (X := {e | Grain.low (A j) (best j) (T j) e ≤ z}) (low_meas (A := A) (best := best) (T := T) j z)

lemma box_one {μ : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (μ i)] (H : List ((I × Bool) × O)) (j : I) : (Measure.pi μ).real (fit A H) = Evidence.rest A μ H j * (μ j).real ((A j).at_ (own j H)) := by
  have h1 := box_int (A := A) μ H j (Nice.const 1)
  rwa [setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul, mul_one, mul_one] at h1

/-- `grain`: skills on their own, and of each the belief keeps a part `w i`. The parts do not multiply. -/
theorem from_each_grain {μ ν : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (μ i)] [∀ i, IsProbabilityMeasure (ν i)] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {w : I → ℝ} (hw : ∀ i, 0 < w i) (hg : ∀ i, ENNReal.ofReal (w i) • μ i ≤ ν i) {N : ℕ} (hN : 0 < N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (Measure.pi ν) (N / (N + 1)) best) r) : behind A best (Measure.pi μ) r N ≤ ∑ i, L i * (1 + Real.exp (T i / N) / w i) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hle : ∀ i s, w i * (μ i).real s ≤ (ν i).real s := fun i s => by
    have := ENNReal.toReal_mono (measure_ne_top _ _) (hg i s)
    rwa [_root_.smul_apply, smul_eq_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal (hw i).le] at this
  -- the true world with the believed law for skill `j` alone
  have inst : ∀ j i, IsProbabilityMeasure (Function.update μ j (ν j) i) := fun j i => by
    by_cases h : i = j
    · subst h; rw [Function.update_self]; infer_instance
    · rw [Function.update_of_ne h]; infer_instance
  have hrest : ∀ H j, Evidence.rest A (Function.update μ j (ν j)) H j = Evidence.rest A μ H j := fun H j => prod_congr rfl fun i hi => by rw [Function.update_of_ne (ne_of_mem_erase hi)]
  have hpos : ∀ H j, 0 < Evidence.rest A μ H j → 0 < Evidence.rest A ν H j := fun H j h4 => prod_pos fun i hi => by
    have : 0 < (μ i).real ((A i).at_ (own i H)) := lt_of_le_of_ne measureReal_nonneg fun h9 => h4.ne' (prod_eq_zero hi h9.symm)
    exact (mul_pos (hw i) this).trans_le (hle i _)
  have key := in_mean (P := Measure.pi μ) (P' := fun j => Measure.pi (Function.update μ j (ν j))) hB hS (s := (r []).1) le_rfl hN hr (J := univ) (fun i hi => absurd (mem_univ i) hi) (go := fun _ _ => True) (fun i => Filter.Eventually.of_forall fun _ _ _ => trivial) (fun _ _ => True)
    (c := fun j H => (ν j).real ((A j).at_ (own j H)) / (w j * (μ j).real ((A j).at_ (own j H)))) (fun j H => by have := hw j; positivity) (fun j _ H => backs_all fun z => ?_) (u := fun _ => 0) (v := fun j => 1 / w j) fun j _ H => ?_
  · refine key.trans ?_
    rw [← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    have h1 := built (P := Measure.pi μ) hS (fun _ _ => True) i
    have h2 := mul_le_mul_of_nonneg_left (built (P := Measure.pi (Function.update μ i (ν i))) hS (fun _ _ => True) i) (show 0 ≤ Real.exp (T i / N) * (1 / w i) by have := hw i; positivity)
    have h0 : ∀ ω : ∀ i, E i, 1 - on (A i) (fun _ => True) (ω i) (T i) = 0 := fun ω => by rw [all_on fun _ _ => trivial, sub_self]
    simp only [h0, integral_zero, mul_zero, zero_mul, zero_add, add_zero]
    calc _ ≤ L i + Real.exp (T i / N) * (1 / w i) * L i := by linarith
      _ = _ := by ring
  all_goals
    have hwj := hw j
    have hle' := hle j
    rcases (rest_nonneg (A := A) μ H j).eq_or_lt with h4 | h4
  · rw [box_real (μ := μ), box_one (μ := μ) H j, ← h4]; simp
  · rw [box_real, box_real, box_one (μ := μ) H j, box_one (μ := ν) H j]
    have h8 := hpos H j h4
    have h6 := hle' ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z})
    rcases (measureReal_nonneg (μ := μ j) (s := (A j).at_ (own j H))).eq_or_lt with h5 | h5
    · have : (μ j).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z}) ≤ 0 := by rw [h5]; exact measureReal_mono Set.inter_subset_left
      rw [← h5]; simp only [mul_zero]; exact mul_nonpos_of_nonneg_of_nonpos h4.le this
    have h7 := (mul_pos hwj h5).trans_le (hle' _)
    set m := (μ j).real ((A j).at_ (own j H))
    set n' := (ν j).real ((A j).at_ (own j H))
    set y := (ν j).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z})
    rw [show n' / (w j * m) * (Evidence.rest A ν H j * y / (Evidence.rest A ν H j * n')) * (Evidence.rest A μ H j * m) = Evidence.rest A μ H j * (y / w j) by field_simp]
    refine mul_le_mul_of_nonneg_left ?_ h4.le
    rw [le_div_iff₀ hwj]; linarith
  · have h1 : 0 ≤ ∫ ω in fit A H, spend (A j) (fun _ => True) (T j) 0 (ω j) ∂Measure.pi (Function.update μ j (ν j)) := integral_nonneg fun ω => spend_nonneg _ _
    rw [box_one (μ := μ) H j, ← h4, zero_mul, zero_mul, zero_mul, zero_add]; positivity
  · have h8 := hpos H j h4
    have nS := spend_nice (S := A j) (go := fun _ => True) (T := T j) 0
    have h9 : 0 ≤ ∫ e in (A j).at_ (own j H), spend (A j) (fun _ => True) (T j) 0 e ∂ν j := integral_nonneg fun e => spend_nonneg _ _
    rw [zero_mul, zero_add, owed, box_int ν H j nS, box_int (Function.update μ j (ν j)) H j nS, box_one (μ := μ) H j, box_one (μ := ν) H j, hrest, Function.update_self]
    rcases (measureReal_nonneg (μ := μ j) (s := (A j).at_ (own j H))).eq_or_lt with h5 | h5
    · rw [← h5, mul_zero, zero_mul]; positivity
    have h7 := (mul_pos hwj h5).trans_le (hle' _)
    exact le_of_eq (by field_simp)

end Kept

/-! ### What follows: evidence that misleads -/

section Told
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}

/-- **Building, or telling, and evidence that misleads.** If the belief falls short of the truth by a factor `C j` at most unless the evidence misleads (`bad`), waiting for skill `j` costs `e ^ (T / N) L C j` in the whole life, and `a N` times the chance that the evidence ever misleads. -/
theorem misled {Q P : Measure (∀ i, E i)} [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    {C : I → ℝ} (hC : ∀ j, 0 ≤ C j) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (fun _ => True) j H (C j)) :
    behind A best P r N ≤ ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ j ∈ J, (Real.exp (T j / N) * L j * C j + a * N * P.real {ω | ∃ t, hist (sees A) r ω t ∈ bad j}) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have ha : 0 ≤ a := (((hS s).mem []).1).trans hs
  refine (whole (P := P) hB hS hs hN hr hJ hgo (c := fun j _ => C j) (fun j _ => hC j) hb N).trans (add_le_add le_rfl ?_)
  rw [sum_comm]
  refine sum_le_sum fun j _ => ?_
  have h1 : ∀ t ∈ range N, ∫ ω, wait A T Q N a (fun _ _ => True) (fun j _ => C j) bad j (hist (sees A) r ω t) ∂P ≤ Real.exp (T j / N) * L j / N * C j + a * P.real {ω | ∃ t, hist (sees A) r ω t ∈ bad j} := fun t _ => by
    let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
    have hm : MeasurableSet {ω : ∀ i, E i | hist (sees A) r ω t ∈ bad j} := Price.hist_meas (A := A) (σ := r) t trivial
    have nI : Nice ({ω : ∀ i, E i | hist (sees A) r ω t ∈ bad j}.indicator fun _ => a) := ⟨measurable_const.indicator hm, a, fun ω => by
      by_cases h : ω ∈ {ω : ∀ i, E i | hist (sees A) r ω t ∈ bad j}
      · rw [Set.indicator_of_mem h, abs_of_nonneg ha]
      · rw [Set.indicator_of_notMem h, abs_zero]; exact ha⟩
    have h2 := integral_mono (μ := P) (wait_nice (A := A) (Q := Q) hS ha N (fun _ _ => True) (c := fun j _ => C j) (fun j _ => hC j) bad r j t).int ((Nice.const (Real.exp (T j / N) * L j / N * C j)).add nI).int fun ω => ?_
    · rw [integral_add (Nice.const _).int nI.int, integral_const, probReal_univ, one_smul, integral_indicator hm, setIntegral_const, smul_eq_mul, mul_comm _ a] at h2
      exact h2.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left (measureReal_mono fun ω h => ⟨t, h⟩) ha))
    · have h3 := L_nonneg hS j
      have h4 : 0 ≤ Real.exp (T j / N) * L j / N * C j := mul_nonneg (by positivity) (hC j)
      dsimp only; unfold wait
      by_cases h : hist (sees A) r ω t ∈ bad j
      · rw [ite_eq_left h, Set.indicator_of_mem (show ω ∈ {ω : ∀ i, E i | hist (sees A) r ω t ∈ bad j} from h)]; linarith
      · rw [ite_eq_right h, Set.indicator_of_notMem (show ω ∉ {ω : ∀ i, E i | hist (sees A) r ω t ∈ bad j} from h), add_zero]; 
        refine (min_le_right _ _).trans ?_
        have h5 := mul_le_mul_of_nonneg_left (owed_mem (Q := Q) hS (fun _ => True) j (hist (sees A) r ω t)).2 (show 0 ≤ Real.exp (T j / N) / N * C j by have := hC j; positivity)
        calc _ = Real.exp (T j / N) / N * C j * owed A T Q (fun _ => True) j (hist (sees A) r ω t) := by ring
          _ ≤ _ := h5
          _ = _ := by ring
  refine (sum_le_sum h1).trans (le_of_eq ?_)
  rw [sum_const, card_range, nsmul_eq_mul]; field_simp

variable {ν : ∀ i, Bool → Measure (E i)} [∀ i k, IsProbabilityMeasure (ν i k)] {ρ : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (ρ i)] {m : (I → Bool) → ℝ}

/-- A chance about one skill, by a belief of two kinds. -/
lemma drawn_real (hm : ∀ b, 0 ≤ m b) (H : List ((I × Bool) × O)) (j : I) {X : Set (E j)} (hX : MeasurableSet X) :
    (drawn m ν).real (fit A H ∩ {ω | ω j ∈ X}) = side A ν m H j true * (ν j true).real ((A j).at_ (own j H) ∩ X) + side A ν m H j false * (ν j false).real ((A j).at_ (own j H) ∩ X) := by
  have hn : Nice (X.indicator fun _ => (1 : ℝ)) := ⟨measurable_const.indicator hX, 1, fun e => by by_cases h : e ∈ X <;> simp [h]⟩
  have h1 := drawn_int (A := A) (ν := ν) hm H j hn
  rw [setIntegral_indicator hX, setIntegral_indicator hX, setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul, mul_one, mul_one] at h1
  rw [← h1, show (fun ω : ∀ i, E i => X.indicator (fun _ => (1 : ℝ)) (ω j)) = {ω | ω j ∈ X}.indicator fun _ => 1 from rfl, setIntegral_indicator (show MeasurableSet {ω : ∀ i, E i | ω j ∈ X} from hX.preimage (measurable_pi_apply j)), setIntegral_const, smul_eq_mul, mul_one]

/-- **A belief of two kinds**: it falls short of the law of the good kind by the odds that `H` leaves for a dud. -/
lemma two_kinds [IsFiniteMeasure (drawn m ν)] (hm : ∀ b, 0 ≤ m b) {j : I} {lo hi : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) (H : List ((I × Bool) × O)) (z : ℝ) :
    (ν j true).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z}) * (drawn m ν).real (fit A H) ≤
      ((ν j true).real ((A j).at_ (own j H)) + (ν j false).real ((A j).at_ (own j H)) / lo) * (drawn m ν).real (fit A H ∩ {ω | low A best T j ω ≤ z}) := by
  have h1 := drawn_real (A := A) (ν := ν) hm H j (low_meas (A := A) (best := best) (T := T) j z)
  have h2 := drawn_real (A := A) (ν := ν) hm H j MeasurableSet.univ
  simp only [Set.mem_univ, Set.ofPred_true, Set.inter_univ] at h2
  rw [show {ω : ∀ i, E i | low A best T j ω ≤ z} = {ω | ω j ∈ {e | Grain.low (A j) (best j) (T j) e ≤ z}} from rfl, h1, h2]
  have h3 := (side_odds (A := A) (ν := ν) ho H).1
  have h4 := side_nonneg (A := A) (ν := ν) hm H j true
  have h5 := side_nonneg (A := A) (ν := ν) hm H j false
  set x := (ν j true).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z})
  set y := (ν j false).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z})
  set g := (ν j true).real ((A j).at_ (own j H))
  set f := (ν j false).real ((A j).at_ (own j H))
  have hx : 0 ≤ x := measureReal_nonneg
  have hy : 0 ≤ y := measureReal_nonneg
  have hg : 0 ≤ g := measureReal_nonneg
  have hf : 0 ≤ f := measureReal_nonneg
  have h6 : side A ν m H j false ≤ side A ν m H j true / lo := by rw [le_div_iff₀ hlo]; linarith
  have h7 := mul_le_mul_of_nonneg_left h6 (mul_nonneg hx hf)
  have h8 : 0 ≤ (g + f / lo) * (side A ν m H j false * y) := by positivity
  calc _ = x * (side A ν m H j true * g) + x * f * side A ν m H j false := by ring
    _ ≤ x * (side A ν m H j true * g) + x * f * (side A ν m H j true / lo) + (g + f / lo) * (side A ν m H j false * y) := by linarith
    _ = _ := by ring

/-- **When a dud is let go.** Where one more practice may still pay by the belief, the evidence for a dud is below `limit`. -/
lemma dud_worth [IsFiniteMeasure (drawn m ν)] (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {j : I} {lo hi a d : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) (ha : 0 ≤ a) (had : a < d) (hd : ∀ᵐ e ∂ν j false, ∀ k, d ≤ (A j).loss k e) {N : ℕ}
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hw : Worth A best T (drawn m ν) N a j H) : fair (A j) (ν j true) (ν j false) (limit a d N hi) (own j H) := by
  obtain ⟨x, hx, hxa, -, h2⟩ := hw
  have nM : Nice fun e => x + N * max 0 (x - Grain.low (A j) (best j) (T j) e) := (Nice.const x).add ((Grain.low_nice (hS j) hx).smul _)
  change _ ≤ ∫ ω in fit A H, (fun e => x + N * max 0 (x - Grain.low (A j) (best j) (T j) e)) (ω j) ∂_ at h2
  rw [drawn_int hm H j (loss_nice (S := A j) _), drawn_int hm H j nM] at h2
  obtain ⟨hW1, hW0⟩ := side_pos hm hz hlo ho
  have hW := (side_odds (A := A) (ν := ν) ho H).2
  set W1 := side A ν m H j true
  set W0 := side A ν m H j false
  set g := (ν j true).real ((A j).at_ (own j H)) with hg
  set f := (ν j false).real ((A j).at_ (own j H)) with hf
  have hf0 : 0 ≤ f := measureReal_nonneg
  have hg0 : 0 ≤ g := measureReal_nonneg
  have h3 : 0 ≤ ∫ e in (A j).at_ (own j H), (A j).loss (own j H).length e ∂ν j true := integral_nonneg fun e => (A j).loss_nonneg _ e
  have h4 : d * f ≤ ∫ e in (A j).at_ (own j H), (A j).loss (own j H).length e ∂ν j false := by
    rw [mul_comm, ← smul_eq_mul, hf, ← setIntegral_const]
    exact setIntegral_mono_ae (Nice.const d).int.integrableOn (loss_nice (S := A j) _).int.integrableOn (hd.mono fun e he => he _)
  have h5 : ∫ e in (A j).at_ (own j H), (x + N * max 0 (x - Grain.low (A j) (best j) (T j) e)) ∂ν j true ≤ a * (N + 1) * g := by
    rw [mul_comm _ g, ← smul_eq_mul, hg, ← setIntegral_const]
    refine integral_mono nM.int.integrableOn (Nice.const _).int.integrableOn fun e => ?_
    have := mul_le_mul_of_nonneg_left (max_le ha (by linarith [(Grain.low_mem (hS j) e).1]) : max 0 (x - Grain.low (A j) (best j) (T j) e) ≤ a) (Nat.cast_nonneg (α := ℝ) N)
    dsimp only; linarith
  have h6 : ∫ e in (A j).at_ (own j H), (x + N * max 0 (x - Grain.low (A j) (best j) (T j) e)) ∂ν j false ≤ a * f := by
    rw [mul_comm, ← smul_eq_mul, hf, ← setIntegral_const]
    refine setIntegral_mono_ae nM.int.integrableOn (Nice.const _).int.integrableOn (hd.mono fun e he => ?_)
    have := dud_low (hS j) he
    dsimp only; rw [max_eq_left (by linarith)]; linarith
  have h8 : (d - a) * f ≤ a * (N + 1) * hi * g := by
    refine le_of_mul_le_mul_left ?_ hW0
    have h9 := mul_nonneg hW1.le h3
    have h10 := mul_le_mul_of_nonneg_left h4 hW0.le
    have h11 := mul_le_mul_of_nonneg_left h5 hW1.le
    have h12 := mul_le_mul_of_nonneg_left h6 hW0.le
    have h13 : W1 * (a * (N + 1) * g) ≤ hi * W0 * (a * (N + 1) * g) := mul_le_mul_of_nonneg_right hW (by positivity)
    linarith
  have h9 : f ≤ a * (N + 1) * hi / (d - a) * g := by
    rw [div_mul_eq_mul_div, le_div_iff₀ (by linarith)]; linarith
  exact h9.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hg0)

/-- What never comes below `a` is never worth another practice. -/
lemma steady_worth {Q : Measure (∀ i, E i)} [IsFiniteMeasure Q] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : ∀ h, best s h = a) {N : ℕ} {H : List ((I × Bool) × O)} (hz : Q (fit A H) ≠ 0) : ¬ Worth A best T Q N a s H := by
  rintro ⟨x, hx, hxa, h1, h2⟩
  rw [hs] at h1
  have hlow : ∀ e, Grain.low (A s) (best s) (T s) e = a := fun e => hs _
  have h3 := integral_mono (μ := Q.restrict (fit A H)) (Nice.const a).int.integrableOn (show Nice fun ω : ∀ i, E i => (A s).loss (own s H).length (ω s) from ⟨(loss_nice (S := A s) _).1.comp (measurable_pi_apply s), (loss_nice (S := A s) _).2.imp fun _ h _ => h _⟩).int.integrableOn fun ω => by
    have := Grain.low_le (hS s) (own s H).length (ω s); rwa [hlow] at this
  have h4 : ∀ ω : ∀ i, E i, x + N * max 0 (x - low A best T s ω) = x := fun ω => by rw [low, hlow, max_eq_left (by linarith)]; ring
  simp only [h4] at h2
  have h5 := h3.trans h2
  rw [setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul] at h5
  exact absurd (le_of_mul_le_mul_left h5 (ENNReal.toReal_pos hz (measure_ne_top _ _))) (not_le.2 h1)

end Told

section Kinds
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {ν : ∀ i, Bool → Measure (E i)} [∀ i k, IsProbabilityMeasure (ν i k)] {ρ : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (ρ i)] {m : (I → Bool) → ℝ}

lemma almost {j : I} {p : E j → Prop} (h : ∀ᵐ e ∂ρ j, p e) : ∀ᵐ ω ∂Measure.pi ρ, p (ω j) := (Measure.quasiMeasurePreserving_eval ρ j).ae h

/-- The skills that truly come below `a`: the good ones. -/
noncomputable abbrev goods (s : I) (b : I → Bool) : Finset I := (univ.erase s).filter fun i => b i = true

/-- Where a plan goes on: never on `s`, always on a good skill, on a dud while the evidence is below `C`. -/
def goes (A : ∀ i, Skill (E i) O B) (ν : ∀ i, Bool → Measure (E i)) (s : I) (b : I → Bool) (C : I → ℝ) (i : I) (h : List O) : Prop := i ≠ s ∧ (b i = false → fair (A i) (ν i true) (ν i false) (C i) h)

lemma duds_high (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) {b : I → Bool} (hdt : ∀ i ≠ s, b i = false → ∀ᵐ e ∂ρ i, ∀ k, d ≤ (A i).loss k e) :
    ∀ i ∉ goods s b, ∀ᵐ ω ∂Measure.pi ρ, a ≤ low A best T i ω := fun i hi => by
  by_cases h : i = s
  · subst h; exact Filter.Eventually.of_forall fun ω => (hs _).ge
  · have hb : b i = false := by simpa [h] using hi
    exact almost ((hdt i h hb).mono fun e he => had.le.trans (dud_low (hS i) he))

lemma duds_left (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e)
    {lo hi : I → ℝ} (hlo : ∀ i, 0 < lo i) (ho : ∀ i ≠ s, Odds m i (lo i) (hi i)) {b : I → Bool} (hop : ∀ i, Open (A i) (ν i (b i)) (ρ i)) {N : ℕ} (r : List ((I × Bool) × O) → I × Bool) (i : I) :
    ∀ᵐ ω ∂Measure.pi ρ, ∀ t, Worth A best T (drawn m ν) N a i (hist (sees A) r ω t) → goes A ν s b (fun i => limit a d N (hi i)) i (own i (hist (sees A) r ω t)) := by
  filter_upwards [open_ok hm hop r] with ω hω t hw
  have h1 : i ≠ s := fun h => by subst h; exact steady_worth hS hs (hω t) hw
  exact ⟨h1, fun _ => dud_worth (fun b => (hm b).le) hS (hlo i) (ho i h1) (by rw [← hs []]; exact ((hS s).mem []).1) had (hd i h1) (hω t) hw⟩

lemma bill (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (s : I) (b : I → Bool) (C X : I → ℝ) :
    ∑ i, ∫ ω, spend (A i) (goes A ν s b C i) (T i) 0 (ω i) ∂Measure.pi ρ + ∑ j ∈ goods s b, X j ≤
      ∑ i ∈ univ.erase s, if b i = true then L i + X i else ∫ e, spend (A i) (fair (A i) (ν i true) (ν i false) (C i)) (T i) 0 e ∂ρ i := by
  rw [← add_sum_erase _ _ (mem_univ s), sum_filter, add_assoc, ← sum_add_distrib]
  have h1 : ∀ ω : ∀ i, E i, spend (A s) (goes A ν s b C s) (T s) 0 (ω s) = 0 := fun ω => sum_eq_zero fun k _ => by
    rw [on, prod_range_succ, ite_eq_right fun h => h.1 rfl, mul_zero, mul_zero]
  simp only [h1, integral_zero, zero_add]
  refine sum_le_sum fun i hi => ?_
  by_cases hb : b i = true
  · rw [ite_eq_left hb, ite_eq_left hb]; exact add_le_add (built hS _ i) le_rfl
  · rw [ite_eq_right hb, ite_eq_right hb, add_zero, pi_int ρ i (spend_nice (S := A i) (go := goes A ν s b C i) (T := T i) 0)]
    rw [show goes A ν s b C i = fair (A i) (ν i true) (ν i false) (C i) from funext fun h => propext ⟨fun h => h.2 (by simpa using hb), fun h => ⟨ne_of_mem_erase hi, fun _ => h⟩⟩]

/-- `told_wrong`: every skill is good or a dud, the good ones tied in any way, and the believed laws `ν` are not the true ones `ρ`. The evidence misleads about a good skill where it is above `C i` against it. -/
theorem from_wrong (hB : 0 ≤ B) (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e)
    {lo hi : I → ℝ} (hlo : ∀ i, 0 < lo i) (ho : ∀ i ≠ s, Odds m i (lo i) (hi i)) {b : I → Bool} (hop : ∀ i, Open (A i) (ν i (b i)) (ρ i)) (hdt : ∀ i ≠ s, b i = false → ∀ᵐ e ∂ρ i, ∀ k, d ≤ (A i).loss k e)
    {l : I → ℝ} (hl : ∀ i ≠ s, b i = true → (∀ᵐ e ∂ν i true, Grain.low (A i) (best i) (T i) e ≤ l i) ∧ ∀ᵐ e ∂ρ i, l i ≤ Grain.low (A i) (best i) (T i) e) {C : I → ℝ} (hC : ∀ i, 0 ≤ C i)
    {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) :
    behind A best (Measure.pi ρ) r N ≤ ∑ i ∈ univ.erase s, if b i = true then L i + Real.exp (T i / N) * (L i * (1 + C i / lo i)) + a * N * ∫ e, (1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i)) ∂ρ i
      else ∫ e, spend (A i) (fair (A i) (ν i true) (ν i false) (limit a d N (hi i))) (T i) 0 e ∂ρ i := by
  have hm' : ∀ b, 0 ≤ m b := fun b => (hm b).le
  have ha : 0 ≤ a := by rw [← hs []]; exact ((hS s).mem []).1
  have hc : ∀ i, 0 ≤ C i / lo i := fun i => div_nonneg (hC i) (hlo i).le
  -- the evidence misleads: it is above `C` before all is shown
  set bad : I → Set (List ((I × Bool) × O)) := fun j => {H | Measure.pi ρ (fit A H) ≠ 0 ∧ (own j H).length < T j ∧ ¬ fair (A j) (ν j true) (ν j false) (C j) (own j H)} with hbad
  refine (misled (P := Measure.pi ρ) hB hS (hs []).le hN hr (duds_high hS hs had hdt) (duds_left hm hS hs had hd hlo ho hop r) (C := fun j => 1 + C j / lo j) (fun j => by have := hc j; positivity) (bad := bad) fun j hj H hH => backs_all fun z => ?_).trans ((bill hS s b _ _).trans (sum_le_sum fun i hi' => ?_))
  · obtain ⟨h1, hb⟩ := mem_filter.1 hj
    have hjs := ne_of_mem_erase h1
    set X := {ω : ∀ i, E i | low A best T j ω ≤ z} with hX
    by_cases hP : Measure.pi ρ (fit A H) = 0
    · rw [show (Measure.pi ρ).real (fit A H) = 0 by rw [measureReal_def, hP]; rfl, mul_zero]
      exact (measureReal_mono Set.inter_subset_left).trans (by rw [measureReal_def, hP]; rfl)
    have hQ0 : drawn m ν (fit A H) ≠ 0 := fun h => by
      have h2 := never_out hm b h
      rw [fit, Measure.pi_pi, prod_eq_zero_iff] at h2
      obtain ⟨i, _, h3⟩ := h2
      rw [fit, Measure.pi_pi] at hP
      have h4 := hop i (own i H) (ENNReal.toReal_pos (prod_ne_zero_iff.1 hP i (mem_univ i)) (measure_ne_top _ _))
      rw [measureReal_def, h3] at h4; simp at h4
    have hQ : 0 < (drawn m ν).real (fit A H) := ENNReal.toReal_pos hQ0 (measure_ne_top _ _)
    -- it is enough that the belief gives the good outcomes one part in `c`
    have enough : (drawn m ν).real (fit A H) ≤ (1 + C j / lo j) * (drawn m ν).real (fit A H ∩ X) → (Measure.pi ρ).real (fit A H ∩ X) ≤ (1 + C j / lo j) * ((drawn m ν).real (fit A H ∩ X) / (drawn m ν).real (fit A H)) * (Measure.pi ρ).real (fit A H) := fun h => by
      refine (measureReal_mono Set.inter_subset_left).trans (le_mul_of_one_le_left measureReal_nonneg ?_)
      rwa [← mul_div_assoc, one_le_div hQ]
    have none : (Measure.pi ρ).real (fit A H ∩ X) = 0 → (Measure.pi ρ).real (fit A H ∩ X) ≤ (1 + C j / lo j) * ((drawn m ν).real (fit A H ∩ X) / (drawn m ν).real (fit A H)) * (Measure.pi ρ).real (fit A H) := fun h => by
      rw [h]; have := hc j; positivity
    by_cases hT : T j ≤ (own j H).length
    · -- all is shown
      have h2 : ∀ ω ∈ fit A H, low A best T j ω = best j (own j H) := fun ω hω => (Grain.low_eq (hS j) (hω j (Set.mem_univ j)) hT).symm
      by_cases hz : best j (own j H) ≤ z
      · refine enough ?_
        rw [Set.inter_eq_left.2 fun ω hω => (h2 ω hω).le.trans hz]
        exact le_mul_of_one_le_left hQ.le (by linarith [hc j])
      · refine none ?_
        rw [show fit A H ∩ X = ∅ from Set.eq_empty_of_forall_notMem fun ω hω => hz ((h2 ω hω.1).ge.trans hω.2)]; exact measureReal_empty
    · have hf : fair (A j) (ν j true) (ν j false) (C j) (own j H) := by
        by_contra h; exact hH ⟨hP, not_le.1 hT, h⟩
      by_cases hz : l j ≤ z
      · refine enough ?_
        have h2 := two_kinds (A := A) (best := best) (T := T) (ν := ν) hm' (hlo j) (ho j hjs) H z
        have h3 : (ν j true).real ((A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ z}) = (ν j true).real ((A j).at_ (own j H)) :=
          measureReal_congr (Filter.eventuallyEqSet_iff.2 ((hl j hjs hb).1.mono fun e he => ⟨fun h => h.1, fun h => ⟨h, he.trans hz⟩⟩))
        rw [h3] at h2
        have hg : 0 < (ν j true).real ((A j).at_ (own j H)) := by
          have := hop j (own j H) (ENNReal.toReal_pos (by rw [fit, Measure.pi_pi] at hP; exact prod_ne_zero_iff.1 hP j (mem_univ j)) (measure_ne_top _ _))
          rwa [hb] at this
        refine le_of_mul_le_mul_left (h2.trans ?_) hg
        rw [← mul_assoc]
        refine mul_le_mul_of_nonneg_right ?_ measureReal_nonneg
        have h4 := div_le_div_of_nonneg_right hf (hlo j).le
        calc _ ≤ (ν j true).real ((A j).at_ (own j H)) + C j * (ν j true).real ((A j).at_ (own j H)) / lo j := by linarith
          _ = _ := by ring
      · refine none ?_
        rw [measureReal_def, measure_mono_null (t := {ω | ¬ l j ≤ low A best T j ω}) (fun ω (hω : ω ∈ fit A H ∩ X) h => hz (h.trans hω.2)) (ae_iff.1 (almost (hl j hjs hb).2))]; rfl
  · split_ifs with hb
    · have nO : Nice fun e => 1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i) := (Nice.const 1).sub (on_nice _)
      have h2 : (Measure.pi ρ).real {ω | ∃ t, hist (sees A) r ω t ∈ bad i} ≤ ∫ e, (1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i)) ∂ρ i := by
        have h3 : (ρ i).real {e | on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i) = 0} ≤ ∫ e, (1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i)) ∂ρ i := by
          have hmz : MeasurableSet {e | on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i) = 0} := (on_nice (S := A i) _).1 (measurableSet_singleton 0)
          have := integral_mono (μ := ρ i) (f := {e | on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i) = 0}.indicator fun _ => (1 : ℝ)) ((integrable_const 1).indicator hmz) nO.int fun e => by
            by_cases h : on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i) = 0
            · rw [Set.indicator_of_mem (by exact h)]; simp [h]
            · rw [Set.indicator_of_notMem (by exact h)]; exact sub_nonneg.2 (on_mem e _).2
          rwa [integral_indicator hmz, setIntegral_const, smul_eq_mul, mul_one] at this
        refine le_trans (measureReal_mono (s₂ := {ω | on (A i) (fair (A i) (ν i true) (ν i false) (C i)) (ω i) (T i) = 0}) fun ω => ?_) (le_trans (le_of_eq ?_) h3)
        · rintro ⟨t, -, h4, h5⟩
          have h6 : ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := by
            have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
            rw [cell] at h2; exact h2 i (Set.mem_univ i)
          exact prod_eq_zero (mem_range.2 h4) (ite_eq_right (by rwa [shown_at h6]))
        · have := (measurePreserving_eval ρ i).measureReal_preimage (s := {e | on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i) = 0}) ((on_nice (S := A i) _).1 (measurableSet_singleton 0)).nullMeasurableSet
          exact this
      have h3 := mul_le_mul_of_nonneg_left h2 (mul_nonneg ha (Nat.cast_nonneg (α := ℝ) N))
      linarith
    · exact le_rfl

/-- `told_apart`: the believed laws of the two kinds are the true ones. The plan that waiting is charged for is the one that stops at the odds `C` against the skill. -/
theorem from_apart (hB : 0 ≤ B) (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e)
    {lo hi v u : I → ℝ} (hlo : ∀ i, 0 < lo i) (ho : ∀ i ≠ s, Odds m i (lo i) (hi i)) (hv : ∀ i, 0 < v i) (hu : ∀ i, 0 ≤ u i) (ht : ∀ i ≠ s, Tells (A i) (ν i true) (ν i false) (T i) (v i) (u i)) {C : ℝ} (hC : 1 ≤ C)
    {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) (b : I → Bool) :
    behind A best (Measure.pi fun i => ν i (b i)) r N ≤ ∑ i ∈ univ.erase s, if b i = true then L i + Real.exp (T i / N) * (L i + 1 / lo i * telling B (L i) (v i) (u i) C) + a * N / C else telling B (L i) (v i) (u i) (limit a d N (hi i)) := by
  have hm' : ∀ b, 0 ≤ m b := fun b => (hm b).le
  have ha : 0 ≤ a := by rw [← hs []]; exact ((hS s).mem []).1
  have hC0 : 0 < C := by linarith
  set way : I → List O → Prop := fun i => fair (A i) (ν i true) (ν i false) C with hway
  have hrest : ∀ H j, Evidence.rest A (fun i => ν i (Function.update b j false i)) H j = Evidence.rest A (fun i => ν i (b i)) H j := fun H j => prod_congr rfl fun i hi => by dsimp only; rw [Function.update_of_ne (ne_of_mem_erase hi)]
  have hside := fun H j => side_nonneg (A := A) (ν := ν) hm' H j
  -- the belief falls short of the good kind by the weight of that kind
  set c : I → List ((I × Bool) × O) → ℝ := fun j H => (drawn m ν).real (fit A H) / (side A ν m H j true * (ν j true).real ((A j).at_ (own j H))) with hcd
  -- what is not excluded in truth is not excluded by the belief
  have live : ∀ j ∈ goods s b, ∀ H, 0 < (Measure.pi fun i => ν i (b i)).real (fit A H) → 0 < (drawn m ν).real (fit A H) ∧ 0 < side A ν m H j true ∧ 0 < (ν j true).real ((A j).at_ (own j H)) := fun j hj H h => by
    obtain ⟨h1, hb⟩ := mem_filter.1 hj
    have h2 : drawn m ν (fit A H) ≠ 0 := fun h3 => by rw [measureReal_def, never_out hm b h3] at h; exact lt_irrefl _ h
    refine ⟨ENNReal.toReal_pos h2 (measure_ne_top _ _), (side_pos hm' h2 (hlo j) (ho j (ne_of_mem_erase h1))).1, lt_of_le_of_ne measureReal_nonneg fun h3 => ?_⟩
    rw [box_one (μ := fun i => ν i (b i)) H j, hb, ← h3, mul_zero] at h; exact lt_irrefl _ h
  refine (in_mean (P := Measure.pi fun i => ν i (b i)) (P' := fun j => Measure.pi fun i => ν i (Function.update b j false i)) hB hS (hs []).le hN hr (duds_high hS hs had fun i h hb => by rw [hb]; exact hd i h) (duds_left hm hS hs had hd hlo ho (fun i h => id) r)
    way (c := c) (fun j H => div_nonneg measureReal_nonneg (mul_nonneg (hside H j true) measureReal_nonneg)) (fun j hj H z => ?_) (u := fun _ => 1) (v := fun j => 1 / lo j) fun j hj H => ?_).trans ((bill hS s b _ _).trans (sum_le_sum fun i hi' => ?_))
  · rcases (measureReal_nonneg (μ := Measure.pi fun i => ν i (b i)) (s := fit A H)).eq_or_lt with h | h
    · rw [← h, mul_zero, h]; exact measureReal_mono Set.inter_subset_left
    obtain ⟨hQ, hW, hg⟩ := live j hj H h
    have hb := (mem_filter.1 hj).2
    set X : Set (E j) := {e | on (A j) (way j) e (T j) = 1 ∧ Grain.low (A j) (best j) (T j) e ≤ z} with hXd
    have hX : MeasurableSet X := ((on_nice (S := A j) _).1 (measurableSet_singleton 1)).inter (low_meas (A := A) (best := best) (T := T) j z)
    rw [show met A best T (way j) j z = {ω | ω j ∈ X} from rfl, drawn_real hm' H j hX, box_set H j hX, box_one (μ := fun i => ν i (b i)) H j, hb]
    have h1 := mul_nonneg (hside H j false) (measureReal_nonneg (μ := ν j false) (s := (A j).at_ (own j H) ∩ X))
    have hR := rest_nonneg (A := A) (fun i => ν i (b i)) H j
    set R := Evidence.rest A (fun i => ν i (b i)) H j
    set W1 := side A ν m H j true
    set g := (ν j true).real ((A j).at_ (own j H))
    set x := (ν j true).real ((A j).at_ (own j H) ∩ X)
    set y := side A ν m H j false * (ν j false).real ((A j).at_ (own j H) ∩ X)
    rw [show c j H * ((W1 * x + y) / (drawn m ν).real (fit A H)) * (R * g) = R * (x + y / W1) by rw [show c j H = (drawn m ν).real (fit A H) / (W1 * g) from rfl]; field_simp]
    exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (div_nonneg h1 hW.le)) hR
  · have nS := spend_nice (S := A j) (go := way j) (T := T j) 0
    have hR := rest_nonneg (A := A) (fun i => ν i (b i)) H j
    have h0 : ∀ k, 0 ≤ ∫ e in (A j).at_ (own j H), spend (A j) (way j) (T j) 0 e ∂ν j k := fun k => integral_nonneg fun e => spend_nonneg _ _
    have hb := (mem_filter.1 hj).2
    have h2 := (side_odds (A := A) (ν := ν) (ho j (ne_of_mem_erase (mem_filter.1 hj).1)) H).1
    have hl := hlo j
    rw [owed, drawn_int hm' H j nS, box_int (fun i => ν i (b i)) H j nS, box_int (fun i => ν i (Function.update b j false i)) H j nS, hrest, Function.update_self, hb]
    rcases (measureReal_nonneg (μ := Measure.pi fun i => ν i (b i)) (s := fit A H)).eq_or_lt with h | h
    · rw [← h, zero_mul]
      exact add_nonneg (mul_nonneg zero_le_one (mul_nonneg hR (h0 _))) (mul_nonneg (one_div_nonneg.2 hl.le) (mul_nonneg hR (h0 _)))
    obtain ⟨hQ, hW, hg⟩ := live j hj H h
    rw [box_one (μ := fun i => ν i (b i)) H j, hb]
    have hx := h0 true
    have hy := h0 false
    set R := Evidence.rest A (fun i => ν i (b i)) H j
    set W1 := side A ν m H j true
    set W0 := side A ν m H j false
    set g := (ν j true).real ((A j).at_ (own j H))
    set x := ∫ e in (A j).at_ (own j H), spend (A j) (way j) (T j) 0 e ∂ν j true
    set y := ∫ e in (A j).at_ (own j H), spend (A j) (way j) (T j) 0 e ∂ν j false
    rw [show R * g * (c j H * ((W1 * x + W0 * y) / (drawn m ν).real (fit A H))) = R * x + W0 / W1 * (R * y) by rw [show c j H = (drawn m ν).real (fit A H) / (W1 * g) from rfl]; field_simp, one_mul]
    refine add_le_add le_rfl (mul_le_mul_of_nonneg_right ?_ (mul_nonneg hR hy))
    rw [div_le_div_iff₀ hW hl]; linarith
  · split_ifs with hb
    · have nS := spend_nice (S := A i) (go := way i) (T := T i) 0
      have h1 := built (P := Measure.pi fun i => ν i (b i)) hS way i
      have h2 : ∫ ω, spend (A i) (way i) (T i) 0 (ω i) ∂Measure.pi (fun k => ν k (Function.update b i false k)) ≤ telling B (L i) (v i) (u i) C := by
        rw [pi_int (fun k => ν k (Function.update b i false k)) i nS, Function.update_self]
        exact spend_dud hB (hS i) hC (hv i) (hu i) (ht i (ne_of_mem_erase hi'))
      have h3 : C * ∫ ω, (1 - on (A i) (way i) (ω i) (T i)) ∂Measure.pi (fun k => ν k (b k)) ≤ 1 := by
        rw [pi_int (fun k => ν k (b k)) i ((Nice.const 1).sub (on_nice _)), hb]; exact mistaken
      have h4 : a * N * ∫ ω, (1 - on (A i) (way i) (ω i) (T i)) ∂Measure.pi (fun k => ν k (b k)) ≤ a * N / C := by
        rw [le_div_iff₀ hC0]
        have := mul_le_mul_of_nonneg_left h3 (mul_nonneg ha (Nat.cast_nonneg (α := ℝ) N)); linarith
      have h5 := mul_le_mul_of_nonneg_left h2 (one_div_nonneg.2 (hlo i).le)
      have h6 := mul_le_mul_of_nonneg_left (add_le_add h1 h5) (Real.exp_pos (T i / N)).le
      rw [one_mul]; linarith
    · rw [show b i = false by simpa using hb]
      exact spend_dud hB (hS i) (le_max_left _ _) (hv i) (hu i) (ht i (ne_of_mem_erase hi'))

end Kinds

section Stays
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}

/-- **When the rule does not settle.** While the belief says that skill `j` would save against `a` in the mean more than `e ^ (T / N) L`, over a life, the rule does not take the skill that stays at `a`. -/
theorem unsettled {Q : Measure (∀ i, E i)} [IsFiniteMeasure Q] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a : ℝ} (hs : ∀ h, best s h = a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {H : List ((I × Bool) × O)} (h : Q.real (fit A H) * (Real.exp (T j / N) * L j / N) < ∫ ω in fit A H, max 0 (a - low A best T j ω) ∂Q) : (r H).1 ≠ s := fun h1 => by
  obtain ⟨h0, h2, -⟩ := life_discount hN
  have h3 := hr.least H j
  rw [h1] at h3
  have h4 := hope hB hS hN (by rw [← hs []]; exact ((hS s).mem []).1) ((steady_news h0 h2 hB (hS s) hs H).trans h3) fun _ => True
  have h5 : ∀ ω : ∀ i, E i, on (A j) (fun _ => True) (ω j) (T j) = 1 := fun ω => all_on fun _ _ => trivial
  simp only [h5, one_mul] at h4
  have h6 := integral_mono (μ := Q.restrict (fit A H)) (spent_nice (A := A) (T := T) (fun _ => True) j).int.integrableOn (Nice.const (L j)).int.integrableOn fun ω => spend_le (hS j) 0 (ω j)
  rw [setIntegral_const, smul_eq_mul] at h6
  refine not_le.2 h (h4.trans ((mul_le_mul_of_nonneg_left h6 (by positivity)).trans (le_of_eq (by ring))))

/-- `held`, and with it `waits`, the late starts: a good skill comes to `l` at worst, and the evidence against it is below `C`; for late starts `C` is one over the weight of the starts that are still to come (`silence`). -/
theorem from_late {ν : ∀ i, Bool → Measure (E i)} [∀ i k, IsProbabilityMeasure (ν i k)] {m : (I → Bool) → ℝ} [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a : ℝ} (hs : ∀ h, best s h = a)
    {lo hi l C : ℝ} (hlo : 0 < lo) (hC : 0 ≤ C) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N) (hl : ∀ᵐ e ∂ν j true, Grain.low (A j) (best j) (T j) e ≤ l) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r)
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hf : fair (A j) (ν j true) (ν j false) C (own j H)) (hlong : Real.exp (T j / N) * (L j * (1 + C / lo)) < (a - l) * N) : (r H).1 ≠ s := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have ha : 0 ≤ a := by rw [← hs []]; exact ((hS s).mem []).1
  have hL := L_nonneg hS j
  refine unsettled (j := j) hB hS hs hN hr ?_
  have hQ : 0 < (drawn m ν).real (fit A H) := ENNReal.toReal_pos hz (measure_ne_top _ _)
  have h2 := two_kinds (A := A) (best := best) (T := T) (ν := ν) hm hlo ho H l
  rw [measureReal_congr (Filter.eventuallyEqSet_iff.2 (hl.mono fun e he => ⟨fun h => h.1, fun h => ⟨h, he⟩⟩)) (s := (A j).at_ (own j H) ∩ {e | Grain.low (A j) (best j) (T j) e ≤ l}) (t := (A j).at_ (own j H))] at h2
  have hg := (side_pos hm hz hlo ho).1
  set g := (ν j true).real ((A j).at_ (own j H)) with hgd
  set y := (drawn m ν).real (fit A H ∩ {ω | low A best T j ω ≤ l}) with hy
  have hg0 : 0 < g := by
    refine lt_of_le_of_ne measureReal_nonneg fun h => hQ.ne' ?_
    have h3 : (ν j false).real ((A j).at_ (own j H)) = 0 := le_antisymm (by have := hf; rw [fair, ← hgd, ← h, mul_zero] at this; exact this) measureReal_nonneg
    have h4 := drawn_real (A := A) (ν := ν) hm H j MeasurableSet.univ
    simp only [Set.mem_univ, Set.ofPred_true, Set.inter_univ] at h4
    rw [h4, ← hgd, ← h, h3]; ring
  have h3 : (drawn m ν).real (fit A H) ≤ (1 + C / lo) * y := by
    refine le_of_mul_le_mul_left (h2.trans ?_) hg0
    rw [← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ measureReal_nonneg
    have h4 := div_le_div_of_nonneg_right hf hlo.le
    calc _ ≤ g + C * g / lo := by linarith
      _ = _ := by ring
  have hal : 0 < a - l := by
    have : 0 ≤ Real.exp (T j / N) * (L j * (1 + C / lo)) := by positivity
    exact (mul_pos_iff_of_pos_right hN').1 (this.trans_lt hlong)
  have h5 : (a - l) * y ≤ ∫ ω in fit A H, max 0 (a - low A best T j ω) ∂drawn m ν := by
    have hmz : MeasurableSet {ω : ∀ i, E i | low A best T j ω ≤ l} := (low_meas (A := A) (best := best) (T := T) j l).preimage (measurable_pi_apply j)
    have := integral_mono (μ := (drawn m ν).restrict (fit A H)) (f := {ω | low A best T j ω ≤ l}.indicator fun _ => a - l) ((integrable_const _).indicator hmz) (low_nice hS ha j).int.integrableOn fun ω => by
      by_cases h : low A best T j ω ≤ l
      · rw [Set.indicator_of_mem (by exact h)]; exact le_trans (by linarith) (le_max_right _ _)
      · rw [Set.indicator_of_notMem (by exact h)]; exact le_max_left _ _
    rwa [setIntegral_indicator hmz, setIntegral_const, smul_eq_mul, mul_comm] at this
  refine lt_of_lt_of_le ?_ h5
  have hy0 : 0 < y := by
    exact (mul_pos_iff_of_pos_left (show 0 < 1 + C / lo by positivity)).1 (hQ.trans_le h3)
  calc _ ≤ (1 + C / lo) * y * (Real.exp (T j / N) * L j / N) := mul_le_mul_of_nonneg_right h3 (by positivity)
    _ = Real.exp (T j / N) * (L j * (1 + C / lo)) / N * y := by ring
    _ < _ := mul_lt_mul_of_pos_right ((div_lt_iff₀ hN').2 hlong) hy0

end Stays

/-! ### Checks: the old statements from the new ones -/

section Checks
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
/-- `Shares.together`. -/
example {Q μ : Measure (∀ i, E i)} [IsProbabilityMeasure Q] [IsProbabilityMeasure μ] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • μ ≤ Q) {N : ℕ} (hN : 0 < N) (hT : ∀ i, T i ≤ N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r) : behind A best μ r N ≤ (∑ i, L i) * (1 + Real.exp 1 / w) := by
  refine (from_grain hB hS hw hg hN hr).trans ?_
  rw [sum_mul]
  refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (L_nonneg hS i)
  have : (T i : ℝ) / N ≤ 1 := by rw [div_le_one (by exact_mod_cast hN)]; exact_mod_cast hT i
  have := Real.exp_le_exp.2 this
  gcongr
variable {ν : ∀ i, Bool → Measure (E i)} [∀ i k, IsProbabilityMeasure (ν i k)] {ρ : ∀ i, Measure (E i)} [∀ i, IsProbabilityMeasure (ρ i)] {m : (I → Bool) → ℝ}
/-- `Evidence.told_apart`. -/
example : type_of% (@told_apart I O _ _ _ _ _ E _ B A best T L ν _ m) := @from_apart I O _ _ _ _ _ E _ B A best T L ν _ m
/-- `WrongLaws.told_wrong`. -/
example : type_of% (@told_wrong I O _ _ _ _ _ E _ B A best T L ν _ m ρ _) := @from_wrong I O _ _ _ _ _ E _ B A best T L ν _ ρ _ m
/-- `WrongLaws.waits`. -/
example [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a : ℝ} (hs : ∀ h, best s h = a) {lo hi l : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N) (hl : ∀ᵐ e ∂ν j true, Grain.low (A j) (best j) (T j) e ≤ l)
    {Gm : ℕ → Measure (E j)} {w : ℕ → ℝ} (hG : Mixes (A j) (ν j true) (ν j false) Gm w (T j)) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r)
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hn : 0 < tail w (T j) (own j H).length) (hlong : Real.exp (T j / N) * (L j * (1 + 1 / tail w (T j) (own j H).length / lo)) < (a - l) * N) : (r H).1 ≠ s :=
  from_late hB hm hS hs hlo (one_div_nonneg.2 hn.le) ho hN hl hr hz (silence hG _ hn) hlong
/-- `main` under a lift that all episodes share. -/
example {Q P : Measure (∀ i, E i)} [IsFiniteMeasure Q] [IsProbabilityMeasure P] (hB : 0 ≤ B) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A Q (N / (N + 1)) best) r)
    {J : Finset I} (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω) {go : I → List O → Prop} (hgo : ∀ i, ∀ᵐ ω ∂P, ∀ t, Worth A best T Q N a i (hist (sees A) r ω t) → go i (own i (hist (sees A) r ω t)))
    (way : I → List O → Prop) {c : I → List ((I × Bool) × O) → ℝ} (hc : ∀ j H, 0 ≤ c j H) {bad : I → Set (List ((I × Bool) × O))} (hb : ∀ j ∈ J, ∀ H ∉ bad j, Backs A best T P Q (way j) j H (c j H)) (n : ℕ) {g : ℕ → ℝ} (hg : Antitone g) (g0 : ∀ t, 0 ≤ g t) :
    ∑ t ∈ range n, g t * ∫ ω, (lost A best r ω t - floor A ω) ∂P ≤ g 0 * ∑ i, ∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + ∑ t ∈ range n, g t * ∑ j ∈ J, (∫ ω, wait A T Q N a way c bad j (hist (sees A) r ω t) ∂P + a * ∫ ω, (1 - on (A j) (way j) (ω j) (T j)) ∂P) :=
  lifted (sum_nonneg fun _ _ => integral_nonneg fun _ => spend_nonneg _ _) hg g0 fun k _ => main hB hS hs hN hr hJ hgo way hc hb k

end Checks

end Main
end Practice
end Bamdp

#print axioms Bamdp.Practice.Main.hope
#print axioms Bamdp.Practice.Main.worth
#print axioms Bamdp.Practice.Main.backed
#print axioms Bamdp.Practice.Main.main
#print axioms Bamdp.Practice.Main.whole
#print axioms Bamdp.Practice.Main.lifted
#print axioms Bamdp.Practice.Main.in_mean
#print axioms Bamdp.Practice.Main.misled
#print axioms Bamdp.Practice.Main.from_grain
#print axioms Bamdp.Practice.Main.from_each_grain
#print axioms Bamdp.Practice.Main.from_apart
#print axioms Bamdp.Practice.Main.from_wrong
#print axioms Bamdp.Practice.Main.unsettled
#print axioms Bamdp.Practice.Main.from_late
