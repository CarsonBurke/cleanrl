import BamdpMainPlain
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.CondexpL2
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

/-!
# The plain rule with estimates, and with one learner for all skills

The rule of `BamdpMainPlain`: go on with a plan if `N` times its believed saving against the best state held is above what it is believed to lose; if there is no such plan, live by the best state held. Two questions: what errors in these means cost, and what is left of the bound if practice of anything may change everything.

**1. Errors (`plain_rough`, `learned`).** The rule needs one number for each skill: the mean, given what was seen, of `N` times the saving less what is still to be lost.
* A number that is too low costs in each episode in which the rule holds, and only there. What counts is the mean over the rule's own life, not the worst case. Errors that come and go have no further price.
* A number that is too high costs only if it makes the rule practise what it should not. Each skill's building is paid at most once, whatever the errors (`practice`, `once`), but practising a skill that is already built can cost up to `B` in every episode (the `Late` term of `practice`).
* `regress`: the error is an ordinary squared loss for predicting that net saving, above the least possible. `learned`: it enters as `√(D / N)` for each plan, `D` the sum of that excess over the episodes in which the rule holds.
* **What is never observed.** That sum runs over the episodes in which the rule holds, and there no plan is carried out. `unseen`: while the rule does not practise a skill, its life is the same whatever that skill would come to. So no loss computed from this life bounds the costly error. The harmless error is the one that is seen: if the rule, on what it has seen, decides to carry a plan through, the plan's outcome is a fair sample for that episode (`regress` with `S` the event that it decides so). If it may stop on the way, the plans that were finished are a selected part and no fair sample.
  And once a skill has been carried through nothing is left to decide on it. So the numbers for the skills not tried can only come from likeness to others, or from other lives. (By hand.)
* What this costs. To build every skill once needs no belief and loses at most the sum of the buildings. A learner without likeness between skills cannot do much better: `OwnStream.price`. So estimates are worth something only by the buildings they save on duds, and with all skills in `J` the bound of `plain_rough` is never better than building all, whatever `practice` and `w` are (`plain_ge_all`, and `joint_ge_all` for `joint` and `learned`, in `review/rough/Sharper.lean`). It can win only by the skills left out of `J`, those known to be bad under the truth.

**2. Practice of anything may change everything (`joint`).** `joint` asks for no skills, no counts, no independence and no form of what is seen. A plan is anything that can be carried out from the first weights.
* What `hope` was for survives, for any list of plans: holding costs each listed plan's loss once in the whole life. It needs that a plan can be begun afresh from saved weights.
* What `backed` was for survives as the share `w`: the truth `P` has a share `w` in the belief.
* What does not survive is the bound on practice. `K` is a hypothesis there. `once`: if no step of a plan is paid twice, `K` is what the listed plans lose together. That holds if each plan has a saved line of its own, or if a plan once begun is carried through and is not begun again.
* `dropped`: without that, no bound. Two things to practise, one set of weights, everything known. In every episode the rule makes a practice that begins a plan which passes the test, and it loses 1 in each episode of its life, where either plan loses 2 in all. So practice that passes the test does not pay for itself in the mean, even if the truth is the belief.
* If plans are carried through, practice does pay for itself: at most `N` times what the held state gains by it (by hand, a sum that telescopes). That is a weak bound. One plan of `N / 2` practices that lose 1 each and end at 0, and one of a single practice that does the same: both pass, and a rule that takes them in any order may lose `N / 2` for 1. So with any order the sum over the list cannot be avoided, not even in the setting of `main`.
* What can take the place of the sum is the order: `BamdpOnePlan`.

**What it does not say.** `joint` compares with plans begun from the first weights, or from saved weights in general if the list has them. A list that is good for one learner with shared weights may have to be long: orders of skills are plans. `Y` contains the best state that a plan comes to, seen without noise. Losses are at least 0. `w` is for this life's truth in the belief; if this life is drawn like the others, `w = 1`. In `plain_rough` each skill has a line of its own, as in `main`. No claim that anything here is new.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace Main
namespace Rough
open Finset Price CommonLaw Grain Shares Evidence

/-! ### Any learner, any plans -/

section Joint
variable {Ω ι : Type*} [m0 : MeasurableSpace Ω] {Q P : Measure Ω}

/-- **What survives when practice of anything may change everything.** `ω` is the whole world with all its chances. Nothing is said about how plans are carried out, whom they help or harm, or what is seen.
`hold t`: in episode `t` the rule lives by the best state it has saved, which loses `lost t`. A plan `j` of the list `J`, carried out from the first weights, loses `C j` in all and comes to a state that loses `r j`; in each world some plan of the list, or the state held, is as good as `floor` (`cover`).
`test`: when the rule holds, no plan of the list has a mean saving over `N` episodes, by the belief `Q`, above its mean loss, but for an error `e j t`. `K`: whatever the rule's practice loses.
Then holding costs each plan's loss once, and the mean error; `w` is the share of the truth `P` in `Q`. -/
theorem joint [IsProbabilityMeasure P] {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {J : Finset ι} {N n : ℕ} (hN : 0 < N) (hn : n ≤ N) {hold : ℕ → Set Ω} (mh : ∀ t, MeasurableSet (hold t)) {lost : ℕ → Ω → ℝ} {floor K : Ω → ℝ} {r C : ι → Ω → ℝ}
    (il : ∀ t, Integrable (lost t) P) (ifl : Integrable floor P) (iK : Integrable K P) (iS : ∀ j t, Integrable (fun ω => max 0 (lost t ω - r j ω)) Q) (iC : ∀ j, Integrable (C j) Q) (C0 : ∀ j ω, 0 ≤ C j ω) (floor0 : ∀ ω, 0 ≤ floor ω)
    (paid : ∀ᵐ ω ∂P, ∑ t ∈ range n, (if ω ∈ hold t then 0 else lost t ω) ≤ K ω) (cover : ∀ᵐ ω ∂P, ∀ t, ω ∈ hold t → lost t ω - floor ω ≤ ∑ j ∈ J, max 0 (lost t ω - r j ω))
    {e : ι → ℕ → ℝ} (test : ∀ j ∈ J, ∀ t < n, N * ∫ ω in hold t, max 0 (lost t ω - r j ω) ∂Q ≤ ∫ ω in hold t, C j ω ∂Q + e j t) :
    ∑ t ∈ range n, ∫ ω, (lost t ω - floor ω) ∂P ≤ ∫ ω, K ω ∂P + (∑ j ∈ J, (∫ ω, C j ω ∂Q + (∑ t ∈ range n, e j t) / N)) / w := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have toP : ∀ f : Ω → ℝ, Integrable f Q → Integrable f P := fun f hf =>
    (integrable_smul_measure (ENNReal.ofReal_pos.2 hw).ne' ENNReal.ofReal_ne_top).1 (hf.mono_measure hg)
  set S : ι → ℕ → Ω → ℝ := fun j t => (hold t).indicator fun ω => max 0 (lost t ω - r j ω) with hS
  have S0 : ∀ j t ω, 0 ≤ S j t ω := fun j t ω => Set.indicator_nonneg (fun _ _ => le_max_left _ _) ω
  have iSQ : ∀ j t, Integrable (S j t) Q := fun j t => (iS j t).indicator (mh t)
  have path : ∀ᵐ ω ∂P, ∑ t ∈ range n, (lost t ω - floor ω) ≤ K ω + ∑ t ∈ range n, ∑ j ∈ J, S j t ω := by
    filter_upwards [paid, cover] with ω h1 h2
    refine le_trans ?_ (add_le_add h1 le_rfl)
    rw [← sum_add_distrib]
    refine sum_le_sum fun t _ => ?_
    by_cases h : ω ∈ hold t
    · simp only [hS, Set.indicator_of_mem h, ite_eq_left h, zero_add]; exact h2 t h
    · rw [ite_eq_right h]; linarith [floor0 ω, sum_nonneg fun j (_ : j ∈ J) => S0 j t ω]
  have iSs : ∀ t, Integrable (fun ω => ∑ j ∈ J, S j t ω) P := fun t => integrable_finsetSum _ fun j _ => toP _ (iSQ j t)
  have h1 := integral_mono_ae (integrable_finsetSum _ fun t _ => (il t).sub ifl) (iK.add (integrable_finsetSum (range n) fun t _ => iSs t)) path
  rw [integral_finsetSum _ fun t _ => (il t).sub ifl, integral_add' iK (integrable_finsetSum _ fun t _ => iSs t), integral_finsetSum _ fun t _ => iSs t, sum_congr rfl fun t _ => integral_finsetSum J fun j _ => toP _ (iSQ j t), sum_comm] at h1
  refine h1.trans (add_le_add le_rfl ?_)
  rw [le_div_iff₀ hw, Finset.sum_mul]
  refine sum_le_sum fun j hj => ?_
  rw [Finset.sum_mul]
  have h2 : ∀ t ∈ range n, (∫ ω, S j t ω ∂P) * w ≤ (∫ ω, C j ω ∂Q + e j t) / N := fun t ht => by
    have h3 := integral_mono_measure hg (Filter.Eventually.of_forall (S0 j t)) (iSQ j t)
    rw [integral_smul_measure, ENNReal.toReal_ofReal hw.le, smul_eq_mul, mul_comm] at h3
    refine h3.trans ?_
    rw [le_div_iff₀ hN', mul_comm, hS, integral_indicator (mh t)]
    exact (test j hj t (mem_range.1 ht)).trans (add_le_add (setIntegral_le_integral (iC j) (Filter.Eventually.of_forall (C0 j))) le_rfl)
  refine (sum_le_sum h2).trans ?_
  rw [← Finset.sum_div, sum_add_distrib, sum_const, card_range, nsmul_eq_mul, add_div]
  refine add_le_add ?_ le_rfl
  rw [div_le_iff₀ hN', mul_comm]
  exact mul_le_mul_of_nonneg_left (by exact_mod_cast hn) (integral_nonneg (C0 j))

/-! ### Estimates of the two means -/

/-- **Which mean, and on which episodes.** `Y` is the net saving: `N` times what the plan would save, less what it still loses. `g`, its mean given what was seen (`𝓕`), is what the rule asks for; `est` is the learner's number. On a set `S` that is decided by what was seen, its squared error in predicting `Y` is above that of `g` by the squared distance to `g`. -/
theorem regress [IsFiniteMeasure Q] {𝓕 : MeasurableSpace Ω} (h𝓕 : 𝓕 ≤ m0) {S : Set Ω} (hS : MeasurableSet[𝓕] S) {Y est : Ω → ℝ} (iY : MemLp Y 2 Q) (me : StronglyMeasurable[𝓕] est) (ie : MemLp est 2 Q) :
    ∫ ω in S, (est ω - Y ω) ^ 2 ∂Q - ∫ ω in S, ((Q[Y | 𝓕]) ω - Y ω) ^ 2 ∂Q = ∫ ω in S, ((Q[Y | 𝓕]) ω - est ω) ^ 2 ∂Q := by
  set g := Q[Y | 𝓕] with hg
  have ig : MemLp g 2 Q := MemLp.condExp (by norm_num) iY
  have mg : StronglyMeasurable[𝓕] g := stronglyMeasurable_condExp
  have i1 : Integrable (fun ω => (est ω - Y ω) ^ 2) Q := (ie.sub iY).integrable_sq
  have i2 : Integrable (fun ω => (g ω - Y ω) ^ 2) Q := (ig.sub iY).integrable_sq
  have i3 : Integrable (fun ω => (g ω - est ω) ^ 2) Q := (ig.sub ie).integrable_sq
  have i4 : Integrable (fun ω => (est ω - g ω) * Y ω) Q := (ie.sub ig).integrable_mul iY
  have i5 : Integrable (fun ω => (est ω - g ω) * g ω) Q := (ie.sub ig).integrable_mul ig
  have key : ∫ ω in S, (est ω - g ω) * Y ω ∂Q = ∫ ω in S, (est ω - g ω) * g ω ∂Q := by
    rw [← setIntegral_condExp h𝓕 i4 hS]
    exact setIntegral_congr_ae (h𝓕 _ hS) ((condExp_mul_of_stronglyMeasurable_left (me.sub mg) i4 (iY.integrable (by norm_num))).mono fun ω h _ => h)
  have h1 : ∫ ω in S, (est ω - Y ω) ^ 2 ∂Q = ∫ ω in S, (g ω - Y ω) ^ 2 ∂Q + ∫ ω in S, (g ω - est ω) ^ 2 ∂Q - 2 * (∫ ω in S, (est ω - g ω) * Y ω ∂Q - ∫ ω in S, (est ω - g ω) * g ω ∂Q) := by
    have i6 : IntegrableOn (fun ω => (g ω - Y ω) ^ 2 + (g ω - est ω) ^ 2) S Q := (i2.add i3).integrableOn
    have i7 : IntegrableOn (fun ω => 2 * ((est ω - g ω) * Y ω - (est ω - g ω) * g ω)) S Q := ((i4.sub i5).const_mul 2).integrableOn
    rw [← integral_sub i4.integrableOn i5.integrableOn, ← integral_const_mul, ← integral_add i2.integrableOn i3.integrableOn, ← integral_sub i6 i7]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by dsimp only; ring)
  rw [h1, key]; ring

/-- `joint` for a learner with estimates. `Y j t` is `N` times what plan `j` would save in episode `t`, less what is still to be lost on it, `C' j t`. The rule holds only when all its estimates `est j t` are at most 0. `D j` is by how much their squared error, summed over the episodes in which the rule holds, is above the least possible. Then the price of errors is `√(D j / N) / w` for each plan, with `D j` measured under the belief along this rule's own history, not under the truth. -/
theorem learned [IsProbabilityMeasure Q] [IsProbabilityMeasure P] {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {J : Finset ι} {N n : ℕ} (hN : 0 < N) (hn : n ≤ N) {𝓕 : ℕ → MeasurableSpace Ω} (h𝓕 : ∀ t, 𝓕 t ≤ m0) {hold : ℕ → Set Ω} (mh : ∀ t, MeasurableSet[𝓕 t] (hold t)) {lost : ℕ → Ω → ℝ} {floor K : Ω → ℝ} {r C : ι → Ω → ℝ} {C' : ι → ℕ → Ω → ℝ}
    (il : ∀ t, Integrable (lost t) P) (ifl : Integrable floor P) (iK : Integrable K P) (iS : ∀ j t, MemLp (fun ω => max 0 (lost t ω - r j ω)) 2 Q) (iC : ∀ j, Integrable (C j) Q) (iC' : ∀ j t, MemLp (C' j t) 2 Q) (C0 : ∀ j ω, 0 ≤ C j ω) (hC : ∀ j t ω, C' j t ω ≤ C j ω) (floor0 : ∀ ω, 0 ≤ floor ω)
    (paid : ∀ᵐ ω ∂P, ∑ t ∈ range n, (if ω ∈ hold t then 0 else lost t ω) ≤ K ω) (cover : ∀ᵐ ω ∂P, ∀ t, ω ∈ hold t → lost t ω - floor ω ≤ ∑ j ∈ J, max 0 (lost t ω - r j ω))
    {Y est : ι → ℕ → Ω → ℝ} (hY : ∀ j t, Y j t = fun ω => N * max 0 (lost t ω - r j ω) - C' j t ω) (me : ∀ j t, StronglyMeasurable[𝓕 t] (est j t)) (ie : ∀ j t, MemLp (est j t) 2 Q)
    (test : ∀ j ∈ J, ∀ t < n, ∀ ω ∈ hold t, est j t ω ≤ 0) :
    ∑ t ∈ range n, ∫ ω, (lost t ω - floor ω) ∂P ≤ ∫ ω, K ω ∂P + (∑ j ∈ J, (∫ ω, C j ω ∂Q + √((∑ t ∈ range n, (∫ ω in hold t, (est j t ω - Y j t ω) ^ 2 ∂Q - ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - Y j t ω) ^ 2 ∂Q)) / N))) / w := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have iY : ∀ j t, MemLp (Y j t) 2 Q := fun j t => by rw [hY]; exact ((iS j t).const_mul _).sub (iC' j t)
  set d : ι → ℕ → ℝ := fun j t => ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - est j t ω) ^ 2 ∂Q with hd
  have d0 : ∀ j t, 0 ≤ d j t := fun j t => integral_nonneg fun ω => sq_nonneg _
  simp only [fun j t => regress (h𝓕 t) (mh t) (iY j t) (me j t) (ie j t)]
  refine (joint hw hg hN hn (fun t => h𝓕 t _ (mh t)) il ifl iK (fun j t => (iS j t).integrable (by norm_num)) iC C0 floor0 paid cover (e := fun j t => √(d j t)) fun j hj t ht => ?_).trans ?_
  · have mS := h𝓕 t _ (mh t)
    have i1 := (iS j t).integrable (by norm_num : (1 : ENNReal) ≤ 2)
    have i2 := (iC' j t).integrable (by norm_num : (1 : ENNReal) ≤ 2)
    have h1 : N * ∫ ω in hold t, max 0 (lost t ω - r j ω) ∂Q - ∫ ω in hold t, C' j t ω ∂Q = ∫ ω in hold t, (Q[Y j t | 𝓕 t]) ω ∂Q := by
      rw [setIntegral_condExp (h𝓕 t) ((iY j t).integrable (by norm_num)) (mh t), hY, integral_sub (i1.const_mul _).integrableOn i2.integrableOn, integral_const_mul]
    have h2 : ∫ ω in hold t, C' j t ω ∂Q ≤ ∫ ω in hold t, C j ω ∂Q := integral_mono i2.integrableOn (iC j).integrableOn (hC j t)
    -- the mean of the error is at most the root of its mean square
    have ig : MemLp (fun ω => (Q[Y j t | 𝓕 t]) ω - est j t ω) 2 Q := (MemLp.condExp (by norm_num) (iY j t)).sub (ie j t)
    have ih := ig.integrable (by norm_num : (1 : ENNReal) ≤ 2)
    have h3 : ∫ ω in hold t, (Q[Y j t | 𝓕 t]) ω ∂Q ≤ ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - est j t ω) ∂Q :=
      setIntegral_mono_on integrable_condExp.integrableOn ih.integrableOn mS fun ω hω => by linarith [test j hj t ht ω hω]
    have h4 : ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - est j t ω) ∂Q ≤ √(d j t) := by
      refine Real.le_sqrt_of_sq_le ?_
      set z := ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - est j t ω) ∂Q with hz
      have h5 : 0 ≤ ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - est j t ω - z) ^ 2 ∂Q := integral_nonneg fun ω => sq_nonneg _
      have h6 : ∫ ω in hold t, ((Q[Y j t | 𝓕 t]) ω - est j t ω - z) ^ 2 ∂Q = d j t - 2 * z * z + z ^ 2 * Q.real (hold t) := by
        have i3 : IntegrableOn (fun ω => ((Q[Y j t | 𝓕 t]) ω - est j t ω) ^ 2 - 2 * z * ((Q[Y j t | 𝓕 t]) ω - est j t ω)) (hold t) Q := (ig.integrable_sq.sub (ih.const_mul _)).integrableOn
        rw [setIntegral_congr_fun mS (g := fun ω => ((Q[Y j t | 𝓕 t]) ω - est j t ω) ^ 2 - 2 * z * ((Q[Y j t | 𝓕 t]) ω - est j t ω) + z ^ 2) fun ω _ => by dsimp only; ring,
          integral_add i3 (integrable_const _).integrableOn, integral_sub ig.integrable_sq.integrableOn (ih.const_mul _).integrableOn, integral_const_mul, setIntegral_const, smul_eq_mul]
        ring
      have h7 : Q.real (hold t) ≤ 1 := measureReal_le_one
      nlinarith [sq_nonneg z]
    linarith
  · refine add_le_add le_rfl (div_le_div_of_nonneg_right (sum_le_sum fun j _ => add_le_add le_rfl ?_) hw.le)
    have h1 := sum_mul_sq_le_sq_mul_sq (range n) (fun _ => (1 : ℝ)) fun t => √(d j t)
    simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one, Real.sq_sqrt (d0 j _)] at h1
    refine Real.le_sqrt_of_sq_le ?_
    rw [div_pow, div_le_div_iff₀ (by positivity) hN']
    have h2 : (n : ℝ) ≤ N := by exact_mod_cast hn
    have h3 : 0 ≤ ∑ t ∈ range n, d j t := sum_nonneg fun t _ => d0 j t
    calc _ ≤ (n * ∑ t ∈ range n, d j t) * N := mul_le_mul_of_nonneg_right h1 hN'.le
      _ ≤ (N * ∑ t ∈ range n, d j t) * N := by gcongr
      _ = _ := by ring

end Joint

/-! ### What practice loses when practice of anything may change everything -/

/-- **Every step at most once.** If the rule never pays twice for the same step of a plan, its practice loses at most what the plans lose together. That holds if each plan has a saved line of its own, or if a plan that was begun is carried through and is not begun again. -/
lemma once {ι : Type*} {J : Finset ι} {T : ι → ℕ} {c : ι → ℕ → ℝ} (c0 : ∀ j k, 0 ≤ c j k) {X : Finset ℕ} {step : ℕ → ι × ℕ} (inj : Set.InjOn step X) (hX : ∀ t ∈ X, (step t).1 ∈ J ∧ (step t).2 < T (step t).1) :
    ∑ t ∈ X, c (step t).1 (step t).2 ≤ ∑ j ∈ J, ∑ k ∈ range (T j), c j k := by
  have h : ∑ j ∈ J, ∑ k ∈ range (T j), c j k = ∑ p ∈ (J.sigma fun j => range (T j)).map (Equiv.sigmaEquivProd ι ℕ).toEmbedding, c p.1 p.2 := by rw [sum_map, sum_sigma']; rfl
  rw [← sum_image (f := fun p : ι × ℕ => c p.1 p.2) inj, h]
  refine sum_le_sum_of_subset_of_nonneg (fun p hp => ?_) fun p _ _ => c0 _ _
  obtain ⟨t, ht, rfl⟩ := mem_image.1 hp
  exact mem_map.2 ⟨⟨(step t).1, (step t).2⟩, mem_sigma.2 ⟨(hX t ht).1, mem_range.2 (hX t ht).2⟩, rfl⟩

namespace Dropped

/-- Two things to practise, one set of weights. A practice loses 1. Two practices of the same thing in a row bring a state that loses nothing; practice of the other undoes the first. This is what the best saved state loses after the practices `h`, newest first. -/
def held : List Bool → ℕ
  | a :: b :: h => if a = b then 0 else held (b :: h)
  | _ => 1

/-- What rule `r` has practised in `t` episodes. -/
def did (r : List Bool → Bool) : ℕ → List Bool
  | 0 => []
  | t + 1 => r (did r t) :: did r t

/-- **Many beginnings.** What is proved is about `held` alone: some rule holds a state of loss 1 for ever, though two more practices of the same kind would always bring it to 0. The rest is by hand. All is known. In every episode, for ever, the rule makes the first practice of a plan that loses 2 and then nothing any more, so the plan passes the test in any life of more than 2 episodes. The rule never lives by a state that loses less than 1, and so it loses 1 in every episode. The list holds two plans, and either one, carried through, loses 2 in the whole life. -/
theorem dropped : ∃ r : List Bool → Bool, (∀ t, held (did r t) = 1 ∧ held (r (did r t) :: r (did r t) :: did r t) = 0) ∧ ∀ a, held [a, a] = 0 := by
  refine ⟨fun h => !h.headD true, fun t => ⟨?_, by simp [held]⟩, fun a => by simp [held]⟩
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [did]
    cases h : did (fun h => !h.headD true) t with
    | nil => rfl
    | cons b l => rw [h] at ih; rw [held]; simpa using ih

end Dropped

/-! ### Skills with a line each: `main_plain` with estimates -/

section Plain
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {Q P : Measure (∀ i, E i)}

/-- In the first `n` episodes skill `i` is practised, before it has shown its best, where the plan `go` would not. -/
def strays (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (r : List ((I × Bool) × O) → I × Bool) (go : I → List O → Prop) (n : ℕ) (i : I) : Set (∀ i, E i) :=
  {ω | ∃ t < n, r (hist (sees A) r ω t) = (i, true) ∧ (own i (hist (sees A) r ω t)).length < T i ∧ ¬ go i (own i (hist (sees A) r ω t))}

/-- A skill is practised that has shown its best. -/
def Late (T : I → ℕ) (r : List ((I × Bool) × O) → I × Bool) (H : List ((I × Bool) × O)) : Prop := (r H).2 = true ∧ T (r H).1 ≤ (own (r H).1 H).length

/-- What practice loses: for each skill what the plan `go` loses, and the building, once, if the rule ever strays from the plan; and at most `B` for each practice that comes too late. Nothing is asked of the prices. -/
lemma paid (hS : ∀ i, Course (A i) (best i) (T i) (L i)) (r : List ((I × Bool) × O) → I × Bool) (go : I → List O → Prop) (n : ℕ) (ω : ∀ i, E i) :
    ∑ t ∈ range n, (if (r (hist (sees A) r ω t)).2 then lost A best r ω t else 0) ≤
      ∑ i, (spend (A i) (go i) (T i) 0 (ω i) + if ω ∈ strays A T r go n i then L i else 0) + ∑ t ∈ range n, if Late T r (hist (sees A) r ω t) then B else 0 := by
  have at_own : ∀ t i, ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := fun t i => by
    have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  have sums : ∀ t, ∑ s ∈ range t, (if (r (hist (sees A) r ω s)).2 then lost A best r ω s else 0) ≤
      ∑ i, ∑ k ∈ range (min (own i (hist (sees A) r ω t)).length (T i)), (A i).loss k (ω i) + ∑ s ∈ range t, if Late T r (hist (sees A) r ω s) then B else 0 := fun t => by
    induction t with
    | zero => simpa using sum_nonneg fun i (_ : i ∈ univ) => sum_nonneg fun k _ => (A i).loss_nonneg k (ω i)
    | succ t ih =>
      rw [sum_range_succ, sum_range_succ]
      set H := hist (sees A) r ω t with hH
      obtain ⟨j, d, hm⟩ : ∃ j d, r H = (j, d) := ⟨_, _, rfl⟩
      have grow : ∀ i, ∑ k ∈ range (min (own i H).length (T i)), (A i).loss k (ω i) ≤ ∑ k ∈ range (min (own i (hist (sees A) r ω (t + 1))).length (T i)), (A i).loss k (ω i) := fun i =>
        sum_le_sum_of_subset_of_nonneg (range_mono (min_le_min_right _ (by rw [own_next]; split_ifs; exacts [by rw [List.length_cons]; exact Nat.le_succ _, le_rfl]))) fun k _ _ => (A i).loss_nonneg k _
      cases d with
      | false =>
        have h1 := sum_le_sum fun i (_ : i ∈ univ) => grow i
        have h2 : ¬ Late T r H := fun h => by have := h.1; rw [hm] at this; simp at this
        rw [ite_eq_right (by rw [hm]; simp), ite_eq_right h2]; linarith
      | true =>
        have hl : lost A best r ω t = (A j).loss (own j H).length (ω j) := by rw [lost, ← hH, hm, cost]; simp
        rw [ite_eq_left (by rw [hm]), hl]
        by_cases hT : T j ≤ (own j H).length
        · have h1 := sum_le_sum fun i (_ : i ∈ univ) => grow i
          rw [ite_eq_left (show Late T r H from by rw [Late, hm]; exact ⟨rfl, hT⟩)]
          linarith [(A j).loss_le (own j H).length (ω j)]
        · have h1 : ∑ i, ∑ k ∈ range (min (own i H).length (T i)), (A i).loss k (ω i) + (A j).loss (own j H).length (ω j) ≤ ∑ i, ∑ k ∈ range (min (own i (hist (sees A) r ω (t + 1))).length (T i)), (A i).loss k (ω i) := by
            rw [← add_sum_erase _ _ (mem_univ j), ← add_sum_erase _ _ (mem_univ j), add_right_comm]
            refine add_le_add (le_of_eq ?_) (sum_le_sum fun i _ => grow i)
            rw [own_next, ← hH, ite_eq_left hm, List.length_cons, min_eq_left (by omega), min_eq_left (by omega), sum_range_succ]
          rw [ite_eq_right (show ¬ Late T r H from fun h => hT (by have := h.2; rw [hm] at this; exact this))]
          linarith
  refine (sums n).trans (add_le_add (sum_le_sum fun i _ => ?_) le_rfl)
  split_ifs with hs
  · refine le_trans ?_ (le_add_of_nonneg_left (spend_nonneg _ _))
    exact (sum_le_sum_of_subset_of_nonneg (range_mono (min_le_right _ _)) fun k _ _ => (A i).loss_nonneg k _).trans ((hS i).cost _)
  · have h2 : ∀ t ≤ n, ∀ k < min (own i (hist (sees A) r ω t)).length (T i), go i (shown (A i) (ω i) k) := fun t => by
      induction t with
      | zero => exact fun _ k hk => absurd (lt_min_iff.1 hk).1 (Nat.not_lt_zero k)
      | succ t ih =>
        intro ht k hk
        rw [own_next] at hk
        split_ifs at hk with h3
        · rw [List.length_cons] at hk
          obtain ⟨h4, h5⟩ := lt_min_iff.1 hk
          rcases (Nat.lt_succ_iff.1 h4).lt_or_eq with h6 | h6
          · exact ih (by omega) k (lt_min h6 h5)
          · rw [h6, shown_at (at_own t i)]
            by_contra h7
            exact hs ⟨t, by omega, h3, by omega, h7⟩
        · exact ih (by omega) k hk
    rw [add_zero, spend, ← range_eq_Ico]
    refine le_trans (sum_le_sum fun k hk => ?_) (sum_le_sum_of_subset_of_nonneg (range_mono (min_le_right _ _)) fun k _ _ => mul_nonneg ((A i).loss_nonneg k _) (on_mem _ _).1)
    rw [all_on fun l hl => h2 n le_rfl l (by have := mem_range.1 hk; omega), mul_one]

lemma hist_event (r : List ((I × Bool) × O) → I × Bool) (t : ℕ) (X : Set (List ((I × Bool) × O))) : MeasurableSet {ω : ∀ i, E i | hist (sees A) r ω t ∈ X} := by
  let _ : MeasurableSpace (List ((I × Bool) × O)) := ⊤
  exact Price.hist_meas (A := A) (σ := r) t trivial

lemma event_nice {X : Set (∀ i, E i)} (hX : MeasurableSet X) (x : ℝ) : Nice fun ω => if ω ∈ X then x else 0 :=
  ⟨Measurable.ite hX measurable_const measurable_const, |x|, fun ω => by dsimp only; split_ifs; exacts [le_rfl, by rw [abs_zero]; exact abs_nonneg x]⟩

lemma event_int [IsProbabilityMeasure P] {X : Set (∀ i, E i)} (hX : MeasurableSet X) (x : ℝ) : ∫ ω, (if ω ∈ X then x else 0) ∂P = x * P.real X := by
  rw [show (fun ω => if ω ∈ X then x else 0) = X.indicator fun _ => x from rfl, integral_indicator hX, setIntegral_const, smul_eq_mul, mul_comm]

lemma strays_meas (r : List ((I × Bool) × O) → I × Bool) (go : I → List O → Prop) (n : ℕ) (i : I) : MeasurableSet (strays A T r go n i) := by
  have : strays A T r go n i = ⋃ t ∈ Set.Iio n, {ω | hist (sees A) r ω t ∈ {H | r H = (i, true) ∧ (own i H).length < T i ∧ ¬ go i (own i H)}} := by
    ext ω; simp only [strays, Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_Iio, exists_prop]
  rw [this]; exact MeasurableSet.biUnion (Set.to_countable _) fun t _ => hist_event r t _

/-- What practice costs in the mean, for any prices. -/
noncomputable def practice (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (L : I → ℝ) (P : Measure (∀ i, E i)) (r : List ((I × Bool) × O) → I × Bool) (go : I → List O → Prop) (n : ℕ) : ℝ :=
  ∑ i, (∫ ω, spend (A i) (go i) (T i) 0 (ω i) ∂P + L i * P.real (strays A T r go n i)) + B * ∑ t ∈ range n, P.real {ω | Late T r (hist (sees A) r ω t)}

/-- What is still to be lost on skill `j` after `H`, if it is practised to the end. -/
noncomputable def left (A : ∀ i, Skill (E i) O B) (T : I → ℕ) (j : I) (H : List ((I × Bool) × O)) (ω : ∀ i, E i) : ℝ := ∑ k ∈ Ico (own j H).length (T j), (A j).loss k (ω j)

lemma left_nice (j : I) (H : List ((I × Bool) × O)) : Nice (left A T j H) := Nice.sum fun k _ => ⟨(loss_nice (S := A j) k).1.comp (measurable_pi_apply j), (loss_nice (S := A j) k).2.imp fun _ h _ => h _⟩

/-- **The plain rule with estimates.** `y H` is what the best saved state loses. For each skill `j` the learner has a number `est H j` for the mean, by `Q` and given what was seen, of
`N` times what the skill's best saves against `y H`, less what is still to be lost until it is built.
It may practise what it likes. It lives by its best only if no number is above 0. `e H j`: by how much the number is below that mean, where the rule holds.
In `n ≤ N` episodes it loses at most: its practice (`practice`: what the plans `go` lose, `L i` once for each skill on which the rule ever strays from the plan, and what it pays for skills already built); each good skill's building once; and the mean error over the life. -/
theorem plain_rough [IsProbabilityMeasure Q] [IsProbabilityMeasure P] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a : ℝ} (hs : best s [] ≤ a) {w : ℝ} (hw : 0 < w) (hg : ENNReal.ofReal w • P ≤ Q) {N n : ℕ} (hN : 0 < N) (hn : n ≤ N) {y : List ((I × Bool) × O) → ℝ} (hy : ∀ H i, y H ≤ best i (own i H))
    {est e : List ((I × Bool) × O) → I → ℝ} {M : ℝ} (he : ∀ H j, 0 ≤ e H j ∧ e H j ≤ M) {r : List ((I × Bool) × O) → I × Bool} {J : Finset I} (hr : ∀ H, (r H).2 = false → best (r H).1 (own (r H).1 H) = y H ∧ ∀ j ∈ J, est H j ≤ 0) (hJ : ∀ i ∉ J, ∀ᵐ ω ∂P, a ≤ low A best T i ω)
    (off : ∀ H, (r H).2 = false → ∀ j ∈ J, ∫ ω in fit A H, (N * max 0 (y H - low A best T j ω) - left A T j H ω) ∂Q ≤ (est H j + e H j) * Q.real (fit A H)) (go : I → List O → Prop) :
    behind A best P r n ≤ practice A T L P r go n + (∑ j ∈ J, (∫ ω, ∑ k ∈ range (T j), (A j).loss k (ω j) ∂Q + (∑ t ∈ range n, ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, e (hist (sees A) r ω t) j ∂Q) / N)) / w := by
  have : Nonempty I := ⟨s⟩
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have hsa : ∀ h, best s h ≤ a := fun h => by
    induction h with
    | nil => exact hs
    | cons o h ih => exact ((hS s).anti o h).trans ih
  have low0 : ∀ j ω, 0 ≤ low A best T j ω := fun j ω => (Grain.low_mem (hS j) (ω j)).1
  have mh : ∀ t, MeasurableSet {ω : ∀ i, E i | (r (hist (sees A) r ω t)).2 = false} := fun t => hist_event r t {H | (r H).2 = false}
  have nL : ∀ t, Nice fun ω : ∀ i, E i => if Late T r (hist (sees A) r ω t) then B else 0 := fun t => event_nice (X := {ω | hist (sees A) r ω t ∈ {H | Late T r H}}) (hist_event r t _) B
  have nI : ∀ i, Nice fun ω : ∀ i, E i => spend (A i) (go i) (T i) 0 (ω i) + if ω ∈ strays A T r go n i then L i else 0 := fun i => (spent_nice (go i) i).add (event_nice (strays_meas r go n i) _)
  have nl := fun t => lost_nice (A := A) (σ := r) hbest t
  have lm : ∀ t ω, 0 ≤ lost A best r ω t ∧ lost A best r ω t ≤ B := fun t ω => cost_mem (A := A) hbest _ _ ω
  have nS : ∀ j t, Nice fun ω : ∀ i, E i => max 0 (lost A best r ω t - low A best T j ω) := fun j t => by
    have m1 : Measurable (low A best T j) := (shown_meas (S := A j) (best j) (T j)).comp (measurable_pi_apply j)
    exact ⟨measurable_const.max ((nl t).1.sub m1), B, fun ω => by rw [abs_of_nonneg (le_max_left _ _)]; exact max_le ((lm t ω).1.trans (lm t ω).2) (by linarith [(lm t ω).2, low0 j ω])⟩
  have nC : ∀ j, Nice fun ω : ∀ i, E i => ∑ k ∈ range (T j), (A j).loss k (ω j) := fun j => Nice.sum fun k _ => ⟨(loss_nice (S := A j) k).1.comp (measurable_pi_apply j), (loss_nice (S := A j) k).2.imp fun _ h _ => h _⟩
  have key := joint (P := P) (Q := Q) hw hg hN hn (J := J) mh (lost := fun t ω => lost A best r ω t) (floor := floor A) (r := low A best T) (C := fun j ω => ∑ k ∈ range (T j), (A j).loss k (ω j))
    (K := fun ω => ∑ i, (spend (A i) (go i) (T i) 0 (ω i) + if ω ∈ strays A T r go n i then L i else 0) + ∑ t ∈ range n, if Late T r (hist (sees A) r ω t) then B else 0) (e := fun j t => ∫ ω in {ω | (r (hist (sees A) r ω t)).2 = false}, e (hist (sees A) r ω t) j ∂Q)
    (fun t => (nl t).int) floor_nice.int ((Nice.sum fun i _ => nI i).add (Nice.sum fun t _ => nL t)).int (fun j t => (nS j t).int) (fun j => (nC j).int) (fun j ω => sum_nonneg fun k _ => (A j).loss_nonneg k _) (fun ω => le_ciInf fun p => (A p.1).loss_nonneg _ _) ?_ ?_ ?_
  · have h1 : ∫ ω, (∑ i, (spend (A i) (go i) (T i) 0 (ω i) + if ω ∈ strays A T r go n i then L i else 0) + ∑ t ∈ range n, if Late T r (hist (sees A) r ω t) then B else 0) ∂P = practice A T L P r go n := by
      rw [integral_add (Nice.sum fun i _ => nI i).int (Nice.sum fun t _ => nL t).int, integral_finsetSum _ fun i _ => (nI i).int, integral_finsetSum _ fun t _ => (nL t).int, practice, mul_sum]
      congr 1
      · refine sum_congr rfl fun i _ => ?_
        rw [integral_add (spent_nice (go i) i).int (event_nice (strays_meas r go n i) _).int, event_int (strays_meas r go n i)]
      · exact sum_congr rfl fun t _ => event_int (X := {ω | hist (sees A) r ω t ∈ {H | Late T r H}}) (hist_event r t _) B
    rwa [h1] at key
  · refine Filter.Eventually.of_forall fun ω => (le_of_eq (sum_congr rfl fun t _ => ?_)).trans (paid hS r go n ω)
    cases h : (r (hist (sees A) r ω t)).2 <;> simp [h]
  · filter_upwards [ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 (hJ i)] with ω hω t h
    change (r (hist (sees A) r ω t)).2 = false at h
    have h4 : lost A best r ω t = y (hist (sees A) r ω t) := by rw [lost, cost, ite_eq_right (by rw [h]; simp)]; exact (hr _ h).1
    have h0 : ∀ j ∈ J, 0 ≤ max 0 (lost A best r ω t - low A best T j ω) := fun j _ => le_max_left _ _
    rw [sub_le_comm]
    refine le_ciInf fun p => ?_
    have h9 : low A best T p.1 ω ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
    by_cases hp : p.1 ∈ J
    · have h6 := single_le_sum h0 hp
      have h7 := le_max_right 0 (lost A best r ω t - low A best T p.1 ω)
      linarith
    · linarith [hω p.1 hp, sum_nonneg h0, (hy (hist (sees A) r ω t) s).trans (hsa _)]
  · intro j hj t _
    have ne : Nice fun ω : ∀ i, E i => e (hist (sees A) r ω t) j := Price.hist_nice (A := A) (σ := r) (F := fun H _ => e H j) (C := M) t (fun _ => measurable_const) fun H _ => by rw [abs_of_nonneg (he H j).1]; exact (he H j).2
    set Z : Set (∀ i, E i) := {ω | (r (hist (sees A) r ω t)).2 = false}
    -- on the histories in which the rule holds, one by one
    have nZ : ∀ f : (∀ i, E i) → ℝ, Nice f → Nice (Z.indicator f) := fun f hf => ⟨hf.1.indicator (mh t), hf.2.imp fun c hc ω => by
      by_cases h : ω ∈ Z
      · rw [Set.indicator_of_mem h]; exact hc ω
      · rw [Set.indicator_of_notMem h, abs_zero]; exact (abs_nonneg _).trans (hc ω)⟩
    have h1 := over_two (A := A) (σ := r) (Q := Q) (Q' := Q) t ((nZ _ (nC j)).add ((nZ _ ne).sub ((nZ _ (nS j t)).smul N))) (Nice.const 0) fun ω0 => ?_
    · rw [integral_zero, add_zero, integral_add (nZ _ (nC j)).int ((nZ _ ne).sub ((nZ _ (nS j t)).smul N)).int, integral_sub (nZ _ ne).int ((nZ _ (nS j t)).smul N).int, integral_const_mul, integral_indicator (mh t), integral_indicator (mh t), integral_indicator (mh t)] at h1
      linarith
    rw [integral_zero, add_zero]
    set H := hist (sees A) r ω0 t with hH
    have hcell : ∀ ω ∈ fit A H, hist (sees A) r ω t = H := fun ω hω => by
      have : ω ∈ {ω | hist (sees A) r ω t = hist (sees A) r ω0 t} := by rw [cell]; exact hω
      exact this
    by_cases h : (r H).2 = false
    · have hy0 : 0 ≤ y H := (hr H h).1 ▸ (hbest _ _).1
      have hZ : ∀ ω ∈ fit A H, ω ∈ Z := fun ω hω => by change (r (hist (sees A) r ω t)).2 = false; rw [hcell ω hω]; exact h
      have h2 := off H h j hj
      have h3 : ∫ ω in fit A H, (e H j - (N * max 0 (y H - low A best T j ω) - left A T j H ω)) ∂Q ≤ _ := setIntegral_mono_on ((Nice.const _).sub (((low_nice hS hy0 j).smul N).sub (left_nice j H))).int.integrableOn ((nZ _ (nC j)).add ((nZ _ ne).sub ((nZ _ (nS j t)).smul N))).int.integrableOn (fit_meas H) fun ω hω => ?_
      · refine le_trans ?_ h3
        rw [integral_sub (Nice.const _).int.integrableOn (((low_nice hS hy0 j).smul N).sub (left_nice j H)).int.integrableOn, setIntegral_const, smul_eq_mul]
        have h4 := mul_nonpos_of_nonpos_of_nonneg ((hr H h).2 j hj) (measureReal_nonneg (μ := Q) (s := fit A H))
        linarith
      · rw [Set.indicator_of_mem (hZ ω hω), Set.indicator_of_mem (hZ ω hω), Set.indicator_of_mem (hZ ω hω), hcell ω hω, show lost A best r ω t = y H by rw [lost, hcell ω hω, cost, ite_eq_right (by rw [h]; simp)]; exact (hr _ h).1]
        have h5 : left A T j H ω ≤ ∑ k ∈ range (T j), (A j).loss k (ω j) := sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (mem_Ico.1 hk).2) fun k _ _ => (A j).loss_nonneg k _
        linarith
    · refine le_of_eq ((setIntegral_congr_fun (fit_meas H) (g := fun _ => (0 : ℝ)) fun ω hω => ?_).trans (by simp)).symm
      have hZ : ω ∉ Z := fun h' => h (by have h'' : (r (hist (sees A) r ω t)).2 = false := h'; rwa [hcell ω hω] at h'')
      simp only [Set.indicator_of_notMem hZ]; ring

/-- The hypotheses `hy`, `hr` and `off` of `plain_rough` can be met, for every belief and every set `J` of good skills, by a rule that knows `J` (all of them at once, by a rule that is not told: `plain_rough_coins` in `review/rough/Instance.lean`): with the exact means for estimates there is a rule, and no error. -/
theorem exact_exists [Nonempty I] [IsFiniteMeasure Q] (N : ℕ) (J : Finset I) : ∃ (y : List ((I × Bool) × O) → ℝ) (est : List ((I × Bool) × O) → I → ℝ) (r : List ((I × Bool) × O) → I × Bool), (∀ H i, y H ≤ best i (own i H)) ∧
    (∀ H, (r H).2 = true → 0 < est H (r H).1) ∧ (∀ H, (r H).2 = false → best (r H).1 (own (r H).1 H) = y H ∧ ∀ j ∈ J, est H j ≤ 0) ∧
    ∀ H, ∀ j, ∫ ω in fit A H, (N * max 0 (y H - low A best T j ω) - left A T j H ω) ∂Q = est H j * Q.real (fit A H) := by
  choose m hm using fun H : List ((I × Bool) × O) => Finite.exists_min fun i => best i (own i H)
  set y : List ((I × Bool) × O) → ℝ := fun H => best (m H) (own (m H) H)
  set est : List ((I × Bool) × O) → I → ℝ := fun H j => (∫ ω in fit A H, (N * max 0 (y H - low A best T j ω) - left A T j H ω) ∂Q) / Q.real (fit A H)
  refine ⟨y, est, fun H => if h : ∃ j ∈ J, 0 < est H j then (h.choose, true) else (m H, false), hm, fun H h => ?_, fun H h => ?_, fun H j => ?_⟩
  · beta_reduce at h ⊢
    by_cases h1 : ∃ j ∈ J, 0 < est H j
    · rw [dite_eq_left h1]; exact h1.choose_spec.2
    · rw [dite_eq_right h1] at h; exact absurd h (by simp)
  · beta_reduce at h ⊢
    by_cases h1 : ∃ j ∈ J, 0 < est H j
    · rw [dite_eq_left h1] at h; exact absurd h (by simp)
    · rw [dite_eq_right h1]; exact ⟨rfl, fun j hj => not_lt.1 fun h2 => h1 ⟨j, hj, h2⟩⟩
  · by_cases hz : Q.real (fit A H) = 0
    · rw [hz, mul_zero, setIntegral_measure_zero _ ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 hz)]
    · exact (div_mul_cancel₀ _ hz).symm

/-- **What the rule's own life cannot show.** The course of skill `j` in one world is changed for any other. As long as the rule does not practise `j`, it sees the same and does the same. If nothing else comes below `a`, each episode then loses at least `a - y` against the best of the changed world, `y` any loss that `j` can come to there. So nothing computed from this life, a training loss or any other, tells the one world from the other. That is all that is proved; it says nothing about estimates, which are the same number in both worlds. -/
theorem unseen (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {r : List ((I × Bool) × O) → I × Bool} {ω ω' : ∀ i, E i} {j : I} (hω : ∀ i ≠ j, ω' i = ω i) {n : ℕ} (hj : ∀ t < n, r (hist (sees A) r ω t) ≠ (j, true)) :
    (∀ t ≤ n, hist (sees A) r ω' t = hist (sees A) r ω t) ∧ ∀ (a : ℝ) (k : ℕ), (∀ i ≠ j, ∀ k, a ≤ (A i).loss k (ω i)) → a ≤ best j [] → n * (a - (A j).loss k (ω' j)) ≤ ∑ t ∈ range n, (lost A best r ω' t - floor A ω') := by
  have h1 : ∀ t ≤ n, hist (sees A) r ω' t = hist (sees A) r ω t := fun t => by
    induction t with
    | zero => exact fun _ => rfl
    | succ t ih =>
      intro ht
      have h2 := hj t (by omega)
      rw [hist, hist, ih (by omega)]
      obtain ⟨i, d, hm⟩ : ∃ i d, r (hist (sees A) r ω t) = (i, d) := ⟨_, _, rfl⟩
      rw [hm] at h2 ⊢
      congr 2
      cases d with
      | false => rfl
      | true => have h3 : i ≠ j := fun h => h2 (by rw [h]); simp only [sees, ite_true]; rw [hω i h3]
  refine ⟨h1, fun a k hothers hbj => ?_⟩
  have none : ∀ t ≤ n, own j (hist (sees A) r ω t) = [] := fun t => by
    induction t with
    | zero => exact fun _ => rfl
    | succ t ih => intro ht; rw [own_next, ite_eq_right (hj t (by omega))]; exact ih (by omega)
  rw [show n * (a - (A j).loss k (ω' j)) = ∑ _t ∈ range n, (a - (A j).loss k (ω' j)) by rw [sum_const, card_range, nsmul_eq_mul]]
  refine sum_le_sum fun t ht => ?_
  have ht' := mem_range.1 ht
  have h2 : floor A ω' ≤ (A j).loss k (ω' j) := ciInf_le ⟨0, by rintro _ ⟨p, rfl⟩; exact (A _).loss_nonneg _ _⟩ (j, k)
  have h3 : a ≤ lost A best r ω' t := by
    rw [lost, h1 t ht'.le, cost]
    set H := hist (sees A) r ω t with hH
    by_cases hd : (r H).2 = true
    · have h4 : (r H).1 ≠ j := fun h => hj t ht' (by rw [← hH]; exact Prod.ext h hd)
      rw [ite_eq_left hd, hω _ h4]; exact hothers _ h4 _
    · rw [ite_eq_right hd]
      by_cases h4 : (r H).1 = j
      · rw [h4, none t ht'.le]; exact hbj
      · have h5 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
        rw [cell] at h5
        exact (hS _).real _ _ (h5 _ (Set.mem_univ _)) a (hbj.trans ((hS j).mem []).2) (hothers _ h4)
  linarith

end Plain
end Rough
end Main
end Practice
end Bamdp

#print axioms Bamdp.Practice.Main.Rough.joint
#print axioms Bamdp.Practice.Main.Rough.regress
#print axioms Bamdp.Practice.Main.Rough.learned
#print axioms Bamdp.Practice.Main.Rough.once
#print axioms Bamdp.Practice.Main.Rough.Dropped.dropped
#print axioms Bamdp.Practice.Main.Rough.plain_rough
#print axioms Bamdp.Practice.Main.Rough.exact_exists
#print axioms Bamdp.Practice.Main.Rough.unseen
