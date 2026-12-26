import BamdpScales
import Mathlib.Probability.Kernel.Composition.IntegralCompProd
import Mathlib.Probability.Kernel.MeasurableIntegral
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# One rule that climbs, valleys and falls included

The setting is that of `BamdpWholeLife`: one policy, one stream of acts. `l` is what an act cost, as the memory counts it, at most `b`: how much further the thing in hand has sunk below the present way, and a price for the act itself. `now` is what the thing in hand has cost since it was begun, plus `b`; `was` is the same one act before.

**The rule.** Go on with chance `was / now`, else begin something new. No scale, no steps, no chance `p` is in it. An act that costs nothing never ends a try. A new thing gets to the depth `x` with chance `b / x`.

* `climb`: let the learner be at step `k`; what it begins there leads to the next step with chance `p k`, but only through a loss of up to `W k` (`Ladder`). Then all that is spent before the top is in the mean at most `cost = (1 + log (N + 1)) ∑ W k / p k`, for all `W`, `p` and `K` at once. If it falls, to anywhere below, with a chance of at most `φ` for each unit spent, it is `cost / (1 - φ cost)`: falling at most doubles the cost as long as less than half a fall is to be expected on the whole way up.
* `leash`: go on with a chance that falls with the loss at a fixed rate `β`, and the depth `x` is reached with chance `exp (-β x)`, up to a factor linear in the life. So "keep on, the more so the better it pays" fails in a valley unless `1 / β` is about its depth. The rule above is the same with `β` one over all that was lost so far.
* `log_needed`: a rule that holds each new thing by one and the same law can't do without the logarithm, if the depth is only known to lie between `a` and `c`: the factor is at least `log (c / a)`.

What it does not say.
* `cost` is a mean over the law of what is begun, and useless where it is longer than the life.
* What has been spent is counted, not what the top would have paid meanwhile. With a price `e` for each act the number of acts before the top is at most the bound over `e`.
* `hope` in `Ladder` is any lower bound of the chance that what is in hand climbs if held; that the true chance is one is by hand. `BamdpGrowth.gets` is an instance with one step, in any world. No instance with several steps and falls is written out.
* `log_needed` is about rules that treat each try alike. One who knows `p` can hold longer and longer and needs no logarithm (by hand); with neither known it is needed in general (Luby, Sinclair and Zuckerman 1993, by name).
* `cost / (1 - φ cost)` is an upper bound. That a ladder has a ceiling where a fall comes sooner than the next step is by hand.
* Not new: restarts with a scale-free law are Luby's, and the proof is a potential.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Climb
universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q : World Θ S A O} {π : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)]

/-! ### The rule -/

open Classical in
/-- What the thing in hand has cost since it was begun, and `b` more. `On t` are the acts that go on with it; any other act begins something. `l t` is what the last act added to the cost, as the memory sees it. -/
noncomputable def now (On : ∀ t, Set (Past S A O t × A)) (b : ℝ) (l : ∀ t, Past S A O (t + 1) → ℝ) : ∀ t, Past S A O t → ℝ
  | 0, _ => b
  | t + 1, h => (if (h.1, h.2.1) ∈ On t then now On b l t h.1 else b) + l t h

open Classical in
/-- The same, one act before. -/
noncomputable def was (On : ∀ t, Set (Past S A O t × A)) (b : ℝ) (l : ∀ t, Past S A O (t + 1) → ℝ) : ∀ t, Past S A O t → ℝ
  | 0, _ => 0
  | t + 1, h => if (h.1, h.2.1) ∈ On t then now On b l t h.1 else b

/-- **The rule.** Go on with the chance (what it had cost) / (what it has cost now). -/
def Rule (π : Policy S A O) (On : ∀ t, Set (Past S A O t × A)) (b : ℝ) (l : ∀ t, Past S A O (t + 1) → ℝ) : Prop :=
  ∀ t h, (π t h).real {a | (h, a) ∈ On t} = was On b l t h / now On b l t h

variable {On : ∀ t, Set (Past S A O t × A)} {b : ℝ} {l : ∀ t, Past S A O (t + 1) → ℝ}

lemma was_now (hb : 0 < b) (hl : ∀ t h, 0 ≤ l t h ∧ l t h ≤ b) : ∀ t h, 0 ≤ was On b l t h ∧ was On b l t h ≤ now On b l t h ∧ b ≤ now On b l t h ∧ now On b l t h ≤ (t + 1) * b
  | 0, h => by simp [was, now, hb.le]
  | t + 1, h => by
    obtain ⟨h1, h2, h3, h4⟩ := was_now hb hl t h.1
    have h5 := hl t h
    have h6 : (0:ℝ) ≤ t * b := by positivity
    rw [was, now]; push_cast
    split_ifs
    · exact ⟨by linarith, by linarith, by linarith, by linarith⟩
    · exact ⟨hb.le, by linarith, by linarith, by linarith⟩

lemma was_now_meas (hOn : ∀ t, MeasurableSet (On t)) (ml : ∀ t, Measurable (l t)) : ∀ t, Measurable (was On b l t) ∧ Measurable (now On b l t)
  | 0 => ⟨measurable_const, measurable_const⟩
  | t + 1 => by
    have h1 : Measurable fun h : Past S A O (t + 1) => was On b l (t + 1) h :=
      Measurable.ite ((hOn t).preimage (act_meas t)) ((was_now_meas hOn ml t).2.comp (past_meas t)) measurable_const
    exact ⟨h1, h1.add (ml t)⟩

/-! ### One act -/

/-- What it may still cost to hold on, before the act. -/
noncomputable def rest (C b x : ℝ) : ℝ := x * Real.log (C / x) + b

lemma rest_step {C b x d : ℝ} (hb : 0 < b) (hx : b ≤ x) (hd : 0 ≤ d) (hdb : d ≤ b) (hC : x + d ≤ C) : x / (x + d) * rest C b (x + d) + d ≤ rest C b x := by
  have x0 : 0 < x := hb.trans_le hx
  have y0 : 0 < x + d := by linarith
  have C0 : 0 < C := y0.trans_le hC
  have h1 := Real.le_log_one_add_of_nonneg (div_nonneg hd x0.le)
  have h2 : Real.log (C / x) = Real.log (C / (x + d)) + Real.log (1 + d / x) := by
    rw [← Real.log_mul (by positivity) (by positivity)]; congr 1; field_simp
  have h3 : 2 * (d / x) / (d / x + 2) = 2 * d / (d + 2 * x) := by field_simp
  rw [h3] at h1
  have h4 : d ≤ x * (2 * d / (d + 2 * x)) + b * (d / (x + d)) := by
    rw [← sub_nonneg]
    have : x * (2 * d / (d + 2 * x)) + b * (d / (x + d)) - d = d * ((b - d) * (2 * x + d) + d * x) / ((d + 2 * x) * (x + d)) := by field_simp; ring
    rw [this]
    have := sub_nonneg.2 hdb
    positivity
  have h5 : x * (2 * d / (d + 2 * x)) ≤ x * Real.log (1 + d / x) := mul_le_mul_of_nonneg_left h1 x0.le
  have h6 : x / (x + d) * rest C b (x + d) = x * Real.log (C / (x + d)) + b - b * (d / (x + d)) := by rw [rest]; field_simp; ring
  rw [h6, rest, h2]; linarith

lemma rest_nonneg {C b x : ℝ} (hb : 0 < b) (hx : b ≤ x) (hC : x ≤ C) : 0 ≤ rest C b x := by
  have x0 : 0 < x := hb.trans_le hx
  have := Real.log_nonneg ((one_le_div x0).2 hC)
  rw [rest]; positivity

/-- What the steps `k ≤ i < K` cost in all. -/
noncomputable def left (D : ℕ → ℝ) (K k : ℕ) : ℝ := ∑ i ∈ Finset.Ico k K, D i

lemma left_step {D : ℕ → ℝ} {K k : ℕ} (h : k < K) : left D K k = D k + left D K (k + 1) := Finset.sum_eq_sum_Ico_succ_bot h _

lemma left_anti {D : ℕ → ℝ} (hD : ∀ k, 0 ≤ D k) {K i j : ℕ} (h : i ≤ j) : left D K j ≤ left D K i :=
  Finset.sum_le_sum_of_subset_of_nonneg (Finset.Ico_subset_Ico_left h) fun _ _ _ => hD _

lemma left_nonneg {D : ℕ → ℝ} (hD : ∀ k, 0 ≤ D k) (K k : ℕ) : 0 ≤ left D K k := Finset.sum_nonneg fun _ _ => hD _

/-- What is still to be spent: at step `k`, with `m` staked of `n`, and the chance `g` that what is in hand gets there if held. -/
noncomputable def ahead (D W : ℕ → ℝ) (K : ℕ) (w C b : ℝ) (k : ℕ) (m n g : ℝ) : ℝ :=
  if k < K then left D K k + m / n * (w * rest C b n - D k * min 1 (n / W k) * g) else 0

lemma ahead_act {D W : ℕ → ℝ} {K : ℕ} {w C b : ℝ} (hb : 0 < b) (hD : ∀ k, 0 ≤ D k) (hW : ∀ k, 0 < W k) (hw : 0 ≤ w) {k k' : ℕ} {x d g : ℝ} (hk : k < K)
    (hx : b ≤ x) (hd : 0 ≤ d) (hdb : d ≤ b) (hC : x + d ≤ C) (hg : 0 ≤ g) (hgW : k' < K → g ≠ 0 → x + d ≤ W k') :
    ahead D W K w C b k' x (x + d) g + w * d ≤ left D K k + w * rest C b x - D k * min 1 (x / W k) * (if k < k' then 1 else if k = k' then g else 0) + left D K 0 * (if k' < k then 1 else 0) := by
  have x0 : 0 < x := hb.trans_le hx
  have y0 : 0 < x + d := by linarith
  have h1 := mul_le_mul_of_nonneg_left (rest_step hb hx hd hdb hC) hw
  have h2 := rest_nonneg hb (show b ≤ x + d by linarith) hC
  have h3 : min 1 (x / W k) ≤ 1 := min_le_left _ _
  have h4 : 0 ≤ min 1 (x / W k) := le_min zero_le_one (div_nonneg x0.le (hW k).le)
  have h5 := mul_le_mul_of_nonneg_left h3 (hD k)
  have h6 := left_step (D := D) hk
  have h7 := left_nonneg hD K
  have h8 : 0 ≤ w * (x / (x + d) * rest C b (x + d)) := by positivity
  rcases lt_trichotomy k k' with h | h | h
  · rw [ite_eq_left h, ite_eq_right (by omega : ¬k' < k)]
    by_cases hK : k' < K
    · rw [ahead, ite_eq_left hK]
      have h9 := left_anti hD (K := K) (Nat.succ_le_of_lt h)
      have h10 : 0 ≤ x / (x + d) * (D k' * min 1 ((x + d) / W k') * g) := by
        have := hD k'; have := hW k'; positivity
      simp only [Nat.succ_eq_add_one] at h9
      nlinarith
    · rw [ahead, ite_eq_right hK]; nlinarith [h7 (k + 1)]
  · subst h
    rw [ite_eq_right (lt_irrefl k), ite_eq_left rfl, ite_eq_right (lt_irrefl k), ahead, ite_eq_left hk]
    have h9 : min 1 (x / W k) * g = x / (x + d) * (min 1 ((x + d) / W k) * g) := by
      rcases eq_or_ne g 0 with rfl | h0
      · simp
      · have h10 := hgW hk h0
        have := hW k
        rw [min_eq_right ((div_le_one this).2 h10), min_eq_right ((div_le_one this).2 (by linarith))]
        field_simp
    have h10 : D k * min 1 (x / W k) * g = x / (x + d) * (D k * min 1 ((x + d) / W k) * g) := by rw [mul_assoc, h9]; ring
    rw [h10]; nlinarith
  · have hK : k' < K := h.trans hk
    rw [ite_eq_right (by omega : ¬k < k'), ite_eq_right (by omega : ¬k = k'), ite_eq_left h, ahead, ite_eq_left hK]
    have h9 := left_anti hD (K := K) (Nat.zero_le k')
    have h10 : 0 ≤ x / (x + d) * (D k' * min 1 ((x + d) / W k') * g) := by
      have := hD k'; have := hW k'; positivity
    have h11 := h7 k
    nlinarith

/-! ### The life -/

/-- One act more, for bounded functions. -/
lemma int_succ {t : ℕ} {f : Θ × Past S A O (t + 1) → ℝ} (hf : Measurable f) {B : ℝ} (hB : ∀ x, |f x| ≤ B) :
    ∫ x, f x ∂life μ q π (t + 1) = ∫ x, ∫ a, ∫ o, f (x.1, (x.2, (a, o))) ∂q t (x, a) ∂π t x.2 ∂life μ q π t := by
  have h1 : Measurable fun y => f (join t y) := hf.comp (join_meas t)
  have hP := life_prob (μ := μ) (q := q) (π := π) t
  rw [life, integral_map (join_meas t).aemeasurable hf.aestronglyMeasurable, Measure.integral_compProd (Integrable.of_bound h1.aestronglyMeasurable B (Filter.Eventually.of_forall fun y => hB _))]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  beta_reduce
  rw [next, ProbabilityTheory.integral_compProd (f := fun y => f (join t (x, y))) (Integrable.of_bound (h1.comp measurable_prodMk_left).aestronglyMeasurable B (Filter.Eventually.of_forall fun y => hB _)), Kernel.comap_apply]
  rfl

lemma int_acts {t : ℕ} (x : Θ × Past S A O t) {f : A × O → ℝ} (hf : Measurable f) : Measurable fun a => ∫ o, f (a, o) ∂q t (x, a) := by
  have := (MeasureTheory.StronglyMeasurable.integral_kernel_prod_right' hf.stronglyMeasurable (κ := (q t).comap (fun a : A => (x, a)) measurable_prodMk_left)).measurable
  simpa only [Kernel.comap_apply] using this

/-- Go on with the chance of `E`, begin anew otherwise. -/
lemma split {ν : Measure A} [IsProbabilityMeasure ν] {κ : Kernel A O} [IsMarkovKernel κ] {E : Set A} (hE : MeasurableSet E) {F d I n : A × O → ℝ}
    (mF : Measurable F) (md : Measurable d) (mI : Measurable I) (mn : Measurable n) {B : ℝ} (bF : ∀ y, |F y| ≤ B) (bd : ∀ y, |d y| ≤ B) (bI : ∀ y, |I y| ≤ B) (bn : ∀ y, |n y| ≤ B)
    {R₁ R₀ H₁ H₀ s φ g p : ℝ} (hH₁ : 0 ≤ H₁) (hH₀ : 0 ≤ H₀) (hs : 0 ≤ s)
    (h1 : ∀ a ∈ E, ∀ o, F (a, o) ≤ R₁ - H₁ * I (a, o) + s * n (a, o)) (h0 : ∀ a ∉ E, ∀ o, F (a, o) ≤ R₀ - H₀ * I (a, o) + s * n (a, o))
    (keep : ∀ a ∈ E, g ≤ ∫ o, I (a, o) ∂κ a) (fresh : p * ν.real Eᶜ ≤ ∫ a in Eᶜ, ∫ o, I (a, o) ∂κ a ∂ν) (fall : ∀ a, ∫ o, n (a, o) ∂κ a ≤ φ * ∫ o, d (a, o) ∂κ a) :
    ∫ a, ∫ o, (F (a, o) - s * φ * d (a, o)) ∂κ a ∂ν ≤ ν.real E * (R₁ - H₁ * g) + ν.real Eᶜ * (R₀ - H₀ * p) := by
  have i : ∀ {f : A × O → ℝ}, Measurable f → (∀ y, |f y| ≤ B) → ∀ a, Integrable (fun o => f (a, o)) (κ a) := fun mf bf a =>
    Integrable.of_bound (mf.comp measurable_prodMk_left).aestronglyMeasurable B (Filter.Eventually.of_forall fun o => bf _)
  have m : ∀ {f : A × O → ℝ}, Measurable f → Measurable fun a => ∫ o, f (a, o) ∂κ a := fun mf =>
    (MeasureTheory.StronglyMeasurable.integral_kernel_prod_right' mf.stronglyMeasurable (κ := κ)).measurable
  have c : ∀ {f : A × O → ℝ}, (∀ y, |f y| ≤ B) → ∀ a, |∫ o, f (a, o) ∂κ a| ≤ B := fun bf a => by
    have := norm_integral_le_of_norm_le_const (μ := κ a) (Filter.Eventually.of_forall fun o => (Real.norm_eq_abs _).trans_le (bf (a, o)))
    simpa using this
  have j : ∀ {f : A × O → ℝ}, Measurable f → (∀ y, |f y| ≤ B) → Integrable (fun a => ∫ o, f (a, o) ∂κ a) ν := fun mf bf =>
    Integrable.of_bound (m mf).aestronglyMeasurable B (Filter.Eventually.of_forall fun a => c bf a)
  have one : ∀ {R H : ℝ} a, (∀ o, F (a, o) ≤ R - H * I (a, o) + s * n (a, o)) → ∫ o, (F (a, o) - s * φ * d (a, o)) ∂κ a ≤ R - H * ∫ o, I (a, o) ∂κ a := fun {R H} a h => by
    have e1 : ∫ o, (F (a, o) - s * φ * d (a, o)) ∂κ a = ∫ o, F (a, o) ∂κ a - s * φ * ∫ o, d (a, o) ∂κ a := by
      rw [integral_sub (i mF bF a) ((i md bd a).const_mul _), integral_const_mul]
    have e2 : ∫ o, (R - H * I (a, o) + s * n (a, o)) ∂κ a = R - H * ∫ o, I (a, o) ∂κ a + s * ∫ o, n (a, o) ∂κ a := by
      rw [integral_add (f := fun o => R - H * I (a, o)) (g := fun o => s * n (a, o)) ((integrable_const _).sub ((i mI bI a).const_mul _)) ((i mn bn a).const_mul _), integral_sub (integrable_const _) ((i mI bI a).const_mul _), integral_const_mul, integral_const_mul]; simp
    have e3 := integral_mono (i mF bF a) (((integrable_const R).sub ((i mI bI a).const_mul H)).add ((i mn bn a).const_mul s)) h
    have e4 := mul_le_mul_of_nonneg_left (fall a) hs
    simp only [Pi.add_apply, Pi.sub_apply] at e3
    rw [e2] at e3
    rw [e1]; linarith
  have jG : Integrable (fun a => ∫ o, (F (a, o) - s * φ * d (a, o)) ∂κ a) ν := by
    refine ((j mF bF).sub ((j md bd).const_mul (s * φ))).congr (Filter.Eventually.of_forall fun a => ?_)
    simp only [Pi.sub_apply]
    rw [integral_sub (i mF bF a) ((i md bd a).const_mul _), integral_const_mul]
  rw [← integral_add_compl hE jG]
  refine add_le_add ?_ ?_
  · calc _ ≤ ∫ _ in E, (R₁ - H₁ * g) ∂ν := setIntegral_mono_on jG.integrableOn (integrable_const _).integrableOn hE fun a ha => (one a (h1 a ha)).trans (by linarith [mul_le_mul_of_nonneg_left (keep a ha) hH₁])
      _ = _ := by rw [setIntegral_const, smul_eq_mul]
  · calc _ ≤ ∫ a in Eᶜ, (R₀ - H₀ * ∫ o, I (a, o) ∂κ a) ∂ν := setIntegral_mono_on jG.integrableOn ((integrable_const _).sub ((j mI bI).const_mul _)).integrableOn hE.compl fun a ha => one a (h0 a ha)
      _ = ν.real Eᶜ * R₀ - H₀ * ∫ a in Eᶜ, ∫ o, I (a, o) ∂κ a ∂ν := by
        rw [integral_sub (integrable_const _).integrableOn ((j mI bI).const_mul _).integrableOn, setIntegral_const, integral_const_mul, smul_eq_mul]
      _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_left fresh hH₀]

/-- What an act leaves of the hope: all of it is met if it climbs, none is left if it falls. -/
noncomputable def met (st : ∀ t, Θ × Past S A O t → ℕ) (hope : ∀ t, Θ × Past S A O t → ℝ) (t : ℕ) (x : Θ × Past S A O t) (y : A × O) : ℝ :=
  if st t x < st (t + 1) (x.1, (x.2, y)) then 1 else if st t x = st (t + 1) (x.1, (x.2, y)) then hope (t + 1) (x.1, (x.2, y)) else 0

/-- **A ladder.** `st` is how far the learner is in this world, `hope` the chance that what it has in hand will climb, if it is held on to. The learner knows neither, nor `K`, `W`, `p`, `φ`. -/
structure Ladder (q : World Θ S A O) (π : Policy S A O) (On : ∀ t, Set (Past S A O t × A)) (b : ℝ) (l : ∀ t, Past S A O (t + 1) → ℝ)
    (st : ∀ t, Θ × Past S A O t → ℕ) (hope : ∀ t, Θ × Past S A O t → ℝ) (K : ℕ) (W p : ℕ → ℝ) (φ : ℝ) : Prop where
  mst : ∀ t, Measurable (st t)
  mhope : ∀ t, Measurable (hope t)
  hope0 : ∀ t x, 0 ≤ hope t x
  hope1 : ∀ t x, hope t x ≤ 1
  /-- The valley: who has hope has not lost more than `W`. -/
  valley : ∀ t x, st t x < K → hope t x ≠ 0 → now On b l t x.2 ≤ W (st t x)
  /-- Held on to, the hope is met with its chance. -/
  held : ∀ t x, st t x < K → ∀ a, (x.2, a) ∈ On t → hope t x ≤ ∫ o, met st hope t x (a, o) ∂q t (x, a)
  /-- What is begun has hope `p`. -/
  begun : ∀ t x, st t x < K → p (st t x) * (π t x.2).real {a | (x.2, a) ∈ On t}ᶜ ≤ ∫ a in {a | (x.2, a) ∈ On t}ᶜ, ∫ o, met st hope t x (a, o) ∂q t (x, a) ∂π t x.2
  /-- It falls, to anywhere below, with a chance of at most `φ` for each unit spent. -/
  fall : ∀ t x, st t x < K → ∀ a, ∫ o, (if st (t + 1) (x.1, (x.2, (a, o))) < st t x then 1 else 0) ∂q t (x, a) ≤ φ * ∫ o, l t (x.2, (a, o)) ∂q t (x, a)
  /-- Counted until the top is reached. -/
  top : ∀ t x a o, K ≤ st t x → K ≤ st (t + 1) (x.1, (x.2, (a, o)))

/-- What the ladder costs if nothing falls. -/
noncomputable def cost (W p : ℕ → ℝ) (K N : ℕ) : ℝ := (1 + Real.log (N + 1)) * ∑ k ∈ Finset.range K, W k / p k

lemma ahead_meas (D W : ℕ → ℝ) (K : ℕ) (w C b : ℝ) : Measurable fun y : ℕ × (ℝ × ℝ × ℝ) => ahead D W K w C b y.1 y.2.1 y.2.2.1 y.2.2.2 := by
  refine measurable_from_prod_countable_right fun k => ?_
  by_cases hk : k < K
  · simp only [ahead, rest, ite_eq_left hk]
    fun_prop
  · simp only [ahead, ite_eq_right hk]; exact measurable_const

lemma ahead_bd {D W : ℕ → ℝ} {K : ℕ} {w C b : ℝ} (hb : 0 < b) (hD : ∀ k, 0 ≤ D k) (hW : ∀ k, 0 < W k) (hw : 0 ≤ w) {k : ℕ} {m n g : ℝ} (hm : 0 ≤ m) (hmn : m ≤ n) (hn : b ≤ n) (hC : n ≤ C) (hg : 0 ≤ g) (hg1 : g ≤ 1) :
    0 ≤ ahead D W K w C b k m n g ∧ ahead D W K w C b k m n g ≤ left D K 0 + w * (C + b) := by
  have n0 : 0 < n := hb.trans_le hn
  have C0 : 0 < C := n0.trans_le hC
  have h7 := left_nonneg hD K
  have h8 := rest_nonneg hb hn hC
  by_cases hk : k < K
  swap
  · rw [ahead, ite_eq_right hk]
    exact ⟨le_rfl, by have := h7 0; positivity⟩
  rw [ahead, ite_eq_left hk]
  have h1 : m / n ≤ 1 := (div_le_one n0).2 hmn
  have h2 : 0 ≤ m / n := by positivity
  have h3 : 0 ≤ min 1 (n / W k) := le_min zero_le_one (div_nonneg n0.le (hW k).le)
  have h4 : D k * min 1 (n / W k) * g ≤ D k := by
    calc _ ≤ D k * 1 * 1 := by have := hD k; gcongr; exact min_le_left _ _
      _ = _ := by ring
  have h5 : 0 ≤ D k * min 1 (n / W k) * g := by have := hD k; positivity
  have h6 := left_step (D := D) hk
  have h9 := left_anti hD (K := K) (Nat.zero_le k)
  have h10 : rest C b n ≤ C + b := by
    have := mul_le_mul_of_nonneg_left (Real.log_le_self (div_nonneg C0.le n0.le)) n0.le
    rw [mul_div_cancel₀ _ n0.ne'] at this
    rw [rest]; linarith
  have h11 := mul_le_mul_of_nonneg_left h10 hw
  have h12 : 0 ≤ w * rest C b n := mul_nonneg hw h8
  constructor
  · nlinarith [h7 (k + 1), mul_le_mul_of_nonneg_left h4 h2, mul_nonneg h2 h12, mul_le_mul_of_nonneg_right h1 (hD k)]
  · nlinarith [mul_nonneg h2 h5, mul_le_mul_of_nonneg_right h1 h12]

/-- **The rule climbs any ladder.** Pay is lost in valleys as deep as `W k` and only the chance `p k` of what is begun leads through. The rule knows none of it. For a life of 1,000 acts and `p` = .03 this is empty once the `W k` add up to about 4. In the mean, all that is spent before the top is `cost`, a logarithm of the life times `∑ W k / p k`; with falls, over `1 - φ * cost`. -/
theorem climb (hOn : ∀ t, MeasurableSet (On t)) (hb : 0 < b) (ml : ∀ t, Measurable (l t)) (hl : ∀ t h, 0 ≤ l t h ∧ l t h ≤ b) (rule : Rule π On b l)
    {st : ∀ t, Θ × Past S A O t → ℕ} {hope : ∀ t, Θ × Past S A O t → ℝ} {K : ℕ} {W p : ℕ → ℝ} {φ : ℝ} (L : Ladder q π On b l st hope K W p φ)
    (hW : ∀ k, b ≤ W k) (hp : ∀ k, 0 < p k) (hφ : 0 ≤ φ) (N : ℕ) (few : φ * cost W p K N < 1) :
    ∑ t ∈ Finset.range N, ∫ x, (if st t (x.1, x.2.1) < K then l t x.2 else 0) ∂life μ q π (t + 1) ≤ cost W p K N / (1 - φ * cost W p K N) := by
  set B := cost W p K N with hB
  have hlog : 0 ≤ Real.log (N + 1) := Real.log_nonneg (by have := N.cast_nonneg (α := ℝ); linarith)
  have hW0 : ∀ k, 0 < W k := fun k => hb.trans_le (hW k)
  have hB0 : 0 ≤ B := by
    rw [hB, cost]; exact mul_nonneg (by linarith) (Finset.sum_nonneg fun k _ => (div_pos (hW0 k) (hp k)).le)
  have h1B : 0 < 1 - φ * B := by linarith
  set w := 1 / (1 - φ * B) with hw
  have w0 : 0 ≤ w := by positivity
  set D : ℕ → ℝ := fun k => w * ((1 + Real.log (N + 1)) * (W k / p k)) with hD
  have D0 : ∀ k, 0 ≤ D k := fun k => mul_nonneg w0 (mul_nonneg (by linarith) (div_pos (hW0 k) (hp k)).le)
  have hS : left D K 0 = w * B := by
    rw [left, Nat.Ico_zero_eq_range, hB, cost, hD]; simp only [Finset.mul_sum]
  have hwS : w - left D K 0 * φ = 1 := by rw [hS, hw]; field_simp
  set C : ℝ := (N + 1) * b with hC
  have hlC : b ≤ C := by rw [hC]; have := N.cast_nonneg (α := ℝ); nlinarith
  have hrb : rest C b b = b * (1 + Real.log (N + 1)) := by rw [rest, hC, mul_div_assoc, div_self hb.ne', mul_one]; ring
  set Φ : ∀ t, Θ × Past S A O t → ℝ := fun t x => ahead D W K w C b (st t x) (was On b l t x.2) (now On b l t x.2) (hope t x) with hΦ
  have mΦ : ∀ t, Measurable (Φ t) := fun t => (ahead_meas D W K w C b).comp ((L.mst t).prodMk (((was_now_meas hOn ml t).1.comp measurable_snd).prodMk (((was_now_meas hOn ml t).2.comp measurable_snd).prodMk (L.mhope t))))
  have top : ∀ t ≤ N, ∀ h, now On b l t h ≤ C := fun t ht h => by
    have : (t:ℝ) ≤ N := by exact_mod_cast ht
    exact (was_now hb hl t h).2.2.2.trans (mul_le_mul_of_nonneg_right (by linarith) hb.le)
  set M := left D K 0 + w * (C + b) with hM
  have C0 : 0 ≤ C := hb.le.trans hlC
  have M0 : 0 ≤ M := by have := left_nonneg D0 K 0; positivity
  have bΦ : ∀ t ≤ N, ∀ x, 0 ≤ Φ t x ∧ Φ t x ≤ M := fun t ht x => by
    obtain ⟨a1, a2, a3, -⟩ := was_now (On := On) hb hl t x.2
    exact ahead_bd hb D0 hW0 w0 a1 a2 a3 (top t ht x.2) (L.hope0 t x) (L.hope1 t x)
  have step : ∀ t, t + 1 ≤ N → ∫ x, Φ (t + 1) x ∂life μ q π (t + 1) + ∫ x, (if st t (x.1, x.2.1) < K then l t x.2 else 0) ∂life μ q π (t + 1) ≤ ∫ x, Φ t x ∂life μ q π t := fun t ht => by
    have hP := life_prob (μ := μ) (q := q) (π := π) t
    have hP' := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    have mpast : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := Measurable.prodMk measurable_fst ((past_meas t).comp measurable_snd)
    have mlt : Measurable fun x : Θ × Past S A O (t + 1) => if st t (x.1, x.2.1) < K then l t x.2 else 0 :=
      Measurable.ite (((L.mst t).comp mpast) (measurableSet_Iio (a := K))) ((ml t).comp measurable_snd) measurable_const
    have blt : ∀ x : Θ × Past S A O (t + 1), |if st t (x.1, x.2.1) < K then l t x.2 else 0| ≤ b := fun x => by
      have := hl t x.2
      split_ifs
      · rw [abs_of_nonneg this.1]; exact this.2
      · simpa using hb.le
    have bΦ' : ∀ x, |Φ (t + 1) x| ≤ M := fun x => by rw [abs_of_nonneg (bΦ _ ht x).1]; exact (bΦ _ ht x).2
    rw [← integral_add (Integrable.of_bound (mΦ (t + 1)).aestronglyMeasurable M (Filter.Eventually.of_forall bΦ')) (Integrable.of_bound mlt.aestronglyMeasurable b (Filter.Eventually.of_forall blt)),
      int_succ (f := fun x => Φ (t + 1) x + (if st t (x.1, x.2.1) < K then l t x.2 else 0)) (B := M + b) ((mΦ (t + 1)).add mlt) fun x => (abs_add_le _ _).trans (add_le_add (bΦ' x) (blt x))]
    have key : ∀ x, ∫ a, ∫ o, (Φ (t + 1) (x.1, (x.2, (a, o))) + (if st t (x.1, x.2) < K then l t (x.2, (a, o)) else 0)) ∂q t (x, a) ∂π t x.2 ≤ Φ t x := fun x => by
      by_cases hk : st t x < K
      swap
      · have z : ∀ a o, Φ (t + 1) (x.1, (x.2, (a, o))) = 0 := fun a o => by
          simp only [hΦ]; rw [ahead, ite_eq_right (not_lt.2 (L.top t x a o (not_lt.1 hk)))]
        simp only [z, show ¬st t (x.1, x.2) < K from hk, ite_false, add_zero, integral_zero]
        exact (bΦ t (by omega) x).1
      obtain ⟨a1, a2, a3, -⟩ := was_now (On := On) hb hl t x.2
      have n0 := hb.trans_le a3
      have mE : MeasurableSet {a | (x.2, a) ∈ On t} := (hOn t).preimage measurable_prodMk_left
      have mj : Measurable fun y : A × O => ((x.1, (x.2, y)) : Θ × Past S A O (t + 1)) := Measurable.prodMk measurable_const (Measurable.prodMk measurable_const measurable_id)
      have mst' : Measurable fun y : A × O => st (t + 1) (x.1, (x.2, y)) := (L.mst (t + 1)).comp mj
      have mI : Measurable (met st hope t x) := by
        have i1 : MeasurableSet {y : A × O | st t x < st (t + 1) (x.1, (x.2, y))} := mst' (measurableSet_Ioi (a := st t x))
        have i2 : MeasurableSet {y : A × O | st t x = st (t + 1) (x.1, (x.2, y))} := by
          have := mst' (measurableSet_singleton (st t x)); convert this using 1; ext y; exact eq_comm
        exact Measurable.ite i1 measurable_const (Measurable.ite i2 ((L.mhope (t + 1)).comp mj) measurable_const)
      have bI : ∀ y, |met st hope t x y| ≤ 1 := fun y => by
        rw [met]; split_ifs
        · simp
        · rw [abs_of_nonneg (L.hope0 _ _)]; exact L.hope1 _ _
        · simp
      have mn : Measurable fun y : A × O => if st (t + 1) (x.1, (x.2, y)) < st t x then (1:ℝ) else 0 :=
        Measurable.ite (mst' (measurableSet_Iio (a := st t x))) measurable_const measurable_const
      have md : Measurable fun y : A × O => l t (x.2, y) := (ml t).comp measurable_prodMk_left
      have wb : 0 ≤ w * b := mul_nonneg w0 hb.le
      have h := split (ν := π t x.2) (κ := (q t).comap (fun a : A => (x, a)) measurable_prodMk_left) mE (F := fun y => Φ (t + 1) (x.1, (x.2, y)) + w * l t (x.2, y)) (d := fun y => l t (x.2, y)) (I := met st hope t x)
        (n := fun y => if st (t + 1) (x.1, (x.2, y)) < st t x then 1 else 0) (((mΦ (t + 1)).comp mj).add (md.const_mul w)) md mI mn (B := M + w * b + b + 1)
        (fun y => by
          have := hl t (x.2, y)
          refine (abs_add_le _ _).trans ?_
          rw [abs_of_nonneg (mul_nonneg w0 this.1)]; linarith [bΦ' (x.1, (x.2, y)), mul_le_mul_of_nonneg_left this.2 w0])
        (fun y => by have := hl t (x.2, y); rw [abs_of_nonneg this.1]; linarith)
        (fun y => (bI y).trans (by linarith)) (fun y => by split_ifs <;> simp <;> linarith)
        (R₁ := left D K (st t x) + w * rest C b (now On b l t x.2)) (R₀ := left D K (st t x) + w * rest C b b)
        (H₁ := D (st t x) * min 1 (now On b l t x.2 / W (st t x))) (H₀ := D (st t x) * min 1 (b / W (st t x))) (s := left D K 0) (φ := φ) (g := hope t x) (p := p (st t x))
        (mul_nonneg (D0 _) (le_min zero_le_one (div_nonneg n0.le (hW0 _).le))) (mul_nonneg (D0 _) (le_min zero_le_one (div_nonneg hb.le (hW0 _).le))) (left_nonneg D0 _ _)
        (fun a ha o => by
          have e1 : now On b l (t + 1) (x.2, (a, o)) = now On b l t x.2 + l t (x.2, (a, o)) := by rw [now, ite_eq_left (show (x.2, a) ∈ On t from ha)]
          have e2 : was On b l (t + 1) (x.2, (a, o)) = now On b l t x.2 := by rw [was, ite_eq_left (show (x.2, a) ∈ On t from ha)]
          have := hl t (x.2, (a, o))
          simp only [hΦ, e1, e2]
          exact ahead_act hb D0 hW0 w0 hk a3 this.1 this.2 (e1 ▸ top _ ht _) (L.hope0 _ _) fun h1 h2 => e1 ▸ L.valley (t + 1) (x.1, (x.2, (a, o))) h1 h2)
        (fun a ha o => by
          have e1 : now On b l (t + 1) (x.2, (a, o)) = b + l t (x.2, (a, o)) := by rw [now, ite_eq_right (show ¬(x.2, a) ∈ On t from ha)]
          have e2 : was On b l (t + 1) (x.2, (a, o)) = b := by rw [was, ite_eq_right (show ¬(x.2, a) ∈ On t from ha)]
          have := hl t (x.2, (a, o))
          simp only [hΦ, e1, e2]
          exact ahead_act hb D0 hW0 w0 hk le_rfl this.1 this.2 (e1 ▸ top _ ht _) (L.hope0 _ _) fun h1 h2 => e1 ▸ L.valley (t + 1) (x.1, (x.2, (a, o))) h1 h2)
        (fun a ha => by rw [Kernel.comap_apply]; exact L.held t x hk a ha) (by simp only [Kernel.comap_apply]; exact L.begun t x hk) (fun a => by rw [Kernel.comap_apply]; exact L.fall t x hk a)
      simp only [Kernel.comap_apply] at h
      have e : ∀ a o, Φ (t + 1) (x.1, (x.2, (a, o))) + w * l t (x.2, (a, o)) - left D K 0 * φ * l t (x.2, (a, o)) = Φ (t + 1) (x.1, (x.2, (a, o))) + (if st t (x.1, x.2) < K then l t (x.2, (a, o)) else 0) := fun a o => by
        rw [ite_eq_left (show st t (x.1, x.2) < K from hk)]; linear_combination l t (x.2, (a, o)) * hwS
      simp only [e] at h
      refine h.trans ?_
      have hE : (π t x.2).real {a | (x.2, a) ∈ On t}ᶜ = 1 - was On b l t x.2 / now On b l t x.2 := by rw [probReal_compl_eq_one_sub mE, rule t x.2]
      have hF : D (st t x) * min 1 (b / W (st t x)) * p (st t x) = w * rest C b b := by
        rw [min_eq_right ((div_le_one (hW0 _)).2 (hW _)), hrb, hD]
        have := hp (st t x); have := hW0 (st t x)
        field_simp
      have hG : Φ t x = left D K (st t x) + was On b l t x.2 / now On b l t x.2 * (w * rest C b (now On b l t x.2) - D (st t x) * min 1 (now On b l t x.2 / W (st t x)) * hope t x) := by
        simp only [hΦ]; rw [ahead, ite_eq_left hk]
      rw [hE, rule t x.2, hF, hG]
      apply le_of_eq; ring
    refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => integral_nonneg fun a => integral_nonneg fun o => ?_) (Integrable.of_bound (mΦ t).aestronglyMeasurable M (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs, abs_of_nonneg (bΦ t (by omega) x).1]; exact (bΦ t (by omega) x).2)) (Filter.Eventually.of_forall key)
    refine add_nonneg (bΦ _ ht _).1 ?_
    have := hl t (x.2, (a, o))
    beta_reduce; split_ifs
    exacts [this.1, le_rfl]
  have all : ∀ n ≤ N, ∫ x, Φ n x ∂life μ q π n + ∑ t ∈ Finset.range n, ∫ x, (if st t (x.1, x.2.1) < K then l t x.2 else 0) ∂life μ q π (t + 1) ≤ ∫ x, Φ 0 x ∂life μ q π 0 := fun n => by
    induction n with
    | zero => intro _; simp
    | succ n ih => intro hn; rw [Finset.sum_range_succ]; linarith [step n hn, ih (by omega)]
  have h0 : ∫ x, Φ 0 x ∂life μ q π 0 ≤ w * B := by
    have hP := life_prob (μ := μ) (q := q) (π := π) 0
    have : ∀ x, Φ 0 x ≤ w * B := fun x => by
      simp only [hΦ]; rw [ahead]
      split_ifs
      · rw [was, zero_div, zero_mul, add_zero, ← hS]; exact left_anti D0 (Nat.zero_le _)
      · positivity
    calc _ ≤ ∫ _, w * B ∂life μ q π 0 := integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => (bΦ 0 (Nat.zero_le _) x).1) (integrable_const _) (Filter.Eventually.of_forall this)
      _ = _ := by simp
  have hN : 0 ≤ ∫ x, Φ N x ∂life μ q π N := integral_nonneg fun x => (bΦ N le_rfl x).1
  have := all N le_rfl
  calc _ ≤ w * B := by linarith
    _ = _ := by rw [hw]; ring

/-! ### What goes wrong otherwise, and what the logarithm is for -/

lemma leash_act {ν : Measure A} [IsProbabilityMeasure ν] {κ : Kernel A O} [IsMarkovKernel κ] {E : Set A} (hE : MeasurableSet E) {f : A → O → ℝ} {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v)
    (h1 : ∀ a ∈ E, ∀ o, f a o = u) (h0 : ∀ a ∉ E, ∀ o, f a o = v) : ∫ a, ∫ o, f a o ∂κ a ∂ν ≤ ν.real E * u + v := by
  have e : ∀ a, ∫ o, f a o ∂κ a = E.indicator (fun _ => u) a + Eᶜ.indicator (fun _ => v) a := fun a => by
    by_cases ha : a ∈ E
    · simp [h1 a ha, ha]
    · simp [h0 a ha, ha]
  simp only [e]
  rw [integral_add ((integrable_const _).indicator hE) ((integrable_const _).indicator hE.compl), integral_indicator hE, integral_indicator hE.compl, setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul]
  have := mul_le_mul_of_nonneg_right (measureReal_le_one (μ := ν) (s := Eᶜ)) hv
  linarith

lemma leash_step {t : ℕ} (hOn : MeasurableSet (On t)) {n w : Past S A O t → ℝ} {f : Past S A O (t + 1) → ℝ} {v B : ℝ} (hv : 0 ≤ v) (hf : Measurable f) (bf : ∀ h, |f h| ≤ B) (f0 : ∀ h, 0 ≤ f h) (hn : ∀ h, 0 ≤ n h)
    (iw : Integrable (fun y : Θ × Past S A O t => w y.2) (life μ q π t)) (tied : ∀ h, (π t h).real {a | (h, a) ∈ On t} * n h ≤ w h)
    (h1 : ∀ h : Past S A O (t + 1), (h.1, h.2.1) ∈ On t → f h = n h.1) (h0 : ∀ h : Past S A O (t + 1), (h.1, h.2.1) ∉ On t → f h = v) :
    ∫ y, f y.2 ∂life μ q π (t + 1) ≤ ∫ y, w y.2 ∂life μ q π t + v := by
  have hP := life_prob (μ := μ) (q := q) (π := π) t
  rw [int_succ (f := fun y : Θ × Past S A O (t + 1) => f y.2) (hf.comp measurable_snd) fun y => bf y.2]
  have key : ∀ y : Θ × Past S A O t, ∫ a, ∫ o, f (y.2, (a, o)) ∂q t (y, a) ∂π t y.2 ≤ w y.2 + v := fun y => by
    have h5 := leash_act (ν := π t y.2) (κ := (q t).comap (fun a : A => (y, a)) measurable_prodMk_left) (hOn.preimage (measurable_prodMk_left (x := y.2))) (f := fun a o => f (y.2, (a, o))) (u := n y.2) (v := v)
      (hn _) hv (fun a ha o => h1 _ ha) (fun a ha o => h0 _ ha)
    simp only [Kernel.comap_apply] at h5
    exact h5.trans (add_le_add_left (tied y.2) _)
  calc _ ≤ ∫ y, (w y.2 + v) ∂life μ q π t := integral_mono_of_nonneg (Filter.Eventually.of_forall fun y => integral_nonneg fun a => integral_nonneg fun o => f0 _) (iw.add (integrable_const _)) (Filter.Eventually.of_forall key)
    _ = _ := by rw [integral_add iw (integrable_const _)]; simp

/-- **A fixed leash.** Go on with a chance that falls with what the last act lost, at any fixed rate `β`: then what is staked at any one time reaches `x` with a chance of at most about `exp (-β x)`, whatever the world does. A valley is passed with a chance exponential in its depth, so `β` would have to know the depth. -/
theorem leash (hOn : ∀ t, MeasurableSet (On t)) (hb : 0 < b) (ml : ∀ t, Measurable (l t)) (hl : ∀ t h, 0 ≤ l t h ∧ l t h ≤ b) {β : ℝ} (hβ : 0 ≤ β)
    (tied : ∀ t h, (π t h).real {a | (h, a) ∈ On t} ≤ Real.exp (-β * (now On b l t h - was On b l t h))) (N : ℕ) (x : ℝ) :
    (life μ q π N).real {y | x ≤ was On b l N y.2} ≤ (1 + N * Real.exp (β * b)) * Real.exp (-β * x) := by
  set F : ∀ t, Past S A O t → ℝ := fun t h => Real.exp (β * was On b l t h) with hF
  have mF : ∀ t, Measurable (F t) := fun t => Real.measurable_exp.comp ((was_now_meas hOn ml t).1.const_mul β)
  have F0 : ∀ t h, 0 < F t h := fun t h => Real.exp_pos _
  have bF : ∀ t h, |F t h| ≤ Real.exp (β * ((t + 1) * b)) := fun t h => by
    obtain ⟨-, h2, -, h4⟩ := was_now (On := On) hb hl t h
    rw [abs_of_pos (F0 t h)]; exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (h2.trans h4) hβ)
  have iF : ∀ t, Integrable (fun y : Θ × Past S A O t => F t y.2) (life μ q π t) := fun t => int_bd (mF t) (bF t)
  have h : ∀ t : ℕ, ∫ y, F t y.2 ∂life μ q π t ≤ 1 + t * Real.exp (β * b) := fun t => by
    induction t with
    | zero =>
      have hP := life_prob (μ := μ) (q := q) (π := π) 0
      have e0 : ∀ h, F 0 h = 1 := fun h => by simp [hF, was]
      simp only [e0, integral_const, probReal_univ, one_smul, Nat.cast_zero, zero_mul, add_zero, le_refl]
    | succ t ih =>
      have h5 := leash_step (μ := μ) (q := q) (π := π) (t := t) (hOn t) (n := fun h => Real.exp (β * now On b l t h)) (w := F t) (f := F (t + 1)) (v := Real.exp (β * b)) (Real.exp_pos _).le (mF _) (bF _) (fun h => (F0 _ h).le) (fun h => (Real.exp_pos _).le) (iF t)
        (fun h => (mul_le_mul_of_nonneg_right (tied t h) (Real.exp_pos _).le).trans_eq (by rw [← Real.exp_add]; simp only [hF]; congr 1; ring))
        (fun h ha => by simp only [hF]; rw [was, ite_eq_left ha]) (fun h ha => by simp only [hF]; rw [was, ite_eq_right ha])
      push_cast; linarith
  have hP := life_prob (μ := μ) (q := q) (π := π) N
  have h1 := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun y : Θ × Past S A O N => (F0 N y.2).le) (iF N) (Real.exp (β * x))
  have h2 : (life μ q π N).real {y | x ≤ was On b l N y.2} ≤ (life μ q π N).real {y | Real.exp (β * x) ≤ F N y.2} :=
    measureReal_mono fun y hy => Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left hy hβ)
  have h3 := (mul_le_mul_of_nonneg_left h2 (Real.exp_pos (β * x)).le).trans (h1.trans (h N))
  generalize (life μ q π N).real {y | x ≤ was On b l N y.2} = z at h3 ⊢
  have e1 : Real.exp (-β * x) * Real.exp (β * x) = 1 := by rw [← Real.exp_add, neg_mul, neg_add_cancel, Real.exp_zero]
  have h4 := mul_le_mul_of_nonneg_left h3 (Real.exp_pos (-β * x)).le
  rw [← mul_assoc, e1, one_mul] at h4
  rwa [mul_comm]

/-- **Not knowing the depth costs the logarithm**, for a rule that holds each new thing by the same law. `s x` is its chance to stake `x`; a try costs at least `∫ s`, and a valley of depth `x` is passed with chance `s x`. If this is within a factor `R` of `x` for every depth between `a` and `c`, then `log (c / a) ≤ R`. -/
theorem log_needed {s : ℝ → ℝ} {a c R : ℝ} (ha : 0 < a) (hac : a ≤ c) (hR : 0 < R) (hs : IntervalIntegrable s volume a c) (pos : 0 < ∫ x in a..c, s x) (h : ∀ x ∈ Set.Icc a c, ∫ y in a..c, s y ≤ R * x * s x) : Real.log (c / a) ≤ R := by
  set I := ∫ x in a..c, s x with hI
  have h0 : (0:ℝ) ∉ Set.uIcc a c := by rw [Set.uIcc_of_le hac]; exact fun h => absurd h.1 (not_le.2 ha)
  have h1 : ∫ x in a..c, I / R * x⁻¹ ≤ I := intervalIntegral.integral_mono_on hac ((intervalIntegrable_inv_iff.2 (Or.inr h0)).const_mul _) hs fun x hx => by
    have x0 : 0 < x := ha.trans_le hx.1
    have := h x hx
    rw [← div_eq_mul_inv, div_div, div_le_iff₀ (by positivity)]; linarith
  rw [intervalIntegral.integral_const_mul, integral_inv h0, div_mul_eq_mul_div, div_le_iff₀ hR] at h1
  exact le_of_mul_le_mul_left h1 pos
end Climb
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Climb.climb
#print axioms Bamdp.WholeLife.Climb.leash
#print axioms Bamdp.WholeLife.Climb.log_needed
