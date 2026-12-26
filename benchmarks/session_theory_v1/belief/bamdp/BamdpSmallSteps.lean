import BamdpWholeLife
import Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym

/-!
# Small steps of one policy on the pay of the whole life

The setting is that of `BamdpWholeLife`. Claims `V t` say what the own policy will still earn, given all that is remembered. The *surprise* of an act (`drop`) is what it paid, and the claim after it, less the claim before. Claims go on past the ends of episodes.

**What a step is worth.**
* `change`: exactly the mean over own lives of the surprises, each counted by how much more often the new policy would have come there and done it. For any claims, right or wrong, in any world and by any belief.
* `step`: if no act changes by more than the share `κ`, at least what the surprises say act by act, less (mean surprise given the past, at `t`) × about `κ t`, less a term in `κ²`. So an error of the claims enters in the first order of the step, times at most the square root of the number of acts before it (`step_rms` in `BamdpWholeSpread`), and only where the own policy goes. The bounded share leaves out every shift of the mean of a Gaussian (`gauss_shift`); `spread` in `BamdpWholeSpread` covers it.
  Which of its parts matters can be measured: the mean of surprise × (ratio so far - 1).
* `lived`: the life of a policy that changes as it lives earns what the first policy would have earned, and the gains of all changes, each for the rest of the life. No change gains 0. It is a telescoping sum, true of any sequence of policies.
* `μ` may be the true world. Then `change` and `step` are about true pay, and there is no `1 / w`. That comes in only if a step is judged by a belief instead of by lives in that world.

**What a small step cannot see.**
* `small_steps`: if the lives of a better policy are at most `M` times rarer among the own lives, some small step gains `κ / M` of all that it is better. So small steps are stuck only beside what the own policy hardly ever lives through.
* `stuck`: a gain after `m + 1` acts in a row, each at a cost. With chances up to `κ` for each act, free and dependent on the past, never to begin is best as long as `κ ^ m * gain ≤ cost`. `M` is `κ ^ (-(m + 1))` there.
* `kept`, `kept_lot`: if instead one act is a lot that is remembered, and later acts go by it, the pay is linear in the law of the lot. `M` is one over the chance of the lot, however long the practice. The first step already sees the gain. The lot must have some chance, though: at chance 0 the gain is there, but no own life shows it.
So what is needed is acts that are nearly certain **given all that is remembered**, though they vary over lives. Lasting noise is one way to get this and not the only one: a policy that remembers its own acts does the same without a kept draw (`forget` in `BamdpWholeBlend`; `fresh`, `contrast` in `BamdpWholeLots` for policies).

What it does not say.
* `small_steps` is empty at real sizes: its term in `κ²` is about `κ² N³ K`, so with `N` = 1,000 only steps below about 1e-6 gain anything. `small_steps_exact` in `BamdpWholeBlend` has no such term: exactly `κ / (M + κ)` of the advantage.
* `small_steps` says that a step exists. The one in its proof raises the acts whose mean surprise, by right claims, is positive.
* `right_exist` gives right claims; how to fit them is not here. `stuck` and `kept_lot` are plain sums, not instances of `Policy`.
* If the claims stop at the end of an episode, `change` still holds, but the surprises act by act miss what the episode did to later ones: it moves into the term of the errors (by hand).
* Not new: the performance difference, conservative policy steps and the ratio of visits as the price of a bad start are Kakade and Langford's and later work; that a policy of memory in an unknown world is one policy is standard. What is done here is to write them for one life with the world unknown, with the error in own surprises.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife

universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q : World Θ S A O} {π π' : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)]
  {ρ : ∀ t, Past S A O t × A → ℝ} {N : ℕ} {K C κ : ℝ}

/-- Mean over the lives of `π`, up to `t`. -/
noncomputable def mean (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (t : ℕ) (f : Past S A O t → ℝ) : ℝ := ∫ x, f x.2 ∂life μ q π t

/-- Pay over `N` acts. -/
noncomputable def worth (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (g : ∀ t, Past S A O (t + 1) → ℝ) (N : ℕ) : ℝ := ∑ t ∈ range N, mean μ q π (t + 1) (g t)

/-- Product of the ratios so far. -/
def rat (ρ : ∀ t, Past S A O t × A → ℝ) : ∀ t, Past S A O t → ℝ
  | 0, _ => 1
  | t + 1, h => rat ρ t h.1 * ρ t (h.1, h.2.1)

/-- **The surprise** of an act: what it paid, and the claim after it, less the claim before. Seen in the own life, act by act. -/
def drop (g : ∀ t, Past S A O (t + 1) → ℝ) (V : ∀ t, Past S A O t → ℝ) (t : ℕ) (h : Past S A O (t + 1)) : ℝ := g t h + V (t + 1) h - V t h.1

/-- `π'` does each act `ρ` times as often as `π`. -/
structure Tilt (π π' : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ) : Prop where
  meas : ∀ t, Measurable (ρ t)
  nonneg : ∀ t y, 0 ≤ ρ t y
  eq : ∀ t p, π' t p = (π t p).withDensity fun a => ENNReal.ofReal (ρ t (p, a))

lemma act_meas (t : ℕ) : Measurable fun h : Past S A O (t + 1) => (h.1, h.2.1) := Measurable.prodMk measurable_fst (measurable_fst.comp measurable_snd)

lemma past_meas (t : ℕ) : Measurable fun h : Past S A O (t + 1) => h.1 := measurable_fst

lemma rat_meas (h : ∀ t, Measurable (ρ t)) : ∀ t, Measurable (rat ρ t)
  | 0 => measurable_const
  | t + 1 => ((rat_meas h t).comp (past_meas t)).mul ((h t).comp (act_meas t))

lemma rat_nonneg (h : ∀ t y, 0 ≤ ρ t y) : ∀ t p, 0 ≤ rat ρ t p
  | 0, _ => zero_le_one
  | t + 1, p => mul_nonneg (rat_nonneg h t _) (h _ _)

lemma ratio_ofReal (h : ∀ t y, 0 ≤ ρ t y) : ∀ t p, ratio (fun t y => ENNReal.ofReal (ρ t y)) t p = ENNReal.ofReal (rat ρ t p)
  | 0, _ => by simp [ratio, rat]
  | t + 1, p => by rw [ratio, rat, ratio_ofReal h t, ENNReal.ofReal_mul (rat_nonneg h t _)]

lemma life_tilt (T : Tilt π π' ρ) (t : ℕ) : life μ q π' t = (life μ q π t).withDensity fun x => ENNReal.ofReal (rat ρ t x.2) := by
  have hm : Measurable fun x : Θ × Past S A O t => ENNReal.ofReal (rat ρ t x.2) := ((rat_meas T.meas t).comp measurable_snd).ennreal_ofReal
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  rw [tilt (ρ := fun t y => ENNReal.ofReal (ρ t y)) (fun t => (T.meas t).ennreal_ofReal) T.eq t hf, lintegral_withDensity_eq_lintegral_mul _ hm hf]
  exact lintegral_congr fun x => by rw [ratio_ofReal T.nonneg]; rfl

lemma mean_tilt (T : Tilt π π' ρ) (t : ℕ) (f : Past S A O t → ℝ) : mean μ q π' t f = mean μ q π t fun h => rat ρ t h * f h := by
  have hm : Measurable fun x : Θ × Past S A O t => ENNReal.ofReal (rat ρ t x.2) := ((rat_meas T.meas t).comp measurable_snd).ennreal_ofReal
  rw [mean, life_tilt T, integral_withDensity_eq_integral_toReal_smul hm (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
  exact integral_congr_ae (Filter.Eventually.of_forall fun x => by simp [ENNReal.toReal_ofReal (rat_nonneg T.nonneg t x.2)])

lemma int_bd {t : ℕ} {f : Past S A O t → ℝ} (hf : Measurable f) (h : ∀ p, |f p| ≤ K) : Integrable (fun x : Θ × Past S A O t => f x.2) (life μ q π t) := by
  have := life_prob (μ := μ) (q := q) (π := π) t
  exact Integrable.of_bound (hf.comp measurable_snd).aestronglyMeasurable K (Filter.Eventually.of_forall fun x => h x.2)

lemma int_rat (T : Tilt π π' ρ) {t : ℕ} {f : Past S A O t → ℝ} (hf : Measurable f) (h : ∀ p, |f p| ≤ K) : Integrable (fun x : Θ × Past S A O t => rat ρ t x.2 * f x.2) (life μ q π t) := by
  have hm : Measurable fun x : Θ × Past S A O t => ENNReal.ofReal (rat ρ t x.2) := ((rat_meas T.meas t).comp measurable_snd).ennreal_ofReal
  have h1 := int_bd (μ := μ) (q := q) (π := π') hf h
  rw [life_tilt T, integrable_withDensity_iff_integrable_smul' hm (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at h1
  exact h1.congr (Filter.Eventually.of_forall fun x => by simp [ENNReal.toReal_ofReal (rat_nonneg T.nonneg t x.2)])

/-- The past of a life is the life up to there. -/
lemma mean_past {t : ℕ} {f : Past S A O t → ℝ} (hf : Measurable f) : mean μ q π (t + 1) (fun h => f h.1) = mean μ q π t f := by
  have hp : Measurable fun x : Θ × Past S A O (t + 1) => (x.1, x.2.1) := Measurable.prodMk measurable_fst ((past_meas t).comp measurable_snd)
  have h1 : (life μ q π (t + 1)).map (fun x => (x.1, x.2.1)) = life μ q π t := by
    refine Measure.ext_of_lintegral _ fun f hf => ?_
    have hfp : Measurable fun x : Θ × Past S A O (t + 1) => f (x.1, x.2.1) := hf.comp hp
    rw [lintegral_map hf hp, lint_succ t hfp]
    simp
  have h2 := integral_map (μ := life μ q π (t + 1)) hp.aemeasurable (f := fun x => f x.2) (hf.comp measurable_snd).aestronglyMeasurable
  rw [h1] at h2
  exact h2.symm

variable {g : ∀ t, Past S A O (t + 1) → ℝ} {V : ∀ t, Past S A O t → ℝ}

lemma mean_add {t : ℕ} {a b : Past S A O t → ℝ} (ha : Integrable (fun x : Θ × Past S A O t => a x.2) (life μ q π t)) (hb : Integrable (fun x : Θ × Past S A O t => b x.2) (life μ q π t)) :
    mean μ q π t (fun h => a h + b h) = mean μ q π t a + mean μ q π t b := integral_add ha hb

lemma mean_sub {t : ℕ} {a b : Past S A O t → ℝ} (ha : Integrable (fun x : Θ × Past S A O t => a x.2) (life μ q π t)) (hb : Integrable (fun x : Θ × Past S A O t => b x.2) (life μ q π t)) :
    mean μ q π t (fun h => a h - b h) = mean μ q π t a - mean μ q π t b := integral_sub ha hb

/-- Pay is the claim at the start and all surprises. -/
lemma telescope (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (V t)) (hVK : ∀ t h, |V t h| ≤ C) (N : ℕ) :
    worth μ q π g N = mean μ q π 0 (V 0) - mean μ q π N (V N) + ∑ t ∈ range N, mean μ q π (t + 1) (drop g V t) := by
  induction N with
  | zero => simp [worth]
  | succ N ih =>
    have h1 : mean μ q π (N + 1) (drop g V N) = mean μ q π (N + 1) (g N) + mean μ q π (N + 1) (V (N + 1)) - mean μ q π N (V N) := by
      rw [← mean_past (hV N), ← mean_add (int_bd (hg N) (hgK N)) (int_bd (hV _) (hVK _))]
      exact mean_sub (a := fun h => g N h + V (N + 1) h) (b := fun h : Past S A O (N + 1) => V N h.1) ((int_bd (hg N) (hgK N)).add (int_bd (hV _) (hVK _))) (int_bd (f := fun h : Past S A O (N + 1) => V N h.1) ((hV N).comp (past_meas N)) fun p => hVK _ _)
    rw [worth, sum_range_succ, ← worth, ih, sum_range_succ, h1]; ring

lemma drop_meas (hg : ∀ t, Measurable (g t)) (hV : ∀ t, Measurable (V t)) (t : ℕ) : Measurable (drop g V t) :=
  ((hg t).add (hV (t + 1))).sub ((hV t).comp (past_meas t))

lemma drop_bd (hgK : ∀ t h, |g t h| ≤ K) (hVK : ∀ t h, |V t h| ≤ C) (t : ℕ) (h : Past S A O (t + 1)) : |drop g V t h| ≤ K + C + C := by
  rw [drop]; exact (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (hgK _ _) (hVK _ _))) (hVK _ _))

/-- **What a change of the policy is worth, read off the own lives.** For any claims `V`, right or wrong, that end at 0; for any other policy that does nothing new; in any world and by any belief.
The change of the pay of the whole life is the mean, over the own lives, of the surprises, each counted by how much more often the other policy would have come there and done it. -/
theorem change (T : Tilt π π' ρ) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (V t)) (hVK : ∀ t h, |V t h| ≤ C) (h0 : ∀ h, V N h = 0) :
    worth μ q π' g N - worth μ q π g N = ∑ t ∈ range N, mean μ q π (t + 1) fun h => (rat ρ (t + 1) h - 1) * drop g V t h := by
  rw [telescope hg hgK hV hVK, telescope (π := π) hg hgK hV hVK]
  have h1 : mean μ q π' 0 (V 0) = mean μ q π 0 (V 0) := rfl
  have h2 : ∀ p : Policy S A O, mean μ q p N (V N) = 0 := fun p => by simp [mean, h0]
  rw [h1, h2, h2, add_sub_add_left_eq_sub, ← sum_sub_distrib]
  refine sum_congr rfl fun t _ => ?_
  rw [mean_tilt T, ← mean_sub (int_rat T (drop_meas hg hV t) (drop_bd hgK hVK t)) (int_bd (drop_meas hg hV t) (drop_bd hgK hVK t))]
  congr 1; funext h; ring

lemma near (hρ : ∀ t y, 0 ≤ ρ t y) (hκ : ∀ t y, |ρ t y - 1| ≤ κ) (hκ0 : 0 ≤ κ) : ∀ t p, |rat ρ t p - 1| ≤ (1 + κ) ^ t - 1
  | 0, _ => by simp [rat]
  | t + 1, p => by
    have h1 := near hρ hκ hκ0 t p.1
    have h2 := hκ t (p.1, p.2.1)
    have h3 : (1 : ℝ) ≤ (1 + κ) ^ t := one_le_pow₀ (by linarith)
    calc _ = |(rat ρ t p.1 - 1) * ρ t (p.1, p.2.1) + (ρ t (p.1, p.2.1) - 1)| := by rw [rat]; congr 1; ring
      _ ≤ |rat ρ t p.1 - 1| * |ρ t (p.1, p.2.1)| + |ρ t (p.1, p.2.1) - 1| := (abs_add_le _ _).trans (by rw [abs_mul])
      _ ≤ ((1 + κ) ^ t - 1) * (1 + κ) + κ := by
        have h4 : |ρ t (p.1, p.2.1)| ≤ 1 + κ := by rw [abs_of_nonneg (hρ _ _)]; linarith [(abs_le.1 h2).2]
        exact add_le_add (mul_le_mul h1 h4 (abs_nonneg _) (by linarith)) h2
      _ = _ := by ring

/-- **What a small step guarantees.** No act becomes more or less frequent by more than the share `κ`. `d t` is the mean surprise given the past: 0 if the claims are right for the own policy, where it goes. Then the whole life gains at least:
what the own surprises say, act by act; less the mean surprise at `t` times the share by which the step may have changed how one came there, about `κ t`; less a term in `κ²`. All of it are means over the own lives. -/
theorem step (T : Tilt π π' ρ) (hκ0 : 0 ≤ κ) (hκ : ∀ t y, |ρ t y - 1| ≤ κ) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (V t)) (hVK : ∀ t h, |V t h| ≤ C) (h0 : ∀ h, V N h = 0)
    {D : ℝ} (hD : ∀ t h, |drop g V t h| ≤ D) {d : ∀ t, Past S A O t → ℝ} (hd : ∀ t, Measurable (d t)) (hdD : ∀ t p, |d t p| ≤ D)
    (hdm : ∀ t < N, ∀ (φ : Past S A O t → ℝ) (B : ℝ), Measurable φ → (∀ p, |φ p| ≤ B) → mean μ q π (t + 1) (fun h => φ h.1 * drop g V t h) = mean μ q π t fun p => φ p * d t p) :
    ∑ t ∈ range N, (mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) - ((1 + κ) ^ t - 1) * (mean μ q π t (fun p => |d t p|) + κ * D)) ≤ worth μ q π' g N - worth μ q π g N := by
  rw [change T hg hgK hV hVK h0]
  refine sum_le_sum fun t ht => ?_
  have hP := life_prob (μ := μ) (q := q) (π := π) (t + 1)
  have hP' := life_prob (μ := μ) (q := q) (π := π) t
  have hn := near T.nonneg hκ hκ0
  have hB : 0 ≤ (1 + κ) ^ t - 1 := by linarith [one_le_pow₀ (n := t) (by linarith : 1 ≤ 1 + κ)]
  have hδ := drop_meas hg hV t
  have m1 : Measurable fun h : Past S A O (t + 1) => (ρ t (h.1, h.2.1) - 1) * drop g V t h := (((T.meas t).comp (act_meas t)).sub_const 1).mul hδ
  have m2 : Measurable fun h : Past S A O (t + 1) => (rat ρ t h.1 - 1) * drop g V t h := (((rat_meas T.meas t).comp (past_meas t)).sub_const 1).mul hδ
  have m3 : Measurable fun h : Past S A O (t + 1) => (rat ρ t h.1 - 1) * ((ρ t (h.1, h.2.1) - 1) * drop g V t h) := (((rat_meas T.meas t).comp (past_meas t)).sub_const 1).mul m1
  have b1 : ∀ h, |(ρ t (h.1, h.2.1) - 1) * drop g V t h| ≤ κ * D := fun h => by rw [abs_mul]; exact mul_le_mul (hκ _ _) (hD _ _) (abs_nonneg _) hκ0
  have b2 : ∀ h, |(rat ρ t h.1 - 1) * drop g V t h| ≤ ((1 + κ) ^ t - 1) * D := fun h => by rw [abs_mul]; exact mul_le_mul (hn _ _) (hD _ _) (abs_nonneg _) hB
  have b3 : ∀ h, |(rat ρ t h.1 - 1) * ((ρ t (h.1, h.2.1) - 1) * drop g V t h)| ≤ ((1 + κ) ^ t - 1) * (κ * D) := fun h => by rw [abs_mul]; exact mul_le_mul (hn _ _) (b1 _) (abs_nonneg _) hB
  have e1 : mean μ q π (t + 1) (fun h => (rat ρ (t + 1) h - 1) * drop g V t h) = mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) + mean μ q π (t + 1) (fun h => (rat ρ t h.1 - 1) * drop g V t h) + mean μ q π (t + 1) (fun h => (rat ρ t h.1 - 1) * ((ρ t (h.1, h.2.1) - 1) * drop g V t h)) := by
    rw [← mean_add (int_bd m1 b1) (int_bd m2 b2), ← mean_add ((int_bd m1 b1).add (int_bd m2 b2)) (int_bd m3 b3)]
    congr 1; funext h; rw [rat]; ring
  have e2 : -(((1 + κ) ^ t - 1) * mean μ q π t fun p => |d t p|) ≤ mean μ q π (t + 1) fun h => (rat ρ t h.1 - 1) * drop g V t h := by
    rw [hdm t (mem_range.1 ht) (fun p => rat ρ t p - 1) _ ((rat_meas T.meas t).sub_const 1) (hn t)]
    refine (abs_le.1 (abs_integral_le_integral_abs.trans ?_)).1
    rw [mean, ← integral_const_mul]
    refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => abs_nonneg _) ((int_bd (f := fun p => |d t p|) (continuous_abs.measurable.comp (hd t)) fun p => by rw [abs_abs]; exact hdD t p).const_mul _) (Filter.Eventually.of_forall fun x => ?_)
    beta_reduce; rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hn _ _) (abs_nonneg _)
  have e3 : -(((1 + κ) ^ t - 1) * (κ * D)) ≤ mean μ q π (t + 1) fun h => (rat ρ t h.1 - 1) * ((ρ t (h.1, h.2.1) - 1) * drop g V t h) := by
    refine (abs_le.1 (abs_integral_le_integral_abs.trans ?_)).1
    refine (integral_mono ((int_bd m3 b3).abs) (integrable_const _) fun x => b3 x.2).trans (by simp)
  rw [e1, mul_add]; linarith

/-! ### Right claims exist, and what a gain needs -/

/-- The mean given what is remembered. -/
lemma given {X Y : Type*} [mX : MeasurableSpace X] [mY : MeasurableSpace Y] (P : Measure X) [IsProbabilityMeasure P] {p : X → Y} (hp : Measurable p) {F : X → ℝ} (hF : Measurable F) (hC : 0 ≤ C) (hFC : ∀ x, |F x| ≤ C) :
    ∃ a : Y → ℝ, Measurable a ∧ (∀ y, |a y| ≤ C) ∧ ∀ (φ : Y → ℝ) (B : ℝ), Measurable φ → (∀ y, |φ y| ≤ B) → ∫ x, φ (p x) * F x ∂P = ∫ x, φ (p x) * a (p x) ∂P := by
  have mG : Measurable fun x => ENNReal.ofReal (F x + C) := (hF.add_const C).ennreal_ofReal
  set ν := (P.withDensity fun x => ENNReal.ofReal (F x + C)).map p with hν
  have hP : IsProbabilityMeasure (P.map p) := (Measure.isProbabilityMeasure_map_iff hp.aemeasurable).2 inferInstance
  have hle : ∀ s, MeasurableSet s → ν s ≤ ENNReal.ofReal (2 * C) * P.map p s := fun s hs => by
    rw [hν, Measure.map_apply hp hs, Measure.map_apply hp hs, withDensity_apply _ (hp hs), ← setLIntegral_const]
    exact lintegral_mono fun x => ENNReal.ofReal_le_ofReal (by linarith [(abs_le.1 (hFC x)).2])
  have hfin : IsFiniteMeasure ν := ⟨(hle _ MeasurableSet.univ).trans_lt (ENNReal.mul_lt_top ENNReal.ofReal_lt_top (measure_lt_top _ _))⟩
  have hac : ν ≪ P.map p := Measure.AbsolutelyContinuous.mk fun s hs h => le_antisymm ((hle s hs).trans (by rw [h, mul_zero])) zero_le
  have hr : ∀ᵐ y ∂P.map p, ν.rnDeriv (P.map p) y ≤ ENNReal.ofReal (2 * C) := by
    refine ae_le_of_forall_setLIntegral_le_of_sigmaFinite (Measure.measurable_rnDeriv _ _) fun s hs _ => ?_
    rw [Measure.setLIntegral_rnDeriv hac, setLIntegral_const]
    exact hle s hs
  have ma := (Measure.measurable_rnDeriv ν (P.map p)).ennreal_toReal.sub_const C
  refine ⟨fun y => max (-C) (min C ((ν.rnDeriv (P.map p) y).toReal - C)), measurable_const.max (measurable_const.min ma), fun y => abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩, fun φ B mφ hφ => ?_⟩
  have iφ : Integrable (fun x => φ (p x)) P := Integrable.of_bound (mφ.comp hp).aestronglyMeasurable B (Filter.Eventually.of_forall fun x => hφ _)
  have i1 : Integrable (fun x => φ (p x) * F x) P := iφ.mul_bdd (c := C) hF.aestronglyMeasurable (Filter.Eventually.of_forall hFC)
  have h1 : ∫ x, φ (p x) * (F x + C) ∂P = ∫ y, φ y ∂ν := by
    rw [hν, integral_map hp.aemeasurable mφ.aestronglyMeasurable, integral_withDensity_eq_integral_toReal_smul mG (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    beta_reduce
    rw [ENNReal.toReal_ofReal (by linarith [(abs_le.1 (hFC x)).1]), smul_eq_mul, mul_comm]
  have h2 : ∫ y, φ y ∂ν = ∫ x, φ (p x) * (max (-C) (min C ((ν.rnDeriv (P.map p) (p x)).toReal - C)) + C) ∂P := by
    rw [← integral_rnDeriv_smul hac, integral_map hp.aemeasurable (f := fun y => (ν.rnDeriv (P.map p) y).toReal • φ y) ((Measure.measurable_rnDeriv ν (P.map p)).ennreal_toReal.smul mφ).aestronglyMeasurable]
    refine integral_congr_ae ?_
    filter_upwards [ae_of_ae_map hp.aemeasurable hr] with x hx
    have h3 : (ν.rnDeriv (P.map p) (p x)).toReal ≤ 2 * C := ENNReal.toReal_le_of_le_ofReal (by linarith) hx
    rw [min_eq_right (by linarith), max_eq_right (by linarith [@ENNReal.toReal_nonneg (ν.rnDeriv (P.map p) (p x))]), smul_eq_mul]; ring
  have i2 : Integrable (fun x => φ (p x) * max (-C) (min C ((ν.rnDeriv (P.map p) (p x)).toReal - C))) P :=
    iφ.mul_bdd (c := C) ((measurable_const.max (measurable_const.min ma)).comp hp).aestronglyMeasurable (Filter.Eventually.of_forall fun x => abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩)
  rw [h2] at h1
  simp only [mul_add] at h1
  rw [integral_add i1 (iφ.mul_const C), integral_add i2 (iφ.mul_const C)] at h1
  linarith

/-- The claims are right for the own policy, given what is remembered, where it goes. -/
def Right (μ : Measure (Θ × S)) (q : World Θ S A O) (π : Policy S A O) (g : ∀ t, Past S A O (t + 1) → ℝ) (V : ∀ t, Past S A O t → ℝ) (t : ℕ) : Prop :=
  ∀ (φ : Past S A O t → ℝ) (B : ℝ), Measurable φ → (∀ p, |φ p| ≤ B) → mean μ q π (t + 1) (fun h => φ h.1 * drop g V t h) = 0

lemma right_from (hK : 0 ≤ K) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (N : ℕ) : ∀ n, ∃ V : ∀ t, Past S A O t → ℝ, (∀ t, Measurable (V t)) ∧ (∀ t h, |V t h| ≤ (N - t : ℕ) * K) ∧ ∀ t < N, N ≤ t + n → Right μ q π g V t
  | 0 => ⟨fun _ _ => 0, fun _ => measurable_const, fun t h => by simpa using mul_nonneg (Nat.cast_nonneg _) hK, fun t h1 h2 => by omega⟩
  | n + 1 => by
    obtain ⟨V, mV, bV, rV⟩ := right_from hK hg hgK N n
    by_cases hn : N < n + 1
    · exact ⟨V, mV, bV, fun t h1 _ => rV t h1 (by omega)⟩
    set s := N - (n + 1) with hs
    have hsN : s < N := by omega
    have hP := life_prob (μ := μ) (q := q) (π := π) (s + 1)
    have hc : ((N - s : ℕ) : ℝ) * K = K + (N - (s + 1) : ℕ) * K := by rw [show N - s = (N - (s + 1)) + 1 by omega]; push_cast; ring
    obtain ⟨a, ma, ba, ha⟩ := given (life μ q π (s + 1)) (p := fun x => x.2.1) ((past_meas s).comp measurable_snd) (F := fun x => g s x.2 + V (s + 1) x.2) (C := (N - s : ℕ) * K) (((hg s).add (mV (s + 1))).comp measurable_snd) (by positivity)
      (fun x => (abs_add_le _ _).trans (by rw [hc]; exact add_le_add (hgK _ _) (bV _ _)))
    refine ⟨Function.update V s a, fun t => ?_, fun t => ?_, fun t h1 h2 => ?_⟩
    · by_cases h : t = s
      · subst h; simpa using ma
      · simpa [h] using mV t
    · by_cases h : t = s
      · subst h; simpa using ba
      · simpa [h] using bV t
    · have h3 : ∀ t ≠ s, Function.update V s a t = V t := fun t h => Function.update_of_ne h _ _
      by_cases h : t = s
      · subst h
        intro φ B mφ hφ
        have h4 := ha φ B mφ hφ
        have h5 : ∀ h : Past S A O (s + 1), φ h.1 * drop g (Function.update V s a) s h = φ h.1 * (g s h + V (s + 1) h) - φ h.1 * a h.1 := fun h => by rw [drop, h3 _ (by omega), Function.update_self]; ring
        have hB : ∀ p : Past S A O s, 0 ≤ B := fun p => (abs_nonneg _).trans (hφ p)
        simp only [h5]
        rw [mean_sub (a := fun h : Past S A O (s + 1) => φ h.1 * (g s h + V (s + 1) h)) (b := fun h : Past S A O (s + 1) => φ h.1 * a h.1) (int_bd (K := B * ((N - s : ℕ) * K)) ((mφ.comp (past_meas s)).mul ((hg s).add (mV _))) fun h => ?_) (int_bd (K := B * ((N - s : ℕ) * K)) ((mφ.comp (past_meas s)).mul (ma.comp (past_meas s))) fun h => ?_)]
        · exact sub_eq_zero.2 h4
        · rw [Pi.mul_apply, abs_mul]; exact mul_le_mul (hφ _) ((abs_add_le _ _).trans (by rw [hc]; exact add_le_add (hgK _ _) (bV _ _))) (abs_nonneg _) (hB h.1)
        · rw [Pi.mul_apply, abs_mul]; exact mul_le_mul (hφ _) (ba _) (abs_nonneg _) (hB h.1)
      · have h4 := rV t h1 (by omega)
        intro φ B mφ hφ
        have h5 : drop g (Function.update V s a) t = drop g V t := by funext x; rw [drop, drop, h3 (t + 1) (by omega), h3 t h]
        rw [h5]; exact h4 φ B mφ hφ

/-- Right claims exist, in every world and by every belief. -/
lemma right_exist (hK : 0 ≤ K) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (N : ℕ) : ∃ V : ∀ t, Past S A O t → ℝ, (∀ t, Measurable (V t)) ∧ (∀ t h, |V t h| ≤ (N - t : ℕ) * K) ∧ ∀ t < N, Right μ q π g V t := by
  obtain ⟨V, h1, h2, h3⟩ := right_from (μ := μ) (q := q) (π := π) hK hg hgK N N
  exact ⟨V, h1, h2, fun t ht => h3 t ht (by omega)⟩

/-- **A change of one act that is kept.** If only the law of the act at `t` is changed, and all later acts go on as before from what is then remembered, the pay of the life is linear in the change: no term in the square of the step, however far ahead the gain is. -/
theorem kept (T : Tilt π π' ρ) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (V t)) (hVK : ∀ t h, |V t h| ≤ C) (h0 : ∀ h, V N h = 0) (hr : ∀ t < N, Right μ q π g V t)
    {s : ℕ} (hs : s < N) (h1 : ∀ t ≠ s, ∀ y, ρ t y = 1) {B : ℝ} (hB : ∀ y, |ρ s y - 1| ≤ B) :
    worth μ q π' g N - worth μ q π g N = mean μ q π (s + 1) fun h => (ρ s (h.1, h.2.1) - 1) * drop g V s h := by
  have h2 : ∀ t ≤ s, ∀ p, rat ρ t p = 1 := fun t => by
    induction t with
    | zero => exact fun _ _ => rfl
    | succ t ih => intro ht p; rw [rat, ih (by omega), h1 t (by omega), one_mul]
  have h3 : ∀ t > s, ∀ p, |rat ρ t p - 1| ≤ B := fun t => by
    induction t with
    | zero => intro h; omega
    | succ t ih =>
      intro ht p
      by_cases h : t = s
      · subst h; rw [rat, h2 t le_rfl, one_mul]; exact hB _
      · rw [rat, h1 t h, mul_one]; exact ih (by omega) _
  rw [change T hg hgK hV hVK h0, sum_eq_single_of_mem s (mem_range.2 hs)]
  · congr 1; funext h; rw [rat, h2 s le_rfl, one_mul]
  · intro t ht hts
    by_cases h : t < s
    · have : ∀ h, (rat ρ (t + 1) h - 1) * drop g V t h = 0 := fun p => by rw [h2 _ h, sub_self, zero_mul]
      simp [mean, this]
    · have : (fun h => (rat ρ (t + 1) h - 1) * drop g V t h) = fun h : Past S A O (t + 1) => (rat ρ t h.1 - 1) * drop g V t h := by funext h; rw [rat, h1 t hts, mul_one]
      rw [this]
      exact hr t (mem_range.1 ht) (fun p => rat ρ t p - 1) B ((rat_meas T.meas t).sub_const 1) (h3 t (by omega))

/-- **What a small step needs to see a gain.** Any world, any belief, pay within `±K`; `σ` is any policy whose lives are at most `M` times as often as they are among the own lives. Then for every `κ ≤ 1` some step that changes no act by more than the share `κ` gains
`κ / M` of all that `σ` is better, less a term of about `κ² N³ K`. So if no small step gains, no such `σ` is better: what small steps can be stuck beside is only what the own policy hardly ever lives through. -/
theorem small_steps (hK : 0 ≤ K) (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) {σ : Policy S A O} [∀ t, IsMarkovKernel (σ t)] {τ : ∀ t, Past S A O t × A → ℝ} (Tσ : Tilt π σ τ) {M : ℝ} (hM : 0 < M) (hτ : ∀ t ≤ N, ∀ p, rat τ t p ≤ M)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1) :
    ∃ (π' : Policy S A O) (ρ : ∀ t, Past S A O t × A → ℝ), (∀ t, IsMarkovKernel (π' t)) ∧ Tilt π π' ρ ∧ (∀ t y, |ρ t y - 1| ≤ κ) ∧
      κ * ((worth μ q σ g N - worth μ q π g N) / M) - κ * (K + 2 * (N * K)) * ∑ t ∈ range N, ((1 + κ) ^ t - 1) ≤ worth μ q π' g N - worth μ q π g N := by
  classical
  obtain ⟨V, mV, bV, rV⟩ := right_exist (μ := μ) (q := q) (π := π) hK hg hgK N
  have bV' : ∀ t h, |V t h| ≤ N * K := fun t h => (bV t h).trans (by gcongr; omega)
  have h0 : ∀ h, V N h = 0 := fun h => by simpa using bV N h
  set D := K + 2 * (N * K) with hDdef
  have hD0 : 0 ≤ D := by positivity
  have hδD : ∀ t h, |drop g V t h| ≤ D := fun t h => (drop_bd hgK bV' t h).trans (by linarith)
  have hδ := drop_meas hg mV
  have hA : ∀ t, ∃ a : Past S A O t × A → ℝ, Measurable a ∧ (∀ y, |a y| ≤ D) ∧ ∀ (φ : Past S A O t × A → ℝ) (B : ℝ), Measurable φ → (∀ y, |φ y| ≤ B) →
      mean μ q π (t + 1) (fun h => φ (h.1, h.2.1) * drop g V t h) = mean μ q π (t + 1) fun h => φ (h.1, h.2.1) * a (h.1, h.2.1) := fun t => by
    have hP := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    exact given (life μ q π (t + 1)) (p := fun x => (x.2.1, x.2.2.1)) ((act_meas t).comp measurable_snd) (F := fun x => drop g V t x.2) ((hδ t).comp measurable_snd) hD0 fun x => hδD t x.2
  choose a ma ba ha using hA
  -- the share of acts that surprise well
  set G : ∀ t, Set (Past S A O t × A) := fun t => {y | 0 < a t y} with hGdef
  have mG : ∀ t, MeasurableSet (G t) := fun t => measurableSet_lt measurable_const (ma t)
  set m : ∀ t, Past S A O t → ℝ := fun t p => (π t p).real (Prod.mk p ⁻¹' G t) with hmdef
  have mm : ∀ t, Measurable (m t) := fun t => (Kernel.measurable_kernel_prodMk_left (mG t)).ennreal_toReal
  have m0 : ∀ t p, 0 ≤ m t p := fun t p => measureReal_nonneg
  have m1 : ∀ t p, m t p ≤ 1 := fun t p => measureReal_le_one
  set f : ∀ t, Past S A O t × A → ℝ := fun t y => (G t).indicator 1 y - m t y.1 with hf
  have mf : ∀ t, Measurable (f t) := fun t => (measurable_one.indicator (mG t)).sub ((mm t).comp measurable_fst)
  have f1 : ∀ t y, |f t y| ≤ 1 := fun t y => by
    have h1 := m0 t y.1; have h2 := m1 t y.1
    simp only [hf, Set.indicator_apply, Pi.one_apply]
    split_ifs <;> rw [abs_le] <;> constructor <;> linarith
  set ρ : ∀ t, Past S A O t × A → ℝ := fun t y => 1 + κ * f t y with hρ
  have mρ : ∀ t, Measurable (ρ t) := fun t => ((mf t).const_mul κ).const_add 1
  have ρ1 : ∀ t y, |ρ t y - 1| ≤ κ := fun t y => by
    rw [hρ]; beta_reduce; rw [add_sub_cancel_left, abs_mul, abs_of_nonneg hκ0]; exact mul_le_of_le_one_right hκ0 (f1 t y)
  have ρ0 : ∀ t y, 0 ≤ ρ t y := fun t y => by linarith [(abs_le.1 (ρ1 t y)).1]
  set π' : Policy S A O := fun t => (π t).withDensity fun p a => ENNReal.ofReal (ρ t (p, a)) with hπ'
  have hu : ∀ t, Measurable (Function.uncurry fun p a => ENNReal.ofReal (ρ t (p, a))) := fun t => (mρ t).ennreal_ofReal
  have T : Tilt π π' ρ := ⟨mρ, ρ0, fun t p => Kernel.withDensity_apply _ (hu t) p⟩
  have hπm : ∀ t, IsMarkovKernel (π' t) := fun t => ⟨fun p => ⟨by
    have hs : MeasurableSet (Prod.mk p ⁻¹' G t) := measurable_prodMk_left (mG t)
    have i1 : Integrable (fun a => (Prod.mk p ⁻¹' G t).indicator (1 : A → ℝ) a) (π t p) := (integrable_const (1 : ℝ)).indicator hs
    have i2 : Integrable (fun a => ρ t (p, a)) (π t p) := Integrable.of_bound ((mρ t).comp measurable_prodMk_left).aestronglyMeasurable (1 + κ) (Filter.Eventually.of_forall fun a => by
      rw [Real.norm_eq_abs, abs_of_nonneg (ρ0 _ _)]; linarith [(abs_le.1 (ρ1 t (p, a))).2])
    rw [T.eq, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, ← ofReal_integral_eq_lintegral_ofReal i2 (Filter.Eventually.of_forall fun a => ρ0 _ _)]
    have h1 : ∫ a, ρ t (p, a) ∂π t p = 1 := by
      have h2 : ∀ a, ρ t (p, a) = 1 + κ * ((Prod.mk p ⁻¹' G t).indicator (1 : A → ℝ) a - m t p) := fun a => rfl
      simp only [h2]
      have h3 : ∫ a, ((Prod.mk p ⁻¹' G t).indicator (1 : A → ℝ) a - m t p) ∂π t p = 0 := by
        rw [integral_sub i1 (integrable_const _), integral_indicator_one hs]; simp [hmdef]
      have i3 : Integrable (fun a => κ * ((Prod.mk p ⁻¹' G t).indicator (1 : A → ℝ) a - m t p)) (π t p) := (i1.sub (integrable_const _)).const_mul _
      rw [integral_add (integrable_const _) i3, integral_const_mul, h3]; simp
    rw [h1, ENNReal.ofReal_one]⟩⟩
  refine ⟨π', ρ, hπm, T, ρ1, ?_⟩
  -- the gain act by act
  set E : ℕ → ℝ := fun t => mean μ q π (t + 1) fun h => (G t).indicator (a t) (h.1, h.2.1) with hE
  have e1 : ∀ t < N, mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) = κ * E t := fun t ht => by
    have h1 : (fun h : Past S A O (t + 1) => (ρ t (h.1, h.2.1) - 1) * drop g V t h) = fun h => κ * ((G t).indicator 1 (h.1, h.2.1) * drop g V t h - m t h.1 * drop g V t h) := by funext h; simp only [hρ, hf]; ring
    have b1 : ∀ y, |(G t).indicator (1 : Past S A O t × A → ℝ) y| ≤ 1 := fun y => by simp only [Set.indicator_apply, Pi.one_apply]; split_ifs <;> simp
    have mi : Measurable ((G t).indicator (1 : Past S A O t × A → ℝ)) := measurable_one.indicator (mG t)
    have i1 : ∀ h : Past S A O (t + 1), |(G t).indicator (1 : Past S A O t × A → ℝ) (h.1, h.2.1) * drop g V t h| ≤ 1 * D := fun h => by rw [abs_mul]; exact mul_le_mul (b1 _) (hδD t h) (abs_nonneg _) zero_le_one
    have i2 : ∀ h : Past S A O (t + 1), |m t h.1 * drop g V t h| ≤ 1 * D := fun h => by rw [abs_mul]; exact mul_le_mul (by rw [abs_of_nonneg (m0 _ _)]; exact m1 _ _) (hδD t h) (abs_nonneg _) zero_le_one
    rw [h1, mean, integral_const_mul]
    congr 1
    refine (mean_sub (a := fun h : Past S A O (t + 1) => (G t).indicator 1 (h.1, h.2.1) * drop g V t h) (b := fun h : Past S A O (t + 1) => m t h.1 * drop g V t h) (int_bd ((mi.comp (act_meas t)).mul (hδ t)) i1) (int_bd (((mm t).comp (past_meas t)).mul (hδ t)) i2)).trans ?_
    rw [rV t ht (m t) 1 (mm t) fun p => by rw [abs_of_nonneg (m0 _ _)]; exact m1 _ _, sub_zero, ha t _ 1 mi b1]
    congr 1; funext h
    simp only [Set.indicator_apply, Pi.one_apply]; split_ifs <;> simp
  have e2 : worth μ q σ g N - worth μ q π g N ≤ M * ∑ t ∈ range N, E t := by
    rw [change Tσ hg hgK mV bV' h0, mul_sum]
    refine sum_le_sum fun t ht => ?_
    have ht := mem_range.1 ht
    have r0 := rat_nonneg Tσ.nonneg
    have r1 : ∀ p, |rat τ t p - 1| ≤ M + 1 := fun p => by rw [abs_le]; constructor <;> linarith [r0 t p, hτ t ht.le p]
    have h1 := rV t ht (fun p => rat τ t p - 1) _ ((rat_meas Tσ.meas t).sub_const 1) r1
    set w : Past S A O t × A → ℝ := fun y => rat τ t y.1 * τ t y with hw
    have mw : Measurable w := ((rat_meas Tσ.meas t).comp measurable_fst).mul (Tσ.meas t)
    have hP := life_prob (μ := μ) (q := q) (π := π) (t + 1)
    have w0 : ∀ y, 0 ≤ w y := fun y => mul_nonneg (r0 _ _) (Tσ.nonneg _ _)
    have wM : ∀ y, w y ≤ M := fun y => by
      obtain ⟨z⟩ : Nonempty (Θ × S) := nonempty_of_isProbabilityMeasure μ
      obtain ⟨o⟩ : Nonempty O := nonempty_of_isProbabilityMeasure (q t ((z.1, y.1), y.2))
      exact hτ (t + 1) ht (y.1, (y.2, o))
    have w1 : ∀ y, |w y| ≤ M := fun y => by rw [abs_of_nonneg (w0 y)]; exact wM y
    have i1 : ∀ h : Past S A O (t + 1), |w (h.1, h.2.1) * drop g V t h| ≤ M * D := fun h => by rw [abs_mul]; exact mul_le_mul (w1 _) (hδD t h) (abs_nonneg _) hM.le
    have i2 : ∀ h : Past S A O (t + 1), |(1 : ℝ) * drop g V t h| ≤ D := fun h => by rw [one_mul]; exact hδD t h
    have h2 : (fun h => (rat τ (t + 1) h - 1) * drop g V t h) = fun h : Past S A O (t + 1) => w (h.1, h.2.1) * drop g V t h - 1 * drop g V t h := by funext h; rw [rat]; ring
    rw [h2, mean_sub (a := fun h : Past S A O (t + 1) => w (h.1, h.2.1) * drop g V t h) (b := fun h : Past S A O (t + 1) => 1 * drop g V t h) (int_bd ((mw.comp (act_meas t)).mul (hδ t)) i1) (int_bd ((hδ t).const_mul 1) i2), rV t ht (fun _ => 1) 1 measurable_const (fun _ => by simp), sub_zero, ha t w M mw w1, hE]
    beta_reduce
    rw [mean, mean, ← integral_const_mul]
    have i3 : ∀ h : Past S A O (t + 1), |w (h.1, h.2.1) * a t (h.1, h.2.1)| ≤ M * D := fun h => by rw [abs_mul]; exact mul_le_mul (w1 _) (ba t _) (abs_nonneg _) hM.le
    have i4 : ∀ h : Past S A O (t + 1), |(G t).indicator (a t) (h.1, h.2.1)| ≤ D := fun h => by
      by_cases h5 : (h.1, h.2.1) ∈ G t
      · rw [Set.indicator_of_mem h5]; exact ba t _
      · rw [Set.indicator_of_notMem h5, abs_zero]; exact hD0
    refine integral_mono (int_bd ((mw.mul (ma t)).comp (act_meas t)) i3) ((int_bd (((ma t).indicator (mG t)).comp (act_meas t)) i4).const_mul M) fun x => ?_
    beta_reduce
    by_cases h5 : (x.2.1, x.2.2.1) ∈ G t
    · rw [Set.indicator_of_mem h5]; exact mul_le_mul_of_nonneg_right (wM _) (le_of_lt h5)
    · rw [Set.indicator_of_notMem h5, mul_zero]; exact mul_nonpos_of_nonneg_of_nonpos (w0 _) (not_lt.1 h5)
  have hs := step (μ := μ) (q := q) (N := N) T hκ0 ρ1 hg hgK mV bV' h0 hδD (d := fun _ _ => 0) (fun _ => measurable_const) (fun _ _ => by simpa using hD0) (fun t ht φ B mφ hφ => by simpa [mean] using rV t ht φ B mφ hφ)
  refine le_trans ?_ hs
  have e3 : ∑ t ∈ range N, (mean μ q π (t + 1) (fun h => (ρ t (h.1, h.2.1) - 1) * drop g V t h) - ((1 + κ) ^ t - 1) * (mean μ q π t (fun p => |(0 : ℝ)|) + κ * D)) = κ * ∑ t ∈ range N, E t - κ * D * ∑ t ∈ range N, ((1 + κ) ^ t - 1) := by
    rw [mul_sum, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun t ht => ?_
    rw [e1 t (mem_range.1 ht)]; simp [mean]; ring
  rw [e3]
  have h4 : (worth μ q σ g N - worth μ q π g N) / M ≤ ∑ t ∈ range N, E t := (div_le_iff₀' hM).2 e2
  have := mul_le_mul_of_nonneg_left h4 hκ0
  linarith

/-! ### A policy that moves as it lives -/

omit [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] in
lemma life_congr {t : ℕ} (h : ∀ s < t, π s = π' s) : life μ q π t = life μ q π' t := by
  induction t with
  | zero => rfl
  | succ t ih => rw [life, life, ih fun s hs => h s (by omega), next, next, h t (by omega)]

omit [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (π' t)] in
lemma worth_congr {n : ℕ} (h : ∀ s < n, π s = π' s) : worth μ q π g n = worth μ q π' g n :=
  sum_congr rfl fun t ht => by rw [mean, mean, life_congr fun s hs => h s (by have := mem_range.1 ht; omega)]

/-- `P k` is the policy after `k` acts, for all the rest of the life; what it is may depend on the past, as its acts do. The learner acts by `P 0`, then by `P 1`, … Up to act `k`, and then on with `P k`. -/
def upTo (P : ℕ → Policy S A O) (k : ℕ) : Policy S A O := fun t => if t < k then P t t else P k t

/-- **The life that is lived**: what the first policy would have earned if it had never been changed, and the gain of each change, as it was made and for the rest of the life. No change gains nothing. So a learner that makes only changes that gain is never worse than one that does not learn.
Each gain is a change of one policy to another, so `change` and `step` say what it is; the ratios are 1 up to act `k`. -/
theorem lived (P : ℕ → Policy S A O) (N : ℕ) :
    worth μ q (fun t => P t t) g N = worth μ q (P 0) g N + ∑ k ∈ range N, (worth μ q (upTo P (k + 1)) g N - worth μ q (upTo P k) g N) := by
  rw [sum_range_sub fun k => worth μ q (upTo P k) g N]
  have h1 : worth μ q (upTo P N) g N = worth μ q (fun t => P t t) g N := worth_congr fun s hs => ite_eq_left hs
  have h2 : upTo P 0 = P 0 := by funext t; rfl
  rw [h1, h2]; ring

/-! ### A lot kept, and lots drawn afresh -/

/-- A life known beforehand. `m` more acts in a row, each at the cost `c`, then the gain `G`; to stop is to earn nothing. `p k` is how often the `k`-th act is done, if all before were. What is paid in the mean. -/
def run (c G : ℝ) (p : ℕ → ℝ) : ℕ → ℕ → ℝ
  | _, 0 => G
  | k, m + 1 => p k * (run c G p (k + 1) m - c)

variable {c G : ℝ}

/-- Acts done with certainty: the whole gain. -/
lemma run_all (k m : ℕ) : run c G (fun _ => 1) k m = G - m * c := by
  induction m generalizing k with
  | zero => simp [run]
  | succ m ih => rw [run, ih]; push_cast; ring

/-- **Fresh lots are stuck**, if each act stays a lot given all that is remembered. Never to begin is best among all policies that do the acts with chances up to `κ`, each chance free and dependent on the past, as long as `κ ^ m G ≤ c`; with a certain act the gain is `G - (m + 1) c`. The hole is as wide as `(c / G) ^ (1 / m)`: for long practice nearly everything. -/
theorem stuck {p : ℕ → ℝ} (h0 : ∀ k, 0 ≤ p k) (hκ : ∀ k, p k ≤ κ) (hc : 0 ≤ c) (hG : 0 ≤ G) {m : ℕ} (h : κ ^ m * G ≤ c) : run c G p 0 (m + 1) ≤ 0 := by
  have hκ0 : 0 ≤ κ := (h0 0).trans (hκ 0)
  have h1 : ∀ m k, run c G p k m ≤ κ ^ m * G := fun m => by
    induction m with
    | zero => intro k; simp [run]
    | succ m ih =>
      intro k
      calc p k * (run c G p (k + 1) m - c) ≤ p k * (κ ^ m * G) := mul_le_mul_of_nonneg_left (by linarith [ih (k + 1)]) (h0 k)
        _ ≤ κ * (κ ^ m * G) := mul_le_mul_of_nonneg_right (hκ k) (by positivity)
        _ = _ := by ring
  exact mul_nonpos_of_nonneg_of_nonpos (h0 0) (by linarith [h1 m (0 + 1)])

/-- **One lot, drawn once and remembered**, sees the gain in the first step from never: with `p 0 = z` the chance to begin and all later acts certain, the mean pay is `z` times the whole gain. -/
theorem kept_lot (z : ℝ) (m : ℕ) : run c G (fun k => if k = 0 then z else 1) 0 (m + 1) = z * (G - (m + 1) * c) := by
  have h1 : ∀ m k, k ≠ 0 → run c G (fun k => if k = 0 then z else 1) k m = G - m * c := fun m => by
    induction m with
    | zero => intro k _; simp [run]
    | succ m ih => intro k hk; rw [run, ih _ (by omega)]; simp [hk]; ring
  rw [run, h1 _ _ (by omega), ite_eq_left rfl]; ring

end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.change
#print axioms Bamdp.WholeLife.step
#print axioms Bamdp.WholeLife.right_exist
#print axioms Bamdp.WholeLife.kept
#print axioms Bamdp.WholeLife.small_steps
#print axioms Bamdp.WholeLife.lived
#print axioms Bamdp.WholeLife.stuck
#print axioms Bamdp.WholeLife.kept_lot
