import BamdpPricedEpisodes
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
# What going by the answers is worth, where the best pay has a corner

One number `v`, hidden, with a normal belief: mean `m`, known `p`, so width `1 / √p`. The best way is paid `|v|`, living by the mean `v` or `-v`. In an episode an agent asks for as much telling as it likes, `t`, at the price `a t`; that comes after the episode. What living by the mean loses, `cert`, is exact, no bend put for it. All losses are in the mean over the belief at the start. No worlds are drawn.

**In short.** With a corner there is no constant between fixed schedules and agents that go by their answers: from width 1 it is `√N` against `N^(1/3)` and a log. So the agent that lives the first episode of the best schedule and chooses anew isn't within a constant either: the best schedule asks for all in its first episode. Schedules must be allowed to end at a point. One such rule comes within about a tenth of any agent from wide beliefs, computed: end when `n · cert · (m² + 1/p) ≤ 2.2 a`, `n` the episodes left. At the worst width any agent pays `N^(2/3)`.

**1. How much it is worth.**
* `fixed_loses`: what a schedule loses, exactly. `schedule_loses`: at least `√(2 K N) - 1`, `K = √(2/π)`, from the mean 0 and width 1, `a = 1`.
* `goes_loses`: an agent that asks till 4, 16, 64, … is known and ends when the mean is `z` widths off the corner loses at most `20 √(k + 1) N^(1/3)`, `N = 8 ^ k`. `no_constant`: so no `C` does.
* It isn't that `cert` fails to be convex in what is told. At the mean 0 it is convex, and the gap is there. It is that `cert` hangs on the answer: most answers are far from the corner, and there no more is needed.
* Off the corner more. By hand: at the mean `√(2/3 · log N)` a fixed schedule loses `N^(1/3)`, the best agent about `log² N` at most. In the table it is 27 at `N = 10⁶`.
* `d` ways, each its own number of width 1: by hand, logs aside, `√(N d)` for a schedule and `N^(1/3) + d` for the best agent. So dropping the poor ones early is worth another `√d`, up to `d = N^(1/3)`, not `d`.

**2. Choosing a schedule anew each episode.** `all_at_once`: a best schedule asks for all of its sum in the first episode, since the price is the same and it is known sooner; that is at least `√n / 8 - 1`. Whatever is chosen after that, the root is paid. So `best_of_agents` with schedules on offer does not adapt here at all.
* If an episode can tell only a little, it does adapt, and asks on as long as some schedule is better than none. From the mean 0 that is within 2.7 in the table. Off the corner it isn't within a constant, however little an episode can tell (`stuck` in `review/untilwrong/UntilWrongAdapting.lean`): 23 at `N = 10⁶`, 126 at `10¹²`, as `log² N` (by hand). There every fixed sum costs more than it brings, so it never asks; but a first small ask is cheap, and would mostly say that no more is needed.

**3. What mends it.** Schedules that end at a point.
* Ending when `cert` is below a fixed number, or a sum is spent: not enough. The best two numbers for each belief still give 1.04 to 1.92 over the table, slowly growing.
* Ending when `n · cert · (m² + 1/p) ≤ b a`: `1 / (m² + 1/p)` is about the telling that would show a number as large as this one is thought to be. So: end when what is left to lose is less than `b` times the price of seeing it. With the best `b` for each belief within 1.07 of any agent, all through the table. With `b = 2.2` for all beliefs within 1.11 where the width is 3 or more, in the table's units; 1.33 at width 1, where it doesn't ask and should, and up to 1.73 between, at width 1.35 (job 47952). Computed, not proved.
* With such plans on offer, choosing anew loses no more than the best of them at the start (`best_of_agents`). `goes` is of this kind but for its log.
* The count isn't one integral: such a plan is a table over two numbers, `m √p` and `(n / a)^(1/3) / √p`. The rule by itself needs none. The best agent is a table over the same two.

**4. The worst width.** True as said by hand. `any_agent`: `min (N / (30 √p), a p / 8)` for any agent. `two_thirds`: at width `(a / N)^(1/3)` that is `a^(1/3) N^(2/3) / 30`; and from any belief one ask and then the mean loses at most `2 a^(1/3) N^(2/3)` and a first episode. So there a schedule is within a constant.

**Computed** (jobs 47945, 47949; `|m| ≤ 8` widths; delay not counted, so for asks that are small beside the whole). Loss over that of the best agent. Width in units of `(a / N)^(1/3)`; from width 1 with `a = 1` that is the third root of `N`.

  | width | 3 | 10 | 100 | 1000 | 10⁴ |
  |---|---|---|---|---|---|
  | best fixed schedule, mean 0 | 1.34 | 1.83 | 4.5 | 13.5 | 42 |
  | the same, worst mean | 1.55 | 3.3 | 27 | 260 | 2.6e3 |
  | small asks, schedule chosen anew, mean 0 | 1.28 | 1.55 | 2.2 | 2.6 | 2.7 |
  | the same, worst mean | 1.53 | 3.3 | 23 | 65 | 126 |
  | end at a fixed `cert` or sum, best two numbers, worst mean | 1.07 | 1.20 | 1.46 | 1.69 | 1.92 |
  | end at `n · cert · (m² + 1/p) ≤ 2.2 a`, worst mean | 1.11 | 1.06 | 1.05 | 1.05 | 1.04 |

  The best agent is found backwards on a grid; a grid 1.5 times as coarse moves the first, third, fifth and sixth rows by a hundredth or so, the second by one in a hundred, the fourth by about a tenth.

What it does not say.
* Living by the mean tells nothing here. If it does, less is to be asked.
* One corner, one number. With many corners or `d` ways nothing is proved; whether the rule of 3 has a like for `d` ways isn't looked at.
* An episode may tell any amount at the same price. How much to ask at a time, with the delay counted, is not in the rule.
* `all_at_once` speaks of a best schedule, if there is one (there is, by hand).
* `Plan` and `lose` are their own small model, not `Body`; a body has it up to `1 / (L Y²)` told an episode (`both_ways`), and none has it exactly (`tells_some`, same review).

Not new in kind. When to end asking about the sign of a normal mean: Chernoff 1961, and later work on normal belief and clinical trials (Anscombe); the third root and the log are in that. From memory.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace Adapting

/-! ### The normal belief of one number -/

/-- What an episode loses that is lived by the mean `m`: the pay of the best way is `|v|`, of the way by the mean `v` or `-v`. The belief of `v` is normal, `m` its mean and `w` the square of its width. -/
noncomputable def cert (m : ℝ) (w : ℝ≥0) : ℝ := ∫ y, |y| ∂gaussianReal m w - |m|

/-- How far the mean will move, squared and in the mean, if `p` was known and `t` is told. -/
noncomputable def moves (p t : ℝ≥0) : ℝ≥0 := p⁻¹ - (p + t)⁻¹

lemma int_id (m : ℝ) (w : ℝ≥0) : Integrable (fun y => y) (gaussianReal m w) := (memLp_id_gaussianReal 1).integrable le_rfl
lemma int_abs (m : ℝ) (w : ℝ≥0) : Integrable (fun y => |y|) (gaussianReal m w) := (int_id m w).abs
lemma int_sq (m : ℝ) (w : ℝ≥0) : Integrable (fun y => y ^ 2) (gaussianReal m w) := (memLp_id_gaussianReal 2).integrable_sq

lemma second (m : ℝ) (w : ℝ≥0) : ∫ y, y ^ 2 ∂gaussianReal m w = m ^ 2 + w := by
  have h := variance_eq_sub (memLp_id_gaussianReal (μ := m) (v := w) 2)
  rw [variance_id_gaussianReal] at h
  simp only [Pi.pow_apply, id] at h
  rw [integral_id_gaussianReal] at h; linarith

lemma cert_nonneg (m : ℝ) (w : ℝ≥0) : 0 ≤ cert m w := by
  have h := abs_integral_le_integral_abs (f := fun y => y) (μ := gaussianReal m w)
  rw [integral_id_gaussianReal] at h; exact sub_nonneg.2 h

lemma cert_neg (m : ℝ) (w : ℝ≥0) : cert (-m) w = cert m w := by
  unfold cert; rw [← gaussianReal_map_neg, integral_map measurable_neg.aemeasurable (by fun_prop)]; simp

/-- Twice what is feared below nought. -/
lemma cert_eq {m : ℝ} (hm : 0 ≤ m) (w : ℝ≥0) : cert m w = ∫ y, (|y| - y) ∂gaussianReal m w := by
  rw [integral_sub (int_abs m w) (int_id m w), integral_id_gaussianReal, cert, abs_of_nonneg hm]

lemma abs_le_root (w : ℝ≥0) : ∫ y, |y| ∂gaussianReal 0 w ≤ √w := by
  refine Real.le_sqrt_of_sq_le ?_
  have h := variance_nonneg (fun y => |y|) (gaussianReal 0 w)
  rw [variance_eq_sub (X := fun y : ℝ => |y|) (memLp_id_gaussianReal (μ := 0) (v := w) 2).abs] at h
  have e : ∫ y, ((fun y => |y|) ^ 2) y ∂gaussianReal 0 w = w := by simpa using second 0 w
  rw [e] at h; linarith

lemma shift_abs (m : ℝ) (w : ℝ≥0) : ∫ y, |y| ∂gaussianReal m w = ∫ y, |m + y| ∂gaussianReal 0 w := by
  rw [show gaussianReal m w = (gaussianReal 0 w).map (m + ·) by rw [gaussianReal_map_const_add, zero_add], integral_map (by fun_prop) (by fun_prop)]

lemma cert_le (m : ℝ) (w : ℝ≥0) : cert m w ≤ √w := by
  refine (sub_le_iff_le_add'.2 ?_).trans (abs_le_root w)
  rw [shift_abs]
  calc _ ≤ ∫ y, (|m| + |y|) ∂gaussianReal 0 w := integral_mono ((integrable_const m).add (int_id 0 w)).abs ((integrable_const _).add (int_abs 0 w)) fun y => abs_add_le m y
    _ = _ := by rw [integral_add (integrable_const _) (int_abs 0 w)]; simp

/-- Far from the corner little is lost. -/
lemma cert_far {m z : ℝ} {w : ℝ≥0} (hw : 0 < w) (hz : 1 ≤ z) (h : z * √w ≤ |m|) : cert m w ≤ √w * Real.exp (-(z ^ 2 / 2)) := by
  wlog hm : 0 ≤ m generalizing m
  · have := this (m := -m) (by rwa [abs_neg]) (by linarith); rwa [cert_neg] at this
  rw [abs_of_nonneg hm] at h
  have w0 : (0 : ℝ) < w := by exact_mod_cast hw
  have s0 : 0 < √(w : ℝ) := Real.sqrt_pos.2 w0
  have ss : √(w : ℝ) * √w = w := Real.mul_self_sqrt w0.le
  have m0 : 0 < m := lt_of_lt_of_le (by positivity) h
  set l : ℝ := m / w with hl
  have l0 : 0 < l := by positivity
  have pt : ∀ y : ℝ, |y| - y ≤ 1 / l * Real.exp (-l * y) := fun y => by
    rcases le_total 0 y with hy | hy
    · rw [abs_of_nonneg hy, sub_self]; positivity
    · rw [abs_of_nonpos hy, one_div, ← div_eq_inv_mul, le_div_iff₀ l0]
      have a1 := Real.add_one_le_exp (-l * y / 2)
      have a2 : Real.exp (-l * y) = Real.exp (-l * y / 2) ^ 2 := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
      have a3 : 0 ≤ -l * y := by nlinarith
      rw [a2]; nlinarith [sq_nonneg (-l * y / 2 - 1)]
  have mg : ∫ y, Real.exp (-l * y) ∂gaussianReal m w = Real.exp (-(m ^ 2 / (2 * w))) := by
    have := congrFun (mgf_id_gaussianReal (μ := m) (v := w)) (-l)
    simp only [mgf, id] at this; rw [this]; congr 1; rw [hl]; field_simp; ring
  have zq : z ^ 2 / 2 ≤ m ^ 2 / (2 * w) := by
    rw [div_le_div_iff₀ (by norm_num) (by positivity)]; nlinarith [mul_le_mul h h (by positivity) m0.le]
  have wm : w / m ≤ √(w : ℝ) := by rw [div_le_iff₀ m0]; nlinarith
  rw [cert_eq hm]
  calc _ ≤ ∫ y, 1 / l * Real.exp (-l * y) ∂gaussianReal m w := integral_mono ((int_abs m w).sub (int_id m w)) ((integrable_exp_mul_gaussianReal _).const_mul _) pt
    _ = w / m * Real.exp (-(m ^ 2 / (2 * w))) := by rw [integral_const_mul, mg, hl, one_div_div]
    _ ≤ _ := mul_le_mul wm (Real.exp_le_exp.2 (neg_le_neg zq)) (Real.exp_pos _).le s0.le

/-- Near the corner much is lost. -/
lemma cert_near {m : ℝ} {w : ℝ≥0} (hw : 0 < w) (h : |m| ≤ 9 / 16 * √w) : √w / 25 ≤ cert m w := by
  wlog hm : 0 ≤ m generalizing m
  · have := this (m := -m) (by rwa [abs_neg]) (by linarith); rwa [cert_neg] at this
  rw [abs_of_nonneg hm] at h
  have w0 : (0 : ℝ) < w := by exact_mod_cast hw
  set s : ℝ := √(w : ℝ) with hs
  have s0 : 0 < s := Real.sqrt_pos.2 w0
  have ss : s ^ 2 = w := Real.sq_sqrt w0.le
  have hS : gaussianReal m w = (gaussianReal 0 1).map (fun z => m + s * z) := by
    rw [show (fun z => m + s * z) = (m + ·) ∘ (s * ·) from rfl, ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul, gaussianReal_map_const_add]
    congr 1
    · simp
    · ext; simp [ss]
  have pdf : ∀ z ∈ Set.Icc (-2 : ℝ) (-1), (1 : ℝ) / 20 ≤ gaussianPDFReal 0 1 z := fun z hz => by
    have p1 := Real.pi_lt_d2
    have e1 : √(2 * Real.pi) ≤ 251 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by linarith⟩
    have e2 : (0 : ℝ) < √(2 * Real.pi) := by positivity
    have e3 : (126 : ℝ) / 1000 ≤ Real.exp (-2) := by
      have h1 : (15 : ℝ) / 16 ≤ Real.exp (-(1 / 16)) := by linarith [Real.add_one_le_exp (-(1 / 16 : ℝ))]
      have h2 : Real.exp (-2) = Real.exp (-(1 / 16)) ^ 32 := by rw [← Real.exp_natCast_mul]; norm_num
      rw [h2]; exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) h1 32)
    have e4 : (126 : ℝ) / 1000 ≤ Real.exp (-(z - 0) ^ 2 / (2 * ((1 : ℝ≥0) : ℝ))) :=
      e3.trans (Real.exp_le_exp.2 (by push_cast; nlinarith [hz.1, hz.2]))
    rw [gaussianPDFReal_def]; simp only [NNReal.coe_one, mul_one] at e4 ⊢
    calc (1 : ℝ) / 20 ≤ (251 / 100)⁻¹ * (126 / 1000) := by norm_num
      _ ≤ _ := by gcongr
  have me : (1 : ℝ) / 20 ≤ (gaussianReal 0 1).real (Set.Icc (-2) (-1)) := by
    rw [measureReal_def, gaussianReal_apply_eq_integral 0 one_ne_zero, ENNReal.toReal_ofReal (integral_nonneg fun _ => gaussianPDFReal_nonneg _ _ _)]
    calc (1 : ℝ) / 20 = ∫ _ in Set.Icc (-2 : ℝ) (-1), (1 : ℝ) / 20 := by simp; norm_num
      _ ≤ _ := setIntegral_mono_on (by simp) (integrable_gaussianPDFReal 0 1).integrableOn measurableSet_Icc pdf
  rw [cert_eq hm, hS, integral_map (by fun_prop) (by fun_prop)]
  have i1 : Integrable (fun z => |m + s * z| - (m + s * z)) (gaussianReal 0 1) := by
    have := (integrable_const m).add ((int_id 0 1).const_mul s); exact this.abs.sub this
  calc s / 25 ≤ (gaussianReal 0 1).real (Set.Icc (-2) (-1)) * (2 * (s - m)) := by nlinarith
    _ = ∫ z, (Set.Icc (-2 : ℝ) (-1)).indicator (fun _ => 2 * (s - m)) z ∂gaussianReal 0 1 := by rw [integral_indicator_const _ measurableSet_Icc, smul_eq_mul]
    _ ≤ _ := integral_mono ((integrable_const _).indicator measurableSet_Icc) i1 fun z => by
      by_cases hz : z ∈ Set.Icc (-2 : ℝ) (-1)
      · simp only [Set.indicator_of_mem hz]
        have : m + s * z ≤ m - s := by nlinarith [hz.2]
        rw [abs_of_nonpos (by linarith)]; linarith
      · simp only [Set.indicator_of_notMem hz]; linarith [le_abs_self (m + s * z)]

/-! ### Any agent -/

/-- What an agent does in `n` episodes: how much it asks in this one, and what it does then, by the mean it then has. All it can learn is the mean, so this is any agent. -/
def Plan : ℕ → Type
  | 0 => PUnit
  | n + 1 => ℝ≥0 × (ℝ → Plan n)

/-- **What it loses**, in the mean over the belief `(m, 1 / p)`: `a` for each telling of one, and each episode what living by the mean of its morning loses. -/
noncomputable def lose (a : ℝ) : ∀ n, Plan n → ℝ → ℝ≥0 → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, s, m, p => ENNReal.ofReal (a * s.1 + cert m p⁻¹) + ∫⁻ y, lose a n (s.2 y) y (p + s.1) ∂gaussianReal m (moves p s.1)

lemma moves_le {p q t : ℝ≥0} (hp : 0 < p) (h : p ≤ q) : (moves q t : ℝ) ≤ t / p ^ 2 := by
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  have h' : (p : ℝ) ≤ q := by exact_mod_cast h
  have q0 : (0 : ℝ) < q := p0.trans_le h'
  have t0 : (0 : ℝ) ≤ t := t.2
  have le : (q + t)⁻¹ ≤ q⁻¹ := inv_anti₀ (hp.trans_le h) (le_add_of_nonneg_right zero_le)
  rw [moves, NNReal.coe_sub le]; push_cast
  rw [inv_sub_inv q0.ne' (by positivity), add_sub_cancel_left, div_le_div_iff₀ (by positivity) (by positivity)]
  gcongr; nlinarith

lemma ofReal_le_lint {μ : Measure ℝ} {f : ℝ → ℝ} (hf : Integrable f μ) : ENNReal.ofReal (∫ y, f y ∂μ) ≤ ∫⁻ y, ENNReal.ofReal (f y) ∂μ := by
  have h : ∫ y, f y ∂μ ≤ ∫ y, max (f y) 0 ∂μ := integral_mono hf hf.pos_part fun y => le_max_left _ _
  refine (ENNReal.ofReal_le_ofReal h).trans (le_of_eq ?_)
  rw [ofReal_integral_eq_lintegral_ofReal hf.pos_part (.of_forall fun _ => le_max_right _ _)]
  refine lintegral_congr fun y => ?_
  rcases le_total (f y) 0 with h | h
  · simp [h]
  · rw [max_eq_left h]

lemma floor_go {a e : ℝ} {p : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (he : 0 ≤ e) (h1 : 30 * (e * √p) ≤ 1) {N : ℕ} (h2 : 8 * (e * N) ≤ a * p) (n : ℕ) (hn : n ≤ N) :
    ∀ (s : Plan n) (m : ℝ) (q : ℝ≥0), p ≤ q → ENNReal.ofReal (e * n * (1 - 4 * p * m ^ 2 - 4 * (q / p - 1))) ≤ lose a n s m q := by
  induction n with
  | zero => intro s m q _; simp [lose]
  | succ n ih =>
    intro s m q hq
    have p0 : (0 : ℝ) < p := by exact_mod_cast hp
    have hq' : (p : ℝ) ≤ q := by exact_mod_cast hq
    have q0 : (0 : ℝ) < q := p0.trans_le hq'
    obtain ⟨t, f⟩ := s
    have t0 : (0 : ℝ) ≤ t := t.2
    have w := moves_le (t := t) hp hq
    have en : 8 * (e * n) ≤ a * p := h2.trans' (by have : (n : ℝ) ≤ N := by exact_mod_cast (Nat.le_succ n).trans hn
                                                   gcongr)
    have i2 : Integrable (fun y : ℝ => e * n * (1 - 4 * p * y ^ 2 - 4 * (((q + t : ℝ≥0) : ℝ) / p - 1))) (gaussianReal m (moves q t)) := by
      refine (((integrable_const (1 : ℝ)).sub ((int_sq _ _).const_mul (4 * (p : ℝ)))).sub (integrable_const _)).const_mul _
    have v : ∫ y, e * n * (1 - 4 * p * y ^ 2 - 4 * (((q + t : ℝ≥0) : ℝ) / p - 1)) ∂gaussianReal m (moves q t) = e * n * (1 - 4 * p * (m ^ 2 + moves q t) - 4 * ((q + t) / p - 1)) := by
      have j1 := (int_sq m (moves q t)).const_mul (4 * (p : ℝ))
      have j2 : Integrable (fun y : ℝ => 1 - 4 * (p : ℝ) * y ^ 2) (gaussianReal m (moves q t)) := (integrable_const _).sub j1
      rw [integral_const_mul, integral_sub j2 (integrable_const _), integral_sub (integrable_const _) j1, integral_const_mul, second]
      simp
    have c0 := cert_nonneg m q⁻¹
    have big : e * (1 - 4 * p * m ^ 2 - 4 * (q / p - 1)) ≤ cert m q⁻¹ := by
      rcases le_total (1 - 4 * p * m ^ 2 - 4 * ((q : ℝ) / p - 1)) 0 with h | h
      · exact (mul_nonpos_of_nonneg_of_nonpos he h).trans c0
      · have r1 : (1 : ℝ) ≤ q / p := (one_le_div p0).2 hq'
        have r2 : (q : ℝ) / p ≤ 5 / 4 := by nlinarith [mul_nonneg p0.le (sq_nonneg m)]
        have r3 : (q : ℝ) ≤ 5 / 4 * p := (div_le_iff₀ p0).1 r2
        have r4 : 4 * p * m ^ 2 ≤ 1 := by linarith
        have s0 : 0 < √(p : ℝ) := Real.sqrt_pos.2 p0
        have ps : √(p : ℝ) ^ 2 = p := Real.sq_sqrt p0.le
        have sq : √((q⁻¹ : ℝ≥0) : ℝ) = (√q)⁻¹ := by rw [NNReal.coe_inv, Real.sqrt_inv]
        have qs0 : 0 < √(q : ℝ) := Real.sqrt_pos.2 q0
        have qs : √(q : ℝ) ^ 2 = q := Real.sq_sqrt q0.le
        have q1 : √(q : ℝ) ≤ 9 / 8 * √p := abs_le_of_sq_le_sq' (by nlinarith) (by positivity) |>.2
        have near : |m| ≤ 9 / 16 * √((q⁻¹ : ℝ≥0) : ℝ) := by
          rw [sq, ← div_eq_mul_inv, le_div_iff₀ qs0]
          refine abs_le_of_sq_le_sq' ?_ (by norm_num) |>.2
          rw [mul_pow, sq_abs, qs]; nlinarith [mul_le_mul_of_nonneg_left r3 (sq_nonneg m)]
        refine le_trans ?_ (cert_near (inv_pos.2 (hp.trans_le hq)) near)
        rw [sq, ← one_div, div_div, le_div_iff₀ (by positivity)]
        have : e * (1 - 4 * p * m ^ 2 - 4 * (q / p - 1)) ≤ e := mul_le_of_le_one_right he (by nlinarith [mul_nonneg p0.le (sq_nonneg m)])
        nlinarith [mul_le_mul this q1 qs0.le he, mul_nonneg he s0.le]
    change _ ≤ ENNReal.ofReal (a * t + cert m q⁻¹) + ∫⁻ y, lose a n (f y) y (q + t) ∂gaussianReal m (moves q t)
    refine le_trans ?_ (add_le_add le_rfl ((ofReal_le_lint i2).trans (lintegral_mono fun y => ih (by omega) (f y) y (q + t) (hq.trans (le_add_of_nonneg_right zero_le)))))
    rw [v]
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
    have k1 : (p : ℝ) * moves q t ≤ t / p := by
      calc (p : ℝ) * moves q t ≤ p * (t / p ^ 2) := by gcongr
        _ = t / p := by field_simp
    have k2 : 8 * (e * n) * (t / p) ≤ a * t := by
      calc 8 * (e * n) * (t / p) ≤ a * p * (t / p) := by gcongr
        _ = a * t := by field_simp
    have k3 : (0 : ℝ) ≤ e * n := by positivity
    have k4 : ((q : ℝ) + t) / p = q / p + t / p := add_div _ _ _
    rw [k4]; push_cast; nlinarith [mul_le_mul_of_nonneg_left k1 k3]

/-- **Any agent**, by the mean 0 and the width `1 / √p`: it loses what `N` episodes lose by the mean, over 30, or an eighth of what a telling of `p` costs. -/
theorem any_agent {a : ℝ} {p : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (N : ℕ) (s : Plan N) :
    ENNReal.ofReal (min (N / (30 * √p)) (a * p / 8)) ≤ lose a N s 0 p := by
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  have s0 : 0 < √(p : ℝ) := Real.sqrt_pos.2 p0
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [lose]
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set b := min ((N : ℝ) / (30 * √p)) (a * p / 8)
  have b0 : 0 ≤ b := le_min (by positivity) (by positivity)
  have h := floor_go (e := b / N) ha hp (by positivity) (N := N) ?_ ?_ N le_rfl s 0 p le_rfl
  · refine le_trans (le_of_eq ?_) h; congr 1; field_simp; ring
  · have : b ≤ N / (30 * √p) := min_le_left _ _
    rw [le_div_iff₀ (by positivity)] at this
    rw [div_mul_eq_mul_div, ← mul_div_assoc, div_le_one N0]; linarith
  · have : b ≤ a * p / 8 := min_le_right _ _
    rw [div_mul_cancel₀ _ N0.ne']; linarith

/-! ### Schedules -/

/-- A schedule: how much is asked in each episode, whatever is answered. -/
def fixed (t : ℕ → ℝ≥0) : ∀ n, Plan n
  | 0 => PUnit.unit
  | n + 1 => (t 0, fun _ => fixed (fun i => t (i + 1)) n)

/-- The mean of `|y|` at width 1. -/
noncomputable def K : ℝ := ∫ y, |y| ∂gaussianReal 0 1

lemma K_eq : K = √(2 / Real.pi) := by
  have h : ∫ x in Set.Ioi (0 : ℝ), x * Real.exp (-(1 / 2 * x ^ 2)) = 1 := by
    have c := integral_mul_cexp_neg_mul_sq (b := (1 / 2 : ℂ)) (by norm_num)
    have d : ((∫ x in Set.Ioi (0 : ℝ), x * Real.exp (-(1 / 2 * x ^ 2)) : ℝ) : ℂ) = 1 := by
      rw [← integral_complex_ofReal, ← show (2 * (1 / 2 : ℂ))⁻¹ = 1 by norm_num, ← c]
      congr 1; ext x; push_cast; congr 2; ring
    exact_mod_cast d
  have e : ∫ y : ℝ, (√(2 * Real.pi))⁻¹ * (|y| * Real.exp (-(1 / 2 * |y| ^ 2))) = (√(2 * Real.pi))⁻¹ * 2 := by
    rw [integral_const_mul, integral_comp_abs (f := fun x => x * Real.exp (-(1 / 2 * x ^ 2))), h, mul_one]
  rw [K, integral_gaussianReal_eq_integral_smul one_ne_zero]
  have e2 : ∀ y : ℝ, gaussianPDFReal 0 1 y • |y| = (√(2 * Real.pi))⁻¹ * (|y| * Real.exp (-(1 / 2 * |y| ^ 2))) := fun y => by
    rw [gaussianPDFReal_def, smul_eq_mul, sq_abs]; simp only [NNReal.coe_one, mul_one, sub_zero]
    rw [show -y ^ 2 / 2 = -(1 / 2 * y ^ 2) by ring]; ring
  simp_rw [e2]; rw [e]
  have p0 := Real.pi_pos
  rw [eq_comm, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
  have := Real.mul_self_sqrt (show 0 ≤ 2 * Real.pi by positivity)
  field_simp; nlinarith

lemma K_low : 3 / 4 ≤ K := by
  rw [K_eq]; refine Real.le_sqrt_of_sq_le ?_
  rw [le_div_iff₀ Real.pi_pos]; linarith [Real.pi_lt_d2]
lemma K_high : K ≤ 1 := by have := abs_le_root 1; simpa [K] using this

lemma scale (w : ℝ≥0) : ∫ y, |y| ∂gaussianReal 0 w = K * √w := by
  have h : gaussianReal 0 w = (gaussianReal 0 1).map (√(w : ℝ) * ·) := by
    rw [gaussianReal_map_const_mul]; congr 1
    · simp
    · ext; simp
  rw [h, integral_map (by fun_prop) (by fun_prop), K, ← integral_mul_const]
  exact integral_congr_ae (.of_forall fun y => by simp only [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]; ring)

/-- To be told twice is to be told once of both. -/
lemma flow {f : ℝ → ℝ≥0∞} (hf : Measurable f) (m : ℝ) (v w : ℝ≥0) : ∫⁻ x, ∫⁻ y, f y ∂gaussianReal x v ∂gaussianReal m w = ∫⁻ y, f y ∂gaussianReal m (w + v) := by
  have h : gaussianReal m (w + v) = (gaussianReal m w).conv (gaussianReal 0 v) := by rw [gaussianReal_conv_gaussianReal, add_zero]
  rw [h, Measure.lintegral_conv hf]
  refine lintegral_congr fun x => ?_
  rw [show gaussianReal x v = (gaussianReal 0 v).map (x + ·) by rw [gaussianReal_map_const_add, zero_add], lintegral_map hf (by fun_prop)]

lemma meas_step {f : ℝ → ℝ≥0∞} (hf : Measurable f) (v : ℝ≥0) : Measurable fun x => ∫⁻ y, f y ∂gaussianReal x v :=
  (Measure.measurable_lintegral hf).comp (measurable_gaussianReal.comp (measurable_id.prodMk measurable_const))

/-- How far the mean has moved from 0, squared and in the mean, when `q` is known and 1 was. -/
noncomputable def past (q : ℝ≥0) : ℝ≥0 := 1 - q⁻¹

lemma past_add {q : ℝ≥0} (hq : 1 ≤ q) : past q + q⁻¹ = 1 := tsub_add_cancel_of_le (inv_le_one_of_one_le₀ hq)
lemma past_moves {q : ℝ≥0} (hq : 1 ≤ q) (t : ℝ≥0) : past q + moves q t = past (q + t) := by
  have h1 : (q + t)⁻¹ ≤ q⁻¹ := inv_anti₀ (one_pos.trans_le hq) (le_add_of_nonneg_right zero_le)
  have h2 : q⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hq
  ext; rw [NNReal.coe_add, past, past, moves, NNReal.coe_sub h2, NNReal.coe_sub h1, NNReal.coe_sub (h1.trans h2)]; ring

lemma meas_abs (w : ℝ≥0) : Measurable fun m => ∫⁻ y, ENNReal.ofReal |y| ∂gaussianReal m w := meas_step (by fun_prop) w

lemma abs_lint (m : ℝ) (w : ℝ≥0) : ∫⁻ y, ENNReal.ofReal |y| ∂gaussianReal m w = ENNReal.ofReal (∫ y, |y| ∂gaussianReal m w) :=
  (ofReal_integral_eq_lintegral_ofReal (int_abs m w) (.of_forall fun _ => abs_nonneg _)).symm

lemma meas_mean (w : ℝ≥0) : Measurable fun m => ∫ y, |y| ∂gaussianReal m w := by
  have h := (meas_abs w).ennreal_toReal
  have e : (fun m => ∫ y, |y| ∂gaussianReal m w) = fun m => (∫⁻ y, ENNReal.ofReal |y| ∂gaussianReal m w).toReal := by
    ext m; rw [abs_lint, ENNReal.toReal_ofReal (integral_nonneg fun _ => abs_nonneg _)]
  rwa [e]

lemma cert_meas (w : ℝ≥0) : Measurable fun m => cert m w := (meas_mean w).sub (by fun_prop)

/-- **The certainty loss after a schedule**, in the mean over what is answered. -/
lemma cert_mean {q : ℝ≥0} (hq : 1 ≤ q) {t : ℝ} (ht : 0 ≤ t) : ∫⁻ m, ENNReal.ofReal (t + cert m q⁻¹) ∂gaussianReal 0 (past q) = ENNReal.ofReal (t + K * (1 - √(past q))) := by
  have g : ∫⁻ m, ENNReal.ofReal (∫ y, |y| ∂gaussianReal m q⁻¹) ∂gaussianReal 0 (past q) = ENNReal.ofReal K := by
    simp_rw [← abs_lint]; rw [flow (by fun_prop), past_add hq, abs_lint]; rfl
  have n0 : ∀ m, 0 ≤ ∫ y, |y| ∂gaussianReal m q⁻¹ := fun m => integral_nonneg fun _ => abs_nonneg _
  have i1 : Integrable (fun m => ∫ y, |y| ∂gaussianReal m q⁻¹) (gaussianReal 0 (past q)) := by
    refine ⟨(meas_mean _).aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (.of_forall n0), g]; exact ENNReal.ofReal_lt_top
  have k0 : 0 ≤ K := (by norm_num : (0 : ℝ) ≤ 3 / 4).trans K_low
  have e1 : ∫ m, (∫ y, |y| ∂gaussianReal m q⁻¹) ∂gaussianReal 0 (past q) = K := by
    rw [integral_eq_lintegral_of_nonneg_ae (.of_forall n0) i1.1, g, ENNReal.toReal_ofReal k0]
  have i2 : Integrable (fun m => cert m q⁻¹) (gaussianReal 0 (past q)) := i1.sub (int_abs _ _)
  have i3 : Integrable (fun m => t + cert m q⁻¹) (gaussianReal 0 (past q)) := (integrable_const t).add i2
  rw [← ofReal_integral_eq_lintegral_ofReal i3 (.of_forall fun m => add_nonneg ht (cert_nonneg _ _)), integral_add (integrable_const t) i2]
  congr 1; simp only [cert]; rw [integral_sub i1 (int_abs _ _), e1, scale]; simp; ring

/-- What a schedule costs from `q` known on, by the mean 0 at first and width 1. -/
noncomputable def sched : ℕ → (ℕ → ℝ≥0) → ℝ≥0 → ℝ
  | 0, _, _ => 0
  | n + 1, t, q => t 0 + K * (1 - √(past q)) + sched n (fun i => t (i + 1)) (q + t 0)

lemma past_le (q : ℝ≥0) : √(past q : ℝ) ≤ 1 := Real.sqrt_le_one.2 (by exact_mod_cast tsub_le_self)
lemma K_pos : 0 < K := lt_of_lt_of_le (by norm_num) K_low

lemma sched_nonneg : ∀ n t q, 0 ≤ sched n t q
  | 0, _, _ => le_rfl
  | n + 1, t, q => add_nonneg (add_nonneg (NNReal.coe_nonneg (t 0)) (mul_nonneg K_pos.le (sub_nonneg.2 (past_le q)))) (sched_nonneg n _ _)

lemma fixed_meas : ∀ n t q, Measurable fun m => lose 1 n (fixed t n) m q
  | 0, _, _ => measurable_const
  | n + 1, t, q => by
    change Measurable fun m => ENNReal.ofReal (1 * t 0 + cert m q⁻¹) + ∫⁻ y, lose 1 n (fixed (fun i => t (i + 1)) n) y (q + t 0) ∂gaussianReal m (moves q (t 0))
    exact ((cert_meas _).const_add _).ennreal_ofReal.add (meas_step (fixed_meas n _ _) _)

lemma fixed_go : ∀ n t q, 1 ≤ q → ∫⁻ m, lose 1 n (fixed t n) m q ∂gaussianReal 0 (past q) = ENNReal.ofReal (sched n t q)
  | 0, _, _, _ => by simp [lose, sched]
  | n + 1, t, q, hq => by
    change ∫⁻ m, (ENNReal.ofReal (1 * t 0 + cert m q⁻¹) + ∫⁻ y, lose 1 n (fixed (fun i => t (i + 1)) n) y (q + t 0) ∂gaussianReal m (moves q (t 0))) ∂gaussianReal 0 (past q) = _
    rw [lintegral_add_left ((cert_meas _).const_add _).ennreal_ofReal, one_mul, cert_mean hq (NNReal.coe_nonneg (t 0)), flow (fixed_meas n _ _), past_moves hq, fixed_go n _ _ (hq.trans (le_add_of_nonneg_right zero_le)),
      ← ENNReal.ofReal_add (add_nonneg (NNReal.coe_nonneg (t 0)) (mul_nonneg K_pos.le (sub_nonneg.2 (past_le q)))) (sched_nonneg _ _ _)]
    rfl

/-- **What a schedule loses**, exactly. -/
theorem fixed_loses (n : ℕ) (t : ℕ → ℝ≥0) : lose 1 n (fixed t n) 0 1 = ENNReal.ofReal (sched n t 1) := by
  have h := fixed_go n t 1 le_rfl
  rwa [show past 1 = 0 by simp [past], gaussianReal_zero_var, lintegral_dirac] at h

/-- What a schedule asks in all. -/
def all (n : ℕ) (t : ℕ → ℝ≥0) : ℝ≥0 := ∑ i ∈ range n, t i

lemma past_mono {q r : ℝ≥0} (hq : 0 < q) (h : q ≤ r) : √(past q : ℝ) ≤ √(past r) :=
  Real.sqrt_le_sqrt (by exact_mod_cast tsub_le_tsub_left (inv_anti₀ hq h) 1)

/-- No schedule loses less than had it all been told at once, and before the first episode. -/
lemma sched_low : ∀ n t q, 0 < q → all n t + n * (K * (1 - √(past (q + all n t)))) ≤ sched n t q
  | 0, _, _, _ => by simp [sched, all]
  | n + 1, t, q, hq => by
    have h := sched_low n (fun i => t (i + 1)) (q + t 0) (hq.trans_le (le_add_of_nonneg_right zero_le))
    have e : all (n + 1) t = t 0 + all n fun i => t (i + 1) := by rw [all, sum_range_succ', add_comm]; rfl
    have m := past_mono hq (le_add_of_nonneg_right (zero_le (a := all (n + 1) t)))
    rw [e, ← add_assoc] at *
    rw [sched]; push_cast at h ⊢
    nlinarith [mul_le_mul_of_nonneg_left m K_pos.le]

lemma past_coe {q : ℝ≥0} (hq : 1 ≤ q) : (past q : ℝ) = 1 - 1 / q := by
  rw [past, NNReal.coe_sub (inv_le_one_of_one_le₀ hq)]; push_cast; rw [one_div]

lemma root_low {q : ℝ≥0} (hq : 1 ≤ q) : 1 / (2 * (q : ℝ)) ≤ 1 - √(past q) := by
  have q1 : (1 : ℝ) ≤ q := by exact_mod_cast hq
  have h1 : (1 : ℝ) / q ≤ 1 := by rw [div_le_one (by linarith)]; exact q1
  have : √(past q : ℝ) ≤ 1 - 1 / (2 * (q : ℝ)) := by
    have e : (1 : ℝ) / (2 * q) = 1 / q / 2 := by field_simp
    rw [past_coe hq, e]; exact Real.sqrt_le_iff.2 ⟨by linarith, by nlinarith [sq_nonneg (1 / (q : ℝ))]⟩
  linarith

lemma root_high {q : ℝ≥0} (hq : 1 ≤ q) : 1 - √(past q) ≤ 1 / (q : ℝ) := by
  have q1 : (1 : ℝ) ≤ q := by exact_mod_cast hq
  have h1 : (1 : ℝ) / q ≤ 1 := by rw [div_le_one (by linarith)]; exact q1
  have h0 : (0 : ℝ) < 1 / q := by positivity
  have : 1 - 1 / (q : ℝ) ≤ √(past q) := by rw [past_coe hq]; exact Real.le_sqrt_of_sq_le (by nlinarith)
  linarith

/-- **Every fixed schedule loses the root of the episodes**, from the mean 0 and width 1, a telling at 1. -/
theorem schedule_loses (n : ℕ) (t : ℕ → ℝ≥0) : ENNReal.ofReal (√(2 * K * n) - 1) ≤ lose 1 n (fixed t n) 0 1 := by
  rw [fixed_loses]; refine ENNReal.ofReal_le_ofReal ?_
  have h := sched_low n t 1 one_pos
  have r := root_low (q := 1 + all n t) (le_add_of_nonneg_right zero_le)
  have a0 : (0 : ℝ) ≤ all n t := NNReal.coe_nonneg _
  push_cast at r
  have r2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left r K_pos.le) (Nat.cast_nonneg (α := ℝ) n)
  set Q : ℝ := 1 + all n t with hQ
  have Q0 : 0 < Q := by linarith
  have am : √(2 * K * n) ≤ Q + n * (K * (1 / (2 * Q))) := by
    refine Real.sqrt_le_iff.2 ⟨by have := K_pos; positivity, ?_⟩
    have e : Q * (n * (K * (1 / (2 * Q)))) = n * K / 2 := by field_simp
    nlinarith [sq_nonneg (Q - n * (K * (1 / (2 * Q))))]
  linarith

/-- All of `T` in the first episode. -/
def front (T : ℝ≥0) (i : ℕ) : ℝ≥0 := if i = 0 then T else 0

lemma sched_none : ∀ n q, sched n (fun _ => 0) q = n * (K * (1 - √(past q)))
  | 0, _ => by simp [sched]
  | n + 1, q => by rw [sched, add_zero, sched_none n q]; push_cast; ring

lemma sched_front (n : ℕ) (T : ℝ≥0) : sched (n + 1) (front T) 1 = T + K + n * (K * (1 - √(past (1 + T)))) := by
  have e : (fun i => front T (i + 1)) = fun _ => 0 := by ext; simp [front]
  rw [sched, e, sched_none]; simp [front, past]

/-- **A best schedule asks for all of it in the first episode**, and that is the root of the episodes. So an agent that lives the first episode of a best schedule and then chooses anew, however well, has already lost as much as the schedules do. -/
theorem all_at_once (n : ℕ) (hn : 0 < n) {t : ℕ → ℝ≥0} (best : ∀ t', lose 1 (n + 1) (fixed t (n + 1)) 0 1 ≤ lose 1 (n + 1) (fixed t' (n + 1)) 0 1) :
    √n / 8 - 1 ≤ t 0 ∧ ∀ then' : ℝ → Plan n, ENNReal.ofReal (√n / 8 - 1) ≤ lose 1 (n + 1) (t 0, then') 0 1 := by
  have b : ∀ T, sched (n + 1) t 1 ≤ T + K + n * (K * (1 - √(past (1 + T)))) := fun T => by
    have h := best (front T)
    rw [fixed_loses, fixed_loses, ENNReal.ofReal_le_ofReal_iff (sched_nonneg _ _ _)] at h
    rwa [sched_front] at h
  obtain ⟨n, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  have K0 := K_pos
  have first : t 0 = all (n + 2) t := by
    have h := b (all (n + 2) t)
    have l := sched_low n (fun i => t (i + 1 + 1)) (1 + t 0 + t 1) (by positivity)
    have e : all (n + 2) t = t 0 + (t 1 + all n fun i => t (i + 1 + 1)) := by
      rw [all, sum_range_succ', sum_range_succ', all, add_comm, add_comm (∑ i ∈ range n, _)]
    have e' : 1 + t 0 + t 1 + all n (fun i => t (i + 1 + 1)) = 1 + all (n + 2) t := by rw [e]; ring
    have ec : (all (n + 2) t : ℝ) = t 0 + (t 1 + all n fun i => t (i + 1 + 1)) := by exact_mod_cast e
    rw [e'] at l
    have p1 : past 1 = 0 := by simp [past]
    simp only [sched, zero_add, p1, NNReal.coe_zero, Real.sqrt_zero] at h
    push_cast at h
    have k : K * √(past (1 + all (n + 2) t)) ≤ K * √(past (1 + t 0)) := by nlinarith
    have k1 := le_of_mul_le_mul_left k K0
    rw [Real.sqrt_le_sqrt_iff (NNReal.coe_nonneg _), NNReal.coe_le_coe] at k1
    refine le_antisymm (by rw [e]; exact le_add_of_nonneg_right zero_le) ?_
    have o1 : ∀ x : ℝ≥0, 1 ≤ 1 + x := fun x => le_add_of_nonneg_right zero_le
    have k2 : (past (1 + all (n + 2) t) : ℝ) ≤ past (1 + t 0) := by exact_mod_cast k1
    rw [past_coe (o1 _), past_coe (o1 _)] at k2
    have k3 : (1 : ℝ) / ((1 + t 0 : ℝ≥0) : ℝ) ≤ 1 / ((1 + all (n + 2) t : ℝ≥0) : ℝ) := by linarith
    rw [one_div_le_one_div (by positivity) (by positivity), NNReal.coe_le_coe] at k3
    exact le_of_add_le_add_left k3
  have low := sched_low (n + 2) t 1 one_pos
  rw [← first] at low
  have r := root_low (q := 1 + t 0) (le_add_of_nonneg_right zero_le)
  obtain ⟨X, hX⟩ : ∃ X : ℝ≥0, (X : ℝ) = √((n + 1 : ℕ) : ℝ) := ⟨⟨_, Real.sqrt_nonneg _⟩, rfl⟩
  have up := b X
  have rh := root_high (q := 1 + X) (le_add_of_nonneg_right zero_le)
  rw [NNReal.coe_add, NNReal.coe_one] at rh
  have pn : √(past (1 + X) : ℝ) ≤ 1 := past_le _
  generalize √(past (1 + X) : ℝ) = P at up rh pn
  rw [hX] at up rh
  set x : ℝ := √((n + 1 : ℕ) : ℝ) with hx
  have xx : x * x = ((n + 1 : ℕ) : ℝ) := Real.mul_self_sqrt (Nat.cast_nonneg _)
  have x1 : 1 ≤ x := Real.one_le_sqrt.2 (by push_cast; linarith [Nat.cast_nonneg (α := ℝ) n])
  have u2 : ((n + 1 : ℕ) : ℝ) * (K * (1 - P)) ≤ x := by
    have h1 : K * (1 - P) ≤ 1 / (1 + x) := (mul_le_of_le_one_left (sub_nonneg.2 pn) K_high).trans rh
    refine (mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg _)).trans ?_
    rw [← xx, mul_one_div, div_le_iff₀ (by linarith)]; nlinarith
  have T0 : (0 : ℝ) ≤ t 0 := NNReal.coe_nonneg _
  push_cast at r
  have l2 : ((n + 1 : ℕ) : ℝ) * (3 / 4 * (1 / (2 * (1 + (t 0 : ℝ))))) ≤ ((n + 2 : ℕ) : ℝ) * (K * (1 - √(past (1 + t 0)))) :=
    mul_le_mul (by push_cast; linarith) (mul_le_mul K_low r (by positivity) K0.le) (by positivity) (Nat.cast_nonneg _)
  have u3 : sched (n + 1 + 1) t 1 ≤ 3 * x := by linarith [K_high]
  have key : x * x * (3 / 4 * (1 / (2 * (1 + (t 0 : ℝ))))) ≤ 3 * x := by rw [xx]; exact (l2.trans (by linarith)).trans u3
  have key2 : x / 8 ≤ 1 + t 0 := by
    have : x * (3 / 4 * (1 / (2 * (1 + (t 0 : ℝ))))) ≤ 3 := le_of_mul_le_mul_left (by linarith) (by linarith : 0 < x)
    rw [show x * (3 / 4 * (1 / (2 * (1 + (t 0 : ℝ))))) = 3 / 8 * x / (1 + t 0) by field_simp; ring, div_le_iff₀ (by linarith)] at this
    linarith
  refine ⟨by linarith, fun f => ?_⟩
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (le_add_of_nonneg_right zero_le)
  have := cert_nonneg 0 (1 : ℝ≥0)⁻¹
  change _ ≤ 1 * (t 0 : ℝ) + cert 0 (1 : ℝ≥0)⁻¹
  linarith

/-! ### An agent that goes by its answers -/

/-- Ask `t` now, and then do by the new mean what `f` says. -/
def ask {n : ℕ} (t : ℝ≥0) (f : ℝ → Plan n) : Plan (n + 1) := (t, f)

/-- Ask till 4, 16, 64, … is known, up to `4 ^ k`, but end as soon as the mean is `z` widths off the corner; then live by the mean. -/
noncomputable def goes (z : ℝ) (k : ℕ) : ∀ n, ℕ → ℝ → Plan n
  | 0, _, _ => PUnit.unit
  | n + 1, i, m => if i < k ∧ |m| < z / 2 ^ i then ask (3 * 4 ^ i) (goes z k n (i + 1)) else ask 0 (goes z k n i)

lemma goes_on {z : ℝ} {k n i : ℕ} {m : ℝ} (h : i < k ∧ |m| < z / 2 ^ i) : lose 1 (n + 1) (goes z k (n + 1) i m) m (4 ^ i) =
    ENNReal.ofReal (1 * ((3 * 4 ^ i : ℝ≥0) : ℝ) + cert m (4 ^ i)⁻¹) + ∫⁻ y, lose 1 n (goes z k n (i + 1) y) y (4 ^ i + 3 * 4 ^ i) ∂gaussianReal m (moves (4 ^ i) (3 * 4 ^ i)) := by
  rw [goes, ite_eq_left h]; rfl

lemma moves_none (p : ℝ≥0) : moves p 0 = 0 := by simp [moves]

lemma goes_ends {z : ℝ} {k i : ℕ} {m : ℝ} (h : ¬ (i < k ∧ |m| < z / 2 ^ i)) : ∀ n, lose 1 n (goes z k n i m) m (4 ^ i) = n * ENNReal.ofReal (cert m (4 ^ i)⁻¹)
  | 0 => by simp [lose]
  | n + 1 => by
    have e : lose 1 (n + 1) (goes z k (n + 1) i m) m (4 ^ i) = ENNReal.ofReal (1 * ((0 : ℝ≥0) : ℝ) + cert m (4 ^ i)⁻¹) + ∫⁻ y, lose 1 n (goes z k n i y) y (4 ^ i + 0) ∂gaussianReal m (moves (4 ^ i) 0) := by
      rw [goes, ite_eq_right h]; rfl
    rw [e, moves_none, gaussianReal_zero_var, lintegral_dirac, add_zero, goes_ends h n]; push_cast; simp only [mul_zero, zero_add]; ring

/-- Is the mean still within `z` widths? -/
noncomputable def near (z : ℝ) (i : ℕ) : ℝ → ℝ≥0∞ := Set.indicator {m | |m| < z / 2 ^ i} fun _ => 1

lemma near_meas (z i) : Measurable (near z i) := measurable_const.indicator (measurableSet_lt (by fun_prop) measurable_const)

/-- A bound with no word of ending: the process that always asks, and pays only while near. -/
noncomputable def pays (z : ℝ) (N : ℕ) : ℕ → ℕ → ℝ → ℝ≥0∞
  | 0, i, m => near z i m * ENNReal.ofReal (N / 2 ^ i)
  | d + 1, i, m => near z i m * ENNReal.ofReal (4 * 4 ^ i) + ∫⁻ y, pays z N d (i + 1) y ∂gaussianReal m (moves (4 ^ i) (3 * 4 ^ i))

lemma pays_meas (z N) : ∀ d i, Measurable (pays z N d i)
  | 0, i => (near_meas z i).mul_const _
  | d + 1, i => ((near_meas z i).mul_const _).add (meas_step (pays_meas z N d (i + 1)) _)

lemma width (i : ℕ) : √(((4 ^ i : ℝ≥0)⁻¹ : ℝ≥0) : ℝ) = 1 / 2 ^ i := by
  push_cast; rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), div_mul_div_comm, ← mul_pow]; norm_num

lemma goes_pays {z : ℝ} (hz : 1 ≤ z) (N : ℕ) : ∀ d i n m, n ≤ N → lose 1 n (goes z (i + d) n i m) m (4 ^ i) ≤ N * ENNReal.ofReal (Real.exp (-(z ^ 2 / 2))) + pays z N d i m := by
  intro d
  have off : ∀ (i n k : ℕ) (m : ℝ), n ≤ N → z / 2 ^ i ≤ |m| → lose 1 n (goes z k n i m) m (4 ^ i) ≤ N * ENNReal.ofReal (Real.exp (-(z ^ 2 / 2))) := fun i n k m hn hm => by
    rw [goes_ends (fun h => absurd h.2 (not_lt.2 hm))]
    refine mul_le_mul' (by exact_mod_cast hn) (ENNReal.ofReal_le_ofReal ?_)
    refine (cert_far (inv_pos.2 (by positivity)) hz (by rw [width]; rwa [mul_one_div])).trans ?_
    rw [width]; exact mul_le_of_le_one_left (Real.exp_pos _).le (by rw [div_le_one (by positivity)]; exact one_le_pow₀ (by norm_num))
  induction d with
  | zero =>
    intro i n m hn
    rcases le_or_gt (z / 2 ^ i) |m| with h | h
    · exact (off i n _ m hn h).trans (le_add_of_nonneg_right zero_le)
    · rw [goes_ends (fun h' => absurd h'.1 (by omega))]
      refine le_trans ?_ (le_add_of_nonneg_left zero_le)
      rw [pays, near, Set.indicator_of_mem (by exact h), one_mul, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
      refine ENNReal.ofReal_le_ofReal ?_
      have c := cert_le m (4 ^ i)⁻¹; rw [width] at c
      rw [← mul_one_div]; exact mul_le_mul (by exact_mod_cast hn) c (cert_nonneg _ _) (Nat.cast_nonneg _)
  | succ d ih =>
    intro i n m hn
    rcases le_or_gt (z / 2 ^ i) |m| with h | h
    · exact (off i n _ m hn h).trans (le_add_of_nonneg_right zero_le)
    · rcases n with _ | n
      · simp [lose]
      rw [goes_on ⟨by omega, h⟩, pays, near, Set.indicator_of_mem (by exact h), one_mul, one_mul]
      refine le_trans ?_ (le_of_eq (add_left_comm _ _ _))
      refine add_le_add (ENNReal.ofReal_le_ofReal ?_) ?_
      · have c := cert_le m (4 ^ i)⁻¹; rw [width] at c
        have c1 : (1 : ℝ) / 2 ^ i ≤ 1 := by rw [div_le_one (by positivity)]; exact one_le_pow₀ (by norm_num)
        have c2 : (1 : ℝ) ≤ 4 ^ i := one_le_pow₀ (by norm_num)
        push_cast; linarith
      · have e : (4 ^ i + 3 * 4 ^ i : ℝ≥0) = 4 ^ (i + 1) := by ring
        rw [e, show i + (d + 1) = i + 1 + d by ring]
        refine (lintegral_mono fun y => ih (i + 1) n y (by omega)).trans (le_of_eq ?_)
        rw [lintegral_add_left measurable_const]; simp

/-- The mean is seldom near, when much is known and little was. -/
lemma near_seldom {z : ℝ} (hz : 0 ≤ z) (i : ℕ) : ∫⁻ y, near z (i + 1) y ∂gaussianReal 0 (past (4 ^ (i + 1))) ≤ ENNReal.ofReal (z / 2 ^ (i + 1)) := by
  set w := past (4 ^ (i + 1)) with hw
  set r := z / 2 ^ (i + 1) with hr
  have r0 : 0 ≤ r := by positivity
  have four : (4 : ℝ) ≤ 4 ^ (i + 1) := by rw [pow_succ]; linarith [one_le_pow₀ (M₀ := ℝ) (a := 4) (n := i) (by norm_num)]
  have wl : 3 / 4 ≤ (w : ℝ) := by
    rw [hw, past_coe (one_le_pow₀ (by norm_num))]; push_cast
    have : (1 : ℝ) / 4 ^ (i + 1) ≤ 1 / 4 := one_div_le_one_div_of_le (by norm_num) four
    linarith
  have w0 : w ≠ 0 := fun h => by rw [h] at wl; norm_num at wl
  have pd : ∀ y, gaussianPDFReal 0 w y ≤ 1 / 2 := fun y => by
    rw [gaussianPDFReal_def]; simp only
    have h1 : 2 ≤ √(2 * Real.pi * w) := Real.le_sqrt_of_sq_le (by nlinarith [Real.pi_gt_three])
    calc _ ≤ (√(2 * Real.pi * w))⁻¹ * 1 := by gcongr; exact Real.exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg (by nlinarith [sq_nonneg (y - 0)]) (by positivity))
      _ ≤ _ := by rw [mul_one, one_div]; exact inv_anti₀ (by norm_num) h1
  have ms : MeasurableSet {m : ℝ | |m| < r} := measurableSet_lt (by fun_prop) measurable_const
  rw [near, lintegral_indicator_const ms, one_mul, gaussianReal_apply 0 w0]
  calc _ ≤ ∫⁻ _ in {m : ℝ | |m| < r}, ENNReal.ofReal (1 / 2) := lintegral_mono fun y => ENNReal.ofReal_le_ofReal (pd y)
    _ = ENNReal.ofReal (1 / 2) * volume {m : ℝ | |m| < r} := by rw [setLIntegral_const]
    _ = ENNReal.ofReal (1 / 2) * ENNReal.ofReal (r - -r) := by
      congr 1; rw [← Real.volume_Ioo]; congr 1; ext m; simp [abs_lt]
    _ = _ := by rw [← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring

lemma pays_sum {z : ℝ} (hz : 0 ≤ z) (N : ℕ) : ∀ d i, ∫⁻ y, pays z N d (i + 1) y ∂gaussianReal 0 (past (4 ^ (i + 1))) ≤ ENNReal.ofReal (4 * z * (2 ^ (i + 1 + d) - 2 ^ (i + 1)) + N * z / 4 ^ (i + 1 + d)) := by
  have p2 : ∀ i : ℕ, (4 : ℝ) ^ i = 2 ^ i * 2 ^ i := fun i => by rw [← mul_pow]; norm_num
  intro d
  induction d with
  | zero =>
    intro i; simp only [pays]
    rw [lintegral_mul_const _ (near_meas _ _)]
    refine (mul_le_mul' (near_seldom hz i) le_rfl).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_mul (by positivity), p2]; congr 1; simp only [add_zero]; field_simp; ring
  | succ d ih =>
    intro i; simp only [pays]
    have one : (1 : ℝ≥0) ≤ 4 ^ (i + 1) := one_le_pow₀ (by norm_num)
    rw [lintegral_add_left ((near_meas _ _).mul_const _), lintegral_mul_const _ (near_meas _ _), flow (pays_meas z N d (i + 1 + 1)), past_moves one, show (4 ^ (i + 1) + 3 * 4 ^ (i + 1) : ℝ≥0) = 4 ^ (i + 1 + 1) by ring]
    refine (add_le_add (mul_le_mul' (near_seldom hz i) le_rfl) (ih (i + 1))).trans (le_of_eq ?_)
    have g : (2 : ℝ) ^ (i + 1 + 1) ≤ 2 ^ (i + 1 + 1 + d) := pow_le_pow_right₀ (by norm_num) (by omega)
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (add_nonneg (mul_nonneg (by positivity) (sub_nonneg.2 g)) (by positivity)), show i + 1 + (d + 1) = i + 1 + 1 + d by ring]
    congr 1
    have : z / 2 ^ (i + 1) * (4 * 4 ^ (i + 1)) = 4 * z * 2 ^ (i + 1) := by rw [p2 (i + 1)]; field_simp
    rw [this, pow_succ 2 (i + 1)]; ring

/-- **An agent that goes by its answers loses the third root of the episodes, and a root of their log.** `N = 8 ^ (k + 1)`, from the mean 0 and width 1, a telling at 1. -/
theorem goes_loses (k : ℕ) : lose 1 (8 ^ (k + 1)) (goes (3 * √(k + 2)) (k + 1) (8 ^ (k + 1)) 0 0) 0 1 ≤ ENNReal.ofReal (20 * √(k + 2) * 2 ^ (k + 1)) := by
  set z := 3 * √((k : ℝ) + 2) with hz
  have k0 : (0 : ℝ) ≤ k := Nat.cast_nonneg _
  have s1 : 1 ≤ √((k : ℝ) + 2) := Real.one_le_sqrt.2 (by linarith)
  have ss : √((k : ℝ) + 2) ^ 2 = k + 2 := Real.sq_sqrt (by linarith)
  have z1 : 1 ≤ z := by linarith
  have h := goes_pays z1 (8 ^ (k + 1)) (k + 1) 0 (8 ^ (k + 1)) 0 le_rfl
  rw [zero_add, pow_zero] at h
  refine h.trans ?_
  have tail : ((8 ^ (k + 1) : ℕ) : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(z ^ 2 / 2))) ≤ ENNReal.ofReal 1 := by
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have e8 : (8 : ℝ) ≤ Real.exp 3 := by
      have : Real.exp 3 = Real.exp 1 ^ 3 := by rw [← Real.exp_natCast_mul]; norm_num
      rw [this]; exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp (1 : ℝ)] : (2 : ℝ) ≤ Real.exp 1) 3)
    have e9 : ((8 ^ (k + 1) : ℕ) : ℝ) ≤ Real.exp (z ^ 2 / 2) := by
      push_cast
      calc (8 : ℝ) ^ (k + 1) ≤ Real.exp 3 ^ (k + 1) := pow_le_pow_left₀ (by norm_num) e8 _
        _ = Real.exp (((k + 1 : ℕ) : ℝ) * 3) := (Real.exp_natCast_mul _ _).symm
        _ ≤ _ := Real.exp_le_exp.2 (by rw [hz, mul_pow, ss]; push_cast; linarith)
    rw [Real.exp_neg]; exact mul_inv_le_one_of_le₀ e9 (Real.exp_pos _).le
  have first : pays z (8 ^ (k + 1)) (k + 1) 0 0 ≤ ENNReal.ofReal 4 + ENNReal.ofReal (4 * z * (2 ^ (0 + 1 + k) - 2 ^ (0 + 1)) + ((8 ^ (k + 1) : ℕ) : ℝ) * z / 4 ^ (0 + 1 + k)) := by
    rw [pays]
    refine add_le_add ?_ ?_
    · refine (mul_le_mul' (Set.indicator_le_self' (fun _ _ => zero_le) _ : near z 0 0 ≤ 1) le_rfl).trans (by simp)
    · have := pays_sum (by linarith : 0 ≤ z) (8 ^ (k + 1)) k 0
      have e : moves (4 ^ 0) (3 * 4 ^ 0) = past (4 ^ (0 + 1)) := by rw [moves, past]; norm_num
      rwa [e]
  refine (add_le_add tail first).trans ?_
  have g : (2 : ℝ) ^ (0 + 1) ≤ 2 ^ (0 + 1 + k) := pow_le_pow_right₀ (by norm_num) (by omega)
  rw [← ENNReal.ofReal_add (by norm_num) (add_nonneg (mul_nonneg (by linarith) (sub_nonneg.2 g)) (by positivity)), ← ENNReal.ofReal_add (by norm_num) (add_nonneg (by norm_num) (add_nonneg (mul_nonneg (by linarith) (sub_nonneg.2 g)) (by positivity)))]
  refine ENNReal.ofReal_le_ofReal ?_
  have e : ((8 ^ (k + 1) : ℕ) : ℝ) * z / 4 ^ (0 + 1 + k) = z * 2 ^ (k + 1) := by
    push_cast; rw [show 0 + 1 + k = k + 1 by ring, div_eq_iff (by positivity), mul_assoc, ← mul_pow, mul_comm]; norm_num
  have p1 : (2 : ℝ) ≤ 2 ^ (k + 1) := by rw [pow_succ]; linarith [one_le_pow₀ (M₀ := ℝ) (a := 2) (n := k) (by norm_num)]
  rw [e, show 0 + 1 + k = k + 1 by ring, hz]
  have sp := mul_le_mul s1 p1 (by norm_num) (by linarith)
  norm_num at sp ⊢; nlinarith

lemma square_le (k : ℕ) (hk : 4 ≤ k) : k ^ 2 ≤ 2 ^ k := by
  induction k, hk using Nat.le_induction with
  | base => norm_num
  | succ k hk ih => rw [pow_succ 2 k]; nlinarith

/-- **No constant.** However great `C`, there are a number of episodes and an agent that goes by its answers, such that every fixed schedule loses `C` times as much. -/
theorem no_constant (C : ℝ) (hC : 0 ≤ C) : ∃ (n : ℕ) (s : Plan n), ∀ t, ENNReal.ofReal C * lose 1 n s 0 1 ≤ lose 1 n (fixed t n) 0 1 := by
  obtain ⟨M, hM⟩ := exists_nat_ge ((20 * C + 1) ^ 2)
  set k := 2 * M + 4 with hk
  refine ⟨8 ^ (k + 1), _, fun t => (mul_le_mul' le_rfl (goes_loses k)).trans (le_trans ?_ (schedule_loses _ t))⟩
  rw [← ENNReal.ofReal_mul hC]; refine ENNReal.ofReal_le_ofReal ?_
  have k0 : (0 : ℝ) ≤ k := Nat.cast_nonneg _
  have big : (20 * C + 1) ^ 2 * ((k : ℝ) + 2) ≤ 2 ^ (k + 1) := by
    have h1 : ((k : ℝ) + 1) ^ 2 ≤ 2 ^ (k + 1) := by exact_mod_cast square_le (k + 1) (by omega)
    have h2 : (k : ℝ) = 2 * M + 4 := by rw [hk]; push_cast; ring
    have h3 : (20 * C + 1) ^ 2 * ((k : ℝ) + 2) ≤ M * (k + 2) := by gcongr
    have m0 : (0 : ℝ) ≤ M := Nat.cast_nonneg _
    nlinarith
  set P : ℝ := 2 ^ (k + 1) with hP
  have P0 : 0 < P := by positivity
  have P1 : 1 ≤ P := one_le_pow₀ (by norm_num)
  set s := √((k : ℝ) + 2)
  have s1 : 1 ≤ s := Real.one_le_sqrt.2 (by linarith)
  have ss : s ^ 2 = k + 2 := Real.sq_sqrt (by linarith)
  have e : ((8 ^ (k + 1) : ℕ) : ℝ) = P * P * P := by rw [hP, ← mul_pow, ← mul_pow]; norm_num
  have h : (20 * C + 1) * s * P ≤ √(2 * K * ((8 ^ (k + 1) : ℕ) : ℝ)) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [e]
    calc ((20 * C + 1) * s * P) ^ 2 = (20 * C + 1) ^ 2 * (k + 2) * (P * P) := by rw [← ss]; ring
      _ ≤ P * (P * P) := by gcongr
      _ ≤ 2 * K * (P * P * P) := by nlinarith [K_low, mul_pos (mul_pos P0 P0) P0]
  nlinarith [mul_le_mul s1 P1 (by norm_num) (by linarith)]

/-! ### The worst width -/

/-- **Two thirds**, both ways, `N = a r ^ 3` episodes and `a` the price of a telling of one. From width `1 / r` any agent loses `a r ^ 2 / 30`, that is `a ^ (1 / 3) N ^ (2 / 3) / 30`. From any belief at all one ask of `r ^ 2`, and then the mean, loses no more than an episode's certainty loss and twice that. -/
theorem two_thirds {a : ℝ} {r : ℝ≥0} (ha : 0 < a) (hr : 0 < r) {N : ℕ} (hN : (N : ℝ) = a * r ^ 3) :
    (∀ s : Plan N, ENNReal.ofReal (a * r ^ 2 / 30) ≤ lose a N s 0 (r ^ 2)) ∧
      ∀ (m : ℝ) (p : ℝ≥0), 0 < p → lose a N (fixed (front (r ^ 2)) N) m p ≤ ENNReal.ofReal (1 / √p + 2 * (a * r ^ 2)) := by
  have r0 : (0 : ℝ) < r := by exact_mod_cast hr
  constructor
  · intro s
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) (any_agent ha (by positivity) N s)
    refine le_min ?_ ?_
    · push_cast; rw [Real.sqrt_sq r0.le, hN]; exact le_of_eq (by field_simp)
    · push_cast; nlinarith [mul_pos ha (pow_pos r0 2)]
  · intro m p hp
    have p0 : (0 : ℝ) < p := by exact_mod_cast hp
    have rest : ∀ n m q, r ^ 2 ≤ q → lose a n (fixed (fun _ => 0) n) m q ≤ ENNReal.ofReal (n / r) := by
      intro n
      induction n with
      | zero => intro m q _; simp [lose]
      | succ n ih =>
        intro m q hq
        have q0 : (0 : ℝ≥0) < q := lt_of_lt_of_le (by positivity) hq
        change ENNReal.ofReal (a * ((0 : ℝ≥0) : ℝ) + cert m q⁻¹) + ∫⁻ y, lose a n (fixed (fun _ => 0) n) y (q + 0) ∂gaussianReal m (moves q 0) ≤ _
        rw [moves_none, gaussianReal_zero_var, lintegral_dirac, add_zero, show (((n + 1 : ℕ) : ℝ) / r) = 1 / r + n / r by push_cast; ring, ENNReal.ofReal_add (p := 1 / (r : ℝ)) (by positivity) (by positivity)]
        refine add_le_add (ENNReal.ofReal_le_ofReal ?_) (ih m q hq)
        have hq' : (r : ℝ) ^ 2 ≤ q := by exact_mod_cast hq
        have c := cert_le m q⁻¹
        have : √((q⁻¹ : ℝ≥0) : ℝ) ≤ 1 / r := by
          rw [NNReal.coe_inv, Real.sqrt_inv, one_div]
          exact inv_anti₀ r0 (Real.le_sqrt_of_sq_le hq')
        simp; linarith [one_div (r : ℝ)]
    rcases N with _ | n
    · simp [lose]
    have e : (fun i => front (r ^ 2) (i + 1)) = fun _ => 0 := by ext; simp [front]
    change ENNReal.ofReal (a * ((front (r ^ 2) 0 : ℝ≥0) : ℝ) + cert m p⁻¹) + ∫⁻ y, lose a n (fixed (fun i => front (r ^ 2) (i + 1)) n) y (p + front (r ^ 2) 0) ∂gaussianReal m (moves p (front (r ^ 2) 0)) ≤ _
    rw [e]
    refine (add_le_add le_rfl (lintegral_mono fun y => rest n y _ (by simp [front]))).trans ?_
    rw [lintegral_const, measure_univ, mul_one, ← ENNReal.ofReal_add (add_nonneg (by positivity) (cert_nonneg _ _)) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have c := cert_le m p⁻¹
    have c1 : √((p⁻¹ : ℝ≥0) : ℝ) = 1 / √p := by rw [NNReal.coe_inv, Real.sqrt_inv, one_div]
    rw [c1] at c
    have n1 : (n : ℝ) / r ≤ a * r ^ 2 := by rw [div_le_iff₀ r0]; push_cast at hN; nlinarith
    simp only [front, ite_true]; push_cast; linarith
end Adapting
end Bamdp

#print axioms Bamdp.Adapting.any_agent
#print axioms Bamdp.Adapting.two_thirds
#print axioms Bamdp.Adapting.fixed_loses
#print axioms Bamdp.Adapting.schedule_loses
#print axioms Bamdp.Adapting.all_at_once
#print axioms Bamdp.Adapting.goes_loses
#print axioms Bamdp.Adapting.no_constant
