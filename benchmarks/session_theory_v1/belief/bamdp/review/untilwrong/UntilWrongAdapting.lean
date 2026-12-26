import BamdpAdapting
import BamdpPricedEpisodes

/-!
# A reading of `BamdpAdapting`

* `fixed_loses_from`: what a schedule loses, from any mean.
* `none_best`: off the corner, up to `m³ exp(m²/2) / 2` episodes, every schedule that asks at all loses more than never asking.
* `stuck`: so an agent that takes the best schedule anew each episode asks for nothing, learns nothing and stays; and isn't within any constant of an agent that asks 9 once and looks. It holds however little an episode can tell, as fewer schedules are then on offer. (`all_at_once` needs an episode that can tell all.)
* `tells_some`: a body of `PricedEpisodes` that pays `v` or `-v` tells `1 / (L Y²)` an episode at least. So the small model, where living by the mean tells nothing, is no such body. `both_ways`: with `L` acts to live by and two to both sides it is one up to just that.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace Adapting
namespace Checks

/-! ### The certainty loss far from the corner, from both sides -/

lemma cert_up {m : ℝ} {w : ℝ≥0} (hw : 0 < w) (m0 : 0 < m) : cert m w ≤ w / m * Real.exp (-(m ^ 2 / (2 * w))) := by
  have w0 : (0 : ℝ) < w := by exact_mod_cast hw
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
  rw [cert_eq m0.le]
  calc _ ≤ ∫ y, 1 / l * Real.exp (-l * y) ∂gaussianReal m w := integral_mono ((int_abs m w).sub (int_id m w)) ((integrable_exp_mul_gaussianReal _).const_mul _) pt
    _ = _ := by rw [integral_const_mul, mg, hl, one_div_div]

lemma cert_low {m : ℝ} (hm : 1 ≤ m) : 2 / 243 * Real.exp (-(m ^ 2 / 2)) / m ^ 2 ≤ cert m 1 := by
  have m0 : 0 < m := by linarith
  have im : 1 / m ≤ 1 := by rw [div_le_one m0]; exact hm
  have i0 : 0 < 1 / m := by positivity
  have mi : m * (1 / m) = 1 := by field_simp
  have pdf : ∀ y ∈ Set.Icc (-(2 * (1 / m))) (-(1 / m)), 1 / 243 * Real.exp (-(m ^ 2 / 2)) ≤ gaussianPDFReal m 1 y := fun y hy => by
    have p1 := Real.pi_lt_d2
    have e1 : √(2 * Real.pi) ≤ 3 := Real.sqrt_le_iff.2 ⟨by norm_num, by linarith⟩
    have e2 : (0 : ℝ) < √(2 * Real.pi) := by positivity
    have e3 : (1 : ℝ) / 81 ≤ Real.exp (-4) := by
      have h1 : Real.exp 1 ≤ 3 := by have := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 4) (by norm_num); norm_num [Finset.sum_range_succ, Nat.factorial] at this; linarith
      have h2 : Real.exp 4 ≤ 81 := by
        have : Real.exp 4 = Real.exp 1 ^ 4 := by rw [← Real.exp_natCast_mul]; norm_num
        rw [this]; exact (pow_le_pow_left₀ (Real.exp_pos _).le h1 4).trans (by norm_num)
      rw [Real.exp_neg, ← one_div]; exact one_div_le_one_div_of_le (Real.exp_pos _) h2
    have e4 : -(m ^ 2 / 2) + -4 ≤ -(y - m) ^ 2 / 2 := by
      have h1 : -(2 * (1 / m)) ≤ y := hy.1
      have h2 : y ≤ -(1 / m) := hy.2
      have h3 : -(m * y) ≤ 2 := by nlinarith
      have h4 : y ^ 2 ≤ 4 := by nlinarith
      nlinarith
    rw [gaussianPDFReal_def]; simp only [NNReal.coe_one, mul_one]
    calc 1 / 243 * Real.exp (-(m ^ 2 / 2)) = 3⁻¹ * (Real.exp (-(m ^ 2 / 2)) * (1 / 81)) := by ring
      _ ≤ (√(2 * Real.pi))⁻¹ * (Real.exp (-(m ^ 2 / 2)) * Real.exp (-4)) := by gcongr
      _ ≤ _ := by rw [← Real.exp_add]; gcongr
  have me : 1 / m * (1 / 243 * Real.exp (-(m ^ 2 / 2))) ≤ (gaussianReal m 1).real (Set.Icc (-(2 * (1 / m))) (-(1 / m))) := by
    rw [measureReal_def, gaussianReal_apply_eq_integral m one_ne_zero, ENNReal.toReal_ofReal (integral_nonneg fun _ => gaussianPDFReal_nonneg _ _ _)]
    calc _ = ∫ _ in Set.Icc (-(2 * (1 / m))) (-(1 / m)), 1 / 243 * Real.exp (-(m ^ 2 / 2)) := by
          rw [setIntegral_const, smul_eq_mul, measureReal_def, Real.volume_Icc, ENNReal.toReal_ofReal (by linarith)]; ring
      _ ≤ _ := setIntegral_mono_on (integrableOn_const (by simp)) (integrable_gaussianPDFReal m 1).integrableOn measurableSet_Icc pdf
  rw [cert_eq m0.le]
  calc _ = 1 / m * (1 / 243 * Real.exp (-(m ^ 2 / 2))) * (2 * (1 / m)) := by field_simp
    _ ≤ (gaussianReal m 1).real (Set.Icc (-(2 * (1 / m))) (-(1 / m))) * (2 * (1 / m)) := by gcongr
    _ = ∫ y, (Set.Icc (-(2 * (1 / m))) (-(1 / m))).indicator (fun _ => 2 * (1 / m)) y ∂gaussianReal m 1 := by rw [integral_indicator_const _ measurableSet_Icc, smul_eq_mul]
    _ ≤ _ := integral_mono ((integrable_const _).indicator measurableSet_Icc) ((int_abs m 1).sub (int_id m 1)) fun y => by
      by_cases hy : y ∈ Set.Icc (-(2 * (1 / m))) (-(1 / m))
      · simp only [Set.indicator_of_mem hy, Pi.sub_apply]
        have := hy.2
        rw [abs_of_nonpos (by linarith)]; linarith
      · simp only [Set.indicator_of_notMem hy, Pi.sub_apply]; linarith [le_abs_self y]

/-! ### Schedules from any mean -/

/-- The mean of `|y|`. -/
noncomputable def B (m : ℝ) (w : ℝ≥0) : ℝ := ∫ y, |y| ∂gaussianReal m w

lemma B_is (m : ℝ) (w : ℝ≥0) : B m w = |m| + cert m w := by rw [B, cert]; ring

lemma B_step (m : ℝ) (v w : ℝ≥0) : ∫⁻ x, ENNReal.ofReal (B x v) ∂gaussianReal m w = ENNReal.ofReal (B m (w + v)) := by
  simp only [B]; simp_rw [← abs_lint]; exact flow (by fun_prop) _ _ _

lemma B_nonneg (m w) : 0 ≤ B m w := integral_nonneg fun _ => abs_nonneg _

lemma B_int (m : ℝ) (v w : ℝ≥0) : Integrable (fun x => B x v) (gaussianReal m w) := by
  refine ⟨(meas_mean _).aestronglyMeasurable, ?_⟩
  rw [hasFiniteIntegral_iff_ofReal (.of_forall fun x => B_nonneg x v), B_step]; exact ENNReal.ofReal_lt_top

lemma B_mean (m : ℝ) (v w : ℝ≥0) : ∫ x, B x v ∂gaussianReal m w = B m (w + v) := by
  rw [integral_eq_lintegral_of_nonneg_ae (.of_forall fun x => B_nonneg x v) (B_int m v w).1, B_step, ENNReal.toReal_ofReal (B_nonneg _ _)]

lemma B_mono (m : ℝ) {v w : ℝ≥0} (h : v ≤ w) : B m v ≤ B m w := by
  obtain ⟨u, rfl⟩ := exists_add_of_le h
  rw [← B_mean m u v]
  exact integral_mono (int_abs _ _) (B_int _ _ _) fun x => by rw [B_is]; linarith [cert_nonneg x u]

lemma cert_mean_from (m : ℝ) {q : ℝ≥0} (hq : 1 ≤ q) {t : ℝ} (ht : 0 ≤ t) : ∫⁻ x, ENNReal.ofReal (t + cert x q⁻¹) ∂gaussianReal m (past q) = ENNReal.ofReal (t + (B m 1 - B m (past q))) := by
  have i2 : Integrable (fun x => cert x q⁻¹) (gaussianReal m (past q)) := (B_int m _ _).sub (int_abs _ _)
  have i3 : Integrable (fun x => t + cert x q⁻¹) (gaussianReal m (past q)) := (integrable_const t).add i2
  rw [← ofReal_integral_eq_lintegral_ofReal i3 (.of_forall fun x => add_nonneg ht (cert_nonneg _ _)), integral_add (integrable_const t) i2]
  congr 1
  have e : ∫ x, cert x q⁻¹ ∂gaussianReal m (past q) = B m 1 - B m (past q) := by
    have := integral_sub (B_int m q⁻¹ (past q)) (int_abs m (past q))
    rw [B_mean, past_add hq] at this; exact this
  rw [e]; simp

/-- What a schedule costs from `q` known on, by the mean `m` at first. -/
noncomputable def sched_from (m : ℝ) : ℕ → (ℕ → ℝ≥0) → ℝ≥0 → ℝ
  | 0, _, _ => 0
  | n + 1, t, q => t 0 + (B m 1 - B m (past q)) + sched_from m n (fun i => t (i + 1)) (q + t 0)

lemma past_one (q : ℝ≥0) : past q ≤ 1 := tsub_le_self

lemma sched_from_nonneg (m : ℝ) : ∀ n t q, 0 ≤ sched_from m n t q
  | 0, _, _ => le_rfl
  | n + 1, t, q => add_nonneg (add_nonneg (NNReal.coe_nonneg (t 0)) (sub_nonneg.2 (B_mono m (past_one q)))) (sched_from_nonneg m n _ _)

lemma fixed_from (m : ℝ) : ∀ n t q, 1 ≤ q → ∫⁻ x, lose 1 n (fixed t n) x q ∂gaussianReal m (past q) = ENNReal.ofReal (sched_from m n t q)
  | 0, _, _, _ => by simp [lose, sched_from]
  | n + 1, t, q, hq => by
    change ∫⁻ x, (ENNReal.ofReal (1 * t 0 + cert x q⁻¹) + ∫⁻ y, lose 1 n (fixed (fun i => t (i + 1)) n) y (q + t 0) ∂gaussianReal x (moves q (t 0))) ∂gaussianReal m (past q) = _
    rw [lintegral_add_left ((cert_meas _).const_add _).ennreal_ofReal, one_mul, cert_mean_from m hq (NNReal.coe_nonneg (t 0)), flow (fixed_meas n _ _), past_moves hq, fixed_from m n _ _ (hq.trans (le_add_of_nonneg_right zero_le)),
      ← ENNReal.ofReal_add (add_nonneg (NNReal.coe_nonneg (t 0)) (sub_nonneg.2 (B_mono m (past_one q)))) (sched_from_nonneg m _ _ _)]
    rfl

/-- `fixed_loses` from any mean. -/
lemma fixed_loses_from (m : ℝ) (n : ℕ) (t : ℕ → ℝ≥0) : lose 1 n (fixed t n) m 1 = ENNReal.ofReal (sched_from m n t 1) := by
  have h := fixed_from m n t 1 le_rfl
  rwa [show past 1 = 0 by simp [past], gaussianReal_zero_var, lintegral_dirac] at h

lemma sched_from_low (m : ℝ) : ∀ n t q, 0 < q → all n t + n * (B m 1 - B m (past (q + all n t))) ≤ sched_from m n t q
  | 0, _, _, _ => by simp [sched_from, all]
  | n + 1, t, q, hq => by
    have h := sched_from_low m n (fun i => t (i + 1)) (q + t 0) (hq.trans_le (le_add_of_nonneg_right zero_le))
    have e : all (n + 1) t = t 0 + all n fun i => t (i + 1) := by rw [all, sum_range_succ', add_comm]; rfl
    have h2 : B m (past q) ≤ B m (past (q + all (n + 1) t)) := B_mono m (tsub_le_tsub_left (inv_anti₀ hq (le_add_of_nonneg_right zero_le)) 1)
    rw [e, ← add_assoc] at *
    rw [sched_from]; push_cast at h ⊢
    linarith

/-! ### Never asking is the best schedule, and loses more than any constant -/

/-- Off the corner nothing that is asked for in advance pays. -/
lemma none_best {m : ℝ} (hm : 1 ≤ m) {n : ℕ} (hn : (n : ℝ) ≤ m ^ 3 * Real.exp (m ^ 2 / 2) / 2) {t : ℕ → ℝ≥0} (ht : all n t ≠ 0) : ENNReal.ofReal (n * cert m 1) < lose 1 n (fixed t n) m 1 := by
  have m0 : 0 < m := by linarith
  have h := sched_from_low m n t 1 one_pos
  set T := all n t
  have T0 : (0 : ℝ) < T := by exact_mod_cast pos_iff_ne_zero.2 ht
  have q1 : (1 : ℝ≥0) ≤ 1 + T := le_add_of_nonneg_right zero_le
  have wc : (past (1 + T) : ℝ) = T / (1 + T) := by
    have h0 : (1 : ℝ) + T ≠ 0 := by positivity
    rw [past_coe q1]; push_cast; rw [eq_div_iff h0, sub_mul, div_mul_cancel₀ _ h0]; ring
  have w0 : 0 < past (1 + T) := by rw [← NNReal.coe_pos, wc]; positivity
  have w1 : (past (1 + T) : ℝ) ≤ 1 := by exact_mod_cast past_one _
  have c := cert_up w0 m0
  have ex : m ^ 2 / (2 * (past (1 + T) : ℝ)) = m ^ 2 / 2 + m ^ 2 / (2 * T) := by rw [wc]; field_simp; ring
  have e1 : Real.exp (-(m ^ 2 / (2 * T))) < 2 * T / m ^ 2 := by
    have h1 := Real.add_one_le_exp (m ^ 2 / (2 * T))
    rw [Real.exp_neg, inv_lt_comm₀ (Real.exp_pos _) (by positivity), inv_div]; linarith
  have c2 : cert m (past (1 + T)) < 1 / m * (Real.exp (-(m ^ 2 / 2)) * (2 * T / m ^ 2)) := by
    refine c.trans_lt ?_
    rw [ex, neg_add, Real.exp_add]
    refine lt_of_le_of_lt (mul_le_mul_of_nonneg_right (show (past (1 + T) : ℝ) / m ≤ 1 / m by gcongr) (by positivity)) ?_
    gcongr
  have ee : Real.exp (m ^ 2 / 2) * Real.exp (-(m ^ 2 / 2)) = 1 := by rw [← Real.exp_add]; simp
  have c3 : n * cert m (past (1 + T)) < T := by
    rcases Nat.eq_zero_or_pos n with h0 | h0
    · rw [h0]; simpa using T0
    · have n0 : (0 : ℝ) < n := by exact_mod_cast h0
      calc n * cert m (past (1 + T)) < n * (1 / m * (Real.exp (-(m ^ 2 / 2)) * (2 * T / m ^ 2))) := by gcongr
        _ ≤ m ^ 3 * Real.exp (m ^ 2 / 2) / 2 * (1 / m * (Real.exp (-(m ^ 2 / 2)) * (2 * T / m ^ 2))) := by gcongr
        _ = Real.exp (m ^ 2 / 2) * Real.exp (-(m ^ 2 / 2)) * T := by field_simp
        _ = T := by rw [ee, one_mul]
  rw [fixed_loses_from, ENNReal.ofReal_lt_ofReal_iff_of_nonneg (mul_nonneg (Nat.cast_nonneg _) (cert_nonneg _ _))]
  rw [B_is, B_is] at h; linarith

/-- Ask 9, once; if the mean then lies below `c`, ask once more, `r ^ 2`; and live by the mean. -/
noncomputable def twice (c : ℝ) (r : ℝ≥0) (n : ℕ) : Plan (n + 1) := ask 9 fun y => if y < c then fixed (front (r ^ 2)) n else fixed (fun _ => 0) n

lemma idle (m : ℝ) (q : ℝ≥0) : ∀ n, lose 1 n (fixed (fun _ => 0) n) m q = ENNReal.ofReal (n * cert m q⁻¹)
  | 0 => by simp [lose]
  | n + 1 => by
    change ENNReal.ofReal (1 * ((0 : ℝ≥0) : ℝ) + cert m q⁻¹) + ∫⁻ y, lose 1 n (fixed (fun _ => 0) n) y (q + 0) ∂gaussianReal m (moves q 0) = _
    rw [moves_none, gaussianReal_zero_var, lintegral_dirac, add_zero, idle m q n, ← ENNReal.ofReal_add (by simpa using cert_nonneg m _) (mul_nonneg (Nat.cast_nonneg _) (cert_nonneg _ _))]
    congr 1; push_cast; ring

lemma twice_loses {m : ℝ} (hm : 2 ≤ m) {n : ℕ} (hn : (n : ℝ) ≤ m ^ 3 * Real.exp (m ^ 2 / 2) / 2) : ∃ s : Plan (n + 1), lose 1 (n + 1) s m 1 ≤ ENNReal.ofReal 425 := by
  have m0 : 0 < m := by linarith
  obtain ⟨r, r0, hr⟩ : ∃ r : ℝ≥0, 0 ≤ r ∧ (n : ℝ) = 1 * (r : ℝ) ^ 3 := ⟨(n : ℝ≥0) ^ (1 / 3 : ℝ), zero_le, by
    rw [one_mul, NNReal.coe_rpow, NNReal.coe_natCast, ← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg _)]; norm_num⟩
  refine ⟨twice (m / 5) r n, ?_⟩
  set l := 8 * m / 9 with hl
  set E : ℝ → ℝ := fun y => Real.exp (l * (m / 5)) * Real.exp (-l * y) with hE
  have E0 : ∀ y, 0 ≤ E y := fun y => by positivity
  have mv : ((moves 1 9 : ℝ≥0) : ℝ) = 9 / 10 := by
    have : (1 + 9 : ℝ≥0)⁻¹ ≤ 1⁻¹ := inv_anti₀ one_pos (by norm_num)
    rw [moves, NNReal.coe_sub this]; push_cast; norm_num
  have mg : ∫⁻ y, ENNReal.ofReal (E y) ∂gaussianReal m (moves 1 9) = ENNReal.ofReal (Real.exp (-(16 * m ^ 2 / 45))) := by
    have i : Integrable E (gaussianReal m (moves 1 9)) := (integrable_exp_mul_gaussianReal _).const_mul _
    rw [← ofReal_integral_eq_lintegral_ofReal i (.of_forall E0)]
    congr 1
    have := congrFun (mgf_id_gaussianReal (μ := m) (v := moves 1 9)) (-l)
    simp only [mgf, id] at this
    rw [hE, integral_const_mul, this, ← Real.exp_add, mv, hl]; congr 1; ring
  have near' : ∀ y, y < m / 5 → 1 ≤ E y := fun y hy => by
    rw [hE]; simp only; rw [← Real.exp_add]; exact Real.one_le_exp (by nlinarith [mul_nonneg (show 0 ≤ l by positivity) (sub_nonneg.2 hy.le)])
  have far : ∀ y, m / 5 ≤ y → cert y ((1 : ℝ≥0) + 9)⁻¹ ≤ Real.exp (-(m ^ 2 / 5)) * E y := fun y hy => by
    have y0 : 0 < y := by linarith
    have wc : (((1 : ℝ≥0) + 9)⁻¹ : ℝ≥0) = ((1 / 10 : ℝ) : ℝ) := by push_cast; norm_num
    refine (cert_up (by positivity) y0).trans ?_
    rw [wc]
    have h1 : 1 / 10 / y ≤ 1 := by rw [div_le_one y0]; linarith
    refine (mul_le_of_le_one_left (Real.exp_pos _).le h1).trans ?_
    rw [hE]; simp only; rw [← Real.exp_add, ← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    rw [hl, show y ^ 2 / (2 * (1 / 10)) = 5 * y ^ 2 by ring]; nlinarith [mul_nonneg (sub_nonneg.2 hy) (sub_nonneg.2 hy), mul_nonneg (sub_nonneg.2 hy) m0.le]
  have r0' : (0 : ℝ) ≤ r := NNReal.coe_nonneg r
  set X : ℝ := 1 + 2 * (r : ℝ) ^ 2 + n * Real.exp (-(m ^ 2 / 5)) with hX
  have each : ∀ y, lose 1 n (if y < m / 5 then fixed (front (r ^ 2)) n else fixed (fun _ => 0) n) y (1 + 9) ≤ ENNReal.ofReal X * ENNReal.ofReal (E y) := fun y => by
    rw [← ENNReal.ofReal_mul (by positivity)]
    split_ifs with hy
    · rcases r0.eq_or_lt with h0 | h0
      · have n0 : n = 0 := by rw [← h0] at hr; simpa using hr
        subst n0; simp [lose]
      · refine ((two_thirds one_pos h0 hr).2 y (1 + 9) (by positivity)).trans (ENNReal.ofReal_le_ofReal ?_)
        have h1 : 1 / √(((1 + 9 : ℝ≥0)) : ℝ) ≤ 1 := by
          rw [div_le_one (by positivity)]; exact Real.one_le_sqrt.2 (by push_cast; norm_num)
        have h2 : 1 + 2 * (1 * (r : ℝ) ^ 2) ≤ X := by rw [hX]; have : 0 ≤ n * Real.exp (-(m ^ 2 / 5)) := by positivity
                                                      linarith
        have h3 : X ≤ X * E y := le_mul_of_one_le_right (by positivity) (near' y hy)
        linarith
    · rw [idle]
      refine ENNReal.ofReal_le_ofReal ((mul_le_mul_of_nonneg_left (far y (not_lt.1 hy)) (Nat.cast_nonneg _)).trans ?_)
      rw [← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ (E0 y)
      rw [hX]; nlinarith [sq_nonneg (r : ℝ)]
  have c1 : cert m (1 : ℝ≥0)⁻¹ ≤ 1 := by simpa using cert_le m (1 : ℝ≥0)⁻¹
  have r2 : (r : ℝ) ^ 2 ≤ m ^ 2 * Real.exp (m ^ 2 / 3) := by
    have h1 : (r : ℝ) ^ 3 ≤ (m * Real.exp (m ^ 2 / 6)) ^ 3 := by
      have e : Real.exp (m ^ 2 / 6) ^ 3 = Real.exp (m ^ 2 / 2) := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
      rw [mul_pow, e, ← one_mul ((r : ℝ) ^ 3), ← hr]; refine hn.trans ?_
      have : 0 ≤ m ^ 3 * Real.exp (m ^ 2 / 2) := by positivity
      linarith
    have h2 := (pow_le_pow_iff_left₀ r0' (by positivity) (by norm_num)).1 h1
    have e : Real.exp (m ^ 2 / 6) ^ 2 = Real.exp (m ^ 2 / 3) := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
    rw [← e, ← mul_pow]; exact pow_le_pow_left₀ r0' h2 2
  have fin : X * Real.exp (-(16 * m ^ 2 / 45)) ≤ 415 := by
    have p1 : Real.exp (-(16 * m ^ 2 / 45)) ≤ 1 := Real.exp_le_one_iff.2 (by have := sq_nonneg m; linarith)
    have p2 : (r : ℝ) ^ 2 * Real.exp (-(16 * m ^ 2 / 45)) ≤ 45 := by
      calc _ ≤ m ^ 2 * Real.exp (m ^ 2 / 3) * Real.exp (-(16 * m ^ 2 / 45)) := by gcongr
        _ = m ^ 2 * Real.exp (-(m ^ 2 / 45)) := by rw [mul_assoc, ← Real.exp_add]; congr 2; ring
        _ ≤ 45 := by
          rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]; linarith [Real.add_one_le_exp (m ^ 2 / 45)]
    have p3 : n * Real.exp (-(m ^ 2 / 5)) * Real.exp (-(16 * m ^ 2 / 45)) ≤ 324 := by
      calc _ ≤ m ^ 3 * Real.exp (m ^ 2 / 2) / 2 * Real.exp (-(m ^ 2 / 5)) * Real.exp (-(16 * m ^ 2 / 45)) := by gcongr
        _ = m ^ 3 / 2 * (Real.exp (m ^ 2 / 2) * Real.exp (-(m ^ 2 / 5)) * Real.exp (-(16 * m ^ 2 / 45))) := by ring
        _ = m ^ 3 / 2 * Real.exp (-(m ^ 2 / 18)) := by rw [← Real.exp_add, ← Real.exp_add]; congr 2; ring
        _ ≤ 324 := by
          rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]
          have h1 := Real.quadratic_le_exp_of_nonneg (show 0 ≤ m ^ 2 / 18 by positivity)
          have h2 : m ^ 3 ≤ m ^ 4 := pow_le_pow_right₀ (by linarith) (by norm_num)
          nlinarith [sq_nonneg m]
    rw [hX, add_mul, add_mul, one_mul, mul_assoc 2]; linarith
  change ENNReal.ofReal (1 * ((9 : ℝ≥0) : ℝ) + cert m 1⁻¹) + ∫⁻ y, lose 1 n (if y < m / 5 then fixed (front (r ^ 2)) n else fixed (fun _ => 0) n) y (1 + 9) ∂gaussianReal m (moves 1 9) ≤ _
  refine (add_le_add le_rfl (lintegral_mono each)).trans ?_
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, mg, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (add_nonneg (by positivity) (cert_nonneg _ _)) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  push_cast; linarith

/-- **Choosing a schedule anew each episode isn't within a constant, however little an episode can tell.** For every `C` there are a belief `(m, 1)`, `n` episodes and an agent such that, with any number `i ≤ n` of them left, every schedule that asks at all loses more than never asking; so who lives by a best schedule never asks, learns nothing and stays; and loses `C` times what that agent does. Schedules bound to ask no more than so much an episode are among these. -/
theorem stuck (C : ℝ) (hC : 0 ≤ C) : ∃ (n : ℕ) (m : ℝ) (s : Plan n), (∀ i ≤ n, ∀ t, all i t ≠ 0 → ENNReal.ofReal (i * cert m 1) < lose 1 i (fixed t i) m 1) ∧
    ENNReal.ofReal C * lose 1 n s m 1 ≤ lose 1 n (fixed (fun _ => 0) n) m 1 := by
  set m := 243 * (425 * C + 1) + 2 with hm
  have m2 : 2 ≤ m := by rw [hm]; nlinarith
  have m0 : 0 < m := by linarith
  set Z := m ^ 3 * Real.exp (m ^ 2 / 2) / 2 with hZ
  have e1 : 1 ≤ Real.exp (m ^ 2 / 2) := Real.one_le_exp (by positivity)
  have Z1 : 1 ≤ Z := by
    have : (2 : ℝ) ^ 3 ≤ m ^ 3 := pow_le_pow_left₀ (by norm_num) m2 3
    rw [hZ]; nlinarith
  have f1 := Nat.floor_le (show 0 ≤ Z by linarith)
  have f2 := Nat.lt_floor_add_one Z
  obtain ⟨j, hj⟩ : ∃ j, ⌊Z⌋₊ = j + 1 := Nat.exists_eq_add_of_le' (Nat.le_floor (by push_cast; exact Z1))
  rw [hj] at f1 f2
  obtain ⟨s, hs⟩ := twice_loses (n := j) m2 (by push_cast at f1; linarith)
  refine ⟨j + 1, m, s, fun i hi t ht => none_best (by linarith) (le_trans (by exact_mod_cast hi) f1) ht, ?_⟩
  refine (mul_le_mul' le_rfl hs).trans ?_
  rw [← ENNReal.ofReal_mul hC, idle]
  refine ENNReal.ofReal_le_ofReal ?_
  have c := cert_low (show 1 ≤ m by linarith)
  have ee : Real.exp (m ^ 2 / 2) * Real.exp (-(m ^ 2 / 2)) = 1 := by rw [← Real.exp_add]; simp
  have s1 : 2 / 243 * Real.exp (-(m ^ 2 / 2)) / m ^ 2 ≤ 1 := by
    have : Real.exp (-(m ^ 2 / 2)) ≤ 1 := Real.exp_le_one_iff.2 (by have := sq_nonneg m; linarith)
    rw [div_le_one (by positivity)]; nlinarith
  rw [inv_one]
  calc C * 425 ≤ m / 243 - 1 := by rw [hm]; linarith
    _ = Z * (2 / 243 * Real.exp (-(m ^ 2 / 2)) / m ^ 2) - 1 := by
        rw [hZ, show m ^ 3 * Real.exp (m ^ 2 / 2) / 2 * (2 / 243 * Real.exp (-(m ^ 2 / 2)) / m ^ 2) = Real.exp (m ^ 2 / 2) * Real.exp (-(m ^ 2 / 2)) * (m / 243) by field_simp, ee, one_mul]
    _ ≤ (Z - 1) * (2 / 243 * Real.exp (-(m ^ 2 / 2)) / m ^ 2) := by linarith
    _ ≤ ((j + 1 : ℕ) : ℝ) * (2 / 243 * Real.exp (-(m ^ 2 / 2)) / m ^ 2) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    _ ≤ _ := by gcongr

/-! ### The small model as a body -/

section AsBody
open PricedEpisodes
variable {L : ℕ} {Y : ℝ}

/-- Who is paid `v` or `-v` is told something. -/
theorem tells_some {U O : Type*} [MeasurableSpace U] [Fintype O] (B : Body Unit U O L) (hY : 0 < Y) (hL : 0 < L) {u : U} (h : B.keys u () ^ 2 = 1) : 1 / (L * Y ^ 2) ≤ ∑ o, B.p u o * B.told Y L u o () () := by
  have L0 : (0 : ℝ) < L := by exact_mod_cast hL
  set z := fun o => ∑ i ∈ range L, B.key i u o () with hz
  have e : B.keys u () = ∑ o, B.p u o * z o := by simp [Body.keys, hz]
  have h1 : (∑ o, B.p u o * z o) ^ 2 ≤ ∑ o, B.p u o * z o ^ 2 := by
    set μ := ∑ o, B.p u o * z o with hμ
    have h1 : 0 ≤ ∑ o, B.p u o * (z o - μ) ^ 2 := sum_nonneg fun o _ => mul_nonneg (B.nn u o) (sq_nonneg _)
    have h2 : ∑ o, B.p u o * (z o - μ) ^ 2 = ∑ o, B.p u o * z o ^ 2 - 2 * μ * ∑ o, B.p u o * z o + μ ^ 2 * ∑ o, B.p u o := by
      rw [Finset.mul_sum (a := 2 * μ), Finset.mul_sum (a := μ ^ 2), ← sum_sub_distrib, ← sum_add_distrib]; exact Finset.sum_congr rfl fun o _ => by ring
    rw [h2, B.one, ← hμ] at h1; nlinarith
  have h2 : ∀ o, z o ^ 2 ≤ L * Y ^ 2 * B.told Y L u o () () := fun o => by
    have := sum_mul_sq_le_sq_mul_sq (range L) (fun _ => (1 : ℝ)) fun i => B.key i u o ()
    simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at this
    refine this.trans (le_of_eq ?_)
    simp only [Body.told, Matrix.sum_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul, ← mul_sum, ← sq]
    field_simp
  rw [e] at h; rw [h] at h1
  have h3 := h1.trans (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (h2 o) (B.nn u o))
  simp only [mul_left_comm (B.p u _), ← mul_sum] at h3
  rw [div_le_iff₀ (by positivity)]; linarith

/-- `L` acts that go the way `u.1` in small steps, one step `u.2` aside, and one back; a fare for the steps aside. -/
noncomputable def halves (L : ℕ) (Y a : ℝ) : Body Unit (ℝ × ℝ) Unit (L + 2) where
  p _ _ := 1
  key l u _ _ := if l < L then u.1 / L else if l = L then u.2 else -u.2
  fare u := a * (2 * u.2 ^ 2 / Y ^ 2)
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey l _ := measurable_pi_iff.2 fun _ => by split_ifs <;> fun_prop
  mfare := by fun_prop

/-- It pays `±v` less `a` times what the steps aside tell, and tells that and `1 / (L Y²)`. -/
theorem both_ways (hL : 0 < L) (a : ℝ) (v : Unit → ℝ) {s : ℝ} (hs : s ^ 2 = 1) (x : ℝ) :
    (halves L Y a).pay v (s, x) = s * v () - a * (2 * x ^ 2 / Y ^ 2) ∧ (halves L Y a).told Y (L + 2) (s, x) () () () = 1 / (L * Y ^ 2) + 2 * x ^ 2 / Y ^ 2 := by
  have L0 : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  have e : ∀ f : ℝ → ℝ, ∑ l ∈ range L, f (if l < L then s / L else if l = L then x else -x) = L * f (s / L) := fun f => by
    rw [sum_congr rfl fun l hl => by rw [ite_eq_left (mem_range.1 hl)], sum_const, card_range, nsmul_eq_mul]
  constructor
  · have := e id
    simp only [id] at this
    have k : (halves L Y a).keys (s, x) () = s := by
      simp only [Body.keys, halves, univ_unique, sum_singleton, one_smul, sum_range_succ, Pi.add_apply, Finset.sum_apply]
      rw [this]; simp; field_simp
    simp only [Body.pay, dotProduct, univ_unique, sum_singleton, PUnit.default_eq_unit, k]; rfl
  · have := e fun z => (Y ^ 2)⁻¹ * (z * z)
    simp only [Body.told, Matrix.sum_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul, halves, sum_range_succ, this]
    have h2 : (L : ℝ) * ((Y ^ 2)⁻¹ * (s / L * (s / L))) = 1 / (L * Y ^ 2) := by
      rw [show s / L * (s / L) = s ^ 2 / L ^ 2 by ring, hs]; field_simp
    rw [h2]; simp; ring
end AsBody

end Checks
end Adapting
end Bamdp

#print axioms Bamdp.Adapting.Checks.fixed_loses_from
#print axioms Bamdp.Adapting.Checks.none_best
#print axioms Bamdp.Adapting.Checks.twice_loses
#print axioms Bamdp.Adapting.Checks.stuck
#print axioms Bamdp.Adapting.Checks.tells_some
#print axioms Bamdp.Adapting.Checks.both_ways
