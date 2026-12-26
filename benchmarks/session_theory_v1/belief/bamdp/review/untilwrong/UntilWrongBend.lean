import BamdpBend

/-!
# A reading of `BamdpBend`

**What the rule looks at.** `cert_slope`: `slope` is the certainty loss of an episode by `m² + 1 / p`, up to a factor between 1/2 and 3/2. `at_rest_far`: where the rule asks nothing, what is lost is at most the price of `2 / (m² + 1 / p)`, and not only of `2 p`.

**Any agent, from any mean.** `any_mean`: for any `Q` it loses a fifth of the less of the price of coming to know `Q`, and `N` episodes' certainty loss at `Q`.

**Where the rule asks nothing it is right**, at any mean, width, price and number of episodes: `rest_within`, within 134 of any agent.

**Where it asks, how much it asks matters.** `far_fails`: `bends` asks three times what is known. Far from the corner only about `1 / (m² + 1 / p)` is worth asking at first, and never asking at all loses `K` times less, for any `K` and any number of episodes. So `within` doesn't go over to other means for the rule as it is.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace Bend
open Adapting
namespace Checks

/-! ### The certainty loss is the price at first sight, over the mean's square and the width's -/

/-- The belief's density on the corner, `w` the square of the width. -/
noncomputable def den (m w : ℝ) : ℝ := (√(2 * Real.pi * w))⁻¹ * Real.exp (-(m ^ 2 / (2 * w)))

lemma den_pos {m w : ℝ} (hw : 0 < w) : 0 < den m w := by unfold den; have := Real.pi_pos; positivity

lemma den_is (m : ℝ) (w : ℝ≥0) : gaussianPDFReal m w 0 = den m w := by rw [gaussianPDFReal_def, den]; simp only [zero_sub, neg_sq, neg_div]

lemma den_le {m w : ℝ} (hw : 0 < w) : w * den m w ≤ √w := by
  have s0 : 0 < √w := Real.sqrt_pos.2 hw
  have e0 : 0 ≤ m ^ 2 / (2 * w) := by positivity
  have e1 : Real.exp (-(m ^ 2 / (2 * w))) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have e2 : √w ≤ √(2 * Real.pi * w) := Real.sqrt_le_sqrt (by nlinarith [Real.pi_gt_three])
  calc w * den m w ≤ w * ((√w)⁻¹ * 1) := by unfold den; gcongr
    _ = √w := by rw [mul_one]; nth_rw 1 [← Real.sq_sqrt hw.le]; field_simp

lemma den_deriv (m : ℝ) {w : ℝ} (hw : 0 < w) : HasDerivAt (den m) (den m w * (m ^ 2 / (2 * w ^ 2) - 1 / (2 * w))) w := by
  have hp := Real.pi_pos
  have x0 : 0 < 2 * Real.pi * w := by positivity
  have s0 : 0 < √(2 * Real.pi * w) := Real.sqrt_pos.2 x0
  have h1 : HasDerivAt (fun w => 2 * Real.pi * w) (2 * Real.pi) w := by simpa using (hasDerivAt_id w).const_mul (2 * Real.pi)
  have h2 := (h1.sqrt x0.ne').inv s0.ne'
  have h3 : HasDerivAt (fun w : ℝ => -(m ^ 2 / (2 * w))) (m ^ 2 / (2 * w ^ 2)) w := by
    have := ((hasDerivAt_inv hw.ne').const_mul (m ^ 2 / 2)).neg
    refine (this.congr_of_eventuallyEq (.of_forall fun u => ?_)).congr_deriv ?_
    · simp only [Pi.neg_apply]; congr 1; rw [div_mul_eq_div_div, div_eq_mul_inv (m ^ 2 / 2)]
    · field_simp
  refine (h2.mul h3.exp).congr_deriv ?_
  have ss := Real.sq_sqrt x0.le
  simp only [Pi.inv_apply]; rw [den, ss]; field_simp; ring

lemma cert_deriv (m : ℝ) {w : ℝ} (hw : 0 < w) : HasDerivAt (fun w : ℝ => cert m w.toNNReal) (den m w) w := by
  have h := (corner_bend m hw).sub_const |m|
  rw [den_is, Real.coe_toNNReal _ hw.le] at h; exact h

lemma half_low : (3 : ℝ) / 5 ≤ Real.exp (-(1 / 2)) := by
  have h1 : Real.exp 1 ≤ 25 / 9 := by have := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 5) (by norm_num); norm_num [Finset.sum_range_succ, Nat.factorial] at this; linarith
  have a2 : Real.exp (1 / 2) ^ 2 ≤ (5 / 3) ^ 2 := by rw [← Real.exp_natCast_mul]; norm_num; linarith
  have a3 := (pow_le_pow_iff_left₀ (Real.exp_pos _).le (by norm_num) two_ne_zero).1 a2
  rw [Real.exp_neg, show (3 : ℝ) / 5 = (5 / 3)⁻¹ by norm_num]; exact inv_anti₀ (Real.exp_pos _) a3

lemma from_none {f f' : ℝ → ℝ} (d : ∀ w > 0, HasDerivAt f (f' w) w) (p : ∀ w > 0, 0 ≤ f' w) (l : ∀ w > 0, -√w ≤ f w) {w : ℝ} (hw : 0 < w) : 0 ≤ f w := by
  have mono : MonotoneOn f (Set.Ioi 0) := monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (d x hx).continuousAt.continuousWithinAt)
    (fun x hx => by rw [interior_Ioi] at hx; exact (d x hx).differentiableAt.differentiableWithinAt) fun x hx => by rw [interior_Ioi] at hx; rw [(d x hx).deriv]; exact p x hx
  by_contra h
  have h' : 0 < -f w := by linarith [not_le.1 h]
  obtain ⟨z, x0, zw, zf⟩ : ∃ z, 0 < z ∧ z ≤ w ∧ z ≤ (-f w / 2) ^ 2 := ⟨min w ((-f w / 2) ^ 2), lt_min hw (by positivity), min_le_left _ _, min_le_right _ _⟩
  have h1 := mono x0 hw zw
  have h2 := l z x0
  have h3 : √z ≤ -f w / 2 := (Real.sqrt_le_sqrt zf).trans_eq (Real.sqrt_sq (by linarith))
  linarith

/-- The certainty loss from above, in full: `cert_density` with the mean in it. -/
lemma cert_top (m : ℝ) {w : ℝ≥0} (hw : 0 < w) : (w + m ^ 2) * cert m w ≤ 2 * (w ^ 2 * den m w) := by
  have w0 : (0 : ℝ) < w := by exact_mod_cast hw
  have h := from_none (f := fun w => 2 * w ^ 2 * den m w / (w + m ^ 2) - cert m w.toNNReal) (f' := fun w => (2 * (2 * w) * den m w + 2 * w ^ 2 * (den m w * (m ^ 2 / (2 * w ^ 2) - 1 / (2 * w)))) / (w + m ^ 2) - 2 * w ^ 2 * den m w * 1 / (w + m ^ 2) ^ 2 - den m w)
    (fun w hw => by
      have n0 : 0 < w + m ^ 2 := by positivity
      have h1 : HasDerivAt (fun w : ℝ => 2 * w ^ 2) (2 * (2 * w)) w := by simpa using ((hasDerivAt_id w).pow 2).const_mul 2
      have h2 := ((h1.mul (den_deriv m hw)).div ((hasDerivAt_id w).add_const (m ^ 2)) n0.ne').sub (cert_deriv m hw)
      refine h2.congr_deriv ?_
      simp only [id, Pi.mul_apply]; field_simp)
    (fun w hw => by
      have n0 : 0 < w + m ^ 2 := by positivity
      have d0 := den_pos (m := m) hw
      have : (2 * (2 * w) * den m w + 2 * w ^ 2 * (den m w * (m ^ 2 / (2 * w ^ 2) - 1 / (2 * w)))) / (w + m ^ 2) - 2 * w ^ 2 * den m w * 1 / (w + m ^ 2) ^ 2 - den m w = den m w * (2 * w * m ^ 2) / (w + m ^ 2) ^ 2 := by
        field_simp; ring
      rw [this]; positivity)
    (fun w hw => by
      have n0 : 0 < w + m ^ 2 := by positivity
      have d0 := den_pos (m := m) hw
      have c := cert_le m w.toNNReal
      rw [Real.coe_toNNReal _ hw.le] at c
      have : 0 ≤ 2 * w ^ 2 * den m w / (w + m ^ 2) := by positivity
      linarith) w0
  simp only [Real.toNNReal_coe] at h
  have n0 : 0 < (w : ℝ) + m ^ 2 := by positivity
  rw [sub_nonneg, le_div_iff₀ n0] at h; linarith

/-- And from below. -/
lemma cert_floor (m : ℝ) {w : ℝ≥0} (hw : 0 < w) : 2 * (w ^ 2 * den m w) ≤ (3 * w + m ^ 2) * cert m w := by
  have w0 : (0 : ℝ) < w := by exact_mod_cast hw
  have h := from_none (f := fun w => cert m w.toNNReal - 2 * w ^ 2 * den m w / (3 * w + m ^ 2)) (f' := fun w => den m w - ((2 * (2 * w) * den m w + 2 * w ^ 2 * (den m w * (m ^ 2 / (2 * w ^ 2) - 1 / (2 * w)))) / (3 * w + m ^ 2) - 2 * w ^ 2 * den m w * 3 / (3 * w + m ^ 2) ^ 2))
    (fun w hw => by
      have n0 : 0 < 3 * w + m ^ 2 := by positivity
      have h1 : HasDerivAt (fun w : ℝ => 2 * w ^ 2) (2 * (2 * w)) w := by simpa using ((hasDerivAt_id w).pow 2).const_mul 2
      have h3 : HasDerivAt (fun w : ℝ => 3 * w + m ^ 2) 3 w := by simpa using ((hasDerivAt_id w).const_mul 3).add_const (m ^ 2)
      refine ((cert_deriv m hw).sub ((h1.mul (den_deriv m hw)).div h3 n0.ne')).congr_deriv ?_
      simp only [Pi.mul_apply]; field_simp)
    (fun w hw => by
      have n0 : 0 < 3 * w + m ^ 2 := by positivity
      have d0 := den_pos (m := m) hw
      have : den m w - ((2 * (2 * w) * den m w + 2 * w ^ 2 * (den m w * (m ^ 2 / (2 * w ^ 2) - 1 / (2 * w)))) / (3 * w + m ^ 2) - 2 * w ^ 2 * den m w * 3 / (3 * w + m ^ 2) ^ 2) = den m w * (6 * w ^ 2) / (3 * w + m ^ 2) ^ 2 := by
        field_simp; ring
      rw [this]; positivity)
    (fun w hw => by
      have n0 : 0 < 3 * w + m ^ 2 := by positivity
      have d0 := den_pos (m := m) hw
      have c := cert_nonneg m w.toNNReal
      have l := den_le (m := m) hw
      have : 2 * w ^ 2 * den m w / (3 * w + m ^ 2) ≤ w * den m w := by
        rw [div_le_iff₀ n0]; nlinarith [mul_pos (mul_pos hw d0) hw, mul_nonneg (mul_pos hw d0).le (sq_nonneg m)]
      linarith) w0
  simp only [Real.toNNReal_coe] at h
  have n0 : 0 < 3 * (w : ℝ) + m ^ 2 := by positivity
  rw [sub_nonneg, div_le_iff₀ n0] at h; linarith

lemma slope_is (m : ℝ) (p : ℝ≥0) : slope m p = ((p⁻¹ : ℝ≥0) : ℝ) ^ 2 * den m (p⁻¹ : ℝ≥0) := by rw [slope, den_is]

/-- **What the rule looks at is the certainty loss by `m² + 1 / p`**, up to a factor between `2 / 3` and `2`. -/
theorem cert_slope (m : ℝ) {p : ℝ≥0} (hp : 0 < p) : 2 / 3 * slope m p ≤ ((p⁻¹ : ℝ≥0) + m ^ 2) * cert m p⁻¹ ∧ ((p⁻¹ : ℝ≥0) + m ^ 2) * cert m p⁻¹ ≤ 2 * slope m p := by
  have h1 := cert_top m (inv_pos.2 hp); have h2 := cert_floor m (inv_pos.2 hp)
  rw [slope_is]; refine ⟨?_, h1⟩
  nlinarith [mul_nonneg (sq_nonneg m) (cert_nonneg m p⁻¹)]

/-- `at_rest` with the mean in it: where the rule asks nothing, what is lost is at most the price of `2 / (m² + 1 / p)`. -/
theorem at_rest_far {a m : ℝ} {p : ℝ≥0} (hp : 0 < p) (n : ℕ) (h : n * slope m p ≤ a) : n * cert m p⁻¹ ≤ 2 * (a / ((p⁻¹ : ℝ≥0) + m ^ 2)) := by
  have w0 : (0 : ℝ) < (p⁻¹ : ℝ≥0) := by exact_mod_cast inv_pos.2 hp
  have := mul_le_mul_of_nonneg_left (cert_slope m hp).2 (Nat.cast_nonneg (α := ℝ) n)
  rw [← mul_div_assoc, le_div_iff₀ (by positivity)]; linarith

/-! ### What any agent loses, from any mean -/

lemma cert_anti {x y : ℝ} (hx : 0 ≤ x) (h : x ≤ y) (v : ℝ≥0) : cert y v ≤ cert x v := by
  rw [cert, cert, shift_abs, shift_abs, abs_of_nonneg hx, abs_of_nonneg (hx.trans h)]
  have i : ∀ m : ℝ, Integrable (fun z => |m + z|) (gaussianReal 0 v) := fun m => ((integrable_const m).add (int_id 0 v)).abs
  have h1 := integral_mono (i y) ((i x).add (integrable_const (y - x))) fun z => by
    simp only [Pi.add_apply]
    calc |y + z| = |(x + z) + (y - x)| := by congr 1; ring
      _ ≤ |x + z| + |y - x| := abs_add_le _ _
      _ = _ := by rw [abs_of_nonneg (by linarith : 0 ≤ y - x)]
  rw [integral_add' (i x) (integrable_const _)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1; linarith

lemma cert_abs (m : ℝ) (v : ℝ≥0) : cert |m| v = cert m v := by
  rcases abs_cases m with h | h <;> rw [h.1]; rw [cert_neg]

/-- To come to know `Q` costs `a (Q - p)`; till then an episode is lost by the record as if `Q` were known. No more is counted than that price. -/
lemma any_go {a : ℝ} {p Q : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (hQ : p ≤ Q) {N : ℕ} (hN : 0 < N) : ∀ n ≤ N, ∀ (s : Plan n) (m : ℝ) (q : ℝ≥0), p ≤ q → q ≤ Q →
    ∫⁻ y, ENNReal.ofReal (n * min (cert y Q⁻¹) (a * (Q - p) / N)) ∂gaussianReal m (since q Q) ≤ lose a n s m q + ENNReal.ofReal (a * (q - p)) := by
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have pQ : (p : ℝ) ≤ Q := by exact_mod_cast hQ
  have g0 : ∀ y, 0 ≤ min (cert y Q⁻¹) (a * (Q - p) / N) := fun y => le_min (cert_nonneg _ _) (div_nonneg (mul_nonneg ha.le (by linarith)) N0.le)
  have gm : Measurable fun y => min (cert y Q⁻¹) (a * (Q - p) / N) := (cert_meas _).min measurable_const
  intro n
  induction n with
  | zero => intro _ s m q _ _; simp
  | succ n ih =>
    intro hn s m q hpq hqQ
    obtain ⟨t, f⟩ := s
    have hq : 0 < q := hp.trans_le hpq
    have t0 : (0 : ℝ) ≤ t := t.2
    have pq : (p : ℝ) ≤ q := by exact_mod_cast hpq
    change _ ≤ ENNReal.ofReal (a * t + cert m q⁻¹) + ∫⁻ y, lose a n (f y) y (q + t) ∂gaussianReal m (moves q t) + _
    have back : since q Q + Q⁻¹ = q⁻¹ := tsub_add_cancel_of_le (inv_anti₀ hq hqQ)
    have first : ∫⁻ y, ENNReal.ofReal (min (cert y Q⁻¹) (a * (Q - p) / N)) ∂gaussianReal m (since q Q) ≤ ENNReal.ofReal (cert m q⁻¹) := by
      rw [← back]; exact le_trans (lintegral_mono fun y => ENNReal.ofReal_le_ofReal (min_le_left _ _)) (told_le m _ _)
    have at' : ENNReal.ofReal (a * t) + ENNReal.ofReal (a * (q - p)) = ENNReal.ofReal (a * ((q + t : ℝ≥0) - p)) := by
      rw [← ENNReal.ofReal_add (by positivity) (mul_nonneg ha.le (by linarith))]; congr 1; push_cast; ring
    have second : ∫⁻ y, ENNReal.ofReal (n * min (cert y Q⁻¹) (a * (Q - p) / N)) ∂gaussianReal m (since q Q) ≤ ∫⁻ y, lose a n (f y) y (q + t) ∂gaussianReal m (moves q t) + ENNReal.ofReal (a * ((q + t : ℝ≥0) - p)) := by
      have qt : q ≤ q + t := le_add_of_nonneg_right zero_le
      rcases le_total (q + t) Q with h | h
      · have := lintegral_mono (μ := gaussianReal m (moves q t)) fun y => ih (by omega) (f y) y (q + t) (hpq.trans qt) h
        rw [lintegral_add_right _ measurable_const] at this
        simp only [lintegral_const, measure_univ, mul_one] at this
        refine le_trans (le_of_eq ?_) this
        rw [flow (by fun_prop), show moves q t = since q (q + t) from rfl, since_since hq qt h]
      · refine le_trans ?_ (le_add_of_nonneg_left zero_le)
        have : ∀ y, ENNReal.ofReal (n * min (cert y Q⁻¹) (a * (Q - p) / N)) ≤ ENNReal.ofReal (a * ((q + t : ℝ≥0) - p)) := fun y => ENNReal.ofReal_le_ofReal <| by
          have h1 : (n : ℝ) ≤ N := by exact_mod_cast (Nat.le_succ n).trans hn
          have h2 : (Q : ℝ) ≤ (q + t : ℝ≥0) := by exact_mod_cast h
          calc (n : ℝ) * min (cert y Q⁻¹) (a * (Q - p) / N) ≤ N * (a * (Q - p) / N) := mul_le_mul h1 (min_le_right _ _) (g0 y) N0.le
            _ = a * (Q - p) := by field_simp
            _ ≤ _ := by gcongr
        exact (lintegral_mono this).trans (by simp)
    calc _ = ∫⁻ y, (ENNReal.ofReal (min (cert y Q⁻¹) (a * (Q - p) / N)) + ENNReal.ofReal (n * min (cert y Q⁻¹) (a * (Q - p) / N))) ∂gaussianReal m (since q Q) :=
          lintegral_congr fun y => by rw [← ENNReal.ofReal_add (g0 y) (mul_nonneg (Nat.cast_nonneg _) (g0 y))]; congr 1; push_cast; ring
      _ = _ := lintegral_add_left gm.ennreal_ofReal _
      _ ≤ ENNReal.ofReal (cert m q⁻¹) + (_ + ENNReal.ofReal (a * ((q + t : ℝ≥0) - p))) := add_le_add first second
      _ = _ := by rw [← at', ENNReal.ofReal_add (by positivity) (cert_nonneg _ _)]; ring

/-- **What any agent loses, from any mean and width**: a fifth of the less of two, for any `Q` one likes: the price of coming to know `Q`, and what `N` episodes lose by the certainty loss at `Q`, the mean moved out as far as the way to `Q` moves it. -/
theorem any_mean {a : ℝ} {p Q : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (hQ : p < Q) (N : ℕ) (s : Plan N) (m : ℝ) :
    ENNReal.ofReal (1 / 5 * min (N * cert (max |m| √(since p Q)) Q⁻¹) (a * (Q - p))) ≤ lose a N s m p := by
  have pQ : (p : ℝ) < Q := by exact_mod_cast hQ
  rcases Nat.eq_zero_or_pos N with h0 | hN
  · subst h0; rw [Nat.cast_zero, zero_mul, min_eq_left (mul_nonneg ha.le (by linarith))]; simp
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have h := any_go ha hp hQ.le hN N le_rfl s m p le_rfl hQ.le
  rw [sub_self, mul_zero, ENNReal.ofReal_zero, add_zero] at h
  refine le_trans ?_ h
  set u := since p Q with hu
  have u0' : 0 < u := tsub_pos_of_lt (inv_strictAnti₀ hp hQ)
  have u0 : (0 : ℝ) < u := by exact_mod_cast u0'
  set r := √(u : ℝ) with hr
  have r0 : 0 < r := Real.sqrt_pos.2 u0
  have rr : r ^ 2 = u := Real.sq_sqrt u0.le
  set M := max |m| r with hM
  set c := min (N * cert M Q⁻¹) (a * (Q - p)) with hc
  have c0 : 0 ≤ c := le_min (mul_nonneg N0.le (cert_nonneg _ _)) (mul_nonneg ha.le (by linarith))
  -- the half of the ways from `m` that goes inward
  obtain ⟨l, hl⟩ : ∃ l, ∀ y ∈ Set.Icc l (l + r), |y| ≤ M ∧ |y - m| ≤ r := by
    have b1 := le_max_left |m| r; have b2 := le_max_right |m| r
    rcases le_total 0 m with h | h
    · rw [abs_of_nonneg h] at b1 hM
      refine ⟨m - r, fun y hy => ⟨abs_le.2 ⟨?_, ?_⟩, abs_le.2 ⟨?_, ?_⟩⟩⟩ <;> obtain ⟨h1, h2⟩ := hy <;> linarith
    · rw [abs_of_nonpos h] at b1 hM
      refine ⟨m, fun y hy => ⟨abs_le.2 ⟨?_, ?_⟩, abs_le.2 ⟨?_, ?_⟩⟩⟩ <;> obtain ⟨h1, h2⟩ := hy <;> linarith
  have low : ∀ y ∈ Set.Icc l (l + r), c ≤ N * min (cert y Q⁻¹) (a * (Q - p) / N) := fun y hy => by
    rw [mul_min_of_nonneg _ _ N0.le, mul_div_cancel₀ _ N0.ne']
    refine min_le_min ?_ le_rfl
    rw [← cert_abs y]; exact mul_le_mul_of_nonneg_left (cert_anti (abs_nonneg y) (hl y hy).1 _) N0.le
  have pd : ∀ y ∈ Set.Icc l (l + r), 1 / 5 / r ≤ gaussianPDFReal m u y := fun y hy => by
    have h1 : (y - m) ^ 2 ≤ u := by rw [← rr, ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hl y hy).2 2
    have e1 : (3 : ℝ) / 5 ≤ Real.exp (-(y - m) ^ 2 / (2 * u)) := by
      have a1 : Real.exp (-(1 / 2)) ≤ Real.exp (-(y - m) ^ 2 / (2 * u)) := by
        rw [Real.exp_le_exp, neg_div, neg_le_neg_iff, div_le_iff₀ (by positivity)]; linarith
      refine le_trans ?_ a1
      exact half_low
    have e2 : √(2 * Real.pi * u) ≤ 3 * r := Real.sqrt_le_iff.2 ⟨by positivity, by rw [mul_pow, rr]; nlinarith [Real.pi_lt_d2]⟩
    rw [gaussianPDFReal_def]; simp only
    calc 1 / 5 / r = (3 * r)⁻¹ * (3 / 5) := by field_simp
      _ ≤ _ := by have := Real.pi_pos; gcongr
  calc ENNReal.ofReal (1 / 5 * c) = ENNReal.ofReal c * (ENNReal.ofReal (1 / 5 / r) * ENNReal.ofReal (l + r - l)) := by
        rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul c0]; congr 1; field_simp; ring
    _ ≤ ENNReal.ofReal c * gaussianReal m u (Set.Icc l (l + r)) := by
        refine mul_le_mul' le_rfl ?_
        rw [gaussianReal_apply m u0'.ne', ← Real.volume_Icc, ← setLIntegral_const]
        exact setLIntegral_mono (measurable_gaussianPDF m u) fun y hy => ENNReal.ofReal_le_ofReal (pd y hy)
    _ = ∫⁻ y, (Set.Icc l (l + r)).indicator (fun _ => ENNReal.ofReal c) y ∂gaussianReal m u := (lintegral_indicator_const measurableSet_Icc _).symm
    _ ≤ _ := lintegral_mono fun y => by
        by_cases hy : y ∈ Set.Icc l (l + r)
        · rw [Set.indicator_of_mem hy]; exact ENNReal.ofReal_le_ofReal (low y hy)
        · rw [Set.indicator_of_notMem hy]; exact zero_le

/-! ### Where the rule rests it is right, at any mean -/

/-- The certainty loss with a little more known, `1 / (m² + 1 / p)`, and the mean moved out by as much as that moves it: it is no less than a part of what it was. -/
lemma little_more {m : ℝ} {p t : ℝ≥0} (hp : 0 < p) (ht : (t : ℝ) * ((p⁻¹ : ℝ≥0) + m ^ 2) = 1) : 3 / 80 * cert m p⁻¹ ≤ cert (max |m| √(since p (p + t))) (p + t)⁻¹ := by
  have p0 : (0 : ℝ) < p := by exact_mod_cast hp
  have ue : (since p (p + t) : ℝ) = (p⁻¹ : ℝ≥0) - ((p + t)⁻¹ : ℝ≥0) := by rw [since, NNReal.coe_sub (inv_anti₀ hp (le_add_of_nonneg_right zero_le))]
  have s1 := Real.sq_sqrt (NNReal.coe_nonneg (since p (p + t)))
  have V0' : 0 < (p + t)⁻¹ := inv_pos.2 (hp.trans_le (le_add_of_nonneg_right zero_le))
  have w0' : 0 < p⁻¹ := inv_pos.2 hp
  have wp : ((p⁻¹ : ℝ≥0) : ℝ) * p = 1 := by push_cast; field_simp
  have t0 : (0 : ℝ) ≤ t := t.2
  have VQ : (((p + t)⁻¹ : ℝ≥0) : ℝ) * (p + t) = 1 := by push_cast; field_simp
  have mM : max |m| √(since p (p + t)) = |m| ∨ max |m| √(since p (p + t)) = √(since p (p + t)) := max_choice _ _
  generalize max |m| √(since p (p + t)) = M at *
  generalize √(since p (p + t) : ℝ) = r at *
  generalize (since p (p + t) : ℝ) = u at *
  have c1 := cert_floor M V0'
  have c2 := cert_top m w0'
  have C0 : 0 ≤ cert m p⁻¹ := cert_nonneg _ _
  have C0' : 0 ≤ cert M (p + t)⁻¹ := cert_nonneg _ _
  generalize cert m p⁻¹ = C at *
  generalize cert M (p + t)⁻¹ = C' at *
  have w0 : (0 : ℝ) < (p⁻¹ : ℝ≥0) := by exact_mod_cast w0'
  have V0 : (0 : ℝ) < ((p + t)⁻¹ : ℝ≥0) := by exact_mod_cast V0'
  generalize ((p⁻¹ : ℝ≥0) : ℝ) = w at *
  generalize (((p + t)⁻¹ : ℝ≥0) : ℝ) = V at *
  generalize (p : ℝ) = P at *
  generalize (t : ℝ) = T at *
  clear w0' V0' hp
  have n0 : 0 < w + m ^ 2 := by positivity
  have mt : 0 ≤ T * m ^ 2 := by positivity
  have tw : 0 ≤ T * w := by positivity
  have tp : T ≤ P := by
    have : T * w ≤ P * w := by linarith
    exact le_of_mul_le_mul_right this w0
  have wV : w ≤ 2 * V := by
    have : w * (P * (P + T)) ≤ 2 * V * (P * (P + T)) := by
      rw [show w * (P * (P + T)) = w * P * (P + T) by ring, show 2 * V * (P * (P + T)) = V * (P + T) * (2 * P) by ring, wp, VQ]; linarith
    exact le_of_mul_le_mul_right this (by positivity)
  have Vw : V ≤ w := by
    have : V * (P * (P + T)) ≤ w * (P * (P + T)) := by
      rw [show w * (P * (P + T)) = w * P * (P + T) by ring, show V * (P * (P + T)) = V * (P + T) * P by ring, wp, VQ]; linarith
    exact le_of_mul_le_mul_right this (by positivity)
  have M2 : M ^ 2 ≤ m ^ 2 + (w - V) ∧ M ^ 2 * (P + T) ≤ m ^ 2 * P + 1 := by
    have uQ : (w - V) * (P + T) = T * w := by linear_combination wp - VQ
    rcases mM with e | e <;> rw [e]
    · rw [sq_abs]; exact ⟨by linarith, by linarith⟩
    · rw [s1, ue, uQ]; exact ⟨by linarith [sq_nonneg m], by linarith [mul_nonneg (sq_nonneg m) p0.le]⟩
  have hpi := Real.pi_pos
  have d1 : 3 / 5 * den m w ≤ den M V := by
    have e2 : (√(2 * Real.pi * w))⁻¹ ≤ (√(2 * Real.pi * V))⁻¹ := by gcongr
    have e3 : Real.exp (-(1 / 2)) * Real.exp (-(m ^ 2 / (2 * w))) ≤ Real.exp (-(M ^ 2 / (2 * V))) := by
      rw [← Real.exp_add, Real.exp_le_exp]
      have a1 : m ^ 2 / (2 * w) = m ^ 2 * P / 2 := by rw [div_eq_div_iff (by positivity) (by norm_num)]; linear_combination (-2 * m ^ 2) * wp
      have a2 : M ^ 2 / (2 * V) = M ^ 2 * (P + T) / 2 := by rw [div_eq_div_iff (by positivity) (by norm_num)]; linear_combination (-2 * M ^ 2) * VQ
      rw [a1, a2]; linarith [M2.2]
    unfold den
    calc 3 / 5 * ((√(2 * Real.pi * w))⁻¹ * Real.exp (-(m ^ 2 / (2 * w)))) = (√(2 * Real.pi * w))⁻¹ * (3 / 5 * Real.exp (-(m ^ 2 / (2 * w)))) := by ring
      _ ≤ (√(2 * Real.pi * V))⁻¹ * (Real.exp (-(1 / 2)) * Real.exp (-(m ^ 2 / (2 * w)))) := by gcongr; exact half_low
      _ ≤ _ := by gcongr
  have dw := den_pos (m := m) w0
  have b1 : 3 / 20 * (w ^ 2 * den m w) ≤ V ^ 2 * den M V := by
    calc 3 / 20 * (w ^ 2 * den m w) ≤ 3 / 20 * ((2 * V) ^ 2 * den m w) := by gcongr
      _ = V ^ 2 * (3 / 5 * den m w) := by ring
      _ ≤ _ := by gcongr
  have b2 : (3 * V + M ^ 2) * C' ≤ 4 * (w + m ^ 2) * C' := mul_le_mul_of_nonneg_right (by linarith [M2.1, sq_nonneg m]) C0'
  have b3 : (w + m ^ 2) * (3 / 80 * C) ≤ (w + m ^ 2) * C' := by linarith
  exact le_of_mul_le_mul_left b3 n0

/-- **Where the rule asks nothing it is within a constant of any agent**: any mean, width, price and number of episodes. -/
theorem rest_within {a m : ℝ} {p : ℝ≥0} (ha : 0 < a) (hp : 0 < p) (N : ℕ) (h : N * slope m p ≤ a) (s : Plan N) :
    lose a N (bends a N m p) m p ≤ 134 * lose a N s m p := by
  have w0 : (0 : ℝ) < (p⁻¹ : ℝ≥0) := by exact_mod_cast inv_pos.2 hp
  -- to know so much more as moves the mean by one part in itself
  obtain ⟨t, ht⟩ : ∃ t : ℝ≥0, (t : ℝ) = 1 / ((p⁻¹ : ℝ≥0) + m ^ 2) := ⟨⟨1 / ((p⁻¹ : ℝ≥0) + m ^ 2), by positivity⟩, rfl⟩
  have t0 : (0 : ℝ) < t := by rw [ht]; positivity
  have key := any_mean ha hp (lt_add_of_pos_right p (by exact_mod_cast t0)) N s m
  have c3 := little_more (m := m) (t := t) hp (by rw [ht]; field_simp)
  have c4 : N * cert m p⁻¹ ≤ 2 * (a * t) := by have := at_rest_far hp N h; rwa [ht, mul_one_div]
  have C0 : 0 ≤ N * cert m p⁻¹ := mul_nonneg (Nat.cast_nonneg _) (cert_nonneg _ _)
  rw [bends_ends N h, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  have c6 := mul_le_mul_of_nonneg_left c3 (Nat.cast_nonneg (α := ℝ) N)
  have c5 : 3 / 80 * (N * cert m p⁻¹) ≤ min (N * cert (max |m| √(since p (p + t))) (p + t)⁻¹) (a * (((p + t : ℝ≥0) : ℝ) - p)) := le_min (by linarith) (by rw [NNReal.coe_add, add_sub_cancel_left]; linarith)
  refine (ENNReal.ofReal_le_ofReal (?_ : _ ≤ 134 * (1 / 5 * min (N * cert (max |m| √(since p (p + t))) (p + t)⁻¹) (a * (((p + t : ℝ≥0) : ℝ) - p))))).trans ?_
  · linarith
  · rw [ENNReal.ofReal_mul (by norm_num), show ENNReal.ofReal 134 = 134 by norm_num]; exact mul_le_mul' le_rfl key

/-! ### Where it asks three times what is known it isn't -/

lemma never (a m : ℝ) (q : ℝ≥0) : ∀ n, lose a n (fixed (fun _ => 0) n) m q = ENNReal.ofReal (n * cert m q⁻¹)
  | 0 => by simp [lose]
  | n + 1 => by
    change ENNReal.ofReal (a * ((0 : ℝ≥0) : ℝ) + cert m q⁻¹) + ∫⁻ y, lose a n (fixed (fun _ => 0) n) y (q + 0) ∂gaussianReal m (moves q 0) = _
    rw [moves_none, gaussianReal_zero_var, lintegral_dirac, add_zero, never a m q n, ← ENNReal.ofReal_add (by simpa using cert_nonneg m _) (mul_nonneg (Nat.cast_nonneg _) (cert_nonneg _ _))]
    congr 1; push_cast; ring

/-- **The rule as it is in Lean isn't within any constant at far means**, for any number of episodes: it asks three times what is known, where only `1 / (m² + 1 / p)` is worth asking, and never asking loses `K` times less. -/
theorem far_fails {K : ℝ} (hK : 0 ≤ K) {N : ℕ} (hN : 0 < N) : ∃ (a m : ℝ) (s : Plan N), 0 < a ∧ ENNReal.ofReal K * lose a N s m 1 < lose a N (bends a N m 1) m 1 := by
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set m := √(2 * K) with hm
  have m2 : m ^ 2 = 2 * K := Real.sq_sqrt (by positivity)
  have s0 : 0 < slope m 1 := by rw [slope_is]; have := den_pos (m := m) (w := ((1⁻¹ : ℝ≥0) : ℝ)) (by simp); simp only [inv_one, NNReal.coe_one, one_pow, one_mul] at this ⊢; exact this
  have c := (cert_slope m one_pos).2
  simp only [inv_one, NNReal.coe_one, m2] at c
  have C0 := cert_nonneg m 1
  refine ⟨N * slope m 1 / 2, m, fixed (fun _ => 0) N, by positivity, ?_⟩
  set a := N * slope m 1 / 2 with ha
  have a0 : 0 < a := by positivity
  rw [never, ← ENNReal.ofReal_mul hK, inv_one]
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  have asks : a < ((n + 1 : ℕ) : ℝ) * slope m 1 := by rw [ha]; linarith [mul_pos N0 s0]
  have e : lose a (n + 1) (bends a (n + 1) m 1) m 1 = ENNReal.ofReal (a * ((3 * 1 : ℝ≥0) : ℝ) + cert m 1⁻¹) + ∫⁻ y, lose a n (bends a n y (4 * 1)) y (1 + 3 * 1) ∂gaussianReal m (moves 1 (3 * 1)) := by
    rw [bends, ite_eq_left asks]; rfl
  rw [e]
  refine lt_of_lt_of_le ?_ (le_add_of_nonneg_right zero_le)
  rw [ENNReal.ofReal_lt_ofReal_iff_of_nonneg (by positivity), inv_one]
  have h1 := mul_le_mul_of_nonneg_left c N0.le
  have h2 : 0 ≤ ((n + 1 : ℕ) : ℝ) * cert m 1 := by positivity
  have h3 := mul_pos N0 s0
  push_cast at *; rw [ha]; nlinarith

end Checks
end Bend
end Bamdp

#print axioms Bamdp.Bend.Checks.cert_slope
#print axioms Bamdp.Bend.Checks.at_rest_far
#print axioms Bamdp.Bend.Checks.any_mean
#print axioms Bamdp.Bend.Checks.rest_within
#print axioms Bamdp.Bend.Checks.far_fails
