import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic

/-!
# When to rely on a shared continuation

A paired row gives a tied mark X and a pay mark Y = X + δ + noise.
The residual D = mean(Y - X) has variance B conditional on δ.
All rows for this question share the same δ, either zero or d.
The likelihoods here are those of D, with B = b/n for independent
Gaussian residual noises of variance b. Independence across different
questions is unnecessary if the reader has no other evidence on δ.

A separately learnt common component adds its conditional variance to
every risk when it is independent of the residual experiment. The
within-mode oracle is restricted to switching between D and zero.
The reader told the actual value of δ has no discrepancy loss at all.
-/

namespace TiePosterior
open MeasureTheory ProbabilityTheory Real
open scoped NNReal
noncomputable section

/-- On a finite tape the common component X has the same likelihood in
both modes. Only the signed differences y = Y-X remain in the odds.
This identity gives the likelihood of their mean, up to a factor
independent of d. It holds for every realised vector of marks. -/
theorem collapse {n : ℕ} (hn : 0 < n) (y : Fin n → ℝ) (d : ℝ) (b : ℝ≥0) :
    (∏ i, gaussianPDFReal d b (y i)) =
      (∏ i, gaussianPDFReal 0 b (y i)) *
      exp ((d * ((∑ i, y i) / n) - d ^ 2 / 2) / ((b : ℝ) / n)) := by
  have hn' : 0 < (n : ℝ) := by positivity
  have hrow (i : Fin n) : gaussianPDFReal d b (y i) = gaussianPDFReal 0 b (y i) *
       exp ((d * y i - d ^ 2 / 2) / b) := by
    simp only [gaussianPDFReal]
    rw [mul_assoc _ (exp _) (exp _), ← exp_add]
    congr 2
    ring
  simp_rw [hrow]
  rw [Finset.prod_mul_distrib, ← exp_sum, ← Finset.sum_div,
    Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  have he : (d * (∑ i, y i) - n * (d ^ 2 / 2)) / b =
      (d * ((∑ i, y i) / n) - d ^ 2 / 2) / ((b : ℝ) / n) := by
    rw [div_div_eq_mul_div]
    congr 1
    field_simp
  rw [he]

/-- Parameters of the residual experiment. B is a variance. -/
structure Pair where
  p : ℝ
  d : ℝ
  B : ℝ≥0
  hp : 0 < p
  hp' : p < 1
  hB : B ≠ 0

namespace Pair

variable (M : Pair)

def closed (y : ℝ) := (1 - M.p) * gaussianPDFReal 0 M.B y
def opened (y : ℝ) := M.p * gaussianPDFReal M.d M.B y

def weight (y : ℝ) := M.opened y / (M.closed y + M.opened y)

def read (y : ℝ) := M.d * M.weight y

def uncertainty (y : ℝ) := M.closed y * M.opened y / (M.closed y + M.opened y)

def loss (f : ℝ → ℝ) (y : ℝ) :=
  M.closed y * f y ^ 2 + M.opened y * (f y - M.d) ^ 2

def risk := M.d ^ 2 * ∫ y, M.uncertainty y

def signal := M.d ^ 2 / (M.B : ℝ)

theorem posB : 0 < (M.B : ℝ) := by exact_mod_cast (pos_iff_ne_zero.mpr M.hB)

theorem closed_pos (y : ℝ) : 0 < M.closed y :=
  mul_pos (sub_pos.mpr M.hp') (gaussianPDFReal_pos _ _ _ M.hB)

theorem opened_pos (y : ℝ) : 0 < M.opened y :=
  mul_pos M.hp (gaussianPDFReal_pos _ _ _ M.hB)

theorem total_pos (y : ℝ) : 0 < M.closed y + M.opened y :=
  add_pos (M.closed_pos y) (M.opened_pos y)

theorem opened_int : Integrable M.opened :=
  (integrable_gaussianPDFReal _ _).const_mul _

theorem opened_mass : (∫ y, M.opened y) = M.p := by
  unfold opened
  rw [integral_const_mul, integral_gaussianPDFReal_eq_one _ M.hB, mul_one]

theorem unc_nonneg (y : ℝ) : 0 ≤ M.uncertainty y :=
  div_nonneg (mul_nonneg (M.closed_pos y).le (M.opened_pos y).le) (M.total_pos y).le

theorem unc_le (y : ℝ) : M.uncertainty y ≤ M.opened y := by
  unfold uncertainty
  rw [div_le_iff₀ (M.total_pos _)]
  nlinarith [sq_nonneg (M.opened y)]

theorem unc_int : Integrable M.uncertainty := by
  refine M.opened_int.mono' ?_ (ae_of_all _ fun y => ?_)
  · unfold uncertainty opened closed
    exact (by fun_prop : Measurable _).aestronglyMeasurable
  · rw [Real.norm_eq_abs, abs_of_nonneg (M.unc_nonneg y)]
    exact M.unc_le y

/-- Pointwise Bayes identity. Thus the density odds really give the
minimum-risk reading, including among nonlinear or biased readers. -/
theorem complete (f : ℝ → ℝ) (y : ℝ) :
    M.loss f y = M.d ^ 2 * M.uncertainty y +
      (M.closed y + M.opened y) * (f y - M.read y) ^ 2 := by
  unfold loss uncertainty read weight
  have h := M.total_pos y
  field_simp
  ring

theorem attained : (∫ y, M.loss M.read y) = M.risk := by
  simp only [M.complete M.read, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow, mul_zero, add_zero]
  exact integral_const_mul _ _

theorem optimal (f : ℝ → ℝ) (hi : Integrable (M.loss f)) :
    M.risk ≤ ∫ y, M.loss f y := by
  unfold risk
  rw [← integral_const_mul]
  refine integral_mono (M.unc_int.const_mul _) hi fun y => ?_
  rw [M.complete]
  exact le_add_of_nonneg_right (mul_nonneg (M.total_pos y).le (sq_nonneg _))

theorem tie_bound : M.risk ≤ M.p * M.d ^ 2 := by
  have h := integral_mono M.unc_int M.opened_int M.unc_le
  rw [M.opened_mass] at h
  unfold risk
  rw [mul_comm]
  exact mul_le_mul_of_nonneg_right h (sq_nonneg _)

private theorem second_moment (a : ℝ) :
    (∫ y, gaussianPDFReal a M.B y * (y - a) ^ 2) = M.B := by
  have h := variance_fun_id_gaussianReal (μ := a) (v := M.B)
  rw [variance_eq_integral measurable_id'.aemeasurable, integral_id_gaussianReal,
    integral_gaussianReal_eq_integral_smul M.hB] at h
  exact h

private theorem second_int (a : ℝ) :
    Integrable (fun y => gaussianPDFReal a M.B y * (y - a) ^ 2) := by
  by_contra h
  have he := M.second_moment a
  rw [integral_undef h] at he
  exact M.posB.ne he

theorem pay_risk : Integrable (M.loss id) ∧ (∫ y, M.loss id y) = M.B := by
  have h (y : ℝ) : M.loss id y =
      (1 - M.p) * (gaussianPDFReal 0 M.B y * (y - 0) ^ 2) +
      M.p * (gaussianPDFReal M.d M.B y * (y - M.d) ^ 2) := by
    simp only [loss, closed, opened, id_eq, mul_assoc, sub_zero]
  rw [funext h]
  have hi := (M.second_int 0).const_mul (1 - M.p)
  have hj := (M.second_int M.d).const_mul M.p
  refine ⟨hi.add hj, ?_⟩
  rw [integral_add hi hj, integral_const_mul, integral_const_mul,
    M.second_moment, M.second_moment]
  ring

/-- The better fixed reading is dominated for every row count. -/
theorem fixed_bound : M.risk ≤ min (M.p * M.d ^ 2) (M.B : ℝ) := by
  exact le_min M.tie_bound ((M.optimal id M.pay_risk.1).trans_eq M.pay_risk.2)

/-- The common Gaussian likelihood ratio gives the posterior odds. -/
def logOdds (y : ℝ) :=
  log (M.p / (1 - M.p)) + (M.d * y - M.d ^ 2 / 2) / M.B

private theorem density_ratio (y : ℝ) :
    M.opened y = M.closed y * exp (M.logOdds y) := by
  have hp := sub_pos.mpr M.hp'
  have e : gaussianPDFReal M.d M.B y = gaussianPDFReal 0 M.B y *
      exp ((M.d * y - M.d ^ 2 / 2) / M.B) := by
    simp only [gaussianPDFReal]
    rw [mul_assoc _ (exp _) (exp _), ← exp_add]
    congr 2
    ring
  unfold opened closed logOdds
  rw [exp_add, exp_log (div_pos M.hp hp), e]
  field_simp

theorem posterior (y : ℝ) :
    M.read y = M.d * (exp (M.logOdds y) / (1 + exp (M.logOdds y))) := by
  unfold read weight
  rw [M.density_ratio]
  have h := M.closed_pos y
  have hx := exp_pos (M.logOdds y)
  field_simp

private theorem conditional (y : ℝ) :
    M.uncertainty y = M.opened y / (1 + exp (M.logOdds y)) := by
  unfold uncertainty
  rw [M.density_ratio]
  have h := M.closed_pos y
  have hx := exp_pos (M.logOdds y)
  field_simp

/-- At this signal strength the log odds have a symmetric law under
the nonzero discrepancy. The posterior puts exactly half its mass
on the wrong mode in expectation under that mode. -/
theorem crossing (h : M.signal = 2 * log ((1 - M.p) / M.p)) :
    M.risk = M.p * M.d ^ 2 / 2 := by
  have he (y : ℝ) : M.logOdds (2 * M.d - y) = -M.logOdds y := by
    have hlog : log (M.p / (1 - M.p)) = -M.signal / 2 := by
      rw [h, ← inv_div, log_inv]
      ring
    unfold logOdds
    rw [hlog]
    unfold signal
    ring
  have hm (y : ℝ) : M.opened (2 * M.d - y) = M.opened y := by
    simp only [opened, gaussianPDFReal, show (2 * M.d - y - M.d) ^ 2 = (y - M.d) ^ 2 by ring]
  have hsym : (fun y => M.uncertainty (2 * M.d - y)) =
      fun y => M.opened y - M.uncertainty y := by
    funext y
    rw [M.conditional, M.conditional, hm, he, exp_neg]
    have hx := exp_pos (M.logOdds y)
    field_simp
    ring
  have hi := integral_sub_left_eq_self M.uncertainty volume (2 * M.d)
  rw [hsym, integral_sub M.opened_int M.unc_int, M.opened_mass] at hi
  unfold risk
  linear_combination -M.d ^ 2 / 2 * hi

/-- Half the geometric mean of the weighted densities is an envelope
for the unresolved posterior variance, including when the classes are
nearly disjoint. -/
private theorem bridge (y : ℝ) :
    M.uncertainty y ≤
      (√M.p * exp (-M.signal / 8) / 2) * gaussianPDFReal (M.d / 2) M.B y := by
  have hprod : (exp (-M.signal / 8) * gaussianPDFReal (M.d / 2) M.B y) ^ 2 =
      gaussianPDFReal 0 M.B y * gaussianPDFReal M.d M.B y := by
    have aux (c a b d e : ℝ) (h : a + b + (a + b) = d + e) :
        (exp a * (c * exp b)) ^ 2 = c * exp d * (c * exp e) := by
      rw [mul_left_comm, ← exp_add, mul_pow, sq (exp _), ← exp_add, h, exp_add]
      ring
    unfold signal gaussianPDFReal
    apply aux
    ring
  have h (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
      a * b / (a + b) ≤ √(a * b) / 2 := by
    have hsum : 2 * √(a * b) ≤ a + b := by
      apply le_of_sq_le_sq _ (by positivity)
      rw [mul_pow, sq_sqrt (by positivity)]
      nlinarith [sq_nonneg (a - b)]
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith [mul_le_mul_of_nonneg_left hsum (sqrt_nonneg (a * b)), sq_sqrt (mul_pos ha hb).le]
  refine (h _ _ (M.closed_pos y) (M.opened_pos y)).trans ?_
  have hp := M.hp
  have hn := gaussianPDFReal_nonneg (M.d / 2) M.B y
  have hu : M.closed y * M.opened y ≤
      (√M.p * (exp (-M.signal / 8) * gaussianPDFReal (M.d / 2) M.B y)) ^ 2 := by
    rw [mul_pow, sq_sqrt hp.le, hprod]
    unfold closed opened
    calc
      _ = (1 - M.p) * (M.p * (gaussianPDFReal 0 M.B y * gaussianPDFReal M.d M.B y)) := by ring
      _ ≤ _ := mul_le_of_le_one_left (mul_nonneg hp.le
          (mul_nonneg (gaussianPDFReal_nonneg ..) (gaussianPDFReal_nonneg ..))) (by linarith)
  have hs := Real.sqrt_le_sqrt hu
  rw [sqrt_sq (by positivity)] at hs
  exact (div_le_div_of_nonneg_right hs (by norm_num : (0 : ℝ) ≤ 2)).trans_eq (by ring)

theorem decay : M.risk ≤ M.d ^ 2 * (√M.p * exp (-M.signal / 8) / 2) := by
  have h := integral_mono M.unc_int
    ((integrable_gaussianPDFReal _ _).const_mul _) M.bridge
  rw [integral_const_mul, integral_gaussianPDFReal_eq_one _ M.hB, mul_one] at h
  exact mul_le_mul_of_nonneg_left h (sq_nonneg _)

/-- A lower bound at all signal strengths. Near zero the posterior
has not accumulated enough likelihood to identify a rare discrepancy. -/
theorem lower : M.p * M.d ^ 2 * (1 - M.p * exp M.signal / (1 - M.p)) ≤ M.risk := by
  let C := M.p ^ 2 * exp M.signal / (1 - M.p)
  let φ := gaussianPDFReal (2 * M.d) M.B
  have h0 := sub_pos.mpr M.hp'
  have he (y : ℝ) : M.opened y ^ 2 = M.closed y * (C * φ y) := by
    have hx : gaussianPDFReal M.d M.B y ^ 2 =
        gaussianPDFReal 0 M.B y * (exp M.signal * φ y) := by
      have aux (c a b d e : ℝ) (h : a + a = b + (d + e)) :
          (c * exp a) ^ 2 = c * exp b * (exp d * (c * exp e)) := by
        rw [mul_pow, sq (exp _), ← exp_add, h, exp_add, exp_add]
        ring
      unfold signal φ gaussianPDFReal
      apply aux
      ring
    unfold opened closed C
    rw [mul_pow, hx]
    field_simp
  have h (y : ℝ) : M.opened y - C * φ y ≤ M.uncertainty y := by
    have hn : 0 ≤ C * φ y :=
      mul_nonneg (div_nonneg (mul_nonneg (sq_nonneg _) (exp_pos _).le) h0.le)
        (gaussianPDFReal_nonneg ..)
    unfold uncertainty
    rw [le_div_iff₀ (M.total_pos y)]
    nlinarith [he y, mul_nonneg hn (M.opened_pos y).le]
  have hi : Integrable (fun y => C * φ y) := (integrable_gaussianPDFReal ..).const_mul C
  have hu := integral_mono (M.opened_int.sub hi) M.unc_int h
  rw [integral_sub' M.opened_int hi, M.opened_mass, integral_const_mul,
      show (∫ y, φ y) = 1 from integral_gaussianPDFReal_eq_one _ M.hB, mul_one] at hu
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hu (sq_nonneg M.d))
  unfold C
  exact le_of_eq (by ring)

/-- The prior cost in nats. -/
def price := -log M.p

theorem price_pos : 0 < M.price := neg_pos.mpr (log_neg M.hp M.hp')

private theorem rescale :
    √M.p * exp (-M.signal / 8) = M.p / exp (M.signal / 8 - M.price / 2) := by
  have hp := M.hp
  apply (eq_div_iff (exp_pos _).ne').mpr
  rw [mul_assoc, ← exp_add, show -M.signal / 8 + (M.signal / 8 - M.price / 2) =
    log M.p / 2 by unfold price; ring]
  rw [← log_sqrt hp.le, exp_log (sqrt_pos.2 hp), mul_self_sqrt hp.le]

private theorem log_bound : M.risk ≤ 4 * (1 + M.price) * M.p * M.B := by
  have hb := M.posB
  have hl := M.price_pos
  have hp := M.hp
  have hd : M.d ^ 2 = M.signal * M.B := (div_mul_cancel₀ _ hb.ne').symm
  by_cases h : M.signal ≤ 4 * (1 + M.price)
  · refine M.tie_bound.trans ?_
    rw [hd]
    have hu := mul_le_mul_of_nonneg_right h (mul_nonneg hp.le hb.le)
    linarith
  · have hu : M.signal ≤ 8 * (1 + M.price) * exp (M.signal / 8 - M.price / 2) := by
      have he := Real.add_one_le_exp (M.signal / 8 - M.price / 2)
      have hg : 1 ≤ exp (M.signal / 8 - M.price / 2) := by linarith
      nlinarith [mul_le_mul_of_nonneg_left hg hl.le]
    refine M.decay.trans ?_
    rw [M.rescale, hd]
    have hx := exp_pos (M.signal / 8 - M.price / 2)
    generalize exp (M.signal / 8 - M.price / 2) = t at hu hx ⊢
    field_simp
    linarith

/-- A uniform comparison for all positive residual variances B, hence
for B = b/n at every n. The price is logarithmic in inverse mass. -/
theorem oracle_bound (A : ℝ) (ha : 0 ≤ A) :
    A + M.risk ≤ 4 * (1 + M.price) * (A + M.p * min (M.d ^ 2) (M.B : ℝ)) := by
  have hp := M.price_pos
  have hu : 1 ≤ 4 * (1 + M.price) := by linarith
  rw [mul_add]
  refine add_le_add (le_mul_of_one_le_left ha hu) ?_
  rcases le_total (M.d ^ 2) (M.B : ℝ) with h | h
  · rw [min_eq_left h]
    exact M.tie_bound.trans (le_mul_of_one_le_left (mul_nonneg M.hp.le (sq_nonneg _)) hu)
  · rw [min_eq_right h, ← mul_assoc]
    exact M.log_bound

/-- A direct bound is tighter near an even prior. -/
theorem mass_bound (A : ℝ) (ha : 0 ≤ A) :
    A + M.risk ≤ (A + M.p * min (M.d ^ 2) (M.B : ℝ)) / M.p := by
  rw [le_div_iff₀ M.hp, add_mul]
  refine add_le_add (mul_le_of_le_one_right ha M.hp'.le) ?_
  rw [mul_comm]
  refine mul_le_mul_of_nonneg_left (le_min ?_ (M.fixed_bound.trans (min_le_right ..))) M.hp.le
  exact M.tie_bound.trans (mul_le_of_le_one_left (sq_nonneg _) M.hp'.le)

/-- A family attaining the logarithmic cost, at any noise variance.
p = 1/(1+exp L). The oracle that chooses between zero and the direct
mark after learning the mode pays p B. Every estimator pays ≥ L p B. -/
def hard (L : ℝ) (B : ℝ≥0) (hb : B ≠ 0) : Pair where
  p := 1 / (1 + exp L)
  d := √(2 * L * B)
  B := B
  hp := by positivity
  hp' := by rw [div_lt_one (by positivity)]; linarith [exp_pos L]
  hB := hb

theorem hard_risk {L : ℝ} (hl : 1 ≤ L) (B : ℝ≥0) (hb : B ≠ 0) :
    let R := hard L B hb
    R.risk = L * (R.p * min (R.d ^ 2) (B : ℝ)) := by
  let R := hard L B hb
  have hn : 0 ≤ L := by linarith
  have hd : R.d ^ 2 = 2 * L * B := sq_sqrt (by positivity)
  have hv : 0 < (B : ℝ) := R.posB
  have ho : (1 - R.p) / R.p = exp L := by
    simp only [R, hard]
    field_simp
    ring
  have hx : R.signal = 2 * log ((1 - R.p) / R.p) := by
    rw [ho, log_exp]
    change R.d ^ 2 / (B : ℝ) = 2 * L
    rw [hd, mul_div_cancel_right₀ _ hv.ne']
  change R.risk = L * (R.p * min (R.d ^ 2) (B : ℝ))
  rw [R.crossing hx, hd, min_eq_right (by nlinarith : (B : ℝ) ≤ 2 * L * B)]
  ring

theorem hard_floor {L : ℝ} (hl : 1 ≤ L) (B : ℝ≥0) (hb : B ≠ 0) (f : ℝ → ℝ)
    (hi : Integrable ((hard L B hb).loss f)) :
    let R := hard L B hb
    L * (R.p * min (R.d ^ 2) (B : ℝ)) ≤ ∫ y, R.loss f y :=
  (hard_risk hl B hb).symm.le.trans ((hard L B hb).optimal f hi)

/-- Even after adding a common risk A, the logarithmic separation
survives when A is no larger than the oracle's discrepancy risk.
For the independent common channel, a ≤ p b suffices. -/
theorem hard_total {L : ℝ} (hl : 1 ≤ L) (B : ℝ≥0) (hb : B ≠ 0) (A : ℝ)
    (ha : A ≤ (hard L B hb).p * min ((hard L B hb).d ^ 2) (B : ℝ))
    (f : ℝ → ℝ) (hi : Integrable ((hard L B hb).loss f)) :
    let R := hard L B hb
    (1 + L) / 2 * (A + R.p * min (R.d ^ 2) (B : ℝ)) ≤ A + ∫ y, R.loss f y := by
  have ht := hard_floor hl B hb f hi
  dsimp only at ht ⊢
  linarith only [ht, mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr hl)]

end Pair

/-! ## Unknown variance class

In the nonzero class the discrepancy has a Gaussian prior of variance
T. The following factorisation also gives the independent common
component's posterior, using its own prior and observation variances.
-/

private theorem gauss_mse (m a : ℝ) (B : ℝ≥0) (hb : B ≠ 0) :
    (∫ x, gaussianPDFReal m B x * (x - a) ^ 2) = B + (a - m) ^ 2 := by
  have hi : MemLp id 2 (gaussianReal m B) :=
    memLp_id_gaussianReal' 2 (by norm_num)
  have h := variance_eq_sub (hi.sub (memLp_const a))
  have hc := variance_sub_const hi.aestronglyMeasurable a
  change variance (fun x => x - a) (gaussianReal m B) =
    (∫ x, (x - a) ^ 2 ∂gaussianReal m B) - (∫ x, x - a ∂gaussianReal m B) ^ 2 at h
  simp only [id_eq] at hc
  have hi' : Integrable (fun x => x) (gaussianReal m B) := hi.integrable (by norm_num)
  rw [hc, variance_id_gaussianReal, integral_sub hi' (integrable_const a)] at h
  simp only [integral_id_gaussianReal, integral_const, probReal_univ, one_smul] at h
  rw [integral_gaussianReal_eq_integral_smul hb] at h
  simp only [smul_eq_mul] at h
  linarith

/-- Conditional Gaussian mean multiplier and residual variance. -/
def gain (T B : ℝ≥0) : ℝ := (T : ℝ) / (T + B : ℝ)

def residual (T B : ℝ≥0) := (T * B) / (T + B)

theorem posterior_product (T B : ℝ≥0) (ht : T ≠ 0) (hb : B ≠ 0) (x y : ℝ) :
    gaussianPDFReal 0 T x * gaussianPDFReal x B y =
    gaussianPDFReal 0 (T+B) y * gaussianPDFReal (gain T B * y) (residual T B) x := by
  have ht' : 0 < (T : ℝ) := by exact_mod_cast (pos_iff_ne_zero.mpr ht)
  have hb' : 0 < (B : ℝ) := by exact_mod_cast (pos_iff_ne_zero.mpr hb)
  simp only [gaussianPDFReal, gain, residual, NNReal.coe_add, NNReal.coe_div, NNReal.coe_mul]
  rw [mul_mul_mul_comm, mul_mul_mul_comm (√(2 * π * (↑T + ↑B)))⁻¹, ← exp_add, ← exp_add,
    ← mul_inv, ← mul_inv, ← sqrt_mul (by positivity), ← sqrt_mul (by positivity)]
  congr 1
  · congr 2
    field_simp
  · congr 1
    field_simp
    ring

theorem gaussian_loss (T B : ℝ≥0) (ht : T ≠ 0) (hb : B ≠ 0) (y f : ℝ) :
    (∫ x, gaussianPDFReal 0 T x * gaussianPDFReal x B y * (x - f) ^ 2) =
    gaussianPDFReal 0 (T+B) y * (gain T B * B + (f - gain T B * y) ^ 2) := by
  have hv : residual T B ≠ 0 := by
    have ht' := pos_iff_ne_zero.mpr ht
    have hb' := pos_iff_ne_zero.mpr hb
    unfold residual
    positivity
  simp_rw [fun x => posterior_product T B ht hb x y, mul_assoc]
  rw [integral_const_mul, gauss_mse _ _ _ hv]
  simp only [gain, residual, NNReal.coe_add, NNReal.coe_div, NNReal.coe_mul]
  ring

/-- With probability p there is a persistent Gaussian discrepancy.
With the remaining probability the tied effect is exact. -/
structure Scale where
  p : ℝ
  T : ℝ≥0
  B : ℝ≥0
  hp : 0 < p
  hp' : p < 1
  ht : T ≠ 0
  hb : B ≠ 0

namespace Scale
variable (M : Scale)

def u := gain M.T M.B
def a (y : ℝ) := (1 - M.p) * gaussianPDFReal 0 M.B y
def b (y : ℝ) := M.p * gaussianPDFReal 0 (M.T + M.B) y
def w (y : ℝ) := M.b y / (M.a y + M.b y)
def read (y : ℝ) := M.w y * (M.u * y)

/-- Unnormalised conditional loss, with the latent discrepancy integrated out. -/
def loss (f : ℝ → ℝ) (y : ℝ) :=
  M.a y * (f y) ^ 2 + M.b y * (M.u * M.B + (f y - M.u * y) ^ 2)

theorem integrate (f : ℝ → ℝ) (y : ℝ) :
    M.a y * (f y) ^ 2 +
        M.p * (∫ x, gaussianPDFReal 0 M.T x * gaussianPDFReal x M.B y * (x - f y) ^ 2) =
      M.loss f y := by
  rw [gaussian_loss M.T M.B M.ht M.hb]
  simp only [loss, b, u, mul_assoc]

def extra (y : ℝ) :=
  M.a y * M.b y / (M.a y + M.b y) * (M.u * y) ^ 2

theorem a_pos (y : ℝ) : 0 < M.a y :=
  mul_pos (sub_pos.mpr M.hp') (gaussianPDFReal_pos _ _ _ M.hb)

theorem b_pos (y : ℝ) : 0 < M.b y :=
  mul_pos M.hp (gaussianPDFReal_pos _ _ _ (by simp [M.ht]))

theorem total_pos (y : ℝ) : 0 < M.a y + M.b y := add_pos (M.a_pos y) (M.b_pos y)

theorem complete (f : ℝ → ℝ) (y : ℝ) :
    M.loss f y = M.b y * (M.u * M.B) + M.extra y +
      (M.a y + M.b y) * (f y - M.read y) ^ 2 := by
  unfold loss extra read w
  have ht := M.total_pos y
  field_simp
  ring

theorem extra_eq (y : ℝ) :
    M.extra y = (M.a y + M.b y) * M.w y * (1 - M.w y) * (M.u * y) ^ 2 := by
  have ht := M.total_pos y
  unfold extra w
  field_simp
  ring

private theorem extra_control (y : ℝ) :
    ‖M.extra y‖ ≤ ((1 - M.p) * M.u ^ 2) * (gaussianPDFReal 0 M.B y * (y - 0) ^ 2) := by
  have hp := M.a_pos y
  have hq := M.b_pos y
  have ht := M.total_pos y
  have he : M.a y * M.b y / (M.a y + M.b y) ≤ M.a y := by
    rw [div_le_iff₀ ht]
    nlinarith [sq_nonneg (M.a y)]
  unfold extra
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  refine (mul_le_mul_of_nonneg_right he (sq_nonneg _)).trans_eq ?_
  unfold a
  ring

theorem extra_int : Integrable M.extra ∧
    (∫ y, M.extra y) ≤ (1 - M.p) * M.u ^ 2 * M.B := by
  have hm := gauss_mse 0 0 M.B M.hb
  rw [sub_self, sq, mul_zero, add_zero] at hm
  have hi : Integrable (fun y => gaussianPDFReal 0 M.B y * (y - 0) ^ 2) := by
    by_contra hn
    rw [integral_undef hn] at hm
    exact M.hb (by exact_mod_cast hm.symm)
  have hg := hi.const_mul ((1 - M.p) * M.u ^ 2)
  have he : Integrable M.extra := by
    refine hg.mono' ?_ (ae_of_all _ M.extra_control)
    unfold extra a b
    exact (by fun_prop : Measurable _).aestronglyMeasurable
  refine ⟨he, ?_⟩
  have h := integral_mono he hg fun y => (le_abs_self _).trans
    (by simpa only [Real.norm_eq_abs] using M.extra_control y)
  rwa [integral_const_mul, hm] at h

theorem risk : Integrable (M.loss M.read) ∧
    (∫ y, M.loss M.read y) = M.p * M.u * M.B + ∫ y, M.extra y := by
  have h : M.loss M.read = fun y => M.b y * (M.u * M.B) + M.extra y := by
    funext y
    rw [M.complete, sub_self]
    ring
  have hi : Integrable (fun y => M.b y * (M.u * M.B)) :=
    ((integrable_gaussianPDFReal ..).const_mul M.p).mul_const _
  rw [h]
  refine ⟨hi.add M.extra_int.1, ?_⟩
  rw [integral_add hi M.extra_int.1, integral_mul_const]
  unfold b
  rw [integral_const_mul, integral_gaussianPDFReal_eq_one _ (by simp [M.ht])]
  ring

theorem optimal (f : ℝ → ℝ) (hi : Integrable (M.loss f)) :
    (∫ y, M.loss M.read y) ≤ ∫ y, M.loss f y := by
  refine integral_mono M.risk.1 hi fun y => ?_
  rw [M.complete M.read, M.complete f, sub_self, zero_pow (by decide : 2 ≠ 0), mul_zero, add_zero]
  exact le_add_of_nonneg_right (mul_nonneg (M.total_pos y).le (sq_nonneg _))

/-- Uniform factor 1/p against a reader told the variance class. -/
theorem cost_bound (A : ℝ) (ha : 0 ≤ A) :
    A + (∫ y, M.loss M.read y) ≤ (A + M.p * M.u * M.B) / M.p := by
  have hp := M.hp
  have hp' := M.hp'
  have ht : 0 < (M.T : ℝ) := by exact_mod_cast (pos_iff_ne_zero.mpr M.ht)
  have hb : 0 < (M.B : ℝ) := by exact_mod_cast (pos_iff_ne_zero.mpr M.hb)
  have hu : 0 ≤ M.u := by unfold u gain; positivity
  have hv : M.u ≤ 1 := by unfold u gain; rw [div_le_one (by positivity)]; linarith
  have h := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (show M.u ^ 2 ≤ M.u by nlinarith) (sub_nonneg.mpr hp'.le)) hb.le
  have h1 := M.extra_int.2.trans h
  have h2 : (∫ y, M.loss M.read y) ≤ M.u * M.B := by rw [M.risk.2]; linarith
  rw [le_div_iff₀ hp, add_mul]
  exact add_le_add (mul_le_of_le_one_right ha hp'.le)
    ((mul_le_mul_of_nonneg_right h2 hp.le).trans_eq (by ring))

end Scale

/-! ## When the same error is charged at each delay

One supplied sign Z is retained for k turns, each paying Zδ plus
independent unit Gaussian noise. With the sign removed the readings
are yᵢ = δ + noiseᵢ, with one common standard Gaussian δ. A belief in k
independent standard Gaussian discrepancies gets every marginal right.
The posterior kernels and the risks of the resulting readings differ.
-/

namespace Repeated
open Finset

/-- Negative twice log density up to a constant, when the discrepancy
is shared. The posterior mean of kδ is k/(k+1) times the signed sum. -/
theorem shared_kernel {k : ℕ} (y : Fin k → ℝ) (δ : ℝ) :
    δ ^ 2 + ∑ i, (y i - δ) ^ 2 =
    ((k : ℝ) + 1) * (δ - (∑ i, y i) / (k + 1 : ℝ)) ^ 2 +
      (∑ i, y i ^ 2) - (∑ i, y i) ^ 2 / (k + 1 : ℝ) := by
  simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- The independent belief reads half the sum and reports variance k/2. -/
theorem separate_kernel {k : ℕ} (y δ : Fin k → ℝ) :
    ∑ i, (δ i ^ 2 + (y i - δ i) ^ 2) =
    ∑ i, (2 * (δ i - y i / 2) ^ 2 + y i ^ 2 / 2) := by
  exact sum_congr rfl fun i _ => by ring

def risk (k r : ℝ) := (1 - r) ^ 2 * k ^ 2 + r ^ 2 * k

/-- The MSE calculation only needs these three second moments under
the actual shared law. N is the sum of the signed fresh noises. -/
theorem mse {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (δ N : Ω → ℝ) (k r : ℝ)
    (id2 : Integrable (fun x => δ x ^ 2) μ)
    (in2 : Integrable (fun x => N x ^ 2) μ)
    (ic : Integrable (fun x => δ x * N x) μ)
    (hd : ∫ x, δ x ^ 2 ∂μ = 1) (hn : ∫ x, N x ^ 2 ∂μ = k)
    (hc : ∫ x, δ x * N x ∂μ = 0) :
    (∫ x, (k * δ x - r * (k * δ x + N x)) ^ 2 ∂μ) = risk k r := by
  have h (x : Ω) : (k * δ x - r * (k * δ x + N x)) ^ 2 =
      ((1 - r) ^ 2 * k ^ 2) * δ x ^ 2 + r ^ 2 * N x ^ 2 -
      (2 * r * (1 - r) * k) * (δ x * N x) := by ring
  simp_rw [h]
  have he : Integrable (fun x => (1 - r) ^ 2 * k ^ 2 * δ x ^ 2 + r ^ 2 * N x ^ 2) μ :=
    (id2.const_mul _).add (in2.const_mul _)
  rw [integral_sub he (ic.const_mul _),
    integral_add (id2.const_mul _) (in2.const_mul _), integral_const_mul,
    integral_const_mul, integral_const_mul, hd, hn, hc]
  unfold risk
  ring

theorem costs {k : ℝ} (hk : 0 < k) :
    risk k (1 / 2) = k * (k + 1) / 4 ∧ risk k 1 = k ∧
    risk k (k / (k + 1)) = k ^ 2 / (k + 1) := by
  unfold risk
  refine ⟨by ring, by ring, ?_⟩
  field_simp
  ring

theorem mismatch {k : ℝ} (hk : 0 < k) :
    risk k (1 / 2) / risk k 1 = (k + 1) / 4 ∧
    risk k (1 / 2) / (k / 2) = (k + 1) / 2 ∧
    risk k (1 / 2) / risk k (k / (k + 1)) = (k + 1) ^ 2 / (4 * k) := by
  obtain ⟨h1, h2, h3⟩ := costs hk
  rw [h1, h2, h3]
  refine ⟨?_, ?_, ?_⟩ <;> field_simp
  norm_num

end Repeated

end
end TiePosterior

#print axioms TiePosterior.Pair.attained
#print axioms TiePosterior.Pair.optimal
#print axioms TiePosterior.Pair.fixed_bound
#print axioms TiePosterior.Pair.posterior
#print axioms TiePosterior.Pair.crossing
#print axioms TiePosterior.Pair.oracle_bound
#print axioms TiePosterior.Pair.mass_bound
#print axioms TiePosterior.Pair.hard_floor
#print axioms TiePosterior.gaussian_loss
#print axioms TiePosterior.Scale.integrate
#print axioms TiePosterior.Scale.risk
#print axioms TiePosterior.Scale.optimal
#print axioms TiePosterior.Scale.cost_bound
#print axioms TiePosterior.Repeated.shared_kernel
#print axioms TiePosterior.Repeated.separate_kernel
#print axioms TiePosterior.Repeated.mse
#print axioms TiePosterior.Repeated.mismatch
#print axioms TiePosterior.Pair.lower
#print axioms TiePosterior.Pair.decay
#print axioms TiePosterior.Scale.extra_eq
#print axioms TiePosterior.collapse
#print axioms TiePosterior.Pair.hard_total
