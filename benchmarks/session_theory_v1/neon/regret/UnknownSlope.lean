import Mathlib.Tactic

/-!
# Estimating the signed population mean with an unknown common bias

Item 298. The law on distinct cells is specified by its finite predictive
recursion. Starting with one pseudocount of each sign, after observing
k pluses in m cells the chance of another plus is (k+1)/(m+2).
This is the predictive law of a uniform prior on the Bernoulli parameter.

The target is the mean of the M actual signs, including those already
observed. It is not the mean of an independent new population.
-/

namespace UnknownSlope

noncomputable section

def prob (m k : ℕ) : ℝ := (k + 1 : ℝ) / (m + 2 : ℝ)

theorem prob_range {m k : ℕ} (hk : k ≤ m) : 0 < prob m k ∧ prob m k < 1 := by
  unfold prob
  constructor
  · positivity
  · rw [div_lt_one (by positivity : (0 : ℝ) < m + 2)]
    linarith [show (k : ℝ) ≤ m by exact_mod_cast hk]

/-- Average a function of the final plus count after U more distinct cells. -/
def avg : ℕ → ℕ → ℕ → (ℕ → ℝ) → ℝ
  | 0, _, k, f => f k
  | U + 1, m, k, f =>
    prob m k * avg U (m+1) (k+1) f + (1 - prob m k) * avg U (m+1) k f

theorem avg_one (U m k : ℕ) : avg U m k (fun _ => 1) = 1 := by
  induction U generalizing m k with
  | zero => rfl
  | succ U ih => rw [avg, ih, ih]; ring

theorem avg_mono (U m k : ℕ) (hk : k ≤ m) {f g : ℕ → ℝ} (h : ∀ j, f j ≤ g j) :
    avg U m k f ≤ avg U m k g := by
  induction U generalizing m k with
  | zero => exact h k
  | succ U ih =>
    obtain ⟨hp, hq⟩ := prob_range hk
    rw [avg, avg]
    exact add_le_add (mul_le_mul_of_nonneg_left (ih _ _ (Nat.succ_le_succ hk)) hp.le)
      (mul_le_mul_of_nonneg_left (ih _ _ (Nat.le_succ_of_le hk)) (sub_nonneg.mpr hq.le))

theorem avg_mul (U m k : ℕ) (c : ℝ) (f : ℕ → ℝ) :
    avg U m k (fun j => c * f j) = c * avg U m k f := by
  induction U generalizing m k with
  | zero => rfl
  | succ U ih => rw [avg, avg, ih, ih]; ring

def spread (m k : ℕ) := prob m k * (1 - prob m k)

/-- One step multiplies the expected posterior Bernoulli variance by
1 - 1/(m+3)². The factored form makes the product telescope. -/
theorem spread_step (m k : ℕ) :
    prob m k * spread (m+1) (k+1) + (1 - prob m k) * spread (m+1) k =
      ((m : ℝ) + 2) * (m + 4) / (m + 3) ^ 2 * spread m k := by
  unfold spread prob
  push_cast
  field_simp
  ring

theorem expected_spread (U m k : ℕ) :
    avg U m k (spread (m+U)) =
      ((m : ℝ) + 2) * (m + U + 3) / ((m + 3) * (m + U + 2)) * spread m k := by
  induction U generalizing m k with
  | zero =>
    rw [avg, Nat.add_zero]
    push_cast
    field_simp
    ring
  | succ U ih =>
    rw [avg, show m + (U+1) = m+1+U by omega, ih, ih]
    rw [mul_left_comm (prob m k), mul_left_comm (1 - prob m k), ← mul_add, spread_step]
    push_cast
    field_simp
    ring

def total (m k : ℕ) : ℝ := 2 * k - (m : ℝ)

/-- The observed signed sum plus the forecast of the remaining sum. -/
def forecast (m k U : ℕ) : ℝ := total m k + U * (2 * prob m k - 1)

def variance (m k U : ℕ) : ℝ :=
  (4 * U * (m + U + 2) / (m + 3) : ℝ) * spread m k

theorem forecast_step (m k U : ℕ) :
    prob m k * forecast (m+1) (k+1) U + (1 - prob m k) * forecast (m+1) k U =
      forecast m k (U+1) := by
  unfold forecast total prob
  push_cast
  field_simp
  ring

theorem expected_total (U m k : ℕ) :
    avg U m k (total (m+U)) = forecast m k U := by
  induction U generalizing m k with
  | zero => simp [avg, forecast]
  | succ U ih =>
    rw [avg, show m + (U+1) = m+1+U by omega, ih, ih, forecast_step]

private theorem mixture (p x y b : ℝ) :
    p * (x - b) ^ 2 + (1-p) * (y - b) ^ 2 =
      p * (1-p) * (x-y) ^ 2 + (p*x + (1-p)*y - b) ^ 2 := by ring

theorem variance_step (m k U : ℕ) :
    prob m k * variance (m+1) (k+1) U + (1 - prob m k) * variance (m+1) k U +
      spread m k * (forecast (m+1) (k+1) U - forecast (m+1) k U) ^ 2 =
    variance m k (U+1) := by
  have gap : forecast (m+1) (k+1) U - forecast (m+1) k U =
      2 + 2 * (U : ℝ) / (m + 3) := by
    unfold forecast total prob
    push_cast
    field_simp
    ring
  unfold variance
  rw [gap, mul_left_comm (prob m k), mul_left_comm (1 - prob m k), ← mul_add, spread_step]
  push_cast
  field_simp
  ring

/-- Exact conditional squared loss of any scalar prediction of the total.
Subtracting the known past sum leaves the same variance for the U unseen signs. -/
theorem squared_loss (U m k : ℕ) (b : ℝ) :
    avg U m k (fun j => (total (m+U) j - b) ^ 2) =
      variance m k U + (forecast m k U - b) ^ 2 := by
  induction U generalizing m k with
  | zero => simp [avg, variance, forecast]
  | succ U ih =>
    rw [avg, show m + (U+1) = m+1+U by omega, ih, ih, mul_add, mul_add, add_add_add_comm,
      mixture, forecast_step, ← add_assoc, ← spread, variance_step]

theorem predictive_variance (U m k : ℕ) :
    avg U m k (fun j =>
      (total (m+U) j - total m k - U * (2 * prob m k - 1)) ^ 2) =
      4 * (U : ℝ) * (m + U + 2) / (m + 3) * (prob m k * (1 - prob m k)) := by
  simp_rw [sub_sub]
  rw [← forecast, squared_loss, sub_self, zero_pow (by decide : 2 ≠ 0), add_zero]
  rfl

def meanForecast (M m k : ℕ) := forecast m k (M-m) / (M : ℝ)

/-- Average over the initial m cells and then the remaining M-m cells. -/
def risk (M m : ℕ) (read : ℕ → ℝ) :=
  avg m 0 0 fun k => avg (M-m) m k fun j => (total M j / (M : ℝ) - read k) ^ 2

theorem conditional_loss {M m : ℕ} (hM : 0 < M) (hm : m ≤ M) (k : ℕ) (b : ℝ) :
    avg (M-m) m k (fun j => (total M j / (M : ℝ) - b) ^ 2) =
      variance m k (M-m) / (M : ℝ) ^ 2 + (meanForecast M m k - b) ^ 2 := by
  have h : 0 < (M : ℝ) := by exact_mod_cast hM
  have re (j : ℕ) : (total M j / (M : ℝ) - b) ^ 2 =
      (1 / (M : ℝ) ^ 2) * (total (m+(M-m)) j - b * M) ^ 2 := by
    rw [Nat.add_sub_of_le hm]
    field_simp
  simp_rw [re]
  rw [avg_mul, squared_loss, meanForecast]
  field_simp

theorem optimal {M m : ℕ} (hM : 0 < M) (hm : m ≤ M) (read : ℕ → ℝ) :
    risk M m (meanForecast M m) ≤ risk M m read := by
  refine avg_mono m 0 0 le_rfl fun k => ?_
  rw [conditional_loss hM hm, conditional_loss hM hm, sub_self]
  exact add_le_add le_rfl (by simpa using sq_nonneg (meanForecast M m k - read k))

/-- Bayes MSE for the actual finite-population mean. It is zero at a census. -/
theorem mean_mse {M m : ℕ} (hM : 0 < M) (hm : m ≤ M) :
    risk M m (meanForecast M m) =
      2 * ((M : ℝ) - m) * (M + 2) / (3 * M ^ 2 * (m + 2) : ℝ) := by
  have h : 0 < (M : ℝ) := by exact_mod_cast hM
  have e := expected_spread m 0 0
  rw [Nat.zero_add] at e
  simp only [risk, conditional_loss hM hm, sub_self, ne_eq, OfNat.ofNat_ne_zero,
    not_false_eq_true, zero_pow, add_zero, variance, mul_div_right_comm]
  rw [avg_mul, e, Nat.cast_sub hm]
  norm_num [spread, prob]
  field_simp

end
end UnknownSlope

#print axioms UnknownSlope.expected_total
#print axioms UnknownSlope.predictive_variance
#print axioms UnknownSlope.conditional_loss
#print axioms UnknownSlope.optimal
#print axioms UnknownSlope.mean_mse
