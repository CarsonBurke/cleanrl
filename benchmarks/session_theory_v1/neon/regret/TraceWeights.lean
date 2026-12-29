import Mathlib.Tactic

/-!
# Reading a fixed critic's error from later misses

A supplied first sign x reveals one branch. The error at its landing is
e 0 = x K. On the next n real rows the ordinary misses are

    δ j = e j - e (j+1) + ξ j.

For example let the held rule issue fair signs u at fresh nodes, with
pay equal to the fall in h + e plus u times an unknown fixed coefficient.
The value is h + e if it vanishes at the true end or agrees with the
continuation value at a cut.

For n ≥ 1, condition on the supplied signs and prior data. All e before
the endpoint have variance one, e n has variance κ, the ξ have variance q,
and all e and ξ together are centered and pairwise uncorrelated. Thus
squaring the pathwise identity and taking expectations gives the stated
risk of a fixed linear read. In the joint Gaussian case the best linear
read is the conditional mean. Multiplying by x then estimates K.

κ = 0 describes a real terminal anchor. κ = 1 describes a cut before
the end with one more independent, equally uncertain level. This file
proves the finite algebra, including exact excess risk for every competing
sequence. It does not assume the independent error law holds on a net.
-/

namespace TraceWeights
noncomputable section
open Finset

/-- w 0 multiplies the target and is fixed to one for estimation.
The first actual row has coefficient w 1. -/
theorem reading_error (w e ξ : ℕ → ℝ) (n : ℕ) :
    (∑ j ∈ range n, w (j+1) * (e j - e (j+1) + ξ j)) - w 0 * e 0 =
      (∑ j ∈ range n, ((w (j+1) - w j) * e j + w (j+1) * ξ j)) - w n * e n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    linarith

def risk (q κ : ℝ) (n : ℕ) (w : ℕ → ℝ) : ℝ :=
  (∑ j ∈ range n, ((w (j+1) - w j)^2 + q * w (j+1)^2)) + κ * w n ^ 2

/-- The boundary is part of the observation law. A missing future level
changes the last normal equation. -/
structure Solves (q κ : ℝ) (n : ℕ) (w : ℕ → ℝ) : Prop where
  first : w 0 = 1
  next : ∀ j < n, (2 + q) * w (j+1) = w j + w (j+2)
  last : w (n+1) = (1 - κ) * w n

variable {q κ : ℝ} {n : ℕ} {w : ℕ → ℝ}

theorem exact_risk (hw : Solves q κ n w) (v : ℕ → ℝ) (hv : v 0 = 1) :
    risk q κ n v = 1 - w 1 + risk q κ n (v - w) := by
  let b (j : ℕ) := (w (j+1) - w j) * (2*v j - w j)
  have ht : (∑ j ∈ range n, ((v (j+1) - v j)^2 + q * v (j+1)^2)) -
      (∑ j ∈ range n, (((v-w) (j+1) - (v-w) j)^2 + q * (v-w) (j+1)^2)) =
        b n - b 0 := by
    rw [← sum_sub_distrib, ← sum_range_sub b n]
    refine sum_congr rfl fun j hj => ?_
    simp only [b, Pi.sub_apply, Nat.add_assoc]
    linear_combination (2 * v (j+1) - w (j+1)) * hw.next j (mem_range.mp hj)
  unfold b at ht
  rw [hv, hw.first, hw.last] at ht
  unfold risk
  rw [Pi.sub_apply v w n]
  linarith only [ht]

theorem attained (hw : Solves q κ n w) : risk q κ n w = 1 - w 1 := by
  simpa [risk] using exact_risk hw w hw.first

theorem minimal (hw : Solves q κ n w) (hq : 0 ≤ q) (he : 0 ≤ κ)
    (v : ℕ → ℝ) (hv : v 0 = 1) : risk q κ n w ≤ risk q κ n v := by
  rw [attained hw, exact_risk hw v hv]
  refine le_add_of_nonneg_right (add_nonneg (sum_nonneg fun _ _ => ?_) ?_)
  · exact add_nonneg (sq_nonneg _) (mul_nonneg hq (sq_nonneg _))
  · exact mul_nonneg he (sq_nonneg _)

/-- A raw sum up to a cut before the true end has risk 1 + n q,
even though ignoring the rows has risk 1. This is before any shrinkage. -/
theorem unweighted (q κ : ℝ) (n : ℕ) :
    risk q κ n (fun _ => 1) = n * q + κ := by simp [risk]

/-- The geometric factor is fixed by the two variances. -/
theorem factor_exists (hq : 0 ≤ q) :
    ∃ t : ℝ, 0 < t ∧ t ≤ 1 ∧ (1 - t)^2 = q * t := by
  let f (t : ℝ) := q * t - (1 - t)^2
  have hc : Continuous f := by unfold f; fun_prop
  have h : (0 : ℝ) ∈ Set.Icc (f 0) (f 1) := by simp [Set.mem_Icc, f, hq]
  obtain ⟨t, ht, eq⟩ := intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1)
    hc.continuousOn h
  refine ⟨t, lt_of_le_of_ne ht.1 ?_, ht.2, ?_⟩
  · intro zero
    simp [f, ← zero] at eq
  · unfold f at eq
    linarith

theorem factor_unique {t u : ℝ} (ht : 0 < t) (ht1 : t ≤ 1)
    (hu : 0 < u) (hu1 : u ≤ 1)
    (et : (1 - t)^2 = q * t) (eu : (1 - u)^2 = q * u) : t = u := by
  have eq : (t - u) * (t*u - 1) = 0 := by linear_combination u * et - t * eu
  rcases mul_eq_zero.mp eq with h | h
  · exact sub_eq_zero.mp h
  · nlinarith [mul_le_mul_of_nonneg_left ht1 hu.le,
      mul_le_mul_of_nonneg_left hu1 ht.le]

private theorem roots (t q a c : ℝ) (eq : (1 - t)^2 = q * t)
    (k j : ℕ) (hj : j+2 ≤ k) :
    (2 + q) * ((t^(j+1) + a * t^(k-(j+1))) / c) =
      (t^j + a * t^(k-j)) / c + (t^(j+2) + a * t^(k-(j+2))) / c := by
  have sj : t^(k-j) = t^(k-(j+2)) * t^2 := by rw [← pow_add]; congr 1; omega
  have sj1 : t^(k-(j+1)) = t^(k-(j+2)) * t := by rw [← pow_succ]; congr 1; omega
  rw [← mul_div_assoc, ← add_div, sj, sj1, pow_succ t j, pow_add t j 2]
  congr 1
  linear_combination -(t^j + a * t^(k-(j+2))) * eq

/-- Reflection at a genuine end. -/
def terminal (t : ℝ) (n j : ℕ) : ℝ :=
  (t^j + t^(2*n+1-j)) / (1 + t^(2*n+1))

theorem terminal_solves {t : ℝ} (ht : 0 < t) (eq : (1 - t)^2 = q * t) (n : ℕ) :
    Solves q 0 n (terminal t n) := by
  constructor
  · simpa [terminal] using (div_self (by positivity : (1 + t^(2*n+1)) ≠ 0))
  · intro j hj
    simpa only [terminal, one_mul] using
      roots t q 1 (1 + t^(2*n+1)) eq (2*n+1) j (by omega)
  · simp only [terminal, sub_zero, one_mul, show 2*n+1-(n+1) = n by omega,
      show 2*n+1-n = n+1 by omega]
    rw [add_comm (t^(n+1))]

/-- With one further equally uncertain level, the reflected part has
the opposite sign. Use the ramp below for the zero-noise limit. -/
def cropped (t : ℝ) (n j : ℕ) : ℝ :=
  (t^j - t^(2*n+2-j)) / (1 - t^(2*n+2))

theorem cropped_solves {t : ℝ} (ht : 0 < t) (ht1 : t < 1)
    (eq : (1 - t)^2 = q * t) (n : ℕ) : Solves q 1 n (cropped t n) := by
  constructor
  · have hb : t^(2*n+2) < 1 := pow_lt_one₀ ht.le ht1 (by omega)
    simp only [cropped, pow_zero, Nat.sub_zero]
    exact div_self (sub_ne_zero.mpr (ne_of_gt hb))
  · intro j hj
    simpa only [cropped, neg_one_mul, ← sub_eq_add_neg] using
      roots t q (-1) (1 - t^(2*n+2)) eq (2*n+2) j (by omega)
  · simp [cropped, show 2*n+2-(n+1) = n+1 by omega]

def ramp (n j : ℕ) : ℝ := 1 - (j : ℝ) / (n + 1)

theorem ramp_solves (n : ℕ) : Solves 0 1 n (ramp n) := by
  constructor
  · simp [ramp]
  · intro j _
    simp only [ramp, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat]
    ring
  · have hd : (n : ℝ) + 1 ≠ 0 := by positivity
    simp [ramp, div_self hd]

theorem ramp_risk (n : ℕ) :
    risk 0 1 n (ramp n) = 1 / ((n : ℝ) + 1) := by
  rw [attained (ramp_solves n)]
  simp [ramp]

end
end TraceWeights

#print axioms TraceWeights.reading_error
#print axioms TraceWeights.exact_risk
#print axioms TraceWeights.attained
#print axioms TraceWeights.minimal
#print axioms TraceWeights.unweighted
#print axioms TraceWeights.factor_exists
#print axioms TraceWeights.factor_unique
#print axioms TraceWeights.terminal_solves
#print axioms TraceWeights.cropped_solves
#print axioms TraceWeights.ramp_solves
#print axioms TraceWeights.ramp_risk
