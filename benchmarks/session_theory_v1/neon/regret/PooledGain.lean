import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# One gain across unequal directions

In units of the common noise variance, x is the latent variance and M
is a raw scalar gain. The loss is squared error on the latent fact.
Forecasting another noisy reading adds the same variance to both risks,
so the ratio below concerns the latent fact alone.
-/

namespace PooledGain
open Finset
noncomputable section

def gain (x : ℝ) := x / (1 + x)

def risk (x M : ℝ) := (1 - M) ^ 2 * x + M ^ 2

/-- Conditional expected product of the first reading and the next residual. -/
def product (x M : ℝ) := x - M * (1 + x)

theorem square (x M : ℝ) (hx : 0 ≤ x) :
    risk x M = gain x + (1 + x) * (M - gain x) ^ 2 := by
  unfold risk gain
  field_simp
  ring

theorem optimal (x M : ℝ) (hx : 0 ≤ x) : gain x ≤ risk x M := by
  rw [square x M hx]
  exact le_add_of_nonneg_right (by positivity)

theorem attained (x : ℝ) (hx : 0 ≤ x) : risk x (gain x) = gain x := by
  rw [square x _ hx]
  simp

/-- A context inside the interval lies above its endpoints' chord. -/
theorem chord {a b x : ℝ} (hx : 0 ≤ x) (h₁ : a ≤ x) (h₂ : x ≤ b) :
    x + a * b ≤ gain x * ((1 + a) * (1 + b)) := by
  unfold gain
  field_simp
  nlinarith [mul_nonneg (sub_nonneg.mpr h₁) (sub_nonneg.mpr h₂)]

/-- Enlarge the upper endpoint to a z². The two squares account for
the location of the mean and the absolute scale of the interval. -/
theorem chord_ratio {a z μ : ℝ} (ha : 0 < a) (hz : 0 < z) (hm : 0 < μ) :
    gain μ / ((μ + a * (a * z ^ 2)) / ((1 + a) * (1 + a * z ^ 2))) ≤
      (1 + z) ^ 2 / (4 * z) := by
  have h : 0 ≤ ((1 + z) * (μ - a * z)) ^ 2 +
      μ * ((z - 1) * (1 - a * z)) ^ 2 := by positivity
  unfold gain
  field_simp
  linarith only [h]

structure Law (I : Type*) [Fintype I] where
  p : I → ℝ
  nn : ∀ i, 0 ≤ p i
  mass : ∑ i, p i = 1

namespace Law
variable {I : Type*} [Fintype I] (D : Law I)

def avg (x : I → ℝ) := ∑ i, D.p i * x i

theorem avg_lower {x : I → ℝ} {a : ℝ} (h : ∀ i, a ≤ x i) : a ≤ D.avg x := by
  calc
    a = ∑ i, D.p i * a := by rw [← sum_mul, D.mass, one_mul]
    _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (D.nn i)

theorem affine (x : I → ℝ) (a b : ℝ) :
    D.avg (fun i => a * x i + b) = a * D.avg x + b := by
  unfold avg
  simp only [mul_add, sum_add_distrib, ← sum_mul, D.mass, one_mul]
  rw [mul_sum]
  exact congrArg (· + b) (sum_congr rfl fun i _ => mul_left_comm _ _ _)

theorem pooled (x : I → ℝ) (M : ℝ) :
    D.avg (fun i => risk (x i) M) = risk (D.avg x) M :=
  D.affine x ((1 - M) ^ 2) (M ^ 2)

/-- A zero pooled product identifies the unique common gain. -/
theorem product_zero_iff (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) (M : ℝ) :
    D.avg (fun i => product (x i) M) = 0 ↔ M = gain (D.avg x) := by
  have hm := D.avg_lower hx
  have he : (fun i => product (x i) M) = (fun i => (1 - M) * x i + -M) := by
    funext i
    unfold product
    ring
  rw [he, D.affine, gain, eq_div_iff (by positivity : 1 + D.avg x ≠ 0)]
  constructor <;> intro h <;> linarith

theorem pooled_min (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) :
    IsLeast (Set.range (fun M => D.avg (fun i => risk (x i) M))) (gain (D.avg x)) := by
  have hm := D.avg_lower hx
  constructor
  · exact ⟨gain (D.avg x), (D.pooled x _).trans (attained _ hm)⟩
  · rintro _ ⟨M, rfl⟩
    exact (optimal _ M hm).trans_eq (D.pooled x M).symm

theorem told_min (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) :
    IsLeast (Set.range (fun M : I → ℝ => D.avg (fun i => risk (x i) (M i))))
      (D.avg (fun i => gain (x i))) := by
  constructor
  · refine ⟨fun i => gain (x i), ?_⟩
    exact sum_congr rfl fun i _ => congrArg (D.p i * ·) (attained _ (hx i))
  · rintro _ ⟨M, rfl⟩
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (optimal _ _ (hx i)) (D.nn i)

theorem avg_chord {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (x : I → ℝ)
    (h₁ : ∀ i, a ≤ x i) (h₂ : ∀ i, x i ≤ b) :
    (D.avg x + a * b) / ((1 + a) * (1 + b)) ≤ D.avg (fun i => gain (x i)) := by
  apply (div_le_iff₀ (by positivity : 0 < (1 + a) * (1 + b))).mpr
  calc
    _ = ∑ i, D.p i * (x i + a * b) := by
      simp only [avg, mul_add, sum_add_distrib, ← sum_mul, D.mass, one_mul]
    _ ≤ ∑ i, D.p i * (gain (x i) * ((1 + a) * (1 + b))) :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
        (chord (ha.le.trans (h₁ i)) (h₁ i) (h₂ i)) (D.nn i)
    _ = _ := by rw [avg, sum_mul]; simp only [mul_assoc]

/-- Ratio of the optimal common latent risk to the optimal context-specific
risk. The endpoint bound is the square z² of a positive factor. -/
theorem ratio_sq {a b z : ℝ} (ha : 0 < a) (hz : 0 < z) (hc : b / a ≤ z ^ 2)
    (x : I → ℝ) (h₁ : ∀ i, a ≤ x i) (h₂ : ∀ i, x i ≤ b) :
    gain (D.avg x) / D.avg (fun i => gain (x i)) ≤ (1 + z) ^ 2 / (4 * z) := by
  have hm := ha.trans_le (D.avg_lower h₁)
  have hb : b ≤ a * z ^ 2 := by rw [mul_comm]; exact (div_le_iff₀ ha).mp hc
  have hd := D.avg_chord ha (by positivity : 0 < a * z ^ 2) x h₁
    (fun i => (h₂ i).trans hb)
  exact (div_le_div_of_nonneg_left (by unfold gain; positivity) (by positivity) hd).trans
    (chord_ratio ha hz hm)

theorem ratio {a b c : ℝ} (ha : 0 < a) (hc : 1 ≤ c) (hr : b / a ≤ c)
    (x : I → ℝ) (h₁ : ∀ i, a ≤ x i) (h₂ : ∀ i, x i ≤ b) :
    gain (D.avg x) / D.avg (fun i => gain (x i)) ≤
      (1 + Real.sqrt c) ^ 2 / (4 * Real.sqrt c) := by
  have hc' : 0 < c := zero_lt_one.trans_le hc
  exact D.ratio_sq ha (Real.sqrt_pos.mpr hc') (by rwa [Real.sq_sqrt hc'.le]) x h₁ h₂

end Law

/-- The larger variance has probability 1/(1+z). -/
def twoPoint (z : ℝ) (hz : 1 ≤ z) : Law Bool where
  p i := if i then 1 / (1 + z) else z / (1 + z)
  nn i := by
    have : 0 < z := zero_lt_one.trans_le hz
    split <;> positivity
  mass := by
    have : 0 < z := zero_lt_one.trans_le hz
    rw [Fintype.sum_bool]
    change 1 / (1 + z) + z / (1 + z) = 1
    field_simp

def levels (z : ℝ) (i : Bool) : ℝ := if i then z else 1 / z

/-- For each factor z² with z ≥ 1 this two-context law attains the bound. -/
theorem sharp (z : ℝ) (hz : 1 ≤ z) :
    let D := twoPoint z hz
    (∀ i, 1 / z ≤ levels z i ∧ levels z i ≤ z) ∧ z / (1 / z) = z ^ 2 ∧
    D.avg (levels z) = 1 ∧
    gain (D.avg (levels z)) / D.avg (fun i => gain (levels z i)) =
      (1 + z) ^ 2 / (4 * z) := by
  have hz' : 0 < z := zero_lt_one.trans_le hz
  have hb : 1 / z ≤ z := (div_le_iff₀ hz').mpr (by nlinarith)
  have hm : (twoPoint z hz).avg (levels z) = 1 := by
    rw [Law.avg, Fintype.sum_bool]
    change 1 / (1 + z) * z + z / (1 + z) * (1 / z) = 1
    field_simp
    exact add_comm _ _
  have ht : (twoPoint z hz).avg (fun i => gain (levels z i)) = 2 * z / (1 + z) ^ 2 := by
    rw [Law.avg, Fintype.sum_bool]
    change 1 / (1 + z) * (z / (1 + z)) + z / (1 + z) * ((1 / z) / (1 + 1 / z)) = _
    field_simp
    ring
  refine ⟨?_, ?_, hm, ?_⟩
  · intro i
    cases i
    · exact ⟨le_rfl, hb⟩
    · exact ⟨hb, le_rfl⟩
  · field_simp
  · rw [hm, ht, gain]
    field_simp
    ring

/-- Equal mixing hides opposite conditional products. The final term
is the excess for half squared loss, averaged over the two contexts. -/
theorem pooling_example :
    gain ((1 + 9) / 2) = 5 / 6 ∧ gain 1 = 1 / 2 ∧ gain 9 = 9 / 10 ∧
    product 1 (5 / 6) = -2 / 3 ∧ product 9 (5 / 6) = 2 / 3 ∧
    (product 1 (5 / 6) + product 9 (5 / 6)) / 2 = 0 ∧
    ((risk 1 (5 / 6) + risk 9 (5 / 6)) / 2 - (gain 1 + gain 9) / 2) / 2 = 1 / 15 := by
  norm_num [gain, product, risk]

#print axioms square
#print axioms Law.product_zero_iff
#print axioms Law.pooled_min
#print axioms Law.told_min
#print axioms Law.ratio
#print axioms sharp
#print axioms pooling_example

end
end PooledGain
