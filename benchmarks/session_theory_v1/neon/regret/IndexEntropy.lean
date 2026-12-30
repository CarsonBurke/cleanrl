import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Information and squared loss for the hidden index

Item 311. In mean coordinates, `d x` is the divergence of a sign with
mean x from a fair sign. The two sharp bounds at channel strength ρ
come from the chord and the tangent of d as a function of squared bias.

At one use, W is the posterior mass of the held indices and z is the
posterior weighted sum of the held signs. The finite calculation needs
only the law of z and its bound in absolute value.
-/

namespace IndexEntropy
noncomputable section
open Set Finset Real

def d (x : ℝ) : ℝ := ((1 + x) * log (1 + x) + (1 - x) * log (1 - x)) / 2

/-- Inverse hyperbolic tangent for inputs of absolute value below one. -/
def slope (x : ℝ) : ℝ := (log (1 + x) - log (1 - x)) / 2

@[simp] theorem d_zero : d 0 = 0 := by simp [d]
@[simp] theorem slope_zero : slope 0 = 0 := by simp [slope]

@[simp] theorem d_neg (x : ℝ) : d (-x) = d x := by
  unfold d
  rw [sub_neg_eq_add, ← sub_eq_add_neg, add_comm ((1 - x) * _)]

@[simp] theorem d_abs (x : ℝ) : d |x| = d x := by
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h]
  rw [abs_of_nonpos h, d_neg]

private theorem d_deriv {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    HasDerivAt d (slope x) x := by
  have hp : 1 + x ≠ 0 := by linarith [hx.1]
  have hm : 1 - x ≠ 0 := by linarith [hx.2]
  have p := (hasDerivAt_id' x).const_add (1 : ℝ)
  have m := (hasDerivAt_id' x).const_sub (1 : ℝ)
  unfold d slope
  convert ((p.mul (p.log hp)).add (m.mul (m.log hm))).div_const 2 using 1
  field_simp
  ring

private theorem slope_deriv {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    HasDerivAt slope (1 / (1 - x ^ 2)) x := by
  have hp : 1 + x ≠ 0 := by linarith [hx.1]
  have hm : 1 - x ≠ 0 := by linarith [hx.2]
  have p := (hasDerivAt_id' x).const_add (1 : ℝ)
  have m := (hasDerivAt_id' x).const_sub (1 : ℝ)
  unfold slope
  convert ((p.log hp).sub (m.log hm)).div_const 2 using 1
  rw [show 1 - x ^ 2 = (1 + x) * (1 - x) by ring]
  field_simp
  ring

private theorem endpoints {f : ℝ → ℝ} {a b : ℝ} (hab : a ≤ b)
    (h : ∀ x ∈ Icc a b, ∃ y, HasDerivAt f y x ∧ 0 ≤ y) :
    f a ≤ f b := by
  have m : MonotoneOn f (Icc a b) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc a b)
    · exact fun x hx => (h x hx).choose_spec.1.continuousAt.continuousWithinAt
    · exact fun x hx =>
        (h x (interior_subset hx)).choose_spec.1.differentiableAt.differentiableWithinAt
    · intro x hx
      obtain ⟨y, hy, hy'⟩ := h x (interior_subset hx)
      rwa [hy.deriv]
  exact m (left_mem_Icc.mpr hab) (right_mem_Icc.mpr hab) hab

private theorem denom_pos {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) : 0 < 1 - x ^ 2 := by
  nlinarith [hx.1, hx.2]

theorem le_slope {x : ℝ} (h₀ : 0 ≤ x) (h₁ : x < 1) : x ≤ slope x := by
  have m : slope 0 - 0 ≤ slope x - x := by
    apply endpoints (f := fun t => slope t - t) h₀
    intro t ht
    have ht' : t ∈ Ico (0 : ℝ) 1 := ⟨ht.1, ht.2.trans_lt h₁⟩
    refine ⟨_, (slope_deriv ht').sub (hasDerivAt_id' t), sub_nonneg.mpr ?_⟩
    rw [le_div_iff₀ (denom_pos ht')]
    linarith [sq_nonneg t]
  simpa [sub_nonneg] using m

theorem sq_half_le_d {x : ℝ} (hx : |x| < 1) : x ^ 2 / 2 ≤ d x := by
  have m : d 0 - 0 ^ 2 / 2 ≤ d |x| - |x| ^ 2 / 2 := by
    apply endpoints (f := fun t => d t - t ^ 2 / 2) (abs_nonneg _)
    intro t ht
    have ht' := ht.2.trans_lt hx
    refine ⟨_, (d_deriv ⟨ht.1, ht'⟩).sub (((hasDerivAt_id' t).pow 2).div_const 2), ?_⟩
    simpa [sub_nonneg] using le_slope ht.1 ht'
  simpa [sub_nonneg] using m

private theorem mul_mem {x z : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) (hz : z ∈ Icc (0 : ℝ) 1) :
    x * z ∈ Ico (0 : ℝ) 1 :=
  ⟨mul_nonneg hx.1 hz.1, (mul_le_of_le_one_right hx.1 hz.2).trans_lt hx.2⟩

/-- The derivative at a fraction of the bias is bounded by that fraction
of the derivative. Compare the second derivatives as the bias increases. -/
private theorem slope_mul {x z : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) (hz : z ∈ Icc (0 : ℝ) 1) :
    slope (x * z) ≤ z * slope x := by
  have m : z * slope 0 - slope (0 * z) ≤ z * slope x - slope (x * z) := by
    apply endpoints (f := fun t => z * slope t - slope (t * z)) hx.1
    intro t ht
    have ht' : t ∈ Ico (0 : ℝ) 1 := ⟨ht.1, ht.2.trans_lt hx.2⟩
    have htz := mul_mem ht' hz
    have hcomp := (slope_deriv htz).comp t ((hasDerivAt_id' t).mul_const z)
    refine ⟨_, ((slope_deriv ht').const_mul z).sub hcomp, sub_nonneg.mpr ?_⟩
    rw [one_mul, mul_comm _ z]
    apply mul_le_mul_of_nonneg_left _ hz.1
    exact one_div_le_one_div_of_le (denom_pos ht')
      (sub_le_sub_left (pow_le_pow_left₀ htz.1 (mul_le_of_le_one_right ht.1 hz.2) 2) _)
  simpa [sub_nonneg] using m

/-- Chord bound in squared bias, with equality at z = 0 and |z| = 1. -/
theorem d_mul_le {ρ z : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) (hz : |z| ≤ 1) :
    d (ρ * z) ≤ z ^ 2 * d ρ := by
  rw [← d_abs (ρ * z), abs_mul, abs_of_pos hρ, ← sq_abs z]
  have hz' : |z| ∈ Icc (0 : ℝ) 1 := ⟨abs_nonneg _, hz⟩
  have m : |z| ^ 2 * d 0 - d (0 * |z|) ≤ |z| ^ 2 * d ρ - d (ρ * |z|) := by
    apply endpoints (f := fun t => |z| ^ 2 * d t - d (t * |z|)) hρ.le
    intro t ht
    have ht' : t ∈ Ico (0 : ℝ) 1 := ⟨ht.1, ht.2.trans_lt hr⟩
    have hcomp := (d_deriv (mul_mem ht' hz')).comp t ((hasDerivAt_id' t).mul_const |z|)
    refine ⟨_, ((d_deriv ht').const_mul (|z| ^ 2)).sub hcomp, ?_⟩
    linarith only [mul_le_mul_of_nonneg_right (slope_mul ht' hz') hz'.1]
  simpa [sub_nonneg] using m

/-- Tangent bound in squared bias at ρ². -/
theorem d_sub_mul_le {ρ z : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) (hz : |z| ≤ 1) :
    d ρ - d (ρ * z) ≤ ρ * slope ρ * (1 - z ^ 2) / 2 := by
  rw [← d_abs (ρ * z), abs_mul, abs_of_pos hρ, ← sq_abs z]
  have hr' : ρ ∈ Ico (0 : ℝ) 1 := ⟨hρ.le, hr⟩
  have m : ρ * slope ρ * |z| ^ 2 / 2 - d (ρ * |z|) ≤
      ρ * slope ρ * 1 ^ 2 / 2 - d (ρ * 1) := by
    apply endpoints (f := fun t => ρ * slope ρ * t ^ 2 / 2 - d (ρ * t)) hz
    intro t ht
    have ht' : t ∈ Icc (0 : ℝ) 1 := ⟨(abs_nonneg _).trans ht.1, ht.2⟩
    have hcomp := (d_deriv (mul_mem hr' ht')).comp t ((hasDerivAt_id' t).const_mul ρ)
    have hsq := (((hasDerivAt_id' t).pow 2).const_mul (ρ * slope ρ)).div_const 2
    refine ⟨_, hsq.sub hcomp, ?_⟩
    simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one]
    linarith only [mul_le_mul_of_nonneg_left (slope_mul hr' ht') hρ.le]
  rw [mul_one ρ] at m
  linarith

theorem d_pos {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) : 0 < d ρ :=
  lt_of_lt_of_le (by positivity) (sq_half_le_d (by rwa [abs_of_pos hρ]))

section OneUse
variable {ι : Type*} [Fintype ι]

def second (p z : ι → ℝ) : ℝ := ∑ i, p i * z i ^ 2

/-- Information in the label after holding posterior mass W of the signs. -/
def information (ρ W : ℝ) (p z : ι → ℝ) : ℝ :=
  W * d ρ - ∑ i, p i * d (ρ * z i)

/-- Excess half squared error of the posterior forecast over the told index. -/
def gap (ρ : ℝ) (p z : ι → ℝ) : ℝ := ρ ^ 2 * (1 - second p z) / 2

/-- The chord and tangent bounds averaged over any finite law.
The inequalities hold algebraically for every W. The application has
0 ≤ W ≤ 1 and |z| ≤ W, so the first lower bound is nonnegative. -/
theorem information_sandwich {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1)
    (W : ℝ) (p z : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1)
    (hz : ∀ i, |z i| ≤ 1) :
    d ρ * (W - second p z) ≤ information ρ W p z ∧
    information ρ W p z + (1 - W) * d ρ ≤ ρ * slope ρ * (1 - second p z) / 2 := by
  unfold information second
  constructor
  · have h := sum_le_sum (s := univ) fun i _ =>
      mul_le_mul_of_nonneg_left (d_mul_le hρ hr (hz i)) (hp i)
    simp only [← mul_assoc, ← sum_mul] at h
    linarith only [h]
  · have h : (∑ i, p i * d ρ) - (∑ i, p i * d (ρ * z i)) ≤
        (∑ i, p i) * (ρ * slope ρ / 2) - (∑ i, p i * z i ^ 2) * (ρ * slope ρ / 2) := by
      rw [sum_mul, sum_mul, ← sum_sub_distrib, ← sum_sub_distrib]
      refine sum_le_sum fun i _ => ?_
      linarith only [mul_le_mul_of_nonneg_left (d_sub_mul_le hρ hr (hz i)) (hp i)]
    rw [← sum_mul, hp1] at h
    linarith only [h]

/-- One-step loss bounds in terms of information and omitted probability.
With all indices held, W = 1 and the additive terms vanish. -/
theorem gap_sandwich {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1)
    (W : ℝ) (p z : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1)
    (hz : ∀ i, |z i| ≤ 1) :
    ρ / slope ρ * (information ρ W p z + (1 - W) * d ρ) ≤ gap ρ p z ∧
    gap ρ p z ≤ ρ ^ 2 / (2 * d ρ) * information ρ W p z + ρ ^ 2 * (1 - W) / 2 := by
  obtain ⟨hl, hu⟩ := information_sandwich hρ hr W p z hp hp1 hz
  have hs := hρ.trans_le (le_slope hρ.le hr)
  have hd := d_pos hρ hr
  unfold gap
  constructor
  · rw [div_mul_eq_mul_div, div_le_iff₀ hs]
    linarith only [mul_le_mul_of_nonneg_left hu hρ.le]
  · rw [← sub_le_iff_le_add, div_mul_eq_mul_div, le_div_iff₀ (by positivity : 0 < 2 * d ρ)]
    linarith only [mul_le_mul_of_nonneg_left hl (sq_nonneg ρ)]

end OneUse
end
end IndexEntropy

#print axioms IndexEntropy.d_neg
#print axioms IndexEntropy.sq_half_le_d
#print axioms IndexEntropy.d_mul_le
#print axioms IndexEntropy.d_sub_mul_le
#print axioms IndexEntropy.information_sandwich
#print axioms IndexEntropy.gap_sandwich
