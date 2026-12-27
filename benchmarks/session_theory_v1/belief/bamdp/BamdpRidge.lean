import BamdpWorthOfLearning
/-! A ridge that gets steeper: does the whole-life return turn back by itself?

Pay `a x - k y²/2`; learning moves `y` to `y - η (k y + s n)`, `n` fresh with mean 0 and square 1, so the mean square of `y`
goes to `(1-ηk)² m + η² s²`. `x` sets how steep the sides are (`k`).

* `settles`: the mean square that stays put is `η s² / (k (2 - η k))`.
* `cost`: the pay lost a turn is then `η s² / (2 (2 - η k))`, which has no bound as `η k → 2`.
* `whole_slope`: its slope in `k` is `η² s² / (2 (2 - η k)²)`: later learning counted.
* `lived_slope`: the plain slope averaged over the weights lived is that times `(2 - η k) / (η k)`; equal exactly at `η k = 1`.
Only for this shape of return, with `x` slow against `y`; nothing here says a body has it. -/
namespace BamdpRidge

/-- the mean square of `y` that settles -/
noncomputable def sq (η s k : ℝ) : ℝ := η * s ^ 2 / (k * (2 - η * k))
/-- pay lost a turn once settled -/
noncomputable def lost (η s k : ℝ) : ℝ := k * sq η s k / 2

theorem settles {η s k m : ℝ} (hη : 0 < η) (hk : 0 < k) (h : η * k < 2) :
    m = (1 - η * k) ^ 2 * m + η ^ 2 * s ^ 2 ↔ m = sq η s k := by
  have h2 : (2 - η * k) ≠ 0 := by linarith
  have hk' := hk.ne'
  have hη' := hη.ne'
  unfold sq
  rw [eq_div_iff (mul_ne_zero hk' h2)]
  constructor
  · intro e
    apply mul_left_cancel₀ hη'
    linear_combination e
  · intro e
    linear_combination η * e

theorem cost {η s k : ℝ} (hk : 0 < k) (h : η * k < 2) :
    lost η s k = η * s ^ 2 / (2 * (2 - η * k)) := by
  have h2 : (2 - η * k) ≠ 0 := by linarith
  have hk' := hk.ne'
  unfold lost sq
  field_simp

theorem whole_slope {η s k : ℝ} (h : η * k < 2) :
    HasDerivAt (fun k => η * s ^ 2 / (2 * (2 - η * k))) (η ^ 2 * s ^ 2 / (2 * (2 - η * k) ^ 2)) k := by
  have h2 : (2 - η * k) ≠ 0 := by linarith
  have d : HasDerivAt (fun k => 2 * (2 - η * k)) (2 * (-(η * 1))) k :=
    (((hasDerivAt_id k).const_mul η).const_sub 2).const_mul 2
  have e := (hasDerivAt_const k (η * s ^ 2)).div d (mul_ne_zero two_ne_zero h2)
  convert e using 1
  field_simp
  ring

/-- averaged over the weights lived, the plain slope in `k` is `sq / 2` -/
theorem lived_slope {η s k : ℝ} (hη : 0 < η) (hk : 0 < k) (h : η * k < 2) :
    sq η s k / 2 = (2 - η * k) / (η * k) * (η ^ 2 * s ^ 2 / (2 * (2 - η * k) ^ 2)) := by
  have h2 : (2 - η * k) ≠ 0 := by linarith
  have hk' := hk.ne'
  have hη' := hη.ne'
  unfold sq
  field_simp

end BamdpRidge
#print axioms BamdpRidge.settles
#print axioms BamdpRidge.cost
#print axioms BamdpRidge.whole_slope
#print axioms BamdpRidge.lived_slope
