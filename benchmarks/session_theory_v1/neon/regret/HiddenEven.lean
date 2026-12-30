import SmallMemoryPay

/-! The hidden sign obstruction. An even report with a symmetric
    scalar parameter, followed by a Gaussian score regression. -/
namespace HiddenEven
open Finset
noncomputable section

theorem even_report (g : ℝ → ℝ) (odd : ∀ x, g (-x) = -g x) (a c : ℝ) :
    g ((-a) * g ((-a)*c)) = g (a * g (a*c)) := by
  rw [neg_mul a c, odd, neg_mul_neg]

variable {I : Type*} [Fintype I]

/-- Pair each prior atom with its reflection. No assumption that m
    is constant, and no assumption about its mean. -/
theorem cancel (w a m : I → ℝ) (e : I ≃ I)
    (hw : ∀ i, w (e i) = w i) (ha : ∀ i, a (e i) = -a i)
    (hm : ∀ i, m (e i) = m i) (b : ℝ) :
    ∑ i, w i * a i * (m i - b) = 0 := by
  have h := Equiv.sum_comp e (fun i => w i * a i * (m i - b))
  have h' : ∑ i, w (e i) * a (e i) * (m (e i) - b) =
      - ∑ i, w i * a i * (m i - b) := by
    rw [← sum_neg_distrib]
    apply sum_congr rfl
    intro i _
    rw [hw, ha, hm]
    ring
  linarith only [h,h']

def mean (w a : I → ℝ) : ℝ := ∑ i, w i * a i

def cov (w a m : I → ℝ) : ℝ :=
  ∑ i, w i * (a i - mean w a) * (m i - mean w m)

theorem silent (w a m : I → ℝ) (e : I ≃ I)
    (hw : ∀ i, w (e i) = w i) (ha : ∀ i, a (e i) = -a i)
    (hm : ∀ i, m (e i) = m i) :
    mean w a = 0 ∧ cov w a m = 0 := by
  have h : mean w a = 0 := by
    simpa [mean] using cancel w a (fun _ => 1) e hw ha (fun _ => rfl) 0
  refine ⟨h, ?_⟩
  unfold cov
  rw [h]
  simpa using cancel w a m e hw ha hm (mean w m)

/-- The observation may change both moments of the score arbitrarily.
    Both updates of A use the cross-covariance, so neither can move. -/
theorem forever (w a m : ℕ → I → ℝ) (e : I ≃ I)
    (hw : ∀ t i, w t (e i) = w t i) (ha : ∀ t i, a t (e i) = -a t i)
    (hm : ∀ t i, m t (e i) = m t i)
    (mA vA d c : ℕ → ℝ)
    (writeMean : ∀ t, mA (t+1) = mA t + cov (w t) (a t) (m t) * d t)
    (writeVar : ∀ t, vA (t+1) = vA t + cov (w t) (a t) (m t)^2 * c t)
    (n : ℕ) : mA n = mA 0 ∧ vA n = vA 0 := by
  induction n with
  | zero => exact ⟨rfl,rfl⟩
  | succ n ih =>
    have hz := (silent (w n) (a n) (m n) e (hw n) (ha n) (hm n)).2
    rw [writeMean, writeVar, hz]
    simpa using ih

/-- Even if the first squash was projected, the centered Gaussian
    product step gives zero cross covariance on its second use. -/
theorem second_use (a m v c gain : ℝ) (h : a = 0) (k : m = 0) :
    gain * (a*c + m*v) = 0 := by simp [h,k]

/-- For two equally weighted standardized points ±1, the posterior
    precision gain is expressed by the realized squared mean change. -/
theorem two_points (v d : ℝ) (pv : 0 < v) (h : d^2 < v) :
    1/(v-d^2) - 1/v = (d/v)^2 / (1-d^2/v) := by
  have hn : 0 < v - d^2 := by linarith
  have hd : 0 < 1 - d^2/v := sub_pos.mpr ((div_lt_one pv).mpr h)
  field_simp
  ring

end
end HiddenEven
#print axioms HiddenEven.even_report
#print axioms HiddenEven.forever
#print axioms HiddenEven.two_points
