import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! A finite local defect can cost a fixed amount on every later
report, under the population of the original two components. -/
namespace MergePropagation
open Real Finset
noncomputable section

/-- Regress A on X and standardize X. The conditional variance of
A is v(1-r²), and its squared projected mean is v r² X². -/
theorem common_variance (v r h : ℝ) (hv : 0 < v) (hr : 0 < r) (hr' : r < 1)
    (hh : 0 < h) (hh' : h < 1) :
    let w := v*(1-r^2) + v*r^2*h
    w = v*(1-(-r)^2) + v*(-r)^2*h ∧ 0 < w ∧ w < v := by
  dsimp
  have pos : 0 < 1-r^2 := by nlinarith
  have gap : 0 < v*r^2*(1-h) := by have := sub_pos.mpr hh'; positivity
  exact ⟨by ring, by positivity, by linarith only [gap]⟩

/-- An anti-monotone likelihood gives a strict covariance sign.
Strictness needs just one positive-weight ordered pair. -/
theorem lower_square {I : Type*} [Fintype I] (w s p : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) (mass : ∑ i, w i = 1)
    (mean : ∑ i, w i * s i = 1)
    (order : ∀ i j, (s i-s j)*(p i-p j) ≤ 0)
    (strict : ∃ i j, w i*w j*((s i-s j)*(p i-p j)) < 0) :
    ∑ i, w i*s i*p i < ∑ i, w i*p i := by
  let f (i j : I) := w i*w j*((s i-s j)*(p i-p j))
  have nn (i j : I) : f i j ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (mul_nonneg (hw i) (hw j)) (order i j)
  obtain ⟨i,j,h⟩ := strict
  have neg : ∑ x, ∑ y, f x y < 0 :=
    sum_neg' (fun x _ => sum_nonpos fun y _ => nn x y)
      ⟨i, mem_univ _, sum_neg' (fun y _ => nn i y) ⟨j, mem_univ _, h⟩⟩
  have expand (x y : I) :
      f x y = (w x*s x*p x)*w y - (w x*s x)*(w y*p y) -
        (w x*p x)*(w y*s y) + w x*(w y*s y*p y) := by unfold f; ring
  simp only [expand, sum_add_distrib, sum_sub_distrib, ← mul_sum, mass, mean,
    mul_one, ← sum_mul] at neg
  linarith only [neg]

def bill (t p q : ℝ) : ℝ :=
  t * (log p - log q) + (1-t) * (log (1-p) - log (1-q))

private theorem strict_term {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hne : p ≠ q) :
    p-q < p * (log p - log q) := by
  have h := log_lt_sub_one_of_pos (div_pos hq hp) (mt (div_eq_one_iff_eq hp.ne').mp hne.symm)
  rw [log_div hq.ne' hp.ne'] at h
  have l := mul_lt_mul_of_pos_left h hp
  rw [mul_sub p (q/p), mul_div_cancel₀ _ hp.ne'] at l
  linarith only [l]

theorem fixed_gap (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (hp' : p < 1)
    (hq' : q < 1) (hne : p ≠ q) : 0 < bill p p q := by
  unfold bill
  have h := strict_term (sub_pos.mpr hp') (sub_pos.mpr hq')
    (show 1-p ≠ 1-q by intro e; apply hne; linarith)
  linarith only [h, strict_term hp hq hne]

/-- Expected log-score difference under any joint tape with the
specified one-row marginals. No independence is needed. -/
theorem repeated {I : Type*} [Fintype I] (w : I → ℝ) (Y : ℕ → I → ℝ)
    (t p q : ℝ) (mass : ∑ i, w i = 1) (marginal : ∀ k, ∑ i, w i*Y k i = t)
    (n : ℕ) :
    ∑ i, w i * (∑ k ∈ range n, bill (Y k i) p q) = n * bill t p q := by
  have each (k : ℕ) : ∑ i, w i * bill (Y k i) p q = bill t p q := by
    unfold bill
    simp only [mul_add, ← mul_assoc, mul_sub (w _) 1, mul_one,
      sum_add_distrib, ← sum_mul, sum_sub_distrib, marginal, mass]
  simp_rw [mul_sum]
  rw [sum_comm]
  simp [each]

/-- Positive price despite no local disagreements after the one
finite charge C. The multiplier K need not be chosen uniformly in C. -/
theorem no_sum (loss C K : ℝ) (h : 0 < loss) :
    ∃ n : ℕ, K * C < n * loss := by
  obtain ⟨n,hn⟩ := exists_nat_gt (K*C/loss)
  exact ⟨n, (div_lt_iff₀ h).mp hn⟩

/-- Local approximation plus propagation, in any units admitting
this storage inequality. D is carried disagreement on the same prefix.
No independence or frozen learner assumption is made here. -/
theorem course (price defect D : ℕ → ℝ) (C : ℝ) (n : ℕ)
    (start : D 0 = 0) (last : 0 ≤ D n)
    (step : ∀ t < n, price t + D (t+1) ≤ C * defect t + D t) :
    ∑ t ∈ range n, price t ≤ C * ∑ t ∈ range n, defect t := by
  have h := sum_le_sum (s := range n) fun t ht =>
    show price t + (D (t+1)-D t) ≤ C * defect t by
      linarith only [step t (mem_range.mp ht)]
  rw [sum_add_distrib, sum_range_sub D, ← mul_sum, start] at h
  linarith

/-- If a fraction f of the true variance change survives the first
update, its leading advantage over ignoring the change is 2f-f².
Damping either sign's cross covariance by d replaces f by d²f. -/
theorem damping (f d u : ℝ) (hf : 0 < f) (hf' : f < 1)
    (hd : 0 ≤ d) (hd' : d < 1) (hu : u ≠ 0) :
    u^2 - (u - f*u)^2 = (2*f-f^2)*u^2 ∧
    0 < (u - d^2*f*u)^2 - (u - f*u)^2 := by
  refine ⟨by ring, ?_⟩
  have h : 0 < 1 - d^2 := by nlinarith
  have pos : 0 < 2 - f*(1+d^2) := by
    nlinarith only [hf', mul_pos hf h]
  rw [show (u - d^2*f*u)^2 - (u - f*u)^2 =
      u^2 * f * (1-d^2) * (2-f*(1+d^2)) by ring]
  exact mul_pos (mul_pos (mul_pos (sq_pos_of_ne_zero hu) hf) h) pos

/-- Entropy tangent used to bound propagation through one report.
R is the fine forecast times the Gaussian from re-pooling the updated
children. S and B are the two single-Gaussian joint steps. -/
theorem tilted {I : Type*} [Fintype I] (r s b : I → ℝ)
    (hr : ∀ i, 0 < r i) (hs : ∀ i, 0 < s i) (hb : ∀ i, 0 < b i)
    (mass : ∑ i, r i = 1) :
    ∑ i, r i * log (r i/b i) ≤
      2 * ∑ i, r i * log (r i/s i) + log (∑ i, s i^2 / b i) := by
  let Z := ∑ i, s i^2 / b i
  have hZ : 0 < Z := by
    have hn : (univ : Finset I).Nonempty := by
      by_contra h
      rw [not_nonempty_iff_eq_empty.mp h, sum_empty] at mass
      norm_num at mass
    exact sum_pos (fun i _ => div_pos (pow_pos (hs i) _) (hb i)) hn
  have point (i : I) :
      r i * log (r i/b i) ≤ 2 * (r i * log (r i/s i)) + r i * log Z +
        ((s i^2 / b i)/Z - r i) := by
    have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos
      (div_pos (div_pos (div_pos (pow_pos (hs i) 2) (hb i)) hZ) (hr i))) (hr i).le
    rw [mul_sub, mul_div_cancel₀ _ (hr i).ne', mul_one,
      log_div (div_pos (div_pos (pow_pos (hs i) 2) (hb i)) hZ).ne' (hr i).ne',
      log_div (div_pos (pow_pos (hs i) 2) (hb i)).ne' hZ.ne',
      log_div (pow_pos (hs i) 2).ne' (hb i).ne', log_pow] at h
    rw [log_div (hr i).ne' (hb i).ne', log_div (hr i).ne' (hs i).ne']
    norm_num at h
    linarith only [h]
  have h := sum_le_sum (s := univ) (fun i _ => point i)
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← sum_mul, sum_sub_distrib,
    mass] at h
  have ident : ∑ i, s i^2 / b i / Z = 1 := by
    simp only [div_eq_mul_inv, ← sum_mul]
    simpa only [Z, div_eq_mul_inv] using mul_inv_cancel₀ hZ.ne'
  rw [ident] at h
  simpa only [one_mul, sub_self, add_zero] using h

end
end MergePropagation
#print axioms MergePropagation.common_variance
#print axioms MergePropagation.lower_square
#print axioms MergePropagation.fixed_gap
#print axioms MergePropagation.repeated
#print axioms MergePropagation.no_sum
#print axioms MergePropagation.course
#print axioms MergePropagation.damping
#print axioms MergePropagation.tilted
