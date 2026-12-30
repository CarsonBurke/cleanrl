import Mathlib.Tactic

/-!
# When noise-weighted pooling is wrong

The first part integrates the one-hidden-sign process of PoolingPrice.md.
The covariance witness uses centered long-run covariance. Subtracting a
difference of adjacent terms leaves a reverse martingale difference.

The second part proves a finite-record likelihood bound, a squared-risk
identity for including a correction, and the one-crossing count used for
the cumulative upper bound. Gaussian tail and asymptotic arguments are
given in the accompanying note.
-/

namespace PoolingPrice
open Finset Real
noncomputable section

def fair (f : ℝ → ℝ) := (f 1 + f (-1)) / 2

/-- p, x, y are the previous, present and next sign. u is the pay noise sign. -/
def miss (b σ γ v p x y u : ℝ) := b*p + σ*u + γ*v*y - v*x

theorem one_lag_moments (b σ γ v : ℝ) :
    fair (fun p => fair (fun x => fair (fun y => fair (fun u =>
      x * miss b σ γ v p x y u)))) = -v ∧
    fair (fun p => fair (fun x => fair (fun y => fair (fun u =>
      p * miss b σ γ v p x y u)))) = b ∧
    fair (fun p => fair (fun x => (fair (fun y => fair (fun u =>
      miss b σ γ v p x y u)))^2)) = v^2 + b^2 ∧
    (∀ p x, fair (fun y => fair (fun u =>
      (miss b σ γ v p x y u - (b*p-v*x))^2)) = σ^2 + γ^2*v^2) := by
  unfold fair miss
  refine ⟨?_, ?_, ?_, fun p x => ?_⟩ <;> ring

/-- All predictable moments in the inverse conditional variance metric. -/
theorem conditional_wrong {b σ γ v : ℝ}
    (hv : v ≠ 0) (hs : γ^2*b^2 < σ^2) :
    b^2/σ^2 < (b^2+v^2)/(σ^2+γ^2*v^2) := by
  have hs' : 0 < σ^2 := lt_of_le_of_lt (by positivity) hs
  rw [div_lt_div_iff₀ hs' (by positivity)]
  nlinarith [mul_pos (sub_pos.mpr hs) (sq_pos_of_ne_zero hv)]

/-- Instruments with different coefficients on the present sign. -/
def test (b v c p x : ℝ) := b*p - c*v*x

def reverseDiff (b σ γ v c p x y u : ℝ) :=
  -v*((1+c)*b+γ*c*v)*p*x + γ*b*v*p*y + σ*u*(b*p-c*v*x)

def lrv (b σ γ v c : ℝ) :=
  σ^2*(b^2+c^2*v^2) + v^2*(((1+c)*b+γ*c*v)^2+γ^2*b^2)

theorem moment_decomposition (b σ γ v c p x y u : ℝ)
    (hp : p^2=1) (hx : x^2=1) :
    test b v c p x * miss b σ γ v p x y u =
      b^2+c*v^2 + reverseDiff b σ γ v c p x y u +
      γ*c*v^2 * (p*x - x*y) := by
  unfold test miss reverseDiff
  linear_combination b^2 * hp + (c*v^2) * hx

theorem reverse_variance (b σ γ v c : ℝ) :
    (∀ x y, fair (fun p => fair (fun u => reverseDiff b σ γ v c p x y u)) = 0) ∧
    fair (fun p => fair (fun x => fair (fun y => fair (fun u =>
      (reverseDiff b σ γ v c p x y u)^2)))) = lrv b σ γ v c := by
  unfold fair reverseDiff lrv
  constructor
  · intro x y; ring
  · ring

/-- At v=0 the sign-only optimum is b²/σ². At every v ≠ 0 this
single test already exceeds it. The scale 3/5 is just a witness. -/
theorem long_run_wrong {b σ γ v : ℝ} (hb : b ≠ 0)
    (hv : v ≠ 0) (hg : γ^2 < 1) (hs : 5*b^2 ≤ σ^2) :
    b^2/σ^2 < (b^2 + 3/5*v^2)^2 / lrv b σ γ v (3/5) := by
  have bs := sq_pos_of_ne_zero hb
  have vs := sq_pos_of_ne_zero hv
  have sp : 0 < σ^2 := by linarith
  have lp : 0 < lrv b σ γ v (3/5) := by unfold lrv; positivity
  rw [div_lt_div_iff₀ sp lp, ← sub_pos]
  have h : 0 < (6*γ*v/5-4*b/5)^2+(1-γ^2)*(b^2+9*v^2/5) :=
    add_pos_of_nonneg_of_pos (sq_nonneg _) (mul_pos (sub_pos.mpr hg) (by positivity))
  have h' : 0 ≤ (σ^2-5*b^2)*(21*b^2/25+9*v^2/25) :=
    mul_nonneg (sub_nonneg.mpr hs) (by positivity)
  unfold lrv
  convert mul_pos vs (add_pos_of_nonneg_of_pos h' (mul_pos bs h)) using 1
  ring

section Finite

variable {ι : Type*}

/-- The exact finite-record core of the change of law in (6). p is
the null law and q the hidden-effect law, on all transcripts including
any predictable randomness. The bound requires no independence. -/
theorem truncated_risk [Fintype ι] (p q answer : ι → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (E : Finset ι) (u K : ℝ) (hK : 0 ≤ K)
    (hE : ∀ i ∈ E, q i ≤ K * p i) :
    |u| * √(∑ i ∈ E, q i) - √(K * ∑ i, p i * (answer i)^2) ≤
      √(∑ i, q i * (u-answer i)^2) := by
  let A i := √(q i) * (u - answer i)
  let B i := √(q i) * answer i
  have hA : (∑ i ∈ E, A i ^ 2) ≤ ∑ i, q i * (u-answer i)^2 := by
    simp only [A, mul_pow, sq_sqrt (hq _)]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ E)
      (fun i _ _ => mul_nonneg (hq i) (sq_nonneg _))
  have hB : (∑ i ∈ E, B i ^ 2) ≤ K * ∑ i, p i * answer i^2 := by
    simp only [B, mul_pow, sq_sqrt (hq _)]
    rw [mul_sum]
    have step : (∑ i ∈ E, q i * answer i^2) ≤ ∑ i ∈ E, K * (p i * answer i^2) := by
      refine sum_le_sum fun i hi => ?_
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (hE i hi) (sq_nonneg _)
    exact step.trans (sum_le_sum_of_subset_of_nonneg (subset_univ E)
      (fun i _ _ => mul_nonneg hK (mul_nonneg (hp i) (sq_nonneg _))))
  rw [sub_le_iff_le_add]
  refine le_trans ?_ (add_le_add (sqrt_le_sqrt hA) (sqrt_le_sqrt hB))
  have id : (∑ i ∈ E, (A i+B i)^2) = u^2 * ∑ i ∈ E, q i := by
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    dsimp [A, B]
    rw [← mul_add, sub_add_cancel, mul_pow, sq_sqrt (hq i), mul_comm]
  have hpE := sum_nonneg (s:=E) fun i _ => hq i
  have ha := sum_nonneg (s:=E) fun i _ => sq_nonneg (A i)
  have hb := sum_nonneg (s:=E) fun i _ => sq_nonneg (B i)
  apply le_of_sq_le_sq _ (by positivity)
  rw [mul_pow, sq_abs, sq_sqrt hpE, ← id, add_sq, sq_sqrt ha, sq_sqrt hb]
  simp only [add_sq, sum_add_distrib, mul_assoc (2:ℝ), ← mul_sum]
  linarith [Real.sum_mul_le_sqrt_mul_sqrt E A B]

/-- At a given age the excess of the restricted-or-full rule over
using the entire correction, after canceling the independent read. -/
theorem excess (disturbance dropNoise effect : ℝ) (drop : Prop) [Decidable drop] :
    (if drop then disturbance-effect else disturbance+dropNoise)^2 -
      (disturbance+dropNoise)^2 =
    if drop then effect^2-dropNoise^2-2*disturbance*(effect+dropNoise) else 0 := by
  split <;> ring

/-- On an omission even a very large true effect can be charged to
the measured threshold and the realized Gaussian error. -/
theorem omitted_bound {u z t : ℝ} (h : |z+u| ≤ t) :
    u^2 ≤ 2 * (t^2 + z^2) := by
  have := pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs] at this
  nlinarith [sq_nonneg (u+2*z)]

/-- Every acceptance set with a given maximum omitted magnitude
pays at least as much squared null error as the upper tail alone. -/
theorem null_threshold (s : Finset ι) (p z noise : ι → ℝ)
    (hp : ∀ i, 0 ≤ p i) (accept : ι → Prop) [DecidablePred accept]
    (t : ℝ) (hd : ∀ i ∈ s, ¬ accept i → |z i| ≤ t * noise i) :
    (∑ i ∈ s, if |z i| > t * noise i then p i * z i^2 else 0) ≤
      ∑ i ∈ s, if accept i then p i * z i^2 else 0 := by
  refine sum_le_sum fun i hi => ?_
  by_cases h : accept i
  · rw [ite_eq_left h]
    split
    · exact le_rfl
    · exact mul_nonneg (hp i) (sq_nonneg _)
  · rw [ite_eq_right h, ite_eq_right (not_lt.mpr (hd i hi h))]

end Finite

/-- Number of ages at which an effect can still fall below a fixed
observed bound, for the *same* signal strength q over the whole life. -/
theorem crossing_count {q A c z : ℝ} (hq : 0 ≤ q) (hc : 0 < c) (T : ℕ) :
    c^2 * q * (∑ n ∈ range T,
      if z + c * √(((n:ℝ)+1)*q) ≤ A then (1:ℝ) else 0) ≤ (A-z)^2 := by
  induction T with
  | zero => simp [sq_nonneg]
  | succ T ih =>
    rw [sum_range_succ]
    split
    next h =>
      have hcard : (∑ n ∈ range T,
          if z + c * √(((n:ℝ)+1)*q) ≤ A then (1:ℝ) else 0) ≤ T := by
        simpa using (sum_le_sum (s:=range T) (f:=fun n : ℕ =>
          if z + c * √(((n:ℝ)+1)*q) ≤ A then (1:ℝ) else 0)
          (g:=fun _ => (1:ℝ)) (fun _ _ => by split <;> norm_num))
      have hs : c * √(((T:ℝ)+1)*q) ≤ A-z := by linarith
      refine le_trans (mul_le_mul_of_nonneg_left
        (add_le_add_left hcard (1:ℝ)) (by positivity)) ?_
      have hsq := pow_le_pow_left₀ (by positivity) hs 2
      rw [mul_pow, sq_sqrt (by positivity)] at hsq
      linarith
    next => simpa using ih

/-- The lag square is recoverable from the cross-total and the endpoint.
Use d = sqrt (1-γ²). This identity is pathwise on signs. -/
theorem lag_square (x z : ℕ → ℝ) (γ d : ℝ) (hd : γ^2+d^2=1)
    (hz : z 0 = 0) (hx : ∀ i, x i ^ 2 = 1)
    (step : ∀ i, z (i+1) = γ * z i + d * x i) (n : ℕ) :
    d^2 * (∑ i ∈ range n, z i^2) + z n ^2 =
      n * d^2 + 2*γ*d * (∑ i ∈ range n, x i * z i) := by
  induction n with
  | zero => simp [hz]
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, step n, Nat.cast_succ]
    linear_combination ih + (z n)^2 * hd + d^2 * hx n

/-- Even when all signs agree, regression on the first two rows has
positive residual energy in the lag direction. -/
theorem lag_energy (x z : ℕ → ℝ) (a d : ℝ)
    (hz : z 0=0) (hz' : z 1 = d * x 0) (hx : ∀ i, x i ^ 2 = 1)
    (n : ℕ) (hn : 2 ≤ n) :
    max (a^2) (d^2/2) ≤ ∑ i ∈ range n, (z i - a*x i)^2 := by
  refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg (range_mono hn)
      (fun i _ _ => sq_nonneg (z i - a*x i)))
  rw [sum_range_succ, sum_range_one, hz, hz', zero_sub, neg_sq, mul_pow, hx 0, mul_one]
  apply max_le
  · exact le_add_of_nonneg_right (sq_nonneg _)
  · have h : 0 ≤ (d*x 0 - 2*a*x 1)^2 := sq_nonneg _
    have h₁ := congrArg (fun u : ℝ => d^2*u) (hx 0)
    have h₂ := congrArg (fun u : ℝ => a^2*u) (hx 1)
    nlinarith

end
end PoolingPrice

#print axioms PoolingPrice.one_lag_moments
#print axioms PoolingPrice.conditional_wrong
#print axioms PoolingPrice.moment_decomposition
#print axioms PoolingPrice.reverse_variance
#print axioms PoolingPrice.long_run_wrong
#print axioms PoolingPrice.truncated_risk
#print axioms PoolingPrice.excess
#print axioms PoolingPrice.omitted_bound
#print axioms PoolingPrice.null_threshold
#print axioms PoolingPrice.crossing_count
#print axioms PoolingPrice.lag_square
#print axioms PoolingPrice.lag_energy
