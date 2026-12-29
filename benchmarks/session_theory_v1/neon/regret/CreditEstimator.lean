import ComponentCredit

/-!
# Reading simultaneous signs from a supplied tape

With the channel of ComponentCredit and any supplied history-dependent
commands, one signed and centered share of the actual pay has the same
conditional mean at every row. This gives an estimator with root k error.
At perfect credit its upper bound matches the lower bound up to a constant.
We specify no method of generating or modifying the supplied commands.

The reading uses the stated reliability α and the actual commands. If the tag is unrelated to
the cause of pay, the conditional mean vanishes and the upper bound gives
no control. The size of a paycheck alone cannot certify credit.
-/

open Finset
namespace TapeLimits
noncomputable section

namespace Law
variable {X Y : Type} [Fintype X] [Fintype Y]

theorem avg_const (P : Law X) (c : ℝ) : P.avg (fun _ => c) = c := by
  rw [avg, ← sum_mul, P.total, one_mul]

theorem avg_append (P : Law X) (J : X → Law Y) (f : X × Y → ℝ) :
    (P.append J).avg f = P.avg fun x => (J x).avg (fun y => f (x,y)) := by
  rw [avg, Fintype.sum_prod_type]
  simp only [append, avg, mul_assoc, mul_sum]

theorem avg_add_const (P : Law X) (f : X → ℝ) (b : ℝ) :
    P.avg (fun x => f x + b) = P.avg f + b := by
  simp only [avg, mul_add, sum_add_distrib, ← sum_mul, P.total, one_mul]

/-- Conditional cross term vanishes, leaving the innovation variance. -/
theorem centered_square (P : Law X) (f : X → ℝ) (μ v b : ℝ)
    (hm : P.avg f = μ) (hv : P.avg (fun i => f i ^ 2) = v) :
    P.avg (fun i => (b + f i - μ)^2) = b^2 + (v - μ^2) := by
  have h0 := P.total
  unfold avg at *
  calc
    _ = ∑ i, (P.p i * f i^2 + P.p i * f i * (2*(b-μ)) + P.p i * ((b-μ)^2)) :=
      sum_congr rfl fun i _ => by ring
    _ = _ := by
      rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, h0, hm, hv]
      ring

theorem abs_expectation (P : Law X) (f : X → ℝ) :
    P.avg (fun i => |f i|) ≤ Real.sqrt (P.avg (fun i => f i ^ 2)) := by
  apply Real.le_sqrt_of_sq_le
  unfold avg
  calc
    _ ≤ (∑ i, P.p i) * ∑ i, P.p i * f i ^ 2 := by
      apply sum_sq_le_sum_mul_sum_of_sq_le_mul
      · exact fun i _ => P.nonneg i
      · exact fun i _ => mul_nonneg (P.nonneg i) (sq_nonneg _)
      · exact fun i _ => le_of_eq (by rw [mul_pow, sq_abs]; ring)
    _ = _ := by rw [P.total, one_mul]

end Law

namespace Experiment
variable {H Y : Type} [Fintype Y]

/-- A sum of readings at the actual pasts of a single life. -/
def accumulate (g : (i : ℕ) → Tape Y i → Y → ℝ) : (k : ℕ) → Tape Y k → ℝ
  | 0, _ => 0
  | k+1, x => accumulate g k x.1 + g k x.1 x.2

theorem tape_mean (K : Experiment H Y) (h : H)
    (g : (i : ℕ) → Tape Y i → Y → ℝ) (k : ℕ) (μ : ℝ)
    (hm : ∀ i x, (K i x h).avg (g i x) = μ) :
    (K.run h k).avg (accumulate g k) = k * μ := by
  induction k with
  | zero => simp [accumulate, Law.avg]
  | succ k ih =>
    change ((K.run h k).append (fun x => K k x h)).avg
      (fun x : Tape Y k × Y => accumulate g (k+1) x) = _
    rw [Law.avg_append]
    have he (x : Tape Y k) :
        (K k x h).avg (fun y => accumulate g (k+1) (x,y)) = accumulate g k x + μ := by
      simp only [accumulate, add_comm (accumulate g k x), Law.avg_add_const, hm]
    rw [funext he, Law.avg_add_const, ih, Nat.cast_succ]
    ring

/-- The yield can depend on earlier outcomes through the whole tape. Only
    its first two conditional moments have to be shared. -/
theorem tape_variance (K : Experiment H Y) (h : H)
    (g : (i : ℕ) → Tape Y i → Y → ℝ) (k : ℕ) (μ v : ℝ)
    (hm : ∀ i x, (K i x h).avg (g i x) = μ)
    (hv : ∀ i x, (K i x h).avg (fun y => g i x y ^ 2) = v) :
    (K.run h k).avg (fun x => (accumulate g k x - k * μ)^2) = k * (v - μ^2) := by
  induction k with
  | zero => simp [accumulate, Law.avg]
  | succ k ih =>
    change ((K.run h k).append (fun x => K k x h)).avg
      (fun x : Tape Y k × Y => (accumulate g (k+1) x - ((k+1:ℕ):ℝ) * μ)^2) = _
    rw [Law.avg_append]
    have he (x : Tape Y k) :
        (K k x h).avg (fun y => (accumulate g (k+1) (x,y) - ((k+1:ℕ):ℝ) * μ)^2) =
        (accumulate g k x - k * μ)^2 + (v - μ^2) := by
      rw [← Law.centered_square _ _ _ _ _ (hm k x) (hv k x)]
      congr 1
      ext y
      simp only [accumulate, Nat.cast_succ]
      ring
    rw [funext he, Law.avg_add_const, ih, Nat.cast_succ]
    ring

end Experiment

namespace Component.Channel
variable {I : Type} [Fintype I] [Nonempty I] [DecidableEq I] (C : Channel)

/-- The tag contribution with the unrelated part removed. -/
def coeff (j i : I) := (if i = j then (1:ℝ) else 0) - (1-C.α)/d I

def reading (a : I → Bool) (j : I) (v : I × Bool) :=
  sign (a j) * C.coeff j v.1 * sign v.2

def scatter (I : Type) [Fintype I] := (d I - 1 + C.α^2) / (d I)^2

theorem reading_mean (a h : I → Bool) (j : I) :
    (C.joint a h).avg (C.reading a j) = C.α * C.u / d I * sign (h j) := by
  have hi (i : I) :
      (C.givenTag a h i).avg (fun y => C.reading a j (i,y)) =
      sign (a j) * C.coeff j i * C.cond a h i := by
    rw [show C.cond a h i = (C.givenTag a h i).avg sign from
      (coin_mean _ (C.cond_bound a h i)).symm]
    simp only [Law.avg, reading, mul_sum]
    exact sum_congr rfl fun y _ => by ring
  rw [joint, Law.avg_append]
  simp only [hi]
  calc
    _ = (∑ i, if i = j then sign (a j) * (uniform I).p j * C.cond a h j else 0) -
        (uniform I).avg (C.cond a h) * (sign (a j) * ((1-C.α)/d I)) := by
      rw [Law.avg, Law.avg, sum_mul, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold coeff
      by_cases he : i=j
      · subst i; simp only [ite_true]; ring
      · simp [he]; ring
    _ = _ := by
      simp only [C.mean_cond, sum_ite_eq', mem_univ, ite_true]
      simp only [cond, uniform, agree]
      linear_combination C.α * C.u / d I * sign (h j) * sign_sq (a j)

theorem reading_square (a h : I → Bool) (j : I) :
    (C.joint a h).avg (fun v => C.reading a j v ^ 2) = C.scatter I := by
  have hi (i : I) (y : Bool) : C.reading a j (i,y) ^ 2 = C.coeff j i ^ 2 := by
    rw [reading, mul_pow, mul_pow, sign_sq, sign_sq, one_mul, mul_one]
  have he (i : I) :
      C.coeff j i ^ 2 = (if i = j then 1 - 2*((1-C.α)/d I) else 0) +
        ((1-C.α)/d I)^2 := by unfold coeff; split <;> ring
  rw [joint, Law.avg_append]
  simp only [hi, Law.avg_const]
  simp only [Law.avg, uniform, ← mul_sum, he, sum_add_distrib, sum_ite_eq',
    mem_univ, ite_true, sum_const, card_univ, nsmul_eq_mul, scatter]
  have h0 := (d_pos I).ne'
  change (d I)⁻¹ * (_ + d I * _) = _
  field_simp
  ring

/-- Decode a supplied tape by the sign of each accumulated reading. -/
def totalReading (a : Commands I (I × Bool)) (j : I) (k : ℕ) :=
  Experiment.accumulate (fun i x => C.reading (a i x) j) k

def decode (v : ℝ) : ℝ := if v < 0 then -1 else 1

theorem decode_range (v : ℝ) : |decode v| ≤ 1 := by unfold decode; split <;> norm_num

theorem decode_error (b : Bool) (u v : ℝ) :
    u * (1 - sign b * decode v) ≤ |v - u * sign b| - sign b * (v - u * sign b) := by
  have h1 := le_abs_self (v - u * sign b)
  have h2 := neg_le_abs (v - u * sign b)
  cases b <;> simp only [sign, decode, Bool.false_eq_true, ite_true, ite_false] at * <;>
    split <;> linarith

theorem estimate_variance (a : Commands I (I × Bool)) (h : I → Bool) (j : I) (k : ℕ) :
    ((C.taggedRows a).run h k).avg
      (fun x => (C.totalReading a j k x - k * (C.α*C.u / d I * sign (h j)))^2) =
        k * (C.scatter I - (C.α*C.u / d I)^2) := by
  have he := Experiment.tape_variance (C.taggedRows a) h
    (fun i x => C.reading (a i x) j) k _ _
    (fun i x => C.reading_mean (a i x) h j) (fun i x => C.reading_square (a i x) h j)
  rw [mul_pow, sign_sq, mul_one] at he
  exact he

theorem coordinate_error (a : Commands I (I × Bool)) (h : I → Bool) (j : I) (k : ℕ) :
    k * (C.α*C.u / d I) * (1 - sign (h j) *
      ((C.taggedRows a).run h k).avg (fun x => decode (C.totalReading a j k x))) ≤
        Real.sqrt (k * (C.scatter I - (C.α*C.u / d I)^2)) := by
  let P := (C.taggedRows a).run h k
  let g := C.totalReading a j k
  let c := k * (C.α*C.u / d I)
  have eq : c * (1 - sign (h j) * P.avg (fun x => decode (g x))) =
      ∑ x, P.p x * (c * (1 - sign (h j) * decode (g x))) := by
    simp only [Law.avg, mul_sub, mul_one, sum_sub_distrib, ← sum_mul, P.total, one_mul,
      mul_comm c (sign (h j) * _)]
    simp only [mul_sum, sum_mul]
    congr 1
    exact sum_congr rfl fun i _ => by ring
  have hm : P.avg g = c * sign (h j) := by
    unfold P g totalReading c
    rw [mul_assoc (k:ℝ)]
    exact Experiment.tape_mean (C.taggedRows a) h _ k _
      (fun i x => C.reading_mean (a i x) h j)
  have hz : ∑ x, P.p x * (sign (h j) * (g x - c * sign (h j))) = 0 := by
    simp only [mul_left_comm (P.p _) (sign (h j)), ← mul_sum, mul_sub,
      sum_sub_distrib, ← sum_mul, P.total, one_mul]
    rw [show ∑ x, P.p x * g x = _ from hm, sub_self]
  rw [eq]
  calc
    _ ≤ ∑ x, P.p x * (|g x - c * sign (h j)| - sign (h j) * (g x - c * sign (h j))) :=
      sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (decode_error _ _ _) (P.nonneg x)
    _ = P.avg (fun x => |g x - c * sign (h j)|) := by
      simp only [mul_sub (P.p _) (|_|) _, sum_sub_distrib, hz, sub_zero, Law.avg]
    _ ≤ _ := by
      apply (P.abs_expectation (fun x => g x - c * sign (h j))).trans
      dsimp only [P, g, c]
      rw [mul_assoc (k:ℝ), C.estimate_variance]

/-- A finite-sample guarantee for every fixed sign vector and every supplied
    course. The per-use gap is at most sqrt((d−1+α²(1−u²))/k) / α. No factor
    involving the number of possible joint commands enters. -/
theorem estimator_bound (a : Commands I (I × Bool)) (h : I → Bool)
    (k : ℕ) (hk : 0 < k) (ha : 0 < C.α) :
    C.u / d I * shortfall (fun u => (C.taggedRows a).run u k)
        (fun j x => decode (C.totalReading a j k x)) h ≤
      Real.sqrt ((d I - 1 + C.α^2 * (1-C.u^2)) / k) / C.α := by
  have hd := d_pos I
  have hk' : 0 < (k:ℝ) := by positivity
  have hs := sum_le_sum (s := univ) (fun j _ => C.coordinate_error a h j k)
  rw [← mul_sum, sum_const, card_univ, nsmul_eq_mul] at hs
  have ha1 : d I * Real.sqrt (k * (C.scatter I - (C.α*C.u / d I)^2)) =
      (k:ℝ) * Real.sqrt ((d I - 1 + C.α^2 * (1-C.u^2)) / k) := by
    rw [← Real.sqrt_sq hd.le, ← Real.sqrt_mul (sq_nonneg _)]
    rw [Real.sqrt_sq hd.le]
    conv_rhs => lhs; rw [← Real.sqrt_sq hk'.le]
    rw [← Real.sqrt_mul (sq_nonneg _)]
    congr 1
    unfold scatter
    field_simp
    ring
  rw [le_div_iff₀ ha]
  apply le_of_mul_le_mul_left _ hk'
  unfold shortfall
  simp only [d, div_eq_mul_inv] at hs ha1 ⊢
  linarith only [hs, ha1]

#print axioms Experiment.tape_mean
#print axioms Experiment.tape_variance
#print axioms reading_mean
#print axioms reading_square
#print axioms estimate_variance
#print axioms estimator_bound

end Component.Channel
end
end TapeLimits
