import TapeLimits

/-!
# Credit can change while the distribution of total pay stays fixed

There are d unknown signs h. Given a simultaneous command a of d signs, a
uniform tag i accompanies the single pay Y = ±1. Conditional on the tag, the
mean of Y is u times a mixture of sign agreement at i and sign agreement
averaged over all coordinates. At α=1 the tag identifies the component
responsible for the pay. At α=0 the tag carries no information at all.
The marginal pay has the same distribution at every α.

For k observations and a continuation fixed for n uses, the worst law-specific
loss is at least n u/2 whenever u ≤ 1/2 and

    8 k u² (1 + (d−1) α²) ≤ d².

Multiplying every pay by B scales every loss by B. The finite example makes
no Gaussian assumption. All commands before the continuation are supplied,
possibly depending on earlier observations. No optimization of the design
is used. Randomness of the supplied commands may be conditioned on throughout
and averaged in the mean bound before choosing the adverse law.
-/

open Finset
namespace TapeLimits.Component
noncomputable section

/-- A bounded observation with mean m, kept away from deterministic endpoints. -/
def coin (m : ℝ) (hm : |m| ≤ 1/2) : Law Bool where
  p y := (1 + sign y * m) / 2
  nonneg y := by
    obtain ⟨hl,hu⟩ := abs_le.mp hm
    cases y <;> norm_num [sign] <;> linarith
  total := by simp [sign]; ring

theorem coin_mean (m : ℝ) (hm : |m| ≤ 1/2) :
    (coin m hm).avg sign = m := by simp [Law.avg, coin, sign]; ring

private theorem sqrt_cost (x y : ℝ) (hx : 1/4 ≤ x) (hy : 1/4 ≤ y) :
    (Real.sqrt x - Real.sqrt y)^2 ≤ (x-y)^2 := by
  have h1 := Real.sq_sqrt (show 0 ≤ x by linarith)
  have h2 := Real.sq_sqrt (show 0 ≤ y by linarith)
  have h3 : 1/2 ≤ Real.sqrt x := by nlinarith [Real.sqrt_nonneg x]
  have h4 : 1/2 ≤ Real.sqrt y := by nlinarith [Real.sqrt_nonneg y]
  have hs : 1 ≤ (Real.sqrt x + Real.sqrt y)^2 := by nlinarith
  calc
    _ ≤ (Real.sqrt x - Real.sqrt y)^2 * (Real.sqrt x + Real.sqrt y)^2 :=
      le_mul_of_one_le_right (sq_nonneg _) hs
    _ = _ := by
      rw [← mul_pow, show (Real.sqrt x - Real.sqrt y) *
        (Real.sqrt x + Real.sqrt y) = x-y by nlinarith]

theorem coin_dist (m n : ℝ) (hm : |m| ≤ 1/2) (hn : |n| ≤ 1/2) :
    (coin m hm).dist (coin n hn) ≤ (m - n)^2 / 2 := by
  have pos (u : ℝ) (h : |u| ≤ 1/2) (y : Bool) : 1/4 ≤ (coin u h).p y := by
    obtain ⟨hl,hu⟩ := abs_le.mp h
    cases y <;> norm_num [coin, sign] <;> linarith
  calc
    _ ≤ ∑ y, ((coin m hm).p y - (coin n hn).p y)^2 :=
      sum_le_sum fun y _ => sqrt_cost _ _ (pos m hm y) (pos n hn y)
    _ = _ := by simp [coin, sign]; ring

structure Channel where
  u : ℝ
  hu : u ∈ Set.Icc (0:ℝ) (1/2)
  α : ℝ
  ha : α ∈ Set.Icc (0:ℝ) 1

variable {I : Type} [Fintype I] [Nonempty I]

abbrev d (I : Type) [Fintype I] : ℝ := Fintype.card I

theorem d_pos (I : Type) [Fintype I] [Nonempty I] : 0 < d I := by
  exact_mod_cast Fintype.card_pos (α := I)

def uniform (I : Type) [Fintype I] [Nonempty I] : Law I where
  p _ := (d I)⁻¹
  nonneg _ := (inv_pos.mpr (d_pos I)).le
  total := by
    rw [sum_const, card_univ, nsmul_eq_mul]
    exact mul_inv_cancel₀ (d_pos I).ne'

theorem sign_sq (x : Bool) : sign x ^ 2 = 1 := by cases x <;> norm_num [sign]

def agree (a h : I → Bool) (i : I) := sign (a i) * sign (h i)

omit [Fintype I] [Nonempty I] in
theorem agree_sq (a h : I → Bool) (i : I) : agree a h i ^ 2 = 1 := by
  rw [agree, mul_pow, sign_sq, sign_sq, mul_one]

namespace Channel
variable (C : Channel)

/-- Conditional mean of the total pay before the credit tag is seen. -/
def total (a h : I → Bool) := C.u * (uniform I).avg (agree a h)

theorem total_eq (a h : I → Bool) :
    C.total a h = C.u / d I * ∑ j, sign (a j) * sign (h j) := by
  unfold total Law.avg
  simp only [uniform, agree, ← mul_sum]
  ring

theorem total_bound (a h : I → Bool) : |C.total a h| ≤ 1/2 := by
  have hv : |(uniform I).avg (agree a h)| ≤ 1 := by
    unfold Law.avg
    calc
      _ ≤ ∑ i, |(uniform I).p i * agree a h i| := abs_sum_le_sum_abs _ _
      _ = ∑ i, (uniform I).p i := by
        refine sum_congr rfl fun i _ => ?_
        rw [abs_mul, abs_of_nonneg ((uniform I).nonneg i)]
        have hab : |agree a h i| = 1 := by
          nlinarith [agree_sq a h i, sq_abs (agree a h i), abs_nonneg (agree a h i)]
        rw [hab, mul_one]
      _ = _ := (uniform I).total
  rw [total, abs_mul, abs_of_nonneg C.hu.1]
  exact (mul_le_of_le_one_right C.hu.1 hv).trans C.hu.2

/-- A law told h can attain u and cannot earn more on any one use. -/
theorem informed (a h : I → Bool) : C.total h h = C.u ∧ C.total a h ≤ C.u := by
  have he : (uniform I).avg (agree h h) = 1 := by
    unfold Law.avg
    have hi (i : I) : agree h h i = 1 := by rw [agree, ← sq, sign_sq]
    simp only [hi, mul_one, Law.total]
  have hu : (uniform I).avg (agree a h) ≤ 1 :=
    Law.avg_le _ _ _ fun i => by nlinarith [agree_sq a h i]
  unfold total
  rw [he, mul_one]
  exact ⟨rfl, mul_le_of_le_one_right C.hu.1 hu⟩

def cond (a h : I → Bool) (i : I) :=
  C.α * (C.u * agree a h i) + (1 - C.α) * C.total a h

theorem cond_bound (a h : I → Bool) (i : I) : |C.cond a h i| ≤ 1/2 := by
  have hab : |agree a h i| = 1 := by
    nlinarith [agree_sq a h i, sq_abs (agree a h i), abs_nonneg (agree a h i)]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_of_nonneg C.ha.1, abs_mul, abs_of_nonneg C.hu.1,
      hab, mul_one, abs_mul, abs_of_nonneg (sub_nonneg.mpr C.ha.2)]
  have h1 := mul_le_mul_of_nonneg_left C.hu.2 C.ha.1
  have h2 := mul_le_mul_of_nonneg_left (C.total_bound a h) (sub_nonneg.mpr C.ha.2)
  linarith

def givenTag (a h : I → Bool) (i : I) := coin (C.cond a h i) (C.cond_bound a h i)
def joint (a h : I → Bool) := (uniform I).append (C.givenTag a h)
def pooled (a h : I → Bool) := coin (C.total a h) (C.total_bound a h)

theorem mean_cond (a h : I → Bool) :
    (uniform I).avg (C.cond a h) = C.total a h := by
  unfold cond total Law.avg
  simp only [mul_add, sum_add_distrib, ← sum_mul, Law.total, one_mul]
  simp only [mul_left_comm ((uniform I).p _) C.α, mul_left_comm ((uniform I).p _) C.u,
    ← mul_sum]
  ring

/-- Observing the tag leaves the entire marginal law of pay unchanged. -/
theorem same_pay_law (a h : I → Bool) (y : Bool) :
    ∑ i, (C.joint a h).p (i,y) = (C.pooled a h).p y := by
  change (∑ i, (uniform I).p i * ((1 + sign y * C.cond a h i) / 2)) =
    (1 + sign y * C.total a h) / 2
  simp only [← mul_div_assoc, mul_add, mul_one, ← sum_div, sum_add_distrib,
    Law.total, mul_left_comm ((uniform I).p _) (sign y), ← mul_sum]
  rw [show (∑ i, (uniform I).p i * C.cond a h i) = C.total a h from C.mean_cond a h]

theorem observed_pay (a h : I → Bool) :
    (C.joint a h).avg (fun v => sign v.2) = C.total a h := by
  rw [Law.avg, Fintype.sum_prod_type, sum_comm]
  simp only [← sum_mul, same_pay_law]
  exact coin_mean _ _

theorem useless_tag (a h : I → Bool) (i : I) (y : Bool) (hα : C.α = 0) :
    (C.joint a h).p (i,y) = (uniform I).p i * (C.pooled a h).p y := by
  simp [joint, Law.append, givenTag, pooled, coin, cond, hα]

variable [DecidableEq I]

omit [Fintype I] [Nonempty I] in
private theorem flipped (a h : I → Bool) (j i : I) :
    agree a h i - agree a (flip j h) i = if i = j then 2 * agree a h j else 0 := by
  by_cases he : i = j
  · subst i
    simp only [agree, flip_sign, ite_true]
    ring
  · simp [agree, flip, he]

theorem total_flip (a h : I → Bool) (j : I) :
    C.total a h - C.total a (flip j h) = 2 * C.u * agree a h j / d I := by
  rw [C.total_eq, C.total_eq, ← mul_sub, ← sum_sub_distrib]
  change C.u / d I * (∑ i, (agree a h i - agree a (flip j h) i)) = _
  simp only [flipped, sum_ite_eq', mem_univ, ite_true]
  ring

/-- One column of the mixing matrix α I + (1−α) 11ᵀ/d. -/
def weight (j i : I) := (if i = j then C.α else 0) + (1-C.α) / d I

theorem cond_flip (a h : I → Bool) (j i : I) :
    C.cond a h i - C.cond a (flip j h) i = 2 * C.u * agree a h j * C.weight j i := by
  unfold cond weight
  have hu := C.total_flip a h j
  have hv := flipped a h j i
  split_ifs at * <;> linear_combination
    (1-C.α) * hu + C.α*C.u * hv

/-- Information multiplier relative to observing only the total. -/
def factor (I : Type) [Fintype I] := 1 + (d I - 1) * C.α^2

theorem weight_second (j : I) :
    (uniform I).avg (fun i => C.weight j i ^ 2) = C.factor I / (d I)^2 := by
  have he (i : I) :
      C.weight j i ^ 2 = (if i = j then C.α^2 + 2*C.α*((1-C.α) / d I) else 0)
        + ((1-C.α) / d I)^2 := by
    unfold weight
    split <;> ring
  simp only [Law.avg, uniform, ← mul_sum, he, sum_add_distrib, sum_ite_eq',
    mem_univ, ite_true, sum_const, card_univ, nsmul_eq_mul, factor]
  have h0 := (d_pos I).ne'
  change (d I)⁻¹ * (_ + d I * _) = _
  field_simp
  ring

/-- A coordinate flip is weakly visible even in a fully observed pay vector
    when all its components respond almost identically. -/
theorem joint_dist (a h : I → Bool) (j : I) :
    (C.joint a h).dist (C.joint a (flip j h)) ≤
      2 * C.u^2 * C.factor I / (d I)^2 := by
  have hc (i : I) : (C.givenTag a h i).dist (C.givenTag a (flip j h) i) ≤
      2 * C.u^2 * C.weight j i ^ 2 := by
    apply (coin_dist _ _ _ _).trans
    rw [C.cond_flip, mul_pow, mul_pow, agree_sq]
    exact le_of_eq (by ring)
  rw [joint, joint, Law.append_dist, Law.dist_self, zero_add]
  calc
    _ ≤ ∑ i, (uniform I).p i * (2 * C.u^2 * C.weight j i ^ 2) := by
      refine sum_le_sum fun i _ => ?_
      rw [← sq, Real.sq_sqrt ((uniform I).nonneg i)]
      exact mul_le_mul_of_nonneg_left (hc i) ((uniform I).nonneg i)
    _ = 2 * C.u^2 * (uniform I).avg (fun i => C.weight j i ^ 2) := by
      rw [Law.avg, mul_sum]
      exact sum_congr rfl fun i _ => by ring
    _ = _ := by rw [C.weight_second]; ring

theorem pooled_dist (a h : I → Bool) (j : I) :
    (C.pooled a h).dist (C.pooled a (flip j h)) ≤ 2 * C.u^2 / (d I)^2 := by
  apply (coin_dist _ _ _ _).trans
  rw [C.total_flip, div_pow, mul_pow, agree_sq]
  exact le_of_eq (by ring)

/-- Arbitrary supplied actions, which may depend on all earlier observations. -/
abbrev Commands (I Y : Type) := (i : ℕ) → Tape Y i → I → Bool

def taggedRows (a : Commands I (I × Bool)) : Experiment (I → Bool) (I × Bool) :=
  fun i x h => C.joint (a i x) h

def payRows (a : Commands I Bool) : Experiment (I → Bool) Bool :=
  fun i x h => C.pooled (a i x) h

/-- The observed mean pay after k rows is u/d times sign alignment. The
    point-mass law knowing h earns u, the largest possible mean. -/
theorem tagged_floor (a : Commands I (I × Bool)) (k : ℕ)
    (f : I → Tape (I × Bool) k → ℝ) (hf : ∀ j x, |f j x| ≤ 1)
    (hk : 8 * k * C.u^2 * C.factor I ≤ (d I)^2) (n : ℝ) (hn : 0 ≤ n) :
    ∃ h : I → Bool, n * C.u / 2 ≤
      n * (C.u - C.u / d I * ∑ j, sign (h j) * ((C.taggedRows a).run h k).avg (f j)) := by
  have hp := d_pos I
  have h1 : (k:ℝ) * (2 * C.u^2 * C.factor I / (d I)^2) ≤ (1/2:ℝ)^2 := by
    rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
    linarith
  have h2 := held_floor (C.taggedRows a) k f hf _ (fun i x h j => C.joint_dist (a i x) h j)
    h1 (C.u / d I) n (div_nonneg C.hu.1 hp.le) hn
  rw [mul_assoc n _ (Fintype.card I : ℝ), show C.u / d I * (Fintype.card I : ℝ) = C.u
    from div_mul_cancel₀ _ hp.ne'] at h2
  exact h2

theorem pooled_floor (a : Commands I Bool) (k : ℕ)
    (f : I → Tape Bool k → ℝ) (hf : ∀ j x, |f j x| ≤ 1)
    (hk : 8 * k * C.u^2 ≤ (d I)^2) (n : ℝ) (hn : 0 ≤ n) :
    ∃ h : I → Bool, n * C.u / 2 ≤
      n * (C.u - C.u / d I * ∑ j, sign (h j) * ((C.payRows a).run h k).avg (f j)) := by
  have hp := d_pos I
  have h1 : (k:ℝ) * (2 * C.u^2 / (d I)^2) ≤ (1/2:ℝ)^2 := by
    rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
    linarith
  have h2 := held_floor (C.payRows a) k f hf _ (fun i x h j => C.pooled_dist (a i x) h j)
    h1 (C.u / d I) n (div_nonneg C.hu.1 hp.le) hn
  rw [mul_assoc n _ (Fintype.card I : ℝ), show C.u / d I * (Fintype.card I : ℝ) = C.u
    from div_mul_cancel₀ _ hp.ne'] at h2
  exact h2

#print axioms informed
#print axioms observed_pay
#print axioms same_pay_law
#print axioms useless_tag
#print axioms joint_dist
#print axioms tagged_floor
#print axioms pooled_floor

end Channel
end
end TapeLimits.Component
