import FreshIndexSigns
import IndexEntropy

/-!
# One fresh row of the compressed index reader

The prior and retained set are fixed before the new signs arrive. In the
compressed law, unused signs are independent padding. Only functions of the
retained signs and label may be transferred from this law to the actual row.
-/

noncomputable section

namespace IndexForecast

open Finset hiding expect
open FreshIndexSigns IndexEntropy

variable {I : Type*} [Fintype I] [DecidableEq I]

def L (ρ : ℝ) (A : Finset I) (x : I → Bool) (y : Bool) (i : I) : ℝ :=
  if i ∈ A then 1 + ρ * (sign y * sign (x i)) else 1

def W (π : I → ℝ) (A : Finset I) : ℝ := ∑ i ∈ A, π i

def z (π : I → ℝ) (A : Finset I) (x : I → Bool) : ℝ := ∑ i ∈ A, π i * sign (x i)

def D (ρ : ℝ) (π : I → ℝ) (A : Finset I) (x : I → Bool) (y : Bool) : ℝ :=
  ∑ i, π i * L ρ A x y i

def unif (_ : I → Bool) : ℝ := 1 / (Fintype.card (I → Bool) : ℝ)

def prob (ρ : ℝ) (π : I → ℝ) (A : Finset I) (x : I → Bool) (y : Bool) : ℝ :=
  unif x * (D ρ π A x y / 2)

def post (ρ : ℝ) (π : I → ℝ) (A : Finset I) (x : I → Bool) (y : Bool) (i : I) : ℝ :=
  π i * L ρ A x y i / D ρ π A x y

def H (π : I → ℝ) : ℝ := -(∑ i, π i * Real.log (π i))

variable {ρ : ℝ} {π : I → ℝ}

theorem unif_pos (x : I → Bool) : 0 < unif x := by unfold unif; positivity

theorem unif_sum : ∑ x : I → Bool, unif x = 1 := by
  unfold unif
  rw [sum_const, card_univ, nsmul_eq_mul, mul_div_cancel₀ _ (by positivity)]

omit [Fintype I] in
theorem L_pos (hρ : 0 < ρ) (hr : ρ < 1) (A : Finset I) (x : I → Bool) (y : Bool) (i : I) :
    0 < L ρ A x y i := by
  unfold L
  split
  · cases x i <;> cases y <;> norm_num <;> linarith
  · exact one_pos

omit [DecidableEq I] in
theorem W_le (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1) (A : Finset I) : W π A ≤ 1 :=
  (sum_le_univ_sum_of_nonneg (s := A) fun i => (hp i).le).trans_eq hπ

omit [Fintype I] [DecidableEq I] in
theorem abs_z_le (hp : ∀ i, 0 < π i) (A : Finset I) (x : I → Bool) : |z π A x| ≤ W π A := by
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul, abs_of_pos (hp i)]
  cases x i <;> simp

theorem D_eq (ρ : ℝ) {π : I → ℝ} (hπ : ∑ i, π i = 1) (A : Finset I) (x : I → Bool)
    (y : Bool) : D ρ π A x y = 1 + ρ * sign y * z π A x := by
  have h (i : I) : π i * L ρ A x y i =
      π i + ρ * sign y * (if i ∈ A then π i * sign (x i) else 0) := by
    unfold L
    split <;> ring
  unfold D z
  simp_rw [h]
  rw [sum_add_distrib, hπ, ← mul_sum, sum_ite_mem, univ_inter]

theorem D_pos (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1)
    (A : Finset I) (x : I → Bool) (y : Bool) : 0 < D ρ π A x y := by
  have h := (abs_z_le hp A x).trans (W_le hp hπ A)
  have hm : |ρ * sign y * z π A x| < 1 := by
    rw [abs_mul, abs_mul, abs_of_pos hρ, show |sign y| = 1 by cases y <;> simp, mul_one]
    exact (mul_le_of_le_one_right hρ.le h).trans_lt hr
  rw [D_eq ρ hπ]
  linarith only [(abs_lt.mp hm).1]

theorem prob_pos (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1)
    (A : Finset I) (x : I → Bool) (y : Bool) : 0 < prob ρ π A x y :=
  mul_pos (unif_pos x) (div_pos (D_pos hρ hr hp hπ A x y) (by norm_num))

theorem prob_sum (ρ : ℝ) {π : I → ℝ} (hπ : ∑ i, π i = 1) (A : Finset I) :
    ∑ x, ∑ y, prob ρ π A x y = 1 := by
  refine Eq.trans (b := ∑ x : I → Bool, unif x) (sum_congr rfl fun x _ => ?_) unif_sum
  simp only [prob, Fintype.sum_bool, D_eq ρ hπ, sign_true, sign_false]
  ring

theorem post_pos (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1)
    (A : Finset I) (x : I → Bool) (y : Bool) (i : I) : 0 < post ρ π A x y i :=
  div_pos (mul_pos (hp i) (L_pos hρ hr A x y i)) (D_pos hρ hr hp hπ A x y)

theorem post_sum (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1)
    (A : Finset I) (x : I → Bool) (y : Bool) : ∑ i, post ρ π A x y i = 1 := by
  unfold post
  rw [← sum_div]
  exact div_self (D_pos hρ hr hp hπ A x y).ne'

private def term (p l : ℝ) : ℝ := p * l * (Real.log p + Real.log l)

private theorem weighted_H (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) (x : I → Bool) (y : Bool) :
    D ρ π A x y * H (post ρ π A x y) = D ρ π A x y * Real.log (D ρ π A x y) -
      ∑ i, term (π i) (L ρ A x y i) := by
  have hD := (D_pos hρ hr hp hπ A x y).ne'
  have he : D ρ π A x y * Real.log (D ρ π A x y) =
      ∑ i, π i * L ρ A x y i * Real.log (D ρ π A x y) := by rw [← sum_mul]; rfl
  rw [H, mul_neg, mul_sum, he, neg_eq_iff_eq_neg, neg_sub, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  have hl := (L_pos hρ hr A x y i).ne'
  unfold post term
  rw [← mul_assoc, mul_div_cancel₀ _ hD, Real.log_div (mul_ne_zero (hp i).ne' hl) hD,
    Real.log_mul (hp i).ne' hl]
  ring

private theorem entropy_at (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) (x : I → Bool) :
    (∑ y, D ρ π A x y / 2 * H (post ρ π A x y)) =
      H π - W π A * d ρ + d (ρ * z π A x) := by
  have ht (i : I) : term (π i) (L ρ A x true i) + term (π i) (L ρ A x false i) =
      2 * (π i * Real.log (π i) + (if i ∈ A then π i else 0) * d ρ) := by
    by_cases hi : i ∈ A
    · cases hx : x i <;> simp [term, L, hi, hx, d, sub_eq_add_neg] <;> ring
    · simp [term, L, hi]
      ring
  have hs : (∑ i, term (π i) (L ρ A x true i)) + (∑ i, term (π i) (L ρ A x false i)) =
      2 * (-H π + W π A * d ρ) := by
    rw [← sum_add_distrib]
    simp_rw [ht]
    rw [← mul_sum, sum_add_distrib, ← sum_mul, sum_ite_mem, univ_inter, H, neg_neg, W]
  have hd : D ρ π A x true * Real.log (D ρ π A x true) +
      D ρ π A x false * Real.log (D ρ π A x false) = 2 * d (ρ * z π A x) := by
    simp [D_eq ρ hπ, d, sub_eq_add_neg]
    ring
  rw [Fintype.sum_bool]
  linarith only [hs, hd, weighted_H hρ hr hp hπ A x true, weighted_H hρ hr hp hπ A x false]

/-- The posterior entropy drop averages over the padded sign vector and its label. -/
theorem entropy_drop (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) :
    H π - (∑ x, ∑ y, prob ρ π A x y * H (post ρ π A x y)) =
      information ρ (W π A) unif (z π A) := by
  have hs (x : I → Bool) : (∑ y, prob ρ π A x y * H (post ρ π A x y)) =
      unif x * ((H π - W π A * d ρ) + d (ρ * z π A x)) := by
    simp only [prob, mul_assoc, ← mul_sum, entropy_at hρ hr hp hπ]
  simp_rw [hs]
  simp only [information, mul_add, sum_add_distrib]
  rw [← sum_mul, unif_sum]
  ring

theorem one_step (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) :
    gap ρ unif (z π A) ≤
      ρ ^ 2 / (2 * d ρ) * (H π - ∑ x, ∑ y, prob ρ π A x y * H (post ρ π A x y)) +
      ρ ^ 2 * (1 - W π A) / 2 := by
  rw [entropy_drop hρ hr hp hπ]
  exact (gap_sandwich hρ hr (W π A) unif (z π A) (fun x => (unif_pos x).le) unif_sum
    (fun x => (abs_z_le hp A x).trans (W_le hp hπ A))).2

/-- A statistic of only the retained signs and the label. -/
def Reads (A : Finset I) (f : (I → Bool) → Bool → ℝ) : Prop :=
  ∀ x x' y, (∀ i ∈ A, x i = x' i) → f x y = f x' y

private def flip (i : I) : Equiv.Perm (I → Bool) where
  toFun x := Function.update x i (!(x i))
  invFun x := Function.update x i (!(x i))
  left_inv x := by simp [Function.update_idem]
  right_inv x := by simp [Function.update_idem]

/-- For an omitted true index, pair its two equally likely input signs.
The claim holds separately for each hidden index, before taking its mixture. -/
theorem compressed (ρ : ℝ) (i : I) (A : Finset I) (f : (I → Bool) → Bool → ℝ)
    (hf : Reads A f) :
    expect ρ i f = ∑ x, ∑ y, unif x * (L ρ A x y i / 2) * f x y := by
  by_cases hi : i ∈ A
  · unfold expect
    refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
    simp only [unif, mass, L, ite_eq_left hi]
    ring
  have hflip : (∑ x, ∑ y, mass ρ i (flip i x) y * f (flip i x) y) = expect ρ i f :=
    Fintype.sum_equiv (flip i) _ _ (fun _ => rfl)
  have hsum : expect ρ i f + (∑ x, ∑ y, mass ρ i (flip i x) y * f (flip i x) y) =
      2 * ∑ x, ∑ y, unif x * (L ρ A x y i / 2) * f x y := by
    simp only [expect, ← sum_add_distrib, mul_sum]
    refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
    have he : f (flip i x) y = f x y := by
      apply hf
      intro j hj
      have hji : j ≠ i := by rintro rfl; contradiction
      simp [flip, Function.update_of_ne hji]
    have hn : sign (flip i x i) = -sign (x i) := by
      simp [flip]
      cases x i <;> simp
    simp only [unif, mass, he, hn, L, ite_eq_right hi]
    ring
  rw [hflip] at hsum
  linarith only [hsum]

theorem row_eq (ρ : ℝ) (π : I → ℝ) (A : Finset I) (f : (I → Bool) → Bool → ℝ)
    (hf : Reads A f) :
    (∑ i, π i * expect ρ i f) = ∑ x, ∑ y, prob ρ π A x y * f x y := by
  simp_rw [fun i => compressed ρ i A f hf]
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun y _ => ?_
  rw [prob, D, sum_div, mul_sum, sum_mul]
  exact sum_congr rfl fun i _ => by ring

theorem post_eq (ρ : ℝ) (π : I → ℝ) (A : Finset I) (x x' : I → Bool) (y : Bool)
    (hx : ∀ i ∈ A, x i = x' i) : post ρ π A x y = post ρ π A x' y := by
  have hl : L ρ A x y = L ρ A x' y := by
    funext i
    unfold L
    split
    · rename_i hi
      rw [hx i hi]
    · rfl
  unfold post D
  rw [hl]

theorem prob_post (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1)
    (A : Finset I) (x : I → Bool) (y : Bool) (i : I) :
    prob ρ π A x y * post ρ π A x y i = π i * (unif x * (L ρ A x y i / 2)) := by
  have hD := (D_pos hρ hr hp hπ A x y).ne'
  unfold prob post
  field_simp

/-- Bayes' rule tested against arbitrary statistics available to the compressed reader. -/
theorem posterior_read (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) (i : I) (f : (I → Bool) → Bool → ℝ)
    (hf : Reads A f) :
    (∑ x, ∑ y, prob ρ π A x y * post ρ π A x y i * f x y) = π i * expect ρ i f := by
  rw [compressed ρ i A f hf]
  simp only [prob_post hρ hr hp hπ, mul_sum, mul_assoc]

/-- The excess above the posterior forecast at fixed inputs is half the squared
distance to that forecast. -/
theorem conditional_loss (ρ : ℝ) {π : I → ℝ} (hπ : ∑ i, π i = 1) (A : Finset I)
    (x : I → Bool) (a : ℝ) :
    (∑ y, D ρ π A x y / 2 * loss a y) =
      (1 - (ρ * z π A x) ^ 2) / 2 + (a - ρ * z π A x) ^ 2 / 2 := by
  simp only [Fintype.sum_bool, D_eq ρ hπ, loss, sign_true, sign_false]
  ring

theorem forecast_loss (ρ : ℝ) {π : I → ℝ} (hπ : ∑ i, π i = 1) (A : Finset I) :
    (∑ i, π i * expect ρ i (fun x y => loss (ρ * z π A x) y)) =
      (1 - ρ ^ 2 * second unif (z π A)) / 2 := by
  have hf : Reads A (fun x y => loss (ρ * z π A x) y) := by
    intro x x' y h
    have hz : z π A x = z π A x' :=
      sum_congr rfl fun i hi => by rw [h i hi]
    simp only [hz]
  rw [row_eq ρ π A _ hf]
  have hs (x : I → Bool) : (∑ y, prob ρ π A x y * loss (ρ * z π A x) y) =
      unif x / 2 - ρ ^ 2 / 2 * (unif x * z π A x ^ 2) := by
    simp only [prob, mul_assoc, ← mul_sum, conditional_loss ρ hπ]
    ring
  simp_rw [hs]
  rw [sum_sub_distrib, ← sum_div, unif_sum, ← mul_sum, second]
  ring

/-- Evaluate the algebraic loss identity at unit channel strength and compare
with the direct orthogonal-coordinate calculation. -/
theorem second_z {π : I → ℝ} (hπ : ∑ i, π i = 1) (A : Finset I) :
    second unif (z π A) = ∑ i ∈ A, π i ^ 2 := by
  have h := forecast_loss 1 hπ A
  change (∑ i, π i * expect 1 i (fun x y => loss (1 * ∑ j ∈ A, π j * sign (x j)) y)) = _ at h
  rw [retained 1 π hπ A] at h
  linarith only [h]

theorem told_loss (ρ : ℝ) (i : I) :
    expect ρ i (fun x y => loss (ρ * sign (x i)) y) = (1 - ρ ^ 2) / 2 := by
  have he (a y : Bool) : loss (ρ * sign a) y = (1 - ρ * sign (y == a)) ^ 2 / 2 := by
    simp only [loss, sub_sq, mul_pow, sign_sq, sign_match]
    ring
  simp_rw [he]
  rw [single ρ i (fun b => (1 - ρ * sign b) ^ 2 / 2)]
  simp only [Fintype.sum_bool, sign_true, sign_false]
  ring

/-- Actual extra half squared loss over a reader told the hidden index. -/
theorem actual_gap (ρ : ℝ) {π : I → ℝ} (hπ : ∑ i, π i = 1) (A : Finset I) :
    (∑ i, π i * expect ρ i (fun x y =>
      loss (ρ * z π A x) y - loss (ρ * sign (x i)) y)) = gap ρ unif (z π A) := by
  have he (i : I) : expect ρ i (fun x y =>
      loss (ρ * z π A x) y - loss (ρ * sign (x i)) y) =
      expect ρ i (fun x y => loss (ρ * z π A x) y) - (1 - ρ ^ 2) / 2 := by
    rw [← told_loss ρ i]
    simp only [expect, mul_sub, sum_sub_distrib]
  simp_rw [he, mul_sub]
  rw [sum_sub_distrib, forecast_loss ρ hπ A, ← sum_mul, hπ, gap]
  ring

#print axioms prob_pos
#print axioms prob_sum
#print axioms post_pos
#print axioms post_sum
#print axioms posterior_read
#print axioms entropy_drop
#print axioms one_step
#print axioms conditional_loss
#print axioms second_z
#print axioms actual_gap

end IndexForecast
