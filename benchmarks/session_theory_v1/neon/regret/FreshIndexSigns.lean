import Mathlib.Tactic

/-! A fresh uniform sign vector and one noisy read of a hidden coordinate. -/

noncomputable section

namespace FreshIndexSigns

open Finset

def sign (b : Bool) : ℝ := if b then 1 else -1

@[simp] theorem sign_true : sign true = 1 := rfl
@[simp] theorem sign_false : sign false = -1 := rfl

theorem sign_sq (b : Bool) : sign b ^ 2 = 1 := by cases b <;> norm_num

theorem sign_match (a b : Bool) : sign (a == b) = sign a * sign b := by
  cases a <;> cases b <;> norm_num

variable {I : Type*} [Fintype I] [DecidableEq I]

def mass (ρ : ℝ) (i : I) (x : I → Bool) (y : Bool) : ℝ :=
  ((1 + ρ * sign (x i) * sign y) / 2) / (Fintype.card (I → Bool) : ℝ)

def expect (ρ : ℝ) (i : I) (f : (I → Bool) → Bool → ℝ) : ℝ :=
  ∑ x, ∑ y, mass ρ i x y * f x y

theorem mass_nn (ρ : ℝ) (hρ : |ρ| ≤ 1) (i : I) (x : I → Bool) (y : Bool) :
    0 ≤ mass ρ i x y := by
  obtain ⟨hl, hu⟩ := abs_le.mp hρ
  unfold mass
  refine div_nonneg (div_nonneg ?_ (by norm_num)) (by positivity)
  cases x i <;> cases y <;> norm_num <;> linarith

theorem single (ρ : ℝ) (i : I) (f : Bool → ℝ) :
    expect ρ i (fun x y => f (y == x i)) = ∑ b, ((1 + ρ * sign b) / 2) * f b := by
  have hs (x : I → Bool) :
      (∑ y, mass ρ i x y * f (y == x i)) =
        (∑ b, ((1 + ρ * sign b) / 2) * f b) / (Fintype.card (I → Bool) : ℝ) := by
    unfold mass
    rw [Fintype.sum_bool, Fintype.sum_bool]
    cases x i <;> norm_num <;> ring
  unfold expect
  simp_rw [hs]
  rw [sum_const, card_univ, nsmul_eq_mul, mul_div_cancel₀ _ (by positivity)]

theorem mass_sum (ρ : ℝ) (i : I) : ∑ x, ∑ y, mass ρ i x y = 1 := by
  have h := single ρ i (fun _ => 1)
  simp only [expect, mul_one, Fintype.sum_bool, sign_true, sign_false] at h
  simp only [Fintype.sum_bool]
  linarith only [h]

private theorem expect_add (ρ : ℝ) (i : I) (f g : (I → Bool) → Bool → ℝ) :
    expect ρ i (fun x y => f x y + g x y) = expect ρ i f + expect ρ i g := by
  simp only [expect, mul_add, sum_add_distrib]

private theorem expect_sub (ρ : ℝ) (i : I) (f g : (I → Bool) → Bool → ℝ) :
    expect ρ i (fun x y => f x y - g x y) = expect ρ i f - expect ρ i g := by
  simp only [expect, mul_sub, sum_sub_distrib]

private theorem expect_const (ρ : ℝ) (i : I) (a : ℝ) :
    expect ρ i (fun _ _ => a) = a := by
  simp only [expect, ← sum_mul, mass_sum, one_mul]

private theorem expect_mul (ρ : ℝ) (i : I) (a : ℝ) (f : (I → Bool) → Bool → ℝ) :
    expect ρ i (fun x y => a * f x y) = a * expect ρ i f := by
  simp only [expect, mul_sum]
  exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => mul_left_comm _ _ _

private def flip (j : I) : Equiv.Perm (I → Bool) where
  toFun x := Function.update x j (!(x j))
  invFun x := Function.update x j (!(x j))
  left_inv x := by simp [Function.update_idem]
  right_inv x := by simp [Function.update_idem]

private theorem expect_flip (ρ : ℝ) (i j : I) (hij : i ≠ j)
    (f : (I → Bool) → Bool → ℝ) :
    expect ρ i (fun x y => f (flip j x) y) = expect ρ i f := by
  unfold expect
  refine Fintype.sum_equiv (flip j) _ _ fun x => ?_
  exact sum_congr rfl fun y _ => by simp [mass, flip, Function.update_of_ne hij]

/-- The correct agreement bit and any other agreement bit factor, even conditional
on which coordinate is correct. -/
theorem pair (ρ : ℝ) (i j : I) (hij : i ≠ j) (f g : Bool → ℝ) :
    expect ρ i (fun x y => f (y == x i) * g (y == x j)) =
      (∑ b, ((1 + ρ * sign b) / 2) * f b) * ((∑ c, g c) / 2) := by
  let F := fun (x : I → Bool) (y : Bool) => f (y == x i) * g (y == x j)
  have he : (fun x y => F x y + F (flip j x) y) =
      (fun x y => (∑ c, g c) * f (y == x i)) := by
    funext x y
    simp [F, flip, Function.update_of_ne hij]
    cases y <;> cases x j <;> simp <;> ring
  have hs := congrArg (expect ρ i) he
  rw [expect_add, expect_flip ρ i j hij F, expect_mul, single] at hs
  unfold F at hs
  linarith only [hs]

theorem signal (ρ : ℝ) (i j : I) :
    expect ρ i (fun x y => sign y * sign (x j)) = if i = j then ρ else 0 := by
  by_cases h : i = j
  · subst j
    have hs := single ρ i sign
    simp only [sign_match, Fintype.sum_bool, sign_true, sign_false] at hs
    rw [ite_eq_left rfl, hs]
    ring
  · have hp := pair ρ i j h (fun _ => 1) sign
    simp only [one_mul, sign_match, Fintype.sum_bool, sign_true, sign_false] at hp
    rw [ite_eq_right h, hp]
    ring

def loss (a : ℝ) (y : Bool) : ℝ := (sign y - a) ^ 2 / 2

theorem excess (ρ : ℝ) (i j : I) :
    expect ρ i (fun x y => loss (ρ * sign (x j)) y - loss (ρ * sign (x i)) y) =
      if i = j then 0 else ρ ^ 2 := by
  have he (a b y : Bool) : loss (ρ * sign b) y - loss (ρ * sign a) y =
      ρ * (sign y * sign a - sign y * sign b) := by
    simp only [loss, sub_sq, mul_pow, sign_sq]
    ring
  simp_rw [he]
  rw [expect_mul, expect_sub, signal, signal, ite_eq_left rfl]
  split <;> ring

theorem orthogonal (ρ : ℝ) (i j k : I) :
    expect ρ i (fun x _ => sign (x j) * sign (x k)) = if j = k then 1 else 0 := by
  by_cases h : j = k
  · subst k
    rw [ite_eq_left rfl]
    simp only [← sq, sign_sq, expect_const]
  have input (f : (I → Bool) → ℝ) :
      expect ρ i (fun x _ => f x) = expect ρ j (fun x _ => f x) := by
    unfold expect
    refine sum_congr rfl fun x _ => ?_
    simp only [Fintype.sum_bool, mass, sign_true, sign_false]
    ring
  have he (a b y : Bool) : sign (y == a) * sign (y == b) = sign a * sign b := by
    rw [sign_match, sign_match, mul_mul_mul_comm, ← sq, sign_sq, one_mul]
  have hp := pair ρ j k h sign sign
  simp only [he, Fintype.sum_bool, sign_true, sign_false] at hp
  rw [ite_eq_right h, input, hp]
  ring

private theorem expect_linear (ρ : ℝ) (i : I) (π : I → ℝ) (R : Finset I)
    (f : (I → Bool) → Bool → ℝ) :
    expect ρ i (fun x y => f x y * (∑ j ∈ R, π j * sign (x j))) =
      ∑ j ∈ R, π j * expect ρ i (fun x y => f x y * sign (x j)) := by
  simp only [expect, mul_sum]
  rw [sum_comm (s := R)]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun y _ => by ring

/-- Both the posterior and the retained coordinates are fixed before the fresh row.
Only the unit sum of the posterior weights is needed for the algebra. -/
theorem retained (ρ : ℝ) (π : I → ℝ) (hπ : ∑ i, π i = 1) (R : Finset I) :
    (∑ i, π i * expect ρ i (fun x y => loss (ρ * ∑ j ∈ R, π j * sign (x j)) y)) =
      (1 - ρ ^ 2 * ∑ j ∈ R, π j ^ 2) / 2 := by
  let L := fun x : I → Bool => ∑ j ∈ R, π j * sign (x j)
  have ey (i : I) : expect ρ i (fun x y => sign y * L x) =
      if i ∈ R then π i * ρ else 0 := by
    unfold L
    rw [expect_linear]
    simp only [signal, mul_ite, mul_zero, sum_ite_eq]
  have ex (i j : I) : expect ρ i (fun x _ => L x * sign (x j)) =
      if j ∈ R then π j else 0 := by
    simp_rw [mul_comm (L _) (sign _)]
    unfold L
    rw [expect_linear]
    simp only [orthogonal, mul_ite, mul_zero, mul_one, sum_ite_eq]
  have esq (i : I) : expect ρ i (fun x _ => L x * L x) = ∑ j ∈ R, π j ^ 2 := by
    rw [expect_linear ρ i π R (fun x _ => L x)]
    exact sum_congr rfl fun j hj => by rw [ex, ite_eq_left hj, sq]
  have hl (x : I → Bool) (y : Bool) : loss (ρ * L x) y =
      1 / 2 - ρ * (sign y * L x) + (ρ ^ 2 / 2) * (L x * L x) := by
    rw [loss, sub_sq, sign_sq]
    ring
  have hi (i : I) : π i * expect ρ i (fun x y => loss (ρ * L x) y) =
      π i * ((1 + ρ ^ 2 * ∑ j ∈ R, π j ^ 2) / 2) -
      ρ ^ 2 * (if i ∈ R then π i ^ 2 else 0) := by
    simp_rw [hl]
    rw [expect_add, expect_sub, expect_const, expect_mul, expect_mul, ey, esq]
    split <;> ring
  change (∑ i, π i * expect ρ i (fun x y => loss (ρ * L x) y)) = _
  simp_rw [hi]
  rw [sum_sub_distrib, ← sum_mul, hπ, ← mul_sum, sum_ite_mem, univ_inter]
  ring

#print axioms mass_nn
#print axioms mass_sum
#print axioms single
#print axioms pair
#print axioms excess
#print axioms retained

end FreshIndexSigns
