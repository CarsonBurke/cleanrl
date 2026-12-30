import SmallMemoryPay
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset

/-! Cost of rejoining two sign cells. The two halves have equal mass.
Each conditional Gaussian pivot is the least squared error of a linear
regression. The class of regressors can differ between pivots. -/
namespace TransportCharge
open Finset
noncomputable section

structure Pivot where
  Fit : Type
  pos : Fit → ℝ
  neg : Fit → ℝ
  joint : Fit
  left : Fit
  right : Fit
  pos_nonneg : ∀ f, 0 ≤ pos f
  neg_nonneg : ∀ f, 0 ≤ neg f
  left_min : ∀ f, pos left ≤ pos f
  right_min : ∀ f, neg right ≤ neg f

def pool (p : Pivot) := (p.pos p.joint + p.neg p.joint)/2
def plus (p : Pivot) := p.pos p.left
def minus (p : Pivot) := p.neg p.right

theorem pivot_bound (p : Pivot) : plus p * minus p ≤ pool p ^ 2 := by
  unfold plus minus pool
  have h := mul_le_mul (p.left_min p.joint) (p.right_min p.joint)
    (p.neg_nonneg _) (p.pos_nonneg _)
  nlinarith only [h, sq_nonneg (p.pos p.joint - p.neg p.joint)]

/-- Squared pooled determinant versus the two child determinants.
The distinguished contrast has unit variance before the sign cut,
conditional second moment one and conditional means ±a. -/
theorem determinant_bound {ι : Type*} (s : Finset ι) (p : ι → Pivot) (a : ℝ) :
    ((1-a^2) * ∏ i ∈ s, plus (p i)) * ((1-a^2) * ∏ i ∈ s, minus (p i)) ≤
      (1-a^2)^2 * (∏ i ∈ s, pool (p i))^2 := by
  have h : (∏ i ∈ s, (plus (p i) * minus (p i))) ≤ ∏ i ∈ s, pool (p i)^2 :=
    prod_le_prod₀ (fun i _ => mul_nonneg ((p i).pos_nonneg _) ((p i).neg_nonneg _))
      (fun i _ => pivot_bound (p i))
  rw [prod_mul_distrib, prod_pow] at h
  rw [mul_mul_mul_comm, ← sq]
  exact mul_le_mul_of_nonneg_left h (sq_nonneg _)

/-- Let X have fair sign, and |Z| the two equiprobable magnitudes r and s.
Read the content g(δ Z X) with any report law, incorporating g into f.
Even the entire future can be read this way if only this content persists. -/
def givenSign (f : ℝ → ℝ) (δ r s : ℝ) :=
  (f (δ*r) + f (δ*r*(-1)) + f (δ*s) + f (δ*s*(-1)))/4

theorem identical_forecasts (f : ℝ → ℝ) (δ r s : ℝ) :
    givenSign f δ r s = givenSign f δ (-r) (-s) := by
  simp only [givenSign, mul_neg, mul_one, neg_neg]
  ring

/-- Four equally likely values ±1, ±2. With an identity squash, the
mixed moment detecting the split is strictly positive for every δ > 0,
yet either half has one tenth of the original transport variance. -/
theorem positive_score (δ : ℝ) (hd : 0 < δ) :
    0 < givenSign (fun z => δ*z*z) 1 1 2 ∧
    10 * ((1^2 + 2^2)/2 - ((1+2)/2)^2 : ℝ) = (1^2 + 2^2)/2 := by
  unfold givenSign
  constructor
  · linarith
  · norm_num

end
end TransportCharge
#print axioms TransportCharge.determinant_bound
#print axioms TransportCharge.identical_forecasts
#print axioms TransportCharge.positive_score
