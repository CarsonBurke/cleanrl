import SmallMemoryPay

/-! Perturbing pay and landing at a stationary prefix fit. -/
namespace FactSlope
open Finset
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J]

/-- k is the old total credit. The change in fitted residual comprises
the direct fact effect d, the old landing minus source applied to the
worth change f, and the landing change applied to the worth change m.
The credit increment z pairs with zero at the new forward solution. -/
theorem secant (k z r d f m : I → ℝ)
    (forward : ∑ i, z i*(r i+d i+f i+m i) = 0)
    (transpose : ∑ i, k i*f i = 0) :
    (∑ i, (k i+z i)*(r i+d i+f i+m i)) - (∑ i, k i*r i) =
      (∑ i, k i*d i) + ∑ i, k i*m i := by
  simp only [add_mul, sum_add_distrib, forward, add_zero]
  simp only [mul_add, sum_add_distrib, transpose]
  ring

/-- Pull the row credit back to the fact regressors. -/
theorem pullback (k : I → ℝ) (p : I → J → ℝ) (dy : J → ℝ) :
    (∑ i, k i*(∑ j, p i j*dy j)) =
    ∑ j, (∑ i, k i*p i j)*dy j := by
  simp only [mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

/-- The covariance on entry pairs is C i j times R a b. Contract each
pair of slope gradients. No independence between outputs is required. -/
theorem covariance (g h : I → ℝ) (y z : J → ℝ)
    (C : I → I → ℝ) (R : J → J → ℝ) :
    (∑ i, ∑ j, ∑ a, ∑ b, (g i*y a)*(h j*z b)*(C i j*R a b)) =
    (∑ i, ∑ j, g i*C i j*h j)*(∑ a, ∑ b, y a*R a b*z b) := by
  simp only [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  refine sum_congr rfl fun j _ => ?_
  simp only [mul_sum]
  refine sum_congr rfl fun a _ => ?_
  refine sum_congr rfl fun b _ => ?_
  ring

/-- The scalar forward and transpose solves give the same finite
difference, with the inverse at the new facts in the remainder. -/
theorem solve (M J k l q P e N w w' a : ℝ)
    (base : M*w = J*q) (next : (M-J*N)*w' = J*(q+e))
    (adjoint : M*a = P*k-l) (ok : M-J*N ≠ 0) :
    k*(q+e)+((P+N)*k-l)*w' - (k*q+(P*k-l)*w) =
      (k+J*a)*(e+N*w)+(k+J*a)*N*(J*(e+N*w)/(M-J*N)) := by
  have inc : (M-J*N)*(w'-w) = J*(e+N*w) := by linarith only [base, next]
  have inv : J*(e+N*w)/(M-J*N) = w'-w := by
    rw [div_eq_iff ok, mul_comm (w'-w), inc]
  rw [inv]
  linarith only [congrArg (fun x : ℝ => x*(w'-w)) adjoint,
    congrArg (fun x : ℝ => a*x) inc]

end
end FactSlope
