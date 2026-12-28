import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# The contribution of the write to a scalar command derivative

At the current state s, reward r and landing f depend on the command.
The next weight is U(w,s,a,r,f). The continuation V reads the landing
and next weight. The derivatives below hold at a fixed realized step.
The circle calculation later in the file uses deterministic identities.
-/

namespace AstraWriteWorth
noncomputable section

abbrev Inputs := ℝ × ℝ × ℝ × ℝ × ℝ

/-- Scalar derivatives at one step. DU and DV are the true linear
differentials at the realized inputs, with the indicated coordinates. -/
structure Step where
  w : ℝ
  s : ℝ
  a : ℝ
  r : ℝ → ℝ
  f : ℝ → ℝ
  U : Inputs → ℝ
  V : ℝ × ℝ → ℝ
  ra : ℝ
  B : ℝ
  R : ℝ
  Us : ℝ
  Ua : ℝ
  Ur : ℝ
  Uf : ℝ
  px : ℝ
  pw : ℝ
  DU : Inputs →L[ℝ] ℝ
  DV : (ℝ × ℝ) →L[ℝ] ℝ
  dr : HasDerivAt r ra a
  df : HasDerivAt f B a
  dU : HasFDerivAt U DU (w, s, a, r a, f a)
  dV : HasFDerivAt V DV (f a, U (w, s, a, r a, f a))
  write_parts : ∀ x y z u v, DU (x, y, z, u, v) = R*x + Us*y + Ua*z + Ur*u + Uf*v
  next_parts : ∀ x y, DV (x, y) = px*x + pw*y

namespace Step
variable (K : Step)

def full (w a : ℝ) : ℝ := K.r a + K.V (K.f a, K.U (w, K.s, a, K.r a, K.f a))

def W : ℝ := K.Ua + K.Ur * K.ra + K.Uf * K.B

def q : ℝ := K.ra + K.B * K.px + K.W * K.pw

/-- Both current weight and command may vary along the scalar parameter t.
This chain includes the effects of reward and landing on the write. -/
theorem chain {w a : ℝ → ℝ} {t dw da : ℝ}
    (hw : HasDerivAt w dw t) (ha : HasDerivAt a da t)
    (hw0 : w t = K.w) (ha0 : a t = K.a) :
    HasDerivAt (fun u => K.full (w u) (a u)) (da * K.q + dw * K.R * K.pw) t := by
  have hr := K.dr.comp_of_eq t ha ha0.symm
  have hf := K.df.comp_of_eq t ha ha0.symm
  have inputs := hw.prodMk ((hasDerivAt_const t K.s).prodMk (ha.prodMk (hr.prodMk hf)))
  have update := K.dU.comp_hasDerivAt_of_eq t inputs (by simp [hw0, ha0])
  have future := K.dV.comp_hasDerivAt_of_eq t (hf.prodMk update)
    (by simp [hw0, ha0])
  have result := hr.add future
  rw [K.next_parts, K.write_parts] at result
  convert result using 1
  · rfl
  · unfold q W
    ring

/-- Force only the command at the current state. -/
theorem open_command : HasDerivAt (K.full K.w) K.q K.a := by
  simpa using K.chain (hasDerivAt_const K.a K.w) (hasDerivAt_id' K.a) rfl rfl

/-- Vary the old weight and let the command follow its policy. -/
theorem closed_weight {π : ℝ → ℝ} {J : ℝ} (hπ : HasDerivAt π J K.w) (h0 : π K.w = K.a) :
    HasDerivAt (fun w => K.full w (π w)) (J * K.q + K.R * K.pw) K.w := by
  simpa using K.chain (hasDerivAt_id' K.w) hπ rfl h0

/-- A frozen-weight continuation misses exactly the write contribution. -/
theorem omission : K.q - (K.ra + K.B * K.px) = K.W * K.pw := by
  rw [q, add_sub_cancel_left]

/-- Exact error for arbitrary fitted physical and write derivatives and
continuation adjoints. The first argument of each difference is the fit. -/
theorem command_error (ra B W px pw : ℝ) :
    (ra + B * px + W * pw) - K.q =
      (ra - K.ra) + (B - K.B) * K.px + B * (px - K.px) +
      (W - K.W) * K.pw + W * (pw - K.pw) := by
  unfold q
  ring

theorem weight_error (J Jhat qhat Rhat pwhat : ℝ) :
    (Jhat * qhat + Rhat * pwhat) - (J * K.q + K.R * K.pw) =
      (Jhat - J) * K.q + Jhat * (qhat - K.q) +
      (Rhat - K.R) * K.pw + Rhat * (pwhat - K.pw) := by ring

end Step

namespace Circle

def s (a : ℝ) : ℝ := 1 + a ^ 2
def y (θ ν a : ℝ) : ℝ := a * θ + ν
def w (θ ν a : ℝ) : ℝ := a * y θ ν a / s a
def tangent (θ ν a : ℝ) : ℝ :=
  (1 - a ^ 2) * y θ ν a / s a ^ 2 + a * θ / s a

theorem s_pos (a : ℝ) : 0 < s a := by unfold s; positivity

theorem write_derivative (θ ν a : ℝ) : HasDerivAt (w θ ν) (tangent θ ν a) a := by
  have dy : HasDerivAt (y θ ν) θ a := (hasDerivAt_mul_const (x := a) θ).add_const ν
  have ds : HasDerivAt s (2 * a) a := by
    have square : HasDerivAt (fun x : ℝ => x ^ 2) (2 * a) a := by
      simpa using hasDerivAt_pow 2 a
    exact square.const_add (1 : ℝ)
  have formula : tangent θ ν a =
      ((1 * y θ ν a + a * θ) * s a - a * y θ ν a * (2 * a)) / s a ^ 2 := by
    unfold tangent s
    have hs : 0 < 1 + a ^ 2 := by positivity
    field_simp
    ring
  rw [formula]
  exact ((hasDerivAt_id' a).mul dy).div ds (s_pos a).ne'

/-- The residual square survives multiplication before averaging. -/
theorem path_identity (θ ν a : ℝ) :
    tangent θ ν a * (θ - w θ ν a) =
      y θ ν a / s a ^ 2 * (θ - w θ ν a) + a / s a * (θ - w θ ν a) ^ 2 := by
  unfold tangent w
  have hs := s_pos a
  field_simp
  ring

/-- Keep a scalar fraction r of the residual-square term. This is an
algebraic parameter, with the interpretation as a resolved fraction external. -/
def product (θ ν a r : ℝ) : ℝ :=
  y θ ν a / s a ^ 2 * (θ - w θ ν a) + r * a / s a * (θ - w θ ν a) ^ 2

theorem full_product (θ ν a : ℝ) :
    product θ ν a 1 = tangent θ ν a * (θ - w θ ν a) := by
  rw [product, one_mul, path_identity]

def slope (a r : ℝ) : ℝ := a * (r / (2 * s a ^ 2) - 1 / 8)

/-- Pair each direction with a quarter turn. The average is constant on
the circle, so any quarter-turn-invariant average gives the same slope. -/
theorem pair_slope {θ ν : ℝ} (unit : θ ^ 2 + ν ^ 2 = 1) (a r : ℝ) :
    (product θ ν a r + product (-ν) θ a r) / 2 - a / 8 = slope a r := by
  have pair : product θ ν a r + product (-ν) θ a r =
      a * r * (θ ^ 2 + ν ^ 2) / s a ^ 2 := by
    unfold product w y s
    have hs : 0 < 1 + a ^ 2 := by positivity
    field_simp
    ring
  rw [pair, unit, slope]
  ring

theorem slope_error (a r : ℝ) : slope a 1 - slope a r = a * (1 - r) / (2 * s a ^ 2) := by
  unfold slope
  ring

theorem slope_positive {a : ℝ} (ha : 0 < a) (r : ℝ) :
    0 < slope a r ↔ s a ^ 2 / 4 < r := by
  have hs := s_pos a
  rw [slope, mul_pos_iff_of_pos_left ha, sub_pos, lt_div_iff₀ (by positivity)]
  ring_nf

theorem half_numbers :
    s (1/2) = 5/4 ∧ s (1/2) ^ 2 / 4 = 25/64 ∧
    slope (1/2) 0 = -1/16 ∧ slope (1/2) (1/2) = 7/400 ∧
    slope (1/2) 1 = 39/400 ∧ slope (1/2) 1 - slope (1/2) 0 = 4/25 := by
  norm_num [slope, s]

end Circle

#print axioms Step.chain
#print axioms Step.open_command
#print axioms Step.closed_weight
#print axioms Step.omission
#print axioms Step.command_error
#print axioms Step.weight_error
#print axioms Circle.write_derivative
#print axioms Circle.path_identity
#print axioms Circle.full_product
#print axioms Circle.pair_slope
#print axioms Circle.slope_error
#print axioms Circle.slope_positive
#print axioms Circle.half_numbers

end
end AstraWriteWorth
