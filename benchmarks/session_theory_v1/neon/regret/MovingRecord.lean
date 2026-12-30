import PayPrefix
import OwnWay

/-!
# The slope when the writer changes which records occur

The first part adds the likelihood derivative to the fixed-record identity.
The second part computes the two slopes in a one-use body. Signs and rotations
give a finite quadrature valid for every rotated starting angle. In particular
it integrates these quantities exactly on the uniform circle.
-/

open Finset PayPrefix

namespace MovingRecord
noncomputable section

/-- Charge the change in all suffix squares at the arrival of pay j.
Row indices in this file start at zero. -/
def increment (r q : ℕ → ℝ) (j : ℕ) : ℝ :=
  (q j)^2/2 - r j * (past q (j+1) - ∑ i ∈ range j, (i+1:ℝ)*r i)
    + (j+1:ℝ)*(r j)^2/2

theorem all_squares (r q : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ range n, (q i - payoff r n i)^2/2 =
      ∑ j ∈ range n, increment r q j := by
  calc
    _ = (∑ i ∈ range n, ((payoff r n i - q i)^2 - (payoff r n i)^2)/2)
      + (∑ i ∈ range n, (payoff r n i)^2)/2 := by
        rw [sum_div, ← sum_add_distrib]
        exact sum_congr rfl fun i _ => by ring
    _ = _ := by
      rw [score, energy, sum_div, ← sum_add_distrib]
      exact sum_congr rfl fun j _ => by unfold increment; ring

/-- The old credit. Both the read and the state on a fixed record can move. -/
def frozen (r q dq : ℕ → ℝ) (j : ℕ) : ℝ :=
  q j*dq j - r j * past dq (j+1)

theorem slope_on_record {q : ℝ → ℕ → ℝ} {dq : ℕ → ℝ} {x : ℝ}
    (hq : ∀ i, HasDerivAt (fun u => q u i) (dq i) x) (r : ℕ → ℝ) (j : ℕ) :
    HasDerivAt (fun u => increment r (q u) j) (frozen r (q x) dq j) x := by
  have hp : HasDerivAt (fun u => past (q u) (j+1)) (past dq (j+1)) x :=
    HasDerivAt.fun_sum fun i _ => hq i
  unfold increment frozen
  refine (((((hq j).pow 2).div_const 2).sub
    ((hp.sub_const _).const_mul (r j))).add_const _).congr_deriv ?_
  ring

section Prefix
variable {Ω : Type*} [Fintype Ω] {j : ℕ} {x : ℝ}

/-- Use Ω for histories through row j. The law factors into the unchanged
body factor m and the j+1 policy probabilities along that prefix. Sum this
formula over j, using each row's own prefix space. -/
theorem slope_on_prefix (m : Ω → ℝ) (π : Fin (j+1) → Ω → ℝ → ℝ)
    (z : Fin (j+1) → Ω → ℝ)
    (r : Ω → ℕ → ℝ) (q : Ω → ℝ → ℕ → ℝ) (dq : Ω → ℕ → ℝ)
    (hπ : ∀ i ω, HasDerivAt (π i ω) (z i ω * π i ω x) x)
    (hq : ∀ ω i, HasDerivAt (fun u => q ω u i) (dq ω i) x) :
    HasDerivAt
      (fun u => ∑ ω, OwnWay.chance m π ω u * increment (r ω) (q ω u) j)
      (∑ ω, OwnWay.chance m π ω x * (frozen (r ω) (q ω x) (dq ω) j +
        increment (r ω) (q ω x) j * ∑ i, z i ω)) x := by
  refine (HasDerivAt.fun_sum fun ω _ =>
    (OwnWay.chance_slope hπ ω).fun_mul (slope_on_record (hq ω) (r ω) j)).congr_deriv ?_
  exact sum_congr rfl fun ω _ => by ring

end Prefix

section OneUse

/-- X₂ = s w + c b, where w is retained and b is the perpendicular coordinate.
The act is w + z. For the smooth deterministic case take z = 0. -/
def pay (s c k w b z : ℝ) := (1 + w + z) * (s*w + c*b) - k * (w + z)

/-- (d,e) = (0,0), (1/2,0), (0,1) will give the best linear, affine and free reads. -/
def forecast (s k d e w : ℝ) := (s-k)*w + s*(d + e*w^2)

def err (s c k d e w b z : ℝ) := forecast s k d e w - pay s c k w b z

theorem invariant_residual (s c k d e w b : ℝ) :
    err s c k d e w b 0 = s*(d + (e-1)*w^2) - c*(1+w)*b := by
  unfold err forecast pay
  ring

def fair (f : ℝ → ℝ) (x : ℝ) := (f x + f (-x))/2

/-- At d=0, e=1 the residual is centered for each w, hence this is the
unrestricted optimum against any function of w. -/
theorem free_read (s c k w b z a : ℝ) :
    fair (fun v => fair (fun u => (a - pay s c k w v u)^2) z) b =
      (a - forecast s k 0 1 w)^2 +
        c^2*(1+w)^2*b^2 + z^2*((s*w - k)^2 + c^2*b^2) := by
  unfold fair pay forecast
  ring

/-- Along a fixed record, w changes at rate b. The act in the pay stays fixed. -/
def tangent (s c k d e w b : ℝ) := (s-k+2*s*e*w)*b + c*(w + d + e*w^2)

theorem forecast_slope {x s c w b : ℝ} {S W : ℝ → ℝ} (k d e : ℝ)
    (hs : S x = s) (hw : W x = w)
    (ds : HasDerivAt S c x) (dw : HasDerivAt W b x) :
    HasDerivAt (fun t => forecast (S t) k d e (W t)) (tangent s c k d e w b) x := by
  unfold forecast tangent
  refine (((ds.sub_const k).mul dw).add
    (ds.mul (((dw.pow 2).const_mul e).const_add d))).congr_deriv ?_
  simp only [Pi.pow_apply, hs, hw]
  ring

def signedMean (f : ℝ → ℝ → ℝ → ℝ) (w b z : ℝ) :=
  fair (fun a => fair (fun v => fair (fun u => f a v u) z) b) w

/-- After independent sign flips put x = w² and b² = 1−x. -/
def localLoss (s c k d e z x : ℝ) :=
  ((s*(d+(e-1)*x))^2 + c^2*(1+x)*(1-x) +
    z^2*(k^2 + s^2*x + c^2*(1-x)))/2

def localFrozen (s c k d e x : ℝ) :=
  s*c*(d+(e-1)*x)*(d+e*x) - c*(1-x)*(s-k+2*s*e*x)

theorem mean_pay (s c k w b z : ℝ) :
    signedMean (pay s c k) w b z = s*w^2 := by
  unfold signedMean fair pay
  ring

theorem mean_loss (s c k d e w b z : ℝ) (h : w^2+b^2 = 1) :
    signedMean (fun u v x => (err s c k d e u v x)^2 / 2) w b z =
      localLoss s c k d e z (w^2) := by
  have h0 (u : ℝ) :
      fair (fun v => fair (fun x => (err s c k d e u v x)^2 / 2) z) b =
        ((s*(d+(e-1)*u^2))^2 + c^2*(1+u)^2*b^2 +
          z^2*((s*u-k)^2+c^2*b^2))/2 := by
    unfold fair err pay forecast
    ring
  unfold signedMean
  rw [fair, h0, h0, show b^2 = 1 - w^2 by linarith]
  unfold localLoss
  ring

theorem mean_frozen (s c k d e w b z : ℝ) (h : w^2+b^2 = 1) :
    signedMean (fun u v x => err s c k d e u v x * tangent s c k d e u v) w b z =
      localFrozen s c k d e (w^2) := by
  have h0 (u : ℝ) :
      fair (fun v => fair (fun x =>
        err s c k d e u v x * tangent s c k d e u v) z) b =
        s*c*(d+(e-1)*u^2)*(u+d+e*u^2) -
          c*(1+u)*b^2*(s-k+2*s*e*u) := by
    unfold fair err tangent pay forecast
    ring
  unfold signedMean
  rw [fair, h0, h0, show b^2 = 1 - w^2 by linarith]
  unfold localFrozen
  ring

end OneUse

section Rotation

/-- Squared retained inputs at 0, π/2, π/4 and −π/4 are 1/2 ± p and
1/2 ± t with p=w²−1/2 and t=w b. This quadrature is exact at every
initial phase, so taking any uniform starting angle preserves the results. -/
def orbit (p t : ℝ) (f : ℝ → ℝ) :=
  (f (1/2+p) + f (1/2-p) + f (1/2+t) + f (1/2-t))/4

theorem rotate (w b : ℝ) (h : w^2 + b^2 = 1) :
    (w^2 - 1/2)^2 + (w*b)^2 = 1/4 ∧
    (w+b)^2/2 = 1/2 + w*b ∧ (w-b)^2/2 = 1/2 - w*b := by
  refine ⟨?_, ?_, ?_⟩
  · linear_combination w^2 * h
  · linear_combination h / 2
  · linear_combination h / 2

theorem earnings (p t s : ℝ) : orbit p t (fun x => s*x) = s/2 := by
  unfold orbit
  ring

theorem affine_error (s k a b p t : ℝ) (h : p^2+t^2 = 1/4) :
    orbit p t (fun x => (b - s*x)^2 + (a - (s-k))^2 * x) =
      (b - s/2)^2 + (a - (s-k))^2/2 + s^2/8 := by
  unfold orbit
  linear_combination s^2/2 * h

def cost (s c k d e z : ℝ) :=
  s^2*(d^2 + d*(e-1) + 3*(e-1)^2/8)/2 + 5*c^2/16 +
    z^2*(k^2+1/2)/2

def fixedSlope (s c k d e : ℝ) :=
  s*c*(d^2 + d*(2*e-1)/2 + 3*e*(e-1)/8) - c*((s-k)/2+s*e/4)

def actualSlope (s c d e : ℝ) :=
  s*c*(d^2 + d*(e-1) + 3*(e-1)^2/8 - 5/8)

theorem circle_loss (s c k d e z p t : ℝ) (h : p^2+t^2 = 1/4)
    (hs : s^2 + c^2 = 1) :
    orbit p t (localLoss s c k d e z) = cost s c k d e z := by
  unfold orbit localLoss cost
  linear_combination ((s^2*(e-1)^2-c^2)/4) * h + z^2/4 * hs

theorem circle_frozen (s c k d e p t : ℝ) (h : p^2+t^2 = 1/4) :
    orbit p t (localFrozen s c k d e) = fixedSlope s c k d e := by
  unfold orbit localFrozen fixedSlope
  linear_combination (s*c*e*(e+1)/2) * h

theorem circle_slope {x : ℝ} {S C : ℝ → ℝ}
    (ds : HasDerivAt S (C x) x) (dc : HasDerivAt C (-S x) x)
    (k d e z : ℝ) :
    HasDerivAt (fun u => cost (S u) (C u) k d e z)
      (actualSlope (S x) (C x) d e) x := by
  unfold cost actualSlope
  refine (((((ds.pow 2).mul_const _).div_const 2).add
    (((dc.pow 2).const_mul 5).div_const 16)).add_const _).congr_deriv ?_
  ring

/-- Changing the coefficient k of the expected-zero payment −k A shifts
every frozen gradient by k c/2. It does not affect the slope of true loss. -/
theorem shift (s c k d e : ℝ) :
    fixedSlope s c k d e - fixedSlope s c 0 d e = k*c/2 := by
  unfold fixedSlope
  ring

theorem opposite (s c : ℝ) (hs : 0 < s) (hs' : s ≤ 1) (hc : 0 < c) :
    (0 < fixedSlope s c 2 0 0 ∧ actualSlope s c 0 0 < 0) ∧
    (0 < fixedSlope s c 2 (1/2) 0 ∧ actualSlope s c (1/2) 0 < 0) ∧
    (0 < fixedSlope s c 2 0 1 ∧ actualSlope s c 0 1 < 0) := by
  have hsc := mul_pos hs hc
  have hle := mul_le_mul_of_nonneg_right hs' hc.le
  unfold fixedSlope actualSlope
  constructor
  · constructor <;> linarith
  constructor <;> constructor <;> linarith

end Rotation

section Bit

/-- Expectation at a sign of mean u. -/
def coin (u : ℝ) (f : ℝ → ℝ) := ((1+u)*f 1 + (1-u)*f (-1))/2

/-- With probability 1/3 the answer is the scene sign, and the candidate
bit equals it times a sign of mean a. Otherwise the paid sign is the
product of a sign of mean s from the old write and one of mean b from
the actuator. On this second kind the candidate bit is conditionally fair. -/
def replay (a s b x y : ℝ) :=
  coin a (fun r => fair (fun i => (x + y*(i*r) - i)^2/2) 1)/3 +
  2/3 * coin s (fun r => coin b (fun j => fair (fun i => (x + y*i - r*j)^2/2) 1))

def best (a s b : ℝ) := (1 - (a/3)^2 - (2*b*s/3)^2)/2

theorem refit (a s b x y : ℝ) :
    replay a s b x y = best a s b + ((x-2*b*s/3)^2 + (y-a/3)^2)/2 := by
  unfold replay coin fair best
  ring

/-- Exact population refitting on any old law always favors a=1 for a≥0. On the new law
s²=1−a², every a≠0 loses against a=0. -/
theorem wrong_bit (a s b : ℝ) (h : a^2+s^2 = 1) (hb : 1/2 < b) :
    best a s b - best 1 s b = s^2/18 ∧
    best a s b - best 0 1 b = (4*b^2-1)*a^2/18 ∧
    0 < (4*b^2-1)/18 := by
  unfold best
  refine ⟨?_, ?_, ?_⟩
  · linear_combination -h/18
  · linear_combination -(2*b^2/9)*h
  · nlinarith

/-- In the two-turn example both forecasts are already conditional means.
Charging the second act only for the second forecast gives the opposite sign. -/
theorem late_use (p : ℝ) (hp : 0 < p) (hp' : p < 1) :
    coin p (fun j => (1+j)^2/2 + (p-j)^2/2) = 1+p+(1-p^2)/2 ∧
    coin p (fun j => (p-j)^2/2) = (1-p^2)/2 ∧
    HasDerivAt (fun u => 1+u+(1-u^2)/2) (1-p) p ∧
    HasDerivAt (fun u => (1-u^2)/2) (-p) p ∧
    0 < 1-p ∧ -p < 0 := by
  have hd := ((((hasDerivAt_id' p).pow 2).const_sub 1).div_const 2)
  refine ⟨?_, ?_, ?_, ?_, by linarith, by linarith⟩
  · unfold coin; ring
  · unfold coin; ring
  · refine (((hasDerivAt_id' p).const_add 1).add hd).congr_deriv ?_
    ring
  · refine hd.congr_deriv ?_
    ring

end Bit

end
end MovingRecord

#print axioms MovingRecord.all_squares
#print axioms MovingRecord.slope_on_record
#print axioms MovingRecord.slope_on_prefix
#print axioms MovingRecord.invariant_residual
#print axioms MovingRecord.free_read
#print axioms MovingRecord.forecast_slope
#print axioms MovingRecord.mean_pay
#print axioms MovingRecord.mean_loss
#print axioms MovingRecord.mean_frozen
#print axioms MovingRecord.rotate
#print axioms MovingRecord.earnings
#print axioms MovingRecord.affine_error
#print axioms MovingRecord.circle_loss
#print axioms MovingRecord.circle_frozen
#print axioms MovingRecord.circle_slope
#print axioms MovingRecord.shift
#print axioms MovingRecord.opposite
#print axioms MovingRecord.refit
#print axioms MovingRecord.wrong_bit
#print axioms MovingRecord.late_use
