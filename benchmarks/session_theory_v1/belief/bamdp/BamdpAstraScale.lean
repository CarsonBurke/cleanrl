import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Average-pay moment with a stationary arrival correction

An index is an entire realized transition (state, action, response). Both
the score X and the target Y may depend on this index. All conditional
statements are weak identities against arbitrary tests of the relevant
state. The correction b is propagated from incoming transitions in reverse
time. There is no assumption of independence between the score, next state
and reward. The scale corollary specializes Y to a scalar multiple of X.
-/
namespace BamdpAstraScale
noncomputable section
open Finset
variable {I Z : Type*} [Fintype I]

def E (p f : I → ℝ) := ∑ i, p i * f i

structure Law (I Z : Type*) [Fintype I] where
  p : I → ℝ
  x : I → Z
  y : I → Z
  positive : ∀ i, 0 ≤ p i
  mass : ∑ i, p i = 1
  stationary : ∀ k : Z → ℝ, E p (fun i => k (y i)) = E p (fun i => k (x i))

variable (L : Law I Z)

def residual (r Y : I → ℝ) (ρ : ℝ) (h : Z → ℝ) (i : I) :=
  r i - ρ + h (L.y i) - h (L.x i) - Y i

def moment (X r Y : I → ℝ) (b : Z → ℝ) (ρ : ℝ) (h : Z → ℝ) :=
  E L.p fun i => (X i + b (L.x i)) * residual L r Y ρ h i

structure Arrival (X : I → ℝ) (b : Z → ℝ) : Prop where
  localMean : ∀ k : Z → ℝ, E L.p (fun i => X i * k (L.x i)) = 0
  reverse : ∀ k : Z → ℝ,
    E L.p (fun i => (X i + b (L.x i)) * k (L.y i)) =
    E L.p (fun i => b (L.y i) * k (L.y i))
  center : E L.p (fun i => b (L.x i)) = 0

structure Correct (X r Y : I → ℝ) (ρ : ℝ) (h : Z → ℝ) : Prop where
  state : ∀ k : Z → ℝ, E L.p (fun i => k (L.x i) * residual L r Y ρ h i) = 0
  score : E L.p (fun i => X i * residual L r Y ρ h i) = 0

theorem E_add (p f g : I → ℝ) :
    E p (fun i => f i + g i) = E p f + E p g := by
  simp only [E,mul_add,sum_add_distrib]

theorem E_sub (p f g : I → ℝ) :
    E p (fun i => f i - g i) = E p f - E p g := by
  simp only [E,mul_sub,sum_sub_distrib]

theorem E_times (p f : I → ℝ) (c : ℝ) :
    E p (fun i => f i * c) = E p f * c := by
  simp only [E,sum_mul,mul_assoc]

theorem E_congr {p f g : I → ℝ} (he : ∀ i, f i = g i) : E p f = E p g :=
  congrArg (E p) (funext he)

variable {L} {X r Y : I → ℝ} {b h : Z → ℝ} {ρ : ℝ}

/-- The incoming correction annihilates all potential differences and
    constants under the stationary law. -/
theorem cancel (A : Arrival L X b) (k : Z → ℝ) (c : ℝ) :
    E L.p (fun i => (X i + b (L.x i)) * (k (L.y i) - k (L.x i) + c)) = 0 := by
  have hX : E L.p X = 0 := by simpa only [mul_one] using A.localMean (fun _ => 1)
  have hb := L.stationary (fun z => b z * k z)
  calc
    _ = E L.p (fun i => (X i+b (L.x i))*k (L.y i)) -
        (E L.p (fun i => X i*k (L.x i)) + E L.p (fun i => b (L.x i)*k (L.x i))) +
        (E L.p X + E L.p (fun i => b (L.x i))) * c := by
      rw [← E_add,← E_sub,← E_add,← E_times,← E_add]
      exact E_congr fun i => by ring
    _ = 0 := by rw [A.reverse, hb, A.localMean, hX, A.center]; ring

/-- Exact product of the arrival error and the error of the differential
    value and level. Every quantity is for the same base law. -/
theorem identity (A : Arrival L X b) (H : Correct L X r Y ρ h)
    (bhat v : Z → ℝ) (ρhat : ℝ) :
    moment L X r Y bhat ρhat v =
      E L.p (fun i => (bhat (L.x i)-b (L.x i)) *
        ((v (L.y i)-h (L.y i)) - (v (L.x i)-h (L.x i)) + (ρ-ρhat))) := by
  let D := fun i => (v (L.y i)-h (L.y i)) - (v (L.x i)-h (L.x i)) + (ρ-ρhat)
  have hz : E L.p (fun i => (X i+b (L.x i))*D i) = 0 :=
    cancel A (fun z => v z - h z) (ρ-ρhat)
  calc
    _ = E L.p (fun i => X i * residual L r Y ρ h i) +
        E L.p (fun i => bhat (L.x i) * residual L r Y ρ h i) +
        E L.p (fun i => (X i+b (L.x i))*D i) +
        E L.p (fun i => (bhat (L.x i)-b (L.x i))*D i) := by
      rw [← E_add,← E_add,← E_add]
      exact E_congr fun i => by unfold D residual; ring
    _ = _ := by rw [H.score,H.state,hz,zero_add,zero_add,zero_add]

/-- For Y = scale times X the derivative of the identifying equation
    is exactly the negative feature second moment. This is true even at
    a wrong estimate of the arrival density derivative. -/
theorem scale (A : Arrival L X b) {β : ℝ}
    (H : Correct L X r (fun i => β * X i) ρ h)
    (bhat v : Z → ℝ) (ρhat βhat : ℝ)
    (fit : moment L X r (fun i => βhat * X i) bhat ρhat v = 0) :
    (βhat-β) * E L.p (fun i => (X i)^2) =
      E L.p (fun i => (bhat (L.x i)-b (L.x i)) *
        ((v (L.y i)-h (L.y i)) - (v (L.x i)-h (L.x i)) + (ρ-ρhat))) := by
  rw [← identity A H bhat v ρhat]
  calc
    _ = moment L X r (fun i => β * X i) bhat ρhat v -
        moment L X r (fun i => βhat * X i) bhat ρhat v -
        E L.p (fun i => X i * bhat (L.x i)) * (βhat-β) := by
      unfold moment
      rw [mul_comm (βhat-β), ← E_times, ← E_sub, ← E_times, ← E_sub]
      exact E_congr fun _ => by unfold residual; ring
    _ = _ := by rw [fit, A.localMean, zero_mul,sub_zero,sub_zero]

/-- In a stationary law any telescoping addition leaves average reward
    unchanged. -/
theorem shaping (L : Law I Z) (r : I → ℝ) (k : Z → ℝ) :
    E L.p (fun i => r i + k (L.y i) - k (L.x i)) = E L.p r := by
  rw [E_sub,E_add,L.stationary,add_sub_cancel_right]

/-- Compensation of the fitted value preserves even the individual rows. -/
theorem shaped_row (L : Law I Z) (r Y : I → ℝ) (v k : Z → ℝ) (ρ : ℝ) (i : I) :
    residual L (fun j => r j + k (L.y j) - k (L.x j)) Y ρ (fun z => v z-k z) i =
    residual L r Y ρ v i := by
  unfold residual
  ring


namespace Signs

def sign : Bool → ℝ
  | false => -1
  | true => 1

/-- Independent state and action signs. The next state equals the action. -/
def law : Law (Bool × Bool) Bool where
  p := fun _ => 1/4
  x := Prod.fst
  y := Prod.snd
  positive := by intro i; norm_num
  mass := by simp only [Fintype.sum_prod_type, Fintype.sum_bool]; ring
  stationary := by
    intro k
    simp only [E,Fintype.sum_prod_type,Fintype.sum_bool]
    ring

def act (i : Bool × Bool) := sign i.2
def pay (i : Bool × Bool) := sign i.1

theorem arrival : Arrival law act sign := by
  constructor
  · intro k
    simp only [law,act,sign,E,Fintype.sum_prod_type,Fintype.sum_bool]
    ring
  · intro k
    simp only [law,act,sign,E,Fintype.sum_prod_type,Fintype.sum_bool]
    ring
  · simp only [law,sign,E,Fintype.sum_prod_type,Fintype.sum_bool]
    ring

theorem calibrated : Correct law act pay act 0 sign := by
  have h0 (i) : residual law pay act 0 sign i = 0 := by
    simp [residual,law,act,pay]
  constructor
  · intro k
    simp [E,h0]
  · simp [E,h0]

/-- A zero value estimate loses the entire scale if the arrival term
    is omitted. Restoring it recovers scale 1 with the very same estimate. -/
theorem missed (β : ℝ) :
    moment law act pay (fun i => β * act i) (fun _ => 0) 0 (fun _ => 0) = -β ∧
    moment law act pay (fun i => β * act i) sign 0 (fun _ => 0) = 1 - β := by
  simp only [moment,law,residual,act,pay,sign,E,Fintype.sum_prod_type,Fintype.sum_bool]
  constructor <;> ring

end Signs

#print axioms cancel
#print axioms identity
#print axioms scale
#print axioms shaping
#print axioms shaped_row
#print axioms Signs.arrival
#print axioms Signs.calibrated
#print axioms Signs.missed
end
end BamdpAstraScale
