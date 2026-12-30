import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Two traces for the moving pilot. The balance is pathwise. All terms on
the right beyond d are centered given the history before shocks e, a.
-/

namespace PilotBalance
noncomputable section

def b (q : ℝ) := (1-q^2)/q
def f (q : ℝ) := (1-q^2)^2/q
def c (q : ℝ) := (1-q)^2/q
def energy (q w u : ℝ) := w^2 + b q*w*u

theorem balance (q w u e a R d : ℝ) (hq : 0 < q) :
    energy q (q*w-(1-q)*e+a) (q*u+w+e) - energy q w u +
      f q*(w+e)*u + c q*R =
    d + (a^2-d) - c q*(e^2-R) + (b q - 2*(1-q))*a*e +
      (2*q*w+b q*(q*u+w))*a +
      (-2*q*w*(1-q) + b q*(q*w-(1-q)*(q*u+w)) + f q*u)*e := by
  unfold energy b c f
  field_simp
  ring

theorem weight_variation (q t w u W V : ℝ) :
    W*energy q w u - V*energy t w u =
      (W-V)*w^2 + (W*b q - V*b t)*w*u := by
  unfold energy
  ring

theorem pilot_static (i : ℝ) (hi : 1 < i) :
    (1/i)^2/(1-1/i) = 1/(i*(i-1)) := by
  have hp : 0 < i := by linarith
  have h : 0 < 1-1/i := by
    apply sub_pos.mpr
    exact (div_lt_iff₀ hp).mpr (by linarith)
  have ht : 0 < i-1 := by linarith
  field_simp

theorem pilot_difference (k l : ℝ) (hk : k < 1) (hl : l < 1) :
    k^2/(1-k)-l^2/(1-l) = (k-l)*(k+l-k*l)/((1-k)*(1-l)) := by
  have a := sub_pos.mpr hk
  have b' := sub_pos.mpr hl
  field_simp
  ring

def risk (k r d : ℝ) := ((1-k)^2*d + k^2*r)/(k*(2-k))

theorem steady_price (k g r : ℝ) (hk : 0 < k) (hk' : k ≤ 1) (hg : g < 1) :
    risk k r (r*g^2/(1-g)) - r*g =
      (r+r*g^2/(1-g)+r*g)*(k-g)^2/(k*(2-k)) := by
  have h := sub_pos.mpr hg
  have ht : 0 < 2-k := by linarith
  unfold risk
  field_simp
  ring

def post (p x : ℝ) := p/(1+x^2*p)

theorem difference (p q x : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) :
    post p x - post q x = (p-q)/((1+x^2*p)*(1+x^2*q)) := by
  unfold post
  field_simp
  ring

theorem static_retention (p x V : ℝ) (hv : 0 < V) (hp : 1/V ≤ p) :
    (V+x^2)*(1-x^2*post p x) ≤ V := by
  have hp' : 0 < p := lt_of_lt_of_le (by positivity : 0 < 1/V) hp
  have h := (div_le_iff₀ hv).mp hp
  unfold post
  field_simp
  nlinarith [mul_le_mul_of_nonneg_left h (sq_nonneg x)]

end
end PilotBalance
