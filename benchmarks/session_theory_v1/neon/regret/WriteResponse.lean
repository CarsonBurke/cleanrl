import SmallMemoryPay

/-! A single write followed by a question. Algebra for the loss
when the retained state is allowed to be wrong. -/
namespace WriteResponse
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

theorem old_write (p : I → ℝ) (V : I → Bool → ℝ) (W : I → Bool)
    (pos : ∀ i, 0 ≤ p i) :
    (∑ i, p i * V i (W i)) ≤ ∑ i, p i * max (V i false) (V i true) := by
  apply sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (pos i)
  cases W i
  · exact le_max_left _ _
  · exact le_max_right _ _

def pay (s j q a : Bool) : ℝ :=
  (if a = s then 1 else -1) * (if j = q then 3 else 1)

def code (s j : Bool) := if j then !s else s

def respond (z q : Bool) := if q then !z else z

def writeValue (s j z : Bool) : ℝ :=
  (pay s j false (respond z false) + pay s j true (respond z true)) / 2

/-- Reassigning any raw input strictly hurts at the fixed reader. -/
theorem writer (s j z : Bool) :
    writeValue s j z = if z = code s j then 1 else -1 := by
  cases s <;> cases j <;> cases z <;> norm_num [writeValue, pay, code, respond]

/-- The two equally likely preimages of z are (z,false) and (!z,true).
Every occupied response is a strict optimum too. -/
theorem reader (z q a : Bool) :
    (pay z false q a + pay (!z) true q a) / 2 =
    if a = respond z q then 1 else -1 := by
  cases z <;> cases q <;> cases a <;> norm_num [pay, respond]

theorem better_code (s j : Bool) :
    (pay s j false s + pay s j true s) / 2 - writeValue s j (code s j) = 1 := by
  rw [writer, ite_eq_left rfl]
  cases j <;> norm_num [pay]

theorem best (s j q a : Bool) : pay s j q a ≤ pay s j q s := by
  cases s <;> cases j <;> cases q <;> cases a <;> norm_num [pay]

theorem hidden_error (s j q : Bool) :
    (pay s j q (respond (code s j) q) - 1)^2 = 4 := by
  cases s <;> cases j <;> cases q <;> norm_num [pay, code, respond]

/-- Aggregated residual bill including terminal and motion terms.
Fitted opportunity loss is zero for the issued greedy action. -/
theorem comparison (p q e c l : I → ℝ) (u v k b d : ℝ)
    (own : u = b + k + ∑ i, p i * (e i + c i))
    (refLaw : v = d + k + ∑ i, q i * (e i + c i - l i)) :
    v-u = d-b + ∑ i, ((q i-p i)*(e i+c i)-q i*l i) := by
  rw [own, refLaw]
  have each (i : I) : (q i-p i)*(e i+c i)-q i*l i =
      q i * (e i+c i-l i) - p i * (e i+c i) := by ring
  simp only [each, sum_sub_distrib]
  ring

/-- Dual form of the supported price. Optimizing the nonnegative
scale after summing gives the Cauchy bound. -/
theorem supported (p q u t : ℝ) (hp : 0 < p) :
    2*t*((q-p)*u) ≤ (q-p)^2 / p + t^2*(p*u^2) := by
  field_simp
  nlinarith only [sq_nonneg (q-p-t*p*u)]

theorem missing (q u D : ℝ) (hq : 0 ≤ q) (hu : u ≤ D) :
    (q-0)*u ≤ D*q := by
  rw [sub_zero, mul_comm D]
  exact mul_le_mul_of_nonneg_left hu hq

/-- r is the within-class approximation residual, v is the fitted
answer's distance from the projected answer. -/
theorem projection (p r v : I → ℝ)
    (normal : ∑ i, p i*r i*v i = 0) :
    (∑ i, p i*(r i+v i)^2) = (∑ i, p i*r i^2) + ∑ i, p i*v i^2 := by
  have each (i : I) : p i*(r i+v i)^2 =
      p i*r i^2 + p i*v i^2 + 2*(p i*r i*v i) := by ring
  simp only [each, sum_add_distrib, ← mul_sum, normal, mul_zero, add_zero]

/-- Along an uninterrupted suffix of passes only the denominator
of the fitted average changes. -/
theorem suffix (D b K k : ℝ) (hD : 0 < D) (hk : 0 ≤ k) :
    b-K/(D+k) = (D*(b-K/D)+k*b)/(D+k) := by
  have hp : 0 < D+k := by linarith
  field_simp
  ring

theorem closed (D b d k : ℝ) (hD : 0 < D) (hk : 0 ≤ k)
    (hd : d ≤ 0) (hb : b ≤ 0) :
    (D*d+k*b)/(D+k) ≤ 0 := by
  apply div_nonpos_of_nonpos_of_nonneg _ (add_nonneg hD.le hk)
  exact add_nonpos (mul_nonpos_of_nonneg_of_nonpos hD.le hd)
    (mul_nonpos_of_nonneg_of_nonpos hk hb)

def threshold (i s : ℝ) : ℝ :=
  0.5/(i+1) + (0.5-0.5/(i+2)) * ((0.48*(i+1)-2*s)/(i+3))

theorem bad_prefix :
    (0.48:ℝ) < 0.5 ∧
    0.48 < threshold 0 0 ∧ 0.24 < threshold 1 0.48 ∧
    0.16 < threshold 2 0.72 ∧ 0.12 < threshold 3 0.88 ∧
    0.10 < threshold 4 1 ∧ 0.10 < threshold 5 1.10 ∧
    0.10 < threshold 6 1.20 ∧ 0.10 < threshold 7 1.30 ∧
    (-0.0475:ℝ) + 2.25675/6.5 < 0.31 ∧
    (-0.0475:ℝ) + 2.25675/(6.5+50) < 0 := by
  norm_num [threshold]

/-- If U is closed in a coherent optimum then its gain is zero,
so passing in each known cell gives nonnegative relative worth.
Even the immediate mean then contradicts closure. -/
theorem no_coherent_lock (k m a b x y : ℝ) (pk : 0 < k) (pm : 0 < m)
    (pa : 0 ≤ a) (pb : 0 ≤ b) (hx : (1-k)*x ≤ x) (hy : (1-k)*y ≤ y) :
    0 < m + a*x + b*y := by
  have nx : 0 ≤ x := nonneg_of_mul_nonneg_right (by linarith only [hx] : 0 ≤ k*x) pk
  have ny : 0 ≤ y := nonneg_of_mul_nonneg_right (by linarith only [hy] : 0 ≤ k*y) pk
  linarith only [pm, mul_nonneg pa nx, mul_nonneg pb ny]

/-- Conditional loss at uniform prices for interior reference
thresholds. The forecast is held fixed before the price. -/
theorem threshold_price (w d : I → ℝ) (m f : ℝ)
    (mass : ∑ i, w i = 1) (center : ∑ i, w i*(d i-m) = 0) :
    (∑ i, w i*(d i-f)^2)/2 =
      (∑ i, w i*(d i-m)^2)/2 + (m-f)^2/2 := by
  have eq (i : I) : w i*(d i-f)^2 =
      w i*(d i-m)^2 + (w i*(d i-m))*(2*(m-f)) + w i*(m-f)^2 := by ring
  simp only [eq, sum_add_distrib, ← sum_mul, center, mass]
  ring

/-- The finite form of the information bound. The integration by
parts identity supplies the cross-moment lower bound. Take the
error to be zero outside the observed replacement event. -/
theorem information_price (p err score : I → ℝ) (c B : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hc : 0 ≤ c) (hB : 0 < B)
    (cross : c ≤ ∑ i, p i * err i * score i)
    (second : (∑ i, p i * (score i)^2) ≤ B) :
    c^2/(2*B) ≤ (∑ i, p i * (err i)^2)/2 := by
  have point (i : I) :
      (2*B*c)*(p i*err i*score i) ≤
      B^2*(p i*(err i)^2) + c^2*(p i*(score i)^2) := by
    linarith only [mul_nonneg (hp i) (sq_nonneg (B*err i - c*score i))]
  have avg := sum_le_sum (s := univ) (fun i _ => point i)
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at avg
  have bound : B*c^2 ≤ B*(B * (∑ i, p i*(err i)^2)) := by
    linarith only [avg, mul_le_mul_of_nonneg_left cross
      (by positivity : 0 ≤ 2*B*c), mul_le_mul_of_nonneg_left second (sq_nonneg c)]
  have r := le_of_mul_le_mul_left bound hB
  field_simp
  linarith only [r]

end
end WriteResponse
