import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.LogDeriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# Credit along the agent's own way, and for a write that is still blank

Items 264 and 276 of REGRET_LINE.md, for finitely many whole records `ω` of one life. The chance of a record is the
product of the chances of its acts times a part `m ω` for the body, which no weight changes. `s j ω` is the score of act `j`:
its chance changes at rate `s j ω` times itself, the record held fixed.
1. The slope of pay in a weight is pay times the sum of scores; scores of later acts drop out.
2. Along one way `v` the best forecast `c v` made before the act has score (E v X)² / E v², so a slope cannot hide.
3. The mixed second slope in a writer's and a reader's weight, from the same records.
4. The blank writer and reader: first slopes nought, mixed slope one; with more blank gates it is nought.
Gaussian acts are not covered here; only the finite form is.
-/

namespace OwnWay
open Finset
noncomputable section

section Records
variable {Ω : Type*} [Fintype Ω] {T : ℕ}

/-- Chance of a record. -/
def chance (m : Ω → ℝ) (π : Fin T → Ω → ℝ → ℝ) (ω : Ω) (t : ℝ) : ℝ := m ω * ∏ j, π j ω t

/-- Mean pay. -/
def mean (m : Ω → ℝ) (π : Fin T → Ω → ℝ → ℝ) (R : Ω → ℝ) (t : ℝ) : ℝ := ∑ ω, chance m π ω t * R ω

variable {m : Ω → ℝ} {π : Fin T → Ω → ℝ → ℝ} {s : Fin T → Ω → ℝ} {R : Ω → ℝ} {t : ℝ}

omit [Fintype Ω] in
theorem chance_slope (h : ∀ j ω, HasDerivAt (π j ω) (s j ω * π j ω t) t) (ω : Ω) :
    HasDerivAt (chance m π ω) (chance m π ω t * ∑ j, s j ω) t := by
  have h1 := (HasDerivAt.fun_finsetProd (u := univ) (fun j _ => h j ω)).const_mul (m ω)
  refine h1.congr_deriv ?_
  unfold chance
  rw [mul_sum, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [← mul_prod_erase univ (fun j => π j ω t) (mem_univ j), smul_eq_mul]; ring

/-- Slope of pay in a lasting change of a weight. -/
theorem slope (h : ∀ j ω, HasDerivAt (π j ω) (s j ω * π j ω t) t) :
    HasDerivAt (mean m π R) (∑ ω, chance m π ω t * ((∑ j, s j ω) * R ω)) t := by
  unfold mean
  refine (HasDerivAt.fun_sum fun ω _ => (chance_slope h ω).mul_const (R ω)).congr_deriv ?_
  exact sum_congr rfl fun ω _ => by ring

/-- Mixed slope: `a j ω` is the score of the first weight as the second moves, `b j ω` that of the second,
`ab j ω` the rate at which the first score changes with the second weight. -/
theorem mixed {a : Fin T → Ω → ℝ → ℝ} {b ab : Fin T → Ω → ℝ}
    (hb : ∀ j ω, HasDerivAt (π j ω) (b j ω * π j ω t) t)
    (ha : ∀ j ω, HasDerivAt (a j ω) (ab j ω) t) :
    HasDerivAt (fun t => ∑ ω, chance m π ω t * ((∑ j, a j ω t) * R ω))
      (∑ ω, chance m π ω t * (((∑ j, a j ω t) * (∑ j, b j ω) + ∑ j, ab j ω) * R ω)) t := by
  refine (HasDerivAt.fun_sum fun ω _ => (chance_slope hb ω).fun_mul
    ((HasDerivAt.fun_sum fun j _ => ha j ω).mul_const (R ω))).congr_deriv ?_
  exact sum_congr rfl fun ω _ => by ring

end Records

/-- Pay already earned at history `h` takes no credit from the score of an act still to come. -/
theorem later_score_drops {H A : Type*} [Fintype H] [Fintype A] (p : H → ℝ) (π s : H → A → ℝ)
    (r : H → ℝ) (h0 : ∀ h, ∑ a, π h a * s h a = 0) :
    ∑ h, ∑ a, p h * π h a * (s h a * r h) = 0 := by
  refine sum_eq_zero fun h _ => ?_
  calc ∑ a, p h * π h a * (s h a * r h) = p h * r h * ∑ a, π h a * s h a := by
        rw [mul_sum]; exact sum_congr rfl fun a _ => by ring
    _ = 0 := by rw [h0, mul_zero]

section Best
variable {Ω : Type*} [Fintype Ω] (p v X : Ω → ℝ)

/-- Score of the forecast `c v` of the mark `X`. -/
def grade (c : ℝ) : ℝ := ∑ ω, p ω * (2 * (c * v ω) * X ω - (c * v ω) ^ 2)

theorem grade_eq (c : ℝ) :
    grade p v X c = 2 * c * ∑ ω, p ω * (v ω * X ω) - c ^ 2 * ∑ ω, p ω * v ω ^ 2 := by
  unfold grade; rw [mul_sum, mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl fun ω _ => by ring

theorem grade_le (hI : 0 < ∑ ω, p ω * v ω ^ 2) (c : ℝ) :
    grade p v X c ≤ (∑ ω, p ω * (v ω * X ω)) ^ 2 / ∑ ω, p ω * v ω ^ 2 := by
  rw [grade_eq, le_div_iff₀ hI]
  nlinarith [sq_nonneg (c * (∑ ω, p ω * v ω ^ 2) - ∑ ω, p ω * (v ω * X ω))]

theorem grade_reached (hI : 0 < ∑ ω, p ω * v ω ^ 2) :
    grade p v X ((∑ ω, p ω * (v ω * X ω)) / ∑ ω, p ω * v ω ^ 2)
      = (∑ ω, p ω * (v ω * X ω)) ^ 2 / ∑ ω, p ω * v ω ^ 2 := by
  rw [grade_eq]; field_simp; ring

end Best

section Blank

/-- Pay when a fair sign `X` is written as `f X`, read as the act `b f X` plus luck of variance `w`, and act `A` pays
`A X - A²/2`. The mean needs only that the luck has mean nought and variance `w`. -/
def blank (w b f : ℝ) : ℝ := b * f - (b * f) ^ 2 / 2 - w / 2

/-- The formula is the mean over the sign and a two-point luck of that size. -/
theorem blank_eq (σ b f : ℝ) :
    (∑ x : Bool, ∑ z : Bool, let X := if x then (1 : ℝ) else -1; let Z := if z then (1 : ℝ) else -1
      let A := b * f * X + σ * Z; A * X - A ^ 2 / 2) / 4 = blank (σ ^ 2) b f := by
  simp [blank]; ring

theorem slope_reader (w b f : ℝ) : HasDerivAt (fun b => blank w b f) (f - b * f ^ 2) b := by
  unfold blank
  have h := (hasDerivAt_id b).mul_const f
  refine ((h.sub ((h.pow 2).div_const 2)).sub_const (w / 2)).congr_deriv ?_
  simp; ring

theorem slope_writer (w b f : ℝ) : HasDerivAt (fun f => blank w b f) (b - f * b ^ 2) f := by
  have h := slope_reader w f b
  have e : (fun f => blank w b f) = fun f => blank w f b := by funext x; unfold blank; ring
  rw [e]; exact h

/-- Both weights blank: neither slope shows anything. -/
theorem blank_flat (w : ℝ) :
    HasDerivAt (fun b => blank w b 0) 0 0 ∧ HasDerivAt (fun f => blank w 0 f) 0 0 := by
  constructor
  · simpa using slope_reader w 0 0
  · simpa using slope_writer w 0 0

/-- The reader's slope at a blank reader grows at rate one with the writer. -/
theorem blank_mixed (w : ℝ) :
    HasDerivAt (fun f => deriv (fun b => blank w b f) 0) 1 0 := by
  have e : (fun f => deriv (fun b => blank w b f) 0) = fun f => f := by
    funext f; rw [(slope_reader w 0 f).deriv]; ring
  rw [e]; exact hasDerivAt_id 0

/-- With `n + 2` blank gates before the reader even the mixed slope is nought. -/
theorem gates_mixed (w : ℝ) (n : ℕ) :
    HasDerivAt (fun f => deriv (fun b => blank w b (f ^ (n + 2))) 0) 0 0 := by
  have e : (fun f => deriv (fun b => blank w b (f ^ (n + 2))) 0) = fun f => f ^ (n + 2) := by
    funext f; rw [(slope_reader w 0 _).deriv]; ring
  rw [e]; simpa using hasDerivAt_pow (n + 2) (0 : ℝ)

end Blank
end
end OwnWay
