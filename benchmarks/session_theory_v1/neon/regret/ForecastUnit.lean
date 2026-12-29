import MemoryBill

/-!
# Units of pay and the shift by one reach

The course includes the program's actual writes. Before each turn x is
the whole available history. The next history records the pay and retains
the previous one. The unit squared is the expected squared prediction
error of the true remaining return given x. No fitted critic enters it.

`one_row` is valid while the program learns. Only the corollary that
compares different lengths at the *same* starting time uses stationarity.
When the act supplies all new information, `news` is the mean squared
advantage. In other cases the landing or a hidden variable can add news.
-/

namespace ForecastUnit
noncomputable section
open Finset MemoryBill

variable {Ω X Y : Type*} [Fintype Ω]

def spread (p u : Ω → ℝ) (x : Ω → X) := cost p u (mean p u x)

def news (p u : Ω → ℝ) (x : Ω → X) (y : Ω → Y) :=
  cost p (mean p u y) (mean p u x)

variable {p : Ω → ℝ} {x : Ω → X} {y : Ω → Y} {r : Ω → ℝ}

/-- A pay already observed at the next cut adds no uncertainty there. -/
theorem observed (hp : ∀ i, 0 ≤ p i) (hr : visible y r) (u : Ω → ℝ) :
    spread p (r + u) y = spread p u y := by
  have h₁ : visible y (r + mean p u y) := by
    intro i j h
    simp only [Pi.add_apply, hr i j h, visible_mean p u y i j h]
  have h₂ : visible y (mean p (r + u) y - r) := by
    intro i j h
    simp only [Pi.sub_apply, hr i j h, visible_mean p (r + u) y i j h]
  have h₃ : cost p (r + u) (r + mean p u y) = spread p u y := by
    unfold spread cost
    exact sum_congr rfl fun i _ => by simp
  have h₄ : cost p u (mean p (r + u) y - r) = spread p (r + u) y := by
    unfold spread cost
    exact sum_congr rfl fun i _ => by simp only [Pi.sub_apply, Pi.add_apply]; ring
  rw [projection hp _ h₁] at h₃
  rw [projection hp _ h₂] at h₄
  unfold spread at *
  exact le_antisymm
    ((le_add_of_nonneg_right (cost_nonneg hp _ _)).trans_eq h₃)
    ((le_add_of_nonneg_right (cost_nonneg hp _ _)).trans_eq h₄)

/-- A current unit pays for the shorter successor and the innovation. -/
theorem one_row (hp : ∀ i, 0 ≤ p i) (hr : visible y r)
    (refines : ∀ i j, y i = y j → x i = x j) (u : Ω → ℝ) :
    spread p (r+u) x = spread p u y + news p (r+u) x y := by
  have hvis : visible y (mean p (r+u) x) :=
    fun i j h => visible_mean p (r+u) x i j (refines i j h)
  rw [← observed hp hr u]
  exact projection hp _ hvis

/-- Successive lengths telescope if the corresponding forecast errors
have the same second moment after shifting forward by one turn. -/
theorem sum_news (hp : ∀ i, 0 ≤ p i) (hr : visible y r)
    (refines : ∀ i j, y i = y j → x i = x j)
    (R U : ℕ → Ω → ℝ) (start : R 0 = 0)
    (pay : ∀ h, R (h+1) = r + U h)
    (stationary : ∀ h, spread p (U h) y = spread p (R h) x) (n : ℕ) :
    spread p (R n) x = ∑ h ∈ range n, news p (R (h+1)) x y := by
  induction n with
  | zero => simp [start, spread, cost, mean]
  | succ n ih =>
    rw [sum_range_succ, pay n, one_row hp hr refines, stationary n, ih]

theorem longer (hp : ∀ i, 0 ≤ p i) (hr : visible y r)
    (refines : ∀ i j, y i = y j → x i = x j) (u w : Ω → ℝ)
    (stationary : spread p u y = spread p w x) :
    spread p w x ≤ spread p (r+u) x := by
  rw [one_row hp hr refines, stationary]
  exact le_add_of_nonneg_right (cost_nonneg hp _ _)

/-- Conditional version for positive units. p is the law of the next row
given this row's information. v is the current squared unit and k the
next squared unit at one shorter reach. The tower law gives `covers`.
For a complex tangent direction apply this to both components. -/
theorem weighted_shift (hp : ∀ i, 0 ≤ p i) (k f : Ω → ℝ) {v : ℝ}
    (hk : ∀ i, 0 < k i) (hv : 0 < v) (covers : ∑ i, p i*k i ≤ v) :
    (∑ i, p i*f i)^2 / v ≤ ∑ i, p i * (f i^2 / k i) := by
  let m := (∑ i, p i*f i) / v
  have one (i : Ω) : 2*m*f i - m^2*k i ≤ f i^2 / k i := by
    rw [le_div_iff₀ (hk i)]
    nlinarith only [sq_nonneg (f i - m*k i)]
  calc
    _ = 2*m*(∑ i, p i*f i) - m^2*v := by unfold m; field_simp; ring
    _ ≤ 2*m*(∑ i, p i*f i) - m^2*(∑ i, p i*k i) :=
      sub_le_sub_left (mul_le_mul_of_nonneg_left covers (sq_nonneg _)) _
    _ = ∑ i, p i * (2*m*f i - m^2*k i) := by
      rw [mul_sum, mul_sum, ← sum_sub_distrib]
      exact sum_congr rfl fun _ _ => by ring
    _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (one i) (hp i)

/-- An exact constraint remains exact along successors of positive mass. -/
theorem zero_shift (hp : ∀ i, 0 ≤ p i) (k : Ω → ℝ)
    (hk : ∀ i, 0 ≤ k i) (covers : ∑ i, p i*k i ≤ 0) :
    ∀ i, 0 < p i → k i = 0 := by
  have hnn : ∀ i ∈ (univ : Finset Ω), 0 ≤ p i * k i :=
    fun i _ => mul_nonneg (hp i) (hk i)
  have he := sum_eq_zero_iff_of_nonneg hnn |>.mp (le_antisymm covers (sum_nonneg hnn))
  exact fun i hi => (mul_eq_zero.mp (he i (mem_univ i))).resolve_left hi.ne'

end
end ForecastUnit

#print axioms ForecastUnit.one_row
#print axioms ForecastUnit.sum_news
#print axioms ForecastUnit.longer
#print axioms ForecastUnit.weighted_shift
#print axioms ForecastUnit.zero_shift
