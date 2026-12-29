import LifeBlocks

/-!
# Charging forecast errors on two courses

The physical law K and the predictive law M are defined at every history.
The same critic F is read with both. Its error under K separates into the
defect already present under M and the change of the conditional prediction.

Let u be an amount still unresolved. Suppose each squared prediction change
is bounded by a local size v times the conditional mean fall in u. Then the
total change on any course costs at most the square root of the expected
sum of sizes times the expected fall over that course. This is a bound
on the forecast part only. No coverage of the other course is assumed.

For an atom of a coherent mixture one can take u to be negative log posterior
mass of the atom. Its mean fall is conditional KL, and Pinsker allows half
the squared range of pay plus the next claim as v. These probabilistic facts
are applications of the algebra below, not assumptions on a fitted network.
-/

namespace LifeBlocks
noncomputable section

variable {X A : Type*}

private lemma quad {e v k : ℝ} (hv : 0 ≤ v) (hk : 0 ≤ k) (he : e ^ 2 ≤ v*k) (t : ℝ) :
    2*t*e ≤ t^2*v + k := by
  rcases hv.eq_or_lt with rfl | h
  · rw [zero_mul] at he
    rw [sq_eq_zero_iff.mp (le_antisymm he (sq_nonneg _))]
    simpa using hk
  · apply le_of_mul_le_mul_left _ h
    nlinarith only [he, sq_nonneg (t*v - e)]

private lemma sq_of_quad {e v k : ℝ} (hv : 0 ≤ v)
    (h : ∀ t : ℝ, 2*t*e ≤ t^2*v + k) : e^2 ≤ v*k := by
  rcases hv.eq_or_lt with rfl | hpos
  · by_cases he : e = 0
    · simp [he]
    have bad := h ((k+1)/(2*e))
    rw [mul_zero, zero_add] at bad
    have cancel : 2*((k+1)/(2*e))*e = k+1 := by field_simp
    linarith
  · have ht := h (e/v)
    field_simp at ht
    linarith

variable (K M : Law X A) (p b : Course X A) (F : Chain X A)
    (v : ℕ → Row X A) (u : Level X)

/-- Purely local conditions on the two one-step laws. There is no
assumption about the size of the fitted critic's defect under M. -/
structure ForecastCost : Prop where
  size : ∀ n, 0 ≤ v n
  falls : ∀ x a, K.after u x a ≤ u x
  controls : ∀ n x a, (F.miss K (n+1) x a - F.miss M (n+1) x a)^2 ≤
    v (n+1) x a * (u x - K.after u x a)

theorem dual_forecast (h : ForecastCost K M F v u) (t : ℝ) (n : ℕ) :
    (2*t) • (tally K p (F.miss K) n - tally K p (F.miss M) n) ≤
      t^2 • tally K p v n + (u - atEnd K p u n) := by
  induction n with
  | zero => simp [tally, atEnd]
  | succ n ih =>
    have localCost :
        (2*t) • (F.miss K (n+1) - F.miss M (n+1)) ≤
        t^2 • v (n+1) + ((fun x _ => u x) - K.after u) := by
      intro x a
      exact quad (h.size (n+1) x a) (sub_nonneg.mpr (h.falls x a)) (h.controls n x a) t
    have one := p.mono localCost
    have later := p.mono (K.mono ih)
    simp only [map_smul, map_add, map_sub, p.level] at one later
    rw [tally, tally, tally, atEnd]
    simp only [add_sub_add_comm, smul_add]
    apply (add_le_add one later).trans
    exact le_of_eq (by abel)

/-- Use the amount actually resolved on this course. -/
theorem forecast_sq (h : ForecastCost K M F v u) (n : ℕ) (x : X) :
    (tally K p (F.miss K) n x - tally K p (F.miss M) n x)^2 ≤
      tally K p v n x * (u x - atEnd K p u n x) := by
  apply sq_of_quad (tally_nonneg K p h.size n x)
  intro t
  exact dual_forecast K M p F v u h t n x

def price (n : ℕ) (x : X) : ℝ :=
  Real.sqrt (tally K p v n x * (u x - atEnd K p u n x))

theorem forecast_abs (h : ForecastCost K M F v u) (n : ℕ) (x : X) :
    |tally K p (F.miss K) n x - tally K p (F.miss M) n x| ≤ price K p v u n x := by
  unfold price
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (forecast_sq K M p F v u h n x)

/-- Both courses have their own one-life budget. The gap and the
defect relative to the predictive law still appear on both paths.
All expectations outside the one-step prediction use the actual law K. -/
theorem two_courses (h : ForecastCost K M F v u) (n : ℕ) (x : X) :
    pay K b n x - pay K p n x ≤
      (tally K p F.gap n x - tally K b F.gap n x) +
      (tally K p (F.miss M) n x - tally K b (F.miss M) n x) +
      price K p v u n x + price K b v u n x := by
  have left := congrFun (telescope K p F n) x
  have right := congrFun (telescope K b F n) x
  simp only [Pi.add_apply, Pi.sub_apply] at left right
  have hp := (abs_le.mp (forecast_abs K M p F v u h n x)).2
  have hb := (abs_le.mp (forecast_abs K M b F v u h n x)).1
  linarith only [left, right, hp, hb]

end
end LifeBlocks

#print axioms LifeBlocks.dual_forecast
#print axioms LifeBlocks.forecast_sq
#print axioms LifeBlocks.two_courses
