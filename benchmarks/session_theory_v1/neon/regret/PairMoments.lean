import SelfBootstrapRegret

/-!
# What two readings fix about a third

At one place the hidden mean sign is fixed. Each reading is a fresh sign
conditional on that mean. The two-sign law sees the second moment, while
the return from staying after two good signs also sees the third.
-/

open Finset SelfBootstrapRegret

namespace PairMoments
noncomputable section

structure Law (Ω : Type*) where
  u : Ω → ℝ
  bound : ∀ i, u i ∈ Set.Icc (-1 : ℝ) 1

variable {Ω : Type*} [Fintype Ω]

def avg (b : Belief Ω) (f : Ω → ℝ) := ∑ i, b.p i * f i

def rho (b : Belief Ω) (d : Law Ω) := avg b fun i => (d.u i) ^ 2

def third (b : Belief Ω) (d : Law Ω) := avg b fun i => (d.u i) ^ 3

def p (d : Law Ω) (i : Ω) := (1 + d.u i) / 2

def r (d : Law Ω) (i : Ω) := -2 + 6 * d.u i

omit [Fintype Ω] in
theorem p_mem (d : Law Ω) (i : Ω) : p d i ∈ Set.Icc (0 : ℝ) 1 := by
  obtain ⟨hl, hu⟩ := d.bound i
  unfold p
  constructor <;> linarith

theorem rho_mem (b : Belief Ω) (d : Law Ω) : rho b d ∈ Set.Icc (0 : ℝ) 1 := by
  constructor
  · exact sum_nonneg fun i _ => mul_nonneg (b.nonneg i) (sq_nonneg _)
  · refine le_trans (b := ∑ i, b.p i) (sum_le_sum fun i _ => ?_) b.sum_one.le
    apply mul_le_of_le_one_right (b.nonneg i)
    nlinarith [mul_nonneg (sub_nonneg.mpr (d.bound i).2) (sub_nonneg.mpr (d.bound i).1)]

private theorem cubic (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0)
    (a₀ a₁ a₂ a₃ : ℝ) (f : Ω → ℝ)
    (hf : ∀ i, f i = a₀ + a₁ * d.u i + a₂ * d.u i ^ 2 + a₃ * d.u i ^ 3) :
    avg b f = a₀ + a₂ * rho b d + a₃ * third b d := by
  calc
    _ = ∑ i, (a₀ * b.p i + a₁ * (b.p i * d.u i) +
          a₂ * (b.p i * d.u i ^ 2) + a₃ * (b.p i * d.u i ^ 3)) := by
        exact sum_congr rfl fun i _ => by rw [hf]; ring
    _ = _ := by
        unfold avg at hz
        simp only [sum_add_distrib, ← mul_sum, b.sum_one, hz, mul_one, mul_zero, add_zero]
        rfl

/-- Try once, try again after a good sign, then stay for k more turns
after two good signs. The total horizon is k + 2. -/
theorem line (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0) (k : ℕ) :
    avg b (fun i => r d i + p d i * (r d i + p d i * ((k : ℝ) * r d i))) =
      -3 + 3 * rho b d + (k : ℝ) * (5 * rho b d - 1 + 3 * third b d) / 2 := by
  calc
    _ = (-3 - k / 2 : ℝ) + (3 + 5 * k / 2) * rho b d + (3 * k / 2) * third b d :=
      cubic b d hz _ (8 + k / 2) _ _ _ (by intro i; unfold p r; ring)
    _ = _ := by ring

def sign (a : Bool) : ℝ := if a then 1 else -1

def lik (d : Law Ω) (i : Ω) (a : Bool) : ℝ := if a then p d i else 1 - p d i

omit [Fintype Ω] in
theorem lik_eq (d : Law Ω) (i : Ω) (a : Bool) :
    lik d i a = (1 + sign a * d.u i) / 2 := by
  cases a <;> simp [lik, sign, p]
  ring

theorem single (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0) (a : Bool) :
    avg b (fun i => lik d i a) = 1 / 2 := by
  have he := cubic b d hz (1 / 2) (sign a / 2) 0 0 (fun i => lik d i a)
    (by intro i; rw [lik_eq]; ring)
  simpa using he

/-- The joint first-good and second-pay moment changes sign at ρ = 1/3. -/
theorem one_good (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0) :
    avg b (fun i => p d i * r d i) = 3 * rho b d - 1 := by
  have he := cubic b d hz (-1) 2 3 0 (fun i => p d i * r d i)
    (by intro i; unfold p r; ring)
  linarith

theorem pair (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0) (a c : Bool) :
    avg b (fun i => lik d i a * lik d i c) = (1 + sign a * sign c * rho b d) / 4 := by
  calc
    _ = 1 / 4 + (sign a * sign c / 4) * rho b d + 0 * third b d :=
      cubic b d hz _ ((sign a + sign c) / 4) _ _ _ (by
        intro i
        rw [lik_eq, lik_eq]
        ring)
    _ = _ := by ring

/-- Averaging (1 + u)(u − ρ)² gives the sharp lower bound. -/
theorem third_lower (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0) :
    -(rho b d) * (1 - rho b d) ≤ third b d := by
  let t := rho b d
  have h : 0 ≤ avg b (fun i => (1 + d.u i) * (d.u i - t) ^ 2) :=
    sum_nonneg fun i _ => mul_nonneg (b.nonneg i)
      (mul_nonneg (by linarith [(d.bound i).1]) (sq_nonneg _))
  rw [cubic b d hz (t ^ 2) (t ^ 2 - 2 * t) (1 - 2 * t) 1 _ (by intro i; ring)] at h
  unfold t at h
  linarith

theorem third_upper (b : Belief Ω) (d : Law Ω) (hz : avg b d.u = 0) :
    third b d ≤ rho b d * (1 - rho b d) := by
  let t := rho b d
  have h : 0 ≤ avg b (fun i => (1 - d.u i) * (d.u i + t) ^ 2) :=
    sum_nonneg fun i _ => mul_nonneg (b.nonneg i)
      (mul_nonneg (sub_nonneg.mpr (d.bound i).2) (sq_nonneg _))
  rw [cubic b d hz (t ^ 2) (2 * t - t ^ 2) (1 - 2 * t) (-1) _ (by intro i; ring)] at h
  unfold t at h
  linarith

def lowerBelief (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : Belief Bool where
  p i := if i then 1 / (1 + t) else t / (1 + t)
  nonneg i := by
    have := ht.1
    split <;> positivity
  sum_one := by
    have := ht.1
    rw [Fintype.sum_bool]
    simp only [↓reduceIte, Bool.false_eq_true]
    field_simp

def lowerLaw (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : Law Bool where
  u i := if i then t else -1
  bound i := by
    split
    · exact ⟨by linarith [ht.1], ht.2⟩
    · norm_num

theorem lower_moments (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    avg (lowerBelief t ht) (lowerLaw t ht).u = 0 ∧
    rho (lowerBelief t ht) (lowerLaw t ht) = t ∧
    third (lowerBelief t ht) (lowerLaw t ht) = -t * (1 - t) := by
  have := ht.1
  simp [rho, third, avg, lowerBelief, lowerLaw]
  refine ⟨?_, ?_, ?_⟩
  all_goals field_simp
  all_goals ring

theorem lower_nonpos (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) (h : t ≤ 1 / 3) (i : Bool) :
    r (lowerLaw t ht) i ≤ 0 := by
  cases i <;> simp [r, lowerLaw] <;> linarith

/-! ## Two bodies with the same ordered pairs -/

def fairBelief : Belief Bool where
  p _ := 1 / 2
  nonneg _ := by norm_num
  sum_one := by norm_num

def fairLaw : Law Bool where
  u i := if i then 1 / 2 else -1 / 2
  bound i := by cases i <;> norm_num

def skewBelief := lowerBelief (1 / 4) (by norm_num)

def skewLaw := lowerLaw (1 / 4) (by norm_num)

theorem fair_moments :
    avg fairBelief fairLaw.u = 0 ∧ rho fairBelief fairLaw = 1 / 4 ∧
    third fairBelief fairLaw = 0 := by
  norm_num [avg, rho, third, fairBelief, fairLaw]

theorem skew_moments :
    avg skewBelief skewLaw.u = 0 ∧ rho skewBelief skewLaw = 1 / 4 ∧
    third skewBelief skewLaw = -3 / 16 := by
  norm_num [avg, rho, third, skewBelief, skewLaw, lowerBelief, lowerLaw]

theorem same_pairs (a c : Bool) :
    avg fairBelief (fun i => lik fairLaw i a * lik fairLaw i c) =
    avg skewBelief (fun i => lik skewLaw i a * lik skewLaw i c) := by
  rw [pair _ _ fair_moments.1, pair _ _ skew_moments.1, fair_moments.2.1, skew_moments.2.1]

def afterTwo (b : Belief Ω) (d : Law Ω) : ℝ :=
  avg b (fun i => p d i ^ 2 * r d i) / avg b (fun i => p d i ^ 2)

theorem two_good_contrast :
    afterTwo fairBelief fairLaw = 2 / 5 ∧ afterTwo skewBelief skewLaw = -1 / 2 := by
  norm_num [afterTwo, avg, p, r, fairBelief, fairLaw, skewBelief, skewLaw, lowerBelief, lowerLaw]

#print axioms p_mem
#print axioms rho_mem
#print axioms line
#print axioms single
#print axioms one_good
#print axioms pair
#print axioms third_lower
#print axioms third_upper
#print axioms lower_moments
#print axioms lower_nonpos
#print axioms same_pairs
#print axioms two_good_contrast

end
end PairMoments
