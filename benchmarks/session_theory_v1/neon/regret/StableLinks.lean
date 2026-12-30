import SmallMemoryPay

/-! Finite algebra for fixed-law memory writes under moving labels. -/
namespace StableLinks
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

theorem weighted_boundary (g h : ℝ) (lo : 0.090 ≤ g) (hi : g ≤ 0.091)
    (solve : 0.03*h = 0.4-g) :
    0.9+(0.98*0.020-0.01)*h < 1 ∧
    1 < 0.9+(0.98*0.021-0.01)*h ∧
    1.30 < 0.9+(0.98*0.05-0.01)*h := by
  constructor
  · linarith
  constructor <;> linarith

/-- Reassigning both source and destination alters every affected
contribution. Here a contribution is one coordinate of the statistic. -/
theorem reassign (old new : I → ℝ) :
    (∑ i, old i) + ∑ i, (new i-old i) = ∑ i, new i := by
  rw [sum_sub_distrib]
  ring

/-- Two streams differing in an association beyond the old table
have the same pairs bracketing a common middle symbol. -/
theorem identical_words (f : ℕ → ℕ → ℝ) :
    f 0 1 + f 1 3 + f 3 5 + f 5 0 + f 0 2 + f 2 3 + f 3 4 + f 4 0 =
    f 0 1 + f 1 3 + f 3 4 + f 4 0 + f 0 2 + f 2 3 + f 3 5 + f 5 0 := by
  ring

theorem no_exact_split (n a : ℝ) :
    n/2 ≤ |a| ∨ n/2 ≤ |a-n| := by
  rcases le_total (n/2) a with h | h
  · exact Or.inl (h.trans (le_abs_self _))
  · exact Or.inr (le_trans (by linarith : n/2 ≤ -(a-n)) (neg_le_abs _))

theorem uninformative (p likelihood mean : ℝ) (pos : 0 < p) (hp : 0 < mean) :
    p*likelihood/mean = p ↔ likelihood = mean := by
  rw [div_eq_iff hp.ne']
  exact mul_right_inj' pos.ne'

/-- The affine map's error at the unvisited source is exactly
the same linear combination of errors as of the source rows. -/
theorem transport (a b x y z c : ℝ) (mix : z = (1-c)*x+c*y) :
    a+b*z-z = (1-c)*(a+b*x-x)+c*(a+b*y-y) := by
  rw [mix]
  ring

theorem affine384 (a b : ℝ) :
    a+b*0.9-0.9 =
    (10/3)*(a+b*0.34-0.34)-(7/3)*(a+b*0.1-0.1) := by
  ring

/-- On a fresh replacement and reported low, the competing law
cannot keep all these contexts closed. -/
theorem low_erase (g h phi : ℝ) (gain : 0.005 ≤ g)
    (pay : g+h = phi) (lip : 0 ≤ h → phi ≤ 0.005+0.97*h) :
    0.1+0.97*h ≤ 0.1 := by
  by_cases h0 : 0 ≤ h
  · linarith [lip h0]
  · linarith

theorem wrong_operator (g h l : ℝ) (lo : 0.07 ≤ g) (hi : g ≤ 0.08)
    (good : 0.03*h = 0.4-g) (bad : l < -3) :
    1 < g+0.5-0.98*l ∧ 1 < 0.9+0.97*h-0.98*l := by
  constructor <;> linarith

theorem bayes_step (a b old : ℝ) (pa : 0 ≤ a) :
    min (old+a) b = min (min old b + a) b := by
  rcases le_total old b with h | h
  · rw [min_eq_left h]
  · rw [min_eq_right h, min_eq_right (by linarith : b ≤ old+a),
      min_eq_right (by linarith : b ≤ b+a)]

theorem mean_gap (a b : ℝ) : a-min a b = max 0 (a-b) := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, max_eq_left (by linarith : a-b ≤ 0)]
    ring
  · rw [min_eq_right h, max_eq_right (by linarith : 0 ≤ a-b)]

/-- r is the square root of posterior odds, u the competing mass. -/
theorem odds (r u : ℝ) (pos : 0 ≤ r) (one : u ≤ 1) (od : u ≤ r^2) :
    u ≤ r := by
  rcases le_total r 1 with h | h
  · nlinarith only [od, mul_nonneg pos (sub_nonneg.mpr h)]
  · exact one.trans h

/-- w holds the old history affinities. Each row of x holds
the conditional affinities for the next block. -/
theorem block {J : Type*} [Fintype J] (w : I → ℝ) (x : I → J → ℝ)
    (r : ℝ) (pw : ∀ i, 0 ≤ w i) (cap : ∀ i, ∑ j, x i j ≤ r) :
    (∑ i, ∑ j, w i*x i j) ≤ (∑ i, w i)*r := by
  rw [sum_mul]
  refine sum_le_sum fun i _ => ?_
  rw [← mul_sum]
  exact mul_le_mul_of_nonneg_left (cap i) (pw i)

theorem update_error (v e eta : ℝ) (pos : 0 < eta) :
    (v+e)^2 ≤ (1+eta)*v^2+(1+1/eta)*e^2 := by
  field_simp
  linarith only [sq_nonneg (eta*v-e)]

/-- A tested column of the shared operator, in common coordinates. -/
theorem tested (w y x : I → ℝ) (a b v : ℝ)
    (rows : ∀ i, y i = a*x i+b) (mass : ∑ i, w i = 1)
    (mix : ∑ i, w i*x i = v) :
    ∑ i, w i*y i = a*v+b := by
  have each (i : I) : w i*y i = a*(w i*x i) + w i*b := by
    rw [rows i]
    ring
  simp only [each, sum_add_distrib, ← mul_sum, ← sum_mul, mass, mix]
  ring

end
end StableLinks
