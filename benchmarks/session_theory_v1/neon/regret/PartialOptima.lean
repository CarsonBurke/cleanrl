import SmallMemoryPay
import Mathlib.Algebra.Order.Archimedean.Real.Basic

/-!
Partial optimizers of a prior-plus-loss objective on a fixed paid row,
an obstruction for projected policy evaluation, and the price of birth.
-/
namespace PartialOptima
noncomputable section

/-- If every posterior center x still minimizes its quadratic plus
the same function g, g has a quadratic modulus in both directions. -/
theorem posterior_flat (g : ℝ → ℝ) (c : ℝ)
    (opt : ∀ x y, g x ≤ c * (y-x)^2 + g y) (u v : ℝ) :
    g u = g v := by
  have bound (n : ℕ) (x y : ℝ) :
      ((n:ℝ)+1)*(g x-g y) ≤ c*(y-x)^2 := by
    induction n generalizing x y with
    | zero =>
      push_cast
      linarith only [opt x y]
    | succ n ih =>
      have left := ih x ((x+y)/2)
      have right := ih ((x+y)/2) y
      rw [Nat.cast_succ]
      by_cases h : 0 ≤ g x-g y
      · have hn : 0 ≤ (n:ℝ) := Nat.cast_nonneg n
        linarith only [left, right, mul_nonneg hn h]
      · linarith only [left, right, h, ih x y]
  have le (x y : ℝ) : g x ≤ g y := by
    by_contra! h
    obtain ⟨n,hn⟩ := exists_nat_gt (c*(y-x)^2/(g x-g y))
    linarith only [bound n x y, h, (div_lt_iff₀ (sub_pos.mpr h)).mp hn]
  exact le_antisymm (le u v) (le v u)

/-- For a tail containing two precisions, the two KL orientations
give different optima except when the two precisions agree. -/
theorem projection_gap (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    (a+b)/2 - 2*a*b/(a+b) = (a-b)^2/(2*(a+b)) := by
  have hp := add_pos ha hb
  field_simp
  ring

/-- A shared mean incurs a between-conditional-means contribution. -/
theorem pooled (p u v a b : ℝ) :
    p*(a+(u-(p*u+(1-p)*v))^2) + (1-p)*(b+(v-(p*u+(1-p)*v))^2) =
      p*a+(1-p)*b+p*(1-p)*(u-v)^2 := by ring

/-- p is the chance of the paid landing, the other landing has
chance 1/4. Both return to the choice on the next turn. -/
def fit (sign p : ℝ) : ℝ :=
  (sign*2*p/(p+1/4) + sign*p)/(1+p+1/4)

def change (sign h : ℝ) : ℝ := (h-sign)/2

theorem projected_rows (s p : ℝ) (hp : 0 < p) :
    fit s p * (1+p+1/4) = s*2*p/(p+1/4) + s*p := by
  exact div_mul_cancel₀ _ (by linarith : 1+p+1/4 ≠ 0)

theorem two_signs :
    fit 1 (1/4) = 5/6 ∧ fit 1 (3/4) = 9/8 ∧
    change 1 (fit 1 (1/4)) < 0 ∧ 0 < change 1 (fit 1 (3/4)) ∧
    0 < change (-1) (fit (-1) (1/4)) ∧ change (-1) (fit (-1) (3/4)) < 0 := by
  norm_num [fit, change]

/-- h minimization needs the diagonal entries smaller in each column.
The actor either minimizes on reversed responses or maximizes on
matching responses. Both lead to the same strict cycle. -/
theorem impossible_table (aa ab ba bb : ℝ)
    (fitA : aa < ba) (fitB : bb < ab)
    (atA : ab < aa) (atB : ba < bb) : False := by
  linarith

/-- Probability q of ever departing. On the persistent body,
delay is the mean number of lost continuation turns on departure. -/
theorem reversible (n q delay : ℝ) :
    (n-2)/2 - ((n-2)*q-delay)/2 =
      (n-2)/2*(1-q) + delay/2 := by ring

/-- Two signed rates u and v under two priors. H is the number
of available turns after a departure at birth, w the number used
after a departure, zero if none. -/
theorem persistent (u v c H w q : ℝ) :
    let A := H*u-c
    let B := c-H*v
    B*(A-(w*u-c*q)) + A*(c*q-w*v) = A*B + c*(u-v)*(H*q-w) := by
  dsimp
  ring

theorem trade (A B good bad q : ℝ) (hA : 0 < A) (hB : 0 < B)
    (hg : A*(1-q) ≤ good) (hb : B*q ≤ bad) :
    A*B ≤ B*good + A*bad := by
  linarith only [mul_le_mul_of_nonneg_left hg hB.le, mul_le_mul_of_nonneg_left hb hA.le]

theorem minimax (A B good bad : ℝ) (hA : 0 < A) (hB : 0 < B)
    (floor : A*B ≤ B*good + A*bad) :
    A*B/(A+B) ≤ max good bad := by
  apply (div_le_iff₀ (add_pos hA hB)).mpr
  linarith only [floor, mul_le_mul_of_nonneg_left (le_max_left good bad) hB.le,
    mul_le_mul_of_nonneg_left (le_max_right good bad) hA.le]

/-- Opposite sign of the variance correction relative to the untouched
background in the two-scale example. -/
theorem excess :
    (3:ℝ)/4 + 1/2 * (1-1/2) * (5/4-15/4)^2 = 37/16 ∧
    (37:ℝ)/16 > (1+3)/2 ∧ (3:ℝ)/4 < (1+3)/2 := by norm_num

/-- Conditional value of a common departure time with disclosure. -/
theorem mixed (p n : ℝ) :
    p*((n-2)/2) + (1-p)*(-1/2) = (p*(n-1)-1)/2 := by ring

/-- The normalized price is at least the overlap of the two birth laws.
The input regrets are conditional on each possible birth signal. -/
theorem overlap {I : Type*} [Fintype I] (a b x y : I → ℝ)
    (pa : ∀ i, 0 ≤ a i) (pb : ∀ i, 0 ≤ b i)
    (px : ∀ i, 0 ≤ x i) (py : ∀ i, 0 ≤ y i)
    (localBound : ∀ i, 1 ≤ x i + y i) :
    (∑ i, min (a i) (b i)) ≤ (∑ i, a i*x i) + ∑ i, b i*y i := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  have h := mul_le_mul_of_nonneg_left (localBound i) (le_min (pa i) (pb i))
  rw [mul_one, mul_add] at h
  exact h.trans (add_le_add (mul_le_mul_of_nonneg_right (min_le_left _ _) (px i))
    (mul_le_mul_of_nonneg_right (min_le_right _ _) (py i)))

end
end PartialOptima
