import Mathlib.Tactic

/-!
# Total variation of a finite-state martingale

Two independent copies can only increase their expected absolute distance.
When they meet, advancing just one copy pays for its full expected movement.
This gives a bound weighted by the square of the current state mass. Ordinary
second moments give a second bound with one power of the mass. Together they
bound the sum of expected absolute increments even with a free external clock.
-/

namespace FiniteTester
open Finset
noncomputable section

/-- A different transition table is allowed at every age. Only the terminal
reading is required to lie in the unit interval. -/
structure Process (S : Type*) [Fintype S] (n : ℕ) where
  mass : ℕ → S → ℝ
  prob : ℕ → S → S → ℝ
  value : ℕ → S → ℝ
  init_nn : ∀ i, 0 ≤ mass 0 i
  init_sum : ∑ i, mass 0 i = 1
  prob_nn : ∀ t < n, ∀ i j, 0 ≤ prob t i j
  prob_sum : ∀ t < n, ∀ i, ∑ j, prob t i j = 1
  forward : ∀ t < n, ∀ j, mass (t+1) j = ∑ i, mass t i * prob t i j
  martingale : ∀ t < n, ∀ i, ∑ j, prob t i j * value (t+1) j = value t i
  terminal : ∀ i, value n i ∈ Set.Icc (0 : ℝ) 1

namespace Process
variable {S : Type*} [Fintype S] {n : ℕ} (C : Process S n) {t : ℕ}

/-- Conditional expected absolute increment from state i at time t. -/
def c (t : ℕ) (i : S) : ℝ :=
  ∑ j, C.prob t i j * |C.value (t+1) j - C.value t i|

lemma c_nn (ht : t < n) (i : S) : 0 ≤ C.c t i :=
  sum_nonneg fun j _ => mul_nonneg (C.prob_nn t ht i j) (abs_nonneg _)

lemma mass_nn (ht : t ≤ n) (i : S) : 0 ≤ C.mass t i := by
  induction t generalizing i with
  | zero => exact C.init_nn i
  | succ t ih =>
    rw [C.forward t ht]
    exact sum_nonneg fun j _ => mul_nonneg (ih (Nat.le_of_succ_le ht) j) (C.prob_nn t ht j i)

lemma next_avg (ht : t < n) (f : S → ℝ) :
    ∑ j, C.mass (t+1) j * f j = ∑ i, C.mass t i * ∑ j, C.prob t i j * f j := by
  simp only [C.forward t ht, sum_mul, mul_sum, mul_assoc]
  rw [sum_comm]

lemma mass_sum (ht : t ≤ n) : ∑ i, C.mass t i = 1 := by
  induction t with
  | zero => exact C.init_sum
  | succ t ih =>
    have he := C.next_avg (t := t) ht (fun _ => 1)
    simpa only [mul_one, C.prob_sum t ht, ih (Nat.le_of_succ_le ht)] using he

/-! ## The meeting bound -/

private def scatter (t : ℕ) (y : ℝ) := ∑ i, C.mass t i * |C.value t i - y|

def distance (t : ℕ) := ∑ i, C.mass t i * C.scatter t (C.value t i)

private lemma row_abs (ht : t < n) (i : S) (y : ℝ) :
    |C.value t i - y| ≤ ∑ j, C.prob t i j * |C.value (t+1) j - y| := by
  have h := abs_sum_le_sum_abs (fun j => C.prob t i j * (C.value (t+1) j - y)) univ
  simp_rw [abs_mul, abs_of_nonneg (C.prob_nn t ht i _)] at h
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, C.prob_sum t ht i, one_mul,
    C.martingale t ht i] at h
  exact h

private lemma scatter_incr (ht : t < n) (y : ℝ) : C.scatter t y ≤ C.scatter (t+1) y := by
  unfold scatter
  rw [C.next_avg ht]
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (C.row_abs ht i y) (C.mass_nn ht.le i)

/-- For the center at i retain the entire contribution from the row at i. -/
private lemma scatter_meet (ht : t < n) (i : S) :
    C.mass t i * C.c t i ≤ C.scatter (t+1) (C.value t i) - C.scatter t (C.value t i) := by
  unfold scatter
  rw [C.next_avg ht, ← sum_sub_distrib]
  have hn (j : S) (_ : j ∈ univ) :
      0 ≤ C.mass t j * (∑ l, C.prob t j l * |C.value (t+1) l - C.value t i|) -
        C.mass t j * |C.value t j - C.value t i| :=
    sub_nonneg.mpr (mul_le_mul_of_nonneg_left (C.row_abs ht j _) (C.mass_nn ht.le j))
  simpa only [sub_self, abs_zero, mul_zero, sub_zero, c] using single_le_sum hn (mem_univ i)

private lemma scatter_swap (s t : ℕ) :
    ∑ i, C.mass s i * C.scatter t (C.value s i) =
      ∑ j, C.mass t j * C.scatter s (C.value t j) := by
  simp only [scatter, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  rw [abs_sub_comm, mul_left_comm]

theorem meeting_step (ht : t < n) :
    ∑ i, C.mass t i ^ 2 * C.c t i ≤ C.distance (t+1) - C.distance t := by
  calc
    _ ≤ ∑ i, C.mass t i * (C.scatter (t+1) (C.value t i) - C.scatter t (C.value t i)) := by
      refine sum_le_sum fun i _ => ?_
      rw [sq, mul_assoc]
      exact mul_le_mul_of_nonneg_left (C.scatter_meet ht i) (C.mass_nn ht.le i)
    _ ≤ _ := by
      simp only [mul_sub, sum_sub_distrib]
      rw [C.scatter_swap t (t+1)]
      exact sub_le_sub (sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (C.scatter_incr ht _) (C.mass_nn ht j)) le_rfl

private lemma telescope (a b : ℕ → ℝ) (ha : ∀ t < n, a t ≤ b (t+1) - b t)
    (h0 : 0 ≤ b 0) (hn : b n ≤ 1) : ∑ t ∈ range n, a t ≤ 1 := by
  refine (sum_le_sum (s := range n) fun t ht => ha t (mem_range.mp ht)).trans ?_
  rw [sum_range_sub]
  exact (sub_le_self _ h0).trans hn

theorem meeting_bound : ∑ t ∈ range n, ∑ i, C.mass t i ^ 2 * C.c t i ≤ 1 := by
  refine telescope _ C.distance (fun _ ht => C.meeting_step ht) ?_ ?_
  · exact sum_nonneg fun i _ => mul_nonneg (C.init_nn i)
      (sum_nonneg fun j _ => mul_nonneg (C.init_nn j) (abs_nonneg _))
  · refine le_trans (b := ∑ i, C.mass n i) ?_ (C.mass_sum le_rfl).le
    refine sum_le_sum fun i _ => mul_le_of_le_one_right (C.mass_nn le_rfl i) ?_
    refine le_trans (b := ∑ j, C.mass n j) ?_ (C.mass_sum le_rfl).le
    refine sum_le_sum fun j _ => mul_le_of_le_one_right (C.mass_nn le_rfl j) ?_
    obtain ⟨hi, hi'⟩ := C.terminal i
    obtain ⟨hj, hj'⟩ := C.terminal j
    rw [abs_sub_le_iff]
    constructor <;> linarith

/-! ## The second moment bound -/

def second (t : ℕ) := ∑ i, C.mass t i * C.value t i ^ 2

private lemma row_square (ht : t < n) (i : S) :
    C.c t i ^ 2 ≤ (∑ j, C.prob t i j * C.value (t+1) j ^ 2) - C.value t i ^ 2 := by
  have h := sum_mul_sq_le_sq_mul_sq univ (fun j => Real.sqrt (C.prob t i j))
    (fun j => Real.sqrt (C.prob t i j) * |C.value (t+1) j - C.value t i|)
  simp_rw [← mul_assoc, Real.mul_self_sqrt (C.prob_nn t ht i _), mul_pow,
    Real.sq_sqrt (C.prob_nn t ht i _), C.prob_sum t ht i, one_mul, sq_abs] at h
  refine h.trans (le_of_eq ?_)
  calc
    _ = ∑ j, (C.prob t i j * C.value (t+1) j ^ 2 -
          C.prob t i j * C.value (t+1) j * (2 * C.value t i) +
          C.prob t i j * C.value t i ^ 2) := sum_congr rfl fun j _ => by ring
    _ = _ := by
      rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul,
        C.martingale t ht i, C.prob_sum t ht i]
      ring

theorem second_step (ht : t < n) :
    ∑ i, C.mass t i * C.c t i ^ 2 ≤ C.second (t+1) - C.second t := by
  unfold second
  rw [C.next_avg ht, ← sum_sub_distrib]
  refine sum_le_sum fun i _ => ?_
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (C.row_square ht i) (C.mass_nn ht.le i)

theorem second_bound : ∑ t ∈ range n, ∑ i, C.mass t i * C.c t i ^ 2 ≤ 1 := by
  refine telescope _ C.second (fun _ ht => C.second_step ht) ?_ ?_
  · exact sum_nonneg fun i _ => mul_nonneg (C.init_nn i) (sq_nonneg _)
  · refine le_trans (b := ∑ i, C.mass n i) ?_ (C.mass_sum le_rfl).le
    refine sum_le_sum fun i _ => mul_le_of_le_one_right (C.mass_nn le_rfl i) ?_
    obtain ⟨hi, hi'⟩ := C.terminal i
    nlinarith

/-! ## Three-factor Hölder, using the two unit bounds -/

/-- Arithmetic-geometric mean for the three quantities a²b, ab² and z³. -/
private lemma young {a b z : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hz : 0 ≤ z) :
    3 * z * (a * b) ≤ a ^ 2 * b + a * b ^ 2 + z ^ 3 := by
  let y := Real.sqrt (a * b)
  have hy : y ^ 2 = a * b := Real.sq_sqrt (mul_nonneg ha hb)
  have ham : 2 * y ≤ a + b :=
    le_of_sq_le_sq (by nlinarith [sq_nonneg (a - b)]) (by positivity)
  calc
    _ = 3 * z * y ^ 2 := by rw [hy]
    _ ≤ 2 * y ^ 3 + z ^ 3 := by
      have h := mul_nonneg (sq_nonneg (y - z)) (by positivity : 0 ≤ 2 * y + z)
      linarith only [h]
    _ ≤ _ := by
      rw [pow_succ y 2, hy]
      linarith only [mul_le_mul_of_nonneg_right ham (mul_nonneg ha hb)]

private lemma scaled_bound (z : ℝ) (hz : 0 ≤ z) :
    3 * z * (∑ t ∈ range n, ∑ i, C.mass t i * C.c t i) ≤
      2 + (n : ℝ) * Fintype.card S * z ^ 3 := by
  calc
    _ ≤ ∑ t ∈ range n, ∑ i,
        (C.mass t i ^ 2 * C.c t i + C.mass t i * C.c t i ^ 2 + z ^ 3) := by
      simp only [mul_sum]
      refine sum_le_sum fun t ht => sum_le_sum fun i _ => ?_
      have htn := mem_range.mp ht
      exact young (C.mass_nn htn.le i) (C.c_nn htn i) hz
    _ ≤ _ := by
      simp only [sum_add_distrib, sum_const, card_range, card_univ, nsmul_eq_mul]
      linarith only [C.meeting_bound, C.second_bound]

/-- Over n transitions on a state space S the expected total absolute
movement cubed is at most n times the number of states. -/
theorem variation_bound :
    (∑ t ∈ range n, ∑ i, C.mass t i * C.c t i) ^ 3 ≤ (n : ℝ) * Fintype.card S := by
  let v := ∑ t ∈ range n, ∑ i, C.mass t i * C.c t i
  have hv : 0 ≤ v := sum_nonneg fun t ht => sum_nonneg fun i _ =>
    mul_nonneg (C.mass_nn (mem_range.mp ht).le i) (C.c_nn (mem_range.mp ht) i)
  change v ^ 3 ≤ _
  rcases hv.eq_or_lt with h | h
  · rw [← h, zero_pow (by decide : (3 : ℕ) ≠ 0)]
    positivity
  have hscale := C.scaled_bound (1 / v) (by positivity)
  change 3 * (1 / v) * v ≤ _ at hscale
  rw [mul_assoc, one_div, inv_mul_cancel₀ h.ne', mul_one, inv_pow, ← div_eq_mul_inv] at hscale
  apply (one_le_div (pow_pos h 3)).mp
  linarith only [hscale]

#print axioms meeting_step
#print axioms meeting_bound
#print axioms second_step
#print axioms second_bound
#print axioms variation_bound

end Process
end
end FiniteTester
