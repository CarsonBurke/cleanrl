import FiniteTester

/-!
# Sensitivity of a finite-state test to the mean of independent signs

The initial law, the stochastic transition tables for both signs and the
final randomized test are common to both hypotheses. The tables can vary
arbitrarily with the clock. An input sign of mean u is positive with
probability (1+u)/2, independently of previous signs and private randomness.
-/

namespace FiniteTester
open Finset
noncomputable section

structure Program (S : Type*) [Fintype S] (n : ℕ) where
  init : S → ℝ
  step : ℕ → Bool → S → S → ℝ
  test : S → ℝ
  init_nn : ∀ i, 0 ≤ init i
  init_sum : ∑ i, init i = 1
  step_nn : ∀ t < n, ∀ a i j, 0 ≤ step t a i j
  step_sum : ∀ t < n, ∀ a i, ∑ j, step t a i j = 1
  test_mem : ∀ i, test i ∈ Set.Icc (0 : ℝ) 1

namespace Program
variable {S : Type*} [Fintype S] {n : ℕ} (C : Program S n) {u : ℝ} {t : ℕ}

def prob (u : ℝ) (t : ℕ) (i j : S) : ℝ :=
  (1 + u) / 2 * C.step t true i j + (1 - u) / 2 * C.step t false i j

def slope (t : ℕ) (i j : S) : ℝ := (C.step t true i j - C.step t false i j) / 2

lemma prob_nn (hu : |u| ≤ 1 / 2) (ht : t < n) (i j : S) : 0 ≤ C.prob u t i j := by
  obtain ⟨hl, hr⟩ := abs_le.mp hu
  exact add_nonneg (mul_nonneg (by linarith) (C.step_nn t ht true i j))
    (mul_nonneg (by linarith) (C.step_nn t ht false i j))

lemma prob_sum (u : ℝ) (ht : t < n) (i : S) : ∑ j, C.prob u t i j = 1 := by
  simp only [prob, sum_add_distrib, ← mul_sum, C.step_sum t ht]
  ring

lemma slope_sum (ht : t < n) (i : S) : ∑ j, C.slope t i j = 0 := by
  simp only [slope, ← sum_div, sum_sub_distrib, C.step_sum t ht, sub_self, zero_div]

/-- Relative derivative bound without dividing by a transition probability. -/
lemma slope_le (hu : |u| ≤ 1 / 2) (ht : t < n) (i j : S) :
    |C.slope t i j| ≤ 2 * C.prob u t i j := by
  obtain ⟨hl, hr⟩ := abs_le.mp hu
  have hp := C.step_nn t ht true i j
  have hm := C.step_nn t ht false i j
  have h₁ := mul_le_mul_of_nonneg_right hl hp
  have h₂ := mul_le_mul_of_nonneg_right hr hm
  unfold slope prob
  rw [abs_le]
  constructor <;> linarith

/-- Forward state masses and the probability of accepting. -/
def mass (u : ℝ) : ℕ → S → ℝ
  | 0, i => C.init i
  | t+1, j => ∑ i, mass u t i * C.prob u t i j

def success (u : ℝ) := ∑ i, C.mass u n i * C.test i

/-- The backward recursion counts the number of signs remaining. -/
private def remaining (u : ℝ) : ℕ → S → ℝ
  | 0, i => C.test i
  | h+1, i => ∑ j, C.prob u (n - (h+1)) i j * remaining u h j

def value (u : ℝ) (t : ℕ) := C.remaining u (n - t)

lemma terminal (u : ℝ) (i : S) : C.value u n i = C.test i := by
  rw [value, Nat.sub_self, remaining]

lemma backward (u : ℝ) (ht : t < n) (i : S) :
    ∑ j, C.prob u t i j * C.value u (t+1) j = C.value u t i := by
  unfold value
  rw [show n - t = n - (t+1) + 1 by omega, remaining,
    show n - (n - (t+1) + 1) = t by omega]

/-- The Doob martingale is induced by the program, including unreachable rows. -/
def process (hu : |u| ≤ 1 / 2) : Process S n where
  mass := C.mass u
  prob := C.prob u
  value := C.value u
  init_nn := C.init_nn
  init_sum := C.init_sum
  prob_nn _ ht := C.prob_nn hu ht
  prob_sum _ ht := C.prob_sum u ht
  forward _ _ _ := rfl
  martingale _ ht := C.backward u ht
  terminal i := by rw [C.terminal]; exact C.test_mem i

/-! ## Differentiate the forward law, then pair with the backward values -/

def dmass (u : ℝ) : ℕ → S → ℝ
  | 0, _ => 0
  | t+1, j => ∑ i, (dmass u t i * C.prob u t i j + C.mass u t i * C.slope t i j)

lemma prob_deriv (u : ℝ) (t : ℕ) (i j : S) :
    HasDerivAt (fun x => C.prob x t i j) (C.slope t i j) u := by
  have h := ((((hasDerivAt_const u (1 : ℝ)).fun_add (hasDerivAt_id' u)).div_const 2).mul_const
    (C.step t true i j)).fun_add
    ((((hasDerivAt_const u (1 : ℝ)).fun_sub (hasDerivAt_id' u)).div_const 2).mul_const
      (C.step t false i j))
  convert h using 1
  · rfl
  · unfold slope
    ring

lemma mass_deriv (u : ℝ) (t : ℕ) (i : S) :
    HasDerivAt (fun x => C.mass x t i) (C.dmass u t i) u := by
  induction t generalizing i with
  | zero => exact hasDerivAt_const u (C.init i)
  | succ t ih =>
    simp only [mass, dmass]
    exact HasDerivAt.fun_sum fun j _ => (ih j).fun_mul (C.prob_deriv u t j i)

def pairing (u : ℝ) (t : ℕ) : ℝ := ∑ i, C.dmass u t i * C.value u t i

theorem success_deriv (u : ℝ) : HasDerivAt C.success (C.pairing u n) u := by
  simp only [pairing, C.terminal]
  exact HasDerivAt.fun_sum fun i _ => (C.mass_deriv u n i).mul_const (C.test i)

/-- The mass derivative transported through the old transition cancels
by the backward equation. Each row derivative kills the current level. -/
theorem pairing_step (u : ℝ) (ht : t < n) :
    C.pairing u (t+1) - C.pairing u t =
      ∑ i, C.mass u t i * ∑ j, C.slope t i j * (C.value u (t+1) j - C.value u t i) := by
  simp only [pairing, dmass, sum_mul]
  rw [sum_comm, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [add_mul, mul_assoc, sum_add_distrib, ← mul_sum, C.backward u ht, mul_sub,
    sum_sub_distrib, ← sum_mul, C.slope_sum ht, zero_mul, sub_zero, add_sub_cancel_left]

lemma pairing_step_le (hu : |u| ≤ 1 / 2) (ht : t < n) :
    |C.pairing u (t+1) - C.pairing u t| ≤
      2 * ∑ i, C.mass u t i * (C.process hu).c t i := by
  rw [C.pairing_step u ht, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  have hm : 0 ≤ C.mass u t i := (C.process hu).mass_nn ht.le i
  rw [abs_mul, abs_of_nonneg hm, mul_left_comm 2 (C.mass u t i)]
  apply mul_le_mul_of_nonneg_left _ hm
  rw [Process.c, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  rw [abs_mul, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right (C.slope_le hu ht i j) (abs_nonneg _)

theorem derivative_cube (hu : |u| ≤ 1 / 2) :
    |C.pairing u n| ^ 3 ≤ 8 * ((n : ℝ) * Fintype.card S) := by
  have h0 : C.pairing u 0 = 0 := by simp [pairing, dmass]
  have hb : |C.pairing u n| ≤ 2 * ∑ t ∈ range n,
      ∑ i, C.mass u t i * (C.process hu).c t i := by
    rw [← sub_zero (C.pairing u n), ← h0, ← sum_range_sub, mul_sum]
    exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun t ht =>
      C.pairing_step_le hu (mem_range.mp ht))
  refine (pow_le_pow_left₀ (abs_nonneg _) hb 3).trans ?_
  rw [mul_pow, show (2 : ℝ) ^ 3 = 8 by norm_num]
  exact mul_le_mul_of_nonneg_left (C.process hu).variation_bound (by norm_num)

/-- Uniform over all common randomized final tests and all clock-dependent
transition tables. The two input means are δ and −δ. -/
theorem sensitivity_cube {δ : ℝ} (hδ : δ ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    |C.success δ - C.success (-δ)| ^ 3 ≤ (4 * δ) ^ 3 * ((n : ℝ) * Fintype.card S) := by
  obtain ⟨hl, hr⟩ := hδ
  rcases hl.eq_or_lt with h | h
  · subst δ
    simp
  obtain ⟨x, ⟨hx, hy⟩, he⟩ := exists_hasDerivAt_eq_slope C.success (fun u => C.pairing u n)
    (by linarith : -δ < δ) (fun u _ => (C.success_deriv u).continuousAt.continuousWithinAt)
    (fun u _ => C.success_deriv u)
  have hu : |x| ≤ 1 / 2 := abs_le.mpr ⟨by linarith, by linarith⟩
  have hden : 0 < δ - -δ := by linarith
  rw [← (eq_div_iff hden.ne').mp he, abs_mul, abs_of_pos hden, mul_pow]
  refine (mul_le_mul_of_nonneg_right (C.derivative_cube hu) (by positivity :
    0 ≤ (δ - -δ) ^ 3)).trans (le_of_eq ?_)
  ring

theorem sensitivity {δ : ℝ} (hδ : δ ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    |C.success δ - C.success (-δ)| ≤
      4 * δ * ((n : ℝ) * Fintype.card S) ^ (1 / 3 : ℝ) := by
  have h := hδ.1
  have hc : (((n : ℝ) * Fintype.card S) ^ (1 / 3 : ℝ)) ^ (3 : ℕ) =
      (n : ℝ) * Fintype.card S := by
    simpa only [one_div, Nat.cast_ofNat] using Real.rpow_inv_natCast_pow
      (show 0 ≤ (n : ℝ) * Fintype.card S by positivity) (by decide : (3 : ℕ) ≠ 0)
  apply (pow_le_pow_iff_left₀ (abs_nonneg _) (by positivity) (by decide : (3 : ℕ) ≠ 0)).mp
  rw [mul_pow, hc]
  exact C.sensitivity_cube hδ

/-- Changing only the readout leaves both state laws unchanged. -/
theorem test_bound {δ : ℝ} (hδ : δ ∈ Set.Icc (0 : ℝ) (1 / 2))
    (f : S → ℝ) (hf : ∀ i, f i ∈ Set.Icc (0 : ℝ) 1) :
    |∑ i, (C.mass δ n i - C.mass (-δ) n i) * f i| ≤
      4 * δ * ((n : ℝ) * Fintype.card S) ^ (1 / 3 : ℝ) := by
  let D := {C with test := f, test_mem := hf}
  have hm (u : ℝ) (t : ℕ) (i : S) : D.mass u t i = C.mass u t i := by
    induction t generalizing i with
    | zero => rfl
    | succ t ih =>
      rw [mass, mass]
      exact sum_congr rfl fun j _ => by rw [ih]; rfl
  simpa only [success, hm, sub_mul, sum_sub_distrib] using D.sensitivity hδ

/-- Total variation between the final state distributions. -/
theorem tv {δ : ℝ} (hδ : δ ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    (∑ i, |C.mass δ n i - C.mass (-δ) n i|) / 2 ≤
      4 * δ * ((n : ℝ) * Fintype.card S) ^ (1 / 3 : ℝ) := by
  let d := fun i => C.mass δ n i - C.mass (-δ) n i
  let f := fun i => if 0 ≤ d i then (1 : ℝ) else 0
  have hf (i : S) : f i ∈ Set.Icc (0 : ℝ) 1 := by unfold f; split <;> norm_num
  have hu : |δ| ≤ 1 / 2 := by simpa only [abs_of_nonneg hδ.1] using hδ.2
  have hm : ∑ i, d i = 0 := by
    unfold d
    rw [sum_sub_distrib]
    exact sub_eq_zero.mpr (((C.process hu).mass_sum le_rfl).trans
      ((C.process (show |-δ| ≤ 1 / 2 by simpa using hu)).mass_sum le_rfl).symm)
  have he (i : S) : |d i| = 2 * (d i * f i) - d i := by
    unfold f
    split
    · next h => rw [abs_of_nonneg h]; ring
    · next h => rw [abs_of_neg (lt_of_not_ge h)]; ring
  calc
    _ = ∑ i, d i * f i := by
      change (∑ i, |d i|) / 2 = _
      simp only [he, sum_sub_distrib, ← mul_sum, hm]
      ring
    _ ≤ _ := (le_abs_self _).trans (C.test_bound hδ f hf)

#print axioms process
#print axioms success_deriv
#print axioms pairing_step
#print axioms derivative_cube
#print axioms sensitivity_cube
#print axioms sensitivity
#print axioms test_bound
#print axioms tv

end Program
end
end FiniteTester
