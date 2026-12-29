import Mathlib.Tactic

/-!
# Reach of a held rule, in squared act contrasts

At stationarity, for each continuation f, the expected square of the
difference between predicting f after the command and before it is at most
the decrease in variance from f to P f. The later landing may be random.
Summing over lengths therefore costs one variance, even if P has no mixing rate.

In the finite statement f is the expected pay of any fixed extra n turns.
In the rate statement f is a relative value. In both, the subscript k of
`adv` counts the turns *after* the present command. The rule is given and
the state may include memory. Stationarity here concerns the complete state.
-/

namespace ReachBudget
noncomputable section
open Finset

private theorem centered {I : Type*} [Fintype I] (p v : I → ℝ) (c : ℝ)
    (h : ∑ i, p i = 1) :
    (∑ i, p i * (v i - ∑ j, p j * v j)^2) =
      ∑ i, p i * (v i - c)^2 - ((∑ i, p i * v i) - c)^2 := by
  let m := ∑ i, p i * v i
  have expand (a : ℝ) :
      ∑ i, p i * (v i - a)^2 = (∑ i, p i * v i ^ 2) - 2 * m * a + a^2 := by
    calc
      _ = ∑ i, (p i * v i ^ 2 - 2 * (p i * v i) * a + p i * a^2) :=
        sum_congr rfl fun _ _ => by ring
      _ = _ := by simp only [sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum, h, one_mul, m]
  rw [expand, expand]
  unfold m
  ring

structure Course (S A : Type*) [Fintype S] [Fintype A] where
  d : S → ℝ
  π : S → A → ℝ
  K : S → A → S → ℝ
  d0 : ∀ s, 0 ≤ d s
  p0 : ∀ s a, 0 ≤ π s a
  k0 : ∀ s a y, 0 ≤ K s a y
  d1 : ∑ s, d s = 1
  p1 : ∀ s, ∑ a, π s a = 1
  k1 : ∀ s a, ∑ y, K s a y = 1
  stationary : ∀ f : S → ℝ,
    (∑ s, d s * ∑ a, π s a * ∑ y, K s a y * f y) = ∑ s, d s * f s

namespace Course
variable {S A : Type*} [Fintype S] [Fintype A] (M : Course S A)

def next (f : S → ℝ) (s : S) (a : A) : ℝ := ∑ y, M.K s a y * f y
def P (f : S → ℝ) (s : S) : ℝ := ∑ a, M.π s a * M.next f s a
def dist (f : S → ℝ) (c : ℝ) : ℝ := ∑ s, M.d s * (f s - c)^2
def energy (b : S → A → ℝ) : ℝ := ∑ s, M.d s * ∑ a, M.π s a * (b s a)^2
def effect (f : S → ℝ) (s : S) (a : A) : ℝ := M.next f s a - M.P f s

theorem one_step (f : S → ℝ) (c : ℝ) :
    M.energy (M.effect f) ≤ M.dist f c - M.dist (M.P f) c := by
  have landing (s : S) (a : A) :
      (M.next f s a - c)^2 ≤ ∑ y, M.K s a y * (f y - c)^2 := by
    apply sub_nonneg.mp
    unfold next
    rw [← centered _ f c (M.k1 s a)]
    exact sum_nonneg fun y _ => mul_nonneg (M.k0 s a y) (sq_nonneg _)
  unfold dist energy
  rw [← M.stationary (fun y => (f y - c)^2), ← sum_sub_distrib]
  refine sum_le_sum fun s _ => ?_
  rw [← mul_sub]
  apply mul_le_mul_of_nonneg_left _ (M.d0 s)
  calc
    _ = (∑ a, M.π s a * (M.next f s a - c)^2) - (M.P f s - c)^2 :=
      centered _ (M.next f s) c (M.p1 s)
    _ ≤ _ := by
      exact sub_le_sub (sum_le_sum fun a _ =>
        mul_le_mul_of_nonneg_left (landing s a) (M.p0 s a)) le_rfl

def carry (f : S → ℝ) : ℕ → S → ℝ
  | 0 => f
  | k+1 => M.P (carry f k)

def V (r : S → ℝ) : ℕ → S → ℝ
  | 0 => 0
  | k+1 => r + M.P (V r k)

/-- b is the immediate difference from the mean pay at the present state. -/
def adv (r : S → ℝ) (b : S → A → ℝ) (k : ℕ) : S → A → ℝ :=
  b + M.effect (M.V r k)

theorem budget (f : S → ℝ) (c : ℝ) (N : ℕ) :
    (∑ k ∈ range N, M.energy (M.effect (M.carry f k))) + M.dist (M.carry f N) c ≤
      M.dist f c := by
  induction N with
  | zero => simp [carry]
  | succ N ih =>
    rw [sum_range_succ, carry]
    linarith only [ih, M.one_step (M.carry f N) c]

private lemma P_sub (f g : S → ℝ) : M.P (f - g) = M.P f - M.P g := by
  ext s
  simp only [P, next, Pi.sub_apply, mul_sub, sum_sub_distrib]

private lemma effect_sub (f g : S → ℝ) :
    M.effect (f - g) = M.effect f - M.effect g := by
  ext s a
  simp only [effect, M.P_sub, next, Pi.sub_apply, mul_sub, sum_sub_distrib]
  ring

theorem extra (r : S → ℝ) (b : S → A → ℝ) (n k : ℕ) :
    M.adv r b (n+k) - M.adv r b k = M.effect (M.carry (M.V r n) k) := by
  have val : M.V r (n+k) - M.V r k = M.carry (M.V r n) k := by
    induction k with
    | zero => simp [carry, V]
    | succ k ih =>
      rw [← Nat.add_assoc, V, V, carry, ← ih, M.P_sub]
      abel
  rw [adv, adv, ← val, M.effect_sub]
  abel

/-- No long-run premise. Compare all lengths with the same extra n turns. -/
theorem finite_budget (r : S → ℝ) (b : S → A → ℝ) (n N : ℕ) (c : ℝ) :
    (∑ k ∈ range N, M.energy (M.adv r b (n+k) - M.adv r b k)) +
      M.dist (M.carry (M.V r n) N) c ≤ M.dist (M.V r n) c := by
  simp_rw [M.extra]
  exact M.budget _ _ _

/-- r is the mean pay after subtracting a common rate. -/
theorem bias_tail {r h : S → ℝ} (poisson : r = h - M.P h)
    (b : S → A → ℝ) (k : ℕ) :
    (b + M.effect h) - M.adv r b k = M.effect (M.carry h k) := by
  have val : h - M.V r k = M.carry h k := by
    induction k with
    | zero => simp [carry, V]
    | succ k ih =>
      rw [V, carry, ← ih, M.P_sub, poisson]
      abel
  rw [adv, ← val, M.effect_sub]
  abel

/-- One variance pays for all the lengths, including the unfinished tail. -/
theorem rate_budget {r h : S → ℝ} (poisson : r = h - M.P h)
    (b : S → A → ℝ) (N : ℕ) (c : ℝ) :
    (∑ k ∈ range N, M.energy (b + M.effect h - M.adv r b k)) +
      M.dist (M.carry h N) c ≤ M.dist h c := by
  simp_rw [M.bias_tail poisson]
  exact M.budget _ _ _

end Course
end
end ReachBudget

#print axioms ReachBudget.Course.one_step
#print axioms ReachBudget.Course.finite_budget
#print axioms ReachBudget.Course.rate_budget
