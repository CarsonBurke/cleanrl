import Mathlib.Tactic

/-!
# A better first step can lead to lower cumulative pay

A bounded scalar command x lands at s = x. A terminal reward is observed
there and the decision repeats from a fresh start. A derivative lesson
also has the exact terminal reward derivative there. This extra identity
is a premise. A single payoff at zero would not supply the derivative.

The actor and the two-feature critic are the same in both cases. Refit
the least-norm interpolant to every row so far and move by the sign of
its landing derivative, with the same step and command box. The formulas
for path and coefficient below describe the solution. The refit theorem
checks them against all past observations. The actor is never handed a
coefficient or a switch time.

Both fits become globally exact after their second observation. From then
on the two actors climb the same true payoff on different sides of a local
minimum. The proof applies to this particular use of a correct critic.
-/

namespace FirstStep
noncomputable section
open Finset

def feature (x : ℝ) := x + 3*x^2 - 2*x^3
def value (a b x : ℝ) := a*(1-x) + b*feature x
def slope (a b x : ℝ) := -a + b*(1+6*x*(1-x))
def pay (x : ℝ) := value 1 1.03 x
def step : ℝ := 0.03

theorem derivative (a b x : ℝ) : HasDerivAt (value a b) (slope a b x) x := by
  unfold value feature slope
  convert (((hasDerivAt_const x (1:ℝ)).sub (hasDerivAt_id' x)).const_mul a).add
    ((((hasDerivAt_id' x).add (((hasDerivAt_id' x).pow 2).const_mul 3)).sub
      (((hasDerivAt_id' x).pow 3).const_mul 2)).const_mul b) using 1
  ring

def move (s g : ℝ) : ℝ :=
  if 0 < g then min 1 (s + step) else if g < 0 then max (-1) (s - step) else s

def radius (n : ℕ) : ℝ := min 1 (n * step)
def path (extra : Bool) (n : ℕ) := if extra then radius n else -radius n

def fits (extra : Bool) (n : ℕ) (a b : ℝ) : Prop :=
  ∀ i ≤ n, value a b (path extra i) = pay (path extra i) ∧
    (extra = true → slope a b (path extra i) = slope 1 1.03 (path extra i))

def least (extra : Bool) (n : ℕ) (a b : ℝ) : Prop :=
  fits extra n a b ∧ ∀ u v, fits extra n u v → a^2 + b^2 ≤ u^2 + v^2

def coefficient (extra : Bool) (n : ℕ) : ℝ :=
  if extra = true ∨ 1 ≤ n then 1.03 else 0

@[simp] theorem initial (extra : Bool) : path extra 0 = 0 := by
  cases extra <;> norm_num [path, radius]

theorem interpolants (extra : Bool) (n : ℕ) (a b : ℝ) :
    fits extra n a b ↔ a = 1 ∧ ((extra = true ∨ 1 ≤ n) → b = 1.03) := by
  constructor
  · intro h
    have ha := (h 0 (Nat.zero_le n)).1
    norm_num [pay, value, feature] at ha
    refine ⟨ha, ?_⟩
    rintro (yes | pos)
    · have hy := (h 0 (Nat.zero_le n)).2 yes
      simp only [initial, slope, ha] at hy
      linarith
    · have hy := (h 1 pos).1
      cases extra <;> norm_num [path, radius, step, pay, value, feature, ha] at hy <;> linarith
  · rintro ⟨rfl, ub⟩ i hi
    by_cases h : extra = true ∨ 1 ≤ n
    · rw [ub h]
      exact ⟨rfl, fun _ => rfl⟩
    · have iz : i = 0 := by omega
      rw [iz, initial]
      exact ⟨by norm_num [pay, value, feature], fun yes => (h (.inl yes)).elim⟩

/-- These are exactly the weights the two lessons choose after seeing
their own path through time n. Unique even at the first row. -/
theorem refit (extra : Bool) (n : ℕ) (a b : ℝ) :
    least extra n a b ↔ a = 1 ∧ b = coefficient extra n := by
  have all := fun u v => interpolants extra n u v
  constructor
  · rintro ⟨h, opt⟩
    obtain ⟨ha, hb⟩ := (all a b).mp h
    refine ⟨ha, ?_⟩
    unfold coefficient
    split
    · exact hb ‹_›
    · rename_i nope
      have hm := opt 1 0 ((all 1 0).mpr ⟨rfl, fun e => (nope e).elim⟩)
      rw [ha] at hm
      nlinarith [sq_nonneg b]
  · rintro ⟨rfl, rfl⟩
    constructor
    · exact (all 1 _).mpr ⟨rfl, fun yes => by simp [coefficient, yes]⟩
    · intro u v fit
      obtain ⟨rfl, hv⟩ := (all u v).mp fit
      unfold coefficient
      split
      · rw [hv ‹_›]
      · nlinarith [sq_nonneg v]

private theorem next_radius (n : ℕ) : min 1 (radius n + step) = radius (n+1) := by
  unfold radius
  rw [Nat.cast_add, Nat.cast_one, add_mul, one_mul]
  rcases le_total (n * step) 1 with h | h
  · rw [min_eq_right h]
  · rw [min_eq_left h, min_eq_left (show 1 ≤ 1 + step by norm_num [step]),
        min_eq_left (by linarith [show 0 < step by norm_num [step]])]

theorem rightward (n : ℕ) : 0 < slope 1 (coefficient true n) (path true n) := by
  have lo : 0 ≤ radius n :=
    le_min (by norm_num) (mul_nonneg (Nat.cast_nonneg n) (by norm_num [step]))
  have hi : radius n ≤ 1 := min_le_left _ _
  simp only [path, coefficient, slope, true_or, ↓reduceIte]
  nlinarith [mul_nonneg lo (sub_nonneg.mpr hi)]

theorem leftward (n : ℕ) : slope 1 (coefficient false n) (path false n) < 0 := by
  by_cases h : 1 ≤ n
  · have lo : step ≤ radius n := le_min (by norm_num [step])
      (le_mul_of_one_le_left (by norm_num [step]) (by exact_mod_cast h))
    simp [slope, coefficient, path, h]
    unfold step at lo
    nlinarith [sq_nonneg (radius n)]
  · simp [slope, coefficient, h]

/-- The same clipped actor update on the unique refit produces
exactly the claimed next observation in both arms. -/
theorem actual_move {extra : Bool} {n : ℕ} {a b : ℝ} (fit : least extra n a b) :
    move (path extra n) (slope a b (path extra n)) = path extra (n+1) := by
  obtain ⟨rfl, rfl⟩ := (refit extra n a b).mp fit
  cases extra with
  | true =>
    simp only [move, rightward n, ↓reduceIte]
    exact next_radius n
  | false =>
    simp only [move, not_lt.mpr (leftward n).le, leftward n, ↓reduceIte]
    change max (-1) (-radius n - step) = -radius (n+1)
    rw [← next_radius, min_def, max_def]
    split_ifs <;> linarith

theorem exact_after_one {extra : Bool} {n : ℕ} {a b : ℝ} (hn : 1 ≤ n)
    (fit : least extra n a b) : ∀ x, value a b x = pay x := by
  obtain ⟨rfl, rfl⟩ := (refit extra n a b).mp fit
  simp [coefficient, hn, pay]

theorem first_pay :
    pay (path true 0) = 1 ∧ pay (path false 1) = 1.00193662 ∧
      pay (path true 1) = 1.00362538 := by
  norm_num [path, radius, step, pay, value, feature]

theorem settled {n : ℕ} (hn : 34 ≤ n) :
    pay (path false n) = 6.12 ∧ pay (path true n) = 2.06 := by
  have high : 1 ≤ (n : ℝ) * step := by
    have : (34 : ℝ) ≤ n := by exact_mod_cast hn
    unfold step
    linarith
  norm_num [path, radius, min_eq_left high, pay, value, feature]

def lead (n : ℕ) := ∑ i ∈ range n, (pay (path false (i+1)) - pay (path true (i+1)))

theorem passes_on_six : lead 5 < 0 ∧ 0 < lead 6 := by
  norm_num [lead, sum_range_succ, path, radius, step, pay, value, feature]

theorem linear_loss (n : ℕ) : lead (33+n) = lead 33 + n * 4.06 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have add : lead (33+n+1) =
        lead (33+n) + (pay (path false (33+n+1)) - pay (path true (33+n+1))) :=
      sum_range_succ _ _
    obtain ⟨l, r⟩ := settled (show 34 ≤ 33+n+1 by omega)
    rw [← Nat.add_assoc, add, ih, l, r, Nat.cast_succ]
    ring

end
end FirstStep

#print axioms FirstStep.derivative
#print axioms FirstStep.interpolants
#print axioms FirstStep.refit
#print axioms FirstStep.actual_move
#print axioms FirstStep.exact_after_one
#print axioms FirstStep.first_pay
#print axioms FirstStep.settled
#print axioms FirstStep.passes_on_six
#print axioms FirstStep.linear_loss
