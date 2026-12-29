import MemoryBill

/-!
# How the error of a value critic charges the error of action contrasts

In a sure body expose only the history before acting. Write e = V - F for
the true level minus the fitted level. The row miss r + F' - F is the
true advantage plus e - e'. Its conditional mean is m = E[e - e' | history].
The error in the centred advantage read at the true landing is therefore
e - e' - m. All claims below are on the given course, with finite outcomes.

The comparison h is a proposed change H - F of the level, not an assumption
that the true level is representable. The fitting condition is the population
semi-gradient moment against h, which can fail for a joint multi-loss fit.
-/

namespace ResidualCredit
noncomputable section
open Finset MemoryBill
variable {Ω X : Type*} [Fintype Ω]

def sq (p a : Ω → ℝ) : ℝ := ∑ i, p i * a i ^ 2

def dot (p a b : Ω → ℝ) : ℝ := ∑ i, p i * a i * b i

def level (p : Ω → ℝ) (x : ℕ → Ω → X) (e : ℕ → Ω → ℝ) (t : ℕ) : Ω → ℝ :=
  mean p (fun i => e t i - e (t+1) i) (x t)

def err (p : Ω → ℝ) (x : ℕ → Ω → X) (e : ℕ → Ω → ℝ) (t : ℕ) (i : Ω) : ℝ :=
  e t i - e (t+1) i - level p x e t i

def C (p : Ω → ℝ) (x : ℕ → Ω → X) (e : ℕ → Ω → ℝ) (n : ℕ) : ℝ :=
  ∑ t ∈ range n, sq p (err p x e t)

variable {p : Ω → ℝ} {x : ℕ → Ω → X} {e : ℕ → Ω → ℝ}

theorem sq_nonnegative (hp : ∀ i, 0 ≤ p i) (f : Ω → ℝ) : 0 ≤ sq p f :=
  sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

theorem predictable (p : Ω → ℝ) (x : ℕ → Ω → X) (e : ℕ → Ω → ℝ) (t : ℕ) :
    visible (x t) (level p x e t) := visible_mean _ _ _

theorem orthog (hp : ∀ i, 0 ≤ p i) {t : ℕ} {v : Ω → ℝ} (hv : visible (x t) v) :
    dot p (err p x e t) v = 0 :=
  orthogonal hp (fun i => e t i - e (t+1) i) hv

private theorem balance (hp : ∀ i, 0 ≤ p i) {t : ℕ}
    (he : visible (x t) (e t)) (h : Ω → ℝ) :
    let m := level p x e t
    sq p (err p x e t) - (sq p (e (t+1)) - sq p (e t)) =
      sq p (fun i => e t i - h i) - sq p (fun i => e t i - h i - m i) +
        2 * dot p h m := by
  let m := level p x e t
  have hv : visible (x t) (fun i => 2 * (e t i - m i)) := by
    intro i j hij
    simp only [m, he i j hij, predictable p x e t i j hij]
  have hz := orthog (e := e) hp hv
  dsimp only
  rw [← add_zero (_ + 2 * dot p h (level p x e t)), ← hz]
  unfold sq dot
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by unfold err m; ring

/-- Exact off-root identity. It retains the boundary and the signed moment. -/
theorem compare (hp : ∀ i, 0 ≤ p i) (n : ℕ)
    (he : ∀ t < n, visible (x t) (e t)) (h : ℕ → Ω → ℝ) :
    C p x e n - (sq p (e n) - sq p (e 0)) =
      (∑ t ∈ range n, sq p (fun i => e t i - h t i)) -
      (∑ t ∈ range n, sq p (fun i => e t i - h t i - level p x e t i)) +
      2 * ∑ t ∈ range n, dot p (h t) (level p x e t) := by
  have a := sum_congr (s₁ := range n) rfl
    (fun t ht => balance hp (he t (mem_range.mp ht)) (h t))
  rw [sum_sub_distrib, sum_range_sub (fun t => sq p (e t)), sum_add_distrib,
    sum_sub_distrib, ← mul_sum] at a
  exact a

/-- With an end anchor and the level semi-gradient condition, any available
comparison bounds total act error and the initial level error together. -/
theorem root_le (hp : ∀ i, 0 ≤ p i) {n : ℕ}
    (he : ∀ t < n, visible (x t) (e t)) (terminal : ∀ i, e n i = 0)
    (h : ℕ → Ω → ℝ) (hm : ∑ t ∈ range n, dot p (h t) (level p x e t) ≤ 0) :
    C p x e n + sq p (e 0) ≤ ∑ t ∈ range n, sq p (fun i => e t i - h t i) := by
  have a := compare hp n he h
  have hz : sq p (e n) = 0 := by simp [sq, terminal]
  have z : 0 ≤ ∑ t ∈ range n, sq p (fun i => e t i - h t i - level p x e t i) :=
    sum_nonneg fun _ _ => sq_nonnegative hp _
  linarith only [a, hz, z, hm]

/-- Under full histories the earlier conditional means are known at the
current row. A recurrent place alone need not meet this condition. -/
def keepsPast (x : ℕ → Ω → X) (n : ℕ) : Prop :=
  ∀ t < n, ∀ j ≤ t, ∀ a b, x t a = x t b → x j a = x j b

private def running (p : Ω → ℝ) (x : ℕ → Ω → X) (e : ℕ → Ω → ℝ)
    (t : ℕ) (i : Ω) : ℝ :=
  e t i + (∑ j ∈ range t, level p x e j i) - level p x e 0 i

private theorem increment (hp : ∀ i, 0 ≤ p i) {n t : ℕ}
    (ht : t < n) (hx : keepsPast x n) (he : visible (x t) (e t)) :
    sq p (running p x e (t+1)) - sq p (running p x e t) = sq p (err p x e t) := by
  have hv : visible (x t) (running p x e t) := by
    intro i j hij
    have hlev (k : ℕ) (hk : k ≤ t) :
        level p x e k i = level p x e k j :=
      predictable p x e k i j (hx t ht k hk i j hij)
    unfold running
    rw [he i j hij, hlev 0 (Nat.zero_le _)]
    congr 2
    exact sum_congr rfl fun k hk => hlev k (mem_range.mp hk).le
  have hz := orthog (e := e) hp hv
  have hstep (i : Ω) :
      running p x e (t+1) i = running p x e t i - err p x e t i := by
    unfold running err
    rw [sum_range_succ]
    ring
  rw [← sub_zero (sq p (err p x e t)), ← mul_zero 2, ← hz]
  unfold sq dot
  rw [mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [hstep]
  ring

/-- Exact risk from the sum of the predictable misses after the first row.
The subtracted initial term is what was already predictable at the start. -/
theorem cumulative (hp : ∀ i, 0 ≤ p i) {n : ℕ} (hx : keepsPast x (n+1))
    (he : ∀ t < n+1, visible (x t) (e t)) (terminal : ∀ i, e (n+1) i = 0) :
    C p x e (n+1) + sq p (fun i => e 0 i - level p x e 0 i) =
      sq p (fun i => ∑ j ∈ range n, level p x e (j+1) i) := by
  have a := sum_congr (s₁ := range (n+1)) rfl
    (fun t ht => increment hp (mem_range.mp ht) hx (he t (mem_range.mp ht)))
  rw [sum_range_sub (fun t => sq p (running p x e t))] at a
  have end_eq : running p x e (n+1) = fun i => ∑ j ∈ range n, level p x e (j+1) i := by
    funext i
    unfold running
    rw [terminal, zero_add, sum_range_succ', add_sub_cancel_right]
  have start_eq : running p x e 0 = fun i => e 0 i - level p x e 0 i := by
    funext i
    simp [running]
  rw [end_eq, start_eq] at a
  exact eq_sub_iff_add_eq.mp a.symm

/-- The factor is n with n+1 turns to go. The first conditional miss
cannot change how the acts are ordered. -/
theorem length_bound (hp : ∀ i, 0 ≤ p i) {n : ℕ} (hx : keepsPast x (n+1))
    (he : ∀ t < n+1, visible (x t) (e t)) (terminal : ∀ i, e (n+1) i = 0) :
    C p x e (n+1) ≤ (n : ℝ) * ∑ t ∈ range n, sq p (level p x e (t+1)) := by
  have h := cumulative hp hx he terminal
  apply le_trans (le_add_of_nonneg_right (sq_nonnegative hp
    (fun i => e 0 i - level p x e 0 i)))
  rw [h]
  unfold sq
  rw [sum_comm (s := range n), mul_sum]
  refine sum_le_sum fun i _ => ?_
  have b := sum_mul_sq_le_sq_mul_sq (range n) (fun _ => (1 : ℝ))
    (fun t => level p x e (t+1) i)
  simp only [one_pow, one_mul, sum_const, card_range, nsmul_eq_mul, mul_one] at b
  rw [← mul_sum, mul_left_comm (n : ℝ)]
  exact mul_le_mul_of_nonneg_left b (hp i)

def energy (p : Ω → ℝ) (u : ℕ → Ω → ℝ) (n : ℕ) : ℝ :=
  ∑ t ∈ range n, sq p (u t)

theorem energy_nonneg (hp : ∀ i, 0 ≤ p i) (u : ℕ → Ω → ℝ) (n : ℕ) :
    0 ≤ energy p u n :=
  sum_nonneg fun _ _ => sq_nonnegative hp _

private theorem schwarz (hp : ∀ i, 0 ≤ p i) (u v : ℕ → Ω → ℝ) (n : ℕ) :
    |∑ t ∈ range n, dot p (u t) (v t)| ≤
      Real.sqrt (energy p u n) * Real.sqrt (energy p v n) := by
  have h : (∑ t ∈ range n, dot p (u t) (v t))^2 ≤ energy p u n * energy p v n := by
    refine sum_sq_le_sum_mul_sum_of_sq_le_mul (range n)
      (fun i _ => sq_nonnegative hp (u i)) (fun i _ => sq_nonnegative hp (v i)) ?_
    intro t _
    unfold dot sq
    refine sum_sq_le_sum_mul_sum_of_sq_le_mul univ
      (fun i _ => mul_nonneg (hp i) (sq_nonneg _))
      (fun i _ => mul_nonneg (hp i) (sq_nonneg _)) ?_
    intro i _
    exact le_of_eq (by ring)
  have a := Real.sqrt_le_sqrt h
  rwa [Real.sqrt_sq_eq_abs, Real.sqrt_mul (energy_nonneg hp _ _)] at a

private theorem gap (hp : ∀ i, 0 ≤ p i) (u v : ℕ → Ω → ℝ) (n : ℕ) :
    (Real.sqrt (energy p u n) - Real.sqrt (energy p v n))^2 ≤
      energy p (fun t i => u t i + v t i) n := by
  have h : energy p (fun t i => u t i + v t i) n =
      energy p u n + energy p v n + 2 * ∑ t ∈ range n, dot p (u t) (v t) := by
    unfold energy sq dot
    simp only [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    exact sum_congr rfl fun i _ => by ring
  rw [h]
  have hs := (abs_le.mp (schwarz hp u v n)).1
  nlinarith only [hs, Real.sq_sqrt (energy_nonneg hp u n),
    Real.sq_sqrt (energy_nonneg hp v n)]

/-- A is the true advantage. Only its zero moment against the conditional
miss is needed. The raw miss is A + e - e'. -/
theorem sharp_floor (hp : ∀ i, 0 ≤ p i) {n : ℕ} (hn : 0 < n)
    (hx : keepsPast x (n+1)) (he : ∀ t < n+1, visible (x t) (e t))
    (terminal : ∀ i, e (n+1) i = 0) (a : ℕ → Ω → ℝ)
    (ha : ∀ t < n+1, dot p (a t) (level p x e t) = 0) :
    C p x e (n+1) / n +
      (Real.sqrt (energy p a (n+1)) - Real.sqrt (C p x e (n+1)))^2 ≤
      energy p (fun t i => a t i + e t i - e (t+1) i) (n+1) := by
  have split : energy p (fun t i => a t i + e t i - e (t+1) i) (n+1) =
      energy p (level p x e) (n+1) +
        energy p (fun t i => a t i + err p x e t i) (n+1) := by
    unfold energy
    rw [← sum_add_distrib]
    refine sum_congr rfl fun t ht => ?_
    have h₁ := ha t (mem_range.mp ht)
    have h₂ := orthog (e := e) hp (predictable p x e t)
    have zero : dot p (a t) (level p x e t) + dot p (err p x e t) (level p x e t) = 0 := by rw [h₁, h₂, add_zero]
    rw [← add_zero (_ + sq p _), ← mul_zero 2, ← zero]
    unfold sq dot
    simp only [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by unfold err; ring
  rw [split]
  refine add_le_add ?_ (gap hp a (err p x e) (n+1))
  have b := length_bound hp hx he terminal
  unfold energy
  rw [sum_range_succ']
  apply (div_le_iff₀ (by exact_mod_cast hn : (0 : ℝ) < n)).mpr
  rw [mul_comm]
  exact b.trans (mul_le_mul_of_nonneg_left
    (le_add_of_nonneg_right (sq_nonnegative hp _)) (Nat.cast_nonneg _))

/-- The cost at a population root is controlled by how closely levels
could have been fit and the size of the predictable miss together. -/
theorem root_sharp (hp : ∀ i, 0 ≤ p i) {n : ℕ}
    (he : ∀ t < n, visible (x t) (e t)) (terminal : ∀ i, e n i = 0)
    (h : ℕ → Ω → ℝ) (hm : ∑ t ∈ range n, dot p (h t) (level p x e t) ≤ 0) :
    let D := energy p (fun t i => e t i - h t i) n
    let M := energy p (level p x e) n
    C p x e n + sq p (e 0) ≤ 2 * Real.sqrt D * Real.sqrt M - M := by
  let u := fun t i => e t i - h t i
  have g : (∑ t ∈ range n, sq p (fun i => e t i - h t i - level p x e t i)) =
      energy p u n + energy p (level p x e) n -
        2 * ∑ t ∈ range n, dot p (u t) (level p x e t) := by
    unfold energy sq dot
    simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    refine sum_congr rfl fun t _ => sum_congr rfl fun i _ => ?_
    unfold u
    ring
  have a := compare hp n he h
  have hz : sq p (e n) = 0 := by simp [sq, terminal]
  rw [hz, g] at a
  change C p x e n - (0 - sq p (e 0)) =
    energy p u n - _ + _ at a
  have hcs := (le_abs_self _).trans (schwarz hp u (level p x e) n)
  change C p x e n + sq p (e 0) ≤ 2 * Real.sqrt (energy p u n) *
    Real.sqrt (energy p (level p x e) n) - energy p (level p x e) n
  linarith only [a, hm, hcs]

end
end ResidualCredit

#print axioms ResidualCredit.compare
#print axioms ResidualCredit.root_le
#print axioms ResidualCredit.cumulative
#print axioms ResidualCredit.length_bound
#print axioms ResidualCredit.sharp_floor
#print axioms ResidualCredit.root_sharp
