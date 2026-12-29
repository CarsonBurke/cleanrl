import ReachBudget

/-!
# A single bad reach, at any delay

The state stores n+1 fair commands, newest first. The relative value is
the oldest sign. Pay is this sign less its conditional mean one turn on.
The effect of truncation has unit energy at exactly length n+1.
-/

namespace ReachBudget.Late
noncomputable section
open Finset Course

abbrev State (n : ℕ) := Fin (n+1) → Bool
variable {n : ℕ}

def move (s : State n) (a : Bool) : State n := Fin.cons a (Fin.init s)

private def rotate (n : ℕ) : State n × Bool ≃ State n × Bool where
  toFun x := (move x.1 x.2, x.1 (Fin.last n))
  invFun y := (Fin.snoc (Fin.tail y.1) y.2, y.1 0)
  left_inv x := by simp [move]
  right_inv y := by simp [move]

def course (n : ℕ) : Course (State n) Bool where
  d _ := (Fintype.card (State n) : ℝ)⁻¹
  π _ _ := 1/2
  K s a y := if move s a = y then 1 else 0
  d0 _ := by positivity
  p0 _ _ := by norm_num
  k0 _ _ _ := by split <;> norm_num
  d1 := by simp
  p1 _ := by norm_num
  k1 _ _ := by simp
  stationary f := by
    have h := Fintype.sum_equiv (rotate n)
      (fun x => 1/2 * f (move x.1 x.2)) (fun y => 1/2 * f y.1) (fun _ => rfl)
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type] at h
    have aux (a : ℝ) : ∑ _ : Bool, 1/2 * a = a := by simp
    simp only [aux] at h
    simp only [ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true, ← mul_sum]
    simp only [← mul_sum] at h
    rw [h]

def sign (a : Bool) : ℝ := if a then 1 else -1
def coord (i : Fin (n+1)) (s : State n) := sign (s i)

private lemma lands (f : State n → ℝ) (s : State n) (a : Bool) :
    (course n).next f s a = f (move s a) := by
  change (∑ y, (if move s a = y then (1 : ℝ) else 0) * f y) = f (move s a)
  simp only [ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]

private lemma first (s : State n) (a : Bool) :
    (course n).next (coord 0) s a = sign a := by simp [lands, move, coord]

private lemma shift (i : Fin n) (s : State n) (a : Bool) :
    (course n).next (coord i.succ) s a = coord i.castSucc s := by
  simp [lands, move, coord, Fin.init]

private lemma shift_P (i : Fin n) :
    (course n).P (coord i.succ) = coord i.castSucc := by
  ext s
  simp only [P, shift, ← sum_mul, (course n).p1, one_mul]

private lemma first_P (n : ℕ) : (course n).P (coord 0) = 0 := by
  ext s
  simp only [P, first]
  norm_num [course, sign]

/-- In n+1 steps of prediction the stored sign passes through each slot. -/
private lemma pulled (k : ℕ) (i : Fin (n+1)) :
    (course n).carry (coord i) k =
      if h : k ≤ i.val then coord ⟨i.val-k, by omega⟩ else 0 := by
  induction k with
  | zero => simp [carry]
  | succ k ih =>
    rw [carry, ih]
    split_ifs with hk h
    · rw [show (⟨i.val-k, by omega⟩ : Fin (n+1)) = (⟨i.val-(k+1), by omega⟩ : Fin n).succ
        from Fin.ext (by simp; omega)]
      exact shift_P _
    · rw [show (⟨i.val-k, by omega⟩ : Fin (n+1)) = 0 from Fin.ext (by simp; omega)]
      exact first_P _
    · omega
    · ext s; simp [P, next]

private lemma unit (n : ℕ) :
    (course n).energy ((course n).effect (coord 0)) = 1 := by
  have h (a : Bool) : (sign a)^2 = 1 := by cases a <;> norm_num [sign]
  simpa only [energy, effect, first, first_P, Pi.zero_apply, sub_zero, h, mul_one,
    (course n).p1] using (course n).d1

private lemma later (i : Fin n) :
    (course n).energy ((course n).effect (coord i.succ)) = 0 := by
  simp [energy, effect, shift, shift_P]

def bias (n : ℕ) := coord (Fin.last n)
def pay (n : ℕ) := bias n - (course n).P (bias n)

theorem budget_one (n : ℕ) : (course n).dist (bias n) 0 = 1 := by
  have h (a : Bool) : (sign a)^2 = 1 := by cases a <;> norm_num [sign]
  simpa only [Course.dist, bias, coord, sub_zero, h, mul_one] using (course n).d1

theorem isolated (n k : ℕ) :
    (course n).energy ((course n).effect (bias n) - (course n).adv (pay n) 0 k) =
      if k = n then 1 else 0 := by
  have ht := (course n).bias_tail (r := pay n) (h := bias n) rfl 0 k
  rw [zero_add] at ht
  rw [ht, bias, pulled]
  simp only [Fin.val_last]
  split_ifs with hk he
  · subst k
    simpa using unit n
  · rw [show (⟨n-k, by omega⟩ : Fin (n+1)) = (⟨n-k-1, by omega⟩ : Fin n).succ
        from Fin.ext (by simp; omega)]
    exact later _
  · omega
  · simp [energy, effect, P, next]

end
end ReachBudget.Late

#print axioms ReachBudget.Late.budget_one
#print axioms ReachBudget.Late.isolated
