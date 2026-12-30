import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.BigOperators

/-! An exponential peak for an explicit list of visible-symbol masks.
The most recent bit is first. A true bit writes the word's own name. -/
namespace NarrowPeak
noncomputable section
open Finset Real
abbrev Mask (n : ℕ) := Fin n → Bool

def age : (n : ℕ) → Mask n → ℝ
  | 0, _ => 0
  | n+1, x => if x 0 then 0 else 1 + age n (Fin.tail x)

/-- Sum of the numbers of earlier emissions at the issuing name,
including the count at the next word. -/
def cost : (n : ℕ) → Mask n → ℝ
  | 0, _ => 0
  | n+1, x => cost n (Fin.tail x) + age (n+1) x

theorem split {n : ℕ} (f : Mask (n+1) → ℝ) :
    (∑ x, f x) = (∑ x : Mask n, f (Fin.cons true x)) +
                    ∑ x : Mask n, f (Fin.cons false x) := by
  rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => Bool)) f,
    Fintype.sum_prod_type, Fintype.sum_bool]
  rfl

theorem number (n : ℕ) : (∑ _x : Mask n, (1:ℝ)) = 2^n := by
  induction n with
  | zero => simp [Mask]
  | succ n ih => rw [split, ih, pow_succ]; ring

theorem avg (n : ℕ) :
    (∑ x, age n x) ≤ 2^n ∧ (∑ x, cost n x) ≤ n * (2:ℝ)^n := by
  induction n with
  | zero => simp [age, cost]
  | succ n ih =>
    have a : (∑ x, age (n+1) x) ≤ 2^(n+1) := by
      rw [split]
      simp only [age, Fin.cons_zero, Fin.tail_cons, ite_true, Bool.false_eq_true,
        ite_false, sum_const_zero, zero_add, sum_add_distrib, number, pow_succ]
      linarith only [ih.1]
    refine ⟨a, ?_⟩
    simp only [cost, sum_add_distrib]
    have h : (∑ x : Mask (n+1), cost n (Fin.tail x)) =
        (∑ x, cost n x) + (∑ x, cost n x) := by
      rw [split]
      simp only [Fin.tail_cons]
    rw [h, Nat.cast_succ, pow_succ]
    rw [pow_succ] at a
    linarith only [ih.2,a]

theorem nn (n : ℕ) (x : Mask n) : 0 ≤ age n x ∧ 0 ≤ cost n x := by
  induction n with
  | zero => simp [age,cost]
  | succ n ih =>
    have h := ih (Fin.tail x)
    have a : 0 ≤ age (n+1) x := by
      rw [age]
      split
      · exact le_rfl
      · exact add_nonneg zero_le_one h.1
    rw [cost]
    exact ⟨a,add_nonneg h.2 a⟩

def good (n : ℕ) : Finset (Mask n) :=
  univ.filter (fun x => cost n x ≤ 2*((n:ℝ)+1))

theorem many (n : ℕ) : (2:ℝ)^n ≤ 2 * (good n).card := by
  have h (x : Mask n) : 2*((n:ℝ)+1) * (1:ℝ) ≤ cost n x +
      2*((n:ℝ)+1)*(if cost n x ≤ 2*((n:ℝ)+1) then (1:ℝ) else 0) := by
    split
    · linarith only [(nn n x).2]
    · linarith
  have h' := sum_le_sum (s := univ) (fun x _ => h x)
  rw [← mul_sum, number, sum_add_distrib, ← mul_sum, ← sum_filter,
      sum_const, nsmul_eq_mul, mul_one] at h'
  change 2*((n:ℝ)+1) * 2^n ≤ (∑ x, cost n x) + 2*((n:ℝ)+1)*(good n).card at h'
  apply le_of_mul_le_mul_left _ (by positivity : 0 < (n:ℝ)+1)
  linarith only [h', (avg n).2, show 0 ≤ (2:ℝ)^n by positivity]

/-- Actual distinct-word likelihood divided by uniform word likelihood.
Each next word has not occurred anywhere in the prefix. -/
def rel (d : ℝ) : (n : ℕ) → Mask n → ℝ
  | 0, _ => 1
  | n+1, x => rel d n (Fin.tail x) * (d / (d + 2*age (n+1) x))

theorem lower {d : ℝ} (hd : 0 < d) (n : ℕ) (x : Mask n) :
    exp (-(2*cost n x/d)) ≤ rel d n x := by
  induction n with
  | zero => simp [cost,rel]
  | succ n ih =>
    have ha := (nn (n+1) x).1
    have factor : exp (-(2*age (n+1) x/d)) ≤ d / (d+2*age (n+1) x) := by
      rw [exp_neg, ← one_div, div_le_div_iff₀ (exp_pos _) (by positivity)]
      have h := mul_le_mul_of_nonneg_left (add_one_le_exp (2*age (n+1) x/d)) hd.le
      rw [mul_add, mul_div_cancel₀ _ hd.ne'] at h
      linarith only [h]
    rw [cost, mul_add, add_div, neg_add, exp_add, rel]
    exact mul_le_mul (ih _) factor (exp_pos _).le ((exp_pos _).le.trans (ih _))

theorem loss_mass {n : ℕ} {d : ℝ} (hd : (n:ℝ)+1 ≤ d)
    (x : Mask n) (hx : x ∈ good n) : 1 ≤ exp 4 * rel d n x := by
  have pos : 0 < d := lt_of_lt_of_le (by positivity) hd
  have h : 2*cost n x / d ≤ 4 :=
    (div_le_iff₀ pos).mpr (by linarith only [(mem_filter.mp hx).2,hd])
  have h' := (exp_le_exp.mpr (neg_le_neg h)).trans (lower pos n x)
  rw [exp_neg, ← one_div, div_le_iff₀ (exp_pos _), mul_comm] at h'
  exact h'

/-- An exact merged class still predicts the repeat of each earlier word.
The last token overwrote. A previous keeper scores above 1/d, a previous
writer at most 1/d. -/
theorem separation {n : ℕ} {C : Type*} {d : ℝ} (hd : 1 < d)
    (alive : Finset (Mask n)) (idx : Mask n → C) (read : C → Fin n → ℝ)
    (write : ∀ x ∈ alive, ∀ i, x i = true → read (idx x) i ≤ 1/d)
    (keep : ∀ x ∈ alive, ∀ i, x i = false → read (idx x) i = 3/(d+2)) :
    Set.InjOn idx (alive : Set (Mask n)) := by
  have sep : 1/d < 3/(d+2) := by
    rw [div_lt_div_iff₀ (by linarith : 0 < d) (by linarith : 0 < d+2)]
    linarith
  intro x hx y hy h
  funext i
  have a := write x hx i
  have b := keep x hx i
  rw [h] at a b
  cases p : x i <;> cases q : y i
  · rfl
  · linarith only [sep, b p, write y hy i q]
  · linarith only [sep, a p, keep y hy i q]
  · rfl

/-- At the prefix of the drop the full relative likelihood is no
larger than the prefix's, since every subsequent factor is at most one. -/
theorem shorter {d : ℝ} (hd : 0 < d) (n : ℕ) (x : Mask (n+1)) :
    rel d (n+1) x ≤ rel d n (Fin.tail x) := by
  rw [rel]
  have h := (nn (n+1) x).1
  exact mul_le_of_le_one_right ((exp_pos _).le.trans (lower hd n _))
    ((div_le_one (by positivity)).mpr (by linarith))

/-- Prefix evidence and removed masses both use the uniform word code
as reference. The evidence of surviving masks is at most one. -/
theorem charge {n : ℕ} {d eps : ℝ}
    {T : Type*} [Fintype T] [DecidableEq T] (lost : Finset (Mask n))
    (exit : Mask n → T) (pre : Mask n → ℝ)
    (mass removed price : T → ℝ)
    (earlier : ∀ x ∈ lost, rel d n x ≤ pre x)
    (funds : ∀ t, (∑ x ∈ lost, if exit x = t then pre x else 0) ≤
       2^(n+1) * removed t)
    (ratio : ∀ t, removed t = mass t * price t)
    (denom : ∀ t, mass t ≤ 1) (pos : ∀ t, 0 ≤ price t)
    (budget : ∑ t, price t ≤ eps) :
    (∑ x ∈ lost, rel d n x) ≤ 2^(n+1)*eps := by
  calc
    _ ≤ ∑ x ∈ lost, pre x := sum_le_sum earlier
    _ = ∑ t, ∑ x ∈ lost, if exit x = t then pre x else 0 := by
      rw [sum_comm]
      simp
    _ ≤ ∑ t, 2^(n+1)*price t := by
      refine sum_le_sum fun t _ => (funds t).trans ?_
      rw [ratio t]
      exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_left (pos t) (denom t))
        (by positivity)
    _ ≤ _ := by rw [← mul_sum]; exact mul_le_mul_of_nonneg_left budget (by positivity)

/-- Each removed mask is charged once. A prefix charge is at least
its full relative likelihood divided by the number of prior masks,
since every unseen-word factor is at most one. -/
theorem peak {n : ℕ} {d eps : ℝ} (hd : (n:ℝ)+1 ≤ d) (hd' : 1 < d)
    {C : Type*} [Fintype C] [DecidableEq C]
    (alive : Finset (Mask n)) (idx : Mask n → C) (read : C → Fin n → ℝ)
    (write : ∀ x ∈ alive, ∀ i, x i = true → read (idx x) i ≤ 1/d)
    (keep : ∀ x ∈ alive, ∀ i, x i = false → read (idx x) i = 3/(d+2))
    (budget : (∑ x ∈ good n \ alive, rel d n x) ≤ 2^(n+1)*eps) :
    (1/4-exp 4 * eps)*2^(n+1) ≤ (Fintype.card C : ℝ) := by
  have gone := sum_le_sum (s := good n \ alive)
    (fun x hx => loss_mass hd x (mem_sdiff.mp hx).1)
  rw [sum_const,nsmul_eq_mul,mul_one,← mul_sum] at gone
  have g := gone.trans (mul_le_mul_of_nonneg_left budget (exp_pos _).le)
  have inj := separation hd' alive idx read write keep
  have cap : (alive.card : ℝ) ≤ (Fintype.card C : ℝ) := by
    have h := card_le_univ (alive.image idx)
    rw [card_image_of_injOn inj] at h
    exact_mod_cast h
  have cover : ((good n).card : ℝ) ≤ ((good n \ alive).card : ℝ) + alive.card := by
    exact_mod_cast (show (good n).card ≤ (good n \ alive).card + alive.card from
      calc
        _ ≤ ((good n \ alive) ∪ alive).card := card_le_card (by
          intro i hi
          by_cases ha : i ∈ alive
          · exact mem_union_right _ ha
          · exact mem_union_left _ (mem_sdiff.mpr ⟨hi,ha⟩))
        _ ≤ _ := card_union_le _ _)
  rw [pow_succ] at g ⊢
  linarith only [g,cap,cover,many n]

#print axioms charge
#print axioms peak

end
end NarrowPeak
