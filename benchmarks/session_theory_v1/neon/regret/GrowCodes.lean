import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Finset.Fold
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Codes stand for ways of going on. `v c b` is the mass-weighted pay, above a default way,
of code `c` at the belief before the drop `b`. A set of codes pays `∑ b, max(0, best in the set)`. -/
namespace GrowCodes
open Finset

variable {B C : Type*} [Fintype B] [DecidableEq C]

/-- pay of a set of codes at one belief, the default way being always there -/
noncomputable def at1 (v : C → B → ℝ) (S : Finset C) (b : B) : ℝ :=
  S.fold max 0 (fun c => v c b)

noncomputable def pay (v : C → B → ℝ) (S : Finset C) : ℝ := ∑ b, at1 v S b

lemma at1_insert (v : C → B → ℝ) (S : Finset C) (c : C) (b : B) :
    at1 v (insert c S) b = max (v c b) (at1 v S b) := by
  unfold at1; exact Finset.fold_insert_idem

lemma at1_nonneg (v : C → B → ℝ) (S : Finset C) (b : B) : 0 ≤ at1 v S b := by
  unfold at1; exact (Finset.le_fold_max 0).2 (Or.inl le_rfl)

/-- At one belief the gains of adding the codes of `O` singly sum to at least the whole gap. -/
lemma gap1 (v : C → B → ℝ) (S O : Finset C) (b : B) :
    at1 v O b - at1 v S b ≤ ∑ c ∈ O, (at1 v (insert c S) b - at1 v S b) := by
  have h0 : ∀ c ∈ O, 0 ≤ at1 v (insert c S) b - at1 v S b := fun c _ => by
    rw [at1_insert]; linarith [le_max_right (v c b) (at1 v S b)]
  have hs := Finset.sum_nonneg h0
  suffices h : at1 v O b ≤ at1 v S b + ∑ c ∈ O, (at1 v (insert c S) b - at1 v S b) by linarith
  refine (Finset.fold_max_le _).2 ⟨by linarith [at1_nonneg v S b], fun c hc => ?_⟩
  have h1 := Finset.single_le_sum h0 hc
  have h2 : v c b ≤ at1 v (insert c S) b := by rw [at1_insert]; exact le_max_left _ _
  linarith

lemma gap (v : C → B → ℝ) (S O : Finset C) :
    pay v O - pay v S ≤ ∑ c ∈ O, (pay v (insert c S) - pay v S) := by
  unfold pay
  simp_rw [← Finset.sum_sub_distrib]
  rw [Finset.sum_comm]
  exact Finset.sum_le_sum fun b _ => gap1 v S O b

/-- One added code, best up to a reading error `e`, closes a `1/K` share of the gap to ANY set
of at most `K` codes. -/
theorem step (v : C → B → ℝ) (S O : Finset C) (K : ℕ) (hK : 0 < K) (hO : O.card ≤ K)
    (c : C) (e : ℝ) (he : 0 ≤ e)
    (hmono : pay v S ≤ pay v (insert c S) + e)
    (hc : ∀ o ∈ O, pay v (insert o S) ≤ pay v (insert c S) + e) :
    pay v O - pay v (insert c S) ≤ (1 - 1 / (K:ℝ)) * (pay v O - pay v S) + e := by
  have hKr : (0:ℝ) < K := by exact_mod_cast hK
  have h1 : pay v O - pay v S ≤ O.card * (pay v (insert c S) + e - pay v S) := by
    refine (gap v S O).trans ?_
    rw [← nsmul_eq_mul]
    exact Finset.sum_le_card_nsmul _ _ _ fun o ho => by linarith [hc o ho]
  have h2 : (O.card:ℝ) * (pay v (insert c S) + e - pay v S)
      ≤ K * (pay v (insert c S) + e - pay v S) :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast hO) (by linarith)
  have h3 : (pay v O - pay v S) / K ≤ pay v (insert c S) + e - pay v S := by
    rw [div_le_iff₀ hKr]; linarith
  have h4 : (1 - 1 / (K:ℝ)) * (pay v O - pay v S)
      = (pay v O - pay v S) - (pay v O - pay v S) / K := by ring
  linarith

/-- Growing: after `n` codes the loss to the best `K` codes is at most `(1-1/K)^n` of what they
gain, plus the reading errors. -/
theorem grow (v : C → B → ℝ) (O : Finset C) (K : ℕ) (hK : 0 < K) (hO : O.card ≤ K)
    (S : ℕ → Finset C) (c : ℕ → C) (e : ℝ) (he : 0 ≤ e) (h0 : S 0 = ∅)
    (hS : ∀ n, S (n+1) = insert (c n) (S n))
    (hmono : ∀ n, pay v (S n) ≤ pay v (S (n+1)) + e)
    (hc : ∀ n, ∀ o ∈ O, pay v (insert o (S n)) ≤ pay v (S (n+1)) + e) (n : ℕ) :
    pay v O - pay v (S n) ≤ (1 - 1 / (K:ℝ)) ^ n * pay v O + n * e := by
  have hK1 : (1:ℝ) ≤ K := by exact_mod_cast hK
  have hq0 : 0 ≤ 1 - 1 / (K:ℝ) := by
    have := (div_le_one (by linarith : (0:ℝ) < K)).2 hK1; linarith
  have hq1 : 1 - 1 / (K:ℝ) ≤ 1 := by
    have : 0 ≤ 1 / (K:ℝ) := by positivity
    linarith
  induction n with
  | zero => simp [h0, pay, at1]
  | succ n ih =>
    have hs := step v (S n) O K hK hO (c n) e he (by rw [← hS]; exact hmono n)
      (by intro o ho; rw [← hS]; exact hc n o ho)
    rw [← hS] at hs
    have h1 := mul_le_mul_of_nonneg_left ih hq0
    have h2 : (1 - 1 / (K:ℝ)) * (n * e) ≤ n * e :=
      mul_le_of_le_one_left (by positivity) hq1
    push_cast
    rw [pow_succ]
    nlinarith [h1, h2, hs]

/-- Fixed size `K`: if no single swap gains more than `e`, the set has at least half of the gain
of any other `K` codes, less `K e / 2`. One belief first. -/
lemma swap1 {K : ℕ} (o : Fin K → ℝ) (M Mo : ℝ) (hM : 0 ≤ M) (i j : Fin K)
    (T : Fin K → ℝ) (hTo : ∀ k, o k ≤ T k) (hT0 : ∀ k, 0 ≤ T k)
    (hTi : ∀ k, k ≠ i → M ≤ T k) (hj : Mo = o j) :
    Mo - 2 * M ≤ ∑ k, (T k - M) := by
  classical
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  have hr : ∀ k ∈ Finset.univ.erase i, 0 ≤ T k - M := fun k hk => by
    linarith [hTi k (Finset.ne_of_mem_erase hk)]
  by_cases hij : j = i
  · subst hij; have := Finset.sum_nonneg hr; linarith [hTo j]
  · have := Finset.single_le_sum hr (Finset.mem_erase.2 ⟨hij, Finset.mem_univ j⟩)
    linarith [hTo j, hT0 i]

noncomputable def best {K : ℕ} (s : Fin K → ℝ) : ℝ := Finset.univ.fold max 0 s

lemma le_best {K : ℕ} (s : Fin K → ℝ) (k : Fin K) : s k ≤ best s :=
  (Finset.le_fold_max _).2 (Or.inr ⟨k, Finset.mem_univ k, le_rfl⟩)
lemma best_nonneg {K : ℕ} (s : Fin K → ℝ) : 0 ≤ best s :=
  (Finset.le_fold_max _).2 (Or.inl le_rfl)
lemma best_cases {K : ℕ} (s : Fin K → ℝ) : best s = 0 ∨ ∃ k, best s = s k := by
  rcases (Finset.le_fold_max (best s)).1 (le_refl (best s)) with h | ⟨k, _, h⟩
  · exact Or.inl (le_antisymm h (best_nonneg s))
  · exact Or.inr ⟨k, le_antisymm h (le_best s k)⟩

lemma swapB {K : ℕ} (s o : Fin K → ℝ) :
    best o - 2 * best s ≤ ∑ k, (best (Function.update s k (o k)) - best s) := by
  set T := fun k => best (Function.update s k (o k))
  have hTo : ∀ k, o k ≤ T k := fun k => by
    have := le_best (Function.update s k (o k)) k; simpa [T] using this
  have hT0 : ∀ k, 0 ≤ T k := fun k => best_nonneg _
  have hkeep : ∀ i k, k ≠ i → s i ≤ T k := fun i k h => by
    have := le_best (Function.update s k (o k)) i
    rwa [Function.update_of_ne (Ne.symm h)] at this
  have hM := best_nonneg s
  rcases best_cases s with hs | ⟨i, hs⟩
  · have h0 : ∀ k ∈ Finset.univ, 0 ≤ T k - best s := fun k _ => by rw [hs]; linarith [hT0 k]
    have hsum := Finset.sum_nonneg h0
    rcases best_cases o with ho | ⟨j, ho⟩
    · rw [ho]; linarith
    · have := Finset.single_le_sum h0 (Finset.mem_univ j); linarith [hTo j]
  · rcases best_cases o with ho | ⟨j, ho⟩
    · rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      have := Finset.sum_nonneg (s := Finset.univ.erase i) (f := fun k => T k - best s)
        (fun k hk => by rw [hs]; linarith [hkeep i k (Finset.ne_of_mem_erase hk)])
      linarith [hT0 i]
    · exact swap1 o (best s) (best o) hM i j T hTo hT0
        (fun k hk => by rw [hs]; exact hkeep i k hk) ho

/-- If no single swap gains more than `e`, `K` codes have half of any other `K` codes' gain. -/
theorem swap {K : ℕ} (s o : Fin K → B → ℝ) (e : ℝ)
    (h : ∀ k, ∑ b, best (Function.update (fun i => s i b) k (o k b))
      ≤ ∑ b, best (fun i => s i b) + e) :
    ∑ b, best (fun i => o i b) ≤ 2 * ∑ b, best (fun i => s i b) + K * e := by
  have h1 := Finset.sum_le_sum fun b (_ : b ∈ (Finset.univ : Finset B)) =>
    swapB (fun i => s i b) (fun i => o i b)
  rw [Finset.sum_comm] at h1
  simp_rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at h1
  have h2 := Finset.sum_le_sum fun k (_ : k ∈ (Finset.univ : Finset (Fin K))) =>
    sub_le_iff_le_add'.2 (h k)
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul] at h1 h2
  linarith

#print axioms step
#print axioms swap
#print axioms grow
#print axioms swap1
end GrowCodes
