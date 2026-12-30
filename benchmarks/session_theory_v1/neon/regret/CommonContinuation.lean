import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The price of one common continuation after merging two histories

A tree with n+1 turns left chooses one command and then one subtree
for each observable answer. It has no argument telling it which of the
two original histories produced that answer. The laws of the answers
may depend on the history and command.

The two masses need not sum to one. At a successor we multiply each
mass by its own likelihood, including zero, without dividing by the
chance of the answer.
-/

namespace CommonContinuation
open Finset
open scoped Classical
noncomputable section

section Extrema
variable {S A O : Type*} [Fintype S] [Nonempty S]

def best (f : S → ℝ) : ℝ := univ.sup' univ_nonempty f

def least (f : S → ℝ) : ℝ := univ.inf' univ_nonempty f

theorem at_most (f : S → ℝ) (s : S) : f s ≤ best f :=
  le_sup' (f := f) (mem_univ s)

theorem attained (f : S → ℝ) : ∃ s, best f = f s := by
  obtain ⟨s, _, h⟩ := exists_mem_eq_sup' univ_nonempty f
  exact ⟨s, h⟩

theorem least_zero_iff (f : S → ℝ) (hf : ∀ s, 0 ≤ f s) :
    least f = 0 ↔ ∃ s, f s = 0 := by
  constructor
  · intro hz
    obtain ⟨s, _, hs⟩ := exists_mem_eq_inf' univ_nonempty f
    exact ⟨s, hs.symm.trans hz⟩
  · rintro ⟨s, hs⟩
    exact le_antisymm ((inf'_le (f := f) (mem_univ s)).trans_eq hs)
      (le_inf' _ _ fun t _ => hf t)

theorem best_scale {p : ℝ} (hp : 0 ≤ p) (f : S → ℝ) :
    best (fun s => p * f s) = p * best f := by
  apply le_antisymm
  · exact sup'_le _ _ fun s _ => mul_le_mul_of_nonneg_left (at_most f s) hp
  · obtain ⟨s, hs⟩ := attained f
    rw [hs]
    exact at_most (fun s => p * f s) s

/-- Choices may vary across answers, with one choice per answer. -/
theorem best_branches [Fintype O] (c : ℝ) (f : O → S → ℝ) :
    best (fun k : O → S => c + ∑ o, f o (k o)) = c + ∑ o, best (f o) := by
  apply le_antisymm
  · exact sup'_le _ _ fun k _ =>
      add_le_add le_rfl (sum_le_sum fun o _ => at_most (f o) (k o))
  · obtain ⟨k, hk⟩ := Classical.axiomOfChoice fun o => attained (f o)
    simp_rw [hk]
    exact at_most (fun k : O → S => c + ∑ o, f o (k o)) k

theorem sub_best_pair [Fintype A] [Nonempty A] (c : ℝ) (f : A × S → ℝ) :
    c - best f = least (fun a => c - best (fun s => f (a, s))) := by
  apply le_antisymm
  · refine le_inf' _ _ fun a _ => sub_le_sub_left ?_ c
    exact sup'_le _ _ fun s _ => at_most f (a, s)
  · obtain ⟨⟨a, s⟩, h⟩ := attained f
    rw [h]
    refine (inf'_le (f := fun a => c - best (fun s => f (a, s))) (mem_univ a)).trans ?_
    exact sub_le_sub_left (at_most (fun s => f (a, s)) s) c
end Extrema

/-- A finite policy tree. At depth zero there is no decision. -/
def Tree (A O : Type) : ℕ → Type
  | 0 => Unit
  | n+1 => A × (O → Tree A O n)

instance treeFinite {A O : Type} [Fintype A] [Fintype O] :
    (n : ℕ) → Fintype (Tree A O n)
  | 0 => inferInstanceAs (Fintype Unit)
  | n+1 =>
      letI := treeFinite (A := A) (O := O) n
      inferInstanceAs (Fintype (A × (O → Tree A O n)))

instance treeNonempty {A O : Type} [Nonempty A] (n : ℕ) : Nonempty (Tree A O n) := by
  induction n with
  | zero => exact ⟨()⟩
  | succ n ih =>
    obtain ⟨k⟩ := ih
    obtain ⟨a⟩ := ‹Nonempty A›
    exact ⟨(a, fun _ => k)⟩

/-- The history may include time. The answer includes everything newly observed. -/
structure Model (H : Type*) (A O : Type) [Fintype O] where
  reward : H → A → ℝ
  prob : H → A → O → ℝ
  nn : ∀ h a o, 0 ≤ prob h a o
  total : ∀ h a, ∑ o, prob h a o = 1
  next : H → A → O → H
  terminal : H → ℝ

namespace Model
variable {H : Type*} {A O : Type} [Fintype O] (G : Model H A O)

def pay : (n : ℕ) → H → Tree A O n → ℝ
  | 0, h, _ => G.terminal h
  | n+1, h, π => G.reward h π.1 +
      ∑ o, G.prob h π.1 o * pay n (G.next h π.1 o) (π.2 o)

variable [Fintype A] [Nonempty A]

def V (n : ℕ) (h : H) : ℝ := best (G.pay n h)

def Q (n : ℕ) (h : H) (a : A) : ℝ :=
  best (fun k : O → Tree A O n => G.pay (n+1) h (a, k))

def gap (n : ℕ) (h : H) (a : A) : ℝ := G.V (n+1) h - G.Q n h a

def price (n : ℕ) (u v : ℝ) (h g : H) : ℝ :=
  u * G.V n h + v * G.V n g -
    best (fun π => u * G.pay n h π + v * G.pay n g π)

theorem Q_eq (n : ℕ) (h : H) (a : A) :
    G.Q n h a = G.reward h a + ∑ o, G.prob h a o * G.V n (G.next h a o) := by
  unfold Q
  simp only [pay]
  rw [best_branches (G.reward h a)
    (fun o k => G.prob h a o * G.pay n (G.next h a o) k)]
  exact congrArg (G.reward h a + ·) (sum_congr rfl fun o _ =>
    best_scale (G.nn h a o) (G.pay n (G.next h a o)))

theorem gap_nonneg (n : ℕ) (h : H) (a : A) : 0 ≤ G.gap n h a := by
  obtain ⟨k, hk⟩ := attained (fun k : O → Tree A O n => G.pay (n+1) h (a, k))
  rw [gap, Q, hk]
  exact sub_nonneg.mpr (at_most (G.pay (n+1) h) (a, k))

theorem V_eq (n : ℕ) (h : H) : G.V (n+1) h = best (G.Q n h) := by
  apply le_antisymm
  · obtain ⟨π, hπ⟩ := attained (G.pay (n+1) h)
    rw [V, hπ]
    exact (at_most (fun k => G.pay (n+1) h (π.1, k)) π.2).trans (at_most (G.Q n h) π.1)
  · obtain ⟨a, ha⟩ := attained (G.Q n h)
    rw [ha]
    exact sub_nonneg.mp (G.gap_nonneg n h a)

theorem terminal_price (u v : ℝ) (h g : H) : G.price 0 u v h g = 0 := by
  obtain ⟨π, hp⟩ := attained (fun π => u * G.pay 0 h π + v * G.pay 0 g π)
  obtain ⟨k, hk⟩ := attained (G.pay 0 h)
  obtain ⟨l, hl⟩ := attained (G.pay 0 g)
  rw [price, V, V, hp, hk, hl]
  simp [pay]

theorem price_nonneg (n : ℕ) {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (h g : H) :
    0 ≤ G.price n u v h g := by
  apply sub_nonneg.mpr
  exact sup'_le _ _ fun π _ =>
    add_le_add (mul_le_mul_of_nonneg_left (at_most (G.pay n h) π) hu)
      (mul_le_mul_of_nonneg_left (at_most (G.pay n g) π) hv)

/-- Only histories with positive mass constrain the common tree. -/
theorem price_zero_iff (n : ℕ) {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (h g : H) :
    G.price n u v h g = 0 ↔ ∃ π : Tree A O n,
      (u = 0 ∨ G.pay n h π = G.V n h) ∧ (v = 0 ∨ G.pay n g π = G.V n g) := by
  constructor
  · intro hz
    obtain ⟨π, hπ⟩ := attained (fun π => u * G.pay n h π + v * G.pay n g π)
    rw [price, hπ] at hz
    have h₁ : G.pay n h π ≤ G.V n h := at_most _ _
    have h₂ : G.pay n g π ≤ G.V n g := at_most _ _
    have hsum : u * (G.V n h - G.pay n h π) + v * (G.V n g - G.pay n g π) = 0 := by
      linarith
    obtain ⟨ha, hb⟩ := (add_eq_zero_iff_of_nonneg
      (mul_nonneg hu (sub_nonneg.mpr h₁)) (mul_nonneg hv (sub_nonneg.mpr h₂))).mp hsum
    exact ⟨π, (mul_eq_zero.mp ha).imp_right (fun he => (sub_eq_zero.mp he).symm),
      (mul_eq_zero.mp hb).imp_right (fun he => (sub_eq_zero.mp he).symm)⟩
  · rintro ⟨π, ha, hb⟩
    apply le_antisymm _ (G.price_nonneg n hu hv h g)
    apply sub_nonpos.mpr
    have h₁ : u * G.V n h = u * G.pay n h π := by rcases ha with e | e <;> simp [e]
    have h₂ : v * G.V n g = v * G.pay n g π := by rcases hb with e | e <;> simp [e]
    rw [h₁, h₂]
    exact at_most (fun k => u * G.pay n h k + v * G.pay n g k) π

/-- For a given command the same subtree is used in both summands at o. -/
theorem common_branches (n : ℕ) (u v : ℝ) (h g : H) (a : A) :
    best (fun k : O → Tree A O n =>
      u * G.pay (n+1) h (a, k) + v * G.pay (n+1) g (a, k)) =
    u * G.reward h a + v * G.reward g a +
    ∑ o, best (fun π =>
      u * G.prob h a o * G.pay n (G.next h a o) π +
      v * G.prob g a o * G.pay n (G.next g a o) π) := by
  rw [← best_branches (u * G.reward h a + v * G.reward g a)
    (fun o π => u * G.prob h a o * G.pay n (G.next h a o) π +
      v * G.prob g a o * G.pay n (G.next g a o) π)]
  congr 1
  funext k
  simp only [pay, mul_add, mul_sum, sum_add_distrib, mul_assoc]
  ring

/-- The joint optimum is taken over whole trees. The recurrence is derived
by separating the observable branches after the common root command. -/
theorem price_step (n : ℕ) (u v : ℝ) (h g : H) :
    G.price (n+1) u v h g = least (fun a =>
      u * G.gap n h a + v * G.gap n g a +
        ∑ o, G.price n (u * G.prob h a o) (v * G.prob g a o)
          (G.next h a o) (G.next g a o)) := by
  rw [price]
  refine Eq.trans (sub_best_pair (u * G.V (n+1) h + v * G.V (n+1) g)
    (fun π : A × (O → Tree A O n) =>
      u * G.pay (n+1) h π + v * G.pay (n+1) g π)) ?_
  congr 1
  funext a
  rw [G.common_branches]
  simp only [gap, Q_eq, price, mul_sub, mul_add, mul_sum, sum_sub_distrib,
    sum_add_distrib, mul_assoc]
  ring

theorem price_scale (n : ℕ) (u v : ℝ) {p : ℝ} (hp : 0 ≤ p) (h g : H) :
    G.price n (u * p) (v * p) h g = p * G.price n u v h g := by
  have he : (fun π => u * p * G.pay n h π + v * p * G.pay n g π) =
      (fun π => p * (u * G.pay n h π + v * G.pay n g π)) := by
    funext π
    ring
  unfold price
  rw [he, best_scale hp (fun π => u * G.pay n h π + v * G.pay n g π)]
  ring

/-- A common answer law can still depend on the command. When the laws
differ, each mass must instead carry its own likelihood as in price_step. -/
theorem equal_law (n : ℕ) (u v : ℝ) (h g : H)
    (he : ∀ a o, G.prob h a o = G.prob g a o) :
    G.price (n+1) u v h g = least (fun a =>
      u * G.gap n h a + v * G.gap n g a +
        ∑ o, G.prob h a o * G.price n u v (G.next h a o) (G.next g a o)) := by
  rw [price_step]
  congr 1
  funext a
  refine congrArg (_ + ·) (sum_congr rfl fun o _ => ?_)
  rw [← he a o, G.price_scale n u v (G.nn h a o)]

theorem branch_free_iff (n : ℕ) {u v p q : ℝ}
    (hu : 0 < u) (hv : 0 < v) (hp : 0 ≤ p) (hq : 0 ≤ q) (h g : H) :
    G.price n (u * p) (v * q) h g = 0 ↔
      (0 < p → 0 < q → G.price n u v h g = 0) := by
  rw [G.price_zero_iff n (mul_nonneg hu.le hp) (mul_nonneg hv.le hq)]
  rcases hp.eq_or_lt with h₀ | hp
  · subst p
    obtain ⟨π, hπ⟩ := attained (G.pay n g)
    exact ⟨fun _ hbad => False.elim (lt_irrefl _ hbad),
      fun _ => ⟨π, .inl (mul_zero _), .inr hπ.symm⟩⟩
  rcases hq.eq_or_lt with h₀ | hq
  · subst q
    obtain ⟨π, hπ⟩ := attained (G.pay n h)
    exact ⟨fun _ _ hbad => False.elim (lt_irrefl _ hbad),
      fun _ => ⟨π, .inr hπ.symm, .inl (mul_zero _)⟩⟩
  rw [G.price_zero_iff n hu.le hv.le]
  simp [hu.ne', hv.ne', hp.ne', hq.ne', hp, hq]

/-- Zero cost requires a shared optimal command and a common optimum again
after each answer that both histories can produce under that command. -/
theorem free_step_iff (n : ℕ) {u v : ℝ} (hu : 0 < u) (hv : 0 < v) (h g : H) :
    G.price (n+1) u v h g = 0 ↔ ∃ a,
      G.gap n h a = 0 ∧ G.gap n g a = 0 ∧
      ∀ o, 0 < G.prob h a o → 0 < G.prob g a o →
        G.price n u v (G.next h a o) (G.next g a o) = 0 := by
  have h₁ (a : A) := mul_nonneg hu.le (G.gap_nonneg n h a)
  have h₂ (a : A) := mul_nonneg hv.le (G.gap_nonneg n g a)
  have hc (a : A) (o : O) := G.price_nonneg n (mul_nonneg hu.le (G.nn h a o))
    (mul_nonneg hv.le (G.nn g a o)) (G.next h a o) (G.next g a o)
  rw [G.price_step, least_zero_iff _ (fun a => add_nonneg (add_nonneg (h₁ a) (h₂ a))
    (sum_nonneg fun o _ => hc a o))]
  refine exists_congr fun a => ?_
  rw [add_eq_zero_iff_of_nonneg (add_nonneg (h₁ a) (h₂ a)) (sum_nonneg fun o _ => hc a o),
    add_eq_zero_iff_of_nonneg (h₁ a) (h₂ a), sum_eq_zero_iff_of_nonneg (fun o _ => hc a o)]
  simp only [mul_eq_zero, hu.ne', hv.ne', false_or, and_assoc, mem_univ, forall_true_left]
  exact and_congr_right fun _ => and_congr_right fun _ =>
    forall_congr' fun o => G.branch_free_iff n hu hv (G.nn h a o) (G.nn g a o) _ _

end Model

#print axioms best_branches
#print axioms Model.Q_eq
#print axioms Model.V_eq
#print axioms Model.gap_nonneg
#print axioms Model.terminal_price
#print axioms Model.price_nonneg
#print axioms Model.price_zero_iff
#print axioms Model.common_branches
#print axioms Model.price_step
#print axioms Model.price_scale
#print axioms Model.equal_law
#print axioms Model.free_step_iff

end
end CommonContinuation
