import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# When an internal change becomes visible in behavior

Finite path law. Z is a private fair sign selecting a given intervention.
The observer sees the outward record h, including pay. Its posterior mean
d of Z is characterized by matching moments against every visible function.
The calculation of that posterior from action likelihoods is outside this file.

`unbiased` gives exactly the randomized contrast in expectation.
`isometry` and `stability` show why a uniform error in a predictable
baseline is paid once. They do not bound the variance of the rewards.
-/

open Finset

namespace Bamdp.Astra.Credit

variable {Ω H : Type*} [Fintype Ω]

/-- Constant on each cell of the observer's record. -/
def Visible (h : Ω → H) (f : Ω → ℝ) : Prop :=
  ∀ x y, h x = h y → f x = f y

/-- d n is the conditional mean of Z after n actions. The moment identity
is the defining property of conditional expectation on a finite space. -/
structure Observer (Ω H : Type*) [Fintype Ω] where
  w : Ω → ℝ
  pos : ∀ x, 0 ≤ w x
  mass : ∑ x, w x = 1
  Z : Ω → ℝ
  sign : ∀ x, Z x ^ 2 = 1
  h : ℕ → Ω → H
  past : ∀ {i j : ℕ}, i ≤ j → ∀ x y, h j x = h j y → h i x = h i y
  d : ℕ → Ω → ℝ
  fresh : ∀ x, d 0 x = 0
  seen : ∀ n, Visible (h n) (d n)
  posterior : ∀ n f, Visible (h n) f → ∑ x, w x * ((Z x - d n x) * f x) = 0

namespace Observer

variable (o : Observer Ω H)

noncomputable def e (t : ℕ) (x : Ω) := o.d (t+1) x - o.d t x

/-- A predictable bet on the next change of posterior has mean zero. -/
theorem orthogonal (t : ℕ) (f : Ω → ℝ) (hf : Visible (o.h t) f) :
    ∑ x, o.w x * (o.e t x * f x) = 0 := by
  have next : Visible (o.h (t+1)) f := fun x y h => hf x y (o.past (Nat.le_succ t) x y h)
  calc
    _ = (∑ x, o.w x * ((o.Z x - o.d t x) * f x)) -
        ∑ x, o.w x * ((o.Z x - o.d (t+1) x) * f x) := by
      rw [← sum_sub_distrib]
      exact sum_congr rfl fun x _ => by unfold e; ring
    _ = 0 := by rw [o.posterior t f hf, o.posterior (t+1) f next, sub_zero]

/-- r t is paid after action t, b t is chosen before it. -/
noncomputable def estimate (r b : ℕ → Ω → ℝ) (n : ℕ) (x : Ω) : ℝ :=
  2 * ∑ t ∈ range n, (o.d (t+1) x * r t x - o.e t x * b t x)

/-- For a fair sign the right side is expected total pay under plus
minus expected total pay under minus. -/
theorem unbiased (r b : ℕ → Ω → ℝ)
    (hr : ∀ t, Visible (o.h (t+1)) (r t)) (hb : ∀ t, Visible (o.h t) (b t)) (n : ℕ) :
    ∑ x, o.w x * o.estimate r b n x =
      ∑ x, o.w x * (2 * o.Z x * ∑ t ∈ range n, r t x) := by
  simp only [estimate, mul_sum]
  rw [sum_comm, sum_comm (s := univ) (t := range n)]
  refine sum_congr rfl fun t _ => ?_
  have a := o.posterior (t+1) (r t) (hr t)
  have c := o.orthogonal t (b t) (hb t)
  rw [← sub_eq_zero, ← sum_sub_distrib]
  calc
    _ = -2 * (∑ x, o.w x * ((o.Z x - o.d (t+1) x) * r t x)) -
        2 * ∑ x, o.w x * (o.e t x * b t x) := by
      rw [mul_sum, mul_sum, ← sum_sub_distrib]
      exact sum_congr rfl fun x _ => by ring
    _ = 0 := by rw [a, c]; ring

noncomputable def gain (g : ℕ → Ω → ℝ) (n : ℕ) (x : Ω) : ℝ :=
  ∑ t ∈ range n, o.e t x * g t x

lemma gain_visible (g : ℕ → Ω → ℝ) (hg : ∀ t, Visible (o.h t) (g t)) (n : ℕ) :
    Visible (o.h n) (o.gain g n) := by
  intro x y he
  refine sum_congr rfl fun i hi => ?_
  have h1 := o.past (Nat.succ_le_of_lt (mem_range.mp hi)) x y he
  have h0 := o.past (mem_range.mp hi).le x y he
  rw [e, e, o.seen (i+1) x y h1, o.seen i x y h0, hg i x y h0]

/-- Orthogonal increments. The right side contains no cross terms. -/
theorem isometry (g : ℕ → Ω → ℝ) (hg : ∀ t, Visible (o.h t) (g t)) (n : ℕ) :
    ∑ x, o.w x * (o.gain g n x)^2 =
      ∑ t ∈ range n, ∑ x, o.w x * (o.e t x * g t x)^2 := by
  induction n with
  | zero => simp [gain]
  | succ n ih =>
    have orth := o.orthogonal n (fun x => 2 * o.gain g n x * g n x)
      (fun x y h => by simp only [o.gain_visible g hg n x y h, hg n x y h])
    rw [sum_range_succ, ← ih]
    calc
      _ = (∑ x, o.w x * (o.gain g n x)^2) + (∑ x, o.w x * (o.e n x * g n x)^2) +
          ∑ x, o.w x * (o.e n x * (2 * o.gain g n x * g n x)) := by
        rw [← sum_add_distrib, ← sum_add_distrib]
        exact sum_congr rfl fun x _ => by simp only [gain, sum_range_succ]; ring
      _ = _ := by rw [orth, add_zero]

/-- No more than one unit of expected squared change in the posterior. -/
theorem budget (n : ℕ) : (∑ t ∈ range n, ∑ x, o.w x * (o.e t x)^2) ≤ 1 := by
  have h := o.isometry (fun _ _ => 1) (fun _ _ _ _ => rfl) n
  have tel (x : Ω) : o.gain (fun _ _ => 1) n x = o.d n x := by
    simp only [gain, e, mul_one]
    simpa only [o.fresh, sub_zero] using sum_range_sub (fun t => o.d t x) n
  simp only [tel, mul_one] at h
  rw [← h]
  have orth := o.posterior n (o.d n) (o.seen n)
  have nz : 0 ≤ ∑ x, o.w x * (o.Z x - o.d n x)^2 :=
    sum_nonneg fun x _ => mul_nonneg (o.pos x) (sq_nonneg _)
  have eq : (∑ x, o.w x * (o.d n x)^2) + (∑ x, o.w x * (o.Z x - o.d n x)^2) +
      2 * (∑ x, o.w x * ((o.Z x - o.d n x) * o.d n x)) = 1 := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib, ← o.mass]
    refine sum_congr rfl fun x _ => ?_
    linarith only [congrArg (fun z => o.w x * z) (o.sign x)]
  linarith only [eq, nz, orth]

/-- The exact mean squared effect of changing the baseline. -/
theorem difference (r b c : ℕ → Ω → ℝ) (hb : ∀ t, Visible (o.h t) (b t))
    (hc : ∀ t, Visible (o.h t) (c t)) (n : ℕ) :
    ∑ x, o.w x * (o.estimate r b n x - o.estimate r c n x)^2 =
      4 * ∑ t ∈ range n, ∑ x, o.w x * (o.e t x * (c t x - b t x))^2 := by
  let g := fun t x => c t x - b t x
  have hg : ∀ t, Visible (o.h t) (g t) := by
    intro t x y h
    rw [show g t x = c t x - b t x from rfl, hc t x y h, hb t x y h]
  have eq (x : Ω) : o.estimate r b n x - o.estimate r c n x = 2 * o.gain g n x := by
    unfold estimate gain
    rw [← mul_sub, ← sum_sub_distrib]
    exact congrArg (fun z : ℝ => 2 * z) (sum_congr rfl fun t _ => by unfold g; ring)
  rw [← o.isometry g hg n, mul_sum]
  exact sum_congr rfl fun x _ => by rw [eq]; ring

/-- The bound is independent of the life length. No claim of a uniform bound
on either estimator's own second moment is made. -/
theorem stability (r b c : ℕ → Ω → ℝ) (hb : ∀ t, Visible (o.h t) (b t))
    (hc : ∀ t, Visible (o.h t) (c t)) (n : ℕ) {ε : ℝ}
    (close : ∀ t < n, ∀ x, |c t x - b t x| ≤ ε) :
    ∑ x, o.w x * (o.estimate r b n x - o.estimate r c n x)^2 ≤ 4 * ε^2 := by
  rw [o.difference r b c hb hc n]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  refine le_trans ?_ (mul_le_of_le_one_left (sq_nonneg ε) (o.budget n))
  rw [sum_mul]
  refine sum_le_sum fun t ht => ?_
  rw [sum_mul]
  refine sum_le_sum fun x _ => ?_
  rw [mul_pow, ← mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (mul_nonneg (o.pos x) (sq_nonneg _))
  simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (close t (mem_range.mp ht) x) 2

end Observer
end Bamdp.Astra.Credit

#print axioms Bamdp.Astra.Credit.Observer.unbiased
#print axioms Bamdp.Astra.Credit.Observer.stability
