import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A scalar gain with an arbitrary hidden store. The read uses only
two totals. Only the proof sees the gain, the store and its range.
-/

namespace BoundedStore
open Finset
noncomputable section

def clip (x : ℝ) := max 1 (min 2 x)

theorem valid (x : ℝ) : 1 ≤ clip x ∧ clip x ≤ 2 :=
  ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩

theorem nearer {g : ℝ} (hg : 1 ≤ g) (hg' : g ≤ 2) (x : ℝ) :
    |clip x - g| ≤ |x - g| := by
  unfold clip
  rcases le_total x 1 with h | h
  · rw [min_eq_right (by linarith : x ≤ 2), max_eq_left h,
        abs_of_nonpos (by linarith : 1-g ≤ 0), abs_of_nonpos (by linarith : x-g ≤ 0)]
    linarith
  rcases le_total x 2 with k | k
  · rw [min_eq_right k, max_eq_right h]
  rw [min_eq_left k, max_eq_right (by norm_num : (1:ℝ) ≤ 2),
      abs_of_nonneg (by linarith : 0 ≤ 2-g), abs_of_nonneg (by linarith : 0 ≤ x-g)]
  linarith

def pay (g a h h' : ℝ) := g*a - a^2/2 + h - h'

structure Memory where
  flow : ℝ
  earned : ℝ

def read (w : Memory) := clip (w.earned / w.flow)

def write (w : Memory) (r : ℝ) : Memory :=
  ⟨w.flow + read w, w.earned + (r + (read w)^2/2)⟩

def course (g : ℝ) (h : ℕ → ℝ) : ℕ → Memory
  | 0 => ⟨0,0⟩
  | n+1 =>
    let w := course g h n
    write w (pay g (read w) (h n) (h (n+1)))

theorem account (g : ℝ) (h : ℕ → ℝ) (n : ℕ) :
    0 ≤ (course g h n).flow ∧
    (course g h n).earned = g * (course g h n).flow + h 0 - h n := by
  induction n with
  | zero => simp [course]
  | succ n ih =>
    rw [course]
    simp only [write]
    constructor
    · linarith [ih.1, show 1 ≤ read (course g h n) from (valid _).1]
    · unfold pay
      rw [ih.2]
      ring

def budget (B s : ℝ) := 2 * (1+2*B)^2 / (1+B+s)

theorem spend {B s e a : ℝ} (hb : 0 ≤ B) (hs : 0 ≤ s) (ha : 1 ≤ a)
    (he : e ≤ 1) (h0 : 0 ≤ e) (hse : s*e ≤ B) :
    e^2 + budget B (s+a) ≤ budget B s := by
  have hp : 0 < 1+B+s := by positivity
  have hp' : 0 < 1+B+(s+1) := by positivity
  have hm : budget B (s+a) ≤ budget B (s+1) := by
    unfold budget
    exact div_le_div_of_nonneg_left (by positivity) hp' (by linarith)
  refine le_trans (add_le_add_right hm _) ?_
  have hu : e * (1+B+s) ≤ 1+2*B := by
    nlinarith [mul_nonneg hb (sub_nonneg.mpr he)]
  have hv := pow_le_pow_left₀ (by positivity) hu 2
  have hw := mul_le_mul_of_nonneg_left
    (show 1+B+(s+1) ≤ 2*(1+B+s) by linarith)
    (show 0 ≤ e^2*(1+B+s) by positivity)
  unfold budget
  field_simp
  nlinarith only [hw, hv]

theorem one_step {g B : ℝ} {h : ℕ → ℝ} (hg : 1 ≤ g) (hg' : g ≤ 2)
    (hb : 0 ≤ B) (hh : ∀ i j, h i - h j ≤ B) (n : ℕ) :
    (read (course g h n) - g)^2 + budget B (course g h (n+1)).flow ≤
      budget B (course g h n).flow := by
  let w := course g h n
  obtain ⟨hs, hp⟩ := account g h n
  change 0 ≤ w.flow at hs
  change w.earned = g * w.flow + h 0 - h n at hp
  have ha : 1 ≤ read w ∧ read w ≤ 2 := valid _
  have he : |read w - g| ≤ 1 := abs_le.mpr ⟨by linarith [ha.1], by linarith [ha.2]⟩
  have hd : w.flow * |read w - g| ≤ B := by
    rcases hs.eq_or_lt with hzero | hpos
    · rw [← hzero, zero_mul]
      exact hb
    refine le_trans (mul_le_mul_of_nonneg_left (nearer hg hg' (w.earned/w.flow)) hs) ?_
    rw [← abs_of_nonneg hs, ← abs_mul, abs_of_nonneg hs, mul_sub, mul_div_cancel₀ _ hpos.ne', hp]
    exact abs_le.mpr ⟨by linarith [hh n 0], by linarith [hh 0 n]⟩
  have bound := spend hb hs ha.1 he (abs_nonneg _) hd
  rw [sq_abs] at bound
  rw [course]
  exact bound

theorem lifetime {g B : ℝ} {h h' : ℕ → ℝ} (hg : 1 ≤ g) (hg' : g ≤ 2)
    (hb : 0 ≤ B) (hh : ∀ i j, h i - h j ≤ B) (start : h' 0 = h 0)
    (u : ℕ → ℝ) (N : ℕ) (finish : h N - h' N ≤ B) :
    (∑ i ∈ range N, (pay g (u i) (h' i) (h' (i+1)) -
      pay g (read (course g h i)) (h i) (h (i+1)))) ≤ 1 + 5*B := by
  have aux (n : ℕ) :
      2 * (∑ i ∈ range n, (pay g (u i) (h' i) (h' (i+1)) -
        pay g (read (course g h i)) (h i) (h (i+1)))) +
        budget B (course g h n).flow ≤ budget B 0 + 2*(h n - h' n) := by
    induction n with
    | zero => simp [course, start]
    | succ n ih =>
      rw [sum_range_succ]
      unfold pay at *
      nlinarith only [ih, one_step hg hg' hb hh n, sq_nonneg (u n - g)]
  have init : budget B 0 ≤ 2 + 8*B := by
    unfold budget
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  have hs := (account g h N).1
  have last : 0 ≤ budget B (course g h N).flow := by unfold budget; positivity
  linarith [aux N]

#print axioms lifetime
end
end BoundedStore
