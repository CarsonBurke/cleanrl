import CellBits
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic

/-!
# What the retained message can tell about a hidden index

Item 311, one round conditional on any supplied past. A fresh uniform sign
vector X is compressed to W. The channel is the same for every candidate
index and writes before the label Y is seen. Given X and index i, Y has
mean ρ Xᵢ. The null law replaces Y by an independent fair sign.

Only the joint record (W,Y) is compared. The results allow randomized
writers, unused messages and a posterior on the index inherited from the
past. No independence between successive choices of channel is required.
-/

namespace IndexNews
open Finset Real
noncomputable section

variable {I W : Type*}

/-- A common channel from the fresh signs into a finite set of messages. -/
structure Channel (I W : Type*) where
  messages : Finset W
  send : (I → Bool) → W → ℝ
  nonneg : ∀ x w, 0 ≤ send x w
  total : ∀ x, ∑ w ∈ messages, send x w = 1

/-- The binary law with mean t. -/
def label (t : ℝ) (y : Bool) : ℝ := (1 + CellBits.sign y * t) / 2

def price (ρ : ℝ) : ℝ := -log (1 - ρ^2)

/-- Reverse KL from a fair label to the label with mean t. A common
message probability q multiplies both densities. -/
theorem binary {q t : ℝ} (hq : 0 ≤ q) (ht : |t| < 1) :
    (∑ y, q * label 0 y * log (q * label 0 y / (q * label t y))) =
      q * price t / 2 := by
  rcases hq.eq_or_lt with h | h
  · simp [← h]
  have hp : 0 < 1 + t := by linarith [(abs_lt.mp ht).1]
  have hm : 0 < 1 - t := by linarith [(abs_lt.mp ht).2]
  have he (s : ℝ) (hs : 0 < s) : q * (1/2) / (q * (s/2)) = s⁻¹ := by
    field_simp
  rw [Fintype.sum_bool]
  simp only [label, CellBits.sign, ite_true, Bool.false_eq_true, ite_false,
    one_mul, neg_one_mul, neg_zero, add_zero, ← sub_eq_add_neg]
  rw [he _ hp, he _ hm, log_inv, log_inv, price,
    show 1 - t ^ 2 = (1+t)*(1-t) by ring, log_mul hp.ne' hm.ne']
  ring

/-- Concavity of log gives the secant bound on the whole interval of means. -/
theorem price_le {ρ m : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) (hm : |m| ≤ 1) :
    price (ρ * m) ≤ price ρ * m^2 := by
  have hx : 0 < 1 - ρ^2 := by nlinarith
  have hu : 0 ≤ 1 - m^2 := by nlinarith [sq_abs m, abs_nonneg m]
  have h := strictConcaveOn_log_Ioi.concaveOn.2
    (show 1 - ρ^2 ∈ Set.Ioi (0 : ℝ) from hx) (show (1 : ℝ) ∈ Set.Ioi 0 from Set.mem_Ioi.mpr zero_lt_one)
    (sq_nonneg m) hu (by ring)
  simp only [smul_eq_mul, log_one, mul_zero, add_zero] at h
  rw [show m^2 * (1 - ρ^2) + (1 - m^2) * 1 = 1 - (ρ*m)^2 by ring] at h
  unfold price
  linarith

namespace Channel
variable [Fintype I] [DecidableEq I] (C : Channel I W)

/-- Unnormalized mass under counting measure on the sign cube. -/
def mass (w : W) := ∑ x, C.send x w

def prob (w : W) := C.mass w / (Fintype.card (I → Bool) : ℝ)

def moment (w : W) (i : I) := ∑ x, C.send x w * CellBits.sign (x i)

/-- Conditional sign mean. At a zero-probability message this is zero. -/
def mean (w : W) (i : I) := C.moment w i / C.mass w

theorem mass_nonneg (w : W) : 0 ≤ C.mass w := sum_nonneg fun _ _ => C.nonneg _ _

theorem prob_nonneg (w : W) : 0 ≤ C.prob w :=
  div_nonneg (C.mass_nonneg w) (by positivity)

theorem prob_total : ∑ w ∈ C.messages, C.prob w = 1 := by
  unfold prob mass
  rw [← sum_div, sum_comm]
  simp only [C.total, sum_const, card_univ, nsmul_eq_mul, mul_one]
  exact div_self (by positivity)

theorem moment_bound (w : W) (i : I) : |C.moment w i| ≤ C.mass w := by
  have hs (b : Bool) : |CellBits.sign b| = 1 := by cases b <;> simp [CellBits.sign]
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun x _ => ?_)
  rw [abs_mul, hs, mul_one, abs_of_nonneg (C.nonneg x w)]

theorem mean_bound (w : W) (i : I) : |C.mean w i| ≤ 1 := by
  unfold mean
  rcases (C.mass_nonneg w).eq_or_lt with h | h
  · simp [← h]
  rw [abs_div, abs_of_pos h, div_le_one h]
  exact C.moment_bound w i

theorem mass_mean (w : W) (i : I) : C.mass w * C.mean w i = C.moment w i := by
  rcases (C.mass_nonneg w).eq_or_lt with h | h
  · have hn := C.moment_bound w i
    rw [← h] at hn ⊢
    rw [zero_mul, abs_nonpos_iff.mp hn]
  exact mul_div_cancel₀ _ h.ne'

/-- Joint probability by summing over all sign vectors before compression. -/
def joint (ρ : ℝ) (i : I) (w : W) (y : Bool) :=
  (∑ x, C.send x w * label (ρ * CellBits.sign (x i)) y) /
    (Fintype.card (I → Bool) : ℝ)

theorem joint_eq (ρ : ℝ) (i : I) (w : W) (y : Bool) :
    C.joint ρ i w y = C.prob w * label (ρ * C.mean w i) y := by
  have he (x : I → Bool) :
      C.send x w * label (ρ * CellBits.sign (x i)) y =
      (C.send x w + (CellBits.sign y * ρ) * (C.send x w * CellBits.sign (x i))) / 2 := by
    unfold label
    ring
  unfold joint prob
  simp_rw [he]
  rw [← sum_div, sum_add_distrib, ← mul_sum, ← mass, ← moment, ← C.mass_mean]
  unfold label
  ring

theorem joint_total (ρ : ℝ) (i : I) :
    ∑ w ∈ C.messages, ∑ y, C.joint ρ i w y = 1 := by
  have he (t : ℝ) : ∑ y, label t y = 1 := by
    simp [label, CellBits.sign]
    ring
  simp only [C.joint_eq, ← mul_sum, he, mul_one, C.prob_total]

theorem joint_pos {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1)
    (i : I) (w : W) (y : Bool) : 0 < C.joint ρ i w y ↔ 0 < C.prob w := by
  have ht : |ρ * C.mean w i| < 1 := by
    rw [abs_mul, abs_of_nonneg hρ]
    exact (mul_le_of_le_one_right hρ (C.mean_bound w i)).trans_lt h1
  have hp : 0 < label (ρ * C.mean w i) y := by
    obtain ⟨hl, hu⟩ := abs_lt.mp ht
    cases y <;> simp only [label, CellBits.sign, ite_true, Bool.false_eq_true, ite_false] <;>
      linarith
  rw [C.joint_eq, mul_pos_iff_of_pos_right hp]

/-- Reverse KL on the messages and label. Empty message fibres contribute zero. -/
def reverseKL (ρ : ℝ) (i : I) :=
  ∑ w ∈ C.messages, ∑ y, C.joint 0 i w y * log (C.joint 0 i w y / C.joint ρ i w y)

def explained (i : I) := ∑ w ∈ C.messages, C.prob w * C.mean w i ^ 2

theorem reverse_eq {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) (i : I) :
    C.reverseKL ρ i =
      (∑ w ∈ C.messages, C.prob w * (-log (1 - ρ^2 * C.mean w i ^ 2))) / 2 := by
  unfold reverseKL
  rw [sum_div]
  refine sum_congr rfl fun w _ => ?_
  have ht : |ρ * C.mean w i| < 1 := by
    rw [abs_mul, abs_of_nonneg hρ]
    exact (mul_le_of_le_one_right hρ (C.mean_bound w i)).trans_lt h1
  simp only [C.joint_eq, zero_mul]
  rw [binary (C.prob_nonneg w) ht, price, mul_pow]

theorem reverse_le {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) (i : I) :
    C.reverseKL ρ i ≤ price ρ * C.explained i / 2 := by
  rw [C.reverse_eq hρ h1, explained, mul_sum]
  refine div_le_div_of_nonneg_right (sum_le_sum fun w _ => ?_) (by norm_num)
  have h := price_le hρ h1 (C.mean_bound w i)
  rw [price, mul_pow] at h
  rw [mul_left_comm (price ρ)]
  exact mul_le_mul_of_nonneg_left h (C.prob_nonneg w)

/-- Completing the square on each message identifies the best reader
and its improvement over predicting zero. -/
theorem gain_eq (w : W) (i : I) (a : ℝ) :
    (∑ x, C.send x w * CellBits.gain (x i) a) =
      C.mass w * (C.mean w i ^ 2 - (C.mean w i - a) ^ 2) := by
  have he (x : I → Bool) : C.send x w * CellBits.gain (x i) a =
      2 * a * (C.send x w * CellBits.sign (x i)) - a^2 * C.send x w := by
    unfold CellBits.gain
    ring
  simp_rw [he]
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum, ← moment, ← mass, ← C.mass_mean]
  ring

theorem total_explained :
    (∑ i, C.explained i) =
      (∑ x, ∑ w ∈ C.messages, C.send x w * CellBits.total x (C.mean w)) /
      (Fintype.card (I → Bool) : ℝ) := by
  have he (w : W) : (∑ x, C.send x w * CellBits.total x (C.mean w)) =
      C.mass w * ∑ i, C.mean w i ^ 2 := by
    simp only [CellBits.total, mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    simpa using C.gain_eq w i (C.mean w i)
  unfold explained
  rw [sum_comm]
  conv_rhs => rw [sum_comm, sum_div]
  refine sum_congr rfl fun w _ => ?_
  rw [he, ← mul_sum, prob]
  ring

/-- A randomized writer with at most 2^R messages has a limited sum
of explained sign variances. -/
theorem budget [Nonempty I] (R : ℕ) (hR : C.messages.card ≤ 2 ^ R) :
    ∑ i, C.explained i ≤ 2 * R * log 2 := by
  have h := CellBits.randomized_uniform_cell R C.messages hR C.send
    (fun x w _ => C.nonneg x w) C.total C.mean
  rw [← sum_div, div_right_comm, ← C.total_explained] at h
  exact (div_le_div_iff_of_pos_right (by positivity : 0 < (Fintype.card I : ℝ))).mp h

/-- One-round reverse information budget, summed over all candidate indices. -/
theorem total_news [Nonempty I] (R : ℕ) (hR : C.messages.card ≤ 2 ^ R)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) :
    ∑ i, C.reverseKL ρ i ≤ -log (1 - ρ^2) * R * log 2 := by
  have hp : 0 ≤ price ρ := neg_nonneg.mpr (Real.log_nonpos (by nlinarith) (by nlinarith))
  have h := sum_le_sum (s := univ) fun i _ => C.reverse_le hρ h1 i
  rw [← sum_div, ← mul_sum] at h
  refine h.trans ?_
  have hb := mul_le_mul_of_nonneg_left (C.budget R hR) hp
  unfold price at *
  linarith

theorem uniform_news [Nonempty I] (R : ℕ) (hR : C.messages.card ≤ 2 ^ R)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (h1 : ρ < 1) :
    (∑ i, C.reverseKL ρ i) / Fintype.card I ≤
      -log (1 - ρ^2) * R * log 2 / Fintype.card I :=
  div_le_div_of_nonneg_right (C.total_news R hR hρ h1) (by positivity)

/-- For a supplied posterior π on the index, Y has mean ρ times
the posterior-weighted sign means. This is the exact expected squared
loss at the message. Dividing by two gives negative expected pay. -/
theorem posterior_loss (post : I → ℝ) (hpost : ∑ i, post i = 1) (w : W) (ρ a : ℝ) :
    (∑ i, post i * ∑ y, label (ρ * C.mean w i) y * (a - CellBits.sign y) ^ 2) =
      1 - (ρ * ∑ i, post i * C.mean w i)^2 + (a - ρ * ∑ i, post i * C.mean w i)^2 := by
  have he (t : ℝ) : (∑ y, label t y * (a - CellBits.sign y) ^ 2) = 1 + a^2 - 2*a*t := by
    rw [Fintype.sum_bool]
    simp [label, CellBits.sign]
    ring
  simp_rw [he]
  have hu (i : I) : post i * (1 + a^2 - 2 * a * (ρ * C.mean w i)) =
      post i * (1 + a^2) - 2 * a * ρ * (post i * C.mean w i) := by ring
  simp_rw [hu]
  rw [sum_sub_distrib, ← sum_mul, hpost, ← mul_sum]
  ring

private theorem orthogonal (i j : I) :
    (∑ x : I → Bool, CellBits.sign (x i) * CellBits.sign (x j)) =
      if i = j then (Fintype.card (I → Bool) : ℝ) else 0 := by
  by_cases h : i = j
  · subst j
    have he (b : Bool) : CellBits.sign b * CellBits.sign b = 1 := by
      cases b <;> simp [CellBits.sign]
    simp [he]
  let flip (x : I → Bool) (l : I) := if l = i then !(x l) else x l
  have hi : Function.Involutive flip := by
    intro x
    ext l
    by_cases hl : l = i <;> simp [flip, hl]
  let e : Equiv.Perm (I → Bool) := ⟨flip, flip, hi, hi⟩
  have hs (b : Bool) : CellBits.sign (!b) = -CellBits.sign b := by
    cases b <;> simp [CellBits.sign]
  have he (x : I → Bool) : CellBits.sign (e x i) * CellBits.sign (e x j) =
      -(CellBits.sign (x i) * CellBits.sign (x j)) := by
    change CellBits.sign (flip x i) * CellBits.sign (flip x j) = _
    simp [flip, Ne.symm h, hs]
  have hu := Equiv.sum_comp e (fun x : I → Bool => CellBits.sign (x i) * CellBits.sign (x j))
  simp only [he, sum_neg_distrib] at hu
  rw [ite_eq_right h]
  linarith

private theorem cube_energy (p : I → ℝ) :
    (∑ x : I → Bool, (∑ i, p i * CellBits.sign (x i)) ^ 2) =
      (Fintype.card (I → Bool) : ℝ) * ∑ i, p i ^ 2 := by
  have he (i : I) :
      (∑ x : I → Bool, CellBits.sign (x i) * ∑ j, p j * CellBits.sign (x j)) =
        p i * Fintype.card (I → Bool) := by
    simp_rw [mul_sum, mul_left_comm (CellBits.sign _) (p _)]
    rw [sum_comm]
    simp only [← mul_sum, orthogonal, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
  have hx (x : I → Bool) :
      (∑ i, p i * CellBits.sign (x i)) ^ 2 =
        ∑ i, p i * (CellBits.sign (x i) * ∑ j, p j * CellBits.sign (x j)) := by
    rw [sq, sum_mul]
    simp only [mul_assoc]
  simp_rw [hx]
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_sum, he]
  ring

/-- Even a reader with the whole fresh vector can explain at most the
squared norm of the supplied index weights. Compression can only reduce it. -/
theorem posterior_power (p : I → ℝ) :
    (∑ w ∈ C.messages, C.prob w * (∑ i, p i * C.mean w i)^2) ≤ ∑ i, p i ^ 2 := by
  let Z (x : I → Bool) := ∑ i, p i * CellBits.sign (x i)
  let a (w : W) := ∑ i, p i * C.mean w i
  have hm (w : W) : (∑ x, C.send x w * Z x) = C.mass w * a w := by
    simp only [Z, a, mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    simp_rw [mul_left_comm (C.send _ w) (p i)]
    rw [← mul_sum, ← moment, ← C.mass_mean]
    ring
  have hw (w : W) : C.mass w * a w ^ 2 ≤ ∑ x, C.send x w * Z x ^ 2 := by
    have hx (x : I → Bool) :
        2 * a w * (C.send x w * Z x) - a w ^ 2 * C.send x w ≤ C.send x w * Z x ^ 2 := by
      nlinarith only [mul_nonneg (C.nonneg x w) (sq_nonneg (Z x - a w))]
    have h := sum_le_sum (s := univ) fun x _ => hx x
    rw [sum_sub_distrib, ← mul_sum, ← mul_sum, hm, ← mass] at h
    linarith
  have h := sum_le_sum (s := C.messages) fun w _ => hw w
  rw [sum_comm (s := C.messages) (t := univ)] at h
  simp only [← sum_mul, C.total, one_mul] at h
  change _ ≤ ∑ x : I → Bool, (∑ i, p i * CellBits.sign (x i)) ^ 2 at h
  rw [cube_energy] at h
  simp only [prob, div_mul_eq_mul_div, ← sum_div]
  rw [div_le_iff₀ (by positivity : (0 : ℝ) < Fintype.card (I → Bool)), mul_comm]
  exact h

/-- Expected cost relative to an oracle told i and its fresh sign.
The current posterior may be arbitrary. The forecast uses W only. -/
theorem payoff_floor (post : I → ℝ) (hpost : ∑ i, post i = 1) (ρ : ℝ) (act : W → ℝ) :
    ρ^2 * (1 - ∑ i, post i ^ 2) / 2 ≤
      (∑ w ∈ C.messages, ∑ i, post i * ∑ y,
        C.joint ρ i w y * (act w - CellBits.sign y)^2) / 2 - (1 - ρ^2) / 2 := by
  have hw (w : W) : C.prob w - ρ^2 * (C.prob w * (∑ i, post i * C.mean w i)^2) ≤
      ∑ i, post i * ∑ y, C.joint ρ i w y * (act w - CellBits.sign y)^2 := by
    have he (i : I) : post i * (∑ y, C.joint ρ i w y * (act w - CellBits.sign y)^2) =
        C.prob w * (post i * ∑ y, label (ρ * C.mean w i) y * (act w - CellBits.sign y)^2) := by
      simp only [C.joint_eq, mul_assoc, ← mul_sum]
      ring
    simp_rw [he]
    rw [← mul_sum, C.posterior_loss post hpost]
    linarith only [mul_nonneg (C.prob_nonneg w)
      (sq_nonneg (act w - ρ * ∑ i, post i * C.mean w i))]
  have h := sum_le_sum (s := C.messages) fun w _ => hw w
  rw [sum_sub_distrib, C.prob_total, ← mul_sum] at h
  linarith only [h, mul_le_mul_of_nonneg_left (C.posterior_power post) (sq_nonneg ρ)]

end Channel
end
end IndexNews

#print axioms IndexNews.Channel.joint_eq
#print axioms IndexNews.Channel.joint_total
#print axioms IndexNews.Channel.joint_pos
#print axioms IndexNews.Channel.reverse_eq
#print axioms IndexNews.Channel.reverse_le
#print axioms IndexNews.Channel.budget
#print axioms IndexNews.Channel.total_news
#print axioms IndexNews.Channel.uniform_news
#print axioms IndexNews.Channel.posterior_loss
#print axioms IndexNews.Channel.posterior_power
#print axioms IndexNews.Channel.payoff_floor
