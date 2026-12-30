import Mathlib.Algebra.BigOperators.Field
import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! A forgotten relation. The graph of a permutation includes b = c - a
on any finite group and the two sign pairs of one fixed product. -/
namespace ForgottenLink
noncomputable section
open Finset Real

def mix (w a b : ℝ) := w*a + (1-w)*b

variable {I : Type*} [Fintype I] [DecidableEq I]

def cell (e : I ≃ I) (w a b : ℝ) (i j : I) :=
  w*w*(b + if e i = j then a-b else 0) / mix w a b

theorem margins (e : I ≃ I) (w a b : ℝ) (h : (Fintype.card I : ℝ)*w = 1)
    (p : 0 < mix w a b) (k : I) :
    (∑ j, cell e w a b k j) = w ∧ (∑ i, cell e w a b i k) = w := by
  have u : (Fintype.card I : ℝ)*w*w*b + w*w*(a-b) = w * mix w a b := by
    rw [h]
    unfold mix
    ring
  constructor
  · unfold cell
    rw [← sum_div, ← mul_sum, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul]
    simp only [sum_ite_eq, mem_univ, ite_true]
    apply (div_eq_iff p.ne').mpr
    linarith only [u]
  · unfold cell
    simp_rw [← Equiv.eq_symm_apply]
    rw [← sum_div, ← mul_sum, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul]
    simp only [sum_ite_eq', mem_univ, ite_true]
    apply (div_eq_iff p.ne').mpr
    linarith only [u]

/-- Posterior mass of the entire relation. -/
theorem relation (e : I ≃ I) (w a b : ℝ) (h : (Fintype.card I : ℝ)*w = 1) :
    (∑ i, cell e w a b i (e i)) = w*a / mix w a b := by
  simp only [cell, ite_true, add_sub_cancel, sum_const, card_univ, nsmul_eq_mul]
  rw [← mul_div_assoc, ← mul_assoc, ← mul_assoc, h, one_mul]

def price (w a b : ℝ) :=
  w*(a/mix w a b)*log (a/mix w a b) +
    (1-w)*(b/mix w a b)*log (b/mix w a b)

/-- The local KL of the tilted joint to independent uniform marginals. -/
theorem local_price (w a b : ℝ) (hw : 0 ≤ w) (hu : w ≤ 1)
    (ha : 0 < a) (hb : 0 < b) (hz : 0 < mix w a b) :
    price w a b ≤ w*(1-w)*(a-b)^2 / (mix w a b)^2 := by
  have pa := div_pos ha hz
  have pb := div_pos hb hz
  unfold price
  apply le_trans (add_le_add
    (mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos pa) (mul_nonneg hw pa.le))
    (mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos pb)
      (mul_nonneg (sub_nonneg.mpr hu) pb.le)))
  apply le_of_eq
  field_simp
  unfold mix
  ring

def kl (t q : ℝ) :=
  t*(log t - log q)+(1-t)*(log (1-t)-log (1-q))

/-- A tangent at the fair forecast. -/
theorem tangent (t q : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1)
    (hq : 0 < q) (hq' : q < 1) :
    kl t (1/2) + (2*t-1)*(1-2*q) ≤ kl t q := by
  have aux (x : ℝ) (hx : 0 < x) : log x - log (1/2) ≤ 2*x-1 := by
    rw [← log_div hx.ne' (by norm_num)]
    convert log_le_sub_one_of_pos (div_pos hx (show (0:ℝ) < 1/2 by norm_num)) using 1
    ring
  unfold kl
  rw [show (1:ℝ)-1/2 = 1/2 by norm_num]
  linarith only [mul_le_mul_of_nonneg_left (aux q hq) ht,
    mul_le_mul_of_nonneg_left (aux (1-q) (sub_pos.mpr hq')) (sub_nonneg.mpr hu)]

theorem fair_positive : 0 < kl (3/4) (1/2) := by
  have h : 0 < log (27/16) := log_pos (by norm_num)
  rw [show (27:ℝ)/16 = ((3/4)/(1/2))^3 * ((1/4)/(1/2)) by norm_num,
    log_mul (by norm_num) (by norm_num), log_pow, log_div (show (3:ℝ)/4 ≠ 0 by norm_num) (show (1:ℝ)/2 ≠ 0 by norm_num),
    log_div (show (1:ℝ)/4 ≠ 0 by norm_num) (show (1:ℝ)/2 ≠ 0 by norm_num)] at h
  unfold kl
  rw [show (1:ℝ)-3/4 = 1/4 by norm_num, show (1:ℝ)-1/2 = 1/2 by norm_num]
  norm_num only [Nat.cast_ofNat] at h
  linarith

/-- Every fresh tilt is inexpensive for either report, even while
the true forecasts keep missing by a fixed amount. -/
theorem undercharge (w : ℝ) (hw : 0 ≤ w) (hu : w ≤ 1/2) :
    price w (3/4) (1/4) ≤ 4*w ∧ price w (1/4) (3/4) ≤ 4*w ∧
    kl (3/4) (1/2) ≤ kl (3/4) (mix w (3/4) (1/4)) := by
  have aux (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (hs : (a-b)^2 = 1/4)
      (hz : 1/4 ≤ mix w a b) : price w a b ≤ 4*w := by
    have hp : 0 < mix w a b := by linarith
    apply le_trans (local_price w a b hw (by linarith) ha hb hp)
    apply (div_le_iff₀ (sq_pos_of_pos hp)).mpr
    rw [hs]
    have h : 1/16 ≤ (mix w a b)^2 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left h hw]
  refine ⟨aux _ _ (by norm_num) (by norm_num) (by norm_num) (by unfold mix; linarith),
    aux _ _ (by norm_num) (by norm_num) (by norm_num) (by unfold mix; linarith), ?_⟩
  have h := tangent (3/4) (mix w (3/4) (1/4)) (by norm_num) (by norm_num)
    (by unfold mix; linarith) (by unfold mix; linarith)
  unfold mix at *
  linarith

/-- Replacing each tilted table by the product of its marginals
    returns the relation mass to w, on every report sequence. -/
theorem repeat_product (e : I ≃ I) (w : ℝ) (h : (Fintype.card I : ℝ)*w = 1)
    (a b r : ℕ → ℝ) (pos : ∀ i, 0 < mix w (a i) (b i)) (init : r 0 = w)
    (step : ∀ n, r n = w → r (n+1) =
      ∑ i, (∑ j, cell e w (a n) (b n) i j) *
           (∑ j, cell e w (a n) (b n) j (e i))) (n : ℕ) : r n = w := by
  induction n with
  | zero => exact init
  | succ n ih =>
    rw [step n ih]
    have m := margins e w (a n) (b n) h (pos n)
    calc
      _ = ∑ _i : I, w*w := sum_congr rfl fun i _ => by rw [(m i).1, (m (e i)).2]
      _ = w := by rw [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, h, one_mul]

/-- Two signs, a fixed product, and any sequence of tilts. -/
theorem sign_chain (e : Fin 2 ≃ Fin 2) (p : ℝ) (a b r : ℕ → ℝ)
    (pos : ∀ i, 0 < mix (1/2) (a i) (b i)) (init : r 0 = 1/2)
    (step : ∀ n, r n = 1/2 → r (n+1) =
      ∑ i, (∑ j, cell e (1/2) (a n) (b n) i j) *
           (∑ j, cell e (1/2) (a n) (b n) j (e i))) (n : ℕ) :
    ∑ i ∈ range n, kl p (mix (r i) p (1-p)) = (n:ℝ) * kl p (1/2) := by
  have h (i : ℕ) : mix (r i) p (1-p) = 1/2 := by
    rw [repeat_product e (1/2) (by norm_num) a b r pos init step i]
    unfold mix
    ring
  simp [h]

end
end ForgottenLink
#print axioms ForgottenLink.margins
#print axioms ForgottenLink.relation
#print axioms ForgottenLink.fair_positive
#print axioms ForgottenLink.undercharge
#print axioms ForgottenLink.sign_chain
