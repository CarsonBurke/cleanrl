import SmallMemoryPay
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Pruning after scoring a row. Removed mass is relative to the surviving
list just before pruning. Logs in this file are natural. -/
namespace SurvivorCode
noncomputable section
open Real Finset

/-- A fixed prior event with common likelihood and no descendants removed. -/
theorem path (p z l d : ℕ → ℝ) (n : ℕ)
    (step : ∀ i < n, p (i+1)*z i*(1-d i) = p i*l i) :
    p n * (∏ i ∈ range n, z i) * (∏ i ∈ range n, (1-d i)) =
      p 0 * ∏ i ∈ range n, l i := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := ih (fun i hi => step i (Nat.lt_succ_of_lt hi))
    rw [prod_range_succ, prod_range_succ, prod_range_succ, ← mul_assoc (p 0), ← h]
    rw [show ∀ u v : ℝ, p (n+1)*(u*z n)*(v*(1-d n)) =
      p (n+1)*z n*(1-d n)*(u*v) by intros; ring,
      step n (Nat.lt_succ_self n)]
    ring

theorem bill (prior final forecast truth keep : ℝ)
    (hp : 0 < prior) (hf : 0 < final) (hf' : final ≤ 1)
    (hz : 0 < forecast) (ht : 0 < truth) (hk : 0 < keep)
    (joint : final * forecast * keep = prior * truth) :
    log truth - log forecast ≤ -log prior + log keep := by
  have h := congrArg log joint
  rw [log_mul (mul_pos hf hz).ne' hk.ne', log_mul hf.ne' hz.ne',
    log_mul hp.ne' ht.ne'] at h
  linarith only [h, Real.log_nonpos hf.le hf']

/-- A common submeasure controls all tests even when the truth is lost. -/
theorem common {H : Type*} [Fintype H] (p q s f : H → ℝ)
    (ep : ℝ) (f0 : ∀ h, 0 ≤ f h) (f1 : ∀ h, f h ≤ 1)
    (left : ∀ h, s h ≤ p h) (right : ∀ h, s h ≤ q h)
    (norm : ∑ h, p h = 1) (budget : 1-ep ≤ ∑ h, s h) :
    (∑ h, p h*f h) - (∑ h, q h*f h) ≤ ep := by
  rw [← sum_sub_distrib]
  calc
    _ ≤ ∑ h, (p h-s h) := by
      refine sum_le_sum fun h _ => ?_
      have a := mul_le_mul_of_nonneg_right (right h) (f0 h)
      have b := mul_le_of_le_one_right (sub_nonneg.mpr (left h)) (f1 h)
      rw [sub_mul] at b
      linarith only [a,b]
    _ ≤ ep := by rw [sum_sub_distrib, norm]; linarith only [budget]

/-- Charge prior mass removed at each prefix against the maximum
good mass that can fit into one class of surviving readings. -/
theorem peak {T C : Type*} [Fintype T] [Fintype C]
    (removed charge : T → ℝ) (alive : C → ℝ) (g cap factor ep : ℝ)
    (total : g ≤ (∑ t, removed t) + ∑ c, alive c)
    (prefixBound : ∀ t, removed t ≤ factor * charge t)
    (perClass : ∀ c, alive c ≤ cap)
    (nn : 0 ≤ factor) (budget : ∑ t, charge t ≤ ep) :
    g - factor * ep ≤ Fintype.card C * cap := by
  have a := sum_le_sum (s := univ) (fun t _ => prefixBound t)
  have b := sum_le_sum (s := univ) (fun c _ => perClass c)
  rw [← mul_sum] at a
  rw [sum_const, card_univ, nsmul_eq_mul] at b
  linarith only [total, a, b, mul_le_mul_of_nonneg_left budget nn]

#print axioms path
#print axioms bill
#print axioms common
#print axioms peak
end
end SurvivorCode
