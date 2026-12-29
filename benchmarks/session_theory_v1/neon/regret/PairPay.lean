import OwnContinuation
import PairMoments

/-!
# What a learned pair law certifies about the cost of waiting

A fresh place has a fixed hidden mean sign u, initially of mean zero.
A try pays +4 or −8 according to the sign just observed. Waiting pays
zero and leaves the belief alone. The model stores the conditional mean
of pay, because the observed sign already reveals its realization.

The lower bound is for this fixed comparison, with the remaining uses
at this place. Its shortfall from waiting is measured against the best
continuation, even if the learner never tries on its own path.
-/

open Finset SelfBootstrapRegret SelfBootstrapRegret.EpisodicBayesModel

namespace PairMoments
noncomputable section

variable {Ω : Type*} [Fintype Ω]

def model (d : Law Ω) : EpisodicBayesModel Ω Bool Bool where
  pay i x := if x then r d i else 0
  lik i x o := if x then lik d i o else if o then 0 else 1
  lik_nonneg i x o := by
    cases x <;> cases o <;> simp [lik] <;> linarith [(p_mem d i).1, (p_mem d i).2]
  lik_sum i x := by cases x <;> simp [lik]

variable (b : Belief Ω) (d : Law Ω)

lemma mean_hold : (model d).meanPay b false = 0 := by simp [model, meanPay]

lemma mean_try : (model d).meanPay b true = avg b (r d) := rfl

lemma first_cost (hz : avg b d.u = 0) : (model d).meanPay b true = -2 := by
  rw [mean_try]
  calc
    _ = -2 * (∑ i, b.p i) + 6 * avg b d.u := by
      rw [avg, avg, mul_sum, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by unfold r; ring
    _ = -2 := by rw [hz, b.sum_one]; ring

variable [Nonempty Ω] [DecidableEq Ω]

lemma hold_post : (model d).post b false false = b := by
  have hs : (model d).obsProb b false false = 1 := by simpa [model, obsProb] using b.sum_one
  ext i
  rw [post, dite_eq_right (by rw [hs]; norm_num)]
  simp only [hs]
  simp [model]

lemma hold_after (f : Belief Ω → ℝ) : (model d).after f b false = f b := by
  have hz : (model d).obsProb b false true = 0 := by simp [model, obsProb]
  have hs : (model d).obsProb b false false = 1 := by simpa [model, obsProb] using b.sum_one
  rw [after, Fintype.sum_bool, hs, hz, hold_post, zero_mul, one_mul, zero_add]

lemma weighted_mean (o : Bool) (f : Ω → ℝ) :
    (model d).obsProb b true o * avg ((model d).post b true o) f =
      avg b (fun i => lik d i o * f i) := by
  let M := model d
  have ht (i : Ω) : M.obsProb b true o * (M.post b true o).p i = b.p i * M.lik i true o := by
    by_cases he : M.obsProb b true o = 0
    · rw [he, zero_mul]
      exact ((sum_eq_zero_iff_of_nonneg fun w _ =>
        mul_nonneg (b.nonneg w) (M.lik_nonneg w true o)).mp he i (mem_univ i)).symm
    · simp only [post, he, ↓reduceDIte, mul_div_cancel₀ _ he]
  rw [avg, avg, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  change M.obsProb b true o * ((M.post b true o).p i * f i) = b.p i * (M.lik i true o * f i)
  rw [← mul_assoc, ht, mul_assoc]

lemma W_nonneg (k : ℕ) : 0 ≤ (model d).W k b := by
  have h := (model d).meanPay_le_greedyPay b false
  rw [mean_hold] at h
  exact le_trans (mul_nonneg (Nat.cast_nonneg k) h)
    (sub_nonneg.mp <| (model d).learningValue_nonneg k b)

/-- A specified continuation after a positive observation and holding
otherwise. All continuation pay is averaged under the written belief. -/
lemma continue_on_good (k : ℕ) (f : Ω → ℝ)
    (hf : ∀ c, avg c f ≤ (model d).W k c) :
    avg b (fun i => r d i + p d i * f i) ≤ (model d).W (k+1) b := by
  have he : avg b (fun i => r d i + p d i * f i) = (model d).meanPay b true +
      (model d).obsProb b true true * avg ((model d).post b true true) f := by
    rw [weighted_mean b d true f, mean_try]
    simp only [avg, lik, ↓reduceIte, mul_add, sum_add_distrib]
  rw [he]
  refine le_trans ?_ ((model d).W_succ_ge k b true)
  rw [Fintype.sum_bool]
  exact add_le_add le_rfl <| le_trans
    (mul_le_mul_of_nonneg_left (hf _) ((model d).obsProb_nonneg _ _ _))
    (le_add_of_nonneg_right (mul_nonneg ((model d).obsProb_nonneg _ _ _) (W_nonneg _ _ _)))

def supplied (k : ℕ) :=
  -3 + 3 * rho b d + (k : ℝ) * (5 * rho b d - 1 + 3 * third b d) / 2

theorem line_le_value (hz : avg b d.u = 0) (k : ℕ) :
    supplied b d k ≤ (model d).W (k+2) b := by
  unfold supplied
  rw [← line b d hz k]
  refine continue_on_good b d (k+1) (fun i => r d i + p d i * ((k : ℝ) * r d i)) fun c =>
    continue_on_good c d k (fun i => (k : ℝ) * r d i) fun e => ?_
  have he : avg e (fun i => (k : ℝ) * r d i) = k * (model d).meanPay e true := by
    rw [mean_try, avg, avg, mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [he]
  exact le_trans (mul_le_mul_of_nonneg_left ((model d).meanPay_le_greedyPay e true)
    (Nat.cast_nonneg k)) (sub_nonneg.mp <| (model d).learningValue_nonneg k e)

omit [Nonempty Ω] [DecidableEq Ω] in
lemma first_prob (hz : avg b d.u = 0) (o : Bool) : (model d).obsProb b true o = 1/2 :=
  single b d hz o

/-- What the two possible first signs foretell about the next pay. -/
theorem pay_once (hz : avg b d.u = 0) (o : Bool) :
    (model d).meanPay ((model d).post b true o) true = -2 + 6 * sign o * rho b d := by
  have hp := weighted_mean b d true (r d)
  rw [first_prob b d hz, ← mean_try, show (fun i => lik d i true * r d i) =
    (fun i => p d i * r d i) from rfl, one_good b d hz] at hp
  cases o
  · have hm := (model d).posterior_martingale_pay b true true
    rw [Fintype.sum_bool, first_prob b d hz, first_prob b d hz, first_cost b d hz] at hm
    change _ = -2 + 6 * (-1) * rho b d
    linarith only [hp, hm]
  · change _ = -2 + 6 * 1 * rho b d
    linarith only [hp]

lemma greedy_zero (h : (model d).meanPay b true ≤ 0) : (model d).greedyPay b = 0 := by
  refine le_antisymm (sup'_le _ _ fun x _ => ?_) ?_
  · cases x
    · exact (mean_hold b d).le
    · exact h
  · rw [← mean_hold b d]
    exact (model d).meanPay_le_greedyPay b false

/-- Even a completely informative first sign at most breaks even in two episodes. -/
theorem two_value (hz : avg b d.u = 0) : (model d).W 2 b = 0 := by
  have h0 : (model d).W 1 b = 0 := by
    rw [W_one]
    exact greedy_zero b d (by rw [first_cost b d hz]; norm_num)
  have hm : (model d).W 1 ((model d).post b true false) = 0 := by
    rw [W_one]
    exact greedy_zero _ _ (by rw [pay_once b d hz]; simp [sign]; linarith [(rho_mem b d).1])
  have hp : (model d).W 1 ((model d).post b true true) ≤ 4 := by
    rw [W_one]
    refine sup'_le _ _ fun x _ => ?_
    cases x
    · rw [mean_hold]; norm_num
    · rw [pay_once b d hz]; simp [sign]; linarith [(rho_mem b d).2]
  refine le_antisymm ?_ (W_nonneg _ _ _)
  obtain ⟨x, hx⟩ := (model d).exists_optAct 1 b
  change (model d).meanPay b x + (model d).after ((model d).W 1) b x = _ at hx
  rw [← hx]
  cases x
  · rw [mean_hold, hold_after, h0, zero_add]
  · rw [first_cost b d hz, after, Fintype.sum_bool, first_prob b d hz, first_prob b d hz, hm]
    linarith only [hp]

lemma waiting_gap (k : ℕ) :
    ChoiceBill.gap (model d) k b false = (model d).W (k+1) b - (model d).W k b := by
  rw [ClaimProcess.gap_pay, mean_hold, hold_after, zero_add]

/-- Convexity pays at least the average increment since the first two episodes. -/
lemma growth (hz : avg b d.u = 0) (k : ℕ) :
    (model d).W (k+2) b ≤ k * ((model d).W (k+2) b - (model d).W (k+1) b) := by
  induction k with
  | zero => rw [two_value b d hz, Nat.cast_zero, zero_mul]
  | succ k ih =>
    have hc := (model d).optimalValue_convex_in_horizon (k+1) b
    have h := mul_le_mul_of_nonneg_left hc (Nat.cast_nonneg (α := ℝ) k)
    rw [Nat.cast_succ]
    linarith only [ih, h]

/-- This bound only needs a lower limit on the third moment. Nothing in
the inequalities requires the agent to identify or execute a best policy. -/
theorem waiting_cost (hz : avg b d.u = 0) (k : ℕ) (hk : 0 < k) (m : ℝ)
    (hm : m ≤ third b d) :
    max 0 ((-3 + 3 * rho b d + (k : ℝ) * (5 * rho b d - 1 + 3 * m) / 2) / k) ≤
      ChoiceBill.gap (model d) (k+1) b false := by
  refine max_le (ChoiceBill.gap_nonneg _ _ _ _) ?_
  rw [div_le_iff₀ (by exact_mod_cast hk : 0 < (k : ℝ)), mul_comm _ (k : ℝ), waiting_gap]
  refine le_trans ?_ ((line_le_value b d hz k).trans (growth b d hz k))
  unfold supplied
  linarith only [mul_le_mul_of_nonneg_left hm (Nat.cast_nonneg (α := ℝ) k)]

/-- On the compatible law with no positive type, even the best learner pays zero. -/
theorem no_gain (h : ∀ i, r d i ≤ 0) (k : ℕ) : (model d).W k b = 0 := by
  induction k generalizing b with
  | zero => rfl
  | succ k ih =>
    refine le_antisymm ?_ (W_nonneg _ _ _)
    obtain ⟨x, hx⟩ := (model d).exists_optAct k b
    rw [← hx]
    simp only [ih, mul_zero, sum_const_zero, add_zero]
    cases x
    · exact (mean_hold b d).le
    · exact sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (b.nonneg i) (h i)

omit [Nonempty Ω] [DecidableEq Ω] in
/-- At every pair correlation up to 1/3, some body matches both singles
and pairs exactly and has zero value at all horizons. -/
theorem compatible_zero (hz : avg b d.u = 0) (hs : rho b d ≤ 1/3) :
    ∃ (e : Belief Bool) (f : Law Bool),
      (∀ o, avg b (fun i => lik d i o) = avg e (fun i => lik f i o)) ∧
      (∀ o z, avg b (fun i => lik d i o * lik d i z) =
        avg e (fun i => lik f i o * lik f i z)) ∧
      (∀ k, (model f).W k e = 0) := by
  have ht := rho_mem b d
  obtain ⟨he, hr, _⟩ := lower_moments _ ht
  refine ⟨lowerBelief _ ht, lowerLaw _ ht, fun o => ?_, fun o z => ?_,
    no_gain _ _ (lower_nonpos _ ht hs)⟩
  · rw [single b d hz, single _ _ he]
  · rw [pair b d hz, pair _ _ he, hr]

/-- The learner holds at a tie. Its memory here consists of the full
posterior, with a trivial extra weight. -/
def myopic (d : Law Ω) : ClaimProcess Ω Bool Bool Unit where
  claim _ _ _ := 0
  choose _ _ c := decide (0 < (model d).meanPay c true)
  write _ _ _ _ _ := ()

omit [Nonempty Ω] [DecidableEq Ω] in
lemma holds (h : (model d).meanPay b true ≤ 0) (k : ℕ) :
    (myopic d).choose () k b = false := by
  simp [myopic, not_lt.mpr h]

lemma prefix_zero (h : (model d).meanPay b true ≤ 0) (n k : ℕ) :
    (myopic d).prefixPay (model d) n k b () = 0 := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    cases k with
    | zero => rfl
    | succ k =>
      rw [ClaimProcess.prefixPay, holds b d h, mean_hold, zero_add]
      change (model d).after (fun c => (myopic d).prefixPay (model d) n k c ()) b false = _
      rw [hold_after, ih]

lemma own_zero (hz : avg b d.u = 0) (hs : rho b d ≤ 1/3) (j k : ℕ) :
    (myopic d).ownGap (model d) j k b () = 0 := by
  have h0 : (model d).meanPay b true ≤ 0 := by rw [first_cost b d hz]; norm_num
  have h1 (o : Bool) : (model d).meanPay ((model d).post b true o) true ≤ 0 := by
    rw [pay_once b d hz]
    cases o <;> simp [sign] <;> linarith [(rho_mem b d).1]
  have he (x : Bool) : (myopic d).ownScore (model d) j k b () x =
      (model d).meanPay b x := by
    rw [ClaimProcess.ownScore]
    change _ + (model d).after (fun c => (myopic d).prefixPay (model d) (min (j-1) k) k c ())
      b x = _
    cases x
    · rw [hold_after, prefix_zero b d h0, add_zero]
    · rw [after, Fintype.sum_bool, prefix_zero _ d (h1 true), prefix_zero _ d (h1 false)]
      ring
  rw [ClaimProcess.ownGap, ClaimProcess.trails, holds b d h0, funext he, mean_hold, sub_zero]
  exact greedy_zero b d h0

/-- All the proved cost is in the omitted continuation term, even with
every single-deviation value under the learner known without error. -/
theorem missing_cost (hz : avg b d.u = 0) (hs : rho b d ≤ 1/3) (k : ℕ) (hk : 0 < k) :
    max 0 (supplied b d k / k) ≤ (myopic d).missing (model d) (k+2) (k+1) b () := by
  have h := (myopic d).shortGap_eq_own_add_missing (model d) (k+2) (k+1) b ()
  rw [own_zero b d hz hs, zero_add, ClaimProcess.shortGap, holds b d
    (by rw [first_cost b d hz]; norm_num), show k+2-1 = k+1 by omega, min_self] at h
  rw [← h]
  exact waiting_cost b d hz k hk _ le_rfl

/-- The two equal-pair laws disagree on the positive omitted term
at every horizon k+2 ≥ 21. -/
theorem opposite_costs (k : ℕ) (hk : 19 ≤ k) :
    0 < (myopic fairLaw).missing (model fairLaw) (k+2) (k+1) fairBelief () ∧
      ChoiceBill.gap (model skewLaw) (k+1) skewBelief false = 0 := by
  constructor
  · have hp : 0 < k := by omega
    have hk' : (19 : ℝ) ≤ k := by exact_mod_cast hk
    refine lt_of_lt_of_le ?_ (missing_cost _ _ fair_moments.1
      (by rw [fair_moments.2.1]; norm_num) k hp)
    refine lt_of_lt_of_le ?_ (le_max_right _ _)
    apply div_pos _ (by positivity)
    rw [supplied, fair_moments.2.1, fair_moments.2.2]
    linarith
  · have h : ∀ i, r skewLaw i ≤ 0 := lower_nonpos (1/4) (by norm_num) (by norm_num)
    rw [waiting_gap, no_gain _ _ h, no_gain _ _ h, sub_self]

#print axioms pay_once
#print axioms two_value
#print axioms line_le_value
#print axioms waiting_cost
#print axioms compatible_zero
#print axioms own_zero
#print axioms missing_cost
#print axioms opposite_costs

end
end PairMoments
