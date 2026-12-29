import ClaimContrast
import SureRows
import SurpriseBill

/-!
# Even the least pointwise bill can misstate the cost of a choice

One command earns zero and reveals nothing. The other reveals a fixed
pay, either 1, δ or −1. Its probability of being best is one half, but
the chance of the high payoff is only δ = 1/(4L).

The exact learner stays safe for the entire life, losing less than 3/8
against being told. Under the smallest nonnegative budget that meets the
zero-slack pointwise bill, the third term in item 19 adds up to L/2.
The residual pays back the difference. The example is a family indexed
by L, with the world fixed throughout each life.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill.TightBill
noncomputable section
open SelectionNews

abbrev World := Fin 3

def payout (δ : ℝ) (i : World) : ℝ := if i = 0 then 1 else if i = 1 then δ else -1

def body (δ : ℝ) : EpisodicBayesModel World Bool World where
  pay i x := if x then payout δ i else 0
  lik i x o := if o = (if x then i else 0) then 1 else 0
  lik_nonneg := by intros; split_ifs <;> norm_num
  lik_sum := by intros; simp

def told (i : World) : Bool := decide (i ≠ 2)

variable {δ : ℝ}

def prior (δ : ℝ) (h : 0 < δ) (hu : δ < 1/2) : Belief World where
  p i := if i = 0 then δ else if i = 1 then 1/2-δ else 1/2
  nonneg := by intro i; split_ifs <;> linarith
  sum_one := by norm_num [World, Fin.sum_univ_succ]; ring

theorem comparator (h : 0 < δ) : Told (body δ) told := by
  intro i
  apply le_antisymm
  · exact le_sup' (f := fun x => (body δ).pay i x) (mem_univ (told i))
  · refine sup'_le _ _ fun x _ => ?_
    fin_cases i <;> cases x <;> norm_num [body, payout, told]
    linarith

theorem revealed (δ : ℝ) : Reveals (body δ) (fun x o => (body δ).pay o x) := by
  intro i x
  cases x <;> simp [body]

theorem safe_mean (δ : ℝ) (b : Belief World) : (body δ).meanPay b false = 0 := by
  simp [meanPay, body]

theorem safe_after (δ : ℝ) (b : Belief World) (v : Belief World → ℝ) :
    (body δ).after v b false = v b := by
  have h (o : World) (ho : 0 < (body δ).obsProb b false o) : o = 0 := by
    by_contra he
    simp [obsProb, body, he] at ho
  have hone : (body δ).obsProb b false 0 = 1 := by simp [obsProb, body, b.sum_one]
  have hp : (body δ).post b false 0 = b := by
    ext i
    simp [post, hone]
    simp [body]
  have hs (o : World) : (body δ).obsProb b false o * v ((body δ).post b false o) =
      (body δ).obsProb b false o * v b := by
    rcases ((body δ).obsProb_nonneg b false o).eq_or_lt with hz | ho
    · rw [← hz, zero_mul, zero_mul]
    rw [h o ho, hp]
  simp_rw [after, hs, ← sum_mul, obsProb_sum_one, one_mul]

def support (b : Belief World) := univ.filter fun i => 0 < b.p i

theorem support_ne (b : Belief World) : (support b).Nonempty := by
  obtain ⟨i, hi⟩ := SureRows.live b
  exact ⟨i, mem_filter.mpr ⟨mem_univ _, hi⟩⟩

def high (δ : ℝ) (b : Belief World) := (support b).sup' (support_ne b) (payout δ)

def budget (δ : ℝ) (b : Belief World) : ℝ := high δ b - (body δ).meanPay b true

def charge (δ : ℝ) (b : Belief World) (x : Bool) :=
  budget δ b - (body δ).after (budget δ) b x

theorem high_ge (δ : ℝ) (b : Belief World) (i : World) (hi : 0 < b.p i) :
    (body δ).pay i true ≤ high δ b := by
  change payout δ i ≤ _
  exact le_sup' (f := payout δ) (mem_filter.mpr ⟨mem_univ _, hi⟩)

theorem budget_nonneg (δ : ℝ) (b : Belief World) : 0 ≤ budget δ b := by
  apply sub_nonneg.mpr
  calc
    _ ≤ ∑ i, b.p i * high δ b := by
      refine sum_le_sum fun i _ => ?_
      rcases (b.nonneg i).eq_or_lt with hz | hi
      · simp [← hz]
      exact mul_le_mul_of_nonneg_left (high_ge δ b i hi) hi.le
    _ = _ := by rw [← sum_mul, b.sum_one, one_mul]

theorem reveal_after (δ : ℝ) (b : Belief World) :
    (body δ).after (budget δ) b true = 0 := by
  refine sum_eq_zero fun o _ => ?_
  rcases ((body δ).obsProb_nonneg b true o).eq_or_lt with hz | ho
  · rw [← hz, zero_mul]
  let c := (body δ).post b true o
  have hs (i : World) (hi : 0 < c.p i) : i = o := by
    have hl := (SureRows.posterior_support b true o ho i hi).2
    by_contra he
    simp [body, Ne.symm he] at hl
  have hm : (body δ).meanPay c true = payout δ o := by
    calc
      _ = ∑ i, c.p i * payout δ o := by
        refine sum_congr rfl fun i _ => ?_
        rcases (c.nonneg i).eq_or_lt with hz | hi
        · simp [← hz]
        rw [hs i hi]
        rfl
      _ = _ := by rw [← sum_mul, c.sum_one, one_mul]
  have hb : budget δ c ≤ 0 := by
    unfold budget
    rw [hm]
    refine sub_nonpos.mpr (sup'_le _ _ fun i hi => ?_)
    exact le_of_eq (congrArg (payout δ) (hs i (mem_filter.mp hi).2))
  rw [show budget δ ((body δ).post b true o) = 0 from
    le_antisymm hb (budget_nonneg δ c), mul_zero]

theorem fits (δ : ℝ) : (body δ).Billed 0 (budget δ) := by
  intro b ν x hν
  cases x
  · rw [safe_after, safe_mean]
    simp [body]
  · rw [reveal_after, sub_zero, zero_add, budget]
    exact sub_le_sub (high_ge δ b ν hν) le_rfl

/-- No smaller nonnegative potential meets the pointwise bill at ε=0. -/
theorem least (δ : ℝ) (U : Belief World → ℝ) (hu : ∀ b, 0 ≤ U b)
    (hc : (body δ).Billed 0 U) (b : Belief World) : budget δ b ≤ U b := by
  obtain ⟨i, hi, he⟩ := exists_mem_eq_sup' (support_ne b) (payout δ)
  have h := hc b i true (mem_filter.mp hi).2
  have hp : 0 ≤ (body δ).after U b true :=
    sum_nonneg fun o _ => mul_nonneg ((body δ).obsProb_nonneg b true o) (hu _)
  have hh : high δ b = (body δ).pay i true := he
  rw [budget, hh]
  linarith

theorem funded (δ : ℝ) : Funded (body δ) (budget δ) (charge δ) :=
  fun _ _ => le_rfl

theorem charge_nonneg (δ : ℝ) (b : Belief World) (x : Bool) : 0 ≤ charge δ b x := by
  cases x
  · rw [charge, safe_after, sub_self]
  · rw [charge, reveal_after, sub_zero]
    exact budget_nonneg δ b

variable (h : 0 < δ) (hu : δ < 1/2)
include h hu

theorem high_prior : high δ (prior δ h hu) = 1 := by
  apply le_antisymm
  · refine sup'_le _ _ fun i _ => ?_
    unfold payout
    split_ifs <;> linarith
  · have he : 0 < (prior δ h hu).p 0 := h
    exact high_ge δ _ 0 he

theorem expected_gain : (body δ).bestWorldPay (prior δ h hu) = δ + (1/2 - δ)*δ := by
  simp only [bestWorldPay, ← comparator h _]
  norm_num [World, prior, body, payout, told, Fin.sum_univ_succ]

theorem risk_price : (body δ).meanPay (prior δ h hu) true =
    (body δ).bestWorldPay (prior δ h hu) - 1/2 := by
  rw [expected_gain h hu]
  norm_num [World, meanPay, prior, body, payout, Fin.sum_univ_succ]
  ring

theorem extra_safe :
    extra (body δ) told (charge δ) (prior δ h hu) false = 1/2 := by
  have hsafe : charge δ (prior δ h hu) false = 0 := by rw [charge, safe_after, sub_self]
  have hrisk : (body δ).meanPay (prior δ h hu) true + charge δ (prior δ h hu) true = 1 := by
    rw [charge, reveal_after, sub_zero, budget, high_prior h hu]
    ring
  have hmass : chance told (prior δ h hu) true = 1/2 := by
    norm_num [World, chance, prior, told, Fin.sum_univ_succ]
  simp only [extra, contrast, Fintype.sum_bool, hsafe, safe_mean, hrisk, hmass]
  ring

theorem small_gain (L : ℕ) (hc : L * δ ≤ 1/4) :
    L * (body δ).bestWorldPay (prior δ h hu) < 3/8 := by
  rw [expected_gain h hu]
  have h1 := mul_le_mul_of_nonneg_right hc (by linarith : 0 ≤ 3/2-δ)
  linarith

omit h hu in
theorem safe_value (δ : ℝ) (b : Belief World) (L : ℕ) : 0 ≤ (body δ).W L b := by
  induction L with
  | zero => rw [W_zero]
  | succ k ih =>
    have ho := (body δ).W_succ_ge k b false
    change (body δ).meanPay b false + (body δ).after ((body δ).W k) b false ≤ _ at ho
    rw [safe_mean, zero_add, safe_after] at ho
    exact ih.trans ho

theorem risk_bad (k : ℕ) (hc : (↑(k+1 : ℕ) : ℝ) * δ ≤ 1/4) :
    (body δ).meanPay (prior δ h hu) true +
      (body δ).after ((body δ).W k) (prior δ h hu) true < 0 := by
  let b := prior δ h hu
  let M := body δ
  have hs : M.after (M.W k) b true ≤ k * M.bestWorldPay b := by
    have he : M.after (fun c => k * M.bestWorldPay c) b true = k * M.bestWorldPay b := by
      simp only [after, mul_left_comm (M.obsProb b true _) (k:ℝ),
        ← mul_sum, M.bestWorldPay_martingale]
    apply le_trans _ (le_of_eq he)
    exact M.after_mono (fun c => sub_nonneg.mp (M.bayesRegret_nonneg k c)) _ _
  have hr := small_gain h hu (k+1) hc
  rw [Nat.cast_add, Nat.cast_one] at hr
  rw [risk_price h hu]
  unfold M b at hs
  linarith

theorem chooses_safe {π : Policy World Bool} (hπ : (body δ).IsGreedyFor (body δ).G π)
    (k : ℕ) (hc : (↑(k+1 : ℕ) : ℝ) * δ ≤ 1/4) : π k (prior δ h hu) = false := by
  let b := prior δ h hu
  let M := body δ
  have hq := M.Qhat_le_T_boot M.G k b false
  rw [← hπ k b] at hq
  change π k b = false
  cases hy : π k b with
  | false => rfl
  | true =>
    rw [hy] at hq
    have he (x : Bool) := score_eq M k b x
    simp only [saving_eq] at he
    have h0 := he false
    rw [safe_mean, safe_after] at h0
    have hr : M.meanPay b true + M.after (M.W k) b true < 0 := risk_bad h hu k hc
    have hv : 0 ≤ M.W k b := safe_value δ b k
    linarith only [hr, hq, h0, he true, hv]

theorem stays {π : Policy World Bool} (hπ : (body δ).IsGreedyFor (body δ).G π) :
    ∀ (L : ℕ), L * δ ≤ 1/4 →
      (body δ).V_pol π L (prior δ h hu) = 0 ∧
      (body δ).polSum π (fun k c => extra (body δ) told (charge δ) c (π k c))
        (fun _ => 0) L (prior δ h hu) = L / 2
  | 0, _ => by simp [V_pol, polSum]
  | k+1, hc => by
    have hs := chooses_safe h hu hπ k hc
    rw [Nat.cast_add, Nat.cast_one] at hc
    obtain ⟨hv, he⟩ := stays hπ k (by linarith)
    rw [V_pol, polSum, hs, safe_mean, safe_after, safe_after, extra_safe h hu, hv, he]
    push_cast
    constructor <;> ring

/-- At each length the actual policy is Bayes optimal, but the signed third
    term alone can exceed total regret by a factor growing with life. -/
theorem separation {π : Policy World Bool} (hπ : (body δ).IsGreedyFor (body δ).G π)
    (L : ℕ) (hc : L * δ ≤ 1/4) :
    (body δ).regret_pol π L (prior δ h hu) < 3/8 ∧
    (body δ).polSum π (fun k c => extra (body δ) told (charge δ) c (π k c))
      (fun _ => 0) L (prior δ h hu) = L / 2 := by
  obtain ⟨hv, he⟩ := stays h hu hπ L hc
  refine ⟨?_, he⟩
  rw [regret_pol, hv, sub_zero]
  exact small_gain h hu L hc


omit h hu in
/-- An explicit choice of δ witnesses the gap at every positive length.
    The comparator, best learner and charge all concern this one prior. -/
theorem every_length (L : ℕ) (hL : 1 ≤ L) :
    ∃ (d : ℝ) (b : Belief World) (π : Policy World Bool),
      Told (body d) told ∧ (body d).IsGreedyFor (body d).G π ∧
      (body d).regret_pol π L b < 3/8 ∧
      (body d).polSum π (fun k c => extra (body d) told (charge d) c (π k c))
        (fun _ => 0) L b = L / 2 := by
  let d := 1 / (4*(L:ℝ))
  have hl : 1 ≤ (L:ℝ) := by exact_mod_cast hL
  have he : 0 < (L:ℝ) := by linarith
  have hd : 0 < d := by unfold d; positivity
  have hu' : d < 1/2 := by
    unfold d
    rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
    linarith
  have hq : L * d ≤ 1/4 := by unfold d; field_simp; exact le_rfl
  obtain ⟨π, hπ⟩ := (body d).exists_greedyPolicy (body d).G
  exact ⟨d, prior d hd hu', π, comparator hd, hπ, separation hd hu' hπ L hq⟩

#print axioms comparator
#print axioms revealed
#print axioms fits
#print axioms least
#print axioms every_length

end
end SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill.TightBill
