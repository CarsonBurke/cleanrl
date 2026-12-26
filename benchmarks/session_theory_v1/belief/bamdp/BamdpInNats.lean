import BamdpNearClosed

/-!
# One objective for one life, against the Bayes-optimal agent

One stream of `N` acts: no return to a start, no discount. The state may be the whole past. A **claim** is a rate of pay for the whole life and what each state and act is worth beside it.
Its Bellman equation is `worth = mean (pay - rate + best worth of the next state)`.

**The rule** (`score`, `held`). The *fault* of a claim is what it misses its own targets by on the own record, less what the best reading of that record misses them by. Chance is in both and drops out.
Live by the claim with the highest `rate - η (fault + 3.5 prior surprise)`; take a new one when its fault has grown well beyond what it was. The rule sees the claims, their prior surprise and its record.
It is told neither the world, nor the prior over worlds, nor the features in the bound, and there is no bonus for a state or an act: hope is in one number, the rate.

**`against_bayes`**: in the mean over the prior no agent, the Bayes-optimal one included, makes more than this rule by more than
`D (2 J + 2) + N (η (4.25 b + 5.5 P) + ε + 2 ζ) + 4.5 J / η + N (M + B + ζ) 2 exp (-b₀ / (8 B²))`.
* `J`: nats a life can learn about what claims are off by, at most (number of features) × log (`UntilWrong.learned_le`). Used in the bound only.
* `P`: mean prior surprise of the truth, `8 B²` a nat. The number of claims doesn't enter.
* `D`: the most any claim puts one state ahead of another. It is paid at each change of claim. `B`: chance in one target.
* `ε`: how far the claim taken is from the best score. `ζ`: how far claims are from closing. `b ≥ b₀ + 4 N ζ²`.
With the best `η` the middle terms are about `9 √(N J (b + 1.3 P))`.

What it does not say.
* Nothing is said about how to find the claim with the best score; that is `ε`. For claims in general this is a hard search.
* The loss is added, not a factor of the least loss, and small only if the life is long against `D J` and `B² J`. Practice that pays late makes `D` large.
* `Near` asks that the mean target of *every* claim is read by some reading, everywhere, not only for the truth. `D` and `b` hold for all claims.
* Finitely many claims, readings and outcomes. `N` enters through the choice of `η`.
* The prior is used as a price on claims. The rule isn't the Bayes rule, and a prior that says what practice leads to helps only through that price.
* Not new in kind: optimism by one number (FOPO), fault as excess Bellman error (GOLF), one objective in place of a set (Maximize to Explore), changing rarely.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace InNats
open UntilWrong

variable {X A O ι κ : Type*} [Fintype O]

/-! ### The rule -/

section Rule
variable (c : Claims X A ι κ) (p : ι → ℝ) (r : κ → ℝ) [Fintype κ] [Nonempty κ]

/-- The least it takes to meet the targets of claim `i`: misses and what the reading costs to name. -/
noncomputable def floor (i : ι) (R : List (Step X A)) : ℝ := univ.inf' univ_nonempty fun k => c.miss k i R + r k

/-- How much more it takes with the claim itself. -/
noncomputable def fault (i : ι) (R : List (Step X A)) : ℝ := c.miss (c.own i) i R + r (c.own i) - floor c r i R

/-- **The one objective**: the rate promised for the whole life, less `η` times fault and prior surprise. -/
noncomputable def score (η : ℝ) (i : ι) (R : List (Step X A)) : ℝ := c.rate i - η * (fault c r i R + 7 / 2 * p i)

variable (pick : List (Step X A) → ι) (b : ℝ)

/-- A claim is kept while its fault stays near what it was when it was taken. -/
def Keep (i : ι) (R₀ R : List (Step X A)) : Prop := fault c r i R ≤ 6 * fault c r i R₀ + 17 * b + 19 * p i

open Classical in
/-- The claim lived by and the record it was taken at. -/
noncomputable def held : List (Step X A) → ι × List (Step X A)
  | [] => (pick [], [])
  | s :: R => if Keep c p r b (held R).1 (held R).2 (s :: R) then held R else (pick (s :: R), s :: R)

open Classical in
noncomputable def taken : List (Step X A) → ℕ
  | [] => 0
  | s :: R => if Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 (s :: R) then taken R else taken R + 1

noncomputable def live (R : List (Step X A)) (x : X) : A := c.act (held c p r pick b R).1 x
end Rule

/-! ### Chance, weighed by the prior -/

section Chance
variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {p : ι → ℝ} {r : κ → ℝ} {B b b₀ ζ : ℝ}

def Good (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (b : ℝ) (R : List (Step X A)) : Prop :=
  ∀ i k, |cross c T k i R| ≤ sq c T k i R / 2 + b + p i + r k

def Always (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (b : ℝ) : List (Step X A) → Prop
  | [] => True
  | s :: R => Good c T p r b (s :: R) ∧ Always c T p r b R

lemma Always.good (hb : 0 ≤ b) (hp : ∀ i, 0 ≤ p i) (hr : ∀ k, 0 ≤ r k) : ∀ {R}, Always c T p r b R → Good c T p r b R
  | [], _ => fun i k => by simp only [cross, UntilWrong.sq, tot_nil, abs_zero]; linarith [hp i, hr k]
  | _ :: _, h => h.1

variable [Fintype ι] [Fintype κ]

/-- One bet that chance misleads, on claim `i` and reading `k`, either way. -/
noncomputable def bet (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (B b₀ ζ : ℝ) (R : List (Step X A)) (i : ι) (k : κ) (σ : ℝ) : ℝ :=
  Real.exp (-(σ * cross c T k i R + sq c T k i R / 2 + (b₀ + p i + r k) + 4 * ζ ^ 2 * R.length) / (8 * B ^ 2))

noncomputable def bets (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (B b₀ ζ : ℝ) (R : List (Step X A)) : ℝ :=
  ∑ i, ∑ k, (bet c T p r B b₀ ζ R i k 1 + bet c T p r B b₀ ζ R i k (-1))

lemma bet_pos {R i k σ} : 0 < bet c T p r B b₀ ζ R i k σ := Real.exp_pos _
lemma bets_nonneg (R) : 0 ≤ bets c T p r B b₀ ζ R := sum_nonneg fun _ _ => sum_nonneg fun _ _ => add_nonneg bet_pos.le bet_pos.le

/-- With weights that add up to at most one, the number of claims and of readings is gone. -/
lemma bets_nil (hpi : ∑ i, Real.exp (-p i / (8 * B ^ 2)) ≤ 1) (hrk : ∑ k, Real.exp (-r k / (8 * B ^ 2)) ≤ 1) : bets c T p r B b₀ ζ [] ≤ 2 * Real.exp (-b₀ / (8 * B ^ 2)) := by
  have e : ∀ i k σ, bet c T p r B b₀ ζ [] i k σ = Real.exp (-b₀ / (8 * B ^ 2)) * (Real.exp (-p i / (8 * B ^ 2)) * Real.exp (-r k / (8 * B ^ 2))) := fun i k σ => by
    rw [bet, ← Real.exp_add, ← Real.exp_add]; congr 1; simp [cross, UntilWrong.sq]; ring
  simp only [bets, e, ← two_mul, ← mul_sum]
  rw [← sum_mul]
  have h1 : 0 ≤ ∑ k, Real.exp (-r k / (8 * B ^ 2)) := sum_nonneg fun _ _ => (Real.exp_pos _).le
  have := mul_le_mul hpi hrk h1 zero_le_one
  rw [← mul_assoc]
  calc _ ≤ 2 * Real.exp (-b₀ / (8 * B ^ 2)) * (1 * 1) := mul_le_mul_of_nonneg_left this (by positivity)
    _ = _ := by ring

lemma one_le_bets (hB : 0 < B) {R} (hb : b₀ + 4 * ζ ^ 2 * R.length ≤ b) (h : ¬ Good c T p r b R) : 1 ≤ bets c T p r B b₀ ζ R := by
  simp only [Good, not_forall, not_le, lt_abs] at h
  obtain ⟨i, k, h⟩ := h
  refine le_trans ?_ (single_le_sum (f := fun i => ∑ k, _) (fun _ _ => sum_nonneg fun _ _ => add_nonneg bet_pos.le bet_pos.le) (mem_univ i))
  refine le_trans ?_ (single_le_sum (f := fun k => _) (fun _ _ => add_nonneg bet_pos.le bet_pos.le) (mem_univ k))
  have hB' : 0 < 8 * B ^ 2 := by positivity
  rcases h with h | h
  · have : 1 ≤ bet c T p r B b₀ ζ R i k (-1) := Real.one_le_exp (div_nonneg (by linarith) hB'.le)
    linarith [bet_pos (c := c) (T := T) (p := p) (r := r) (B := B) (b₀ := b₀) (ζ := ζ) (R := R) (i := i) (k := k) (σ := 1)]
  · have : 1 ≤ bet c T p r B b₀ ζ R i k 1 := Real.one_le_exp (div_nonneg (by linarith) hB'.le)
    linarith [bet_pos (c := c) (T := T) (p := p) (r := r) (B := B) (b₀ := b₀) (ζ := ζ) (R := R) (i := i) (k := k) (σ := -1)]

lemma bets_step (hT : Near w c T ζ) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B) (R) (x : X) (a : A) :
    ∑ o, w.p x a o * bets c T p r B b₀ ζ (w.step x a o :: R) ≤ bets c T p r B b₀ ζ R := by
  simp only [bets, mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun i _ => ?_
  rw [sum_comm]
  refine sum_le_sum fun k _ => ?_
  simp only [mul_add, sum_add_distrib]
  exact add_le_add (betNear_step (b₀ := b₀ + p i + r k) hT hB hl i k R x a (by norm_num)) (betNear_step (b₀ := b₀ + p i + r k) hT hB hl i k R x a (by norm_num))

open Classical in
noncomputable def misled (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (b : ℝ) (R : List (Step X A)) : ℝ := if Always c T p r b R then 0 else 1

lemma misled_le (hT : Near w c T ζ) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B) (π) {N : ℕ}
    (hb : b₀ + 4 * ζ ^ 2 * N ≤ b) : ∀ n R x, R.length + n = N → Always c T p r b R → w.mean π (misled c T p r b) n R x ≤ bets c T p r B b₀ ζ R
  | 0, R, x, _, h => by simp [World.mean, misled, h, bets_nonneg]
  | n + 1, R, x, hn, h => by
    refine le_trans (avg_le fun o => ?_) (bets_step hT hB hl R x (π R x))
    by_cases hg : Good c T p r b (w.step x (π R x) o :: R)
    · exact misled_le hT hB hl π hb n _ _ (by simp only [List.length_cons]; omega) ⟨hg, h⟩
    · have hlen : ((w.step x (π R x) o :: R).length : ℝ) ≤ N := by exact_mod_cast (by simp only [List.length_cons]; omega : (w.step x (π R x) o :: R).length ≤ N)
      refine le_trans ?_ (one_le_bets hB ((add_le_add le_rfl (mul_le_mul_of_nonneg_left hlen (by positivity))).trans hb) hg)
      have : ∀ n R x, w.mean π (misled c T p r b) n R x ≤ 1 := by
        intro n
        induction n with
        | zero => intro R x; simp only [World.mean, misled]; split_ifs <;> norm_num
        | succ n ih => intro R x; exact (avg_le fun o => ih _ _).trans (avg_const _).le
      exact this _ _ _
end Chance

/-! ### What the fault measures -/

/-- Names: a claim's own reading costs no more than the claim, the mean of its targets no more than the claim and `b`. -/
structure Names (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (b : ℝ) : Prop where
  p0 : ∀ i, 0 ≤ p i
  r0 : ∀ k, 0 ≤ r k
  own : ∀ i, r (c.own i) ≤ p i
  mean : ∀ i, r (T i) ≤ p i + b

section Fault
variable {c : Claims X A ι κ} {T : ι → κ} {p : ι → ℝ} {r : κ → ℝ} {b : ℝ} [Fintype κ] [Nonempty κ] {R : List (Step X A)} {i : ι}

lemma floor_le (k : κ) : floor c r i R ≤ c.miss k i R + r k := inf'_le (fun k => c.miss k i R + r k) (mem_univ k)
lemma fault_nonneg : 0 ≤ fault c r i R := sub_nonneg.2 (floor_le _)

lemma le_fault (hn : Names c T p r b) (hg : Good c T p r b R) : sq c T (c.own i) i R / 2 - 2 * b - 2 * p i ≤ fault c r i R := by
  have h := miss_eq (c := c) (T := T) (c.own i) i R
  have := (abs_le.1 (hg i (c.own i))).1
  have := floor_le (c := c) (r := r) (i := i) (R := R) (T i)
  have := hn.mean i
  unfold fault; linarith

lemma floor_ge (hg : Good c T p r b R) : c.miss (T i) i R - b - p i ≤ floor c r i R := le_inf' _ _ fun k _ => by
  have h := miss_eq (c := c) (T := T) k i R
  have := (abs_le.1 (hg i k)).1
  have := sq_nonneg' (c := c) (T := T) k i R
  linarith

lemma fault_le (hn : Names c T p r b) (hg : Good c T p r b R) : fault c r i R ≤ 3 / 2 * sq c T (c.own i) i R + 2 * b + 4 * p i := by
  have h := miss_eq (c := c) (T := T) (c.own i) i R
  have := (abs_le.1 (hg i (c.own i))).2
  have := floor_ge (i := i) hg
  have := hn.own i
  unfold fault; linarith

lemma truth_fault (hn : Names c T p r b) (hg : Good c T p r b R) (hi : T i = c.own i) : fault c r i R ≤ b + 2 * p i := by
  have := floor_ge (i := i) hg
  have := hn.own i
  unfold fault; rw [← hi] at *; linarith
end Fault

/-! ### One life -/

section Life
variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {p : ι → ℝ} {r : κ → ℝ} {b b₀ D η ε ζ : ℝ} [Fintype κ] [Nonempty κ] {pick : List (Step X A) → ι}

lemma held_keep {s : Step X A} {R} (h : Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 (s :: R)) :
    held c p r pick b (s :: R) = held c p r pick b R ∧ taken c p r pick b (s :: R) = taken c p r pick b R := by
  constructor
  · rw [held, ite_eq_left h]
  · rw [taken, ite_eq_left h]

lemma held_drop {s : Step X A} {R} (h : ¬ Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 (s :: R)) :
    held c p r pick b (s :: R) = (pick (s :: R), s :: R) ∧ taken c p r pick b (s :: R) = taken c p r pick b R + 1 := by
  constructor
  · rw [held, ite_eq_right h]
  · rw [taken, ite_eq_right h]

lemma held_spec (hn : Names c T p r b) (hη : 0 ≤ η) (hb : 0 ≤ b) (hp : ∀ R j, score c p r η j R ≤ score c p r η (pick R) R + ε) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) :
    ∀ R, Always c T p r b R → Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 R ∧
    c.rate i₀ + η * (fault c r (held c p r pick b R).1 (held c p r pick b R).2 + 7 / 2 * p (held c p r pick b R).1) ≤ c.rate (held c p r pick b R).1 + η * (b + 11 / 2 * p i₀) + ε := by
  have fresh : ∀ R, Always c T p r b R → c.rate i₀ + η * (fault c r (pick R) R + 7 / 2 * p (pick R)) ≤ c.rate (pick R) + η * (b + 11 / 2 * p i₀) + ε := fun R h => by
    have h1 := hp R i₀
    have h2 := mul_le_mul_of_nonneg_left (truth_fault hn (h.good hb hn.p0 hn.r0) hi₀) hη
    unfold score at h1; linarith
  have keep : ∀ i R, Keep c p r b i R R := fun i R => by
    have := fault_nonneg (c := c) (r := r) (i := i) (R := R)
    have := hn.p0 i
    unfold Keep; linarith
  intro R
  induction R with
  | nil => intro h; exact ⟨keep _ _, fresh _ h⟩
  | cons s R ih =>
    intro h
    by_cases hf : Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 (s :: R)
    · rw [(held_keep hf).1]; exact ⟨hf, (ih h.2).2⟩
    · rw [(held_drop hf).1]; exact ⟨keep _ _, fresh _ h⟩

lemma taken_le (hn : Names c T p r b) (hb : 0 < b) (W : New c T b) : ∀ R, Always c T p r b R → Always c T p r b (held c p r pick b R).2 ∧
    sq c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 (held c p r pick b R).2 ≤ sq c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 R ∧
    (taken c p r pick b R : ℝ) / 2 + Real.log ((b + sq c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 R) /
      (b + sq c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 (held c p r pick b R).2)) ≤ W.learned R
  | [], _ => by simp [held, taken, UntilWrong.sq, New.learned, div_self hb.ne', Always]
  | s :: R, h => by
    obtain ⟨ha, hm, ih⟩ := taken_le hn hb W R h.2
    by_cases hf : Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 (s :: R)
    all_goals
      set i := (held c p r pick b R).1 with hi
      set R₀ := (held c p r pick b R).2 with hR₀
      have p0 := sq_nonneg' (c := c) (T := T) (c.own i) i R₀
      have p1 := sq_nonneg' (c := c) (T := T) (c.own i) i R
      have p2 := sq_nonneg' (c := c) (T := T) (c.own i) i (s :: R)
      have hu := W.pos R s.x s.a
      have grow : Real.log ((b + sq c T (c.own i) i (s :: R)) / (b + sq c T (c.own i) i R₀)) ≤
          Real.log (1 + W.u R s.x s.a) + Real.log ((b + sq c T (c.own i) i R) / (b + sq c T (c.own i) i R₀)) := by
        rw [← Real.log_mul (by positivity) (by positivity)]
        refine Real.log_le_log (by positivity) ?_
        rw [mul_div_assoc', div_le_div_iff_of_pos_right (by positivity)]
        have := W.wide i R s
        simp only [UntilWrong.sq, tot_cons] at this ⊢
        nlinarith
    · rw [(held_keep hf).1, (held_keep hf).2, ← hi, ← hR₀]
      exact ⟨ha, hm.trans (sq_mono _ _ _ _), by unfold New.learned; linarith⟩
    · rw [(held_drop hf).1, (held_drop hf).2]
      refine ⟨h, le_rfl, ?_⟩
      have h1 := fault_le (i := i) hn h.1
      have h2 := le_fault (i := i) hn (ha.good hb.le hn.p0 hn.r0)
      have h3 := hn.p0 i
      rw [Keep, not_le] at hf
      have hlog : (1 : ℝ) / 2 ≤ Real.log ((b + sq c T (c.own i) i (s :: R)) / (b + sq c T (c.own i) i R₀)) := by
        rw [Real.le_log_iff_exp_le (by positivity), le_div_iff₀ (by positivity)]
        have : Real.exp (1 / 2) ≤ 9 / 5 := by
          have h1 := exp_one_lt
          have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
          nlinarith [Real.exp_pos (1 / 2)]
        nlinarith
      have p3 := sq_nonneg' (c := c) (T := T) (c.own (pick (s :: R))) (pick (s :: R)) (s :: R)
      rw [div_self (by positivity), Real.log_one]
      unfold New.learned
      push_cast; linarith

lemma taken_le' (hn : Names c T p r b) (hb : 0 < b) (W : New c T b) {R} (h : Always c T p r b R) : (taken c p r pick b R : ℝ) ≤ 2 * W.learned R := by
  obtain ⟨-, h2, h1⟩ := taken_le (pick := pick) hn hb W R h
  have h0 := sq_nonneg' (c := c) (T := T) (c.own (held c p r pick b R).1) (held c p r pick b R).1 (held c p r pick b R).2
  have := Real.log_nonneg ((one_le_div (by positivity)).2 (by linarith : b + sq c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 (held c p r pick b R).2
    ≤ b + sq c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 R))
  linarith

noncomputable def lucks (c : Claims X A ι κ) (T : ι → κ) (p : ι → ℝ) (r : κ → ℝ) (pick : List (Step X A) → ι) (b : ℝ) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => luck c T (held c p r pick b R).1 s + lucks c T p r pick b R

/-- One act: what the claim falls short of the true rate and what it is off by. Fault and surprise pay for both. -/
lemma act_le (hn : Names c T p r b) (hη : 0 < η) (hb : 0 < b) (hp : ∀ R j, score c p r η j R ≤ score c p r η (pick R) R + ε) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b)
    (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b) {R} (h : Always c T p r b R) (s : Step X A) :
    c.rate i₀ - c.rate (held c p r pick b R).1 + off c T (c.own (held c p r pick b R).1) (held c p r pick b R).1 s
      ≤ η * (17 / 4 * b + 11 / 2 * p i₀) + ε + 9 / 2 / η * Real.log (1 + W.u R s.x s.a) := by
  obtain ⟨h1, h2⟩ := held_spec hn hη.le hb.le hp hi₀ R h
  set i := (held c p r pick b R).1
  have h3 := le_fault (i := i) hn (h.good hb.le hn.p0 hn.r0)
  have h4 := W.wide i R s
  have h5 := hr i s
  have h6 := hn.p0 i
  have hu := W.pos R s.x s.a
  have p0 := sq_nonneg' (c := c) (T := T) (c.own i) i R
  have hlog := Real.le_log_one_add_of_nonneg hu
  unfold Keep at h1
  set u := W.u R s.x s.a
  set e := off c T (c.own i) i s
  set Q := sq c T (c.own i) i R
  set f := fault c r i (held c p r pick b R).2
  set l := Real.log (1 + u)
  have hm : e ^ 2 ≤ (b + Q) * (3 / 2 * l) := by
    have : e ^ 2 ≤ (b + Q) * (3 / 2 * (2 * u / (u + 2))) := by
      rw [show (b + Q) * (3 / 2 * (2 * u / (u + 2))) = 3 * (b + Q) * u / (u + 2) by field_simp, le_div_iff₀ (by linarith)]
      rcases le_total u 1 with h | h
      · nlinarith [mul_nonneg (add_nonneg hb.le p0) hu]
      · have : e ^ 2 ≤ b + Q := by linarith
        nlinarith [mul_nonneg (add_nonneg hb.le p0) (sub_nonneg.2 h)]
    exact this.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  have hl0 : 0 ≤ l := Real.log_nonneg (by linarith)
  have hQ : b + Q ≤ 12 * f + 39 * b + 42 * p i := by linarith
  have ham : e ≤ η / 12 * (b + Q) + 9 / 2 / η * l := by
    have hx : 0 ≤ η / 12 * (b + Q) := by positivity
    have hy : 0 ≤ 9 / 2 / η * l := by positivity
    have : e ^ 2 ≤ 4 * ((η / 12 * (b + Q)) * (9 / 2 / η * l)) := by
      rw [show 4 * ((η / 12 * (b + Q)) * (9 / 2 / η * l)) = (b + Q) * (3 / 2 * l) by field_simp; ring]; exact hm
    exact (le_abs_self e).trans (abs_le_of_sq_le_sq (by nlinarith [sq_nonneg (η / 12 * (b + Q) - 9 / 2 / η * l)]) (by positivity))
  have := mul_le_mul_of_nonneg_left hQ (by positivity : 0 ≤ η / 12)
  linarith

lemma short_le (hn : Names c T p r b) (hη : 0 < η) (hb : 0 < b) (hp : ∀ R j, score c p r η j R ≤ score c p r η (pick R) R + ε) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b)
    (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {x₀ : X} : ∀ R x, Always c T p r b R → w.Lived (live c p r pick b) x₀ R x →
    ∃ y, tot (fun s => c.rate i₀ - s.r) R ≤ R.length * (η * (17 / 4 * b + 11 / 2 * p i₀) + ε) + 9 / 2 / η * W.learned R + lucks c T p r pick b R
      + c.v (held c p r pick b R).1 x - c.v (held c p r pick b R).1 y + D * taken c p r pick b R
  | [], x, _, _ => ⟨x, by simp [lucks, taken, New.learned]⟩
  | s :: R, x, h, hR => by
    obtain ⟨hR, o, hs, rfl⟩ := hR
    obtain ⟨y, hy⟩ := short_le hn hη hb hp hi₀ W hr hD R s.x h.2 hR
    have hg := act_le hn hη hb hp hi₀ W hr h.2 s
    have ha : s.a = c.act (held c p r pick b R).1 s.x := by rw [hs]; rfl
    have hq : c.h (c.own (held c p r pick b R).1) s.x s.a = c.v (held c p r pick b R).1 s.x := by rw [c.own_eq, ha]; rfl
    have hstep : tot (fun s => c.rate i₀ - s.r) (s :: R) ≤ (s :: R).length * (η * (17 / 4 * b + 11 / 2 * p i₀) + ε) + 9 / 2 / η * W.learned (s :: R) + lucks c T p r pick b (s :: R)
        + c.v (held c p r pick b R).1 s.y - c.v (held c p r pick b R).1 y + D * taken c p r pick b R := by
      simp only [tot_cons, New.learned, lucks, off, luck, Claims.target, hq, List.length_cons] at hy hg ⊢
      push_cast; linarith
    by_cases hf : Keep c p r b (held c p r pick b R).1 (held c p r pick b R).2 (s :: R)
    · refine ⟨y, ?_⟩
      rw [(held_keep hf).1, (held_keep hf).2]; exact hstep
    · refine ⟨s.y, ?_⟩
      have := hD (held c p r pick b R).1 s.y y
      rw [(held_drop hf).2]; push_cast; linarith

lemma lucks_mean (hT : Near w c T ζ) : ∀ n R x, w.mean (live c p r pick b) (lucks c T p r pick b) n R x ≤ lucks c T p r pick b R + n * ζ
  | 0, R, _ => by simp [World.mean]
  | n + 1, R, x => by
    refine (avg_le fun o => lucks_mean hT n _ _).trans ?_
    have h := (abs_le.1 (luck_near hT (held c p r pick b R).1 x (live c p r pick b R x))).2
    simp only [lucks, mul_add, sum_add_distrib, avg_const]
    push_cast; linarith

variable [Fintype ι]

/-- **One objective, in nats.** `p i / (8 B²)` is the prior surprise of claim `i` in nats, `r k / (8 B²)` that of reading `k`. The number of claims and readings is nowhere in the bound:
what counts is how surprising the truth is. -/
theorem one_life (hT : Near w c T ζ) (hn : Names c T p r b) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) {B M J : ℝ} (hB : 0 < B) (hζ : 0 ≤ ζ) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (8 * B ^ 2)) ≤ 1) (hrk : ∑ k, Real.exp (-r k / (8 * B ^ 2)) ≤ 1)
    (hp : ∀ R j, score c p r η j R ≤ score c p r η (pick R) R + ε) (hl : ∀ i x a o, |luck c T i (w.step x a o) - ∑ o, w.p x a o * luck c T i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b)
    (W : New c T b) (N : ℕ) (hbN : b₀ + 4 * ζ ^ 2 * N ≤ b) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c p r pick b) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (17 / 4 * b + 11 / 2 * p i₀) + ε + 2 * ζ) + 9 / 2 * J / η + N * (M + B + ζ) * (2 * Real.exp (-b₀ / (8 * B ^ 2))) := by
  haveI : Nonempty ι := ⟨i₀⟩
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more_near hT hi₀ π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have hpi0 := hn.p0 i₀
  have hl' : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B + ζ := fun i x a o => by
    have h1 := abs_le.1 (hl i x a o)
    have h2 := abs_le.1 (luck_near hT i x a)
    exact abs_le.2 ⟨by linarith, by linarith⟩
  have low : ∀ R x, R.length = N → w.Lived (live c p r pick b) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 1) + N * (η * (17 / 4 * b + 11 / 2 * p i₀) + ε) + 9 / 2 / η * J) + (-1 * lucks c T p r pick b R + -(N * (M + B + ζ)) * misled c T p r b R) ≤ tot Step.r R := by
    intro R x hN hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hN)
    by_cases h : Always c T p r b R
    · obtain ⟨y, hy⟩ := short_le hn hη hb hp hi₀ W hr hD R x h hR
      have h1 := hD (held c p r pick b R).1 x y
      have h2 := mul_le_mul_of_nonneg_left ((taken_le' (pick := pick) hn hb W h).trans (by linarith [hJ R hN] : _ ≤ 2 * J)) hD0
      have h3 := mul_le_mul_of_nonneg_left (hJ R hN) (by positivity : 0 ≤ 9 / 2 / η)
      rw [hsum, hN] at hy
      simp only [misled, ite_eq_left h]
      linarith
    · have hpt : ∀ R x, w.Lived (live c p r pick b) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks c T p r pick b R ≤ R.length * (M + B + ζ) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks]
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl' (held c p r pick b R).1 s.x (live c p r pick b R s.x) o : |luck c T (held c p r pick b R).1 s| ≤ B + ζ)).1
          simp only [tot_cons, lucks, List.length_cons]; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hN] at h1
      have h2 : 0 ≤ D * (2 * J + 1) := by positivity
      have h3 : 0 ≤ 9 / 2 / η * J := by positivity
      have h4 : 0 ≤ N * (η * (17 / 4 * b + 11 / 2 * p i₀) + ε) := by positivity
      simp only [misled, ite_eq_right h]
      linarith
  have h := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_mul, mean_mul] at h
  have hlk := lucks_mean (p := p) (r := r) (pick := pick) (b := b) hT N [] x₀
  have hbad := (misled_le (p := p) (r := r) (b := b) hT hB hl (live c p r pick b) hbN N [] x₀ (by simp) trivial).trans (bets_nil hpi hrk)
  simp only [lucks, tot_nil] at h up hlk
  have := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + B + ζ))
  have e : 9 / 2 * J / η = 9 / 2 / η * J := by ring
  rw [e]; linarith

/-- **Against the Bayes-optimal agent.** Worlds `θ` with chance `ρ θ`; the rule is told the surprises `p` and `r` and nothing of the world. In the mean over the prior no agent beats it by more than this,
and the truth enters only through its mean surprise. With `p i = 8 B² ln (1 / chance that i is the truth)` that is `8 B²` times the entropy of the truth. -/
theorem against_bayes {Θ : Type*} [Fintype Θ] {w : Θ → World X A O} {T : Θ → ι → κ} {i₀ : Θ → ι} (hT : ∀ θ, Near (w θ) c (T θ) ζ) (hn : ∀ θ, Names c (T θ) p r b)
    (hi₀ : ∀ θ, T θ (i₀ θ) = c.own (i₀ θ)) {B M J : ℝ} (hB : 0 < B) (hζ : 0 ≤ ζ) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (8 * B ^ 2)) ≤ 1) (hrk : ∑ k, Real.exp (-r k / (8 * B ^ 2)) ≤ 1) (hp : ∀ R j, score c p r η j R ≤ score c p r η (pick R) R + ε)
    (hl : ∀ θ i x a o, |luck c (T θ) i ((w θ).step x a o) - ∑ o, (w θ).p x a o * luck c (T θ) i ((w θ).step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ θ x a o, c.rate (i₀ θ) - (w θ).pay x a o ≤ M) (hr : ∀ θ i s, off c (T θ) (c.own i) i s ^ 2 ≤ b)
    (W : ∀ θ, New c (T θ) b) (N : ℕ) (hbN : b₀ + 4 * ζ ^ 2 * N ≤ b) (hJ : ∀ θ, ∀ R : List (Step X A), R.length = N → (W θ).learned R ≤ J)
    (ρ : Θ → ℝ) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (x₀ : X) (π : List (Step X A) → X → A) :
    ∑ θ, ρ θ * (w θ).mean π (tot Step.r) N [] x₀ - ∑ θ, ρ θ * (w θ).mean (live c p r pick b) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (17 / 4 * b + 11 / 2 * ∑ θ, ρ θ * p (i₀ θ)) + ε + 2 * ζ) + 9 / 2 * J / η + N * (M + B + ζ) * (2 * Real.exp (-b₀ / (8 * B ^ 2))) := by
  have h := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left
    (one_life (pick := pick) (hT θ) (hn θ) (hi₀ θ) hB hζ hM0 hη hb hε hpi hrk hp (hl θ) hD (hM θ) (hr θ) (W θ) N hbN (hJ θ) x₀ π) (hρ θ)
  rw [← sum_sub_distrib]
  simp only [← mul_sub]
  refine h.trans (le_of_eq ?_)
  have e : ∀ θ, ρ θ * (D * (2 * J + 2) + N * (η * (17 / 4 * b + 11 / 2 * p (i₀ θ)) + ε + 2 * ζ) + 9 / 2 * J / η + N * (M + B + ζ) * (2 * Real.exp (-b₀ / (8 * B ^ 2))))
      = ρ θ * (D * (2 * J + 2) + N * (η * (17 / 4 * b) + ε + 2 * ζ) + 9 / 2 * J / η + N * (M + B + ζ) * (2 * Real.exp (-b₀ / (8 * B ^ 2)))) + N * η * (11 / 2) * (ρ θ * p (i₀ θ)) := fun θ => by ring
  simp only [e, sum_add_distrib]
  rw [← sum_mul, hρ1, ← mul_sum]; ring
end Life

end InNats
end Bamdp

#print axioms Bamdp.InNats.one_life
#print axioms Bamdp.InNats.against_bayes
