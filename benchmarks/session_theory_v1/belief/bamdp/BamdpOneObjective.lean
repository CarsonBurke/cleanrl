import BamdpUntilWrong

/-!
# One objective in place of a set of claims

As `BamdpUntilWrong`, with the claim of the highest `rate - η fault` in place of a search in a set. `act_le`: what a claim promises too little is paid for by its fault. Claims are weighed alike; `BamdpInNats` weighs them by the prior.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace UntilWrong

variable {X A O ι κ : Type*} [Fintype O]

/-! ### The rule -/

section Rule
variable (c : Claims X A ι κ) [Fintype κ] [Nonempty κ]

/-- The least any reading misses the targets of claim `i` by. -/
noncomputable def Claims.floor (i : ι) (R : List (Step X A)) : ℝ := univ.inf' univ_nonempty fun k => c.miss k i R

/-- The part of claim `i`'s Bellman error on the own record that a reading could have foretold. Chance is not in it. -/
noncomputable def Claims.fault (i : ι) (R : List (Step X A)) : ℝ := c.miss (c.own i) i R - c.floor i R

/-- **The one objective**: the rate a claim promises for the whole life, less `η` times its fault. -/
noncomputable def Claims.score (η : ℝ) (i : ι) (R : List (Step X A)) : ℝ := c.rate i - η * c.fault i R

variable (pick : List (Step X A) → ι) (b : ℝ)

open Classical in
/-- The claim lived by and the record it was taken at. It is taken anew when its fault has grown well beyond what it was. -/
noncomputable def held : List (Step X A) → ι × List (Step X A)
  | [] => (pick [], [])
  | s :: R => if c.fault (held R).1 (s :: R) ≤ 6 * c.fault (held R).1 (held R).2 + 11 * b then held R else (pick (s :: R), s :: R)

open Classical in
noncomputable def taken : List (Step X A) → ℕ
  | [] => 0
  | s :: R => if c.fault (held c pick b R).1 (s :: R) ≤ 6 * c.fault (held c pick b R).1 (held c pick b R).2 + 11 * b then taken R else taken R + 1

noncomputable def live (R : List (Step X A)) (x : X) : A := c.act (held c pick b R).1 x
end Rule

/-! ### What the fault measures -/

section Fault
variable {c : Claims X A ι κ} {T : ι → κ} {b : ℝ} [Fintype κ] [Nonempty κ] {R : List (Step X A)} {i : ι}

lemma floor_le (k : κ) : c.floor i R ≤ c.miss k i R := inf'_le _ (mem_univ k)
lemma fault_nonneg : 0 ≤ c.fault i R := sub_nonneg.2 (floor_le _)

lemma le_fault (hg : Good c T b R) : sq c T (c.own i) i R / 2 - b ≤ c.fault i R := by
  have h := miss_eq (c := c) (T := T) (c.own i) i R
  have := (abs_le.1 (hg i (c.own i))).1
  have := floor_le (c := c) (i := i) (R := R) (T i)
  unfold Claims.fault; linarith

lemma floor_ge (hg : Good c T b R) : c.miss (T i) i R - b ≤ c.floor i R := le_inf' _ _ fun k _ => by
  have h := miss_eq (c := c) (T := T) k i R
  have := (abs_le.1 (hg i k)).1
  have := sq_nonneg' (c := c) (T := T) k i R
  linarith

lemma fault_le (hg : Good c T b R) : c.fault i R ≤ 3 / 2 * sq c T (c.own i) i R + 2 * b := by
  have h := miss_eq (c := c) (T := T) (c.own i) i R
  have := (abs_le.1 (hg i (c.own i))).2
  have := floor_ge (i := i) hg
  unfold Claims.fault; linarith

lemma truth_fault (hg : Good c T b R) (hi : T i = c.own i) : c.fault i R ≤ b := by
  have := floor_ge (i := i) hg
  unfold Claims.fault; rw [← hi]; linarith
end Fault

/-! ### One life -/

section Life
variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {b D η ε : ℝ} [Fintype κ] [Nonempty κ] {pick : List (Step X A) → ι}

lemma sq_mono (k : κ) (i : ι) (s) (R) : sq c T k i R ≤ sq c T k i (s :: R) := by
  simp only [sq, tot_cons]; exact le_add_of_nonneg_left (sq_nonneg _)

/-- While chance doesn't mislead: the fault stays near what it was when the claim was taken, and a claim that promises too little had little fault. -/
lemma held_spec (hη : 0 ≤ η) (hb : 0 ≤ b) (hp : ∀ R j, c.score η j R ≤ c.score η (pick R) R + ε) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) : ∀ R, Always c T b R →
    c.fault (held c pick b R).1 R ≤ 6 * c.fault (held c pick b R).1 (held c pick b R).2 + 11 * b ∧
    c.rate i₀ + η * c.fault (held c pick b R).1 (held c pick b R).2 ≤ c.rate (held c pick b R).1 + η * b + ε := by
  have fresh : ∀ R, Always c T b R → c.rate i₀ + η * c.fault (pick R) R ≤ c.rate (pick R) + η * b + ε := fun R h => by
    have h1 := hp R i₀
    have h2 := mul_le_mul_of_nonneg_left (truth_fault (h.good hb) hi₀) hη
    unfold Claims.score at h1; linarith
  intro R
  induction R with
  | nil => intro h; exact ⟨by have := fault_nonneg (c := c) (i := pick []) (R := []); simp only [held]; linarith, fresh _ h⟩
  | cons s R ih =>
    intro h
    unfold held
    split_ifs with hf
    · exact ⟨hf, (ih h.2).2⟩
    · exact ⟨by have := fault_nonneg (c := c) (i := pick (s :: R)) (R := s :: R); simp only; linarith, fresh _ h⟩

/-- Each time a claim is given up, at least half a nat has been learned under it. -/
lemma taken_le (hb : 0 < b) (W : New c T b) : ∀ R, Always c T b R → Always c T b (held c pick b R).2 ∧ (taken c pick b R : ℝ) / 2 +
    Real.log ((b + sq c T (c.own (held c pick b R).1) (held c pick b R).1 R) / (b + sq c T (c.own (held c pick b R).1) (held c pick b R).1 (held c pick b R).2)) ≤ W.learned R
  | [], _ => by simp [held, taken, sq, New.learned, div_self hb.ne', Always]
  | s :: R, h => by
    obtain ⟨ha, ih⟩ := taken_le hb W R h.2
    set i := (held c pick b R).1 with hi
    set R₀ := (held c pick b R).2 with hR₀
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
      simp only [sq, tot_cons] at this ⊢
      nlinarith
    unfold New.learned
    by_cases hf : c.fault i (s :: R) ≤ 6 * c.fault i R₀ + 11 * b
    · have e1 : held c pick b (s :: R) = held c pick b R := by rw [held, ite_eq_left hf]
      have e2 : taken c pick b (s :: R) = taken c pick b R := by rw [taken, ite_eq_left hf]
      rw [e1, e2, ← hi, ← hR₀]
      exact ⟨ha, by linarith⟩
    · have e1 : held c pick b (s :: R) = (pick (s :: R), s :: R) := by rw [held, ite_eq_right hf]
      have e2 : taken c pick b (s :: R) = taken c pick b R + 1 := by rw [taken, ite_eq_right hf]
      rw [e1, e2]
      refine ⟨h, ?_⟩
      have h1 := fault_le (i := i) h.1
      have h2 := le_fault (i := i) (ha.good hb.le)
      rw [not_le] at hf
      have hlog : (1 : ℝ) / 2 ≤ Real.log ((b + sq c T (c.own i) i (s :: R)) / (b + sq c T (c.own i) i R₀)) := by
        rw [Real.le_log_iff_exp_le (by positivity), le_div_iff₀ (by positivity)]
        have : Real.exp (1 / 2) ≤ 9 / 5 := by
          have h1 := exp_one_lt
          have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
          nlinarith [Real.exp_pos (1 / 2)]
        nlinarith
      have p3 := sq_nonneg' (c := c) (T := T) (c.own (pick (s :: R))) (pick (s :: R)) (s :: R)
      rw [div_self (by positivity), Real.log_one]
      push_cast; linarith

lemma sq_held_mono : ∀ R, ∀ i, sq c T (c.own i) i (held c pick b R).2 ≤ sq c T (c.own i) i R
  | [], _ => le_rfl
  | s :: R, i => by
    unfold held
    split_ifs
    · exact (sq_held_mono R i).trans (sq_mono _ _ _ _)
    · exact le_rfl

lemma taken_le' (hb : 0 < b) (W : New c T b) {R} (h : Always c T b R) : (taken c pick b R : ℝ) ≤ 2 * W.learned R := by
  have h1 := (taken_le (pick := pick) hb W R h).2
  have h0 := sq_nonneg' (c := c) (T := T) (c.own (held c pick b R).1) (held c pick b R).1 (held c pick b R).2
  have h2 := sq_held_mono (c := c) (T := T) (pick := pick) (b := b) R (held c pick b R).1
  have := Real.log_nonneg ((one_le_div (by positivity)).2 (by linarith : b + sq c T (c.own (held c pick b R).1) (held c pick b R).1 (held c pick b R).2 ≤ b + sq c T (c.own (held c pick b R).1) (held c pick b R).1 R))
  linarith

noncomputable def lucks' (c : Claims X A ι κ) (T : ι → κ) (pick : List (Step X A) → ι) (b : ℝ) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => luck c T (held c pick b R).1 s + lucks' c T pick b R

/-- One act: what the claim falls short of the true rate and what it is off by, together. The fault pays for both. -/
lemma act_le (hη : 0 < η) (hb : 0 < b) (hp : ∀ R j, c.score η j R ≤ c.score η (pick R) R + ε) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b)
    (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b) {R} (h : Always c T b R) (s : Step X A) :
    c.rate i₀ - c.rate (held c pick b R).1 + off c T (c.own (held c pick b R).1) (held c pick b R).1 s
      ≤ 37 / 12 * η * b + ε + 9 / 2 / η * Real.log (1 + W.u R s.x s.a) := by
  obtain ⟨h1, h2⟩ := held_spec hη.le hb.le hp hi₀ R h
  have h3 := le_fault (i := (held c pick b R).1) (h.good hb.le)
  have h4 := W.wide (held c pick b R).1 R s
  have h5 := hr (held c pick b R).1 s
  have hu := W.pos R s.x s.a
  have p0 := sq_nonneg' (c := c) (T := T) (c.own (held c pick b R).1) (held c pick b R).1 R
  have hlog := Real.le_log_one_add_of_nonneg hu
  set u := W.u R s.x s.a
  set e := off c T (c.own (held c pick b R).1) (held c pick b R).1 s
  set Q := sq c T (c.own (held c pick b R).1) (held c pick b R).1 R
  set f := c.fault (held c pick b R).1 (held c pick b R).2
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
  have hQ : b + Q ≤ 12 * f + 25 * b := by linarith
  -- `e ≤ (α / 2) (b + Q) + (3/2) l / (2 α)` with `α = η / 6`
  have ham : e ≤ η / 12 * (b + Q) + 9 / 2 / η * l := by
    have hx : 0 ≤ η / 12 * (b + Q) := by positivity
    have hy : 0 ≤ 9 / 2 / η * l := by positivity
    have : e ^ 2 ≤ 4 * ((η / 12 * (b + Q)) * (9 / 2 / η * l)) := by
      rw [show 4 * ((η / 12 * (b + Q)) * (9 / 2 / η * l)) = (b + Q) * (3 / 2 * l) by field_simp; ring]; exact hm
    nlinarith [sq_nonneg (η / 12 * (b + Q) - 9 / 2 / η * l), abs_le_of_sq_le_sq (by nlinarith [sq_nonneg (η / 12 * (b + Q) - 9 / 2 / η * l)] : e ^ 2 ≤ (η / 12 * (b + Q) + 9 / 2 / η * l) ^ 2) (by positivity), le_abs_self e]
  have := mul_le_mul_of_nonneg_left hQ (by positivity : 0 ≤ η / 12)
  linarith

lemma short_le' (hη : 0 < η) (hb : 0 < b) (hp : ∀ R j, c.score η j R ≤ c.score η (pick R) R + ε) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b)
    (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {x₀ : X} : ∀ R x, Always c T b R → w.Lived (live c pick b) x₀ R x →
    ∃ y, tot (fun s => c.rate i₀ - s.r) R ≤ R.length * (37 / 12 * η * b + ε) + 9 / 2 / η * W.learned R + lucks' c T pick b R
      + c.v (held c pick b R).1 x - c.v (held c pick b R).1 y + D * taken c pick b R
  | [], x, _, _ => ⟨x, by simp [lucks', taken, New.learned]⟩
  | s :: R, x, h, hR => by
    obtain ⟨hR, o, hs, rfl⟩ := hR
    obtain ⟨y, hy⟩ := short_le' hη hb hp hi₀ W hr hD R s.x h.2 hR
    have hg := act_le hη hb hp hi₀ W hr h.2 s
    have ha : s.a = c.act (held c pick b R).1 s.x := by rw [hs]; rfl
    have hq : c.h (c.own (held c pick b R).1) s.x s.a = c.v (held c pick b R).1 s.x := by rw [c.own_eq, ha]; rfl
    have hstep : tot (fun s => c.rate i₀ - s.r) (s :: R) ≤ (s :: R).length * (37 / 12 * η * b + ε) + 9 / 2 / η * W.learned (s :: R) + lucks' c T pick b (s :: R)
        + c.v (held c pick b R).1 s.y - c.v (held c pick b R).1 y + D * taken c pick b R := by
      simp only [tot_cons, New.learned, lucks', off, luck, Claims.target, hq, List.length_cons] at hy hg ⊢
      push_cast; linarith
    by_cases hf : c.fault (held c pick b R).1 (s :: R) ≤ 6 * c.fault (held c pick b R).1 (held c pick b R).2 + 11 * b
    · refine ⟨y, ?_⟩
      have e1 : held c pick b (s :: R) = held c pick b R := by rw [held, ite_eq_left hf]
      have e2 : taken c pick b (s :: R) = taken c pick b R := by rw [taken, ite_eq_left hf]
      rw [e1, e2]; exact hstep
    · refine ⟨s.y, ?_⟩
      have := hD (held c pick b R).1 s.y y
      have e2 : taken c pick b (s :: R) = taken c pick b R + 1 := by rw [taken, ite_eq_right hf]
      rw [e2]; push_cast; linarith

lemma lucks'_mean (hT : Closed w c T) : ∀ n R x, w.mean (live c pick b) (lucks' c T pick b) n R x = lucks' c T pick b R
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, lucks'_mean hT n, lucks', mul_add, sum_add_distrib, avg_const]
    rw [luck_mean hT, zero_add]

variable [Fintype ι]

/-- **One objective for one life.** The learner takes the claim with the highest rate less `η` times its fault, up to `ε`, lives by it, and takes a new one when that one's fault has grown.
Over `N` acts, without a return to any start and without a discount, no agent makes more in the mean than it does, the Bayes-optimal one and one told the world included, but for these terms. -/
theorem one_objective (hT : Closed w c T) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hp : ∀ R j, c.score η j R ≤ c.score η (pick R) R + ε) (hl : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ b)
    (W : New c T b) (N : ℕ) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c pick b) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (37 / 12 * η * b + ε) + 9 / 2 * J / η + N * (M + B) * (2 * Fintype.card ι * Fintype.card κ * Real.exp (-b / (4 * B ^ 2))) := by
  haveI : Nonempty ι := ⟨i₀⟩
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more hT hi₀ π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have low : ∀ R x, R.length = N → w.Lived (live c pick b) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 1) + N * (37 / 12 * η * b + ε) + 9 / 2 / η * J) + (-1 * lucks' c T pick b R + -(N * (M + B)) * misled c T b R) ≤ tot Step.r R := by
    intro R x hn hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hn)
    by_cases h : Always c T b R
    · obtain ⟨y, hy⟩ := short_le' hη hb hp hi₀ W hr hD R x h hR
      have h1 := hD (held c pick b R).1 x y
      have h2 := mul_le_mul_of_nonneg_left ((taken_le' (pick := pick) hb W h).trans (by linarith [hJ R hn] : _ ≤ 2 * J)) hD0
      have h3 := mul_le_mul_of_nonneg_left (hJ R hn) (by positivity : 0 ≤ 9 / 2 / η)
      rw [hsum, hn] at hy
      simp only [misled, ite_eq_left h]
      linarith
    · have hpt : ∀ R x, w.Lived (live c pick b) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks' c T pick b R ≤ R.length * (M + B) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks']
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl (held c pick b R).1 s.x (live c pick b R s.x) o : |luck c T (held c pick b R).1 s| ≤ B)).1
          simp only [tot_cons, lucks', List.length_cons]; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hn] at h1
      have h2 : 0 ≤ D * (2 * J + 1) := by positivity
      have h3 : 0 ≤ 9 / 2 / η * J := by positivity
      have h4 : 0 ≤ N * (37 / 12 * η * b + ε) := by positivity
      simp only [misled, ite_eq_right h]
      linarith
  have h := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_mul, mean_mul, lucks'_mean hT] at h
  have hbad := misled_le (b := b) hT hB hl (live c pick b) N [] x₀ trivial
  rw [bets_nil] at hbad
  simp only [lucks', tot_nil] at h up
  have := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + B))
  have e : 9 / 2 * J / η = 9 / 2 / η * J := by ring
  rw [e]; linarith
end Life

end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.one_objective
