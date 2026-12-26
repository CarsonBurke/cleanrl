import BamdpRate
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series

/-!
# A claim kept until the own life contradicts it

First form of `BamdpInNats`: live by the claim with the highest rate among those that fit the own record; keep it until the record contradicts it.
`one_life`: one world. `any_prior`: any prior over worlds, with what claims are off by linear in features the rule is not told. `wrong_le`: each contradiction has taught at least half a nat, so there are few.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace UntilWrong

/-- One act as the learner sees it: where, what, what it paid, where it led. -/
structure Step (X A : Type*) where
  x : X
  a : A
  r : ℝ
  y : X

/-- A world. The state may hold the whole past. -/
structure World (X A O : Type*) [Fintype O] where
  p : X → A → O → ℝ
  pay : X → A → O → ℝ
  next : X → A → O → X
  pos : ∀ x a o, 0 ≤ p x a o
  one : ∀ x a, ∑ o, p x a o = 1

/-- What the learner can claim: a rate of pay for the whole life and what a state and act are worth beside it. `h` are the readings a claim is held against. -/
structure Claims (X A ι κ : Type*) where
  q : ι → X → A → ℝ
  rate : ι → ℝ
  act : ι → X → A
  top : ∀ i x a, q i x a ≤ q i x (act i x)
  h : κ → X → A → ℝ
  own : ι → κ
  own_eq : ∀ i x a, h (own i) x a = q i x a

variable {X A O ι κ : Type*} [Fintype O]

/-- The sum of `f` over a record. -/
def tot (f : Step X A → ℝ) (R : List (Step X A)) : ℝ := (R.map f).sum

@[simp] lemma tot_nil (f : Step X A → ℝ) : tot f [] = 0 := rfl
@[simp] lemma tot_cons (f : Step X A → ℝ) (s : Step X A) (R) : tot f (s :: R) = f s + tot f R := by simp [tot]
lemma tot_nonneg {f : Step X A → ℝ} (h : ∀ s, 0 ≤ f s) : ∀ R, 0 ≤ tot f R
  | [] => le_rfl
  | s :: R => by rw [tot_cons]; exact add_nonneg (h s) (tot_nonneg h R)

/-! ### The rule. It reads the claims and the own record, nothing of the world. -/

section Rule
variable (c : Claims X A ι κ)

/-- What claim `i` says a state is worth. -/
def Claims.v (i : ι) (x : X) : ℝ := c.q i x (c.act i x)

/-- What claim `i` should have said before the act, by what came of it. -/
def Claims.target (i : ι) (s : Step X A) : ℝ := s.r - c.rate i + c.v i s.y

/-- How far reading `k` was from the targets of claim `i`. -/
def Claims.miss (k : κ) (i : ι) (R : List (Step X A)) : ℝ := tot (fun s => (c.h k s.x s.a - c.target i s) ^ 2) R

/-- No reading meets the targets of claim `i` better than `i` itself by more than `b`. -/
def Claims.Fits (b : ℝ) (i : ι) (R : List (Step X A)) : Prop := ∀ k, c.miss (c.own i) i R ≤ c.miss k i R + b

variable [Fintype ι] [Nonempty ι]

lemma exists_pick (b : ℝ) (R : List (Step X A)) : ∃ i, (∃ j, c.Fits b j R) → c.Fits b i R ∧ ∀ j, c.Fits b j R → c.rate j ≤ c.rate i := by
  classical
  by_cases h : ∃ j, c.Fits b j R
  · obtain ⟨j, hj⟩ := h
    obtain ⟨i, hi, hm⟩ := (univ.filter fun i => c.Fits b i R).exists_max_image c.rate ⟨j, by simp [hj]⟩
    exact ⟨i, fun _ => ⟨(mem_filter.1 hi).2, fun j hj => hm j (by simp [hj])⟩⟩
  · exact ⟨Classical.arbitrary ι, fun h' => absurd h' h⟩

/-- Of the claims that fit the record, one with the highest rate. -/
noncomputable def Claims.pick (b : ℝ) (R : List (Step X A)) : ι := (exists_pick c b R).choose

open Classical in
/-- The claim lived by: the last one, until the record contradicts it. -/
noncomputable def Claims.cur (b : ℝ) : List (Step X A) → ι
  | [] => c.pick b []
  | s :: R => if c.Fits (14 * b) (Claims.cur b R) (s :: R) then Claims.cur b R else c.pick b (s :: R)

open Classical in
/-- How often a claim was contradicted. -/
noncomputable def Claims.wrong (b : ℝ) : List (Step X A) → ℕ
  | [] => 0
  | s :: R => if c.Fits (14 * b) (c.cur b R) (s :: R) then Claims.wrong b R else Claims.wrong b R + 1

/-- Do what the claim lived by calls best. -/
noncomputable def Claims.rule (b : ℝ) (R : List (Step X A)) (x : X) : A := c.act (c.cur b R) x
end Rule

/-! ### Lives -/

section Lives
variable (w : World X A O)

/-- The act `a` at `x` with outcome `o`, as seen. -/
def World.step (x : X) (a : A) (o : O) : Step X A := ⟨x, a, w.pay x a o, w.next x a o⟩

/-- The mean of `F` over the records of `n` more acts under the rule `π`, which reads the whole record. -/
def World.mean (π : List (Step X A) → X → A) (F : List (Step X A) → ℝ) : ℕ → List (Step X A) → X → ℝ
  | 0, R, _ => F R
  | n + 1, R, x => ∑ o, w.p x (π R x) o * World.mean π F n (w.step x (π R x) o :: R) (w.next x (π R x) o)

/-- `R` is a record of a life under `π` from `x₀` that is now at `x`. -/
def World.Lived (π : List (Step X A) → X → A) (x₀ : X) : List (Step X A) → X → Prop
  | [], x => x = x₀
  | s :: R, x => World.Lived π x₀ R s.x ∧ ∃ o, s = w.step s.x (π R s.x) o ∧ x = s.y

variable {w} {π : List (Step X A) → X → A}

lemma avg_le {x a} {f g : O → ℝ} (h : ∀ o, f o ≤ g o) : ∑ o, w.p x a o * f o ≤ ∑ o, w.p x a o * g o :=
  sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (h o) (w.pos x a o)

lemma avg_const {x a} (b : ℝ) : ∑ o, w.p x a o * b = b := by rw [← sum_mul, w.one, one_mul]

lemma mean_le {x₀ : X} {F G : List (Step X A) → ℝ} (N : ℕ) (h : ∀ R x, R.length = N → w.Lived π x₀ R x → F R ≤ G R) :
    ∀ n R x, R.length + n = N → w.Lived π x₀ R x → w.mean π F n R x ≤ w.mean π G n R x
  | 0, R, x, hn, hR => h R x (by simpa using hn) hR
  | n + 1, R, x, hn, hR => avg_le fun o => mean_le N h n _ _ (by simp only [List.length_cons]; omega) ⟨hR, o, rfl, rfl⟩

lemma mean_add (F G : List (Step X A) → ℝ) : ∀ n R x, w.mean π (fun R => F R + G R) n R x = w.mean π F n R x + w.mean π G n R x
  | 0, _, _ => rfl
  | n + 1, R, x => by simp only [World.mean, mean_add F G n, mul_add, sum_add_distrib]

lemma mean_mul (b : ℝ) (F : List (Step X A) → ℝ) : ∀ n R x, w.mean π (fun R => b * F R) n R x = b * w.mean π F n R x
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, mean_mul b F n, mul_sum]
    exact sum_congr rfl fun o _ => by ring

lemma mean_const (b : ℝ) : ∀ n R x, w.mean π (fun _ => b) n R x = b
  | 0, _, _ => rfl
  | n + 1, R, x => by simp only [World.mean, mean_const b n, avg_const]
end Lives

/-! ### The world behind the claims -/

/-- `T i` is the reading that says at every state and act what the targets of claim `i` are in the mean. The learner doesn't know it. -/
def Closed (w : World X A O) (c : Claims X A ι κ) (T : ι → κ) : Prop :=
  ∀ i x a, c.h (T i) x a = ∑ o, w.p x a o * c.target i (w.step x a o)

section Good
variable (c : Claims X A ι κ) (T : ι → κ)

/-- By how much reading `k` differs from the mean of the targets of `i`. -/
def off (k : κ) (i : ι) (s : Step X A) : ℝ := c.h k s.x s.a - c.h (T i) s.x s.a
/-- The chance in a target. -/
def luck (i : ι) (s : Step X A) : ℝ := c.h (T i) s.x s.a - c.target i s

/-- `cross` is what chance does to the comparison of two readings. -/
def cross (k : κ) (i : ι) : List (Step X A) → ℝ := tot fun s => 2 * off c T k i s * luck c T i s
def sq (k : κ) (i : ι) : List (Step X A) → ℝ := tot fun s => off c T k i s ^ 2

def Good (b : ℝ) (R : List (Step X A)) : Prop := ∀ i k, |cross c T k i R| ≤ sq c T k i R / 2 + b

/-- Chance never misled by more than `b`, all life long. -/
def Always (b : ℝ) : List (Step X A) → Prop
  | [] => True
  | s :: R => Good c T b (s :: R) ∧ Always b R

variable {c T} {b : ℝ}

lemma sq_nonneg' (k : κ) (i : ι) (R) : 0 ≤ sq c T k i R := tot_nonneg (fun _ => sq_nonneg _) R

lemma good_nil (hb : 0 ≤ b) : Good c T b [] := fun i k => by simp [cross, sq, hb]

lemma Always.good (hb : 0 ≤ b) : ∀ {R}, Always c T b R → Good c T b R
  | [], _ => good_nil hb
  | _ :: _, h => h.1

lemma miss_eq (k : κ) (i : ι) : ∀ R, c.miss k i R = c.miss (T i) i R + sq c T k i R + cross c T k i R
  | [] => by simp [Claims.miss, sq, cross]
  | s :: R => by
    have := miss_eq k i R
    simp only [Claims.miss, sq, cross, tot_cons] at this ⊢
    simp only [off, luck] at this ⊢
    linear_combination this

/-- A claim whose readings are their own mean fits, whatever else could be read. -/
lemma truth_fits {R} (hg : Good c T b R) {i : ι} (hi : T i = c.own i) : c.Fits b i R := fun k => by
  have h := miss_eq (c := c) (T := T) k i R
  have := (abs_le.1 (hg i k)).1
  have := sq_nonneg' (c := c) (T := T) k i R
  rw [← hi]; linarith

lemma sq_of_fits {R} {m : ℝ} (hg : Good c T b R) {i : ι} (hf : c.Fits m i R) : sq c T (c.own i) i R ≤ 2 * (m + b) := by
  have h := miss_eq (c := c) (T := T) (c.own i) i R
  have := (abs_le.1 (hg i (c.own i))).1
  have := hf (T i)
  linarith

lemma sq_of_not_fits {R} {m : ℝ} (hg : Good c T b R) {i : ι} (hf : ¬ c.Fits m i R) : m - 2 * b < 3 / 2 * sq c T (c.own i) i R := by
  simp only [Claims.Fits, not_forall, not_le] at hf
  obtain ⟨k, hk⟩ := hf
  have h := miss_eq (c := c) (T := T) (c.own i) i R
  have h' := miss_eq (c := c) (T := T) k i R
  have := (abs_le.1 (hg i (c.own i))).2
  have := (abs_le.1 (hg i k)).1
  have := sq_nonneg' (c := c) (T := T) k i R
  linarith
end Good

/-! ### Chance -/

section Chance

/-- Hoeffding's lemma for finitely many outcomes. -/
lemma hoeffding {p ξ : O → ℝ} (hp : ∀ o, 0 ≤ p o) (h1 : ∑ o, p o = 1) (h0 : ∑ o, p o * ξ o = 0) {B : ℝ} (hB : 0 < B) (hξ : ∀ o, |ξ o| ≤ B) (t : ℝ) :
    ∑ o, p o * Real.exp (t * ξ o) ≤ Real.exp ((t * B) ^ 2 / 2) := by
  have key : ∀ o, Real.exp (t * ξ o) ≤ Real.cosh (t * B) + ξ o / B * Real.sinh (t * B) := fun o => by
    obtain ⟨hl, hu⟩ := abs_le.1 (hξ o)
    have ha : -1 ≤ ξ o / B := by rw [le_div_iff₀ hB]; linarith
    have hb : ξ o / B ≤ 1 := by rw [div_le_iff₀ hB]; linarith
    have h := convexOn_exp.2 (Set.mem_univ (t * B)) (Set.mem_univ (-(t * B))) (show 0 ≤ (1 + ξ o / B) / 2 by linarith)
      (show 0 ≤ (1 - ξ o / B) / 2 by linarith) (by ring)
    simp only [smul_eq_mul] at h
    have e : (1 + ξ o / B) / 2 * (t * B) + (1 - ξ o / B) / 2 * -(t * B) = t * ξ o := by field_simp; ring
    rw [e] at h
    rw [Real.cosh_eq, Real.sinh_eq]
    linarith
  calc ∑ o, p o * Real.exp (t * ξ o) ≤ ∑ o, p o * (Real.cosh (t * B) + ξ o / B * Real.sinh (t * B)) :=
        sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (key o) (hp o)
    _ = Real.cosh (t * B) * ∑ o, p o + Real.sinh (t * B) / B * ∑ o, p o * ξ o := by
        rw [mul_sum, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
    _ ≤ _ := by rw [h1, h0]; simpa using Real.cosh_le_exp_half_sq (t * B)

variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {B b : ℝ} [Fintype ι] [Fintype κ]

/-- What a bet that chance misleads would be worth by now, over all pairs of a claim and a reading, both ways. -/
noncomputable def bets (c : Claims X A ι κ) (T : ι → κ) (B b : ℝ) (R : List (Step X A)) : ℝ :=
  ∑ i, ∑ k, (Real.exp (-(cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)) + Real.exp (-(-cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)))

lemma bets_nonneg (R) : 0 ≤ bets c T B b R := sum_nonneg fun _ _ => sum_nonneg fun _ _ => by positivity

lemma bets_nil : bets c T B b [] = 2 * Fintype.card ι * Fintype.card κ * Real.exp (-b / (4 * B ^ 2)) := by
  simp [bets, cross, sq]; ring

lemma one_le_bets (hB : 0 < B) {R} (h : ¬ Good c T b R) : 1 ≤ bets c T B b R := by
  simp only [Good, not_forall, not_le, lt_abs] at h
  obtain ⟨i, k, h⟩ := h
  refine le_trans ?_ (single_le_sum (f := fun i => ∑ k, _) (fun _ _ => sum_nonneg fun _ _ => by positivity) (mem_univ i))
  refine le_trans ?_ (single_le_sum (f := fun k => _) (fun _ _ => by positivity) (mem_univ k))
  have hB' : 0 < 4 * B ^ 2 := by positivity
  rcases h with h | h
  · have : 1 ≤ Real.exp (-(-cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)) := Real.one_le_exp (div_nonneg (by linarith) hB'.le)
    have := Real.exp_pos (-(cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)); linarith
  · have : 1 ≤ Real.exp (-(cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)) := Real.one_le_exp (div_nonneg (by linarith) hB'.le)
    have := Real.exp_pos (-(-cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)); linarith

omit [Fintype ι] [Fintype κ] in
lemma luck_mean (hT : Closed w c T) (i : ι) (x : X) (a : A) : ∑ o, w.p x a o * luck c T i (w.step x a o) = 0 := by
  simp only [luck, World.step, mul_sub, sum_sub_distrib]
  rw [avg_const, hT i x a]; exact sub_self _

lemma bet_step (hT : Closed w c T) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B) (i : ι) (k : κ) (R) (x : X) (a : A) {σ : ℝ} (hσ : σ ^ 2 = 1) :
    ∑ o, w.p x a o * Real.exp (-(σ * cross c T k i (w.step x a o :: R) + sq c T k i (w.step x a o :: R) / 2 + b) / (4 * B ^ 2))
      ≤ Real.exp (-(σ * cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)) := by
  set e := c.h k x a - c.h (T i) x a with he
  have hB' : B ≠ 0 := hB.ne'
  have h := hoeffding (w.pos x a) (w.one x a) (luck_mean hT i x a) hB (hl i x a) (-(σ * e) / (2 * B ^ 2))
  set K := Real.exp (-(σ * cross c T k i R + sq c T k i R / 2 + b) / (4 * B ^ 2)) with hK
  have split : ∀ o, Real.exp (-(σ * cross c T k i (w.step x a o :: R) + sq c T k i (w.step x a o :: R) / 2 + b) / (4 * B ^ 2))
      = K * Real.exp (-(e ^ 2) / (8 * B ^ 2)) * Real.exp (-(σ * e) / (2 * B ^ 2) * luck c T i (w.step x a o)) := fun o => by
    rw [hK, ← Real.exp_add, ← Real.exp_add]
    congr 1
    have : off c T k i (w.step x a o) = e := rfl
    simp only [cross, sq, tot_cons, this]
    field_simp; ring
  calc _ = K * Real.exp (-(e ^ 2) / (8 * B ^ 2)) * ∑ o, w.p x a o * Real.exp (-(σ * e) / (2 * B ^ 2) * luck c T i (w.step x a o)) := by
        rw [mul_sum]; exact sum_congr rfl fun o _ => by rw [split o]; ring
    _ ≤ K * Real.exp (-(e ^ 2) / (8 * B ^ 2)) * Real.exp ((-(σ * e) / (2 * B ^ 2) * B) ^ 2 / 2) := mul_le_mul_of_nonneg_left h (by positivity)
    _ = K := by
        rw [mul_assoc, ← Real.exp_add]
        have : -(e ^ 2) / (8 * B ^ 2) + (-(σ * e) / (2 * B ^ 2) * B) ^ 2 / 2 = 0 := by
          have : (-(σ * e) / (2 * B ^ 2) * B) ^ 2 = e ^ 2 / (4 * B ^ 2) := by
            rw [show (-(σ * e) / (2 * B ^ 2) * B) ^ 2 = σ ^ 2 * (e ^ 2 * B ^ 2 / (2 * B ^ 2) ^ 2) by ring, hσ]; field_simp; ring
          rw [this]; field_simp; ring
        rw [this, Real.exp_zero, mul_one]

/-- No act makes the bets worth more in the mean. -/
lemma bets_step (hT : Closed w c T) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B) (R) (x : X) (a : A) :
    ∑ o, w.p x a o * bets c T B b (w.step x a o :: R) ≤ bets c T B b R := by
  simp only [bets, mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun i _ => ?_
  rw [sum_comm]
  refine sum_le_sum fun k _ => ?_
  simp only [mul_add, sum_add_distrib]
  have h1 := bet_step (b := b) hT hB hl i k R x a (σ := 1) (by norm_num)
  have h2 := bet_step (b := b) hT hB hl i k R x a (σ := -1) (by norm_num)
  simp only [one_mul, neg_one_mul] at h1 h2
  exact add_le_add h1 h2

open Classical in
/-- One if chance ever misled. -/
noncomputable def misled (c : Claims X A ι κ) (T : ι → κ) (b : ℝ) (R : List (Step X A)) : ℝ := if Always c T b R then 0 else 1

lemma misled_le (hT : Closed w c T) (hB : 0 < B) (hl : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B) (π) : ∀ n R x, Always c T b R →
    w.mean π (misled c T b) n R x ≤ bets c T B b R
  | 0, R, x, h => by simp [World.mean, misled, h, bets_nonneg]
  | n + 1, R, x, h => by
    refine le_trans (avg_le fun o => ?_) (bets_step hT hB hl R x (π R x))
    by_cases hg : Good c T b (w.step x (π R x) o :: R)
    · exact misled_le hT hB hl π n _ _ ⟨hg, h⟩
    · refine le_trans ?_ (one_le_bets hB hg)
      have : ∀ n R x, w.mean π (misled c T b) n R x ≤ 1 := by
        intro n
        induction n with
        | zero => intro R x; simp only [World.mean, misled]; split_ifs <;> norm_num
        | succ n ih => intro R x; exact (avg_le fun o => ih _ _).trans (avg_const _).le
      exact this _ _ _
end Chance

lemma exp_one_lt : Real.exp 1 < 2.75 := by
  have h := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 5) (by norm_num)
  norm_num [Finset.sum_range_succ, Nat.factorial] at h ⊢; linarith

lemma exp_one_gt : 2.5 ≤ Real.exp 1 := by
  have h := Real.quadratic_le_exp_of_nonneg (x := 1) (by norm_num)
  linarith

/-! ### What the own life leaves to be learned -/

/-- `u R x a` says how new the act is to the record: a claim that was off by little so far can be off by much only where something is new. -/
structure New (c : Claims X A ι κ) (T : ι → κ) (b : ℝ) where
  u : List (Step X A) → X → A → ℝ
  pos : ∀ R x a, 0 ≤ u R x a
  wide : ∀ i R (s : Step X A), off c T (c.own i) i s ^ 2 ≤ (b + sq c T (c.own i) i R) * u R s.x s.a

/-- What a life has learned. -/
noncomputable def New.learned {c : Claims X A ι κ} {T : ι → κ} {b : ℝ} (W : New c T b) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => Real.log (1 + W.u R s.x s.a) + W.learned R

section Life
variable {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {b D : ℝ} [Fintype ι] [Nonempty ι]

lemma pick_spec {R} (h : ∃ j, c.Fits b j R) : c.Fits b (c.pick b R) R ∧ ∀ j, c.Fits b j R → c.rate j ≤ c.rate (c.pick b R) := (exists_pick c b R).choose_spec h

/-- While chance doesn't mislead, the claim lived by has been off by little, and promises no less than the truth. -/
lemma cur_spec (hb : 0 ≤ b) {i₀ : ι} (h0 : T i₀ = c.own i₀) : ∀ R, Always c T b R → sq c T (c.own (c.cur b R)) (c.cur b R) R ≤ 30 * b ∧ c.rate i₀ ≤ c.rate (c.cur b R)
  | [], _ => ⟨by simpa [sq] using hb, (pick_spec ⟨i₀, truth_fits (good_nil hb) h0⟩).2 _ (truth_fits (good_nil hb) h0)⟩
  | s :: R, h => by
    have ih := cur_spec hb h0 R h.2
    unfold Claims.cur
    split_ifs with hf
    · exact ⟨by linarith [sq_of_fits h.1 hf], ih.2⟩
    · have ht := truth_fits h.1 h0
      have hp := pick_spec ⟨i₀, ht⟩
      exact ⟨by linarith [sq_of_fits h.1 hp.1], hp.2 _ ht⟩

lemma learned_nonneg (W : New c T b) : ∀ R, 0 ≤ W.learned R
  | [] => le_rfl
  | s :: R => add_nonneg (Real.log_nonneg (by linarith [W.pos R s.x s.a])) (learned_nonneg W R)

/-- **Every contradiction has taught at least half a nat.** -/
lemma wrong_le (hb : 0 < b) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b) : ∀ R, Always c T b R →
    (c.wrong b R : ℝ) / 2 + Real.log ((b + sq c T (c.own (c.cur b R)) (c.cur b R) R) / (5 * b)) ≤ W.learned R
  | [], _ => by
    simp only [Claims.wrong, sq, tot_nil, New.learned, Nat.cast_zero, zero_div, zero_add, add_zero]
    exact Real.log_nonpos (by positivity) (by rw [div_le_one (by positivity)]; linarith)
  | s :: R, h => by
    have ih := wrong_le hb hi₀ W R h.2
    set i := c.cur b R with hi
    have h0 := sq_nonneg' (c := c) (T := T) (c.own i) i R
    have h1 := sq_nonneg' (c := c) (T := T) (c.own i) i (s :: R)
    have hu := W.pos R s.x s.a
    have grow : Real.log ((b + sq c T (c.own i) i (s :: R)) / (5 * b)) ≤ Real.log (1 + W.u R s.x s.a) + Real.log ((b + sq c T (c.own i) i R) / (5 * b)) := by
      rw [← Real.log_mul (by positivity) (by positivity)]
      refine Real.log_le_log (by positivity) ?_
      rw [mul_div_assoc', div_le_div_iff_of_pos_right (by positivity)]
      have := W.wide i R s
      simp only [sq, tot_cons] at this ⊢
      nlinarith
    unfold Claims.wrong Claims.cur New.learned
    rw [← hi]
    split_ifs with hf
    · linarith
    · have hn := sq_of_not_fits h.1 hf
      have hlog : (1 : ℝ) / 2 ≤ Real.log ((b + sq c T (c.own i) i (s :: R)) / (5 * b)) := by
        rw [Real.le_log_iff_exp_le (by positivity), le_div_iff₀ (by positivity)]
        have : Real.exp (1 / 2) ≤ 9 / 5 := by
          have h1 := exp_one_lt
          have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
          nlinarith [Real.exp_pos (1 / 2)]
        nlinarith
      have hs := sq_nonneg' (c := c) (T := T) (c.own (c.pick b (s :: R))) (c.pick b (s :: R)) (s :: R)
      have : Real.log ((b + sq c T (c.own (c.pick b (s :: R))) (c.pick b (s :: R)) (s :: R)) / (5 * b)) ≤ 0 := by
        have := sq_of_fits h.1 (pick_spec ⟨i₀, truth_fits h.1 hi₀⟩).1
        exact Real.log_nonpos (by positivity) (by rw [div_le_one (by positivity)]; linarith)
      push_cast; linarith

lemma wrong_le' (hb : 0 < b) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b) {R} (h : Always c T b R) : (c.wrong b R : ℝ) ≤ 2 * W.learned R + 4 := by
  have h1 := wrong_le hb hi₀ W R h
  have h0 := sq_nonneg' (c := c) (T := T) (c.own (c.cur b R)) (c.cur b R) R
  have h2 : -2 ≤ Real.log ((b + sq c T (c.own (c.cur b R)) (c.cur b R) R) / (5 * b)) := by
    rw [Real.le_log_iff_exp_le (by positivity), le_div_iff₀ (by positivity)]
    have : Real.exp (-2) ≤ 1 / 5 := by
      have h1 := exp_one_gt
      have h2 : Real.exp (-2) * Real.exp 1 ^ 2 = 1 := by rw [← Real.exp_nat_mul, ← Real.exp_add]; norm_num
      have h3 : 5 ≤ Real.exp 1 ^ 2 := by nlinarith
      nlinarith [Real.exp_pos (-2)]
    nlinarith
  linarith

/-- By how much the claims lived by were off, act by act, added up. -/
noncomputable def err (c : Claims X A ι κ) (T : ι → κ) (b : ℝ) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => off c T (c.own (c.cur b R)) (c.cur b R) s + err c T b R
noncomputable def errSq (c : Claims X A ι κ) (T : ι → κ) (b : ℝ) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => off c T (c.own (c.cur b R)) (c.cur b R) s ^ 2 + errSq c T b R
/-- The chance in what the claims lived by were held against, added up. -/
noncomputable def lucks (c : Claims X A ι κ) (T : ι → κ) (b : ℝ) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => luck c T (c.cur b R) s + lucks c T b R

lemma err_sq_le : ∀ R, 0 ≤ errSq c T b R ∧ err c T b R ^ 2 ≤ R.length * errSq c T b R
  | [] => by simp [err, errSq]
  | s :: R => by
    obtain ⟨h0, h⟩ := err_sq_le R
    simp only [err, errSq, List.length_cons]
    push_cast
    set e := off c T (c.own (c.cur b R)) (c.cur b R) s
    set E := err c T b R
    set S := errSq c T b R
    have hn : (0 : ℝ) ≤ R.length := Nat.cast_nonneg _
    refine ⟨by positivity, ?_⟩
    -- `2 e E ≤ n e² + E² / n`, and `E² / n ≤ S`
    have key : 2 * e * E ≤ R.length * e ^ 2 + S := by
      rcases hn.eq_or_lt with hz | hz
      · rw [← hz, zero_mul] at h
        have : E = 0 := pow_eq_zero_iff (two_ne_zero) |>.1 (le_antisymm h (sq_nonneg _))
        rw [this, ← hz]; linarith
      · have h1 : 0 ≤ (R.length * e - E) ^ 2 := sq_nonneg _
        have : R.length * (2 * e * E) ≤ R.length * (R.length * e ^ 2 + S) := by nlinarith
        exact le_of_mul_le_mul_left this hz
    nlinarith

lemma errSq_le (hb : 0 < b) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b) (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ 31 * b) :
    ∀ R, Always c T b R → errSq c T b R ≤ 62 * b * W.learned R
  | [], _ => by simp [errSq, New.learned]
  | s :: R, h => by
    have ih := errSq_le hb hi₀ W hr R h.2
    have h30 := (cur_spec hb.le hi₀ R h.2).1
    have hu := W.pos R s.x s.a
    have hw := W.wide (c.cur b R) R s
    have h31 := hr (c.cur b R) s
    set u := W.u R s.x s.a
    have hlog := Real.le_log_one_add_of_nonneg hu
    simp only [errSq, New.learned]
    set e := off c T (c.own (c.cur b R)) (c.cur b R) s ^ 2
    have h1 : e ≤ 31 * b * u := hw.trans (mul_le_mul_of_nonneg_right (by linarith) hu)
    have h2 : e ≤ 62 * b * (2 * u / (u + 2)) := by
      rw [mul_div_assoc', le_div_iff₀ (by linarith)]; nlinarith
    have := mul_le_mul_of_nonneg_left hlog (by positivity : (0 : ℝ) ≤ 62 * b)
    linarith

/-- The life so far, against the truth's rate. -/
lemma short_le (hb : 0 < b) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {x₀ : X} : ∀ R x, Always c T b R → w.Lived (c.rule b) x₀ R x →
    ∃ y, tot (fun s => c.rate i₀ - s.r) R ≤ err c T b R + lucks c T b R + c.v (c.cur b R) x - c.v (c.cur b R) y + D * c.wrong b R
  | [], x, _, _ => ⟨x, by simp [err, lucks, Claims.wrong]⟩
  | s :: R, x, h, hR => by
    obtain ⟨hR, o, hs, rfl⟩ := hR
    obtain ⟨y, hy⟩ := short_le hb hi₀ hD R s.x h.2 hR
    have hg := (cur_spec hb.le hi₀ R h.2).2
    have ha : s.a = c.act (c.cur b R) s.x := by rw [hs]; rfl
    have hq : c.h (c.own (c.cur b R)) s.x s.a = c.v (c.cur b R) s.x := by rw [c.own_eq, ha]; rfl
    have hstep : tot (fun s => c.rate i₀ - s.r) (s :: R) ≤ err c T b (s :: R) + lucks c T b (s :: R) + c.v (c.cur b R) s.y - c.v (c.cur b R) y + D * c.wrong b R := by
      simp only [tot_cons, err, lucks, off, luck, Claims.target, hq] at hy ⊢
      linarith
    by_cases hf : c.Fits (14 * b) (c.cur b R) (s :: R)
    · exact ⟨y, by simpa only [Claims.cur, Claims.wrong, ite_eq_left hf] using hstep⟩
    · refine ⟨s.y, ?_⟩
      have := hD (c.cur b R) s.y y
      simp only [Claims.cur, Claims.wrong, ite_eq_right hf]
      push_cast; linarith

lemma lucks_mean (hT : Closed w c T) : ∀ n R x, w.mean (c.rule b) (lucks c T b) n R x = lucks c T b R
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, lucks_mean hT n, lucks, mul_add, sum_add_distrib, avg_const, luck_mean hT, zero_add]

/-- No agent, whatever it was told, makes more than the true rate and one spread. -/
lemma no_more (hT : Closed w c T) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (π : List (Step X A) → X → A) {m : ℝ} (hm : ∀ y, m ≤ c.v i₀ y) :
    ∀ n R x, w.mean π (tot Step.r) n R x ≤ tot Step.r R + n * c.rate i₀ + c.v i₀ x - m
  | 0, R, x => by simp only [World.mean, Nat.cast_zero, zero_mul, add_zero]; linarith [hm x]
  | n + 1, R, x => by
    refine (avg_le fun o => no_more hT hi₀ π hm n _ _).trans ?_
    have h1 : ∑ o, w.p x (π R x) o * c.target i₀ (w.step x (π R x) o) = c.q i₀ x (π R x) := by rw [← hT, hi₀, c.own_eq]
    have h2 := c.top i₀ x (π R x)
    have e : ∀ o, tot Step.r (w.step x (π R x) o :: R) + n * c.rate i₀ + c.v i₀ (w.next x (π R x) o) - m
        = c.target i₀ (w.step x (π R x) o) + (tot Step.r R + (n + 1) * c.rate i₀ - m) := fun o => by simp only [tot_cons, Claims.target, World.step]; ring
    simp only [e, mul_add, sum_add_distrib, h1, avg_const]
    push_cast; unfold Claims.v; linarith

variable [Fintype κ]

/-- **One life.** `N` acts without a return to any start, no discount. The learner is `rule`: it lives by the most hopeful claim that fits its own record until the record contradicts it.
No agent makes more in the mean than it does, the Bayes-optimal one and one that was told the world included, but for the four terms. -/
theorem one_life (hT : Closed w c T) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hb : 0 < b) (hl : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, off c T (c.own i) i s ^ 2 ≤ 31 * b)
    (W : New c T b) (N : ℕ) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (c.rule b) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 6) + √(62 * N * b * J) + N * (M + B) * (2 * Fintype.card ι * Fintype.card κ * Real.exp (-b / (4 * B ^ 2))) := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more hT hi₀ π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  -- a lower bound for every single life
  have low : ∀ R x, R.length = N → w.Lived (c.rule b) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 5) + √(62 * N * b * J)) + (-1 * lucks c T b R + -(N * (M + B)) * misled c T b R) ≤ tot Step.r R := by
    intro R x hn hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hn)
    by_cases h : Always c T b R
    · obtain ⟨y, hy⟩ := short_le hb hi₀ hD R x h hR
      have h1 := hD (c.cur b R) x y
      have h2 := mul_le_mul_of_nonneg_left ((wrong_le' hb hi₀ W h).trans (by linarith [hJ R hn] : _ ≤ 2 * J + 4)) hD0
      have h3 : err c T b R ≤ √(62 * N * b * J) := by
        refine Real.le_sqrt_of_sq_le ((err_sq_le R).2.trans ?_)
        rw [hn]
        have := (errSq_le hb hi₀ W hr R h).trans (mul_le_mul_of_nonneg_left (hJ R hn) (by positivity))
        have := mul_le_mul_of_nonneg_left this (Nat.cast_nonneg (α := ℝ) N)
        linarith
      rw [hsum, hn] at hy
      simp only [misled, ite_eq_left h]
      linarith
    · have hpt : ∀ R x, w.Lived (c.rule b) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks c T b R ≤ R.length * (M + B) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks]
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl (c.cur b R) s.x (c.rule b R s.x) o : |luck c T (c.cur b R) s| ≤ B)).1
          simp only [tot_cons, lucks, List.length_cons]; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hn] at h1
      have h2 : 0 ≤ D * (2 * J + 5) := by positivity
      have h3 := Real.sqrt_nonneg (62 * N * b * J)
      simp only [misled, ite_eq_right h]
      linarith
  have h := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_mul, mean_mul, lucks_mean hT] at h
  have hbad := misled_le (b := b) hT hB hl (c.rule b) N [] x₀ trivial
  rw [bets_nil] at hbad
  simp only [lucks, tot_nil] at h up
  have := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + B))
  linarith
end Life

/-! ### What there is to learn, counted in features the learner doesn't know -/

section Features
open Matrix
variable {k : Type*} [Fintype k] [DecidableEq k] {c : Claims X A ι κ} {T : ι → κ} {b S L : ℝ}

/-- What the record leaves open along the features `f`. Used in the proof only. -/
noncomputable def cov (f : X → A → k → ℝ) (b S : ℝ) : List (Step X A) → Matrix k k ℝ
  | [] => (S / b) • 1
  | s :: R => Belief.stepP 1 (f s.x s.a) (cov f b S R)

lemma cov_pos (f : X → A → k → ℝ) (hb : 0 < b) (hS : 0 < S) : ∀ R, (cov f b S R).PosDef
  | [] => Matrix.PosDef.one.smul (div_pos hS hb)
  | _ :: R => Belief.stepP_posDef one_pos (cov_pos f hb hS R)

lemma cov_form (f : X → A → k → ℝ) (hb : 0 < b) (hS : 0 < S) (W : k → ℝ) : ∀ R : List (Step X A),
    W ⬝ᵥ (cov f b S R)⁻¹ *ᵥ W = b / S * (W ⬝ᵥ W) + tot (fun s => (f s.x s.a ⬝ᵥ W) ^ 2) R
  | [] => by
    have h : ((S / b) • (1 : Matrix k k ℝ))⁻¹ = (b / S) • 1 := by
      refine Matrix.inv_eq_right_inv ?_
      rw [smul_mul_smul_comm, one_mul, div_mul_div_comm, mul_comm S b, div_self (by positivity), one_smul]
    simp [cov, h, Matrix.smul_mulVec]
  | s :: R => by
    have hv : vecMulVec (f s.x s.a) (f s.x s.a) *ᵥ W = (f s.x s.a ⬝ᵥ W) • f s.x s.a := by
      ext i; simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, sum_mul]; exact sum_congr rfl fun _ _ => by ring
    rw [cov, Belief.stepP_inv one_pos (cov_pos f hb hS R), Matrix.add_mulVec, dotProduct_add, cov_form f hb hS W R, inv_one, one_smul, hv, dotProduct_smul, smul_eq_mul,
      dotProduct_comm W (f s.x s.a), tot_cons]
    ring

/-- If what each claim is off by is linear in features, of any kind, the newness of an act is its width under the record. -/
noncomputable def New.features (f : X → A → k → ℝ) (W : ι → k → ℝ) (hb : 0 < b) (hS : 0 < S) (hW : ∀ i, W i ⬝ᵥ W i ≤ S)
    (hf : ∀ i x a, c.q i x a - c.h (T i) x a = f x a ⬝ᵥ W i) : New c T b where
  u R x a := f x a ⬝ᵥ cov f b S R *ᵥ f x a
  pos R x a := Gaussian.form_nonneg (cov_pos f hb hS R) _
  wide i R s := by
    have hP := (cov_pos f hb hS R).inv
    have hu := (Matrix.isUnit_iff_isUnit_det _).mp (cov_pos f hb hS R).isUnit
    have ho : ∀ s : Step X A, off c T (c.own i) i s = f s.x s.a ⬝ᵥ W i := fun s => by rw [off, c.own_eq, hf]
    have h := Gaussian.form_sq_le hP (cov f b S R *ᵥ f s.x s.a) (W i)
    have e1 : (cov f b S R)⁻¹ *ᵥ (cov f b S R *ᵥ f s.x s.a) = f s.x s.a := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
    rw [Gaussian.symm_form hP, e1, cov_form f hb hS] at h
    have h2 : b / S * (W i ⬝ᵥ W i) ≤ b := by
      have := mul_le_mul_of_nonneg_left (hW i) (div_pos hb hS).le
      rwa [div_mul_cancel₀ _ hS.ne'] at this
    have h3 : sq c T (c.own i) i R = tot (fun s => (f s.x s.a ⬝ᵥ W i) ^ 2) R := by simp only [sq, ho]
    have h0 := Gaussian.form_nonneg (cov_pos f hb hS R) (f s.x s.a)
    rw [ho, h3, dotProduct_comm (f s.x s.a) (W i)]
    rw [dotProduct_comm (cov f b S R *ᵥ f s.x s.a) (f s.x s.a)] at h
    nlinarith

/-- What a life of `N` acts can learn at most: a logarithm for each feature. -/
lemma learned_le [Nonempty k] (f : X → A → k → ℝ) (W : ι → k → ℝ) (hb : 0 < b) (hS : 0 < S) (hW : ∀ i, W i ⬝ᵥ W i ≤ S)
    (hf : ∀ i x a, c.q i x a - c.h (T i) x a = f x a ⬝ᵥ W i) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hL0 : 0 ≤ L) (R : List (Step X A)) :
    (New.features f W hb hS hW hf).learned R ≤ Fintype.card k * Real.log (1 + R.length * L * S / (Fintype.card k * b)) := by
  have h : ∀ (R : List (Step X A)) n, (New.features f W hb hS hW hf).learned R + Gaussian.room 1 L n (cov f b S R) ≤ Gaussian.room 1 L (n + R.length) ((S / b) • (1 : Matrix k k ℝ)) := by
    intro R
    induction R with
    | nil => intro n; simp [New.learned, cov]
    | cons s R ih =>
      intro n
      have h1 := Gaussian.room_step one_pos (hL s.x s.a) (cov_pos f hb hS R) n
      have h2 := ih (n + 1)
      rw [List.length_cons, show n + (R.length + 1) = n + 1 + R.length by ring]
      simp only [New.learned, New.features, cov, div_one] at h1 h2 ⊢
      linarith
  have h1 := h R 0
  have h2 := Gaussian.room_nonneg one_pos hL0 (cov_pos f hb hS R) 0
  refine (by linarith : _ ≤ Gaussian.room 1 L (0 + R.length) ((S / b) • (1 : Matrix k k ℝ))).trans (le_of_eq ?_)
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hi : ((S / b) • (1 : Matrix k k ℝ))⁻¹ = (b / S) • 1 := by
    refine Matrix.inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, one_mul, div_mul_div_comm, mul_comm S b, div_self (by positivity), one_smul]
  have hr : (0 : ℝ) ≤ R.length := Nat.cast_nonneg _
  rw [Gaussian.room, hi, Matrix.det_smul, Matrix.det_one, mul_one, Real.log_pow, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, zero_add, ← mul_add,
    ← Real.log_mul (by positivity) (by positivity)]
  congr 2
  field_simp
end Features

/-! ### Any prior -/

section Prior
open Matrix
variable [Fintype ι] [Nonempty ι] [Fintype κ] {k Θ : Type*} [Fintype k] [DecidableEq k] [Nonempty k] [Fintype Θ]

/-- **One life, any prior.** One rule for all worlds of a finite family, told neither the world nor the prior nor the features `f`.
In the mean over any prior no agent does better than it by more than this, the Bayes-optimal one for that prior included. -/
theorem any_prior {w : Θ → World X A O} {c : Claims X A ι κ} {T : Θ → ι → κ} (hT : ∀ θ, Closed (w θ) c (T θ)) {i₀ : Θ → ι} (hi₀ : ∀ θ, T θ (i₀ θ) = c.own (i₀ θ))
    {b B D M S L : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hb : 0 < b) (hS : 0 < S) (hL0 : 0 ≤ L) (hl : ∀ θ i x a o, |luck c (T θ) i ((w θ).step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ θ x a o, c.rate (i₀ θ) - (w θ).pay x a o ≤ M) (hr : ∀ θ i s, off c (T θ) (c.own i) i s ^ 2 ≤ 31 * b)
    (f : Θ → X → A → k → ℝ) (W : Θ → ι → k → ℝ) (hW : ∀ θ i, W θ i ⬝ᵥ W θ i ≤ S) (hf : ∀ θ i x a, c.q i x a - c.h (T θ i) x a = f θ x a ⬝ᵥ W θ i)
    (hL : ∀ θ x a, f θ x a ⬝ᵥ f θ x a ≤ L) (ρ : Θ → ℝ) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (N : ℕ) (x₀ : X) (π : List (Step X A) → X → A) :
    ∑ θ, ρ θ * (w θ).mean π (tot Step.r) N [] x₀ - ∑ θ, ρ θ * (w θ).mean (c.rule b) (tot Step.r) N [] x₀
      ≤ D * (2 * (Fintype.card k * Real.log (1 + N * L * S / (Fintype.card k * b))) + 6)
        + √(62 * N * b * (Fintype.card k * Real.log (1 + N * L * S / (Fintype.card k * b))))
        + N * (M + B) * (2 * Fintype.card ι * Fintype.card κ * Real.exp (-b / (4 * B ^ 2))) := by
  rw [← sum_sub_distrib]
  refine (sum_le_sum fun θ _ => ?_).trans (by rw [← sum_mul, hρ1, one_mul])
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (one_life (hT θ) (hi₀ θ) hB hM0 hb (hl θ) hD (hM θ) (hr θ) (New.features (f θ) (W θ) hb hS (hW θ) (hf θ)) N
    (fun R hR => by rw [← hR]; exact learned_le (f θ) (W θ) hb hS (hW θ) (hf θ) (hL θ) hL0 R) x₀ π) (hρ θ)
end Prior

end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.one_life
#print axioms Bamdp.UntilWrong.any_prior
