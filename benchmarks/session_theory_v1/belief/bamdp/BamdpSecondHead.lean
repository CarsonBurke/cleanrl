import BamdpInNats

/-!
# Two heads

As `BamdpInNats`, with a second head in place of a set of readings: it foretells, before each act, what the first head will be held against. The **fault** of a claim is its squared Bellman error on the own record less that of the second head.

* `fault_le`: whatever the second head is, good or bad, it finds no more than `2 b + 2 p i` fault in a claim that is true (chance aside). So a bad second head never costs the truth.
* `le_fault`: a second head that learns the targets finds the fault of a claim that is not true, less `G`, what learning them cost.
* `one_life`, `against_bayes`: only the true claim has to solve its equation, up to `ζ`. Of the other claims nothing is asked but that the second head learns their targets (`Learns`), on records the world can make. `BamdpKalmanHead` has it for a Kalman filter.

The rule is `score`: `rate - η (fault + 8/3 surprise)`, a claim being kept until its fault has grown (`Keep`). The limits in `BamdpInNats` stay: the search for the best score is `ε`, `D` is paid at each change, loss is added.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace SecondHead
open UntilWrong (Step World tot tot_nil tot_cons tot_nonneg avg_le avg_const mean_le mean_add mean_mul mean_const)

variable {X A O ι : Type*} [Fintype O]

/-- What the learner can claim: a rate of pay for the whole life, and what each state and act is worth beside it. -/
structure Claims (X A ι : Type*) where
  q : ι → X → A → ℝ
  rate : ι → ℝ
  act : ι → X → A
  top : ∀ i x a, q i x a ≤ q i x (act i x)

/-- A second head: what it expects the next target of claim `i` to be, from the record before the act. Any function at all. -/
abbrev Head (X A ι : Type*) := ι → List (Step X A) → X → A → ℝ

/-! ### The rule -/

section Rule
variable (c : Claims X A ι) (g : Head X A ι) (p : ι → ℝ)

def Claims.v (i : ι) (x : X) : ℝ := c.q i x (c.act i x)
/-- What claim `i` should have said before the act, by what came of it. -/
def Claims.target (i : ι) (s : Step X A) : ℝ := s.r - c.rate i + c.v i s.y

/-- A sum along a life of something that may read the record before each act. -/
def along (f : List (Step X A) → Step X A → ℝ) : List (Step X A) → ℝ
  | [] => 0
  | s :: R => f R s + along f R

/-- **Fault**: squared Bellman error of the claim, less that of the second head, each prediction made before the act. -/
def fault (i : ι) : List (Step X A) → ℝ := along fun R s => (c.q i s.x s.a - c.target i s) ^ 2 - (g i R s.x s.a - c.target i s) ^ 2

/-- **The one objective.** -/
noncomputable def score (η : ℝ) (i : ι) (R : List (Step X A)) : ℝ := c.rate i - η * (fault c g i R + 8 / 3 * p i)

variable (pick : List (Step X A) → ι) (a : ℝ)

def Keep (i : ι) (R₀ R : List (Step X A)) : Prop := fault c g i R ≤ 6 * fault c g i R₀ + 11 * a + 14 * p i

open Classical in
/-- The claim lived by, the record it was taken at, and how often one was given up. -/
noncomputable def held : List (Step X A) → ι × List (Step X A) × ℕ
  | [] => (pick [], [], 0)
  | s :: R => if Keep c g p a (held R).1 (held R).2.1 (s :: R) then held R else (pick (s :: R), s :: R, (held R).2.2 + 1)

noncomputable def live (R : List (Step X A)) (x : X) : A := c.act (held c g p pick a R).1 x
end Rule

section Along
lemma along_nonneg {f : List (Step X A) → Step X A → ℝ} (h : ∀ R s, 0 ≤ f R s) : ∀ R, 0 ≤ along f R
  | [] => le_rfl
  | s :: R => add_nonneg (h R s) (along_nonneg h R)
end Along

/-! ### Behind the claims -/

section Defs
variable (w : World X A O) (c : Claims X A ι) (g : Head X A ι)

/-- The mean target of claim `i` in this world. The learner doesn't know it. -/
def mid (i : ι) (x : X) (a : A) : ℝ := ∑ o, w.p x a o * c.target i (w.step x a o)
/-- What claim `i` is off by, and the chance in its target. -/
def off (i : ι) (s : Step X A) : ℝ := c.q i s.x s.a - mid w c i s.x s.a
def luck (i : ι) (s : Step X A) : ℝ := mid w c i s.x s.a - c.target i s
/-- What the second head is off by. -/
def miss (i : ι) (R : List (Step X A)) (s : Step X A) : ℝ := g i R s.x s.a - mid w c i s.x s.a

def offSq (i : ι) : List (Step X A) → ℝ := along fun _ s => off w c i s ^ 2
def missSq (i : ι) : List (Step X A) → ℝ := along fun R s => miss w c g i R s ^ 2
def offLuck (i : ι) : List (Step X A) → ℝ := along fun _ s => 2 * off w c i s * luck w c i s
def missLuck (i : ι) : List (Step X A) → ℝ := along fun R s => 2 * miss w c g i R s * luck w c i s
def luckSq (i : ι) : List (Step X A) → ℝ := along fun _ s => luck w c i s ^ 2

/-- The second head's own squared error. -/
def headSq (i : ι) : List (Step X A) → ℝ := along fun R s => (g i R s.x s.a - c.target i s) ^ 2

/-- Records the world can have made. -/
def Made (R : List (Step X A)) : Prop := ∀ s ∈ R, ∃ o, s = w.step s.x s.a o

/-- No more than `G` and the claim's surprise worse than the mean target itself, on this record. -/
def Learnt (p : ι → ℝ) (G : ℝ) (R : List (Step X A)) : Prop := ∀ i, headSq c g i R ≤ luckSq w c i R + G + p i

/-- **The second head learns**, on any record of `N` acts at most that the world can have made. -/
def Learns (p : ι → ℝ) (G : ℝ) (N : ℕ) : Prop := ∀ R : List (Step X A), R.length ≤ N → Made w R → Learnt w c g p G R

def Good (p : ι → ℝ) (b : ℝ) (R : List (Step X A)) : Prop :=
  ∀ i, |offLuck w c i R| ≤ offSq w c i R / 2 + b + p i ∧ -(missSq w c g i R / 2 + b + p i) ≤ missLuck w c g i R

def Always (p : ι → ℝ) (b : ℝ) : List (Step X A) → Prop
  | [] => True
  | s :: R => Good w c g p b (s :: R) ∧ Always p b R

/-- Chance never misled and the second head has learned, all life long. -/
def Fine (p : ι → ℝ) (b G : ℝ) : List (Step X A) → Prop
  | [] => Learnt w c g p G []
  | s :: R => (Good w c g p b (s :: R) ∧ Learnt w c g p G (s :: R)) ∧ Fine p b G R
end Defs

section Fault
variable {w : World X A O} {c : Claims X A ι} {g : Head X A ι} {p : ι → ℝ} {b G : ℝ} {i : ι} {R : List (Step X A)}

lemma offSq_nonneg : 0 ≤ offSq w c i R := along_nonneg (fun _ _ => sq_nonneg _) R
lemma missSq_nonneg : 0 ≤ missSq w c g i R := along_nonneg (fun _ _ => sq_nonneg _) R

lemma Always.good (hb : 0 ≤ b) (hp : ∀ i, 0 ≤ p i) : ∀ {R}, Always w c g p b R → Good w c g p b R
  | [], _ => fun i => by simp only [offLuck, offSq, missSq, missLuck, along, abs_zero]; constructor <;> linarith [hp i]
  | _ :: _, h => h.1

lemma Fine.good (hb : 0 ≤ b) (hp : ∀ i, 0 ≤ p i) : ∀ {R}, Fine w c g p b G R → Good w c g p b R
  | [], _ => Always.good (R := []) hb hp trivial
  | _ :: _, h => h.1.1

lemma Fine.learnt : ∀ {R}, Fine w c g p b G R → Learnt w c g p G R
  | [], h => h
  | _ :: _, h => h.1.2

lemma fine {N : ℕ} (hL : Learns w c g p G N) : ∀ R : List (Step X A), R.length ≤ N → Made w R → Always w c g p b R → Fine w c g p b G R
  | [], hn, hm, _ => hL _ hn hm
  | s :: R, hn, hm, h => ⟨⟨h.1, hL _ hn hm⟩, fine hL R (by simp only [List.length_cons] at hn; omega) (fun t ht => hm t (List.mem_cons_of_mem _ ht)) h.2⟩

lemma made_of_lived {π : List (Step X A) → X → A} {x₀ : X} : ∀ R x, w.Lived π x₀ R x → Made w R
  | [], _, _ => fun _ h => by simp at h
  | s :: R, _, ⟨hR, o, hs, _⟩ => fun t ht => by
    rcases List.mem_cons.1 ht with rfl | ht
    · exact ⟨o, by rw [hs]; rfl⟩
    · exact made_of_lived R _ hR t ht

lemma fault_eq (i : ι) : ∀ R, fault c g i R = offSq w c i R + offLuck w c i R + luckSq w c i R - headSq c g i R
  | [] => by simp [fault, offSq, offLuck, luckSq, headSq, along]
  | s :: R => by
    have := fault_eq i R
    simp only [fault, offSq, offLuck, luckSq, headSq, along, off, luck] at this ⊢
    linear_combination this

lemma head_eq (i : ι) : ∀ R, headSq c g i R = missSq w c g i R + missLuck w c g i R + luckSq w c i R
  | [] => by simp [missSq, missLuck, luckSq, headSq, along]
  | s :: R => by
    have := head_eq i R
    simp only [missSq, missLuck, luckSq, headSq, along, miss, luck] at this ⊢
    linear_combination this

/-- A second head that learns finds the fault. -/
lemma le_fault (hL : Learnt w c g p G R) (hg : Good w c g p b R) : offSq w c i R / 2 - (b + G) - 2 * p i ≤ fault c g i R := by
  rw [fault_eq (w := w)]; linarith [(abs_le.1 (hg i).1).1, hL i]

/-- **No second head, however good or bad, finds much fault where there is none.** -/
lemma fault_le (hg : Good w c g p b R) : fault c g i R ≤ 3 / 2 * offSq w c i R + 2 * b + 2 * p i := by
  rw [fault_eq (w := w), head_eq (w := w)]
  linarith [(abs_le.1 (hg i).1).2, (hg i).2, missSq_nonneg (w := w) (c := c) (g := g) (i := i) (R := R)]
end Fault

/-! ### Chance -/

section Chance
variable {w : World X A O} {c : Claims X A ι} {g : Head X A ι} {p : ι → ℝ} {B b : ℝ}

lemma luck_mean (i : ι) (x : X) (a : A) : ∑ o, w.p x a o * luck w c i (w.step x a o) = 0 := by
  have e : ∀ o, w.p x a o * luck w c i (w.step x a o) = w.p x a o * mid w c i x a - w.p x a o * c.target i (w.step x a o) := fun o => by rw [luck, mul_sub]; rfl
  simp only [e, sum_sub_distrib, avg_const]; exact sub_self _

/-- A bet against chance, with a stake `e` fixed before the act. -/
lemma stake (hB : 0 < B) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (i : ι) (x : X) (a : A) (e Z : ℝ) :
    ∑ o, w.p x a o * Real.exp (-(2 * e * luck w c i (w.step x a o) + e ^ 2 / 2 + Z) / (4 * B ^ 2)) ≤ Real.exp (-Z / (4 * B ^ 2)) := by
  have h := UntilWrong.hoeffding (w.pos x a) (w.one x a) (luck_mean i x a) hB (hl i x a) (-e / (2 * B ^ 2))
  have hB' : B ≠ 0 := hB.ne'
  calc _ = Real.exp (-Z / (4 * B ^ 2)) * Real.exp (-(e ^ 2) / (8 * B ^ 2)) * ∑ o, w.p x a o * Real.exp (-e / (2 * B ^ 2) * luck w c i (w.step x a o)) := by
        rw [mul_sum]; refine sum_congr rfl fun o _ => ?_
        rw [mul_left_comm, ← Real.exp_add, ← Real.exp_add]; congr 2; field_simp; ring
    _ ≤ Real.exp (-Z / (4 * B ^ 2)) * Real.exp (-(e ^ 2) / (8 * B ^ 2)) * Real.exp ((-e / (2 * B ^ 2) * B) ^ 2 / 2) := mul_le_mul_of_nonneg_left h (by positivity)
    _ = _ := by
        rw [mul_assoc, ← Real.exp_add, show -(e ^ 2) / (8 * B ^ 2) + (-e / (2 * B ^ 2) * B) ^ 2 / 2 = 0 by field_simp; ring, Real.exp_zero, mul_one]

variable [Fintype ι]

noncomputable def bet (w : World X A O) (c : Claims X A ι) (g : Head X A ι) (p : ι → ℝ) (B b : ℝ) (R : List (Step X A)) (i : ι) : ℝ :=
  Real.exp (-(offLuck w c i R + offSq w c i R / 2 + b + p i) / (4 * B ^ 2)) + Real.exp (-(-offLuck w c i R + offSq w c i R / 2 + b + p i) / (4 * B ^ 2))
    + Real.exp (-(missLuck w c g i R + missSq w c g i R / 2 + b + p i) / (4 * B ^ 2))

lemma bet_nonneg (R) (i) : 0 ≤ bet w c g p B b R i := by unfold bet; positivity

lemma bets_nil (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1) : ∑ i, bet w c g p B b [] i ≤ 3 * Real.exp (-b / (4 * B ^ 2)) := by
  have e : ∀ i, bet w c g p B b [] i = 3 * Real.exp (-b / (4 * B ^ 2)) * Real.exp (-p i / (4 * B ^ 2)) := fun i => by
    rw [mul_assoc, ← Real.exp_add]
    have : -(0 + 0 / 2 + b + p i) / (4 * B ^ 2) = -b / (4 * B ^ 2) + -p i / (4 * B ^ 2) := by ring
    simp only [bet, offLuck, offSq, missLuck, missSq, along, neg_zero, this]; ring
  simp only [e, ← mul_sum]
  exact mul_le_of_le_one_right (by positivity) hpi

lemma one_le_bets (hB : 0 < B) {R} (h : ¬ Good w c g p b R) : 1 ≤ ∑ i, bet w c g p B b R i := by
  simp only [Good, not_forall] at h
  obtain ⟨i, h⟩ := h
  refine le_trans ?_ (single_le_sum (fun i _ => bet_nonneg R i) (mem_univ i))
  have hB' : 0 < 4 * B ^ 2 := by positivity
  have one : ∀ {z : ℝ}, z ≤ 0 → 1 ≤ Real.exp (-z / (4 * B ^ 2)) := fun hz => Real.one_le_exp (div_nonneg (by linarith) hB'.le)
  have h1 := Real.exp_pos (-(offLuck w c i R + offSq w c i R / 2 + b + p i) / (4 * B ^ 2))
  have h2 := Real.exp_pos (-(-offLuck w c i R + offSq w c i R / 2 + b + p i) / (4 * B ^ 2))
  have h3 := Real.exp_pos (-(missLuck w c g i R + missSq w c g i R / 2 + b + p i) / (4 * B ^ 2))
  unfold bet
  rw [not_and_or, not_le, not_le, lt_abs] at h
  rcases h with (h | h) | h
  · linarith [one (z := -offLuck w c i R + offSq w c i R / 2 + b + p i) (by linarith)]
  · linarith [one (z := offLuck w c i R + offSq w c i R / 2 + b + p i) (by linarith)]
  · linarith [one (z := missLuck w c g i R + missSq w c g i R / 2 + b + p i) (by linarith)]

lemma bets_step (hB : 0 < B) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (R) (x : X) (a : A) :
    ∑ o, w.p x a o * ∑ i, bet w c g p B b (w.step x a o :: R) i ≤ ∑ i, bet w c g p B b R i := by
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun i _ => ?_
  have h1 := stake hB hl i x a (c.q i x a - mid w c i x a) (offLuck w c i R + offSq w c i R / 2 + b + p i)
  have h2 := stake hB hl i x a (-(c.q i x a - mid w c i x a)) (-offLuck w c i R + offSq w c i R / 2 + b + p i)
  have h3 := stake hB hl i x a (g i R x a - mid w c i x a) (missLuck w c g i R + missSq w c g i R / 2 + b + p i)
  refine le_trans (le_of_eq ?_) (add_le_add (add_le_add h1 h2) h3)
  rw [← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun o _ => ?_
  have a1 : offLuck w c i (w.step x a o :: R) = 2 * (c.q i x a - mid w c i x a) * luck w c i (w.step x a o) + offLuck w c i R := rfl
  have a2 : offSq w c i (w.step x a o :: R) = (c.q i x a - mid w c i x a) ^ 2 + offSq w c i R := rfl
  have a3 : missLuck w c g i (w.step x a o :: R) = 2 * (g i R x a - mid w c i x a) * luck w c i (w.step x a o) + missLuck w c g i R := rfl
  have a4 : missSq w c g i (w.step x a o :: R) = (g i R x a - mid w c i x a) ^ 2 + missSq w c g i R := rfl
  rw [bet, a1, a2, a3, a4]
  generalize c.q i x a - mid w c i x a = e
  generalize g i R x a - mid w c i x a = e'
  generalize luck w c i (w.step x a o) = l
  have b1 : ∀ e m S : ℝ, -(2 * e * l + m + (e ^ 2 + S) / 2 + b + p i) = -(2 * e * l + e ^ 2 / 2 + (m + S / 2 + b + p i)) := fun e m S => by ring
  have b2 : ∀ e m S : ℝ, -(-(2 * e * l + m) + (e ^ 2 + S) / 2 + b + p i) = -(2 * -e * l + (-e) ^ 2 / 2 + (-m + S / 2 + b + p i)) := fun e m S => by ring
  rw [b1, b2, b1, mul_add, mul_add]

open Classical in
noncomputable def misled (w : World X A O) (c : Claims X A ι) (g : Head X A ι) (p : ι → ℝ) (b : ℝ) (R : List (Step X A)) : ℝ := if Always w c g p b R then 0 else 1

lemma misled_le (hB : 0 < B) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B) (π) : ∀ n R x, Always w c g p b R →
    w.mean π (misled w c g p b) n R x ≤ ∑ i, bet w c g p B b R i
  | 0, R, x, h => by simp only [World.mean, misled, ite_eq_left h]; exact sum_nonneg fun i _ => bet_nonneg R i
  | n + 1, R, x, h => by
    refine le_trans (avg_le fun o => ?_) (bets_step hB hl R x (π R x))
    by_cases hg : Good w c g p b (w.step x (π R x) o :: R)
    · exact misled_le hB hl π n _ _ ⟨hg, h⟩
    · refine le_trans ?_ (one_le_bets hB hg)
      have : ∀ n R x, w.mean π (misled w c g p b) n R x ≤ 1 := by
        intro n
        induction n with
        | zero => intro R x; simp only [World.mean, misled]; split_ifs <;> norm_num
        | succ n ih => intro R x; exact (avg_le fun o => ih _ _).trans (avg_const _).le
      exact this _ _ _
end Chance

/-! ### One life -/

/-- `u R x a`: how new an act is to the record. A claim that was off by little so far is off by much only where something is new. -/
structure New (w : World X A O) (c : Claims X A ι) (a : ℝ) where
  u : List (Step X A) → X → A → ℝ
  pos : ∀ R x a, 0 ≤ u R x a
  wide : ∀ i R (s : Step X A), off w c i s ^ 2 ≤ (a + offSq w c i R) * u R s.x s.a

noncomputable def New.learned {w : World X A O} {c : Claims X A ι} {a : ℝ} (W : New w c a) : List (Step X A) → ℝ := along fun R s => Real.log (1 + W.u R s.x s.a)

section Life
variable {w : World X A O} {c : Claims X A ι} {g : Head X A ι} {p : ι → ℝ} {b G D η ε ζ : ℝ} {pick : List (Step X A) → ι}

lemma learned_nonneg {a : ℝ} (W : New w c a) (R) : 0 ≤ W.learned R := along_nonneg (fun R s => Real.log_nonneg (by linarith [W.pos R s.x s.a])) R

lemma held_keep {a : ℝ} {s : Step X A} {R} (h : Keep c g p a (held c g p pick a R).1 (held c g p pick a R).2.1 (s :: R)) :
    held c g p pick a (s :: R) = held c g p pick a R := by rw [held, ite_eq_left h]
lemma held_drop {a : ℝ} {s : Step X A} {R} (h : ¬ Keep c g p a (held c g p pick a R).1 (held c g p pick a R).2.1 (s :: R)) :
    held c g p pick a (s :: R) = (pick (s :: R), s :: R, (held c g p pick a R).2.2 + 1) := by rw [held, ite_eq_right h]

/-- What the true claim is charged at most, its misfit `ζ` included. -/
noncomputable def debt (p : ι → ℝ) (b ζ : ℝ) (N : ℕ) (i₀ : ι) : ℝ := 2 * b + 3 / 2 * (N * ζ ^ 2) + 14 / 3 * p i₀

lemma offSq_true {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) : ∀ R, offSq w c i₀ R ≤ R.length * ζ ^ 2
  | [] => by simp [offSq, along]
  | s :: R => by
    have := offSq_true h0 R
    have h2 : off w c i₀ s ^ 2 ≤ ζ ^ 2 := sq_le_sq' (abs_le.1 (h0 s)).1 (abs_le.1 (h0 s)).2
    simp only [offSq, along, List.length_cons] at this ⊢; push_cast; linarith

lemma held_spec (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) (hη : 0 ≤ η) (hb : 0 ≤ b) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) {i₀ : ι}
    (h0 : ∀ s, |off w c i₀ s| ≤ ζ) {N : ℕ} : ∀ R, R.length ≤ N → Fine w c g p b G R → Keep c g p (b + G) (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 R ∧
    c.rate i₀ + η * (fault c g (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 + 8 / 3 * p (held c g p pick (b + G) R).1)
      ≤ c.rate (held c g p pick (b + G) R).1 + η * debt p b ζ N i₀ + ε := by
  have fresh : ∀ R, R.length ≤ N → Fine w c g p b G R → c.rate i₀ + η * (fault c g (pick R) R + 8 / 3 * p (pick R)) ≤ c.rate (pick R) + η * debt p b ζ N i₀ + ε := fun R hn h => by
    have h1 := hp R i₀
    have h2 := fault_le (i := i₀) (h.good hb hp0)
    have h3 := (offSq_true h0 R).trans (mul_le_mul_of_nonneg_right (Nat.cast_le.2 hn) (sq_nonneg ζ))
    have h4 : fault c g i₀ R + 8 / 3 * p i₀ ≤ debt p b ζ N i₀ := by unfold debt; linarith
    have := mul_le_mul_of_nonneg_left h4 hη
    unfold score at h1; linarith
  have keep : ∀ i R, Fine w c g p b G R → Keep c g p (b + G) i R R := fun i R h => by
    have := le_fault (i := i) h.learnt (h.good hb hp0)
    have := offSq_nonneg (w := w) (c := c) (i := i) (R := R)
    have := hp0 i
    unfold Keep; linarith
  intro R
  induction R with
  | nil => intro hn h; exact ⟨keep _ _ h, fresh _ hn h⟩
  | cons s R ih =>
    intro hn h
    by_cases hf : Keep c g p (b + G) (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 (s :: R)
    · rw [held_keep hf]; exact ⟨hf, (ih (by simp only [List.length_cons] at hn; omega) h.2).2⟩
    · rw [held_drop hf]; exact ⟨keep _ _ h, fresh _ hn h⟩

/-- Each claim given up has taught at least half a nat. -/
lemma given_up_le (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) (hb : 0 < b) (W : New w c (b + G)) : ∀ R, Fine w c g p b G R →
    Fine w c g p b G (held c g p pick (b + G) R).2.1 ∧
    offSq w c (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 ≤ offSq w c (held c g p pick (b + G) R).1 R ∧
    ((held c g p pick (b + G) R).2.2 : ℝ) / 2 + Real.log ((b + G + offSq w c (held c g p pick (b + G) R).1 R) / (b + G + offSq w c (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1)) ≤ W.learned R
  | [], h => ⟨h, le_rfl, by have : b + G ≠ 0 := by positivity
                            simp [held, offSq, along, New.learned, div_self this]⟩
  | s :: R, h => by
    obtain ⟨ha, hm, ih⟩ := given_up_le hG hp0 hb W R h.2
    have ha0 : 0 < b + G := by positivity
    by_cases hf : Keep c g p (b + G) (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 (s :: R)
    all_goals
      set i := (held c g p pick (b + G) R).1 with hi
      set R₀ := (held c g p pick (b + G) R).2.1 with hR₀
      have p0 := offSq_nonneg (w := w) (c := c) (i := i) (R := R₀)
      have p1 := offSq_nonneg (w := w) (c := c) (i := i) (R := R)
      have p2 := offSq_nonneg (w := w) (c := c) (i := i) (R := s :: R)
      have hu := W.pos R s.x s.a
      have hadd : offSq w c i (s :: R) = off w c i s ^ 2 + offSq w c i R := rfl
      have grow : Real.log ((b + G + offSq w c i (s :: R)) / (b + G + offSq w c i R₀)) ≤
          Real.log (1 + W.u R s.x s.a) + Real.log ((b + G + offSq w c i R) / (b + G + offSq w c i R₀)) := by
        rw [← Real.log_mul (by positivity) (by positivity)]
        refine Real.log_le_log (by positivity) ?_
        rw [mul_div_assoc', div_le_div_iff_of_pos_right (by positivity)]
        have := W.wide i R s
        rw [hadd]; nlinarith
      have hlearn : W.learned (s :: R) = Real.log (1 + W.u R s.x s.a) + W.learned R := rfl
      rw [hlearn]
    · rw [held_keep hf, ← hi, ← hR₀]
      exact ⟨ha, hm.trans (by rw [hadd]; exact le_add_of_nonneg_left (sq_nonneg _)), by linarith⟩
    · rw [held_drop hf]
      refine ⟨h, le_rfl, ?_⟩
      have h1 := fault_le (i := i) h.1.1
      have h2 := le_fault (i := i) ha.learnt (ha.good hb.le hp0)
      have h3 := hp0 i
      rw [Keep, not_le] at hf
      have hlog : (1 : ℝ) / 2 ≤ Real.log ((b + G + offSq w c i (s :: R)) / (b + G + offSq w c i R₀)) := by
        rw [Real.le_log_iff_exp_le (by positivity), le_div_iff₀ (by positivity)]
        have : Real.exp (1 / 2) ≤ 9 / 5 := by
          have h1 := UntilWrong.exp_one_lt
          have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_natCast_mul]; norm_num
          nlinarith [Real.exp_pos (1 / 2)]
        nlinarith
      have p3 := offSq_nonneg (w := w) (c := c) (i := pick (s :: R)) (R := s :: R)
      rw [div_self (by positivity), Real.log_one]
      push_cast; linarith

lemma given_up_le' (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) (hb : 0 < b) (W : New w c (b + G)) {R} (h : Fine w c g p b G R) :
    ((held c g p pick (b + G) R).2.2 : ℝ) ≤ 2 * W.learned R := by
  obtain ⟨-, h2, h1⟩ := given_up_le (pick := pick) hG hp0 hb W R h
  have h0 := offSq_nonneg (w := w) (c := c) (i := (held c g p pick (b + G) R).1) (R := (held c g p pick (b + G) R).2.1)
  have := Real.log_nonneg ((one_le_div (by positivity)).2 (by linarith : b + G + offSq w c (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 ≤ b + G + offSq w c (held c g p pick (b + G) R).1 R))
  linarith

/-- One act: what the claim promises too little and what it is off by. Its fault pays for both. -/
lemma act_le (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) (hη : 0 < η) (hb : 0 < b) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) {i₀ : ι}
    (h0 : ∀ s, |off w c i₀ s| ≤ ζ) (W : New w c (b + G)) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G) {N : ℕ} {R} (hN : R.length ≤ N) (h : Fine w c g p b G R) (s : Step X A) :
    c.rate i₀ - c.rate (held c g p pick (b + G) R).1 + off w c (held c g p pick (b + G) R).1 s
      ≤ η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε + 9 / 2 / η * Real.log (1 + W.u R s.x s.a) := by
  obtain ⟨h1, h2⟩ := held_spec hG hp0 hη.le hb.le hp h0 R hN h
  set i := (held c g p pick (b + G) R).1
  have h3 := le_fault (i := i) h.learnt (h.good hb.le hp0)
  have h4 := W.wide i R s
  have h5 := hr i s
  have h6 := hp0 i
  have hu := W.pos R s.x s.a
  have p0 := offSq_nonneg (w := w) (c := c) (i := i) (R := R)
  have ha0 : 0 < b + G := by positivity
  have hlog := Real.le_log_one_add_of_nonneg hu
  unfold Keep at h1
  set u := W.u R s.x s.a
  set e := off w c i s
  set Q := offSq w c i R
  set f := fault c g i (held c g p pick (b + G) R).2.1
  set l := Real.log (1 + u)
  set a := b + G
  have hm : e ^ 2 ≤ (a + Q) * (3 / 2 * l) := by
    have : e ^ 2 ≤ (a + Q) * (3 / 2 * (2 * u / (u + 2))) := by
      rw [show (a + Q) * (3 / 2 * (2 * u / (u + 2))) = 3 * (a + Q) * u / (u + 2) by field_simp, le_div_iff₀ (by linarith)]
      rcases le_total u 1 with h | h
      · nlinarith [mul_nonneg (add_nonneg ha0.le p0) hu]
      · have : e ^ 2 ≤ a + Q := by linarith
        nlinarith [mul_nonneg (add_nonneg ha0.le p0) (sub_nonneg.2 h)]
    exact this.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  have hl0 : 0 ≤ l := Real.log_nonneg (by linarith)
  have hQ : a + Q ≤ 12 * f + 25 * a + 32 * p i := by linarith
  have ham : e ≤ η / 12 * (a + Q) + 9 / 2 / η * l := by
    have hx : 0 ≤ η / 12 * (a + Q) := by positivity
    have hy : 0 ≤ 9 / 2 / η * l := by positivity
    have : e ^ 2 ≤ 4 * ((η / 12 * (a + Q)) * (9 / 2 / η * l)) := by
      rw [show 4 * ((η / 12 * (a + Q)) * (9 / 2 / η * l)) = (a + Q) * (3 / 2 * l) by field_simp; ring]; exact hm
    exact (le_abs_self e).trans (abs_le_of_sq_le_sq (by nlinarith [sq_nonneg (η / 12 * (a + Q) - 9 / 2 / η * l)]) (by positivity))
  have := mul_le_mul_of_nonneg_left hQ (by positivity : 0 ≤ η / 12)
  linarith

/-- The chance in what the claims lived by were held against, added up. -/
noncomputable def lucks (w : World X A O) (c : Claims X A ι) (g : Head X A ι) (p : ι → ℝ) (pick : List (Step X A) → ι) (a : ℝ) : List (Step X A) → ℝ :=
  along fun R s => luck w c (held c g p pick a R).1 s

lemma short_le (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) (hη : 0 < η) (hb : 0 < b) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) {i₀ : ι}
    (h0 : ∀ s, |off w c i₀ s| ≤ ζ) (W : New w c (b + G)) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G) (hD : ∀ i x y, c.v i x - c.v i y ≤ D) {x₀ : X} {N : ℕ} :
    ∀ R x, R.length ≤ N → Fine w c g p b G R → w.Lived (live c g p pick (b + G)) x₀ R x →
    ∃ y, tot (fun s => c.rate i₀ - s.r) R ≤ R.length * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε) + 9 / 2 / η * W.learned R + lucks w c g p pick (b + G) R
      + c.v (held c g p pick (b + G) R).1 x - c.v (held c g p pick (b + G) R).1 y + D * (held c g p pick (b + G) R).2.2
  | [], x, _, _, _ => ⟨x, by simp [lucks, held, New.learned, along]⟩
  | s :: R, x, hN, h, hR => by
    obtain ⟨hR, o, hs, rfl⟩ := hR
    have hN' : R.length ≤ N := by simp only [List.length_cons] at hN; omega
    obtain ⟨y, hy⟩ := short_le hG hp0 hη hb hp h0 W hr hD R s.x hN' h.2 hR
    have hg := act_le hG hp0 hη hb hp h0 W hr hN' h.2 s
    have ha : s.a = c.act (held c g p pick (b + G) R).1 s.x := by rw [hs]; rfl
    have hq : c.q (held c g p pick (b + G) R).1 s.x s.a = c.v (held c g p pick (b + G) R).1 s.x := by rw [ha]; rfl
    have hstep : tot (fun s => c.rate i₀ - s.r) (s :: R) ≤ (s :: R).length * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε) + 9 / 2 / η * W.learned (s :: R) + lucks w c g p pick (b + G) (s :: R)
        + c.v (held c g p pick (b + G) R).1 s.y - c.v (held c g p pick (b + G) R).1 y + D * (held c g p pick (b + G) R).2.2 := by
      simp only [tot_cons, New.learned, lucks, along, off, luck, Claims.target, hq, List.length_cons] at hy hg ⊢
      push_cast; linarith
    by_cases hf : Keep c g p (b + G) (held c g p pick (b + G) R).1 (held c g p pick (b + G) R).2.1 (s :: R)
    · exact ⟨y, by rw [held_keep hf]; exact hstep⟩
    · refine ⟨s.y, ?_⟩
      have := hD (held c g p pick (b + G) R).1 s.y y
      rw [held_drop hf]; push_cast; linarith

lemma lucks_mean {a : ℝ} : ∀ n R x, w.mean (live c g p pick a) (lucks w c g p pick a) n R x = lucks w c g p pick a R
  | 0, _, _ => rfl
  | n + 1, R, x => by
    simp only [World.mean, lucks_mean n]
    simp only [lucks, along, mul_add, sum_add_distrib, avg_const]
    rw [luck_mean, zero_add]

lemma no_more {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) (π : List (Step X A) → X → A) {m : ℝ} (hm : ∀ y, m ≤ c.v i₀ y) :
    ∀ n R x, w.mean π (tot Step.r) n R x ≤ tot Step.r R + n * (c.rate i₀ + ζ) + c.v i₀ x - m
  | 0, R, x => by simp only [World.mean, Nat.cast_zero, zero_mul, add_zero]; linarith [hm x]
  | n + 1, R, x => by
    refine (avg_le fun o => no_more h0 π hm n _ _).trans ?_
    have h1 : -ζ ≤ c.q i₀ x (π R x) - mid w c i₀ x (π R x) := (abs_le.1 (h0 ⟨x, π R x, 0, x⟩)).1
    have h2 := c.top i₀ x (π R x)
    have e : ∀ o, w.p x (π R x) o * (tot Step.r (w.step x (π R x) o :: R) + n * (c.rate i₀ + ζ) + c.v i₀ (w.next x (π R x) o) - m)
        = w.p x (π R x) o * c.target i₀ (w.step x (π R x) o) + w.p x (π R x) o * (tot Step.r R + n * (c.rate i₀ + ζ) + c.rate i₀ - m) := fun o => by
      simp only [tot_cons, Claims.target, World.step]; ring
    have h3 : ∑ o, w.p x (π R x) o * c.target i₀ (w.step x (π R x) o) = mid w c i₀ x (π R x) := rfl
    simp only [e, sum_add_distrib, avg_const, h3]
    unfold Claims.v; push_cast; linarith

variable [Fintype ι]

/-- **One life with two heads.** The first head claims, the second foretells what the first will be held against. Only the true claim has to solve its equation, up to `ζ`.
Nothing is asked of the others but that the second head learns their targets, `G` in all. -/
theorem one_life {N : ℕ} (hL : Learns w c g p G N) (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G)
    (W : New w c (b + G)) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (live c g p pick (b + G)) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2))) := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more h0 π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have hdebt : 0 ≤ debt p b ζ N i₀ := by have := hp0 i₀; unfold debt; positivity
  have low : ∀ R x, R.length = N → w.Lived (live c g p pick (b + G)) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 1) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε) + 9 / 2 / η * J) + (-1 * lucks w c g p pick (b + G) R + -(N * (M + B)) * misled w c g p b R) ≤ tot Step.r R := by
    intro R x hN hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hN)
    by_cases h : Always w c g p b R
    · have hF := fine hL R hN.le (made_of_lived R x hR) h
      obtain ⟨y, hy⟩ := short_le hG hp0 hη hb hp h0 W hr hD R x hN.le hF hR
      have h1 := hD (held c g p pick (b + G) R).1 x y
      have h2 := mul_le_mul_of_nonneg_left ((given_up_le' (pick := pick) hG hp0 hb W hF).trans (by linarith [hJ R hN] : _ ≤ 2 * J)) hD0
      have h3 := mul_le_mul_of_nonneg_left (hJ R hN) (by positivity : 0 ≤ 9 / 2 / η)
      rw [hsum, hN] at hy
      simp only [misled, ite_eq_left h]
      linarith
    · have hpt : ∀ R x, w.Lived (live c g p pick (b + G)) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks w c g p pick (b + G) R ≤ R.length * (M + B) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks, along]
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl (held c g p pick (b + G) R).1 s.x (live c g p pick (b + G) R s.x) o : |luck w c (held c g p pick (b + G) R).1 s| ≤ B)).1
          simp only [tot_cons, lucks, along, List.length_cons] at h1 ⊢; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hN] at h1
      have h2 : 0 ≤ D * (2 * J + 1) := by positivity
      have h3 : 0 ≤ 9 / 2 / η * J := by positivity
      have h4 : 0 ≤ N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε) := by positivity
      simp only [misled, ite_eq_right h]
      linarith
  have h := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_mul, mean_mul, lucks_mean] at h
  have hbad := (misled_le (g := g) (p := p) (b := b) hB hl (live c g p pick (b + G)) N [] x₀ trivial).trans (bets_nil hpi)
  have hl0 : lucks w c g p pick (b + G) [] = 0 := rfl
  rw [hl0] at h
  simp only [tot_nil] at up
  have := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + B))
  have e : 9 / 2 * J / η = 9 / 2 / η * J := by ring
  rw [e]; linarith

/-- **Against the Bayes-optimal agent**, worlds `θ` with chance `ρ θ`. The truth enters through its mean surprise alone. -/
theorem against_bayes {Θ : Type*} [Fintype Θ] {w : Θ → World X A O} {N : ℕ} (hL : ∀ θ, Learns (w θ) c g p G N) (hG : 0 ≤ G) (hp0 : ∀ i, 0 ≤ p i) {i₀ : Θ → ι} (h0 : ∀ θ s, |off (w θ) c (i₀ θ) s| ≤ ζ)
    {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε) (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1)
    (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) (hl : ∀ θ i x a o, |luck (w θ) c i ((w θ).step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ θ x a o, c.rate (i₀ θ) - (w θ).pay x a o ≤ M) (hr : ∀ θ i s, off (w θ) c i s ^ 2 ≤ b + G)
    (W : ∀ θ, New (w θ) c (b + G)) (hJ : ∀ θ, ∀ R : List (Step X A), R.length = N → (W θ).learned R ≤ J)
    (ρ : Θ → ℝ) (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (x₀ : X) (π : List (Step X A) → X → A) :
    ∑ θ, ρ θ * (w θ).mean π (tot Step.r) N [] x₀ - ∑ θ, ρ θ * (w θ).mean (live c g p pick (b + G)) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + 2 * b + 3 / 2 * (N * ζ ^ 2) + 14 / 3 * ∑ θ, ρ θ * p (i₀ θ)) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2))) := by
  have h := sum_le_sum fun θ (_ : θ ∈ univ) => mul_le_mul_of_nonneg_left
    (one_life (pick := pick) (hL θ) hG hp0 (h0 θ) hB hM0 hη hb hε hpi hp (hl θ) hD (hM θ) (hr θ) (W θ) (hJ θ) x₀ π) (hρ θ)
  rw [← sum_sub_distrib]
  simp only [← mul_sub]
  refine h.trans (le_of_eq ?_)
  have e : ∀ θ, ρ θ * (D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + debt p b ζ N (i₀ θ)) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2))))
      = ρ θ * (D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + 2 * b + 3 / 2 * (N * ζ ^ 2)) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2)))) + N * η * (14 / 3) * (ρ θ * p (i₀ θ)) :=
    fun θ => by unfold debt; ring
  simp only [e, sum_add_distrib]
  rw [← sum_mul, hρ1, ← mul_sum]; ring
end Life

end SecondHead
end Bamdp

#print axioms Bamdp.SecondHead.one_life
#print axioms Bamdp.SecondHead.against_bayes
