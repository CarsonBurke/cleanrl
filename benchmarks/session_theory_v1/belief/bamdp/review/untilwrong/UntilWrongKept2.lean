import BamdpKeptLead

/-!
# A reading of `BamdpKeptLead`

* `comes_down`: the part once of `own_place` is the truth in order (to a factor 2 for `P` and `r` large), and not of the proof. `P` corridors of `2 r` places pay nothing, one pays a half an act; moves and pay are all KNOWN and sure. The agent of `own_place` loses `P r²`, over the `P r + 2 r` first episodes and any more. The sum in the theorem is `(P + 1) r (2 r + 1) + 2 r + 1` there (`the_sum`). A write reaches one place back a visit, so a corridor is walked `r` times before its first lead is low enough.
* `unread`: a doubt in the hope alone doesn't mend a start at 0. However high the hope at the place not come to, it is read there only by one who is there.
* `sure_lands`: where moves are sure, `Lands` says that every act from anywhere leads to one place, so no act matters. `sent` : any body at all, sent home by a chance `p` an act, has it: a discount in other words.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace KeptLead
namespace Checks
open LossyMemory hiding worth told Spot fork
open Ladder Account HeldPlan SlowActs OneVector
open Episodes hiding life act kept

/-! ### The leads come down one place a visit -/

section Down
variable {P M : ℕ} {c : ℝ}

/-- The start, or a corridor and how many acts are left after this one. -/
abbrev Hall (P M : ℕ) := Option (Option (Fin P) × Fin (M + 1))

/-- At the start an act takes a corridor; in it every act goes on. -/
def halls (P M : ℕ) : Map (Hall P M) (Option (Fin P)) Unit where
  c _ _ _ := 1
  go g a _ := match g with
    | none => some (a, Fin.last M)
    | some (i, l) => if l.val = 0 then none else some (i, ⟨l.val - 1, by omega⟩)
  nn _ _ _ := zero_le_one
  one _ _ := by simp

def gone : Hall P M → ℕ
  | none => M + 1
  | some (_, l) => l.val

lemma halls_clock : Clock (halls P M) (M + 2) gone where
  lt g := by rcases g with _ | ⟨i, l⟩ <;> simp only [gone] <;> omega
  tick g a x _ hg := by
    rcases g with _ | ⟨i, l⟩
    · simp [halls, gone]
    · simp only [gone] at hg; simp only [halls]; rw [ite_eq_right (by omega)]; simp only [gone]; omega
  fresh g a x _ hg := by
    rcases g with _ | ⟨i, l⟩
    · simp [gone] at hg
    · simp only [gone] at hg; simp only [halls]; rw [ite_eq_left hg]; simp only [gone]
  law g g' a a' hg hg' f := by
    rcases g with _ | ⟨i, l⟩
    · simp [gone] at hg
    rcases g' with _ | ⟨i', l'⟩
    · simp [gone] at hg'
    simp only [gone] at hg hg'
    simp only [halls, hg, hg', ite_true]

/-- What a corridor pays an act. -/
def fee (c : ℝ) (i : Option (Fin P)) : ℝ := if i = none then c else 0

noncomputable def dues (P M : ℕ) (c : ℝ) : World (halls P M) Unit where
  p := (halls P M).c
  pay g _ _ := match g with
    | none => 0
    | some (i, _) => fee c i
  come := (halls P M).go
  nn := (halls P M).nn
  one := (halls P M).one
  moves _ _ _ := rfl

lemma dues_r (g : Hall P M) (a) : (dues P M c).r g a = match g with | none => 0 | some (i, _) => fee c i := by simp [World.r, dues, halls]

/-- All pay is known. -/
noncomputable def sees (P M : ℕ) (c : ℝ) : Mind (Hall P M) (Option (Fin P)) Unit := ⟨fun _ _ _ _ => (), fun _ => (dues P M c).r, fun _ _ => False⟩

/-- The agent of `own_place`, its life. -/
noncomputable abbrev walk (P M : ℕ) (c : ℝ) := goes (dues P M c) gone (sees P M c) fun g => {g}
noncomputable abbrev greedy (P M : ℕ) (c : ℝ) := does' (halls P M) gone (sees P M c)

/-- The lead of a place of corridor `i` after `n` walks through it. -/
def lead (c : ℝ) (i : Option (Fin P)) (n l : ℕ) : ℝ := fee c i * (l + 1) + (1 - fee c i) * ((l + 1 - n : ℕ) : ℝ)

lemma lead_step (h0 : ∀ i : Option (Fin P), fee c i ≤ 1) (i : Option (Fin P)) (n l : ℕ) : min (lead c i n (l + 1)) (fee c i + lead c i n l) = lead c i (n + 1) (l + 1) := by
  have e : l + 1 + 1 - (n + 1) = l + 1 - n := by omega
  have h1 : ((l + 1 - n : ℕ) : ℝ) ≤ ((l + 1 + 1 - n : ℕ) : ℝ) := by exact_mod_cast (by omega)
  have h2 := mul_le_mul_of_nonneg_left h1 (sub_nonneg.2 (h0 i))
  unfold lead; rw [e, min_eq_right] <;> push_cast <;> linarith
lemma lead_first (h0 : ∀ i : Option (Fin P), fee c i ≤ 1) (i : Option (Fin P)) (n : ℕ) : min (lead c i n 0) (fee c i) = lead c i (n + 1) 0 := by
  have h2 := mul_nonneg (sub_nonneg.2 (h0 i)) (Nat.cast_nonneg (α := ℝ) (0 + 1 - n))
  unfold lead; rw [min_eq_right] <;> simp only [Nat.cast_zero, zero_add, mul_one, show 1 - (n + 1) = 0 by omega, mul_zero, add_zero]
  simpa using h2

/-- One walk. -/
lemma through (h0 : ∀ i : Option (Fin P), fee c i ≤ 1) (i : Option (Fin P)) (k : Option (Fin P) → ℕ) (n : ℕ) : ∀ (l : ℕ) (hl : l < M + 1) (F : Hall P M → ℝ),
    (∀ j (l' : Fin (M + 1)), F (some (j, l')) = lead c j (if j = i ∧ l < l'.val then k j + 1 else k j) l'.val) →
    ∃ F', (∀ j (l' : Fin (M + 1)), F' (some (j, l')) = lead c j (Function.update k i (k i + 1) j) l'.val) ∧
      earn (walk P M c) (greedy P M c) (n + (l + 1)) (some (i, ⟨l, hl⟩), (), F) = (l + 1) * fee c i + earn (walk P M c) (greedy P M c) n (none, (), F') := fun l => by
  induction l with
  | zero =>
    intro hl F hF
    set F' := lower (halls P M) gone (sees P M c) (fun g => {g}) (some (i, ⟨0, hl⟩), (), F) with hF'
    refine ⟨F', fun j l' => ?_, ?_⟩
    · by_cases e : (some (j, l') : Hall P M) = some (i, ⟨0, hl⟩)
      · obtain ⟨rfl, rfl⟩ : j = i ∧ l' = ⟨0, hl⟩ := by simpa using e
        rw [hF', lower, ite_eq_left (by simp)]
        change min (F _) _ = _
        rw [hF, ← Episodes.best_top]
        simp only [spoken, sees, dues_r, gone, ite_true, add_zero, lt_irrefl, and_false, ite_false, Function.update_self]
        exact lead_first h0 _ _
      · rw [hF', lower, ite_eq_right (by simpa using e)]
        change F _ = _
        rw [hF]
        by_cases ej : j = i
        · subst ej
          have : 0 < l'.val := Nat.pos_of_ne_zero fun h => e (by rw [show l' = ⟨0, hl⟩ from Fin.ext h])
          simp [this]
        · simp [ej]
    · rw [show n + (0 + 1) = n + 1 by ring, earn]
      simp only [univ_unique, sum_singleton]
      have e : (walk P M c).next (some (i, ⟨0, hl⟩), (), F) (greedy P M c n (some (i, ⟨0, hl⟩), (), F)) default = (none, (), F') := rfl
      rw [e]
      change (1 : ℝ) * (fee c i + _) = _
      push_cast; ring
  | succ l ih =>
    intro hl F hF
    set F' := lower (halls P M) gone (sees P M c) (fun g => {g}) (some (i, ⟨l + 1, hl⟩), (), F) with hF'
    obtain ⟨F'', h1, h2⟩ := ih (by omega) F' fun j l' => by
      by_cases e : (some (j, l') : Hall P M) = some (i, ⟨l + 1, hl⟩)
      · obtain ⟨rfl, rfl⟩ : j = i ∧ l' = ⟨l + 1, hl⟩ := by simpa using e
        rw [hF', lower, ite_eq_left (by simp)]
        change min (F _) _ = _
        rw [hF, ← Episodes.best_top]
        have e2 : ∀ a, ahead (halls P M) F (some (j, ⟨l + 1, hl⟩)) a = lead c j (k j) l := fun a => by
          have : ahead (halls P M) F (some (j, ⟨l + 1, hl⟩)) a = F (some (j, ⟨l, by omega⟩)) := by simp [ahead, halls]
          rw [this, hF]; simp
        simp only [spoken, sees, dues_r, gone, e2, Nat.succ_ne_zero, ite_false, lt_irrefl, and_false, true_and, Nat.lt_succ_self, ite_true]
        exact lead_step h0 _ _ _
      · rw [hF', lower, ite_eq_right (by simpa using e)]
        change F _ = _
        rw [hF]
        by_cases ej : j = i
        · subst ej
          have : l'.val ≠ l + 1 := fun h => e (by rw [show l' = ⟨l + 1, hl⟩ from Fin.ext h])
          have : (l + 1 < l'.val) ↔ (l < l'.val) := by omega
          simp only [true_and, this]
        · simp [ej]
    refine ⟨F'', h1, ?_⟩
    rw [show n + (l + 1 + 1) = n + (l + 1) + 1 by ring, earn]
    simp only [univ_unique, sum_singleton]
    have e : (walk P M c).next (some (i, ⟨l + 1, hl⟩), (), F) (greedy P M c (n + (l + 1)) (some (i, ⟨l + 1, hl⟩), (), F)) default = (some (i, ⟨l, by omega⟩), (), F') := rfl
    rw [e, h2]
    change (1 : ℝ) * (fee c i + _) = _
    push_cast; ring

/-- What `n` episodes lose, whatever was walked before: a whole one for each walk that a corridor that pays nothing is still short of `q`, once the good one is known. -/
lemma episodes_lose (hc : 0 ≤ c) (hc1 : c ≤ 1) {q : ℕ} (hq : c * (M + 1) + q < M + 2) (hq' : q ≤ M + 1) : ∀ (n : ℕ) (k : Option (Fin P) → ℕ) (F : Hall P M → ℝ), (∀ j (l' : Fin (M + 1)), F (some (j, l')) = lead c j (k j) l'.val) →
    c * (M + 1) * min ((n : ℝ) - ((M + 1 - k none : ℕ) : ℝ)) (∑ i : Fin P, ((q - k (some i) : ℕ) : ℝ)) ≤ n * (c * (M + 1)) - earn (walk P M c) (greedy P M c) (n * (M + 2)) (none, (), F) := fun n => by
  have h0 : ∀ i : Option (Fin P), fee c i ≤ 1 := fun i => by unfold fee; split_ifs <;> linarith
  have c0 : 0 ≤ c * (M + 1) := by positivity
  induction n with
  | zero =>
    intro k F _
    have h1 : min (((0 : ℕ) : ℝ) - ((M + 1 - k none : ℕ) : ℝ)) (∑ i : Fin P, ((q - k (some i) : ℕ) : ℝ)) ≤ 0 := (min_le_left _ _).trans (by rw [Nat.cast_zero, zero_sub]; exact neg_nonpos.2 (Nat.cast_nonneg _))
    have := mul_nonpos_of_nonneg_of_nonpos c0 h1
    simpa [earn] using this
  | succ n ih =>
    intro k F hF
    set a := greedy P M c (n * (M + 2) + (M + 1)) (none, (), F) with ha
    set F₁ := lower (halls P M) gone (sees P M c) (fun g => {g}) (none, (), F) with hF₁
    obtain ⟨F', h1, h2⟩ := through (M := M) h0 a k (n * (M + 2)) M (by omega) F₁ fun j l' => by
      rw [hF₁, lower, ite_eq_right (by simp)]
      change F _ = _
      rw [hF, ite_eq_right (by omega)]
    have e : earn (walk P M c) (greedy P M c) ((n + 1) * (M + 2)) (none, (), F) = (M + 1) * fee c a + earn (walk P M c) (greedy P M c) (n * (M + 2)) (none, (), F') := by
      rw [show (n + 1) * (M + 2) = n * (M + 2) + (M + 1) + 1 by ring, earn]
      simp only [univ_unique, sum_singleton]
      have e : (walk P M c).next (none, (), F) (greedy P M c (n * (M + 2) + (M + 1)) (none, (), F)) default = (some (a, ⟨M, by omega⟩), (), F₁) := rfl
      rw [e, h2]
      change (1 : ℝ) * (0 + _) = _
      ring
    have h3 := ih _ F' h1
    rw [e]
    have most : ∀ i, lead c i (k i) M ≤ lead c a (k a) M := fun i => by
      have h4 := le_top (spoken (halls P M) gone (sees P M c) (none, (), F)) none i
      rw [← Episodes.best_top] at h4
      have e2 : ∀ i, spoken (halls P M) gone (sees P M c) (none, (), F) none i = lead c i (k i) M := fun i => by
        have : ahead (halls P M) F none i = F (some (i, Fin.last M)) := by simp [ahead, halls]
        simp only [spoken, sees, dues_r, gone, Nat.succ_ne_zero, ite_false, zero_add, this, hF, Fin.val_last]
      rw [e2, e2] at h4; exact h4
    rcases hai : a with _ | i
    · -- the good one
      rw [hai] at h3 most
      simp only [Function.update_self, ne_eq, reduceCtorEq, not_false_eq_true, Function.update_of_ne] at h3
      have ef : fee c (none : Option (Fin P)) = c := by simp [fee]
      rw [ef]
      by_cases hk : k none < M + 1
      · have e3 : ((M + 1 - (k none + 1) : ℕ) : ℝ) = ((M + 1 - k none : ℕ) : ℝ) - 1 := by
          rw [show M + 1 - k none = M + 1 - (k none + 1) + 1 by omega]; push_cast; ring
        rw [e3, show (n : ℝ) - (((M + 1 - k none : ℕ) : ℝ) - 1) = ((n + 1 : ℕ) : ℝ) - ((M + 1 - k none : ℕ) : ℝ) by push_cast; ring] at h3
        push_cast at h3 ⊢; linarith
      · -- it is known, so the others are walked enough
        have z : ∑ i : Fin P, ((q - k (some i) : ℕ) : ℝ) = 0 := sum_eq_zero fun i _ => by
          have h4 := most (some i)
          have e4 : M + 1 - k none = 0 := by omega
          simp only [lead, fee, reduceCtorEq, ite_false, ite_true, e4, Nat.cast_zero, mul_zero, add_zero, zero_mul, zero_add, sub_zero, one_mul] at h4
          rw [Nat.cast_eq_zero]
          by_contra hne
          have h5 : k (some i) + 1 ≤ q := by omega
          have h6 : (M : ℝ) + 2 - q ≤ ((M + 1 - k (some i) : ℕ) : ℝ) := by
            rw [Nat.cast_sub (by omega)]; push_cast
            have : (k (some i) : ℝ) + 1 ≤ q := by exact_mod_cast h5
            linarith
          linarith
        rw [z] at h3 ⊢
        have h5 : c * (M + 1) * min (((n + 1 : ℕ) : ℝ) - ((M + 1 - k none : ℕ) : ℝ)) 0 ≤ 0 := mul_nonpos_of_nonneg_of_nonpos c0 (min_le_right _ _)
        have h6 : (0 : ℝ) ≤ min ((n : ℝ) - ((M + 1 - (k none + 1) : ℕ) : ℝ)) 0 := le_min (by rw [show M + 1 - (k none + 1) = 0 by omega]; simp) le_rfl
        have h7 := mul_nonneg c0 h6
        push_cast at h5 ⊢; linarith
    · -- one that pays nothing
      rw [hai] at h3
      have ef : fee c (some i) = 0 := by simp [fee]
      rw [ef, mul_zero, zero_add]
      simp only [ne_eq, reduceCtorEq, not_false_eq_true, Function.update_of_ne] at h3
      have h4 : ∑ j : Fin P, ((q - k (some j) : ℕ) : ℝ) ≤ ∑ j : Fin P, ((q - Function.update k (some i) (k (some i) + 1) (some j) : ℕ) : ℝ) + 1 := by
        have : ∀ j : Fin P, ((q - k (some j) : ℕ) : ℝ) ≤ ((q - Function.update k (some i) (k (some i) + 1) (some j) : ℕ) : ℝ) + if j = i then 1 else 0 := fun j => by
          by_cases hj : j = i
          · subst hj; rw [Function.update_self, ite_eq_left rfl]; exact_mod_cast (by omega)
          · rw [Function.update_of_ne (by simpa using hj), ite_eq_right hj, add_zero]
        refine (sum_le_sum fun j _ => this j).trans (le_of_eq ?_)
        rw [sum_add_distrib]; simp
      have h5 : min (((n + 1 : ℕ) : ℝ) - ((M + 1 - k none : ℕ) : ℝ)) (∑ j : Fin P, ((q - k (some j) : ℕ) : ℝ)) ≤
          min ((n : ℝ) - ((M + 1 - k none : ℕ) : ℝ)) (∑ j : Fin P, ((q - Function.update k (some i) (k (some i) + 1) (some j) : ℕ) : ℝ)) + 1 := by
        rw [← min_add_add_right]; exact min_le_min (by push_cast; linarith) h4
      have h6 := mul_le_mul_of_nonneg_left h5 c0
      push_cast at h6 ⊢; linarith

/-- **The part once is the truth.** Corridors of `2 r` places; the pay between 0 and 1, sure and known. One who takes the good corridor always earns `r` an episode; the agent of `own_place` lacks `P r²` of it, for ever. -/
theorem comes_down (P : ℕ) {r n : ℕ} (hr : 0 < r) (hn : P * r + 2 * r ≤ n) :
    let W := dues P (2 * r - 1) (1 / 2)
    let l := walk P (2 * r - 1) (1 / 2)
    let x₀ : ERec (Hall P (2 * r - 1)) Unit := (none, (), high gone (0 + 1))
    earn l (fun _ _ => none) (n * (2 * r + 1)) x₀ = n * r ∧ (∀ g a, 0 ≤ W.r g a ∧ W.r g a ≤ 0 + 1) ∧
    P * (r : ℝ) ^ 2 ≤ n * r - earn l (greedy P (2 * r - 1) (1 / 2)) (n * (2 * r + 1)) x₀ := by
  intro W l x₀
  obtain ⟨M, hM⟩ : ∃ M, 2 * r = M + 1 := ⟨2 * r - 1, by omega⟩
  have hM' : 2 * r - 1 = M := by omega
  have hMr : (M : ℝ) + 1 = 2 * r := by exact_mod_cast hM.symm
  refine ⟨?_, fun g a => ?_, ?_⟩
  · have go : ∀ (l' : ℕ) (hl : l' < 2 * r - 1 + 1) (F : Hall P (2 * r - 1) → ℝ) (N : ℕ), ∃ F', earn l (fun _ _ => none) (N + (l' + 1)) (some (none, ⟨l', hl⟩), (), F) = (l' + 1) * (1 / 2) + earn l (fun _ _ => none) N (none, (), F') := fun l' => by
      induction l' with
      | zero => 
        intro hl F N
        refine ⟨lower (halls P (2 * r - 1)) gone (sees P (2 * r - 1) (1 / 2)) (fun g => {g}) (some (none, ⟨0, hl⟩), (), F), ?_⟩
        rw [show N + (0 + 1) = N + 1 by ring, earn]
        simp only [univ_unique, sum_singleton]
        refine Eq.trans (b := (1 : ℝ) * (fee (1 / 2) (none : Option (Fin P)) + earn l (fun _ _ => none) N (none, (), lower (halls P (2 * r - 1)) gone (sees P (2 * r - 1) (1 / 2)) (fun g => {g}) (some (none, ⟨0, hl⟩), (), F)))) rfl ?_
        rw [fee, ite_eq_left rfl]; push_cast; ring
      | succ l' ih =>
        intro hl F N
        obtain ⟨F', h⟩ := ih (by omega) (lower (halls P (2 * r - 1)) gone (sees P (2 * r - 1) (1 / 2)) (fun g => {g}) (some (none, ⟨l' + 1, hl⟩), (), F)) N
        refine ⟨F', ?_⟩
        rw [show N + (l' + 1 + 1) = N + (l' + 1) + 1 by ring, earn]
        simp only [univ_unique, sum_singleton]
        refine Eq.trans (b := (1 : ℝ) * (fee (1 / 2) (none : Option (Fin P)) + _)) (congrArg (fun z => (1 : ℝ) * (fee (1 / 2) (none : Option (Fin P)) + z)) h) ?_
        rw [fee, ite_eq_left rfl]; push_cast; ring
    have all : ∀ n F, earn l (fun _ _ => none) (n * (2 * r + 1)) (none, (), F) = n * r := fun n => by
      induction n with
      | zero => intro F; simp [earn]
      | succ n ih =>
        intro F
        obtain ⟨F', h⟩ := go (2 * r - 1) (by omega) (lower (halls P (2 * r - 1)) gone (sees P (2 * r - 1) (1 / 2)) (fun g => {g}) (none, (), F)) (n * (2 * r + 1))
        rw [show (n + 1) * (2 * r + 1) = n * (2 * r + 1) + (2 * r - 1 + 1) + 1 by rw [show 2 * r - 1 + 1 = 2 * r by omega]; ring, earn]
        simp only [univ_unique, sum_singleton]
        refine Eq.trans (b := (1 : ℝ) * (0 + _)) (congrArg (fun z => (1 : ℝ) * (0 + z)) h) ?_
        rw [ih, hM', hMr]; push_cast; ring
    exact all n _
  · rw [dues_r]; rcases g with _ | ⟨i, _⟩
    · simp
    · simp only [fee]; split_ifs <;> norm_num
  · have h := episodes_lose (P := P) (M := 2 * r - 1) (c := 1 / 2) (q := r) (by norm_num) (by norm_num) (by rw [hM', hMr]; linarith) (by omega) n (fun _ => 0) (high gone (0 + 1)) fun j l' => by
      simp only [high, gone, lead, Nat.sub_zero]; push_cast; ring
    rw [hM', hMr] at h
    rw [show M + 2 = 2 * r + 1 by omega] at h
    simp only [Nat.sub_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    have hn' : (P : ℝ) * r + 2 * r ≤ n := by exact_mod_cast hn
    have e1 : ((M + 1 : ℕ) : ℝ) = 2 * r := by push_cast; exact hMr
    rw [min_eq_right (by rw [e1]; linarith)] at h
    subst hM'
    refine le_trans (le_of_eq ?_) (h.trans (le_of_eq ?_)) <;> ring

/-- What `own_place` counts there, all places taken. -/
theorem the_sum (P M : ℕ) : ∑ g : Hall P M, ((gone g : ℝ) + 1) = (P + 1) * ((M + 1) * (M + 2) / 2) + (M + 2) := by
  have h : ∀ M : ℕ, ∑ l : Fin (M + 1), ((l.val : ℝ) + 1) = (M + 1) * (M + 2) / 2 := fun M => by
    induction M with
    | zero => simp
    | succ M ih => rw [Fin.sum_univ_castSucc]; simp only [Fin.val_castSucc, Fin.val_last, ih]; push_cast; ring
  rw [Fintype.sum_option, Fintype.sum_prod_type]
  simp only [gone, h, sum_const, card_univ, Fintype.card_option, Fintype.card_fin, nsmul_eq_mul]
  push_cast; ring
end Down

/-! ### A doubt that is never read -/

section Unread
open Fails
variable {M : Type*}

/-- `Fails.sets` with any memory and any hope. -/
noncomputable def sets (I : Mind Spot Bool M) : Life (ERec Spot M) Bool Unit where
  p h := purse.p h.1
  pay h := purse.pay h.1
  next h a o := (purse.come h.1 a o, I.write h.2.1 h.1 a (purse.pay h.1 a o), Function.update h.2.2 h.1 (top (spoken fork Spot.left I h) h.1))
  nn _ _ _ := purse.nn _ _ _
  one _ _ := purse.one _ _

/-- **The doubt in the hope alone isn't enough.** The act that leads to the better place has a key of no length, so its pay, nought, is known; the other's hope is above nought. However high the hope AT the better place, half of all is lost for ever. -/
theorem unread (I : Mind Spot Bool M) (h1 : ∀ μ, I.hope μ .start true = 0) (h2 : ∀ μ, 0 < I.hope μ .start false) (h3 : ∀ μ a, 0 ≤ I.hope μ .poor a) (n : ℕ) : ∀ μ F, 0 ≤ F .poor → F .rich = 0 →
    earn (sets I) (does' fork Spot.left I) (2 * n) (.start, μ, F) = n / 2 := by
  induction n with
  | zero => intro μ F _ _; simp [earn]
  | succ n ih =>
    intro μ F f1 f2
    have pick : ∀ m, does' fork Spot.left I m (.start, μ, F) = false := fun m => by
      by_contra e
      have e := Bool.eq_true_of_not_eq_false e
      have h4 := le_top (spoken fork Spot.left I (.start, μ, F)) .start false
      rw [← Episodes.best_top, show best (spoken fork Spot.left I (.start, μ, F)) .start = true from e] at h4
      simp only [spoken, h1] at h4
      simp [Spot.left, ahead, fork, f2] at h4
      linarith [h2 μ]
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, earn]
    simp only [pick, univ_unique, sum_singleton]
    set μ' := I.write μ .start false (purse.pay .start false default)
    set F' := Function.update F .start (top (spoken fork Spot.left I (.start, μ, F)) .start) with hF'
    have e1 : (sets I).next (.start, μ, F) false default = (.poor, μ', F') := rfl
    rw [e1, earn]
    simp only [univ_unique, sum_singleton]
    set b := does' fork Spot.left I (2 * n) (.poor, μ', F')
    have e2 : (sets I).next (.poor, μ', F') b default = (.start, I.write μ' .poor b (purse.pay .poor b default), Function.update F' .poor (top (spoken fork Spot.left I (.poor, μ', F')) .poor)) := rfl
    have t0 : 0 ≤ top (spoken fork Spot.left I (.poor, μ', F')) .poor := by
      rw [← Episodes.best_top]; simp only [spoken, Spot.left, ite_true, add_zero]; exact h3 _ _
    rw [e2, ih _ _ (by simpa using t0) (by simp [hF', f2])]
    simp [sets, purse, fork]; ring
end Unread

/-! ### What `Lands` lets in -/

section Home
variable {G A X ι : Type*} [Fintype X] [Fintype ι] {c : ι → ℝ} {y : ι → G} {p : ℝ}

/-- **Where moves are sure, `Lands` leaves the acts nothing to do**: all of them, from anywhere, lead to one place. -/
theorem sure_lands {Q : Map G A X} (h : Lands Q c y p) {at' : G → A → G} (sure : ∀ (f : G → ℝ) g a, ahead Q f g a = f (at' g a)) : ∃ z, ∀ g a, at' g a = z := by
  classical
  obtain ⟨i, hi⟩ : ∃ i, 0 < c i := by
    by_contra hc; push Not at hc
    have := sum_nonpos fun i (_ : i ∈ univ) => hc i
    rw [h.one] at this; linarith
  refine ⟨y i, fun g a => ?_⟩
  by_contra hne
  have h1 := h.least (fun g => if g = y i then 1 else 0) 0 (fun _ => by split_ifs <;> norm_num) g a
  rw [sure, ite_eq_right hne, mul_zero, add_zero] at h1
  have h2 : c i ≤ home c y fun g => if g = y i then 1 else 0 := by
    have := single_le_sum (f := fun j => c j * if y j = y i then (1 : ℝ) else 0) (fun j _ => mul_nonneg (h.nn j) (by split_ifs <;> norm_num)) (mem_univ i)
    simpa [home] using this
  have := mul_le_mul_of_nonneg_left h2 h.pos.le
  linarith [mul_pos h.pos hi]

/-- Any body, sent home by a chance `p` whatever is done. -/
def sending (Q : Map G A X) (c : ι → ℝ) (y : ι → G) (p : ℝ) (h0 : ∀ i, 0 ≤ c i) (h1 : ∑ i, c i = 1) (hp : 0 < p) (hp1 : p ≤ 1) : Map G A (X ⊕ ι) where
  c g a := Sum.elim (fun x => (1 - p) * Q.c g a x) fun i => p * c i
  go g a := Sum.elim (fun x => Q.go g a x) y
  nn g a z := by rcases z with x | i; exacts [mul_nonneg (by linarith) (Q.nn _ _ _), mul_nonneg hp.le (h0 i)]
  one g a := by simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, ← mul_sum, Q.one, h1]; ring

/-- **It has `Lands`, whatever the body**: acts may matter as much as one likes between two sendings. -/
theorem sent (Q : Map G A X) (h0 : ∀ i, 0 ≤ c i) (h1 : ∑ i, c i = 1) (hp : 0 < p) (hp1 : p ≤ 1) : Lands (sending Q c y p h0 h1 hp hp1) c y p where
  nn := h0
  one := h1
  pos := hp
  least f l hl g a := by
    have h2 : ∑ x, Q.c g a x * l ≤ ∑ x, Q.c g a x * f (Q.go g a x) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (hl _) (Q.nn _ _ _)
    rw [← sum_mul, Q.one, one_mul] at h2
    simp only [ahead, sending, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, mul_assoc, ← mul_sum, home]
    linarith [mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 1 - p)]
end Home
end Checks
end KeptLead
end Bamdp

#print axioms Bamdp.KeptLead.Checks.halls_clock
#print axioms Bamdp.KeptLead.Checks.comes_down
#print axioms Bamdp.KeptLead.Checks.the_sum
#print axioms Bamdp.KeptLead.Checks.unread
#print axioms Bamdp.KeptLead.Checks.sure_lands
#print axioms Bamdp.KeptLead.Checks.sent
