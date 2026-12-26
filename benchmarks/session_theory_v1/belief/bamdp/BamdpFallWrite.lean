import BamdpFadingWrite

/-!
# A write whose doubt is the fall of its kept plan

Setting of `BamdpFadingWrite`: episodes, moves known, pay unknown, `ε = 0`. Kept for each written key: its kept plan, so today's word of it, and the number of the day it was written. The gap between them is the only doubt, and no rate is told. A key read from kept ones by parts `p` is told `∑ p i · word i` and `∑ |p i| · gap i` more.

**In short.** The doubt of the falls isn't enough for "each gap is paid once, about `|χ| D`". World: `square`, one act deep, three kept keys. It loses 3/4 in each of as many episodes as there are kinds of pay, though what is hoped at the door stays between 1/2 and 5/8. Kept acts read anew lose nothing there once three keys are kept (`anew`). Looking at the next place before choosing cures `square` itself, but one passage put in front undoes that (`past_a_look`).

**What holds.**
* `enough`: if each kept key has a true low and high side, what is told is never too little, whatever the signs, and at most `2 ∑ |p i| · gap i` too much. The size of the parts is needed; the root of the sum of squares can be too little (`root_low`).
* That needs a low side that is truly low. For a written key it is (`between`). For words that are themselves read through other kept keys, from two acts deep on, it needn't be: `elsewhere` (in `review/untilwrong/UntilWrongFading.lean`) has a word twice what is so.

**`square`.** At the door four acts lead to four rooms by halves, `χ₀ + χ₂ = χ₁ + χ₃`, so three keys span; a fifth act pays 3/4. All rooms have the same kinds of acts, each hoped to pay a little over a half, all truly nothing. Three keys are kept; all their plans were kinds since found to pay nothing. Their words are 0, their gaps over a half. The fourth is told three gaps, at least 3/2 (by squares .87, by signs 1), more than 3/4. So it is done, finds the next kind to pay nothing, and that was the best plan of ALL rooms: all words are 0 again. The slot given up may be any, or none. That is for a write made with the hopes from before the room is lived; made after, one choice of slot ends it (`later`). It needs an act somewhere that may pay more than 3/4, else the cut at the most there is saves the agent (`cut_bites`, `cut_passes`; all three in `review/untilwrong/UntilWrongFall.lean`).
* The gaps are true and the falls small news: another kind is nearly as good. The memory knows that its plans fell and can't tell that others are as good. As `must_meet_next`, but there one repeat settles it; here each repeat makes the next fall.
* What is paid goes by falls, not once by kept keys. The world has as many kinds of pay as episodes lost, so a bound of `|χ| D` for EACH fall isn't refuted. One act deep that one holds (by hand): between two falls each own act with a part on an open gap takes that slot and closes it, so at most `|χ|` repeats.

**More acts deep: not settled.** No bound here, not even for each fall. By hand:
* An own act read from kept ones that takes no slot closes no gap, and is told too much for ever. So it must take one.
* If the words' own signs are priced, so that the low side is truly low, a gap below comes up times `∑ |p i|` for each act of depth: up to `3 ^ depth` with keys as in `square`. If they aren't, a word can be above what is so, and a key with a negative part be told too little.

**One matrix.** The kept keys, `|χ| × |χ|`, and for each number of acts left as much again for next keys and `|χ|` numbers. No places or acts are kept. A matrix of doubt alone won't do (by hand): `∑ |p i| · gap i` needs the parts, so the kept keys one by one.

**What it must know of moves.** At a written act, the law of the next places on that day, to find the best act there and its number; then only the mean next key and next pay key. `BamdpOnePass` reads the moves of its kept acts again each episode. For hopes with a doubt of the pay read off the mean key, the gap wouldn't close wholly (by hand).

**Computed** in the drawn worlds of `BamdpFadingWrite` (jobs 47935, 47937, 47938; same settings). Episodes lost in all.

  | | `H = 5`, `10⁴` episodes | `H = 20`, `10⁴` | `H = 80`, `3000` | larger, `H = 20`, `10⁴` |
  |---|---|---|---|---|
  | kept acts read anew | 3.3 | 1.3 | .76 | 2.6 ± .2 |
  | **this write**, words read straight | 5.9 | 230 ± 29 | 106 ± 9 | 394 ± 18 |
  | the same, low words told with their own doubts too | 4.9 | 128 ± 10 | 68 ± 8 | 696 ± 20 |
  | KTD write, no fading | 46 ± 8 | 50 ± 10 | 17 ± 3 | 8.8 ± 1.6 |
  | number, no fading | 3.3 | 1.5 | .93 | 3.6 |
  | one look, number, no fading | 3.3 | 1.3 | .75 | 2.6 |
  | one look, KTD write, no fading | 4.3 ± .6 | 2.4 ± .5 | 1.1 ± .2 | 2.6 ± .2 |

  The look tells every act by today's hopes and the critic's word of all acts at each next place, so it reads `|A|` keys for each of those.

  Without the look this write mends `H = 5` (KTD with doubt back by own moves, 300 told, has 97 there) and fails at `H = 20, 80`; which of the reasons above does it isn't separated. With the look plain numbers with no fading come level with kept acts, and the KTD write nearly so. That is for these worlds, whose rooms aren't hidden behind passages; the KTD row still grows at the end.

What it does not say.
* `square` starts when three keys are kept, and is about the hopes given there: a kind is known after one look.
* `past_a_look` is only that a look through a passage tells what was told at the door. That the run of `square` then goes on as before, and that `m` passages undo `m` looks, is by hand.
* With places that can be swept a critic needs no doubt of its own at all (`BamdpNextKeys`). This write could only be of use by doing with less.

Not new in kind. Least squares with low and high sides, and known worlds where optimism is paid for each change: from memory, no source checked.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace FallWrite
open Ladder Account HeldPlan
open Episodes hiding kept
open SlowActs (ahead ahead_mono ahead_const)

/-! ### What is told is never too little -/

section Safe
variable {j ι : Type*} [Fintype j] [Fintype ι]

/-- **Never too little.** Kept keys `B i`, each with a low side `lo i` and a high side `hi i` of what it is worth by `θ`; a key read from them by parts `p`, of any signs. Told `∑ p i · lo i` and, as doubt, each gap by the size of its part, it is told no less than it is worth, and at most twice that doubt more. -/
theorem enough {B : ι → j → ℝ} {θ : j → ℝ} {lo hi p : ι → ℝ} (h : ∀ i, lo i ≤ B i ⬝ᵥ θ ∧ B i ⬝ᵥ θ ≤ hi i) :
    (∑ i, p i • B i) ⬝ᵥ θ ≤ ∑ i, p i * lo i + ∑ i, |p i| * (hi i - lo i) ∧
      ∑ i, p i * lo i + ∑ i, |p i| * (hi i - lo i) ≤ (∑ i, p i • B i) ⬝ᵥ θ + 2 * ∑ i, |p i| * (hi i - lo i) := by
  rw [sum_dotProduct, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  constructor <;> refine sum_le_sum fun i _ => ?_ <;> rw [smul_dotProduct, smul_eq_mul] <;> obtain ⟨h1, h2⟩ := h i <;>
    rcases abs_cases (p i) with ⟨e, s⟩ | ⟨e, s⟩ <;> rw [e] <;> nlinarith

/-- **The root of the squares is too little.** Two kept keys, both still worth their number 1 though their kept plans have fallen to 0; the key half way between is worth 1 and told `√(1/2)`. -/
theorem root_low : let B : Fin 2 → Fin 2 → ℝ := ![![1, 0], ![0, 1]]; let θ : Fin 2 → ℝ := ![1, 1]
    (∀ i, (0 : ℝ) ≤ B i ⬝ᵥ θ ∧ B i ⬝ᵥ θ ≤ 1) ∧ √(∑ _i : Fin 2, ((1 / 2 : ℝ) * (1 - 0)) ^ 2) < (∑ i, (1 / 2 : ℝ) • B i) ⬝ᵥ θ := by
  refine ⟨fun i => by fin_cases i <;> simp [dotProduct], ?_⟩
  have : (∑ i, (1 / 2 : ℝ) • (![![1, 0], ![0, 1]] : Fin 2 → Fin 2 → ℝ) i) ⬝ᵥ (![1, 1] : Fin 2 → ℝ) = 1 := by
    simp [dotProduct]; norm_num
  rw [this, Real.sqrt_lt' one_pos]; simp [Finset.sum_const]; norm_num
end Safe

/-! ### The square -/

section Square
variable {K : ℕ}

/-- At the door four acts lead to four rooms, by halves; a fifth stays, and pays 3/4. -/
noncomputable def law : Fin 4 → Fin 4 → ℝ := ![![1 / 2, 0, 1 / 2, 0], ![1 / 2, 0, 0, 1 / 2], ![0, 1 / 2, 0, 1 / 2], ![0, 1 / 2, 1 / 2, 0]]

/-- Any three keys give the fourth, with parts 1, -1, 1. -/
lemma law_parts (e : Fin 4) : law e = law (e + 1) - law (e + 2) + law (e + 3) := by
  ext y; fin_cases e <;> fin_cases y <;> simp [law]

lemma law_sum (e : Fin 4) (c : ℝ) : ∑ y, law e y * c = c := by
  fin_cases e <;> simp [law, Fin.sum_univ_four] <;> ring

/-- Every room has the same acts, `K + 1` kinds. All truly pay nothing. Hoped of a kind not done yet: a little more than a half, each kind less than the one before. The kinds done by day `t` are the first `t`. -/
noncomputable def hope (t : ℕ) (_ : Fin 4) (k : Fin (K + 1)) : ℝ := if (k : ℕ) < t then 0 else 1 / 2 + 1 / (8 * ((k : ℕ) + 1))

/-- What is so by today's hopes of the act `e` at the door. -/
noncomputable def so (K t : ℕ) (e : Fin 4) : ℝ := ∑ y, law e y * top (hope (K := K) t) y

lemma v_low (k : ℕ) : (1 : ℝ) / 2 < 1 / 2 + 1 / (8 * ((k : ℝ) + 1)) := by
  have : (0 : ℝ) < 1 / (8 * ((k : ℝ) + 1)) := by positivity
  linarith

lemma v_high (k : ℕ) : (1 : ℝ) / 2 + 1 / (8 * ((k : ℝ) + 1)) ≤ 5 / 8 := by
  have : (1 : ℝ) / (8 * ((k : ℝ) + 1)) ≤ 1 / 8 := one_div_le_one_div_of_le (by norm_num) (by linarith [Nat.cast_nonneg (α := ℝ) k])
  linarith

lemma top_hope {t : ℕ} (ht : t ≤ K) (y : Fin 4) : top (hope (K := K) t) y = 1 / 2 + 1 / (8 * ((t : ℝ) + 1)) := by
  refine le_antisymm (sup'_le _ _ fun k _ => ?_) ((le_of_eq ?_).trans (le_top _ y ⟨t, by omega⟩))
  · unfold hope; split_ifs with h
    · exact le_trans (by norm_num) (v_low t).le
    · have : (t : ℝ) ≤ (k : ℕ) := by exact_mod_cast not_lt.1 h
      gcongr
  · simp [hope]

/-- The best kind on day `t` is kind `t`, no other. -/
lemma best_hope {t : ℕ} (ht : t ≤ K) (y : Fin 4) : ((Episodes.best (hope (K := K) t) y : Fin (K + 1)) : ℕ) = t := by
  have h := Episodes.best_top (hope (K := K) t) y
  rw [top_hope ht, hope] at h
  split_ifs at h with h1
  · have := v_low t; linarith
  · have h2 : (1 : ℝ) / (8 * (((Episodes.best (hope (K := K) t) y : Fin (K + 1)) : ℕ) + 1 : ℝ)) = 1 / (8 * ((t : ℝ) + 1)) := by linarith
    have h3 := inv_injective (by simpa only [one_div] using h2)
    exact_mod_cast (by linarith : (((Episodes.best (hope (K := K) t) y : Fin (K + 1)) : ℕ) : ℝ) = t)

/-- What the agent keeps: three written keys, all but `out`; for each the best plan of the rooms on the day it was written, and the number told then. -/
structure Kept (K : ℕ) where
  out : Fin 4
  z : Fin 4 → Fin 4 → Fin (K + 1)
  hi : Fin 4 → ℝ

/-- Today's word of a kept plan. -/
noncomputable def low (t : ℕ) (s : Kept K) (i : Fin 4) : ℝ := ∑ y, law i y * hope t y (s.z i y)

/-- The gap of a kept key: how far its kept plan has fallen. -/
noncomputable def gap (t : ℕ) (s : Kept K) (i : Fin 4) : ℝ := s.hi i - low t s i

/-- What is told on day `t`. A kept key: its word and its gap. The fourth: read from the others by parts 1, -1, 1, with a doubt `δ` made of their gaps. The act that stays is known. -/
noncomputable def told (δ : ℝ → ℝ → ℝ → ℝ) (t : ℕ) (s : Kept K) : Option (Fin 4) → ℝ
  | none => 3 / 4
  | some e => if e = s.out then low t s (e + 1) - low t s (e + 2) + low t s (e + 3) + δ (gap t s (e + 1)) (gap t s (e + 2)) (gap t s (e + 3)) else low t s e + gap t s e

/-- What is so. -/
noncomputable def worth : Option (Fin 4) → ℝ
  | none => 3 / 4
  | some _ => 0

/-- What is kept after the own act: its key is written with today's best plan and number. The fourth takes the slot that `drop` gives it. -/
noncomputable def wrote (drop : ℕ → Kept K → Fin 4) (t : ℕ) (s : Kept K) : Option (Fin 4) → Kept K
  | none => s
  | some e => ⟨if e = s.out then drop t s else s.out, Function.update s.z e fun y => Episodes.best (hope (K := K) t) y, Function.update s.hi e (so K t e)⟩

/-- What `n` episodes lose from day `t` on. The room shows that its best kind pays nothing; an agent that stays sees nothing new. -/
noncomputable def lost (own : ℕ → Kept K → Option (Fin 4)) (drop : ℕ → Kept K → Fin 4) : ℕ → ℕ → Kept K → ℝ
  | 0, _, _ => 0
  | n + 1, t, s => (3 / 4 - worth (own t s)) + lost own drop n (if own t s = none then t else t + 1) (wrote drop t s (own t s))

/-- Three keys are written, each on some day before `t`. -/
def Written (t : ℕ) (s : Kept K) : Prop := ∀ i, i ≠ s.out → (∀ y, (s.z i y : ℕ) < t) ∧ 1 / 2 ≤ s.hi i ∧ s.hi i ≤ 5 / 8

lemma so_eq {t : ℕ} (ht : t ≤ K) (e : Fin 4) : so K t e = 1 / 2 + 1 / (8 * ((t : ℝ) + 1)) := by
  unfold so; simp_rw [top_hope ht]; exact law_sum e _

lemma low_zero {t : ℕ} {s : Kept K} (h : Written t s) {i : Fin 4} (hi : i ≠ s.out) : low t s i = 0 :=
  sum_eq_zero fun y _ => by simp [hope, (h i hi).1 y]

/-- **The doubt of the falls pays for every fall, with three keys kept and one act deep.** After the first days three of the four keys are kept. Whatever doubt `δ` is made of the gaps, if three gaps of a half give more than 3/4, and whichever slot is given up, or none: each episode the fourth act is told more than 3/4, is done, and loses 3/4. It shows one more kind to pay nothing, which was the best plan of all the rooms, so all kept words are 0 again. What was hoped at the door has hardly moved: it is between 1/2 and 5/8 on all days. As many episodes as there are kinds. -/
theorem square {δ : ℝ → ℝ → ℝ → ℝ} (hδ : ∀ a b c, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < δ a b c) {own : ℕ → Kept K → Option (Fin 4)} (best : ∀ t s a, told δ t s a ≤ told δ t s (own t s))
    (drop : ℕ → Kept K → Fin 4) (n : ℕ) : ∀ t s, Written t s → t + n ≤ K + 1 → lost own drop n t s = n * (3 / 4) := by
  induction n with
  | zero => intro t s _ _; simp [lost]
  | succ n ih =>
    intro t s h hn
    have ht : t ≤ K := by omega
    have ne : ∀ e : Fin 4, e + 1 ≠ e ∧ e + 2 ≠ e ∧ e + 3 ≠ e := by decide
    obtain ⟨n1, n2, n3⟩ := ne s.out
    have g : ∀ i, i ≠ s.out → 1 / 2 ≤ gap t s i := fun i hi => by rw [gap, low_zero h hi, sub_zero]; exact (h i hi).2.1
    have big : 3 / 4 < told δ t s (some s.out) := by
      simp only [told, ite_true, low_zero h n1, low_zero h n2, low_zero h n3]
      linarith [hδ _ _ _ (g _ n1) (g _ n2) (g _ n3)]
    have o : own t s = some s.out := by
      have b := (big.trans_le (best t s (some s.out)))
      rcases e : own t s with _ | a
      · rw [e] at b; exact absurd b (lt_irrefl _)
      · by_contra hne
        have ha : a ≠ s.out := fun h' => hne (by rw [h'])
        rw [e] at b; simp only [told, ite_eq_right ha, gap] at b
        linarith [(h a ha).2.2]
    have w : Written (t + 1) (wrote drop t s (some s.out)) := by
      intro i hi
      by_cases hio : i = s.out
      · subst hio
        simp only [wrote, Function.update_self, so_eq ht]
        exact ⟨fun y => by rw [best_hope ht]; omega, (v_low t).le, v_high t⟩
      · simp only [wrote, Function.update_of_ne hio]
        exact ⟨fun y => ((h i hio).1 y).trans (Nat.lt_succ_self t), (h i hio).2⟩
    rw [lost, o, ite_eq_right (by simp), ih _ _ w (by omega)]; simp only [worth]; push_cast; ring

/-- The three doubts asked about are such: gaps by the size of their parts, the root of their squares, and gaps on the side of the sign only. -/
theorem all_three : (∀ a b c : ℝ, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < a + b + c) ∧ (∀ a b c : ℝ, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < √(a ^ 2 + b ^ 2 + c ^ 2)) ∧
    (∀ a b c : ℝ, 1 / 2 ≤ a → 1 / 2 ≤ b → 1 / 2 ≤ c → 3 / 4 < a + c) :=
  ⟨fun a b c ha hb hc => by linarith, fun a b c ha hb hc => Real.lt_sqrt_of_sq_lt (by nlinarith), fun a b c ha hb hc => by linarith⟩

/-- **Kept acts read anew lose nothing there.** Any weights that are right today at three of the keys tell the fourth what is so by today's hopes, less than the act that stays. -/
theorem anew {t : ℕ} (ht : t ≤ K) {e : Fin 4} {m : Fin 4 → ℝ} (h : ∀ i, i ≠ e → law i ⬝ᵥ m = so K t i) : law e ⬝ᵥ m = so K t e ∧ law e ⬝ᵥ m < 3 / 4 := by
  have ne : ∀ e : Fin 4, e + 1 ≠ e ∧ e + 2 ≠ e ∧ e + 3 ≠ e := by decide
  obtain ⟨n1, n2, n3⟩ := ne e
  have q : law e ⬝ᵥ m = so K t e := by
    rw [law_parts e, add_dotProduct, sub_dotProduct, h _ n1, h _ n2, h _ n3]; simp only [so_eq ht]; ring
  exact ⟨q, by rw [q, so_eq ht]; linarith [v_high t]⟩
end Square

/-! ### Looking at the next place first -/

section Look
variable {A : Type*} [Fintype A] [Nonempty A]

/-- A passage behind each act: at `none` the act `a` leads to `some a`, and there all acts have the key of `a` at the old door. -/
def passage (A : Type*) : Map (Option A) A Unit := ⟨fun _ _ _ => 1, fun g a _ => some (g.getD a), fun _ _ _ => zero_le_one, fun _ _ => by simp⟩

/-- **One look is undone by one passage.** An agent that looks up what it is told at the next place finds there what it was told at the door, `f`, and no more. -/
theorem past_a_look (f : A → ℝ) (a : A) : ahead (passage A) (top fun (g : Option A) (_ : A) => f (g.getD a)) none a = f a ∧ ∀ i, ahead (passage A) (top fun (g : Option A) (_ : A) => f (g.getD a)) (some i) a = f i := by
  have t : ∀ g : Option A, top (fun g (_ : A) => f (g.getD a)) g = f (g.getD a) := fun g => sup'_const _ _
  constructor
  · simp [ahead, passage, t]
  · intro i; simp [ahead, passage, t]
end Look
end FallWrite
end Bamdp

#print axioms Bamdp.FallWrite.enough
#print axioms Bamdp.FallWrite.root_low
#print axioms Bamdp.FallWrite.square
#print axioms Bamdp.FallWrite.all_three
#print axioms Bamdp.FallWrite.anew
#print axioms Bamdp.FallWrite.past_a_look
