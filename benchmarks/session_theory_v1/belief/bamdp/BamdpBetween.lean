import BamdpHeldPlan
import BamdpActByAct

/-!
# Between two changes of what is known

`ActByAct.covered_own` bounds what an agent lacks by `C` times what single acts still better on its own way. With all the memory in `C` that can't be used for learning: a memory that tells what was tried has `C ≥ Δ N / R` (`UntilWrongActs.untried`). Here the memory is a place and what is known, and what is known is held still, as in `HeldPlan`, until the filter's coverage has halved. In between the world is one of places that come back, and `C` is over places only.

**The agent** (`does`) acts by the held memory, the place and the acts left, in any way it likes. Its acts are fixed between changes: **bettering them in between isn't covered**, each new set of acts counts as a change (`swings` in review/untilwrong), and a plan does better under the same conditions (`planned` there). It is judged by the hope of the held memory: pay plus doubt. `HeldPlan` has the plan that is best by that measure. Here the acts need not be, and what they lack is told by single acts.

* `joined`: against any agent at all, told the world or not, the loss is at most
  (what `chancy` has for the doubts) `+ (C² + 4 C) R (J₂ + 1) + C left + R`,
  `J₂ + 1` the count of changes, `left` what the best single act still betters by pay plus doubt at the places the agent comes to, by its own later acts and with what is known held still, summed over the life. `Mixed Q C`: any act leads from anywhere to any set of places at chances alike up to `C`.
* `one_place`: arms have `C = 1`, however well the memory tells which were tried.
* `everywhere`: if single acts better `ε` at most at EVERY place, met or not, there is no `C` and nothing need mix: `N ε`, and `4 D` for each change, `D` the spread of plans and of the own acts by the measure. (`HeldPlan.Near.wide` gives it for the plans, not for the own acts.)
* `way_back`: a way back in one act from everywhere (`Near`) doesn't do in place of `Mixed`. The agent stays at one place, no act there betters anything, and half is lacking.

**No late stretch is compared with an early one.** `left` is summed act by act, each act judged by the measure held then. `C` is used on one act at a time, from two places under one and the same held measure (`Mixed.carries`), and at a change all begins anew at the price of the reserve. It has to be so: an agent that learns has more to better early than late, so rounds alike over all of the life would leave it nothing to learn (`UntilWrongAgain.as_at_first`).

**What is paid for once.** If right acts at different places don't hang together, one pays for each different value met, whoever acts (`UntilWrongAgain.first_times`); if one rule serves all, nothing need come back (`one_rule`). Here pay hangs together by `d` shared keys, and what is paid for once is a change: about `d log N` of them, however many places there are.

**Does `HeldPlan`'s proof take an agent that is only near best?** Yes (`held_near`). That the plan is best is used at the own acts only, so what they fall short of the plan adds up on the own way with a factor 1. `Carries` turns that into what single acts better. It costs a factor `C`, and for each change a reserve, `(C² + 2 C) R`: a held measure may be dropped when most is still lacking by it.

**Is the doubt in the way of the spread?** No. The doubt sits inside the hope, and the hope is cut to the range `R` that pay is known to have (`HeldPlan.cut`). By any measure in that range, plans and own acts have a spread of `C R` at most (`plan_spread`, `own_spread`). Without the cut `R` would be the range of pay plus that of the doubt.

**Sizes** (by hand from `joined`, over `R N`; `d = 10`, `S = B = Y = 1`, `R = 2`, `ζ = 0`, best `v`). For `C = 10` without `left`: more than 1 at `N = 10⁴`, 0.59 at `10⁵`, 0.21 at `10⁶` (0.198 the doubts, 0.016 the changes), 0.03 at `10⁸`. `left` adds `C` times its mean an act over `R`: at `10⁶` the bound is empty when single acts still better 0.079 `R` an act, and 0.31 at 0.01 `R`. At `10⁶` for other `C`: 0.20 for 1 and 3, 0.31 for 30, more than 1 for 100. With `Y = 0.1`, `C = 10`: 0.05 at `10⁶`.

What it does not say.
* `Mixed` is asked of ONE act, and at all places. One sure move is enough for there to be no `C` (`sure_moves` in review/untilwrong). That is much: a body that moves a little an act has no `C` worth the name. By `way_back` anything wider would have to hold for the own acts and not only for who wants to come back.
* `UntilWrongAgain.homes` would be wider: `C` by the value read at home, rounds alike only under the same value. It isn't used. It compares two ways over the same number of acts, and a stretch here ends when the OWN way has learnt enough, so by chance and not after a number of acts. With stretches of a fixed length it should go in, at the price of its `(|A| / ε) ^ h` and of trembling. Not proved.
* How single acts are bettered, or that `left` falls. `left` begins anew at each change, since the measure is another one then.
* An error in telling what an act betters counts `C` times.
* Moves are known, pay is linear in keys but for `ζ`; `S`, `B`, `Y`, `ζ`, `N` and the range of pay are told, as in `HeldPlan`.
* The agent may not act on what it has learnt since the last change.
* That `C²` for each change is needed. I don't know.

Beside the older files: `held_near` and `filtered` are `HeldPlan.held` and `chancy` with their proofs, for any acts. New is `Carries` and what follows from it. `Mixed` is the reader's (`UntilWrongActs.mixed`), of places. Known in kind: ratio of visits (Kakade, Langford 2002), a chance in common to all acts (Doeblin), plans held until the determinant doubles (Abbasi-Yadkori, Pal, Szepesvari 2011).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Between
open Ladder LossyMemory Account HeldPlan
open ActByAct (gain)

variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}

/-! ### The body alone, paid by a measure -/

/-- The moves, and in place of pay a measure `u` of place and act. No world is in it, and nothing is learned in it. -/
def body (Q : Map G A X) (u : G → A → ℝ) : Life G A X := ⟨Q.c, Q.go, fun g a _ => u g a, Q.nn, Q.one⟩

/-- What the best single act betters at a place by the measure `u`, if one goes on by `π` after it. -/
noncomputable def single (Q : Map G A X) (u : G → A → ℝ) (π : ℕ → G → A) (n : ℕ) (g : G) : ℝ := univ.sup' univ_nonempty (gain (body Q u) π n g)

/-- What the acts `π` lack to the best plan, by the measure. -/
noncomputable def short (Q : Map G A X) (u : G → A → ℝ) (π : ℕ → G → A) (n : ℕ) (g : G) : ℝ := plan Q u n g - earn (body Q u) π n g

variable {u : G → A → ℝ} {π : ℕ → G → A}

lemma worth_succ (n g) : earn (body Q u) π (n + 1) g = u g (π n g) + ∑ x, Q.c g (π n g) x * earn (body Q u) π n (Q.go g (π n g) x) := by
  rw [earn]; simp only [body, mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul]

lemma gain_eq (n g a) : gain (body Q u) π n g a = u g a + ∑ x, Q.c g a x * earn (body Q u) π n (Q.go g a x) - earn (body Q u) π (n + 1) g := by
  rw [gain, price]; simp only [body, mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul]; ring

lemma single_nonneg (n g) : 0 ≤ single Q u π n g := by
  refine le_trans (le_of_eq ?_) (le_sup' (gain (body Q u) π n g) (mem_univ (π n g)))
  rw [gain_eq, worth_succ, sub_self]

/-- One act: what is lacking grows by what a single act betters, at most. -/
lemma short_up (n g) : short Q u π (n + 1) g ≤ single Q u π n g + ∑ x, Q.c g (pick Q u n g) x * short Q u π n (Q.go g (pick Q u n g) x) := by
  have h := le_sup' (gain (body Q u) π n g) (mem_univ (pick Q u n g))
  rw [gain_eq] at h
  simp only [short, mul_sub, sum_sub_distrib]; rw [plan_pick]
  change _ ≤ single Q u π n g at h; linarith

/-- And never falls on the own way. -/
lemma short_own (n g) : ∑ x, Q.c g (π n g) x * short Q u π n (Q.go g (π n g) x) ≤ short Q u π (n + 1) g := by
  simp only [short, mul_sub, sum_sub_distrib]; rw [worth_succ]; linarith [plan_ge (Q := Q) u n g (π n g)]

/-- **What a held measure costs.** On the own way what is lacking falls by `e` an act, but for a reserve `Φ`, which is `V` at most. -/
structure Carries (Q : Map G A X) (u : G → A → ℝ) (π : ℕ → G → A) (e Φ : ℕ → G → ℝ) (V : ℝ) : Prop where
  low : ∀ n g, -V ≤ Φ n g
  high : ∀ n g, Φ n g ≤ 0
  step : ∀ n g, short Q u π (n + 1) g + ∑ x, Q.c g (π n g) x * (Φ n (Q.go g (π n g) x) - short Q u π n (Q.go g (π n g) x)) ≤ e n g + Φ (n + 1) g

/-! ### `C`, over places only -/

/-- One act leads from anywhere to any set of places at chances alike up to a factor `C`. (`UntilWrongActs.mixed`, for places and with no memory in it.) -/
def Mixed (Q : Map G A X) (C : ℝ) : Prop := ∀ f : G → ℝ, (∀ g, 0 ≤ f g) → ∀ g a g' a', ∑ x, Q.c g a x * f (Q.go g a x) ≤ C * ∑ x, Q.c g' a' x * f (Q.go g' a' x)

/-- **What is known is not in `C`.** With one place it is 1, so in `joined` arms cost no factor at all, however well the memory tells which were tried. (`UntilWrongActs.untried`: over places and memory together it is `Δ N / R` at least.) -/
theorem one_place [Subsingleton G] (Q : Map G A X) : Mixed Q 1 := fun f _ g a g' a' => by
  have : ∀ y, f y = f g := fun y => by rw [Subsingleton.elim y g]
  simp only [this, ← sum_mul, Q.one]; exact le_of_eq (one_mul _).symm

section Mix
variable {C lo R : ℝ} (hC : Mixed Q C)
include hC

lemma Mixed.one (g : G) : 1 ≤ C := by
  have := hC (fun _ => 1) (fun _ => zero_le_one) g (Classical.arbitrary A) g (Classical.arbitrary A)
  simpa [Q.one] using this

/-- What differs by `s` between places differs by less one act before. -/
lemma Mixed.alike {F : G → ℝ} {s : ℝ} (hF : ∀ g g', F g ≤ F g' + s) (g a g' a') : ∑ x, Q.c g a x * F (Q.go g a x) ≤ ∑ x, Q.c g' a' x * F (Q.go g' a' x) + (1 - 1 / C) * s := by
  have hC1 := hC.one g
  have hC0 : 0 < C := by linarith
  have : Nonempty G := ⟨g⟩
  have bd : BddBelow (Set.range F) := ⟨F g - s, by rintro _ ⟨y, rfl⟩; linarith [hF g y]⟩
  set m := ⨅ y, F y
  have hm : ∀ y, F y ≤ m + s := fun y => by have : F y - s ≤ m := le_ciInf fun z => by linarith [hF y z]
                                            linarith
  have h1 := hC (fun y => m + s - F y) (fun y => by linarith [hm y]) g' a' g a
  have h2 : ∑ x, Q.c g' a' x * m ≤ ∑ x, Q.c g' a' x * F (Q.go g' a' x) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ciInf_le bd _) (Q.nn _ _ _)
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, Q.one, one_mul] at h1 h2
  set P := ∑ x, Q.c g a x * F (Q.go g a x)
  set P' := ∑ x, Q.c g' a' x * F (Q.go g' a' x)
  have h3 : (m + s - P') / C ≤ m + s - P := by rw [div_le_iff₀ hC0]; linarith
  have h4 : 0 ≤ (1 - 1 / C) * (P' - m) := mul_nonneg (sub_nonneg.2 (by rw [div_le_one hC0]; exact hC1)) (by linarith)
  have h5 : (m + s - P') / C = 1 / C * (m + s - P') := by ring
  rw [h5] at h3; linarith

/-- Any acts at all, by any measure of range `R`: what they earn differs by `C R` at most between places. -/
lemma Mixed.spread {v : ℕ → G → ℝ} (h0 : ∀ g, v 0 g = 0) (R0 : 0 ≤ R) (hv : ∀ n g, ∃ a, lo + ∑ x, Q.c g a x * v n (Q.go g a x) ≤ v (n + 1) g ∧ v (n + 1) g ≤ lo + R + ∑ x, Q.c g a x * v n (Q.go g a x)) : ∀ n g g', v n g ≤ v n g' + C * R
  | 0, g, g' => by rw [h0, h0]; have := mul_nonneg (zero_le_one.trans (hC.one g)) R0; linarith
  | n + 1, g, g' => by
    obtain ⟨a, -, h1⟩ := hv n g
    obtain ⟨a', h2, -⟩ := hv n g'
    have h3 := hC.alike (Mixed.spread h0 R0 hv n) g a g' a'
    have : (1 - 1 / C) * (C * R) = C * R - R := by have := (zero_lt_one.trans_le (hC.one g)).ne'
                                                   field_simp
    linarith

variable (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R)
include h1 h2

lemma Mixed.plan_spread (n g g') : plan Q u n g ≤ plan Q u n g' + C * R :=
  hC.spread (lo := lo) (fun _ => rfl) (by have := h1 g (Classical.arbitrary A); have := h2 g (Classical.arbitrary A); linarith) (fun n g => ⟨pick Q u n g, by rw [plan_pick]; linarith [h1 g (pick Q u n g)], by rw [plan_pick]; linarith [h2 g (pick Q u n g)]⟩) n g g'

lemma Mixed.own_spread (n g g') : earn (body Q u) π n g ≤ earn (body Q u) π n g' + C * R :=
  hC.spread (lo := lo) (fun _ => rfl) (by have := h1 g (Classical.arbitrary A); have := h2 g (Classical.arbitrary A); linarith) (fun n g => ⟨π n g, by rw [worth_succ]; linarith [h1 g (π n g)], by rw [worth_succ]; linarith [h2 g (π n g)]⟩) n g g'

lemma Mixed.single_le (n g) : single Q u π n g ≤ C * R := by
  refine sup'_le _ _ fun a _ => ?_
  have h3 := hC.alike (hC.own_spread (π := π) h1 h2 n) g a g (π n g)
  have : (1 - 1 / C) * (C * R) = C * R - R := by have := (zero_lt_one.trans_le (hC.one g)).ne'
                                                 field_simp
  rw [gain_eq, worth_succ]; linarith [h1 g (π n g), h2 g a]

/-- **Bettered where one goes is enough, at a factor `C`, while the measure is held.** -/
theorem Mixed.carries : ∃ Φ, Carries Q u π (fun n g => C * single Q u π n g) Φ ((C ^ 2 + 2 * C) * R) := by
  classical
  rcases isEmpty_or_nonempty G with hG | ⟨⟨g₀⟩⟩
  · exact ⟨fun _ _ => 0, ⟨fun _ g => hG.elim g, fun _ g => hG.elim g, fun _ g => hG.elim g⟩⟩
  have C1 := hC.one g₀
  have R0 : 0 ≤ R := by have := h1 g₀ (Classical.arbitrary A); have := h2 g₀ (Classical.arbitrary A); linarith
  have : Nonempty (G × A) := ⟨(g₀, Classical.arbitrary A)⟩
  set K := short Q u π with hK
  have sp : ∀ n g g', K n g ≤ K n g' + 2 * (C * R) := fun n g g' => by
    simp only [hK, short]; linarith [hC.plan_spread h1 h2 n g g', hC.own_spread (π := π) h1 h2 n g' g]
  set P : ℕ → G × A → ℝ := fun n z => ∑ x, Q.c z.1 z.2 x * K n (Q.go z.1 z.2 x) with hP
  have near : ∀ n z z', P n z ≤ P n z' + 2 * (C * R) := fun n z z' => by
    have h3 := hC.alike (sp n) z.1 z.2 z'.1 z'.2
    have : 0 ≤ 1 / C * (2 * (C * R)) := by positivity
    simp only [hP]; linarith
  set b : ℕ → ℝ := fun n => ⨆ z, P n z with hb
  have bd : ∀ n, BddAbove (Set.range (P n)) := fun n => ⟨P n (g₀, Classical.arbitrary A) + 2 * (C * R), by rintro _ ⟨z, rfl⟩; exact near _ _ _⟩
  have up : ∀ n g, K (n + 1) g ≤ single Q u π n g + b n := fun n g => (short_up n g).trans (add_le_add le_rfl (le_ciSup (bd n) (g, pick Q u n g)))
  have grow : ∀ n g a, b (n + 1) ≤ b n + C * ∑ x, Q.c g a x * single Q u π n (Q.go g a x) := fun n g a => ciSup_le fun z => by
    have h3 : P (n + 1) z ≤ ∑ x, Q.c z.1 z.2 x * (single Q u π n (Q.go z.1 z.2 x) + b n) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (up _ _) (Q.nn _ _ _)
    simp only [mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul] at h3
    linarith [hC (single Q u π n) (single_nonneg n) z.1 z.2 g a]
  refine ⟨fun | 0, _ => 0 | n + 1, g => K (n + 1) g - b n - C * single Q u π n g, ⟨fun n g => ?_, fun n g => ?_, fun n g => ?_⟩⟩
  · cases n with
    | zero => have : 0 ≤ (C ^ 2 + 2 * C) * R := by positivity
              linarith
    | succ n =>
      have h3 : b n ≤ P n (g, π n g) + 2 * (C * R) := ciSup_le fun z => near _ _ _
      have h4 := short_own (Q := Q) (u := u) (π := π) n g
      have h5 := mul_le_mul_of_nonneg_left (hC.single_le (π := π) h1 h2 n g) (zero_le_one.trans C1)
      simp only [hP] at h3
      change -_ ≤ K (n + 1) g - b n - C * single Q u π n g
      linarith
  · cases n with
    | zero => exact le_rfl
    | succ n =>
      have h3 := le_mul_of_one_le_left (single_nonneg (Q := Q) (u := u) (π := π) n g) C1
      change K (n + 1) g - b n - C * single Q u π n g ≤ 0
      linarith [up n g]
  · cases n with
    | zero =>
      have z : ∀ g, short Q u π 0 g = 0 := fun g => by simp [short, plan, earn]
      have : b 0 = 0 := by simp only [hb, hP, hK, z, mul_zero, sum_const_zero, ciSup_const]
      change K 1 g + ∑ x, Q.c g (π 0 g) x * (0 - short Q u π 0 _) ≤ C * single Q u π 0 g + (K 1 g - b 0 - C * single Q u π 0 g)
      simp only [z, this, sub_zero, mul_zero, sum_const_zero]; linarith
    | succ n =>
      change K (n + 2) g + ∑ x, Q.c g (π (n + 1) g) x * (K (n + 1) (Q.go g (π (n + 1) g) x) - b n - C * single Q u π n (Q.go g (π (n + 1) g) x) - K (n + 1) (Q.go g (π (n + 1) g) x)) ≤ C * single Q u π (n + 1) g + (K (n + 2) g - b (n + 1) - C * single Q u π (n + 1) g)
      have e : ∑ x, Q.c g (π (n + 1) g) x * (K (n + 1) (Q.go g (π (n + 1) g) x) - b n - C * single Q u π n (Q.go g (π (n + 1) g) x) - K (n + 1) (Q.go g (π (n + 1) g) x)) = -b n - C * ∑ x, Q.c g (π (n + 1) g) x * single Q u π n (Q.go g (π (n + 1) g) x) := by
        rw [mul_sum, ← one_mul (-b n), ← Q.one g (π (n + 1) g), sum_mul, ← sum_sub_distrib]
        exact sum_congr rfl fun x _ => by ring
      rw [e]; linarith [grow n g (π (n + 1) g)]
end Mix

/-- **Asked at every place, no `C`**: if a single act betters `ε` at most wherever one may be, that is all it costs an act, but for the spreads. -/
theorem carries_all {ε D : ℝ} (hε : ∀ n g a, gain (body Q u) π n g a ≤ ε) (hp : ∀ n g g', plan Q u n g ≤ plan Q u n g' + D) (ho : ∀ n g g', earn (body Q u) π n g ≤ earn (body Q u) π n g' + D) : ∃ Φ, Carries Q u π (fun _ _ => ε) Φ (2 * D) := by
  rcases isEmpty_or_nonempty G with hG | hG
  · exact ⟨fun _ _ => 0, ⟨fun _ g => hG.elim g, fun _ g => hG.elim g, fun _ g => hG.elim g⟩⟩
  set K := short Q u π with hK
  have sp : ∀ n g g', K n g ≤ K n g' + 2 * D := fun n g g' => by simp only [hK, short]; linarith [hp n g g', ho n g' g]
  set b : ℕ → ℝ := fun n => ⨆ g, K n g
  have bd : ∀ n, BddAbove (Set.range (K n)) := fun n => ⟨K n (Classical.arbitrary G) + 2 * D, by rintro _ ⟨g, rfl⟩; exact sp _ _ _⟩
  refine ⟨fun n g => K n g - b n, ⟨fun n g => ?_, fun n g => sub_nonpos.2 (le_ciSup (bd n) g), fun n g => ?_⟩⟩
  · have : b n ≤ K n g + 2 * D := ciSup_le fun g' => sp _ _ _
    linarith
  · have h1 : b (n + 1) ≤ ε + b n := ciSup_le fun g => by
      refine (short_up n g).trans (add_le_add (sup'_le _ _ fun a _ => hε n g a) ?_)
      rw [← one_mul (b n), ← Q.one g (pick Q u n g), sum_mul]
      exact sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (le_ciSup (bd n) _) (Q.nn _ _ _)
    have e : ∑ x, Q.c g (π n g) x * (K n (Q.go g (π n g) x) - b n - short Q u π n (Q.go g (π n g) x)) = -b n := by
      rw [← one_mul (-b n), ← Q.one g (π n g), sum_mul]; exact sum_congr rfl fun x _ => by rw [hK]; ring
    rw [e]; linarith


/-! ### To be able to come back isn't enough -/

section Back
/-- Two places, and an act says where to go. -/
def pair : Map Bool Bool Unit := ⟨fun _ _ _ => 1, fun _ a _ => a, fun _ _ _ => zero_le_one, fun _ _ => by simp⟩

/-- Staying at `false` pays 1/2, staying at `true` pays 1, moving nothing. -/
noncomputable def pays (g a : Bool) : ℝ := if g then (if a then 1 else 0) else if a then 0 else 1 / 2

/-- **A way back from everywhere in one act, nothing left to better where one is, and half is lacking.** The agent always goes to `false`. It is told only there, and there no act betters anything, since after it the agent would go back. So `Near` can't stand in for `Mixed` in `joined`; it does where one is asked at every place (`everywhere`): at `true` an act betters 1/2. -/
theorem way_back : (∃ f, Near pair 1 f) ∧ (∀ n, single pair pays (fun _ _ => false) n false = 0) ∧ (∀ n : ℕ, ((n : ℝ) - 1) / 2 ≤ short pair pays (fun _ _ => false) (n + 1) false) ∧ ∀ n, gain (body pair pays) (fun _ _ => false) (n + 1) true true = 1 / 2 := by
  have lead : ∀ (g a : Bool) (F : Bool → ℝ), ∑ x, pair.c g a x * F (pair.go g a x) = F a := fun g a F => by simp [pair]
  have out : ∀ n : ℕ, earn (body pair pays) (fun _ _ => false) n false = n / 2 := fun n => by
    induction n with
    | zero => simp [earn]
    | succ n ih => rw [worth_succ, lead, ih]; simp [pays]; ring
  have ins : ∀ n : ℕ, earn (body pair pays) (fun _ _ => false) (n + 1) true = n / 2 := fun n => by rw [worth_succ, lead, out]; simp [pays]
  have stay : ∀ n : ℕ, (n : ℝ) ≤ plan pair pays n true := fun n => by
    induction n with
    | zero => simp [plan]
    | succ n ih => have h := plan_ge (Q := pair) pays n true true
                   rw [lead] at h; simp [pays] at h ⊢; linarith
  refine ⟨⟨fun g' g => if g = g' then 0 else 1, fun _ _ => by split_ifs <;> norm_num, fun _ _ => by split_ifs <;> norm_num, fun g' g h => ⟨g', by simp [pair, h]⟩⟩, fun n => le_antisymm (sup'_le _ _ fun a _ => ?_) (single_nonneg n false), fun n => ?_, fun n => ?_⟩
  · rw [gain_eq, lead, out]
    cases a
    · rw [out]; simp [pays]; linarith
    · cases n with
      | zero => simp [pays, earn]
      | succ n => rw [ins]; simp [pays]; linarith
  · have h := plan_ge (Q := pair) pays n false true
    have := stay n
    rw [lead] at h; rw [short, out]; simp [pays] at h ⊢; linarith
  · rw [gain_eq, lead, ins, ins]; simp [pays]; ring
end Back

/-! ### A life: what is known changes only now and then -/

/-- **The agent.** It acts by the held memory, the place and the acts left. How `act` came about isn't asked; it need not be the plan. -/
def does (act : M → ℕ → G → A) : ℕ → G × M × M → A := fun n h => act h.2.2 n h.1

/-- The chance that the next act changes what is held. -/
noncomputable def turns (W : World Q O) (I : Mind G A M) (σ : ℕ → G × M × M → A) (n : ℕ) (h : G × M × M) : ℝ := by
  classical exact ∑ o, W.p h.1 (σ n h) o * if I.old h.2.2 (I.write h.2.1 h.1 (σ n h) (W.pay h.1 (σ n h) o)) then 1 else 0

section Loss
variable {W : World Q O} {I : Mind G A M} {N : ℕ} {g₀ : G} {D V R : ℝ} {μ₀ : M} {own bad : ℕ → G × M × M → ℝ} {F : M → Prop} {act : M → ℕ → G → A} {e : M → ℕ → G → ℝ}

lemma turns_nonneg (σ : ℕ → G × M × M → A) (n h) : 0 ≤ turns W I σ n h := by
  classical exact sum_nonneg fun o _ => mul_nonneg (W.nn _ _ _) (by split_ifs <;> norm_num)

lemma life_succ (σ : ℕ → G × M × M → A) (n h) : earn (W.life I) σ (n + 1) h = W.r h.1 (σ n h) + ∑ o, W.p h.1 (σ n h) o * earn (W.life I) σ n ((W.life I).next h (σ n h) o) := by
  rw [earn, World.r, ← sum_add_distrib]; exact sum_congr rfl fun o _ => mul_add _ _ _

/-- `HeldPlan.apart`, for any agent. -/
lemma at_worst (hR : ∀ g a g' a', W.r g a ≤ W.r g' a' + R) (σ : ℕ → G × M × M → A) (n g h) : plan Q W.r n g - earn (W.life I) σ n h ≤ n * R := by
  classical
  have most : ∀ n g, ∀ s, (∀ g a, W.r g a ≤ s) → plan Q W.r n g ≤ n * s := fun n => by
    induction n with
    | zero => simp [plan]
    | succ n ih =>
      intro g s hs
      rw [plan_pick]
      have h1 : ∑ x, Q.c g (pick Q W.r n g) x * plan Q W.r n (Q.go g (pick Q W.r n g) x) ≤ ∑ x, Q.c g (pick Q W.r n g) x * (n * s) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih _ s hs) (Q.nn _ _ _)
      rw [← sum_mul, Q.one, one_mul] at h1
      push_cast; linarith [hs g (pick Q W.r n g)]
  have least : ∀ n h, ∀ s, (∀ g a, s ≤ W.r g a) → n * s ≤ earn (W.life I) σ n h := fun n => by
    induction n with
    | zero => simp [earn]
    | succ n ih =>
      intro h s hs
      rw [life_succ]
      have h1 : ∑ o, W.p h.1 (σ n h) o * (n * s) ≤ ∑ o, W.p h.1 (σ n h) o * earn (W.life I) σ n ((W.life I).next h (σ n h) o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _ s hs) (W.nn _ _ _)
      rw [← sum_mul, W.one, one_mul] at h1
      push_cast; linarith [hs h.1 (σ n h)]
  have a₀ := Classical.arbitrary A
  have hbd : BddBelow (Set.range fun z : G × A => W.r z.1 z.2) := ⟨W.r g a₀ - R, by rintro _ ⟨z, rfl⟩; have := hR g a₀ z.1 z.2; simp only; linarith⟩
  have : Nonempty (G × A) := ⟨(g, a₀)⟩
  set s := ⨅ z : G × A, W.r z.1 z.2
  have e2 := least n h s fun g a => ciInf_le hbd (g, a)
  have e3 := most n g (s + R) fun g a => by
    have : W.r g a - R ≤ s := le_ciInf fun z => by linarith [hR g a z.1 z.2]
    linarith
  linarith

/-- **`HeldPlan.held` for an agent that isn't at its best.** As there, and beside it `e` at the own places by the measure held there, and once more for each change the reserve `V`. -/
theorem held_near (hD : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → Wide Q N g₀ (I.hope h.2.2) D) (hr : Wide Q N g₀ W.r D) (hR : ∀ g a g' a', W.r g a ≤ W.r g' a' + R) (hF : ∀ μ, F μ → ∀ g a, W.r g a ≤ I.hope μ g a) (h0 : F μ₀)
    (hown : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) (n + 1) h → 0 ≤ own n h ∧ (F h.2.2 → I.hope h.2.2 h.1 (does act n h) - W.r h.1 (does act n h) ≤ own n h))
    (b0 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ bad n h) (b1 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → ¬ F h.2.1 → 1 ≤ bad n h)
    (b2 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) (n + 1) h → ∑ o, W.p h.1 (does act n h) o * bad n ((W.life I).next h (does act n h) o) ≤ bad (n + 1) h)
    (e0 : ∀ μ n g, 0 ≤ e μ n g) (cost : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → ∃ Φ, Carries Q (I.hope h.2.2) (act h.2.2) (e h.2.2) Φ V)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life I) (does act) N (g₀, μ₀, μ₀) ≤ toll (W.life I) (does act) own N (g₀, μ₀, μ₀) + toll (W.life I) (does act) (fun n h => e h.2.2 n h.1) N (g₀, μ₀, μ₀) +
      (2 * D + V) * (toll (W.life I) (does act) (turns W I (does act)) N (g₀, μ₀, μ₀) + 1) + N * R * bad N (g₀, μ₀, μ₀) := by
  classical
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  have hR0 : 0 ≤ R := by have := hR g₀ (Classical.arbitrary A) g₀ (Classical.arbitrary A); linarith
  have hV0 : 0 ≤ V := by obtain ⟨Φ, hΦ⟩ := cost N _ .start; linarith [hΦ.low 0 g₀, hΦ.high 0 g₀]
  set π := does (G := G) act with hπ
  set S := toll (W.life I) π (fun n h => e h.2.2 n h.1) with hS
  have t0 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ toll (W.life I) π own n h := HeldPlan.toll_nonneg fun n h hh => (hown n h hh).1
  have t1 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ toll (W.life I) π (turns W I π) n h := HeldPlan.toll_nonneg fun n h _ => turns_nonneg π n h
  have t2 : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → 0 ≤ S n h := HeldPlan.toll_nonneg fun n h _ => e0 _ _ _
  have main : ∀ n h, Some (W.life I) N (g₀, μ₀, μ₀) n h → n ≤ N → F h.2.2 → ∀ Φ, Carries Q (I.hope h.2.2) (act h.2.2) (e h.2.2) Φ V → ∀ c, (∀ n' g', n' ≤ n → Can Q N g₀ n' g' → plan Q (I.hope h.2.2) n' g' - plan Q W.r n' g' ≤ c) →
      plan Q (I.hope h.2.2) n h.1 - earn (W.life I) π n h ≤ c + (Φ n h.1 + V) + toll (W.life I) π own n h + S n h + (2 * D + V) * toll (W.life I) π (turns W I π) n h + N * R * bad n h := by
    intro n
    induction n with
    | zero =>
      intro h hh _ _ Φ hΦ c hc
      have h1 := hc 0 h.1 le_rfl (some_can hh)
      have h2 := mul_nonneg (mul_nonneg (Nat.cast_nonneg N) hR0) (b0 0 h hh)
      have h3 := hΦ.low 0 h.1
      simp only [plan, earn, toll, hS] at h1 ⊢; linarith
    | succ n ih =>
      intro h hh hn hv Φ hΦ c hc
      set a := π n h with ha
      set ν := h.2.2 with hν
      have step : ∀ o, W.p h.1 a o * (plan Q (I.hope ν) n (W.come h.1 a o) - earn (W.life I) π n ((W.life I).next h a o)) ≤
          W.p h.1 a o * (c + V + Φ n (W.come h.1 a o) + toll (W.life I) π own n ((W.life I).next h a o) + S n ((W.life I).next h a o) + (2 * D + V) * toll (W.life I) π (turns W I π) n ((W.life I).next h a o) + N * R * bad n ((W.life I).next h a o)
            + (2 * D + V) * if I.old ν (I.write h.2.1 h.1 a (W.pay h.1 a o)) then 1 else 0) := fun o => by
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        refine mul_le_mul_of_nonneg_left ?_ e.le
        have hs : Some (W.life I) N (g₀, μ₀, μ₀) n ((W.life I).next h a o) := hh.next trivial e
        have hcan : Can Q N g₀ n (W.come h.1 a o) := some_can hs
        have hc' := hc n _ (Nat.le_succ n) hcan
        by_cases ho : I.old ν (I.write h.2.1 h.1 a (W.pay h.1 a o))
        · rw [ite_eq_left ho, mul_one]
          set h' := (W.life I).next h a o with hh'
          have eν : h'.2.2 = h'.2.1 := by rw [hh']; exact ite_eq_left ho
          have eg : h'.1 = W.come h.1 a o := rfl
          have low := hΦ.low n (W.come h.1 a o)
          by_cases hv' : F h'.2.2
          · obtain ⟨Ψ, hΨ⟩ := cost n h' hs
            have h1 := ih h' hs (by omega) hv' Ψ hΨ (plan Q (I.hope h'.2.2) n h'.1 - plan Q W.r n h'.1 + 2 * D) (fun n' g' hn' hg' => by
              obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le hn'
              exact too_much (hF _ hv') (hD _ _ hs) hr hg' j _ hcan)
            have h2 := hΨ.high n h'.1
            rw [eg] at h1 h2; linarith
          · have h1 := at_worst (I := I) hR π n (W.come h.1 a o) h'
            have h2 := b1 n h' hs (by rwa [← eν])
            have h3 : (n : ℝ) * R ≤ N * R := mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : n ≤ N)) hR0
            have h4 := mul_le_mul_of_nonneg_left h2 (mul_nonneg (Nat.cast_nonneg (α := ℝ) N) hR0)
            have h5 := mul_nonneg (by linarith : 0 ≤ 2 * D + V) (t1 n h' hs)
            linarith [t0 n h' hs, t2 n h' hs]
        · rw [ite_eq_right ho, mul_zero, add_zero]
          have eν : ((W.life I).next h a o).2.2 = ν := ite_eq_right ho
          have h1 := ih _ hs (by omega) (by rw [eν]; exact hv) Φ (by rw [eν]; exact hΦ) c (fun n' g' hn' hg' => by rw [eν]; exact hc n' g' (by omega) hg')
          rw [eν] at h1
          change _ ≤ c + (Φ n (W.come h.1 a o) + V) + _ + _ + _ + _ at h1
          have h2 : ((W.life I).next h a o).1 = W.come h.1 a o := rfl
          rw [h2] at h1; linarith
      have s1 := sum_le_sum fun o (_ : o ∈ univ) => step o
      simp only [mul_sub, mul_add, sum_add_distrib, sum_sub_distrib, ← sum_mul, W.one, one_mul] at s1
      have e1 := hΦ.step n h.1
      simp only [short, mul_sub, sum_sub_distrib] at e1
      rw [worth_succ, ← W.moves, ← W.moves, ← W.moves] at e1
      have e2 := (hown n h hh).2 hv
      have e3 := mul_le_mul_of_nonneg_left (b2 n h hh) (mul_nonneg (Nat.cast_nonneg (α := ℝ) N) hR0)
      have m1 : ∀ (y : ℝ) (F : O → ℝ), ∑ o, W.p h.1 a o * (y * F o) = y * ∑ o, W.p h.1 a o * F o := fun y F => by rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
      rw [m1 (2 * D + V), m1 (N * R), m1 (2 * D + V)] at s1
      rw [life_succ, toll, hS, toll, toll]
      change _ ≤ c + (Φ (n + 1) h.1 + V) + (own n h + ∑ o, W.p h.1 a o * toll (W.life I) π own n ((W.life I).next h a o)) + (e ν n h.1 + ∑ o, W.p h.1 a o * S n ((W.life I).next h a o)) + (2 * D + V) * (∑ o, W.p h.1 a o * (if I.old ν (I.write h.2.1 h.1 a (W.pay h.1 a o)) then 1 else 0) + ∑ o, W.p h.1 a o * toll (W.life I) π (turns W I π) n ((W.life I).next h a o)) + _
      have ea : act ν n h.1 = a := rfl
      rw [ea] at e1
      linarith
  obtain ⟨Φ, hΦ⟩ := cost N _ .start
  have h1 := main N (g₀, μ₀, μ₀) .start le_rfl h0 Φ hΦ (plan Q (I.hope μ₀) N g₀ - plan Q W.r N g₀ + 2 * D) (fun n' g' hn' hg' => by
    obtain ⟨j, hj⟩ := Nat.exists_eq_add_of_le hn'
    have := too_much (hF _ h0) (hD _ _ .start) hr hg' j g₀ (hj ▸ .start)
    rwa [← hj] at this)
  have h2 := C.top σ N x₀
  have h3 := hΦ.high N g₀
  rw [hx] at h2
  simp only at h1; linarith
end Loss

/-! ### The filter -/

section Filter
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B D V lo R E C ε : ℝ} {N : ℕ} {g₀ : G} {act : Matrix k k ℝ × (k → ℝ) → ℕ → G → A} {e : Matrix k k ℝ × (k → ℝ) → ℕ → G → ℝ}

/-- `HeldPlan.chancy` for any agent that acts by the held filter. The proof is the one there: what the doubts add up to, and how often the coverage halves, hold whatever the acts are. -/
theorem filtered [Nonempty k] (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    (hD : ∀ n h, Some (W.life (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) n h → Wide Q N g₀ ((filter φ v ζ E lo R).hope h.2.2) D) (hr : Wide Q N g₀ W.r D)
    (e0 : ∀ μ n g, 0 ≤ e μ n g) (cost : ∀ n h, Some (W.life (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) n h → ∃ Φ, Carries Q ((filter φ v ζ E lo R).hope h.2.2) (act h.2.2) (e h.2.2) Φ V)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (filter φ v ζ E lo R)) (does act) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(2 * E) * (√B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2)))) + 2 * N * ζ + (2 * D + V) * (nats k B v N / Real.log 2 + 1) +
        toll (W.life (filter φ v ζ E lo R)) (does act) (fun n h => e h.2.2 n h.1) N (g₀, (1, 0), (1, 0)) + R := by
  classical
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  have hD0 : 0 ≤ D := by have := hr N g₀ g₀ .start .start; linarith
  have hV0 : 0 ≤ V := by obtain ⟨Φ, hΦ⟩ := cost N _ .start; linarith [hΦ.low 0 g₀, hΦ.high 0 g₀]
  set I := filter φ v ζ E lo R with hI
  set π := does (G := G) act with hπ
  have Mm : Memory (W.life I) (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N (g₀, (1, 0), (1, 0)) (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) := filter_memory W φ v ζ E lo R N g₀ _ rfl
  have hpr : ∀ n h a, price (W.life I) (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads (W.life I) (fun _ _ => 0) (fun _ h a => -φ h.1 a) N (g₀, (1, 0), (1, 0)) w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : Matrix k k ℝ × (k → ℝ) → Prop := fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have key := held_near (act := act) (e := e) (Q := Q) (W := W) (I := I) (R := R) (own := fun n h => 2 * √(2 * E) * √(-φ h.1 (π n h) ⬝ᵥ h.2.1.1 *ᵥ -φ h.1 (π n h)) + 2 * ζ) (bad := fun n h => 1 / N * Real.exp (st n h)) (F := F) hD hr (fun g a g' a' => by linarith [hhi g a, hlo g' a'])
    (fun μ hμ g a => by
      have h1 := (abs_le.1 (two μ hμ g a)).1
      have h2 := (abs_le.1 (hr' g a)).2
      rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith))
    ⟨.one, by
      have h1 : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
      simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans h1⟩
    (fun n h hh => by
      refine ⟨by positivity, fun hFν => ?_⟩
      obtain ⟨i1, i2, i3, i4, i5⟩ := held_width hv hh
      have h1 := (abs_le.1 (two _ hFν h.1 (π n h))).2
      have h2 := (abs_le.1 (hr' h.1 (π n h))).1
      have h3 : √E * √(φ h.1 (π n h) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (π n h)) ≤ √(2 * E) * √(-φ h.1 (π n h) ⬝ᵥ h.2.1.1 *ᵥ -φ h.1 (π n h)) := by
        rw [← Real.sqrt_mul hE0, ← Real.sqrt_mul (by linarith), mulVec_neg, neg_dotProduct_neg]
        refine Real.sqrt_le_sqrt ?_
        have h4 := i3 (φ h.1 (π n h))
        have h5 := mul_le_mul_of_nonneg_left i5 (Gaussian.form_nonneg i2 (φ h.1 (π n h)))
        have h6 : φ h.1 (π n h) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (π n h) ≤ 2 * (φ h.1 (π n h) ⬝ᵥ h.2.1.1 *ᵥ φ h.1 (π n h)) := le_of_mul_le_mul_right (by linarith) i2.det_pos
        have := mul_le_mul_of_nonneg_left h6 hE0; linarith
      rw [dotProduct_sub] at h1; exact cut_sub (hlo _ _) (by linarith) (by positivity))
    (fun n h _ => by positivity)
    (fun n h hh hn => by
      have hP := (held_width hv hh).2.1
      have h1 : E < Belief.energy h.2.1.1 h.2.1.2 w := not_le.1 fun hle => hn ⟨hP, hle⟩
      have h2 := Mm.nats_le hv hB0 Rd.key hh
      have h3 : 4 * Y ^ 2 / v * st n h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
        rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
      have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
      have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
      have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
      have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st n h) (by positivity)
      have h8 := Real.exp_le_exp.2 h7
      rw [Real.exp_log hN'] at h8
      rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8)
    (fun n h hh => by
      have h1 := stake_step Mm hv hY hζ Rd hh (π n h)
      have e1 : ∑ o, W.p h.1 (π n h) o * (1 / N * Real.exp (st n ((W.life I).next h (π n h) o))) = 1 / N * ∑ o, W.p h.1 (π n h) o * Real.exp (st n ((W.life I).next h (π n h) o)) := by
        rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
      rw [e1]; exact mul_le_mul_of_nonneg_left h1 (by positivity)) e0 cost C σ hx
  have h1 := Mm.widths (π := π) hv hB0 Rd.key
  have ch : ∀ n h, Some (W.life I) N (g₀, (1, 0), (1, 0)) n h → toll (W.life I) π (fun n h => Real.log 2 * turns W I π n h) n h ≤ nats k B v N + Real.log h.2.2.1.det := by
    intro n
    induction n with
    | zero =>
      intro h hh
      have i := held_width hv hh
      have := Mm.nats_le hv hB0 Rd.key hh
      have := Real.log_le_log i.2.1.det_pos i.2.2.2.1
      rw [toll]; linarith
    | succ n ih =>
      intro h hh
      have i := held_width hv hh
      rw [toll, turns, mul_sum, ← sum_add_distrib, ← one_mean (L := W.life I) h (π n h) (nats k B v N + _)]
      refine sum_le_sum fun o _ => ?_
      rcases (W.nn h.1 (π n h) o).eq_or_lt with e | e
      · have e' : (W.life I).p h (π n h) o = 0 := e.symm
        rw [e']; change Real.log 2 * (W.p h.1 (π n h) o * _) + _ ≤ _; rw [← e]; simp
      · have hs := hh.next (a := π n h) (o := o) trivial e
        have h2 := ih _ hs
        have i' := held_width hv hs
        change Real.log 2 * (W.p h.1 (π n h) o * _) + W.p h.1 (π n h) o * _ ≤ W.p h.1 (π n h) o * _
        rw [mul_left_comm, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ e.le
        by_cases ho : I.old h.2.2 (I.write h.2.1 h.1 (π n h) (W.pay h.1 (π n h) o))
        · have e2 : ((W.life I).next h (π n h) o).2.2 = I.write h.2.1 h.1 (π n h) (W.pay h.1 (π n h) o) := ite_eq_left ho
          rw [e2] at h2 i'
          have h3 := Real.log_lt_log (mul_pos two_pos i'.1.det_pos) ho
          rw [Real.log_mul two_ne_zero i'.1.det_pos.ne'] at h3
          rw [ite_eq_left ho]; linarith
        · have e2 : ((W.life I).next h (π n h) o).2.2 = h.2.2 := ite_eq_right ho
          rw [e2] at h2
          rw [ite_eq_right ho]; linarith
  have h2 := ch N _ .start
  rw [toll_mul, Matrix.det_one, Real.log_one, add_zero, ← le_div_iff₀' hl2] at h2
  have h3 : 1 / (N : ℝ) * Real.exp (st N (g₀, (1, 0), (1, 0))) ≤ 1 / N := mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (by
    simp only [hst, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)))
  have hR0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have h4 := mul_le_mul_of_nonneg_left h3 (mul_nonneg hN'.le hR0)
  rw [show (N : ℝ) * R * (1 / N) = R by field_simp] at h4
  rw [toll_add, toll_const, toll_mul] at key
  have h5 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * √(2 * E))
  have h6 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 2 * D + V)
  linarith

/-- **The two joined.** One life, pay unknown and linear, moves known. The agent acts by what it knew when that last changed. While that stands still, `left` is what single acts still better, by pay plus doubt, at the places it comes to. Against any agent at all, on any record, told the world or not. -/
theorem joined [Nonempty k] (hC : Mixed Q C) (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {H : Type*} {L : Life H A O} {b : H → G} (K : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (filter φ v ζ E lo R)) (does act) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(2 * E) * (√B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2)))) + 2 * N * ζ + (C ^ 2 + 4 * C) * R * (nats k B v N / Real.log 2 + 1) +
        C * toll (W.life (filter φ v ζ E lo R)) (does act) (fun n h => single Q ((filter φ v ζ E lo R).hope h.2.2) (act h.2.2) n h.1) N (g₀, (1, 0), (1, 0)) + R := by
  have R0 : 0 ≤ R := by have := hlo g₀ (Classical.arbitrary A); have := hhi g₀ (Classical.arbitrary A); linarith
  have low : ∀ μ g a, lo ≤ (filter φ v ζ E lo R).hope μ g a := fun _ _ _ => cut_low _ _ _
  have top : ∀ μ g a, (filter φ v ζ E lo R).hope μ g a ≤ lo + R := fun _ _ _ => cut_top R0 _
  have key := filtered (act := act) (e := fun μ n g => C * single Q ((filter φ v ζ E lo R).hope μ) (act μ) n g) (D := C * R) (V := (C ^ 2 + 2 * C) * R) hv hY hζ hN hB0 hr' hc hS hB hE hlo hhi
    (fun _ h _ n g g' _ _ => hC.plan_spread (low h.2.2) (top h.2.2) n g g') (fun n g g' _ _ => hC.plan_spread hlo hhi n g g') (fun μ n g => mul_nonneg (zero_le_one.trans (hC.one g₀)) (single_nonneg n g))
    (fun _ h _ => hC.carries (low h.2.2) (top h.2.2)) K σ hx
  rw [toll_mul] at key
  linarith

/-- **Asked everywhere.** As `joined` with no `C`: what single acts better by pay plus doubt is `ε` at most at every place there is, met or not, for each memory held; and by neither the plans nor the own acts are two places more than `D` apart. -/
theorem everywhere [Nonempty k] (hv : 0 < v) (hY : 0 < Y) (hζ : 0 ≤ ζ) (hN : 0 < N) (hB0 : 0 ≤ B) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hr : ∀ n g g', plan Q W.r n g ≤ plan Q W.r n g' + D) (hε0 : 0 ≤ ε)
    (all : ∀ n h, Some (W.life (filter φ v ζ E lo R)) N (g₀, (1, 0), (1, 0)) n h → (∀ n g a, gain (body Q ((filter φ v ζ E lo R).hope h.2.2)) (act h.2.2) n g a ≤ ε) ∧
      (∀ n g g', plan Q ((filter φ v ζ E lo R).hope h.2.2) n g ≤ plan Q ((filter φ v ζ E lo R).hope h.2.2) n g' + D) ∧ ∀ n g g', earn (body Q ((filter φ v ζ E lo R).hope h.2.2)) (act h.2.2) n g ≤ earn (body Q ((filter φ v ζ E lo R).hope h.2.2)) (act h.2.2) n g' + D)
    {H : Type*} {L : Life H A O} {b : H → G} (K : Over W L b) (σ : ℕ → H → A) {x₀ : H} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (W.life (filter φ v ζ E lo R)) (does act) N (g₀, (1, 0), (1, 0)) ≤
      2 * √(2 * E) * (√B * (nats k B v N / Real.log 2) + √(N * (v * (nats k B v N / Real.log 2)))) + 2 * N * ζ + 4 * D * (nats k B v N / Real.log 2 + 1) + N * ε + R := by
  have key := filtered (act := act) (e := fun _ _ _ => ε) (D := D) (V := 2 * D) hv hY hζ hN hB0 hr' hc hS hB hE hlo hhi
    (fun n h hh m g g' _ _ => (all n h hh).2.1 m g g') (fun n g g' _ _ => hr n g g') (fun _ _ _ => hε0)
    (fun n h hh => carries_all (all n h hh).1 (all n h hh).2.1 (all n h hh).2.2) K σ hx
  rw [toll_const] at key
  linarith
end Filter

end Between
end Bamdp

#print axioms Bamdp.Between.one_place
#print axioms Bamdp.Between.Mixed.carries
#print axioms Bamdp.Between.carries_all
#print axioms Bamdp.Between.way_back
#print axioms Bamdp.Between.held_near
#print axioms Bamdp.Between.filtered
#print axioms Bamdp.Between.joined
#print axioms Bamdp.Between.everywhere
