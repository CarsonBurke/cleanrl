import BamdpNearBestMoves

/-!
# One price for not knowing, from certainty alone to asking

The body is that of `BamdpNearBestMoves` (`x' = x + a + kick`, hidden target `v`, pay `± Y`), but each circle `i` has a kick `δ i ≥ 0` of its own, and an act may draw lots that are seen (`life`). There were two rules before: live by the mean where the body is kicked, ask first where it isn't. Here is one.

**The equation** (`owe`, `U`), over coverage alone, one for each circle:

    U 0 P = 0,   U (n + 1) P = cares n · Y² / P + min over 0 ≤ b ≤ 1 / m of (toil n · b + U n (P + b + δ²)),   from P = 2 m Y².

`b` is the square of a stray, `cares` and `toil` are what a wrong mean and a stray cost with `n` acts to go.

**For any body** (`owe`): `f n ≥ 0` stands for `δ²`, whatever covers a direction for nothing with `n` acts to go, and may differ from act to act.
* `least`: if an agent's loss `B` is at least `κ` of what `run` has from coverage `P + a B` on (paid for, or for nothing), then `owe ≤ ((p + w r / (P s)) a + 1 / κ) B + w r / P`. No agent, no body, only numbers. `floor` here comes by it, and so does one for the gait, from `BamdpGait.floor` (`BamdpOnePriceGait`).
* `most`: any agent that strays as `owe` says, whose misses grow by no more than `K r` times what its coverage does, loses at most `K · owe`. `near_loss` comes by it. It asks for coverage that is known beforehand.
* `price`, `no_stray`, `owe_buy`, `owe_ge` hold for any `f`; `size`, `stop` and `run_log` for one that is the same at every act.

**For this body.**
* `lacks_on`: against who is told `v` any agent loses exactly a sum of squares, circle by circle, with lots and unequal kicks too.
* `one_objective`: **the agent `near` does best by one objective** (`worth`): the pay and what follows, as if the mean were true, less `2 Σ U` at the coverage the act leaves. Both where it goes and how far it strays come out of that.
* `floor`: **any agent loses at least `Σ U / times c` in the mean over the prior**, Bayes too, `times c = (1 + c) (55 + 15 c) / 6`. One factor for all `δ ≥ 0`, `N` and `m`. `circle_owes` has it for each circle by itself.
* `near_loss`: `near` loses at most `5 / 2 · Σ U`, in every world. `ratio`: so it is within `5 / 2 · times c` of any agent, 30.6 for `c = 1 / 4`. No `(L / δ)²`, nothing added.
* `U_size`, `run_log`: `U ≍ 1 / m + (Y² / δ²) log (1 + N δ² / Q)`, and `≍ 1 / m + N Y² / Q` for `δ = 0`. `Q` is `stop`: `min (Y √N) (Y² / δ²)`, or `2 m Y²` if that is more.
* `quiet`, `quiet_start`: **certainty alone comes out by itself**. The stray is exactly 0 for every `N` where `δ² > (1 + c) / (2 m)`, in any life with `(1 + c) N < (2 m Y)²`, and from `P² > (1 + c) N Y²` on. `price`: what coverage is worth is at most `edge`.

**What had to be changed in the equation as first put** (`b ≥ 0` without a bound, any `P`). Unbounded, all coverage is bought in one act, which no box allows; so a stray is no longer than the radius of a circle. And the start is `2 m Y²`, what the prior is worth, which also bounds the first loss. Neither the cut of the mean nor strays that move the next place through `c` change more than the factor. The size `min (Y √N) ((Y² / δ²) log N)` is too large for `δ²` a little above `Y / √N`: there the log is of `N δ⁴ / Y²`.

**What the price is worth.** It isn't a push that fades. The cheapest is to stray in full at once and then not at all, so the equation says how long to ask, for each circle, and the answer may be "not at all". In size it gains nothing over a rule by hand that asks until `stop` and then lives by its mean: the upper half of `size` is proved by that very rule, and in numbers it is within 1.2 of `U`. Over the better of "never" and "until `Y √N`" it can gain a factor of order `log N / log log N` at most (by hand, not shown), and in numbers 1.28 at `N = 10⁶` and 1.44 at `10⁷`. What is gained is one rule with one proof for all kicks, and no switch.

**Held against what would make it empty.** The prior is the same for all `N`. With the guess held at 0 one loses `~ N / 2`. `C = 1 / 2`, `c = 1 / 4`, kicks `ρ / √m`, the least box `Room` allows and `Y` for it (job 47913; 200 and 24 lives, one error of the mean). "never": the equation with no strays, over `U`. `U` is computed as the best of all "in full first, then nought", which is the least by hand but for the last few acts, where `quiet` has nought.

      d    N     ρ     Y      strays   floor   proved   drawn              guess 0   never
      2    10⁴   0     25.6   731      177     5400     4400 ± 150         5000      1.15
      2    10⁴   0.1   27.8   631      181     5500     4500 ± 170         5000      1.09
      2    10⁴   0.3   32.5   143      169     5200     4200 ± 150         5000      1.00
      2    10⁴   1     51.4   0        115     3500     2900 ± 120         5000      1
      10   10⁴   all   as above   0    ~200    6000 +   4900 to 5000       5000      1
      2    10⁶   0     25.6   19700    2500    76000    64000 ± 8000       500000    8.18
      2    10⁶   0.1   27.8   16700    2400    74000    65000 ± 6000       500000    2.62
      2    10⁶   0.3   32.5   4900     1570    48000    32000 ± 5000       500000    1.15
      2    10⁶   1     51.4   0        570     17000    13000 ± 2000       500000    1
      10   10⁶   0     25.6   69500    11000   336000   260000 ± 11000     500000    1.86
      10   10⁶   0.1   27.8   67300    11400   349000   277000 ± 14000     500000    1.59
      10   10⁶   0.3   32.5   39200    10600   325000   254000 ± 14000     500000    1.12
      10   10⁶   1     51.4   0        5800    177000   139000 ± 8000      500000    1

  At `N = 10⁴` it says next to nothing: the proved loss is above guess 0 but at `d = 2`, `ρ = 1`. Drawn, `near` is 20 to 27 above the floor in all rows, so most of the 30.6 is there; whether the floor or `near` is to blame isn't known.

What it does not say.
* **`U` is right from the start of a life only.** Coverage here counts an agent's own lots and the kicks. One that has asked by turns without lots knows `v` well, and `U` still charges it as if it didn't (`δ = 0`). `BamdpLinearBody` reads coverage off the belief.
* **`floor` is beside `tells`**, which who is told reaches only in a box with room for the best act; `Room` has it. In a tighter box the floor holds, but beside more than can be had.
* `one_objective` needs its set: a stray in only the first direction of a circle is worth more by the same `worth`, by `toil · pick` (`one_side` in `review/untilwrong/UntilWrongPrice.lean`), since that reads coverage off the first direction and charges for both. `BamdpLinearBody.one_objective` does without.
* "Free" is said of the loss only. Kicks cost pay, for who is told too: `(1 + pull) / 2 · δ²` a direction and act, so at least `δ² / 2` (`worn`; `told_kicked` in `review/untilwrong/UntilWrongFree.lean`). All losses here are beside who is told in the same kicked body, so rows with different `ρ` don't compare as pay.
* The price is by circle, not by direction: the prior hides one angle a circle, and both its directions are kicked alike. `one_objective` is over acts that stray alike in both and no farther than the radius.
* The strays are lots, a fair sign for each direction, and on the record. The write needs them: it goes along the stray and the kick, no matrix. Strays that alternate aren't treated.
* The lower bound is had for the gait too, the upper one isn't: `most` still needs an agent there, with a write and a swing it can count on beforehand.
* How long to ask is fixed before the life starts, since coverage doesn't hang on what is seen. That is the body's doing: the pay is linear in `v` and the noise bounded alike everywhere.
* It is told `N`, `c`, `C`, `δ`, `m`, `Y` and `|v|`. Moves are known. `U` is solved backwards from `N`, a table over `P`.
* `Y` bounds the pay in the whole box (`fits`) and stands for the noise, so early losses are large.
* The factor grows as `(1 + c)²`.

Sources. The floor joins two worlds as `NearBestMoves.one_circle` does, but counts what each act shows. That an act shows only what the kick shows and what was paid for is also in `review/untilwrong/UntilWrongFree.lean` (`act_floor`), found there first in Lean; here the strays are kept with `har` and the box edge goes by what `Y` must be (`box_le`). Known, from memory and not looked up: ask first and then earn has `√N` in linear bandits (Rusmevichientong, Tsitsiklis 2010), and in linear-quadratic control certainty with fading noise has it (Simchowitz, Foster 2020). `run` with a log is the usual sum. I didn't search for the equation.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OnePrice
open Ladder LossyMemory Account HeldPlan NearBest NearBestMoves

/-! ### The equation over coverage -/

section Owe
variable {q w : ℕ → ℝ} {f : ℕ → ℝ} {r s : ℝ}

/-- What is lost on a direction that is covered by `P` now, if no one ever strays. -/
noncomputable def run (w : ℕ → ℝ) (r : ℝ) (f : ℕ → ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n + 1, P => w n * (r / P) + run w r f n (P + f n)

/-- What a little more coverage would save of that. -/
noncomputable def edge (w : ℕ → ℝ) (r : ℝ) (f : ℕ → ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n + 1, P => w n * (r / P ^ 2) + edge w r f n (P + f n)

/-- **The equation.** With `n` acts to go and coverage `P`: what the mean has wrong now, and the best of paying for a stray of square `b` that adds to the coverage. `f n` comes anyhow: from kicks, or from a life that swings by itself. -/
noncomputable def owe (q w : ℕ → ℝ) (r : ℝ) (f : ℕ → ℝ) (s : ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n + 1, P => w n * (r / P) + ⨅ b : Set.Icc 0 s, (q n * b.1 + owe q w r f s n (P + b.1 + f n))

variable (hq : ∀ n, 0 ≤ q n) (hw : ∀ n, 0 ≤ w n) (hr : 0 ≤ r) (hD : ∀ n, 0 ≤ f n) (hs : 0 ≤ s)

include hw hr hD in
lemma run_nonneg : ∀ n {P : ℝ}, 0 < P → 0 ≤ run w r f n P
  | 0, _, _ => le_rfl
  | n + 1, P, hP => add_nonneg (mul_nonneg (hw n) (by positivity)) (run_nonneg n (by linarith [hD n]))

include hw hr hD in
lemma run_anti : ∀ n {P P' : ℝ}, 0 < P → P ≤ P' → run w r f n P' ≤ run w r f n P
  | 0, _, _, _, _ => le_rfl
  | n + 1, P, P', hP, h => add_le_add (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hr hP h) (hw n)) (run_anti n (by linarith [hD n]) (by linarith [hD n]))

include hw hr hD in
lemma edge_nonneg : ∀ n {P : ℝ}, 0 < P → 0 ≤ edge w r f n P
  | 0, _, _ => le_rfl
  | n + 1, P, hP => add_nonneg (mul_nonneg (hw n) (by positivity)) (edge_nonneg n (by linarith [hD n]))

include hw hr hD in
lemma edge_anti : ∀ n {P P' : ℝ}, 0 < P → P ≤ P' → edge w r f n P' ≤ edge w r f n P
  | 0, _, _, _, _ => le_rfl
  | n + 1, P, P', hP, h => add_le_add (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hr (by positivity) (pow_le_pow_left₀ hP.le h 2)) (hw n)) (edge_anti n (by linarith [hD n]) (by linarith [hD n]))

include hq hw hr hD in
lemma owe_nonneg : ∀ n {P : ℝ}, 0 < P → 0 ≤ owe q w r f s n P
  | 0, _, _ => le_rfl
  | n + 1, P, hP => add_nonneg (mul_nonneg (hw n) (by positivity)) (Real.iInf_nonneg fun b => add_nonneg (mul_nonneg (hq n) b.2.1) (owe_nonneg n (by linarith [hD n, b.2.1])))

include hq hw hr hD in
lemma owe_le (n) {P b : ℝ} (hP : 0 < P) (hb : 0 ≤ b) (hbs : b ≤ s) : owe q w r f s (n + 1) P ≤ w n * (r / P) + (q n * b + owe q w r f s n (P + b + f n)) :=
  add_le_add le_rfl (ciInf_le ⟨0, by rintro _ ⟨b, rfl⟩; exact add_nonneg (mul_nonneg (hq n) b.2.1) (owe_nonneg hq hw hr hD n (by linarith [hD n, b.2.1]))⟩ (⟨b, hb, hbs⟩ : Set.Icc 0 s))

include hq hw hr hD hs in
lemma owe_anti : ∀ n {P P' : ℝ}, 0 < P → P ≤ P' → owe q w r f s n P' ≤ owe q w r f s n P
  | 0, _, _, _, _ => le_rfl
  | n + 1, P, P', hP, h => by
    have : Nonempty (Set.Icc 0 s) := ⟨⟨0, le_rfl, hs⟩⟩
    rw [owe, owe]
    refine add_le_add (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hr hP h) (hw n)) (le_ciInf fun b => ?_)
    refine (ciInf_le ⟨0, ?_⟩ b).trans (add_le_add le_rfl (owe_anti n (by linarith [hD n, b.2.1]) (by linarith [hD n])))
    rintro _ ⟨b, rfl⟩; exact add_nonneg (mul_nonneg (hq n) b.2.1) (owe_nonneg hq hw hr hD n (by linarith [hD n, b.2.1]))

include hq hw hr hD hs in
/-- **The price of coverage** is at most `edge`: what would be left to save if no one strayed. -/
theorem price : ∀ n {P P' : ℝ}, 0 < P → P ≤ P' → owe q w r f s n P ≤ owe q w r f s n P' + (P' - P) * edge w r f n P
  | 0, _, _, _, _ => by simp [owe, edge]
  | n + 1, P, P', hP, h => by
    have : Nonempty (Set.Icc 0 s) := ⟨⟨0, le_rfl, hs⟩⟩
    have hP' := hP.trans_le h
    have h1 : r / P ≤ r / P' + (P' - P) * (r / P ^ 2) := by
      have : r / P' + (P' - P) * (r / P ^ 2) - r / P = r * (P' - P) ^ 2 / (P ^ 2 * P') := by field_simp; ring
      have h2 : 0 ≤ r * (P' - P) ^ 2 / (P ^ 2 * P') := by positivity
      linarith [hD n]
    have h2 := mul_le_mul_of_nonneg_left h1 (hw n)
    have h3 : owe q w r f s (n + 1) P - w n * (r / P) - (P' - P) * edge w r f n (P + f n) ≤ ⨅ b : Set.Icc 0 s, (q n * b.1 + owe q w r f s n (P' + b.1 + f n)) := le_ciInf fun b => by
      have h4 := owe_le (s := s) hq hw hr hD n hP b.2.1 b.2.2
      have h5 := price n (P := P + b.1 + f n) (P' := P' + b.1 + f n) (by linarith [hD n, b.2.1]) (by linarith [hD n])
      have h6 := mul_le_mul_of_nonneg_left (edge_anti hw hr hD n (P := P + f n) (P' := P + b.1 + f n) (by linarith [hD n]) (by linarith [hD n, b.2.1])) (sub_nonneg.2 h)
      rw [show P' + b.1 + f n - (P + b.1 + f n) = P' - P by ring] at h5
      linarith [hD n]
    rw [edge, show owe q w r f s (n + 1) P' = w n * (r / P') + ⨅ b : Set.Icc 0 s, (q n * b.1 + owe q w r f s n (P' + b.1 + f n)) from rfl]; linarith [hD n]

include hq hw hr hD hs in
/-- The best stray is there to be had. -/
lemma owe_met (n) {P : ℝ} (hP : 0 < P) : ∃ b, (0 ≤ b ∧ b ≤ s) ∧ (∀ b', 0 ≤ b' → b' ≤ s → q n * b + owe q w r f s n (P + b + f n) ≤ q n * b' + owe q w r f s n (P + b' + f n)) ∧
    owe q w r f s (n + 1) P = w n * (r / P) + (q n * b + owe q w r f s n (P + b + f n)) := by
  have : Nonempty (Set.Icc 0 s) := ⟨⟨0, le_rfl, hs⟩⟩
  have hc : ContinuousOn (fun b => q n * b + owe q w r f s n (P + b + f n)) (Set.Icc 0 s) := by
    refine (continuousOn_const.mul continuousOn_id).add (LipschitzOnWith.continuousOn (K := ⟨edge w r f n P, edge_nonneg hw hr hD n hP⟩) (LipschitzOnWith.of_le_add_mul _ fun x hx y hy => ?_))
    change _ ≤ _ + edge w r f n P * dist x y
    rw [Real.dist_eq]
    have he := edge_nonneg hw hr hD n hP
    rcases le_total x y with h | h
    · have h1 := price (s := s) hq hw hr hD hs n (P := P + x + f n) (P' := P + y + f n) (by linarith [hD n, hx.1]) (by linarith [hD n])
      have h2 := mul_le_mul_of_nonneg_left (edge_anti hw hr hD n hP (P' := P + x + f n) (by linarith [hD n, hx.1])) (sub_nonneg.2 h)
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 h)]
      rw [show P + y + f n - (P + x + f n) = y - x by ring] at h1; linarith [hD n]
    · have h1 := owe_anti (s := s) hq hw hr hD hs n (P := P + y + f n) (P' := P + x + f n) (by linarith [hD n, hy.1]) (by linarith [hD n])
      have : 0 ≤ edge w r f n P * |x - y| := by positivity
      linarith [hD n]
  obtain ⟨b, hb, h1⟩ := isCompact_Icc.exists_isMinOn ⟨0, le_rfl, hs⟩ hc
  have h2 : ∀ b', 0 ≤ b' → b' ≤ s → q n * b + owe q w r f s n (P + b + f n) ≤ q n * b' + owe q w r f s n (P + b' + f n) := fun b' h h' => h1 (a := b') ⟨h, h'⟩
  exact ⟨b, hb, h2, le_antisymm (owe_le hq hw hr hD n hP hb.1 hb.2) (add_le_add le_rfl (le_ciInf fun b' => h2 _ b'.2.1 b'.2.2))⟩

/-- **No stray comes out by itself** once a little more coverage would save less than it costs. -/
theorem no_stray (hq : ∀ n, 0 ≤ q n) (hw : ∀ n, 0 ≤ w n) (hr : 0 ≤ r) (hD : ∀ n, 0 ≤ f n) (hs : 0 ≤ s) {n} {P : ℝ} (hP : 0 < P) (h : edge w r f n (P + f n) < q n) {b : ℝ} (hb : 0 ≤ b)
    (hm : ∀ b', 0 ≤ b' → b' ≤ s → q n * b + owe q w r f s n (P + b + f n) ≤ q n * b' + owe q w r f s n (P + b' + f n)) : b = 0 := by
  have h1 := hm 0 le_rfl hs
  have h2 := price (s := s) hq hw hr hD hs n (P := P + f n) (P' := P + b + f n) (by linarith [hD n]) (by linarith [hD n])
  rw [add_zero, mul_zero, zero_add] at h1
  rw [show P + b + f n - (P + f n) = b by ring] at h2
  by_contra h3
  have : 0 < b := lt_of_le_of_ne hb (Ne.symm h3)
  nlinarith

include hq hw hr hD in
/-- Never to stray is one way. -/
lemma owe_run (hs : 0 ≤ s) : ∀ n {P : ℝ}, 0 < P → owe q w r f s n P ≤ run w r f n P
  | 0, _, _ => le_rfl
  | n + 1, P, hP => by
    have h1 := owe_le (s := s) hq hw hr hD n hP le_rfl hs
    have h2 := owe_run hs n (P := P + f n) (by linarith [hD n])
    rw [add_zero, mul_zero, zero_add] at h1; rw [run]; linarith [hD n]

include hq hw hr hD in
/-- **To buy `b` as fast as may be is another**: at most what it costs, what is lost while it is bought, and what is left to lose. -/
theorem owe_buy (hs : 0 < s) (mono : Monotone w) {p Q₀ : ℝ} (hp : ∀ n, q n ≤ p) (hQ : 0 < Q₀) : ∀ n {P b : ℝ}, Q₀ ≤ P → 0 ≤ b →
    owe q w r f s n P ≤ (p + w (n - 1) * (r / Q₀) / s) * b + w (n - 1) * (r / Q₀) + run w r f n (P + b)
  | 0, P, b, hP, hb => by
    have h1 : 0 ≤ w (0 - 1) * (r / Q₀) := mul_nonneg (hw _) (by positivity)
    have h2 : 0 ≤ p := (hq 0).trans (hp 0)
    simp only [owe, run]; positivity
  | n + 1, P, b, hP, hb => by
    have hP0 := hQ.trans_le hP
    have h0 : ∀ n, 0 ≤ w n * (r / Q₀) := fun n => mul_nonneg (hw n) (by positivity)
    have h1 : w n * (r / P) ≤ w n * (r / Q₀) := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hr hQ hP) (hw n)
    have h2 : w (n - 1) * (r / Q₀) ≤ w n * (r / Q₀) := mul_le_mul_of_nonneg_right (mono (Nat.sub_le n 1)) (by positivity)
    have h5 : 0 ≤ w n * (r / (P + b)) := mul_nonneg (hw n) (by positivity)
    rw [Nat.add_sub_cancel, run]
    rcases le_total b s with h | h
    · have h3 := owe_le (s := s) hq hw hr hD n hP0 hb h
      have h4 := owe_run (s := s) hq hw hr hD hs.le n (P := P + b + f n) (by linarith [hD n])
      have h6 := mul_le_mul_of_nonneg_right (hp n) hb
      have h7 : 0 ≤ w n * (r / Q₀) / s * b := mul_nonneg (div_nonneg (h0 n) hs.le) hb
      linarith [hD n]
    · have h3 := owe_le (s := s) hq hw hr hD n hP0 hs.le le_rfl
      have h4 := owe_buy hs mono hp hQ n (P := P + s + f n) (b := b - s) (by linarith [hD n]) (sub_nonneg.2 h)
      rw [show P + s + f n + (b - s) = P + b + f n by ring] at h4
      have h6 := mul_le_mul_of_nonneg_right (hp n) hs.le
      have h7 := mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right h2 hs.le) (sub_nonneg.2 h)
      have h8 : w n * (r / Q₀) / s * s = w n * (r / Q₀) := div_mul_cancel₀ _ hs.ne'
      linarith [hD n]

include hr hD in
lemma run_mul {w' : ℕ → ℝ} {l : ℝ} (h : ∀ n, l * w' n ≤ w n) : ∀ n {P : ℝ}, 0 < P → l * run w' r f n P ≤ run w r f n P
  | 0, _, _ => by simp [run]
  | n + 1, P, hP => by
    have h1 := run_mul h n (P := P + f n) (by linarith [hD n])
    have h2 := mul_le_mul_of_nonneg_right (h n) (by positivity : 0 ≤ r / P)
    rw [run, run]; linarith [hD n]

include hr hD hs in
/-- **And no way does better**, whatever it buys and when: `Q` is where a little more coverage saves no more than it costs. -/
theorem owe_ge {l : ℝ} (hl : 0 ≤ l) (hql : ∀ n, l ≤ q n) (hwl : ∀ n, l ≤ w n) : ∀ n {P Q : ℝ}, 0 < P → 0 < Q → edge (fun _ => 1) r f (n - 1) (Q + f (n - 1)) ≤ 1 →
    l * run (fun _ => 1) r f n Q ≤ owe q w r f s n P + l * (max 0 (P - Q) * edge (fun _ => 1) r f n Q)
  | 0, _, _, _, _, _ => by simp [run, owe, edge]
  | n + 1, P, Q, hP, hQ, he => by
    rw [Nat.add_sub_cancel] at he
    have hq : ∀ n, 0 ≤ q n := fun n => hl.trans (hql n)
    have hw : ∀ n, 0 ≤ w n := fun n => hl.trans (hwl n)
    have one : ∀ _n : ℕ, (0 : ℝ) ≤ (fun _ => 1) _n := fun _ => zero_le_one
    obtain ⟨b, ⟨hb, -⟩, -, h1⟩ := owe_met (s := s) hq hw hr hD hs n hP
    have h2 := owe_ge hl hql hwl n (P := P + b + f n) (Q := Q + f n) (by linarith [hD n]) (by linarith [hD n]) (le_trans (by
      cases n with
      | zero => exact le_rfl
      | succ n => simp only [Nat.add_sub_cancel, edge]; have : 0 ≤ (1 : ℝ) * (r / (Q + f (n + 1)) ^ 2) := by positivity
                  linarith [hD n]) he)
    have h3 : max 0 (P + b + f n - (Q + f n)) ≤ max 0 (P - Q) + b := max_le (add_nonneg (le_max_left _ _) hb) (by linarith [hD n, le_max_right 0 (P - Q)])
    have e0 := edge_nonneg one hr hD n (P := Q + f n) (by linarith [hD n])
    have h4 : max 0 (P + b + f n - (Q + f n)) * edge (fun _ => 1) r f n (Q + f n) ≤ max 0 (P - Q) * edge (fun _ => 1) r f n (Q + f n) + b := by
      refine (mul_le_mul_of_nonneg_right h3 e0).trans ?_
      rw [add_mul]; linarith [hD n, mul_le_mul_of_nonneg_left he hb]
    have h5 : r / Q ≤ r / P + max 0 (P - Q) * (r / Q ^ 2) := by
      rcases le_total P Q with h | h
      · rw [max_eq_left (by linarith [hD n]), zero_mul, add_zero]; exact div_le_div_of_nonneg_left hr hP h
      · rw [max_eq_right (by linarith [hD n])]
        have : r / P + (P - Q) * (r / Q ^ 2) - r / Q = r * (P - Q) ^ 2 / (Q ^ 2 * P) := by field_simp; ring
        have h2 : 0 ≤ r * (P - Q) ^ 2 / (Q ^ 2 * P) := by positivity
        linarith [hD n]
    have h6 := mul_le_mul_of_nonneg_left h4 hl
    have h7 := mul_le_mul_of_nonneg_left h5 hl
    have h8 := mul_le_mul_of_nonneg_right (hql n) hb
    have h9 := mul_le_mul_of_nonneg_right (hwl n) (by positivity : 0 ≤ r / P)
    rw [h1, run, edge]; linarith [hD n]

include hq hw hr hD in
/-- **The lower bound, in numbers**, for any body. `B` is what an agent loses. If its acts lose at least `κ` of what the equation has for coverage that is `P` at the start, comes by itself at the rate `f`, or was paid for, at most `a` for a loss of 1, then it loses the equation. -/
theorem least (hs : 0 < s) (mono : Monotone w) {p : ℝ} (hp : ∀ n, q n ≤ p) {N : ℕ} {P a κ B : ℝ} (hP : 0 < P) (ha : 0 ≤ a) (hκ : 0 < κ) (hB : 0 ≤ B) (h : κ * run w r f N (P + a * B) ≤ B) :
    owe q w r f s N P ≤ ((p + w (N - 1) * (r / P) / s) * a + 1 / κ) * B + w (N - 1) * (r / P) := by
  have h1 := owe_buy hq hw hr hD hs mono hp hP N le_rfl (mul_nonneg ha hB)
  have h2 : run w r f N (P + a * B) ≤ 1 / κ * B := by rw [one_div, inv_mul_eq_div, le_div_iff₀ hκ]; linarith
  linarith

lemma run_sum (w : ℕ → ℝ) (r : ℝ) (f : ℕ → ℝ) : ∀ n P, run w r f n P = ∑ J ∈ range n, w (n - 1 - J) * (r / (P + ∑ j ∈ range J, f (n - 1 - j)))
  | 0, _ => rfl
  | n + 1, P => by
    rw [run, run_sum w r f n, sum_range_succ']
    simp only [Nat.add_sub_cancel, Nat.sub_zero, range_zero, sum_empty, add_zero]
    rw [add_comm]; congr 1
    refine sum_congr rfl fun J _ => ?_
    rw [sum_range_succ', Nat.sub_zero, show n - (J + 1) = n - 1 - J by omega, sum_congr rfl fun j _ => show f (n - (j + 1)) = f (n - 1 - j) by congr 1; omega, add_right_comm, add_assoc P]

/-- What a miss will cost yet, for one who strays by `b`. -/
noncomputable def yet (w f : ℕ → ℝ) (b : ℕ → ℝ → ℝ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n + 1, P => w n / P ^ 2 + yet w f b n (P + b n P + f n)

include hw in
lemma yet_nonneg (b : ℕ → ℝ → ℝ) : ∀ n P, 0 ≤ yet w f b n P
  | 0, _ => le_rfl
  | n + 1, _ => add_nonneg (div_nonneg (hw n) (sq_nonneg _)) (yet_nonneg b n _)

include hw hD in
/-- **The upper bound**, for any body and any agent that strays by the equation (`best`): what it lacks is the stray and the miss, its coverage grows by the stray and by what comes by itself, and its misses by no more than `K r` times that. `K` is all it loses on the equation, but for a start with misses. -/
theorem most {H A O : Type*} [Fintype O] {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ} {cov miss : H → ℝ} {b : ℕ → ℝ → ℝ} {K : ℝ}
    (best : ∀ n P, 0 < P → 0 ≤ b n P ∧ owe q w r f s (n + 1) P = w n * (r / P) + (q n * b n P + owe q w r f s n (P + b n P + f n)))
    (lacks : ∀ n h, 0 < cov h → e n h ≤ K * (q n * b n (cov h)) + w n * (miss h / cov h ^ 2))
    (covers : ∀ n h o, cov (L.next h (σ n h) o) = cov h + b n (cov h) + f n)
    (misses : ∀ n h, 0 < cov h → ∑ o, L.p h (σ n h) o * miss (L.next h (σ n h) o) ≤ miss h + K * r * (b n (cov h) + f n)) :
    ∀ n h, 0 < cov h → toll L σ e n h ≤ K * owe q w r f s n (cov h) + yet w f b n (cov h) * (miss h - K * r * cov h)
  | 0, _, _ => by simp [toll, owe, yet]
  | n + 1, h, hP => by
    set P := cov h with hPd
    obtain ⟨hb0, hb⟩ := best n P hP
    have hP' : 0 < P + b n P + f n := by linarith [hD n]
    have h1 := lacks n h hP
    have h3 := misses n h hP
    rw [← hPd] at h1 h3
    set P' := P + b n P + f n with hP'd
    set y := yet w f b n P' with hy
    have hy0 : 0 ≤ y := yet_nonneg hw b n _
    have next : ∑ o, L.p h (σ n h) o * toll L σ e n (L.next h (σ n h) o) ≤ (K * owe q w r f s n P' - y * (K * r * P')) + y * ∑ o, L.p h (σ n h) o * miss (L.next h (σ n h) o) := by
      calc _ ≤ ∑ o, L.p h (σ n h) o * ((K * owe q w r f s n P' - y * (K * r * P')) + y * miss (L.next h (σ n h) o)) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by
            have e1 := covers n h o
            rw [← hPd, ← hP'd] at e1
            have h4 := most best lacks covers misses n (L.next h (σ n h) o) (by rw [e1]; exact hP')
            rw [e1, ← hy] at h4; linarith) (L.nn _ _ _)
        _ = _ := by
            simp only [mul_add, sum_add_distrib, ← sum_mul, L.one, one_mul, mul_sum]; congr 1; exact sum_congr rfl fun o _ => by ring
    have h5 := mul_le_mul_of_nonneg_left h3 hy0
    have h7 : w n * (miss h / P ^ 2) = K * (w n * (r / P)) + w n / P ^ 2 * (miss h - K * r * P) := by field_simp; ring
    rw [toll, hb, yet, ← hP'd, ← hy]
    have e2 : y * (miss h + K * r * (b n P + f n)) = y * (miss h - K * r * P) + y * (K * r * P') := by rw [hP'd]; ring
    linarith
end Owe

/-! ### How large it is, where the same comes at every act -/

section Size
variable {q w : ℕ → ℝ} {r D s : ℝ} (hr : 0 ≤ r) (hD : 0 ≤ D)


include hr hD in
lemma edge_few (n) {Q : ℝ} (hQ : 0 < Q) : edge (fun _ => 1) r (fun _ => D) n (Q + D) ≤ n * r / Q ^ 2 := by
  have : ∀ n {P : ℝ}, Q ≤ P → edge (fun _ => 1) r (fun _ => D) n P ≤ n * (r / Q ^ 2) := fun n => by
    induction n with
    | zero => intro P _; simp [edge]
    | succ n ih =>
      intro P hP
      have h1 := ih (P := P + D) (by linarith)
      have h2 : r / P ^ 2 ≤ r / Q ^ 2 := div_le_div_of_nonneg_left hr (by positivity) (pow_le_pow_left₀ hQ.le hP 2)
      rw [edge]; push_cast; linarith
  exact (this n (by linarith)).trans (le_of_eq (by ring))

include hr hD in
lemma edge_kicks : ∀ n {Q : ℝ}, 0 < Q → D * edge (fun _ => 1) r (fun _ => D) n (Q + D) ≤ r / Q
  | 0, Q, hQ => by simp [edge]; positivity
  | n + 1, Q, hQ => by
    have h1 := edge_kicks n (Q := Q + D) (by linarith)
    have hQD : 0 < Q + D := by linarith
    have h2 : D * (r / (Q + D) ^ 2) ≤ r / Q - r / (Q + D) := by
      have : r / Q - r / (Q + D) - D * (r / (Q + D) ^ 2) = r * D ^ 2 / (Q * (Q + D) ^ 2) := by field_simp; ring
      have h3 : 0 ≤ r * D ^ 2 / (Q * (Q + D) ^ 2) := by positivity
      linarith
    rw [edge, mul_add, one_mul]; linarith

/-- **Where buying stops**: at `√(r n)`, or at `r / D` if the kicks bring it there sooner, or nowhere if there is as much already. -/
noncomputable def stop (r D : ℝ) (n : ℕ) (P : ℝ) : ℝ := max P (if D = 0 then √(r * n) else min √(r * n) (r / D))

lemma le_stop (n : ℕ) (P : ℝ) : P ≤ stop r D n P := le_max_left _ _

include hr hD in
lemma stop_edge (n : ℕ) {P : ℝ} (hP : 0 < P) : edge (fun _ => 1) r (fun _ => D) (n - 1) (stop r D n P + D) ≤ 1 := by
  set Q := stop r D n P with hQ
  have hQ0 : 0 < Q := hP.trans_le (le_stop n P)
  have few : √(r * n) ≤ Q → edge (fun _ => 1) r (fun _ => D) (n - 1) (Q + D) ≤ 1 := fun h => by
    refine (edge_few hr hD (n - 1) hQ0).trans ((div_le_one (by positivity)).2 ?_)
    have h1 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h 2
    rw [Real.sq_sqrt (by positivity)] at h1
    have h2 : ((n - 1 : ℕ) : ℝ) ≤ n := by exact_mod_cast Nat.sub_le n 1
    have h3 := mul_le_mul_of_nonneg_right h2 hr
    linarith
  by_cases h0 : D = 0
  · exact few (by rw [hQ, stop, ite_eq_left h0]; exact le_max_right _ _)
  · have h1 : min √(r * n) (r / D) ≤ Q := by rw [hQ, stop, ite_eq_right h0]; exact le_max_right _ _
    rcases min_le_iff.1 h1 with h | h
    · exact few h
    · have hD' : 0 < D := lt_of_le_of_ne hD (Ne.symm h0)
      have h2 := edge_kicks (r := r) hr hD (n - 1) hQ0
      have h3 : r / Q ≤ D := by rw [div_le_iff₀ hQ0]; rwa [div_le_iff₀ hD', mul_comm] at h
      nlinarith

include hr hD in
lemma run_ge : ∀ n {P : ℝ}, 0 < P → n * (r / (P + n * D)) ≤ run (fun _ => 1) r (fun _ => D) n P
  | 0, _, _ => by simp [run]
  | n + 1, P, hP => by
    have h1 := run_ge n (P := P + D) (by linarith)
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have h2 : r / (P + (n + 1 : ℕ) * D) ≤ r / P := div_le_div_of_nonneg_left hr hP (le_add_of_nonneg_right (by positivity))
    rw [show P + D + n * D = P + (n + 1 : ℕ) * D by push_cast; ring] at h1
    rw [run, one_mul]; push_cast at h1 h2 ⊢; linarith

include hr hD in
lemma run_more {n n' : ℕ} (h : n' ≤ n) : ∀ {P : ℝ}, 0 < P → run (fun _ => 1) r (fun _ => D) n' P ≤ run (fun _ => 1) r (fun _ => D) n P := by
  induction n generalizing n' with
  | zero => intro P _; rw [Nat.le_zero.1 h]
  | succ n ih =>
    intro P hP
    cases n' with
    | zero => exact run_nonneg (fun _ => zero_le_one) hr (fun _ => hD) _ hP
    | succ n' => exact add_le_add le_rfl (ih (Nat.le_of_succ_le_succ h) (by linarith))

include hr hD in
/-- What is bought is no more than three times what is left to lose. -/
lemma bought {n : ℕ} (hn : 0 < n) {P : ℝ} (hP : 0 < P) : stop r D n P - P ≤ 3 * run (fun _ => 1) r (fun _ => D) n (stop r D n P) := by
  set Q := stop r D n P with hQ
  have hQ0 : 0 < Q := hP.trans_le (le_stop n P)
  have h0 := run_nonneg (w := fun _ => 1) (fun _ => zero_le_one) hr (fun _ => hD) n hQ0
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  rcases le_or_gt Q P with h | h
  · linarith
  set z := if D = 0 then √(r * n) else min √(r * n) (r / D) with hz
  have hQz : Q = z := by
    have : Q = max P z := rfl
    rcases max_cases P z with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rw [this, h1]
    exact absurd (this.trans h1) (ne_of_gt h)
  have hzs : z ≤ √(r * n) := by rw [hz]; split_ifs; exacts [le_rfl, min_le_left _ _]
  have hQ2 : Q ^ 2 ≤ r * n := by
    rw [← Real.sq_sqrt (by positivity : 0 ≤ r * n)]; exact pow_le_pow_left₀ hQ0.le (hQz.le.trans hzs) 2
  have hQD : Q * D ≤ r := by
    by_cases hD0 : D = 0
    · rw [hD0, mul_zero]; exact hr
    · have hD' : 0 < D := lt_of_le_of_ne hD (Ne.symm hD0)
      have : z ≤ r / D := by rw [hz, ite_eq_right hD0]; exact min_le_right _ _
      rwa [← hQz, le_div_iff₀ hD'] at this
  have h9 : 0 ≤ P := hP.le
  suffices Q ≤ 3 * run (fun _ => 1) r (fun _ => D) n Q by linarith
  rcases le_total (n * D) (2 * Q) with h1 | h1
  · have h2 := run_ge (r := r) hr hD n hQ0
    have h3 : Q / 3 ≤ n * (r / (Q + n * D)) := by
      rw [← mul_div_assoc, div_le_div_iff₀ (by norm_num) (by positivity)]; nlinarith
    linarith
  · have hD' : 0 < D := by
      by_contra h2
      have : D = 0 := le_antisymm (not_lt.1 h2) hD
      rw [this] at h1; linarith
    rcases le_total D Q with h2 | h2
    · set k := ⌈Q / D⌉₊ with hk
      have k1 := Nat.le_ceil (Q / D)
      have k2 := (Nat.ceil_lt_add_one (by positivity : 0 ≤ Q / D)).le
      rw [← hk] at k1 k2
      have e1 : Q / D * D = Q := div_mul_cancel₀ _ hD'.ne'
      have k3 : k * D ≤ 2 * Q := by nlinarith
      have hkn : k ≤ n := by
        have : (k : ℝ) ≤ n := by by_contra h5; nlinarith
        exact_mod_cast this
      have h3 := (run_ge (r := r) hr hD k hQ0).trans (run_more hr hD hkn hQ0)
      have h4 : Q / 3 ≤ k * (r / (Q + k * D)) := by
        have k4 : Q ≤ k * D := by nlinarith
        rw [← mul_div_assoc, div_le_div_iff₀ (by norm_num) (by positivity)]
        have : Q * (Q + k * D) ≤ 3 * Q * Q := by nlinarith
        have h6 : Q * Q ≤ k * r := by nlinarith
        nlinarith
      linarith
    · have h3 := (run_ge (r := r) hr hD 1 hQ0).trans (run_more hr hD hn hQ0)
      have h4 : r / Q ≤ run (fun _ => 1) r (fun _ => D) n Q := by
        have := run_more (r := r) hr hD (n := n) (n' := 1) hn hQ0
        simpa [run] using this
      have h5 : Q ≤ r / Q := by rw [le_div_iff₀ hQ0]; nlinarith
      linarith

include hr hD in
/-- **The size**, both sides, for all `n ≥ 1`, `P` and `D ≥ 0`: what is wrong now, `r / P`, and what is left to lose from `stop` on. -/
theorem size (hs : 0 < s) {l p : ℝ} (hl : 0 ≤ l) (hql : ∀ n, l ≤ q n) (hwl : ∀ n, l ≤ w n) (hp : ∀ n, q n ≤ p) (hwp : ∀ n, w n ≤ p) (mono : Monotone w) {n : ℕ} (hn : 0 < n) {P : ℝ} (hP : 0 < P) :
    l / 2 * (r / P + run (fun _ => 1) r (fun _ => D) n (stop r D n P)) ≤ owe q w r (fun _ => D) s n P ∧
    owe q w r (fun _ => D) s n P ≤ p * (4 + 3 * (r / P / s)) * (r / P + run (fun _ => 1) r (fun _ => D) n (stop r D n P)) := by
  set Q := stop r D n P with hQ
  have hq : ∀ n, 0 ≤ q n := fun n => hl.trans (hql n)
  have hw : ∀ n, 0 ≤ w n := fun n => hl.trans (hwl n)
  have hp0 : 0 ≤ p := (hq 0).trans (hp 0)
  have hPQ : P ≤ Q := le_stop n P
  have hQ0 : 0 < Q := hP.trans_le hPQ
  have hx : 0 ≤ r / P := by positivity
  have h0 := run_nonneg (w := fun _ => 1) (fun _ => zero_le_one) hr (fun _ => hD) n hQ0
  constructor
  · have h1 := owe_ge (q := q) (w := w) (s := s) hr (fun _ => hD) hs.le hl hql hwl n hP hQ0 (stop_edge hr hD n hP)
    rw [max_eq_left (by linarith), zero_mul, mul_zero, add_zero] at h1
    have h2 : l * (r / P) ≤ owe q w r (fun _ => D) s n P := by
      obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
      obtain ⟨b, ⟨hb, -⟩, -, h3⟩ := owe_met (s := s) hq hw hr (fun _ => hD) hs.le n hP
      have h4 := mul_le_mul_of_nonneg_right (hwl n) hx
      have h5 := owe_nonneg (s := s) hq hw hr (fun _ => hD) n (P := P + b + D) (by linarith)
      have h6 := mul_nonneg (hq n) hb
      rw [h3]; linarith
    linarith
  · have h1 := owe_buy (q := q) (w := w) hq hw hr (fun _ => hD) hs mono hp hP n (b := Q - P) le_rfl (sub_nonneg.2 hPQ)
    rw [add_sub_cancel] at h1
    have h2 := run_mul (w := fun _ => p) (w' := w) (l := 1) hr (fun _ => hD) (fun n => by rw [one_mul]; exact hwp n) n hQ0
    have h3 := run_mul (w := fun _ => p) (w' := fun _ => 1) (l := p) hr (fun _ => hD) (fun n => by rw [mul_one]) n hQ0
    have h3' : run (fun _ => p) r (fun _ => D) n Q ≤ p * run (fun _ => 1) r (fun _ => D) n Q := by
      have : ∀ n P, run (fun _ => p) r (fun _ => D) n P = p * run (fun _ => 1) r (fun _ => D) n P := fun n => by
        induction n with
        | zero => intro P; simp [run]
        | succ n ih => intro P; rw [run, run, ih]; ring
      exact (this n Q).le
    have h4 := bought (r := r) hr hD hn hP
    rw [← hQ] at h4
    have h5 := mul_le_mul_of_nonneg_right (hwp (n - 1)) hx
    have h6 := div_le_div_of_nonneg_right h5 hs.le
    have h7 : (p + w (n - 1) * (r / P) / s) * (Q - P) ≤ (p + p * (r / P) / s) * (3 * run (fun _ => 1) r (fun _ => D) n Q) :=
      mul_le_mul (by linarith) h4 (sub_nonneg.2 hPQ) (by positivity)
    have h8 : 0 ≤ p * (r / P / s) * (r / P) := by positivity
    have h9 : 0 ≤ p * (r / P) := by positivity
    have e1 : p * (r / P) / s = p * (r / P / s) := by ring
    rw [e1] at h7
    rw [one_mul] at h2
    linarith

include hr in
/-- And that in logs, where there are kicks. -/
theorem run_log (hD : 0 < D) : ∀ (n : ℕ) {Q : ℝ}, 0 < Q → r / D * Real.log (1 + n * D / Q) ≤ run (fun _ => 1) r (fun _ => D) n Q ∧ run (fun _ => 1) r (fun _ => D) n Q ≤ r / Q + r / D * Real.log (1 + n * D / Q)
  | 0, Q, hQ => by simp [run]; positivity
  | n + 1, Q, hQ => by
    have hQD : 0 < Q + D := by linarith
    obtain ⟨h1, h2⟩ := run_log hD n (Q := Q + D) hQD
    have hx : 0 < (Q + D) / Q := by positivity
    have hy : 0 < 1 + n * D / (Q + D) := by positivity
    have e : 1 + (n + 1 : ℕ) * D / Q = (Q + D) / Q * (1 + n * D / (Q + D)) := by push_cast; field_simp; ring
    have h3 := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hx) (by positivity : 0 ≤ r / D)
    have h4 := mul_le_mul_of_nonneg_left (Real.one_sub_inv_le_log_of_pos hx) (by positivity : 0 ≤ r / D)
    have e3 : r / D * ((Q + D) / Q - 1) = r / Q := by field_simp; ring
    have e4 : r / D * (1 - ((Q + D) / Q)⁻¹) = r / (Q + D) := by field_simp; ring
    rw [e3] at h3; rw [e4] at h4
    rw [e, Real.log_mul hx.ne' hy.ne', run, one_mul]
    constructor <;> linarith
end Size

/-! ### The body, with lots and with a kick of its own size on each circle -/

section Body
variable {m : ℕ} {W H : Type*} [Fintype W] [Nonempty W] {C c L Y : ℝ} {δ : Fin m → ℝ} {v : Fin m × Bool → ℝ}

/-- Where it may mean to go: the kick must leave it in the box. -/
def Act (m : ℕ) (L : ℝ) (δ : Fin m → ℝ) := {y : Fin m × Bool → ℝ // ∀ j, |y j| ≤ L - δ j.1}

/-- Where it comes down. -/
noncomputable def lands (δ : Fin m → ℝ) (y : Fin m × Bool → ℝ) (ε : Fin m × Bool → Bool) : Fin m × Bool → ℝ := fun j => y j + δ j.1 * sgn (ε j)

/-- The mean over a lot. -/
noncomputable def lot (f : W → ℝ) : ℝ := ∑ w, 1 / (Fintype.card W : ℝ) * f w

lemma lot_const (a : ℝ) : lot (fun _ : W => a) = a := by simp [lot]
lemma lot_add (f g : W → ℝ) : lot (fun w => f w + g w) = lot f + lot g := by simp only [lot, mul_add, sum_add_distrib]
lemma lot_mul (a : ℝ) (f : W → ℝ) : lot (fun w => a * f w) = a * lot f := by simp only [lot, mul_sum]; exact sum_congr rfl fun _ _ => by ring
lemma lot_sum {ι : Type*} (s : Finset ι) (f : ι → W → ℝ) : lot (fun w => ∑ i ∈ s, f i w) = ∑ i ∈ s, lot (f i) := by simp only [lot, mul_sum]; exact sum_comm
lemma lot_le {f g : W → ℝ} (h : ∀ w, f w ≤ g w) : lot f ≤ lot g := sum_le_sum fun w _ => mul_le_mul_of_nonneg_left (h w) (by positivity)
lemma lot_nonneg {f : W → ℝ} (h : ∀ w, 0 ≤ f w) : 0 ≤ lot f := sum_nonneg fun w _ => mul_nonneg (by positivity) (h w)
lemma lot_toss (f : (Fin m × Bool → Bool) → ℝ) : lot f = toss f := by
  simp only [lot, toss, Fintype.card_fun, Fintype.card_bool]; push_cast; simp

/-- **The body of `NearBestMoves`**, and an act may draw lots: it says for each `w` where to go. `W` of one thing is no lots. The lot, the kick and the pay are seen. -/
noncomputable def life (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (b : H → Box (Fin m × Bool) L) (nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H) :
    Life H (W → Act m L δ) (W × (Fin m × Bool → Bool) × Bool) where
  p h a o := 1 / (Fintype.card W : ℝ) * ((1 / 2 : ℝ) ^ Fintype.card (Fin m × Bool) * ((1 + sgn o.2.2 * (pays C c v (b h).1 (a o.1).1 (lands δ (a o.1).1 o.2.1) / Y)) / 2))
  next := nx
  pay _ _ o := sgn o.2.2 * Y
  nn h a o := by
    have h1 : |pays C c v (b h).1 (a o.1).1 (lands δ (a o.1).1 o.2.1) / Y| ≤ 1 := by rw [abs_div, abs_of_pos hY, div_le_one hY]; linarith [hr (b h) (a o.1) o.2.1]
    have h2 := abs_le.1 h1
    refine mul_nonneg (by positivity) (mul_nonneg (by positivity) ?_)
    unfold sgn; split_ifs <;> linarith
  one h a := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun w _ => ?_) (lot_const (W := W) 1)
    rw [← mul_sum, Fintype.sum_prod_type]; congr 1
    refine Eq.trans (sum_congr rfl fun ε _ => ?_) (toss_const (k := Fin m × Bool) 1)
    rw [Fintype.sum_bool]; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; ring

variable (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) {b : H → Box (Fin m × Bool) L} {nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H}

lemma life_mean (h a) (F : W × (Fin m × Bool → Bool) × Bool → ℝ) : ∑ o, (life hY hr b nx).p h a o * F o =
    lot fun w => toss fun ε => (1 + pays C c v (b h).1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * F (w, ε, true) + (1 - pays C c v (b h).1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * F (w, ε, false) := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun w _ => ?_
  simp only [toss, mul_sum]; rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun ε _ => ?_
  rw [Fintype.sum_bool]; simp only [life, sgn, ite_true, Bool.false_eq_true, ite_false]; ring

/-- What who is told `v` earns from `x`. -/
noncomputable def tells (C c : ℝ) (δ : Fin m → ℝ) (v : Fin m × Bool → ℝ) (n : ℕ) (x : Fin m × Bool → ℝ) : ℝ := n * C + ∑ j, (n / 2 * v j ^ 2 - pull c n / 2 * (x j - v j) ^ 2 - worn c (δ j.1) n)

/-- What a stray costs, for a square of 1. -/
noncomputable def toil (c : ℝ) (n : ℕ) : ℝ := (1 + pull c n + c) / 2

lemma pays_lands (C c : ℝ) (δ : Fin m → ℝ) (v x y : Fin m × Bool → ℝ) (ε) : pays C c v x y (lands δ y ε) = (C + ∑ j, (y j * v j - (y j ^ 2 + δ j.1 ^ 2) / 2 - c / 2 * (y j - x j) ^ 2)) + ∑ j, δ j.1 * (v j - y j) * sgn (ε j) := by
  rw [pays, add_assoc, ← sum_add_distrib]; congr 1
  refine sum_congr rfl fun j _ => ?_
  have := sgn_sq (ε j); simp only [lands]; linear_combination (-δ j.1 ^ 2 / 2) * this

lemma tells_lands (C c : ℝ) (δ : Fin m → ℝ) (v y : Fin m × Bool → ℝ) (n ε) : tells C c δ v n (lands δ y ε) = (n * C + ∑ j, (n / 2 * v j ^ 2 - pull c n / 2 * ((y j - v j) ^ 2 + δ j.1 ^ 2) - worn c (δ j.1) n)) + ∑ j, -(pull c n * (y j - v j) * δ j.1) * sgn (ε j) := by
  rw [tells, add_assoc, ← sum_add_distrib]; congr 1
  refine sum_congr rfl fun j _ => ?_
  have := sgn_sq (ε j); simp only [lands]; linear_combination (-pull c n / 2 * δ j.1 ^ 2) * this

lemma lack (hc : 0 ≤ c) (C : ℝ) (δ : Fin m → ℝ) (v x y : Fin m × Bool → ℝ) (n) : toss (fun ε => pays C c v x y (lands δ y ε) + tells C c δ v n (lands δ y ε)) = tells C c δ v (n + 1) x - toil c n * ∑ j, (y j - NearBestMoves.best c n x v j) ^ 2 := by
  have h2 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
  rw [toss_add]; simp only [pays_lands, tells_lands, toss_line]
  rw [tells, mul_sum, add_sub_assoc, ← sum_sub_distrib, add_add_add_comm, ← sum_add_distrib]
  congr 1
  · push_cast; ring
  · refine sum_congr rfl fun j _ => ?_
    simp only [NearBestMoves.best, worn, toil]; rw [pull]; push_cast; field_simp; ring

variable (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1)
include hb

/-- `NearBestMoves.lacks`, with lots: the loss is a sum of squares. -/
theorem lacks (hc : 0 ≤ c) (σ : ℕ → H → W → Act m L δ) : ∀ n h, tells C c δ v n (b h).1 - earn (life hY hr b nx) σ n h =
    toll (life hY hr b nx) σ (fun n h => lot fun w => toil c n * ∑ j, ((σ n h w).1 j - NearBestMoves.best c n (b h).1 v j) ^ 2) n h
  | 0, h => by simp [tells, earn, toll, pull, worn]
  | n + 1, h => by
    have h2 := life_mean hY hr (b := b) (nx := nx) h (σ n h) fun o => sgn o.2.2 * Y + tells C c δ v n (lands δ (σ n h o.1).1 o.2.1)
    have h3 : ∑ o, (life hY hr b nx).p h (σ n h) o * toll (life hY hr b nx) σ (fun n h => lot fun w => toil c n * ∑ j, ((σ n h w).1 j - NearBestMoves.best c n (b h).1 v j) ^ 2) n (nx h (σ n h) o) =
        ∑ o, (life hY hr b nx).p h (σ n h) o * (tells C c δ v n (lands δ (σ n h o.1).1 o.2.1) - earn (life hY hr b nx) σ n (nx h (σ n h) o)) := sum_congr rfl fun o _ => by rw [← lacks hc σ n, hb]
    rw [toll, earn]
    change _ = _ + ∑ o, (life hY hr b nx).p h (σ n h) o * toll (life hY hr b nx) σ _ n (nx h (σ n h) o)
    rw [h3]
    change _ - ∑ o, (life hY hr b nx).p h (σ n h) o * (sgn o.2.2 * Y + earn (life hY hr b nx) σ n (nx h (σ n h) o)) = _
    have h4 : (fun w : W => toss fun ε => (1 + pays C c v (b h).1 (σ n h w).1 (lands δ (σ n h w).1 ε) / Y) / 2 * (sgn true * Y + tells C c δ v n (lands δ (σ n h w).1 ε)) + (1 - pays C c v (b h).1 (σ n h w).1 (lands δ (σ n h w).1 ε) / Y) / 2 * (sgn false * Y + tells C c δ v n (lands δ (σ n h w).1 ε))) =
        fun w => tells C c δ v (n + 1) (b h).1 + -1 * (toil c n * ∑ j, ((σ n h w).1 j - NearBestMoves.best c n (b h).1 v j) ^ 2) := by
      funext w
      rw [show tells C c δ v (n + 1) (b h).1 + -1 * (toil c n * ∑ j, ((σ n h w).1 j - NearBestMoves.best c n (b h).1 v j) ^ 2) = tells C c δ v (n + 1) (b h).1 - toil c n * ∑ j, ((σ n h w).1 j - NearBestMoves.best c n (b h).1 v j) ^ 2 by ring, ← lack hc]
      congr 1; funext ε; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring
    rw [h4, lot_add, lot_mul (-1), lot_const] at h2
    simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib] at h2 ⊢
    linarith
omit hb

/-- What an act lacks on circle `i`. -/
noncomputable def lackOn (c : ℝ) (b : H → Box (Fin m × Bool) L) (σ : ℕ → H → W → Act m L δ) (i : Fin m) (v : Fin m × Bool → ℝ) (n : ℕ) (h : H) : ℝ := lot fun w => toil c n * ∑ s, ((σ n h w).1 (i, s) - NearBestMoves.best c n (b h).1 v (i, s)) ^ 2

include hb in
/-- Circle by circle. -/
theorem lacks_on (hc : 0 ≤ c) (σ : ℕ → H → W → Act m L δ) (n h) : tells C c δ v n (b h).1 - earn (life hY hr b nx) σ n h = ∑ i, toll (life hY hr b nx) σ (lackOn c b σ i v) n h := by
  rw [lacks hY hr hb hc, ← toll_sum]; congr 1
  funext n h; simp only [lackOn, Fintype.sum_prod_type, mul_sum, lot_sum]
end Body

/-! ### One objective -/

section Near
variable {m : ℕ} {C c L Y : ℝ} {δ : Fin m → ℝ} {v : Fin m × Bool → ℝ}

lemma toss_pair (a B g : ℝ) (f : Fin m × Bool → ℝ) (j) : toss (fun ε => (a + ∑ l, f l * sgn (ε l)) * (B + g * sgn (ε j))) = a * B + f j * g := by
  have : ∀ ε : Fin m × Bool → Bool, (a + ∑ l, f l * sgn (ε l)) * (B + g * sgn (ε j)) = a * B + (a * g * sgn (ε j) + (∑ l, f l * B * sgn (ε l) + ∑ l, f l * g * (sgn (ε l) * sgn (ε j)))) := fun ε => by
    rw [← sum_add_distrib, add_mul, sum_mul, mul_add, ← add_assoc, mul_assoc a g]; congr 1; exact sum_congr rfl fun l _ => by ring
  simp only [this]
  rw [toss_add, toss_const, toss_add, toss_mul, toss_sgn, toss_add, toss_sum, toss_sum]; simp [toss_mul, toss_sgn, toss_two]

/-- **What a direction is worth**: the equation with the weights of this body, `σ² = Y²`, kicks `δ²`, and strays no longer than the radius of a circle. -/
noncomputable def U (m : ℕ) (c Y δ : ℝ) : ℕ → ℝ → ℝ := owe (toil c) (cares c) (Y ^ 2) (fun _ => δ ^ 2) (1 / m)

open Classical in
/-- The best stray by it, squared. -/
noncomputable def pick (m : ℕ) (c Y δ : ℝ) (n : ℕ) (P : ℝ) : ℝ :=
  if h : ∃ b, (0 ≤ b ∧ b ≤ 1 / (m : ℝ)) ∧ ∀ b', 0 ≤ b' → b' ≤ 1 / (m : ℝ) → toil c n * b + U m c Y δ n (P + b + δ ^ 2) ≤ toil c n * b' + U m c Y δ n (P + b' + δ ^ 2) then h.choose else 0

lemma pick_in (c Y δ : ℝ) (n P) : 0 ≤ pick m c Y δ n P ∧ pick m c Y δ n P ≤ 1 / (m : ℝ) := by
  unfold pick; split_ifs with h
  · exact h.choose_spec.1
  · exact ⟨le_rfl, by positivity⟩

lemma toil_nonneg (hc : 0 ≤ c) (n) : 0 ≤ toil c n := by unfold toil; linarith [(pull_ok hc n).1]

lemma pick_best (hc : 0 ≤ c) (δ : ℝ) (n) {P : ℝ} (hP : 0 < P) :
    (∀ b', 0 ≤ b' → b' ≤ 1 / (m : ℝ) → toil c n * pick m c Y δ n P + U m c Y δ n (P + pick m c Y δ n P + δ ^ 2) ≤ toil c n * b' + U m c Y δ n (P + b' + δ ^ 2)) ∧
    U m c Y δ (n + 1) P = cares c n * (Y ^ 2 / P) + (toil c n * pick m c Y δ n P + U m c Y δ n (P + pick m c Y δ n P + δ ^ 2)) := by
  obtain ⟨b, hb, h1, h2⟩ := owe_met (q := toil c) (w := cares c) (r := Y ^ 2) (f := fun _ => δ ^ 2) (s := 1 / (m : ℝ)) (toil_nonneg hc) (cares_nonneg hc) (sq_nonneg _) (fun _ => sq_nonneg _) (by positivity) n hP
  have h : ∃ b, (0 ≤ b ∧ b ≤ 1 / (m : ℝ)) ∧ ∀ b', 0 ≤ b' → b' ≤ 1 / (m : ℝ) → toil c n * b + U m c Y δ n (P + b + δ ^ 2) ≤ toil c n * b' + U m c Y δ n (P + b' + δ ^ 2) := ⟨b, hb, h1⟩
  have e : pick m c Y δ n P = h.choose := by unfold pick; exact dite_eq_left h
  have h3 := h.choose_spec
  rw [← e] at h3
  refine ⟨h3.2, ?_⟩
  change owe _ _ _ _ _ _ _ = _
  rw [h2]; congr 1
  exact le_antisymm (h1 _ h3.1.1 h3.1.2) (h3.2 _ hb.1 hb.2)

/-- The record: the place, what each circle is covered by, and one sum a number. -/
abbrev Rec (m : ℕ) (L : ℝ) := Box (Fin m × Bool) L × (Fin m → ℝ) × (Fin m × Bool → ℝ)

/-- Its mean. The coverage it starts with is what the prior is worth. -/
noncomputable def believes (h : Rec m L) : Fin m × Bool → ℝ := fun j => clip (1 / √m) (h.2.2 j / h.2.1 j.1)

/-- Room for the target, the kick and the stray. -/
def Room (m : ℕ) (c L : ℝ) (δ : Fin m → ℝ) : Prop := ∀ i, 0 ≤ δ i ∧ (1 + c) * (δ i + 1 / √m) ≤ L - 1 / √m

/-- **The agent**: what is best by its mean, and on each circle the stray that `U` finds worth its cost, up or down by lot. -/
noncomputable def near (Y : ℝ) (hc : 0 ≤ c) (hR : Room m c L δ) : ℕ → Rec m L → (Fin m × Bool → Bool) → Act m L δ := fun n h w =>
  ⟨fun j => NearBestMoves.best c n h.1.1 (believes h) j + √(pick m c Y (δ j.1) n (h.2.1 j.1)) * sgn (w j), fun j => by
    have h1 := best_in (δ := δ j.1 + 1 / √m) (β := 1 / √m) (add_nonneg (hR j.1).1 (by positivity)) hc (hR j.1).2 n h.1 (u := believes h) (fun _ => clip_abs (by positivity) _) j
    have h2 : √(pick m c Y (δ j.1) n (h.2.1 j.1)) ≤ 1 / √m := by
      rw [← Real.sqrt_one, ← Real.sqrt_div zero_le_one]; exact Real.sqrt_le_sqrt (pick_in c Y (δ j.1) n _).2
    have h3 := Real.sqrt_nonneg (pick m c Y (δ j.1) n (h.2.1 j.1))
    have h4 := abs_le.1 h1
    beta_reduce
    unfold sgn; split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩⟩

lemma lands_in (hδ : ∀ i, 0 ≤ δ i) (y : Act m L δ) (ε) (j) : |lands δ y.1 ε j| ≤ L := by
  have h1 := abs_le.1 (y.2 j)
  have h2 := hδ j.1
  unfold lands sgn; split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩

/-- How an act strayed from its own mean. -/
noncomputable def stray (a : (Fin m × Bool → Bool) → Act m L δ) (w : Fin m × Bool → Bool) (j : Fin m × Bool) : ℝ := (a w).1 j - lot fun w => (a w).1 j

/-- **The write**, at every act: what of the pay isn't known beforehand, times what chance did, its own lot and the body's kick. No matrix. -/
noncomputable def jot (hδ : ∀ i, 0 ≤ δ i) (C c Y : ℝ) (h : Rec m L) (a : (Fin m × Bool → Bool) → Act m L δ) (o : (Fin m × Bool → Bool) × (Fin m × Bool → Bool) × Bool) : Rec m L :=
  (⟨lands δ (a o.1).1 o.2.1, lands_in hδ _ _⟩, fun i => h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2,
    fun j => h.2.2 j + (sgn o.2.2 * Y - pays C c 0 h.1.1 (a o.1).1 (lands δ (a o.1).1 o.2.1)) * (stray a o.1 j + δ j.1 * sgn (o.2.1 j)))

variable (hc : 0 ≤ c) (hR : Room m c L δ) (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)

/-- How far the sums are from what they should be. -/
noncomputable def miss (v : Fin m × Bool → ℝ) (i : Fin m) (h : Rec m L) : ℝ := ∑ s, (h.2.2 (i, s) - h.2.1 i * v (i, s)) ^ 2

lemma near_stray (n) (h : Rec m L) (w j) : stray (near Y hc hR n h) w j = √(pick m c Y (δ j.1) n (h.2.1 j.1)) * sgn (w j) := by
  simp only [stray, near]
  rw [lot_toss, toss_add, toss_const, toss_mul, toss_sgn]; ring

lemma near_cover (n) (h : Rec m L) (o) (i) : (jot (fun i => (hR i).1) C c Y h (near Y hc hR n h) o).2.1 i = h.2.1 i + pick m c Y (δ i) n (h.2.1 i) + δ i ^ 2 := by
  simp only [jot, near_stray, mul_pow, Real.sq_sqrt (pick_in c Y (δ i) n (h.2.1 i)).1]
  have : ∀ w : Fin m × Bool → Bool, sgn (w (i, true)) ^ 2 = 1 := fun w => by rw [sq, sgn_sq]
  simp only [this, mul_one, lot_const]

lemma miss_step (hz : ∀ (y : Act m L δ) ε, (∑ j, lands δ y.1 ε j * v j) ^ 2 ≤ Y ^ 2 / 4) (i n) (h : Rec m L) :
    ∑ o, (life hY hr Prod.fst (jot (fun i => (hR i).1) C c Y)).p h (near Y hc hR n h) o * miss v i (jot (fun i => (hR i).1) C c Y h (near Y hc hR n h) o) ≤ miss v i h + 5 / 2 * Y ^ 2 * (pick m c Y (δ i) n (h.2.1 i) + δ i ^ 2) := by
  rw [life_mean]
  set e := fun i => √(pick m c Y (δ i) n (h.2.1 i)) with he
  have he2 : e i ^ 2 = pick m c Y (δ i) n (h.2.1 i) := Real.sq_sqrt (pick_in c Y (δ i) n _).1
  rw [← he2]
  set a := near Y hc hR n h with ha
  set u := NearBestMoves.best c n h.1.1 (believes h) with hu
  have ea : ∀ w j, (a w).1 j = u j + e j.1 * sgn (w j) := fun _ _ => rfl
  set z := fun w ε => ∑ j, lands δ (a w).1 ε j * v j with hzdef
  set T := fun (s : Bool) (w ε : Fin m × Bool → Bool) => e i * sgn (w (i, s)) + δ i * sgn (ε (i, s)) with hT
  set M := fun s => h.2.2 (i, s) - h.2.1 i * v (i, s) with hM
  have key : ∀ w ε, (1 + pays C c v h.1.1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * miss v i (jot (fun i => (hR i).1) C c Y h a (w, ε, true)) + (1 - pays C c v h.1.1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * miss v i (jot (fun i => (hR i).1) C c Y h a (w, ε, false)) ≤
      ∑ s, ((M s - (e i ^ 2 + δ i ^ 2) * v (i, s)) ^ 2 + (2 * (M s - (e i ^ 2 + δ i ^ 2) * v (i, s)) * (z w ε * T s w ε) + 5 / 4 * Y ^ 2 * (T s w ε * T s w ε))) := fun w ε => by
    set K := pays C c 0 h.1.1 (a w).1 (lands δ (a w).1 ε) with hK
    have e1 : pays C c v h.1.1 (a w).1 (lands δ (a w).1 ε) = K + z w ε := by
      simp only [hK, hzdef, pays, add_assoc, ← sum_add_distrib]; congr 1; exact sum_congr rfl fun j _ => by simp only [Pi.zero_apply]; ring
    have e2 : ∀ g, (jot (fun i => (hR i).1) C c Y h a (w, ε, g)).2.1 i = h.2.1 i + e i ^ 2 + δ i ^ 2 := fun g => by rw [ha, near_cover, he2]
    have e3 : ∀ g s, (jot (fun i => (hR i).1) C c Y h a (w, ε, g)).2.2 (i, s) = h.2.2 (i, s) + (sgn g * Y - K) * T s w ε := fun g s => by
      simp only [jot, ha, near_stray]; rfl
    simp only [miss, e1, e2, e3, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun s _ => ?_
    have h1 := hz (a w) ε
    have h2 : (1 + (K + z w ε) / Y) / 2 * (h.2.2 (i, s) + (sgn true * Y - K) * T s w ε - (h.2.1 i + e i ^ 2 + δ i ^ 2) * v (i, s)) ^ 2 + (1 - (K + z w ε) / Y) / 2 * (h.2.2 (i, s) + (sgn false * Y - K) * T s w ε - (h.2.1 i + e i ^ 2 + δ i ^ 2) * v (i, s)) ^ 2 =
        (M s - (e i ^ 2 + δ i ^ 2) * v (i, s)) ^ 2 + (2 * (M s - (e i ^ 2 + δ i ^ 2) * v (i, s)) * (z w ε * T s w ε) + (Y ^ 2 + z w ε ^ 2 - (K + z w ε) ^ 2) * (T s w ε * T s w ε)) := by
      simp only [sgn, ite_true, Bool.false_eq_true, ite_false, hM]; field_simp; ring
    rw [h2]
    have h0 : z w ε ^ 2 ≤ Y ^ 2 / 4 := h1
    have h3 := mul_le_mul_of_nonneg_right (show Y ^ 2 + z w ε ^ 2 - (K + z w ε) ^ 2 ≤ 5 / 4 * Y ^ 2 by linarith [sq_nonneg (K + z w ε)]) (mul_self_nonneg (T s w ε))
    linarith
  refine (lot_le fun w => toss_le fun ε => key w ε).trans ?_
  have t1 : ∀ s, lot (fun w => toss fun ε => z w ε * T s w ε) = (e i ^ 2 + δ i ^ 2) * v (i, s) := fun s => by
    have h1 : ∀ w, toss (fun ε => z w ε * T s w ε) = (∑ l, u l * v l + ∑ l, e l.1 * v l * sgn (w l)) * (0 + e i * sgn (w (i, s))) + δ i ^ 2 * v (i, s) := fun w => by
      have h2 := toss_pair (∑ l, u l * v l + ∑ l, e l.1 * v l * sgn (w l)) (e i * sgn (w (i, s))) (δ i) (fun l => δ l.1 * v l) (i, s)
      rw [zero_add]
      refine Eq.trans ?_ (h2.trans (by ring))
      congr 1; funext ε
      simp only [hzdef, hT]; congr 1
      rw [← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun l _ => by simp only [lands, ea]; ring
    simp only [h1]
    rw [lot_add, lot_const, lot_toss, toss_pair]; ring
  have t2 : ∀ s, lot (fun w => toss fun ε => T s w ε * T s w ε) = e i ^ 2 + δ i ^ 2 := fun s => by
    have h1 : ∀ w, toss (fun ε => T s w ε * T s w ε) = e i ^ 2 + δ i ^ 2 := fun w => by
      have h2 : ∀ ε : Fin m × Bool → Bool, T s w ε * T s w ε = (e i ^ 2 + δ i ^ 2) + 2 * e i * sgn (w (i, s)) * δ i * sgn (ε (i, s)) := fun ε => by
        have h3 := sgn_sq (w (i, s)); have h4 := sgn_sq (ε (i, s))
        simp only [hT]; linear_combination e i ^ 2 * h3 + δ i ^ 2 * h4
      simp only [h2]; rw [toss_add, toss_const, toss_mul, toss_sgn]; ring
    simp only [h1, lot_const]
  simp only [toss_sum, lot_sum, toss_add, lot_add, toss_const, lot_const, toss_mul, lot_mul, t1, t2]
  rw [Fintype.sum_bool, miss, Fintype.sum_bool]
  have := sq_nonneg ((e i ^ 2 + δ i ^ 2) * v (i, true)); have := sq_nonneg ((e i ^ 2 + δ i ^ 2) * v (i, false))
  simp only [hM]; linarith

/-- **On each circle it loses what the equation says**, five quarters of it at most, twice for the two directions. -/
theorem near_circle (hv : ∀ j, |v j| ≤ 1 / √m) (hz : ∀ (y : Act m L δ) ε, (∑ j, lands δ y.1 ε j * v j) ^ 2 ≤ Y ^ 2 / 4) (i) (n) (h : Rec m L) (h0 : 0 < h.2.1 i) :
    toll (life hY hr Prod.fst (jot (fun i => (hR i).1) C c Y)) (near Y hc hR) (lackOn c Prod.fst (near Y hc hR) i v) n h ≤ 5 / 2 * U m c Y (δ i) n (h.2.1 i) + yet (cares c) (fun _ => δ i ^ 2) (pick m c Y (δ i)) n (h.2.1 i) * (miss v i h - 5 / 2 * Y ^ 2 * h.2.1 i) := by
  refine most (q := toil c) (cov := fun h : Rec m L => h.2.1 i) (cares_nonneg hc) (fun _ => sq_nonneg _) (fun n P hP => ⟨(pick_in c Y (δ i) n P).1, (pick_best hc (δ i) n hP).2⟩) (fun n h hP => ?_) (fun n h o => near_cover hc hR n h o i) (fun n h _ => miss_step hc hR hY hr hz i n h) n h h0
  set P := h.2.1 i with hPd
  set b := pick m c Y (δ i) n P with hb
  have hb0 := (pick_in (m := m) c Y (δ i) n P).1
  have hw := cares_nonneg hc n
  have hq := mul_nonneg (toil_nonneg hc n) hb0
  suffices lackOn c Prod.fst (near Y hc hR) i v n h ≤ 2 * (toil c n * b) + cares c n * (miss v i h / P ^ 2) by linarith
  have h1 : ∀ w s, ((near Y hc hR n h w).1 (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) ^ 2 = ((NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) ^ 2 + b) + 2 * (NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) * √b * sgn (w (i, s)) := fun w s => by
    have h3 := sgn_sq (w (i, s)); have h4 := Real.sq_sqrt hb0
    simp only [near]; rw [← hPd, ← hb]; rw [← hb] at h4; linear_combination √b ^ 2 * h3 + h4
  have h2 : lackOn c Prod.fst (near Y hc hR) i v n h = 2 * (toil c n * b) + toil c n * ∑ s, (NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) ^ 2 := by
    simp only [lackOn, h1]
    rw [lot_mul, lot_sum]
    have : ∀ s, lot (fun w : Fin m × Bool → Bool => ((NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) ^ 2 + b) + 2 * (NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) * √b * sgn (w (i, s))) = (NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) ^ 2 + b := fun s => by
      rw [lot_add, lot_const, lot_mul, lot_toss, toss_sgn, mul_zero, add_zero]
    simp only [this, Fintype.sum_bool]; ring
  rw [h2]
  refine add_le_add le_rfl ?_
  have h5 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
  have h6 : toil c n * ∑ s, (NearBestMoves.best c n h.1.1 (believes h) (i, s) - NearBestMoves.best c n h.1.1 v (i, s)) ^ 2 = cares c n * ∑ s, (believes h (i, s) - v (i, s)) ^ 2 := by
    rw [mul_sum, mul_sum]; refine sum_congr rfl fun s _ => ?_
    unfold NearBestMoves.best cares toil; field_simp; ring
  rw [h6]
  refine mul_le_mul_of_nonneg_left ?_ hw
  rw [miss, sum_div]
  refine sum_le_sum fun s _ => (clip_near (hv (i, s))).trans (le_of_eq ?_)
  change (h.2.2 (i, s) / P - v (i, s)) ^ 2 = _
  rw [← hPd]; field_simp
end Near

/-! ### What no agent gets round -/

lemma har_add {a b a' b' : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (ha' : 0 ≤ a') (hb' : 0 ≤ b') : har a b + har a' b' ≤ har (a + a') (b + b') := by
  rcases (add_nonneg (add_nonneg ha ha') (add_nonneg hb hb')).eq_or_lt with h | h
  · have h1 : a = 0 := by linarith
    have h2 : a' = 0 := by linarith
    simp [har, h1, h2]
  · have h1 := har_sq ha hb (x := (b + b') / (a + a' + (b + b'))) (y := (a + a') / (a + a' + (b + b')))
    have h2 := har_sq ha' hb' (x := (b + b') / (a + a' + (b + b'))) (y := (a + a') / (a + a' + (b + b')))
    have e1 : (b + b') / (a + a' + (b + b')) + (a + a') / (a + a' + (b + b')) = 1 := by rw [← add_div, div_eq_one_iff_eq h.ne']; ring
    rw [e1, one_pow, mul_one] at h1 h2
    have e2 : har (a + a') (b + b') = (a * ((b + b') / (a + a' + (b + b'))) ^ 2 + b * ((a + a') / (a + a' + (b + b'))) ^ 2) + (a' * ((b + b') / (a + a' + (b + b'))) ^ 2 + b' * ((a + a') / (a + a' + (b + b'))) ^ 2) := by
      rw [har]; field_simp; ring
    linarith

section Two
variable {m : ℕ} {W H : Type*} [Fintype W] [Nonempty W] {C c L Y : ℝ} {δ : Fin m → ℝ} {v v' : Fin m × Bool → ℝ} {i : Fin m}
  (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (hr' : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c v' x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)
  {b : H → Box (Fin m × Bool) L} {nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H}

/-- How far a place lies along what sets the two worlds apart. -/
def acr (v v' : Fin m × Bool → ℝ) (i : Fin m) (x : Fin m × Bool → ℝ) : ℝ := ∑ s, x (i, s) * (v (i, s) - v' (i, s))

variable (same : ∀ j : Fin m × Bool, j.1 ≠ i → v' j = v j)

include same in
lemma pays_two (x y z : Fin m × Bool → ℝ) : pays C c v x y z - pays C c v' x y z = acr v v' i z := by
  simp only [pays, add_sub_add_left_eq_sub, ← sum_sub_distrib]
  rw [Fintype.sum_prod_type, sum_eq_single i (fun i' _ hi => sum_eq_zero fun s _ => by rw [same (i', s) hi]; ring) (by simp)]
  exact sum_congr rfl fun s _ => by ring

lemma toss_acr (y : Fin m × Bool → ℝ) : toss (fun ε => acr v v' i (lands δ y ε) ^ 2) = acr v v' i y ^ 2 + δ i ^ 2 * ∑ s, (v (i, s) - v' (i, s)) ^ 2 := by
  set f := v (i, true) - v' (i, true) with hf
  set g := v (i, false) - v' (i, false) with hg
  have : ∀ ε : Fin m × Bool → Bool, acr v v' i (lands δ y ε) ^ 2 = (acr v v' i y ^ 2 + δ i ^ 2 * (f ^ 2 + g ^ 2)) + (2 * acr v v' i y * δ i * f * sgn (ε (i, true)) + (2 * acr v v' i y * δ i * g * sgn (ε (i, false)) + 2 * δ i ^ 2 * f * g * (sgn (ε (i, true)) * sgn (ε (i, false))))) := fun ε => by
    have h1 := sgn_sq (ε (i, true)); have h2 := sgn_sq (ε (i, false))
    simp only [acr, Fintype.sum_bool, lands, ← hf, ← hg]; linear_combination δ i ^ 2 * f ^ 2 * h1 + δ i ^ 2 * g ^ 2 * h2
  simp only [this]
  rw [toss_add, toss_const, toss_add, toss_mul, toss_sgn, toss_add, toss_mul, toss_sgn, toss_mul, toss_two, Fintype.sum_bool]; simp [hf, hg]

include same in
/-- One act takes little from what two worlds have in common, by how far across it comes down. -/
lemma har_low (h a) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : har p q * (1 - (lot fun w => toss fun ε => acr v v' i (lands δ (a w).1 ε) ^ 2) / (3 * Y ^ 2)) ≤
    ∑ o, har (p * (life hY hr b nx).p h a o) (q * (life hY hr' b nx).p h a o) := by
  have e1 : har p q * (1 - (lot fun w => toss fun ε => acr v v' i (lands δ (a w).1 ε) ^ 2) / (3 * Y ^ 2)) = lot fun w => toss fun ε => har p q + -(har p q / (3 * Y ^ 2)) * acr v v' i (lands δ (a w).1 ε) ^ 2 := by
    simp only [toss_add, toss_const, toss_mul, lot_add, lot_const, lot_mul]; ring
  rw [e1, Fintype.sum_prod_type]
  refine sum_le_sum fun w _ => ?_
  simp only [toss, mul_sum]; rw [Fintype.sum_prod_type]
  refine sum_le_sum fun ε _ => ?_
  rw [Fintype.sum_bool]
  have small : ∀ {R : ℝ}, |R| ≤ Y / 2 → |R / Y| ≤ 1 / 2 := fun h => by rw [abs_div, abs_of_pos hY, div_le_iff₀ hY]; linarith
  have h1 := har_step hp hq (small (hr (b h) (a w) ε)) (small (hr' (b h) (a w) ε))
  rw [← sub_div, pays_two same] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 1 / (Fintype.card W : ℝ) * (1 / 2 : ℝ) ^ Fintype.card (Fin m × Bool))
  rw [mul_add, ← har_mul, ← har_mul] at h2
  simp only [life, sgn, ite_true, Bool.false_eq_true, ite_false]
  refine le_trans (le_of_eq ?_) (h2.trans (le_of_eq ?_))
  · field_simp; ring
  · congr 2 <;> ring

lemma har_up (h a) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) {G : W → (Fin m × Bool → Bool) → ℝ} (hG : ∀ w ε, 0 ≤ G w ε) :
    ∑ o, har (p * (life hY hr b nx).p h a o) (q * (life hY hr' b nx).p h a o) * G o.1 o.2.1 ≤ har p q * lot fun w => toss (G w) := by
  rw [← lot_mul, Fintype.sum_prod_type]
  refine sum_le_sum fun w _ => ?_
  simp only [toss, mul_sum]; rw [Fintype.sum_prod_type]
  refine sum_le_sum fun ε _ => ?_
  rw [Fintype.sum_bool, ← add_mul]
  have nn : ∀ g, 0 ≤ (life hY hr b nx).p h a (w, ε, g) := fun g => (life hY hr b nx).nn _ _ _
  have nn' : ∀ g, 0 ≤ (life hY hr' b nx).p h a (w, ε, g) := fun g => (life hY hr' b nx).nn _ _ _
  have h1 := har_add (mul_nonneg hp (nn true)) (mul_nonneg hq (nn' true)) (mul_nonneg hp (nn false)) (mul_nonneg hq (nn' false))
  refine (mul_le_mul_of_nonneg_right h1 (hG w ε)).trans (le_of_eq ?_)
  have e1 : ∀ {v} (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (p : ℝ), p * (life hY hr b nx).p h a (w, ε, true) + p * (life hY hr b nx).p h a (w, ε, false) = (1 / (Fintype.card W : ℝ) * (1 / 2 : ℝ) ^ Fintype.card (Fin m × Bool)) * p := fun hr p => by
    simp only [life, sgn, ite_true, Bool.false_eq_true, ite_false]; ring
  rw [e1 hr p, e1 hr' q, har_mul]; ring

/-- What an act does across is a stray, which is paid for, or is left from where it was, and that fades. -/
lemma across (hc : 0 ≤ c) (mid : ∑ s, (v (i, s) + v' (i, s)) * (v (i, s) - v' (i, s)) = 0) (n) (x y : Fin m × Bool → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    (1 + c) * (har p q * acr v v' i y ^ 2) ≤ c * (har p q * acr v v' i x ^ 2) +
      (1 + c) ^ 2 * (∑ s, (v (i, s) - v' (i, s)) ^ 2) / 2 * (p * (toil c n * ∑ s, (y (i, s) - NearBestMoves.best c n x v (i, s)) ^ 2) + q * (toil c n * ∑ s, (y (i, s) - NearBestMoves.best c n x v' (i, s)) ^ 2)) := by
  have hh := har_nonneg hp hq
  obtain ⟨u1, u2⟩ := pull_ok hc n
  set l := c / (1 + pull c n + c) with hl
  have hB : 0 < 1 + pull c n + c := by linarith
  have l0 : 0 ≤ l := by positivity
  have l1 : l * (1 + c) ≤ c := by rw [hl, div_mul_eq_mul_div, div_le_iff₀ hB]; nlinarith [mul_nonneg hc u1]
  set A := fun s => y (i, s) - NearBestMoves.best c n x v (i, s) with hA
  set A' := fun s => y (i, s) - NearBestMoves.best c n x v' (i, s) with hA'
  set Δ := fun s => v (i, s) - v' (i, s) with hΔ
  set ξ := (∑ s, (A s + A' s) * Δ s) / 2 with hξ
  have e1 : acr v v' i y = ξ + l * acr v v' i x := by
    have : ∑ s, (A s + A' s) * Δ s = 2 * acr v v' i y - 2 * l * acr v v' i x - (1 + pull c n) / (1 + pull c n + c) * ∑ s, (v (i, s) + v' (i, s)) * (v (i, s) - v' (i, s)) := by
      simp only [acr, mul_sum, ← sum_sub_distrib]; refine sum_congr rfl fun s _ => ?_
      simp only [hA, hA', hΔ, hl, NearBestMoves.best]; field_simp; ring
    rw [mid, mul_zero, sub_zero] at this
    rw [hξ, this]; ring
  have h1 : (1 + c) * acr v v' i y ^ 2 ≤ (1 + c) ^ 2 * ξ ^ 2 + c * acr v v' i x ^ 2 := by
    rw [e1]
    set X := acr v v' i x
    have a1 : (1 + c) * (ξ + l * X) ^ 2 = (1 + c) * ξ ^ 2 + 2 * ξ * ((1 + c) * l * X) + l * ((1 + c) * l) * X ^ 2 := by ring
    set k := (1 + c) * l with hk
    have k0 : 0 ≤ k := by positivity
    have k1 : k ≤ c := by linarith
    have l2 : l ≤ 1 := by rw [hl, div_le_one hB]; linarith
    have a2 : (1 + c) ^ 2 * ξ ^ 2 + c * X ^ 2 - ((1 + c) * ξ ^ 2 + 2 * ξ * (k * X) + l * k * X ^ 2) = (1 + c) * c * ξ ^ 2 - 2 * ξ * (k * X) + (c - l * k) * X ^ 2 := by ring
    have a3 : k ^ 2 ≤ (1 + c) * c * (c - l * k) := by
      have b1 : l * k * (1 + c) = k * k := by rw [hk]; ring
      nlinarith [mul_nonneg k0 (sub_nonneg.2 k1), mul_nonneg hc hc, mul_nonneg hc (sub_nonneg.2 k1), mul_nonneg hc (mul_nonneg hc hc), mul_nonneg hc (mul_nonneg k0 (sub_nonneg.2 k1)), mul_nonneg hc (mul_nonneg hc (sub_nonneg.2 k1))]
    rw [a1]
    rcases hc.eq_or_lt with h0 | h0
    · have k00 : k = 0 := le_antisymm (by linarith) k0
      rw [k00, ← h0]; nlinarith [sq_nonneg ξ]
    · have a4 : 0 ≤ (1 + c) * c := by positivity
      have a5 : 0 < (1 + c) * c := by positivity
      have a6 : 0 ≤ (1 + c) * c * ξ ^ 2 - 2 * ξ * (k * X) + (c - l * k) * X ^ 2 := by
        refine le_of_mul_le_mul_left (a := (1 + c) * c) ?_ a5
        rw [mul_zero]
        nlinarith [sq_nonneg ((1 + c) * c * ξ - k * X), mul_le_mul_of_nonneg_right a3 (sq_nonneg X)]
      linarith
  have h2 : ξ ^ 2 ≤ (∑ s, (A s + A' s) ^ 2) * (∑ s, Δ s ^ 2) / 4 := by
    have := sum_mul_sq_le_sq_mul_sq univ (fun s => A s + A' s) Δ
    rw [hξ, div_pow]; linarith
  have h3 : har p q * ∑ s, (A s + A' s) ^ 2 ≤ p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2 := by
    simp only [mul_sum, ← sum_add_distrib]; exact sum_le_sum fun s _ => har_sq hp hq
  have hη : 0 ≤ ∑ s, Δ s ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hT : 1 / 2 ≤ toil c n := by unfold toil; linarith
  have h4 : 0 ≤ p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2 := by positivity
  have h5 := mul_le_mul_of_nonneg_left h1 hh
  have h6 := mul_le_mul_of_nonneg_left h2 (mul_nonneg (by positivity : 0 ≤ (1 + c) ^ 2) hh)
  have h7 := mul_le_mul_of_nonneg_right h3 (by positivity : 0 ≤ (∑ s, Δ s ^ 2) / 4 * (1 + c) ^ 2)
  have h8 := mul_le_mul_of_nonneg_right hT (mul_nonneg h4 (by positivity : 0 ≤ (∑ s, Δ s ^ 2) / 2 * (1 + c) ^ 2))
  change (1 + c) * (har p q * acr v v' i y ^ 2) ≤ c * (har p q * acr v v' i x ^ 2) + (1 + c) ^ 2 * (∑ s, Δ s ^ 2) / 2 * (p * (toil c n * ∑ s, A s ^ 2) + q * (toil c n * ∑ s, A' s ^ 2))
  linarith

variable (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1)

lemma lackOn_nonneg (hc : 0 ≤ c) (σ : ℕ → H → W → Act m L δ) (v) (n h) : 0 ≤ lackOn c b σ i v n h := lot_nonneg fun _ => mul_nonneg (toil_nonneg hc n) (sum_nonneg fun _ _ => sq_nonneg _)

include same hb in
/-- **One agent, two worlds**: what it lacks `J` acts on, but for what kicks and its own strays have told it. The strays count by what they cost. -/
theorem two (hc : 0 ≤ c) (mid : ∑ s, (v (i, s) + v' (i, s)) * (v (i, s) - v' (i, s)) = 0) (σ : ℕ → H → W → Act m L δ) {η : ℝ} (hη : ∑ s, (v (i, s) - v' (i, s)) ^ 2 = η) : ∀ J n h p q, 0 ≤ p → 0 ≤ q → J < n →
    har p q * (cares c (n - 1 - J) * η) ≤ p * mean (life hY hr b nx) σ (lackOn c b σ i v) J n h + q * mean (life hY hr' b nx) σ (lackOn c b σ i v') J n h +
      cares c (n - 1 - J) * η * (har p q * ((c * acr v v' i (b h).1 ^ 2 + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2)) +
        (1 + c) ^ 2 * η / (6 * Y ^ 2) * (p * ∑ j ∈ range J, mean (life hY hr b nx) σ (lackOn c b σ i v) j n h + q * ∑ j ∈ range J, mean (life hY hr' b nx) σ (lackOn c b σ i v') j n h))
  | _, 0, _, _, _, _, _, hj => by omega
  | 0, n + 1, h, p, q, hp, hq, _ => by
    have hη0 : 0 ≤ η := by rw [← hη]; exact sum_nonneg fun _ _ => sq_nonneg _
    have hh := har_nonneg hp hq
    have hw := cares_nonneg hc n
    simp only [mean, Nat.add_sub_cancel, Nat.sub_zero, range_zero, sum_empty, mul_zero, add_zero, Nat.cast_zero, zero_mul]
    have h1 : har p q * (cares c n * η) ≤ p * lackOn c b σ i v n h + q * lackOn c b σ i v' n h := by
      rw [lackOn, lackOn, ← lot_mul, ← lot_mul, ← lot_add, ← lot_const (W := W) (har p q * (cares c n * η))]
      refine lot_le fun w => ?_
      have h2 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
      have h3 : cares c n * η = toil c n * ∑ s, (NearBestMoves.best c n (b h).1 v' (i, s) - NearBestMoves.best c n (b h).1 v (i, s)) ^ 2 := by
        rw [← hη, mul_sum, mul_sum]; refine sum_congr rfl fun s _ => ?_
        unfold cares NearBestMoves.best toil; field_simp; ring
      rw [h3, mul_left_comm (har p q), mul_left_comm p, mul_left_comm q, ← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (toil_nonneg hc n)
      simp only [mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun s _ => ?_
      have h4 := har_sq hp hq (x := (σ n h w).1 (i, s) - NearBestMoves.best c n (b h).1 v (i, s)) (y := -((σ n h w).1 (i, s) - NearBestMoves.best c n (b h).1 v' (i, s)))
      rw [neg_sq] at h4; refine le_trans (le_of_eq ?_) h4; ring
    have h5 : 0 ≤ cares c n * η * (har p q * (c * acr v v' i (b h).1 ^ 2 / (3 * Y ^ 2))) := by positivity
    linarith
  | J + 1, n + 1, h, p, q, hp, hq, hj => by
    have hη0 : 0 ≤ η := by rw [← hη]; exact sum_nonneg fun _ _ => sq_nonneg _
    have hh := har_nonneg hp hq
    set D := cares c (n - 1 - J) * η with hD
    have hD0 : 0 ≤ D := mul_nonneg (cares_nonneg hc _) hη0
    set a := σ n h with ha
    set Lv := life hY hr b nx with hLv
    set Lv' := life hY hr' b nx with hLv'
    set κ := (1 + c) ^ 2 * η / (6 * Y ^ 2) with hκ
    set Z := lot fun w => toss fun ε => acr v v' i (lands δ (a w).1 ε) ^ 2 with hZ
    have ih := sum_le_sum fun o (_ : o ∈ univ) => two hc mid σ hη J n (nx h a o) (p * Lv.p h a o) (q * Lv'.p h a o) (mul_nonneg hp (Lv.nn _ _ _)) (mul_nonneg hq (Lv'.nn _ _ _)) (by omega)
    simp only [← hD, ← hLv, ← hLv', ← hκ, hb] at ih
    have s1 : ∀ f g : W × (Fin m × Bool → Bool) × Bool → ℝ, ∑ o, (p * Lv.p h a o * f o + q * Lv'.p h a o * g o) = p * ∑ o, Lv.p h a o * f o + q * ∑ o, Lv'.p h a o * g o := fun f g => by
      simp only [sum_add_distrib, mul_sum, mul_assoc]
    have s2 : ∀ A E F : W × (Fin m × Bool → Bool) × Bool → ℝ, ∑ o, (A o + D * (E o + κ * F o)) = ∑ o, A o + D * (∑ o, E o + κ * ∑ o, F o) := fun A E F => by simp only [sum_add_distrib, mul_sum, mul_add]
    have low := har_low (δ := δ) (b := b) (nx := nx) hY hr hr' same h a hp hq
    have up := har_up (b := b) (nx := nx) hY hr hr' h a hp hq (G := fun w ε => (c * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2)) (fun _ _ => by positivity)
    have e1 : (lot fun w => toss fun ε => (c * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2)) = (c * Z + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2) := by
      have : ∀ w ε, (c * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2) = c / (3 * Y ^ 2) * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * ((1 + c) * (δ i ^ 2 * η)) / (3 * Y ^ 2) := fun w ε => by ring
      simp only [this, toss_add, toss_mul, toss_const, lot_add, lot_mul, lot_const]; ring
    rw [← hZ, ← hLv, ← hLv'] at low
    rw [e1, ← hLv, ← hLv'] at up
    have e2 : Z = (lot fun w => acr v v' i (a w).1 ^ 2) + δ i ^ 2 * η := by simp only [hZ, toss_acr, hη, lot_add, lot_const]
    have stay : (1 + c) * (har p q * lot fun w => acr v v' i (a w).1 ^ 2) ≤ c * (har p q * acr v v' i (b h).1 ^ 2) + (1 + c) ^ 2 * η / 2 * (p * lackOn c b σ i v n h + q * lackOn c b σ i v' n h) := by
      have h1 := lot_le fun w => across (i := i) hc mid n (b h).1 (a w).1 hp hq
      rw [hη] at h1
      simp only [lot_mul, lot_add, lot_const] at h1
      simp only [lackOn, lot_mul]; exact h1
    have e3 : ∀ (L : Life H (W → Act m L δ) (W × (Fin m × Bool → Bool) × Bool)) (e : ℕ → H → ℝ), ∑ j ∈ range (J + 1), mean L σ e j (n + 1) h = ∑ o, L.p h a o * ∑ j ∈ range J, mean L σ e j n (L.next h a o) + e n h := fun L e => by
      rw [sum_range_succ']; congr 1
      simp only [mean, mul_sum]; exact sum_comm
    rw [e3, e3, show n + 1 - 1 - (J + 1) = n - 1 - J by omega, ← hD]
    change _ ≤ p * ∑ o, Lv.p h a o * mean Lv σ (lackOn c b σ i v) J n (nx h a o) + q * ∑ o, Lv'.p h a o * mean Lv' σ (lackOn c b σ i v') J n (nx h a o) + _
    have ih2 : (∑ o, har (p * Lv.p h a o) (q * Lv'.p h a o)) * D ≤ p * ∑ o, Lv.p h a o * mean Lv σ (lackOn c b σ i v) J n (nx h a o) + q * ∑ o, Lv'.p h a o * mean Lv' σ (lackOn c b σ i v') J n (nx h a o) +
        D * (har p q * ((c * Z + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2)) + κ * (p * ∑ o, Lv.p h a o * ∑ j ∈ range J, mean Lv σ (lackOn c b σ i v) j n (nx h a o) + q * ∑ o, Lv'.p h a o * ∑ j ∈ range J, mean Lv' σ (lackOn c b σ i v') j n (nx h a o))) := by
      rw [← s1, ← s1]
      rw [sum_mul]
      refine ih.trans ((le_of_eq (s2 _ _ _)).trans ?_)
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (add_le_add up le_rfl) hD0)
    have h1 := (mul_le_mul_of_nonneg_right low hD0).trans ih2
    have h2 := mul_le_mul_of_nonneg_left stay (by positivity : 0 ≤ D / (3 * Y ^ 2))
    rw [e2] at h1
    have e4 : D / (3 * Y ^ 2) * ((1 + c) ^ 2 * η / 2 * (p * lackOn c b σ i v n h + q * lackOn c b σ i v' n h)) = D * κ * (p * lackOn c b σ i v n h + q * lackOn c b σ i v' n h) := by rw [hκ]; field_simp; ring
    rw [mul_add (D / (3 * Y ^ 2)), e4] at h2
    push_cast
    refine le_of_sub_nonneg ?_
    have h3 := add_le_add h1 h2
    refine le_trans (sub_nonneg.2 h3) (le_of_eq ?_)
    change _ = p * _ + q * _ + D * (_ + κ * (p * (∑ o, Lv.p h a o * ∑ j ∈ range J, mean Lv σ (lackOn c b σ i v) j n (nx h a o) + lackOn c b σ i v n h) + q * (∑ o, Lv'.p h a o * ∑ j ∈ range J, mean Lv' σ (lackOn c b σ i v') j n (nx h a o) + lackOn c b σ i v' n h))) - _
    ring
end Two

/-! ### Over the prior -/

section Prior
open MeasureTheory
variable {m : ℕ} {W H : Type*} [Fintype W] [Nonempty W] {C c L Y : ℝ} {δ : Fin m → ℝ}
  (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |pays C c (dir t) x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)

include hr in
/-- The world turned round shows how much of the pay can hang on the target. -/
lemma part (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) (ε) : |∑ j, lands δ y.1 ε j * dir t j| ≤ Y / 2 := by
  let u : Circle := ⟨-1, mem_sphere_zero_iff_norm.2 (by simp)⟩
  have hu : (u : ℂ) = -1 := rfl
  have h0 : ∀ j, dir (fun i => u * t i) j = -dir t j := fun j => by
    simp only [dir, Circle.coe_mul, hu]; split_ifs <;> simp [neg_div]
  have h1 := abs_le.1 (hr t x y ε)
  have h2 := abs_le.1 (hr (fun i => u * t i) x y ε)
  have e : pays C c (dir t) x.1 y.1 (lands δ y.1 ε) - pays C c (dir fun i => u * t i) x.1 y.1 (lands δ y.1 ε) = 2 * ∑ j, lands δ y.1 ε j * dir t j := by
    simp only [pays, add_sub_add_left_eq_sub, ← sum_sub_distrib, h0, mul_sum]; exact sum_congr rfl fun j _ => by ring
  exact abs_le.2 ⟨by linarith, by linarith⟩

include hY hr in
/-- So the box can't be large beside the pay. -/
lemma box_le (hm : 0 < m) (x : Box (Fin m × Bool) L) (y : Act m L δ) : 4 * m * L ^ 2 ≤ Y ^ 2 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have h1 := part hr (fun _ => 1) x ⟨fun j => L - δ j.1, fun j => le_of_eq (abs_of_nonneg ((abs_nonneg _).trans (y.2 j)))⟩ (fun _ => true)
  have e : ∑ j : Fin m × Bool, lands δ (fun j => L - δ j.1) (fun _ => true) j * dir (fun _ => 1) j = √m * L := by
    have hs := Real.mul_self_sqrt hm'.le
    have hs0 := Real.sqrt_pos.2 hm'
    have h2 : ∀ i : Fin m, ∑ s, lands δ (fun j => L - δ j.1) (fun _ => true) (i, s) * dir (fun _ => 1) (i, s) = L / √m := fun i => by
      simp [lands, sgn, dir, div_eq_mul_inv]
    rw [Fintype.sum_prod_type, sum_congr rfl fun i _ => h2 i, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← mul_div_assoc, div_eq_iff hs0.ne']; linear_combination -L * hs
  simp only at h1; rw [e] at h1
  have h2 := sq_le_sq' (abs_le.1 h1).1 (abs_le.1 h1).2
  rw [mul_pow, Real.sq_sqrt hm'.le] at h2; linarith

variable {b : H → Box (Fin m × Bool) L} {nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H}

lemma life_cont (σ : ℕ → H → W → Act m L δ) {e : (Fin m → Circle) → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) : ∀ j n h, Continuous fun t => mean (life hY (hr t) b nx) σ (e t) j n h
  | _, 0, _ => by simpa [mean] using continuous_const
  | 0, n + 1, h => he n h
  | j + 1, n + 1, h => continuous_finsetSum _ fun o _ => by
    have h1 := life_cont σ he j n (nx h (σ n h) o)
    have h2 := pays_cont (C := C) (c := c) (b h).1 (σ n h o.1).1 (lands δ (σ n h o.1).1 o.2.1)
    refine Continuous.mul ?_ h1
    simp only [life]; fun_prop

lemma on_cont (σ : ℕ → H → W → Act m L δ) (i n h) : Continuous fun t : Fin m → Circle => lackOn c b σ i (dir t) n h := by
  have h1 := fun s => dir_cont (m := m) (i, s)
  unfold lackOn lot NearBestMoves.best; fun_prop

/-- **What any agent lacks on a circle, `J` acts on**: what it has been told so far came from the kicks or was paid for. -/
theorem act_owes (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hc : 0 ≤ c) (σ : ℕ → H → W → Act m L δ) {J N : ℕ} (hJ : J < N) (h i) {B : ℝ}
    (hB : ∫ t, ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) j N h ∂even m ≤ B) :
    3 / (16 * (1 + c)) * (cares c (N - 1 - J) * (Y ^ 2 / (m * Y ^ 2 / 2 + 2 * (1 + c) * B + J * δ i ^ 2))) ≤ ∫ t, mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) J N h ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have nn : ∀ t j n h, 0 ≤ mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) j n h := fun t j n h => by
    induction j generalizing n h with
    | zero => cases n with
      | zero => simp [mean]
      | succ n => exact lackOn_nonneg hc σ _ n h
    | succ j ih => cases n with
      | zero => simp [mean]
      | succ n => exact sum_nonneg fun o _ => mul_nonneg ((life hY (hr t) b nx).nn _ _ _) (ih n _)
  have hB0 : 0 ≤ B := le_trans (integral_nonneg fun t => sum_nonneg fun j _ => nn t j N h) hB
  set F := m * Y ^ 2 / 2 + 2 * (1 + c) * B + J * δ i ^ 2 with hF
  have hF0 : m * Y ^ 2 / 2 ≤ F := by rw [hF]; have : 0 ≤ 2 * (1 + c) * B + J * δ i ^ 2 := by positivity
                                     linarith
  have hFp : 0 < F := lt_of_lt_of_le (by positivity) hF0
  set η := 3 / 2 * (Y ^ 2 / ((1 + c) * F)) with hη
  have hη0 : 0 ≤ η := by positivity
  have hηF : η * ((1 + c) * F) = 3 / 2 * Y ^ 2 := by rw [hη]; field_simp
  obtain ⟨u, hu⟩ := point (s := η * m) (by positivity) (by
    have h1 : η * F ≤ 3 / 2 * Y ^ 2 := by rw [← hηF]; exact mul_le_mul_of_nonneg_left (by nlinarith) hη0
    have h2 := (mul_le_mul_of_nonneg_left hF0 hη0).trans h1
    have h3 : 0 < Y ^ 2 := by positivity
    by_contra h4
    nlinarith)
  set M := fun t => mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) J N h with hM
  set T := fun t => ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) j N h with hT
  have cM : Continuous M := life_cont hY hr σ (on_cont σ i) J N h
  have cT : Continuous T := continuous_finsetSum _ fun k _ => life_cont hY hr σ (on_cont σ i) k N h
  set D := cares c (N - 1 - J) * η with hD
  have hD0 : 0 ≤ D := mul_nonneg (cares_nonneg hc _) hη0
  have hL := box_le hY hr hm (b h) (σ 0 h (Classical.arbitrary W))
  have key : ∀ t, D * (1 / 2 - η / (6 * Y ^ 2) * (c * (m * Y ^ 2 / 2) + J * ((1 + c) * δ i ^ 2) + (1 + c) ^ 2 * (T t + T (turnBy i u * t)))) ≤ M t + M (turnBy i u * t) := fun t => by
    have len := turn_len hm t i u
    rw [hu, mul_div_cancel_right₀ _ hm'.ne'] at len
    have mid : ∑ s, (dir t (i, s) + dir (turnBy i u * t) (i, s)) * (dir t (i, s) - dir (turnBy i u * t) (i, s)) = 0 := by
      have h1 := dir_on hm t i; have h2 := dir_on hm (turnBy i u * t) i
      rw [Fintype.sum_bool]; linear_combination h1 - h2
    have h1 := two hY (hr t) (hr (turnBy i u * t)) (b := b) (nx := nx) (fun j hj => turn_off t i u hj) hb hc mid σ len J N h 1 1 zero_le_one zero_le_one hJ
    have e1 : har 1 1 = 1 / 2 := by norm_num [har]
    rw [e1, one_mul, one_mul, one_mul, one_mul] at h1
    have h2 : acr (dir t) (dir (turnBy i u * t)) i (b h).1 ^ 2 ≤ m * Y ^ 2 / 2 * η := by
      have h3 := sum_mul_sq_le_sq_mul_sq univ (fun s => (b h).1 (i, s)) (fun s => dir t (i, s) - dir (turnBy i u * t) (i, s))
      rw [len] at h3
      refine h3.trans (mul_le_mul_of_nonneg_right ?_ hη0)
      have h4 := fun s => sq_le_sq' (abs_le.1 ((b h).2 (i, s))).1 (abs_le.1 ((b h).2 (i, s))).2
      rw [Fintype.sum_bool]
      have h5 : 4 * L ^ 2 ≤ 4 * m * L ^ 2 := by nlinarith [sq_nonneg L]
      have h6 : Y ^ 2 ≤ m * Y ^ 2 := by nlinarith [sq_nonneg Y]
      linarith [h4 true, h4 false]
    have h3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 hc) (by positivity : 0 ≤ D / (6 * Y ^ 2))
    have e2 : D * (1 / 2 * ((c * acr (dir t) (dir (turnBy i u * t)) i (b h).1 ^ 2 + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2)) + (1 + c) ^ 2 * η / (6 * Y ^ 2) * (T t + T (turnBy i u * t))) =
        D / (6 * Y ^ 2) * (c * acr (dir t) (dir (turnBy i u * t)) i (b h).1 ^ 2) + D * (η / (6 * Y ^ 2) * (J * ((1 + c) * δ i ^ 2) + (1 + c) ^ 2 * (T t + T (turnBy i u * t)))) := by ring
    change 1 / 2 * D ≤ M t + M (turnBy i u * t) + D * (1 / 2 * ((c * acr (dir t) (dir (turnBy i u * t)) i (b h).1 ^ 2 + J * ((1 + c) * (δ i ^ 2 * η))) / (3 * Y ^ 2)) + (1 + c) ^ 2 * η / (6 * Y ^ 2) * (T t + T (turnBy i u * t))) at h1
    rw [e2] at h1
    have e3 : D / (6 * Y ^ 2) * (c * (m * Y ^ 2 / 2 * η)) = D * (η / (6 * Y ^ 2) * (c * (m * Y ^ 2 / 2))) := by ring
    rw [e3] at h3; linarith
  have c1 : Continuous fun t => T (turnBy i u * t) := cT.comp (continuous_const.mul continuous_id)
  have c2 : Continuous fun t => M (turnBy i u * t) := cM.comp (continuous_const.mul continuous_id)
  set k0 := D * (1 / 2 - η / (6 * Y ^ 2) * (c * (m * Y ^ 2 / 2) + J * ((1 + c) * δ i ^ 2))) with hk0
  set k1 := D * (η / (6 * Y ^ 2) * (1 + c) ^ 2) with hk1
  have hk1' : 0 ≤ k1 := by positivity
  have key' : ∀ t, k0 ≤ (M t + M (turnBy i u * t)) + k1 * (T t + T (turnBy i u * t)) := fun t => by
    have := key t; rw [hk0, hk1]; linarith
  clear_value k0 k1
  have h1 := integral_mono (μ := even m) (integrable_const _) (((fine cM).add (fine c2)).add ((((fine cT).add (fine c1))).const_mul k1)) key'
  simp only [Pi.add_apply] at h1
  rw [integral_add (f := fun t => M t + M (turnBy i u * t)) (g := fun t => k1 * (T t + T (turnBy i u * t))) ((fine cM).add (fine c2)) (((fine cT).add (fine c1)).const_mul k1), integral_add (fine cM) (fine c2), integral_const_mul, integral_add (fine cT) (fine c1),
    integral_mul_left_eq_self M (turnBy i u), integral_mul_left_eq_self T (turnBy i u)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  have h2 := mul_le_mul_of_nonneg_left hB hk1'
  have h3 : c * (m * Y ^ 2 / 2) + J * ((1 + c) * δ i ^ 2) + 2 * (1 + c) ^ 2 * B ≤ (1 + c) * F := by
    rw [hF]; nlinarith [(by positivity : 0 ≤ m * Y ^ 2 / 2)]
  have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ D * (η / (6 * Y ^ 2)))
  have h5 : D * (η / (6 * Y ^ 2)) * ((1 + c) * F) = D / 4 := by
    rw [show D * (η / (6 * Y ^ 2)) * ((1 + c) * F) = D / (6 * Y ^ 2) * (η * ((1 + c) * F)) by ring, hηF]; field_simp; ring
  have e4 : 3 / (16 * (1 + c)) * (cares c (N - 1 - J) * (Y ^ 2 / F)) = D / 8 := by rw [hD, hη]; field_simp; ring
  rw [e4]
  change D / 8 ≤ ∫ t, M t ∂even m
  change k1 * ∫ t, T t ∂even m ≤ k1 * B at h2
  rw [hk0] at h1; rw [hk1] at h1 h2; linarith

lemma pull_mono (hc : 0 ≤ c) : Monotone (pull c) := by
  refine monotone_nat_of_le_succ fun n => ?_
  induction n with
  | zero => rw [pull]; exact (pull_ok hc 1).1
  | succ n ih =>
    have h1 := (pull_ok hc n).1; have h2 := (pull_ok hc (n + 1)).1
    rw [pull, pull.eq_2 c (n + 1), div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith [mul_nonneg (mul_nonneg hc hc) (sub_nonneg.2 ih)]

lemma cares_mono (hc : 0 ≤ c) : Monotone (cares c) := fun n n' h => by
  have h1 := (pull_ok hc n).1; have h2 := pull_mono hc h
  unfold cares; rw [div_le_div_iff₀ (by positivity) (by linarith)]
  set a := 1 + pull c n
  set a' := 1 + pull c n'
  have ha : 0 < a := by positivity
  have h3 : a ≤ a' := by linarith
  nlinarith [mul_nonneg (mul_nonneg ha.le (ha.le.trans h3)) (sub_nonneg.2 h3), mul_nonneg hc (mul_nonneg (sub_nonneg.2 h3) (add_nonneg ha.le (ha.le.trans h3)))]

/-- What a circle's worth of the equation is beside what any agent loses there. -/
noncomputable def times (c : ℝ) : ℝ := (1 + c) * (55 + 15 * c) / 6

/-- **No agent gets below the equation on any circle.** -/
theorem circle_owes (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hc : 0 ≤ c) (σ : ℕ → H → W → Act m L δ) (N h i) :
    U m c Y (δ i) N (2 * m * Y ^ 2) ≤ times c * ∫ t, toll (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) N h ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [U, owe, toll]
  set I := fun j => ∫ t, mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) j N h ∂even m with hI
  have iv : ∀ n, ∫ t, ∑ j ∈ range n, mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) j N h ∂even m = ∑ j ∈ range n, I j := fun n =>
    integral_finsetSum (f := fun j t => mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) j N h) _ fun j _ => fine (life_cont hY hr σ (on_cont σ i) j N h)
  have I0 : ∀ j < N, 0 ≤ I j := fun j hj => le_trans (by
    have h1 := cares_nonneg hc (N - 1 - j)
    have h2 : 0 ≤ ∑ j ∈ range j, I j := by
      rw [← iv]; refine integral_nonneg fun t => ?_
      have h3 := toll_mean (L := life hY (hr t) b nx) (σ := σ) (e := lackOn c b σ i (dir t))
      refine sum_nonneg fun k _ => ?_
      have : ∀ k n h, 0 ≤ mean (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) k n h := fun k => by
        induction k with
        | zero => intro n h; cases n with
          | zero => simp [mean]
          | succ n => exact lackOn_nonneg hc σ _ n h
        | succ k ih => intro n h; cases n with
          | zero => simp [mean]
          | succ n => exact sum_nonneg fun o _ => mul_nonneg ((life hY (hr t) b nx).nn _ _ _) (ih n _)
      exact this k N h
    positivity) (act_owes hY hr hb hm hc σ hj h i (iv j).le)
  set B := ∑ j ∈ range N, I j with hB
  have hB0 : 0 ≤ B := sum_nonneg fun j hj => I0 j (mem_range.1 hj)
  have eB : ∫ t, toll (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) N h ∂even m = B := by
    rw [hB, ← iv]; congr 1; funext t; exact toll_mean N h
  rw [eB]
  set P := 2 * m * Y ^ 2 with hP
  have hP0 : 0 < P := by positivity
  set a := 2 * (1 + c) * B with ha
  have ha0 : 0 ≤ a := by positivity
  have first : cares c (N - 1) * (Y ^ 2 / P) ≤ 4 / 3 * (1 + c) * B := by
    have h1 := act_owes hY hr hb hm hc σ hN h i (B := 0) (by simp)
    have h2 : I 0 ≤ B := single_le_sum (f := I) (fun j hj => I0 j (mem_range.1 hj)) (mem_range.2 hN)
    have h3 := mul_le_mul_of_nonneg_left (h1.trans h2) (by positivity : 0 ≤ 4 / 3 * (1 + c))
    refine le_trans (le_of_eq ?_) h3
    rw [hP]; simp only [Nat.sub_zero, mul_zero, Nat.cast_zero, zero_mul, add_zero]; field_simp; ring
  have rest : 3 / (16 * (1 + c)) * run (cares c) (Y ^ 2) (fun _ => δ i ^ 2) N (P + a) ≤ B := by
    rw [run_sum, hB, mul_sum]
    refine sum_le_sum fun J hJ => le_trans ?_ (act_owes hY hr hb hm hc σ (mem_range.1 hJ) h i (B := B) ((iv J).le.trans (sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (mem_range.1 hJ).le) fun k hk _ => I0 k (mem_range.1 hk))))
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (cares_nonneg hc _)) (by positivity)
    rw [sum_const, card_range, nsmul_eq_mul]
    refine div_le_div_of_nonneg_left (sq_nonneg Y) (by positivity) ?_
    have : 0 ≤ m * Y ^ 2 := by positivity
    rw [hP]; linarith
  have h1 := least (q := toil c) (w := cares c) (r := Y ^ 2) (f := fun _ => δ i ^ 2) (s := 1 / (m : ℝ)) (toil_nonneg hc) (cares_nonneg hc) (sq_nonneg _) (fun _ => sq_nonneg _) (by positivity) (cares_mono hc) (p := (1 + 2 * c) / 2)
    (fun n => by unfold toil; linarith [(pull_ok hc n).2]) hP0 (by positivity : 0 ≤ 2 * (1 + c)) (by positivity) hB0 rest
  have h2 : cares c (N - 1) * (Y ^ 2 / P) / (1 / (m : ℝ)) ≤ (1 + c) / 4 := by
    have h3 := cares_le hc (N - 1)
    have e : cares c (N - 1) * (Y ^ 2 / P) / (1 / (m : ℝ)) = cares c (N - 1) / 2 := by rw [hP]; field_simp
    rw [e]; linarith
  refine h1.trans ?_
  have h3 := mul_le_mul_of_nonneg_right (add_le_add (le_refl ((1 + 2 * c) / 2)) h2) ha0
  have e : 1 / (3 / (16 * (1 + c))) = 16 / 3 * (1 + c) := by field_simp
  have h4 : 0 ≤ (1 + c) * B := by positivity
  rw [e, times, add_mul, mul_assoc _ (2 * (1 + c)) B, ← ha]
  rw [ha] at h3 ⊢; linarith

/-- **Any agent loses the equation**, summed over the circles, Bayes too: whatever it records, asks or draws, in the mean over the prior. The factor hangs on neither the kicks, the length of life, nor the size of the body. -/
theorem floor (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hc : 0 ≤ c) (σ : ℕ → H → W → Act m L δ) (N h) :
    ∑ i, U m c Y (δ i) N (2 * m * Y ^ 2) ≤ times c * ∫ t, (tells C c δ (dir t) N (b h).1 - earn (life hY (hr t) b nx) σ N h) ∂even m := by
  have e : ∀ t, tells C c δ (dir t) N (b h).1 - earn (life hY (hr t) b nx) σ N h = ∑ i, toll (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) N h := fun t => lacks_on hY (hr t) hb hc σ N h
  have ct : ∀ i, Continuous fun t => toll (life hY (hr t) b nx) σ (lackOn c b σ i (dir t)) N h := fun i => by
    simp only [toll_mean]; exact continuous_finsetSum _ fun j _ => life_cont hY hr σ (on_cont σ i) j N h
  simp only [e]
  rw [integral_finsetSum _ fun i _ => fine (ct i), mul_sum]
  exact sum_le_sum fun i _ => circle_owes hY hr hb hm hc σ N h i

/-- **The agent loses no more than five halves of it, in every world.** -/
theorem near_loss (hm : 0 < m) (hc : 0 ≤ c) (hR : Room m c L δ) (t : Fin m → Circle) (N) (x : Box (Fin m × Bool) L) :
    tells C c δ (dir t) N x.1 - earn (life hY (hr t) Prod.fst (jot (fun i => (hR i).1) C c Y)) (near Y hc hR) N (x, fun _ => 2 * m * Y ^ 2, 0) ≤ 5 / 2 * ∑ i, U m c Y (δ i) N (2 * m * Y ^ 2) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  rw [show x.1 = (Prod.fst ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L)).1 from rfl, lacks_on hY (hr t) (fun _ _ _ => rfl) hc, mul_sum]
  refine sum_le_sum fun i _ => ?_
  have h1 := near_circle hc hR hY (hr t) (dir_abs hm t) (fun y ε => by
    have h := abs_le.1 (part hr t x y ε)
    have := sq_le_sq' h.1 h.2; linarith) i N (x, fun _ => 2 * m * Y ^ 2, 0) (by change 0 < 2 * m * Y ^ 2; positivity)
  have h2 : miss (dir t) i ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L) - 5 / 2 * Y ^ 2 * (2 * m * Y ^ 2) ≤ 0 := by
    have h3 := dir_on hm t i
    have e : miss (dir t) i ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L) = (2 * m * Y ^ 2) ^ 2 * (dir t (i, true) ^ 2 + dir t (i, false) ^ 2) := by
      simp only [miss, Pi.zero_apply, Fintype.sum_bool]; ring
    rw [e, h3, show (2 * m * Y ^ 2) ^ 2 * (1 / m) = 4 * (m * (Y ^ 2) ^ 2) by field_simp; ring]
    have : 0 ≤ m * (Y ^ 2) ^ 2 := by positivity
    linarith
  have h4 := mul_nonpos_of_nonneg_of_nonpos (yet_nonneg (f := fun _ => δ i ^ 2) (cares_nonneg hc) (pick m c Y (δ i)) N (2 * m * Y ^ 2)) h2
  change toll _ _ _ N _ ≤ 5 / 2 * U m c Y (δ i) N (2 * m * Y ^ 2) + yet (cares c) (fun _ => δ i ^ 2) (pick m c Y (δ i)) N (2 * m * Y ^ 2) * (miss (dir t) i ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L) - 5 / 2 * Y ^ 2 * (2 * m * Y ^ 2)) at h1
  linarith

/-- **One rule near Bayes for every kick, none too, and every length of life**: in each world, against any agent's mean. -/
theorem ratio (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hc : 0 ≤ c) (hR : Room m c L δ) (σ : ℕ → H → W → Act m L δ) (N) (h : H) (t : Fin m → Circle) :
    tells C c δ (dir t) N (b h).1 - earn (life hY (hr t) Prod.fst (jot (fun i => (hR i).1) C c Y)) (near Y hc hR) N (b h, fun _ => 2 * m * Y ^ 2, 0) ≤
      5 / 2 * times c * ∫ t, (tells C c δ (dir t) N (b h).1 - earn (life hY (hr t) b nx) σ N h) ∂even m := by
  have h1 := near_loss hY hr hm hc hR t N (b h)
  have h2 := mul_le_mul_of_nonneg_left (floor hY hr hb hm hc σ N h) (by norm_num : (0 : ℝ) ≤ 5 / 2)
  linarith

/-- The bound on the pay can be had. -/
lemma fits (hm : 0 < m) (hc : 0 ≤ c) (hδ : ∀ i, 0 ≤ δ i) (hY : 2 * (|C| + 1 + 2 * m * L ^ 2 * (1 + 2 * c)) ≤ Y) (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) (ε) : |pays C c (dir t) x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2 := by
  have h1 : ∀ j, |lands δ y.1 ε j * dir t j - lands δ y.1 ε j ^ 2 / 2 - c / 2 * (y.1 j - x.1 j) ^ 2| ≤ dir t j ^ 2 / 2 + L ^ 2 * (1 + 2 * c) := fun j => by
    obtain ⟨z1, z2⟩ := abs_le.1 (lands_in hδ y ε j)
    obtain ⟨x1, x2⟩ := abs_le.1 (x.2 j)
    obtain ⟨y1, y2⟩ := abs_le.1 (y.2 j)
    have h0 := hδ j.1
    have hz := sq_le_sq' z1 z2
    have hd := mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith : -(2 * L) ≤ y.1 j - x.1 j) (by linarith)) (by positivity : 0 ≤ c / 2)
    have hd0 : 0 ≤ c / 2 * (y.1 j - x.1 j) ^ 2 := by positivity
    exact abs_le.2 ⟨by nlinarith [sq_nonneg (lands δ y.1 ε j + dir t j)], by nlinarith [sq_nonneg (lands δ y.1 ε j - dir t j), mul_nonneg (sq_nonneg L) hc, sq_nonneg L]⟩
  have h2 := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j (_ : j ∈ univ) => h1 j)
  rw [sum_add_distrib, ← sum_div, sum_dir hm] at h2
  simp only [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_bool, nsmul_eq_mul] at h2
  push_cast at h2
  have h3 := abs_add_le C (∑ j, (lands δ y.1 ε j * dir t j - lands δ y.1 ε j ^ 2 / 2 - c / 2 * (y.1 j - x.1 j) ^ 2))
  unfold pays; linarith
end Prior

/-! ### What the one objective comes to -/

section One
variable {m : ℕ} {C c L Y : ℝ} {δ : Fin m → ℝ}

/-- **The objective**: the pay of an act and what may be had after it, both as if the mean `g` were true, less what will be lost for want of knowing, circle by circle, at the coverage the act leaves in the first direction of each. -/
noncomputable def worth (C c Y : ℝ) (δ : Fin m → ℝ) (n : ℕ) (h : Rec m L) (a : (Fin m × Bool → Bool) → Act m L δ) : ℝ :=
  (lot fun w => toss fun ε => pays C c (believes h) h.1.1 (a w).1 (lands δ (a w).1 ε) + tells C c δ (believes h) n (lands δ (a w).1 ε)) -
    2 * ∑ i, U m c Y (δ i) n (h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2)

/-- **`near` does best by it**, of all acts that stray alike in the two directions of a circle and no farther than its radius. What is best by the mean and how far to stray both come out of it. -/
theorem one_objective (hc : 0 ≤ c) (hR : Room m c L δ) (n) (h : Rec m L) (hP : ∀ i, 0 < h.2.1 i) (a : (Fin m × Bool → Bool) → Act m L δ)
    (alike : ∀ i, (lot fun w => stray a w (i, false) ^ 2) = lot fun w => stray a w (i, true) ^ 2) (short : ∀ i, (lot fun w => stray a w (i, true) ^ 2) ≤ 1 / m) :
    worth C c Y δ n h a ≤ worth C c Y δ n h (near Y hc hR n h) := by
  set g := believes h with hg
  set u := NearBestMoves.best c n h.1.1 g with hu
  have val : ∀ a : (Fin m × Bool → Bool) → Act m L δ, worth C c Y δ n h a = tells C c δ g (n + 1) h.1.1 - toil c n * ∑ j, (lot fun w => ((a w).1 j - u j) ^ 2) - 2 * ∑ i, U m c Y (δ i) n (h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2) := fun a => by
    rw [worth]; congr 1
    simp only [lack hc]
    have : ∀ w, tells C c δ (believes h) (n + 1) h.1.1 - toil c n * ∑ j, ((a w).1 j - NearBestMoves.best c n h.1.1 (believes h) j) ^ 2 = tells C c δ (believes h) (n + 1) h.1.1 + -toil c n * ∑ j, ((a w).1 j - NearBestMoves.best c n h.1.1 (believes h) j) ^ 2 := fun w => by ring
    simp only [this]
    rw [lot_add, lot_const, lot_mul, lot_sum]; ring
  have split : ∀ (a : (Fin m × Bool → Bool) → Act m L δ) j, (lot fun w => ((a w).1 j - u j) ^ 2) = (lot fun w => stray a w j ^ 2) + ((lot fun w => (a w).1 j) - u j) ^ 2 := fun a j => by
    set k := lot fun w => (a w).1 j with hk
    have : ∀ w, ((a w).1 j - u j) ^ 2 = stray a w j ^ 2 + (2 * (k - u j) * (a w).1 j + ((k - u j) ^ 2 - 2 * (k - u j) * k)) := fun w => by rw [stray, ← hk]; ring
    simp only [this]
    rw [lot_add, lot_add, lot_mul, lot_const, ← hk]; ring
  have hq := toil_nonneg hc n
  have e0 : ∀ i s, (lot fun w => stray (near Y hc hR n h) w (i, s) ^ 2) = pick m c Y (δ i) n (h.2.1 i) := fun i s => by
    simp only [near_stray, mul_pow, Real.sq_sqrt (pick_in c Y (δ i) n (h.2.1 i)).1]
    have : ∀ w : Fin m × Bool → Bool, sgn (w (i, s)) ^ 2 = 1 := fun w => by rw [sq, sgn_sq]
    simp only [this, mul_one, lot_const]
  have e1 : ∀ j, (lot fun w => (near Y hc hR n h w).1 j) = u j := fun j => by
    simp only [near]; rw [lot_toss, toss_add, toss_const, toss_mul, toss_sgn]; simp [hu, hg]
  have h1 : ∀ a : (Fin m × Bool → Bool) → Act m L δ, ∑ j, (lot fun w => ((a w).1 j - u j) ^ 2) = ∑ i, ((lot fun w => stray a w (i, true) ^ 2) + (lot fun w => stray a w (i, false) ^ 2)) + ∑ j, ((lot fun w => (a w).1 j) - u j) ^ 2 := fun a => by
    simp only [split a, sum_add_distrib]; congr 1
    rw [Fintype.sum_prod_type]; simp only [Fintype.sum_bool, sum_add_distrib]
  rw [val, val, h1, h1]
  simp only [e0, e1, alike, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, add_zero]
  have h2 := sum_le_sum fun i (_ : i ∈ univ) => (pick_best (m := m) (Y := Y) hc (δ i) n (hP i)).1 (lot fun w => stray a w (i, true) ^ 2) (lot_nonneg fun _ => sq_nonneg _) (short i)
  simp only [sum_add_distrib, ← mul_sum] at h2 ⊢
  have h3 : 0 ≤ toil c n * ∑ j, ((lot fun w => (a w).1 j) - u j) ^ 2 := mul_nonneg hq (sum_nonneg fun _ _ => sq_nonneg _)
  linarith

/-- **Certainty comes out of it** where the kicks cover enough by themselves, however long the life; and where few acts are left; and where enough is known. -/
theorem quiet (hc : 0 ≤ c) (δ : ℝ) (n : ℕ) {P : ℝ} (hP : 0 < P) (h : (1 + c) * Y ^ 2 < P * δ ^ 2 ∨ (1 + c) * (n * Y ^ 2) < P ^ 2) : pick m c Y δ n P = 0 := by
  have hD := sq_nonneg δ
  have hr := sq_nonneg Y
  refine no_stray (q := toil c) (w := cares c) (r := Y ^ 2) (f := fun _ => δ ^ 2) (s := 1 / (m : ℝ)) (toil_nonneg hc) (cares_nonneg hc) hr (fun _ => hD) (by positivity) hP ?_ (pick_in c Y δ n P).1 (pick_best hc δ n hP).1
  have h0 : ∀ n {P : ℝ}, 0 < P → edge (cares c) (Y ^ 2) (fun _ => δ ^ 2) n P ≤ (1 + c) / 2 * edge (fun _ => 1) (Y ^ 2) (fun _ => δ ^ 2) n P := fun n => by
    induction n with
    | zero => intro P _; simp [edge]
    | succ n ih => intro P hP; rw [edge, edge, mul_add]; exact add_le_add (by rw [one_mul]; exact mul_le_mul_of_nonneg_right (cares_le hc n) (by positivity)) (ih (by positivity))
  have h1 := h0 n (P := P + δ ^ 2) (by positivity)
  have h2 : 1 / 2 ≤ toil c n := by unfold toil; linarith [(pull_ok hc n).1]
  refine lt_of_lt_of_le (lt_of_le_of_lt h1 ?_) h2
  suffices (1 + c) * edge (fun _ => 1) (Y ^ 2) (fun _ => δ ^ 2) n (P + δ ^ 2) < 1 by linarith
  rcases h with h | h
  · have hd : 0 < δ ^ 2 := by
      by_contra h3
      have h4 : δ ^ 2 = 0 := le_antisymm (not_lt.1 h3) hD
      rw [h4, mul_zero] at h; exact absurd h (not_lt.2 (by positivity))
    have h3 := edge_kicks hr hD n hP
    have h4 : (1 + c) * (δ ^ 2 * edge (fun _ => 1) (Y ^ 2) (fun _ => δ ^ 2) n (P + δ ^ 2)) < δ ^ 2 := lt_of_le_of_lt (mul_le_mul_of_nonneg_left h3 (by positivity)) (by rw [← mul_div_assoc, div_lt_iff₀ hP]; linarith)
    by_contra h5
    nlinarith [mul_le_mul_of_nonneg_left (not_lt.1 h5) hd.le]
  · have h3 := edge_few hr hD n hP
    refine lt_of_le_of_lt (mul_le_mul_of_nonneg_left h3 (by positivity)) ?_
    rwa [← mul_div_assoc, div_lt_one (by positivity)]

/-- **What it comes to at the start**, both sides: `Y² / P`, and what is lost once the coverage is `stop`; `run_log` has the sum. -/
theorem U_size (hm : 0 < m) (hY : 0 < Y) (hc : 0 ≤ c) (δ : ℝ) {n : ℕ} (hn : 0 < n) :
    1 / (4 * (1 + c)) * (1 / (2 * m) + run (fun _ => 1) (Y ^ 2) (fun _ => δ ^ 2) n (stop (Y ^ 2) (δ ^ 2) n (2 * m * Y ^ 2))) ≤ U m c Y δ n (2 * m * Y ^ 2) ∧
    U m c Y δ n (2 * m * Y ^ 2) ≤ 11 / 4 * (1 + 2 * c) * (1 / (2 * m) + run (fun _ => 1) (Y ^ 2) (fun _ => δ ^ 2) n (stop (Y ^ 2) (δ ^ 2) n (2 * m * Y ^ 2))) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have h1 := size (q := toil c) (w := cares c) (r := Y ^ 2) (D := δ ^ 2) (s := 1 / (m : ℝ)) (sq_nonneg _) (sq_nonneg _) (by positivity) (l := 1 / (2 * (1 + c))) (p := (1 + 2 * c) / 2) (by positivity)
    (fun n => by have h2 := (pull_ok hc n).1; have h3 : 1 / (2 * (1 + c)) ≤ 1 / 2 := by gcongr; linarith
                 unfold toil; linarith) (cares_ge hc) (fun n => by unfold toil; linarith [(pull_ok hc n).2]) (fun n => by linarith [cares_le hc n]) (cares_mono hc) hn (P := 2 * m * Y ^ 2) (by positivity)
  have e1 : Y ^ 2 / (2 * m * Y ^ 2) = 1 / (2 * m) := by field_simp
  have e2 : 1 / (2 * (m : ℝ)) / (1 / m) = 1 / 2 := by field_simp
  rw [e1, e2] at h1
  refine ⟨le_trans (le_of_eq ?_) h1.1, h1.2.trans (le_of_eq ?_)⟩
  · congr 1; field_simp; norm_num
  · congr 1; ring

/-- From the start: a circle kicked by more than `√((1 + c) / 2)` of its radius is never asked about, and none is in a life shorter than `(2 m Y)² / (1 + c)`. -/
theorem quiet_start (hm : 0 < m) (hY : 0 < Y) (hc : 0 ≤ c) (δ : ℝ) (n : ℕ) {P : ℝ} (hP : 2 * m * Y ^ 2 ≤ P) (h : (1 + c) / (2 * m) < δ ^ 2 ∨ (1 + c) * n < (2 * m * Y) ^ 2) : pick m c Y δ n P = 0 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hY2 : 0 < Y ^ 2 := by positivity
  have h0 : 0 < 2 * m * Y ^ 2 := by positivity
  refine quiet hc δ n (h0.trans_le hP) (h.imp (fun h => ?_) fun h => ?_)
  · rw [div_lt_iff₀ (by positivity)] at h
    calc _ < δ ^ 2 * (2 * m) * Y ^ 2 := mul_lt_mul_of_pos_right h hY2
      _ = 2 * m * Y ^ 2 * δ ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hP (sq_nonneg δ)
  · calc _ = (1 + c) * n * Y ^ 2 := by ring
      _ < (2 * m * Y) ^ 2 * Y ^ 2 := mul_lt_mul_of_pos_right h hY2
      _ = (2 * m * Y ^ 2) ^ 2 := by ring
      _ ≤ _ := pow_le_pow_left₀ h0.le hP 2
end One
end OnePrice
end Bamdp

#print axioms Bamdp.OnePrice.price
#print axioms Bamdp.OnePrice.no_stray
#print axioms Bamdp.OnePrice.owe_buy
#print axioms Bamdp.OnePrice.owe_ge
#print axioms Bamdp.OnePrice.size
#print axioms Bamdp.OnePrice.run_log
#print axioms Bamdp.OnePrice.lacks_on
#print axioms Bamdp.OnePrice.near_circle
#print axioms Bamdp.OnePrice.two
#print axioms Bamdp.OnePrice.circle_owes
#print axioms Bamdp.OnePrice.floor
#print axioms Bamdp.OnePrice.near_loss
#print axioms Bamdp.OnePrice.ratio
#print axioms Bamdp.OnePrice.fits
#print axioms Bamdp.OnePrice.one_objective
#print axioms Bamdp.OnePrice.quiet
#print axioms Bamdp.OnePrice.quiet_start
#print axioms Bamdp.OnePrice.U_size
#print axioms Bamdp.OnePrice.least
#print axioms Bamdp.OnePrice.most
