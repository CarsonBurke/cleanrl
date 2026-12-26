import BamdpHeldPlan
import Mathlib.Analysis.Complex.Circle
import Mathlib.MeasureTheory.Measure.Haar.Basic
import Mathlib.MeasureTheory.Constructions.BorelSpace.Basic
import Mathlib.MeasureTheory.Group.Integral
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Function.LocallyIntegrable
import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-!
# Near Bayes on one life, in a class where Bayes itself must lose `√N`

**What it is: a linear bandit on a ball beside a control problem that is fully told.** Neither moves nor informs the other. The agent of `ratio` loses at most 43 times what any agent does in the mean; `floor` and `ratio` ask for `N ≥ 3 d² Y² / 16`, and a reader's `ratio_all` (`review/untilwrong/UntilWrongBest.lean`) has the same 43 for every `N`.

**The class.** A body with known moves and chance in them. An act has two parts. One steers. The other is an aim `a`, `|a| ≤ 1`, and it moves nothing. The mean pay is `f(place, steering) + a · v`. `v` has length 1 and is told to no one: `m` points, each on a circle of its own, so `d = 2 m` numbers. A pay is seen as `Y` or `- Y`, `2 ≤ Y`, and `|f| ≤ Y / 2 - 1`, so at `Y = 2` places and steering pay nothing (`no_pay`, same file). The prior (`even`) is each circle evenly. It is one law for all `N`. All losses are against who is told `f` and `v` (`told`, `short`, `told_met`).

* `floor`: **any agent, on any record that keeps the place, loses `√3 / 16 · d Y √N` in the mean**, from `N ≥ 3 d² Y² / 16` on. The Bayes agent too, and one that is told what places pay. To earn it must aim along `v`, and along `v` a pay says nothing of where on its circle `v` lies. `pair` is the step: two worlds, one circle turned a little; what an act tells of which it is comes to a multiple of what that act loses.
* `ratio`: **one agent loses at most 43 times that, in every world.** No logs; `43` hangs on neither `N`, `d`, `Y`, `f` nor the body. The agent (`asks`) is told `f`, `Y` and `N`: it asks for each number `Y √N` times, then aims where its sums point. `asks_most`: `4 d Y √N + 2 d`. For long lives the factor is `64 / √3 = 37`.
* `ratio_moves`: the same for `HeldPlan.chancy`'s agent, one plan for each doubling, **told neither `v` nor what places pay** (`f = ψ · z`, `z` of `|j|` numbers), in any body where each place can be come to from each. The factor is `most / floor`, of the order `(1 + |j| / d) log N` in `N` and `d`, and the spread `τ Y` once for each plan. It holds beside agents that are told `z`.

**When a memory with no matrix is good enough.** `ratio` shows that a plain average over a questioning phase is enough: one sum for each number, within a constant of Bayes, where Bayes loses `√N`. Two things do it. The loss is the SQUARE of what the aim has wrong, so no `√(N Σ e²)` comes in. And what is written is written at keys that were picked to ask, one number at a time; for those the plain average is the filter. A plain write at each act taken, with no asking, isn't covered: along its own aim it sees nothing of what it has wrong across. Where the pay of places is unknown too the error counts by itself and not squared; what is proved for a plain write there is `N^(3/4)` (`HeldPlan.by_clock`, no chance), which is no constant factor. Whether it must be so I don't know.

**Held against what would make it empty.**
* The prior doesn't hang on `N`. In `ratio_moves` the agent's list of aims does, being a net for that `N`; the worlds and its rivals have the whole ball.
* Agents aren't alike: `idle` steers as is best, never aims, and loses `N`.
* The factor beside what one gets for nothing (`idle`, and at most `3 N` at `Y = 4` where the pay of places is unknown). `Y = 2`, and for the moves `Y = 4`, `|j| = d`, `τ = 10`, `K = 1`, `S² = 2`, the best `v` for each `N` (job 47908):

      d     N       floor    ratio    idle   | ratio_moves   for nothing
      2     10⁴     43       37       231    |  638            346
      2     10⁶     433      37       2309   | 1297           3464
      10    10⁴     217      37       46     |  159             69
      10    10⁶     2165     37       462    |  646            693
      10    10⁸                              | 1132           6929

  **So `ratio` says something at all these sizes, a little at `d = 10`, `N = 10⁴`. `ratio_moves` says nothing at `10⁴` and little at `10⁶`**; it is a rate and no number to build on.
* How much of it is slack: `asks`, drawn in 2000 worlds, loses 11 to 13 times the floor, and with the best count of questions 9 to 12. Bayes lies between 1 and that, so I can't say how near to it `asks` is, only that it is within 11 to 13 here.

What it does not say.
* **The floor comes from the aim alone.** Moves, chance and `f` are there in full, any body, but the aim moves nothing, so steering and aiming can be told apart. That Bayes must lose by not knowing what places pay isn't shown; if `|j|` is much more than `d` the factor grows like `|j| / d`. For acts that move the body and are paid by a hidden `v` see `ratio_moved` (same reader's file) and `BamdpNearBestMoves`.
* Moves are known, pay is linear, and the plan is given and not found.
* **With finitely many acts it is not so.** For a smooth prior Bayes then loses about `log² N` only (Lai 1987, from memory), so `chancy`, with `√N`, is within no constant factor there, nor is `asks`. The round set does it. A net that is finer for longer lives is all right for the agent, and would not be for the class.
* Each circle has the same known radius. Laws in which the lengths are unknown aren't covered; the argument asks only that the prior stays the same when one circle is turned.

Not new in kind. Rusmevichientong, Tsitsiklis 2010 (looked up, arXiv 0812.3465, Theorem 2.1 and Corollary 3.3): aims on the unit sphere, normal prior `I / r` that doesn't hang on `T`, normal noise, any policy: `0.006 r √T` for `T ≥ r²`; and a policy that asks and earns by turns has that order. So `floor` and `ratio` for one place are theirs but for the prior, the two-valued pay and the numbers. Their proof goes over the posterior's covariance; `pair` compares two worlds directly. That the constant is stated, the places and `ratio_moves` I haven't seen, but haven't searched. Beside the older files: `OneCourse.root_dims` has the order `√(d N)` for signs whose size shrinks with `N`; `moves` is `HeldPlan.chancy_near` with a net.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NearBest
open Ladder LossyMemory Account HeldPlan

/-! ### The class -/

section Class
variable {G B X H k α : Type*} [Fintype X] [Fintype B] [Fintype k]

/-- An act has two parts: one steers, the other only aims. -/
def body (Q : Map G B X) (α : Type*) : Map G (B × α) X := ⟨fun g a x => Q.c g a.1 x, fun g a x => Q.go g a.1 x, fun _ _ _ => Q.nn _ _ _, fun _ _ => Q.one _ _⟩

/-- **The worlds.** What an act pays in the mean is `f`, a thing of the place and the steering, and `aim · v`, `v` a direction no one is told. It is seen only as `Y` or `- Y`. -/
noncomputable def world (Q : Map G B X) {f : G → B → ℝ} {v : k → ℝ} {Y : ℝ} {aim : α → k → ℝ} (hY : 0 < Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (hv : v ⬝ᵥ v ≤ 1) (ha : ∀ a, aim a ⬝ᵥ aim a ≤ 1) : World (body Q α) (X × Bool) where
  p g a o := Q.c g a.1 o.1 * ((1 + (if o.2 then 1 else -1) * ((f g a.1 + aim a.2 ⬝ᵥ v) / Y)) / 2)
  pay _ _ o := if o.2 then Y else -Y
  come g a o := Q.go g a.1 o.1
  nn g a o := by
    have h1 := abs_le.1 (hf g a.1)
    have h2 := dot_nonneg (aim a.2 - v)
    have h3 := dot_nonneg (aim a.2 + v)
    simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm v] at h2 h3
    have h4 := ha a.2
    have h5 : |(f g a.1 + aim a.2 ⬝ᵥ v) / Y| ≤ 1 := by
      rw [abs_div, abs_of_pos hY, div_le_one hY]; exact abs_le.2 ⟨by linarith, by linarith⟩
    have h6 := abs_le.1 h5
    refine mul_nonneg (Q.nn _ _ _) ?_
    split_ifs <;> linarith
  one g a := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun x _ => ?_) (Q.one g a.1)
    rw [Fintype.sum_bool]; simp only [ite_true, Bool.false_eq_true, ite_false]; ring
  moves g a F := by
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun x _ => ?_
    simp [body]; ring

/-- A life in a world, on any record that keeps the place. -/
noncomputable def lives {A O : Type*} [Fintype O] {Q : Map G A X} (W : World Q O) (b : H → G) (nx : H → A → O → H) : Life H A O := ⟨fun h => W.p (b h), nx, fun h => W.pay (b h), fun _ _ _ => W.nn _ _ _, fun _ _ => W.one _ _⟩

variable {Q : Map G B X} {f : G → B → ℝ} {v : k → ℝ} {Y : ℝ} {aim : α → k → ℝ} (hY : 0 < Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (hv : v ⬝ᵥ v ≤ 1) (ha : ∀ a, aim a ⬝ᵥ aim a ≤ 1)

lemma mean_two (g : G) (a : B × α) (F : X × Bool → ℝ) : ∑ o, (world Q hY hf hv ha).p g a o * F o =
    ∑ x, Q.c g a.1 x * ((1 + (f g a.1 + aim a.2 ⬝ᵥ v) / Y) / 2 * F (x, true) + (1 - (f g a.1 + aim a.2 ⬝ᵥ v) / Y) / 2 * F (x, false)) := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun x _ => ?_
  simp [world]; ring

lemma mean_pay (g : G) (a : B × α) : (world Q hY hf hv ha).r g a = f g a.1 + aim a.2 ⬝ᵥ v := by
  rw [World.r, mean_two]
  simp only [world, ite_true, Bool.false_eq_true, ite_false]
  rw [← sum_mul, Q.one]; field_simp; ring

include hf hv ha in
lemma aim_le (a : α) : |aim a ⬝ᵥ v| ≤ 1 := by
  have h2 := dot_nonneg (aim a - v)
  have h3 := dot_nonneg (aim a + v)
  simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm v] at h2 h3
  exact abs_le.2 ⟨by linarith [ha a], by linarith [ha a]⟩

include hY hf hv ha in
lemma half (g : G) (a : B × α) : |(f g a.1 + aim a.2 ⬝ᵥ v) / Y| ≤ 1 / 2 := by
  have h1 := abs_le.1 (hf g a.1)
  have h2 := abs_le.1 (aim_le hf hv ha a.2)
  rw [abs_div, abs_of_pos hY, div_le_iff₀ hY]; exact abs_le.2 ⟨by linarith, by linarith⟩

variable [Nonempty B]

/-- What who is told `f` and `v` earns: the best steering by `f`, and 1 an act. -/
noncomputable def told (Q : Map G B X) (f : G → B → ℝ) (N : ℕ) (g : G) : ℝ := plan Q f N g + N

variable {b : H → G} {nx : H → B × α → X × Bool → H} (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1)
include hb

/-- No agent earns more, and it lacks half the square of how far its aim is off `v`, at each act. -/
theorem short (σ : ℕ → H → B × α) : ∀ n h, earn (lives (world Q hY hf hv ha) b nx) σ n h + toll (lives (world Q hY hf hv ha) b nx) σ (fun n h => (aim (σ n h).2 - v) ⬝ᵥ (aim (σ n h).2 - v) / 2) n h ≤ told Q f n (b h)
  | 0, h => by simp [earn, toll, told, plan]
  | n + 1, h => by
    set W := world Q hY hf hv ha
    set a := σ n h with hadef
    have h1 : ∑ o, W.p (b h) a o * (earn (lives W b nx) σ n (nx h a o) + toll (lives W b nx) σ (fun n h => (aim (σ n h).2 - v) ⬝ᵥ (aim (σ n h).2 - v) / 2) n (nx h a o)) ≤ ∑ x, Q.c (b h) a.1 x * plan Q f n (Q.go (b h) a.1 x) + n := by
      calc _ ≤ ∑ o, W.p (b h) a o * told Q f n (W.come (b h) a o) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by have := short σ n (nx h a o); rwa [hb] at this) (W.nn _ _ _)
        _ = ∑ x, Q.c (b h) a.1 x * told Q f n (Q.go (b h) a.1 x) := W.moves _ _ _
        _ = _ := by simp only [told, mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul]
    have h2 := HeldPlan.plan_ge (Q := Q) f n (b h) a.1
    have h3 : ∑ o, W.p (b h) a o * W.pay (b h) a o = f (b h) a.1 + aim a.2 ⬝ᵥ v := mean_pay hY hf hv ha _ _
    have h4 : (aim a.2 - v) ⬝ᵥ (aim a.2 - v) / 2 + aim a.2 ⬝ᵥ v ≤ 1 := by
      simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm v]; linarith [ha a.2]
    rw [earn, toll, told]
    change ∑ o, W.p (b h) a o * (W.pay (b h) a o + earn (lives W b nx) σ n (nx h a o)) + ((aim a.2 - v) ⬝ᵥ (aim a.2 - v) / 2 + ∑ o, W.p (b h) a o * toll (lives W b nx) σ _ n (nx h a o)) ≤ _
    simp only [mul_add, sum_add_distrib] at h1 ⊢
    push_cast; linarith

/-- Steering by `f` and one aim for good. -/
theorem steady (av : α) : ∀ n h, earn (lives (world Q hY hf hv ha) b nx) (fun n h => (pick Q f n (b h), av)) n h = plan Q f n (b h) + n * (aim av ⬝ᵥ v)
  | 0, h => by simp [earn, plan]
  | n + 1, h => by
    set W := world Q hY hf hv ha
    have h3 : ∑ o, W.p (b h) (pick Q f n (b h), av) o * W.pay (b h) (pick Q f n (b h), av) o = f (b h) (pick Q f n (b h)) + aim av ⬝ᵥ v := mean_pay hY hf hv ha _ _
    have h2 := W.moves (b h) (pick Q f n (b h), av) (fun g => plan Q f n g + n * (aim av ⬝ᵥ v))
    rw [earn, HeldPlan.plan_pick]
    change ∑ o, W.p (b h) (pick Q f n (b h), av) o * (W.pay (b h) (pick Q f n (b h), av) o + earn (lives W b nx) _ n (nx h (pick Q f n (b h), av) o)) = _
    have h4 : ∀ o, earn (lives W b nx) (fun n h => (pick Q f n (b h), av)) n (nx h (pick Q f n (b h), av) o) = plan Q f n (W.come (b h) (pick Q f n (b h), av) o) + n * (aim av ⬝ᵥ v) := fun o => by rw [steady av n, hb]; rfl
    simp only [h4]
    simp only [mul_add (W.p _ _ _), sum_add_distrib, h3] at h2 ⊢
    rw [h2]; simp only [body, mul_add (Q.c _ _ _), sum_add_distrib, ← sum_mul, Q.one, one_mul]; push_cast; ring

/-- Who is told does earn it, if there is an act that aims at `v`. -/
theorem told_met {av : α} (hav : aim av = v) (h1 : v ⬝ᵥ v = 1) (n h) : earn (lives (world Q hY hf hv ha) b nx) (fun n h => (pick Q f n (b h), av)) n h = told Q f n (b h) := by
  rw [steady hY hf hv ha hb, hav, h1, mul_one, told]
end Class

/-! ### Two worlds and one agent -/

section Pair
variable {H A O : Type*} [Fintype O]

/-- What two weights have in common. -/
noncomputable def har (p q : ℝ) : ℝ := p * q / (p + q)

lemma har_nonneg {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : 0 ≤ har p q := div_nonneg (mul_nonneg hp hq) (add_nonneg hp hq)

lemma har_mul (c p q : ℝ) : har (c * p) (c * q) = c * har p q := by
  rcases eq_or_ne c 0 with rfl | hc
  · simp [har]
  · rw [har, har, ← mul_add, show c * p * (c * q) = c * (c * (p * q)) by ring, mul_div_mul_left _ _ hc, mul_div_assoc]

/-- An act can't be near two aims. -/
lemma har_sq {p q x y : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : har p q * (x + y) ^ 2 ≤ p * x ^ 2 + q * y ^ 2 := by
  rcases (add_nonneg hp hq).eq_or_lt with h | h
  · rw [har, ← h]; simp; positivity
  · rw [har, div_mul_eq_mul_div, div_le_iff₀ h]; nlinarith [sq_nonneg (p * x - q * y)]

/-- One pay takes little from what they have in common, if it is much alike in both. -/
lemma har_step {p q s t : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hs : |s| ≤ 1 / 2) (ht : |t| ≤ 1 / 2) :
    har p q - har p q * (s - t) ^ 2 / 3 ≤ har (p * ((1 + s) / 2)) (q * ((1 + t) / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - t) / 2)) := by
  obtain ⟨s1, s2⟩ := abs_le.1 hs
  obtain ⟨t1, t2⟩ := abs_le.1 ht
  rcases hp.eq_or_lt with h | hp'
  · rw [← h]; simp [har]
  rcases hq.eq_or_lt with h | hq'
  · rw [← h]; simp [har]
  have a1 : 0 < p * (1 + s) + q * (1 + t) := by nlinarith
  have a2 : 0 < p * (1 - s) + q * (1 - t) := by nlinarith
  have hpq : 0 < p + q := by linarith
  set T := (p * (1 + s) + q * (1 + t)) * (p * (1 - s) + q * (1 - t)) with hT
  have hT0 : 0 < T := mul_pos a1 a2
  have e1 : har (p * ((1 + s) / 2)) (q * ((1 + t) / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - t) / 2)) = har p q - har p q * (s - t) ^ 2 * (p * q / T) := by
    simp only [har, hT]; field_simp; ring
  have h3 : 3 * (p * q) ≤ T := by
    have b1 : |p * s + q * t| ≤ (p + q) / 2 := abs_le.2 ⟨by nlinarith, by nlinarith⟩
    have b2 := sq_le_sq' (abs_le.1 b1).1 (abs_le.1 b1).2
    have : T = (p + q) ^ 2 - (p * s + q * t) ^ 2 := by rw [hT]; ring
    rw [this]; nlinarith [sq_nonneg (p - q)]
  have h4 : p * q / T ≤ 1 / 3 := by rw [div_le_div_iff₀ hT0 (by norm_num)]; linarith
  rw [e1]
  have := mul_le_mul_of_nonneg_left h4 (mul_nonneg (har_nonneg hp hq) (sq_nonneg (s - t)))
  linarith

/-- **One agent, two worlds.** `e`, `e'` is what an act lacks in the one and in the other. If no act is good in both (`far`), and what an act tells of which world it is comes to `κ` times what it lacks (`tells`), then the lack adds up in one of them. Nothing is asked of the agent. -/
theorem pair {L L' : Life H A O} {σ : ℕ → H → A} (hn : L'.next = L.next) {e e' : H → A → ℝ} {D κ : ℝ} (hD : 0 ≤ D) (hκ : 0 ≤ κ) (he : ∀ h a, 0 ≤ e h a) (he' : ∀ h a, 0 ≤ e' h a)
    (far : ∀ h a p q, 0 ≤ p → 0 ≤ q → har p q * D ≤ p * e h a + q * e' h a)
    (tells : ∀ h a p q, 0 ≤ p → 0 ≤ q → har p q - κ * (p * e h a + q * e' h a) ≤ ∑ o, har (p * L.p h a o) (q * L'.p h a o)) {N : ℕ} :
    ∀ n ≤ N, ∀ h p q, 0 ≤ p → 0 ≤ q → n * D * har p q ≤ (1 + N * D * κ) * (p * toll L σ (fun n h => e h (σ n h)) n h + q * toll L' σ (fun n h => e' h (σ n h)) n h)
  | 0, _, h, p, q, _, _ => by simp [toll]
  | n + 1, hnN, h, p, q, hp, hq => by
    set a := σ n h
    set S := p * e h a + q * e' h a with hS
    have hS0 : 0 ≤ S := add_nonneg (mul_nonneg hp (he _ _)) (mul_nonneg hq (he' _ _))
    have hn' : n ≤ N := by omega
    have h1 := sum_le_sum fun o (_ : o ∈ univ) => pair hn hD hκ he he' far tells n hn' (L.next h a o) (p * L.p h a o) (q * L'.p h a o) (σ := σ) (mul_nonneg hp (L.nn _ _ _)) (mul_nonneg hq (L'.nn _ _ _))
    rw [← mul_sum, ← mul_sum] at h1
    have h2 := mul_le_mul_of_nonneg_left (tells h a p q hp hq) (by positivity : 0 ≤ n * D)
    have h3 := far h a p q hp hq
    have h4 : n * D * (κ * S) ≤ N * D * κ * S := by
      have : (n : ℝ) ≤ N := by exact_mod_cast hn'
      calc _ = n * (D * κ * S) := by ring
        _ ≤ N * (D * κ * S) := by gcongr
        _ = _ := by ring
    have e1 : p * toll L σ (fun n h => e h (σ n h)) (n + 1) h + q * toll L' σ (fun n h => e' h (σ n h)) (n + 1) h = S + ∑ o, (p * L.p h a o * toll L σ (fun n h => e h (σ n h)) n (L.next h a o) + q * L'.p h a o * toll L' σ (fun n h => e' h (σ n h)) n (L.next h a o)) := by
      rw [toll, toll, hn, sum_add_distrib, hS]; simp only [mul_assoc, ← mul_sum]; ring
    rw [e1]; push_cast
    linarith
end Pair

/-! ### A round prior -/

section Round
open MeasureTheory Complex
variable {G B X H α : Type*} [Fintype X] [Fintype B] [Nonempty B] {m : ℕ}

/-- `v` is made of `m` points, each on a circle of its own, all circles alike: `2 m` numbers and length 1. -/
noncomputable def dir (t : Fin m → Circle) : Fin m × Bool → ℝ := fun i => (if i.2 then (t i.1 : ℂ).re else (t i.1 : ℂ).im) / √m

lemma dir_sq (hm : 0 < m) (t : Fin m → Circle) : dir t ⬝ᵥ dir t = 1 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  simp only [dotProduct, dir, Fintype.sum_prod_type, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  have : ∀ i, (t i : ℂ).re / √m * ((t i : ℂ).re / √m) + (t i : ℂ).im / √m * ((t i : ℂ).im / √m) = 1 / m := fun i => by
    have h1 := Circle.normSq_coe (t i)
    rw [normSq_apply] at h1
    rw [div_mul_div_comm, div_mul_div_comm, Real.mul_self_sqrt hm'.le, ← add_div, h1]
  simp only [this]; simp; field_simp

/-- What an act's aim has wrong on one circle, squared. -/
noncomputable def off (x : Fin m × Bool → ℝ) (t : Fin m → Circle) (i : Fin m) : ℝ := (x (i, true) - dir t (i, true)) ^ 2 + (x (i, false) - dir t (i, false)) ^ 2

lemma off_nonneg (x : Fin m × Bool → ℝ) (t i) : 0 ≤ off x t i := by unfold off; positivity

lemma off_sum (x : Fin m × Bool → ℝ) (t) : (x - dir t) ⬝ᵥ (x - dir t) = ∑ i, off x t i := by
  simp only [dotProduct, Fintype.sum_prod_type, Fintype.sum_bool, off, Pi.sub_apply, sq]

/-- One circle turned by `u`. -/
noncomputable def turnBy (i : Fin m) (u : Circle) : Fin m → Circle := Pi.mulSingle i u

lemma turn_same (i j : Fin m) (hij : j ≠ i) (u : Circle) (t) : (turnBy i u * t) j = t j := by simp [turnBy, hij]
lemma turn_here (i : Fin m) (u : Circle) (t) : (turnBy i u * t) i = u * t i := by simp [turnBy]

lemma dir_on (hm : 0 < m) (t : Fin m → Circle) (i) : dir t (i, true) ^ 2 + dir t (i, false) ^ 2 = 1 / m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have h1 := Circle.normSq_coe (t i)
  rw [normSq_apply] at h1
  simp only [dir, ite_true, Bool.false_eq_true, ite_false, div_pow, Real.sq_sqrt hm'.le, ← add_div]
  rw [sq, sq, h1]

lemma turn_dot (hm : 0 < m) (x : Fin m × Bool → ℝ) (t) (i : Fin m) (u : Circle) : x ⬝ᵥ dir t - x ⬝ᵥ dir (turnBy i u * t) = (off x (turnBy i u * t) i - off x t i) / 2 := by
  have h1 := dir_on hm t i
  have h2 := dir_on hm (turnBy i u * t) i
  rw [← dotProduct_sub, dotProduct, Fintype.sum_prod_type, sum_eq_single i (fun j _ hj => by simp [dir, turn_same i j hj]) (by simp), Fintype.sum_bool]
  simp only [off, Pi.sub_apply]; linarith

lemma off_norm (x : Fin m × Bool → ℝ) (t : Fin m → Circle) (i) : √(off x t i) = ‖(⟨x (i, true), x (i, false)⟩ : ℂ) - (t i : ℂ) / (√m : ℝ)‖ := by
  rw [Complex.norm_def, normSq_apply]; congr 1
  simp only [off, dir, ite_true, Bool.false_eq_true, ite_false, sub_re, sub_im, div_ofReal_re, div_ofReal_im]; ring

lemma turn_near (x : Fin m × Bool → ℝ) (t) (i : Fin m) (u : Circle) : |√(off x (turnBy i u * t) i) - √(off x t i)| ≤ ‖(u : ℂ) - 1‖ / √m := by
  rw [off_norm, off_norm, turn_here]
  refine (abs_norm_sub_norm_le _ _).trans (le_of_eq ?_)
  rw [show (⟨x (i, true), x (i, false)⟩ : ℂ) - ((u * t i : Circle) : ℂ) / (√m : ℝ) - (⟨x (i, true), x (i, false)⟩ - (t i : ℂ) / (√m : ℝ)) = -(((u : ℂ) - 1) * t i / (√m : ℝ)) by rw [Circle.coe_mul]; ring]
  rw [norm_neg, norm_div, norm_mul, Circle.norm_coe, mul_one, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]

lemma turn_far (x : Fin m × Bool → ℝ) (t) (i : Fin m) (u : Circle) : ‖(u : ℂ) - 1‖ / √m ≤ √(off x t i) + √(off x (turnBy i u * t) i) := by
  rw [off_norm, off_norm, turn_here]
  refine le_trans (le_of_eq ?_) (norm_sub_le _ _)
  rw [show (⟨x (i, true), x (i, false)⟩ : ℂ) - (t i : ℂ) / (√m : ℝ) - (⟨x (i, true), x (i, false)⟩ - ((u * t i : Circle) : ℂ) / (√m : ℝ)) = ((u : ℂ) - 1) * t i / (√m : ℝ) by rw [Circle.coe_mul]; ring]
  rw [norm_div, norm_mul, Circle.norm_coe, mul_one, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]

lemma point {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 4) : ∃ u : Circle, ‖(u : ℂ) - 1‖ ^ 2 = s := by
  have h2 : 0 ≤ 1 - (1 - s / 2) ^ 2 := by nlinarith
  refine ⟨⟨⟨1 - s / 2, √(1 - (1 - s / 2) ^ 2)⟩, ?_⟩, ?_⟩
  · refine mem_sphere_zero_iff_norm.2 ?_
    rw [Complex.norm_def, normSq_mk, Real.mul_self_sqrt h2]; ring_nf; simp
  · rw [Complex.sq_norm, normSq_apply]; simp only [sub_re, sub_im, one_re, one_im, sub_zero]
    rw [Real.mul_self_sqrt h2]; ring

noncomputable scoped instance : MeasurableSpace Circle := borel _
scoped instance : BorelSpace Circle := ⟨rfl⟩

/-- **The prior**: each circle evenly, one apart from the others. It hangs on `m` only. -/
noncomputable def even (m : ℕ) : Measure (Fin m → Circle) := Measure.haarMeasure ⊤

instance : IsProbabilityMeasure (even m) := ⟨by
  have := Measure.haarMeasure_self (K₀ := (⊤ : TopologicalSpace.PositiveCompacts (Fin m → Circle)))
  simpa [even] using this⟩

instance : (even m).IsMulLeftInvariant := by unfold even; infer_instance

lemma dir_cont (i : Fin m × Bool) : Continuous fun t : Fin m → Circle => dir t i := by
  obtain ⟨i, c⟩ := i
  have h1 : Continuous fun t : Fin m → Circle => (t i : ℂ) := continuous_subtypeVal.comp (continuous_apply i)
  cases c
  · exact (Complex.continuous_im.comp h1).div_const _
  · exact (Complex.continuous_re.comp h1).div_const _

variable {Q : Map G B X} {f : G → B → ℝ} {Y : ℝ} {aim : α → Fin m × Bool → ℝ} (hm : 0 < m) (hY : 0 < Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (ha : ∀ a, aim a ⬝ᵥ aim a ≤ 1) {b : H → G} {nx : H → B × α → X × Bool → H}

/-- The world at `t`. -/
noncomputable def at' (Q : Map G B X) (t : Fin m → Circle) : World (body Q α) (X × Bool) := world Q hY hf (dir_sq hm t).le ha

lemma p_cont (g : G) (a : B × α) (o : X × Bool) : Continuous fun t => (at' hm hY hf ha Q t).p g a o := by
  have h1 : Continuous fun t : Fin m → Circle => aim a.2 ⬝ᵥ dir t := continuous_finsetSum _ fun i _ => continuous_const.mul (dir_cont i)
  simp only [at', world]; fun_prop

lemma earn_cont (σ : ℕ → H → B × α) : ∀ n h, Continuous fun t => earn (lives (at' hm hY hf ha Q t) b nx) σ n h
  | 0, _ => continuous_const
  | n + 1, _ => continuous_finsetSum _ fun o _ => (p_cont hm hY hf ha _ _ o).mul (continuous_const.add (earn_cont σ n _))

lemma toll_cont (σ : ℕ → H → B × α) {e : (Fin m → Circle) → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) : ∀ n h, Continuous fun t => toll (lives (at' hm hY hf ha Q t) b nx) σ (e t) n h
  | 0, _ => continuous_const
  | n + 1, h => (he n h).add (continuous_finsetSum _ fun o _ => (p_cont hm hY hf ha _ _ o).mul (toll_cont σ he n _))

lemma toll_sum {A O ι : Type*} [Fintype O] (L : Life H A O) (σ : ℕ → H → A) (s : Finset ι) (e : ι → ℕ → H → ℝ) : ∀ n h, toll L σ (fun n h => ∑ i ∈ s, e i n h) n h = ∑ i ∈ s, toll L σ (e i) n h
  | 0, _ => by simp [toll]
  | n + 1, h => by simp only [toll, toll_sum L σ s e n, sum_add_distrib, mul_sum]; rw [sum_comm]

lemma fine {F : (Fin m → Circle) → ℝ} (h : Continuous F) : Integrable F (even m) := h.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)

/-- One circle: what the aims lack on it, in the mean over the prior. -/
lemma circle_floor {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) (σ : ℕ → H → B × α) (h₀ : H) (i : Fin m) :
    √3 / 4 * Y * √N ≤ ∫ t, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hN0 : (0 : ℝ) < N := by have : 0 < 3 * (m * Y) ^ 2 := by positivity
                               linarith
  have hr : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN0
  have hr2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt hN0.le
  have h32 : √(3 : ℝ) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  set D := 2 * √3 * Y / √N with hD
  have hD0 : 0 < D := by positivity
  have hD2 : N * D * (D / (12 * Y ^ 2)) = 1 := by rw [hD]; field_simp; rw [h32, hr2]; ring
  have hDm : D * m ≤ 4 := by
    refine le_of_sq_le_sq (a := D * m) ?_ (by norm_num)
    rw [hD, show (2 * √3 * Y / √N * m) ^ 2 = 4 * √3 ^ 2 * (m * Y) ^ 2 / √N ^ 2 by field_simp; ring, h32, hr2, div_le_iff₀ hN0]; linarith
  obtain ⟨u, hu⟩ := point (mul_nonneg hD0.le hm'.le) hDm
  have hu' : (‖(u : ℂ) - 1‖ / √m) ^ 2 = D := by rw [div_pow, hu, Real.sq_sqrt hm'.le]; field_simp
  set A := fun t => toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ with hA
  have key : ∀ t, N * D / 4 ≤ A t + A (turnBy i u * t) := fun t => by
    set t' := turnBy i u * t
    have near : ∀ a : B × α, (√(off (aim a.2) t' i) - √(off (aim a.2) t i)) ^ 2 ≤ D := fun a => by
      rw [← hu']; exact sq_le_sq' (by linarith [(abs_le.1 (turn_near (aim a.2) t i u)).1]) (abs_le.1 (turn_near (aim a.2) t i u)).2
    have both : ∀ (a : B × α) p q, 0 ≤ p → 0 ≤ q → har p q * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2 ≤ p * off (aim a.2) t i + q * off (aim a.2) t' i := fun a p q hp hq => by
      have := har_sq hp hq (x := √(off (aim a.2) t i)) (y := √(off (aim a.2) t' i))
      rwa [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at this
    have h1 := pair (L := lives (at' hm hY hf ha Q t) b nx) (L' := lives (at' hm hY hf ha Q t') b nx) (σ := σ) rfl (e := fun _ a => off (aim a.2) t i) (e' := fun _ a => off (aim a.2) t' i) (D := D) (κ := D / (12 * Y ^ 2)) hD0.le (by positivity)
      (fun _ a => off_nonneg _ _ _) (fun _ a => off_nonneg _ _ _)
      (fun _ a p q hp hq => (mul_le_mul_of_nonneg_left (by rw [← hu']; exact pow_le_pow_left₀ (by positivity) (turn_far _ _ _ _) 2) (har_nonneg hp hq)).trans (both a p q hp hq))
      (fun h a p q hp hq => by
        set s := (f (b h) a.1 + aim a.2 ⬝ᵥ dir t) / Y with hs
        set s' := (f (b h) a.1 + aim a.2 ⬝ᵥ dir t') / Y with hs'
        have e1 : ∑ o, har (p * (lives (at' hm hY hf ha Q t) b nx).p h a o) (q * (lives (at' hm hY hf ha Q t') b nx).p h a o) = har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)) := by
          rw [Fintype.sum_prod_type]
          refine Eq.trans (b := ∑ x, Q.c (b h) a.1 x * (har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)))) (sum_congr rfl fun x _ => ?_) (by rw [← sum_mul, Q.one, one_mul])
          rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
          simp only [lives, at', world, ite_true, Bool.false_eq_true, ite_false]
          congr 2 <;> ring
        have h2 := har_step hp hq (half hY hf (dir_sq hm t).le ha (b h) a) (half hY hf (dir_sq hm t').le ha (b h) a)
        rw [e1]
        refine le_trans ?_ h2
        have h3 : (s - s') ^ 2 ≤ D * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2 / (4 * Y ^ 2) := by
          have h4 := turn_dot hm (aim a.2) t i u
          have h5 : s - s' = (√(off (aim a.2) t' i) - √(off (aim a.2) t i)) * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) / (2 * Y) := by
            rw [hs, hs', ← sub_div, add_sub_add_left_eq_sub, h4]
            have e2 := Real.sq_sqrt (off_nonneg (aim a.2) t i)
            have e3 := Real.sq_sqrt (off_nonneg (aim a.2) t' i)
            field_simp; linarith
          rw [h5, div_pow, mul_pow, mul_pow]
          have := mul_le_mul_of_nonneg_right (near a) (sq_nonneg (√(off (aim a.2) t i) + √(off (aim a.2) t' i)))
          rw [show (2 : ℝ) ^ 2 = 4 by norm_num]; gcongr
        have h6 := mul_le_mul_of_nonneg_left h3 (har_nonneg hp hq)
        have h7 := mul_le_mul_of_nonneg_left (both a p q hp hq) (by positivity : 0 ≤ D / (12 * Y ^ 2))
        have e3 : har p q * (D * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2 / (4 * Y ^ 2)) = 3 * (D / (12 * Y ^ 2) * (har p q * (√(off (aim a.2) t i) + √(off (aim a.2) t' i)) ^ 2)) := by field_simp; ring
        rw [e3] at h6; linarith) (N := N) N le_rfl h₀ 1 1 zero_le_one zero_le_one
    rw [hD2] at h1
    simp only [har] at h1
    change _ ≤ (1 + 1) * (1 * A t + 1 * A t') at h1
    linarith
  have c : Continuous A := toll_cont hm hY hf ha σ (fun n h => by unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)) N h₀
  have c' : Continuous fun t => A (turnBy i u * t) := c.comp (continuous_const.mul continuous_id)
  have h1 := integral_mono (μ := even m) (integrable_const (N * D / 4)) ((fine c).add (fine c')) key
  simp only [Pi.add_apply] at h1
  rw [integral_add (fine c) (fine c'), integral_mul_left_eq_self A (turnBy i u)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  have e1 : √3 / 4 * Y * √N = N * D / 8 := by rw [hD]; field_simp; rw [hr2]; ring
  rw [e1]; linarith

/-- **What no agent gets round, under one fixed prior**: `√3 / 16 · d Y √N` with `d = 2 m`. `σ` is any agent on any record that keeps the place; it may be told `f`, and the prior. -/
theorem floor {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) (σ : ℕ → H → B × α) (h₀ : H) :
    √3 / 8 * m * Y * √N ≤ ∫ t, (told Q f N (b h₀) - earn (lives (at' hm hY hf ha Q t) b nx) σ N h₀) ∂even m := by
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => circle_floor hm hY hf ha (b := b) (nx := nx) hN σ h₀ i (Q := Q)
  have co : ∀ i, Continuous fun t => toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ := fun i =>
    toll_cont hm hY hf ha σ (fun n h => by unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)) N h₀
  rw [← integral_finsetSum _ fun i _ => fine (co i)] at h1
  have h2 : ∫ t, 1 / 2 * ∑ i, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ ∂even m ≤ ∫ t, (told Q f N (b h₀) - earn (lives (at' hm hY hf ha Q t) b nx) σ N h₀) ∂even m := by
    have cs : Continuous fun t => ∑ i, toll (lives (at' hm hY hf ha Q t) b nx) σ (fun n h => off (aim (σ n h).2) t i) N h₀ := continuous_finsetSum _ fun i _ => co i
    refine integral_mono (fine (continuous_const.mul cs)) (fine (continuous_const.sub (earn_cont hm hY hf ha σ N h₀))) fun t => ?_
    have h3 := short hY hf (dir_sq hm t).le ha hb σ N h₀
    have e1 : (fun n h => (aim (σ n h).2 - dir t) ⬝ᵥ (aim (σ n h).2 - dir t) / 2) = fun (n : ℕ) (h : H) => 1 / 2 * ∑ i, off (aim (σ n h).2) t i := by funext n h; rw [off_sum]; ring
    rw [e1, toll_mul, toll_sum] at h3
    change earn (lives (at' hm hY hf ha Q t) b nx) σ N h₀ + _ ≤ _ at h3
    simp only; unfold at'; unfold at' at h3; linarith
  rw [integral_const_mul] at h2
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  linarith
end Round

/-! ### A plain agent, the pay of places told -/

section Plain
variable {G B X k : Type*} [Fintype X] [Fintype B] [Nonempty B] [Fintype k] [DecidableEq k] [Nonempty k]

/-- Aims there are: all of length 1 at most. -/
abbrev Ball (k : Type*) [Fintype k] := {a : k → ℝ // a ⬝ᵥ a ≤ 1}

/-- The number that is asked for at the `l`-th act, one after the other. -/
noncomputable def turnOf (k : Type*) [Fintype k] [Nonempty k] (l : ℕ) : k := (Fintype.equivFin k).symm ⟨l % Fintype.card k, Nat.mod_lt _ Fintype.card_pos⟩

noncomputable def axis (l : ℕ) : Ball k := ⟨Pi.single (turnOf k l) 1, by simp⟩

/-- Brought to length 1. -/
noncomputable def unit (S : k → ℝ) : Ball k := ⟨(√(S ⬝ᵥ S))⁻¹ • S, by
  rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← mul_inv, Real.mul_self_sqrt (dot_nonneg S)]
  exact inv_mul_le_one⟩

/-- **A plain memory**: the place, a count, and one sum for each number. While it asks, `n₀` acts long, it adds the aim times what was paid beside `f`. No matrix, no doubt. -/
noncomputable def note (Q : Map G B X) (f : G → B → ℝ) (Y : ℝ) (n₀ : ℕ) (h : G × ℕ × (k → ℝ)) (a : B × Ball k) (o : X × Bool) : G × ℕ × (k → ℝ) :=
  (Q.go h.1 a.1 o.1, if h.2.1 < n₀ then h.2.1 + 1 else h.2.1, if h.2.1 < n₀ then h.2.2 + ((if o.2 then Y else -Y) - f h.1 a.1) • a.2.1 else h.2.2)

/-- **The agent.** It steers by `f`. It asks for each number in turn, `n₀` acts in all, and from then on aims where its sums point. -/
noncomputable def asks (Q : Map G B X) (f : G → B → ℝ) (n₀ : ℕ) : ℕ → G × ℕ × (k → ℝ) → B × Ball k := fun n h => (pick Q f n h.1, if h.2.1 < n₀ then axis h.2.1 else unit h.2.2)

/-- What the sums come to in the mean after `l` acts. -/
noncomputable def goal (v : k → ℝ) (l : ℕ) : k → ℝ := ∑ s ∈ range l, v (turnOf k s) • Pi.single (turnOf k s) 1

lemma goal_round (v : k → ℝ) (r : ℕ) : goal v (r * Fintype.card k) = (r : ℝ) • v := by
  induction r with
  | zero => simp [goal]
  | succ r ih =>
    rw [goal, Nat.succ_mul, sum_range_add, ← goal, ih]
    have h1 : ∀ x, turnOf k (r * Fintype.card k + x) = turnOf k x := fun x => by simp only [turnOf]; congr 2; simp [Nat.add_mod]
    simp only [h1]
    rw [sum_range fun x => v (turnOf k x) • (Pi.single (turnOf k x) 1 : k → ℝ)]
    have h2 : ∑ i : Fin (Fintype.card k), v (turnOf k i) • (Pi.single (turnOf k i) 1 : k → ℝ) = ∑ j, v j • Pi.single j 1 := by
      rw [← (Fintype.equivFin k).symm.sum_comp]
      refine sum_congr rfl fun i _ => ?_
      have : turnOf k i = (Fintype.equivFin k).symm i := by simp only [turnOf]; congr 1; ext; exact Nat.mod_eq_of_lt i.2
      rw [this]
    rw [h2]; push_cast; ext j; simp [Finset.sum_apply, Pi.single_apply]; ring

/-- How much an aim loses that is read off sums that are a little off. -/
lemma unit_near {r : ℝ} (hr : 0 < r) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (S : k → ℝ) : 1 - (unit S).1 ⬝ᵥ v ≤ 2 / r ^ 2 * ((S - r • v) ⬝ᵥ (S - r • v)) := by
  set ρ := √(S ⬝ᵥ S) with hρ
  have h2 : ρ ^ 2 = S ⬝ᵥ S := Real.sq_sqrt (dot_nonneg S)
  have h0 : 0 ≤ ρ := Real.sqrt_nonneg _
  set c := (unit S).1 ⬝ᵥ v with hc
  have h3 : S ⬝ᵥ v = ρ * c := by
    rw [hc]; change _ = ρ * ((ρ⁻¹ • S) ⬝ᵥ v)
    rcases h0.eq_or_lt with e | e
    · rw [← e, sq, zero_mul] at h2
      rw [dotProduct_self_eq_zero.1 h2.symm]; simp
    · rw [smul_dotProduct, smul_eq_mul, mul_inv_cancel_left₀ e.ne']
  have h4 : (S - r • v) ⬝ᵥ (S - r • v) = ρ ^ 2 - 2 * r * (ρ * c) + r ^ 2 := by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm v S, h3, hv, ← h2]; ring
  have h5 := abs_le.1 (aim_le (f := fun (_ _ : Unit) => (0 : ℝ)) (Y := 2) (aim := fun a : Ball k => a.1) (by simp) hv.le (fun a => a.2) (unit S))
  rw [← hc] at h5
  rw [h4, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  rcases le_total 0 c with h | h
  · nlinarith [sq_nonneg (ρ - r * c), mul_nonneg (sq_nonneg r) (mul_nonneg h (by linarith : 0 ≤ 1 - c))]
  · nlinarith [mul_nonneg (mul_nonneg hr.le h0) (neg_nonneg.2 h), sq_nonneg ρ, sq_nonneg r]

variable {Q : Map G B X} {f : G → B → ℝ} {v : k → ℝ} {Y : ℝ} (hY : 0 < Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (hv : v ⬝ᵥ v = 1)

/-- **What it loses**, in every world: 2 an act while it asks, then what `r` answers to each number leave open. -/
theorem asks_loss {r : ℕ} (hr : 0 < r) (n h) (hl : h.2.1 ≤ r * Fintype.card k) :
    told Q f n h.1 - earn (lives (world Q (aim := fun a : Ball k => a.1) hY hf hv.le fun a => a.2) Prod.fst (note Q f Y (r * Fintype.card k))) (asks Q f (r * Fintype.card k)) n h ≤
      2 * ((r * Fintype.card k : ℕ) - h.2.1 : ℝ) + n * (2 / (r : ℝ) ^ 2 * ((h.2.2 - goal v h.2.1) ⬝ᵥ (h.2.2 - goal v h.2.1) + ((r * Fintype.card k : ℕ) - h.2.1 : ℝ) * Y ^ 2)) := by
  have hr' : (0 : ℝ) < r := Nat.cast_pos.2 hr
  set n₀ := r * Fintype.card k with hn₀
  set W := world Q (aim := fun a : Ball k => a.1) hY hf hv.le fun a => a.2 with hW
  induction n generalizing h with
  | zero =>
    have : (h.2.1 : ℝ) ≤ n₀ := by exact_mod_cast hl
    simp only [told, plan, earn]; push_cast; linarith
  | succ n ih =>
    obtain ⟨g, l, S⟩ := h
    simp only at hl ⊢
    set a := asks (k := k) Q f n₀ n (g, l, S) with ha
    have ha1 : a.1 = pick Q f n g := rfl
    have hp : ∑ o, W.p g a o * W.pay g a o = f g a.1 + a.2.1 ⬝ᵥ v := mean_pay hY hf hv.le (fun a : Ball k => a.2) g a
    have hm := W.moves g a (told Q f n)
    have e1 : told Q f (n + 1) g - earn (lives W Prod.fst (note Q f Y n₀)) (asks Q f n₀) (n + 1) (g, l, S) = (1 - a.2.1 ⬝ᵥ v) + ∑ o, W.p g a o * (told Q f n (Q.go g a.1 o.1) - earn (lives W Prod.fst (note Q f Y n₀)) (asks Q f n₀) n (note Q f Y n₀ (g, l, S) a o)) := by
      rw [earn, told, HeldPlan.plan_pick, ← ha1]
      change _ - ∑ o, W.p g a o * (W.pay g a o + earn (lives W Prod.fst (note Q f Y n₀)) (asks Q f n₀) n (note Q f Y n₀ (g, l, S) a o)) = _
      change ∑ o, W.p g a o * told Q f n (Q.go g a.1 o.1) = ∑ x, Q.c g a.1 x * told Q f n (Q.go g a.1 x) at hm
      simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, hp, hm]
      simp only [told, mul_add, sum_add_distrib, ← sum_mul, Q.one, one_mul]; push_cast; ring
    rw [e1]
    rcases hl.lt_or_eq with hlt | heq
    · -- it asks
      have hl' : (l : ℝ) + 1 ≤ n₀ := by exact_mod_cast hlt
      have ea : a.2 = axis l := by rw [ha]; exact ite_eq_left hlt
      set x := a.2.1 with hx
      have x1 : x ⬝ᵥ x = 1 := by rw [hx, ea]; simp [axis]
      have xv : x ⬝ᵥ v = v (turnOf k l) := by rw [hx, ea]; simp [axis]
      have eg : goal v (l + 1) = goal v l + (x ⬝ᵥ v) • x := by rw [goal, sum_range_succ, ← goal, xv, hx, ea]; rfl
      set e := S - goal v l with he
      have en : ∀ o, note Q f Y n₀ (g, l, S) a o = (Q.go g a.1 o.1, l + 1, S + (W.pay g a o - f g a.1) • x) := fun o => by simp only [note]; rw [ite_eq_left hlt, ite_eq_left hlt]; rfl
      have h1 : ∀ o, told Q f n (Q.go g a.1 o.1) - earn (lives W Prod.fst (note Q f Y n₀)) (asks Q f n₀) n (note Q f Y n₀ (g, l, S) a o) ≤
          2 * ((n₀ : ℝ) - (l + 1)) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ x) * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) + (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2)) := fun o => by
        have := ih (Q.go g a.1 o.1, l + 1, S + (W.pay g a o - f g a.1) • x) hlt
        rw [en]
        have e2 : S + (W.pay g a o - f g a.1) • x - goal v (l + 1) = e + (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) • x := by rw [eg, he]; ext j; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
        simp only [e2] at this
        refine this.trans (le_of_eq ?_)
        simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, x1, dotProduct_comm x e]; push_cast; ring
      have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (W.nn g a o)
      have v0 : ∑ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) = 0 := by simp only [mul_sub, sum_sub_distrib, hp, ← sum_mul, W.one]; ring
      have v1 : ∑ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 ≤ Y ^ 2 := by
        have e3 : ∀ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 = W.p g a o * Y ^ 2 - 2 * (f g a.1 + x ⬝ᵥ v) * (W.p g a o * W.pay g a o) + W.p g a o * (f g a.1 + x ⬝ᵥ v) ^ 2 := fun o => by
          have : W.pay g a o ^ 2 = Y ^ 2 := by simp only [hW, world]; split_ifs <;> ring
          rw [← this]; ring
        simp only [e3, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, W.one, hp]; nlinarith [sq_nonneg (f g a.1 + x ⬝ᵥ v)]
      have e4 : ∑ o, W.p g a o * (2 * ((n₀ : ℝ) - (l + 1)) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ x) * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) + (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) =
          2 * ((n₀ : ℝ) - (l + 1)) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ x) * (∑ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v))) + ∑ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2)) := by
        have : ∀ o, W.p g a o * (2 * ((n₀ : ℝ) - (l + 1)) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ x) * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) + (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) =
            W.p g a o * (2 * ((n₀ : ℝ) - (l + 1)) + n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - (l + 1)) * Y ^ 2))) + n * (2 / (r : ℝ) ^ 2) * (2 * (e ⬝ᵥ x)) * (W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v))) + n * (2 / (r : ℝ) ^ 2) * (W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2) := fun o => by ring
        simp only [this, sum_add_distrib, ← mul_sum, ← sum_mul, W.one]; ring
      rw [e4, v0] at h2
      have h3 : n * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ x) * 0 + ∑ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2)) ≤ ((n + 1 : ℕ) : ℝ) * (2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - l) * Y ^ 2)) := by
        have q0 : 0 ≤ 2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - l) * Y ^ 2) := mul_nonneg (by positivity) (add_nonneg (dot_nonneg _) (mul_nonneg (by linarith) (sq_nonneg _)))
        have q1 : 2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + 2 * (e ⬝ᵥ x) * 0 + ∑ o, W.p g a o * (W.pay g a o - (f g a.1 + x ⬝ᵥ v)) ^ 2 + ((n₀ : ℝ) - (l + 1)) * Y ^ 2) ≤ 2 / (r : ℝ) ^ 2 * (e ⬝ᵥ e + ((n₀ : ℝ) - l) * Y ^ 2) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        have := mul_le_mul_of_nonneg_left q1 (Nat.cast_nonneg (α := ℝ) n)
        push_cast; linarith
      have h4 := (abs_le.1 (aim_le (aim := fun a : Ball k => a.1) hf hv.le (fun a => a.2) a.2)).1
      linarith
    · -- it has asked
      have ea : a.2 = unit S := by rw [ha]; exact ite_eq_right heq.not_lt
      have en : ∀ o, note Q f Y n₀ (g, l, S) a o = (Q.go g a.1 o.1, l, S) := fun o => by simp only [note]; rw [ite_eq_right heq.not_lt, ite_eq_right heq.not_lt]
      have h1 : ∀ o, told Q f n (Q.go g a.1 o.1) - earn (lives W Prod.fst (note Q f Y n₀)) (asks Q f n₀) n (note Q f Y n₀ (g, l, S) a o) ≤ n * (2 / (r : ℝ) ^ 2 * ((S - goal v l) ⬝ᵥ (S - goal v l))) := fun o => by
        have := ih (Q.go g a.1 o.1, l, S) hl
        rw [en]; simp only [heq] at this ⊢; linarith
      have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (h1 o) (W.nn g a o)
      rw [← sum_mul, W.one, one_mul] at h2
      have h3 := unit_near hr' hv S
      rw [← ea, ← goal_round v r, ← hn₀] at h3
      simp only [heq] at h2 h3 ⊢; push_cast; linarith

/-- With `Y √N` questions to each number: `4 d Y √N + 2 d`, in every world. -/
theorem asks_most (N : ℕ) (hN : 0 < N) (g₀ : G) :
    told Q f N g₀ - earn (lives (world Q (aim := fun a : Ball k => a.1) hY hf hv.le fun a => a.2) Prod.fst (note Q f Y (⌈Y * √N⌉₊ * Fintype.card k))) (asks Q f (⌈Y * √N⌉₊ * Fintype.card k)) N (g₀, 0, 0) ≤
      4 * Fintype.card k * (Y * √N) + 2 * Fintype.card k := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hx : 0 < Y * √N := mul_pos hY (Real.sqrt_pos.2 hN')
  have hx2 : (Y * √N) ^ 2 = N * Y ^ 2 := by rw [mul_pow, Real.sq_sqrt hN'.le]; ring
  have hr : 0 < ⌈Y * √N⌉₊ := Nat.ceil_pos.2 hx
  have h1 := asks_loss (Q := Q) hY hf hv hr N (g₀, 0, 0) (Nat.zero_le _)
  have r1 := Nat.le_ceil (Y * √N)
  have r2 := (Nat.ceil_lt_add_one hx.le).le
  set r := (⌈Y * √N⌉₊ : ℝ) with hrd
  have r0 : 0 < r := hx.trans_le r1
  simp only [goal, range_zero, sum_empty, sub_zero, dotProduct_zero, zero_add] at h1
  push_cast at h1
  rw [← hrd] at h1
  refine h1.trans ?_
  have hd : (0 : ℝ) ≤ Fintype.card k := Nat.cast_nonneg _
  have e1 : (N : ℝ) * (2 / r ^ 2 * ((r * Fintype.card k - 0) * Y ^ 2)) = 2 * Fintype.card k * ((Y * √N) ^ 2 / r) := by rw [hx2]; field_simp; ring
  have e2 : (Y * √N) ^ 2 / r ≤ Y * √N := by rw [div_le_iff₀ r0, sq]; exact mul_le_mul_of_nonneg_left r1 hx.le
  rw [e1]
  have := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ 2 * (Fintype.card k : ℝ))
  have := mul_le_mul_of_nonneg_left r2 (by positivity : 0 ≤ 2 * (Fintype.card k : ℝ))
  linarith
end Plain

section Ratio
open MeasureTheory
variable {G B X H : Type*} [Fintype X] [Fintype B] [Nonempty B] {m : ℕ} {Q : Map G B X} {f : G → B → ℝ} {Y : ℝ}

lemma ball_ok (a : Ball (Fin m × Bool)) : a.1 ⬝ᵥ a.1 ≤ 1 := a.2

/-- **Near Bayes, by a plain memory.** In every world of the class the agent that asks first loses at most 43 times what ANY agent, on any record that keeps the place, loses in the mean over the prior. `43` hangs on nothing: not on `N`, `m`, the body or the pay of places. -/
theorem ratio (hm : 0 < m) (hY : 2 ≤ Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) {b : H → G} {nx : H → B × Ball (Fin m × Bool) → X × Bool → H} (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) (σ : ℕ → H → B × Ball (Fin m × Bool)) (h₀ : H) (t : Fin m → Circle) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    told Q f N (b h₀) - earn (lives (at' hm (two_pos.trans_le hY) hf ball_ok Q t) Prod.fst (note Q f Y (⌈Y * √N⌉₊ * Fintype.card (Fin m × Bool)))) (asks Q f (⌈Y * √N⌉₊ * Fintype.card (Fin m × Bool))) N (b h₀, 0, 0) ≤
      43 * ∫ t, (told Q f N (b h₀) - earn (lives (at' hm (two_pos.trans_le hY) hf ball_ok Q t) b nx) σ N h₀) ∂even m := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  have hY0 : 0 < Y := two_pos.trans_le hY
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hN0 : (0 : ℝ) < N := by have : 0 < 3 * (m * Y) ^ 2 := by positivity
                               linarith
  have h1 := floor hm hY0 hf ball_ok hN hb σ h₀
  have h2 := asks_most (Q := Q) hY0 hf (dir_sq hm t) N (by exact_mod_cast hN0) (b h₀)
  refine h2.trans ?_
  have h3 : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp; ring
  rw [h3]
  have h4 : 3.46 ≤ Y * √N := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt hN0.le]
    have e1 : 2 ≤ m * Y := by nlinarith
    have e2 : 3 ≤ (N : ℝ) := by nlinarith
    nlinarith
  have h5 : 1.73 ≤ √(3 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)
  have h6 : √3 / 8 * m * Y * √N = √3 / 8 * (m * (Y * √N)) := by ring
  rw [h6] at h1
  have h7 : 0 ≤ m * (Y * √N) := by positivity
  have h8 : (m : ℝ) * 3.46 ≤ m * (Y * √N) := by gcongr
  have h9 := mul_le_mul_of_nonneg_right h5 h7
  linarith

/-- What one gets for nothing: who steers as is best and never aims loses `N`. -/
theorem idle {v : Fin m × Bool → ℝ} (hY : 0 < Y) (hf : ∀ g b, |f g b| ≤ Y / 2 - 1) (hv : v ⬝ᵥ v ≤ 1) {b : H → G} {nx : H → B × Ball (Fin m × Bool) → X × Bool → H} (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) (N h) :
    told Q f N (b h) - earn (lives (world Q hY hf hv ball_ok) b nx) (fun n h => (pick Q f n (b h), ⟨0, by simp⟩)) N h = N := by
  rw [steady hY hf hv ball_ok hb]; simp [told]
end Ratio

/-! ### The pay of places not told either -/

section Moves
open MeasureTheory
variable {G B X H j : Type*} [Fintype X] [Fintype B] [Nonempty B] [Fintype j] [DecidableEq j] {m : ℕ} {Q : Map G B X} {ψ : G → B → j → ℝ} {z : j → ℝ} {Y : ℝ}

lemma two_dot {i k : Type*} [Fintype i] [Fintype k] (x z : i → ℝ) (a v : k → ℝ) : Sum.elim x a ⬝ᵥ Sum.elim z v = x ⬝ᵥ z + a ⬝ᵥ v := by simp [dotProduct]

/-- Finitely many aims do, for an agent that is told `N`. -/
lemma net (k : Type*) [Fintype k] {η : ℝ} (hη : 0 < η) : ∃ s : Finset (k → ℝ), (∀ a ∈ s, a ⬝ᵥ a ≤ 1) ∧ ∀ v : k → ℝ, v ⬝ᵥ v = 1 → ∃ a ∈ s, 1 - a ⬝ᵥ v ≤ η := by
  have bd : ∀ v : k → ℝ, v ⬝ᵥ v ≤ 1 → ∀ i, |v i| ≤ 1 := fun v hv i => by
    have := single_le_sum (f := fun i => v i * v i) (fun i _ => mul_self_nonneg _) (mem_univ i)
    have h2 : v i ^ 2 ≤ (1 : ℝ) ^ 2 := by simp only [dotProduct] at hv; rw [sq, one_pow]; exact this.trans hv
    exact abs_le_of_sq_le_sq h2 zero_le_one
  have hK : IsCompact {v : k → ℝ | v ⬝ᵥ v ≤ 1} := by
    refine Metric.isCompact_of_isClosed_isBounded (isClosed_le (continuous_finsetSum _ fun i _ => (continuous_apply i).mul (continuous_apply i)) continuous_const) ((Metric.isBounded_closedBall (x := (0 : k → ℝ)) (r := 1)).subset fun v hv => ?_)
    rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg zero_le_one]; exact bd v hv
  have hε : 0 < η / (Fintype.card k + 1) := by positivity
  obtain ⟨t, h1, h2, h3⟩ := hK.finite_cover_balls hε
  refine ⟨h2.toFinset, fun a ha => h1 (by simpa using ha), fun v hv => ?_⟩
  obtain ⟨a, ha, hav⟩ := Set.mem_iUnion₂.1 (h3 (show v ∈ {v : k → ℝ | v ⬝ᵥ v ≤ 1} from hv.le))
  refine ⟨a, by simpa using ha, ?_⟩
  rw [← hv, ← sub_dotProduct]
  have h4 : ∀ i, (v - a) i * v i ≤ η / (Fintype.card k + 1) := fun i => by
    have h5 : |(v - a) i| ≤ η / (Fintype.card k + 1) := (norm_le_pi_norm (v - a) i).trans (by rw [← dist_eq_norm]; exact (Metric.mem_ball.1 hav).le)
    calc _ ≤ |(v - a) i| * |v i| := by rw [← abs_mul]; exact le_abs_self _
      _ ≤ η / (Fintype.card k + 1) * 1 := mul_le_mul h5 (bd v hv.le i) (abs_nonneg _) hε.le
      _ = _ := mul_one _
  calc _ ≤ ∑ _i : k, η / (Fintype.card k + 1) := sum_le_sum fun i _ => h4 i
    _ = Fintype.card k * (η / (Fintype.card k + 1)) := by simp
    _ ≤ η := by rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith

/-- Keys: those of the place and the steering, and the aim. -/
def keys (ψ : G → B → j → ℝ) (s : Finset (Fin m × Bool → ℝ)) (g : G) (a : B × s) : j ⊕ (Fin m × Bool) → ℝ := Sum.elim (ψ g a.1) a.2.1

/-- What `HeldPlan.chancy_near` gives here: `d = |j| + 2 m`, keys of `K + 1`, pay off its mean by `3 Y / 2`, a range of `Y`. -/
noncomputable def most (j : Type*) [Fintype j] (m : ℕ) (S K Y τ v : ℝ) (N : ℕ) : ℝ :=
  2 * √(2 * reach (j ⊕ (Fin m × Bool)) 0 (3 / 2 * Y) S (K + 1) v N) * (√(K + 1) * (nats (j ⊕ (Fin m × Bool)) (K + 1) v N / Real.log 2) + √(N * (v * (nats (j ⊕ (Fin m × Bool)) (K + 1) v N / Real.log 2)))) + 2 * N * 0 + 2 * (τ * Y) * (nats (j ⊕ (Fin m × Bool)) (K + 1) v N / Real.log 2 + 1) + Y

/-- **`chancy`'s agent in this class**: neither what places pay nor the direction is told. In every world. -/
theorem moves (hm : 0 < m) (hY : 0 < Y) {S K v τ : ℝ} (hv : 0 < v) {near : G → G → ℝ} (body' : Near Q τ near) (hK : ∀ g b, ψ g b ⬝ᵥ ψ g b ≤ K) (hK0 : 0 ≤ K) {N : ℕ} (hN : 0 < N) :
    ∃ (s : Finset (Fin m × Bool → ℝ)) (hs : ∀ a ∈ s, a ⬝ᵥ a ≤ 1) (_ : Nonempty s), ∀ (z : j → ℝ) (hf : ∀ g b, |ψ g b ⬝ᵥ z| ≤ Y / 2 - 1), z ⬝ᵥ z + 1 ≤ S ^ 2 → ∀ (t : Fin m → Circle) (g₀ : G),
      told Q (fun g b => ψ g b ⬝ᵥ z) N g₀ - earn ((at' hm hY hf (fun a : s => hs a.1 a.2) Q t).life (filter (keys ψ s) v 0 (reach (j ⊕ (Fin m × Bool)) 0 (3 / 2 * Y) S (K + 1) v N) (-(Y / 2)) Y))
        (agent (body Q s) (filter (keys ψ s) v 0 (reach (j ⊕ (Fin m × Bool)) 0 (3 / 2 * Y) S (K + 1) v N) (-(Y / 2)) Y)) N (g₀, (1, 0), (1, 0)) ≤ most j m S K Y τ v N + 1 := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  obtain ⟨s, hs, hnet⟩ := net (Fin m × Bool) (η := 1 / N) (by positivity)
  obtain ⟨a₀, ha₀, -⟩ := hnet _ (dir_sq hm fun _ => 1)
  have ne : Nonempty s := ⟨⟨a₀, ha₀⟩⟩
  refine ⟨s, hs, ne, fun z hf hS t g₀ => ?_⟩
  set f := fun g b => ψ g b ⬝ᵥ z with hfd
  set W := at' hm hY hf (fun a : s => hs a.1 a.2) Q t with hW
  set I := filter (keys ψ s) v 0 (reach (j ⊕ (Fin m × Bool)) 0 (3 / 2 * Y) S (K + 1) v N) (-(Y / 2)) Y
  obtain ⟨a, ha, hav⟩ := hnet _ (dir_sq hm t)
  have hr : ∀ g a, W.r g a = f g a.1 + a.2.1 ⬝ᵥ dir t := fun g a => mean_pay hY hf (dir_sq hm t).le (fun a : s => hs a.1 a.2) g a
  have hr2 : ∀ g a, |W.r g a| ≤ Y / 2 := fun g a => by
    have := half hY hf (dir_sq hm t).le (fun a : s => hs a.1 a.2) g a
    rw [abs_div, abs_of_pos hY, div_le_iff₀ hY] at this; rw [hr]; linarith
  have h1 := chancy_near (W := W) (φ := keys ψ s) (w := Sum.elim z (dir t)) (v := v) (ζ := 0) (Y := 3 / 2 * Y) (S := S) (B := K + 1) (lo := -(Y / 2)) (R := Y) (τ := τ) (f := near) (g₀ := g₀) (N := N)
    ⟨body'.pos, body'.most, fun g' g h => by obtain ⟨b, hb⟩ := body'.step g' g h; exact ⟨(b, ⟨a, ha⟩), hb⟩⟩ hv (by positivity) le_rfl hN (by positivity)
    (fun g a => by rw [hr, keys, two_dot]; simp [hfd])
    (fun g a o _ => by
      have h2 := abs_le.1 (hr2 g a)
      have h3 : W.pay g a o = Y ∨ W.pay g a o = -Y := by simp only [hW, at', world]; split_ifs <;> simp
      rcases h3 with e | e <;> rw [e] <;> exact abs_le.2 ⟨by linarith, by linarith⟩)
    (by rw [two_dot, dir_sq hm]; exact hS)
    (fun g a => by rw [keys, two_dot]; exact add_le_add (hK _ _) (hs _ a.2.2)) rfl
    (fun g a => (abs_le.1 (hr2 g a)).1) (fun g a => by linarith [(abs_le.1 (hr2 g a)).2]) (over_life W I) (fun n h => (pick Q f n h.1, ⟨a, ha⟩)) (x₀ := (g₀, (1, 0), (1, 0))) rfl
  have h2 := steady hY hf (dir_sq hm t).le (fun a : s => hs a.1 a.2) (b := Prod.fst) (nx := (W.life I).next) (fun _ _ _ => rfl) (⟨a, ha⟩ : s) N (g₀, (1, 0), (1, 0)) (Q := Q)
  change earn (W.life I) (fun n h => (pick Q f n h.1, ⟨a, ha⟩)) N (g₀, (1, 0), (1, 0)) = _ at h2
  rw [h2] at h1
  have h3 := mul_le_mul_of_nonneg_left hav hN'.le
  rw [mul_one_div_cancel hN'.ne', mul_sub, mul_one] at h3
  rw [told, most]; simp only at h1 h3 ⊢; linarith

/-- **Near Bayes with moves, chance and places whose pay no one told.** Any agent, on any record that keeps the place, with any aims and told `z` as well, loses in the mean over the directions at least what the one agent loses in every world, over this factor. So also for any law of `z`. -/
theorem ratio_moves (hm : 0 < m) (hY : 0 < Y) {S K v τ : ℝ} (hv : 0 < v) {near : G → G → ℝ} (body' : Near Q τ near) (hK : ∀ g b, ψ g b ⬝ᵥ ψ g b ≤ K) (hK0 : 0 ≤ K) {N : ℕ} (hN : 3 * (m * Y) ^ 2 ≤ 4 * N) :
    ∃ (s : Finset (Fin m × Bool → ℝ)) (hs : ∀ a ∈ s, a ⬝ᵥ a ≤ 1) (_ : Nonempty s), ∀ (z : j → ℝ) (hf : ∀ g b, |ψ g b ⬝ᵥ z| ≤ Y / 2 - 1), z ⬝ᵥ z + 1 ≤ S ^ 2 →
      ∀ {b : H → G} {nx : H → B × Ball (Fin m × Bool) → X × Bool → H} (_ : ∀ h a o, b (nx h a o) = Q.go (b h) a.1 o.1) (σ : ℕ → H → B × Ball (Fin m × Bool)) (h₀ : H) (t : Fin m → Circle),
      told Q (fun g b => ψ g b ⬝ᵥ z) N (b h₀) - earn ((at' hm hY hf (fun a : s => hs a.1 a.2) Q t).life (filter (keys ψ s) v 0 (reach (j ⊕ (Fin m × Bool)) 0 (3 / 2 * Y) S (K + 1) v N) (-(Y / 2)) Y))
        (agent (body Q s) (filter (keys ψ s) v 0 (reach (j ⊕ (Fin m × Bool)) 0 (3 / 2 * Y) S (K + 1) v N) (-(Y / 2)) Y)) N (b h₀, (1, 0), (1, 0)) ≤
      (most j m S K Y τ v N + 1) / (√3 / 8 * m * Y * √N) * ∫ t, (told Q (fun g b => ψ g b ⬝ᵥ z) N (b h₀) - earn (lives (at' hm hY hf ball_ok Q t) b nx) σ N h₀) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hN0 : (0 : ℝ) < N := by have : 0 < 3 * (m * Y) ^ 2 := by positivity
                               linarith
  obtain ⟨s, hs, ne, h⟩ := moves (ψ := ψ) (S := S) (N := N) hm hY hv body' hK hK0 (by exact_mod_cast hN0)
  refine ⟨s, hs, ne, fun z hf hS b nx hb σ h₀ t => ?_⟩
  have h1 := floor hm hY hf ball_ok hN hb σ h₀ (Q := Q)
  have h2 := h z hf hS t (b h₀)
  have h3 : 0 < √3 / 8 * m * Y * √N := by positivity
  have h4 : 0 ≤ most j m S K Y τ v N + 1 := by
    have n0 := nats_nonneg (k := j ⊕ (Fin m × Bool)) hv (by linarith : 0 ≤ K + 1) N
    have t0 : 0 ≤ τ := (body'.pos (b h₀) (b h₀)).trans (body'.most _ _)
    have l0 : 0 < Real.log 2 := Real.log_pos (by norm_num)
    unfold most; positivity
  refine h2.trans ?_
  rw [div_mul_eq_mul_div, le_div_iff₀ h3]
  exact mul_le_mul_of_nonneg_left h1 h4
end Moves
end NearBest
end Bamdp
#print axioms Bamdp.NearBest.told_met
#print axioms Bamdp.NearBest.short
#print axioms Bamdp.NearBest.pair
#print axioms Bamdp.NearBest.circle_floor
#print axioms Bamdp.NearBest.floor
#print axioms Bamdp.NearBest.unit_near
#print axioms Bamdp.NearBest.asks_loss
#print axioms Bamdp.NearBest.asks_most
#print axioms Bamdp.NearBest.ratio
#print axioms Bamdp.NearBest.idle
#print axioms Bamdp.NearBest.net
#print axioms Bamdp.NearBest.moves
#print axioms Bamdp.NearBest.ratio_moves
#print axioms Bamdp.NearBest.steady
