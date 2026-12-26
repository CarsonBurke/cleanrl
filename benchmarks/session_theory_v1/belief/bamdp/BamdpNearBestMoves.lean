import BamdpNearBest
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Where living well teaches, the mean alone is near Bayes; in the same body kept still it isn't

**The body** (`kicked`). A place is `x`, `d = 2 m` numbers, none above `L`. An act means to go to `y` and comes down at `z = y + δ · (a fair sign for each direction)`, so `x' = x + a + noise`. It pays `C + z · v - |z|² / 2 - c |y - x|² / 2` in the mean: but for a constant, minus half the square of how far `z` is from a hidden target `v`, less the cost of the step. Pay is seen as `Y` or `- Y`. The kick is seen. `v` and its prior are those of `BamdpNearBest`: one law for all `N`. Moves, `C`, `c`, `δ` are known.

* `lacks`: **what any agent loses against who is told `v` is a sum of squares, exactly**: at each act, how far it is from the best act there, which is part of the way from `x` to `v` (`best`). `told_does`.
* `kick_shows`: the pay goes with the kick as `v - y` in the mean, whatever the act. That is the free lesson.
* `floor`, `floor_log`: any agent, on any record that keeps the place, loses `~ log N` in the mean (`floor` has `d Y² / L²` before it once `N` is beyond that). A log and no constant, for Bayes too.
* `ratio`: **the agent `sure` loses at most `64 / 3 · (L / δ)²` times what any agent does, in every world and for every `N`**. No log between them and nothing added. `sure_log` is its loss, `(1 + c) / 2 · (6 + d Y² / δ² · (1 + log N))`. It needs `(1 + c) δ ≤ L - 1 / √m`; then `L / δ ≥ 1 + c + 1 / (δ √m)`, which hangs on how large the kicks are beside the target and not on `d`.
* **`sure` acts as if its mean were the truth.** No doubt, no questions, no phases. One write at every act, one sum a number, no matrix: `y + pay · kick / δ`, a plain mean, cut to `1 / √m`. It is told `N`, `c`, `δ` and `m`.

**The same body with `δ = 0`.**
* `still_floor`: any agent loses `7 √3 / 160 · d Y √N - c / 2`, from `N ≥ 3 d² Y²` on. On the best way the pay shows nothing across. `Dear` is what a body must be like for this, `dear` the floor for all such.
* `stuck`, `sure_stuck`: from the middle, an agent that lives by its mean alone never leaves it and earns half of what is there, in every world: what is seen there is the same in all of them (`blind`).

**So the line is not whether there is chance in the moves, but whether it throws the body across**, in every direction the best act hangs on. In `BamdpNearBestWalk` there is chance, it throws to one place, and the floor is `√N`.

**Held against what would make it empty.** The prior is the same for all `N`. Agents aren't alike: with the guess held at 0 one loses `~ N / 2`. `c = 1 / 4`, `C = 1 / 2`, kicks as large as the radius of a circle (`δ = 1 / √m`, `L = 2.25 / √m`, `Y = 21.6`), where the factor is 108; losses of `sure` and of the same agent with a full filter are drawn (job 47910):

      d     N      floor   guess 0   guess 0 / floor   sure    filter   still_floor
      2     10⁴    32      5000      158               1300    1020     327
      2     10⁶    52      500000    9700              3020    2810     3276
      10    10⁴    448     5000      11                7930    4130     (N too small)
      10    10⁶    946     500000    529               45100   37400    16378

  At `d = 10`, `N = 10⁴` it says nothing, and there `sure` does worse than who never learns. Drawn, `sure` is 18 to 58 times above the floor. With kicks half as large the factor is 225, drawn 27 to 135. With no kicks the filter's mean gets nowhere from a corner either: 4997 of 5000 lost at `N = 10⁴`, 49876 of 50000 at `10⁵`.

What it does not say.
* **The kicks are free only because no one chose them.** They cost who is told too (`worn`, `(1 + pull) / 2 · δ²` a direction and act) and all losses are beside that. A body that has to shake itself pays it: by hand, `N d δ²` against `d Y² / δ² · log N` is `d Y √(N log N)` at best, `√N` again.
* The factor grows as `1 / δ²`, so once `δ²` is under about `Y log N / √N` `sure_log` is worse than `d Y √N`. What is best in between isn't shown.
* All directions are kicked alike and at once, and moves are `x + a`. A body kicked in some directions only should owe `√N` in the others; by hand, not shown.
* `sure` writes at the kick and not at the place. A plain mean of pay times place would be wrong, since places go with what it believes. The filter needs no such care; it is drawn here and not proved.
* The pay is smooth in the hidden numbers and there is one hump, so the best act turns smoothly with `v`. With finitely many ways to go nothing here holds.
* `|v|` is known and only cuts the guess and the box. The mean pay is known but for `v`; if `|v|²` counts in it one more number is hidden.
* `Y` bounds the pay in the whole box (`fits`), so it is large and early losses with it.

Known, from memory and not looked up: in linear-quadratic control with hidden moves certainty equivalence has regret of order `√N` in general (Mania, Tu, Recht 2019; Simchowitz, Foster 2020) and `log N` where the noise excites what must be learned (Lai, Wei 1987; Cassel, Cohen, Koren 2020). Here the pay is hidden and not the moves. The write is the score-function estimate of a gradient with the body's own noise for the draws. `lacks` is the usual completing of the square. I didn't search for the factor against any agent.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NearBestMoves
open Ladder LossyMemory Account HeldPlan NearBest

/-! ### Any body -/

section Seen
variable {G A X H : Type*} [Fintype X]

/-- A world on any known moves: the mean pay is `r`, seen as `Y` or `- Y`. -/
noncomputable def seen (Q : Map G A X) {r : G → A → ℝ} {Y : ℝ} (hY : 0 < Y) (hr : ∀ g a, |r g a| ≤ Y / 2) : World Q (X × Bool) where
  p g a o := Q.c g a o.1 * ((1 + (if o.2 then 1 else -1) * (r g a / Y)) / 2)
  pay _ _ o := if o.2 then Y else -Y
  come g a o := Q.go g a o.1
  nn g a o := by
    have h1 : |r g a / Y| ≤ 1 := by rw [abs_div, abs_of_pos hY, div_le_one hY]; linarith [hr g a]
    have h2 := abs_le.1 h1
    refine mul_nonneg (Q.nn _ _ _) ?_
    split_ifs <;> linarith
  one g a := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun x _ => ?_) (Q.one g a)
    rw [Fintype.sum_bool]; simp only [ite_true, Bool.false_eq_true, ite_false]; ring
  moves g a F := by
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun x _ => ?_
    rw [Fintype.sum_bool]; simp only [ite_true, Bool.false_eq_true, ite_false]; ring

variable {Q : Map G A X} {r : G → A → ℝ} {Y : ℝ} (hY : 0 < Y) (hr : ∀ g a, |r g a| ≤ Y / 2)

lemma seen_pay (g a) : ∑ o, (seen Q hY hr).p g a o * (seen Q hY hr).pay g a o = r g a := by
  rw [Fintype.sum_prod_type]
  refine Eq.trans (sum_congr rfl fun x _ => ?_) (by rw [← sum_mul, Q.one, one_mul] : ∑ x, Q.c g a x * r g a = r g a)
  rw [Fintype.sum_bool]; simp only [seen, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring

/-- One act on. -/
lemma earn_step {b : H → G} {nx : H → A → X × Bool → H} (σ : ℕ → H → A) (n h) : earn (lives (seen Q hY hr) b nx) σ (n + 1) h =
    r (b h) (σ n h) + ∑ o, (seen Q hY hr).p (b h) (σ n h) o * earn (lives (seen Q hY hr) b nx) σ n (nx h (σ n h) o) := by
  rw [← seen_pay (Q := Q) hY hr, ← sum_add_distrib, earn]
  exact sum_congr rfl fun o _ => mul_add _ _ _

lemma toll_nonneg' {A O : Type*} [Fintype O] {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) : ∀ n h, 0 ≤ toll L σ e n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (he n h) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (toll_nonneg' he n _))

/-- What is not earned of 1 an act. -/
lemma earn_lack {b : H → G} {nx : H → A → X × Bool → H} (σ : ℕ → H → A) : ∀ n h, toll (lives (seen Q hY hr) b nx) σ (fun n h => 1 - r (b h) (σ n h)) n h = n - earn (lives (seen Q hY hr) b nx) σ n h
  | 0, _ => by simp [toll, earn]
  | n + 1, h => by
    have h1 : ∑ o, (seen Q hY hr).p (b h) (σ n h) o * toll (lives (seen Q hY hr) b nx) σ (fun n h => 1 - r (b h) (σ n h)) n (nx h (σ n h) o) = ∑ o, (seen Q hY hr).p (b h) (σ n h) o * (n - earn (lives (seen Q hY hr) b nx) σ n (nx h (σ n h) o)) := sum_congr rfl fun o _ => by rw [earn_lack σ n]
    rw [earn_step, toll]; change _ + ∑ o, (seen Q hY hr).p (b h) (σ n h) o * toll (lives (seen Q hY hr) b nx) σ _ n (nx h (σ n h) o) = _
    rw [h1]; simp only [mul_sub, sum_sub_distrib, ← sum_mul, (seen Q hY hr).one]; push_cast; ring

/-- Below a critic that never says too little, by what it says each act lacks. -/
lemma earn_gap {b : H → G} {nx : H → A → X × Bool → H} (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a o.1) {P : ℕ → G → ℝ} {e : G → A → ℝ} (h0 : ∀ g, 0 ≤ P 0 g)
    (gap : ∀ n g a, r g a + e g a + ∑ x, Q.c g a x * P n (Q.go g a x) ≤ P (n + 1) g) (σ : ℕ → H → A) : ∀ n h, earn (lives (seen Q hY hr) b nx) σ n h + toll (lives (seen Q hY hr) b nx) σ (fun n h => e (b h) (σ n h)) n h ≤ P n (b h)
  | 0, h => by simpa [toll, earn] using h0 (b h)
  | n + 1, h => by
    have h1 : ∑ o, (seen Q hY hr).p (b h) (σ n h) o * (earn (lives (seen Q hY hr) b nx) σ n (nx h (σ n h) o) + toll (lives (seen Q hY hr) b nx) σ (fun n h => e (b h) (σ n h)) n (nx h (σ n h) o)) ≤ ∑ x, Q.c (b h) (σ n h) x * P n (Q.go (b h) (σ n h) x) := by
      rw [← (seen Q hY hr).moves]
      exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by have := earn_gap hb h0 gap σ n (nx h (σ n h) o); rwa [hb] at this) ((seen Q hY hr).nn _ _ _)
    simp only [mul_add, sum_add_distrib] at h1
    rw [earn_step, toll]; change _ + (_ + ∑ o, (seen Q hY hr).p (b h) (σ n h) o * toll (lives (seen Q hY hr) b nx) σ _ n (nx h (σ n h) o)) ≤ _
    linarith [gap n (b h) (σ n h)]
end Seen

/-! ### The condition on a body -/

section Floor
open MeasureTheory
variable {G A X H : Type*} [Fintype X] {m : ℕ}

/-- **What a body must be like.** `t` is the hidden direction, `r t` the mean pay, `P t n g` a critic that never says too little. `e i t g a` is what the act lacks on circle `i`, `b g a` how far it is from anywhere where circles count. With one circle turned from `t` to `t'`, `D` far:
`gap`, an act lacks at least half of `∑ e` by that critic; `far`, no act is good in both; `across`, what the pay tells of which it is goes with what the act lacks, so on the best way it tells nothing; `poor`, where circles don't count the pay is short of 1. -/
structure Dear (Q : Map G A X) (r : (Fin m → Circle) → G → A → ℝ) (e : Fin m → (Fin m → Circle) → G → A → ℝ) (b : G → A → ℝ) (P : (Fin m → Circle) → ℕ → G → ℝ) : Prop where
  nn : ∀ i t g a, 0 ≤ e i t g a
  b0 : ∀ g a, 0 ≤ b g a
  last : ∀ t g, 0 ≤ P t 0 g
  gap : ∀ t n g a, r t g a + 1 / 2 * ∑ i, e i t g a + ∑ x, Q.c g a x * P t n (Q.go g a x) ≤ P t (n + 1) g
  far : ∀ i (u : Circle) t g a, ‖(u : ℂ) - 1‖ ^ 2 / m * (1 - b g a) ≤ (√(e i t g a) + √(e i (turnBy i u * t) g a)) ^ 2
  across : ∀ i (u : Circle) t g a, (r t g a - r (turnBy i u * t) g a) ^ 2 ≤ ‖(u : ℂ) - 1‖ ^ 2 / m / 4 * (√(e i t g a) + √(e i (turnBy i u * t) g a)) ^ 2
  poor : ∀ t g a, b g a ≤ 2 * (1 - r t g a)
  cr : ∀ g a, Continuous fun t => r t g a
  ce : ∀ i g a, Continuous fun t => e i t g a

variable {Q : Map G A X} {r : (Fin m → Circle) → G → A → ℝ} {e : Fin m → (Fin m → Circle) → G → A → ℝ} {b' : G → A → ℝ} {P : (Fin m → Circle) → ℕ → G → ℝ} {Y : ℝ}
  (hY : 0 < Y) (hr : ∀ t g a, |r t g a| ≤ Y / 2) {b : H → G} {nx : H → A → X × Bool → H}

lemma earn_cont' (cr : ∀ g a, Continuous fun t => r t g a) (σ : ℕ → H → A) : ∀ n h, Continuous fun t => earn (lives (seen Q hY (hr t)) b nx) σ n h
  | 0, _ => continuous_const
  | n + 1, h => continuous_finsetSum _ fun o _ => by
    have h1 := earn_cont' cr σ n (nx h (σ n h) o)
    have h2 := cr (b h) (σ n h)
    refine Continuous.mul ?_ (continuous_const.add h1)
    simp only [lives, seen]; fun_prop

lemma toll_cont' (cr : ∀ g a, Continuous fun t => r t g a) (σ : ℕ → H → A) {c : (Fin m → Circle) → ℕ → H → ℝ} (hc : ∀ n h, Continuous fun t => c t n h) : ∀ n h, Continuous fun t => toll (lives (seen Q hY (hr t)) b nx) σ (c t) n h
  | 0, _ => continuous_const
  | n + 1, h => (hc n h).add (continuous_finsetSum _ fun o _ => by
    have h1 := toll_cont' cr σ hc n (nx h (σ n h) o)
    have h2 := cr (b h) (σ n h)
    refine Continuous.mul ?_ h1
    simp only [lives, seen]; fun_prop)

/-- **In any such body no agent gets round `d Y √N`**, if who is told comes to within a thirty-second of 1 an act. -/
theorem dear (hm : 0 < m) (B : Dear Q r e b' P) (hb : ∀ h a o, b (nx h a o) = Q.go (b h) a o.1) {N : ℕ} (hN : 12 * (m * Y) ^ 2 ≤ N) {h₀ : H} {T : ℝ} (hT : ∀ t, P t N (b h₀) ≤ T) (near : N - T ≤ N / 32) (σ : ℕ → H → A) :
    7 * √3 / 80 * m * Y * √N ≤ ∫ t, (T - earn (lives (seen Q hY (hr t)) b nx) σ N h₀) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hN0 : (0 : ℝ) < N := lt_of_lt_of_le (by positivity) hN
  have hs : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN0
  have hs2 : √(N : ℝ) ^ 2 = N := Real.sq_sqrt hN0.le
  have h32 : √(3 : ℝ) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  set D := 2 * √3 * Y / √N with hD
  have hD0 : 0 < D := by positivity
  have hD2 : N * D * (D / (12 * Y ^ 2)) = 1 := by rw [hD]; field_simp; rw [h32, hs2]; ring
  have hDm : D * m ≤ 1 := by
    refine le_of_sq_le_sq (a := D * m) ?_ (by norm_num)
    rw [hD, show (2 * √3 * Y / √N * m) ^ 2 = 4 * √3 ^ 2 * (m * Y) ^ 2 / √N ^ 2 by field_simp; ring, h32, hs2, div_le_iff₀ hN0]; linarith
  obtain ⟨u, hu⟩ := point (mul_nonneg hD0.le hm'.le) (hDm.trans (by norm_num))
  have hu' : ‖(u : ℂ) - 1‖ ^ 2 / m = D := by rw [hu]; field_simp
  set L := fun t => T - earn (lives (seen Q hY (hr t)) b nx) σ N h₀ with hL
  set A := fun i t => toll (lives (seen Q hY (hr t)) b nx) σ (fun n h => e i t (b h) (σ n h)) N h₀ with hA
  set C := fun t => toll (lives (seen Q hY (hr t)) b nx) σ (fun n h => b' (b h) (σ n h)) N h₀ with hC
  have cL : Continuous L := continuous_const.sub (earn_cont' hY hr B.cr σ N h₀)
  have cA : ∀ i, Continuous (A i) := fun i => toll_cont' hY hr B.cr σ (fun n h => B.ce i _ _) N h₀
  have cC : Continuous C := toll_cont' hY hr B.cr σ (c := fun _ n h => b' (b h) (σ n h)) (fun n h => continuous_const) N h₀
  have poor : ∀ t, C t ≤ 2 * (N / 32 + L t) := fun t => by
    have h1 := toll_le (L := lives (seen Q hY (hr t)) b nx) (π := σ) (N := N) (h₀ := h₀) (fun n h _ => B.poor t (b h) (σ n h)) N h₀ .start
    rw [toll_mul, earn_lack] at h1
    simp only [hL, hC]; linarith
  have gap : ∀ t, 1 / 2 * ∑ i, A i t ≤ L t := fun t => by
    have h1 := earn_gap hY (hr t) hb (B.last t) (e := fun g a => 1 / 2 * ∑ i, e i t g a) (B.gap t) σ N h₀
    rw [toll_mul, toll_sum] at h1
    simp only [hL, hA]; linarith [hT t]
  have key : ∀ i t, N * D / 4 ≤ (A i t + D / 4 * C t) + (A i (turnBy i u * t) + D / 4 * C (turnBy i u * t)) := fun i t => by
    set t' := turnBy i u * t
    have far : ∀ g a, D * (1 - b' g a) ≤ (√(e i t g a) + √(e i t' g a)) ^ 2 := fun g a => by rw [← hu']; exact B.far i u t g a
    have across : ∀ g a, (r t g a - r t' g a) ^ 2 ≤ D / 4 * (√(e i t g a) + √(e i t' g a)) ^ 2 := fun g a => by rw [← hu']; exact B.across i u t g a
    have both : ∀ g a p q, 0 ≤ p → 0 ≤ q → har p q * (√(e i t g a) + √(e i t' g a)) ^ 2 ≤ p * e i t g a + q * e i t' g a := fun g a p q hp hq => by
      have := har_sq hp hq (x := √(e i t g a)) (y := √(e i t' g a))
      rwa [Real.sq_sqrt (B.nn _ _ _ _), Real.sq_sqrt (B.nn _ _ _ _)] at this
    have quarter : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → har p q ≤ (p + q) / 4 := fun p q hp hq => by
      rcases (add_nonneg hp hq).eq_or_lt with h | h
      · rw [har, ← h]; simp
      · rw [har, div_le_iff₀ h]; nlinarith [sq_nonneg (p - q)]
    have h1 := pair (L := lives (seen Q hY (hr t)) b nx) (L' := lives (seen Q hY (hr t')) b nx) (σ := σ) rfl (e := fun h a => e i t (b h) a + D / 4 * b' (b h) a) (e' := fun h a => e i t' (b h) a + D / 4 * b' (b h) a) (D := D) (κ := D / (12 * Y ^ 2)) hD0.le (by positivity)
      (fun h a => add_nonneg (B.nn _ _ _ _) (mul_nonneg (by positivity) (B.b0 _ _))) (fun h a => add_nonneg (B.nn _ _ _ _) (mul_nonneg (by positivity) (B.b0 _ _)))
      (fun h a p q hp hq => by
        have h2 := mul_le_mul_of_nonneg_left (far (b h) a) (har_nonneg hp hq)
        have h3 := both (b h) a p q hp hq
        have h4 := mul_le_mul_of_nonneg_right (quarter p q hp hq) (mul_nonneg hD0.le (B.b0 (b h) a))
        linarith)
      (fun h a p q hp hq => by
        have hh : ∀ t, |r t (b h) a / Y| ≤ 1 / 2 := fun t => by rw [abs_div, abs_of_pos hY, div_le_iff₀ hY]; linarith [hr t (b h) a]
        set s := r t (b h) a / Y with hs
        set s' := r t' (b h) a / Y with hs'
        have e1 : ∑ o, har (p * (lives (seen Q hY (hr t)) b nx).p h a o) (q * (lives (seen Q hY (hr t')) b nx).p h a o) = har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)) := by
          rw [Fintype.sum_prod_type]
          refine Eq.trans (b := ∑ x, Q.c (b h) a x * (har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)))) (sum_congr rfl fun x _ => ?_) (by rw [← sum_mul, Q.one, one_mul])
          rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
          simp only [lives, seen, ite_true, Bool.false_eq_true, ite_false]
          congr 2 <;> ring
        have h2 := har_step hp hq (hh t) (hh t')
        rw [e1]
        refine le_trans ?_ h2
        have h3 : (s - s') ^ 2 ≤ D * (√(e i t (b h) a) + √(e i t' (b h) a)) ^ 2 / (4 * Y ^ 2) := by
          rw [hs, hs', ← sub_div, div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
          have := mul_le_mul_of_nonneg_right (across (b h) a) (by positivity : 0 ≤ 4 * Y ^ 2)
          linarith
        have h6 := mul_le_mul_of_nonneg_left h3 (har_nonneg hp hq)
        have h7 := mul_le_mul_of_nonneg_left (both (b h) a p q hp hq) (by positivity : 0 ≤ D / (12 * Y ^ 2))
        have h8 : 0 ≤ D / (12 * Y ^ 2) * ((p + q) * (D / 4 * b' (b h) a)) := mul_nonneg (by positivity) (mul_nonneg (by linarith) (mul_nonneg (by positivity) (B.b0 _ _)))
        have e3 : har p q * (D * (√(e i t (b h) a) + √(e i t' (b h) a)) ^ 2 / (4 * Y ^ 2)) = 3 * (D / (12 * Y ^ 2) * (har p q * (√(e i t (b h) a) + √(e i t' (b h) a)) ^ 2)) := by field_simp; ring
        rw [e3] at h6; linarith) (N := N) N le_rfl h₀ 1 1 zero_le_one zero_le_one
    rw [hD2, toll_add, toll_add, toll_mul, toll_mul] at h1
    simp only [har] at h1
    change _ ≤ (1 + 1) * (1 * (A i t + D / 4 * C t) + 1 * (A i t' + D / 4 * C t')) at h1
    linarith
  have mean : ∀ i, N * D / 8 ≤ ∫ t, (A i t + D / 4 * C t) ∂even m := fun i => by
    have c : Continuous fun t => A i t + D / 4 * C t := (cA i).add (continuous_const.mul cC)
    have c' : Continuous fun t => A i (turnBy i u * t) + D / 4 * C (turnBy i u * t) := c.comp (continuous_const.mul continuous_id)
    have h1 := integral_mono (μ := even m) (integrable_const (N * D / 4)) ((fine c).add (fine c')) (key i)
    simp only [Pi.add_apply] at h1
    rw [integral_add (fine c) (fine c'), integral_mul_left_eq_self (fun t => A i t + D / 4 * C t) (turnBy i u)] at h1
    simp only [integral_const, probReal_univ, one_smul] at h1
    linarith
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => mean i
  rw [← integral_finsetSum (f := fun i t => A i t + D / 4 * C t) _ fun i _ => fine ((cA i).add (continuous_const.mul cC))] at h1
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  have h2 : ∫ t, ∑ i, (A i t + D / 4 * C t) ∂even m ≤ ∫ t, (5 / 2 * L t + m * D * N / 64) ∂even m := by
    refine integral_mono (fine (continuous_finsetSum _ fun i _ => (cA i).add (continuous_const.mul cC))) (fine ((continuous_const.mul cL).add continuous_const)) fun t => ?_
    simp only [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    have h3 := gap t
    have h4 := mul_le_mul_of_nonneg_left (poor t) (by positivity : 0 ≤ m * (D / 4))
    have h5 : 0 ≤ L t := le_trans (mul_nonneg (by norm_num) (sum_nonneg fun i _ => toll_nonneg' (fun n h => B.nn i t _ _) N h₀)) h3
    have h6 := mul_le_mul_of_nonneg_right hDm h5
    linarith
  rw [integral_add (f := fun t => 5 / 2 * L t) (fine (continuous_const.mul cL)) (integrable_const _), integral_const_mul] at h2
  simp only [integral_const, probReal_univ, one_smul] at h2
  have e1 : 7 * √3 / 80 * m * Y * √N = 2 / 5 * (m * (N * D / 8) - m * D * N / 64) := by rw [hD]; field_simp; rw [hs2]; ring
  rw [e1]; linarith
end Floor

/-! ### Acts one by one -/

section Mean
variable {H A O : Type*} [Fintype O]

/-- What `e` comes to in the mean at the act that is `j` acts away. -/
noncomputable def mean (L : Life H A O) (σ : ℕ → H → A) (e : ℕ → H → ℝ) : ℕ → ℕ → H → ℝ
  | _, 0, _ => 0
  | 0, n + 1, h => e n h
  | j + 1, n + 1, h => ∑ o, L.p h (σ n h) o * mean L σ e j n (L.next h (σ n h) o)

variable {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ}

lemma toll_mean : ∀ n h, toll L σ e n h = ∑ j ∈ range n, mean L σ e j n h
  | 0, _ => by simp [toll]
  | n + 1, h => by
    rw [sum_range_succ', toll, add_comm]; congr 1
    simp only [mean, toll_mean n, mul_sum]; exact sum_comm

lemma mean_le {B : ℕ → ℝ} (h : ∀ n h, e n h ≤ B n) : ∀ j n h, j < n → mean L σ e j n h ≤ B (n - 1 - j)
  | _, 0, _, hj => by omega
  | 0, n + 1, h', _ => h n h'
  | j + 1, n + 1, h', hj => by
    calc _ ≤ ∑ o, L.p h' (σ n h') o * B (n - 1 - j) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (mean_le h j n _ (by omega)) (L.nn _ _ _)
      _ = _ := by rw [← sum_mul, L.one, one_mul]; congr 1; omega

/-- **One agent, two worlds, one act.** If an act takes at most a part `κ` of what the two have in common, whatever it is, then `j` acts on the agent still can't be near what is best in both. -/
lemma still_two {L' : Life H A O} (hn : L'.next = L.next) {e' : ℕ → H → ℝ} {D : ℕ → ℝ} {κ : ℝ} (hκ : κ ≤ 1)
    (far : ∀ n h p q, 0 ≤ p → 0 ≤ q → har p q * D n ≤ p * e n h + q * e' n h) (hD : ∀ n, 0 ≤ D n)
    (tells : ∀ h a p q, 0 ≤ p → 0 ≤ q → har p q * (1 - κ) ≤ ∑ o, har (p * L.p h a o) (q * L'.p h a o)) :
    ∀ j n h p q, 0 ≤ p → 0 ≤ q → j < n → har p q * (1 - κ) ^ j * D (n - 1 - j) ≤ p * mean L σ e j n h + q * mean L' σ e' j n h
  | _, 0, _, _, _, _, _, hj => by omega
  | 0, n + 1, h, p, q, hp, hq, _ => by simpa [mean] using far n h p q hp hq
  | j + 1, n + 1, h, p, q, hp, hq, hj => by
    have h1 := sum_le_sum fun o (_ : o ∈ univ) => still_two hn hκ far hD tells j n (L.next h (σ n h) o) (p * L.p h (σ n h) o) (q * L'.p h (σ n h) o) (mul_nonneg hp (L.nn _ _ _)) (mul_nonneg hq (L'.nn _ _ _)) (by omega)
    simp only [mul_assoc, ← sum_mul, sum_add_distrib, ← mul_sum] at h1
    have h2 := mul_le_mul_of_nonneg_right (tells h (σ n h) p q hp hq) (mul_nonneg (pow_nonneg (sub_nonneg.2 hκ) j) (hD (n - 1 - j)))
    rw [mean, mean, hn, show n + 1 - 1 - (j + 1) = n - 1 - j by omega, pow_succ]
    refine le_trans (le_of_eq (by ring)) (h2.trans h1)
end Mean

/-! ### A body that is kicked about -/

section Toss
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- Heads is 1, tails is -1. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

lemma sgn_sq (b : Bool) : sgn b * sgn b = 1 := by cases b <;> simp [sgn]
lemma sgn_not (b : Bool) : sgn (!b) = -sgn b := by cases b <;> simp [sgn]

/-- The mean over one fair coin a direction. -/
noncomputable def toss (f : (k → Bool) → ℝ) : ℝ := ∑ ε, (1 / 2 : ℝ) ^ Fintype.card k * f ε

lemma toss_const (a : ℝ) : toss (fun _ : k → Bool => a) = a := by
  simp only [toss, sum_const, card_univ, Fintype.card_fun, Fintype.card_bool, nsmul_eq_mul, ← mul_assoc]
  push_cast; rw [← mul_pow]; norm_num

lemma toss_add (f g : (k → Bool) → ℝ) : toss (fun ε => f ε + g ε) = toss f + toss g := by simp only [toss, mul_add, sum_add_distrib]
lemma toss_mul (a : ℝ) (f : (k → Bool) → ℝ) : toss (fun ε => a * f ε) = a * toss f := by simp only [toss, mul_sum]; exact sum_congr rfl fun _ _ => by ring
lemma toss_sum {ι : Type*} (s : Finset ι) (f : ι → (k → Bool) → ℝ) : toss (fun ε => ∑ i ∈ s, f i ε) = ∑ i ∈ s, toss (f i) := by simp only [toss, mul_sum]; exact sum_comm
lemma toss_le {f g : (k → Bool) → ℝ} (h : ∀ ε, f ε ≤ g ε) : toss f ≤ toss g := sum_le_sum fun ε _ => mul_le_mul_of_nonneg_left (h ε) (by positivity)

lemma toss_odd (j : k) {f : (k → Bool) → ℝ} (h : ∀ ε, f (Function.update ε j (!ε j)) = -f ε) : toss f = 0 := by
  have h1 : Function.Involutive fun ε : k → Bool => Function.update ε j (!ε j) := fun ε => by simp
  have h2 := Equiv.sum_comp h1.toPerm fun ε => (1 / 2 : ℝ) ^ Fintype.card k * f ε
  simp only [Function.Involutive.coe_toPerm, h, mul_neg, sum_neg_distrib] at h2
  unfold toss; linarith

lemma toss_sgn (j : k) : toss (fun ε => sgn (ε j)) = 0 := toss_odd j fun ε => by simp [sgn_not]
lemma toss_two (i j : k) : toss (fun ε => sgn (ε i) * sgn (ε j)) = if i = j then 1 else 0 := by
  split_ifs with h
  · subst h; simp only [sgn_sq]; exact toss_const 1
  · exact toss_odd j fun ε => by simp [sgn_not, h]
end Toss

section Kicked
variable {k H : Type*} [Fintype k] [DecidableEq k]

/-- Places and acts: no number above `L`. -/
def Box (k : Type*) (L : ℝ) := {x : k → ℝ // ∀ j, |x j| ≤ L}

/-- Where it comes down that meant to go to `y`. -/
noncomputable def land (δ : ℝ) (y : k → ℝ) (ε : k → Bool) : k → ℝ := fun j => y j + δ * sgn (ε j)

/-- What an act pays that goes from `x`, means `y` and comes down at `z`: `C + z · v - |z|² / 2 - c |y - x|² / 2`. But for `|v|² / 2` that is `- |z - v|² / 2`, how far it is from a hidden target, less the cost of the step. -/
noncomputable def pays (C c : ℝ) (v x y z : k → ℝ) : ℝ := C + ∑ j, (z j * v j - z j ^ 2 / 2 - c / 2 * (y j - x j) ^ 2)

variable {C c δ L Y : ℝ} {v : k → ℝ}

/-- The life of a body that is kicked by `δ` or `- δ` along every direction at every act. Kick and pay are seen, the pay as `Y` or `- Y`. -/
noncomputable def kicked (hY : 0 < Y) (hr : ∀ (x : Box k L) (y : Box k (L - δ)) ε, |pays C c v x.1 y.1 (land δ y.1 ε)| ≤ Y / 2) (b : H → Box k L) (nx : H → Box k (L - δ) → (k → Bool) × Bool → H) : Life H (Box k (L - δ)) ((k → Bool) × Bool) where
  p h a o := (1 / 2 : ℝ) ^ Fintype.card k * ((1 + sgn o.2 * (pays C c v (b h).1 a.1 (land δ a.1 o.1) / Y)) / 2)
  next := nx
  pay _ _ o := sgn o.2 * Y
  nn h a o := by
    have h1 : |pays C c v (b h).1 a.1 (land δ a.1 o.1) / Y| ≤ 1 := by rw [abs_div, abs_of_pos hY, div_le_one hY]; linarith [hr (b h) a o.1]
    have h2 := abs_le.1 h1
    refine mul_nonneg (by positivity) ?_
    unfold sgn; split_ifs <;> linarith
  one h a := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun ε _ => ?_) (toss_const (k := k) 1)
    rw [Fintype.sum_bool]; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; ring

variable (hY : 0 < Y) (hr : ∀ (x : Box k L) (y : Box k (L - δ)) ε, |pays C c v x.1 y.1 (land δ y.1 ε)| ≤ Y / 2) {b : H → Box k L} {nx : H → Box k (L - δ) → (k → Bool) × Bool → H}

lemma kicked_mean (h a) (F : (k → Bool) × Bool → ℝ) : ∑ o, (kicked hY hr b nx).p h a o * F o =
    toss fun ε => (1 + pays C c v (b h).1 a.1 (land δ a.1 ε) / Y) / 2 * F (ε, true) + (1 - pays C c v (b h).1 a.1 (land δ a.1 ε) / Y) / 2 * F (ε, false) := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun ε _ => ?_
  rw [Fintype.sum_bool]; simp only [kicked, sgn, ite_true, Bool.false_eq_true, ite_false]; ring

/-- How much it is worth to stand near, with `n` acts to go. -/
noncomputable def pull (c : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => c * (1 + pull c n) / (1 + pull c n + c)

lemma pull_ok (hc : 0 ≤ c) : ∀ n, 0 ≤ pull c n ∧ pull c n ≤ c
  | 0 => ⟨le_rfl, hc⟩
  | n + 1 => by
    have h1 := (pull_ok hc n).1
    have h2 : 0 < 1 + pull c n + c := by linarith
    refine ⟨by unfold pull; positivity, ?_⟩
    unfold pull; rw [div_le_iff₀ h2]; nlinarith

/-- What the kicks cost a direction. -/
noncomputable def worn (c δ : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => worn c δ n + (1 + pull c n) / 2 * δ ^ 2

/-- What who is told `v` earns from `x`. -/
noncomputable def said (C c δ : ℝ) (v : k → ℝ) (n : ℕ) (x : k → ℝ) : ℝ := n * C + ∑ j, (n / 2 * v j ^ 2 - pull c n / 2 * (x j - v j) ^ 2 - worn c δ n)

/-- **The best act** with `n` more to come: part of the way to `v`. -/
noncomputable def best (c : ℝ) (n : ℕ) (x v : k → ℝ) : k → ℝ := fun j => ((1 + pull c n) * v j + c * x j) / (1 + pull c n + c)

omit [DecidableEq k] in
lemma pays_land (C c δ : ℝ) (v x y : k → ℝ) (ε) : pays C c v x y (land δ y ε) = (C + ∑ j, (y j * v j - (y j ^ 2 + δ ^ 2) / 2 - c / 2 * (y j - x j) ^ 2)) + ∑ j, δ * (v j - y j) * sgn (ε j) := by
  rw [pays, add_assoc, ← sum_add_distrib]; congr 1
  refine sum_congr rfl fun j _ => ?_
  have := sgn_sq (ε j); simp only [land]; linear_combination (-δ ^ 2 / 2) * this

omit [DecidableEq k] in
lemma said_land (C c δ : ℝ) (v y : k → ℝ) (n ε) : said C c δ v n (land δ y ε) = (n * C + ∑ j, (n / 2 * v j ^ 2 - pull c n / 2 * ((y j - v j) ^ 2 + δ ^ 2) - worn c δ n)) + ∑ j, -(pull c n * (y j - v j) * δ) * sgn (ε j) := by
  rw [said, add_assoc, ← sum_add_distrib]; congr 1
  refine sum_congr rfl fun j _ => ?_
  have := sgn_sq (ε j); simp only [land]; linear_combination (-pull c n / 2 * δ ^ 2) * this

lemma toss_line (a : ℝ) (w : k → ℝ) : toss (fun ε => a + ∑ j, w j * sgn (ε j)) = a := by
  rw [toss_add, toss_const, toss_sum]; simp only [toss_mul, toss_sgn, mul_zero, sum_const_zero, add_zero]

/-- By what the told critic says, an act lacks the square of how far it is from the best one. -/
lemma lack_one (hc : 0 ≤ c) (C δ : ℝ) (v x y : k → ℝ) (n) : toss (fun ε => pays C c v x y (land δ y ε) + said C c δ v n (land δ y ε)) = said C c δ v (n + 1) x - (1 + pull c n + c) / 2 * ∑ j, (y j - best c n x v j) ^ 2 := by
  have h2 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
  rw [toss_add]; simp only [pays_land, said_land, toss_line]
  rw [said, mul_sum, add_sub_assoc, ← sum_sub_distrib, add_add_add_comm, ← sum_add_distrib]
  congr 1
  · push_cast; ring
  · refine sum_congr rfl fun j _ => ?_
    simp only [best, worn]; rw [pull]; push_cast; field_simp; ring

variable (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1)
include hb

/-- **What any agent loses is a sum of squares**, exactly: how far each act is from the best one there. -/
theorem lacks (hc : 0 ≤ c) (σ : ℕ → H → Box k (L - δ)) : ∀ n h, said C c δ v n (b h).1 - earn (kicked hY hr b nx) σ n h =
    toll (kicked hY hr b nx) σ (fun n h => (1 + pull c n + c) / 2 * ∑ j, ((σ n h).1 j - best c n (b h).1 v j) ^ 2) n h
  | 0, h => by simp [said, earn, toll, pull, worn]
  | n + 1, h => by
    have h1 := lack_one hc C δ v (b h).1 (σ n h).1 n
    have h2 := kicked_mean hY hr (b := b) (nx := nx) h (σ n h) fun o => sgn o.2 * Y + said C c δ v n (land δ (σ n h).1 o.1)
    have h3 : ∑ o, (kicked hY hr b nx).p h (σ n h) o * toll (kicked hY hr b nx) σ (fun n h => (1 + pull c n + c) / 2 * ∑ j, ((σ n h).1 j - best c n (b h).1 v j) ^ 2) n (nx h (σ n h) o) =
        ∑ o, (kicked hY hr b nx).p h (σ n h) o * (said C c δ v n (land δ (σ n h).1 o.1) - earn (kicked hY hr b nx) σ n (nx h (σ n h) o)) := sum_congr rfl fun o _ => by rw [← lacks hc σ n, hb]
    rw [toll, earn]
    change _ = _ + ∑ o, (kicked hY hr b nx).p h (σ n h) o * toll (kicked hY hr b nx) σ _ n (nx h (σ n h) o)
    rw [h3]
    change _ - ∑ o, (kicked hY hr b nx).p h (σ n h) o * (sgn o.2 * Y + earn (kicked hY hr b nx) σ n (nx h (σ n h) o)) = _
    have h4 : (fun ε : k → Bool => (1 + pays C c v (b h).1 (σ n h).1 (land δ (σ n h).1 ε) / Y) / 2 * (sgn true * Y + said C c δ v n (land δ (σ n h).1 ε)) + (1 - pays C c v (b h).1 (σ n h).1 (land δ (σ n h).1 ε) / Y) / 2 * (sgn false * Y + said C c δ v n (land δ (σ n h).1 ε))) = fun ε => pays C c v (b h).1 (σ n h).1 (land δ (σ n h).1 ε) + said C c δ v n (land δ (σ n h).1 ε) := by
      funext ε; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring
    rw [h4, h1] at h2
    simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib] at h2 ⊢
    linarith

/-- No one earns more than who is told and does what is best, and that one earns `said`. -/
theorem told_does (hc : 0 ≤ c) {σ : ℕ → H → Box k (L - δ)} (hσ : ∀ n h, (σ n h).1 = best c n (b h).1 v) (n h) : earn (kicked hY hr b nx) σ n h = said C c δ v n (b h).1 := by
  have h1 := lacks hY hr hb hc σ n h
  have h2 : (fun n h => (1 + pull c n + c) / 2 * ∑ j, ((σ n h).1 j - best c n (b h).1 v j) ^ 2) = fun _ _ => 0 := by funext n h; simp [hσ]
  rw [h2, toll_const, mul_zero] at h1; linarith
end Kicked

/-! ### Living by the mean alone -/

section Sure
variable {k : Type*} [Fintype k] [DecidableEq k] {C c δ L Y β : ℝ} {v : k → ℝ}

/-- `x`, or the nearest number in `[-β, β]`. -/
noncomputable def clip (β x : ℝ) : ℝ := max (-β) (min β x)

lemma clip_abs (hβ : 0 ≤ β) (x : ℝ) : |clip β x| ≤ β := abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

lemma clip_near {x u : ℝ} (hu : |u| ≤ β) : (clip β x - u) ^ 2 ≤ (x - u) ^ 2 := by
  obtain ⟨h1, h2⟩ := abs_le.1 hu
  have h0 : -β ≤ β := h1.trans h2
  unfold clip
  rcases le_total β x with a | a
  · rw [min_eq_left a, max_eq_right h0]; nlinarith
  · rw [min_eq_right a]
    rcases le_total (-β) x with d | d
    · rw [max_eq_right d]
    · rw [max_eq_left d]; nlinarith

/-- What it takes `v` to be: the plain mean of all it has written. -/
noncomputable def guess (β : ℝ) (h : Box k L × ℕ × (k → ℝ)) : k → ℝ := fun j => clip β (h.2.2 j / h.2.1)

lemma best_in (hδ : 0 ≤ δ) (hc : 0 ≤ c) (hL : (1 + c) * δ ≤ L - β) (n) (x : Box k L) {u : k → ℝ} (hu : ∀ j, |u j| ≤ β) (j) : |best c n x.1 u j| ≤ L - δ := by
  have h1 := (pull_ok hc n).1
  have h2 : 0 < 1 + pull c n + c := by linarith
  have h3 := abs_le.1 (hu j)
  have h4 := abs_le.1 (x.2 j)
  have h5 : δ * (1 + pull c n + c) ≤ (1 + pull c n) * (L - β) := by nlinarith [mul_nonneg h1 (mul_nonneg hc hδ)]
  unfold best; rw [abs_div, abs_of_pos h2, div_le_iff₀ h2]
  refine abs_le.2 ⟨?_, ?_⟩ <;> nlinarith

/-- **The agent**: it does what would be best if its mean were the truth. No doubt, no questions, no phases. -/
noncomputable def sure (hδ : 0 ≤ δ) (hc : 0 ≤ c) (hβ : 0 ≤ β) (hL : (1 + c) * δ ≤ L - β) : ℕ → Box k L × ℕ × (k → ℝ) → Box k (L - δ) := fun n h => ⟨best c n h.1.1 (guess β h), best_in hδ hc hL n h.1 fun _ => clip_abs hβ _⟩

lemma land_in (hδ : 0 ≤ δ) (y : Box k (L - δ)) (ε : k → Bool) (j) : |land δ y.1 ε j| ≤ L := by
  have h1 := abs_le.1 (y.2 j)
  unfold land sgn; split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **The write**, one at every act and no matrix: the pay times the kick, over `δ`, set on where it meant to go. -/
noncomputable def put (hδ : 0 ≤ δ) (Y : ℝ) (h : Box k L × ℕ × (k → ℝ)) (a : Box k (L - δ)) (o : (k → Bool) × Bool) : Box k L × ℕ × (k → ℝ) :=
  (⟨land δ a.1 o.1, land_in hδ a o.1⟩, h.2.1 + 1, fun j => h.2.2 j + (sgn o.2 * Y * sgn (o.1 j) / δ + a.1 j))

variable (hδ : 0 < δ) (hY : 0 < Y) (hr : ∀ (x : Box k L) (y : Box k (L - δ)) ε, |pays C c v x.1 y.1 (land δ y.1 ε)| ≤ Y / 2)

/-- How far the sums are from what they should be. -/
noncomputable def miss (v : k → ℝ) (h : Box k L × ℕ × (k → ℝ)) : ℝ := ∑ j, (h.2.2 j - h.2.1 * v j) ^ 2

/-- What a kick shows: in the mean the pay goes with it as `v - y`. Whatever the act. -/
lemma kick_shows (x y : k → ℝ) (j) : toss (fun ε => pays C c v x y (land δ y ε) * sgn (ε j)) = δ * (v j - y j) := by
  have : ∀ ε : k → Bool, pays C c v x y (land δ y ε) * sgn (ε j) = (C + ∑ j, (y j * v j - (y j ^ 2 + δ ^ 2) / 2 - c / 2 * (y j - x j) ^ 2)) * sgn (ε j) + ∑ i, δ * (v i - y i) * (sgn (ε i) * sgn (ε j)) := fun ε => by
    rw [pays_land, add_mul, sum_mul]; simp only [mul_assoc]
  simp only [this]
  rw [toss_add, toss_mul, toss_sgn, toss_sum]; simp [toss_mul, toss_two]

lemma miss_step (h : Box k L × ℕ × (k → ℝ)) (a : Box k (L - δ)) :
    ∑ o, (kicked hY hr Prod.fst (put hδ.le Y)).p h a o * miss v (put hδ.le Y h a o) ≤ miss v h + Fintype.card k * (Y ^ 2 / δ ^ 2) := by
  rw [kicked_mean]
  set R := fun ε => pays C c v h.1.1 a.1 (land δ a.1 ε) with hR
  have h1 : ∀ ε : k → Bool, (1 + R ε / Y) / 2 * miss v (put hδ.le Y h a (ε, true)) + (1 - R ε / Y) / 2 * miss v (put hδ.le Y h a (ε, false)) =
      ∑ j, ((h.2.2 j - h.2.1 * v j + (a.1 j - v j)) ^ 2 + Y ^ 2 / δ ^ 2 + 2 * (h.2.2 j - h.2.1 * v j + (a.1 j - v j)) / δ * (R ε * sgn (ε j))) := fun ε => by
    simp only [miss, put, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    have h2 := sgn_sq (ε j)
    have h3 : Y ^ 2 / δ ^ 2 = Y ^ 2 / δ ^ 2 * (sgn (ε j) * sgn (ε j)) := by rw [h2, mul_one]
    rw [h3]; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; push_cast; field_simp; ring
  change toss (fun ε => (1 + R ε / Y) / 2 * miss v (put hδ.le Y h a (ε, true)) + (1 - R ε / Y) / 2 * miss v (put hδ.le Y h a (ε, false))) ≤ _
  simp only [h1, toss_sum, toss_add, toss_const, toss_mul]
  have h4 : Fintype.card k * (Y ^ 2 / δ ^ 2) = ∑ _j : k, Y ^ 2 / δ ^ 2 := by simp
  rw [h4, miss, ← sum_add_distrib]
  refine sum_le_sum fun j _ => ?_
  rw [hR, kick_shows]
  have h5 : 2 * (h.2.2 j - h.2.1 * v j + (a.1 j - v j)) / δ * (δ * (v j - a.1 j)) = 2 * (h.2.2 j - h.2.1 * v j + (a.1 j - v j)) * (v j - a.1 j) := by field_simp
  rw [h5]; nlinarith [sq_nonneg (a.1 j - v j)]

/-- What being wrong by a square of 1 costs with `n` more to come. -/
noncomputable def cares (c : ℝ) (n : ℕ) : ℝ := (1 + pull c n) ^ 2 / (2 * (1 + pull c n + c))

lemma cares_nonneg (hc : 0 ≤ c) (n) : 0 ≤ cares c n := by
  have h1 := (pull_ok hc n).1
  unfold cares; positivity

omit [DecidableEq k] in
lemma best_lin (hc : 0 ≤ c) (n) (x u w : k → ℝ) : (1 + pull c n + c) / 2 * ∑ j, (best c n x u j - best c n x w j) ^ 2 = cares c n * ∑ j, (u j - w j) ^ 2 := by
  have h2 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
  rw [mul_sum, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  unfold best cares; field_simp; ring

/-- `j` acts on, its mean is off by no more than `d Y² / δ²` over the acts lived. -/
theorem sure_mean (hc : 0 ≤ c) (hv : ∀ j, |v j| ≤ β) {σ : ℕ → Box k L × ℕ × (k → ℝ) → Box k (L - δ)} : ∀ j n h, 0 < h.2.1 + j → j < n →
    mean (kicked hY hr Prod.fst (put hδ.le Y)) σ (fun n h => cares c n * ∑ i, (guess β h i - v i) ^ 2) j n h ≤ cares c (n - 1 - j) * ((miss v h + j * (Fintype.card k * (Y ^ 2 / δ ^ 2))) / (h.2.1 + j) ^ 2)
  | _, 0, _, _, hj => by omega
  | 0, n + 1, h, hl, _ => by
    have hl' : (0 : ℝ) < h.2.1 := by exact_mod_cast hl
    simp only [mean, Nat.add_sub_cancel, Nat.sub_zero, Nat.cast_zero, zero_mul, add_zero]
    refine mul_le_mul_of_nonneg_left ?_ (cares_nonneg hc n)
    rw [miss, sum_div]
    refine sum_le_sum fun i _ => (clip_near (hv i)).trans (le_of_eq ?_)
    field_simp
  | j + 1, n + 1, h, hl, hj => by
    set D := Fintype.card k * (Y ^ 2 / δ ^ 2) with hD
    set l : ℝ := h.2.1 + (j + 1 : ℕ) with hl1
    have hl' : 0 < l := by rw [hl1]; exact_mod_cast hl
    calc _ ≤ ∑ o, (kicked hY hr Prod.fst (put hδ.le Y)).p h (σ n h) o * (cares c (n - 1 - j) * ((miss v (put hδ.le Y h (σ n h) o) + j * D) / l ^ 2)) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (by
          have h1 := sure_mean hc hv (σ := σ) j n (put hδ.le Y h (σ n h) o) (by simp only [put]; omega) (by omega)
          have h2 : (((put hδ.le Y h (σ n h) o).2.1 : ℕ) : ℝ) + j = l := by simp only [put, hl1]; push_cast; ring
          rw [h2] at h1; exact h1) ((kicked hY hr Prod.fst (put hδ.le Y)).nn _ _ _)
      _ = cares c (n - 1 - j) / l ^ 2 * (∑ o, (kicked hY hr Prod.fst (put hδ.le Y)).p h (σ n h) o * miss v (put hδ.le Y h (σ n h) o) + j * D * ∑ o, (kicked hY hr Prod.fst (put hδ.le Y)).p h (σ n h) o) := by
          rw [mul_sum, ← sum_add_distrib, mul_sum]; exact sum_congr rfl fun o _ => by ring
      _ ≤ cares c (n - 1 - j) / l ^ 2 * (miss v h + D + j * D * 1) := by
          rw [(kicked hY hr Prod.fst (put hδ.le Y)).one]
          exact mul_le_mul_of_nonneg_left (by linarith [miss_step hδ hY hr h (σ n h)]) (div_nonneg (cares_nonneg hc _) (by positivity))
      _ = _ := by rw [show n + 1 - 1 - (j + 1) = n - 1 - j by omega]; push_cast; ring

/-- What it loses is what its mean is off by, weighted. -/
theorem sure_loss (hc : 0 ≤ c) (hβ : 0 ≤ β) (hL : (1 + c) * δ ≤ L - β) (n h) : said C c δ v n h.1.1 - earn (kicked hY hr Prod.fst (put hδ.le Y)) (sure hδ.le hc hβ hL) n h =
    ∑ j ∈ range n, mean (kicked hY hr Prod.fst (put hδ.le Y)) (sure hδ.le hc hβ hL) (fun n h => cares c n * ∑ i, (guess β h i - v i) ^ 2) j n h := by
  rw [lacks hY hr (fun _ _ _ => rfl) hc, ← toll_mean]; congr 1
  funext n h; exact best_lin hc n h.1.1 _ _
end Sure

/-! ### What no agent gets round, and how near that one is -/

section Prior
open MeasureTheory
variable {H : Type*} {m : ℕ} {C c δ L Y : ℝ}

lemma dir_abs (hm : 0 < m) (t : Fin m → Circle) (j) : |dir t j| ≤ 1 / √m := by
  have h1 := dir_on hm t j.1
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [div_pow, Real.sq_sqrt hm'.le, one_pow, ← h1]
  obtain ⟨i, c⟩ := j
  cases c <;> simp only <;> nlinarith [sq_nonneg (dir t (i, true)), sq_nonneg (dir t (i, false))]

lemma sum_dir (hm : 0 < m) (t : Fin m → Circle) : ∑ j, dir t j ^ 2 = 1 := by
  rw [← dir_sq hm t, dotProduct]; exact sum_congr rfl fun _ _ => sq _

lemma turn_len (hm : 0 < m) (t : Fin m → Circle) (i) (u : Circle) : ∑ c, (dir t (i, c) - dir (turnBy i u * t) (i, c)) ^ 2 = ‖(u : ℂ) - 1‖ ^ 2 / m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have h1 := Circle.normSq_coe (t i)
  rw [Complex.normSq_apply] at h1
  rw [Complex.sq_norm, Complex.normSq_apply, Fintype.sum_bool]
  simp only [dir, turn_here, ite_true, Bool.false_eq_true, ite_false, ← sub_div, div_pow, Real.sq_sqrt hm'.le, ← add_div, Circle.coe_mul, Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]
  congr 1; linear_combination (((u : ℂ).re - 1) ^ 2 + (u : ℂ).im ^ 2) * h1

lemma turn_off (t : Fin m → Circle) (i) (u : Circle) {j : Fin m × Bool} (hj : j.1 ≠ i) : dir (turnBy i u * t) j = dir t j := by simp [dir, turn_same i j.1 hj]

variable (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - δ)) ε, |pays C c (dir t) x.1 y.1 (land δ y.1 ε)| ≤ Y / 2) {b : H → Box (Fin m × Bool) L} {nx : H → Box (Fin m × Bool) (L - δ) → (Fin m × Bool → Bool) × Bool → H}

/-- What an act lacks on circle `i`. -/
noncomputable def lackOn (c : ℝ) (b : H → Box (Fin m × Bool) L) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i : Fin m) (t : Fin m → Circle) (n : ℕ) (h : H) : ℝ := (1 + pull c n + c) / 2 * ∑ s, ((σ n h).1 (i, s) - best c n (b h).1 (dir t) (i, s)) ^ 2

lemma mean_sum {A O ι : Type*} [Fintype O] (L : Life H A O) (σ : ℕ → H → A) (s : Finset ι) (e : ι → ℕ → H → ℝ) : ∀ j n h, mean L σ (fun n h => ∑ i ∈ s, e i n h) j n h = ∑ i ∈ s, mean L σ (e i) j n h
  | _, 0, _ => by simp [mean]
  | 0, n + 1, h => rfl
  | j + 1, n + 1, h => by simp only [mean, mean_sum L σ s e j n, mul_sum]; exact sum_comm

lemma pays_cont (x y z : Fin m × Bool → ℝ) : Continuous fun t : Fin m → Circle => pays C c (dir t) x y z :=
  continuous_const.add (continuous_finsetSum _ fun j _ => ((continuous_const.mul (dir_cont j)).sub continuous_const).sub continuous_const)

lemma mean_cont (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {e : (Fin m → Circle) → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) : ∀ j n h, Continuous fun t => mean (kicked hY (hr t) b nx) σ (e t) j n h
  | _, 0, _ => by simpa [mean] using continuous_const
  | 0, n + 1, h => he n h
  | j + 1, n + 1, h => continuous_finsetSum _ fun o _ => by
    have h1 := mean_cont σ he j n (nx h (σ n h) o)
    have h2 := pays_cont (C := C) (c := c) (b h).1 (σ n h).1 (land δ (σ n h).1 o.1)
    refine Continuous.mul ?_ h1
    simp only [kicked]; fun_prop

lemma lackOn_cont (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i n h) : Continuous fun t => lackOn c b σ i t n h := by
  have h1 := fun s => dir_cont (m := m) (i, s)
  unfold lackOn best; fun_prop

/-- **`j` acts on, any agent is still off on each circle**: an act and its kick tell little, whatever they are. -/
theorem one_circle (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 ≤ δ) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {j N : ℕ} (hj : j < N) {s : ℝ} (hs : 0 ≤ s) (hs4 : s ≤ 4) (hsj : 4 * L ^ 2 * j * s ≤ 3 * Y ^ 2 * m) (h i) :
    cares c (N - 1 - j) * s / (8 * m) ≤ ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) j N h ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  obtain ⟨u, hu⟩ := point hs hs4
  set M := fun t => mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) j N h with hM
  have cM : Continuous M := mean_cont hY hr σ (lackOn_cont σ i) j N h
  set κ := 2 * L ^ 2 * (s / m) / (3 * Y ^ 2) with hκ
  have hκ0 : 0 ≤ κ := by positivity
  have hκj : j * κ ≤ 1 / 2 := by
    rw [hκ, ← mul_div_assoc, div_le_iff₀ (by positivity), show (j : ℝ) * (2 * L ^ 2 * (s / m)) = 4 * L ^ 2 * j * s / (2 * m) by field_simp; ring, div_le_iff₀ (by positivity)]
    linarith
  have key : ∀ t, cares c (N - 1 - j) * (s / m) / 4 ≤ M t + M (turnBy i u * t) := fun t => by
    set t' := turnBy i u * t with ht'
    have len := turn_len hm t i u
    rw [← ht', hu] at len
    have pn : ∀ t h a o, 0 ≤ (kicked hY (hr t) b nx).p h a o := fun t => (kicked hY (hr t) b nx).nn
    obtain ⟨κ', hκ1, half, tells⟩ : ∃ κ' : ℝ, κ' ≤ 1 ∧ 1 / 2 ≤ (1 - κ') ^ j ∧ ∀ h a p q, 0 ≤ p → 0 ≤ q → har p q * (1 - κ') ≤ ∑ o, har (p * (kicked hY (hr t) b nx).p h a o) (q * (kicked hY (hr t') b nx).p h a o) := by
      rcases Nat.eq_zero_or_pos j with j0 | j0
      · exact ⟨1, le_rfl, by subst j0; norm_num, fun h a p q hp hq => by
          rw [sub_self, mul_zero]; exact sum_nonneg fun o _ => har_nonneg (mul_nonneg hp (pn _ _ _ _)) (mul_nonneg hq (pn _ _ _ _))⟩
      have j1 : (1 : ℝ) ≤ j := by exact_mod_cast j0
      have hκ1 : κ ≤ 1 := by nlinarith
      refine ⟨κ, hκ1, ?_, fun h a p q hp hq => ?_⟩
      · have h2 := one_add_mul_le_pow (a := -κ) (by linarith) j
        rw [sub_eq_add_neg]; linarith
      set R := fun ε => pays C c (dir t) (b h).1 a.1 (land δ a.1 ε) / Y with hR
      set R' := fun ε => pays C c (dir t') (b h).1 a.1 (land δ a.1 ε) / Y with hR'
      have small : ∀ t ε, |pays C c (dir t) (b h).1 a.1 (land δ a.1 ε) / Y| ≤ 1 / 2 := fun t ε => by rw [abs_div, abs_of_pos hY, div_le_iff₀ hY]; linarith [hr t (b h) a ε]
      have e1 : ∑ o, har (p * (kicked hY (hr t) b nx).p h a o) (q * (kicked hY (hr t') b nx).p h a o) = toss fun ε => har (p * ((1 + R ε) / 2)) (q * ((1 + R' ε) / 2)) + har (p * ((1 - R ε) / 2)) (q * ((1 - R' ε) / 2)) := by
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun ε _ => ?_
        rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
        simp only [kicked, sgn, ite_true, Bool.false_eq_true, ite_false, hR, hR']
        congr 2 <;> ring
      rw [e1, ← toss_const (k := Fin m × Bool) (har p q * (1 - κ))]
      refine toss_le fun ε => le_trans ?_ (har_step hp hq (small t ε) (small t' ε))
      have h3 : R ε - R' ε = (∑ s, land δ a.1 ε (i, s) * (dir t (i, s) - dir t' (i, s))) / Y := by
        rw [hR, hR', ← sub_div]; congr 1
        simp only [pays, add_sub_add_left_eq_sub, ← sum_sub_distrib]
        rw [Fintype.sum_prod_type, sum_eq_single i (fun i' _ hi => sum_eq_zero fun s _ => by rw [turn_off t i u (j := (i', s)) hi]; ring) (by simp)]
        exact sum_congr rfl fun s _ => by ring
      have h4 : (R ε - R' ε) ^ 2 ≤ 3 * κ := by
        have h5 := sum_mul_sq_le_sq_mul_sq univ (fun s => land δ a.1 ε (i, s)) (fun s => dir t (i, s) - dir t' (i, s))
        rw [len] at h5
        have h6 : ∑ s, land δ a.1 ε (i, s) ^ 2 ≤ 2 * L ^ 2 := by
          rw [Fintype.sum_bool]; have := fun s => sq_le_sq' (abs_le.1 (land_in hδ a ε (i, s))).1 (abs_le.1 (land_in hδ a ε (i, s))).2
          linarith [this true, this false]
        rw [h3, div_pow, div_le_iff₀ (by positivity), hκ, show 3 * (2 * L ^ 2 * (s / m) / (3 * Y ^ 2)) * Y ^ 2 = 2 * L ^ 2 * (s / m) by field_simp]
        exact h5.trans (mul_le_mul_of_nonneg_right h6 (by positivity))
      have := mul_le_mul_of_nonneg_left h4 (har_nonneg hp hq)
      linarith
    have h1 := still_two (L := kicked hY (hr t) b nx) (L' := kicked hY (hr t') b nx) (σ := σ) rfl (e := lackOn c b σ i t) (e' := lackOn c b σ i t') (D := fun n => cares c n * (s / m)) hκ1 (fun n h p q hp hq => by
        have h2 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
        have h0 : 0 ≤ (1 + pull c n + c) / 2 := by linarith [(pull_ok hc n).1]
        have h3 : cares c n * (s / m) = (1 + pull c n + c) / 2 * ∑ x, (best c n (b h).1 (dir t') (i, x) - best c n (b h).1 (dir t) (i, x)) ^ 2 := by
          rw [← len, mul_sum, mul_sum]; refine sum_congr rfl fun x _ => ?_
          unfold cares best; field_simp; ring
        rw [h3, lackOn, lackOn, mul_left_comm (har p q), mul_left_comm p, mul_left_comm q, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ h0
        simp only [mul_sum, ← sum_add_distrib]
        refine sum_le_sum fun x _ => ?_
        have h4 := har_sq hp hq (x := (σ n h).1 (i, x) - best c n (b h).1 (dir t) (i, x)) (y := -((σ n h).1 (i, x) - best c n (b h).1 (dir t') (i, x)))
        rw [neg_sq] at h4; refine le_trans (le_of_eq ?_) h4; ring) (fun n => mul_nonneg (cares_nonneg hc n) (by positivity)) tells j N h 1 1 zero_le_one zero_le_one hj
    have h4 := mul_le_mul_of_nonneg_right half (mul_nonneg (cares_nonneg hc (N - 1 - j)) (by positivity : 0 ≤ s / m))
    simp only [har] at h1
    simp only [hM]; linarith
  have c' : Continuous fun t => M (turnBy i u * t) := cM.comp (continuous_const.mul continuous_id)
  have h1 := integral_mono (μ := even m) (integrable_const _) ((fine cM).add (fine c')) key
  simp only [Pi.add_apply] at h1
  rw [integral_add (fine cM) (fine c'), integral_mul_left_eq_self M (turnBy i u)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  have e1 : cares c (N - 1 - j) * s / (8 * m) = cares c (N - 1 - j) * (s / m) / 4 / 2 := by field_simp; ring
  rw [e1]; linarith

lemma log_le_sum : ∀ n : ℕ, Real.log (n + 1) ≤ ∑ j ∈ range n, 1 / ((j : ℝ) + 1)
  | 0 => by simp
  | n + 1 => by
    have h0 : (0 : ℝ) < n + 1 := by positivity
    have h1 := Real.log_le_sub_one_of_pos (show (0 : ℝ) < (n + 1 + 1) / (n + 1) by positivity)
    rw [Real.log_div (by positivity) h0.ne', show ((n : ℝ) + 1 + 1) / (n + 1) - 1 = 1 / (n + 1) by field_simp; ring] at h1
    rw [sum_range_succ]; push_cast; linarith [log_le_sum n]

lemma sum_le_log : ∀ n : ℕ, ∑ j ∈ range (n + 1), 1 / ((j : ℝ) + 1) ≤ 1 + Real.log (n + 1)
  | 0 => by simp
  | n + 1 => by
    have h0 : (0 : ℝ) < n + 1 := by positivity
    have h1 := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < (n + 1 + 1) / (n + 1) by positivity)
    rw [Real.log_div (by positivity) h0.ne', show 1 - (((n : ℝ) + 1 + 1) / (n + 1))⁻¹ = 1 / (n + 1 + 1) by field_simp; ring] at h1
    rw [sum_range_succ]; push_cast; linarith [sum_le_log n]

/-- What an act of any agent lacks, on all circles. -/
lemma lack_all (c : ℝ) (b : H → Box (Fin m × Bool) L) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (t n h) : (1 + pull c n + c) / 2 * ∑ j, ((σ n h).1 j - best c n (b h).1 (dir t) j) ^ 2 = ∑ i, lackOn c b σ i t n h := by
  simp only [lackOn, ← mul_sum, Fintype.sum_prod_type]

theorem one_act (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 ≤ δ) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {j N : ℕ} (hj : j < N) {s : ℝ} (hs : 0 ≤ s) (hs4 : s ≤ 4) (hsj : 4 * L ^ 2 * j * s ≤ 3 * Y ^ 2 * m) (h) :
    cares c (N - 1 - j) * s / 8 ≤ ∫ t, mean (kicked hY (hr t) b nx) σ (fun n h => ∑ i, lackOn c b σ i t n h) j N h ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => one_circle hY hr (b := b) (nx := nx) hm hc hδ σ hj hs hs4 hsj h i
  rw [← integral_finsetSum (f := fun i t => mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) j N h) _ fun i _ => fine (mean_cont hY hr σ (lackOn_cont σ i) j N h)] at h1
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  have e1 : (m : ℝ) * (cares c (N - 1 - j) * s / (8 * m)) = cares c (N - 1 - j) * s / 8 := by field_simp
  rw [e1] at h1; simpa only [mean_sum] using h1

variable (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1)

include hb in
/-- What any agent loses against who is told, act by act. -/
lemma loses (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (N h) : ∫ t, (said C c δ (dir t) N (b h).1 - earn (kicked hY (hr t) b nx) σ N h) ∂even m =
    ∑ j ∈ range N, ∫ t, mean (kicked hY (hr t) b nx) σ (fun n h => ∑ i, lackOn c b σ i t n h) j N h ∂even m := by
  rw [← integral_finsetSum (f := fun j t => mean (kicked hY (hr t) b nx) σ (fun n h => ∑ i, lackOn c b σ i t n h) j N h) _ fun j _ => fine (mean_cont hY hr σ (e := fun t n h => ∑ i, lackOn c b σ i t n h) (fun n h => continuous_finsetSum _ fun i _ => lackOn_cont σ i n h) j N h)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
  simp only; rw [lacks hY (hr t) hb hc, ← toll_mean]; congr 1
  funext n h; exact lack_all c b σ t n h

include hb in
/-- **Any agent**, on any record that keeps the place, loses in the mean at least this, `~ d Y² / L² · log N`. The Bayes agent too. -/
theorem floor (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 ≤ δ) (hL : 0 < L) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (N h) :
    ∑ j ∈ range N, cares c (N - 1 - j) / 8 * min 4 (3 * m * Y ^ 2 / (4 * L ^ 2) / (j + 1)) ≤ ∫ t, (said C c δ (dir t) N (b h).1 - earn (kicked hY (hr t) b nx) σ N h) ∂even m := by
  rw [loses hY hr hb hc]
  refine sum_le_sum fun j hj => ?_
  have hj1 : (0 : ℝ) < j + 1 := by positivity
  have h1 := one_act hY hr (b := b) (nx := nx) hm hc hδ σ (mem_range.1 hj) (s := min 4 (3 * m * Y ^ 2 / (4 * L ^ 2) / (j + 1))) (by positivity) (min_le_left _ _) (by
    calc _ ≤ 4 * L ^ 2 * j * (3 * m * Y ^ 2 / (4 * L ^ 2) / (j + 1)) := mul_le_mul_of_nonneg_left (min_le_right _ _) (by positivity)
      _ = 3 * Y ^ 2 * m * (j / (j + 1)) := by field_simp
      _ ≤ 3 * Y ^ 2 * m * 1 := mul_le_mul_of_nonneg_left ((div_le_one hj1).2 (by linarith)) (by positivity)
      _ = _ := mul_one _) h
  refine le_trans (le_of_eq ?_) h1; ring

lemma cares_ge (hc : 0 ≤ c) (n) : 1 / (2 * (1 + c)) ≤ cares c n := by
  have h1 := (pull_ok hc n).1
  unfold cares; rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_nonneg h1 hc, mul_nonneg h1 h1, mul_nonneg (mul_nonneg h1 h1) hc]

lemma cares_le (hc : 0 ≤ c) (n) : cares c n ≤ (1 + c) / 2 := by
  obtain ⟨h1, h2⟩ := pull_ok hc n
  unfold cares; rw [div_le_div_iff₀ (by positivity) (by norm_num)]
  nlinarith [mul_nonneg h1 hc, mul_nonneg (by linarith : 0 ≤ 1 + pull c n) (sub_nonneg.2 h2), mul_nonneg hc hc]

include hb in
/-- So a `log N` is owed by all. -/
theorem floor_log (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 ≤ δ) (hL : 0 < L) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (N : ℕ) (h) :
    min 4 (3 * m * Y ^ 2 / (4 * L ^ 2)) / (16 * (1 + c)) * Real.log (N + 1) ≤ ∫ t, (said C c δ (dir t) N (b h).1 - earn (kicked hY (hr t) b nx) σ N h) ∂even m := by
  refine le_trans ?_ (floor hY hr hb hm hc hδ hL σ N h)
  set A := 3 * m * Y ^ 2 / (4 * L ^ 2) with hA
  have hA0 : 0 ≤ A := by positivity
  have h1 := log_le_sum N
  have h2 : 0 ≤ min 4 A / (16 * (1 + c)) := by positivity
  refine (mul_le_mul_of_nonneg_left h1 h2).trans ?_
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  have hj1 : (1 : ℝ) ≤ j + 1 := by linarith [Nat.cast_nonneg (α := ℝ) j]
  have h3 : min 4 A / (j + 1) ≤ min 4 (A / (j + 1)) := le_min ((div_le_self (by positivity) hj1).trans (min_le_left _ _)) (by gcongr; exact min_le_right _ _)
  calc _ = 1 / (2 * (1 + c)) / 8 * (min 4 A / (j + 1)) := by field_simp; ring
    _ ≤ _ := mul_le_mul (by linarith [cares_ge hc (N - 1 - j)]) h3 (by positivity) (by linarith [cares_nonneg hc (N - 1 - j)])

/-- `sure` at its `j`-th act. -/
lemma sure_act (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 < δ) (t) {σ : ℕ → Box (Fin m × Bool) L × ℕ × (Fin m × Bool → ℝ) → Box (Fin m × Bool) (L - δ)} {j N : ℕ} (hj : j < N) (x : Box (Fin m × Bool) L) :
    mean (kicked hY (hr t) Prod.fst (put hδ.le Y)) σ (fun n h => cares c n * ∑ i, (guess (1 / √m) h i - dir t i) ^ 2) j N (x, 0, 0) ≤ cares c (N - 1 - j) * 6 ∧
    (0 < j → mean (kicked hY (hr t) Prod.fst (put hδ.le Y)) σ (fun n h => cares c n * ∑ i, (guess (1 / √m) h i - dir t i) ^ 2) j N (x, 0, 0) ≤ cares c (N - 1 - j) * (2 * m * Y ^ 2 / δ ^ 2 / j)) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  refine ⟨mean_le (B := fun n => cares c n * 6) (fun n h => mul_le_mul_of_nonneg_left ?_ (cares_nonneg hc n)) j N _ hj, fun j0 => ?_⟩
  · have h1 : ∑ i, guess (1 / √m) h i ^ 2 ≤ 2 := by
      calc _ ≤ ∑ _i : Fin m × Bool, 1 / (m : ℝ) := sum_le_sum fun i _ => by
            have h2 := abs_le.1 (clip_abs (β := 1 / √(m : ℝ)) (by positivity) (h.2.2 i / h.2.1))
            have h3 := sq_le_sq' h2.1 h2.2
            rwa [div_pow, Real.sq_sqrt hm'.le, one_pow] at h3
        _ = 2 := by simp; field_simp
    calc _ ≤ ∑ i, (2 * guess (1 / √m) h i ^ 2 + 2 * dir t i ^ 2) := sum_le_sum fun i _ => by nlinarith [sq_nonneg (guess (1 / √m) h i + dir t i)]
      _ ≤ 6 := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, sum_dir hm]; linarith
  · have h1 := sure_mean hδ hY (hr t) hc (β := 1 / √m) (dir_abs hm t) (σ := σ) j N (x, 0, 0) (by omega) hj
    refine h1.trans (le_of_eq ?_)
    have j1 : (0 : ℝ) < j := by exact_mod_cast j0
    simp only [miss, Pi.zero_apply, Nat.cast_zero, zero_mul, sub_zero, zero_add, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, Fintype.card_prod, Fintype.card_fin, Fintype.card_bool]
    push_cast; field_simp

/-- **`sure` in every world**: a `log N`, and no more. -/
theorem sure_log (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 < δ) (hL : (1 + c) * δ ≤ L - 1 / √m) (t) (N : ℕ) (x : Box (Fin m × Bool) L) :
    said C c δ (dir t) N x.1 - earn (kicked hY (hr t) Prod.fst (put hδ.le Y)) (sure hδ.le hc (by positivity) hL) N (x, 0, 0) ≤ (1 + c) / 2 * (6 + 2 * m * Y ^ 2 / δ ^ 2 * (1 + Real.log N)) := by
  rw [sure_loss hδ hY (hr t) hc (by positivity) hL N (x, 0, 0)]
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp; positivity
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  have hc' : 0 ≤ (1 + c) / 2 := by positivity
  rw [sum_range_succ', add_comm, mul_add]
  refine add_le_add (((sure_act hY hr hm hc hδ t (Nat.succ_pos n) x).1).trans (by linarith [cares_le hc (n + 1 - 1 - 0)])) ?_
  calc _ ≤ ∑ j ∈ range n, (1 + c) / 2 * (2 * m * Y ^ 2 / δ ^ 2) * (1 / ((j : ℝ) + 1)) := sum_le_sum fun j hj => by
        have h1 := (sure_act hY hr hm hc hδ t (σ := sure hδ.le hc (by positivity) hL) (Nat.succ_lt_succ (mem_range.1 hj)) x).2 (Nat.succ_pos j)
        refine h1.trans ((mul_le_mul_of_nonneg_right (cares_le hc _) (by positivity)).trans (le_of_eq ?_))
        push_cast; ring
    _ ≤ (1 + c) / 2 * (2 * m * Y ^ 2 / δ ^ 2) * (1 + Real.log (n + 1 : ℕ)) := by
        rw [← mul_sum]
        refine mul_le_mul_of_nonneg_left (le_trans ?_ ((sum_le_log n).trans (by push_cast; rfl))) (by positivity)
        rw [sum_range_succ]; linarith [(by positivity : (0 : ℝ) ≤ 1 / ((n : ℝ) + 1))]
    _ = _ := by ring

include hb in
/-- **Living by the mean alone is near Bayes.** In every world, for every length of life, against ANY agent in the mean over the prior, whatever it records and whether or not it doubts, asks or plans. -/
theorem ratio (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 < δ) (hL : (1 + c) * δ ≤ L - 1 / √m) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (N : ℕ) (h₀ : H) (t) :
    said C c δ (dir t) N (b h₀).1 - earn (kicked hY (hr t) Prod.fst (put hδ.le Y)) (sure hδ.le hc (by positivity) hL) N (b h₀, 0, 0) ≤
      64 / 3 * (L / δ) ^ 2 * ∫ t, (said C c δ (dir t) N (b h₀).1 - earn (kicked hY (hr t) b nx) σ N h₀) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hLδ : δ ≤ L := by nlinarith [mul_nonneg hc hδ.le, (by positivity : 0 ≤ 1 / √(m : ℝ))]
  have hL0 : 0 < L := hδ.trans_le hLδ
  have hq : 1 ≤ (L / δ) ^ 2 := one_le_pow₀ ((one_le_div hδ).2 hLδ)
  rw [loses hY hr hb hc, sure_loss hδ hY (hr t) hc (by positivity) hL N (b h₀, 0, 0), mul_sum]
  refine sum_le_sum fun j hj => ?_
  have hj' := mem_range.1 hj
  obtain ⟨u1, u2⟩ := sure_act hY hr hm hc hδ t (σ := sure hδ.le hc (by positivity) hL) hj' (b h₀)
  have hw := cares_nonneg hc (N - 1 - j)
  set I := ∫ t, mean (kicked hY (hr t) b nx) σ (fun n h => ∑ i, lackOn c b σ i t n h) j N h₀ ∂even m
  rcases le_total (4 * L ^ 2 * j * 4) (3 * Y ^ 2 * m) with h | h
  · have h1 := one_act hY hr (b := b) (nx := nx) hm hc hδ.le σ hj' (by norm_num : (0 : ℝ) ≤ 4) le_rfl h h₀
    have hI : 0 ≤ I := le_trans (by positivity) h1
    have := mul_le_mul_of_nonneg_right hq hI
    linarith
  · have j1 : (0 : ℝ) < j := by
      by_contra h0
      have h2 : 0 < 3 * Y ^ 2 * m := by positivity
      have h3 : (j : ℝ) = 0 := le_antisymm (not_lt.1 h0) (Nat.cast_nonneg j)
      rw [h3] at h; linarith
    have h1 := one_act hY hr (b := b) (nx := nx) hm hc hδ.le σ hj' (s := 3 * Y ^ 2 * m / (4 * L ^ 2 * j)) (by positivity) (by rw [div_le_iff₀ (by positivity)]; linarith) (le_of_eq (by field_simp)) h₀
    refine (u2 (by exact_mod_cast j1)).trans (le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h1 (by positivity)))
    field_simp; ring

/-- The bound on the pay can be had: for any kick there is a `Y` that serves all `t`. -/
lemma fits (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 ≤ δ) (hY : 2 * (|C| + 1 + 2 * m * L ^ 2 * (1 + 2 * c)) ≤ Y) (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - δ)) (ε) : |pays C c (dir t) x.1 y.1 (land δ y.1 ε)| ≤ Y / 2 := by
  have h1 : ∀ j, |land δ y.1 ε j * dir t j - land δ y.1 ε j ^ 2 / 2 - c / 2 * (y.1 j - x.1 j) ^ 2| ≤ dir t j ^ 2 / 2 + L ^ 2 * (1 + 2 * c) := fun j => by
    obtain ⟨z1, z2⟩ := abs_le.1 (land_in hδ y ε j)
    obtain ⟨x1, x2⟩ := abs_le.1 (x.2 j)
    obtain ⟨y1, y2⟩ := abs_le.1 (y.2 j)
    have hz := sq_le_sq' z1 z2
    have hd := mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith : -(2 * L) ≤ y.1 j - x.1 j) (by linarith)) (by positivity : 0 ≤ c / 2)
    have hd0 : 0 ≤ c / 2 * (y.1 j - x.1 j) ^ 2 := by positivity
    exact abs_le.2 ⟨by nlinarith [sq_nonneg (land δ y.1 ε j + dir t j)], by nlinarith [sq_nonneg (land δ y.1 ε j - dir t j), mul_nonneg (sq_nonneg L) hc, sq_nonneg L]⟩
  have h2 := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j (_ : j ∈ univ) => h1 j)
  rw [sum_add_distrib, ← sum_div, sum_dir hm] at h2
  simp only [sum_const, card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_bool, nsmul_eq_mul] at h2
  push_cast at h2
  have h3 := abs_add_le C (∑ j, (land δ y.1 ε j * dir t j - land δ y.1 ε j ^ 2 / 2 - c / 2 * (y.1 j - x.1 j) ^ 2))
  unfold pays; linarith

/-! ### The same body when it is not kicked -/

lemma land_zero (y : Fin m × Bool → ℝ) (ε) : land 0 y ε = y := by funext j; simp [land]

/-- The moves of a body that comes down where it means to. -/
noncomputable def goes (k : Type*) [Fintype k] [DecidableEq k] (L : ℝ) : Map (Box k L) (Box k (L - 0)) (k → Bool) where
  c _ _ _ := (1 / 2 : ℝ) ^ Fintype.card k
  go _ a _ := ⟨a.1, fun j => by simpa using a.2 j⟩
  nn _ _ _ := by positivity
  one _ _ := by simp

/-- With no kicks the body is one where acting well shows nothing across. -/
theorem still_dear (hm : 0 < m) (hc : 0 ≤ c) : Dear (goes (Fin m × Bool) L) (fun t x a => pays (1 / 2) c (dir t) x.1 a.1 a.1) (fun i t _ a => off a.1 t i) (fun _ _ => 0) (fun _ n _ => n) where
  nn _ _ _ _ := off_nonneg _ _ _
  b0 _ _ := le_rfl
  last _ _ := by simp
  gap t n x a := by
    rw [← sum_mul, (goes (Fin m × Bool) L).one, ← off_sum]
    have h1 := sum_dir hm t
    have h2 : 0 ≤ ∑ j, c / 2 * (a.1 j - x.1 j) ^ 2 := sum_nonneg fun _ _ => by positivity
    have h3 : (a.1 - dir t) ⬝ᵥ (a.1 - dir t) = ∑ j, a.1 j ^ 2 - 2 * ∑ j, a.1 j * dir t j + 1 := by
      rw [← h1, mul_sum, ← sum_sub_distrib, ← sum_add_distrib, dotProduct]; exact sum_congr rfl fun j _ => by simp only [Pi.sub_apply]; ring
    rw [h3]; simp only [pays, sum_sub_distrib, ← sum_div]; push_cast; linarith
  far i u t x a := by
    have h1 := turn_far a.1 t i u
    have h2 := pow_le_pow_left₀ (by positivity) h1 2
    rwa [div_pow, Real.sq_sqrt (Nat.cast_nonneg m), show ‖(u : ℂ) - 1‖ ^ 2 / m = ‖(u : ℂ) - 1‖ ^ 2 / m * (1 - 0) by ring] at h2
  across i u t x a := by
    have h1 := turn_near a.1 t i u
    have h2 := sq_le_sq' (abs_le.1 h1).1 (abs_le.1 h1).2
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg m)] at h2
    have h3 : pays (1 / 2) c (dir t) x.1 a.1 a.1 - pays (1 / 2) c (dir (turnBy i u * t)) x.1 a.1 a.1 = (√(off a.1 (turnBy i u * t) i) - √(off a.1 t i)) * (√(off a.1 t i) + √(off a.1 (turnBy i u * t) i)) / 2 := by
      have h4 : pays (1 / 2) c (dir t) x.1 a.1 a.1 - pays (1 / 2) c (dir (turnBy i u * t)) x.1 a.1 a.1 = a.1 ⬝ᵥ dir t - a.1 ⬝ᵥ dir (turnBy i u * t) := by
        simp only [pays, add_sub_add_left_eq_sub, ← sum_sub_distrib, dotProduct]; exact sum_congr rfl fun j _ => by ring
      rw [h4, turn_dot hm]
      have e1 := Real.mul_self_sqrt (off_nonneg a.1 (turnBy i u * t) i)
      have e2 := Real.mul_self_sqrt (off_nonneg a.1 t i)
      linear_combination (e2 - e1) / 2
    rw [h3, div_pow, mul_pow]
    have := mul_le_mul_of_nonneg_right h2 (sq_nonneg (√(off a.1 t i) + √(off a.1 (turnBy i u * t) i)))
    linarith
  poor t x a := by
    have h1 := sum_dir hm t
    have h2 : 0 ≤ ∑ j, c / 2 * (a.1 j - x.1 j) ^ 2 := sum_nonneg fun _ _ => by positivity
    have h3 : 0 ≤ ∑ j, (a.1 j - dir t j) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    have h4 : ∑ j, (a.1 j - dir t j) ^ 2 = ∑ j, a.1 j ^ 2 - 2 * ∑ j, a.1 j * dir t j + 1 := by
      rw [← h1, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact sum_congr rfl fun j _ => by ring
    simp only [pays, sum_sub_distrib, ← sum_div]; linarith
  cr x a := pays_cont _ _ _
  ce i x a := by
    have h1 := fun s => dir_cont (m := m) (i, s)
    unfold NearBest.off; fun_prop

lemma worn_zero (c : ℝ) : ∀ n, worn c 0 n = 0
  | 0 => rfl
  | n + 1 => by simp [worn, worn_zero c n]

variable (hr0 : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - 0)) ε, |pays (1 / 2) c (dir t) x.1 y.1 (land 0 y.1 ε)| ≤ Y / 2) {nx0 : H → Box (Fin m × Bool) (L - 0) → (Fin m × Bool → Bool) × Bool → H}

/-- **Take the kicks away and no agent gets round `d Y √N`**: the same body, the same pay, the same prior. From the middle; `c / 2` is all it costs who is told to get there. -/
theorem still_floor (hm : 0 < m) (hc : 0 ≤ c) (hb0 : ∀ h a o, (b (nx0 h a o)).1 = land 0 a.1 o.1) {N : ℕ} (hN : 12 * (m * Y) ^ 2 ≤ N) {h₀ : H} (h0 : (b h₀).1 = 0) (σ : ℕ → H → Box (Fin m × Bool) (L - 0)) :
    7 * √3 / 80 * m * Y * √N - c / 2 ≤ ∫ t, (said (1 / 2) c 0 (dir t) N (b h₀).1 - earn (kicked hY (hr0 t) b nx0) σ N h₀) ∂even m := by
  have hr1 : ∀ t x a, |pays (1 / 2) c (dir t) (x : Box (Fin m × Bool) L).1 (a : Box (Fin m × Bool) (L - 0)).1 a.1| ≤ Y / 2 := fun t x a => by
    have := hr0 t x a fun _ => true
    rwa [land_zero] at this
  have same : ∀ t, kicked hY (hr0 t) b nx0 = lives (seen (goes (Fin m × Bool) L) hY (hr1 t)) b nx0 := fun t => by
    unfold kicked lives seen goes sgn
    congr 1
    · funext h a o; simp only [land_zero]
    · funext h a ⟨ε, s⟩; cases s <;> simp
  have h1 := dear hY hr1 (b := b) (nx := nx0) hm (still_dear hm hc) (fun h a o => Subtype.ext (by rw [hb0, land_zero]; rfl)) hN (h₀ := h₀) (T := N) (fun _ => le_rfl) (by simp; positivity) σ
  have cE : Continuous fun t => (N : ℝ) - earn (lives (seen (goes (Fin m × Bool) L) hY (hr1 t)) b nx0) σ N h₀ := continuous_const.sub (earn_cont' hY hr1 (still_dear (L := L) hm hc).cr σ N h₀)
  have e1 : ∀ t, said (1 / 2) c 0 (dir t) N (b h₀).1 = N - pull c N / 2 := fun t => by
    have h2 := sum_dir hm t
    simp only [said, h0, worn_zero, Pi.zero_apply, zero_sub, neg_sq, sub_zero, sum_sub_distrib, ← mul_sum, h2]; ring
  have e2 : ∀ t, said (1 / 2) c 0 (dir t) N (b h₀).1 - earn (kicked hY (hr0 t) b nx0) σ N h₀ = ((N : ℝ) - earn (lives (seen (goes (Fin m × Bool) L) hY (hr1 t)) b nx0) σ N h₀) - pull c N / 2 := fun t => by rw [e1, same]; ring
  simp only [e2]
  rw [integral_sub (fine cE) (integrable_const _)]
  simp only [integral_const, probReal_univ, one_smul]
  linarith [(pull_ok hc N).2]

/-- In the middle the pay is the same in every world, so nothing seen there moves any belief. -/
lemma blind (t : Fin m → Circle) (h a o) (h0 : (b h).1 = 0) (ha : a.1 = 0) : (kicked hY (hr0 t) b nx0).p h a o = (1 / 2 : ℝ) ^ Fintype.card (Fin m × Bool) * ((1 + sgn o.2 * (1 / 2 / Y)) / 2) := by
  simp [kicked, h0, ha, land_zero, pays]

/-- **And the mean alone sits still there for good.** `g` is any guess that stays 0 while all that was seen was seen in the middle, as the mean of the exact belief does (`blind`). It earns half of what who is told does, in every world. -/
theorem stuck (hc : 0 ≤ c) (hb0 : ∀ h a o, (b (nx0 h a o)).1 = land 0 a.1 o.1) (t) {σ : ℕ → H → Box (Fin m × Bool) (L - 0)} {g : H → Fin m × Bool → ℝ} (hσ : ∀ n h, (σ n h).1 = best c n (b h).1 (g h))
    {I : H → Prop} (hg : ∀ h, I h → g h = 0) (hI : ∀ h a o, I h → (b h).1 = 0 → a.1 = 0 → I (nx0 h a o)) : ∀ n h, I h → (b h).1 = 0 → earn (kicked hY (hr0 t) b nx0) σ n h = n * (1 / 2)
  | 0, _, _, _ => by simp [earn]
  | n + 1, h, h1, h2 => by
    have h3 : (σ n h).1 = 0 := by rw [hσ, hg h h1, h2]; funext j; simp [best]
    have h4 := kicked_mean hY (hr0 t) (b := b) (nx := nx0) h (σ n h) fun o => sgn o.2 * Y + n * (1 / 2)
    rw [earn]
    calc _ = ∑ o, (kicked hY (hr0 t) b nx0).p h (σ n h) o * (sgn o.2 * Y + n * (1 / 2)) := sum_congr rfl fun o _ => by
          rw [← stuck hc hb0 t hσ hg hI n (nx0 h (σ n h) o) (hI _ _ _ h1 h2 h3) (by rw [hb0, h3, land_zero])]; rfl
      _ = toss fun _ : Fin m × Bool → Bool => (1 / 2 + n * (1 / 2) : ℝ) := by
          rw [h4]; congr 1; funext ε
          rw [h2, h3, land_zero]; simp only [pays, sgn, ite_true, Bool.false_eq_true, ite_false, Pi.zero_apply, zero_mul, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div, sum_const_zero, add_zero]; field_simp; ring
      _ = _ := by rw [toss_const]; push_cast; ring

/-- `sure` itself does so. -/
theorem sure_stuck (hc : 0 ≤ c) (hL : (1 + c) * 0 ≤ L - 1 / √m) (t) (n l : ℕ) (x : Box (Fin m × Bool) L) (hx : x.1 = 0) :
    earn (kicked hY (hr0 t) Prod.fst (put le_rfl Y)) (sure le_rfl hc (by positivity) hL) n (x, l, 0) = n * (1 / 2) :=
  stuck hY hr0 hc (fun _ _ _ => rfl) t (g := guess (1 / √m)) (fun _ _ => rfl) (I := fun h => h.2.2 = 0)
    (fun h h1 => by funext j; simp only [guess, h1, Pi.zero_apply, zero_div, clip]; rw [min_eq_right (by positivity), max_eq_right (neg_nonpos.2 (by positivity))])
    (fun h a o h1 _ h2 => by funext j; simp [put, h1, h2]) n (x, l, 0) rfl hx
end Prior

end NearBestMoves
end Bamdp

#print axioms Bamdp.NearBestMoves.dear
#print axioms Bamdp.NearBestMoves.lacks
#print axioms Bamdp.NearBestMoves.told_does
#print axioms Bamdp.NearBestMoves.kick_shows
#print axioms Bamdp.NearBestMoves.sure_mean
#print axioms Bamdp.NearBestMoves.sure_loss
#print axioms Bamdp.NearBestMoves.one_act
#print axioms Bamdp.NearBestMoves.floor
#print axioms Bamdp.NearBestMoves.floor_log
#print axioms Bamdp.NearBestMoves.sure_log
#print axioms Bamdp.NearBestMoves.ratio
#print axioms Bamdp.NearBestMoves.fits
#print axioms Bamdp.NearBestMoves.still_dear
#print axioms Bamdp.NearBestMoves.still_floor
#print axioms Bamdp.NearBestMoves.blind
#print axioms Bamdp.NearBestMoves.stuck
#print axioms Bamdp.NearBestMoves.sure_stuck
